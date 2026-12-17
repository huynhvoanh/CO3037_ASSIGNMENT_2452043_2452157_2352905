/**
 * @file main.cpp (Node 1 - YoloUNO #1: I2C DHT20 + 20 Hz ESP-NOW OFDM Transmitter)
 * @brief Hardened v1.3 firmware for OhStem YoloUNO (ESP32-S3):
 *   - T01: Non-blocking I2C DHT20 sensor (0x38, GPIO11 SDA / GPIO12 SCL) with CRC-8,
 *          9-clock I2C bus lockup recovery, immediate boot read, and automatic
 *          calibration re-initialization after power/cable glitches.
 *   - T06: Drift-free 20 Hz (50 ms) 24-byte `csi_ping_packet_t` over IEEE 802.11n
 *          HT20 OFDM (MCS0_LGI, compatible with both ESP-IDF 4.x and 5.x).
 *   - 1 Hz status JSON emitted unconditionally so PC auto-detect finds Node 1 in <1.2s
 *     even if DHT20 is temporarily unplugged.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <esp_idf_version.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <math.h>
#include <string.h>

#if __has_include("../../include/config.h")
#include "../../include/config.h"
#elif __has_include("../include/config.h")
#include "../include/config.h"
#endif
#ifndef CSI_WIFI_CHANNEL
#include "config.example.h"
#endif

#include "csi_protocol.h"

#ifndef NODE1_I2C_SDA_PIN
#define NODE1_I2C_SDA_PIN 11
#endif
#ifndef NODE1_I2C_SCL_PIN
#define NODE1_I2C_SCL_PIN 12
#endif
#ifndef NODE1_RGB_LED_PIN
#define NODE1_RGB_LED_PIN 45
#endif
#ifndef NODE1_ENV_READ_MS
#define NODE1_ENV_READ_MS 5000
#endif

static constexpr uint8_t DHT20_I2C_ADDR = 0x38u;
static constexpr uint32_t NODE1_I2C_FREQ_HZ = 100000u;
static constexpr uint32_t NODE1_STATUS_PRINT_MS = 1000u;

// Shared state between loop and ESP-NOW TX callback
static volatile uint32_t g_txOkCount = 0;
static volatile uint32_t g_txFailCount = 0;
static bool g_espNowReady = false;

static float g_lastTempC = 27.5f;
static float g_lastHumiRh = 65.0f;
static uint8_t g_node1Status = 0;
static uint8_t g_dhtConsecFail = 0;

static uint32_t g_seqId = 0;
static uint32_t g_lastTxMs = 0;
static uint32_t g_lastEnvTriggerMs = 0;
static uint32_t g_envAdcStartMs = 0;
static uint32_t g_lastStatusPrintMs = 0;
static bool g_envFirstRead = true;
static bool g_dhtWaitingAdc = false;
static bool g_ledToggle = false;

// ============================================================================
// 1. I2C Bus Lockup Recovery (9-clock SCL pulse + STOP)
// ============================================================================
static void i2cRecoverBus(int sdaPin, int sclPin, uint32_t freqHz) {
  Wire.end();
  pinMode(sdaPin, INPUT_PULLUP);
  pinMode(sclPin, OUTPUT_OPEN_DRAIN);
  digitalWrite(sclPin, HIGH);
  delayMicroseconds(10);

  for (int pulse = 0; pulse < 9 && digitalRead(sdaPin) == LOW; ++pulse) {
    digitalWrite(sclPin, LOW);
    delayMicroseconds(10);
    digitalWrite(sclPin, HIGH);
    delayMicroseconds(10);
  }

  // Emit manual STOP condition (SDA LOW -> HIGH while SCL HIGH)
  pinMode(sdaPin, OUTPUT_OPEN_DRAIN);
  digitalWrite(sdaPin, LOW);
  delayMicroseconds(10);
  digitalWrite(sclPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(sdaPin, HIGH);
  delayMicroseconds(10);

  Wire.begin(sdaPin, sclPin, freqHz);
  Wire.setTimeOut(20);
}

// ============================================================================
// 2. Non-Blocking Bare-Metal I2C DHT20 Driver with CRC-8 & Auto-Recovery (T01)
// ============================================================================
static bool dht20Init(bool doSoftReset) {
  if (doSoftReset) {
    Wire.beginTransmission(DHT20_I2C_ADDR);
    Wire.write(0xBAu); // DHT20 soft reset
    Wire.endTransmission();
    delay(25);
  }

  Wire.beginTransmission(DHT20_I2C_ADDR);
  Wire.write(0x71u);
  if (Wire.endTransmission() != 0) {
    return false;
  }
  if (Wire.requestFrom((int)DHT20_I2C_ADDR, 1) != 1) {
    return false;
  }
  uint8_t status = Wire.read();
  if ((status & 0x18u) != 0x18u) {
    static const uint8_t initRegs[3] = {0x1Bu, 0x1Cu, 0x1Eu};
    for (uint8_t reg : initRegs) {
      Wire.beginTransmission(DHT20_I2C_ADDR);
      Wire.write(reg);
      Wire.write(0x00u);
      Wire.write(0x00u);
      Wire.endTransmission();
      delay(5);
    }
    delay(10);
  }
  return true;
}

static bool dht20TriggerMeasurement() {
  Wire.beginTransmission(DHT20_I2C_ADDR);
  Wire.write(0xACu);
  Wire.write(0x33u);
  Wire.write(0x00u);
  return (Wire.endTransmission() == 0);
}

static bool dht20ReadResult(float &outTempC, float &outHumiRh) {
  if (Wire.requestFrom((int)DHT20_I2C_ADDR, 7) != 7) {
    return false;
  }
  uint8_t raw[7];
  for (int i = 0; i < 7; ++i) {
    raw[i] = Wire.read();
  }
  // Bit 7 = busy; bits [4:3] = 0x18 calibration enabled
  if ((raw[0] & 0x80u) != 0u || (raw[0] & 0x18u) != 0x18u) {
    return false;
  }
  if (dht20_crc8_compute(raw, 6) != raw[6]) {
    return false;
  }

  uint32_t rawHumi = ((uint32_t)raw[1] << 12) | ((uint32_t)raw[2] << 4) |
                     ((uint32_t)(raw[3] >> 4));
  uint32_t rawTemp = ((uint32_t)(raw[3] & 0x0Fu) << 16) |
                     ((uint32_t)raw[4] << 8) | ((uint32_t)raw[5]);

  float humi = ((float)rawHumi / 1048576.0f) * 100.0f;
  float temp = ((float)rawTemp / 1048576.0f) * 200.0f - 50.0f;
  if (!isfinite(temp) || !isfinite(humi) || temp < -40.0f || temp > 85.0f ||
      humi < 0.0f || humi > 100.0f) {
    return false;
  }

  outTempC = temp;
  outHumiRh = humi;
  return true;
}

// ============================================================================
// 3. ESP-NOW TX Callback (Compatible with Arduino-ESP32 v2.x & v3.x)
// ============================================================================
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
static void onEspNowSent(const wifi_tx_info_t * /*info*/,
                         esp_now_send_status_t status) {
  if (status == ESP_NOW_SEND_SUCCESS) {
    g_txOkCount = g_txOkCount + 1u;
  } else {
    g_txFailCount = g_txFailCount + 1u;
  }
}
#else
static void onEspNowSent(const uint8_t * /*mac*/,
                         esp_now_send_status_t status) {
  if (status == ESP_NOW_SEND_SUCCESS) {
    g_txOkCount = g_txOkCount + 1u;
  } else {
    g_txFailCount = g_txFailCount + 1u;
  }
}
#endif

static void printMacForConfig(const char *label) {
  uint8_t mac[6];
  WiFi.macAddress(mac);
  Serial.printf(
      "[NODE1] [%s] STA MAC: %02X:%02X:%02X:%02X:%02X:%02X -> C array: "
      "{0x%02X,0x%02X,0x%02X,0x%02X,0x%02X,0x%02X}\n",
      label, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], mac[0], mac[1],
      mac[2], mac[3], mac[4], mac[5]);
}

// ============================================================================
// 4. Setup
// ============================================================================
void setup() {
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxBufferSize(1024);
  Serial.setTxTimeoutMs(20);
#endif
  Serial.begin(SERIAL_BAUDRATE);
  Serial.setTimeout(20);
  delay(250);

  Wire.begin(NODE1_I2C_SDA_PIN, NODE1_I2C_SCL_PIN, NODE1_I2C_FREQ_HZ);
  Wire.setTimeOut(20);
  delay(40);
  bool dhtOk = dht20Init(false);
  if (!dhtOk) {
    i2cRecoverBus(NODE1_I2C_SDA_PIN, NODE1_I2C_SCL_PIN, NODE1_I2C_FREQ_HZ);
    dhtOk = dht20Init(true);
  }
  Serial.printf("[NODE1] DHT20 init on GPIO%d/GPIO%d: %s\n", NODE1_I2C_SDA_PIN,
                NODE1_I2C_SCL_PIN, dhtOk ? "OK (0x38)" : "RETRYING");

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(CSI_WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
  esp_wifi_set_ps(WIFI_PS_NONE);
  esp_wifi_set_protocol(WIFI_IF_STA,
                        WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N);

#if ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 1, 0)
  esp_err_t rateErr =
      esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_MCS0_LGI);
  Serial.printf("[NODE1] ESP-NOW PHY rate MCS0_LGI (802.11n OFDM): %s\n",
                rateErr == ESP_OK ? "OK" : "ERR");
#endif

  printMacForConfig("NODE1-TX");

  if (esp_now_init() != ESP_OK) {
    Serial.println("[NODE1] ERROR: esp_now_init() failed!");
    g_espNowReady = false;
    return;
  }
  esp_now_register_send_cb(onEspNowSent);

  esp_now_peer_info_t peerInfo{};
  memcpy(peerInfo.peer_addr, NODE2_RX_MAC_ADDR, 6);
  peerInfo.channel = CSI_WIFI_CHANNEL;
  peerInfo.ifidx = WIFI_IF_STA;
  peerInfo.encrypt = false;
  if (esp_now_add_peer(&peerInfo) != ESP_OK) {
    Serial.println("[NODE1] WARN: Failed to add Node 2 peer MAC");
  }

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 1, 0)
  esp_now_rate_config_t rateCfg{};
  rateCfg.phymode = WIFI_PHY_MODE_HT20;
  rateCfg.rate = WIFI_PHY_RATE_MCS0_LGI;
  rateCfg.ersu = false;
  rateCfg.dcm = false;
  esp_err_t rateErr = esp_now_set_peer_rate_config(NODE2_RX_MAC_ADDR, &rateCfg);
  Serial.printf("[NODE1] ESP-NOW v5 peer rate MCS0_LGI (HT20 OFDM): %s\n",
                rateErr == ESP_OK ? "OK" : "ERR");
#endif

  g_espNowReady = true;
  g_lastTxMs = millis();
  g_lastStatusPrintMs = millis() - NODE1_STATUS_PRINT_MS; // Emit promptly on boot
  Serial.printf("[NODE1] Ready! Channel=%d | Rate=%u Hz | Packet=%zu bytes\n",
                CSI_WIFI_CHANNEL, CSI_SAMPLE_RATE_HZ, sizeof(csi_ping_packet_t));
}

// ============================================================================
// 5. Main Loop: Non-Blocking DHT20 + Drift-Free 20 Hz ESP-NOW + 1 Hz Status
// ============================================================================
void loop() {
  const uint32_t now = millis();

  // (A) Non-blocking DHT20 read (immediate on boot, then every NODE1_ENV_READ_MS)
  if (!g_dhtWaitingAdc &&
      (g_envFirstRead || (uint32_t)(now - g_lastEnvTriggerMs) >= NODE1_ENV_READ_MS)) {
    g_envFirstRead = false;
    g_lastEnvTriggerMs = now;
    if (dht20TriggerMeasurement()) {
      g_dhtWaitingAdc = true;
      g_envAdcStartMs = now;
    } else {
      g_node1Status &= (uint8_t)(~NODE1_STATUS_DHT20_OK);
      g_dhtConsecFail++;
      if (g_dhtConsecFail >= 2u) {
        g_dhtConsecFail = 0;
        i2cRecoverBus(NODE1_I2C_SDA_PIN, NODE1_I2C_SCL_PIN, NODE1_I2C_FREQ_HZ);
        dht20Init(true);
      }
    }
  }

  if (g_dhtWaitingAdc && (uint32_t)(now - g_envAdcStartMs) >= 90u) {
    g_dhtWaitingAdc = false;
    float t = g_lastTempC;
    float h = g_lastHumiRh;
    if (dht20ReadResult(t, h)) {
      g_lastTempC = t;
      g_lastHumiRh = h;
      g_node1Status |= NODE1_STATUS_DHT20_OK;
      g_dhtConsecFail = 0;
    } else {
      g_node1Status &= (uint8_t)(~NODE1_STATUS_DHT20_OK);
      g_dhtConsecFail++;
      if (g_dhtConsecFail >= 2u) {
        g_dhtConsecFail = 0;
        i2cRecoverBus(NODE1_I2C_SDA_PIN, NODE1_I2C_SCL_PIN, NODE1_I2C_FREQ_HZ);
        dht20Init(true);
      }
    }
  }

  // (B) Unconditional 1 Hz status JSON so PC auto-detect finds Node 1 in <1.2s
  if ((uint32_t)(now - g_lastStatusPrintMs) >= NODE1_STATUS_PRINT_MS) {
    g_lastStatusPrintMs = now;
    const bool i2cOk = (g_node1Status & NODE1_STATUS_DHT20_OK) != 0u;
    const uint32_t txFail = g_txFailCount;
    char statusBuf[192];
    int n = snprintf(
        statusBuf, sizeof(statusBuf),
        "{\"Time\":%lu,\"DHT20\":{\"Temperature\":%.2f,\"Humidity\":%.2f,"
        "\"I2C_OK\":%s},\"ESPNOW\":{\"tx_seq\":%lu,\"tx_fail\":%lu,\"ch\":%d}}\n",
        (unsigned long)now, (double)g_lastTempC, (double)g_lastHumiRh,
        i2cOk ? "true" : "false", (unsigned long)g_seqId,
        (unsigned long)txFail, CSI_WIFI_CHANNEL);
    if (n > 0) {
      size_t len = (n < (int)sizeof(statusBuf)) ? (size_t)n : (sizeof(statusBuf) - 1u);
      Serial.write((const uint8_t *)statusBuf, len);
    }
  }

  // (C) Drift-free 20 Hz (50 ms) 24-byte ESP-NOW ping for CSI channel sounding
  constexpr uint32_t txPeriodMs = 1000u / CSI_SAMPLE_RATE_HZ; // 50 ms
  if (g_espNowReady && (uint32_t)(now - g_lastTxMs) >= txPeriodMs) {
    // Advance without cumulative drift, clamping if loop stalled > 200 ms
    if ((uint32_t)(now - g_lastTxMs) > 200u) {
      g_lastTxMs = now;
    } else {
      g_lastTxMs += txPeriodMs;
    }

    csi_ping_packet_t pkt{};
    pkt.magic_header = CSI_PING_MAGIC_HEADER;
    pkt.seq_id = ++g_seqId;
    pkt.tx_time_ms = now;
    pkt.temp_c = g_lastTempC;
    pkt.humi_rh = g_lastHumiRh;
    pkt.tx_status_flag = g_node1Status;
    pkt.reserved_pad[0] = (uint8_t)CSI_WIFI_CHANNEL;
    pkt.crc8_checksum = csi_crc8_compute(reinterpret_cast<const uint8_t *>(&pkt),
                                         sizeof(pkt) - 1u);

    if (esp_now_send(NODE2_RX_MAC_ADDR, reinterpret_cast<const uint8_t *>(&pkt),
                     sizeof(pkt)) != ESP_OK) {
      g_txFailCount = g_txFailCount + 1u;
    }

    // Heartbeat RGB LED blink every 10 packets (0.5 s)
    if ((g_seqId % 10u) == 0u) {
      g_ledToggle = !g_ledToggle;
#ifdef RGB_BUILTIN
      neopixelWrite(NODE1_RGB_LED_PIN, 0, g_ledToggle ? 18 : 0,
                    g_ledToggle ? 36 : 0);
#endif
    }
  }
}
