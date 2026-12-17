/**
 * @file main.cpp (Node 2 - YoloUNO #2: Wi-Fi CSI Receiver, USB Serial Bridge &
 * Hardware Visual Alerts v1.3 - Hardened)
 * @brief Physical OhStem YoloUNO ESP32-S3 wiring:
 *   - I2C1  (GPIO11 SDA / GPIO12 SCL): OhStem LCD 16x2 I2C (addr 0x21, Lab 3 LiquidCrystal_I2C)
 *   - D6-D5 (GPIO9 D6  / GPIO8 D5)   : Traffic Light LED Module (Red/Yellow/Green)
 *   - D4-D3 (GPIO7 D4  / GPIO6 D3)   : SOS / Mute Push Button (Hold 3s = SOS, Tap = Mute/Resync LCD)
 *   - GPIO45 / GPIO48                : Onboard RGB LED + LED_BUILTIN mirror
 */

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <math.h>
#include <string.h>
#include <strings.h>

#if __has_include("../../include/config.h")
#include "../../include/config.h"
#elif __has_include("../include/config.h")
#include "../include/config.h"
#endif
#ifndef CSI_WIFI_CHANNEL
#include "config.example.h"
#endif

#ifndef NODE2_I2C_SDA_PIN
#define NODE2_I2C_SDA_PIN 11
#endif
#ifndef NODE2_I2C_SCL_PIN
#define NODE2_I2C_SCL_PIN 12
#endif
#ifndef NODE2_LCD_I2C_ADDR
#define NODE2_LCD_I2C_ADDR 0x21
#endif
#ifndef NODE2_TL_PIN_D5
#define NODE2_TL_PIN_D5 8
#endif
#ifndef NODE2_TL_PIN_D6
#define NODE2_TL_PIN_D6 9
#endif
#ifndef NODE2_BTN_PIN_D3
#define NODE2_BTN_PIN_D3 6
#endif
#ifndef NODE2_BTN_PIN_D4
#define NODE2_BTN_PIN_D4 7
#endif
#ifndef NODE2_SOS_HOLD_MS
#define NODE2_SOS_HOLD_MS 3000
#endif
#ifndef NODE2_RGB_LED_PIN
#define NODE2_RGB_LED_PIN 45
#endif
#ifndef NODE2_ONBOARD_LED_PIN
#define NODE2_ONBOARD_LED_PIN 48
#endif

#include "LiquidCrystal_I2C.h"
#include "csi_protocol.h"

typedef struct {
  int8_t rssi;
  int8_t iq_raw[CSI_RAW_IQ_BYTES];
} csi_frame_t;

static QueueHandle_t g_csiQueue = nullptr;

// Auto-pair or pinned Node 1 MAC address (cross-core synchronized)
static uint8_t g_targetNode1Mac[6] = {0};
static volatile bool g_targetMacLocked = false;
static bool g_isBroadcastMode = false;

// Latest DHT20 readings & packet stats received from Node 1 (written on Core 0)
static volatile float g_tempC = 27.5f;
static volatile float g_humiRh = 65.0f;
static volatile uint32_t g_lastSeqId = 0;
static volatile uint32_t g_rxPackets = 0;
static volatile uint32_t g_missedPackets = 0;
static volatile uint32_t g_lastRxMs = 0;
static volatile uint32_t g_csiFrames = 0;
static volatile uint32_t g_csiCbAny = 0;
static volatile int g_csiLastLen = 0;

// Visual alert, AI state & debounced SOS button state
static bool g_alarmActive = false;
static bool g_sosTriggered = false;
static int g_btnD3Idle = HIGH;
static int g_btnD4Idle = HIGH;
static bool g_btnDebouncedPressed = false;
static bool g_btnLastRaw = false;
static uint32_t g_btnRawChangeMs = 0;
static uint32_t g_btnPressStart = 0;
static bool g_sosFiredThisPress = false;
static uint32_t g_sosMuteLockUntilMs = 0;

static uint32_t g_lastDiagMs = 0;
static uint32_t g_lastHbMs = 0;
static uint32_t g_lastCsiMs = 0;
static bool g_forceStateEmit = false;

static char g_aiState[24] = "WAIT_N1";
static LiquidCrystal_I2C g_lcd(NODE2_LCD_I2C_ADDR, 16, 2);
static uint8_t g_lcdAddr = 0;
static bool g_lcdBacklightOn = true;
static char g_lcdLine0Cache[17] = "";
static char g_lcdLine1Cache[17] = "";
static uint32_t g_lastLcdRefreshMs = 0;
static uint32_t g_lastLcdRecoveryMs = 0;
static uint32_t g_lastBlinkMs = 0;

static constexpr uint32_t NODE2_I2C_FREQ_HZ = 50000u;

static bool isAllFF(const uint8_t mac[6]) {
  for (int i = 0; i < 6; ++i) {
    if (mac[i] != 0xFFu)
      return false;
  }
  return true;
}

// Dual-core safe online check: ALWAYS read g_lastRxMs BEFORE millis()
static bool checkNode1Online(uint32_t &outNow, uint32_t &outLastRx) {
  const uint32_t rxCount = g_rxPackets;
  outLastRx = g_lastRxMs;
  outNow = millis();
  if (rxCount == 0u)
    return false;
  return ((int32_t)(outNow - outLastRx) <= 3000);
}

// ============================================================================
// 1. I2C Bus Lockup Recovery (9-clock SCL pulse + STOP)
// ============================================================================
static void i2cRecoverBus() {
  Wire.end();
  pinMode(NODE2_I2C_SDA_PIN, INPUT_PULLUP);
  pinMode(NODE2_I2C_SCL_PIN, OUTPUT_OPEN_DRAIN);
  digitalWrite(NODE2_I2C_SCL_PIN, HIGH);
  delayMicroseconds(10);

  for (int pulse = 0; pulse < 9 && digitalRead(NODE2_I2C_SDA_PIN) == LOW;
       ++pulse) {
    digitalWrite(NODE2_I2C_SCL_PIN, LOW);
    delayMicroseconds(10);
    digitalWrite(NODE2_I2C_SCL_PIN, HIGH);
    delayMicroseconds(10);
  }

  pinMode(NODE2_I2C_SDA_PIN, OUTPUT_OPEN_DRAIN);
  digitalWrite(NODE2_I2C_SDA_PIN, LOW);
  delayMicroseconds(10);
  digitalWrite(NODE2_I2C_SCL_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(NODE2_I2C_SDA_PIN, HIGH);
  delayMicroseconds(10);

  Wire.begin(NODE2_I2C_SDA_PIN, NODE2_I2C_SCL_PIN, NODE2_I2C_FREQ_HZ);
  Wire.setTimeOut(20);
}

// ============================================================================
// 2. OhStem LCD 16x2 I2C Driver (Lab 3 LiquidCrystal_I2C @ 50 kHz)
// ============================================================================
static bool i2cProbe(uint8_t addr) {
  Wire.beginTransmission(addr);
  uint8_t err = Wire.endTransmission();
  if (err == 5u) {
    i2cRecoverBus();
    Wire.beginTransmission(addr);
    err = Wire.endTransmission();
  }
  return (err == 0u);
}

static bool lcdInitAuto() {
  const uint8_t candidates[3] = {(uint8_t)NODE2_LCD_I2C_ADDR, 0x27u, 0x3Fu};
  g_lcdAddr = 0;
  for (int i = 0; i < 3; ++i) {
    if (i2cProbe(candidates[i])) {
      g_lcdAddr = candidates[i];
      break;
    }
  }
  if (g_lcdAddr == 0)
    return false;

  g_lcd.setAddr(g_lcdAddr);
  g_lcd.clearErrorCount();
  g_lcd.init();
  g_lcd.backlight();
  g_lcdBacklightOn = true;
  g_lcdLine0Cache[0] = '\0';
  g_lcdLine1Cache[0] = '\0';
  g_lastLcdRecoveryMs = millis();
  return (g_lcd.getErrorCount() == 0u);
}

static void lcdWriteLineIfChanged(uint8_t row, const char *text) {
  const uint32_t now = millis();
  if (g_lcdAddr == 0) {
    // Allow hot-plug recovery at most once every 5s
    if ((uint32_t)(now - g_lastLcdRecoveryMs) >= 5000u) {
      g_lastLcdRecoveryMs = now;
      if (!lcdInitAuto())
        return;
    } else {
      return;
    }
  }

  // Throttled auto-recovery on I2C errors (at most once every 3s)
  if (g_lcd.getErrorCount() > 0u) {
    if ((uint32_t)(now - g_lastLcdRecoveryMs) >= 3000u) {
      g_lastLcdRecoveryMs = now;
      if (g_lcd.getLastError() == 5u) {
        i2cRecoverBus();
      }
      g_lcd.clearErrorCount();
      g_lcd.init();
      if (g_lcdBacklightOn)
        g_lcd.backlight();
      else
        g_lcd.noBacklight();
      g_lcdLine0Cache[0] = '\0';
      g_lcdLine1Cache[0] = '\0';
    } else {
      return;
    }
  }

  char padded[17];
  size_t len = strlen(text);
  for (size_t i = 0; i < 16; ++i) {
    padded[i] = (i < len) ? text[i] : ' ';
  }
  padded[16] = '\0';

  char *cache = (row == 0) ? g_lcdLine0Cache : g_lcdLine1Cache;
  if (strcmp(cache, padded) == 0)
    return;

  g_lcd.setCursor(0, row);
  g_lcd.print(padded);
  if (g_lcd.getErrorCount() == 0u) {
    memcpy(cache, padded, 17);
  }
}

// ============================================================================
// 3. Cached Traffic Light (2-Bit Grove D6-D5) + Cached Onboard RGB LED
// ============================================================================
enum TrafficColor { TL_OFF = 0, TL_GREEN = 1, TL_YELLOW = 2, TL_RED = 3 };

static void setTrafficLight(TrafficColor color) {
  static int s_lastColor = -1;
  if ((int)color == s_lastColor)
    return;
  s_lastColor = (int)color;

  bool d5 = LOW;
  bool d6 = LOW;
  switch (color) {
  case TL_GREEN:
    d5 = HIGH;
    d6 = LOW;
    break;
  case TL_YELLOW:
    d5 = LOW;
    d6 = HIGH;
    break;
  case TL_RED:
    d5 = HIGH;
    d6 = HIGH;
    break;
  case TL_OFF:
  default:
    break;
  }
  digitalWrite(NODE2_TL_PIN_D5, d5);
  digitalWrite(NODE2_TL_PIN_D6, d6);
}

static void setNode2Rgb(uint8_t r, uint8_t g, uint8_t b) {
  static int s_r = -1, s_g = -1, s_b = -1;
  if ((int)r == s_r && (int)g == s_g && (int)b == s_b)
    return;
  s_r = r;
  s_g = g;
  s_b = b;
#ifdef RGB_BUILTIN
  neopixelWrite(NODE2_RGB_LED_PIN, r, g, b);
#else
  (void)r;
  (void)g;
  (void)b;
#endif
}

static void applyAlarmBlinkOutputs(bool on) {
  setTrafficLight(on ? TL_RED : TL_OFF);
  digitalWrite(NODE2_ONBOARD_LED_PIN, on ? HIGH : LOW);
  setNode2Rgb(on ? 80 : 0, 0, 0);
  if (g_lcdAddr != 0) {
    if (on)
      g_lcd.backlight();
    else
      g_lcd.noBacklight();
  }
}

static void updateVisualOutputs(bool forceNow) {
  uint32_t now = 0, lastRx = 0;
  const bool node1Online = checkNode1Online(now, lastRx);

  // 1. Traffic Light & Onboard LED/RGB
  if (g_alarmActive || g_sosTriggered) {
    if ((uint32_t)(now - g_lastBlinkMs) >= 350u) {
      g_lastBlinkMs = now;
      g_lcdBacklightOn = !g_lcdBacklightOn;
      applyAlarmBlinkOutputs(g_lcdBacklightOn);
    }
  } else {
    if (!g_lcdBacklightOn && g_lcdAddr != 0) {
      g_lcdBacklightOn = true;
      g_lcd.backlight();
    }
    digitalWrite(NODE2_ONBOARD_LED_PIN, LOW);
    if (!node1Online) {
      setTrafficLight(TL_YELLOW);
      setNode2Rgb(0, 20, 60);
    } else if (strcmp(g_aiState, "WALKING") == 0) {
      setTrafficLight(TL_YELLOW);
      setNode2Rgb(55, 35, 0);
    } else {
      setTrafficLight(TL_GREEN);
      setNode2Rgb(0, 35, 0);
    }
  }

  // 2. LCD 16x2 text (throttled to ~2.5 Hz unless forced)
  if (!forceNow && (uint32_t)(now - g_lastLcdRefreshMs) < 400u)
    return;
  g_lastLcdRefreshMs = now;

  char line0[17];
  char line1[17];
  const float tNow = g_tempC;
  const float hNow = g_humiRh;

  if (g_sosTriggered) {
    snprintf(line0, sizeof(line0), "!! SOS ALERT !! ");
    snprintf(line1, sizeof(line1), "TAP BTN TO MUTE ");
  } else if (g_alarmActive || strcmp(g_aiState, "FALL") == 0) {
    snprintf(line0, sizeof(line0), "!! FALL ALERT !!");
    snprintf(line1, sizeof(line1), "CHECK ROOM NOW! ");
  } else if (!node1Online) {
    if (g_rxPackets == 0u) {
      snprintf(line0, sizeof(line0), "NODE2 READY Ch%d ", CSI_WIFI_CHANNEL);
      snprintf(line1, sizeof(line1), "WAIT NODE1 CSI..");
    } else {
      snprintf(line0, sizeof(line0), "NODE1 OFFLINE!  ");
      snprintf(line1, sizeof(line1), "WAIT RECONNECT..");
    }
  } else if (strcmp(g_aiState, "WALKING") == 0) {
    snprintf(line0, sizeof(line0), "STATE: WALKING  ");
    snprintf(line1, sizeof(line1), "T:%.1fC H:%.0f%%", (double)tNow,
             (double)hNow);
  } else {
    snprintf(line0, sizeof(line0), "STATE: SAFE     ");
    snprintf(line1, sizeof(line1), "T:%.1fC H:%.0f%%", (double)tNow,
             (double)hNow);
  }

  lcdWriteLineIfChanged(0, line0);
  lcdWriteLineIfChanged(1, line1);
}

static void setAlarmHardware(bool active) {
  const bool wasAlarm = (g_alarmActive || g_sosTriggered);
  g_alarmActive = active;
  if (active) {
    if (!wasAlarm) {
      // Start alarm visibly ON immediately (never dark for the first 350 ms!)
      g_lcdBacklightOn = true;
      g_lastBlinkMs = millis();
      applyAlarmBlinkOutputs(true);
    }
  } else {
    g_sosTriggered = false;
    if (strcmp(g_aiState, "FALL") == 0) {
      snprintf(g_aiState, sizeof(g_aiState), "SAFE");
    }
    g_lcdBacklightOn = true;
    if (g_lcdAddr != 0)
      g_lcd.backlight();
    g_forceStateEmit = true;
  }
  updateVisualOutputs(true);
}

// ============================================================================
// 4. ESP-NOW Receive Handler (Auto-Pair + Hot-Swap Unlock on >5s Dropout)
// ============================================================================
static void handleEspNowPacket(const uint8_t *mac, const uint8_t *incomingData,
                               int len) {
  if (!mac || !incomingData || len < (int)sizeof(csi_ping_packet_t))
    return;

  csi_ping_packet_t pkt{};
  memcpy(&pkt, incomingData, sizeof(pkt));
  if (pkt.magic_header != CSI_PING_MAGIC_HEADER)
    return;

  if (csi_crc8_compute(reinterpret_cast<const uint8_t *>(&pkt),
                       sizeof(pkt) - 1u) != pkt.crc8_checksum) {
    return;
  }

  const uint32_t now = millis();
  const bool wasOffline =
      (g_rxPackets > 0u) && ((int32_t)(now - g_lastRxMs) > 3000);

  if (!g_targetMacLocked) {
    if (g_isBroadcastMode) {
      memcpy(g_targetNode1Mac, mac, 6);
      __sync_synchronize();
      g_targetMacLocked = true;
    }
  } else if (memcmp(mac, g_targetNode1Mac, 6) != 0) {
    // Allow hot-swapping to a different Node 1 board if old Node 1 is offline >5s
    if (g_isBroadcastMode && ((int32_t)(now - g_lastRxMs) > 5000)) {
      g_targetMacLocked = false;
      __sync_synchronize();
      memcpy(g_targetNode1Mac, mac, 6);
      g_lastSeqId = 0;
      __sync_synchronize();
      g_targetMacLocked = true;
    } else {
      return;
    }
  }

  if (!wasOffline && g_lastSeqId > 0u && pkt.seq_id > g_lastSeqId + 1u) {
    g_missedPackets = g_missedPackets + (pkt.seq_id - g_lastSeqId - 1u);
  }
  g_lastSeqId = pkt.seq_id;
  g_rxPackets = g_rxPackets + 1u;
  if (isfinite(pkt.temp_c) && pkt.temp_c >= -40.0f && pkt.temp_c <= 85.0f) {
    g_tempC = pkt.temp_c;
  }
  if (isfinite(pkt.humi_rh) && pkt.humi_rh >= 0.0f && pkt.humi_rh <= 100.0f) {
    g_humiRh = pkt.humi_rh;
  }
  g_lastRxMs = now;
}

#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
static void onEspNowDataRecv(const esp_now_recv_info_t *info,
                             const uint8_t *incomingData, int len) {
  if (!info)
    return;
  handleEspNowPacket(info->src_addr, incomingData, len);
}
#else
static void onEspNowDataRecv(const uint8_t *mac, const uint8_t *incomingData,
                             int len) {
  handleEspNowPacket(mac, incomingData, len);
}
#endif

// ============================================================================
// 5. Wi-Fi PHY CSI Callback (Extracts 128 raw LLTF I/Q bytes from Node 1)
// ============================================================================
static void IRAM_ATTR wifi_csi_rx_cb(void * /*ctx*/, wifi_csi_info_t *info) {
  g_csiCbAny = g_csiCbAny + 1u;
  if (!info || !info->buf || !g_csiQueue)
    return;
  if (!g_targetMacLocked)
    return;
  if (memcmp(info->mac, g_targetNode1Mac, 6) != 0)
    return;
  g_csiLastLen = info->len;
  if (info->len < (int)CSI_RAW_IQ_BYTES)
    return;

  csi_frame_t frame{};
  frame.rssi = info->rx_ctrl.rssi;
  memcpy(frame.iq_raw, info->buf, CSI_RAW_IQ_BYTES);
  g_csiFrames = g_csiFrames + 1u;

  BaseType_t hpTaskWoken = pdFALSE;
  xQueueOverwriteFromISR(g_csiQueue, &frame, &hpTaskWoken);
  if (hpTaskWoken == pdTRUE) {
    portYIELD_FROM_ISR();
  }
}

// ============================================================================
// 6. Debounced SOS / Mute Button on Grove D4-D3 (35ms Debounce + 600ms Lockout)
// ============================================================================
static void pollSosButton() {
  const uint32_t now = millis();
  const bool rawPressed = (digitalRead(NODE2_BTN_PIN_D3) != g_btnD3Idle) ||
                          (digitalRead(NODE2_BTN_PIN_D4) != g_btnD4Idle);

  if (rawPressed != g_btnLastRaw) {
    g_btnLastRaw = rawPressed;
    g_btnRawChangeMs = now;
  }
  if ((uint32_t)(now - g_btnRawChangeMs) < 35u) {
    return; // Wait for mechanical bounce to settle
  }

  if (rawPressed && !g_btnDebouncedPressed) {
    g_btnDebouncedPressed = true;
    g_btnPressStart = now;
    g_sosFiredThisPress = false;
  } else if (rawPressed && g_btnDebouncedPressed) {
    if (!g_sosFiredThisPress &&
        (uint32_t)(now - g_btnPressStart) >= NODE2_SOS_HOLD_MS) {
      g_sosFiredThisPress = true;
      g_sosTriggered = true;
      g_forceStateEmit = true;
      setAlarmHardware(true);
    }
  } else if (!rawPressed && g_btnDebouncedPressed) {
    const uint32_t heldMs = (uint32_t)(now - g_btnPressStart);
    g_btnDebouncedPressed = false;
    if (g_sosFiredThisPress) {
      // Lock out mute bounce for 600 ms after releasing an SOS hold
      g_sosMuteLockUntilMs = now + 600u;
    } else if (heldMs >= 40u && heldMs < NODE2_SOS_HOLD_MS &&
               (int32_t)(now - g_sosMuteLockUntilMs) >= 0) {
      if (g_alarmActive || g_sosTriggered) {
        setAlarmHardware(false);
      } else {
        // Short tap while already safe -> re-sync LCD cleanly (cable wiggle)
        lcdInitAuto();
        updateVisualOutputs(true);
      }
    }
  }
}

// ============================================================================
// 7. Non-Blocking Serial Downlink RPC Receiver (Zero 1000ms Timeout Stall!)
// ============================================================================
static void scanI2cBus() {
  Serial.printf("[I2C_SCAN] SDA=%d SCL=%d addrs=[", NODE2_I2C_SDA_PIN,
                NODE2_I2C_SCL_PIN);
  int found = 0;
  int consecTimeouts = 0;
  for (uint8_t addr = 0x08u; addr <= 0x77u; ++addr) {
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission();
    if (err == 0u) {
      Serial.printf("%s0x%02X", found > 0 ? "," : "", addr);
      found++;
      consecTimeouts = 0;
    } else if (err == 5u) {
      consecTimeouts++;
      if (consecTimeouts >= 2) {
        i2cRecoverBus();
        Serial.print("BUS_RECOVERED");
        break;
      }
    } else {
      consecTimeouts = 0;
    }
  }
  Serial.printf("] count=%d lcd=0x%02X i2c_errs=%lu btn_idle=(D3:%d,D4:%d)\n",
                found, (unsigned)g_lcdAddr, (unsigned long)g_lcd.getErrorCount(),
                g_btnD3Idle, g_btnD4Idle);
}

static void handleSerialRpcLine(const char *cmd) {
  if (strncmp(cmd, "RPC:ALARM:", 10) == 0) {
    const char *arg = cmd + 10;
    const bool on = (strcmp(arg, "1") == 0) || (strcasecmp(arg, "ON") == 0) ||
                    (strcasecmp(arg, "TRUE") == 0);
    setAlarmHardware(on);
  } else if (strncmp(cmd, "RPC:STATE:", 10) == 0) {
    snprintf(g_aiState, sizeof(g_aiState), "%.23s", cmd + 10);
    updateVisualOutputs(true);
  } else if (strcmp(cmd, "RPC:I2CSCAN") == 0) {
    scanI2cBus();
  } else if (strcmp(cmd, "RPC:LCDINIT") == 0) {
    bool ok = lcdInitAuto();
    updateVisualOutputs(true);
    Serial.printf("[LCD] Re-init addr=0x%02X ok=%s errs=%lu\n",
                  (unsigned)g_lcdAddr, ok ? "YES" : "NO",
                  (unsigned long)g_lcd.getErrorCount());
  }
}

static void pollSerialCommands() {
  static char s_rxBuf[96];
  static size_t s_rxLen = 0;

  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c < 0)
      break;
    if (c == '\r')
      continue;
    if (c == '\n') {
      s_rxBuf[s_rxLen] = '\0';
      if (s_rxLen > 0) {
        handleSerialRpcLine(s_rxBuf);
      }
      s_rxLen = 0;
    } else if (s_rxLen + 1 < sizeof(s_rxBuf)) {
      s_rxBuf[s_rxLen++] = (char)c;
    } else {
      // Discard malformed overly-long line safely
      s_rxLen = 0;
    }
  }
}

static void printMacForConfig(const char *label) {
  uint8_t mac[6];
  WiFi.macAddress(mac);
  Serial.printf(
      "[NODE2] [%s] STA MAC: %02X:%02X:%02X:%02X:%02X:%02X -> C array: "
      "{0x%02X,0x%02X,0x%02X,0x%02X,0x%02X,0x%02X}\n",
      label, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], mac[0], mac[1],
      mac[2], mac[3], mac[4], mac[5]);
}

// ============================================================================
// 8. Setup
// ============================================================================
void setup() {
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxBufferSize(1024);
  Serial.setTxTimeoutMs(20);
#endif
  Serial.begin(SERIAL_BAUDRATE);
  Serial.setTimeout(20);
  delay(250);

  // Configure Traffic Light (D5=GPIO8, D6=GPIO9) & Onboard LED (GPIO48)
  pinMode(NODE2_TL_PIN_D5, OUTPUT);
  pinMode(NODE2_TL_PIN_D6, OUTPUT);
  pinMode(NODE2_ONBOARD_LED_PIN, OUTPUT);
  setTrafficLight(TL_OFF);

  // Configure Push Button (D3=GPIO6, D4=GPIO7) with 5-sample majority-vote idle polarity
  pinMode(NODE2_BTN_PIN_D3, INPUT_PULLUP);
  pinMode(NODE2_BTN_PIN_D4, INPUT_PULLUP);
  int d3High = 0, d4High = 0;
  for (int i = 0; i < 5; ++i) {
    delay(10);
    if (digitalRead(NODE2_BTN_PIN_D3) == HIGH)
      d3High++;
    if (digitalRead(NODE2_BTN_PIN_D4) == HIGH)
      d4High++;
  }
  g_btnD3Idle = (d3High >= 3) ? HIGH : LOW;
  g_btnD4Idle = (d4High >= 3) ? HIGH : LOW;

  g_isBroadcastMode = isAllFF(NODE1_TX_MAC_ADDR);
  if (!g_isBroadcastMode) {
    memcpy(g_targetNode1Mac, NODE1_TX_MAC_ADDR, 6);
    g_targetMacLocked = true;
  }

  g_csiQueue = xQueueCreate(1, sizeof(csi_frame_t));

  // Wi-Fi RF init BEFORE LCD init so RF current surge never browns out HD44780
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(CSI_WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_ps(WIFI_PS_NONE);
  esp_wifi_set_protocol(WIFI_IF_STA,
                        WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N);

  wifi_csi_config_t csiCfg{};
  csiCfg.lltf_en = true;
  csiCfg.htltf_en = false;
  csiCfg.stbc_htltf2_en = false;
  csiCfg.ltf_merge_en = false;
  csiCfg.channel_filter_en = false;
  csiCfg.manu_scale = false;
  csiCfg.shift = 0;

  esp_wifi_set_csi_config(&csiCfg);
  esp_wifi_set_csi_rx_cb(&wifi_csi_rx_cb, nullptr);
  esp_wifi_set_csi(true);

  if (esp_now_init() != ESP_OK) {
    Serial.println("[NODE2] ERROR: esp_now_init() failed!");
  } else {
    esp_now_register_recv_cb(onEspNowDataRecv);
  }

  // Initialize OhStem LCD 16x2 I2C (50 kHz, 20ms timeout) after Wi-Fi RF settles
  delay(80);
  Wire.begin(NODE2_I2C_SDA_PIN, NODE2_I2C_SCL_PIN, NODE2_I2C_FREQ_HZ);
  Wire.setTimeOut(20);
  bool lcdOk = lcdInitAuto();
  setAlarmHardware(false);

  printMacForConfig("NODE2-RX");
  Serial.printf("[NODE2] Ready! Ch=%d | LCD=0x%02X(%s,errs=%lu) | "
                "TL=D5(G%d)/D6(G%d) | BTN=D3(G%d)/D4(G%d)\n",
                CSI_WIFI_CHANNEL, (unsigned)g_lcdAddr, lcdOk ? "OK" : "NONE",
                (unsigned long)g_lcd.getErrorCount(), NODE2_TL_PIN_D5,
                NODE2_TL_PIN_D6, NODE2_BTN_PIN_D3, NODE2_BTN_PIN_D4);
}

// ============================================================================
// 9. Main Loop: Poll SOS + Serial RPC + Update LCD/TL + Single-Buffer JSONL
// ============================================================================
void loop() {
  pollSosButton();
  pollSerialCommands();
  updateVisualOutputs(false);

  uint32_t now = 0, lastRx = 0;
  const bool node1Online = checkNode1Online(now, lastRx);

  const bool waitedLong = (g_rxPackets == 0u)
                              ? (now > 5000u)
                              : ((int32_t)(now - lastRx) > 5000);
  if (waitedLong && (uint32_t)(now - g_lastDiagMs) > 5000u) {
    g_lastDiagMs = now;
    Serial.printf("[NODE2] Waiting for Node 1 ESP-NOW packets on Ch %d "
                  "(rx=%lu, csi_any=%lu)...\n",
                  CSI_WIFI_CHANNEL, (unsigned long)g_rxPackets,
                  (unsigned long)g_csiCbAny);
  } else if (g_rxPackets > 0u && g_csiFrames == 0u &&
             (uint32_t)(now - g_lastDiagMs) > 3000u) {
    g_lastDiagMs = now;
    Serial.printf(
        "[NODE2-DIAG] ESP-NOW rx=%lu (locked %02X:%02X:%02X:%02X:%02X:%02X) | "
        "csi_any=%lu | last_len=%d\n",
        (unsigned long)g_rxPackets, g_targetNode1Mac[0], g_targetNode1Mac[1],
        g_targetNode1Mac[2], g_targetNode1Mac[3], g_targetNode1Mac[4],
        g_targetNode1Mac[5], (unsigned long)g_csiCbAny, (int)g_csiLastLen);
  }

  csi_frame_t frame;
  if (g_csiQueue && xQueueReceive(g_csiQueue, &frame, pdMS_TO_TICKS(10)) == pdTRUE) {
    g_forceStateEmit = false;
    g_lastCsiMs = now;

    float amps52[CSI_ACTIVE_SUBCARRIERS];
    csi_iq_to_amplitudes_52(frame.iq_raw, amps52);

    // Atomic snapshot of packet stats & DHT20 values
    const uint32_t rxSnap = g_rxPackets;
    const uint32_t missedSnap = g_missedPackets;
    const float tempSnap = g_tempC;
    const float humiSnap = g_humiRh;
    const uint32_t totalExpected = rxSnap + missedSnap;
    const float lossPct =
        (totalExpected > 0u)
            ? (100.0f * (float)missedSnap / (float)totalExpected)
            : 0.0f;

    // Single stack-allocated JSONL frame -> 1 USB CDC transfer (no 53x printf!)
    char lineBuf[540];
    int pos = snprintf(
        lineBuf, sizeof(lineBuf),
        "{\"ts_ms\":%lu,\"node1_online\":%s,\"temp_c\":%.2f,\"humi_rh\":%.2f,"
        "\"alarm_active\":%s,\"sos\":%s,\"rssi\":%d,"
        "\"rx_packets\":%lu,\"pkt_loss_pct\":%.2f,\"amps_52\":[",
        (unsigned long)now, node1Online ? "true" : "false", (double)tempSnap,
        (double)humiSnap, g_alarmActive ? "true" : "false",
        g_sosTriggered ? "true" : "false", (int)frame.rssi,
        (unsigned long)rxSnap, (double)lossPct);
    for (size_t k = 0; k < CSI_ACTIVE_SUBCARRIERS && pos > 0 &&
                       pos < (int)sizeof(lineBuf) - 12;
         ++k) {
      int w = snprintf(lineBuf + pos, sizeof(lineBuf) - (size_t)pos,
                       (k + 1u < CSI_ACTIVE_SUBCARRIERS) ? "%.1f," : "%.1f]}\n",
                       (double)amps52[k]);
      if (w > 0)
        pos += w;
    }
    if (pos > 0) {
      size_t len = (pos < (int)sizeof(lineBuf)) ? (size_t)pos
                                                : (sizeof(lineBuf) - 1u);
      Serial.write((const uint8_t *)lineBuf, len);
    }
  } else {
    // Emit heartbeat / instant SOS / instant local Mute whenever Node 1 is offline OR CSI stalled
    const bool needHb =
        (!node1Online && (g_forceStateEmit || (uint32_t)(now - g_lastHbMs) >= 1000u)) ||
        (g_forceStateEmit && (uint32_t)(now - g_lastCsiMs) >= 250u) ||
        (node1Online && (uint32_t)(now - g_lastCsiMs) >= 3000u &&
         (uint32_t)(now - g_lastHbMs) >= 1000u);
    if (needHb) {
      g_lastHbMs = now;
      g_forceStateEmit = false;
      const uint32_t rxSnap = g_rxPackets;
      char hbBuf[256];
      int n = snprintf(
          hbBuf, sizeof(hbBuf),
          "{\"ts_ms\":%lu,\"heartbeat\":true,\"node1_online\":%s,"
          "\"temp_c\":%.2f,\"humi_rh\":%.2f,\"alarm_active\":%s,\"sos\":%s,"
          "\"rx_packets\":%lu,\"pkt_loss_pct\":100.00}\n",
          (unsigned long)now, node1Online ? "true" : "false", (double)g_tempC,
          (double)g_humiRh, g_alarmActive ? "true" : "false",
          g_sosTriggered ? "true" : "false", (unsigned long)rxSnap);
      if (n > 0) {
        size_t len = (n < (int)sizeof(hbBuf)) ? (size_t)n : (sizeof(hbBuf) - 1u);
        Serial.write((const uint8_t *)hbBuf, len);
      }
    }
  }
}
