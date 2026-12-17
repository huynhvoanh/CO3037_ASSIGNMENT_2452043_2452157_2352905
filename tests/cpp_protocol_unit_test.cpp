#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "csi_protocol.h"

int main() {
  // 1. Verify exact 24-byte packed binary struct size (`T06`)
  assert(sizeof(csi_ping_packet_t) == 24);

  // 2. Verify ESP-NOW CRC-8 reference vector ("123456789" -> 0xF4, poly 0x07, init 0x00)
  const uint8_t std_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  assert(csi_crc8_compute(std_vec, 9) == 0xF4u);

  // 3. Verify packet CRC-8 stability & 1-bit corruption rejection
  csi_ping_packet_t pkt{};
  pkt.magic_header = CSI_PING_MAGIC_HEADER;
  pkt.seq_id = 42u;
  pkt.tx_time_ms = 123456u;
  pkt.temp_c = 28.45f;
  pkt.humi_rh = 64.20f;
  pkt.tx_status_flag = NODE1_STATUS_DHT20_OK;
  pkt.crc8_checksum = csi_crc8_compute(reinterpret_cast<const uint8_t *>(&pkt),
                                       sizeof(pkt) - 1u);

  assert(csi_crc8_compute(reinterpret_cast<const uint8_t *>(&pkt),
                          sizeof(pkt) - 1u) == pkt.crc8_checksum);
  pkt.seq_id ^= 1u;
  assert(csi_crc8_compute(reinterpret_cast<const uint8_t *>(&pkt),
                          sizeof(pkt) - 1u) != pkt.crc8_checksum);

  // 4. Verify DHT20 CRC-8 (poly 0x31, init 0xFF) against exact known vectors
  assert(dht20_crc8_compute(std_vec, 9) == 0xF7u);
  const uint8_t sample_dht[6] = {0x1C, 0x99, 0x33, 0x65, 0xAB, 0x10};
  const uint8_t dht_crc = dht20_crc8_compute(sample_dht, 6);
  assert(dht_crc == 0xECu);
  uint8_t corrupted_dht[6];
  std::memcpy(corrupted_dht, sample_dht, 6);
  corrupted_dht[2] ^= 0x04u;
  assert(dht20_crc8_compute(corrupted_dht, 6) != dht_crc);

  // 5. Verify 52-subcarrier amplitude extraction including negative int8_t & guard/DC rejection
  int8_t raw_iq[CSI_RAW_IQ_BYTES];
  std::memset(raw_iq, 0, sizeof(raw_iq));
  // Fill guard bands [0..5], DC [32], and [59..63] with loud values -> must be ignored!
  for (size_t sc = 0; sc < 64; ++sc) {
    raw_iq[2u * sc] = 99;
    raw_iq[2u * sc + 1u] = 99;
  }
  // Fill active subcarriers with exact (3, 4) -> 5.0, and test negative (-128, -128) on first active SC
  for (size_t i = 0; i < CSI_ACTIVE_SUBCARRIERS; ++i) {
    const size_t sc = CSI_ACTIVE_SC_INDICES[i];
    raw_iq[2u * sc] = (i == 0) ? -128 : 3;
    raw_iq[2u * sc + 1u] = (i == 0) ? -128 : -4;
  }
  float amps[CSI_ACTIVE_SUBCARRIERS];
  csi_iq_to_amplitudes_52(raw_iq, amps);

  assert(std::fabs(amps[0] - std::sqrt(128.0f * 128.0f * 2.0f)) < 1e-3f);
  for (size_t i = 1; i < CSI_ACTIVE_SUBCARRIERS; ++i) {
    assert(std::fabs(amps[i] - 5.0f) < 1e-4f);
  }

  std::printf("[CPP_PROTOCOL_TEST_OK] pkt_bytes=%zu active_sc=%u rate_hz=%u\n",
              sizeof(csi_ping_packet_t), CSI_ACTIVE_SUBCARRIERS,
              CSI_SAMPLE_RATE_HZ);
  return 0;
}
