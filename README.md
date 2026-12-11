# Smart Indoor Fall Detection & Room Monitoring System (Wi-Fi CSI & CoreIOT)

**Lightweight Camera-Free Fall Detection & Environmental Monitoring using 20 Hz Wi-Fi CSI, I2C DHT20, 4-Stage Denoised Pure-CPU Random Forest AI & CoreIOT**

- **Course:** Internet of Things (IoT) — Semester HK261 (Academic Year 2026–2027)
- **Institution:** Faculty of Computer Science & Engineering — Ho Chi Minh City University of Technology (HCMUT)
- **Instructor:** Dr. Nguyen Hoa Hung (`nguyenhoahung@hcmut.edu.vn`)
- **Team Roles (3 Members — Streamlined Architecture):**
  1. **Member 1 — Le Ngoc Uy Phong (`2352905`)** (Hardware & Embedded Firmware): Wire I2C `DHT20` (`0x38`) on Node 1 (`T01`), wire OhStem LCD 16x2 I2C (`0x21`) + Traffic Light (`D6–D5`) + SOS/Mute Button (`D4–D3`) on Node 2, implement 20 Hz 802.11n OFDM `ESP-NOW` transmission (`T06`) and `115200 bps` USB Serial streaming.
  2. **Member 2 — Huynh Vo Quynh Anh (`2452043`)** (Data & Pure-CPU Python AI): Record 52 Wi-Fi CSI subcarrier amplitudes to CSV (`T05`), apply 4-stage pure-CPU denoising (`Active SC Mask + AGC Stabilizer + Hampel + Zero-Phase LPF`) + 20 scale-invariant features, and train a lightweight **Random Forest (`scikit-learn` CPU)** classifier (`T09`).
  3. **Member 3 — Tran Thi Binh (`2452157`)** (Local Gateway & CoreIOT Cloud): Build the Python Local IoT Gateway (`T08`), zero-flicker Streamlit dashboard & alert history assistant (`T10`, `N01`), CoreIOT MQTT Gateway sync (`T15`), Dashboard (`T11`), RuleChain (`T12`), and Telegram alerts (`T13`).

---

## 1. Course Technology Score Mapping (10.5 → 8.0/8.0 Table A + 1.0/1.0 Table B)

| Code | Technology Component | Points | Source Files / Evidence |
|---|---|---:|---|
| **T01** | I2C Temperature & Humidity Sensor (`DHT20`, `0x38`) on Node 1 | 0.5 | `firmware/node1_tx_env/src/main.cpp` |
| **T06** | 20 Hz `ESP-NOW` OFDM Wireless Link between Node 1 and Node 2 | 1.5 | `firmware/include/csi_protocol.h`, `node1_tx_env`, `node2_rx_csi` |
| **T05** | Labeled CSV Data Collection & Room Calibrator (Serial / Simulator) | 1.0 | `ai_training/csi_serial_collector.py`, `csi_data_generator.py`, `calibrate_real_room.py` |
| **T09** | Lightweight Gateway AI (`scikit-learn` Random Forest on CPU, 20 features) | 1.0 | `ai_training/train_gateway_ai.py`, `csi_signal_features.py`, `gateway/gateway_ai.py` |
| **T08** | Python Local IoT Gateway (Serial Auto-Reconnect & `RPC:ALARM` Control) | 1.0 | `gateway/main_gateway.py` |
| **T10** | Real-Time Local Monitoring Dashboard using Streamlit (`@st.fragment`) | 1.0 | `gateway/streamlit_ui.py` |
| **T11** | CoreIOT Device Profile & Remote Monitoring Dashboard | 1.0 | `coreiot/dashboard_template.json` |
| **T12** | Deduplicated Fall / SOS Alert Condition on CoreIOT RuleChain | 1.0 | `coreiot/rulechain_fall.json`, `gateway/coreiot_sync.py` |
| **T13** | Non-Blocking Emergency Notification via Telegram Bot API | 0.5 | `gateway/coreiot_sync.py`, `coreiot/rulechain_fall.json` |
| **T15** | PC Local Gateway to CoreIOT Cloud Synchronization via MQTT | 2.0 | `gateway/coreiot_sync.py` (`v1/gateway/connect`, `telemetry`, `attributes`, `rpc`) |
| **Total A** | **Table A Total** | **10.5 → 8.0/8.0** | +2.5 pts safety margin |
| **N01** | Alert History Query Assistant (`event_log.jsonl`) on Streamlit | **+1.0 → 1.0/1.0** | Tab 2 in `gateway/streamlit_ui.py` |

---

## 2. Repository Structure

```text
.
├── start_demo.bat                   # 1-Click Auto-Detect Hardware Demo (falls back to Simulator)
├── start_simulator_demo.bat         # 1-Click Hardware-Free Simulator Demo
├── train_model_cpu.bat              # 1-Click Pure-CPU AI Dataset + Random Forest Training (~5s)
├── calibrate_room.bat               # 1-Click Real-Room 2-Minute Pure-CPU Calibrator
├── run_hardware_demo.ps1            # Universal USB Serial auto-detector & Streamlit launcher
├── run_demo.ps1                     # Alias -> `run_hardware_demo.ps1 -Sim`
├── firmware/
│   ├── include/
│   │   ├── config.example.h         # OhStem YoloUNO GPIO pins, 115200 baud, 20 Hz Channel 6 config
│   │   └── csi_protocol.h           # 24-byte ESP-NOW packet, CRC-8 & 52-subcarrier amplitude helper
│   ├── node1_tx_env/                # Node 1 (YoloUNO #1): I2C DHT20 + 20 Hz ESP-NOW OFDM Tx (T01, T06)
│   └── node2_rx_csi/                # Node 2 (YoloUNO #2): 52 CSI Rx, LCD 16x2, Traffic Light, SOS (T06, T08)
├── ai_training/
│   ├── csi_signal_features.py       # 4-stage AGC+Hampel+LPF denoising + 20 scale-invariant features
│   ├── csi_data_generator.py        # Multi-scale 20 Hz CSV generator with walk_then_stop & sit_fast hard negatives
│   ├── csi_serial_collector.py      # Record 115200 bps Serial or Simulator stream to CSV (T05)
│   ├── calibrate_real_room.py       # Guided real-room calibration wizard (leakage-free blending)
│   └── train_gateway_ai.py          # Train pure-CPU Random Forest (+ HGB/MLP benchmarks) -> `fall_rf_model.joblib`
├── gateway/
│   ├── config.example.yaml          # Serial/Simulator, AI model, CoreIOT & Telegram configuration template
│   ├── virtual_node_simulator.py    # Hardware-free virtual YoloUNO #1 + #2 simulator
│   ├── gateway_ai.py                # Single-pass pure-CPU inference engine with schema validation (T09)
│   ├── coreiot_sync.py              # CoreIOT MQTT Gateway sync, `.env` loader & async Telegram Bot (T12, T13, T15)
│   ├── main_gateway.py              # Main PC Local Gateway with serial auto-reconnect & hysteresis stabilizer (T08)
│   └── streamlit_ui.py              # Zero-flicker `@st.fragment` dashboard + N01 history assistant (T10, N01)
├── coreiot/
│   ├── dashboard_template.json      # Importable CoreIOT Dashboard JSON (T11)
│   ├── rulechain_fall.json          # Importable deduplicated CoreIOT Fall/SOS RuleChain JSON (T12, T13)
│   └── coreiot_setup_guide.md       # Step-by-step CoreIOT & Telegram setup instructions
└── tests/
    ├── cpp_protocol_unit_test.cpp   # C++17 unit test for 24-byte struct, CRC-8 vectors & 52-SC amplitudes
    ├── run_quantitative_eval.py     # Distance/NLOS accuracy, sit_fast & walk_then_stop specificity benchmark
    └── test_end_to_end.py           # Isolated end-to-end Pytest regression suite
```

---

## 3. Quick Start (1-Click, Pure CPU — No GPU Required)

```powershell
# 1. Create Python virtual environment and install lightweight CPU packages
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 2. (Optional) Retrain the 20-feature Random Forest model on CPU (~5 seconds)
.\train_model_cpu.bat

# 3. Run the automated end-to-end test suite
.\.venv\Scripts\pytest -v tests/test_end_to_end.py
```

- **With Physical YoloUNO Boards:** Double-click **`start_demo.bat`** (auto-detects Node 2 on ANY COM port and opens `http://localhost:8501`).
- **Without Hardware (Simulator Mode):** Double-click **`start_simulator_demo.bat`** (or run `.\run_demo.ps1`).
  *(Note: `.streamlit/config.toml` sets `headless = true` to suppress Streamlit's email prompt; `start_demo.bat` automatically opens `http://localhost:8501` in your browser.)*

---

## 4. Running on Physical OhStem YoloUNO (ESP32-S3) Boards

### Verified Physical Wiring (`firmware/include/config.example.h`)
- **Node 1 (`YoloUNO #1` — Transmitter):**
  - `I2C1` (`SDA = GPIO11`, `SCL = GPIO12`, `3V3`, `GND`) → **DHT20** temperature & humidity sensor (`0x38`).
  - Onboard WS2812B RGB LED (`GPIO45`) blinks cyan/blue every 0.5 s as 20 Hz heartbeat.
- **Node 2 (`YoloUNO #2` — Receiver & Visual Alert Unit):**
  - `I2C1` (`SDA = GPIO11`, `SCL = GPIO12`) → **OhStem LCD 16x2 I2C** (`0x21`, auto-probes `0x21 / 0x27 / 0x3F`, 50 kHz Lab 3 driver).
  - `Grove D6–D5` (`D5 = GPIO8`, `D6 = GPIO9`) → **2-Bit Traffic Light LED Module** (`GREEN`, `YELLOW`, `RED`).
  - `Grove D4–D3` (`D3 = GPIO6`, `D4 = GPIO7`) → **SOS / Mute Push Button** (Hold `>= 3 s` = SOS emergency; short tap = Mute alarm or re-sync LCD).
  - Onboard RGB LED (`GPIO45`) & LED (`GPIO48`) mirror alert state. Connect Node 2 to PC via USB-C.

### Step 1: Flash Both Boards via PlatformIO (USB, 115200 bps)
Node 1 and Node 2 **auto-pair on Wi-Fi Channel 6** out of the box (Broadcast MAC `{0xFF,...}` with `0xC51A` + CRC-8 verification and automatic >5 s hot-swap unlock).
```powershell
pio run -d firmware/node1_tx_env -e yolo_uno -t upload --upload-port COM10
pio run -d firmware/node2_rx_csi -e yolo_uno -t upload --upload-port COM6
```

### Step 2: Optional 2-Minute Real-Room Calibration (`T05`, `T09`)
Place Node 1 and Node 2 **1.2–2.5 m** apart across the monitored room, then double-click **`calibrate_room.bat`** (auto-detects Node 2 COM port, records 10 real windows per class with countdown, blends leakage-free with the base dataset, and retrains `fall_rf_model.joblib` on CPU in ~3 seconds).

### Step 3: Enable Live CoreIOT Cloud Sync & Telegram (`T11–T15`)
1. Copy `gateway/config.example.yaml` → `gateway/config.yaml` (or `.env.example` → `.env`, both gitignored).
2. Paste your real CoreIOT **Gateway Access Token** (`Is Gateway = true` device on `app.coreiot.io`) into `coreiot.gateway_token` (or `COREIOT_GATEWAY_TOKEN` in `.env`).
3. Double-click **`start_demo.bat`** — the Gateway connects to `app.coreiot.io:1883`, switches from `OFFLINE_MOCK` to **`CONNECTED`**, and streams live telemetry every 1 s.
