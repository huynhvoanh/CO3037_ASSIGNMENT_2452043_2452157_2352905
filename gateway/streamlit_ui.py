"""
PC Local IoT Gateway Dashboard & Alert History Assistant (`T10`, `N01`) — Hardened v1.3.

Run with one command (works with physical YoloUNO boards OR hardware-free simulator):
    start_demo.bat   OR   streamlit run gateway/streamlit_ui.py

Features:
  - Zero-flicker `@st.fragment` real-time updates (KPIs @ 0.5s, 4 Plotly charts @ 0.6s,
    CoreIOT/Telegram logs @ 1.5s) with explicit chart keys & `uirevision`.
  - Raw vs 4-Stage Denoised (`AGC + Hampel + Zero-Phase LPF`) CSI curve overlay.
  - Config-fingerprinted embedded Gateway lifecycle (auto-restarts on config change,
    eliminates fast-restart freeze race, detects stale telemetry > 6s).
  - Explicit CoreIOT Cloud health indicator (`CONNECTED` / `OFFLINE_MOCK` / `AUTH_ERROR`).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from main_gateway import LocalIoTGatewayService, load_gateway_config
from virtual_node_simulator import VirtualYoloUnoCluster

ROOT_DIR = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT_DIR / "gateway" / "runtime"
LIVE_STATE_FILE = RUNTIME_DIR / "live_state.json"
CONTROL_FILE = RUNTIME_DIR / "simulator_control.json"
UI_CMD_FILE = RUNTIME_DIR / "ui_commands.jsonl"
EVENTS_LOG_FILE = RUNTIME_DIR / "event_log.jsonl"
MQTT_JOURNAL_FILE = RUNTIME_DIR / "coreiot_mqtt_journal.jsonl"
TELEGRAM_LOG_FILE = RUNTIME_DIR / "telegram_alerts.jsonl"

PRESET_QUESTIONS = [
    "How many fall incidents have been detected?",
    "When did the most recent emergency alert occur?",
    "What is the current room temperature and humidity (and average during alerts)?",
    "Were there any manual SOS button alerts?",
    "Summarize the current room status and alert history.",
]

_ACTIVE_EMBEDDED_LOCK = threading.Lock()
_ACTIVE_EMBEDDED_SVC: LocalIoTGatewayService | None = None


def _config_fingerprint(cfg: dict) -> str:
    gw = cfg.get("gateway", {}) or {}
    ci = cfg.get("coreiot", {}) or {}
    tg = cfg.get("telegram_alert", {}) or {}
    raw = json.dumps(
        {
            "source_mode": gw.get("source_mode"),
            "serial_port": gw.get("serial_port"),
            "serial_baudrate": gw.get("serial_baudrate"),
            "host": ci.get("host"),
            "port": ci.get("port"),
            "use_tls": ci.get("use_tls"),
            "token_hash": hashlib.sha256(str(ci.get("gateway_token", "")).encode("utf-8")).hexdigest()[:12],
            "tg_enabled": tg.get("enabled"),
            "env_token_hash": hashlib.sha256(
                os.environ.get("COREIOT_GATEWAY_TOKEN", "").encode("utf-8")
            ).hexdigest()[:12],
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_external_gateway_actively_advancing() -> bool:
    """Confirm an external `main_gateway.py` is truly advancing `live_state.json` (eliminates restart freeze)."""
    if not LIVE_STATE_FILE.exists():
        return False
    try:
        st1 = json.loads(LIVE_STATE_FILE.read_text(encoding="utf-8"))
        ts1 = float(st1.get("updated_ts", 0.0))
        if (time.time() - ts1) > 2.0:
            return False
    except Exception:
        return False

    time.sleep(0.65)
    try:
        st2 = json.loads(LIVE_STATE_FILE.read_text(encoding="utf-8"))
        ts2 = float(st2.get("updated_ts", 0.0))
        return ts2 > ts1
    except Exception:
        return False


@st.cache_resource
def ensure_background_gateway_running(cfg_fp: str) -> dict:
    """Start or re-attach `LocalIoTGatewayService`, automatically restarting when config changes."""
    global _ACTIVE_EMBEDDED_SVC
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    with _ACTIVE_EMBEDDED_LOCK:
        if _ACTIVE_EMBEDDED_SVC is not None:
            try:
                _ACTIVE_EMBEDDED_SVC.stop()
            except Exception:
                pass
            _ACTIVE_EMBEDDED_SVC = None
            time.sleep(0.35)

    if _is_external_gateway_actively_advancing():
        return {"mode": "attached_external", "cfg_fp": cfg_fp, "thread": None}

    try:
        LIVE_STATE_FILE.unlink(missing_ok=True)
    except OSError:
        pass

    cfg = load_gateway_config()
    svc = LocalIoTGatewayService(cfg)
    th = threading.Thread(target=svc.run_forever, daemon=True, name=f"gateway_{cfg_fp[:6]}")
    th.start()
    with _ACTIVE_EMBEDDED_LOCK:
        _ACTIVE_EMBEDDED_SVC = svc
    time.sleep(0.5)
    return {"mode": "started_embedded", "cfg_fp": cfg_fp, "thread": th}


def answer_event_history_query(question: str, live_state: dict, events: list[dict]) -> str:
    """
    Rule-based Alert History Assistant (`N01`):
    Reads `event_log.jsonl` records and safely answers statistics about falls, SOS, and room environment.
    """
    q = (question or "").lower().strip()
    n1 = live_state.get("node1", {}) or {}
    n2 = live_state.get("node2", {}) or {}

    falls = [e for e in events if "FALL" in str(e.get("alarm_type", ""))]
    sos_events = [e for e in events if "SOS" in str(e.get("alarm_type", ""))]

    if any(k in q for k in ("latest", "recent", "last", "when")):
        if not events:
            return "✅ **No emergency incidents** have been recorded in `event_log.jsonl` yet."
        last = events[-1]
        return (
            f"🕒 **Most Recent Alert:** `{last.get('alarm_type', 'ALERT')}` at **`{last.get('timestamp', 'unknown')}`**.\n"
            f"- AI State: **{last.get('state', 'UNKNOWN')}** "
            f"(Confidence: `{float(last.get('ai_conf', 0.0))*100:.1f}%`, Signal Std = `{last.get('signal_std', 0)}`)\n"
            f"- Room Environment at Alert Time: Temp **`{last.get('temp_c', 'N/A')} °C`**, "
            f"Humidity **`{last.get('humi_rh', 'N/A')} %RH`**."
        )

    if any(k in q for k in ("sos", "button")):
        if not sos_events:
            return "✅ No manual **SOS emergency button** presses have been recorded on Node 2."
        last_sos = sos_events[-1]
        return (
            f"🆘 Recorded **{len(sos_events)} manual SOS alert(s)**! "
            f"Most recent at `{last_sos.get('timestamp', 'unknown')}` (Room Temp: `{last_sos.get('temp_c', 'N/A')} °C`)."
        )

    if any(k in q for k in ("temp", "humid", "environment", "dht20")):
        cur_temp = float(n1.get("room_temp_c", 27.5))
        cur_humi = float(n1.get("room_humi_rh", 65.0))
        if events:
            avg_t = float(np.mean([float(e.get("temp_c", cur_temp)) for e in events]))
            avg_h = float(np.mean([float(e.get("humi_rh", cur_humi)) for e in events]))
            return (
                f"🌡️ **Room Environment (I2C DHT20 Sensor — `T01`):**\n"
                f"- Current: Temp **`{cur_temp:.1f} °C`** | Humidity **`{cur_humi:.1f} %RH`**\n"
                f"- Average across **{len(events)} recorded alert(s)**: **`{avg_t:.1f} °C`** / **`{avg_h:.1f} %RH`**."
            )
        return (
            f"🌡️ **Current Room Environment (DHT20 — `T01`):**\n"
            f"- Temperature: **`{cur_temp:.1f} °C`** | Humidity **`{cur_humi:.1f} %RH`**."
        )

    if any(k in q for k in ("fall", "how many", "count")):
        if not falls:
            return "✅ **No fall incidents** have been detected during this monitoring session."
        last = falls[-1]
        avg_conf = float(np.mean([float(e.get("ai_conf", 0.0)) for e in falls])) * 100.0
        return (
            f"🚨 Total fall emergencies recorded: **{len(falls)} incident(s)**!\n"
            f"- Most recent: **`{last.get('timestamp', 'unknown')}`** "
            f"(Confidence `{float(last.get('ai_conf', 0.0))*100:.1f}%`, Temp `{last.get('temp_c', 'N/A')} °C`)\n"
            f"- Average AI confidence across fall alerts: **`{avg_conf:.1f}%`**."
        )

    return (
        f"📊 **Room Status & Alert History Summary (`N01`):**\n"
        f"- Current AI State: **{n2.get('csi_state', 'UNKNOWN')}** "
        f"(Random Forest Confidence: `{float(n2.get('ai_conf', 0.0))*100:.1f}%`, "
        f"Denoised Std: `{float(n2.get('signal_std', 0.0)):.2f}`)\n"
        f"- Room Environment (DHT20 `T01`): **{float(n1.get('room_temp_c', 27.5)):.1f} °C** | "
        f"Humidity **{float(n1.get('room_humi_rh', 65.0)):.1f} %RH**\n"
        f"- Total entries in `event_log.jsonl`: **{len(events)} alert(s)** "
        f"(**{len(falls)} fall(s)**, **{len(sos_events)} SOS alert(s)**)."
    )


def _write_sim_control(scenario: str, dist: float, nlos: bool, alarm_cmd: bool | None = None) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"scenario": scenario, "distance_m": dist, "nlos": nlos, "alarm_cmd": alarm_cmd}
    tmp = CONTROL_FILE.with_suffix(".ui.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(CONTROL_FILE)
    except OSError:
        CONTROL_FILE.write_text(json.dumps(payload), encoding="utf-8")


def _send_gateway_rpc(method: str, params: dict) -> None:
    """Queue a downlink RPC command (`ui_commands.jsonl`) that works on BOTH physical Serial and Simulator!"""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with UI_CMD_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"method": method, "params": params}) + "\n")


def _read_tail_lines(path: Path, max_lines: int = 10, max_bytes: int = 32768) -> list[str]:
    """Bounded tail reader so large journals never bloat memory or crash on concurrent write."""
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            raw = f.read().decode("utf-8", errors="ignore")
        return [ln for ln in raw.splitlines() if ln.strip()][-max_lines:]
    except OSError:
        return []


def _read_live_state() -> dict:
    if LIVE_STATE_FILE.exists():
        try:
            return json.loads(LIVE_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _read_events_list() -> list[dict]:
    events: list[dict] = []
    for ln in _read_tail_lines(EVENTS_LOG_FILE, max_lines=100, max_bytes=65536):
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return events


def main() -> None:
    st.set_page_config(
        page_title="HCMUT IoT HK261 - Smart Fall Detection & Room Monitoring",
        page_icon="🏠",
        layout="wide",
    )

    full_cfg = load_gateway_config()
    gw_cfg_now = full_cfg.get("gateway", {}) or {}
    ai_cfg_now = full_cfg.get("ai_engine", {}) or {}
    ci_cfg_now = full_cfg.get("coreiot", {}) or {}
    ensure_background_gateway_running(_config_fingerprint(full_cfg))
    is_serial_hw_mode = gw_cfg_now.get("source_mode", "simulator") == "serial"

    # Sidebar: Hardware / Simulator Status, LOS Tripwire, CoreIOT Status & Live Alert RPC Controls
    with st.sidebar:
        st.header("🎛️ Gateway Control Panel")
        if is_serial_hw_mode:
            st.success(
                f"🔌 **Physical Board Mode (USB Serial)**\n\n"
                f"Port: `{gw_cfg_now.get('serial_port', 'COM6')}` @ `{gw_cfg_now.get('serial_baudrate', 115200)} bps`"
            )
            st.divider()
            st.subheader("⚡ LOS Tripwire Hotfix (Chạm tia = FALL)")
            tw_enabled = st.toggle(
                "Bất kỳ nhiễu nào giữa 2 Node → báo FALL ngay",
                value=bool(ai_cfg_now.get("los_tripwire_mode", False)),
                key="toggle_los_tripwire",
            )
            tw_std = st.slider(
                "Ngưỡng nhạy (Std)",
                min_value=0.50,
                max_value=2.00,
                value=float(ai_cfg_now.get("tripwire_std_threshold", 0.85)),
                step=0.05,
                help="Giảm xuống (0.65-0.75) để cực nhạy; tăng lên (1.0-1.3) nếu phòng ồn sóng.",
                key="slider_tripwire_std",
            )
            tw_sig = (tw_enabled, round(tw_std, 2))
            if st.session_state.get("_last_tw_sig") != tw_sig:
                st.session_state["_last_tw_sig"] = tw_sig
                _send_gateway_rpc("setTripwire", {"enabled": tw_enabled, "std_threshold": tw_std})
        else:
            st.info("💻 **Simulator Mode** (Run `start_demo.bat` with YoloUNO boards for real CSI)")
            selected_scenario = st.selectbox(
                "Simulation Scenario (Hardware-Free Mode)",
                options=VirtualYoloUnoCluster.SCENARIOS,
                index=1,
                help="Select an activity scenario to test the Random Forest classifier and alerting pipeline.",
            )
            sim_dist = st.slider("Tx–Rx Distance (m)", 1.0, 3.5, 2.0, 0.5)
            sim_nlos = st.checkbox("Through-Wall / Obstacle (NLOS)", value=False)

            if st.button("▶ Apply Scenario", type="primary", width="stretch"):
                _write_sim_control(selected_scenario, sim_dist, sim_nlos, alarm_cmd=None)

        st.divider()
        st.subheader("🚨 Local Alert Control — LCD & Traffic Light (`T08`)")
        c_on, c_off = st.columns(2)
        if c_on.button("🚨 Alarm ON", width="stretch"):
            _send_gateway_rpc("setAlarm", {"active": True})
        if c_off.button("🔕 Mute Alarm", width="stretch"):
            _send_gateway_rpc("setAlarm", {"active": False})

        st.divider()
        tok = (os.environ.get("COREIOT_GATEWAY_TOKEN", "").strip() or str(ci_cfg_now.get("gateway_token", "")).strip())
        if not tok or tok.startswith("REPLACE_"):
            st.warning(
                "☁️ **CoreIOT: OFFLINE_MOCK_SYNC**\n\n"
                "Dán Gateway Access Token thật vào `gateway/config.yaml` (hoặc `.env`) để đồng bộ realtime lên `app.coreiot.io`."
            )
        else:
            st.info(f"☁️ **CoreIOT Cloud Target:** `{ci_cfg_now.get('host', 'app.coreiot.io')}:{ci_cfg_now.get('port', 1883)}`")

        st.divider()
        auto_refresh = st.toggle("Auto Refresh (0.6s)", value=True)

    st.title("🏠 Smart Indoor Fall Detection & Room Monitoring System")
    st.caption(
        "Faculty of Computer Science & Engineering — HCMUT (HK261) | "
        "**DHT20 (`T01`)** + **ESP-NOW 20 Hz (`T06`)** + **4-Stage Denoised RF CPU (`T09`)** + "
        "**PC Gateway & Streamlit (`T08`, `T10`, `N01`)** + **CoreIOT & Telegram (`T11–T13`, `T15`)**"
    )

    _refresh_kpi = 0.5 if auto_refresh else None
    _refresh_charts = 0.6 if auto_refresh else None
    _refresh_cloud = 1.5 if auto_refresh else None

    @st.fragment(run_every=_refresh_kpi)
    def render_live_kpi_header() -> None:
        live_state = _read_live_state()
        if not live_state:
            st.info("Initializing 20 Hz CSI stream and loading scikit-learn Random Forest model...")
            return

        updated_ts = float(live_state.get("updated_ts", 0.0))
        age_sec = time.time() - updated_ts if updated_ts > 0 else 999.0
        n1 = live_state.get("node1", {}) or {}
        n2 = live_state.get("node2", {}) or {}
        ai = live_state.get("ai", {}) or {}
        rule = live_state.get("rulechain", {}) or {}

        if age_sec > 6.0:
            st.warning(
                f"⏳ **Telemetry Stale ({age_sec:.0f}s since last update)** — Waiting for Node 2 CSI / Heartbeat stream..."
            )
        elif rule.get("triggered"):
            st.error(f"🚨 **{rule.get('alarm_type')}** — {rule.get('telegram_text')}")
        elif live_state.get("node2_online") is False:
            st.warning(
                f"🔌 **Node 2 USB Serial Disconnected** (`{live_state.get('serial_error', 'COM port unavailable')}`) — "
                "Gateway is automatically retrying every 2 seconds. Plug YoloUNO #2 back in to resume."
            )
        elif live_state.get("node1_online") is False:
            st.warning(
                "📡 **Node 1 Offline (No ESP-NOW 20 Hz packets)** — CSI fall detection is paused, "
                "but Node 2 manual SOS button & remote Alert RPC remain online and synced to CoreIOT."
            )
        elif live_state.get("alarm_active"):
            st.warning(
                "🚨 **LOCAL HARDWARE ALARM ACTIVE** — Press **Mute Alarm** (left sidebar) or tap Node 2 button to silence."
            )
        elif n2.get("csi_state") == "WALKING":
            st.info("🚶 Normal walking movement detected inside the room.")
        else:
            st.success("✅ Room Status SAFE — No fall emergency or SOS alert detected.")

        ci_status = str(live_state.get("coreiot_status", live_state.get("coreiot_mode", "OFFLINE_MOCK")))
        ci_err = str(live_state.get("coreiot_error", ""))
        if ci_status in ("AUTH_ERROR", "DISCONNECTED") and ci_err:
            st.error(f"☁️ **CoreIOT MQTT {ci_status}:** `{ci_err}`")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "AI Activity State (T09)",
            n2.get("csi_state", "--"),
            f"Conf: {float(n2.get('ai_conf', 0.0))*100:.1f}% ({float(ai.get('infer_ms', 0.0)):.1f} ms CPU)",
        )
        k2.metric(
            "Denoised CSI Wave (2s)",
            f"Std = {float(n2.get('signal_std', 0.0)):.2f}",
            f"Max - Min = {float(n2.get('signal_range', 0.0)):.2f}",
        )
        k3.metric(
            "DHT20 Environment (T01)",
            f"{float(n1.get('room_temp_c', 27.5)):.1f} °C / {float(n1.get('room_humi_rh', 65.0)):.1f}%",
            f"ESP-NOW Loss: {float(n1.get('pkt_loss_pct', 0.0)):.2f}%",
        )
        k4.metric(
            "Alarm & CoreIOT Sync",
            "ACTIVE 🚨" if live_state.get("alarm_active") else "OFF (Safe)",
            f"{ci_status} | {live_state.get('coreiot_published', 0)} msgs",
        )

    render_live_kpi_header()

    tab_live, tab_history, tab_cloud = st.tabs(
        [
            "📈 Real-Time Monitoring (`T10`)",
            "🔍 Alert History Assistant (`N01`)",
            "☁️ CoreIOT MQTT & Telegram (`T12`, `T13`, `T15`)",
        ]
    )

    @st.fragment(run_every=_refresh_charts)
    def render_live_charts() -> None:
        live_state = _read_live_state()
        if not live_state:
            st.info("Waiting for first 2.0-second CSI window from Node 2...")
            return

        ai = live_state.get("ai", {}) or {}
        c_left, c_right = st.columns(2)

        curve = ai.get("activity_curve", [0.0] * 40)
        raw_curve = ai.get("raw_curve", [])
        t_axis = np.round(np.arange(len(curve)) / 20.0, 2)
        fig_wave = go.Figure()
        if len(raw_curve) == len(curve):
            fig_wave.add_trace(
                go.Scatter(
                    x=t_axis,
                    y=raw_curve,
                    mode="lines",
                    name="Raw CSI (Unfiltered)",
                    line=dict(color="rgba(148, 163, 184, 0.55)", width=1.4, dash="dot"),
                )
            )
        fig_wave.add_trace(
            go.Scatter(
                x=t_axis,
                y=curve,
                mode="lines+markers",
                name="Denoised CSI (AGC + Hampel + LPF)",
                line=dict(color="#2563eb", width=2.6),
                marker=dict(size=4),
            )
        )
        fig_wave.update_layout(
            title="2-Second Wi-Fi CSI Disturbance (Raw vs AGC+Hampel+LPF Denoised)",
            xaxis_title="Time in Window (seconds)",
            yaxis_title="Mean Disturbance Across Active Subcarriers",
            height=320,
            margin=dict(l=20, r=20, t=42, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            uirevision="csi_wave_keep",
        )
        c_left.plotly_chart(fig_wave, width="stretch", key="chart_csi_wave")

        probs_vals = ai.get("probs", [0, 0, 0, 0])
        probs_chart = go.Figure(
            data=[
                go.Bar(
                    x=["EMPTY", "STATIONARY", "WALKING", "FALL"],
                    y=probs_vals,
                    marker_color=["#64748b", "#10b981", "#f59e0b", "#ef4444"],
                    text=[f"{p*100:.1f}%" for p in probs_vals],
                    textposition="auto",
                )
            ]
        )
        probs_chart.update_layout(
            title="Activity Classification Probabilities — Random Forest CPU (T09)",
            yaxis=dict(range=[0, 1.08], title="Probability"),
            height=320,
            margin=dict(l=20, r=20, t=42, b=20),
            uirevision="rf_probs_keep",
        )
        c_right.plotly_chart(probs_chart, width="stretch", key="chart_rf_probs")

        hist = live_state.get("history", [])
        if hist:
            df_h = pd.DataFrame(hist)
            c_h1, c_h2 = st.columns(2)

            fig_std = go.Figure()
            fig_std.add_trace(go.Scatter(x=df_h["time"], y=df_h["signal_std"], mode="lines", name="Denoised Std"))
            fig_std.add_trace(go.Scatter(x=df_h["time"], y=df_h["signal_range"], mode="lines", name="Max - Min Range"))
            fig_std.update_layout(
                title="CSI Standard Deviation (Std) & Peak-to-Peak (Max - Min) Trend",
                height=265,
                margin=dict(l=20, r=20, t=40, b=20),
                uirevision="std_trend_keep",
            )
            c_h1.plotly_chart(fig_std, width="stretch", key="chart_std_trend")

            fig_env = go.Figure()
            fig_env.add_trace(go.Scatter(x=df_h["time"], y=df_h["temp_c"], mode="lines+markers", name="Temperature (°C)"))
            fig_env.add_trace(go.Scatter(x=df_h["time"], y=df_h["humi_rh"], mode="lines", name="Humidity (%RH)"))
            fig_env.update_layout(
                title="Room Temperature & Humidity Over Time (DHT20 — T01)",
                height=265,
                margin=dict(l=20, r=20, t=40, b=20),
                uirevision="env_trend_keep",
            )
            c_h2.plotly_chart(fig_env, width="stretch", key="chart_env_trend")

    @st.fragment(run_every=_refresh_cloud)
    def render_cloud_logs() -> None:
        live_state = _read_live_state()
        ci_status = live_state.get("coreiot_status", live_state.get("coreiot_mode", "OFFLINE_MOCK"))
        ci_err = live_state.get("coreiot_error", "")
        st.subheader(f"☁️ CoreIOT Gateway MQTT Sync Journal (`{ci_status}`)")
        if ci_err:
            st.error(f"Last MQTT error: `{ci_err}`")
        tail_lines = _read_tail_lines(MQTT_JOURNAL_FILE, max_lines=8)
        if tail_lines:
            for raw_ln in reversed(tail_lines):
                st.code(raw_ln, language="json")
        else:
            st.caption("No MQTT messages recorded yet.")

        st.divider()
        st.subheader("📨 Telegram Alert Log (`T13`)")
        tg_lines = _read_tail_lines(TELEGRAM_LOG_FILE, max_lines=6)
        if tg_lines:
            for raw_ln in reversed(tg_lines):
                st.code(raw_ln, language="json")
        else:
            st.caption("No Telegram alerts sent yet.")

    with tab_live:
        render_live_charts()

    with tab_history:
        st.subheader("🔍 Alert History Query Assistant (`N01`)")
        st.write("Reads directly from `gateway/runtime/event_log.jsonl` and answers statistics about recorded events.")
        if st.button("🔄 Refresh Alert Log", key="btn_refresh_log"):
            pass

        live_now = _read_live_state()
        events_list = _read_events_list()
        preset = st.selectbox("Select a quick preset question:", options=PRESET_QUESTIONS)
        custom_q = st.text_input("Or type your own question:", value=preset)
        if custom_q:
            st.info(answer_event_history_query(custom_q, live_now, events_list))

        st.divider()
        st.subheader("📋 Alert Event History Table (`event_log.jsonl`)")
        if not events_list:
            st.caption(
                "No alerts recorded yet. Trigger a fall or hold the Node 2 SOS button (>3s) to log an event!"
            )
        else:
            df_ev = pd.DataFrame(reversed(events_list))
            cols_show = ["timestamp", "alarm_type", "state", "ai_conf", "signal_std", "temp_c", "humi_rh", "telegram_text"]
            st.dataframe(df_ev[[c for c in cols_show if c in df_ev.columns]], width="stretch")

    with tab_cloud:
        render_cloud_logs()


if __name__ == "__main__":
    main()
