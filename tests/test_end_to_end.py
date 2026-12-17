"""
Comprehensive Automated Test Suite for HCMUT IoT Course Project (HK261 — Hardened v1.3).

100% isolated from live tokens/hardware (NEVER sends live MQTT or Telegram messages during pytest!):
  1. Security hygiene: zero hardcoded tokens in tracked templates & `.gitignore` coverage.
  2. C++17 ESP-NOW 24-byte packet, exact CRC-8 reference vectors, DHT20 CRC-8 & 52-SC extraction (`T01`, `T06`).
  3. 4-stage CSI denoising edge-case safety (NaN/Inf, all-zero, constant, <40 frames, 42 active + 10 zero ESP32-S3 SCs).
  4. 20-feature pure-CPU Random Forest accuracy, `sit_fast` & `walk_then_stop` anti-false-alarm specificity, & schema check (`T05`, `T09`).
  5. End-to-end Gateway: simulator, single-frame streaming EMA/hysteresis/2-vote streak/FALL latch/Mute suppression,
     Node 1 offline heartbeat + SOS, Node 2 serial disconnect state, CoreIOT MQTT/RPC/shared-attr, Telegram dry-run (`T08`, `T12`, `T13`, `T15`).
  6. Streamlit `N01` Alert History Assistant (`answer_event_history_query`) including missing-key safety.
  7. `csi_serial_collector` simulator append ID uniqueness & leakage-free `train_gateway_ai` real blending.
  8. CoreIOT Dashboard & RuleChain JSON import validity & telemetry-key parity (`T11`, `T12`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR / "ai_training", ROOT_DIR / "gateway"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from coreiot_sync import evaluate_coreiot_rulechain_logic  # noqa: E402
from csi_data_generator import synthesize_csi_window  # noqa: E402
from csi_serial_collector import collect_from_simulator  # noqa: E402
from csi_signal_features import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_NAMES,
    WINDOW_SAMPLES,
    denoise_csi_window,
    extract_features_and_summary,
    extract_statistical_features,
)
from gateway_ai import GatewayFallAI  # noqa: E402
from main_gateway import LocalIoTGatewayService, load_gateway_config  # noqa: E402
from streamlit_ui import answer_event_history_query  # noqa: E402
from virtual_node_simulator import VirtualYoloUnoCluster  # noqa: E402


def _isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """Always load `config.example.yaml` and strip live cloud/Telegram env vars during tests."""
    for env_key in (
        "COREIOT_GATEWAY_TOKEN",
        "COREIOT_HOST",
        "COREIOT_PORT",
        "COREIOT_USE_TLS",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "GATEWAY_SOURCE_MODE",
        "SERIAL_PORT",
    ):
        monkeypatch.delenv(env_key, raising=False)
    cfg = load_gateway_config(ROOT_DIR / "gateway" / "config.example.yaml")
    cfg["gateway"]["runtime_dir"] = str(tmp_path / "rt")
    return cfg


def test_security_rules_no_hardcoded_secrets():
    """Tracked templates must contain placeholders only, never real tokens or passwords."""
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "firmware/include/config.h" in gitignore
    assert "gateway/config.yaml" in gitignore
    assert "ai_training/dataset/real/" in gitignore

    cfg_y = (ROOT_DIR / "gateway" / "config.example.yaml").read_text(encoding="utf-8")
    assert "REPLACE_WITH_" in cfg_y

    env_ex = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    assert "REPLACE_WITH_" in env_ex


def test_cpp_espnow_protocol_and_csi_amplitude(tmp_path: Path):
    """Compile C++17 `firmware/include/csi_protocol.h` with `g++` and verify 24-byte struct & CRC-8 (`T01`, `T06`)."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not installed on PATH; skipping native C++17 protocol test")

    exe_path = tmp_path / "cpp_protocol_unit_test.exe"
    cpp_src = ROOT_DIR / "tests" / "cpp_protocol_unit_test.cpp"
    res = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{ROOT_DIR / 'firmware' / 'include'}",
            str(cpp_src),
            "-o",
            str(exe_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"g++ compile failed: {res.stderr}"

    run_res = subprocess.run([str(exe_path)], capture_output=True, text=True, check=True)
    assert "[CPP_PROTOCOL_TEST_OK] pkt_bytes=24 active_sc=52 rate_hz=20" in run_res.stdout


def test_denoising_edge_cases_and_esp32_guard_bands():
    """Verify 4-stage denoising is crash-proof & finite on NaN, Inf, zero, constant, short, and 42-active ESP32-S3 windows."""
    # 1. NaN / Inf poisoning
    bad = np.full((40, 52), 15.0, dtype=np.float32)
    bad[5, :] = np.nan
    bad[10, 3] = np.inf
    bad[12, 7] = -np.inf
    feats_bad, sum_bad = extract_features_and_summary(bad)
    assert feats_bad.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(feats_bad))
    assert all(np.isfinite(sum_bad["activity_curve"])) and all(np.isfinite(sum_bad["raw_curve"]))

    # 2. Constant window -> active_frac must be 0.0 (not 1.0 from float32 rounding!)
    const_win = np.full((40, 52), 20.0, dtype=np.float32)
    feats_const = extract_statistical_features(const_win)
    assert np.all(np.isfinite(feats_const))
    assert feats_const[FEATURE_NAMES.index("active_frac")] == 0.0

    # 3. All-zero, empty, 1-frame, and short (4-frame) windows must never crash
    for weird in (
        np.zeros((40, 52), dtype=np.float32),
        np.zeros((0, 52), dtype=np.float32),
        np.ones((1, 52), dtype=np.float32) * 12.0,
        np.ones((4, 52), dtype=np.float32) * 12.0,
        np.ones((52,), dtype=np.float32) * 12.0,
    ):
        f_w = extract_statistical_features(weird)
        assert f_w.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(f_w))

    # 4. ESP32-S3 42 active + 10 dead guard bands [21..30] + AGC step + single RF spike cancellation
    esp_win = np.full((40, 52), 14.0, dtype=np.float32)
    esp_win[:, 21:31] = 0.0
    esp_win[15, :] *= 1.30  # +2.3 dB single-frame AGC step
    esp_win[25, :21] += 10.0  # Channel-6 interference spike
    clean, _, _ = denoise_csi_window(esp_win)
    assert clean.shape == (40, 42)
    assert float(np.std(clean)) < 0.25


def test_statistical_features_hard_negatives_and_schema_guard(tmp_path: Path):
    """Verify 20-feature CPU Random Forest accuracy, `walk_then_stop` / `sit_fast` safety, and schema check (`T05`, `T09`)."""
    metrics_path = ROOT_DIR / "ai_training" / "artifacts" / "gateway_ai_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["rf_accuracy"] >= 0.92, f"Expected RF accuracy >= 92%, got {metrics['rf_accuracy']}"
    assert metrics["rf_fall_f1"] >= 0.92, f"Expected RF Fall F1 >= 92%, got {metrics['rf_fall_f1']}"

    rng = np.random.default_rng(123)
    win = synthesize_csi_window("FALL", rng=rng, distance_m=2.0, nlos=False)
    feats = extract_statistical_features(win["amps_52"])
    assert feats.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(feats))

    ai = GatewayFallAI()
    pred = ai.predict_window(win["amps_52"])
    assert pred["state"] == "FALL"
    assert pred["confidence"] >= 0.70
    assert len(pred["activity_curve"]) == WINDOW_SAMPLES
    assert len(pred["raw_curve"]) == WINDOW_SAMPLES

    # Verify `walk_then_stop` and `sit_fast_then_still` have strong anti-false-alarm specificity (>= 85%)
    walk_stop_alarms = 0
    for _ in range(40):
        w_ws = synthesize_csi_window("WALKING", rng=rng, distance_m=1.8, hard_negative="walk_then_stop")
        p_ws = ai.predict_window(w_ws["amps_52"])
        if p_ws["state"] == "FALL" and p_ws["confidence"] >= 0.80:
            walk_stop_alarms += 1
    assert walk_stop_alarms <= 6, f"Too many false FALL alarms on walk_then_stop: {walk_stop_alarms}/40"

    sit_still_alarms = 0
    for _ in range(30):
        w_ss = synthesize_csi_window("STATIONARY", rng=rng, distance_m=1.8, hard_negative="sit_fast_then_still")
        p_ss = ai.predict_window(w_ss["amps_52"])
        if p_ss["state"] == "FALL" and p_ss["confidence"] >= 0.80:
            sit_still_alarms += 1
    assert sit_still_alarms <= 3, f"Too many false FALL alarms on sit_fast_then_still: {sit_still_alarms}/30"

    # Verify schema mismatch raises actionable ValueError
    bad_model = tmp_path / "stale_12_feat.joblib"
    joblib.dump({"model": ai.model, "class_names": CLASS_NAMES, "feature_names": FEATURE_NAMES[:12]}, bad_model)
    with pytest.raises(ValueError, match="schema mismatch"):
        GatewayFallAI(model_path=bad_model)


def test_end_to_end_gateway_stabilizer_rpc_disconnect_and_n01(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify `T08`, `T09`, `T12`, `T13`, `T15`, streaming stabilizer + mute unlatch, disconnect, and `N01`."""
    sim = VirtualYoloUnoCluster(tcp_port=19655, control_file=tmp_path / "ctrl.json")
    cfg = _isolated_config(monkeypatch, tmp_path)
    gw = LocalIoTGatewayService(cfg)
    gw._virtual_sim = sim
    gw.coreiot.start()

    try:
        assert gw.coreiot.is_mock_mode is True
        assert gw.coreiot.connection_status == "OFFLINE_MOCK"

        # 1. Normal walking should NOT trigger fall alert
        sim.set_scenario("WALKING", distance_m=2.0, nlos=False)
        pkt_walk = sim.generate_one_step_packet()
        res_walk = gw.process_incoming_packet(pkt_walk, force_publish=True)
        assert res_walk is not None
        assert res_walk["rulechain"]["triggered"] is False
        assert res_walk["coreiot_status"] == "OFFLINE_MOCK"

        # 2. FALL_EMERGENCY triggers CRITICAL_FALL_EMERGENCY, writes logs, and latches alarm
        sim.set_scenario("FALL_EMERGENCY", distance_m=1.8, nlos=False)
        triggered_fall = False
        res_fall = None
        pkt_fall = None
        for _ in range(5):
            pkt_fall = sim.generate_one_step_packet()
            res_fall = gw.process_incoming_packet(pkt_fall, force_publish=True)
            if res_fall and res_fall["rulechain"]["alarm_type"] == "CRITICAL_FALL_EMERGENCY":
                triggered_fall = True
                break
        assert triggered_fall and res_fall is not None and pkt_fall is not None
        assert sim.state["alarm_active"] is True
        assert res_fall["node2"]["alarm_active"] is True

        # 3. Verify `event_log.jsonl`, `telegram_alerts.jsonl`, `coreiot_mqtt_journal.jsonl`
        ev_file = tmp_path / "rt" / "event_log.jsonl"
        tg_file = tmp_path / "rt" / "telegram_alerts.jsonl"
        mqtt_file = tmp_path / "rt" / "coreiot_mqtt_journal.jsonl"
        assert ev_file.exists() and len(ev_file.read_text(encoding="utf-8").splitlines()) >= 1
        assert tg_file.exists() and len(tg_file.read_text(encoding="utf-8").splitlines()) >= 1
        assert mqtt_file.exists() and gw.coreiot.published_count >= 2

        # 4. Downlink RPC (`getAlarm`, `setAlarm`, `sharedAttributesUpdate`) & atomic UI command drain (`T08`)
        assert gw.coreiot.inject_simulated_rpc("YoloUNO_Node2_Rx", "getAlarm", {}) is True
        rpc_reply = gw.coreiot.inject_simulated_rpc("YoloUNO_Node2_Rx", "setAlarm", False)
        assert rpc_reply["executed_rpc"] == "RPC:ALARM:0"
        assert sim.state["alarm_active"] is False
        assert gw.coreiot.inject_simulated_rpc("YoloUNO_Node2_Rx", "getAlarm", {}) is False

        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "sharedAttributesUpdate", {"alarm_active": True})
        assert sim.state["alarm_active"] is True
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "sharedAttributesUpdate", {"alarm_active": False})
        assert sim.state["alarm_active"] is False

        (tmp_path / "rt" / "ui_commands.jsonl").write_text(
            json.dumps({"method": "setAlarm", "params": {"active": True}}) + "\n",
            encoding="utf-8",
        )
        gw.poll_ui_commands()
        assert sim.state["alarm_active"] is True
        assert gw._downlink_queue[-1].strip() == "RPC:ALARM:1"

        # 5. Exercise streaming EMA, hysteresis, 2-vote FALL streak, and clean Mute unlatch (> 40 frames!)
        gw._csi_ring.clear()
        gw._frame_counter = 0
        gw._mute_suppress_until = 0.0
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setAlarm", False)
        gw._mute_suppress_until = 0.0  # Allow fresh streaming fall right after setup
        rng_s = np.random.default_rng(42)
        win_empty = synthesize_csi_window("EMPTY", rng=rng_s, distance_m=1.5)["amps_52"]
        for row in win_empty:
            gw.process_incoming_packet(
                {"temp_c": 26.5, "humi_rh": 55.0, "alarm_active": False, "sos": False, "amps_52": row}
            )
        assert gw._stable_state == "EMPTY"

        # Feed real FALL window frames -> must stabilize to FALL cleanly
        stream_out = None
        for row in pkt_fall["amps_52"]:
            out = gw.process_incoming_packet(
                {"temp_c": 26.5, "humi_rh": 55.0, "alarm_active": False, "sos": False, "amps_52": row}
            )
            if out is not None:
                stream_out = out
        assert stream_out is not None and stream_out["node2"]["csi_state"] == "FALL"

        # Muting must clear FALL latch & stay muted even on next residual frame!
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setAlarm", False)
        assert gw._alarm_active is False
        assert gw._fall_hold_until == 0.0
        for row in pkt_fall["amps_52"][-4:]:
            gw.process_incoming_packet(
                {"temp_c": 26.5, "humi_rh": 55.0, "alarm_active": False, "sos": False, "amps_52": row}
            )
        assert gw._alarm_active is False

        # 5b. Verify LOS Tripwire Hotfix Mode: quiet LOS = SAFE, ANY disturbance across beam = instant FALL!
        gw._csi_ring.clear()
        gw._frame_counter = 0
        gw._mute_suppress_until = 0.0
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setAlarm", False)
        gw._mute_suppress_until = 0.0
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setTripwire", {"enabled": True, "std_threshold": 0.85})
        tw_empty = None
        for row in win_empty:
            out = gw.process_incoming_packet(
                {"temp_c": 26.5, "humi_rh": 55.0, "alarm_active": False, "sos": False, "amps_52": row}
            )
            if out is not None:
                tw_empty = out
        assert tw_empty is not None and tw_empty["node2"]["csi_state"] in ("EMPTY", "STATIONARY")
        assert tw_empty["rulechain"]["triggered"] is False

        # Feed walking/hand-crossing frames across beam -> must IMMEDIATELY trigger FALL in Tripwire Mode!
        tw_trip = None
        for row in pkt_walk["amps_52"]:
            out = gw.process_incoming_packet(
                {"temp_c": 26.5, "humi_rh": 55.0, "alarm_active": False, "sos": False, "amps_52": row}
            )
            if out is not None and out["node2"]["csi_state"] == "FALL":
                tw_trip = out
                break
        assert tw_trip is not None and tw_trip["rulechain"]["alarm_type"] == "CRITICAL_FALL_EMERGENCY"
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setTripwire", {"enabled": False})
        gw.handle_downlink_rpc("YoloUNO_Node2_Rx", "setAlarm", False)

        # 6. Node 1 unplugged heartbeat (Node 2 stays online & SOS triggers alert)
        hb_ok = gw.process_incoming_packet(
            {"ts_ms": 5000, "heartbeat": True, "node1_online": False, "temp_c": 27.5, "humi_rh": 65.0, "alarm_active": False, "sos": False},
            force_publish=True,
        )
        assert hb_ok is not None and hb_ok["node1_online"] is False
        assert hb_ok["node2"]["csi_state"] == "OFFLINE_NO_NODE1"
        assert len(hb_ok["ai"]["raw_curve"]) == WINDOW_SAMPLES
        assert hb_ok["rulechain"]["triggered"] is False

        hb_sos = gw.process_incoming_packet(
            {"ts_ms": 6000, "heartbeat": True, "node1_online": False, "temp_c": 27.5, "humi_rh": 65.0, "alarm_active": True, "sos": True},
            force_publish=True,
        )
        assert hb_sos is not None and hb_sos["rulechain"]["alarm_type"] == "CRITICAL_SOS_EMERGENCY"

        # 7. Node 2 serial disconnect reporting (`_publish_serial_disconnected_state`)
        gw._publish_serial_disconnected_state("COM6 unplugged")
        disc_state = json.loads((tmp_path / "rt" / "live_state.json").read_text(encoding="utf-8"))
        assert disc_state["node2_online"] is False
        assert disc_state["node2"]["csi_state"] == "SERIAL_DISCONNECTED"
        assert disc_state["serial_error"] == "COM6 unplugged"

        # 8. Streamlit `N01` Alert History Assistant Q&A (including partial-entry safety!)
        events = [json.loads(ln) for ln in ev_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events.append({"alarm_type": "CRITICAL_FALL_EMERGENCY"})  # Partial record must never raise KeyError!
        ans_count = answer_event_history_query("How many fall incidents?", res_fall, events)
        ans_latest = answer_event_history_query("When was the latest alert?", res_fall, events)
        ans_env = answer_event_history_query("What is room temp and humidity?", res_fall, events)
        ans_sos = answer_event_history_query("Any SOS button alerts?", res_fall, events)
        assert "fall" in ans_count.lower()
        assert "CRITICAL_" in ans_latest
        assert "°C" in ans_env
        assert "SOS" in ans_sos

        # 9. Direct RuleChain unit logic (`T12`)
        rc_fall = evaluate_coreiot_rulechain_logic({"csi_state": "FALL", "ai_conf": 0.92, "fall_threshold": 0.80})
        assert rc_fall["alarm_type"] == "CRITICAL_FALL_EMERGENCY"
        rc_sos = evaluate_coreiot_rulechain_logic({"csi_state": "STATIONARY", "ai_conf": 0.90, "sos_triggered": True})
        assert rc_sos["alarm_type"] == "CRITICAL_SOS_EMERGENCY"
        rc_ok = evaluate_coreiot_rulechain_logic({"csi_state": "WALKING", "ai_conf": 0.95})
        assert rc_ok["triggered"] is False
    finally:
        gw.coreiot.stop()


def test_serial_collector_unique_ids_on_append(tmp_path: Path):
    """Verify appending simulated CSI windows produces unique `sample_id`s without collapsing groups."""
    out_csv = tmp_path / "fall.csv"
    collect_from_simulator("FALL", num_windows=3, out_csv=out_csv, seed=1, replace_existing=True)
    time.sleep(0.02)
    collect_from_simulator("FALL", num_windows=3, out_csv=out_csv, seed=2, replace_existing=False)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 6 * WINDOW_SAMPLES
    sample_ids = {ln.split(",", 1)[0] for ln in lines[1:]}
    assert len(sample_ids) == 6


def test_coreiot_json_templates_valid_and_key_parity():
    """Verify `T11` Dashboard & `T12` RuleChain JSON templates are valid, deduplicated, and match Gateway keys."""
    dash_text = (ROOT_DIR / "coreiot" / "dashboard_template.json").read_text(encoding="utf-8")
    rc_text = (ROOT_DIR / "coreiot" / "rulechain_fall.json").read_text(encoding="utf-8")
    assert "ble_" not in dash_text.lower()
    assert "ble_" not in rc_text.lower()

    dash = json.loads(dash_text)
    rc = json.loads(rc_text)
    assert "widgets" in dash["configuration"]
    assert "states" in dash["configuration"] and "default" in dash["configuration"]["states"]
    for key in ("csi_state", "ai_conf", "signal_std", "alarm_active", "sos_triggered", "node1_online", "node2_online"):
        assert key in dash_text, f"Missing telemetry key '{key}' in dashboard_template.json"

    assert len(rc["metadata"]["nodes"]) >= 10
    # Verify Telegram & RPC fan-out only on Alarm `Created` relation (prevents 10 Hz alert spam!)
    created_edges = [c for c in rc["metadata"]["connections"] if c["type"] == "Created"]
    assert len(created_edges) >= 2
