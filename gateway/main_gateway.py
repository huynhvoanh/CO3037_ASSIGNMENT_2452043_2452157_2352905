"""
PC Local IoT Gateway Main Service (`T08`, `T09`, `T12`, `T13`, `T15`, `N01`) — Hardened v1.3.

Workflow:
  1. Receives 20 Hz CSI (52 amplitudes) + DHT20 temperature/humidity from YoloUNO #2
     via USB Serial (`115200 bps` with auto-reconnect) OR from `VirtualYoloUnoCluster`.
  2. Buffers 40 frames (2.0 s), runs 4-stage AGC+Hampel+LPF denoising + 20-feature pure-CPU
     Random Forest (`GatewayFallAI`), and applies thread-safe Fast-Attack EMA + Hysteresis.
  3. Evaluates alert condition (`FALL` or `SOS`), logs incidents to `event_log.jsonl` (`N01`),
     dispatches non-blocking Telegram alert (`T13`), sends `RPC:ALARM:1/0` & `RPC:STATE:*`
     to Node 2 (`T08`), and syncs real telemetry/attributes/RPC with CoreIOT MQTT (`T15`).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import serial
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
for _sub in (ROOT_DIR / "ai_training", ROOT_DIR / "gateway"):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

from coreiot_sync import (  # noqa: E402
    CoreIOTGatewaySync,
    TelegramAlertClient,
    evaluate_coreiot_rulechain_logic,
    load_dotenv_safe,
)
from csi_signal_features import CLASS_NAMES, NUM_SUBCARRIERS, WINDOW_SAMPLES  # noqa: E402
from gateway_ai import GatewayFallAI  # noqa: E402
from virtual_node_simulator import VirtualYoloUnoCluster  # noqa: E402


def _parse_bool(val: Any, default: bool = False) -> bool:
    """Safely parse CoreIOT Switch / RPC params (bool, int, str, or nested dict)."""
    if isinstance(val, dict):
        for key in ("active", "alarm_active", "value", "enabled", "state", "params"):
            if key in val:
                return _parse_bool(val[key], default=default)
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "on", "yes"):
            return True
        if s in ("0", "false", "off", "no"):
            return False
    return default


def load_gateway_config(config_path: Path | str | None = None) -> dict:
    """Load YAML config safely (with `.env` environment overrides where explicitly set)."""
    load_dotenv_safe()
    if config_path is None:
        cfg_real = ROOT_DIR / "gateway" / "config.yaml"
        cfg_ex = ROOT_DIR / "gateway" / "config.example.yaml"
        target = cfg_real if cfg_real.exists() else cfg_ex
    else:
        target = Path(config_path)

    raw = yaml.safe_load(target.read_text(encoding="utf-8")) if target.exists() else {}
    cfg = raw if isinstance(raw, dict) else {}
    gw = cfg.setdefault("gateway", {})
    ci = cfg.setdefault("coreiot", {})

    # Optional `.env` overrides (only when explicitly non-empty and non-placeholder)
    if config_path is None:
        env_mode = os.environ.get("GATEWAY_SOURCE_MODE", "").strip().lower()
        if env_mode in ("serial", "simulator"):
            gw["source_mode"] = env_mode
        env_port = os.environ.get("SERIAL_PORT", "").strip()
        if env_port:
            gw["serial_port"] = env_port
        env_baud = os.environ.get("SERIAL_BAUDRATE", "").strip()
        if env_baud.isdigit():
            gw["serial_baudrate"] = int(env_baud)
        env_sim_host = os.environ.get("SIMULATOR_TCP_HOST", "").strip()
        if env_sim_host:
            gw["simulator_tcp_host"] = env_sim_host
        env_sim_port = os.environ.get("SIMULATOR_TCP_PORT", "").strip()
        if env_sim_port.isdigit():
            gw["simulator_tcp_port"] = int(env_sim_port)
        env_tls = os.environ.get("COREIOT_USE_TLS", "").strip().lower()
        if env_tls in ("1", "true", "yes", "on"):
            ci["use_tls"] = True
        elif env_tls in ("0", "false", "no", "off"):
            ci["use_tls"] = False

    return cfg


class LocalIoTGatewayService:
    """End-to-end PC Local IoT Gateway service (`T08`, `T09`, `T13`, `T15`, `N01`)."""

    def __init__(self, config: dict | None = None) -> None:
        self.cfg = config if config is not None else load_gateway_config()
        gw_cfg = self.cfg.get("gateway", {}) or {}
        ai_cfg = self.cfg.get("ai_engine", {}) or {}
        ci_cfg = self.cfg.get("coreiot", {}) or {}
        tg_cfg = self.cfg.get("telegram_alert", {}) or {}

        self.source_mode: str = str(gw_cfg.get("source_mode", "simulator"))
        self.serial_port: str = str(gw_cfg.get("serial_port", "COM6"))
        self.serial_baud: int = int(gw_cfg.get("serial_baudrate", 115200))
        self.sim_host: str = str(gw_cfg.get("simulator_tcp_host", "127.0.0.1"))
        self.sim_port: int = int(gw_cfg.get("simulator_tcp_port", 19550))
        self.telemetry_interval: float = float(gw_cfg.get("telemetry_interval_sec", 1.0))

        self.runtime_dir = Path(gw_cfg.get("runtime_dir", "gateway/runtime"))
        if not self.runtime_dir.is_absolute():
            self.runtime_dir = ROOT_DIR / self.runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        self.fall_threshold = float(ai_cfg.get("fall_threshold", 0.80))
        self.los_tripwire_mode: bool = bool(ai_cfg.get("los_tripwire_mode", False))
        self.tripwire_std_threshold: float = float(
            np.clip(float(ai_cfg.get("tripwire_std_threshold", 0.85)), 0.45, 3.00)
        )
        model_rel = Path(ai_cfg.get("model_path", "ai_training/models/fall_rf_model.joblib"))
        model_abs = model_rel if model_rel.is_absolute() else (ROOT_DIR / model_rel)
        self.ai_engine = GatewayFallAI(model_path=model_abs)

        self.telegram = TelegramAlertClient(
            bot_token=str(tg_cfg.get("bot_token", "")),
            chat_id=str(tg_cfg.get("chat_id", "")),
            cooldown_sec=float(tg_cfg.get("cooldown_seconds", 15.0)),
            journal_path=self.runtime_dir / "telegram_alerts.jsonl",
            enabled=bool(tg_cfg.get("enabled", True)),
        )

        self.coreiot = CoreIOTGatewaySync(
            host=str(ci_cfg.get("host", "app.coreiot.io")),
            port=int(ci_cfg.get("port", 1883)),
            gateway_token=str(ci_cfg.get("gateway_token", "")),
            node1_name=str(ci_cfg.get("node1_device_name", "YoloUNO_Node1_Tx")),
            node2_name=str(ci_cfg.get("node2_device_name", "YoloUNO_Node2_Rx")),
            device_profile=str(ci_cfg.get("device_profile", "Smart_Room_Fall_Profile")),
            runtime_dir=self.runtime_dir,
            on_rpc_callback=self.handle_downlink_rpc,
            use_tls=bool(ci_cfg.get("use_tls", False)),
            mock_if_placeholder_token=bool(ci_cfg.get("mock_if_placeholder_token", True)),
        )

        self._state_lock = threading.Lock()
        self._csi_ring: deque[np.ndarray] = deque(maxlen=WINDOW_SAMPLES)
        self._history_ring: deque[dict] = deque(maxlen=60)
        self._downlink_queue: deque[str] = deque(maxlen=64)
        self._events_log_path = self.runtime_dir / "event_log.jsonl"
        self._live_state_path = self.runtime_dir / "live_state.json"
        self._ui_cmd_path = self.runtime_dir / "ui_commands.jsonl"

        self._last_event_ts: float = 0.0
        self._last_pub_ts: float = 0.0
        self._last_rpc_alarm_ts: float = 0.0
        self._alarm_active: bool = False
        self._last_sent_state: str = ""
        self._prev_alert_type: str = "NORMAL"
        self._frame_counter: int = 0

        self._ema_probs: np.ndarray | None = None
        self._stable_state: str = "EMPTY"
        self._pending_state: str = ""
        self._pending_count: int = 0
        self._fall_streak: int = 0
        self._fall_hold_until: float = 0.0
        self._mute_suppress_until: float = 0.0
        self._last_err_log_ts: float = 0.0

        self._stop_evt = threading.Event()
        self._virtual_sim: VirtualYoloUnoCluster | None = None

    def _reset_stabilizer_locked(self) -> None:
        self._ema_probs = None
        self._stable_state = "EMPTY"
        self._pending_state = ""
        self._pending_count = 0
        self._fall_streak = 0
        self._fall_hold_until = 0.0

    def _clear_fall_latch_locked(self, now: float, suppress_sec: float = 3.0) -> None:
        """Clear FALL latch & suppress residual ring-buffer fall frames right after Mute."""
        self._fall_hold_until = 0.0
        self._fall_streak = 0
        self._mute_suppress_until = max(self._mute_suppress_until, now + suppress_sec)
        if self._ema_probs is not None:
            self._ema_probs[3] = 0.0
            s = float(np.sum(self._ema_probs))
            if s > 1e-6:
                self._ema_probs = self._ema_probs / s
            else:
                self._ema_probs = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        if self._stable_state == "FALL":
            self._stable_state = "STATIONARY"

    def _coreiot_meta(self) -> dict:
        return {
            "coreiot_published": self.coreiot.published_count,
            "coreiot_connected": bool(self.coreiot.connected),
            "coreiot_status": self.coreiot.connection_status,
            "coreiot_error": self.coreiot.last_error,
            "coreiot_mode": "OFFLINE_MOCK_SYNC" if self.coreiot.is_mock_mode else "LIVE_CLOUD",
        }

    def poll_ui_commands(self) -> None:
        """Atomically drain `ui_commands.jsonl` via rename so no UI click is lost mid-read."""
        if not self._ui_cmd_path.exists():
            return
        proc_path = self._ui_cmd_path.with_suffix(".processing")
        try:
            self._ui_cmd_path.replace(proc_path)
            raw_lines = proc_path.read_text(encoding="utf-8").splitlines()
            proc_path.unlink(missing_ok=True)
        except OSError:
            return
        for ln in raw_lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                cmd = json.loads(ln)
            except json.JSONDecodeError:
                continue
            method = str(cmd.get("method", ""))
            params = cmd.get("params", {})
            if method:
                try:
                    self.handle_downlink_rpc(self.coreiot.node2_name, method, params)
                except Exception as exc:
                    print(f"[Gateway T08] UI command error ({method}): {exc}")

    def handle_downlink_rpc(
        self,
        device: str,
        method: str,
        params: Any,
        publish_sync: bool = True,
    ) -> Any:
        """
        Handle downlink RPC commands from CoreIOT Dashboard Switch / RuleChain / Streamlit UI (`T08`, `T11`):
          - `getAlarm` / `getValue` / `getState` / `getAlarmState` -> returns current bool alarm state
          - `setAlarm` / `alarm` / `setValue` / `setState`         -> toggles Node 2 alert + syncs CoreIOT
          - `setFallThreshold` / `fall_threshold`                  -> updates AI fall threshold
          - `sharedAttributesUpdate`                               -> applies shared attribute updates
        """
        now = time.time()
        with self._state_lock:
            if method in ("getAlarm", "getValue", "getState", "getAlarmState"):
                return bool(self._alarm_active)

            val = params.get("value", params) if isinstance(params, dict) else params
            cmd_line = ""
            alarm_changed = False
            threshold_changed = False

            if method in ("setAlarm", "alarm", "setValue", "setState"):
                on = _parse_bool(params, default=False)
                self._alarm_active = on
                self._last_rpc_alarm_ts = now
                alarm_changed = True
                cmd_line = f"RPC:ALARM:{1 if on else 0}"
                if not on:
                    self._clear_fall_latch_locked(now, suppress_sec=3.0)
            elif method in ("setFallThreshold", "fall_threshold"):
                raw_th = (
                    val.get("fall_threshold", val.get("threshold", 0.80))
                    if isinstance(val, dict)
                    else val
                )
                self.fall_threshold = float(np.clip(float(raw_th), 0.50, 0.95))
                threshold_changed = True
            elif method == "setTripwire" and isinstance(params, dict):
                if "enabled" in params:
                    self.los_tripwire_mode = _parse_bool(params["enabled"], default=self.los_tripwire_mode)
                if "std_threshold" in params:
                    self.tripwire_std_threshold = float(
                        np.clip(float(params["std_threshold"]), 0.45, 3.00)
                    )
                self._fall_hold_until = 0.0
                self._fall_streak = 0
            elif method == "sharedAttributesUpdate" and isinstance(params, dict):
                if "fall_threshold" in params:
                    self.fall_threshold = float(np.clip(float(params["fall_threshold"]), 0.50, 0.95))
                if "alarm_active" in params:
                    on = _parse_bool(params["alarm_active"], default=False)
                    self._alarm_active = on
                    self._last_rpc_alarm_ts = now
                    alarm_changed = True
                    cmd_line = f"RPC:ALARM:{1 if on else 0}"
                    if not on:
                        self._clear_fall_latch_locked(now, suppress_sec=3.0)

            alarm_snap = self._alarm_active
            th_snap = self.fall_threshold
            if cmd_line:
                self._downlink_queue.append(cmd_line + "\n")

        if threshold_changed and publish_sync:
            self.coreiot.publish_gateway_attributes({"fall_threshold": th_snap})
        if cmd_line:
            if self._virtual_sim is not None:
                self._virtual_sim.apply_rpc_line(cmd_line)
            if alarm_changed:
                self.coreiot.publish_gateway_attributes({"alarm_active": alarm_snap})
                if publish_sync:
                    self.coreiot.publish_device_telemetry(
                        self.coreiot.node2_name,
                        {"alarm_active": alarm_snap},
                    )
        return {
            "ok": True,
            "success": True,
            "alarm_active": alarm_snap,
            "value": alarm_snap,
            "device": device,
            "executed_rpc": cmd_line,
        }

    def _write_live_state_atomic(self, live_obj: dict) -> None:
        """Windows-safe atomic write for `live_state.json` with short PermissionError retry."""
        payload = json.dumps(live_obj, ensure_ascii=False)
        tmp_path = self._live_state_path.with_suffix(".tmp")
        try:
            tmp_path.write_text(payload, encoding="utf-8")
        except OSError:
            return
        for _ in range(5):
            try:
                tmp_path.replace(self._live_state_path)
                return
            except PermissionError:
                time.sleep(0.02)
            except OSError:
                break
        try:
            self._live_state_path.write_text(payload, encoding="utf-8")
        except OSError:
            pass

    def _publish_serial_disconnected_state(self, err_msg: str) -> None:
        """Report Node 2 USB Serial disconnect to Streamlit & CoreIOT while waiting to auto-reconnect."""
        now = time.time()
        with self._state_lock:
            alarm_snap = self._alarm_active
            th_snap = self.fall_threshold
        node1_telemetry = {"node1_online": False, "pkt_loss_pct": 100.0}
        node2_telemetry = {
            "node1_online": False,
            "node2_online": False,
            "csi_state": "SERIAL_DISCONNECTED",
            "ai_conf": 0.0,
            "signal_std": 0.0,
            "signal_range": 0.0,
            "fall_threshold": th_snap,
            "sos_triggered": False,
            "alarm_active": alarm_snap,
            "ai_infer_ms": 0.0,
        }
        if (now - self._last_pub_ts) >= max(self.telemetry_interval, 2.0):
            self._last_pub_ts = now
            self.coreiot.publish_gateway_telemetry(node1_telemetry, node2_telemetry)

        live_obj = {
            "updated_ts": round(now, 3),
            "source_mode": self.source_mode,
            "scenario": "SERIAL_DISCONNECTED",
            "node1_online": False,
            "node2_online": False,
            "serial_error": err_msg,
            "node1": node1_telemetry,
            "node2": node2_telemetry,
            "ai": {
                "state": "SERIAL_DISCONNECTED",
                "confidence": 0.0,
                "probs": [0.0, 0.0, 0.0, 0.0],
                "signal_std": 0.0,
                "signal_range": 0.0,
                "activity_curve": [0.0] * WINDOW_SAMPLES,
                "raw_curve": [0.0] * WINDOW_SAMPLES,
                "infer_ms": 0.0,
                "model_name": self.ai_engine.model_name,
            },
            "rulechain": {"triggered": False, "alarm_type": "NORMAL", "ai_conf": 0.0, "telegram_text": ""},
            "alarm_active": alarm_snap,
            **self._coreiot_meta(),
            "history": list(self._history_ring),
        }
        self._write_live_state_atomic(live_obj)

    def _record_alert_event(self, alarm_type: str, ai_res: dict, rule_res: dict, node_pkt: dict) -> dict | None:
        """Append incident entry to `event_log.jsonl` for Streamlit history assistant (`N01`)."""
        now = time.time()
        if (now - self._last_event_ts) < 6.0:
            return None
        self._last_event_ts = now

        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "alarm_type": alarm_type,
            "state": ai_res["state"],
            "ai_conf": ai_res["confidence"],
            "signal_std": ai_res["signal_std"],
            "signal_range": ai_res["signal_range"],
            "temp_c": round(float(node_pkt.get("temp_c", 27.5)), 2),
            "humi_rh": round(float(node_pkt.get("humi_rh", 65.0)), 2),
            "telegram_text": rule_res["telegram_text"],
        }
        try:
            with self._events_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return entry

    def _stabilize_stream_prediction(self, ai_res: dict, now: float) -> dict:
        """
        Thread-safe Fast-Attack EMA + Hysteresis + 2-Vote Streak + 3.5s FALL Latch
        with post-Mute suppression for live 20 Hz serial streaming.
        """
        raw_probs = np.asarray(ai_res.get("probs", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        if raw_probs.shape[0] != len(CLASS_NAMES):
            return ai_res

        with self._state_lock:
            # --- HOTFIX: Sensitive LOS Tripwire Mode (ANY disturbance across Node 1 <-> Node 2 line -> FALL!) ---
            if self.los_tripwire_mode:
                sig_std = float(ai_res.get("signal_std", 0.0))
                sig_range = float(ai_res.get("signal_range", 0.0))
                act_curve = ai_res.get("activity_curve", [])
                recent_peak = float(max(act_curve[-8:])) if len(act_curve) >= 8 else (float(max(act_curve)) if act_curve else 0.0)

                th_std = self.tripwire_std_threshold
                th_range = th_std * 3.8
                th_peak = th_std * 1.45
                los_disturbed = (sig_std >= th_std) or (sig_range >= th_range) or (recent_peak >= th_peak)

                if now >= self._mute_suppress_until and los_disturbed:
                    self._stable_state = "FALL"
                    self._fall_hold_until = now + 3.5
                    disp_conf = 0.96
                    ema_list = [0.01, 0.01, 0.02, 0.96]
                elif now < self._fall_hold_until:
                    self._stable_state = "FALL"
                    disp_conf = max(0.90, self.fall_threshold)
                    ema_list = [0.02, 0.03, 0.05, 0.90]
                else:
                    if sig_std < (th_std * 0.62):
                        self._stable_state = "EMPTY"
                        disp_conf = 0.94
                        ema_list = [0.94, 0.05, 0.01, 0.0]
                    else:
                        self._stable_state = "STATIONARY"
                        disp_conf = 0.88
                        ema_list = [0.09, 0.88, 0.03, 0.0]
                stabilized = dict(ai_res)
                stabilized["state"] = self._stable_state
                stabilized["confidence"] = round(disp_conf, 4)
                stabilized["probs"] = ema_list
                return stabilized

            if self._ema_probs is None or self._frame_counter <= WINDOW_SAMPLES:
                self._ema_probs = raw_probs.copy()
                self._stable_state = str(ai_res["state"])
                self._pending_state = ""
                self._pending_count = 0
                is_init_fall = (
                    self._stable_state == "FALL"
                    and float(raw_probs[3]) >= 0.70
                    and now >= self._mute_suppress_until
                )
                self._fall_streak = 1 if is_init_fall else 0
                self._fall_hold_until = (now + 3.5) if is_init_fall else 0.0
                return ai_res

            # Asymmetric EMA: fast attack for real FALL, smooth damping for noisy RF frames
            if raw_probs[3] >= 0.60 and now >= self._mute_suppress_until:
                alpha = 0.75
            elif float(np.max(raw_probs)) >= 0.82:
                alpha = 0.60
            else:
                alpha = 0.30

            self._ema_probs = alpha * raw_probs + (1.0 - alpha) * self._ema_probs
            if now < self._mute_suppress_until:
                self._ema_probs[3] = min(self._ema_probs[3], 0.15)
            ema = self._ema_probs / (float(np.sum(self._ema_probs)) + 1e-9)

            top_non_fall_idx = int(np.argmax(ema[:3]))
            top_state = CLASS_NAMES[top_non_fall_idx]
            top_conf = float(ema[top_non_fall_idx])

            if now >= self._mute_suppress_until and (float(raw_probs[3]) >= 0.68 or float(ema[3]) >= 0.65):
                self._fall_streak += 1
            else:
                self._fall_streak = 0

            # 1. Confirmed FALL attack (2 consecutive windows ~0.2s, or >=0.85 EMA) & 3.5s latch
            if now >= self._mute_suppress_until and (
                (self._fall_streak >= 2 and float(ema[3]) >= 0.70) or float(ema[3]) >= 0.85
            ):
                self._stable_state = "FALL"
                self._pending_state = ""
                self._pending_count = 0
                self._fall_hold_until = now + 3.5
                disp_conf = max(float(ema[3]), float(raw_probs[3]))
            elif now < self._fall_hold_until:
                self._stable_state = "FALL"
                disp_conf = max(float(ema[3]), self.fall_threshold)
            else:
                # 2. Hysteresis strictly across non-FALL states (EMPTY/STATIONARY/WALKING)
                if self._stable_state == "FALL":
                    self._stable_state = top_state
                    self._pending_state = ""
                    self._pending_count = 0
                elif top_state == self._stable_state:
                    self._pending_state = ""
                    self._pending_count = 0
                else:
                    cur_idx = CLASS_NAMES.index(self._stable_state)
                    cur_prob = float(ema[cur_idx])
                    margin = top_conf - cur_prob
                    if top_conf >= 0.68 and margin >= 0.15:
                        self._stable_state = top_state
                        self._pending_state = ""
                        self._pending_count = 0
                    elif margin >= 0.08:
                        if self._pending_state == top_state:
                            self._pending_count += 1
                        else:
                            self._pending_state = top_state
                            self._pending_count = 1
                        if self._pending_count >= 2:
                            self._stable_state = top_state
                            self._pending_state = ""
                            self._pending_count = 0
                    else:
                        self._pending_state = ""
                        self._pending_count = 0
                disp_conf = float(ema[CLASS_NAMES.index(self._stable_state)])

            stable_snap = self._stable_state
            ema_list = [round(float(p), 4) for p in ema]

        stabilized = dict(ai_res)
        stabilized["state"] = stable_snap
        stabilized["confidence"] = round(disp_conf, 4)
        stabilized["probs"] = ema_list
        return stabilized

    def process_incoming_packet(self, pkt: dict, force_publish: bool = False) -> dict | None:
        """
        Process a JSON packet from Node 2 (Heartbeat or 20 Hz CSI frame / 40-frame window).
        """
        temp_c = float(pkt.get("temp_c", 27.5))
        humi_rh = float(pkt.get("humi_rh", 65.0))
        node1_online = bool(pkt.get("node1_online", True))
        now = time.time()

        # Sync local hardware button mute/SOS back to Gateway & CoreIOT
        hw_attr_sync = None
        with self._state_lock:
            if "alarm_active" in pkt and (now - self._last_rpc_alarm_ts) > 1.2:
                hw_alarm = bool(pkt.get("alarm_active", False))
                if hw_alarm != self._alarm_active:
                    was_on = self._alarm_active
                    self._alarm_active = hw_alarm
                    if was_on and not hw_alarm:
                        self._clear_fall_latch_locked(now, suppress_sec=3.0)
                    hw_attr_sync = self._alarm_active
            th_snap = self.fall_threshold
            alarm_snap = self._alarm_active
        if hw_attr_sync is not None:
            self.coreiot.publish_gateway_attributes({"alarm_active": hw_attr_sync})

        # Heartbeat mode when Node 1 is unplugged (Node 2 & SOS remain live!)
        if pkt.get("heartbeat") is True and "amps_52" not in pkt:
            self._csi_ring.clear()
            self._frame_counter = 0
            with self._state_lock:
                self._reset_stabilizer_locked()
            if self.source_mode == "serial" and self._last_sent_state != "OFFLINE_NO_NODE1":
                self._last_sent_state = "OFFLINE_NO_NODE1"
                self._downlink_queue.append("RPC:STATE:OFFLINE_NO_NODE1\n")

            ai_res = {
                "state": "OFFLINE_NO_NODE1",
                "confidence": 0.0,
                "probs": [0.0, 0.0, 0.0, 0.0],
                "signal_std": 0.0,
                "signal_range": 0.0,
                "activity_curve": [0.0] * WINDOW_SAMPLES,
                "raw_curve": [0.0] * WINDOW_SAMPLES,
                "infer_ms": 0.0,
                "model_name": self.ai_engine.model_name,
            }
            node1_telemetry = {
                "node1_online": False,
                "room_temp_c": temp_c,
                "room_humi_rh": humi_rh,
                "espnow_channel": 6,
                "pkt_loss_pct": 100.0,
            }
            node2_telemetry = {
                "node1_online": False,
                "node2_online": True,
                "csi_state": "OFFLINE_NO_NODE1",
                "ai_conf": 0.0,
                "signal_std": 0.0,
                "signal_range": 0.0,
                "room_temp_c": temp_c,
                "room_humi_rh": humi_rh,
                "fall_threshold": th_snap,
                "sos_triggered": bool(pkt.get("sos", False)),
                "alarm_active": alarm_snap,
                "ai_infer_ms": 0.0,
            }

            rule_res = evaluate_coreiot_rulechain_logic(node2_telemetry)
            alert_rising = rule_res["triggered"] and (rule_res["alarm_type"] != self._prev_alert_type)
            self._prev_alert_type = rule_res["alarm_type"] if rule_res["triggered"] else "NORMAL"

            if rule_res["triggered"]:
                self._record_alert_event(rule_res["alarm_type"], ai_res, rule_res, pkt)
                self.telegram.send_alert(rule_res["alarm_type"], rule_res["telegram_text"])
                if not alarm_snap:
                    self.handle_downlink_rpc(
                        self.coreiot.node2_name,
                        "setAlarm",
                        {"active": True},
                        publish_sync=False,
                    )
                    with self._state_lock:
                        alarm_snap = self._alarm_active
                node2_telemetry["alarm_active"] = alarm_snap

            if force_publish or alert_rising or (now - self._last_pub_ts) >= self.telemetry_interval:
                self._last_pub_ts = now
                self.coreiot.publish_gateway_telemetry(node1_telemetry, node2_telemetry)

            live_obj = {
                "updated_ts": round(now, 3),
                "source_mode": self.source_mode,
                "scenario": "NODE1_OFFLINE_HEARTBEAT",
                "node1_online": False,
                "node2_online": True,
                "node1": node1_telemetry,
                "node2": node2_telemetry,
                "ai": ai_res,
                "rulechain": rule_res,
                "alarm_active": alarm_snap,
                **self._coreiot_meta(),
                "history": list(self._history_ring),
            }
            self._write_live_state_atomic(live_obj)
            return live_obj

        amps_raw = np.asarray(pkt.get("amps_52", []), dtype=np.float32)
        is_streaming_frame = False
        if amps_raw.ndim == 2 and amps_raw.shape == (WINDOW_SAMPLES, NUM_SUBCARRIERS):
            amps_40x52 = amps_raw
        elif amps_raw.ndim == 1 and amps_raw.shape[0] == NUM_SUBCARRIERS:
            is_streaming_frame = True
            self._csi_ring.append(amps_raw)
            self._frame_counter += 1
            if len(self._csi_ring) < WINDOW_SAMPLES or (self._frame_counter % 2) != 0:
                return None
            amps_40x52 = np.stack(list(self._csi_ring), axis=0)
        else:
            return None

        ai_res = self.ai_engine.predict_window(amps_40x52)
        if is_streaming_frame:
            ai_res = self._stabilize_stream_prediction(ai_res, now)

        with self._state_lock:
            th_snap = self.fall_threshold
            alarm_snap = self._alarm_active

        node1_telemetry = {
            "node1_online": node1_online,
            "room_temp_c": temp_c,
            "room_humi_rh": humi_rh,
            "espnow_channel": 6,
            "pkt_loss_pct": float(pkt.get("pkt_loss_pct", 0.0)),
        }
        node2_telemetry = {
            "node1_online": node1_online,
            "node2_online": True,
            "csi_state": ai_res["state"],
            "ai_conf": ai_res["confidence"],
            "signal_std": ai_res["signal_std"],
            "signal_range": ai_res["signal_range"],
            "room_temp_c": temp_c,
            "room_humi_rh": humi_rh,
            "fall_threshold": th_snap,
            "sos_triggered": bool(pkt.get("sos", False)),
            "alarm_active": alarm_snap,
            "ai_infer_ms": ai_res["infer_ms"],
        }

        rule_res = evaluate_coreiot_rulechain_logic(node2_telemetry)
        if self.source_mode == "serial" and ai_res["state"] != self._last_sent_state:
            self._last_sent_state = str(ai_res["state"])
            self._downlink_queue.append(f"RPC:STATE:{self._last_sent_state}\n")

        # Rising-edge alert detection -> prevents 10 Hz MQTT/Telegram/RPC flood during 3.5s FALL latch!
        alert_rising = rule_res["triggered"] and (rule_res["alarm_type"] != self._prev_alert_type)
        self._prev_alert_type = rule_res["alarm_type"] if rule_res["triggered"] else "NORMAL"

        if rule_res["triggered"]:
            if alert_rising or not alarm_snap:
                self._record_alert_event(rule_res["alarm_type"], ai_res, rule_res, pkt)
                self.telegram.send_alert(rule_res["alarm_type"], rule_res["telegram_text"])
                if not alarm_snap:
                    self.handle_downlink_rpc(
                        self.coreiot.node2_name,
                        "setAlarm",
                        {"active": True},
                        publish_sync=False,
                    )
                    with self._state_lock:
                        alarm_snap = self._alarm_active
            node2_telemetry["alarm_active"] = alarm_snap

        if force_publish or alert_rising or (now - self._last_pub_ts) >= self.telemetry_interval:
            self._last_pub_ts = now
            self.coreiot.publish_gateway_telemetry(node1_telemetry, node2_telemetry)

        self._history_ring.append(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "signal_std": ai_res["signal_std"],
                "signal_range": ai_res["signal_range"],
                "temp_c": temp_c,
                "humi_rh": humi_rh,
                "state": ai_res["state"],
            }
        )

        live_obj = {
            "updated_ts": round(now, 3),
            "source_mode": self.source_mode,
            "scenario": pkt.get("scenario_ground_truth", "LIVE_SERIAL"),
            "node1_online": node1_online,
            "node2_online": True,
            "node1": node1_telemetry,
            "node2": node2_telemetry,
            "ai": ai_res,
            "rulechain": rule_res,
            "alarm_active": alarm_snap,
            **self._coreiot_meta(),
            "history": list(self._history_ring),
        }
        self._write_live_state_atomic(live_obj)
        return live_obj

    def _flush_serial_downlink(self, ser: serial.Serial) -> None:
        while self._downlink_queue:
            cmd = self._downlink_queue[0]
            ser.write(cmd.encode("utf-8"))
            ser.flush()
            self._downlink_queue.popleft()

    def run_forever(self, max_steps: int | None = None) -> None:
        self.coreiot.start()
        with self._state_lock:
            init_attrs = {
                "fall_threshold": self.fall_threshold,
                "ai_model": self.ai_engine.model_name,
                "alarm_active": self._alarm_active,
            }
        self.coreiot.publish_gateway_attributes(init_attrs)

        steps = 0
        if self.source_mode == "serial":
            print(f"[Gateway T08] Serial auto-reconnect enabled on {self.serial_port} @ {self.serial_baud} bps...")
            try:
                while not self._stop_evt.is_set():
                    try:
                        with serial.Serial(self.serial_port, self.serial_baud, timeout=0.5) as ser:
                            print(
                                f"[Gateway T08/T09] Connected to YoloUNO #2 on {self.serial_port}! "
                                f"Waiting for 20 Hz CSI / Heartbeat (Model={self.ai_engine.model_name})"
                            )
                            while not self._stop_evt.is_set():
                                self.poll_ui_commands()
                                self._flush_serial_downlink(ser)
                                line = ser.readline().decode("utf-8", errors="ignore").strip()
                                if not line.startswith("{"):
                                    continue
                                try:
                                    pkt = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                try:
                                    res = self.process_incoming_packet(pkt)
                                except Exception as exc:
                                    now_err = time.time()
                                    if (now_err - self._last_err_log_ts) >= 5.0:
                                        self._last_err_log_ts = now_err
                                        print(f"[Gateway T08] Packet processing error: {exc}")
                                    continue
                                self._flush_serial_downlink(ser)
                                if res is not None:
                                    steps += 1
                                    if max_steps and steps >= max_steps:
                                        return
                    except (serial.SerialException, OSError) as exc:
                        self._csi_ring.clear()
                        self._frame_counter = 0
                        self._last_sent_state = ""
                        with self._state_lock:
                            self._reset_stabilizer_locked()
                        print(f"[Gateway T08] Serial disconnected ({exc}). Reconnecting to {self.serial_port} in 2.0s...")
                        self._publish_serial_disconnected_state(str(exc))
                        self.poll_ui_commands()
                        self._stop_evt.wait(2.0)
            finally:
                self.coreiot.stop()
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(1.0)
                sock.connect((self.sim_host, self.sim_port))
            except OSError:
                sock.close()
                self._virtual_sim = VirtualYoloUnoCluster(
                    tcp_host=self.sim_host,
                    tcp_port=self.sim_port,
                    control_file=self.runtime_dir / "simulator_control.json",
                )
                self._virtual_sim.start_background(step_interval_sec=0.40)
                time.sleep(0.15)
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((self.sim_host, self.sim_port))

            print(
                f"[Gateway T08/T09] Connected to Virtual YoloUNO Stream | "
                f"Model={self.ai_engine.model_name}"
            )
            sock.settimeout(1.0)
            rx_buf = ""
            try:
                while not self._stop_evt.is_set():
                    self.poll_ui_commands()
                    while self._downlink_queue:
                        cmd = self._downlink_queue.popleft()
                        if self._virtual_sim is None:
                            sock.sendall(cmd.encode("utf-8"))
                    try:
                        chunk = sock.recv(8192)
                    except (socket.timeout, TimeoutError):
                        continue
                    if not chunk:
                        break
                    rx_buf += chunk.decode("utf-8", errors="ignore")
                    while "\n" in rx_buf:
                        line, rx_buf = rx_buf.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        try:
                            pkt = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        res = self.process_incoming_packet(pkt)
                        if res is not None:
                            steps += 1
                            if max_steps and steps >= max_steps:
                                return
            finally:
                sock.close()
                if self._virtual_sim is not None:
                    self._virtual_sim.stop()
                self.coreiot.stop()

    def stop(self) -> None:
        self._stop_evt.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PC Local IoT Gateway (T08, T09, T13, T15, N01)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_gateway_config(args.config)
    service = LocalIoTGatewayService(cfg)
    try:
        service.run_forever(max_steps=args.max_steps)
    except KeyboardInterrupt:
        service.stop()
