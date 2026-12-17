"""
CoreIOT Gateway MQTT Synchronization, Simple RuleChain Logic & Telegram Alert (`T08`, `T12`, `T13`, `T15`).

Uses standard CoreIOT / ThingsBoard Gateway MQTT topics:
  - `v1/gateway/connect`    : Auto-registers `YoloUNO_Node1_Tx` & `YoloUNO_Node2_Rx`
  - `v1/gateway/telemetry`  : Publishes synchronized room temperature/humidity & AI fall detection JSON
  - `v1/gateway/attributes` : Syncs device attributes (`fall_threshold`, `ai_model`, `alarm_active`)
  - `v1/gateway/rpc`        : Receives remote alarm control (`setAlarm`/`getAlarm`) from CoreIOT Dashboard

Hardened v1.3 features:
  - Loads `.env` automatically (via `python-dotenv` or pure-Python fallback) without letting
    empty/placeholder env vars clobber valid `gateway/config.yaml` values.
  - Honors `use_tls` (`client.tls_set()`), `telegram_alert.enabled`, and `mock_if_placeholder_token`.
  - Non-blocking Telegram HTTP POST (daemon thread so 20 Hz CSI loop is never stalled up to 5s).
  - Full MQTT connection health tracking (`connection_status`, `last_error`, `dropped_count`),
    thread-safe `_pending_node2_attrs`, crash-proof `_on_message` RPC wrapper, unique `client_id`,
    and clean `disconnect()`-before-`loop_stop()` shutdown.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import paho.mqtt.client as mqtt

ROOT_DIR = Path(__file__).resolve().parents[1]


def load_dotenv_safe(env_path: Path | None = None) -> None:
    """Load key=value pairs from `.env` into `os.environ` without overwriting real existing vars."""
    target = env_path or (ROOT_DIR / ".env")
    if not target.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=False)
        return
    except Exception:
        pass

    try:
        for raw_ln in target.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            key, val = ln.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def _resolve_secret(env_key: str, cfg_val: str) -> str:
    """Prefer a real non-placeholder env var over `cfg_val`; never let empty/placeholder env clobber config."""
    env_v = os.environ.get(env_key, "").strip()
    if env_v and not env_v.startswith("REPLACE_"):
        return env_v
    return (cfg_val or "").strip()


def _resolve_int_env(env_key: str, default_val: int) -> int:
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        return int(default_val)
    try:
        return int(raw)
    except ValueError:
        return int(default_val)


def _resolve_bool_env(env_key: str, default_val: bool) -> bool:
    raw = os.environ.get(env_key, "").strip().lower()
    if not raw:
        return bool(default_val)
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default_val)


def evaluate_coreiot_rulechain_logic(telemetry_values: dict) -> dict:
    """
    Simple RuleChain alert evaluation (`T12`) matching `coreiot/rulechain_fall.json`:
      1) If `sos_triggered == true` -> CRITICAL_SOS_EMERGENCY
      2) If `csi_state == "FALL"` and `ai_conf >= fall_threshold` -> CRITICAL_FALL_EMERGENCY
      3) Otherwise -> NORMAL
    """
    state = str(telemetry_values.get("csi_state", "EMPTY"))
    ai_conf = float(telemetry_values.get("ai_conf", 0.0))
    temp_c = float(telemetry_values.get("room_temp_c", 27.5))
    humi_rh = float(telemetry_values.get("room_humi_rh", 65.0))
    fall_th = float(telemetry_values.get("fall_threshold", 0.80))
    sos = bool(telemetry_values.get("sos_triggered", False))

    if sos:
        return {
            "triggered": True,
            "alarm_type": "CRITICAL_SOS_EMERGENCY",
            "ai_conf": round(ai_conf, 4),
            "telegram_text": (
                f"[SOS EMERGENCY] Manual SOS button was held on Node 2! "
                f"Room Temp: {temp_c:.1f}C, Humidity: {humi_rh:.1f}%. Please check immediately!"
            ),
        }

    if state == "FALL" and ai_conf >= fall_th:
        return {
            "triggered": True,
            "alarm_type": "CRITICAL_FALL_EMERGENCY",
            "ai_conf": round(ai_conf, 4),
            "telegram_text": (
                f"[FALL EMERGENCY] Human FALL detected in the monitored room! "
                f"AI Confidence: {round(ai_conf * 100)}%, "
                f"Room Temp: {temp_c:.1f}C, Humidity: {humi_rh:.1f}%. Please check immediately!"
            ),
        }

    return {
        "triggered": False,
        "alarm_type": "NORMAL",
        "ai_conf": round(ai_conf, 4),
        "telegram_text": "",
    }


class TelegramAlertClient:
    """Sends non-blocking Telegram Bot HTTP alerts (`T13`) or logs dry-run alerts when disabled/placeholder."""

    def __init__(
        self,
        bot_token: str = "",
        chat_id: str = "",
        cooldown_sec: float = 15.0,
        journal_path: Path | None = None,
        enabled: bool = True,
    ) -> None:
        load_dotenv_safe()
        self.bot_token = _resolve_secret("TELEGRAM_BOT_TOKEN", bot_token)
        self.chat_id = _resolve_secret("TELEGRAM_CHAT_ID", chat_id)
        self.enabled = bool(enabled)
        self.cooldown_sec = float(cooldown_sec)
        self.journal_path = journal_path
        self._last_sent_ts: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def is_live_configured(self) -> bool:
        return (
            self.enabled
            and bool(self.bot_token)
            and bool(self.chat_id)
            and not self.bot_token.startswith("REPLACE_")
            and not self.chat_id.startswith("REPLACE_")
        )

    def _append_journal(self, record: dict) -> None:
        if self.journal_path is None:
            return
        with self._lock:
            try:
                self.journal_path.parent.mkdir(parents=True, exist_ok=True)
                with self.journal_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def _send_live_async(self, record: dict, message_text: str) -> None:
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = urllib.parse.urlencode({"chat_id": self.chat_id, "text": message_text}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, method="POST")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                record["sent"] = resp.status == 200
        except Exception as exc:
            record["sent"] = False
            record["error"] = str(exc)
        self._append_journal(record)

    def send_alert(self, alarm_type: str, message_text: str) -> dict:
        now = time.time()
        with self._lock:
            last = self._last_sent_ts.get(alarm_type, 0.0)
            if (now - last) < self.cooldown_sec:
                return {"sent": False, "reason": "cooldown", "mode": "live" if self.is_live_configured else "dry_run"}
            self._last_sent_ts[alarm_type] = now

        record = {
            "ts": round(now, 3),
            "alarm_type": alarm_type,
            "text": message_text,
            "mode": "live" if self.is_live_configured else "dry_run",
            "sent": False,
        }

        if self.is_live_configured:
            record["sent"] = True  # Dispatched asynchronously on daemon thread
            th = threading.Thread(target=self._send_live_async, args=(dict(record), message_text), daemon=True)
            th.start()
        else:
            record["sent"] = True  # Dry-run recorded locally synchronously
            self._append_journal(record)
        return record


class CoreIOTGatewaySync:
    """
    Synchronizes PC Local IoT Gateway with CoreIOT Cloud Gateway (`T08`, `T15`)
    and dispatches downlink RPC commands (`setAlarm`, `getAlarm`) back to Node 2.
    """

    def __init__(
        self,
        host: str = "app.coreiot.io",
        port: int = 1883,
        gateway_token: str = "",
        node1_name: str = "YoloUNO_Node1_Tx",
        node2_name: str = "YoloUNO_Node2_Rx",
        device_profile: str = "Smart_Room_Fall_Profile",
        runtime_dir: Path | str = "gateway/runtime",
        on_rpc_callback: Callable[[str, str, Any], Any] | None = None,
        use_tls: bool = False,
        mock_if_placeholder_token: bool = True,
    ) -> None:
        load_dotenv_safe()
        self.host = os.environ.get("COREIOT_HOST", "").strip() or host
        self.port = _resolve_int_env("COREIOT_PORT", port)
        self.use_tls = _resolve_bool_env("COREIOT_USE_TLS", use_tls)
        self.gateway_token = _resolve_secret("COREIOT_GATEWAY_TOKEN", gateway_token)
        self.node1_name = node1_name
        self.node2_name = node2_name
        self.device_profile = device_profile
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.runtime_dir / "coreiot_mqtt_journal.jsonl"
        self.on_rpc_callback = on_rpc_callback

        token_is_placeholder = (not self.gateway_token) or self.gateway_token.startswith("REPLACE_")
        self.is_mock_mode = token_is_placeholder and bool(mock_if_placeholder_token)
        self.connected = False
        self.connection_status: str = "OFFLINE_MOCK" if self.is_mock_mode else "CONNECTING"
        self.last_error: str = ""
        self.published_count = 0
        self.dropped_count = 0
        self._pending_node2_attrs: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._client: mqtt.Client | None = None

    def start(self) -> None:
        if self.is_mock_mode:
            self.connected = True
            self.connection_status = "OFFLINE_MOCK"
            self.last_error = ""
            self._log_journal("v1/gateway/connect", {"device": self.node1_name, "type": self.device_profile})
            self._log_journal("v1/gateway/connect", {"device": self.node2_name, "type": self.device_profile})
            return

        if not self.gateway_token or self.gateway_token.startswith("REPLACE_"):
            self.connected = False
            self.connection_status = "AUTH_ERROR"
            self.last_error = "Missing real CoreIOT gateway_token (mock_if_placeholder_token=false)"
            return

        cid = f"pc_local_fall_gateway_{os.getpid()}_{int(time.time()) % 10000}"
        if hasattr(mqtt, "CallbackAPIVersion"):
            self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
        else:
            self._client = mqtt.Client(client_id=cid)

        self._client.username_pw_set(self.gateway_token)
        if self.use_tls:
            try:
                self._client.tls_set()
            except Exception as exc:
                self.last_error = f"TLS setup error: {exc}"
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.on_disconnect = self._on_disconnect
        if hasattr(self._client, "on_connect_fail"):
            self._client.on_connect_fail = self._on_connect_fail

        self.connection_status = "CONNECTING"
        try:
            self._client.connect_async(self.host, self.port, keepalive=30)
            self._client.loop_start()
        except Exception as exc:
            self.connected = False
            self.connection_status = "DISCONNECTED"
            self.last_error = str(exc)
            print(f"[CoreIOT T15] Live connect warning ({exc}) -> keeping local journal active.")

    def stop(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
            try:
                self._client.loop_stop()
            except Exception:
                pass
        self.connected = False

    def _on_connect_fail(self, *args) -> None:
        self.connected = False
        self.connection_status = "DISCONNECTED"
        self.last_error = f"Cannot reach MQTT broker {self.host}:{self.port}"
        self._log_journal("STATUS:connect_fail", {"host": self.host, "port": self.port, "error": self.last_error})

    def _on_connect(self, client, userdata, flags, rc, *args) -> None:
        if isinstance(rc, (int, float)):
            rc_val = int(rc)
        else:
            rc_val = int(getattr(rc, "value", -1))

        if rc_val == 0:
            self.connected = True
            self.connection_status = "CONNECTED"
            self.last_error = ""
            client.subscribe("v1/gateway/rpc", qos=1)
            client.subscribe("v1/gateway/attributes", qos=1)
            client.publish(
                "v1/gateway/connect",
                json.dumps({"device": self.node1_name, "type": self.device_profile}),
                qos=1,
            )
            client.publish(
                "v1/gateway/connect",
                json.dumps({"device": self.node2_name, "type": self.device_profile}),
                qos=1,
            )
            with self._lock:
                pending_copy = dict(self._pending_node2_attrs)
            if pending_copy:
                client.publish(
                    "v1/gateway/attributes",
                    json.dumps({self.node2_name: pending_copy}),
                    qos=1,
                )
            print(f"[CoreIOT T15] Connected to {self.host}:{self.port} & registered child nodes!")
        else:
            self.connected = False
            self.connection_status = "AUTH_ERROR" if rc_val in (4, 5) else "DISCONNECTED"
            rc_reasons = {
                1: "Unacceptable protocol version",
                2: "Client identifier rejected",
                3: "Broker unavailable",
                4: "Bad CoreIOT gateway_token (malformed username/token)",
                5: "Not authorized (check CoreIOT Gateway Access Token & IsGateway=true)",
            }
            self.last_error = f"MQTT CONNACK rc={rc_val}: {rc_reasons.get(rc_val, str(rc))}"
            self._log_journal("STATUS:connect_error", {"rc": rc_val, "error": self.last_error})
            print(f"[CoreIOT T15] ERROR: {self.last_error}")

    def _on_disconnect(self, client, userdata, *args) -> None:
        self.connected = False
        rc = args[0] if args else 0
        rc_val = int(rc) if isinstance(rc, (int, float)) else int(getattr(rc, "value", 0))
        if not self.is_mock_mode and self.connection_status != "AUTH_ERROR":
            self.connection_status = "DISCONNECTED"
            if rc_val != 0:
                self.last_error = f"Disconnected unexpectedly (rc={rc_val}), auto-reconnecting..."

    def _on_message(self, client, userdata, msg) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict):
            return

        try:
            if msg.topic == "v1/gateway/rpc" and self.on_rpc_callback is not None:
                data = payload.get("data", {})
                if not isinstance(data, dict) or "method" not in data:
                    return
                self._log_journal(f"DOWNLINK:{msg.topic}", payload)
                dev = str(payload.get("device", self.node2_name))
                method = str(data.get("method", ""))
                params = data.get("params", {})
                try:
                    reply = self.on_rpc_callback(dev, method, params)
                except Exception as exc:
                    reply = {"ok": False, "error": str(exc)}
                    print(f"[CoreIOT T15] RPC callback error ({method}): {exc}")
                if "id" in data:
                    resp_pkt = {"device": dev, "id": data["id"], "data": reply}
                    client.publish("v1/gateway/rpc", json.dumps(resp_pkt), qos=1)
                    self._log_journal("UPLINK:v1/gateway/rpc_resp", resp_pkt)

            elif msg.topic == "v1/gateway/attributes" and self.on_rpc_callback is not None:
                attrs = payload.get("data", {})
                if not isinstance(attrs, dict) or not attrs:
                    return
                self._log_journal(f"DOWNLINK:{msg.topic}", payload)
                dev = str(payload.get("device", self.node2_name))
                try:
                    self.on_rpc_callback(dev, "sharedAttributesUpdate", attrs)
                except Exception as exc:
                    print(f"[CoreIOT T15] Shared attributes callback error: {exc}")
        except Exception as exc:
            print(f"[CoreIOT T15] Unexpected MQTT message handler error: {exc}")

    def _publish_mqtt_topic(self, topic: str, payload: dict) -> bool:
        if self.is_mock_mode:
            self.published_count += 1
            self._log_journal(topic, payload, mode_override="mock")
            return True

        if self._client is not None and self.connected:
            try:
                info = self._client.publish(topic, json.dumps(payload), qos=1)
                if info.rc == mqtt.MQTT_ERR_SUCCESS:
                    self.published_count += 1
                    self._log_journal(topic, payload, mode_override="live")
                    return True
            except Exception as exc:
                self.last_error = f"Publish error: {exc}"

        self.dropped_count += 1
        self._log_journal(topic, payload, mode_override="live_disconnected")
        return False

    def publish_gateway_telemetry(self, node1_values: dict, node2_values: dict) -> dict:
        """Publish synchronized multi-node telemetry JSON to `v1/gateway/telemetry` (`T15`)."""
        ts_ms = int(time.time() * 1000)
        gateway_payload = {
            self.node1_name: [{"ts": ts_ms, "values": node1_values}],
            self.node2_name: [{"ts": ts_ms, "values": node2_values}],
        }
        self._publish_mqtt_topic("v1/gateway/telemetry", gateway_payload)
        return gateway_payload

    def publish_device_telemetry(self, device_name: str, values: dict) -> dict:
        """Publish a single child-device telemetry update to `v1/gateway/telemetry`."""
        ts_ms = int(time.time() * 1000)
        gateway_payload = {device_name: [{"ts": ts_ms, "values": values}]}
        self._publish_mqtt_topic("v1/gateway/telemetry", gateway_payload)
        return gateway_payload

    def publish_gateway_attributes(self, attrs: dict) -> None:
        with self._lock:
            self._pending_node2_attrs.update(attrs)
        payload = {self.node2_name: dict(attrs)}
        if self.is_mock_mode:
            self._log_journal("v1/gateway/attributes", payload, mode_override="mock")
        elif self._client is not None and self.connected:
            try:
                self._client.publish("v1/gateway/attributes", json.dumps(payload), qos=1)
                self._log_journal("v1/gateway/attributes", payload, mode_override="live")
            except Exception as exc:
                self.last_error = f"Attributes publish error: {exc}"
        else:
            self._log_journal("v1/gateway/attributes", payload, mode_override="live_disconnected")

    def inject_simulated_rpc(self, device: str, method: str, params: Any) -> dict:
        """Test helper & simulator hook for downlink RPC (`setAlarm`, `getAlarm`) without live cloud."""
        if self.on_rpc_callback is None:
            return {"ok": False}
        res = self.on_rpc_callback(device, method, params)
        self._log_journal("SIMULATED_RPC", {"device": device, "method": method, "params": params, "reply": res})
        return res

    def _log_journal(self, topic: str, payload: dict, mode_override: str | None = None) -> None:
        rec = {
            "ts": round(time.time(), 3),
            "mode": mode_override or ("mock" if self.is_mock_mode else "live"),
            "topic": topic,
            "payload": payload,
        }
        with self._lock:
            try:
                with self.journal_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                pass
