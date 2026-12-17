<#
.SYNOPSIS
    1-Click Smart Demo Launcher for HCMUT IoT HK261 (Hardened v1.4)
    - Works with ANY pair of YoloUNO (ESP32-S3) boards on ANY teammate's PC & ANY COM port!
    - Actively probes USB Serial ports (`303A:`, `10C4:`, `1A86:`, `0403:`) to detect:
        * Node 2 (streaming `"amps_52"` CSI JSON OR offline `"heartbeat": true` JSON)
        * Node 1 (streaming 1 Hz `"DHT20"` / `"ESPNOW"` JSON)
    - Automatically stops stale `streamlit_ui.py` & `main_gateway.py` and clears stale `live_state.json`
      so fast restarts NEVER freeze the dashboard!
    - `-CheckOnly` is strictly read-only (never mutates `gateway/config.yaml` or retrains model).
    - `-Sim` forces Hardware-Free Simulator Mode cleanly.
#>
param(
    [switch]$Sim,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "===================================================================" -ForegroundColor Cyan
Write-Host "  HCMUT IoT HK261 - Smart Fall Detection Auto Demo Launcher (v1.4) " -ForegroundColor Cyan
Write-Host "===================================================================" -ForegroundColor Cyan

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$StreamlitExe = Join-Path $ProjectRoot ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Khong tim thay .venv! Hay chay:" -ForegroundColor Red
    Write-Host "        python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}
if (-not $CheckOnly -and -not (Test-Path $StreamlitExe)) {
    Write-Host "[ERROR] Khong tim thay streamlit.exe trong .venv! Hay chay: .\.venv\Scripts\pip install -r requirements.txt" -ForegroundColor Red
    exit 1
}

# 0. Stop any leftover gateway / streamlit process and remove stale `live_state.json` (prevents restart freeze!)
if (-not $CheckOnly) {
    Get-CimInstance Win32_Process -Filter "(Name = 'python.exe' or Name = 'streamlit.exe') and (CommandLine like '%streamlit_ui.py%' or CommandLine like '%main_gateway.py%')" -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 350
    Remove-Item "gateway\runtime\live_state.json" -Force -ErrorAction SilentlyContinue
}

# 1. Universal Auto-Detect: probe USB/ESP32 COM ports to identify live Node 2 & Node 1
$modeFlag = if ($Sim) { "simulator" } else { "auto" }
$checkFlag = if ($CheckOnly) { "1" } else { "0" }
$pyScript = @'
import json, pathlib, re, sys, time, yaml
import serial
import serial.tools.list_ports as lp

mode_req = sys.argv[1]
check_only = (sys.argv[2] == "1")
cfg_path = pathlib.Path("gateway/config.yaml")
ex_path = pathlib.Path("gateway/config.example.yaml")
src_path = cfg_path if cfg_path.exists() else ex_path
cfg = (yaml.safe_load(src_path.read_text(encoding="utf-8")) if src_path.exists() else {}) or {}
gw = cfg.setdefault("gateway", {})

KNOWN_VIDS = ("303A:", "10C4:", "1A86:", "0403:")

def port_sort_key(p):
    hwid = (p.hwid or "").upper()
    m = re.search(r"(\d+)$", p.device or "")
    prio = 0 if "303A:1001" in hwid else (1 if any(v in hwid for v in KNOWN_VIDS) else 2)
    return (prio, int(m.group(1)) if m else 9999)

ports = sorted(lp.comports(), key=port_sort_key)
esp_ports = [
    p for p in ports
    if any(v in (p.hwid or "").upper() for v in KNOWN_VIDS)
    or "USB" in (p.description or "").upper()
]

node1_port = None
node2_port = None
unknown_ports = []

if mode_req != "simulator":
    for p in esp_ports:
        role = None
        try:
            with serial.Serial(p.device, 115200, timeout=0.35) as ser:
                t_end = time.time() + 1.8
                while time.time() < t_end:
                    ln = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not ln:
                        continue
                    if ln.startswith("{"):
                        try:
                            obj = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj.get("amps_52"), list) and len(obj["amps_52"]) == 52:
                            role = "NODE2"
                            break
                        if obj.get("heartbeat") is True and "node1_online" in obj:
                            role = "NODE2"
                            break
                        if "DHT20" in obj or "ESPNOW" in obj:
                            role = "NODE1"
                            break
                    elif "[NODE2]" in ln or "[I2C_SCAN]" in ln:
                        role = "NODE2"
                        break
                    elif "[NODE1]" in ln:
                        role = "NODE1"
                        break
        except Exception as exc:
            unknown_ports.append(f"{p.device} (busy/err: {exc.__class__.__name__})")
            continue

        if role == "NODE2" and not node2_port:
            node2_port = p.device
        elif role == "NODE1" and not node1_port:
            node1_port = p.device
        else:
            unknown_ports.append(f"{p.device} (khong phat CSI/Node1)")

print(f"[DETECT] Node 1 (Tx + DHT20): {node1_port or 'External Power / Not on PC USB'}")
print(f"[DETECT] Node 2 (Rx + LCD/TL): {node2_port or 'NOT FOUND'}")
if unknown_ports:
    print(f"[INFO]   Other USB ports    : {', '.join(unknown_ports)}")

if mode_req == "simulator" or not node2_port:
    gw["source_mode"] = "simulator"
    if mode_req != "simulator":
        print("[WARN]   Khong tim thay board nao dang phat goi CSI / Heartbeat cua Node 2!")
        print("         -> Hay kiem tra da nap firmware `node2_rx_csi` cho YoloUNO #2 chua.")
        print("[MODE]   Tam chuyen sang SIMULATOR MODE (khong can mach)...")
    else:
        print("[MODE]   SIMULATOR MODE (theo yeu cau -Sim)")
else:
    gw["source_mode"] = "serial"
    gw["serial_port"] = node2_port
    gw["serial_baudrate"] = 115200
    print(f"[MODE]   PHYSICAL HARDWARE MODE -> doc song CSI that tu {node2_port} @ 115200 bps!")

if not check_only:
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
'@

$pyScript | & $PythonExe - $modeFlag $checkFlag
if ($LASTEXITCODE -ne 0) { exit 1 }

if ($CheckOnly) {
    Write-Host "[CHECK] Hoan tat kiem tra phan cung (read-only)!" -ForegroundColor Green
    exit 0
}

# 2. Ensure Random Forest model exists & matches 20-feature schema
$schemaCheck = @'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path("gateway").resolve()))
from gateway_ai import GatewayFallAI
GatewayFallAI()
'@
$schemaCheck | & $PythonExe - 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[AI] Dang tao dataset va train Random Forest 20 dac trung (100% CPU, ~5 giay)..." -ForegroundColor Yellow
    & $PythonExe ai_training\csi_data_generator.py --samples-per-class 1000
    if ($LASTEXITCODE -ne 0) { exit 1 }
    & $PythonExe ai_training\train_gateway_ai.py
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host ""
Write-Host "[RUN] Dang mo Streamlit Dashboard tai http://localhost:8501 ..." -ForegroundColor Green
Write-Host "      (Muon dung demo, bam Ctrl+C hoac dong cua so nay)" -ForegroundColor DarkGray
Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://localhost:8501" } | Out-Null
& $StreamlitExe run gateway\streamlit_ui.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit $LASTEXITCODE
