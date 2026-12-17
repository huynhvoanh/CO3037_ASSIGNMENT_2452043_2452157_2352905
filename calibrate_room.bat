@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title HCMUT IoT HK261 - Real-Room AI Calibrator (100%% CPU)
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Khong tim thay .venv\Scripts\python.exe!
    echo         Hay cai moi truong truoc: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [PREP] Dang dung demo/gateway dang giu cong COM (neu co)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process -Filter \"(Name = 'python.exe' or Name = 'streamlit.exe') and (CommandLine like '%%streamlit_ui.py%%' or CommandLine like '%%main_gateway.py%%')\" -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak >nul

"%PY%" ai_training\calibrate_real_room.py --port AUTO --windows 10
if errorlevel 1 (
    echo [ERROR] Calibration exited with error code %errorlevel%.
    pause
    exit /b %errorlevel%
)
pause
exit /b 0
