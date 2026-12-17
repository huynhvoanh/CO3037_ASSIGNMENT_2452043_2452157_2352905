@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title HCMUT IoT HK261 - Smart Fall Detection Demo (Hardware Auto-Detect)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_hardware_demo.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] Demo exited with error code %errorlevel%.
    pause
    exit /b %errorlevel%
)
pause
exit /b 0
