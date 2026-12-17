@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title HCMUT IoT HK261 - Train AI Model (100%% CPU)
cd /d "%~dp0"
echo ================================================================
echo   HCMUT IoT HK261 - Pure-CPU Random Forest Training (No GPU!)
echo ================================================================
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Khong tim thay .venv\Scripts\python.exe!
    echo         Hay tao moi truong truoc: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [1/2] Generating multi-scale noisy 20 Hz CSI dataset (4,000 windows)...
"%PY%" ai_training\csi_data_generator.py --samples-per-class 1000
if errorlevel 1 goto :err

echo [2/2] Training tuned Random Forest on CPU (4-stage denoise + 20 features)...
if exist "ai_training\dataset\real\fall.csv" (
    echo       [INFO] Blending real-room samples from ai_training\dataset\real ...
    "%PY%" ai_training\train_gateway_ai.py --extra-real-dir ai_training\dataset\real
) else (
    "%PY%" ai_training\train_gateway_ai.py
)
if errorlevel 1 goto :err

echo.
echo [OK] Done! Model saved to ai_training\models\fall_rf_model.joblib
echo      Ban va teammate co the double-click start_demo.bat de demo ngay!
pause
exit /b 0

:err
echo [ERROR] Training failed. Check Python environment above.
pause
exit /b 1
