@echo off
REM ================================================================================
REM 🚀 POULTRY PREDICTOR - ONE-CLICK STARTUP
REM ================================================================================

echo ================================================================================
echo 🚀 POULTRY PRICE PREDICTOR - STARTUP
echo ================================================================================
echo.

cd /d "%~dp0"

echo [1/3] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found! Please install Python 3.11+
    pause
    exit /b 1
)
echo ✅ Python found
echo.

echo [2/3] Installing dependencies...
pip install -r requirements_production.txt --quiet
echo ✅ Dependencies ready
echo.

echo [3/3] Starting services...
echo.

REM Check if models exist
if not exist "production_models\production_models_*.joblib" (
    echo ⚠️  No models found. Training initial models...
    python production_training.py
    if errorlevel 1 (
        echo ❌ Training failed!
        pause
        exit /b 1
    )
    echo ✅ Models trained
    echo.
)

echo Starting API server...
start "Poultry API" cmd /k "python production_api.py"
timeout /t 5 /nobreak >nul

echo Starting scheduler...
start "Poultry Scheduler" cmd /k "python automated_scheduler.py"
timeout /t 2 /nobreak >nul

echo.
echo ================================================================================
echo ✅ SYSTEM STARTED!
echo ================================================================================
echo.
echo 🌐 API: http://localhost:8000
echo 📊 Docs: http://localhost:8000/docs
echo 💓 Health: http://localhost:8000/health
echo.
echo ⏰ Scheduler: Running (daily at 02:00 AM)
echo.
echo ⚠️  Do NOT close the terminal windows!
echo.
echo Testing API...
timeout /t 3 /nobreak >nul
curl -s http://localhost:8000/health
echo.
echo.
echo Press any key to open API documentation in browser...
pause >nul
start http://localhost:8000/docs

echo.
echo ================================================================================
echo 🎉 ALL SET! Your API is now live.
echo ================================================================================
pause
