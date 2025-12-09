@echo off
REM ============================================================
REM MANUAL UPDATE SCRIPT - Run this 2× weekly (Mon & Thu)
REM ============================================================

echo.
echo ============================================================
echo 🔄 UPDATING POULTRY PRICE PREDICTOR
echo ============================================================
echo.

REM 1. Scrape fresh data
echo [1/4] 📊 Scraping latest data...
python automated_scraper.py
if %errorlevel% neq 0 (
    echo ❌ Scraping failed!
    pause
    exit /b 1
)

REM 2. Retrain models
echo.
echo [2/4] 🤖 Retraining models...
python production_training.py
if %errorlevel% neq 0 (
    echo ❌ Training failed!
    pause
    exit /b 1
)

REM 3. Commit to GitHub (triggers auto-deploy on Render/Railway)
echo.
echo [3/4] 📤 Pushing to GitHub...
git add data/*.csv production_models/*.joblib
git commit -m "Update models - %date% %time%"
git push origin main
if %errorlevel% neq 0 (
    echo ⚠️ Git push failed - deploy manually
)

REM 4. Done
echo.
echo [4/4] ✅ Update complete!
echo.
echo ============================================================
echo Server will auto-deploy in 2-3 minutes
echo ============================================================
echo.
pause
