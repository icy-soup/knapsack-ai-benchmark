@echo off
setlocal
cd /d "%~dp0"

echo ==============================================
echo   Knapsack AI Benchmark - Streamlit Launcher
echo ==============================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py not found in %cd%
    pause
    exit /b 1
)

python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing streamlit ...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo [INFO] Starting Streamlit at http://localhost:8501 ...
echo [INFO] Press Ctrl+C in this window to stop.
echo.
python -m streamlit run app.py --browser.gatherUsageStats false
set EXIT_CODE=%errorlevel%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Streamlit exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
