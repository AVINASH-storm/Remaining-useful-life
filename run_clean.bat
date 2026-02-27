@echo off
setlocal

echo ===================================================
echo      PREDICTIVE MAINTENANCE MODEL - SETUP & RUN
echo ===================================================

REM 1. Clean up old environment
echo [1/5] Removing old virtual environment...
if exist .venv (
    rmdir /s /q .venv
)

REM 2. Create new environment
echo [2/5] Creating new virtual environment (Python 3.13 compatible)...
python -m venv .venv
if %ERRORLEVEL% NEQ 0 (
    echo Error creating venv. Please ensure python is installed and in your PATH.
    pause
    exit /b %ERRORLEVEL%
)

REM 3. Activate and Install
echo [3/5] Installing dependencies...
call .venv\Scripts\activate

REM Force reinstall numpy to avoid experimental build issues
python -m pip install --upgrade pip
python -m pip install --no-cache-dir numpy pandas scikit-learn matplotlib seaborn requests joblib

REM 4. Train Model
echo [4/5] Training Model on FD001 dataset...
python scripts/training/train_models.py --subset FD001

REM 5. Run Demo
echo [5/5] Running Prediction Demo...
python demo_prediction.py

echo.
echo ===================================================
echo                 EXECUTION COMPLETE
echo ===================================================
pause
