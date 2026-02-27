@echo off
setlocal

echo ===================================================
echo      PREDICTIVE MAINTENANCE - STARTING APP
echo ===================================================

REM Check if venv exists
if not exist .venv (
    echo Error: .venv folder not found. 
    echo Please run run_clean.bat first to set up the environment.
    pause
    exit /b 1
)

REM Activate venv and run
echo [1/2] Starting Backend (FastAPI) on port 8000...
start "Backend" cmd /k ".venv\Scripts\activate && uvicorn backend.api.main:app --host 0.0.0.0 --port 8000"

timeout /t 5

echo [2/2] Starting Frontend (Streamlit) on port 8501...
start "Frontend" cmd /k ".venv\Scripts\activate && streamlit run frontend/app.py --server.port 8501"

echo.
echo ===================================================
echo    BOTH SERVICES ARE STARTING IN NEW WINDOWS
echo.
echo    Backend: http://localhost:8000/docs
echo    Frontend: http://localhost:8501
echo ===================================================
pause
