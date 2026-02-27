@echo off
echo Installing dependencies individually...

REM Install core dependencies first
pip install --upgrade pip setuptools wheel

REM Install numpy first (compatible version)
pip install numpy==1.24.3

REM Install other core packages
pip install pandas==2.0.3
pip install scikit-learn==1.3.2
pip install matplotlib==3.8.2
pip install seaborn==0.13.0

REM Install web framework
pip install fastapi==0.104.1
pip install uvicorn==0.24.0
pip install streamlit==1.28.1
pip install pydantic==2.5.0
pip install python-multipart==0.0.6
pip install aiofiles==23.2.1

REM Install visualization
pip install plotly==5.17.0

REM Install utilities
pip install requests==2.31.0
pip install python-dotenv==1.0.0
pip install joblib==1.3.2
pip install tqdm==4.66.1

REM Install ML packages (try without tensorflow first)
pip install mlflow==2.8.1
pip install optuna==3.4.0

REM Install testing
pip install pytest==7.4.3
pip install pytest-asyncio==0.21.1
pip install httpx==0.25.2

echo.
echo Core dependencies installed!
echo Now trying to install TensorFlow...
echo.

REM Try TensorFlow (might fail, but that's okay)
pip install tensorflow==2.13.0 || echo TensorFlow installation failed - you can use the app without it for now

echo.
echo Installation complete!
echo.
echo If TensorFlow failed, you can still run the app with Random Forest models.
echo.
echo To start the app:
echo   Backend: uvicorn backend.api.main:app --reload --port 8000
echo   Frontend: streamlit run frontend/app.py --server.port 8501
pause