@echo off
REM ============================================================
REM  run_all.bat - Start all 4 local demo services:
REM    1. MLflow UI      : http://127.0.0.1:5000
REM    2. BentoML API    : http://127.0.0.1:3000
REM    3. FastAPI Docs   : http://127.0.0.1:8000/docs
REM    4. Streamlit Web  : http://127.0.0.1:8501
REM ============================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Please run install.bat first.
    pause
    exit /b 1
)

set "MLFLOW_DB=%~dp0mlflow_data\mlflow.db"
set "MLFLOW_DB=%MLFLOW_DB:\=/%"
set "MLFLOW_ART=%~dp0mlflow_data\mlartifacts"
set "MLFLOW_ART=%MLFLOW_ART:\=/%"

echo [1/4] Starting MLflow Tracking UI (port 5000)...
start "MLflow UI (5000)" /D "%~dp0" "%~dp0.venv\Scripts\mlflow.exe" ui --backend-store-uri "sqlite:///%MLFLOW_DB%" --default-artifact-root "file:///%MLFLOW_ART%" --host 127.0.0.1 --port 5000

echo [2/4] Starting BentoML Model Server (port 3000)...
start "BentoML Service (3000)" /D "%~dp0" "%~dp0.venv\Scripts\bentoml.exe" serve bentoml_service.service:MusicGenreClassifierService --host 127.0.0.1 --port 3000

echo [3/4] Starting FastAPI Backend (port 8000)...
start "FastAPI Backend (8000)" /D "%~dp0" "%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

echo Waiting 6 seconds for services to warm up...
timeout /t 6 /nobreak >nul

echo [4/4] Starting Streamlit Demo UI (port 8501)...
echo Open browser at: http://127.0.0.1:8501
"%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0frontend\app.py" --server.headless false --server.port 8501

pause
