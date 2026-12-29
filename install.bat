@echo off
REM ============================================================
REM  install.bat - Setup uv env + train Ch8 model + export Ch9 BentoML
REM  NOTE: English only to avoid Windows CMD encoding issues.
REM ============================================================
cd /d "%~dp0"

echo ============================================
echo  Step 1/4: Check uv
echo ============================================
uv --version >nul 2>&1
if errorlevel 1 (
    python -m uv --version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] uv not found. Please install uv first: https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
    set UV_CMD=python -m uv
) else (
    set UV_CMD=uv
)

echo.
echo ============================================
echo  Step 2/4: Sync Python 3.11 environment
echo ============================================
%UV_CMD% sync --python 3.11
if errorlevel 1 goto :fail

echo.
echo ============================================
echo  Step 3/4: Train Chapter 8 MLflow models & verify signature
echo ============================================
%UV_CMD% run python -m mlops.train_genre_classifier
if errorlevel 1 goto :fail
%UV_CMD% run python -m mlops.verify_signature
if errorlevel 1 goto :fail

echo.
echo ============================================
echo  Step 4/4: Export Champion model to Chapter 9 BentoML
echo ============================================
%UV_CMD% run python -m mlops.export_to_bentoml
if errorlevel 1 goto :fail

echo.
echo ============================================
echo  ALL DONE! Double-click run_all.bat to launch demo.
echo ============================================
pause
exit /b 0

:fail
echo [ERROR] Setup failed. Check messages above.
pause
exit /b 1
