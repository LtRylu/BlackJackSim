@echo off
setlocal

cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python is not installed or not on PATH.
    echo Download Python 3.10+ from https://www.python.org/downloads/
    echo During install, check "Add Python to PATH".
    pause
    exit /b 1
)

echo Checking required packages...
python -c "import numpy, numba, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo Installing required packages (one-time setup)...
    python -m pip install --upgrade pip
    python -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo Package install failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

echo Launching simulator...
python "%~dp0nobust21_sim.py"
if errorlevel 1 pause
