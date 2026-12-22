@echo off
title SFD Orbit Planner — Web Edition
cd /d "%~dp0"

python -c "import fastapi, uvicorn, numpy, scipy, matplotlib, PIL" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Installing required packages...
    python -m pip install -r "%~dp0requirements.txt"
    if %ERRORLEVEL% NEQ 0 (
        echo Failed to install dependencies. Press any key to close.
        pause
        exit /b 1
    )
)

python "%~dp0launch_webapp.py"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo App exited with an error. Press any key to close.
    pause
)
