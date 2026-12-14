@echo off
title JUNO - Starting...
color 0B
cd /d "%~dp0"

echo ====================================================
echo           JUNO AI Voice Assistant
echo ====================================================
echo.

:: Use the project's virtual environment if it exists
set "PY=python"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"

:: Already running?
curl -s http://127.0.0.1:8000/status >nul 2>&1
if %errorlevel% equ 0 (
    echo [OK] Server already running
    goto :open_ui
)

if not exist "registered_faces.json" (
    if not "%JUNO_REQUIRE_AUTH%"=="0" (
        echo [!] No face registered yet - starting registration first.
        echo.
        "%PY%" register_face.py
        if errorlevel 1 (
            echo.
            echo Registration did not finish. Run START_JUNO.bat again to retry.
            pause
            exit /b 1
        )
    )
)

echo [..] Starting JUNO server in a new window...
start "JUNO Server" cmd /k ""%PY%" server.py"

echo [..] Waiting for the server (loading speech models)...
for /l %%i in (1,1,60) do (
    timeout /t 1 /nobreak >nul
    curl -s http://127.0.0.1:8000/status >nul 2>&1 && goto :open_ui
)
echo [!] Server is taking long to start - check the "JUNO Server" window.

:open_ui
echo.
echo [OK] Opening JUNO in your browser...
echo      Look at the camera and blink once to log in.
start http://127.0.0.1:8000/
echo.
echo Keep the "JUNO Server" window open while you use JUNO.
echo Press any key to close this window...
pause >nul
