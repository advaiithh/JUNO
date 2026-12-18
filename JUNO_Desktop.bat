@echo off
:: JUNO Desktop - floating assistant with tray icon and Ctrl+Alt+J hotkey (no console window)
cd /d "%~dp0"
if exist "venv\Scripts\pythonw.exe" (
    start "" "venv\Scripts\pythonw.exe" juno_desktop.py
) else (
    start "" pythonw juno_desktop.py
)
