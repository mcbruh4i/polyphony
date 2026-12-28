@echo off
cd /d "%~dp0"
if not exist ".venv\polyphony-ready" call setup.bat
if not exist ".venv\polyphony-ready" exit /b 1
".venv\Scripts\python.exe" -m polyphony %*
if errorlevel 1 pause
