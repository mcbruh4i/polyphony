@echo off
cd /d "%~dp0"
py -3.11 setup_app.py %*
if errorlevel 1 pause
