@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python setup_app.py %*
) else (
  py -3.11 setup_app.py %*
)
if errorlevel 1 (
  echo.
  echo Setup did not finish. It needs internet and Python 3.11 64-bit:
  echo https://www.python.org/downloads/release/python-3119/
  pause
  exit /b 1
)
