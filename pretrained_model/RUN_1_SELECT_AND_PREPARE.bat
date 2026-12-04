@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run INSTALL_OFFLINE.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" select_and_prepare.py
pause
