@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call INSTALL_OFFLINE.bat
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" impact_pt_transunet.py --mode check
pause
