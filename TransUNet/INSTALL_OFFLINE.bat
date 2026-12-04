@echo off
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv"
set "ROOT=%~dp0.."
if not exist "%VENV%\Scripts\python.exe" (
  py -3.12 -m venv "%VENV%"
  if errorlevel 1 exit /b 1
)
"%VENV%\Scripts\python.exe" -m pip install --no-index --find-links "%~dp0wheels" --find-links "%ROOT%\wheels" -r requirements.txt
if errorlevel 1 exit /b 1
echo Installed TransUNet dependencies. Install a matching CUDA-enabled PyTorch build if torch is not already present.
