@echo off
setlocal
cd /d "%~dp0"
if not exist "..\python-3.12.9-amd64.exe" (
  echo ERROR: ..\python-3.12.9-amd64.exe is missing.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 is not installed. Run ..\python-3.12.9-amd64.exe first.
    pause
    exit /b 1
  )
)
powershell -NoProfile -ExecutionPolicy Bypass -File ASSEMBLE_TORCH_WHEEL.ps1
if errorlevel 1 (
  echo Could not reconstruct the PyTorch wheel.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --no-index --find-links wheels -r requirements-offline.txt
if errorlevel 1 (
  echo OFFLINE INSTALL FAILED. See the error above.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import torch, monai, SimpleITK; print('torch',torch.__version__,'CUDA',torch.cuda.is_available()); print('MONAI',monai.__version__)"
if errorlevel 1 (
  echo Package import check failed.
  pause
  exit /b 1
)
del /q "wheels\torch-2.5.1+cu121-cp312-cp312-win_amd64.whl"
echo Offline environment is ready.
pause
