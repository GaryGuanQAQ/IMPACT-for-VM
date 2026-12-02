@echo off
setlocal
cd /d "%~dp0"
set "IMAGES=Z:\Model_data\thorax_data_nrrd_converted_FirstScans"
set "LABELS=Z:\Model_data\Segmentation_firstscans_20261110"
set "ROOT=Z:\Model_data\EXP003_SwinUNETR_Pretrained_FirstScans"
set "MANIFEST=%ROOT%\prepared\dataset_manifest.json"
set "MODEL_OUTPUT=%ROOT%\model"

if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Run INSTALL_OFFLINE.bat first.
  pause
  exit /b 1
)
if not exist "%MANIFEST%" (
  ".venv\Scripts\python.exe" train_swinunetr.py prepare --images "%IMAGES%" --labels "%LABELS%" --output "%ROOT%\prepared" --patient-regex "^(\d{6})-"
  if errorlevel 1 goto :failed
)
".venv\Scripts\python.exe" train_swinunetr.py check --manifest "%MANIFEST%"
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" train_swinunetr.py train --smoke --manifest "%MANIFEST%" --output "%MODEL_OUTPUT%"
if errorlevel 1 goto :failed
echo.
echo SUCCESS: preparation and GPU smoke test passed.
pause
exit /b 0
:failed
echo.
echo FAILED: read the error above. No full training was started.
pause
exit /b 1
