@echo off
setlocal
cd /d "%~dp0"
set "ROOT=Z:\Model_data\EXP003_SwinUNETR_Pretrained_FirstScans"
".venv\Scripts\python.exe" train_swinunetr.py train --manifest "%ROOT%\prepared\dataset_manifest.json" --output "%ROOT%\model" --epochs 80
if errorlevel 1 echo TRAINING FAILED: read the error above.
pause
