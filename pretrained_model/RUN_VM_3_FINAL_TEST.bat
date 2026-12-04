@echo off
setlocal
cd /d "%~dp0"
set "ROOT=Z:\Model_data\EXP003_SwinUNETR_Pretrained_FirstScans"
".venv\Scripts\python.exe" train_swinunetr.py test --manifest "%ROOT%\prepared\dataset_manifest.json" --checkpoint "%ROOT%\model\best_model.pt" --output "%ROOT%\test_results"
if errorlevel 1 echo TESTING FAILED: read the error above.
pause
