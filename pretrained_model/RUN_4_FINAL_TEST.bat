@echo off
setlocal
cd /d "%~dp0"
echo Only run this after model choices and tuning are finished.
set /p MANIFEST=Paste the full path to dataset_manifest.json: 
set /p CHECKPOINT=Paste the full path to best_model.pt: 
set /p OUTPUT=Paste the full output folder for test results: 
".venv\Scripts\python.exe" train_swinunetr.py test --manifest "%MANIFEST%" --checkpoint "%CHECKPOINT%" --output "%OUTPUT%"
pause
