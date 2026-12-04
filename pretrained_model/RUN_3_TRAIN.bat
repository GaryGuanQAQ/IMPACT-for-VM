@echo off
setlocal
cd /d "%~dp0"
set /p MANIFEST=Paste the full path to dataset_manifest.json: 
set /p OUTPUT=Paste the full output folder for model files: 
".venv\Scripts\python.exe" train_swinunetr.py train --manifest "%MANIFEST%" --output "%OUTPUT%" --epochs 80
pause
