@echo off
setlocal
cd /d "%~dp0"
set /p MANIFEST=Paste the full path to dataset_manifest.json: 
set /p OUTPUT=Paste the full output folder for model files: 
".venv\Scripts\python.exe" train_swinunetr.py check --manifest "%MANIFEST%"
if errorlevel 1 goto :done
".venv\Scripts\python.exe" train_swinunetr.py train --smoke --manifest "%MANIFEST%" --output "%OUTPUT%"
:done
pause
