@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "artifacts\dinov2-small.safetensors" (
  echo [INFO] First-time setup: downloading verified DINOv2-S/14 backbone...
  "%PY%" -B -X utf8 download_models.py
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
echo Starting Pixel Recolor Studio. Keep this window open while using the web UI.
"%PY%" -B -X utf8 -u studio_app.py
if errorlevel 1 pause
