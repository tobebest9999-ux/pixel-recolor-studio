@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo Starting Auto Layer Splitter on http://127.0.0.1:7860
"%PY%" -B -X utf8 -u app.py
if errorlevel 1 pause
