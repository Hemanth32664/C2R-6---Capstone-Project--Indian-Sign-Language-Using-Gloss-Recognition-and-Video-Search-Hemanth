@echo off
REM LANG-70 start for Windows: double-click this file. Needs Python 3.10-3.12 from python.org (tick "Add to PATH").
cd /d "%~dp0"
if not exist .venv (py -3.12 -m venv .venv || py -3.11 -m venv .venv || python -m venv .venv)
call .venv\Scripts\activate.bat
if not exist .venv\.installed (pip install -r requirements.txt && echo ok > .venv\.installed)
python scripts\download_mediapipe_models.py
set KMP_DUPLICATE_LIB_OK=TRUE
if not exist data\metadata\videos.csv python scripts\run_all.py --synthetic --epochs 20 --skip-tests
if not exist data\index\video\ids.json (python scripts\build_index.py && python scripts\evaluate.py)
if "%LANG70_ADMIN_TOKEN%"=="" set LANG70_ADMIN_TOKEN=lang@admin
start "" http://localhost:8000
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
