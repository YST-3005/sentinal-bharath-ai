@echo off
echo ===================================================
echo  Sentinel Bharat AI — Python 3.11 ML Backend Launcher
echo ===================================================
if not exist ".venv" (
    echo Creating Python 3.11 virtual environment...
    py -3.11 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r ml\requirements.txt
set DATA_DIR=%CD%\data
echo Starting FastAPI ML service on http://127.0.0.1:8000 ...
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
