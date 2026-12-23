@echo off
cd /d "%~dp0"

if exist ".venv" goto SKIPVENV
echo Creating virtual environment...
python -m venv .venv
:SKIPVENV

call .venv\Scripts\activate.bat

echo Installing dependencies (first run only takes a minute)...
pip install --quiet --disable-pip-version-check -r requirements.txt

if exist ".env" goto SKIPENV
echo No .env found - copying .env.example. Edit it with your real API keys before chatting.
copy .env.example .env
:SKIPENV

echo.
echo Starting backend at http://localhost:8000  (docs at /docs)
echo Press CTRL+C to stop.
echo.
uvicorn main:app --reload --host 0.0.0.0 --port 8000