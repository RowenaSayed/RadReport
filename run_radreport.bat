@echo off
cd /d "%~dp0"
python -m uvicorn backend_api:app --host 127.0.0.1 --port 8000 --reload
pause
