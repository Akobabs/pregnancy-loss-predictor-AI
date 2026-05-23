@echo off
echo Starting Pregnancy Risk Predictor CDSS...

start "Backend - FastAPI" cmd /k "cd /d "%~dp0backend" && call venv\Scripts\activate && uvicorn app.main:app --reload --port 8000"

start "Frontend - React" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Backend  : http://localhost:8000
echo Frontend : http://localhost:5173
echo.
echo Both servers are starting in separate windows.
