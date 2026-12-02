@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found in venv\Scripts\python.exe
    pause
    exit /b 1
)
start "RV AI Local FastAPI Server" cmd /k "call venv\Scripts\activate.bat && python api.py"
start "RV AI Vite Frontend" cmd /k "cd /d frontend && npm run dev -- --open"
