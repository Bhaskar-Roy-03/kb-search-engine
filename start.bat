@echo off
title KB Search Engine

echo.
echo  ==========================================
echo   Knowledge-Base Search Engine
echo   Powered by Gemini + RAG
echo  ==========================================
echo.

REM Check if venv exists
if not exist ".venv\Scripts\activate.bat" (
    echo  [SETUP] Creating virtual environment...
    python -m venv .venv
)

REM Activate venv
call .venv\Scripts\activate.bat

REM Install dependencies if needed
echo  [SETUP] Checking dependencies...
pip install -r requirements.txt -q

REM Ask for API key if not already set
if "%GEMINI_API_KEY%"=="" (
    echo.
    set /p GEMINI_API_KEY=" Enter your Gemini API key (AIza...): "
)

echo.
echo  [INFO]  Starting backend on http://127.0.0.1:8000
echo  [INFO]  Open index.html in your browser
echo  [INFO]  Press Ctrl+C to stop
echo.

uvicorn main:app --port 8000
