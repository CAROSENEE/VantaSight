@echo off
setlocal
cd /d "%~dp0\.."

set "PYTHON=.venv\Scripts\python.exe"
set "PREFILL=reports\vd-1_assistant_visual_draft.jsonl"

if not exist "%PYTHON%" (
    echo VantaSight virtual environment not found. Set up the project dependencies first.
    pause
    exit /b 1
)

if not exist "%PREFILL%" (
    echo Unverified assistant visual draft not found: %PREFILL%
    pause
    exit /b 1
)

echo Assistant draft suggestions are unverified. Do not use them as ground truth.
"%PYTHON%" "tools\open_review_gallery.py" --video "data\input\videos\vd-1.mp4" --prefill-jsonl "%PREFILL%"
if errorlevel 1 (
    echo.
    echo Review gallery could not be opened. Read the dialog or error above.
    pause
    exit /b 1
)
