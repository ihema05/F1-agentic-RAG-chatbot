@echo off
REM JARVIS one-click setup + start. Double-click this file.
REM Re-uses your Anaconda base environment (PyTorch, NumPy, pandas ... already installed)
REM through a virtual environment with --system-site-packages, so only missing packages are downloaded.
REM Full output of every step goes to logs\setup.log
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\setup.log
echo ==== JARVIS setup %date% %time% ==== > %LOG%

REM ---- base Python: Anaconda first, then any Python 3.10-3.13 ----
set PY=
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY (
  for %%v in (3.12 3.11 3.13 3.10) do (
    if not defined PY ( py -%%v --version >nul 2>&1 && set "PY=py -%%v" )
  )
)
if not defined PY (
  echo [X] No Python found. >> %LOG%
  echo [X] No Python 3.10-3.13 found.
  goto :fail
)
echo Base Python: %PY% >> %LOG%
%PY% --version >> %LOG% 2>&1

REM ---- settings file: create it on first run and ask for the Groq key ----
if not exist .env (
  copy groq_settings_template.txt .env >nul
  echo.
  echo  First run: paste your Groq API key on the last line of the file that opens, save, close Notepad.
  echo  Free key: https://console.groq.com/keys
  notepad .env
)

REM ---- a .venv copied from another PC does not work here: rebuild it ----
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys" >nul 2>&1 || (
    echo     The .venv folder came from another computer, rebuilding it...
    rmdir /s /q .venv
  )
)

echo [1/5] Creating virtual environment on top of Anaconda (re-uses PyTorch)...
if not exist .venv\Scripts\python.exe (
  %PY% -m venv --system-site-packages .venv >> %LOG% 2>&1 || goto :fail
)
set VPY=.venv\Scripts\python.exe

echo [2/5] Installing only the missing packages...
%VPY% -m pip install -r requirements.txt >> %LOG% 2>&1 || goto :fail

echo [3/5] Downloading F1 data (FIA rules + Wikipedia)...
if not exist data\corpus\wikipedia\manifest.json (
  %VPY% -m scripts.download_corpus >> %LOG% 2>&1 || goto :fail
) else (
  echo     already downloaded, skipping
)

echo [4/5] Building the search index...
if not exist data\chroma\ingest_stats.json (
  %VPY% -m src.ingestion.ingest >> %LOG% 2>&1 || goto :fail
) else (
  echo     already built, skipping
)

echo [5/5] Running tests...
%VPY% -m pytest -q >> %LOG% 2>&1
echo ==== SETUP DONE ==== >> %LOG%

echo.
echo Starting JARVIS in your browser. Keep this window open; close it to stop JARVIS.
%VPY% -m streamlit run ui\app.py
goto :eof

:fail
echo ==== FAILED ==== >> %LOG%
echo.
echo [X] A step failed. Details are in logs\setup.log
pause
