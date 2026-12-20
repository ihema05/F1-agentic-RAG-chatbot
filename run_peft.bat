@echo off
REM JARVIS PEFT (QLoRA) bonus pipeline. Double-click, or: peft\run_peft.bat 3   (run one step)
REM Every step prints live here and also writes peft\logs\<step>.log
cd /d "%~dp0\.."
set VPY=.venv\Scripts\python.exe
set PYTHONUTF8=1
if not exist %VPY% (
  echo [X] .venv not found. Run run_jarvis.bat once first so the app environment exists.
  pause
  exit /b 1
)
set STEP=%1
if not "%STEP%"=="" goto :run

echo.
echo  JARVIS PEFT pipeline  (Qwen2.5-3B-Instruct + QLoRA on your NVIDIA GPU)
echo  ----------------------------------------------------------------------
echo   1  GPU set-up: CUDA PyTorch + peft + bitsandbytes   (one time)
echo   2  Build training data with the Groq teacher         (uses your Groq key)
echo   3  Train the LoRA adapter on the GPU
echo   4  Export to Ollama as "jarvis-f1"
echo   5  Compare base qwen2.5:3b vs jarvis-f1
echo   A  All steps in order
echo.
set /p STEP=Step to run [1-5 / A]:

:run
if /i "%STEP%"=="A" goto :all
if "%STEP%"=="1" %VPY% -u peft\setup_gpu.py
if "%STEP%"=="2" %VPY% -u peft\make_dataset.py %2 %3 %4 %5
if "%STEP%"=="3" %VPY% -u peft\train_lora.py %2 %3 %4 %5
if "%STEP%"=="4" %VPY% -u peft\export_to_ollama.py %2 %3
if "%STEP%"=="5" %VPY% -u peft\compare.py %2 %3
goto :end

:all
%VPY% -u peft\setup_gpu.py || goto :fail
%VPY% -u peft\make_dataset.py || goto :fail
%VPY% -u peft\train_lora.py || goto :fail
%VPY% -u peft\export_to_ollama.py || goto :fail
%VPY% -u peft\compare.py || goto :fail
goto :end

:fail
echo.
echo [X] A step failed. Details are in peft\logs\
:end
echo.
pause
