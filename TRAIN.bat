@echo off
setlocal
cd /d "%~dp0"
title Training the emotion models

set "PY=%~dp0venv\Scripts\python.exe"
if exist "%PY%" goto check
set "PY=%~dp0..\IR_System\venv\Scripts\python.exe"
if exist "%PY%" goto check

:create
echo Setting up Python packages. This happens once and can take a while.
py -3.11 -m venv venv
if errorlevel 1 (
  echo Python 3.11 was not found. Install it from python.org and run this again.
  pause
  exit /b 1
)
set "PY=%~dp0venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo The packages could not be installed. Check your internet connection and free disk space.
  pause
  exit /b 1
)
goto train

:check
"%PY%" -c "import cv2, mediapipe, torch, torchvision, sklearn, skimage, seaborn, joblib, ultralytics, onnx, onnxruntime; mediapipe.solutions" >nul 2>nul
if not errorlevel 1 goto train
if exist "%~dp0venv\Scripts\python.exe" (
  "%~dp0venv\Scripts\python.exe" -m pip install -r requirements.txt
  set "PY=%~dp0venv\Scripts\python.exe"
  goto train
)
goto create

:train
echo Using %PY%
set PYTHONUTF8=1
"%PY%" train_all.py %*
echo.
if exist outputs\RESULTS.md start "" notepad outputs\RESULTS.md
pause
