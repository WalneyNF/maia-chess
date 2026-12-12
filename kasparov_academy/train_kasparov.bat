@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
.venv\Scripts\python.exe academy.py train --epochs 20 --batch-size 64 --threads 2
pause
