@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
set "SOURCE=%~1"
if "%SOURCE%"=="" set "SOURCE=D:\engines\partidas\kasparov"
.venv\Scripts\python.exe academy.py analyze --source "%SOURCE%"
pause
