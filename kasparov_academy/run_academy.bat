@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Ambiente nao instalado. Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
.venv\Scripts\python.exe academy.py serve --host 127.0.0.1 --port 8765
pause
