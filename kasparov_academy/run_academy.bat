@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Ambiente nao instalado. Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
REM Inicia o servidor em uma janela separada para manter o menu disponivel.
start "WMK Academia Web" /min "%CD%\.venv\Scripts\python.exe" "%CD%\academy.py" serve --host 127.0.0.1 --port 8765
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8765/"
exit /b 0
