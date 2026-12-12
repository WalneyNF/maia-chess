@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
if not exist models\kasparov_policy.pt (
  echo Checkpoint models\kasparov_policy.pt nao encontrado.
  pause
  exit /b 1
)
.venv\Scripts\python.exe kasparov_uci.py --weights "models\kasparov_policy.pt" --threads 2
