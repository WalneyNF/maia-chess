@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
.venv\Scripts\python.exe evaluate_policy.py --weights "models\kasparov_policy.pt" --dataset "datasets\kasparov\test.jsonl" --threads 2
pause
