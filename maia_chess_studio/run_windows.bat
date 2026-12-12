@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Execute install_windows.bat primeiro.&pause&exit /b 1)
if not exist "data" mkdir data
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" app.py
pause
