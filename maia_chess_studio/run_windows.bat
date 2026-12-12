@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Execute install_windows.bat primeiro.&pause&exit /b 1)
if not exist "data" mkdir data
start "Maia Chess Studio Server" cmd /k ""%CD%\.venv\Scripts\python.exe" "%CD%\app.py""
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:8765
