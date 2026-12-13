@echo off
setlocal
cd /d "%~dp0"
set "PAGE=%~1"
if not defined PAGE set "PAGE=/"
if not exist .venv\Scripts\python.exe (
  echo Ambiente nao instalado. Execute install_windows.bat primeiro.
  pause
  exit /b 1
)
REM Verifica se o servidor ja esta ativo; inicia apenas se necessario.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$c=New-Object Net.Sockets.TcpClient; try {$c.Connect('127.0.0.1',8765); $ok=$true} catch {$ok=$false} finally {$c.Dispose()}; if (-not $ok) {Start-Process -FilePath '%CD%\.venv\Scripts\python.exe' -ArgumentList 'academy.py serve --host 127.0.0.1 --port 8765' -WorkingDirectory '%CD%' -WindowStyle Minimized; Start-Sleep -Seconds 3}"
if errorlevel 1 (
  echo Nao foi possivel iniciar/verificar a Academia Web.
  pause
  exit /b 1
)
start "" "http://127.0.0.1:8765%PAGE%"
exit /b 0
