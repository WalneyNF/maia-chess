@echo off
setlocal EnableExtensions
title WMK - Limpar Academia Kasparov

echo ============================================================
echo   WMK KASPAROV ACADEMY - CANCELAR E LIMPAR EXPERIMENTO
echo ============================================================
echo.
echo Esta operacao vai:
echo   - Encerrar o processo Python de treinamento da Academia;
echo   - Apagar TODOS os modelos em models (inclusive incompletos);
echo   - Apagar datasets, metricas, logs e estados em runtime;
echo   - Preservar os PGNs originais e os arquivos do programa.
echo.
set /p CONFIRM=Digite APAGAR para confirmar:
if /I not "%CONFIRM%"=="APAGAR" (
  echo.
  echo Operacao cancelada. Nada foi apagado.
  pause
  exit /b 0
)

echo.
echo [1/3] Procurando processo de treinamento...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$targets = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -match '(?i)academy\.py' -and $_.CommandLine -match '(?i)(^|\s)train(\s|$)' }); foreach ($p in $targets) { Write-Host ('Encerrando PID ' + $p.ProcessId + ': ' + $p.CommandLine); Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop }; Start-Sleep -Seconds 2; $left = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -match '(?i)academy\.py' -and $_.CommandLine -match '(?i)(^|\s)train(\s|$)' }); if ($left.Count -gt 0) { Write-Error 'Ainda existe processo de treinamento ativo.'; exit 2 }; Write-Host 'Nenhum treinamento da Academia em execucao.'"
if errorlevel 1 (
  echo ERRO: nao foi possivel confirmar o encerramento do treinamento.
  echo Os arquivos nao foram apagados para evitar corrupcao.
  pause
  exit /b 1
)

echo.
echo [2/3] Apagando checkpoints e modelos...
if exist "models" (
  del /f /q "models\*" 2>nul
  for /d %%D in ("models\*") do if exist "%%~fD" rmdir /s /q "%%~fD"
)

echo.
echo [3/3] Apagando datasets, metricas e logs...
if exist "datasets\kasparov" rmdir /s /q "datasets\kasparov"
if exist "runtime" rmdir /s /q "runtime"
if not exist "datasets\kasparov" mkdir "datasets\kasparov"
if not exist "runtime" mkdir "runtime"
if not exist "models" mkdir "models"

echo.
echo ============================================================
echo LIMPEZA CONCLUIDA.
echo Modelos restantes:
dir /b "models" 2>nul
echo PGNs originais foram preservados.
echo ============================================================
pause
endlocal
