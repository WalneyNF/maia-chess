@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title WMK - Treinar Nova Rede

if not exist ".venv\Scripts\python.exe" (
  echo ERRO: ambiente Python nao encontrado.
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)

if not exist "datasets\kasparov\train.jsonl" (
  echo ERRO: dataset de treinamento nao encontrado.
  echo.
  echo Abra run_academy.bat, escolha a pasta dos PGNs,
  echo configure os filtros desejados e clique em:
  echo Importar partidas e preparar dataset.
  pause
  exit /b 1
)

set "EPOCHS=%~1"
set "BATCH=%~2"
set "THREADS=%~3"
if "%EPOCHS%"=="" set "EPOCHS=20"
if "%BATCH%"=="" set "BATCH=64"
if "%THREADS%"=="" set "THREADS=2"

echo ==============================================
echo   WMK - TREINAMENTO DA REDE
echo ==============================================
echo Epocas:       %EPOCHS%
echo Batch size:   %BATCH%
echo Threads CPU:  %THREADS%
echo.
echo Um novo checkpoint sera criado em models.
echo Os modelos anteriores serao preservados.
echo.

".venv\Scripts\python.exe" academy.py train --epochs %EPOCHS% --batch-size %BATCH% --threads %THREADS%
if errorlevel 1 goto :error

echo.
echo TREINAMENTO CONCLUIDO.
pause
exit /b 0

:error
echo.
echo FALHA NO TREINAMENTO. Consulte a mensagem acima e runtime\training_console.log, se disponivel.
pause
exit /b 1
