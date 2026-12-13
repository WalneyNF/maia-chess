@echo off
setlocal
cd /d "%~dp0"
title Maia Chess - Instalar Academia Kasparov

echo ==========================================
echo   MAIA CHESS - ACADEMIA KASPAROV
echo   Instalacao local - CPU
echo ==========================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo ERRO: Python Launcher "py" nao encontrado.
  echo Instale Python 3.11 x64 em https://www.python.org/downloads/
  echo Marque a opcao "Add Python to PATH".
  pause
  exit /b 1
)

py -3.11 --version >nul 2>nul
if errorlevel 1 (
  echo Python 3.11 nao encontrado. Tentando Python 3...
  py -3 --version
  if errorlevel 1 (
    echo ERRO: instale Python 3.10 ou 3.11 x64.
    pause
    exit /b 1
  )
  py -3 -m venv .venv
) else (
  py -3.11 -m venv .venv
)
if errorlevel 1 goto :error

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto :error

python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo Instalando PyTorch para CPU (sem CUDA)...
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :error

if not exist data\pgn mkdir data\pgn
if not exist datasets\kasparov mkdir datasets\kasparov
if not exist models mkdir models
if not exist runtime mkdir runtime

echo.
echo INSTALACAO CONCLUIDA.
echo PGNs padrao: %CD%\data\pgn
echo Para iniciar: run_academy.bat
pause
exit /b 0

:error
echo.
echo FALHA NA INSTALACAO. Leia a mensagem acima.
pause
exit /b 1
