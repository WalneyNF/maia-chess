@echo off
setlocal
cd /d "%~dp0"
title WMK - Verificar e Compilar Academia

echo ==============================================
echo   WMK - COMPILACAO / VERIFICACAO PYTHON
echo ==============================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo ERRO: ambiente Python nao encontrado.
  echo Execute install_windows.bat primeiro.
  pause
  exit /b 1
)

echo Verificando sintaxe de academy.py...
".venv\Scripts\python.exe" -m py_compile academy.py
if errorlevel 1 goto :error

echo.
echo Compilacao concluida. Nenhum erro de sintaxe encontrado.
echo Arquivo compilado: academy.py
pause
exit /b 0

:error
echo.
echo FALHA: corrija os erros exibidos acima.
pause
exit /b 1
