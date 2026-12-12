@echo off
setlocal EnableExtensions
title WMK - Atualizar Academia de Xadrez
set "ACADEMY=%~dp0"
for %%I in ("%ACADEMY%..") do set "REPO=%%~fI"
set "BRANCH=feature/kasparov-academy-windows"

echo ==============================================
echo   WMK - ATUALIZAR ACADEMIA
echo ==============================================
echo Repositorio: "%REPO%"
echo Branch: %BRANCH%
echo.

where git >nul 2>nul
if errorlevel 1 (
  echo ERRO: Git nao encontrado no PATH.
  goto :fail
)
git -C "%REPO%" rev-parse --show-toplevel >nul 2>nul
if errorlevel 1 (
  echo ERRO: Esta pasta nao parece estar dentro do repositorio Git.
  goto :fail
)

for /f "delims=" %%B in ('git -C "%REPO%" branch --show-current') do set "CURRENT=%%B"
if not "%CURRENT%"=="%BRANCH%" (
  echo Branch atual: %CURRENT%
  echo Mudando para %BRANCH%...
  git -C "%REPO%" checkout "%BRANCH%"
  if errorlevel 1 goto :fail
)

echo.
echo Baixando atualizacoes...
git -C "%REPO%" pull --ff-only origin "%BRANCH%"
if errorlevel 1 (
  echo.
  echo ERRO: Atualizacao nao concluida.
  echo Verifique sua conexao e se existem alteracoes locais conflitantes.
  goto :fail
)

echo.
echo ==============================================
echo   ACADEMIA ATUALIZADA COM SUCESSO
echo ==============================================
echo Para compilar: compilar.bat
echo Para treinar:  treinar.bat
echo Para abrir:    run_academy.bat
pause
exit /b 0

:fail
echo.
echo Operacao interrompida. Nenhum arquivo local foi sobrescrito a forca.
pause
exit /b 1
