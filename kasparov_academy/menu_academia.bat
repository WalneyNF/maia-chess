@echo off
setlocal
cd /d "%~dp0"
:menu
cls
echo ==============================================
echo       WMK - ACADEMIA DE XADREZ
echo ==============================================
echo.
echo [1] Atualizar projeto pelo GitHub
echo [2] Abrir Academia Web
echo [3] Compilar / verificar Python
echo [4] Treinar rede (dataset ja preparado)
echo [5] Instalar / reparar ambiente Python
echo [6] Sair
echo [7] Abrir Leitor PGN (testes)
echo [8] Abrir Analise da colecao
echo.
choice /c 12345678 /n /m "Escolha uma opcao: "
if errorlevel 8 (
  start "" "http://127.0.0.1:8765/analise"
  goto :menu
)
if errorlevel 7 (
  start "" "http://127.0.0.1:8765/leitor-pgn"
  goto :menu
)
if errorlevel 6 goto :end
if errorlevel 5 (
  call install_windows.bat
  goto :menu
)
if errorlevel 4 (
  call treinar.bat
  goto :menu
)
if errorlevel 3 (
  call compilar.bat
  goto :menu
)
if errorlevel 2 (
  call run_academy.bat
  goto :menu
)
if errorlevel 1 (
  call atualizar.bat
  goto :menu
)
:end
exit /b 0
