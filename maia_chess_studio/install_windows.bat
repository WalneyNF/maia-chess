@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo Maia Chess Database & Training Studio
echo Instalador Windows - ambiente CPU
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (echo Python Launcher nao encontrado. Instale Python 3.11 ou 3.12 e marque Add Python to PATH.&pause&exit /b 1)
py -3.11 --version >nul 2>nul
if errorlevel 1 (
  py -3.12 --version >nul 2>nul
  if errorlevel 1 (echo Instale Python 3.11 ou 3.12. &pause&exit /b 1)
  set PY=py -3.12
) else (set PY=py -3.11)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install Flask python-chess
echo.
echo Instalando PyTorch para CPU. Pode levar alguns minutos e baixar varios GB.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (echo AVISO: PyTorch nao foi instalado. Banco e filtros ainda podem funcionar; execute este BAT novamente para tentar o treinamento.)
echo.
echo Instalacao finalizada.
pause
