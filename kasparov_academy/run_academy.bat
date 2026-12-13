@echo off
setlocal
cd /d "%~dp0"
call abrir_pagina.bat /
exit /b %errorlevel%
