@echo off
rem Opens Face Quarantine in the browser. Installs it first if needed.
setlocal EnableExtensions DisableDelayedExpansion
title Face Quarantine
if not defined FACE_QUARANTINE_HOME set "FACE_QUARANTINE_HOME=%LOCALAPPDATA%\FaceQuarantine"
set "FQ=%FACE_QUARANTINE_HOME%"

if exist "%FQ%\installed.ok" goto run
if not exist "%~dp0install.bat" goto notextracted
call "%~dp0install.bat" nopause
if errorlevel 1 exit /b 1

:run
set "PYTHONPATH=%FQ%\app"
set "PYTHONUTF8=1"
cd /d "%FQ%"
"%FQ%\venv\Scripts\python.exe" -m facequarantine.web %*
if errorlevel 1 pause
exit /b 0

:notextracted
echo Extract the whole zip first: right-click it and choose "Extract All".
echo Then run start.bat from the extracted folder.
pause
exit /b 1
