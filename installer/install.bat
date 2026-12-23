@echo off
rem Installs everything into one private folder. No administrator rights needed.
setlocal EnableExtensions DisableDelayedExpansion
title Face Quarantine installer
set "HERE=%~dp0"
if not defined FACE_QUARANTINE_HOME set "FACE_QUARANTINE_HOME=%LOCALAPPDATA%\FaceQuarantine"
set "FQ=%FACE_QUARANTINE_HOME%"

if not exist "%HERE%app\facequarantine\web.py" goto notextracted
if /i "%PROCESSOR_ARCHITECTURE%"=="x86" if not defined PROCESSOR_ARCHITEW6432 goto not64

echo Installing into "%FQ%"
if not exist "%FQ%" mkdir "%FQ%"
if exist "%FQ%\installed.ok" del /q "%FQ%\installed.ok"
if exist "%FQ%\app" rmdir /s /q "%FQ%\app"
xcopy "%HERE%app" "%FQ%\app" /e /i /q /y >nul
if errorlevel 1 goto failed
copy /y "%HERE%tools\windows\uv.exe" "%FQ%\uv.exe" >nul
if errorlevel 1 goto failed

set "UV_PYTHON_INSTALL_DIR=%FQ%\python"
set "UV_CACHE_DIR=%FQ%\download-cache"
set "UV_NO_CONFIG=1"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_LINK_MODE=copy"
set "PYTHONPATH=%FQ%\app"
set "PYTHONUTF8=1"

echo.
echo Step 1 of 3: Python
"%FQ%\uv.exe" venv --quiet --clear --python cpython-3.12-windows-x86_64 "%FQ%\venv"
if errorlevel 1 goto failed
echo Step 2 of 3: OpenCV, face recognition and photo/video libraries
"%FQ%\uv.exe" pip install --python "%FQ%\venv\Scripts\python.exe" --no-deps --only-binary :all: --require-hashes -r "%FQ%\app\requirements.lock"
if errorlevel 1 goto failed
echo Step 3 of 3: Face model and final check
"%FQ%\venv\Scripts\python.exe" -m facequarantine.selfcheck
if errorlevel 1 goto failed
if exist "%FQ%\download-cache" rmdir /s /q "%FQ%\download-cache"
echo ok>"%FQ%\installed.ok"

echo.
echo Installation successful. Double-click start.bat to open the app.
if not "%~1"=="nopause" pause
exit /b 0

:notextracted
echo Extract the whole zip first: right-click it and choose "Extract All".
echo Then run install.bat from the extracted folder.
pause
exit /b 1

:not64
echo This app needs 64-bit Windows.
pause
exit /b 1

:failed
echo.
echo Installation did not finish. Check your internet connection and run install.bat again.
pause
exit /b 1
