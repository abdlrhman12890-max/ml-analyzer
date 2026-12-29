@echo off
setlocal
cd /d "%~dp0"
title Smart ML Dataset Analyzer

:: The chat's "Run" button executes Python on this computer, so it is off
:: by default. To allow it for this session, remove "::" from the next line:
:: set ML_ANALYZER_ENABLE_CODE_EXEC=1

set "PY=python"
where python >nul 2>nul
if errorlevel 1 set "PY=py -3"
%PY% --version >nul 2>nul
if errorlevel 1 goto nopython

if not exist "venv\Scripts\python.exe" (
    echo First run: creating a private Python environment in this folder...
    %PY% -m venv venv
    if errorlevel 1 goto venvfail
)

set "VPY=venv\Scripts\python.exe"
"%VPY%" -c "import django, pandas, sklearn, reportlab" >nul 2>nul
if errorlevel 1 (
    echo Installing the requirements. The first run needs internet and takes a few minutes...
    "%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto pipfail
)

echo Preparing the database...
"%VPY%" manage.py migrate --noinput

echo Starting the server on http://127.0.0.1:8000/
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000/"
echo Keep this window open while you use the app. Closing it stops it.
"%VPY%" manage.py runserver 127.0.0.1:8000
goto end

:nopython
echo.
echo Python is not installed, or it is not on PATH.
echo Install Python 3.12 or 3.13 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup, then run this file again.
echo.
pause
exit /b 1

:venvfail
echo.
echo Could not create the virtual environment (venv) in this folder.
echo.
pause
exit /b 1

:pipfail
echo.
echo Could not install the requirements.
echo pandas, NumPy and scikit-learn ship prebuilt wheels for normal CPython 3.10-3.13.
echo If you are on the free-threaded (3.14t) build, use a normal Python 3.12 or 3.13 instead.
echo.
pause
exit /b 1

:end
echo.
echo Server stopped.
pause
