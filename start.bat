@echo off
setlocal
cd /d "%~dp0"
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
if not exist "%CD%\app.py" (
    echo ERROR: app.py is missing. Place this launcher in the project directory.
    goto fail
)
if not exist "%VENV_PY%" (
    echo ERROR: Virtual environment not found. Run install.bat first.
    goto fail
)
"%VENV_PY%" "%CD%\app.py"
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Local AI Image Studio could not start or stopped with an error.
pause
exit /b 1
