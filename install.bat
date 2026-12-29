@echo off
setlocal
cd /d "%~dp0"
set "REPAIR=0"
if "%~1"=="" goto args_ok
if /I "%~1"=="--repair" goto repair_arg
echo Usage: install.bat [--repair]
goto fail
:repair_arg
set "REPAIR=1"
:args_ok
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
echo.
echo Local AI Image Studio - Windows installation
echo.

if not exist "%CD%\app.py" (
    echo ERROR: Extract these files into the project directory containing app.py.
    goto fail
)
if not exist "%CD%\requirements-windows.txt" (
    echo ERROR: requirements-windows.txt is missing.
    goto fail
)
if not exist "%CD%\check_environment.py" (
    echo ERROR: check_environment.py is missing.
    goto fail
)
if exist "%VENV_PY%" goto existing
if exist "%CD%\.venv" (
    echo ERROR: .venv exists but has no Python executable.
    echo Inspect or rename the incomplete environment manually, then run again.
    goto fail
)
echo Looking for 64-bit Python 3.13...
py -3.13 -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>&1
if not errorlevel 1 goto create_py
python -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>&1
if not errorlevel 1 goto create_python
echo ERROR: Install 64-bit Python 3.13, then reopen this installer.
echo The tested Python version is 3.13.2.
goto fail
:create_py
py -3.13 -m venv .venv
if errorlevel 1 goto fail
goto install_packages
:create_python
python -m venv .venv
if errorlevel 1 goto fail
goto install_packages
:existing
if "%REPAIR%"=="1" goto install_packages
echo Existing virtual environment found. No packages will be installed or changed.
goto check_environment

:install_packages
"%VENV_PY%" -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 (
    echo ERROR: The existing environment is not 64-bit Python 3.13.
    goto fail
)
echo Installing the tested CUDA 12.4 PyTorch wheels...
"%VENV_PY%" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu124 "torch==2.6.0+cu124" "torchvision==0.21.0+cu124"
if errorlevel 1 goto install_failed
echo Installing the tested Windows package snapshot...
"%VENV_PY%" -m pip install -r "%CD%\requirements-windows.txt"
if errorlevel 1 goto install_failed
:check_environment
echo.
"%VENV_PY%" "%CD%\check_environment.py"
if errorlevel 1 goto check_failed
"%VENV_PY%" -m pip check
if errorlevel 1 goto check_failed
echo.
echo Environment check passed. Run start.bat to open Local AI Image Studio.
echo Run prepare_models.bat to download selected diffusion model weights.
echo Real-ESRGAN is optional and is configured separately.
pause
exit /b 0

:install_failed
echo.
echo Installation failed. The environment has been retained for troubleshooting.
echo You may run install.bat --repair explicitly to retry package installation.
goto fail
:check_failed
echo.
echo Environment check reported a problem. No automatic repair will be performed.
echo Review the messages above before running install.bat --repair.
:fail
echo.
pause
exit /b 1
