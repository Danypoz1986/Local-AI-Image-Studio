@echo off
setlocal
cd /d "%~dp0"
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo Run install.bat first.
    goto fail
)
echo Local AI Image Studio - Prepare a model
echo Each model is downloaded separately into your Hugging Face cache.
echo Review its license and make sure you have sufficient disk space.
echo.
echo 1. Stable Diffusion 1.5
echo 2. Stable Diffusion XL 1.0
echo 3. Stable Diffusion 3.5 Medium
echo 4. Stable Diffusion 3.5 Large ^(experimental, high memory^)
echo 5. Stable Diffusion 3.5 Large Turbo ^(experimental, high memory^)
echo 6. Cancel
choice /C 123456 /N /M "Choose one model (1-6): "
if errorlevel 255 goto fail
if errorlevel 6 exit /b 0
if errorlevel 5 goto sd35turbo
if errorlevel 4 goto sd35large
if errorlevel 3 goto sd35
if errorlevel 2 goto sdxl
if errorlevel 1 goto sd15
goto fail
:sd15
set "MODEL=sd15"
goto prepare
:sdxl
set "MODEL=sdxl"
goto prepare
:sd35
set "MODEL=sd35"
goto prepare
:sd35large
set "MODEL=sd35large"
goto prepare
:sd35turbo
set "MODEL=sd35turbo"
:prepare
"%VENV_PY%" "%CD%\prepare_model.py" %MODEL%
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo.
pause
exit /b 1
