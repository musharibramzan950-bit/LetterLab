@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the LetterLab environment...
    python -m venv .venv
    if errorlevel 1 goto fail
)
echo Checking LetterLab dependencies...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo LetterLab could not start. Check the output above.
echo Install 64-bit Python 3.14 and connect to the internet for the first setup.
pause
exit /b 1
