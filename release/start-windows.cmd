@echo off
setlocal
cd /d "%~dp0" || goto failed
set "PYTHONHOME="
set "PYTHONPATH="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -I bootstrap.py --probe >nul 2>&1
    if not errorlevel 1 goto existing
)
py -3.12 -I bootstrap.py --probe >nul 2>&1
if not errorlevel 1 goto py312
py -3.11 -I bootstrap.py --probe >nul 2>&1
if not errorlevel 1 goto py311
python -I bootstrap.py --probe >nul 2>&1
if not errorlevel 1 goto fallback
echo Install 64-bit Python 3.12 or 3.11 with pip from python.org.
goto failed

:existing
".venv\Scripts\python.exe" -I bootstrap.py %*
goto done
:py312
py -3.12 -I bootstrap.py %*
goto done
:py311
py -3.11 -I bootstrap.py %*
goto done
:fallback
python -I bootstrap.py %*
:done
if errorlevel 1 goto failed
exit /b 0

:failed
echo Could not start. See README.md for help.
if not defined CI pause
exit /b 1
