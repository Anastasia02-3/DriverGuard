@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "NP=%~1"
if not exist ".venv\Scripts\python.exe" goto nosetup
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
".venv\Scripts\python.exe" -m pytest -q tests
if /i not "%NP%"=="nopause" pause
exit /b 0
:nosetup
echo Run setup_windows.bat first.
if /i not "%NP%"=="nopause" pause
exit /b 1
