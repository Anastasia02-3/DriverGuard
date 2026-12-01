@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto nosetup
".venv\Scripts\python.exe" tools\record_video.py drowsy %*
pause
exit /b 0
:nosetup
echo Run setup_windows.bat first.
pause
exit /b 1
