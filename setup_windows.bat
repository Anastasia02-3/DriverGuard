@echo off
setlocal
cd /d "%~dp0"
set "NP=%~1"
echo === DriverGuard: setup ===
set "PYEXE="
for %%V in (3.12 3.11 3.10) do (
  if not defined PYEXE (
    py -%%V -c "import sys" >nul 2>nul && set "PYEXE=py -%%V"
  )
)
if not defined PYEXE (
  python -c "import sys" >nul 2>nul && set "PYEXE=python"
)
if not defined PYEXE goto nopython
echo Using: %PYEXE%
%PYEXE% --version
if exist ".venv" if not exist ".venv\Scripts\python.exe" (
  echo Removing broken .venv ...
  rmdir /s /q ".venv"
)
if exist ".venv\Scripts\python.exe" goto havevenv
echo Creating virtual environment ...
%PYEXE% -m venv .venv
:havevenv
if not exist ".venv\Scripts\python.exe" goto novenv
echo Installing libraries (needs internet, a few minutes) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto piperr
if not exist "models\face_landmarker.task" ".venv\Scripts\python.exe" tools\download_model.py
echo.
echo === Self-test ===
".venv\Scripts\python.exe" main.py --selftest
echo.
echo Done. Next: run_demo.bat (demo without camera) or run_gui.bat (webcam).
if /i not "%NP%"=="nopause" pause
exit /b 0

:nopython
echo.
echo Python 3.10-3.12 was not found.
echo Install Python 3.12 (64-bit) from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" in the installer. Then run this file again.
if /i not "%NP%"=="nopause" pause
exit /b 1

:novenv
echo.
echo Could not create the virtual environment (.venv).
echo Try moving the folder to a path without special characters, e.g. D:\Kursova_DriverGuard.
if /i not "%NP%"=="nopause" pause
exit /b 1

:piperr
echo.
echo Library installation failed. Check the internet connection.
echo Use Python 3.11 or 3.12 (64-bit); Python 3.13+ may be unsupported by MediaPipe.
if /i not "%NP%"=="nopause" pause
exit /b 1
