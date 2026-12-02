@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1

if not exist ".venv\Scripts\pythonw.exe" (
    echo ERROR: The project Python environment was not found. Follow the setup steps in README.md.
    pause
    popd
    exit /b 1
)

start "" "%~dp0.venv\Scripts\pythonw.exe" -B "%~dp0src\test_gui.py"
set "FACE_GUI_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %FACE_GUI_EXIT_CODE%
