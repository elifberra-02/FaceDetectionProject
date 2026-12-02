@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo HATA: Projenin .venv ortami bulunamadi. README.md kurulum adimlarini izleyin. 1>&2
    popd
    exit /b 1
)

".venv\Scripts\python.exe" -u "src\run_experiment.py" --images "data\images" --annotations "data\annotations.csv" --output "outputs" %*
set "FACE_PROJECT_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %FACE_PROJECT_EXIT_CODE%
