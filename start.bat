@echo off
rem Opens the web interface. The first run installs the libraries into
rem %USERPROFILE%\.dichpdf\venv (outside this folder, so Dropbox/OneDrive don't sync them).
title Dich PDF
cd /d "%~dp0"
set "VENV=%USERPROFILE%\.dichpdf\venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Dang cai dat lan dau, vui long doi vai phut...
    python -m venv "%VENV%" || goto :error
    "%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)
echo Cong cu Dich PDF dang chay tai http://127.0.0.1:7860
echo Dong cua so nay de tat cong cu.
"%VENV%\Scripts\python.exe" app.py
goto :eof

:error
echo Cai dat that bai. Hay kiem tra da cai Python 3.10 tro len (https://www.python.org/downloads/).
pause
