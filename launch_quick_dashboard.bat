@echo off
setlocal enabledelayedexpansion
title Quick USRP-2900 Antenna Benchmark Dashboard
color 0B

cd /d "%~dp0"

set "RADIOCONDA_DIR="
if exist "%USERPROFILE%\radioconda"          set "RADIOCONDA_DIR=%USERPROFILE%\radioconda"
if not defined RADIOCONDA_DIR if exist "C:\radioconda"               set "RADIOCONDA_DIR=C:\radioconda"
if not defined RADIOCONDA_DIR if exist "%LOCALAPPDATA%\radioconda"   set "RADIOCONDA_DIR=%LOCALAPPDATA%\radioconda"
if not defined RADIOCONDA_DIR if exist "C:\ProgramData\radioconda"   set "RADIOCONDA_DIR=C:\ProgramData\radioconda"

if defined RADIOCONDA_DIR (
    set "PATH=%RADIOCONDA_DIR%;%RADIOCONDA_DIR%\Scripts;%RADIOCONDA_DIR%\Library\bin;!PATH!"
    set "PYTHONPATH=%~dp0;!PYTHONPATH!"
    set "PY_CMD=%RADIOCONDA_DIR%\python.exe"
) else (
    set "PY_CMD=python"
)

"%PY_CMD%" "%~dp0quick_antenna_dashboard.py" %*

if %ERRORLEVEL% NEQ 0 (
    echo Exited with code %ERRORLEVEL%.
    pause
)
