@echo off
setlocal enabledelayedexpansion
title NI USRP-2900 Antenna Benchmark Suite
color 0B

echo =====================================================================
echo  NI USRP-2900 Antenna Benchmark Suite (Active Loopback / Passive RX)
echo =====================================================================
echo.

cd /d "%~dp0"

set "RADIOCONDA_DIR="
if exist "%USERPROFILE%\radioconda"          set "RADIOCONDA_DIR=%USERPROFILE%\radioconda"
if not defined RADIOCONDA_DIR if exist "C:\radioconda"               set "RADIOCONDA_DIR=C:\radioconda"
if not defined RADIOCONDA_DIR if exist "%LOCALAPPDATA%\radioconda"   set "RADIOCONDA_DIR=%LOCALAPPDATA%\radioconda"
if not defined RADIOCONDA_DIR if exist "C:\ProgramData\radioconda"   set "RADIOCONDA_DIR=C:\ProgramData\radioconda"

if defined RADIOCONDA_DIR (
    echo [OK] Radioconda: %RADIOCONDA_DIR%
    set "PATH=%RADIOCONDA_DIR%;%RADIOCONDA_DIR%\Scripts;%RADIOCONDA_DIR%\Library\bin;!PATH!"
    set "PYTHONPATH=%~dp0;!PYTHONPATH!"
    set "PY_CMD=%RADIOCONDA_DIR%\python.exe"
) else (
    echo [WARN] Radioconda not found -- using system python
    set "PY_CMD=python"
)

echo Launching Antenna Benchmark GUI...
"%PY_CMD%" "%~dp0antenna_benchmark_gui.py" %*

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Exited with code %ERRORLEVEL%.
    pause
)
