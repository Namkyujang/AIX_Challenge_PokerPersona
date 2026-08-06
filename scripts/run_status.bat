@echo off
chcp 65001 > nul
REM ==========================================================================
REM  Push collection progress to the GitHub `status` branch every N minutes,
REM  so it can be checked from a phone while away from the lab.
REM
REM  Usage:  scripts\run_status.bat                 (main720, every 15 min)
REM          scripts\run_status.bat main720 900
REM
REM  Run from the repository root, in a SEPARATE window from the collection.
REM  It never touches the working tree - it builds a commit object with git
REM  plumbing and force-pushes it, so HEAD and the index stay untouched.
REM
REM  ASCII-only on purpose: cmd re-reads the batch file after each command and
REM  non-ASCII bytes combined with chcp make the parser misread comments.
REM ==========================================================================
setlocal enabledelayedexpansion
set PYTHONIOENCODING=utf-8

set OUT=%~1
if "%OUT%"=="" set OUT=main720
set EVERY=%~2
if "%EVERY%"=="" set EVERY=900

if not exist outputs mkdir outputs
set LOG=outputs\%OUT%_status.log

:loop
.venv\Scripts\python.exe scripts\push_status.py outputs\%OUT% --target 720 >> "%LOG%" 2>&1
timeout /t %EVERY% /nobreak > nul
goto loop
