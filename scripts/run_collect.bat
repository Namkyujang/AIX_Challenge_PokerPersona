@echo off
chcp 65001 > nul
REM ==========================================================================
REM  Unattended collection runner - restarts itself if the run dies.
REM
REM  Why: 720 runs x batch-1 takes ~40h, spanning the weekend. If nobody is
REM  around when it crashes, the remaining time is lost. --out fixes the output
REM  directory name, so re-running is the same as resuming.
REM
REM  Usage:  scripts\run_collect.bat            (default: 240 scenarios = 720 runs)
REM          scripts\run_collect.bat 1 pilot2   (pilot: 1 scenario = 3 runs)
REM
REM  Run from the repository root. Progress goes to outputs\<name>_run.log
REM
REM  NOTE: this file is ASCII-only on purpose. cmd re-reads the batch file after
REM  each command, and non-ASCII bytes combined with chcp make the parser
REM  misread comment lines as commands. Do not add Korean text here.
REM
REM  PYTHONIOENCODING is required: when stdout is redirected to a file, Python
REM  falls back to cp949, and the symbols collect.py prints are not in cp949,
REM  so it dies with UnicodeEncodeError. It does not happen on a bare console.
REM ==========================================================================
setlocal enabledelayedexpansion
set PYTHONIOENCODING=utf-8

set N=%~1
if "%N%"=="" set N=240
set OUT=%~2
if "%OUT%"=="" set OUT=main720

if not exist outputs mkdir outputs
set LOG=outputs\%OUT%_run.log

set TRIES=0
:loop
set /a TRIES+=1
if !TRIES! gtr 500 (
  echo [%date% %time%] too many retries - giving up >> "%LOG%"
  goto end
)
echo. >> "%LOG%"
echo [%date% %time%] ===== attempt !TRIES! ===== >> "%LOG%"
.venv\Scripts\python.exe scripts\collect.py --n %N% --street turn --out %OUT% >> "%LOG%" 2>&1
if !errorlevel! equ 0 goto done
echo [%date% %time%] exited with code !errorlevel! - retrying in 60s >> "%LOG%"
timeout /t 60 /nobreak > nul
goto loop

:done
echo [%date% %time%] ===== finished after !TRIES! attempt(s) ===== >> "%LOG%"
:end
endlocal
