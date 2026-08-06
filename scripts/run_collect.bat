@echo off
REM ===========================================================================
REM  무인 수집 러너 - 죽으면 스스로 다시 뜬다.
REM
REM  왜 필요한가: 720건 x 배치1이면 40시간대라 주말을 넘긴다. 그동안 사람이
REM  없으면 한 번 죽는 순간 남은 시간이 통째로 날아간다. --out 으로 출력
REM  디렉터리 이름을 고정하면 재실행이 곧 이어받기가 되므로 그냥 다시 띄우면 된다.
REM
REM  사용:  scripts\run_collect.bat            (기본: 시나리오 240 = 720건)
REM         scripts\run_collect.bat 4 pilot    (파일럿 12건)
REM
REM  * 저장소 루트에서 실행할 것. 진행 상황은 outputs\<이름>_run.log 에 쌓인다.
REM  * PYTHONIOENCODING 은 필수다. 로그로 리디렉션하면 파이썬 stdout 이 cp949 가
REM    되는데 collect.py 가 찍는 기호가 cp949 에 없어 UnicodeEncodeError 로 죽는다.
REM    (콘솔로 볼 때는 안 터진다 - 리디렉션할 때만 나는 함정이다)
REM ===========================================================================
setlocal enabledelayedexpansion
chcp 65001 > nul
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
  echo [%date% %time%] 재시도 500회 초과 - 중단 >> "%LOG%"
  goto end
)
echo. >> "%LOG%"
echo [%date% %time%] ===== 시도 !TRIES! ===== >> "%LOG%"
.venv\Scripts\python.exe scripts\collect.py --n %N% --street turn --out %OUT% >> "%LOG%" 2>&1
if !errorlevel! equ 0 goto done
echo [%date% %time%] 비정상 종료 (코드 !errorlevel!) - 60초 후 재시도 >> "%LOG%"
timeout /t 60 /nobreak > nul
goto loop

:done
echo [%date% %time%] ===== 완료 (시도 !TRIES!회) ===== >> "%LOG%"
:end
endlocal
