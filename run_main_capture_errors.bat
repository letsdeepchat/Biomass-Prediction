@echo off
REM Run main.py and capture terminal errors into errors.txt
REM Usage: run_main_capture_errors.bat

setlocal ENABLEDELAYEDEXPANSION
cd /d %~dp0

REM Clear previous errors file
break > errors.txt

REM Run Python, redirect only stderr to errors.txt
REM To also show errors on console, use powershell tee
where powershell >nul 2>nul
if %ERRORLEVEL%==0 (
    powershell -NoProfile -Command "& { $p = Start-Process python -ArgumentList 'main.py' -NoNewWindow -RedirectStandardError 'errors.txt' -PassThru; $p.WaitForExit(); exit $p.ExitCode }"
) else (
    REM Fallback: simple redirection, errors will not echo to console
    python main.py 2> errors.txt
)

exit /b %ERRORLEVEL%