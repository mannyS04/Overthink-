@echo off
setlocal
cd /d "%~dp0" || exit /b 1

where uv >nul 2>&1
if not errorlevel 1 (
    set "rover_python=uv run --no-project --no-python-downloads python"
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        set "rover_python=py -3"
    ) else (
        where python >nul 2>&1
        if errorlevel 1 (
            echo Python 3.10 or newer with Tk is required. See README.md.
            goto failed
        )
        set "rover_python=python"
    )
)

if /i "%~1"=="--help" goto launch
if /i "%~1"=="--held-out" goto launch
if not exist "build\rollout.dll" (
    echo Building the rollout library...
    %rover_python% -B build_rollout.py
    if errorlevel 1 goto failed
)

:launch
%rover_python% -B interactive_demo.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo See README.md for Python, Tk, and compiler setup.
pause
exit /b 1
