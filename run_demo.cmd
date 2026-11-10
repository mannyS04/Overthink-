@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>&1
if not errorlevel 1 (
    uv run --no-project --no-python-downloads python -B demo.py %*
    exit /b
)
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -B demo.py %*
    exit /b
)
where python >nul 2>&1
if not errorlevel 1 (
    python -B demo.py %*
    exit /b
)
echo Python 3.10 or newer with Tkinter is required. See README.md.
pause
exit /b 1
