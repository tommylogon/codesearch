@echo off
setlocal
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
set "PYTHONIOENCODING=utf-8"

if exist "C:\ProgramData\miniconda3\python.exe" (
    "C:\ProgramData\miniconda3\python.exe" -u -m codesearch %*
) else (
    python -u -m codesearch %*
)
exit /b %ERRORLEVEL%
