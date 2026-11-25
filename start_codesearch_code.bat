@echo off
setlocal enabledelayedexpansion
title codesearch - F:\AI\code

set "TARGET_DIR=F:\AI\code"
set "SCRIPT_DIR=F:\AI\codesearch"
set "PY=C:\ProgramData\miniconda3\python.exe"
set "HF_PY=F:\AI\hfenv\Scripts\python.exe"
set "PYTHONPATH=%SCRIPT_DIR%\src"
set "CODESEARCH_ROOT=%TARGET_DIR%"
set "PYTHONUNBUFFERED=1"
set "CODESEARCH_LOG_STDERR=1"
set "CODESEARCH_LOG_LEVEL=DEBUG"
set "CODESEARCH_DEBUG_TIMINGS=1"

echo ============================================================
echo  codesearch (VERBOSE DEBUG)  -  %TARGET_DIR%
echo ============================================================
echo.

rem --- index + embed target ----------------------------------------
echo [1/2] Indexing and embedding %TARGET_DIR%...
echo       (Ctrl+C to stop at any time)
echo.
"%PY%" -u -m codesearch -r "%TARGET_DIR%" index

rem --- web UI ------------------------------------------------------
echo.
echo [2/2] Starting web UI on http://127.0.0.1:5002...
"%PY%" -u -m codesearch -r "%TARGET_DIR%" serve
pause
