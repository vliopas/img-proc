@echo off
setlocal EnableExtensions
set SCRIPT_DIR=%~dp0
python "%SCRIPT_DIR%local_ci.py" %*
exit /b %ERRORLEVEL%
