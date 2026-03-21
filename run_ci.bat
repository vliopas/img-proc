@echo off
setlocal EnableExtensions
set ROOT_DIR=%~dp0
python "%ROOT_DIR%scripts\local_ci.py" %*
exit /b %ERRORLEVEL%
