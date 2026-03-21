@echo off
setlocal
set ROOT_DIR=%~dp0
python "%ROOT_DIR%scripts\build_project.py" %*
exit /b %ERRORLEVEL%
