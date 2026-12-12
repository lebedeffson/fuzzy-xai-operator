@echo off
rem Bypass the machine-wide execution policy for this project script only.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify.ps1" %*
exit /b %ERRORLEVEL%
