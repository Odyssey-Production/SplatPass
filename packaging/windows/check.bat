@echo off
rem Names everything this machine misses.
set "SPLATPASS_ROOT=%~dp0"
setlocal EnableDelayedExpansion
powershell -NoProfile -ExecutionPolicy Bypass -File "!SPLATPASS_ROOT!launch.ps1" check
set "code=!errorlevel!"
if not defined SPLATPASS_NO_PAUSE pause
exit /b !code!
