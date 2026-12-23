@echo off
rem Drop a video, or a folder of pictures, on this file.
rem Batch mangles names with & ! and %%: launch.ps1 reads them from the whole command line.
set "SPLATPASS_ROOT=%~dp0"
setlocal EnableDelayedExpansion
set "SPLATPASS_CMDLINE=!cmdcmdline!"
powershell -NoProfile -ExecutionPolicy Bypass -File "!SPLATPASS_ROOT!launch.ps1" run
set "code=!errorlevel!"
if not defined SPLATPASS_NO_PAUSE pause
rem Not "exit /b": cmd would go on with what follows an & in an unquoted file name.
exit !code!
