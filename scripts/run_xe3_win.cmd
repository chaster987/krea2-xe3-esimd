@echo off
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1
set "ONEAPI_DEVICE_SELECTOR=level_zero:gpu"
"%~1"
exit /b %ERRORLEVEL%
