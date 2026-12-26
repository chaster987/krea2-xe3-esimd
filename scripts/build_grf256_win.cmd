@echo off
setlocal
if "%~2"=="" exit /b 2
set "TMP=D:\krea2-xpu-cache\tmp"
set "TEMP=%TMP%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl-h -options -ze-opt-large-register-file" -O3 -shared -std=c++20 -Wno-ignored-attributes "%~1" -o "%~2"
exit /b %ERRORLEVEL%
