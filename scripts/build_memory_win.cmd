@echo off
setlocal
if "%~1"=="" exit /b 2
set "DST=%~f1"
if not defined KREA2_SYCL_DIR set "KREA2_SYCL_DIR=%~dp0..\..\krea2-intel-xpu\sycl"
if not exist "%KREA2_SYCL_DIR%\w8a8_convrot_xpu.cpp" (
  echo Set KREA2_SYCL_DIR to the v7 sycl directory.
  exit /b 2
)
set "TMP=D:\krea2-xpu-cache\tmp"
set "TEMP=%TMP%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 exit /b 1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1
if errorlevel 1 exit /b 1
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl-h" -O3 -shared -std=c++20 -Wno-ignored-attributes -I"%KREA2_SYCL_DIR%" "%~dp0..\xe3_memory.cpp" -o "%DST%"
exit /b %ERRORLEVEL%
