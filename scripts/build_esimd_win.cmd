@echo off
REM Build template for Intel Xe3 (ptl-h) ESIMD standalone microbenchmarks / extensions.
REM Keeps all compiler temp files strictly on D:\krea2-xpu-cache\tmp.

setlocal
set "TMP=D:\krea2-xpu-cache\tmp"
set "TEMP=D:\krea2-xpu-cache\tmp"
if not exist "%TMP%" mkdir "%TMP%" >nul 2>&1

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1

if "%~1"=="" (
    echo Usage: scripts\build_esimd_win.cmd ^<source.cpp^> [out.exe]
    exit /b 1
)
set "SRC=%~1"
set "OUT=%~2"
if "%OUT%"=="" set "OUT=D:\krea2-xpu-cache\bench\%~n1.exe"

icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl-h -options -ze-opt-large-register-file" -O3 -std=c++20 -Wno-ignored-attributes "%SRC%" -o "%OUT%"
if errorlevel 1 exit /b %ERRORLEVEL%
echo [esimd] Built: %OUT%
