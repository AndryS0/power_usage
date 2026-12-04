@echo off
rem Builds gpu_power_cost.exe with nvcc from the CUDA Toolkit and the MSVC host compiler.
rem Extra arguments are passed to nvcc, e.g. "build.bat -Xcompiler /W4".
setlocal

if not defined CUDA_PATH (
    echo error: CUDA_PATH is not set, install the CUDA Toolkit first.
    exit /b 1
)

where cl.exe >nul 2>nul
if errorlevel 1 (
    call :setup_msvc
    if errorlevel 1 exit /b 1
)

rem /NOIMPLIB /NOEXP: the static CUDA runtime exports NvOptimusEnablementCuda from the exe,
rem which would otherwise leave a .lib and .exp next to it.
"%CUDA_PATH%\bin\nvcc.exe" -O2 -std=c++17 -o "%~dp0gpu_power_cost.exe" "%~dp0gpu_power_cost.cu" -lnvml ^
    -Xlinker /NOIMPLIB -Xlinker /NOEXP %*
exit /b %errorlevel%

:setup_msvc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo error: Visual Studio not found, install it with the "Desktop development with C++" workload.
    exit /b 1
)
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo error: no Visual Studio installation with the MSVC x64 toolset found.
    exit /b 1
)
rem vcvars64.bat itself runs vswhere.exe from PATH.
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
exit /b 0
