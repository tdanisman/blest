@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %~dp0
cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /EHsc /std:c++17 /DPDX_USE_EXPLICIT_SIMD /I..\third_party\PDX_sigmod_msvc\include pdx_bench.cpp /Fe:pdx_bench.exe
