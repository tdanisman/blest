@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %~dp0
cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /EHsc /std:c++17 ptrie.cpp /Fe:ptrie.exe
