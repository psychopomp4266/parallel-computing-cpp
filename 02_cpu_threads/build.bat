@echo off
rem Module 2 builds. Every flag is written here so results are reproducible.
rem   /O2 /arch:AVX2   optimise, allow AVX2 (intrinsics used in the kernels)
rem   /openmp          OpenMP 2.0 (MSVC). /openmp:llvm would give 3.x features;
rem                    2.0 is enough for parallel/for/reduction/critical/atomic.
rem   /W4 /EHsc        warnings, standard exceptions
cd /d %~dp0
if not exist build mkdir build
if not exist ..\results mkdir ..\results
call ..\common\msvc.bat
if errorlevel 1 exit /b 1

cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\bandwidth_threads.exe bandwidth_threads.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\scaling.exe scaling.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\diag_small_regions.exe diag_small_regions.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\races.exe races.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\false_sharing.exe false_sharing.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /Fobuild\ /Febuild\scheduling.exe scheduling.cpp
