@echo off
rem Module 1 builds. Every flag is written here so results are reproducible.
rem   /O2          optimise for speed (enables auto-vectorisation)
rem   /Od          no optimisation (only for the DCE comparison)
rem   /arch:AVX2   allow 256-bit AVX2 instructions (needed for the intrinsics)
rem   /EHsc        standard C++ exception handling
rem   /W4          more warnings
rem   /openmp      OpenMP 2.0 (used by peak_flops for the thread sweep)
rem   /FAs         also write an assembly listing (build\*.asm) to inspect
cd /d %~dp0
if not exist build mkdir build
if not exist ..\results mkdir ..\results

rem Load the MSVC environment ONCE. Calling VsDevCmd per compile keeps
rem appending to PATH until cmd fails with "The input line is too long".
call ..\common\msvc.bat
if errorlevel 1 exit /b 1

cl /nologo /EHsc /W4 /O2 /arch:AVX2 /Fobuild\ /Febuild\axpy_size_sweep.exe axpy_size_sweep.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /openmp /FAs /Fabuild\ /Fobuild\ /Febuild\peak_flops.exe peak_flops.cpp
cl /nologo /EHsc /W4 /O2 /arch:AVX2 /Fobuild\ /Febuild\dce_demo.exe dce_demo.cpp
cl /nologo /EHsc /W4 /Od /Fobuild\dce_demo_Od.obj /Febuild\dce_demo_Od.exe dce_demo.cpp
