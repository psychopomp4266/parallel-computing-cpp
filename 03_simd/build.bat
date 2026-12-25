@echo off
rem Module 3 builds. Every flag is written here so results are reproducible.
rem   /std:c++17       needed for [[maybe_unused]] (MSVC defaults to C++14)
rem   /O2 /arch:AVX2   optimise, allow 256-bit AVX2
rem   /fp:precise      (MSVC default) no reassociation of float math
rem   /fp:fast         compiler may reorder float math (e.g. vectorise sums)
rem   /Qvec-report:2   print, for every loop, vectorised or the reason code
rem                    (codes: learn.microsoft.com "Vectorizer and parallelizer messages")
cd /d %~dp0
if not exist build mkdir build
if not exist ..\results mkdir ..\results
call ..\common\msvc.bat
if errorlevel 1 exit /b 1

cl /nologo /EHsc /W4 /std:c++17 /O2 /arch:AVX2 /fp:precise /Qvec-report:2 /Fobuild\vec_precise.obj /Febuild\vec_cases_precise.exe vec_cases.cpp > build\vec_report_precise.txt
cl /nologo /EHsc /W4 /std:c++17 /O2 /arch:AVX2 /fp:fast    /Qvec-report:2 /Fobuild\vec_fast.obj    /Febuild\vec_cases_fast.exe    vec_cases.cpp > build\vec_report_fast.txt
rem 3.2 reductions: /fp:precise on purpose (naive must stay serial; Kahan must not be simplified away)
cl /nologo /EHsc /W4 /std:c++17 /O2 /arch:AVX2 /fp:precise /openmp /Fobuild\ /Febuild\reductions.exe reductions.cpp
rem 3.3 branches vs masks
cl /nologo /EHsc /W4 /std:c++17 /O2 /arch:AVX2 /fp:precise /FAs /Fabuild\ /Fobuild\ /Febuild\branches.exe branches.cpp
rem 3.4 data layout (vectoriser verdicts saved for the notes)
cl /nologo /EHsc /W4 /std:c++17 /O2 /arch:AVX2 /fp:precise /Qvec-report:2 /Fobuild\ /Febuild\layout.exe layout.cpp > build\layout_vec_report.txt
