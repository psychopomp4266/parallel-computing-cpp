@echo off
rem ------------------------------------------------------------------
rem msvc.bat  <command...>
rem
rem Loads the Visual Studio x64 developer environment (the same thing
rem the "MSVC x64" VS Code terminal does, see Chat 1 section 20) and
rem then runs the given command inside it. Lets scripts and plain
rem shells call cl / nvcc without a special terminal.
rem
rem Example:  common\msvc.bat cl /O2 /EHsc axpy.cpp
rem ------------------------------------------------------------------
call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo
if errorlevel 1 exit /b 1
%*
