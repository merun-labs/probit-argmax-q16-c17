@echo off
setlocal
cl /nologo /O2 /std:c17 /W4 /WX /c probit_q16_tu.c /Foprobit_q16_tu.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /std:c17 /W4 /WX /fp:precise /c probit_bench.c /Foprobit_bench.obj
if errorlevel 1 exit /b 1
link /nologo /out:probit_bench.exe probit_q16_tu.obj probit_bench.obj
if errorlevel 1 exit /b 1
echo Build OK: probit_bench.exe
probit_bench.exe
