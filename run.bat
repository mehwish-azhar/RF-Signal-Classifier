@echo off
set PYTHON=C:\Users\M. SHABAAZ\.conda\envs\gnuradio\python.exe
set PATH=C:\Users\M. SHABAAZ\.conda\envs\gnuradio;C:\Users\M. SHABAAZ\.conda\envs\gnuradio\Library\bin;C:\Users\M. SHABAAZ\.conda\envs\gnuradio\Scripts;%PATH%

"%PYTHON%" "C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\test_imports.py" > "C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\stdout.txt" 2>&1
echo exit code: %ERRORLEVEL% >> "C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\stdout.txt"
