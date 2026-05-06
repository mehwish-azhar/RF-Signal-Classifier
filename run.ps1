$python = 'C:\Users\M. SHABAAZ\.conda\envs\gnuradio\python.exe'
$script = 'C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\test_imports.py'
$stdout = 'C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\stdout.txt'
$stderr = 'C:\Users\M. SHABAAZ\Desktop\RF_Signal_Classifier\stderr.txt'

$p = Start-Process -FilePath $python -ArgumentList "`"$script`"" -Wait -NoNewWindow -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr

Write-Host "Exit code: $($p.ExitCode)"
if (Test-Path $stdout) { Write-Host "--- OUTPUT ---"; Get-Content $stdout }
if (Test-Path $stderr) { Write-Host "--- ERRORS ---"; Get-Content $stderr }
