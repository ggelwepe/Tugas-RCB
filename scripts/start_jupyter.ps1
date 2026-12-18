# Jalankan JupyterLab untuk environment conda `rcb_tugas1` di latar belakang.
#   PowerShell -NoProfile -ExecutionPolicy Bypass -File scripts\start_jupyter.ps1
# Hentikan dengan: jupyter server stop --port 8899  (atau tutup process python terkait)

$envs   = "$env:USERPROFILE\miniconda3\envs\rcb_tugas1"
$python = Join-Path $envs "python.exe"
$root   = Split-Path -Parent $PSScriptRoot   # folder proyek (parent dari scripts\)

if (-not (Test-Path $python)) { Write-Error "python tidak ditemukan: $python"; exit 1 }

Start-Process -FilePath $python `
    -ArgumentList '-m','jupyter','lab','--no-browser','--ServerApp.port=8899',
                  '--ServerApp.token=','--ServerApp.password=' `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root ".jupyter.log") `
    -RedirectStandardError  (Join-Path $root ".jupyter.err.log")

Write-Host "JupyterLab dimulai pada http://localhost:8899/lab  (dir: $root)"
