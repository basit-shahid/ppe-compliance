# PPE compliance - one-command setup for Windows 10/11 (PowerShell).
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   powershell -ExecutionPolicy Bypass -File install.ps1 --weights C:\Users\me\Downloads\best.pt
#   powershell -ExecutionPolicy Bypass -File install.ps1 --help
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Test-Python($exe, $prefix) {
    try {
        & $exe @prefix -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

$python = $null
$prefix = @()
foreach ($version in @("-3.12", "-3.11", "-3.10", "-3.13", "-3")) {
    if ((Get-Command py -ErrorAction SilentlyContinue) -and (Test-Python "py" @($version))) {
        $python = "py"; $prefix = @($version); break
    }
}
if (-not $python -and (Get-Command python -ErrorAction SilentlyContinue) -and (Test-Python "python" @())) {
    $python = "python"
}
if (-not $python) {
    Write-Host "ERROR: Python 3.10 or newer was not found." -ForegroundColor Red
    Write-Host "Install it with:  winget install Python.Python.3.12"
    Write-Host "or from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then reopen PowerShell."
    exit 1
}
Write-Host ("Using " + (& $python @prefix --version))

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .venv ..."
    & $python @prefix -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: could not create .venv" -ForegroundColor Red; exit 1 }
}

& ".venv\Scripts\python.exe" "scripts\bootstrap.py" @args
exit $LASTEXITCODE
