# Start the PPE compliance web app on Windows.
#   .\run-app.ps1          # this computer only: http://127.0.0.1:8501
#   .\run-app.ps1 --lan    # also reachable by phones/tablets on the same Wi-Fi
#   $env:PPE_PORT=8502; .\run-app.ps1   # use another port if 8501 is busy
Set-Location -Path $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Not installed yet. Run: powershell -ExecutionPolicy Bypass -File install.ps1"; exit 1
}
$address = "127.0.0.1"
$port = if ($env:PPE_PORT) { $env:PPE_PORT } else { "8501" }
$rest = @($args)
if ($rest.Count -gt 0 -and $rest[0] -eq "--lan") {
    $address = "0.0.0.0"
    $rest = @($rest | Select-Object -Skip 1)
    $ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
           Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
           Select-Object -First 1).IPAddress
    Write-Host "Phones/tablets on the same Wi-Fi can open: http://${ip}:${port}"
    Write-Host "(Allow Python through Windows Firewall on Private networks if asked.)"
}
& ".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py `
    --server.address $address --server.port $port --browser.gatherUsageStats false @rest
