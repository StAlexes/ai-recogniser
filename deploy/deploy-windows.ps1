<#
AI Recogniser: headless server setup on Windows (run ON the server machine).

Sets up: an inbound firewall rule for the Tailscale range, a Scheduled Task
that starts the server at logon, then starts it right away and prints the
access URLs including the session token.

Usage (elevated PowerShell, from the app folder):
  powershell -ExecutionPolicy Bypass -File deploy\deploy-windows.ps1
  powershell -ExecutionPolicy Bypass -File deploy\deploy-windows.ps1 -Port 8700

The folder must contain AI Recogniser.exe (dist layout) and serve.cmd;
deploy-windows.ps1 may sit either next to the exe or in deploy\ inside it.
#>
param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"

$exe = Join-Path $PSScriptRoot "AI Recogniser.exe"
if (-not (Test-Path -LiteralPath $exe)) {
    $exe = Join-Path (Split-Path -Parent $PSScriptRoot) "AI Recogniser.exe"
}
if (-not (Test-Path -LiteralPath $exe)) {
    throw "AI Recogniser.exe not found next to this script."
}
$AppDir = Split-Path -Parent $exe
$Serve = Join-Path $AppDir "serve.cmd"
if (-not (Test-Path -LiteralPath $Serve)) {
    throw "serve.cmd not found in $AppDir (copy deploy\serve.cmd next to the exe)."
}

# 1. Firewall: allow the port only from the Tailscale CGNAT range.
$rule = Get-NetFirewallRule -DisplayName "AI Recogniser server" -ErrorAction SilentlyContinue
if ($null -eq $rule) {
    New-NetFirewallRule -DisplayName "AI Recogniser server" `
        -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port `
        -RemoteAddress 100.64.0.0/10 | Out-Null
    Write-Host "Firewall rule added (TCP $Port from 100.64.0.0/10)."
} else {
    Write-Host "Firewall rule already exists."
}

# 2. Scheduled task: start the server at logon (autostart).
$action = New-ScheduledTaskAction -Execute $Serve -Argument "$Port" -WorkingDirectory $AppDir
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
Register-ScheduledTask -TaskName "AI Recogniser server" -Action $action `
    -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "Scheduled task 'AI Recogniser server' registered (start at logon)."

# 3. Start the server now and wait for the session file.
Start-ScheduledTask -TaskName "AI Recogniser server"
Write-Host "Server task started; waiting for the core..."

$dataDir = Join-Path $env:LOCALAPPDATA "AIRecogniser"
if (Test-Path -LiteralPath (Join-Path $AppDir "portable.flag")) {
    $dataDir = Join-Path $AppDir "data"
}
$sessionFile = Join-Path $dataDir "session.json"
$deadline = (Get-Date).AddSeconds(30)
while (-not (Test-Path -LiteralPath $sessionFile) -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
}
if (-not (Test-Path -LiteralPath $sessionFile)) {
    throw "session.json did not appear in $dataDir; check the server console window for errors."
}
$session = Get-Content -LiteralPath $sessionFile -Raw | ConvertFrom-Json
$token = $session.token

Write-Host ""
Write-Host "AI Recogniser server is up (version $($session.version))."
Write-Host "  local:     http://127.0.0.1:$($session.port)/#token=$token"
$tsIp = $null
try { $tsIp = (& tailscale ip -4 2>$null | Select-Object -First 1) } catch {}
if ($tsIp -and $tsIp -match "^100\.") {
    Write-Host "  tailscale: http://${tsIp}:$($session.port)/#token=$token"
} else {
    Write-Host "  (Tailscale not detected - use the machine's LAN address.)"
}
Write-Host ""
Write-Host "The token is stored in $sessionFile and printed by the server console."
