@echo off
rem AI Recogniser: headless server mode (Windows).
rem Usage: serve.cmd [port]  — listens on all interfaces and prints
rem the URLs (including the Tailscale IP) plus the session token.
rem Run it from the app folder, e.g. "AI Recogniser 0.4.26\serve.cmd".

setlocal
set PORT=%1
if "%PORT%"=="" set PORT=8765

set EXE=%~dp0"AI Recogniser.exe"
if not exist %EXE% (
  echo AI Recogniser.exe not found next to serve.cmd
  exit /b 1
)

rem Firewall: allow the port only from the Tailscale CGNAT range.
netsh advfirewall firewall show rule name="AI Recogniser server" >nul 2>&1
if errorlevel 1 (
  netsh advfirewall firewall add rule name="AI Recogniser server" dir=in action=allow protocol=TCP localport=%PORT% remoteip=100.64.0.0/10 >nul 2>&1
)

%EXE% --server --host 0.0.0.0 --port %PORT%
