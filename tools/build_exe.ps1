# Builds the native Windows app: UI bundle + PyInstaller one-folder exe.
# Usage:
#   build.cmd
#   build.cmd -SkipUi
#   powershell -ExecutionPolicy Bypass -File tools\build_exe.ps1
#   powershell -ExecutionPolicy Bypass -File tools\build_exe.ps1 -SkipUi
param(
    [switch]$SkipUi
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Spec = Join-Path $Root "packaging\airec.spec"
$Ui = Join-Path $Root "ui"

if (-not (Test-Path $Python)) {
    throw "Python venv not found: $Python. Create it and install '.[dev,shell,asr,build]'."
}
if (-not (Test-Path $Spec)) {
    throw "PyInstaller spec not found: $Spec"
}

# --- Read version from app/airec/version.py ---
$VersionPy = Join-Path $Root "app\airec\version.py"
$Version = "0.1.0.dev0"
if (Test-Path $VersionPy) {
    $VersionContent = Get-Content $VersionPy -Raw
    $VersionMatch = [regex]::Match(
        $VersionContent,
        '(?m)^__version__\s*=\s*["'']([^"'']+)["'']'
    )
    if ($VersionMatch.Success) {
        $Version = $VersionMatch.Groups[1].Value
    }
}

# --- Build versioned dist folder name (e.g. dist/AI Recogniser 0.2.0/) ---
$VersionedDistName = "AI Recogniser $Version"
$VersionedDist = "$Root\dist\$VersionedDistName"
$Exe = "$VersionedDist\AI Recogniser.exe"

if (-not $SkipUi) {
    Push-Location $Ui
    try {
        if (-not (Test-Path (Join-Path $Ui "node_modules"))) {
            npm.cmd ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
        }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "UI build failed" }
    }
    finally {
        Pop-Location
    }
}

if (-not (Test-Path (Join-Path $Ui "dist\index.html"))) {
    throw "UI build is missing: ui\dist\index.html. Run without -SkipUi first."
}

# The previous build may still be running from dist and hold
# _internal\...\ClrLoader.dll, which makes PyInstaller fail with PermissionError.
$Running = Get-Process -Name "AI Recogniser" -ErrorAction SilentlyContinue
if ($Running) {
    $Pids = ($Running | Select-Object -ExpandProperty Id) -join ", "
    throw "Close AI Recogniser before building (running PIDs: $Pids)."
}

$BuildDir = Join-Path $Root "build"
$BuildLog = Join-Path $BuildDir "pyinstaller.log"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Use a temp dist path without spaces to avoid PyInstaller path issues,
# then move to the versioned folder.
$TempDist = Join-Path $BuildDir "temp-dist"
if (Test-Path $TempDist) { Remove-Item -Recurse -Force $TempDist }
New-Item -ItemType Directory -Force -Path $TempDist | Out-Null

# PyInstaller writes progress and harmless warnings to stderr. Windows
# PowerShell 5.1 turns native stderr into a NativeCommandError when
# $ErrorActionPreference is Stop, so temporarily switch to Continue, capture
# everything in a log and then check the real exit code.
$PreviousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --distpath $TempDist `
    --workpath (Join-Path $BuildDir "pyinstaller") `
    $Spec 2>&1 | Out-File -FilePath $BuildLog -Encoding utf8
$BuildCode = $LASTEXITCODE
$ErrorActionPreference = $PreviousErrorActionPreference
Get-Content $BuildLog -Tail 80 | Write-Host
if ($BuildCode -ne 0) {
    Write-Host "Full build log: $BuildLog"
    throw "PyInstaller failed with exit code $BuildCode"
}

# Move built folder to versioned location
if (Test-Path $VersionedDist) { Remove-Item -Recurse -Force $VersionedDist }
New-Item -ItemType Directory -Force -Path (Split-Path $VersionedDist) | Out-Null
Move-Item -Path (Join-Path $TempDist "AI Recogniser") -Destination $VersionedDist

if (-not (Test-Path $Exe)) {
    throw "Build finished but exe is missing: $Exe"
}

# --- Ship the changelog with the build ------------------------------------- #
# История версий едет вместе с программой: пользователь видит, что изменилось,
# без доступа к репозиторию.
$Changelog = Join-Path $Root "CHANGELOG.md"
if (Test-Path $Changelog) {
    Copy-Item -Path $Changelog -Destination (Join-Path $VersionedDist "CHANGELOG.md") -Force
} else {
    Write-Host "CHANGELOG.md not found - skipped."
}

# --- Bundle the cached FFmpeg build into dist\bin -------------------------- #
# FFmpeg is not part of the PyInstaller bundle: the app downloads the LGPL
# build (BtbN, checksum-verified) on first non-WAV file.  Each released build
# ships it in bin\ so the exe works offline right away.  RELEASE RULE: before
# building a new version, refresh the FFmpeg cache (BtbN rolling "latest") so
# the shipped build does not go stale — see docs/BUILD.md.
# Select-Object keeps the result scalar-safe: a bare Where-Object unrolls a
# one-element array into a plain string, and indexing [0] would then return
# the first *character* of the path instead of the path itself.
$FfmpegSource = @(
    (Join-Path $env:LOCALAPPDATA "AIRecogniser\runtime\ffmpeg"),
    (Join-Path $Root "data\runtime\ffmpeg")
) | Where-Object { Test-Path (Join-Path $_ "ffmpeg.exe") } | Select-Object -First 1
if ($FfmpegSource) {
    $BinDir = Join-Path $VersionedDist "bin"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    Copy-Item -Path (Join-Path $FfmpegSource "*.exe") -Destination $BinDir -Force
    Copy-Item -Path (Join-Path $FfmpegSource "*.dll") -Destination $BinDir -Force
    Write-Host "FFmpeg bundled from: $FfmpegSource"
} else {
    Write-Host "FFmpeg cache not found - the build will download it on first non-WAV file."
}

$SizeMb = [math]::Round((Get-Item $Exe).Length / 1MB, 1)
Write-Host ""
Write-Host "Built: $Exe"
Write-Host "Exe size: $SizeMb MB (plus the _internal folder)"
Write-Host "Run it directly; no Python installation is required on the target PC."

# Generate version.json alongside the exe for build traceability.
$VersionJson = Join-Path $VersionedDist "version.json"
$GitHash = ""
$GitStatus = "unknown"
try {
    $GitHash = (git -C $Root rev-parse --short HEAD 2>$null).Trim()
    $Status = (git -C $Root status --porcelain 2>$null)
    if ($Status) {
        $GitStatus = "dirty"
    } else {
        $GitStatus = "clean"
    }
} catch {
    # Git may not be available in all environments.
}
$VersionData = @{
    version = $Version
    built_at = (Get-Date -Format "yyyy-MM-ddTHH:mm:sszzz")
    git_commit = $GitHash
    git_status = $GitStatus
    exe_name = "AI Recogniser.exe"
    exe_size_mb = $SizeMb
    dist_folder = $VersionedDistName
} | ConvertTo-Json -Depth 3
$VersionData | Out-File -Encoding utf8 -FilePath $VersionJson
Write-Host ""
Write-Host "Build manifest: $VersionJson"
