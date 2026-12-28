# Builds `motions.exe` and `motions-workbench.exe` in release mode and copies them
# into `desktop/binaries/` using Tauri's host-triple sidecar naming convention.

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$HostLine = (rustc -vV | Select-String "^host:").Line
$HostTriple = ($HostLine -split "\s+")[1].Trim()

cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p motions-cli -p motions-workbench

$BinDir = Join-Path $ScriptDir "binaries"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

Copy-Item (Join-Path $RepoRoot "target\release\motions.exe") (Join-Path $BinDir "motions-$HostTriple.exe") -Force
Copy-Item (Join-Path $RepoRoot "target\release\motions-workbench.exe") (Join-Path $BinDir "motions-workbench-$HostTriple.exe") -Force

Write-Host "Prepared sidecars for $HostTriple in $BinDir"
