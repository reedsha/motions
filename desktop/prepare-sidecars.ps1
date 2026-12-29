# Builds the `motions-workbench.exe` server binary (UI + HTTP MCP) in release mode
# and copies it into `desktop/binaries/` using Tauri's host-triple sidecar naming convention.

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$HostLine = (rustc -vV | Select-String "^host:").Line
$HostTriple = ($HostLine -split "\s+")[1].Trim()

cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p motions-workbench

$BinDir = Join-Path $ScriptDir "binaries"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

Copy-Item (Join-Path $RepoRoot "target\release\motions-workbench.exe") (Join-Path $BinDir "motions-workbench-$HostTriple.exe") -Force

function Resolve-RealMediaTool {
  param(
    [string]$ToolName,
    [string]$EnvVar
  )
  $Explicit = [Environment]::GetEnvironmentVariable($EnvVar)
  if (-not [string]::IsNullOrWhiteSpace($Explicit) -and (Test-Path $Explicit)) {
    return (Resolve-Path $Explicit).Path
  }
  $Cmd = Get-Command $ToolName -ErrorAction SilentlyContinue
  if ($Cmd -and (Test-Path $Cmd.Source)) {
    $Item = Get-Item $Cmd.Source
    if ($Item.Length -ge 5MB) {
      return $Item.FullName
    }
  }
  # Chocolatey puts small (~20 KB) shims on PATH; locate the real static binary under lib/.
  $ChocoRoot = Join-Path $env:ProgramData "chocolatey\lib"
  if (Test-Path $ChocoRoot) {
    $Found = Get-ChildItem -Path $ChocoRoot -Filter "$ToolName.exe" -Recurse -File -ErrorAction SilentlyContinue |
      Where-Object { $_.Length -ge 5MB } |
      Sort-Object Length -Descending |
      Select-Object -First 1
    if ($Found) {
      return $Found.FullName
    }
  }
  throw "Could not locate real static $ToolName.exe (>= 5 MB) to bundle (set $EnvVar)."
}

foreach ($Pair in @(@("ffmpeg", "MOTIONS_BUNDLE_FFMPEG"), @("ffprobe", "MOTIONS_BUNDLE_FFPROBE"))) {
  $Tool = $Pair[0]
  $EnvName = $Pair[1]
  $Src = Resolve-RealMediaTool -ToolName $Tool -EnvVar $EnvName
  $Dst = Join-Path $BinDir "$Tool-$HostTriple.exe"
  Copy-Item $Src $Dst -Force
  $Bytes = (Get-Item $Dst).Length
  Write-Host "Bundled $Tool sidecar ($Bytes bytes): $Src -> $Dst"
}

$ReleaseDlls = Get-ChildItem -Path (Join-Path $RepoRoot "target\release") -Filter "*.dll" -File -ErrorAction SilentlyContinue
if ($ReleaseDlls) {
  Write-Host "Detected DLLs in target\release:"
  $ReleaseDlls | ForEach-Object { Write-Host "  - $($_.Name) ($($_.Length) bytes)" }
} else {
  Write-Host "No DLLs detected in target\release (static linking)."
}

Write-Host "Prepared sidecar for $HostTriple in $BinDir"
