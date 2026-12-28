# Installs `motions.exe` (and `motions-workbench.exe` when present) into
# %LOCALAPPDATA%\motions\bin and adds it to the User PATH automatically.
#
# Usage:
#   ./scripts/install.ps1 -FromSource
#   $env:MOTIONS_REPO = "owner/repo"; ./scripts/install.ps1 [-Version v0.1.0]

param(
  [switch]$FromSource,
  [string]$Version = ""
)

$ErrorActionPreference = "Stop"

$InstallDir = Join-Path $env:LOCALAPPDATA "motions\bin"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

if ($FromSource) {
  $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
  $RepoRoot = Split-Path -Parent $ScriptDir
  cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p motions-cli -p motions-workbench
  Copy-Item (Join-Path $RepoRoot "target\release\motions.exe") (Join-Path $InstallDir "motions.exe") -Force
  Copy-Item (Join-Path $RepoRoot "target\release\motions-workbench.exe") (Join-Path $InstallDir "motions-workbench.exe") -Force
} else {
  $Repo = $env:MOTIONS_REPO
  if ([string]::IsNullOrWhiteSpace($Repo) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $OriginUrl = (git config --get remote.origin.url 2>$null)
    if ($OriginUrl -match 'github\.com[:/]([^/]+/[^/.]+?)(\.git)?$') {
      $Repo = $Matches[1]
    }
  }
  if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = "reedsha/motions"
  }

  $Archive = "motions-cli-windows-x86_64.zip"
  if ([string]::IsNullOrWhiteSpace($Version)) {
    $Url = "https://github.com/$Repo/releases/latest/download/$Archive"
  } else {
    $Url = "https://github.com/$Repo/releases/download/$Version/$Archive"
  }

  $TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("motions-install-" + [System.Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
  try {
    $ZipPath = Join-Path $TempDir $Archive
    Write-Host "Downloading $Url..."
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TempDir -Force
    $MotionsExe = Join-Path $TempDir "motions.exe"
    if (-not (Test-Path $MotionsExe)) {
      throw "Release archive did not contain motions.exe."
    }
    Copy-Item $MotionsExe (Join-Path $InstallDir "motions.exe") -Force
    $WorkbenchExe = Join-Path $TempDir "motions-workbench.exe"
    if (Test-Path $WorkbenchExe) {
      Copy-Item $WorkbenchExe (Join-Path $InstallDir "motions-workbench.exe") -Force
    }
  } finally {
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}

& (Join-Path $InstallDir "motions.exe") path install --force
