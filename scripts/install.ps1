# Installs the self-contained `motions.exe` CLI (and any runtime DLLs) into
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

function Install-FileSafe {
  param(
    [string]$Src,
    [string]$Dst
  )
  try {
    Copy-Item $Src $Dst -Force -ErrorAction Stop
  } catch {
    $Old = "$Dst.old"
    if (Test-Path $Old) {
      Remove-Item $Old -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $Dst) {
      Move-Item $Dst $Old -Force -ErrorAction Stop
    }
    Copy-Item $Src $Dst -Force -ErrorAction Stop
  }
}

function Resolve-MotionsDataDir {
  $Preferred = Join-Path $env:APPDATA "org.motions.lab"
  if (Test-Path (Join-Path $Preferred "project_index.json")) {
    return $Preferred
  }
  foreach ($LegacyName in @("org.motions.workbench", "motions")) {
    $Legacy = Join-Path $env:APPDATA $LegacyName
    if (Test-Path (Join-Path $Legacy "project_index.json")) {
      return $Legacy
    }
  }
  return $Preferred
}

$InstallDir = Join-Path $env:LOCALAPPDATA "motions\bin"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

if ($FromSource) {
  $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
  $RepoRoot = Split-Path -Parent $ScriptDir
  cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p motions-cli
  Install-FileSafe -Src (Join-Path $RepoRoot "target\release\motions.exe") -Dst (Join-Path $InstallDir "motions.exe")
  Get-ChildItem -Path (Join-Path $RepoRoot "target\release") -Filter "*.dll" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 0 } | ForEach-Object {
    Install-FileSafe -Src $_.FullName -Dst (Join-Path $InstallDir $_.Name)
  }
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
  $ExtractDir = Join-Path $TempDir "extract"
  New-Item -ItemType Directory -Force -Path $TempDir, $ExtractDir | Out-Null
  try {
    $ZipPath = Join-Path $TempDir $Archive
    Write-Host "Downloading $Url..."
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $ExtractDir)
    $MotionsExe = Join-Path $ExtractDir "motions.exe"
    if (-not (Test-Path $MotionsExe)) {
      throw "Release archive did not contain motions.exe."
    }
    Install-FileSafe -Src $MotionsExe -Dst (Join-Path $InstallDir "motions.exe")
    Get-ChildItem -Path $ExtractDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 0 } | ForEach-Object {
      Install-FileSafe -Src $_.FullName -Dst (Join-Path $InstallDir $_.Name)
    }
    $WorkbenchExe = Join-Path $ExtractDir "motions-workbench.exe"
    if (Test-Path $WorkbenchExe) {
      Install-FileSafe -Src $WorkbenchExe -Dst (Join-Path $InstallDir "motions-workbench.exe")
    }
    # Install bundled ffmpeg/ffprobe into shared user data bin/ so they never shadow system PATH.
    $DataDir = Resolve-MotionsDataDir
    $DataBinDir = Join-Path $DataDir "bin"
    foreach ($Tool in @("ffmpeg.exe", "ffprobe.exe")) {
      $ToolSrc = Join-Path $ExtractDir $Tool
      if (Test-Path $ToolSrc) {
        New-Item -ItemType Directory -Force -Path $DataBinDir | Out-Null
        Install-FileSafe -Src $ToolSrc -Dst (Join-Path $DataBinDir $Tool)
      }
    }
  } finally {
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}

& (Join-Path $InstallDir "motions.exe") path install --force
Write-Host ""
Write-Host "Installed self-contained motions CLI (motions-lab). Next steps:"
Write-Host "  motions ui            # Start/reuse local engine & open motions-lab"
Write-Host "  motions server status # Check shared local engine status"
Write-Host "  motions mcp install   # Connect detected AI agents (MCP)"
Write-Host "  motions status        # Check pipeline status from the terminal"
