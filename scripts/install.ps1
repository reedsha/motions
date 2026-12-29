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

$InstallDir = Join-Path $env:LOCALAPPDATA "motions\bin"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

if ($FromSource) {
  $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
  $RepoRoot = Split-Path -Parent $ScriptDir
  cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p motions-cli
  Copy-Item (Join-Path $RepoRoot "target\release\motions.exe") (Join-Path $InstallDir "motions.exe") -Force
  Get-ChildItem -Path (Join-Path $RepoRoot "target\release") -Filter "*.dll" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 0 } | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $InstallDir $_.Name) -Force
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
    Get-ChildItem -Path $TempDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 0 } | ForEach-Object {
      Copy-Item $_.FullName (Join-Path $InstallDir $_.Name) -Force
    }
    $WorkbenchExe = Join-Path $TempDir "motions-workbench.exe"
    if (Test-Path $WorkbenchExe) {
      Copy-Item $WorkbenchExe (Join-Path $InstallDir "motions-workbench.exe") -Force
    }
    # Install bundled ffmpeg/ffprobe into shared user data bin/ so they never shadow system PATH.
    $DataBinDir = Join-Path $env:APPDATA "org.motions.lab\bin"
    foreach ($Tool in @("ffmpeg.exe", "ffprobe.exe")) {
      $ToolSrc = Join-Path $TempDir $Tool
      if (Test-Path $ToolSrc) {
        New-Item -ItemType Directory -Force -Path $DataBinDir | Out-Null
        Copy-Item $ToolSrc (Join-Path $DataBinDir $Tool) -Force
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
