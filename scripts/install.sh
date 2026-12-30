#!/usr/bin/env bash
set -euo pipefail

# Installs the self-contained `motions` CLI into ~/.local/bin
# and registers ~/.local/bin on PATH automatically.
#
# Usage:
#   bash scripts/install.sh --from-source
#   MOTIONS_REPO=owner/repo bash scripts/install.sh [--version v0.1.0]

INSTALL_DIR="${HOME}/.local/bin"
FROM_SOURCE=0
VERSION=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-source)
      FROM_SOURCE=1
      shift
      ;;
    --version)
      VERSION="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: install.sh [--from-source] [--version vX.Y.Z]"
      echo "Env:   MOTIONS_REPO=owner/repo (required when downloading from GitHub Releases)"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

install_atomic() {
  local src="$1"
  local dst="$2"
  local tmp="${dst}.tmp.$$"
  cp "$src" "$tmp"
  chmod +x "$tmp"
  mv -f "$tmp" "$dst"
}

resolve_data_dir() {
  local root="$1"
  local preferred="${root}/org.motions.lab"
  if [[ -f "${preferred}/project_index.json" ]]; then
    echo "$preferred"
    return
  fi
  local legacy
  for legacy in org.motions.workbench motions; do
    if [[ -f "${root}/${legacy}/project_index.json" ]]; then
      echo "${root}/${legacy}"
      return
    fi
  done
  echo "$preferred"
}

mkdir -p "$INSTALL_DIR"

if [[ "$FROM_SOURCE" -eq 1 ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p motions-cli
  install_atomic "$REPO_ROOT/target/release/motions" "$INSTALL_DIR/motions"
else
  REPO="${MOTIONS_REPO:-}"
  if [[ -z "$REPO" ]] && command -v git >/dev/null 2>&1; then
    ORIGIN_URL="$(git config --get remote.origin.url 2>/dev/null || true)"
    if [[ "$ORIGIN_URL" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
      REPO="${BASH_REMATCH[1]}"
    fi
  fi
  if [[ -z "$REPO" ]]; then
    REPO="reedsha/motions"
  fi

  OS="$(uname -s)"
  ARCH="$(uname -m)"
  case "$OS" in
    Linux)
      PLATFORM="linux-${ARCH}"
      ;;
    Darwin)
      if [[ "$ARCH" == "arm64" ]]; then
        PLATFORM="macos-arm64"
      else
        echo "Prebuilt macOS archives currently support Apple Silicon (arm64) only (detected: $ARCH)." >&2
        exit 1
      fi
      ;;
    *)
      echo "Unsupported OS: $OS" >&2
      exit 1
      ;;
  esac

  ARCHIVE="motions-cli-${PLATFORM}.tar.gz"
  if [[ -n "$VERSION" ]]; then
    URL="https://github.com/${REPO}/releases/download/${VERSION}/${ARCHIVE}"
  else
    URL="https://github.com/${REPO}/releases/latest/download/${ARCHIVE}"
  fi

  TMPDIR_INSTALL="$(mktemp -d)"
  trap 'rm -rf "$TMPDIR_INSTALL"' EXIT

  echo "Downloading ${URL}..."
  if ! curl -fsSL "$URL" -o "${TMPDIR_INSTALL}/${ARCHIVE}"; then
    echo "Could not download ${URL}. Verify a release has been published or use --from-source." >&2
    exit 1
  fi

  tar -xzf "${TMPDIR_INSTALL}/${ARCHIVE}" -C "$TMPDIR_INSTALL"
  if [[ ! -f "${TMPDIR_INSTALL}/motions" ]]; then
    echo "Release archive did not contain a 'motions' binary." >&2
    exit 1
  fi
  install_atomic "${TMPDIR_INSTALL}/motions" "$INSTALL_DIR/motions"
  if [[ -f "${TMPDIR_INSTALL}/motions-workbench" ]]; then
    install_atomic "${TMPDIR_INSTALL}/motions-workbench" "$INSTALL_DIR/motions-workbench"
  fi
  # Install bundled ffmpeg/ffprobe into shared user data bin/ so they never shadow system PATH.
  if [[ "$OS" == "Darwin" ]]; then
    DATA_ROOT="${HOME}/Library/Application Support"
  else
    DATA_ROOT="${XDG_DATA_HOME:-${HOME}/.local/share}"
  fi
  DATA_BIN_DIR="$(resolve_data_dir "$DATA_ROOT")/bin"
  for TOOL in ffmpeg ffprobe; do
    if [[ -f "${TMPDIR_INSTALL}/${TOOL}" ]]; then
      mkdir -p "$DATA_BIN_DIR"
      install_atomic "${TMPDIR_INSTALL}/${TOOL}" "${DATA_BIN_DIR}/${TOOL}"
    fi
  done
fi

"$INSTALL_DIR/motions" path install --force
echo ""
echo "Installed self-contained motions CLI (motions-lab). Next steps:"
echo "  motions ui           # Start/reuse local engine & open motions-lab"
echo "  motions server status # Check shared local engine status"
echo "  motions mcp install  # Connect detected AI agents (MCP)"
echo "  motions status       # Check pipeline status from the terminal"
