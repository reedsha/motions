#!/usr/bin/env bash
set -euo pipefail

# Builds the `motions-workbench` server binary (UI + HTTP MCP) in release mode
# and copies it into `desktop/binaries/` using Tauri's host-triple sidecar naming convention.
# Pass `--universal` on macOS to build both Apple Silicon and Intel slices and
# stitch them into a universal fat binary with `lipo`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UNIVERSAL=0

if [[ "${1:-}" == "--universal" ]]; then
  UNIVERSAL=1
fi

mkdir -p "$SCRIPT_DIR/binaries"

if [[ "$UNIVERSAL" -eq 1 ]]; then
  for TARGET in aarch64-apple-darwin x86_64-apple-darwin; do
    cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release --target "$TARGET" -p motions-workbench
    cp "$REPO_ROOT/target/${TARGET}/release/motions-workbench" "$SCRIPT_DIR/binaries/motions-workbench-${TARGET}"
  done

  lipo -create \
    "$SCRIPT_DIR/binaries/motions-workbench-aarch64-apple-darwin" \
    "$SCRIPT_DIR/binaries/motions-workbench-x86_64-apple-darwin" \
    -output "$SCRIPT_DIR/binaries/motions-workbench-universal-apple-darwin"

  chmod +x "$SCRIPT_DIR/binaries/motions-workbench-universal-apple-darwin"

  lipo -info "$SCRIPT_DIR/binaries/motions-workbench-universal-apple-darwin"
  echo "Prepared universal macOS sidecar in $SCRIPT_DIR/binaries/"
  exit 0
fi

HOST_TRIPLE="$(rustc -vV | awk '/^host:/ { print $2 }')"
EXT=""
if [[ "$HOST_TRIPLE" == *windows* ]]; then
  EXT=".exe"
fi

cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p motions-workbench

cp "$REPO_ROOT/target/release/motions-workbench${EXT}" "$SCRIPT_DIR/binaries/motions-workbench-${HOST_TRIPLE}${EXT}"

echo "Prepared sidecar for ${HOST_TRIPLE} in $SCRIPT_DIR/binaries/"
