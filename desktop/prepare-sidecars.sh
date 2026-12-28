#!/usr/bin/env bash
set -euo pipefail

# Builds `motions` and `motions-workbench` in release mode and copies them into
# `desktop/binaries/` using Tauri's host-triple sidecar naming convention.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST_TRIPLE="$(rustc -vV | awk '/^host:/ { print $2 }')"
EXT=""
if [[ "$HOST_TRIPLE" == *windows* ]]; then
  EXT=".exe"
fi

cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p motions-cli -p motions-workbench

mkdir -p "$SCRIPT_DIR/binaries"
cp "$REPO_ROOT/target/release/motions${EXT}" "$SCRIPT_DIR/binaries/motions-${HOST_TRIPLE}${EXT}"
cp "$REPO_ROOT/target/release/motions-workbench${EXT}" "$SCRIPT_DIR/binaries/motions-workbench-${HOST_TRIPLE}${EXT}"

echo "Prepared sidecars for ${HOST_TRIPLE} in $SCRIPT_DIR/binaries/"
