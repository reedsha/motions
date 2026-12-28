<p align="center">
  <img src="ui/assets/logo.png" alt="motions logo" width="96" />
</p>

<h1 align="center">motions</h1>

<p align="center">
  Local, on-device movement evaluation for physiotherapy and Pilates exercises &mdash; video never leaves the device.
</p>

<p align="center">
  <em><code>motions</code> is a working project name.</em>
</p>

---

## Overview

`motions` watches a person perform physiotherapy or Pilates exercises on camera and evaluates their movement locally: which exercise, current phase, rep count, form quality score, and which body part is off.

All software components (Phases 0&ndash;7) are built and ready for real video datasets and Apache-2.0 ONNX pose weights.

### Core Design Principles

- **100% local and private:** Video decoding, pose detection, judging, and the browser UI run locally on your machine with zero cloud uploads and zero external CDNs. Includes an optional Tauri v2 desktop launcher.
- **Rust-first, Python-minimal:** Rust owns frame decoding (`ffmpeg`), ONNX Runtime inference, the shared body-dot bridge math, rep detection, and the local workbench server. Python lives strictly inside `training/` for offline PyTorch training and ONNX export, calling the exact same compiled Rust math via PyO3 (`motions-py`).
- **Deterministic `"not sure"` safety checks:** Before any score or rep count is emitted, plain code checks suppress output when too many dots are low-confidence, limbs are clipped by the frame edge, the person is too small, the camera is tilted, or there is insufficient history.
- **Strict person-level splits:** People in the test set can never appear in the training set. This is enforced in code so models cannot cheat by memorizing a person's body shape.
- **AI-agent-ready:** Drive the entire training and labeling pipeline via the `motions` CLI or the 51-tool MCP server (stdio `motions mcp` or Streamable HTTP `http://127.0.0.1:8765/mcp`), with 3 guided prompts and one-click registration across 8 AI apps.

## Architecture

```mermaid
flowchart LR
    V["Video / Webcam<br/>(stays local)"] --> INF["motions-inference (Rust)<br/>Person Detector + Pose ONNX<br/>+ ffmpeg frame reader"]
    INF --> DT["Dot Table<br/>(per video, checksummed)"]
    DT --> BR["motions-core (Rust Bridge)<br/>Tracker, Clock-Time Resampler,<br/>Safe Normalizer, 'Not Sure' Rules"]
    BR --> PY["training/ (minimal Python)<br/>via motions-py (PyO3)"]
    PY --> EXP["Export Bundle<br/>movement_encoder.onnx + manifest.json"]
    EXP --> LIVE["motions-inference (Rust)<br/>Live Judging (10 Hz)"]
    BR --> LIVE
    LIVE --> UI["motions-workbench + ui/<br/>(and desktop/ launcher)"]
```

For full data contracts, API routes, and licensing checks, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository Layout

| Path | Language | Purpose |
|---|---|---|
| `crates/motions-core` | Rust | Pure-Rust bridge math, skeletons (`halpe_26`, `coco_17`), tracker, `"not sure"` checks, angle-rule baseline, rep finder, and person-level split checks. |
| `crates/motions-inference` | Rust | ONNX Runtime (`ort`) runner for 1-stage and 2-stage pose models, live judging (`movement_encoder.onnx`), `ffmpeg` frame reader, dot tables, and `motions-infer` CLI. |
| `crates/motions-workbench` | Rust | Local `axum` HTTP/WebSocket server owning project state, Streamable HTTP `/mcp`, evidence cards, leased labeling queue, consensus, calibration, training runs, and static `ui/`. |
| `crates/motions-cli` | Rust | Thin `motions` CLI (JSON stdout), 51-tool MCP stdio/HTTP server, 8-agent MCP installer, automatic per-user `PATH` installer (`path_install.rs`), and per-user login auto-start service helper. |
| `scripts/` | Shell / PowerShell | Cross-platform install scripts (`install.sh`, `install.ps1`) that build or download `motions` + `motions-workbench` and automatically register `motions` on `PATH`. |
| `crates/motions-py` | Rust + PyO3 | Exposes compiled `motions-core` bridge, split-check, and rep-finding functions directly to Python training scripts. |
| `desktop/` | Rust (Tauri v2) | Standalone desktop launcher wrapper (outside the root Cargo workspace) with icons and sidecar build scripts. |
| `ui/` | HTML/CSS/JS | Offline, zero-CDN dark-mode workstation UI with 3 views: **Testing**, **Training**, and **Settings**. |
| `rubrics/` | JSON | Versioned starter exercise checklists (`squat`, `glute_bridge`, `bird_dog`). |
| `training/` | Python (PyTorch) | Minimal offline training, label filtering, 3-way evaluation, parity tests, and ONNX bundle export. |
| `fixtures/` | JSON | 9 shared golden JSON test files verified identically by both Rust and Python. |
| `docs/` | Markdown | Architecture, decisions (ADRs), master plan, and current status handoff. |

## Quick Start

### Prerequisites

- **Rust** (Edition 2024 toolchain via `rustup`)
- **`ffmpeg`** on your `PATH` (for video decoding and evidence clips)
- **Python 3.11+** *(optional — needed only for offline model training and Rust/Python parity tests)*

### 1. Run the Local Workbench

```bash
cargo run -p motions-workbench -- --port 8765
```

Open `http://127.0.0.1:8765` in your browser to access **Testing**, **Training**, and **Settings**.

*(Pass `--host 0.0.0.0` only on a trusted LAN.)*

### 2. Connect AI Agents (CLI or MCP)

When you install `motions` (via `scripts/install.sh`, `scripts/install.ps1`, or the desktop installer) **or** run `motions` / `motions-workbench` for the first time, `motions` is automatically added to your per-user `PATH` (`~/.local/bin` on Linux/macOS, `%LOCALAPPDATA%\motions\bin` on Windows) with no admin rights required. Set `MOTIONS_NO_AUTO_PATH=1` to opt out.

```bash
# Check or manage automatic PATH setup
motions path status
motions path install --force    # Refresh symlink/copy and shell profile / User PATH
motions path uninstall          # Remove managed symlink/copy and PATH entry

# Check pipeline status
motions status

# Detect installed AI agents and register the motions MCP server
motions mcp status
motions mcp install

# Optional: enable per-user background auto-start (Linux / macOS / Windows)
motions service install
```

Install standalone CLI + workbench binaries directly:

```bash
# From this repo checkout (builds release binaries and adds to PATH)
bash scripts/install.sh --from-source          # Linux / macOS
./scripts/install.ps1 -FromSource              # Windows PowerShell

# Or from GitHub Releases (when published)
bash scripts/install.sh --version v0.0.1-prototype
```

When the workbench is running, agents can also connect via Streamable HTTP at `http://127.0.0.1:8765/mcp`.

### 3. Set Up Offline Python Training *(Optional)*

```bash
python3 -m venv training/.venv
source training/.venv/bin/activate

# Install CPU PyTorch (adjust index URL if using a GPU)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r training/requirements.txt

# Build and install the Rust PyO3 bridge module into the venv
maturin develop --manifest-path crates/motions-py/Cargo.toml --release
```

## Testing & Verification

```bash
# Run Rust unit and integration tests
cargo test --workspace

# Lint Rust code
cargo clippy --workspace --all-targets -- -D warnings

# Run Python bridge, rep, and label-filtering parity tests
training/.venv/bin/pytest training/tests -v
```

## Desktop App & Releases

`desktop/` is a standalone Tauri v2 wrapper kept outside the root Cargo `[workspace]` so headless server builds do not require native GTK/WebKit headers.

Cross-platform test and installer builds (Linux `.deb`/`.AppImage`, macOS `.dmg`, Windows `.msi`/`.exe`) are defined in [`.github/workflows/release.yml`](.github/workflows/release.yml) and trigger on `v*` tags or manual workflow dispatch.

## Documentation

- [`AGENTS.md`](AGENTS.md) — Operating rules, invariants, and project workflow
- [`DESIGN.md`](DESIGN.md) — UI design system and tokens
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System design, data contracts, API routes, and licensing notes
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture Decision Records (ADRs)
- [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) — End-to-end build plan (Phases 0&ndash;6) and proof gates
- [`docs/STATUS.md`](docs/STATUS.md) — Current project state, verification results, and next steps

## License

Dual-licensed under **MIT** or **Apache-2.0**, matching [`Cargo.toml`](Cargo.toml).
