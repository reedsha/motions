<p align="center">
  <img src="ui/assets/logo.png" alt="motions logo" width="96" />
</p>

<h1 align="center">motions-lab</h1>

<p align="center">
  Internal, local-first training &amp; evaluation workstation for <strong>motions</strong> — video never leaves the device.
</p>

<p align="center">
  <em><code>motions-lab</code> is the internal training app (<code>ADR-021</code>); plain <strong><code>motions</code></strong> is reserved for the future consumer/B2B product app.</em>
</p>

---

## Overview

`motions` watches a person perform physiotherapy or Pilates exercises on camera and evaluates their movement locally: which exercise, current phase, rep count, form quality score, and which body part is off.

All software components (Phases 0&ndash;9, `ADR-035` Slices 1A&ndash;3, plus `ADR-036` items 1&ndash;8 honest GPU/accelerator verification &amp; device control) are built and ready for real video datasets and Apache-2.0 ONNX pose weights.

### Core Design Principles

- **100% local and private:** Video decoding, pose detection, judging, and the browser UI run locally on your machine with zero cloud uploads and zero external CDNs. Includes an optional Tauri v2 desktop launcher.
- **Rust-first, Python-minimal:** Rust owns frame decoding (`ffmpeg`), ONNX Runtime inference, the shared body-dot bridge math, rep detection, and the local workbench server. Python lives strictly inside `training/` for offline PyTorch training and ONNX export (plus opt-in loopback-only custom methods in `<data_dir>/methods/`, `ADR-035` P5), calling the exact same compiled Rust math via PyO3 (`motions-py`).
- **Deterministic `"not sure"` safety checks:** Before any score or rep count is emitted, plain code checks suppress output when too many dots are low-confidence, limbs are clipped by the frame edge, the person is too small, the camera is tilted, or there is insufficient history.
- **Strict person-level splits:** People in the test set can never appear in the training set. This is enforced in code so models cannot cheat by memorizing a person's body shape.
- **AI-agent-ready:** Drive the entire training, labeling, update, and Testing sandbox pipeline via the interactive **`motions` terminal UI** (bare `motions` in a terminal — mirrors Desktop **Training** Overview + 8 steps, **Testing**, **Settings**, and **Activity**, with brand logo sidebar, `/` command palette, and update notifier), one-command CLI (JSON default, `--human` for tables, `motions update`), or the **80-tool** MCP server (stdio `motions mcp` or Streamable HTTP `http://127.0.0.1:8765/mcp`), with 3 guided prompts and one-click registration across 8 AI apps. Desktop Overview also includes a First-time setup preset; browser, MCP, and TUI handoffs use capped session/line/next-action context and load full reports only on demand (`ADR-046`). Agents can author versioned exercise profiles (`exercises_save` / `motions exercises save`), inspect signals & intervals (`signals_compute`, extended `reps_propose`/`reps_inspect`), tag datasets (`labels_tag` / `motions labels tag`), register non-canonical seeing models (`models_register` `joint_map`), import external landmarks for research (`dots_import` / `motions dots import`, research/offline-only), and run opt-in custom training methods (`methods_save`/`methods_list`, loopback + `allow_custom_training_methods`) without code edits — `ADR-035` Phase 9, all 4 slices (1A, 1B, 2, 3) implemented & verified 2026-12-30.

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
| `crates/motions-workbench` | Rust | `axum` HTTP/WebSocket/MCP server library with compile-time embedded `ui/`, `rubrics/`, and `training/*.py` (`build.rs` + `embedded.rs`), shared `autostart`/`client`/`mcp`/`mcp_install`/`path_install`/`service` modules, evidence cards, leased labeling queue, consensus, calibration, and training runs. |
| `crates/motions-cli` | Rust | **Single self-contained `motions` executable** with full app capabilities: interactive TUI (`motions` bare in a TTY or `motions tui`, Desktop-aligned Training/Testing/Settings/Activity views, half-block brand logo sidebar, `/` command palette, update pill, always-visible verified `CLI:` preview), 100% parity CLI (JSON default, `--human` readable tables, `motions update`, folded `motions-infer` tools), `motions serve`, `motions ui` (alias `open`), universal loopback auto-start, **70-tool** MCP server, 8-agent MCP installer, `PATH` installer, and login auto-start service helper. |
| `scripts/` | Shell / PowerShell | Cross-platform install scripts (`install.sh`, `install.ps1`) that build or download the single self-contained `motions` binary (+ any Windows `.dll`s) and automatically register it on `PATH`. |
| `crates/motions-py` | Rust + PyO3 | Exposes compiled `motions-core` bridge, split-check, and rep-finding functions directly to Python training scripts. |
| `desktop/` | Rust (Tauri v2) | Standalone desktop launcher wrapper (outside the root Cargo workspace) with icons and sidecar build scripts. |
| `ui/` | HTML/CSS/JS | Offline, zero-CDN dark-mode workstation UI with 3 views: **Testing**, **Training**, and **Settings**. |
| `rubrics/` | JSON | Versioned exercise checklists (`squat`, `glute_bridge`, `bird_dog` starters with `target_joints`); custom `rubrics/<exercise_id>.json` files load dynamically for manual & agent fault labels, while manual quality-only labels also work without a rubric. |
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
# Single command: auto-starts the local server and opens the full browser UI
cargo run -p motions-cli -- ui

# Or run the server directly
cargo run -p motions-cli -- serve --port 8765
```

Open `http://127.0.0.1:8765` in your browser to access **Testing**, **Training**, and **Settings**.

*(Pass `--host 0.0.0.0` to `motions serve` only on a trusted LAN. Legacy `cargo run -p motions-workbench -- --port 8765` also works in checkouts.)*

### 2. Connect AI Agents (CLI or MCP)

The **`motions-lab` Desktop App** serves the visual workstation and Streamable HTTP MCP (`/mcp`) only — it does **not** bundle the CLI or modify your terminal `PATH` (`ADR-022`).

If you also want terminal commands, shell scripts, or stdio MCP (including Claude Desktop), download the **standalone `motions` CLI** separately via `scripts/install.sh`, `scripts/install.ps1`, or the GitHub Release CLI archive. Installing the standalone CLI automatically adds it to your per-user `PATH` (`~/.local/bin` on Linux/macOS, `%LOCALAPPDATA%\motions\bin` on Windows) with no admin rights required. Set `MOTIONS_NO_AUTO_PATH=1` to opt out. Both the desktop app and CLI share the exact same `org.motions.lab` data directory and `server.json` engine discovery.

```bash
# Check or manage automatic PATH setup
motions path status
motions path install --force    # Refresh symlink/copy and shell profile / User PATH
motions path uninstall          # Remove managed symlink/copy and PATH entry

# Check or manage the shared local engine (CLI, GUI & MCP all attach via server.json)
motions server status
motions server restart          # Sync running engine after updating `motions`
motions server stop             # Gracefully stop (blocks while jobs run unless --force)

# Check pipeline status
motions status

# Detect installed AI agents and register the motions MCP server
motions mcp status
motions mcp install

# Optional: enable per-user background auto-start (Linux / macOS / Windows)
motions service install
```

Install the single self-contained `motions` executable directly (includes the full browser UI, starter rubrics, training scripts, MCP server, and local server):

```bash
# From this repo checkout (builds release binary and adds to PATH)
bash scripts/install.sh --from-source          # Linux / macOS
./scripts/install.ps1 -FromSource              # Windows PowerShell

# Or from GitHub Releases (when published)
bash scripts/install.sh --version v0.0.2-prototype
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

**GPU / accelerator (`ADR-036`):** the service detects your hardware independently of PyTorch (NVIDIA via `nvidia-smi`, Apple silicon via Metal/`mps`; Intel Macs are CPU-only) and verifies it with a real float32 self-test before claiming a GPU is ready. Setup can be run from Settings, MCP `environment_setup_python`, `motions setup python`, or the TUI — it auto-picks a driver-supported CUDA channel (override: `cuda_channel` / `--cuda-channel`), deliberately repairs a CPU-only PyTorch install, and stops to ask before any downgrade (`--allow-downgrade`, or the inline browser choice); Apple training uses `PYTORCH_ENABLE_MPS_FALLBACK=1`. Training takes a `device` option (`auto|cpu|cuda|mps`): MCP `train_start`, `motions train --device`, TUI `TrainStart`, or the Step 7 selector; an explicit unusable GPU fails fast with a fix, while `auto` warns and continues on CPU. See the status via MCP `server_health` (`accelerator`), `motions status --human` / `motions setup status --human`, TUI **Local Machine Readiness**, or Desktop **Settings › AI Agents & System**, and re-check any time with “Try again” (`motions setup check`, Settings Try again, or `server_health(refresh_accelerator=true)`). Only Step 7 training uses the GPU — body-dot extraction (Step 3) and Testing stay CPU-only by design.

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
- [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) — End-to-end build plan (Phases 0&ndash;9) and proof gates
- [`docs/STATUS.md`](docs/STATUS.md) — Current project state, verification results, and next steps

## License

Dual-licensed under **MIT** or **Apache-2.0**, matching [`Cargo.toml`](Cargo.toml).
