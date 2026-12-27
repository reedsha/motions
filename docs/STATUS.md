# STATUS.md — Current State & Session Handoff

*Update this file right after any change, before reporting.*

---

## Snapshot
- **Last updated:** 2026-12-27
- **Current phase:** **Software Build Complete (Phases 0–7 Implemented & Verified, including Agentic Pipeline)**
- **Summary:** All 5 Rust crates (`motions-core`, `motions-inference`, `motions-workbench`, `motions-cli`, `motions-py`), versioned starter `rubrics/` (`squat`, `glute_bridge`, `bird_dog`), the 4-view offline browser `ui/` (human **Testing** + read-only agent monitors for **Training**, **Labeling**, and **Settings** with Manual Override/Edit unlocks), the minimal Python `training/` pipeline (with Label v2 filtering & `label_summary`), and the 9 golden JSON `fixtures/` are built and verified. **All mockup, demo, placeholder, and synthetic data remains absent** from production code, `bundle/`, `training/artifacts/`, and `workbench_data/project_index.json` (while preserving contract fixtures in `fixtures/`). Agents can now run the entire Training pipeline via the `motions` CLI or `motions mcp` (27 stdio tools) plus the built-in batch auto-labeler (`openai_compat` & `gemini`) and gold-label calibration.

## What Exists Right Now
- [`../AGENTS.md`](../AGENTS.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`DECISIONS.md`](DECISIONS.md), [`MASTER_PLAN.md`](MASTER_PLAN.md), [`STATUS.md`](STATUS.md)
- `crates/motions-core/` — Pure-Rust bridge math, skeletons, tracker, deterministic `"not sure"` gate, angle-rule baseline, offline rep finder + keyframe picker + rep metrics (`reps.rs`), `LabelSummary` on `Manifest`, and person-level split checks.
- `crates/motions-inference/` — Rust ONNX Runtime (`ort 2.0.0-rc.15`, rustls, zero `openssl-sys`), `ffmpeg` frame reader, 1-stage & 2-stage `PoseBackend`, `OnnxJudgingBackend`, shootout metrics, bundle verifier/benchmarker, Phase 5 stress tests, and `motions-infer` CLI (`--pose-model` required for `extract` and `shootout`; no synthetic backend in production code). `OneStageOnnxPoseBackend` supports NHWC `[1, H, W, 3]` inputs (`i32`, `u8`, `f32`) in addition to NCHW `f32`.
- `crates/motions-workbench/` — Local `axum 0.8` HTTP/WebSocket server (`127.0.0.1` default, optional `--host`), empty-by-default project index (`models: []`, `videos: []`, `labels: []`), persisted `WorkbenchSettings` (including `consensus_min_votes` and `label_lease_secs`; `GET /api/settings/schema` + `PUT /api/settings?dry_run=true`), SHA-256 model registration & verified MoveNet catalog downloads, `GET /api/pipeline/status`, `POST /api/datasets/import`, `POST /api/splits/lock` + automatic lock on training, audit log middleware (`workbench_data/agent_log.jsonl`, `GET /api/agent-log`), deterministic rep evidence task-card builder (`evidence.rs`: `grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`, `task.json`), rubric loader/evaluator (`rubrics.rs`), leased label queue + strict answer checker + 2–3-way consensus (`labeling.rs`), provider-agnostic batch auto-labeler (`autolabel.rs`: `openai_compat` & `gemini`), gold-label import + per-fault Cohen's kappa calibration (`calibration.rs`), and `/ws/live` evaluation with zero silent fallback when `engine == "onnx"`.
- `crates/motions-cli/` — Thin `motions` CLI (JSON stdout, exit codes `0`/`1`/`2`/`3`, `X-Motions-Actor` header) covering the full pipeline (`status`, `dataset`, `videos`, `extract`, `splits`, `reps`, `rubrics`, `label`, `train`, `jobs`, `models`, `bundle`, `benchmark`, `settings`, `log`) plus `motions mcp` (27-tool JSON-RPC 2.0 stdio MCP server returning task-card PNGs as base64 image blocks).
- `crates/motions-py/` — PyO3 extension compiled for Python 3.13 exposing `motions-core` bridge, splits, and rep-finding functions directly to `training/`.
- `rubrics/` — Versioned starter rubrics (`squat.json`, `glute_bridge.json`, `bird_dog.json`, `1.0.0`), each with 3 code-checked faults and 3 LLM-judged faults.
- `ui/` — Zero-CDN offline **dark-only** `#8B4000` burnt-amber desktop workstation on warm obsidian surfaces per [`../DESIGN.md`](../DESIGN.md):
  - **Testing** (`#testing`, `Alt+1`) — unchanged human evaluation view (trained ONNX model by default, **Trained Model Bundle** metadata, missing-bundle gate).
  - **Training › Pipeline** (`#training`, `Alt+2`) — Agent-Operated Mode monitor showing live 8-step pipeline status (`GET /api/pipeline/status`) and 4s auto-refreshing **Agent Activity Feed** (`GET /api/agent-log`), with **Manual Override** unlock.
  - **Training › Labeling** (`#labeling`, `Alt+3`) — Read-Only Label & Calibration Monitor showing the queue summary strip, task-card evidence browser (`grid.png`, `chart.png`, `reference.png`, code faults, LLM votes, consensus), **Resolve (Human Override)** for disputes (when unlocked), and the calibration table.
  - **Settings** (`#settings`, `Alt+4`) — read-only by default with **Manual Edit** unlock, including `consensus_min_votes` and `label_lease_secs`.
- [`../DESIGN.md`](../DESIGN.md) & `.impeccable/design.json` — Normative design tokens, component specs, and stamped Impeccable sidecar.
- `training/` — Minimal CPU PyTorch venv (`.venv`), `pytest` Bridge & Rep Parity + Label Filtering suite, real-data 3-way + MAE trainer (`train_and_eval.py` filtering to `accepted`/`gold` labels, preferring `gold` on test, mapping rubric fault IDs, writing `label_summary`), and ONNX exporter (`export_bundle.py` copying `label_summary` into `manifest.json`).
- `fixtures/` — 9 golden JSON files shared by Rust and Python (`7` bridge + `splits_golden.json` + `reps_golden.json`).
- `bundle/` & `training/artifacts/` — **Empty/clean** (ready for real public-dataset runs).

## Verification Results (2026-12-27)
- `node --check ui/app.js` → **OK** (syntax clean).
- `cargo test --workspace` → **85 passed, 0 failed** (including `agentic_e2e.rs` full end-to-end pipeline proof through dataset import, dots, splits, rep task cards, 2-way batch auto-labeling, gold calibration, split-lock `409`, PyTorch training with `label_summary`, audit log, and `motions` CLI).
- `cargo clippy --workspace --all-targets -- -D warnings` → **0 warnings, 0 errors**.
- `training/.venv/bin/pytest training/tests -v` → **23 passed** (`8` bridge/split parity + `5` rep parity + `10` label filtering).
- Rendered `1440×900` dark-mode Playwright screenshots verified for all 4 views (`#testing`, `#training`, `#labeling`, `#settings`) with 0 JS errors, bounded `100dvh`, and verified Manual Override/Edit lock/unlock flows.

## How to Run Locally
```bash
export PATH="$HOME/.cargo/bin:$PATH"
# 1. Start the local workbench (defaults to 127.0.0.1:8765; pass --host 0.0.0.0 for trusted LAN viewing)
cargo run -p motions-workbench -- --port 8765

# 2. Drive the pipeline as an agent via CLI or MCP
cargo run -p motions-cli -- status
cargo run -p motions-cli -- mcp

# 3. Verify or benchmark an exported ONNX bundle
cargo run -p motions-inference --bin motions-infer -- verify-bundle --bundle bundle
cargo run -p motions-inference --bin motions-infer -- bench-bundle --bundle bundle --iters 50

# 4. Run Python parity & label-filtering tests or 3-way training benchmark
training/.venv/bin/pytest training/tests -v
training/.venv/bin/python training/train_and_eval.py --out-dir training/artifacts --epochs 12
```

## Remaining Real-World Gates (Waiting on Footage & Device)
1. **Seeing Gate:** Run `motions-infer shootout` on real lying-down side-view footage with Apache-2.0 RTMO / MoveNet / pure-COCO RTMPose ONNX weights to lock `ADR-008`.
2. **Judging Gate:** Import real public-dataset clips + expert gold labels into the workbench, run LLM labeling + calibration (`motions label calibrate`), re-run `training/train_and_eval.py`, and lock `ADR-012`.
3. **Device Gate:** Benchmark the final ONNX bundle over a 20-minute session on a physical target mobile device.

## Next Immediate Step
- **Phase 7 (Agentic Pipeline) is complete and verified.** Ready to point an AI agent (via `motions` CLI or `motions mcp`) at the first real public dataset manifest: import → extract dots → auto-split → propose rep cards → label (MCP or batch `autolabel`) → import expert gold labels & calibrate → train → export & load bundle for human Testing.
- Optional: create a dedicated `docs/AGENT_INTERFACE.md` reference once the owner approves adding a new `.md` file (`AGENTS.md` Rule #9).
