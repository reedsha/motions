# MASTER_PLAN.md — End-to-End Build Plan

This is the step-by-step engineering plan for **`motions`**, from today (docs only) to a verified, on-device movement engine ready for the product app.

- Rules & invariants: [`../AGENTS.md`](../AGENTS.md)
- Crates, schemas, data & risks: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Architecture Decision Records (ADRs): [`DECISIONS.md`](DECISIONS.md)
- Live progress & next step: [`STATUS.md`](STATUS.md)

---

## 1. North Star & Proof Gates

**Goal:** Build a fast, private, on-device system (mostly **Rust**, minimal **Python**) that watches a patient do physiotherapy or Pilates exercises on camera and reports:
1. Which exercise is being performed
2. Current movement phase (e.g., going down, holding, coming up)
3. Rep count
4. Form quality score (with a deterministic `"not sure"` state when the camera view or dots are unreliable)
5. Which body part is off

Before anything ships to real patients, it must pass **4 hard proof gates**:

| Gate | Plain-English Check | Verified In |
|---|---|---|
| **Seeing Gate** | The chosen pose model finds accurate dots on lying-down, side-view footage with low flicker/limb swapping, and its training data licence allows commercial use. | Phase 2 |
| **Bridge Gate** | Compiled Rust (`motions-core`) and Python (`motions-py`) return the exact same numbers on every shared golden JSON test case in `fixtures/`. | Phase 1 & 4 |
| **Judging Gate** | The chosen judging model beats or matches simple baselines on **strict person-level splits**, and its per-joint error highlights agree with a clinician. | Phase 4 |
| **Device Gate** | The exported `.onnx` bundle + `manifest.json` stays smooth, cool, and within battery limits over a 20-minute session on a real target device. | Phase 5 |

---

## 2. Build Strategy (Rust-First, Python-Minimal)

- **Rust owns everything that runs in the app or workbench:**
  - `motions-core`: pure-Rust bridge math, skeletons, tracker, `"not sure"` rules, angle baseline, split checks (portable to phones, desktop, and Python).
  - `motions-inference`: ONNX Runtime (a fast cross-platform engine for running trained AI models), `ffmpeg` video decoding, and dot-table output.
  - `motions-workbench`: local HTTP/WebSocket server, local project index, verified model downloader, and background job queue.
  - `motions-py`: thin PyO3 bridge wrapper (lets Python call compiled Rust directly so training and the app run identical math).
- **Python lives strictly inside `training/`** for offline PyTorch training, experiment comparison, and exporting `.onnx` files.
- **Workbench vs. Product App:** The workbench is our local research tool (Training + Testing/Labeling pages). The future Product App is a separate repo that reuses only `motions-core`, the `.onnx` files, and `manifest.json`.

---

## 3. Phased Execution Plan (Phase 0 – Phase 6)

### Phase 0 — Open Decisions & Data/Licence Audit *(completed 2026-12-27)*
- **Goal:** Lock the last key design choices and confirm what usable video footage and licences we have before writing code.
- **Deliverables:**
  - Confirmed `ADR-007` (local Rust `axum` + browser UI), `ADR-009` (3 starter exercises: `squat`, `glute_bridge`, `bird_dog`), `ADR-010` (hybrid reference matching + optional fault heads), and `ADR-011` (`5000 ms` window @ `12 Hz`, `60` steps, `100 ms` stride).
  - Audited public datasets (**MobiPhysio**, **Rehab-Pile**, **KERAAL**) and candidate pose weights (**RTMO**, **MoveNet**, **RTMPose**, **YOLOv8/11-pose**); findings recorded in [`ARCHITECTURE.md`](ARCHITECTURE.md).
  - Local video inventory: none inside `motions/` yet (awaiting owner footage paths for Phase 2 shootout).
- **Exit gate:** Passed — ADRs updated to `ACCEPTED` in [`DECISIONS.md`](DECISIONS.md) and licence audit recorded in [`ARCHITECTURE.md`](ARCHITECTURE.md).
- **Guardrail:** Do not adopt any pretrained model weights or public dataset whose licence blocks commercial use.

### Phase 1 — Rust Workspace & Bridge Core (`crates/motions-core` + `fixtures/`) *(completed 2026-12-27)*
- **Goal:** Build the reusable, zero-OS-dependency Rust core and lock down the exact math shared by training and the app.
- **Deliverables:**
  - Cargo workspace (`Cargo.toml` + `crates/motions-core`) with zero OS/async/ML deps (`serde`, `thiserror` only).
  - Versioned skeleton definitions (`halpe_26`, `coco_17`), dot-table types, and `manifest.json` structs matching [`ARCHITECTURE.md`](ARCHITECTURE.md).
  - Deterministic **Bridge**:
    - Single-patient **person tracker** (`PersonTracker`).
    - **Clock-time resampler** (linear interpolation by real timestamps).
    - **Pelvis-centered, multi-bone-median normalizer** with safety floor and gravity-preserving `torso_angle_rad`.
    - Missing-dot visibility mask.
    - Deterministic **`"not sure"` gate** (`low_confidence`, `clipped_edge`, `person_too_small`, `camera_tilted`, `large_jump`, `insufficient_history`).
  - Display joint angles, rep/phase state machine, and angle-rule baseline for `squat`, `glute_bridge`, and `bird_dog`.
  - Code-enforced **person-level split validator** and deterministic hash-based splitter (`assign_person_splits`).
  - Shared golden JSON test cases in `fixtures/` (7 bridge fixtures + `splits_golden.json`).
- **Exit gate:** Passed — `cargo test --workspace` (16/16 passed) and `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings).
- **Guardrail:** Keep the bridge simple and dependency-free so it compiles cleanly for desktop, mobile, and Python.

### Phase 2 — Rust ONNX Seeing Engine & Shootout (`crates/motions-inference`) *(software complete; real-video shootout pending)*
- **Status:** Implemented `ort` runner, `ffmpeg` reader preserving `timestamp_ms`, `OneStageOnnxPoseBackend`, `TwoStageOnnxPoseBackend` (with crop-box detector skipping), atomic SHA-256 dot-table I/O, `OnnxJudgingBackend`, shootout metrics, bundle verifier/benchmarker, stress suite, and `motions-infer` CLI.
- **Remaining physical gate:** Run `motions-infer shootout` on real lying-down side-view clips with Apache-2.0 RTMO/MoveNet/RTMPose-COCO ONNX weights to lock `ADR-008`.

### Phase 3 — Local Full Workbench (`crates/motions-workbench` + `ui/`) *(software complete)*
- **Status:** Implemented localhost-only (`127.0.0.1`) `axum 0.8` server with HTTP/WebSocket job streaming, local project index, SHA-256 model registration, live `/ws/live` evaluation, and offline zero-CDN `ui/` (Training + Testing & Labeling pages).
- **Exit gate:** Passed — API & static UI integration test passes (`workbench_api_and_static_ui_smoke`).

### Phase 4 — Minimal Python Training & 3-Way Evaluation (`crates/motions-py` + `training/`) *(software complete; real clinician benchmark pending)*
- **Status:** Implemented PyO3 `motions-py` (8/8 `pytest` Bridge Gate parity passed), real-data `project_index.json` loader, `MovementEncoder` / `SkeletonJEPA` (SIGReg) / `SkeletonMAE`, 3-way + MAE benchmark (`train_and_eval.py --index-path ...`), and ONNX + `manifest.json` bundle exporter (`export_bundle.py --pose-model ...`). Synthetic generator and placeholder pose model removed.
- **Remaining physical gate:** Import real clinician-scored patient recordings, run `train_and_eval.py`, and lock `ADR-012`.

### Phase 5 — Camera-Angle Robustness & Target-Device Proof *(software harness complete; physical mobile test pending)*
- **Status:** Automated `motions-infer stress-test` (5/5 passed) and `bench-bundle` CLI ready for real exported bundles.
- **Remaining physical gate:** Benchmark final ONNX bundle over a 20-minute session on a physical target mobile device (heat, battery, GPU/NPU vs. CPU fallback) and test real dual-angle footage.

### Phase 6 — Product App Handoff & 4-Stage Safe Rollout *(awaiting real-data bundle export)*
- **Status:** `bundle/` is clean and empty after removing synthetic artifacts. Ready to export and verify a real shipping bundle once real videos, labels, and Apache-2.0 pose weights are provided.

### Phase 7 — Agentic Pipeline & LLM Labeling (`ADR-013`) *(completed 2026-12-27)*
- **Goal:** Let AI agents operate the entire Training side (import → dots → splits → rep cards → labeling → calibration → training → bundle → settings) with code-enforced guardrails, while humans use only **Testing**.
- **Deliverables:**
  - `crates/motions-cli` (`motions` JSON CLI + `motions mcp` 51-tool stdio MCP server), `GET /api/pipeline/status`, `POST /api/datasets/import`, `GET /api/settings/schema` + `?dry_run=true`, `GET /api/agent-log` audit middleware.
  - `crates/motions-core/src/reps.rs` + `fixtures/reps_golden.json` + PyO3 `motions-py` parity (`find_reps`, `pick_keyframes`, `compute_rep_metrics`) and `crates/motions-workbench/src/evidence.rs` deterministic task-card renderer (`grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`, `task.json`).
  - Versioned starter rubrics (`rubrics/squat.json`, `glute_bridge.json`, `bird_dog.json`), Label v2 schema, leased work queue, strict answer checker, code-metric contradiction flagging, and 2–3-way consensus (`labeling.rs`).
  - Provider-agnostic batch auto-labeler (`autolabel.rs`: `openai_compat` & `gemini`), test-split lock (`POST /api/splits/lock`), and per-fault gold-label calibration (`calibration.rs`).
  - Training label filtering (`accepted`/`gold` only, test-split gold preference, `label_summary` in `benchmark_report.json` and `manifest.json`). UI: **Training Step Workspace** (agent-led with visible run controls, `Ask AI agent` MCP prompt handoff, and per-step `Do this step myself` takeover unlocks, ADR-016), **Testing** human-first with isolated uploads, and **Settings** form tabs with `Manual Edit`.
  - Full automated end-to-end proof test (`crates/motions-workbench/tests/agentic_e2e.rs`).
  - Cross-platform MCP auto-setup (`ADR-015`): dual stdio + Streamable HTTP `/mcp` sharing all 51 tools, onboarding instructions, and 3 guided MCP Prompts (`prompts/list`, `prompts/get`), `motions mcp status|install|uninstall` across 8 AI agents, `motions service status|install|uninstall` for Linux/macOS/Windows login auto-start, unified `org.motions.workbench` data dir, Windows compatibility, Settings **Connect AI Agents (MCP)** + first-run strip, and `.github/workflows/release.yml` cross-platform installer workflow.
- **Exit gate:** Passed — `cargo test --workspace` (111 passed), `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `pytest training/tests` (23 passed), `node --check ui/app.js` (OK), and headless Chromium smoke test passed.

## 6. Remaining Physical-World Gates

1. **Real Seeing-Model Shootout (Seeing Gate):** Provide ~150 frames of real lying-down side-view footage and run `motions-infer shootout` with Apache-2.0 pose ONNX files to lock `ADR-008`.
2. **Real Clinician Evaluation (Judging Gate):** Import clinician-scored recordings into the workbench, re-run `training/train_and_eval.py`, and adopt JEPA/MAE only if they beat simple baselines on strict person-level splits.
3. **Physical Mobile Benchmark (Device Gate):** Run `bundle/` on a real target device over a 20-minute session to verify heat, battery, and latency.
