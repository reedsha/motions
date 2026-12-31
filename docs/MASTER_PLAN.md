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
| **Bridge Gate** | Compiled Rust (`motions-core`) and Python (`motions-py`) return the exact same numbers on every shared golden JSON test case in `fixtures/`, and exported ONNX bundles pass `parity_probe.json` verification (`ADR-035` Slice 2). | Phase 1, 4 & 9 |
| **Judging Gate** | Models select on `val` (or internal `train` holdout — never `test`), promote on budgeted locked **strict person-level splits** (`ADR-035` P3), support per-joint or named rubric faults (`output_spec`), and optionally calibrate against clinician gold labels. | Phase 4 & 9 |
| **Device Gate** | The exported `.onnx` bundle + `manifest.json` stays smooth, cool, and within battery limits over a 20-minute session on a real target device. | Phase 5 |

---

## 2. Build Strategy (Rust-First, Python-Minimal)

- **Rust owns everything that runs in the app or workbench:**
  - `motions-core`: pure-Rust bridge math, skeletons, tracker, `"not sure"` rules, angle baseline, split checks (portable to phones, desktop, and Python).
  - `motions-inference`: ONNX Runtime (a fast cross-platform engine for running trained AI models), `ffmpeg` video decoding, and dot-table output.
  - `motions-workbench`: local HTTP/WebSocket server, local project index, verified model downloader, and background job queue.
  - `motions-py`: thin PyO3 bridge wrapper (lets Python call compiled Rust directly so training and the app run identical math).
- **Python runs strictly offline** for PyTorch training, validation/experiment comparison, and exporting `.onnx` files — built-in scripts in `training/`, plus optional opt-in loopback-only custom methods in `<data_dir>/methods/` (`ADR-035` Slice 2, implemented; trusted local execution, never on the live app/Testing path).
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

### Phase 8 — Shared versioned rubrics, honest manual labels & data-driven exercise support (`ADR-034`) *(Phase A ACCEPTED & IMPLEMENTED 2026-12-30; Phase B & C SUPERSEDED by Phase 9 `ADR-035`)*
- **Goal:** Keep one versioned rubric per exercise as the single source of truth for both agents and humans, stop hardcoding the 3 starter exercises/fault mappings where it silently corrupts labels or training, and support custom poses cleanly without eliminating human labeling.
- **Phase A — IMPLEMENTED & VERIFIED 2026-12-30 (small, no ONNX contract change):**
  - Add validated `target_joints` to each `RubricFault` (keep starter `rubric_version: "1.0.0"`) and read fault targets from rubrics in `training/dataset.py` (fallback dict only when omitted) plus `label_summary.unmapped_fault_ids`.
  - Make `POST /api/labels` / `/resolve` validate `quality`, rubric presence when `fault_verdicts` are non-empty, rubric `fault_id` membership, and agent `code`-fault restrictions (`label_create` unified with `label_submit`).
  - Resilient rubric loading (one bad file cannot break all rubric reads or `GET /api/rubrics`); add `GET /api/exercises` (union of rubrics + video/label exercise IDs with `has_rubric`/`detection_supported` and `rubric_errors`).
  - Remove silent `squat` fallbacks (`routes.rs` `parse_exercise` returns explicit 400 on unknown exercise in Testing/`/api/evaluate`/`/ws/live`; manual UI/TUI exercise fields data-driven with custom-input support).
  - Manual labeler (`ui/`): rubric-optional Save (no rubric → `Good/Needs Work` + notes only); with rubric, 3-way `Unanswered / Yes / No` per fault and only answered rows sent in `fault_verdicts`.
  - Masked per-joint fault BCE (`fault_mask`) and masked `fault_f1` in `train_and_eval.py` so `cant_tell`, disabled, and unanswered `needs_work` faults are not trained as negatives.
- **Phase B & C (`SUPERSEDED by Phase 9 / ADR-035`, accepted 2026-12-30):** Zero Phase B/C code was ever written. Their goals (`movement` config, string `exercise_id`, custom fault heads) are absorbed cleanly into **Phase 9 (`ADR-035`)** Slices 1A and 2.
- **Phase A exit gate:** **PASSED 2026-12-30** (workspace clippy `-D warnings` 0, workbench/CLI tests + new `api_integration` and `rubrics`/`tui` unit tests green, `pytest training/tests` `29/29`, UI token audit clean, isolated offline `train_and_eval.py` run + live server + headless Chromium manual labeling E2E passed with 0 JS errors).

### Phase 9 — Agent-Native Motion Workbench (`ADR-035` v4) *(ACCEPTED — ALL 4 slices (1A, 1B, 2, 3) IMPLEMENTED & VERIFIED 2026-12-30; 70 MCP tools; supersedes `ADR-034` Phase B/C)*
- **Concept shift:** `motions` becomes a **tool platform driven by LLM agents** over MCP/CLI — minimal human labeling (humans supervise/audit optionally; manual labeling stays as fallback), agent-authored versioned exercise/tag/rubric profiles, pluggable seeing models (`joint_map` and research-only `dots_import` external landmark ingestion) and pluggable training methods (`output_spec` self-describing bundles). Rust executes recipes deterministically and enforces guardrails via structured, **self-healing errors** (`{error, reason_code, details, suggested_tools}`) so agents recover without human intervention.
- **Guardrail protocols (P1–P5) & 4 accepted v4 refinements:**
  - **P1 Label correctness & consistency:** view-aware `required_views` fault exclusion (excluded faults saved as `cant_tell` masked out of training), `required_joints` visibility gating before consensus accept, `label_summary.label_quality` (`cant_tell`/consensus/model-count stats, `fault_yes_counts`, `direct_create_labels`), optional `distinct_models_for_consensus` setting, `agent:*` `label_create` default `status: proposed` unless explicit `status`, guide pilot-batch (20–30 segments, `cant_tell` >30% triggers rubric revision) & `signals_compute` threshold calibration.
  - **P2 Bridge & ONNX parity:** canonical Rust bridge windows mandatory, extra normalization baked inside ONNX graph, `parity_probe.json` generated at export via Python `onnxruntime` and verified by Rust `verify_bundle` (`atol=1e-3, rtol=1e-2`) alongside ONNX input/output tensor name, dtype, shape checks (required for custom methods in Slice 2; optional on legacy bundles).
  - **P3 Locked-test overfitting defense:** model selection on `val` (or deterministic person-level 80/20 `internal_train_holdout` when `val` empty and `train >= 2` people, or `single_train_person_no_holdout` when `train < 2` people — **never `test` fallback**; per `ADR-037`, after internal-holdout selection the winner is refit from scratch on 100% of `train` for export while `val_*` stays pre-refit holdout scores), locked `test` only for promotion scoring, `test_lock_fingerprint` + `test_eval_counts` budget (`max_test_evals_per_lock` default 10, `acknowledge_test_reuse` override stamped `test_adaptive_reuse` and shown in UI), `runs_evaluate` (`POST /api/jobs/evaluate-run`, `split: "val"` default never touches test budget), `val` vs `test` score display.
  - **P4 Seeing-model uniformity & one-call self-heal:** pre-lock `pose_model_sha256` uniformity & `bundle_pose_model_mismatch` checks in `start_train_job` (before `test_split_locked` flips true), `allow_mixed_pose_models` escape hatch, `extract_dots` `pose_model_id` and `reextract_mismatched` one-call self-heal.
  - **P5 Three-ring boundary & trust rule:** Ring 1 open declarative specs via tools, Ring 2 general decoder adapters added once per model family, Ring 3 developer-only bridge math / raw-pixel input / person-split contracts; custom Python training methods require loopback bind **and** `WorkbenchSettings.allow_custom_training_methods` opt-in (default `false`; **trusted local execution, not an OS security sandbox**), `py_compile` staging check, and `packages` `importlib.util.find_spec` checks.
  - **Refinements folded in:** (1) `reference_rule` denominator floors (`15.0°` angles, `0.15` ratios) & `(exercise_id, camera_view)` grouping; (2) `allow_custom_training_methods` explicit opt-in; (3) external `dots_import` without matching registered ONNX model is **research/offline-only** (`external_dots_not_shippable` blocks shipping-bundle promotion); (4) Slice 1 split cleanly into **1A + 1B**.
- **Delivered as 4 vertical end-to-end checkpoints (each bounded and testable):**
  - **Slice 1A — Core E2E custom exercise loop to Testing (MCP 63 → 65) — IMPLEMENTED & VERIFIED 2026-12-30:** `GuardrailError` + `mcp.rs` `from_api` JSON preservation + nested `object` validator; `ExerciseProfile` + `exercises_save`, `signals_compute`, `cycle`/`hold`/`intervals` + generic cards + `profile.signals`/`<signal>.<stat>`, `reps_inspect` interval mode + `include_signals`/`include_labels`, string `exercise_id` through judging/`LiveSession`/Testing/`/ws/live`, dynamic `manifest.exercises`, live `rubric_code_faults`, `<run_dir>/rubrics_snapshot` + `profiles_snapshot`. Verified 2026-12-30 all green: clippy 0 warnings; `motions-core` 27 passed, `motions-inference --lib` 3 passed, `motions-workbench` 101 unit + 1 agentic_e2e + 9 api_integration + 4 autolabel + 1 calibration + 1 evidence + 1 labeling (skipping only the 2 pre-existing local `bundle/` smoke tests), `motions-cli` 34 unit + 3 CLI integration + 1 drivers + 14 MCP integration, `training` pytest 34 passed, `node --check ui/app.js` OK + static UI audit clean — see [`STATUS.md`](STATUS.md).
  - **Slice 1B — Consistency, tags, reference deviation & seeing-SHA guard (MCP 65 → 66) — IMPLEMENTED & VERIFIED 2026-12-30:** `tags` + `tag_fields` + `labels_tag` + AND-match filters; floored/view-aware `reference_rule` (cards, consensus, Testing) + `compare_reference`; Protocol P1 (`required_views` → masked `cant_tell`, `required_joints` gate, `label_quality`/`fault_yes_counts`/`direct_create_labels`, `distinct_models_for_consensus`, `agent:*` `label_create` → `proposed` vs human `accepted`, pilot-batch guide); Protocol P4 (pre-lock `pose_model_sha256` & `bundle_pose_model_mismatch` checks, `allow_mixed_pose_models`, `extract_dots` `pose_model_id` + `reextract_mismatched`).
  - **Slice 2 — Custom training methods, `output_spec`, parity probe & val/test discipline (MCP 66 → 69) — IMPLEMENTED & VERIFIED 2026-12-30:** canonical `JOINT_FAULT_NAMES` + `FaultOutputKind` + `OutputSpec` in `motions-core` + `Manifest.output_spec` + `NamedFaultScore` (`named_faults`), Protocol P2 (`parity_probe.json` via Python `onnxruntime`, verified by Rust `verify_bundle` `atol=1e-3, rtol=1e-2`, `parity_probe_ok`), Protocol P3 (`val` → `internal_train_holdout` → `single_train_person_no_holdout` selection with zero `test` fallback, `test_lock_fingerprint` + `test_eval_counts` budget default 10 + `acknowledge_test_reuse`, `runs_evaluate` `POST /api/jobs/evaluate-run` + `train_and_eval.py --eval-only-bundle`, `val` vs `test` UI), Protocol P5 (`methods.rs` `<data_dir>/methods/`, `py_compile` staging + atomic swap + `method_sha256` + `find_spec`, `methods_save`/`methods_list`/`GET /api/methods/{name}`, loopback-only + `allow_custom_training_methods` opt-in default `false`, trusted local execution not OS sandbox).
  - **Slice 3 — Plug-in seeing models (`joint_map`), research-only `dots_import` & Mission-Control flywheel (MCP 69 → 70) — IMPLEMENTED & VERIFIED 2026-12-30:** `DotTableHeader.source_joint_map` & `source_landmarks_sha256`, `models_register` `joint_map` (4 bridge anchors validated) + `source_keypoint_count`, decoder `K`-preservation & canonical remapping before `PersonTracker`; `dots_import` (`POST /api/jobs/import-dots`, CLI `motions dots import`, immutable `dots_raw/` sidecars, required `licence` with `commercial_ok: false` default, deterministic descriptor hash, research/offline-only `external_dots_not_shippable` guardrail); `metrics_by_tag` / `selected_per_tag` slices; Mission-Control supervisor UI (Step 3 landmarks import + `Research only`, Step 7 methods/`val`-vs-`test`/test-budget/script viewer/`Score by tag`, Testing `named_faults`, Settings `joint_map`).
- **Exit gates — ALL PASSED 2026-12-30:** Full per-slice gates in `ADR-035` passed (golden fixtures & repo `rubrics/` untouched; MCP-only custom `cycle` + `hold` → train → Testing in 1A; P1/P4/tags/`reference_rule` in 1B; parity probe, `output_spec`, `val`/test budget, and custom method opt-in in 2; 33-pt `joint_map`, research-only `dots_import`, and `metrics_by_tag` in 3; final suite: clippy 0 warnings, `motions-core` 32 passed, `motions-inference --lib` 6 passed, `motions-workbench` 114 unit + 14 `api_integration` + 1+4+1+1+1 integration (skipping only 2 pre-existing local `bundle/` smoke tests), `motions-cli` 37+4+1+16 passed, `training` pytest 52 passed, `node --check ui/app.js` OK + static UI audit clean (`all 70 tools`) — see [`STATUS.md`](STATUS.md)).

### Phase 10 — Honest GPU/accelerator verification, repair & cross-door device control (`ADR-036` items 1–8) *(ACCEPTED — items 1–8 IMPLEMENTED & VERIFIED 2026-12-31; item 9 DEFERRED)*
- **Goal:** the service detects the machine's NVIDIA/Apple accelerator independently of PyTorch, proves it can run a real f32 `MovementEncoder` self-test, repairs setup deliberately (auto CUDA channel, no silent downgrade), and shows one server `accelerator` status on every door; Step 7 training honors `device`.
- **Implemented checkpoints (2026-12-31):** (1–2) `python_env.rs` torch-independent detection (`nvidia-smi`/`sysctl`/`sw_vers`) + cached `train_and_eval.py --selftest` (`T=60,K=17`); (3) channel `auto`/`cu124…cu132` selection, CPU→CUDA uninstall+install repair, downgrade-ask (`allow_downgrade`), auto CPU-fallback `setup_warning`, Apple MPS repair; (4–5) `accelerator` on health/pipeline/python + `POST /api/environment/accelerator/check`, rendered by MCP `server_health`, CLI `--human`, TUI readiness, browser Settings (Try again/Fix); (6–7) train `device` pre-flight warn-vs-guardrail before test-lock, uniform `--device`+`PYTORCH_ENABLE_MPS_FALLBACK=1` (builtin & custom), `TrainingRunEntry.device`/`accelerator` + `run_device.json`; (8) browser setup parity (chosen `cuda`/`cuda_channel`/`recreate`/`allow_downgrade`, inline downgrade choice). MCP still **70** tools (extended, none added).
- **Item 9 DEFERRED (not done):** Rust ONNX Runtime GPU providers for Step 3/Testing and throughput tuning; revisit triggers in `ADR-036` unchanged.
- **Proof gate — VERIFIED 2026-12-31:** `ADR-036` exit gate passed on final combined code (detector/channel/repair/downgrade unit tests, pre-lock guardrail + uniform-argv tests, health/`fix` + Try-again tests, browser parity, Python self-test-failure test): workspace clippy `--all-targets -- -D warnings` **0 warnings**, `motions-core` **32**, `motions-inference --lib` **6**, `motions-workbench` **179** (lib 155, `api_integration` 16; only 2 pre-existing local `bundle/` smoke tests skipped), `motions-cli` **68**, pytest **61** — all 0 failed; headless Chromium CDP S1–S10 PASS (0 JS exceptions/console errors); independent audit closed (F1–F7). Physical NVIDIA/MPS hardware validation is the operator-side next step (dev host CPU-only; owner's Windows machine unreachable). See [`STATUS.md`](STATUS.md).

### Phase 11 — `v0.1.1` hotfix: fault-supervision integrity, calibration/split consistency & P3 full-train refit (`ADR-037`) *(ACCEPTED — IMPLEMENTED, VERIFIED & PUBLISHED as Latest release 2026-12-31)*
- **Goal:** eliminate the `v0.1.0-beta` upgrade failure that silently wiped all fault joint targets (`fault_f1 = 0`), guarantee labels/card views never drift from current split metadata, fail fast before training on broken joint-target mapping, and ensure internal-holdout selection still exports a model trained on 100% of `train`.
- **`v0.1.2` desktop launcher addendum (owner Windows post-`v0.1.1` report — engine healthy & training `run_0015` on CUDA, only embedded WebView2 window failed after ~20s and exited 101 via Tauri internal `Ready` panic):** manual window build (`create: false` + `catch_unwind`), fresh `data_directory` retry bypassing stale `EBWebView` profile locks, default-browser handoff with native dialog (engine left running), background-thread server start/restart + non-blocking splash (120s, never kills slow-starting child on timeout), panic/error log at `<data_dir>/desktop_launcher.log`. Engine code unchanged; bundles `v0.1.1` fault-supervision fix.
- **Scope:** (1) tri-state `RubricFault.target_joints` (`Option<Vec<String>>`, omitted stays omitted, explicit `[]` preserved) + `PUT /api/exercises/{id}` per-fault `target_joints` inheritance; (2) stop seeding `rubrics/*.json` into `<data_dir>` and non-destructively migrate/archive legacy `<data_dir>/rubrics/*.json` on startup and pre-snapshot (preserving `auto_label_enabled` and `rubric_version`, never overwriting Layer 1); (3) `label_calibrate(apply=true)` writes layered overrides into `<data_dir>/exercises/` (never `repo_root/rubrics/`); (4) pre-training `fault_supervision_guardrail` (runs before any model fit and any locked-test evaluation, opt-in overrides for intentional quality-only runs) surfaced in job `error`; (5) current `split` stamped on served `label_next_task`/`reps_list`/`reps_inspect` cards and `reps_list` `split` filter; (6) P3 full-train refit after internal-holdout selection with consistent exported-model promotion metrics and non-blocking `val=0` hint. MCP remains **70 tools**.
- **Compatibility:** existing labels, fault verdicts, and rep cards do **not** need re-labeling after upgrade; historical `runs/<run_id>/rubrics_snapshot/` folders stay frozen (train a new run to verify fault supervision recovery). Repo `rubrics/*.json` and golden fixtures stay unchanged.
- **Proof gate — pre-push VERIFIED 2026-12-31 (CI release run tracked in `STATUS.md`):** workspace clippy `-D warnings` clean on Rust 1.101.0; clean-copy **unskipped** `cargo test --workspace` exit 0 (**293 passed / 0 failed**, incl. both bundle smoke tests and golden fixtures untouched); `pytest training/tests` **73 passed** (12 new); end-to-end Python smoke proving broken `[]` snapshots fail pre-flight with 0 model fits / 0 test evals and healthy internal-holdout runs refit on 100% of `train` (`best_encoder.pt`/`references.json` from refit model). Publication gate — VERIFIED 2026-12-31: `v0.1.1` GitHub release published as Latest full release (commit `0083fb6`, run `52958423223` all 4 jobs success, non-draft/non-prerelease, unauthenticated `/releases/latest` → `v0.1.1`, all 11 packages + `SHA256SUMS.txt` verified against GitHub API SHA-256 digests; Windows owner-side upgrade & retrain steps in [`STATUS.md`](STATUS.md)).

## 6. Remaining Physical-World Gates

1. **Real Seeing-Model Shootout (Seeing Gate):** Provide ~150 frames of real lying-down side-view footage and run `motions-infer shootout` with Apache-2.0 pose ONNX files to lock `ADR-008`.
2. **Real Clinician Evaluation (Judging Gate):** Import clinician-scored recordings into the workbench, re-run `training/train_and_eval.py`, and adopt JEPA/MAE only if they beat simple baselines on strict person-level splits.
3. **Physical Mobile Benchmark (Device Gate):** Run `bundle/` on a real target device over a 20-minute session to verify heat, battery, and latency.
