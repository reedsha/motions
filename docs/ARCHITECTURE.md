# ARCHITECTURE.md — Technical Architecture & Data Contracts

This document defines how `motions` is structured, what each component owns, and the exact data contracts shared between Rust and Python. Rules live in [`AGENTS.md`](../AGENTS.md); design choices live in [`docs/DECISIONS.md`](DECISIONS.md).

---

## High-Level Pipeline

```mermaid
flowchart LR
    V["Video / Webcam<br/>(stays local)"] --> INF["motions-inference (Rust)<br/>Person Detector + Pose ONNX<br/>+ ffmpeg frame reader"]
    INF --> DT["Dot Table<br/>(per video, checksummed)"]
    DT --> BR["motions-core (Rust Bridge)<br/>Tracker, Clock-Time Resampler,<br/>Safe Normalizer, 'Not Sure' Rules"]
    BR --> PY["training/ (minimal Python)<br/>via motions-py (PyO3)"]
    PY --> EXP["Export Bundle<br/>movement_encoder.onnx + manifest.json"]
    EXP --> LIVE["motions-inference (Rust)<br/>Live Judging (10 Hz)"]
    BR --> LIVE
    LIVE --> UI["motions-workbench + ui/<br/>(and future Product App)"]
```

- **Rust** runs on both the hot path (video → pose → bridge → live judging) and the workbench server.
- **Python** runs only offline inside `training/` and calls the **same compiled Rust bridge** via `motions-py`.

---

## Crate & Folder Responsibilities

| Path | Language | Responsibility |
|---|---|---|
| `crates/motions-core` | Pure Rust | Zero heavy OS or ML dependencies (portable to mobile, desktop, and Python). Owns skeleton definitions (26-pt Halpe, 17-pt COCO), person tracker, clock-time resampler, gravity-preserving body-size normalizer, missing-dot flags, deterministic `"not sure"` checks, display joint angles, simple angle-rule baseline, offline rep finder + keyframe picker + rep metrics (`reps.rs`), `manifest.json` types (including optional `LabelSummary`), and strict person-level split checks. |
| `crates/motions-inference` | Rust | Runs ONNX models via ONNX Runtime (`ort` crate). Provides a pluggable `PoseBackend` trait for both **2-stage top-down** models (detector + RTMPose, reusing a padded crop box on intermediate frames to skip the detector for speed) and **1-stage** models (e.g., YOLO-pose, MoveNet). `OneStageOnnxPoseBackend` accepts NHWC `[1, H, W, 3]` inputs (`i32`, `u8`, `f32`) in addition to NCHW `f32`, and `inspect_onnx_input_size` detects static 4D input shapes from ONNX graphs. Also provides `JudgingBackend` for `movement_encoder.onnx`, video frame decoding via `ffmpeg`, and fast dot-table reading/writing. |
| `crates/motions-workbench` | Rust | Runs ONNX/HTTP/WebSocket/MCP server logic (`axum`) — single owner of all project data. Hosts `autostart`, `client`, `mcp`, `mcp_install`, `path_install`, `service`, `updater` (pure-Rust GitHub Releases notifier + fail-closed SHA-256-verified updater), and `embedded` (compile-time embedded `ui/`, `rubrics/*.json`, and `training/*.py` + `requirements.txt` via `build.rs`, serving disk `ui/` in checkouts and embedded UI standalone, materializing rubrics once without overwriting edits). The `motions-workbench` binary is used by the `motions-lab` desktop app and never modifies `PATH` (`no_auto_path: true`). Keeps the local project index (videos with optional dataset/licence/camera-view tags and `reps_proposed` tracking, person IDs, splits + `test_split_locked`, dot tables, Label v2 with provenance/`resolved_by`/status/gold reference, models, settings, versioned training `runs[]` + `active_run_id`), exposes **Streamable HTTP MCP** (`/mcp`, sharing the exact **58 tools**, onboarding instructions, and 3 guided prompts with loopback `Origin` checks and `Mcp-Session-Id`), isolated Testing sandbox import/eval endpoints (`/api/testing/videos/import`, `/api/testing/videos/{id}/evaluate`), update endpoints (`/api/updates/status|check|apply|prefs`), environment readiness diagnostics in `GET /api/health` (`ffmpeg`, cross-platform Python venv, HTTP MCP URL, `ui_source`, `motions_cli_available`, `default_mcp_transport`, `server_kind`), AI agent MCP registration (`/api/mcp/clients|install|uninstall`, defaulting to HTTP when served by the desktop app), login auto-start service controls (`/api/service/*`), and `PATH` management (`/api/path/*`). |
| `crates/motions-cli` | Rust | **Single self-contained `motions` executable** (depends on `motions-workbench`, `motions-core`, `motions-inference`, `ratatui`, `crossterm`, re-exporting shared modules): bare `motions` in an interactive TTY (or `motions tui [--tab ...]`, alias `dashboard`) launches the 7-tab dark burnt-amber terminal workstation with half-block embedded `logo.png` art, `/` Command Palette, shared action registry, top-bar `↑ vX.Y.Z (U)` update pill + `U` updater (`C` check on System), and live bottom `CLI:` command previews (non-TTY exits `2` with help). Also provides 100% one-command parity JSON-stdout CLI (exit codes `0`/`1`/`2`/`3`, `X-Motions-Actor` header, 120s HTTP timeout, global `--human` readable tables), `motions update [check|install|prefs]`, folded `motions-infer` tools (`shootout`, `bundle bench`, `stress-test`), `motions testing list|import|extract|delete|eval`, `server.json` auto-discovery + `stderr` version-mismatch notices, `motions server status|start|stop|restart` (graceful `POST /api/shutdown` lifecycle), `motions serve` (runs the full server + embedded UI in-process, writing `<data_dir>/server.json`), smart `motions ui` (alias `open`), universal loopback auto-start on HTTP commands (global `--no-autostart`), `motions mcp` (stdio **58-tool** MCP + `config|status|install|uninstall` for 8 AI agents), `motions service status|install|uninstall`, and `motions path status|install|uninstall`. |
| `desktop/` | Rust (Tauri v2) | Standalone **`motions-lab`** desktop launcher (outside the root Cargo `[workspace]`, identifier `org.motions.lab`, reserving plain `motions` for the future consumer/B2B app per `ADR-021`) bundling `motions-workbench` (UI + Streamable HTTP `/mcp` only, `prepare-sidecars.sh` & `prepare-sidecars.ps1`, no loose `resources` folder) and generated app icons (`desktop/icons/` built from `assets/brand/app_icon.jpeg`). Does **not** bundle or modify `PATH` for the standalone `motions` CLI (`ADR-022`). Passes `MOTIONS_DESKTOP_APP_BIN` & `MOTIONS_DESKTOP_APP_VERSION` to the spawned server for update detection (`ADR-024`), auto-starts or reuses `motions-workbench` using the shared writable `org.motions.lab` data dir, leaves the engine running when jobs/MCP sessions are active, and builds Linux/macOS/Windows installers + separate single-binary CLI archives via `.github/workflows/release.yml`. |
| `scripts/` | Bash / PowerShell | Standalone download/source installers (`scripts/install.sh`, `scripts/install.ps1`) that place the single self-contained `motions` binary (+ any non-zero Windows `.dll`s) in the per-user bin dir (`~/.local/bin` or `%LOCALAPPDATA%\motions\bin`) and run `motions path install --force`. |
| `crates/motions-py` | Rust + PyO3 | Thin wrapper exposing `motions-core` bridge, split-check, and rep-finding (`find_reps`, `pick_keyframes`, `compute_rep_metrics`) functions directly to Python scripts so training uses the exact same math as the app. |
| `rubrics/` | JSON | Versioned per-exercise checklists (`squat.json`, `glute_bridge.json`, `bird_dog.json`, `1.0.0`) separating code-checked faults (angle/tempo thresholds) from LLM-judged faults, with `auto_label_enabled` flags controlled by calibration. |
| `ui/` | HTML/CSS/JS | Offline, zero-CDN **dark-only** `#8B4000` burnt-amber desktop workstation shell (warm obsidian surfaces; collapsible `224px` ↔ `56px` sidebar with resized transparent brand mark + browser favicons in `ui/assets/`; self-hosted `IBM Plex Sans` + `IBM Plex Mono`) across **3 top-level views**: **Testing** (`#testing`, `Alt+1` — human evaluation view with isolated clip uploads, Angle Rules starter, and trained ONNX default), **Training** (`#training`, `Alt+2` — **Step Workspace** per ADR-016: grouped 8-step left spine with separate `Next` pipeline-position tag and `Manual` takeover tags, full-width docked step pane with pinned header job controls, `Ask AI agent` MCP prompt handoff, and per-step `Do this step myself` takeover replacing global Manual Mode; Step 6 embeds rep review, human-verdict dispute resolution, batch auto-label, manual clip scoring, and Calibration drawer; drawers for **Activity**, **Agent Tools**, and **Calibration**), and **Settings** (`#settings`, `Alt+3` — single-category tabs starting on **AI Agents & System**, form tabs read-only until **Manual Edit**, including `consensus_min_votes` and `label_lease_secs`). Signature-gated DOM updates preserve typed inputs and video playback during live agent/job events. |
| `training/` | Python (PyTorch) | Minimal offline scripts only: dataset loader reading Rust-exported dot tables + calling `motions-py`, Label v2 filtering (`accepted`/`gold` only, test-split gold preference, rubric fault mapping respecting `auto_label_enabled`), supervised sequence baseline, JEPA (SIGReg) / MAE trainer, 3-way evaluation script, and ONNX + `manifest.json` exporter (recording `label_summary`). |
| `fixtures/` | JSON | Shared golden test files: 7 bridge fixtures, `splits_golden.json`, and `reps_golden.json` verified identically by Rust and Python. |

---

## Core Data Contracts (Locked in `motions-core` Phase 1)

These schemas are implemented in `crates/motions-core/src/types.rs` and locked by the shared golden JSON test suite in `fixtures/`.

### 1. Dot Table (one file per video)
- **Header metadata (`DotTableHeader`):**
  - `video_id`, `person_id` (required for split enforcement), `source_fps`, `width`, `height`, `duration_ms`
  - `skeleton_id` (`halpe_26` or `coco_17`), `joint_names[]`, `coordinate_space` (`pixels` or `normalized01`; `+x` right, `+y` down)
  - `pose_model_id`, `pose_model_version`, `pose_model_sha256` (64-char lowercase hex)
  - `detector_model_id`, `detector_model_sha256` (optional; both set together for 2-stage models or both `null` for 1-stage models)
- **Per-frame rows (`DotTableFrame`):**
  - `frame_index`, `timestamp_ms` (wall-clock/media timestamp, non-decreasing, never assumed fixed 30 fps)
  - `person_bbox`: optional `{ x1, y1, x2, y2, score }` (tracked patient box)
  - `keypoints`: array of `K` items `{ x, y, score }` in the header's `coordinate_space`

### 2. Bridge Output Window (`BridgeWindow`, input to Judging Model)
- **Window config (`WindowConfig` default):** `duration_ms: 5000`, `num_steps: 60`, `sample_rate_hz: 12.0`, `step_stride_ms: 100`.
- **Coordinate convention:** `+x` right, `+y` down; gravity/horizon orientation is preserved (spine is never rotated straight up).
- **Tensors / arrays:**
  - `bridge_version`, `skeleton_id`, `end_timestamp_ms`, `window_config`
  - `coords`: `[T][K][2]` — centered on pelvis (deterministic fallback: Halpe `hip` → hip midpoint → single hip → shoulder midpoint → knee midpoint → mean core joints), scaled by `scale_px` (median of multi-bone anatomical estimates with `scale_floor_px` safety floor so bending forward toward the camera never divides by ~0).
  - `visibility`: `[T][K]` — `1.0` for visible interpolated joints, `0.0` for missing or low-confidence joints.
  - `torso_angle_rad`: `[T]` — explicit torso orientation relative to vertical (`0.0` = upright, `±π/2` = lying horizontal).
  - `torso_angle_valid`: `[T]` — boolean flag indicating whether valid shoulder/hip anchors produced `torso_angle_rad[t]`.
  - `scale_px`: scalar body-size estimate actually applied (`>= scale_floor_px`).
  - `raw_scale_px`: raw median multi-bone estimate before applying the safety floor.
  - `not_sure_reasons[]`: deterministic enum flags (`low_confidence`, `clipped_edge`, `person_too_small`, `camera_tilted`, `large_jump`, `insufficient_history`). When non-empty, judging must suppress scores and rep increments.

### 3. Shipping Bundle (`bundle/manifest.json` + `.onnx` files)
- Implemented in `training/export_bundle.py` and verified by `motions-infer verify-bundle`.
- `bundle/movement_encoder.onnx` tensor contract (opset 17):
  - **Inputs:** `coords` (`f32 [1, T, K, 2]`), `visibility` (`f32 [1, T, K]`), `torso_angle` (`f32 [1, T]`).
  - **Outputs:** `embedding` (`f32 [1, D]`, L2-normalized), `phase_logits` (`f32 [1, 4]`), `quality_logit` (`f32 [1, 1]`), `joint_fault_logits` (`f32 [1, 12]`).
- Pose ONNX model: either downloaded from the workbench catalog or a user-supplied real Apache-2.0 `.onnx` file passed via `--pose-model` to `training/export_bundle.py`, copied into `bundle/`, and SHA-256 checksummed in `manifest.json` (`pose_dummy.onnx` placeholder removed).
  - Downloadable catalog entries (`GET /api/models/catalog`): `movenet_lightning` (MoveNet SinglePose Lightning v4, `coco17`, `MoveNet17`, Apache-2.0, ~9.4 MB, NHWC `[1, 192, 192, 3]`) and `movenet_thunder` (MoveNet SinglePose Thunder v4, `coco17`, `MoveNet17`, Apache-2.0, ~25.1 MB, NHWC `[1, 256, 256, 3]`). Both are SHA-256 verified on download.
  - The judging model (JEPA / `movement_encoder.onnx`) is **not** downloaded; it is tiny, consumes only body-dot coordinates, and is trained from scratch locally in `training/`.
- `bundle/references.json`: per-exercise L2-normalized reference centroids (`ADR-010`).
- **Rule #8 invariant:** Both `AngleRuleEvaluator` and `OnnxJudgingBackend` suppress `quality_score`, `phase`, `joint_feedback`, and rep increments whenever `not_sure_reasons` is non-empty.

### 4. Local Workbench API (`crates/motions-workbench`, `127.0.0.1` only)
- **System, MCP & Settings:** `POST/GET/DELETE /mcp` (Streamable HTTP MCP `2025-03-26` with loopback `Origin` check, `Mcp-Session-Id`, **58 tools**, onboarding instructions, and 3 guided prompts), `GET /api/updates/status` + `POST /api/updates/check` + `POST /api/updates/apply` + `PUT /api/updates/prefs` (GitHub Releases notifier & fail-closed SHA-256-verified updater), `GET /api/health` (includes `bundle_info`, `test_split_locked`, `active_pose_model_id`, `active_run_id`, `counts` including `runs`, names-only `configured_api_key_envs`, and `environment` readiness for `ffmpeg`/Python/HTTP MCP URL/`motions_cli_available`/`default_mcp_transport`/`server_kind`), `GET /api/mcp/config` (resolved `motions` binary path, `cli_available`, `default_transport`, stdio + HTTP `mcpServers` snippets, and `motions mcp install` CLI command), `GET /api/mcp/clients` + `POST /api/mcp/install` + `POST /api/mcp/uninstall` (cross-platform 8-agent auto-detection & safe config registration with `.motions.bak` backups; defaults to `http` on desktop and returns `400` if `stdio` is requested without the standalone CLI installed), `GET /api/service/status` + `POST /api/service/install` + `POST /api/service/uninstall` (per-user login auto-start), `GET /api/path/status` + `POST /api/path/install` + `POST /api/path/uninstall` (per-user CLI `PATH` management for the standalone CLI; `GET /api/health` reports `environment.motions_cli_on_path`, `environment.motions_cli_available`, `environment.motions_cli_in_current_path`, and `environment.motions_cli_path`), `GET /api/index`, `GET /api/benchmark`, `GET /api/runs` (newest-first paginated training run history with `active_run_id`), `GET/DELETE /api/runs/{id}` (full run detail + `benchmark_report.json`; delete refuses active champion with `409`), `POST /api/runs/{id}/promote` (verifies snapshot bundle, syncs to live `bundle/` + `training/artifacts/`, and reloads Testing), `GET /api/bundle/verify` (optional `?dir=...`), `POST /api/bundle/load`, `GET/PUT /api/settings`, `POST /api/settings/reset` (persisted in `workbench_data/project_index.json` and wired into `BridgeConfig`, `TrackerConfig`, split defaults, and training epochs; default `default_judging_engine` is `"onnx"`).
- **Videos, Testing Clips & Splits:** `GET /api/videos` (filtered/paginated training dataset), `POST /api/videos/import` (with optional `camera_view`/`dataset`/`licence`/`commercial_ok`), `POST /api/datasets/import` (file manifest or inline manifest), `POST /api/videos/upload`, `PATCH/DELETE /api/videos/{id}` (respects `test_split_locked`), `GET /api/videos/{id}/stream`, `GET /api/videos/{id}/dots`, `GET /api/videos/{id}/dots/summary`, `POST /api/splits/auto`, `POST /api/splits/lock`. Quick clips added in **Testing** use isolated sandbox endpoints (`GET /api/testing/videos`, `POST /api/testing/videos/import`, `POST /api/testing/videos/upload`, `DELETE /api/testing/videos/{id}`, `GET /api/testing/videos/{id}/stream`, `GET /api/testing/videos/{id}/dots`, `POST /api/testing/videos/{id}/extract`, `POST /api/testing/videos/{id}/evaluate` — no silent ONNX fallback when no bundle is loaded) stored under `testing_videos/` + `testing_dots/` and `ProjectIndex.testing_videos`, so Testing clips never enter Training, splits, labeling, or model training.
- **Labels, Rubrics & Models:** `GET/POST /api/labels` (optional filters, `include_submissions`, pagination), `DELETE /api/labels/{id}`, `POST /api/labels/{id}/resolve` (records `source: "agent"` for `agent:*` actors or `"human"` otherwise, plus `resolved_by`), `GET /api/label-tasks/next` (requires non-empty `model`; returns honest consensus diagnostics when empty and emits live lease events on `/ws/activity`), `GET /api/label-tasks/summary` (includes active unexpired `active_leases[]`), `POST /api/label-tasks/{rep_id}/submit`, `POST /api/label-tasks/{rep_id}/release`, `GET /api/label-tasks/{rep_id}/files/{name}` (optional `?format=jpeg` on PNG cards), `GET /api/rubrics`, `GET /api/rubrics/{ex}`, `PATCH /api/rubrics/{ex}/faults/{id}`, `GET /api/models` (optional `?with_active=true`), `POST /api/models/register` (SHA-256 verified; accepts optional 4D `input_size` or auto-detects from ONNX), `GET /api/models/catalog` (2 Apache-2.0 MoveNet entries), `POST /api/models/download` (allowlisted catalog IDs only; skips network re-download if already SHA-verified on disk; `ureq` + `rustls` stream, SHA-256 verification, `.part` atomic rename, progress on `/ws/jobs/{id}`), `PUT /api/models/active` (persists `active_pose_model_id`).
- **Jobs, Activity & Live Eval:** `GET /api/jobs` (newest-first, optional `status`/`kind`/`limit`/`offset`/`max_logs`), `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `POST /api/jobs/extract`, `POST /api/jobs/reps`, `POST /api/jobs/autolabel`, `POST /api/jobs/train`, `GET /ws/jobs/{id}`, `GET /ws/activity` (streams initial `snapshot` of active/latest jobs + active leases, live `activity` entries with `step_id`/`rep_id`/`summary`/`is_read`, live `leases` snapshots, and `job` events tagged with `kind` + `step_id`), `POST /api/evaluate/frame`, `GET /ws/live`. With `engine == "onnx"`, missing trained bundle causes **no silent fallback** to `AngleRuleEvaluator`: `POST /api/evaluate/frame` returns `400` and `/ws/live` returns `LiveErrorMessage`.
- **Static UI:** Serves offline, zero-CDN `ui/` as a **dark-only** `#8B4000` burnt-amber desktop workstation shell on warm obsidian surfaces (no light/dark toggle; self-hosted `IBM Plex Sans` + `IBM Plex Mono`; collapsible sidebar `224px` ↔ `56px` via `#btnToggleSidebar` / `Ctrl+B` / `Cmd+B`, persisted in `localStorage`) across **3 top-level views**: **Testing** (`#testing`, `Alt+1`), **Training** (`#training`, `Alt+2` — grouped 8-step Step Workspace calling the exact existing HTTP APIs above directly or handing prompts to MCP agents; per-step takeover state `state.stepTakeover` unlocks inline `PATCH/DELETE /api/videos/{id}` edits and manual label overrides for one step; Step 6 filter counts derive from displayed browser items; `#labeling` and `#training/labeling` route to Step 6 and `#training/<stepId>` deep-links any step), and **Settings** (`#settings`, `Alt+3`). Testing evaluates with the trained ONNX model by default, renders **Trained Model Bundle** metadata from `bundle_info`, and shows an explicit missing-bundle gate when none is loaded (plus Angle Rules baseline action). Settings `#pref-models` provides `#activeModelSelect`, installed models with `Active` badge / `Use` switch, downloadable models with inline progress, and local custom ONNX registration.

---

## Performance & Target-Device Notes

- **Skip the person detector on most frames:** For 2-stage top-down models like RTMPose, crop the next frame around last frame's skeleton plus padding, and re-run the person detector only every ~15–30 frames or when confidence drops.
- **Tunable pose rate:** Run pose at 15–20 fps on mid-range mobile devices and interpolate drawn skeleton lines smoothly to 30/60 fps on screen to reduce heat and battery drain.
- **Early hardware check:** Before investing heavily in training, export a tiny untrained dummy ONNX model with the target input/output shapes and benchmark its speed and fallback behavior (CPU vs. GPU/NPU) on a real target device.
- **Strict Rust hot path:** All frame decoding, cropping, normalization, windowing, and live inference stay in Rust with zero Python needed at runtime.

---

## Data Sources, Labels & Camera Strategy

- **Data sources & Day-1 licence audit (completed 2026-12-27):**
  - **Local footage:** none inside `motions/` yet — ready for user import in Phase 2/3.
  - **MobiPhysio:** 3,686 raw RGB clips, 9 ROM exercises, 58 participants; paper/open data published under CC BY 4.0, but commercial use requires participant-consent/privacy review. Some derivative repos carry CC BY-NC restrictions.
  - **Rehab-Pile:** Skeleton sequences only (no raw RGB video); aggregates multiple public datasets including CC-BY-NC-SA sources.
  - **KERAAL:** Raw RGB + skeletons, **CC-BY-NC-SA** — blocked for commercial training without separate written permission.
  - **Pose-weight licences:**
    - **RTMO** (1-stage, 17-pt COCO) — **Apache-2.0** (commercially clean candidate).
    - **MoveNet** (1-stage, 17-pt) — **Apache-2.0** (commercially clean candidate).
    - **RTMPose pure-COCO** (2-stage, 17-pt) — **Apache-2.0** (verify individual weight provenance).
    - **RTMPose `body7`/`body8`/`halpe26`** — cocktail includes AIC/MPII; flag as **research/shootout-only** until commercially clean weights are verified.
    - **YOLOv8/11-pose** — **AGPL-3.0** (blocked for closed-source commercial shipping without a paid Ultralytics Enterprise License).
- **Label plan:**

  | Purpose | What Is Labelled | Rough Size |
  |---|---|---|
  | Exercise ID | One exercise tag per video file | Every recording |
  | Rep boundaries | Where reps start and end | A few dozen clips |
  | Form quality & errors | Good vs. off, and which body part | A few hundred clinician-scored reps (concentrated on **2–3 diverse starter exercises** first) |
  | Seeing-model comparison | Dots labelled on our chosen skeleton, grouped as **short continuous mini-clips** (e.g., 10 × 15 frames) | ~150 frames total (catches flicker and left/right limb swapping) |

- **Camera-angle plan:**
  - Fixed camera position per exercise, with the app checking and warning when the angle drifts (using skeleton geometry + device tilt sensors such as accelerometer/gyroscope when available).
  - Measure view sensitivity by recording the same session from two angles.
  - Train with multi-view footage so the judging model learns view robustness.

---

## Workbench vs. Product App & Rollout

- **Workbench (first build target — local research tool):**
  - *Training (8-step Step Workspace):* agent-led by default with **Auto-follow on/off** — 1 Seeing Model (catalog download / active switch / custom ONNX under takeover), 2 Videos (file upload & local path import with person/exercise/camera/licence tags, live preview + clip table; inline record edits under takeover), 3 Body Dots (live job progress, per-clip extract/redo, skeleton overlay preview + dot-table confidence summary), 4 Splits (proportional allocation bar, ratios/seed, people-level isolation table, guarded Test lock; per-clip overrides under takeover), 5 Rep Cards (scope/keyframes generation & gallery with one-click jump to review), 6 Labels (embedded filmstrip + evidence detail, human-verdict dispute resolution without lock, MCP agent labeling prompt or batch `autolabel` bar, calibration run, and manual clip scorer via `Mark Clip` or takeover), 7 Train (readiness gates, epochs/force_promote, 3-way benchmark table, champion/challenger run history & promote), and 8 Bundle (status, structured `bundle/verify` report, `bundle/load`, rollback shortcuts, and `Open Testing` handoff).
  - *Testing page:* dedicated to evaluating movement with the trained ONNX model by default; displays **Trained Model Bundle** metadata, gates with a missing-bundle message when none is loaded, and shows skeleton overlay, phase, reps, score with `"not sure"` state, and per-joint highlights.
  - *Measurement note:* the Testing page is for visual inspection and quick scoring; formal metrics live in repeatable evaluation scripts.
- **Product app (separate repo later):**
  - Shares only the exported `.onnx` bundle, `manifest.json`, and `motions-core` bridge math.
  - Handles capture, on-device inference, display angles, non-video telemetry, storage, and sync.
- **4-stage rollout:**
  1. Background shadow mode (no visible change).
  2. Switch rep counting over.
  3. Show form score labelled `"not for clinical decisions"`.
  4. Make it the default only after clinical validation.

---

## Accepted Technical Risks

- **2D dot ceiling:** 2D points cannot directly see subtle depth issues like lumbar arching. The seeing model sets the ceiling.
- **Lying-down side views:** Upright-trained pose models often swap left/right limbs when a person lies flat from the side.
- **`"Surprise"` ≠ clinical bad form:** In self-supervised models, unusualness rises with slow speed, body shape, camera angle, and detector wobble — and drops if common patient mistakes appear often in unlabeled data. Validate against clinicians before trusting it.
- **Small-data risk:** With limited video, a small supervised model may beat JEPA.
- **Silent JEPA collapse:** Mitigated with the simpler SIGReg recipe and strict comparisons against baselines.
- **Dataset licences:** Pretrained weights and public datasets can restrict commercial use even when code is Apache-2.0 or MIT.
