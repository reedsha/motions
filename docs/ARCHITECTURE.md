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
| `crates/motions-inference` | Rust | Runs ONNX models via ONNX Runtime (`ort` crate). Provides a pluggable `PoseBackend` trait for both **2-stage top-down** models (detector + RTMPose, reusing a padded crop box on intermediate frames to skip the detector for speed) and **1-stage** models (e.g., YOLO-pose, MoveNet). `OneStageOnnxPoseBackend` accepts NHWC `[1, H, W, 3]` inputs (`i32`, `u8`, `f32`) in addition to NCHW `f32`. Also provides `JudgingBackend` for `movement_encoder.onnx`, video frame decoding via `ffmpeg`, and fast dot-table reading/writing. |
| `crates/motions-workbench` | Rust | Local-only HTTP/WebSocket server (`axum`) — single owner of all project data. Keeps the local project index (videos with optional dataset/licence/camera-view tags, person IDs, splits + `test_split_locked`, dot tables, Label v2 with provenance/status/gold reference, models, settings), serves verified Apache-2.0 MoveNet downloads, builds deterministic rep evidence task cards (`evidence.rs`: `grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`, `task.json`), loads versioned exercise rubrics (`rubrics.rs`), runs the leased label queue + strict answer checker + consensus (`labeling.rs`), runs the provider-agnostic batch auto-labeler (`autolabel.rs`: `openai_compat` & `gemini`), calibrates per fault against expert gold labels (`calibration.rs`), logs every non-GET `/api/*` call to `workbench_data/agent_log.jsonl`, runs background jobs, and serves `ui/`. `default_judging_engine` defaults to `"onnx"` with zero silent fallback to `AngleRuleEvaluator`. |
| `crates/motions-cli` | Rust | Thin HTTP client binary `motions` (JSON stdout, exit codes `0`/`1`/`2`/`3`, `X-Motions-Actor` header) covering the entire pipeline plus `motions mcp` (newline-delimited JSON-RPC 2.0 stdio MCP server exposing 27 tools, with `label_next_task` returning `grid.png`, `chart.png`, and `reference.png` as base64 image blocks). |
| `crates/motions-py` | Rust + PyO3 | Thin wrapper exposing `motions-core` bridge, split-check, and rep-finding (`find_reps`, `pick_keyframes`, `compute_rep_metrics`) functions directly to Python scripts so training uses the exact same math as the app. |
| `rubrics/` | JSON | Versioned per-exercise checklists (`squat.json`, `glute_bridge.json`, `bird_dog.json`, `1.0.0`) separating code-checked faults (angle/tempo thresholds) from LLM-judged faults, with `auto_label_enabled` flags controlled by calibration. |
| `ui/` | HTML/CSS/JS | Offline, zero-CDN **dark-only** `#8B4000` burnt-amber desktop workstation shell (warm obsidian surfaces; collapsible `224px` ↔ `56px` sidebar; self-hosted `IBM Plex Sans` + `IBM Plex Mono`) across 4 views: **Testing** (`#testing`, `Alt+1` — human evaluation view, unchanged), **Training › Pipeline** (`#training`, `Alt+2` — Agent-Operated Mode monitor with live 8-step status and Agent Activity Feed + Manual Override unlock), **Training › Labeling** (`#labeling`, `Alt+3` — Read-Only Label & Calibration Monitor with queue summary strip, task-card evidence browser, dispute resolution under Manual Override, and calibration table), and **Settings** (`#settings`, `Alt+4` — read-only by default with Manual Edit unlock, including `consensus_min_votes` and `label_lease_secs`). |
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
- **System & Settings:** `GET /api/health` (includes `bundle_info`: `LoadedBundleInfo` or `null`), `GET /api/index`, `GET /api/benchmark`, `GET /api/bundle/verify`, `POST /api/bundle/load`, `GET/PUT /api/settings`, `POST /api/settings/reset` (persisted in `workbench_data/project_index.json` and wired into `BridgeConfig`, `TrackerConfig`, split defaults, and training epochs; default `default_judging_engine` is `"onnx"`).
- **Videos & Splits:** `POST /api/videos/import`, `POST /api/videos/upload`, `PATCH /api/videos/{id}`, `GET /api/videos/{id}/stream`, `GET /api/videos/{id}/dots`, `POST /api/splits/auto`.
- **Labels & Models:** `GET/POST /api/labels`, `DELETE /api/labels/{id}`, `GET /api/models`, `POST /api/models/register` (SHA-256 verified), `GET /api/models/catalog` (2 Apache-2.0 MoveNet entries), `POST /api/models/download` (allowlisted catalog IDs only; `ureq` + `rustls` stream, SHA-256 verification, `.part` atomic rename, progress on `/ws/jobs/{id}`), `PUT /api/models/active` (persists `active_pose_model_id`).
- **Jobs & Live Eval:** `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/extract`, `POST /api/jobs/train`, `GET /ws/jobs/{id}`, `POST /api/evaluate/frame`, `GET /ws/live`. With `engine == "onnx"`, missing trained bundle causes **no silent fallback** to `AngleRuleEvaluator`: `POST /api/evaluate/frame` returns `400` and `/ws/live` returns `LiveErrorMessage`.
- **Static UI:** Serves offline, zero-CDN `ui/` as a **dark-only** `#8B4000` burnt-amber desktop workstation shell on warm obsidian surfaces (no light/dark toggle; self-hosted `IBM Plex Sans` + `IBM Plex Mono`; collapsible sidebar `224px` ↔ `56px` via `#btnToggleSidebar` / `Ctrl+B` / `Cmd+B`, persisted in `localStorage`) with docked split panes across 4 views: **Testing** (`#testing`, `Alt+1`), **Training › Pipeline** (`#training`, `Alt+2`), **Training › Labeling** (`#labeling` / `#training/labeling`, `Alt+3`), and **Settings** (`#settings`, `Alt+4`). Testing evaluates with the trained ONNX model by default, renders **Trained Model Bundle** metadata from `bundle_info`, and shows an explicit missing-bundle gate when none is loaded. Settings `#pref-models` provides `#activeModelSelect`, installed models with `Active` badge / `Use` switch, downloadable models with inline progress, and local custom ONNX registration; Training Step 1 mirrors the active-model switcher when >1 model is installed.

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
  - *Training › Pipeline:* import local videos (never uploaded), choose/download a seeing model, extract dot tables, run and monitor judging-model training, then jump to **Open Labeling** (Step 4) or **Test Trained Model** (Step 5).
  - *Training › Labeling:* nested sub-view with clip player, timeline scrubber, skeleton overlay (when dots are extracted), and fast rep-clip **Clinician Rep Scoring**.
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
