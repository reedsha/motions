//! Built-in, single-source operating manual for `motions-lab`.
//!
//! Shared identically across:
//! - MCP Resources (`motions://guide/*`) and the `motions_guide` tool
//! - HTTP API (`GET /api/guide`, `GET /api/guide/{topic}`)
//! - CLI (`motions guide [topic] [--human]`)
//! - TUI (`g` shortcut & `/` Command Palette viewer)
//! - Browser / Desktop UI (**Agent Tools › Built-In Manual**)

use serde::Serialize;
use serde_json::{Value, json};

/// One concise topic inside the built-in `motions-lab` manual.
#[derive(Debug, Clone, Serialize)]
pub struct GuideTopic {
    pub id: &'static str,
    pub title: &'static str,
    pub uri: &'static str,
    pub summary: &'static str,
    pub markdown: &'static str,
}

const TOPICS: &[GuideTopic] = &[
    GuideTopic {
        id: "overview",
        title: "Overview & Core Rules",
        uri: "motions://guide/overview",
        summary: "What motions-lab is, the 2-model split, 8-step pipeline, and non-negotiable guardrails.",
        markdown: "\
# motions-lab — Overview & Core Rules

`motions-lab` is a private, local-only physiotherapy and Pilates movement-evaluation workbench. **Videos never leave the device.** (The plain `motions` name is reserved for the future consumer/B2B product app; Rust crates and the standalone CLI keep the short `motions` name.)

## Two-Model Architecture
1. **Seeing model (pose ONNX):** Runs per video frame to turn pixels into body-dot coordinates (e.g., `movenet_thunder` or `movenet_lightning`, COCO 17-point, Apache-2.0).
2. **Rust Bridge (`motions-core`):** Cleans, clock-time resamples, gravity-preservingly normalizes body dots, and enforces deterministic `\"not sure\"` checks (`low_confidence`, `clipped_edge`, `person_too_small`, `camera_tilted`, `large_jump`, `insufficient_history`). Training and the live app run the **exact same compiled Rust math** via `motions_py`.
3. **Judging model (`movement_encoder.onnx`):** Small skeleton-space model trained locally on accepted/gold rep labels. Never sees raw video pixels.

## 8-Step Training Pipeline
1. **Seeing Model** — Download a verified catalog pose model (`movenet_thunder` / `movenet_lightning`) or register a local `.onnx` via `models_register`. Pose models with non-canonical keypoint layouts (such as a 33-point model producing canonical `coco17`) can declare `joint_map` (canonical joint name → source index) and `source_keypoint_count` at registration.
2. **Videos** — Import local clips (with `person_id`, `exercise_id`, `licence`, `commercial_ok`).
3. **Body Dots** — Extract checksummed dot tables using the active seeing model (`extract_dots`). External landmarks (e.g. from an external landmark tool) can instead be imported for offline research via `dots_import`, which writes canonical pixel dot tables plus an immutable raw sidecar in `dots_raw/` (research-only: runs trained on unbacked external landmarks cannot promote into a shipping bundle).
4. **Person Splits** — Assign people (never random clips) to `train` / `val` / `test`.
5. **Rep Cards** — Detect reps and generate evidence cards (`grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`). Beyond the three starter exercises, custom `cycle` or `hold` exercises can be defined via MCP `exercises_save` (saved under `<data_dir>/exercises/`, never overwriting repo `rubrics/`), with curves checked via `signals_compute` and cards built via `reps_propose`.
6. **Labels** — Score reps or segments against versioned exercise profiles/rubrics (starter defaults in `rubrics/<exercise>.json` plus project profiles in `<data_dir>/exercises/`) via MCP vision loop, batch auto-labeler, or human review. Use a 20–30 segment pilot pass checked against `label_summary` quality aggregates before mass labeling (see `motions_guide(topic=\"labeling\")`), and organize batches with `tags` filters and `labels_tag`. Any time range can also be inspected statelessly with `reps_inspect` (`video_id`, `start_ms`, `end_ms`) without building cards first.
7. **Train** — Benchmark Angle Rules vs. Supervised TCN vs. JEPA (SIGReg) vs. MAE on locked person-level splits with `train_start` (or run a trusted custom Python method saved via `methods_save` on a loopback-only server with `allow_custom_training_methods=true`). `train_start` takes `device` (`auto` default, or explicit `cpu`/`cuda`/`mps`) and runs a fresh accelerator self-test pre-flight: `auto` warns without blocking and continues on CPU with a `gpu_warning` when an accelerator is detected but not usable, while an explicit unusable `device` fails fast with `reason_code: \"accelerator_not_usable\"` before locking `test`. Save a versioned run snapshot; auto-promote only when locked-test `combined_score` beats/ties the active champion. Pre-flight refuses dot tables mixed across seeing models before locking `test`. Iterate on `val` with `runs_evaluate` (never `train`); locked-test evaluations are budgeted by `max_test_evals_per_lock` (default 10 per locked test fingerprint).
8. **Verified Bundle** — Verify SHA-256 checksums and load the ONNX bundle into **Testing**.

## Non-Negotiable Rules
- **Strict person-level splits:** A `person_id` in `test` must never appear in `train` or `val`.
- **Test split lock:** `train_start` permanently locks the test split once pre-flight checks pass.
- **Seeing-model uniformity (Protocol P4):** Training dot tables must share one `pose_model_sha256`. `train_start` refuses mixed seeing models (and dot tables mismatched with the bundled pose model) before locking `test` with a `GuardrailError` (`reason_code`: `mixed_pose_models` or bundle_pose_model_mismatch, plus `suggested_tools`). Re-extract mismatches with `extract_dots` (`pose_model_id` + `reextract_mismatched: true`); override only deliberately with `train_start` `allow_mixed_pose_models: true`.
- **One accelerator truth (ADR-036):** `server_health`, `pipeline_status`, `environment_setup_python`, `motions status --human`, and the Desktop/TUI settings rows all render the server's single `accelerator` status object (`state` `none`/`detected_not_usable`/`usable`, `kind`, `name`, `label`, `detail`, `fix`, `selftest`, `torch_version`, `torch_cuda_build`, `cuda_channel`, `setup_warning`). No door claims a usable GPU unless `state == \"usable\"` and the self-test passed. When an accelerator is detected but not usable, the remedy is `accelerator.fix`, and \"Try again\" forces a fresh detection + self-test (`server_health(refresh_accelerator=true)` / `POST /api/environment/accelerator/check`) without touching the environment.
- **Licence tracking:** Record `licence` and `commercial_ok` for every imported video/dataset. External landmark imports via `dots_import` require a non-empty `source.licence` and default `commercial_ok` to `false`.
- **Selection on `val`, budgeted locked `test`:** Never select models on `test` and never evaluate `train` with `runs_evaluate`. Locked-test evaluations are budgeted (`test_budget` in `pipeline_status` and run listings); exceeding the budget requires an explicit `acknowledge_test_reuse: true` override, which is stamped into run metadata.
- **Custom Python method opt-in:** Custom training methods run only when the server is bound to a loopback address AND `allow_custom_training_methods` is `true` in settings. They are trusted local code, not an OS sandbox — never run unreviewed scripts.
- **Testing sandbox isolation:** Clips added in **Testing** (`motions testing ...` / `testing_videos_*`) stay in `testing_videos/` and never enter Training splits, labels, or model runs.
- **Confirm irreversible steps:** Always confirm with the user before `splits_lock`, `train_start`, `videos_delete`, `labels_delete`, `runs_promote`, `runs_delete`, or `label_calibrate(apply=true)` unless they explicitly asked for them.

## Start Every Session
Call `server_health` + `pipeline_status` (CLI: `motions health` / `motions status --human`), explain in plain English what is ready vs. missing, and ask concise questions before downloading models or starting long jobs.

Other guide topics: `quickstart`, `labeling`, `troubleshooting`, `all`.
",
    },
    GuideTopic {
        id: "quickstart",
        title: "8-Step Quickstart & Manifest Schema",
        uri: "motions://guide/quickstart",
        summary: "End-to-end MCP/CLI workflow from a fresh install plus the dataset manifest JSON format.",
        markdown: "\
# motions-lab — 8-Step Quickstart & Manifest Schema

Prefer `wait: false` on slow MCP background jobs (`models_download`, `extract_dots`, `reps_propose`, `label_autolabel`, `train_start`, `environment_setup_python`) and monitor with `jobs_wait` (30s bounded default with progress notifications), `jobs_get`, or `jobs_cancel`.

For a fresh install, choose **Training Overview → First-time setup** in the browser, or request MCP `motions_get_started` with `prompts/get`. It explains readiness and asks before making changes. The browser also offers Import dataset, Prep dots & splits, Label pending reps, and Train & export presets. All three MCP guided prompts accept optional `session_id`/`line_id`; `prompts/get` returns a capped compact snapshot (1,400 characters maximum), while full session/line context and run reports remain on demand.

## 1. Check Readiness & Set Up Python
- MCP: `server_health` + `pipeline_status` (both include the server's single `accelerator` status object)
- CLI: `motions setup status --human` (or `motions status --human`)
- If `environment.python_training_ready` is `false` (or the accelerator is detected but not usable), run:
  - MCP: `environment_setup_python(cuda=\"auto\", wait=false)`
  - CLI: `motions setup python --wait`
  - UI: **Settings › AI Agents & System › Set Up Python Env**
  - This creates `training/.venv`, auto-installs CUDA/MPS/CPU PyTorch + core deps + the bundled `abi3-py311` `motions_py` wheel, runs a real accelerator self-test, and verifies imports.
- **Repairing a GPU build / checking the accelerator:** Re-running setup with `cuda=\"cuda\"` uninstalls an existing CPU-only PyTorch instead of skipping it as pip \"already satisfied\", picks the newest CUDA channel the NVIDIA driver supports (`cuda_channel: \"auto\"`, or explicit `cu124`..`cu132`), and only reports GPU ready when the self-test passes. Check or re-test the current status with CLI `motions setup check` (the \"Try again\" action) or MCP `server_health(refresh_accelerator=true)`. Repair with CLI `motions setup python --cuda cuda --cuda-channel auto --wait` (add `--recreate` to rebuild `training/.venv` from scratch).
- **Downgrade protection:** If the only compatible GPU wheel is older than the installed PyTorch, setup stops and records `stats.reason_code: \"downgrade_requires_confirmation\"` (`installed_version`, `candidate_version`, `channel`) instead of silently downgrading. Re-run deliberately with `allow_downgrade: true` (CLI `motions setup python --cuda cuda --allow-downgrade --wait`) or keep CPU with `cuda: \"cpu\"`.

## 2. Download or Register a Seeing Model
- MCP: `models_catalog` → `models_download(model_id=\"movenet_thunder\")`
- CLI: `motions models catalog` → `motions models download movenet_thunder --wait`
- **Register a local ONNX seeing model:** Use `models_register` (`model_id`, `local_path`, optional `skeleton_id` `coco17`/`halpe26`, `licence`, `commercial_ok`, `expected_sha256`, `output_format`, `input_size`).
  - **Non-canonical source layouts (`joint_map`):** If the ONNX model emits a different keypoint layout than the target canonical skeleton (e.g. 33 MediaPipe-style landmarks remapped to `coco17`), pass `joint_map` (object mapping **canonical joint name → 0-based source keypoint index**) and optional `source_keypoint_count` (integer ≥ 1).
  - Validation rules: `joint_map` keys must be valid canonical joint names for `skeleton_id`; all 4 core bridge anchor joints (`left_shoulder`, `right_shoulder`, `left_hip`, `right_hip`) are **required** (missing anchor → 400); every mapped source index must be `< source_keypoint_count` when `source_keypoint_count` is supplied. Unmapped canonical joints receive `score = 0.0` (so bridge `\"not sure\"` low-confidence gates fire deterministically).
  - Extracted dot tables record `source_joint_map` in the header while `pose_model_sha256` remains the real ONNX weights SHA-256 (so normal seeing-model uniformity rules apply). CLI example (optional flags shown in brackets): `motions models register --model-id my_pose33 --local-path pose33.onnx [--joint-map '{\"left_shoulder\":11,\"right_shoulder\":12,\"left_hip\":23,\"right_hip\":24}'] [--source-keypoint-count 33]` (`--joint-map` also accepts `@file.json`; MCP `models_register` accepts the `joint_map` object directly).

## 3. Import Videos or a Dataset Manifest
- Single clip: `videos_import` / `motions videos import --path /path/to/clip.mp4 --person-id p01 --exercise-id squat --licence \"CC BY 4.0\" --commercial-ok true`
- Batch manifest: `dataset_import` (`manifest_path` or inline fields, optional `skip_missing: true`) / `motions dataset import --manifest manifest.json` (add `--skip-missing` to skip missing local files)

Minimal `manifest.json` example (`dataset`, `licence`, and `commercial_ok` are top-level fields; already-imported paths are skipped automatically, and `skip_missing: true` skips missing files instead of failing the batch):
```json
{
  \"dataset\": \"my_public_set\",
  \"licence\": \"CC BY 4.0\",
  \"commercial_ok\": true,
  \"videos\": [
    {
      \"path\": \"/abs/path/to/p01_squat_side.mp4\",
      \"person_id\": \"p01\",
      \"exercise_id\": \"squat\",
      \"camera_view\": \"side\"
    }
  ]
}
```
Starter exercise IDs with built-in rep detection and Angle Rules: `squat`, `glute_bridge`, `bird_dog` (`GET /api/exercises` lists the live catalog from rubrics and imported clips). Manual quality-only labels can use any non-empty exercise ID; per-fault verdicts require a rubric for that exercise.

## 4. Extract Body Dots
- MCP: `extract_dots` (optional `video_ids`, `skip_existing: true`, `pose_model_id` to pick a registered seeing model by ID, `reextract_mismatched: true` to re-extract only dot tables whose `pose_model_sha256` differs from the selected model)
- CLI: `motions extract --skip-existing --wait`
- Self-heal mismatched dot tables with one registered model: `motions extract --pose-model-id movenet_thunder --reextract-mismatched --wait` (CLI `--pose-model-id` and MCP `pose_model_id` are mutually exclusive with `pose_model_path`). Keep one seeing model across all training dot tables — `train_start` refuses mixed `pose_model_sha256` before locking `test`.

### External Landmarks (`dots_import` — research / offline-only)
`dots_import` (HTTP `POST /api/jobs/import-dots`) converts externally computed landmark arrays into a canonical pixel-space `DotTable` for an already-imported training `video_id` (whose `width`, `height`, `person_id`, and `licence` come from the project index — never Testing clips):
- **Required args:** `video_id`, `source` object, `coordinate_space` (`\"normalized\"` or `\"pixels\"`), `joint_map` (canonical target joint name → source keypoint index ≥ 0), and `frames` (1..=20,000 items of `{timestamp_ms, keypoints: [{x, y, score}]}`). For longer videos, split the video into separate shorter clip files and import each clip. Optional: `target_skeleton_id` (`coco17` default, or `halpe26`), `overwrite` (default `false` — existing dot tables are protected unless `overwrite: true`), `wait` (default `false`), `timeout_secs`.
- **`source` provenance & licence:** `model_id`, `model_version`, `licence`, and `source_skeleton_name` are required non-empty strings (`licence` missing or blank → HTTP 400). `commercial_ok` defaults `false`; optional `model_sha256` must be 64 lowercase hex chars when supplied; optional `score_divisor` must be finite `> 0` (default `1.0`).
- **Normalization & score rules:** `normalized` multiplies `x` by video `W` and `y` by video `H` (`pixels` passes through unchanged). Output header is always `coordinate_space = Pixels` with the video's `width` and `height`. Scores are divided by `score_divisor` and must land in `0.0..=1.0` — scores outside that range are rejected (400) with a hint to pass an explicit `score_divisor` (e.g. `100.0` for 0–100 scores); values are never silently clamped on input. Unmapped canonical joints get `(0, 0, 0)` with `score = 0.0`.
- **Timestamp & frame rules:** `timestamp_ms` values must be strictly increasing (`non_monotonic_timestamps` 400 otherwise), `keypoints.len()` must be identical across all frames (ragged frames → 400 naming the first ragged frame), `joint_map` keys must belong to `target_skeleton_id`, and max mapped source index must be `<` per-frame keypoint count.
- **Provenance & immutable raw sidecar:** Raw input frames are saved verbatim as an immutable, content-addressed JSON sidecar `<data_dir>/dots_raw/<video_id>_<source_landmarks_sha256>.json`, and the canonical header records `source_landmarks_sha256` and `source_joint_map`. When `source.model_sha256` is omitted, `pose_model_id` is `external:<model_id>` and `pose_model_sha256` is a deterministic SHA-256 over the canonical extractor descriptor (`model_id`, `model_version`, `source_skeleton_name`, sorted `joint_map`, `coordinate_space`, `score_divisor`) — so re-imports with identical extractor config share the same descriptor hash. When `source.model_sha256` is supplied, `pose_model_id` is `source.model_id` and `pose_model_sha256` is that real weights SHA-256.
- **Research/offline-only shipping boundary (Rule #4):** External imports are usable for `signals_compute`, segmentation (`reps_propose`), labeling, and offline research, but dot tables with unbacked `external:*` descriptors **cannot be promoted to a shipping bundle** — `runs_promote` (and training auto-promotion) blocks with `reason_code: \"external_dots_not_shippable\"` (`external_dots_only: true` on the run). To ship, register the matching ONNX seeing model via `models_register` (or pick one from `models_catalog` / `models_download`), run `extract_dots` (with `reextract_mismatched: true`) to produce real ONNX-backed dot tables, and train again.
- CLI file-based import (for large frame arrays): `motions dots import --video-id <video_id> --file landmarks.json [--wait]` where `landmarks.json` holds `{source, coordinate_space, joint_map, target_skeleton_id?, frames}` (MCP `dots_import` passes `frames` inline and also honors `wait` / `timeout_secs`).

## 5. Assign Person-Level Splits
- MCP: `splits_auto(train_ratio=0.7, val_ratio=0.15, seed=42)` (exercise-stratified at the person level so each exercise gets both `train` and `test` people when possible)
- CLI: `motions splits auto --train-ratio 0.7 --val-ratio 0.15 --seed 42`
- Do **not** lock the test split manually unless ready (`train_start` locks it automatically once pre-flight checks pass).

## 6. Propose Rep Cards & Label
- MCP: `reps_propose` → check `pipeline_status.by_exercise` for per-exercise × split counts → run a 20–30 segment pilot and follow Protocol P1 in `motions_guide(topic=\"labeling\")` before mass labeling
- CLI: `motions reps propose --wait`
- `label_create` default status depends on caller: `agent:*` actors create `proposed` candidates (not used in training until accepted); human callers create `accepted` labels. Pass `status` (`proposed` or `accepted`) explicitly on `label_create` to override; `gold` must go through `label_import_gold`.

## 7. Train & Benchmark
- MCP: `train_start(epochs=12)` (pre-flight refuses mixed seeing models with `reason_code: \"mixed_pose_models\"` + `suggested_tools` before locking `test`; `allow_mixed_pose_models: true` is the deliberate override and stamps run metadata). Pass `device: \"auto\"` (default), `\"cpu\"`, `\"cuda\"`, or `\"mps\"`: an explicit accelerator that is not usable fails fast pre-lock with `reason_code: \"accelerator_not_usable\"`, `details.accelerator` / `details.fix`, and `suggested_tools`; `auto` warns without blocking when an accelerator is detected but not usable and continues on CPU with `gpu_warning` in job stats and logs.
- CLI: `motions train --epochs 12 --wait` (override flag when intentionally mixing seeing models: `motions train --epochs 12 --allow-mixed-pose-models --wait`; explicit devices: `motions train --device cuda --wait` or `motions train --device cpu`)
- `training/train_and_eval.py` auto-selects CUDA → MPS → CPU (`--device auto`) after the server's pre-flight self-test, benchmarks Angle Rules vs. Supervised TCN vs. JEPA (SIGReg) vs. MAE (with `per_exercise` metrics in `benchmark_report.json` and per-tag locked-test `metrics_by_tag` / `selected_per_tag` slices), saves a snapshot under `<data_dir>/runs/<run_id>/`, and auto-promotes only on locked-test win/tie (and only when research-only external dots / budget / parity gates pass). Training children always receive `--device <cuda|mps|cpu>` and `PYTORCH_ENABLE_MPS_FALLBACK=1`; each run records the device actually used in `TrainingRunEntry.device` / `TrainingRunEntry.accelerator` and `<run_dir>/run_device.json`.

### Custom Training Methods (`methods_save`, `methods_list`, `train_start` `method` + `config`)
Custom Python methods let an agent author its own PyTorch architecture, loss, and fault-label head while reusing the **exact same canonical Rust bridge windows** (`motions_py` `bridge.build_window`) and running through the **same** train → verify → export → parity → promotion pipeline (ADR-035):
- **Save & inspect methods:** Call `methods_save` (MCP `tool_rw`, HTTP `PUT /api/methods/{name}`) with `{name, train_py, export_py, description?, packages?}`:
  - `name` must be non-empty ASCII letters/digits/`_`/`-`; `\"builtin\"` is reserved and cannot be overwritten.
  - Both `train.py` and `export.py` (the 'train_py' and 'export_py' request fields) are written to a staging directory and syntax-checked with `python -m py_compile` **without executing user code or importing packages**. A syntax error returns HTTP 400 and leaves any previously saved version of that method untouched. Scripts are max 256 KiB each.
  - `packages` entries must match `^[A-Za-z0-9_.-]+$`; they are stored in server-written `method.json` (`method_contract: 1`) and checked at `train_start` pre-flight via `importlib.util.find_spec` (again, without importing or executing user code) so missing Python dependencies fail fast with a clear 400 before the job starts.
  - Saving atomically swaps `<data_dir>/methods/<name>/` (`method.json`, `train.py`, `export.py`) and computes a deterministic `method_sha256`. Call `methods_list` (MCP `tool_ro`, HTTP `GET /api/methods`) for `{methods: [{name, method_contract, method_sha256, description, packages, updated_at_ms}]}`, and HTTP `GET /api/methods/{name}` (or the Step 7 methods viewer in the Desktop UI) to read back `train.py` / `export.py` scripts with their `metadata`.
  - CLI equivalents: `motions methods list [--human]` and `motions methods save --name <name> --train-file train.py --export-file export.py [--description <text>] [--packages numpy,torch]` (the CLI reads local `--train-file` / `--export-file` paths into 'train_py' / 'export_py' strings for the same HTTP `PUT`).
- **Security & host gates (both enforced server-side before any snapshot or job start):**
  1. **Loopback-only bind:** the workbench HTTP server must be bound to a loopback address (`127.0.0.1` / `::1`). On a non-loopback bind, `train_start` refuses with HTTP 400 `reason_code: \"custom_method_non_loopback\"` — even if the setting below is enabled. Use `method: \"builtin\"` on non-loopback binds.
  2. **Explicit settings opt-in:** `settings.allow_custom_training_methods` defaults to `false`. Enable it only for methods you trust, via MCP `settings_set` (`settings_set(updates={\"allow_custom_training_methods\": true})`), HTTP `PUT /api/settings`, or CLI `motions settings set allow_custom_training_methods=true`. While disabled, `train_start` with a custom `method` fails pre-flight with HTTP 400 `reason_code: \"custom_methods_disabled\"` and `suggested_tools` (including `method: \"builtin\"`) — and `test` is **not** locked. Remember custom methods execute as trusted local Python code on this machine (they are not an OS sandbox).
- **Launching & immutable provenance:** Pass `method: \"<name>\"` and optional `config` (any JSON object, default `{}`) to `train_start` (`train_start(method=\"my_method\", config={\"lr\": 0.001})`). `train_start` snapshots profiles/rubrics (`rubrics_snapshot/`), the method scripts (`method_snapshot/`), and writes `method_config.json` into the run directory so later edits to `<data_dir>/methods/<name>/` never affect an in-flight or historical run. Built-in and custom methods receive the identical uniform argv, including `--device <cuda|mps|cpu>`, so a custom `train.py` accepts `--device` exactly like the built-in script. `TrainingRunEntry` records `method`, `method_sha256`, and `method_config`. CLI: `motions train [--method my_method] [--config '{\"lr\":0.001}'] [--acknowledge-test-reuse] [--wait]`.
- **Method contract & Rust-enforced guardrails (Rule #2):** Custom methods consume canonical bridge windows (`coords`, `visibility`, `torso_angle` — never raw pixels, never reimplemented normalization) and choose their own `fault_kind` / fault IDs. Rust verifies `bridge_version`, non-leakage `split_summary` (strict person-level split, `selected_on: \"val\"` — never `test`), `parity_probe.json` (ONNX bridge parity), and `output_spec` (exported ONNX tensor contract) before allowing promotion into `bundle/`. A method returning the wrong `bridge_version`, a leaking `split_summary`, or a failing parity probe is rejected and never promoted. Promote/roll back verified runs with `runs_promote` / `runs_list`.

## 8. Verify, Load, Evaluate & Inspect Runs
- MCP: `runs_list`, `runs_get`, `runs_evaluate`, `bundle_verify`, `bundle_load`, `runs_promote`
- CLI: `motions runs list --human`, `motions runs evaluate <run_id> [--split val] [--acknowledge-test-reuse] [--wait]`, `motions bundle verify`, `motions bundle load`
- **Re-evaluating a saved run (`runs_evaluate`):** Calls `POST /api/jobs/evaluate-run` (`{run_id, split?, acknowledge_test_reuse?}` plus client-side `wait` / `timeout_secs` on MCP).
  - `split` defaults to `\"val\"` (validation): does **not** consume locked-test budget and caches the resulting `last_val_metrics` on the run entry. `\"train\"` is never allowed — passing `split: \"train\"` (or any value outside `val`/`test`) returns HTTP 400.
  - `split: \"test\"` evaluates on the locked test set and **consumes locked-test budget** only when evaluation succeeds. Locked-test budget is capped at `settings.max_test_evals_per_lock` (default 10, range 1..=1000) per frozen test-set fingerprint (`test_lock_fingerprint`).
  - **Budget inspection & exhaustion:** The current `test_budget` (`{used, limit, fingerprint}`) is included in both `pipeline_status` (`GET /api/pipeline/status`, MCP `pipeline_status`) and run listings (`GET /api/runs`, MCP `runs_list` envelope). Once `used >= limit`, `runs_evaluate(split=\"test\")` — and `train_start` — fail with HTTP 400 `reason_code: \"test_budget_exhausted\"` and `suggested_tools` pointing to `runs_evaluate(split=\"val\")`. Iterate on `val` while developing; only when you deliberately accept adaptive test reuse, pass `acknowledge_test_reuse: true` (on `runs_evaluate` or `train_start`) — training runs with the override are stamped `test_adaptive_reuse: true`.
  - As with other background jobs, prefer `wait: false` (default) and monitor with `jobs_wait` / `jobs_get`.
",
    },
    GuideTopic {
        id: "labeling",
        title: "Rep Labeling, Consensus & Calibration",
        uri: "motions://guide/labeling",
        summary: "How 'code measures, LLM judges' works, token-saving MCP card tips, disputes, and gold calibration.",
        markdown: "\
# motions-lab — Rep Labeling, Consensus & Calibration

`motions-lab` follows **\"code measures, LLM judges\"**:
- Deterministic Rust code measures angles, tempo, keyframes, and code-checked faults and renders rep evidence cards (`grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`).
- Reviewers (AI agents or humans) judge subtle visual form faults against the versioned rubric (`rubrics/<exercise>.json`).

## Option A — MCP Vision Loop (No API Key Needed)
1. Call `label_summary` and `rubrics_list` to see queue counts and active faults.
2. Lease the next rep:
   `label_next_task(model=\"<your-model-id>\", split=\"test\")`
   - Always pass a non-empty `model` name so independent votes are tracked accurately.
   - `split` is optional (`train`, `val`, or `test`) — handy to finish held-out `test` reps first. Filtering uses each video's current split in `project_index.json`, and the returned card's `split` always reflects that current split (even if the card was built on disk before a split reassignment).
   - `image_format` defaults to `\"jpeg\"` (5–10× smaller than PNG, keeping `chart.png` crisp). After viewing an exercise's `reference.png` once, pass `include_reference: false` to save tokens.
3. Inspect `grid.png`, `chart.png`, and `metrics.json`.
4. Submit per-fault verdicts (`yes`, `no`, or `cant_tell`) with short frame evidence via `label_submit` (`rubric_version` and `card_sha256` are optional and auto-filled from the card when omitted).
5. If stopping early, call `label_release` to return any leased rep back to the queue.
- If `reps_propose` misses a rep on a tricky clip (or you are labeling a pose without a rubric), use `label_create` (`motions labels create --video-id <id> --start-ms 1000 --end-ms 3500 --quality good` — `--person-id` and `--exercise-id` are optional and auto-filled from the video) as a direct escape hatch.
  - **Default status (Protocol P1):** when `status` is omitted, `agent:*` callers create `proposed` candidate labels (awaiting consensus/human review, not fed to training) while human callers create `accepted` labels. Pass `status: \"accepted\"` on `label_create` (CLI `--status accepted`) as a deliberate escape hatch, or `--status proposed` on CLI (`motions labels create --video-id <id> --start-ms 1000 --end-ms 3000 --quality good --status proposed`). `status: \"gold\"` is rejected (`use label_import_gold for gold labels` — call `label_import_gold` for expert gold).
  - `--quality` must be `good` or `needs_work`. Omitting `fault_verdicts` (CLI `--fault-verdicts`, optional JSON array or `@file.json`) saves `quality` + `notes` and works for any exercise ID.
  - Non-empty `fault_verdicts` require an exercise rubric (`rubrics_list` / `GET /api/rubrics`) and known, non-duplicate `fault_id`s from that rubric. `agent:*` actors cannot submit `code`-decided faults (same rule as `label_submit`); humans may record clinician verdicts on any rubric fault. Training maps `yes` verdicts via each fault's `target_joints` and masks out `cant_tell` and unreviewed faults.
- To view a rep's images without acquiring a lease, call `reps_inspect` with `rep_id` (or pass `video_id`, `start_ms`, and `end_ms` for stateless **interval inspection** of any time range — works even before `reps_propose` runs — with optional `include_signals` and `include_labels`).

## Custom Exercises, Signals & Interval Inspection
- **Define custom profiles:** Call `exercises_save` (MCP) with `exercise_id`, `faults`, and `segmentation` (`mode`: `cycle`, `hold`, or `intervals`, with a `signal` `SignalSpec` such as `{\"kind\":\"angle\",\"joints\":[\"left_hip\",\"left_knee\",\"left_ankle\"]}`), plus optional `signals`, `phase_labels`, `tag_fields`, `camera_views`, and `rubric_version`. Profiles are saved to `<data_dir>/exercises/<exercise_id>.json` without mutating built-in `rubrics/`. `rubrics_list` and `rubrics_get` return these merged exercise profiles (including `segmentation` and `tag_fields`).
- **Check curves before segmenting:** Call `signals_compute` with `video_id` and 1–8 `signals` specs (plus optional `max_points` up to 1000) to inspect signal curves and stats so `threshold`, `polarity`, and `min_amplitude_deg` match real movement ranges. PATCHing a single fault toggle via `rubrics_set_fault` or applying calibration via `label_calibrate(apply=true)` writes overrides into `<data_dir>/exercises/` rather than repo `rubrics/` (or `<data_dir>/rubrics/`).
- **`target_joints` mapping:** each fault's `target_joints` selects canonical 12-body-joint training targets from its `yes` verdicts. Explicit `[]` intentionally maps to zero joint targets. Omitting `target_joints` (`null`) on `exercises_save` inherits the existing mapping for that fault `id` (or uses the built-in starter fallback for known legacy starter fault IDs on brand-new profiles), so editing `description`/`required_views` never wipes joint supervision. Built-in starter rubrics load from embedded/repository starter definitions with `target_joints` populated; legacy seeded `<data_dir>/rubrics/*.json` files are archived into `<data_dir>/migrated_rubrics/` on startup (any `auto_label_enabled` toggles preserved into `<data_dir>/exercises/`).
- **Build and inspect segments:** Run `reps_propose` (optionally with `video_ids`, `segmentation`, or explicit `intervals` map `{video_id: [{start_ms, end_ms}]}`) to build `cycle` or `hold` cards with `segment_kind` in `task.json` (`Hold duration: ... ms` prompt for holds). Use `reps_inspect` either in `rep_id` card mode or in interval mode (`video_id`, `start_ms`, `end_ms`, optional `keyframes`, `include_signals`, `include_labels`) to review metrics and images inline without a lease.

## Reference Threshold Calibration (`signals_compute` & `reference_rule`)
Before hand-picking numeric thresholds for `code_rule` faults or hold segmentation, measure reference and non-reference clips so thresholds sit **between the two distributions** instead of guessed numbers:
1. Import good-form reference clips with `is_reference: true` (and matching `camera_view` such as `side`) via `videos_import` or `videos_update`, then `extract_dots` so reference dot tables exist.
2. Call `signals_compute` with `compare_reference: true` on reference clips AND on non-reference (problem) clips for the same exercise. The response includes `reference_comparison` with `deviation_pct` (mean percentage difference from the reference pose profile across comparable features, using denominator floors of `15.0` deg for angles and `0.15` for torso-scaled ratios so near-zero widths cannot blow up), `comparable_features`, and `top_deviations` (ranked `{feature, measured, reference, diff_pct}`). Pass `reference_segment_id` (a reference label ID, rep ID, or task segment ID) to compare against one specific reference segment instead of the pooled `is_reference: true` reference profile. Without `compare_reference: true`, `reference_comparison` is `null`.
   - CLI: `motions signals compute --video-id <video_id> --signals <signals_json> --compare-reference`
   - Against a specific segment: `motions signals compute --video-id <video_id> --signals <signals_json> --compare-reference --reference-segment-id <segment_id>`
3. Choose `code_rule` thresholds **between reference and non-reference distributions** (e.g. midpoint between reference max and non-reference min, or matching distribution percentiles) and save via `exercises_save`. For segment-wide pose deviation, combine `signals_compute` `deviation_pct` across clips with the signal curve `stats` (`min`, `max`, `mean`, `range`) to pick `<signal>.<stat>` rules.
4. **Threshold-free reference faults (`reference_rule`):** on `exercises_save`, a fault with `decided_by: \"code\"` can carry `reference_rule` instead of `code_rule` (a `code` fault must define **exactly one** of `code_rule` or `reference_rule`; `llm` faults cannot carry `reference_rule`):
   - Fields: `threshold_pct` (required, in `(0, 500]`, mean deviation % above which verdict is `yes`), `top_n` (optional `1..=10`, default `3`, number of top feature deviations recorded in `deviations`), `reference_rep_id` (optional specific reference segment).
   - Evaluated deterministically in Rust on rep cards (`rubric.code_faults` entries carry `deviations`), consensus, and Testing live code checks (`rubric_code_faults`). If reference or segment profiles are missing or fewer than 4 comparable features exist, verdict is `cant_tell` (never a guessed pass/fail).

## Tags, Tag Fields & Batch Filtering
- **Grammar & limits:** Tags normalize to trimmed lowercase and must match `^([a-z0-9][a-z0-9_.-]*)(:([a-z0-9][a-z0-9_.-]*))?$` with length `1..=64` (e.g. `round:pilot`, `stance:wide`, `side_view`); max 64 distinct tags per video or label. Tags are non-destructive metadata and never alter locked test splits.
- **`tag_fields` rules:** Define `tag_fields` on `exercises_save` as `[{key, values?, allow_custom?}]` (`key` has no `:`; `values` are suggested `:value` tokens; when `allow_custom` is `false` and `values` is non-empty, only those `:value`s are accepted and a bare `key` without `:value` is rejected). `tag_fields` constraints are enforced on both `videos_update` and `labels_tag`.
- **Editing tags:**
  - `videos_update` takes `tags` as an array of strings — **full replacement** (pass `[]` to clear all tags).
  - `labels_tag` (`tool_rw`, MCP only bulk wrapper around `PATCH /api/labels/{id}/tags`) takes label_ids (non-empty array of label IDs) plus `add`, `remove`, and/or `set` arrays. At least one of `add`/`remove`/`set` must be non-empty; do not mix a non-empty `set` with `add`/`remove`. It loops over each label ID, returns `{updated: [...], errors: [...]}`, and reports per-label failures (e.g. unknown label ID or disallowed tag) in `errors` without aborting the rest. Single-label HTTP callers can use `PATCH /api/labels/{id}/tags` directly.
  - CLI single/batch tag commands use comma-separated values and positional IDs: `motions labels tag lbl_a lbl_b --add round:pilot` (also `--remove` or `--set`), `motions videos update <video_id> --tags stance:wide,round:pilot`.
- **AND-match `tags` filters:** `videos_list`, `labels_list`, `label_next_task`, and `label_autolabel` accept `tags` as an **array of strings** in MCP (joined to a CSV query parameter on GET routes and passed as a JSON array on POST `/api/jobs/autolabel`). Every listed tag must be present (AND-match): `videos_list` matches video tags; `labels_list` matches label tags; `label_next_task` and `label_autolabel` match video (or existing label) tags on task cards.
  - CLI equivalents take CSV: `motions videos list --tags round:pilot,stance:wide` and `motions labels list --tags round:pilot`.

## Protocol P1 — Pilot-First Labeling & Consistency Guardrails
Follow this loop so fault criteria are calibrated on real clips before mass labeling:
1. **Calibrate deterministic thresholds first:** extract reference signals (`signals_compute` with `compare_reference: true` on `is_reference: true` and non-reference clips) and set initial `code_rule` thresholds between reference and non-reference distributions via `exercises_save`. Code faults anchor quality labels and cross-check LLM claims.
2. **Run a pilot label pass on 20–30 segments:** use `label_autolabel` (`max_tasks: 30`, an `exercise_id` filter, and optional `tags` array filter) OR lease 20–30 segments through `label_next_task` (always pass a non-empty `model`, optional `tags` array) and submit verdicts with `label_submit`.
   - Batch CLI example: `motions label autolabel --provider gemini --model gemini-2.5-flash --api-key-env GEMINI_API_KEY --max-tasks 30 --wait`
   - Leased CLI example: `motions label next --model <reviewer_name> --tags round:pilot` then `motions label submit <rep_id> --file answer.json`
3. **Inspect pilot quality aggregates before scaling:**
   - Call `label_summary` and inspect `label_summary.label_quality.per_fault` (`yes`, `no`, `cant_tell`, `not_applicable`, `total` per `fault_id`) and `fault_yes_counts` (also surfaced at top level of the summary). Note: label_quality and `fault_yes_counts` aggregate training-eligible labels (`accepted`/`gold`), so also check unconsensus pilot candidates via `labels_list` with `status: \"proposed\"`.
   - **If any `llm` fault has `cant_tell` rate > 0.30 on pilot segments** (`cant_tell` share of answered judgments, excluding view-mismatch `not_applicable` masks), do **not** mass-label yet: revise that fault's `description` (clearer visual decision criteria, landmarks to compare, and when to judge vs abstain) and/or `required_views` (restrict to camera views where the fault is actually visible, e.g. `[\"side\"]` or `[\"front\"]`) via `exercises_save`. `exercises_save` auto-bumps `rubric_version` on structural fault edits; re-run the pilot on the new version to confirm `cant_tell` drops to `<= 0.30`.
   - Also check `fault_yes_counts`: a fault whose `yes` count is `0` (or near `0`) across diverse pilot clips may be mis-specified or redundant.
4. **`required_views` exclusion (view-aware masking):** for videos with known `camera_view` (`side` or `front`), any fault whose `required_views` is non-empty and omits that view is **excluded**:
   - Cards record it under `rubric.not_applicable_faults` and omit it from `rubric.llm_faults_to_answer`.
   - Submitting an answer for an excluded fault is rejected by the server (`not applicable to camera view`) — omit excluded faults from `label_submit` `faults`.
   - Consensus automatically records an excluded fault as masked `cant_tell` with reason starting `not_applicable:`; `label_summary` counts these under `per_fault.<id>.not_applicable` (not `cant_tell`), and training masks them out of fault supervision.
5. **Provenance & anti-bypass gates:**
   - `agent:*` `label_create` defaults to `proposed` (human defaults to `accepted`). Explicit agent `label_create(status=\"accepted\")` labels have no submissions and `rep_id == null`, so they are visible in `label_summary` `direct_create_labels` and `label_summary.label_quality.labels_without_submissions` for human audit.
   - Profile `required_joints` missing or low-confidence in >50% of in-segment frames sets card `not_sure.missing_required_joints` and blocks auto-promotion to `accepted` (labels with votes become `disputed` until human-resolved). Optional setting `distinct_models_for_consensus: true` requires `consensus_min_votes` distinct reviewer `model` strings before promoting to `accepted` (`single_model_consensus_labels` and `multi_model_consensus_labels` are tracked in label_quality).
   - Optional human gold audit: import clinician gold via `label_import_gold` (30–50 sampled reps) and run `label_calibrate` (`apply: false` first) to measure agreement and disable unreliable `llm` faults (`auto_label_enabled = false`, honored by the training fault mask).

## CLI & TUI Human Labeling
- TUI: run bare `motions` (or `motions tui`) → **Training › Step 6 · Rep Labels**: `f` cycles the same status filter pills as the Desktop UI (`All`/`Pending`/`Reviewing`/`Proposed`/`Accepted`/`Disputed`/`Gold`), `n` leases the next card and opens a keyboard form for every active LLM fault (`yes`/`no`/`cant_tell`, evidence tile when `yes`, reason >= 5 chars), `Enter` on an unlabeled card opens that same fault form for that card, `Enter` on a saved label opens Resolve Verdict, `m` scores a manual clip range (`label_create`), `i` inspects card JSON/metrics without a lease, `x` releases a lease, `G` imports gold labels, `c` calibrates (confirm modal only when `apply=true`), `C` views the latest calibration report.
- CLI lease loop: `motions label next --model <reviewer-name> --split train` then `motions label submit <rep_id> --file answer.json` (or `--stdin`, or inline `--json '{...}'`), and `motions label release <rep_id>` when stopping early. `motions label next --model <name>` requires a non-empty `--model` (same rule as `label_next_task`).

## Option B — Batch Auto-Labeler (Requires API Key Env)
- Check `server_health.configured_api_key_envs` for available provider keys (`openai_compat` or `gemini`).
- Run `label_autolabel` (CLI: `motions label autolabel --provider gemini --model gemini-2.5-flash --api-key-env GEMINI_API_KEY --wait`, adjusting provider/model/env var to your configured key).

## Consensus, Disputes & Calibration
- **Consensus:** When `consensus_min_votes` independent votes agree and do not contradict code-measured faults, the label becomes `accepted`. Disagreements or code contradictions become `disputed`.
- **Disputes:** List via `label_disputed` and resolve with `label_resolve` (both humans and agents can resolve; `source` and `resolved_by` are recorded).
- **Gold Calibration:** Import expert gold labels (`label_import_gold`) and run `label_calibrate` (`apply: false` first to inspect accuracy and Cohen's kappa). Any fault auto-disabled by `apply: true` can be re-enabled via `rubrics_set_fault`.
- **Training filter:** Training uses only `accepted` and `gold` labels (preferring `gold` on the locked test split). Fault targets come from each rubric fault's `target_joints` (validated against the 12 core joints; omitted falls back to the starter mapping for known starter fault IDs, explicit `[]` means intentional zero joint targets), and fault loss is masked per joint so `cant_tell` and unreviewed faults never count as `no` (`good` labels supervise all 12 joints as negative unless a fault is explicitly marked `yes`).
- **Fault-supervision pre-flight guardrail:** built-in training checks joint-target supervision before training any model or evaluating locked `test`. If `unmapped_fault_ids` is non-empty or `needs_work` labels with active `yes` verdicts produce zero positive joint targets on `train` or `test`, the job fails fast (`reason_code: \"fault_supervision_guardrail\"`) before consuming test budget. Fix fault `target_joints` via `exercises_save` (or restore starter defaults by removing the `<data_dir>/exercises/<id>.json` override if it was accidentally created); deliberate quality-only runs may set `method_config.allow_unmapped_faults` / `allow_zero_fault_supervision` on `train_start`.
",
    },
    GuideTopic {
        id: "troubleshooting",
        title: "Troubleshooting & Runtime Notes",
        uri: "motions://guide/troubleshooting",
        summary: "Fixes for Python/motions_py, ffmpeg/ffprobe, GPU setup, broken MCP configs, and dynamic port fallback.",
        markdown: "\
# motions-lab — Troubleshooting & Runtime Notes

## Python / `motions_py` Missing or Incomplete
- Run `environment_setup_python` (MCP), `motions setup python --wait` (CLI), press `E` in the TUI (works on any tab, or from TUI **Settings › AI Agents & System**), or click **Set Up Python Env** in **Settings › AI Agents & System**.
- `motions-lab` bundles an `abi3-py311` `motions_py` wheel (works on Python 3.11+) inside `training/wheels/` and auto-detects NVIDIA CUDA or Apple MPS. Check the server's `accelerator` object via `server_health`, `motions setup status --human`, or `pipeline_status`: `state` is `none`, `detected_not_usable`, or `usable`; only `usable` means the GPU self-test passed. Use `motions setup check` (or `server_health(refresh_accelerator=true)` / `POST /api/environment/accelerator/check`) to re-run detection + self-test without changing the environment.
- **GPU detected but not usable (PyTorch CPU-only, wrong CUDA channel, failed self-test):** repair PyTorch deliberately — `environment_setup_python(cuda=\"cuda\", wait=false)` or CLI `motions setup python --cuda cuda --cuda-channel auto --wait`. The default `cuda_channel: \"auto\"` picks the newest channel supported by the NVIDIA driver that has a wheel for this Python/OS (and prefers a build matching the installed PyTorch version); override explicitly with one of `cu124`, `cu126`, `cu128`, `cu129`, `cu130`, `cu132` (CLI `--cuda-channel`). Recreate the venv from scratch with `--recreate` when it is corrupted (`motions setup python --cuda auto --recreate --wait`). An `auto` fallback to CPU is recorded in `accelerator.setup_warning`; success only claims GPU/Metal ready when `selftest == \"pass\"`.
- **Downgrade confirmation:** if the only compatible GPU wheel is older than the installed PyTorch, setup stops with job `stats.reason_code: \"downgrade_requires_confirmation\"` (installed/candidate version and channel). Pass `allow_downgrade: true` (`motions setup python --cuda cuda --allow-downgrade --wait`) to install the older GPU build anyway, or keep CPU (`cuda: \"cpu\"`).
- Override interpreter with `MOTIONS_PYTHON` only if you manage your own venv.

## `ffmpeg` / `ffprobe`
- Release builds bundle static `ffmpeg` and `ffprobe` inside the Desktop App and CLI archives (installed into `<data_dir>/bin` so they never shadow system `PATH`).
- Override explicitly with `MOTIONS_FFMPEG` and `MOTIONS_FFPROBE` if needed.

## Broken or Stale MCP Config
- Run `motions mcp status --human` (or check **Settings › AI Agents & System**).
- Missing `stdio` binaries (e.g., old `v0.0.1` paths) and mismatched loopback HTTP URLs are flagged as `broken` / `Needs repair`.
- Fix with `motions mcp install` (CLI) or click **Repair MCP Connection** / **Connect Selected** in Settings.

## Port `8765` Busy / Dynamic Port Discovery
- `127.0.0.1:8765` is only the **preferred default**, not hardcoded.
- If `8765` is busy, the server picks any free loopback port and writes `<data_dir>/server.json`.
- CLI commands, loopback stdio `motions mcp`, and the TUI discover `server.json` automatically (loopback stdio configs intentionally omit `--server`).
- Already-registered loopback HTTP MCP URLs are auto-synced when the server starts on a new port.

## Training Failed with fault_supervision_guardrail (Pre-Flight Joint Targets)
- `train_and_eval.py` checks fault-target supervision before training and before any locked-test evaluation. Jobs that fail immediately with `reason_code: \"fault_supervision_guardrail\"` in `error`/logs have labels with `yes` fault verdicts that map to zero joint targets (e.g. unmapped custom fault IDs or accidental `target_joints: []` in an override).
- Inspect `rubrics_get` for each listed exercise and pass explicit non-empty `target_joints` (from the 12 core joints) via `exercises_save`, or restore starter rubrics by removing a stale `<data_dir>/exercises/<id>.json` override you no longer want. Labels and cards do not need to be re-labeled. If zero-joint training is genuinely intended, pass `method_config` with `allow_zero_fault_supervision` set to true (and `allow_unmapped_faults` true for unmapped custom IDs) to `train_start`.
- `val` empty on `train_start`: when `val` has 0 clips, Protocol P3 selects the winner on a deterministic person-level holdout from `train` (never `test`) and then refits that winner on 100% of `train` for export (`selection.refit_on_full_train: true` in `benchmark_report.json`). Small exercise groups (≤5 people) round `split_val_ratio: 0.15` `val` to 0; run `splits_auto` with a larger `val_ratio` before locking test if a fixed `val` split is desired.

## Training Refused with mixed_pose_models or bundle_pose_model_mismatch (P4)
- `train_start` checks `pose_model_sha256` provenance on contributing dot tables **before** locking the test split. On failure it returns a `GuardrailError` (`reason_code`, `details` listing model groups/video IDs, and `suggested_tools`) and leaves `test_split_locked` unchanged.
- Follow `suggested_tools` to self-heal in one step — re-extract only mismatched videos with one registered model: MCP `extract_dots` with `pose_model_id` and `reextract_mismatched: true` (dot tables already matching that model SHA are skipped), or CLI `motions extract --pose-model-id movenet_thunder --reextract-mismatched --wait`.
- If mixing seeing models is intentional, pass `allow_mixed_pose_models: true` to `train_start` (CLI `motions train --allow-mixed-pose-models --wait`); this is stamped into run provenance metadata and should not be done casually.

## Slice 2 & 3 Guardrail Failures (Custom Methods, Test Budget, External Dots)
All of these return a structured `GuardrailError` JSON (`error`, `reason_code`, `details`, `suggested_tools`) preserved verbatim over MCP (`isError: true`):
- **`custom_methods_disabled` (HTTP 400 on `train_start`):** A custom `method` was requested while `allow_custom_training_methods` is `false`. Enable it on a trusted local loopback workbench via `settings_set` (`allow_custom_training_methods: true`) or CLI `motions settings set allow_custom_training_methods=true`, or fall back to `method: \"builtin\"`. Neither `test_split_locked` nor any run directory is changed on refusal.
- **`custom_method_non_loopback` (HTTP 400 on `train_start`):** The server is bound to a non-loopback address (for example `0.0.0.0` on a LAN). Custom Python methods are never allowed off loopback, even with `allow_custom_training_methods: true`. Restart the server on `127.0.0.1` / `::1` (or use `method: \"builtin\"` / re-save the method via `methods_save` on a loopback instance).
- **Custom method not found or missing Python packages (HTTP 400):** Save the method first with `methods_save` (check exact `name` via `methods_list`; `\"builtin\"` is reserved) and install any declared `packages` into the training Python venv (`motions setup python --wait` sets up the base environment). Package names must match `^[A-Za-z0-9_.-]+$` and are probed with `importlib.util.find_spec` only.
- **`accelerator_not_usable` (HTTP 400 on `train_start` with explicit `device: \"cuda\"` or `\"mps\"`):** The requested accelerator failed detection or self-test. The `GuardrailError` includes `details.requested_device`, `details.accelerator`, `details.fix`, and `suggested_tools`; `test_split_locked` and any run directory are unchanged. Follow `suggested_tools`: repair with `environment_setup_python` (`cuda: \"cuda\"` or CLI `motions setup python --cuda cuda --cuda-channel auto --wait`), re-check with `server_health(refresh_accelerator=true)` (\"Try again\", CLI `motions setup check`), or train on CPU with `train_start(device=\"cpu\")` / `motions train --device cpu`. With `device: \"auto\"` training is not blocked: it warns with the cause and fix and continues on CPU (`gpu_warning` in job stats and logs; use `pipeline_status.accelerator` for current state).
- **`test_budget_exhausted` (HTTP 400 on `runs_evaluate` with `split: \"test\"`, or `train_start`):** Locked-test budget `test_budget.used` reached `test_budget.limit` (default 10 from `settings.max_test_evals_per_lock`) for the current test-set `fingerprint`. Inspect `test_budget` via `pipeline_status` or `runs_list` (`GET /api/runs`). Prefer iterating on `val` with `runs_evaluate` (default `split: \"val\"`); only override deliberately with `acknowledge_test_reuse: true`. Never request `split: \"train\"` — it is rejected with 400.
- **`external_dots_not_shippable` (HTTP 400 on `runs_promote` or blocked training promotion):** The run has `external_dots_only: true` because it trained on external landmark imports (`dots_import`) whose `pose_model_id` is an unbacked `external:*` descriptor (no matching registered ONNX weights). Research/offline use (`signals_compute`, `reps_propose`, labeling, offline metrics) is unaffected. To produce a shippable model, register the real ONNX seeing model (`models_register` or `models_catalog` → `models_download`), re-extract canonical dot tables with `extract_dots` (`reextract_mismatched: true`), and train a fresh run with `train_start`.
- **`dots_import` 400 validation errors:** Missing or blank `source.licence` → supply a real licence string and explicit `commercial_ok` (default `false`). Scores outside `0.0..=1.0` after dividing by `score_divisor` → pass `source.score_divisor` (e.g. `100.0` for 0–100 scores). Non-increasing `timestamp_ms`, ragged per-frame `keypoints` lengths, unknown canonical `joint_map` keys, out-of-range source indices, more than 20,000 frames per call (split into shorter clips or use CLI `--file` per clip segment), or an existing dot table without `overwrite: true` are all rejected up front with 400.

## Training Sessions vs. Experiment Lines (ADR-038)
The workbench has two nested organizing layers. They look similar — neither is a folder of raw copies — but they solve different problems. The MCP server now exposes **80 tools** in total.

- **Training session — a completely separate empty workspace (Steps 1–8).** Think of it as a brand-new project notebook. A new Training session starts genuinely empty: its own videos, body dots, person splits, rep cards, labels, runs, and locked test split, with its own Step-by-step readiness (`pipeline_status`) and champion run. Use it when you want a clean slate (for example, a different dataset, a different seeing model, or a fresh study) without touching the current data. Every data directory belongs to exactly one Training session; the original connected directory migrates in place as `session_0001` (“Main Training session”) with no files moved.
  - MCP: `training_sessions_list` to see every session (`is_connected: true` marks the one this MCP connection is bound to), `training_sessions_get` (`session_id`) for one session's full context, and `training_sessions_create` (`title`, optional `notes`) to create a genuinely empty independent Steps 1–8 workspace. **Creating a session does NOT switch this MCP connection** — it stays bound to the connected session, so pass `session_id` explicitly (for example `training_sessions_get`) or open the new session in a new process/connection. Rename, archive/unarchive, or annotate with `training_sessions_update` (`session_id` plus optional `title`, `status` `\"active\"`/`\"archived\"`, `notes`).
  - CLI: `motions sessions list`, `motions sessions get <id>`, `motions sessions create --title \"New Study\"`, `motions sessions context <id>`, and `motions sessions open <id>` (prints launch info, `serve_cmd` and switch-safety flags without starting or stopping any engine). To actually work inside another session, run its printed `serve_cmd` (`motions serve --data-dir \"<session-data-dir>\" --port-fallback`) or use the browser session popover (`POST /api/training-sessions/{id}/open`), which spawns a separate sibling engine.
  - Resources: `motions://training-sessions/{id}/context` reads the same context as `training_sessions_get` as JSON text.
  - Guarded storage actions through `training_sessions_update` (never combine `purge` and `maintenance`, and never combine either with `title`/`status`/`notes`): always run the matching dry-run first. Session purge: pass `session_id` plus `purge: \"dry_run\"` to inspect blockers, then `purge: \"apply\"` with `purge_confirm: \"<session_id>\"` (must exactly equal `session_id`) to permanently delete an archived session; PURGE is only for archived sessions and is never allowed for the connected session, catalog root/default session, or while the target session engine is running. Catalog storage maintenance: pass `session_id` only to locate the workbench URL plus `maintenance: \"dry_run\"`, then `maintenance: \"apply\"`; it applies to the whole catalog's shared media and dot-cache stores. The shared immutable model store is not swept (`model_store_excluded: true` in the report) because its content-addressed ONNX blobs are shared catalog assets outside the session-owned GC candidate set.
- **Experiment line — a branch inside one Training session (shares Steps 1–6).** Think of a git branch or worktree forked from earlier runs. A line does **not** copy videos, dots, splits, or labels: by default it follows the session's shared Steps 1–6 data (drift is reported when the session data changes), shares the session's test-split lock and live champion, and only adds its own starting point (parent runs), working brief, and decision log. Use it to try a hypothesis (\"continue from run_0007 with a lower learning rate\") without polluting the Main history or starting a new empty project. The migration Main line is `line_0001`.
  - MCP: `experiment_lines_list` (optional `status` filter: `\"active\"`/`\"paused\"`/`\"completed\"`/`\"archived\"`), `experiment_lines_get` (`line_id`) for the two-level context (starting point, working brief, lineage, evidence, constraints, recent decisions), `experiment_lines_create` (`title` required; optional `goal`, `base_run_ids`, `data_mode` `\"follow_session\"`/`\"pinned\"`, `data_scope`, `recipe`, `working_brief`, `next_action`, `rationale`), `experiment_lines_update` (`line_id` plus optional `title`, `goal`, `status`, `outcome` `\"promoted\"`/`\"rejected\"`/`\"inconclusive\"`/`\"superseded\"`, `clear_outcome`, `data_scope`, `recipe`, `working_brief`, `next_action`, `decision_rationale`, `decision_evidence_run_ids`, `decision_strategy`) to update the brief, archive/restore via `status`, and append decisions, and `experiment_lines_delete` (`line_id`) to delete an empty non-Main line (refuses Main or lines with runs; archive those instead). Lineage (`base_run_ids`, `data_mode`, session) is immutable after creation.
  - `data_mode`: `\"follow_session\"` (default) means newly matching session videos/labels contribute; `\"pinned\"` freezes the contributing video/label IDs and hashes at creation — missing historical inputs are then reported as incomplete rather than silently reproducible.
  - CLI: `motions lines list` and `motions lines create --title \"Fine-tune LR sweep\"`, plus `motions lines context <id>`, `motions lines update <id>`, and `motions lines delete <id>` (empty non-Main lines only).
  - Resources: `motions://training-sessions/{id}/lines/{line_id}/context` reads the line context when `{id}` matches the connected session. Because one MCP connection is bound to one Training session, a line URI naming a different session returns a helpful error explaining the binding — use `experiment_lines_get` for the connected session's lines or reconnect to that session.
- **Scoping everyday tools to a line:** `pipeline_status` accepts optional `line_id`, `runs_list` accepts optional `line_id` and `strategy`, and `train_start` accepts optional `line_id`, `strategy` (`\"from_scratch\"` default / `\"continue\"`), `parent_run_ids`, and `rationale`. Combine parent runs with `runs_combine` (`parent_run_ids`, `strategy` `\"ensemble\"`/`\"weight_average\"`/`\"distill\"`, plus optional `line_id`, `config`, `epochs`, `seed`, `device`, `rationale`, `force_promote`, `acknowledge_test_reuse`, `wait`, `timeout_secs`; CLI: `motions runs combine --strategy ensemble --parent-run run_0001`). Parents must belong to the connected Training session; cross-session lineage is refused server-side.
- **Start-of-session habit:** use the compact session/line/next-action snapshot supplied by the browser/TUI handoff or MCP `prompts/get`; refresh `server_health` + scoped `pipeline_status` only when facts are stale or missing. Identify the connected session (`training_sessions_list`, `is_connected: true`), inspect the relevant line summary (`experiment_lines_list` / `experiment_lines_get`), pass `session_id`/`line_id` explicitly from then on, and keep the line's working brief and decisions current with `experiment_lines_update`. Read full session/line context and individual `runs_get` reports only when the task needs them — never inject every run report into context up front.

## Testing vs. Training
- Quick evaluation clips in **Testing** use isolated storage (`testing_videos/`, `testing_dots/`).
- Commands: `motions testing list|import|extract|delete|eval` (MCP: `testing_videos_list`, `testing_videos_import`, `testing_videos_extract`, `testing_videos_delete`, `testing_videos_evaluate`).
- Import + extract in one step: CLI `motions testing import --path /path/clip.mp4 --extract` and MCP `testing_videos_import(path=..., extract=true)`. TUI Testing `a` defaults `Extract Dots After Import` on (matching Desktop **Add Video**), `Enter` evaluates with the default judging engine from settings (ONNX trained bundle unless changed), and `b` runs **Angle Rules** immediately when no bundle is loaded.

## Terminal UI (TUI) Navigation & Updates
- TUI mirrors the Desktop workstation: **Training** (Overview + 8 numbered steps), **Testing**, **Settings** (5 categories starting on **AI Agents & System**), and **Activity** (background jobs + audit log). Press `1`–`4` to jump to a main view, `[` / `]` or `←` / `→` to move between Training steps or Settings categories, `j`/`k` to move within lists, `/` for the Command Palette, `A` for the AI-agent handoff prompt for the current step, `Ctrl+B` to collapse the sidebar, `o` to open the GUI for video scrubbing, and `?` for context help.
- Starting a background job in the TUI keeps you on the current screen (a live job strip shows progress and last log line). Update commands: `motions update` (or `motions update status`) reads cached status without a network call; `motions update check` (add `--force` to bypass cache) queries GitHub Releases; `motions update prefs --auto-check true` and MCP `updates_status` / `updates_prefs` manage update preferences.
- If `engine=\"onnx\"` and no trained bundle is loaded, evaluation fails clearly with no silent fallback to Angle Rules.

## Updating & Where Your Data Lives
- Program binaries and user data live in **separate folders**, so updating `motions-lab` runs in place and never deletes your videos, dots, labels, models, runs, bundles, settings, or Python `.venv`:
  - **Windows:** binaries in `%LOCALAPPDATA%\\motions-lab` (NSIS) or `C:\\Program Files\\motions-lab` (MSI); data in `%APPDATA%\\org.motions.lab`.
  - **macOS:** app in `/Applications/motions-lab.app`; data in `~/Library/Application Support/org.motions.lab`.
  - **Linux:** binaries in `/usr/bin` (`.deb`) or your AppImage path; data in `~/.local/share/org.motions.lab`.
- If an older installer asks to uninstall first, keep **Delete the application data** unchecked.
",
    },
];

/// Returns all built-in guide topics in display order.
pub fn list_topics() -> &'static [GuideTopic] {
    TOPICS
}

/// Looks up one topic by id (case-insensitive).
pub fn get_topic(topic: &str) -> Option<&'static GuideTopic> {
    let needle = topic.trim().to_ascii_lowercase();
    TOPICS.iter().find(|t| t.id == needle)
}

/// Looks up one topic by MCP resource URI (`motions://guide/<id>`).
pub fn get_topic_by_uri(uri: &str) -> Option<&'static GuideTopic> {
    let needle = uri.trim();
    TOPICS.iter().find(|t| t.uri == needle)
}

/// Returns the combined Markdown for one topic or `"all"`.
pub fn render_guide_markdown(topic: &str) -> Result<String, String> {
    let needle = topic.trim().to_ascii_lowercase();
    if needle.is_empty() || needle == "overview" {
        return Ok(TOPICS[0].markdown.to_string());
    }
    if needle == "all" {
        let joined = TOPICS
            .iter()
            .map(|t| t.markdown.trim())
            .collect::<Vec<_>>()
            .join("\n\n---\n\n");
        return Ok(format!("{joined}\n"));
    }
    get_topic(&needle)
        .map(|t| t.markdown.to_string())
        .ok_or_else(|| {
            format!(
                "unknown guide topic '{topic}' (expected one of: overview, quickstart, labeling, troubleshooting, all)"
            )
        })
}

/// Returns a structured JSON payload for HTTP, CLI, and MCP tool callers.
pub fn render_guide_json(topic: &str) -> Result<Value, String> {
    let needle = topic.trim().to_ascii_lowercase();
    let effective = if needle.is_empty() {
        "overview".to_string()
    } else {
        needle
    };
    let available: Vec<&'static str> = TOPICS
        .iter()
        .map(|t| t.id)
        .chain(std::iter::once("all"))
        .collect();
    if effective == "all" {
        let markdown = render_guide_markdown("all")?;
        return Ok(json!({
            "topic": "all",
            "title": "motions-lab Complete Manual",
            "uri": "motions://guide/all",
            "markdown": markdown,
            "available_topics": available,
        }));
    }
    let Some(t) = get_topic(&effective) else {
        return Err(format!(
            "unknown guide topic '{topic}' (expected one of: overview, quickstart, labeling, troubleshooting, all)"
        ));
    };
    Ok(json!({
        "topic": t.id,
        "title": t.title,
        "uri": t.uri,
        "summary": t.summary,
        "markdown": t.markdown,
        "available_topics": available,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_all_four_topics_and_looks_up_by_id_and_uri() {
        let topics = list_topics();
        assert_eq!(topics.len(), 4);
        for t in topics {
            assert_eq!(get_topic(t.id).map(|x| x.uri), Some(t.uri));
            assert_eq!(get_topic_by_uri(t.uri).map(|x| x.id), Some(t.id));
            assert!(t.markdown.contains("motions-lab"));
        }
        let all = render_guide_json("all").unwrap();
        assert_eq!(all["topic"], json!("all"));
        let md = all["markdown"].as_str().unwrap();
        assert!(md.contains("Overview & Core Rules"));
        assert!(md.contains("Quickstart"));
        assert!(md.contains("Rep Labeling"));
        assert!(md.contains("Troubleshooting"));
        assert!(render_guide_json("nope").is_err());
    }

    #[test]
    fn quickstart_manifest_example_matches_real_top_level_schema() {
        let md = render_guide_markdown("quickstart").unwrap();
        let start = md.find("```json\n").expect("json fence start") + "```json\n".len();
        let rest = &md[start..];
        let end = rest.find("\n```").expect("json fence end");
        let parsed: Value = serde_json::from_str(&rest[..end]).expect("valid manifest JSON");
        assert!(parsed.get("dataset").and_then(Value::as_str).is_some_and(|s| !s.is_empty()));
        assert!(parsed.get("licence").and_then(Value::as_str).is_some_and(|s| !s.is_empty()));
        assert!(parsed.get("commercial_ok").and_then(Value::as_bool).is_some());
        let videos = parsed.get("videos").and_then(Value::as_array).expect("videos array");
        assert!(!videos.is_empty());
        assert!(videos[0].get("path").and_then(Value::as_str).is_some());
        assert!(videos[0].get("person_id").and_then(Value::as_str).is_some());
        assert!(videos[0].get("exercise_id").and_then(Value::as_str).is_some());
    }
}
