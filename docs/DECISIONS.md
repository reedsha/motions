# DECISIONS.md — Architecture Decision Records

Each decision uses a short ADR format:
- **Status:** `ACCEPTED` (locked in), `PROPOSED` (recommended, waiting for confirmation), or `OPEN` (needs investigation or choice).

---

## Accepted Decisions

### ADR-001 — Two-model split (Seeing + Bridge + Judging)
- **Status:** `ACCEPTED`
- **Context:** Raw video varies wildly by room, lighting, and clothing. Training directly on video pixels requires massive datasets and risks leaking privacy.
- **Decision:** Split into a ready-made general pose model (dots per frame), a deterministic bridge layer, and a skeleton-space judging model that never sees pixels.
- **Trade-offs:** The seeing model sets the ceiling (e.g., 2D dots miss subtle lumbar arching), but movement models are tiny, fast, private, and reusable across exercises.

### ADR-002 — Rust + Python stack (Rust-first, Python-minimal)
- **Status:** `ACCEPTED`
- **Context:** We need fast on-device/local inference and one shared bridge, while still using standard PyTorch tools for training models like JEPA.
- **Decision:** Build the core bridge (`motions-core`), ONNX runner (`motions-inference`), and workbench server (`motions-workbench`) in **Rust**. Restrict **Python** strictly to offline training, evaluation, and ONNX export inside `training/`.
- **Trade-offs:** Rust takes slightly more effort upfront than Go, but gives fast zero-pause inference, direct ONNX Runtime support, mobile-reusable core code, and direct PyO3 sharing with Python.

### ADR-003 — Full Workbench built on reusable `motions-core`
- **Status:** `ACCEPTED`
- **Context:** The user wants the full workbench (Training + Testing/Labeling pages) early, while keeping the future product app clean.
- **Decision:** Build the workbench inside this repo on top of `motions-core` and `motions-inference`. The future product app remains separate and shares only the ONNX bundle, `manifest.json`, and `motions-core`.
- **Trade-offs:** More UI work early than CLI-only scripts; keep labeling UI pragmatic (e.g., fast rep-clip clinician buttons rather than building a full custom frame-by-frame editor from scratch).

### ADR-004 — Code-enforced person-level train/val/test splits
- **Status:** `ACCEPTED`
- **Context:** Splitting random clips from the same person inflates accuracy scores because the model memorizes body shapes.
- **Decision:** Every recording requires a `person_id`, and split validation code in `motions-core` must reject any split where a `person_id` appears in more than one partition.
- **Trade-offs:** Requires tracking anonymous person IDs during import; prevents false-positive evaluation results.

### ADR-005 — Three-way benchmark before adopting JEPA
- **Status:** `ACCEPTED`
- **Context:** Self-supervised models like JEPA can fail quietly or underperform simple baselines at small data sizes.
- **Decision:** Evaluate (1) fixed angle-threshold rules, (2) a plain supervised sequence model, and (3) JEPA (SIGReg) on identical person-level splits.
- **Trade-offs:** Slightly more baseline work up front, but guarantees complexity only ships if it clearly wins.

### ADR-006 — Clock-time resampling & gravity-preserving robust scaling in the bridge
- **Status:** `ACCEPTED`
- **Context:** Real cameras drop/vary FPS (e.g., 15–60 fps), rotating the spine straight up erases whether someone is lying flat vs. standing, and dividing by instantaneous 2D torso length explodes toward infinity when a person bends toward the camera.
- **Decision:** Resample windows by **clock timestamp** (linear interpolation), keep **gravity/horizon orientation intact** (and expose torso angle explicitly), and normalize scale using a **stable multi-bone median length** over recent frames with a minimum floor.
- **Trade-offs:** Slightly more bridge math (~150 lines) than naive frame-buffer division, but avoids silent corruption across real devices and exercises.

---

## Proposed & Open Decisions (Awaiting Phase 2 / Phase 4)

## Accepted Decisions

### ADR-007 — Workbench UI: Rust `axum` local server + browser UI
- **Status:** `ACCEPTED`
- **Context:** Options were (a) local Rust server + browser UI, (b) pure-Rust desktop window (`egui`), or (c) Tauri desktop wrapper. Current Linux host has no GTK/WebKit dev headers or local display/webcam attached in shell.
- **Decision:** Local Rust `axum` server serving a lightweight browser UI. Gives smooth HTML5 video scrubbing, `<canvas>` overlays, and browser webcam support with zero extra OS desktop libraries, and stays Rust-first on the backend.
- **Trade-offs:** Opens in a browser tab rather than a standalone OS window; can always be wrapped in Tauri later if needed.

### ADR-009 — Starter exercises & Day-1 data/licence audit
- **Status:** `ACCEPTED`
- **Context:** A few hundred clinician-scored reps spread across 10+ exercises leaves too few reps per exercise to evaluate fairly. Public datasets vary in raw RGB availability and commercial licences.
- **Decision:** Start with **3 diverse exercises**: `squat`, `glute_bridge`, and `bird_dog` (covering upright bending, lying-down hip lift, and horizontal quadruped balance). Record the Day-1 licence audit in [`ARCHITECTURE.md`](ARCHITECTURE.md): **MobiPhysio** (raw RGB, CC BY 4.0 paper/open data — requires consent/privacy review before commercial use; some derivative repos are CC BY-NC), **Rehab-Pile** (skeletons only, mixed source licences), and **KERAAL** (raw RGB + skeletons, **CC-BY-NC-SA** — blocked for commercial training without permission).
- **Trade-offs:** Fewer exercises at first, but each person-level split gets enough reps for trustworthy benchmarking.

### ADR-010 — Connecting reference sets to phase, reps, and form errors
- **Status:** `ACCEPTED`
- **Context:** "Small heads for phase/reps/quality/which joint is off" and "only a reference set per exercise" work differently: a generic head cannot automatically know phases or faults for a brand-new unseen exercise.
- **Decision (Hybrid):** Use **embedding template matching** (comparing live encoder outputs against an exercise's reference recordings) for phase alignment, rep progress, and overall similarity — then attach optional lightweight per-exercise/exercise-conditioned heads for specific clinical faults once labeled data exists.
- **Trade-offs:** Slightly more evaluation logic than a single classifier head, but cleanly supports adding new exercises before large fault-labeled datasets exist.

### ADR-011 — Judging window length & sample rate
- **Status:** `ACCEPTED`
- **Context:** A 2-second window (60 frames @ 30 fps) is often too short to capture a single slow 4–8 second physio or Pilates rep.
- **Decision:** Make window parameters configurable in `manifest.json`, defaulting in `motions-core` to **`5000 ms` duration, `60` steps, `12.0 Hz`, `100 ms` live stride**.
- **Trade-offs:** Same compute cost as 2 seconds @ 30 fps while covering slow clinical reps cleanly.

## Proposed & Open Decisions

### ADR-008 — Seeing-model shootout & mini-clip evaluation
- **Status:** `PROPOSED` *(software shootout engine complete; awaiting real lying-down side-view footage)*
- **Context:** RTMPose (`body7`/`body8`/`halpe26`) is top-down (requires 2 models + tracking) and trained on a cocktail including AIC/MPII (commercial-use ambiguity for pretrained weights). **YOLOv8/11-pose** is **AGPL-3.0** (blocked for closed-source commercial shipping without a paid Ultralytics Enterprise License). Lying-down side views frequently cause left/right limb swapping.
- **Decision (recommended):** Use the implemented `PoseBackend` trait and `motions-infer shootout` CLI to test commercially clean **1-stage** candidates — **RTMO** (Apache-2.0, COCO 17-pt) and **MoveNet** (Apache-2.0, 17-pt) — alongside pure-COCO **RTMPose** (Apache-2.0, 17-pt). Flag RTMPose `body7`/`body8`/`halpe26` as research/shootout-only unless commercially clean weights are verified. Evaluate on ~150 frames grouped as **short continuous mini-clips** (e.g., 10 × 15 frames) plus automated bone-length/jump flicker checks.
- **Trade-offs:** Final shipping model choice waits on Phase 2 shootout results on local lying-down side-view footage.

### ADR-012 — Self-supervised shootout: JEPA (SIGReg) vs. Masked Autoencoder (MAE)
- **Status:** `OPEN` *(both trainers implemented for real local dot tables; synthetic data removed; awaiting real clinician-scored clips)*
- **Context:** A pure JEPA predicts abstract summaries, so it cannot directly fill in missing `(x, y)` dots for visual debugging, and needs more data than supervised models.
- **Decision:** Both `SkeletonJEPA` (SIGReg) and `SkeletonMAE` are implemented in `training/models.py` and benchmarked alongside `baseline_1_rust_angle_rules` and `baseline_2_supervised_tcn` inside `training/train_and_eval.py` on real clinician-labeled recordings from `project_index.json`. Final winner selection waits on real clinician-scored recordings (`ADR-005`).

### ADR-013 — Agent-operated pipeline & LLM labeling
- **Status:** `ACCEPTED` *(Phase 7 implemented & verified 2026-12-27)*
- **Context:** The owner wants AI agents to run the entire Training side (import, dots, splits, rep evidence, labeling, calibration, training, bundle, settings); humans use only the **Testing** view. Public datasets only, so patient privacy is out of scope, while dataset licence tracking (Rule #6) still applies.
- **Decision:** (1) Keep all logic in `motions-workbench`, exposed via a thin `motions` CLI (JSON stdout, exit codes `0`/`1`/`2`/`3`, `X-Motions-Actor` audit log) and `motions mcp` (27-tool stdio MCP server returning task-card PNGs as base64 images). (2) "Code measures, LLM judges": `motions-core::reps` + `evidence.rs` build deterministic rep task cards (`grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`, `task.json`) with embedded DejaVu Sans fonts; LLMs answer per-fault `yes`/`no`/`cant_tell` against versioned `rubrics/<exercise>.json` files. (3) Label v2 stores provenance, per-fault verdicts, optional `gold_reference`, and status (`proposed`, `accepted`, `disputed`, `gold`); a leased queue with strict answer checker, code-metric contradiction flagging, and 2–3-way consensus filters labels. (4) Both agent-driven MCP and built-in batch auto-labeler (`openai_compat` & `gemini`) share one validation/consensus path; calibration (`motions label calibrate`) measures per-fault accuracy & Cohen's kappa on person-split gold labels and can auto-disable unreliable faults. (5) Training uses `accepted`/`gold` labels only (preferring `gold` on test) and records `label_summary` in `benchmark_report.json` and `manifest.json`. (6) UI turns Training, Labeling, and Settings into read-only monitors with Manual Override/Edit unlocks; Testing stays unchanged.
- **Trade-offs:** Adds PNG/text rendering crates (`image`, `imageproc`, `ab_glyph`, `base64`) to workbench/CLI (`motions-core` remains zero-extra-deps). Final calibration numbers still depend on running against a real public dataset with expert labels.
