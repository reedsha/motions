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
1. **Seeing Model** — Download a verified catalog pose model (`movenet_thunder` / `movenet_lightning`) or register a local `.onnx`.
2. **Videos** — Import local clips (with `person_id`, `exercise_id`, `licence`, `commercial_ok`).
3. **Body Dots** — Extract checksummed dot tables using the active seeing model.
4. **Person Splits** — Assign people (never random clips) to `train` / `val` / `test`.
5. **Rep Cards** — Detect reps and generate evidence cards (`grid.png`, `chart.png`, `reference.png`, `clip.mp4`, `metrics.json`).
6. **Labels** — Score reps against versioned `rubrics/<exercise>.json` (`squat`, `glute_bridge`, `bird_dog`) via MCP vision loop, batch auto-labeler, or human review.
7. **Train** — Benchmark Angle Rules vs. Supervised TCN vs. JEPA (SIGReg) vs. MAE on locked person-level splits; save a versioned run snapshot; auto-promote only when locked-test `combined_score` beats/ties the active champion.
8. **Verified Bundle** — Verify SHA-256 checksums and load the ONNX bundle into **Testing**.

## Non-Negotiable Rules
- **Strict person-level splits:** A `person_id` in `test` must never appear in `train` or `val`.
- **Test split lock:** `train_start` permanently locks the test split once pre-flight checks pass.
- **Licence tracking:** Record `licence` and `commercial_ok` for every imported video/dataset.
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

## 1. Check Readiness & Set Up Python
- MCP: `server_health` + `pipeline_status`
- CLI: `motions setup status --human`
- If `environment.python_training_ready` is `false`, run:
  - MCP: `environment_setup_python(cuda=\"auto\", wait=false)`
  - CLI: `motions setup python --wait`
  - UI: **Settings › AI Agents & System › Set Up Python Env**
  - This creates `training/.venv`, auto-installs CUDA/MPS/CPU PyTorch + core deps + the bundled `abi3-py311` `motions_py` wheel, and verifies imports.

## 2. Download or Register a Seeing Model
- MCP: `models_catalog` → `models_download(model_id=\"movenet_thunder\")`
- CLI: `motions models catalog` → `motions models download movenet_thunder --wait`

## 3. Import Videos or a Dataset Manifest
- Single clip: `videos_import` / `motions videos import --path /path/to/clip.mp4 --person-id p01 --exercise-id squat --licence \"CC BY 4.0\" --commercial-ok true`
- Batch manifest: `dataset_import` / `motions dataset import --file manifest.json`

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
Starter exercise IDs: `squat`, `glute_bridge`, `bird_dog`.

## 4. Extract Body Dots
- MCP: `extract_dots` (optional `video_ids`, `skip_existing: true`)
- CLI: `motions extract --skip-existing --wait`

## 5. Assign Person-Level Splits
- MCP: `splits_auto(train_ratio=0.7, val_ratio=0.15, seed=42)` (exercise-stratified at the person level so each exercise gets both `train` and `test` people when possible)
- CLI: `motions splits auto --train-ratio 0.7 --val-ratio 0.15 --seed 42`
- Do **not** lock the test split manually unless ready (`train_start` locks it automatically once pre-flight checks pass).

## 6. Propose Rep Cards & Label
- MCP: `reps_propose` → check `pipeline_status.by_exercise` for per-exercise × split counts → see `motions_guide(topic=\"labeling\")`
- CLI: `motions reps propose --wait`

## 7. Train & Benchmark
- MCP: `train_start(epochs=12)`
- CLI: `motions train --epochs 12 --wait`
- `training/train_and_eval.py` auto-selects CUDA → MPS → CPU (`--device auto`), benchmarks Angle Rules vs. Supervised TCN vs. JEPA (SIGReg) vs. MAE (with `per_exercise` metrics in `benchmark_report.json`), saves a snapshot under `<data_dir>/runs/<run_id>/`, and auto-promotes only on locked-test win/tie.

## 8. Verify, Load & Inspect Runs
- MCP: `runs_list`, `bundle_verify`, `bundle_load`, `runs_promote`
- CLI: `motions runs list --human`, `motions bundle verify`, `motions bundle load`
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
   - `split` is optional (`train`, `val`, or `test`) — handy to finish held-out `test` reps first.
   - `image_format` defaults to `\"jpeg\"` (5–10× smaller than PNG, keeping `chart.png` crisp). After viewing an exercise's `reference.png` once, pass `include_reference: false` to save tokens.
3. Inspect `grid.png`, `chart.png`, and `metrics.json`.
4. Submit per-fault verdicts (`yes`, `no`, or `cant_tell`) with short frame evidence via `label_submit` (`rubric_version` and `card_sha256` are optional and auto-filled from the card when omitted).
5. If stopping early, call `label_release` to return any leased rep back to the queue.
- If `reps_propose` misses a rep on a tricky clip, use `label_create` (`motions label create`) as a direct escape hatch.
- To view a rep's images without acquiring a lease, call `reps_inspect`.

## Option B — Batch Auto-Labeler (Requires API Key Env)
- Check `server_health.configured_api_key_envs` for available provider keys (`openai_compat` or `gemini`).
- Run `label_autolabel` (CLI: `motions label autolabel --wait`).

## Consensus, Disputes & Calibration
- **Consensus:** When `consensus_min_votes` independent votes agree and do not contradict code-measured faults, the label becomes `accepted`. Disagreements or code contradictions become `disputed`.
- **Disputes:** List via `label_disputed` and resolve with `label_resolve` (both humans and agents can resolve; `source` and `resolved_by` are recorded).
- **Gold Calibration:** Import expert gold labels (`label_import_gold`) and run `label_calibrate` (`apply: false` first to inspect accuracy and Cohen's kappa). Any fault auto-disabled by `apply: true` can be re-enabled via `rubrics_set_fault`.
- **Training filter:** Training uses only `accepted` and `gold` labels (preferring `gold` on the locked test split).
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
- Run `environment_setup_python` (MCP), `motions setup python --wait` (CLI), press `E` in the TUI System tab, or click **Set Up Python Env** in **Settings › AI Agents & System**.
- `motions-lab` bundles an `abi3-py311` `motions_py` wheel (works on Python 3.11+) inside `training/wheels/` and auto-detects NVIDIA CUDA (`cu124`) or Apple MPS.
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

## Testing vs. Training
- Quick evaluation clips in **Testing** use isolated storage (`testing_videos/`, `testing_dots/`).
- Commands: `motions testing list|import|extract|delete|eval` (MCP: `testing_videos_*`).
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
