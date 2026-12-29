//! JSON-RPC 2.0 stdio MCP (Model Context Protocol) server for `motions` (`2025-03-26` / `2024-11-05`).
//!
//! Reads newline-delimited JSON-RPC messages from `stdin`, writes responses to `stdout`
//! (never any non-protocol output on stdout), and delegates every tool to the running
//! workbench HTTP server through [`MotionsClient`] ("one brain, many doors").

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};

pub use crate::MotionsClient;
use crate::client::ClientError;
use crate::client::encode_path_segment;
use crate::set_dotted_key;

pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
pub const MCP_LEGACY_PROTOCOL_VERSION: &str = "2024-11-05";
pub const MCP_SERVER_NAME: &str = "motions-mcp";
pub const DEFAULT_WAIT_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_JOBS_WAIT_TIMEOUT_SECS: u64 = 30;

fn build_server_instructions(client: &MotionsClient) -> String {
    let autostart_note = if client.autostart_enabled() {
        "\nNote: If using the `motions-lab` desktop app, keep it open (or enable Background Server Auto-Start) while agents connect over HTTP `/mcp`. If using the standalone `motions` CLI (auto-start enabled), your first stdio tool call starts the local server automatically and humans can open the UI with `motions ui`."
    } else {
        "\nNote: Keep the `motions-lab` desktop app open while agents connect over HTTP `/mcp` (or run `motions ui` / `motions server status|start|stop|restart` if the standalone `motions` CLI is installed)."
    };
    format!(
        "motions MCP server drives a private, on-device physiotherapy/Pilates movement-evaluation workbench (videos never leave this computer).\n\
         Connected workbench: {} | Actor: {}\n\
         \n\
         ONBOARDING & WORKING WITH THE USER (follow this whenever a user asks to use motions):\n\
         1) First call `server_health` AND `pipeline_status` before making assumptions. Check `environment` (`ffmpeg_available`, `python_training_ready`, `training_scripts_ready`, `motions_cli_on_path`), `active_pose_model_id`, `counts`, `bundle_loaded`, `configured_api_key_envs`, and `next_action`. Need the full manual, dataset manifest JSON schema, labeling loop, or troubleshooting? Call `motions_guide` (topics: `overview`, `quickstart`, `labeling`, `troubleshooting`, `all`) or read MCP resources `motions://guide/*`.\n\
         2) Explain in plain, everyday English what `motions` does (trains a local movement-judging model in 8 steps: Seeing Model -> Videos -> Body Dots -> Person Splits -> Rep Cards -> Labels -> Train -> Verified Bundle), what is already ready on this machine, and if anything is missing (e.g., `ffmpeg` or Python training venv — call `environment_setup_python` if `python_training_ready` is false).\n\
         3) Ask the user concise, helpful questions before downloading models, importing data, or launching long jobs:\n\
            - What do you want to do right now (start a new training run, import videos, review/label reps, inspect/roll back training runs, or check an exported bundle)?\n\
            - Which exercises are you working on (starter rubrics exist for `squat`, `glute_bridge`, `bird_dog`)?\n\
            - Where are your local video files or dataset manifest JSON, and is the dataset licence cleared for your intended use?\n\
            - For Step 6 labeling, do you want this agent to visually inspect rep task cards via MCP (`label_next_task`), or run the batch auto-labeler (`label_autolabel`) using a configured API key — and do you have clinician gold labels for calibration?\n\
         4) Confirm before irreversible or destructive steps (`splits_lock`, `train_start`, `videos_delete`, `labels_delete`, `runs_promote`, `runs_delete`, `label_calibrate(apply=true)`) unless the user explicitly asked for them.\n\
         \n\
         TOOL USAGE RULES:\n\
         - For slow background jobs (`models_download`, `extract_dots`, `reps_propose`, `label_autolabel`, `train_start`), prefer `wait: false` (default) and monitor with `jobs_wait` (30s bounded default with `notifications/progress`), `jobs_get`, or `jobs_cancel`.\n\
         - Always pass a non-empty `model` name to `label_next_task`. To save context on multi-rep sessions, pass `include_reference: false` after viewing an exercise reference once and `image_format: \"jpeg\"`. Call `label_release` if you must give back a leased rep.\n\
         - List tools (`videos_list`, `reps_list`, `labels_list`, `label_disputed`, `jobs_list`, `runs_list`) return paginated compact envelopes by default.\n\
         - Use `reps_inspect` to view `grid.png`/`chart.png` without acquiring a lease, and `rubrics_set_fault` to re-enable any fault disabled by `label_calibrate(apply=true)`. Note: `train_start` permanently locks the test split once pre-flight checks pass, saves a versioned snapshot, and auto-promotes to live `bundle/` only when locked-test `combined_score` beats or ties the active champion (use `runs_list`/`runs_promote` to inspect or roll back).{autostart_note}",
        client.server(),
        client.actor()
    )
}

/// Returns the guided MCP prompts exposed by `prompts/list`.
pub fn prompt_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "motions_get_started",
            "description": "Inspect local readiness and pipeline status, explain motions in plain language, and ask the user the right questions on how to proceed.",
            "arguments": [
                {
                    "name": "user_goal",
                    "description": "Optional goal stated by the user (e.g., train a squat model, label reps, check readiness)",
                    "required": false
                }
            ]
        }),
        json!({
            "name": "motions_run_training_pipeline",
            "description": "Step-by-step playbook to run the full 8-step local motions training pipeline with checkpoints and licence/split guardrails.",
            "arguments": [
                {
                    "name": "exercise_id",
                    "description": "Optional target exercise ID (e.g., squat, glute_bridge, bird_dog)",
                    "required": false
                },
                {
                    "name": "dataset_path",
                    "description": "Optional path to a local dataset manifest JSON or folder of videos",
                    "required": false
                }
            ]
        }),
        json!({
            "name": "motions_label_reps",
            "description": "Guided vision-labeling workflow using leased task cards, exercise rubrics, JPEG payload optimization, and consensus checks.",
            "arguments": [
                {
                    "name": "model",
                    "description": "Optional model identifier for independent vote tracking",
                    "required": false
                },
                {
                    "name": "exercise_id",
                    "description": "Optional exercise filter (e.g., squat, glute_bridge, bird_dog)",
                    "required": false
                }
            ]
        }),
    ]
}

fn get_prompt_messages(name: &str, args: &Value) -> Result<Value, (i64, String)> {
    let arg_str = |key: &str| -> Option<String> {
        args.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    match name {
        "motions_get_started" => {
            let goal = arg_str("user_goal")
                .map(|g| format!("The user mentioned this goal: \"{g}\".\n"))
                .unwrap_or_default();
            Ok(json!({
                "description": "Onboard the user to motions, verify local readiness, and ask clear next-step questions.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "{goal}Please help me get started with the `motions` MCP workbench:\n\
                                 1. Call `server_health` and `pipeline_status` right now.\n\
                                 2. Summarize in plain, everyday English what `motions` does, what is already set up on my machine (including `ffmpeg`, Python training environment, active seeing model, imported videos, labels, and loaded bundle), and what is still missing.\n\
                                 3. Do NOT start downloads, imports, or training yet — instead ask me the right 3–4 short questions so we agree on how to proceed (target exercise(s), where my local videos/dataset live and their licence, preferred labeling method, and whether I want to run step-by-step or end-to-end)."
                            )
                        }
                    }
                ]
            }))
        }
        "motions_run_training_pipeline" => {
            let ex = arg_str("exercise_id").unwrap_or_else(|| "squat / glute_bridge / bird_dog".to_string());
            let ds = arg_str("dataset_path")
                .map(|p| format!("Dataset path provided: `{p}`.\n"))
                .unwrap_or_default();
            Ok(json!({
                "description": "Guided 8-step motions training pipeline execution.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "{ds}Guide me through the `motions` 8-step training pipeline for exercise(s): {ex}.\n\
                                 1. Call `server_health` and `pipeline_status` to find the exact current step.\n\
                                 2. Check dataset licence compliance (`commercial_ok`) and strict person-level splits before locking the test split.\n\
                                 3. Run background jobs with `wait: false` and track them with `jobs_wait`.\n\
                                 4. Pause to confirm with me before irreversible steps (`splits_lock`, `train_start`, `runs_promote`).\n\
                                 5. After training finishes, compare the new run against previous runs (`runs_list`) and verify the exported bundle (`bundle_verify`)."
                            )
                        }
                    }
                ]
            }))
        }
        "motions_label_reps" => {
            let model = arg_str("model").unwrap_or_else(|| "<your-model-name>".to_string());
            let ex = arg_str("exercise_id")
                .map(|e| format!(" filtered to exercise `{e}`"))
                .unwrap_or_default();
            Ok(json!({
                "description": "Guided rep vision-labeling session.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "Start a rep labeling session{ex} using reviewer model `{model}`:\n\
                                 1. Call `label_summary` and `rubrics_list` first to see queue counts and active rubric faults.\n\
                                 2. Pull tasks with `label_next_task(model=\"{model}\", image_format=\"jpeg\")`. After viewing an exercise's `reference.png` once, pass `include_reference: false` to keep context lean.\n\
                                 3. Inspect `grid.png`, `chart.png`, and `metrics.json`, answer every active LLM fault (`yes`, `no`, or `cant_tell`) with frame evidence, and call `label_submit`.\n\
                                 4. If a session stops early, call `label_release` on any unfinished lease. Report consensus counts and any disputed reps (`label_disputed`) at the end."
                            )
                        }
                    }
                ]
            }))
        }
        other => Err((-32602, format!("Unknown MCP prompt '{other}'"))),
    }
}

fn schema(props: Value, required: &[&str]) -> Value {
    if required.is_empty() {
        json!({ "type": "object", "properties": props, "additionalProperties": false })
    } else {
        json!({ "type": "object", "properties": props, "required": required, "additionalProperties": false })
    }
}

fn prop_str(desc: &str) -> Value {
    json!({ "type": "string", "description": desc })
}

fn prop_bool(desc: &str, default: bool) -> Value {
    json!({ "type": "boolean", "description": desc, "default": default })
}

fn prop_int(desc: &str) -> Value {
    json!({ "type": "integer", "description": desc })
}

fn prop_int_range(desc: &str, min: Option<i64>, max: Option<i64>) -> Value {
    let mut obj = Map::new();
    obj.insert("type".to_string(), json!("integer"));
    obj.insert("description".to_string(), json!(desc));
    if let Some(lo) = min {
        obj.insert("minimum".to_string(), json!(lo));
    }
    if let Some(hi) = max {
        obj.insert("maximum".to_string(), json!(hi));
    }
    Value::Object(obj)
}

fn tool_with_hints(
    name: &str,
    description: &str,
    input_schema: Value,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    open_world: bool,
) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema,
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "idempotentHint": idempotent,
            "openWorldHint": open_world,
        }
    })
}

fn tool_ro(name: &str, description: &str, input_schema: Value) -> Value {
    tool_with_hints(name, description, input_schema, true, false, true, false)
}

fn tool_rw(name: &str, description: &str, input_schema: Value, idempotent: bool) -> Value {
    tool_with_hints(name, description, input_schema, false, false, idempotent, false)
}

fn tool_open(name: &str, description: &str, input_schema: Value, idempotent: bool) -> Value {
    tool_with_hints(name, description, input_schema, false, false, idempotent, true)
}

fn tool_destructive(name: &str, description: &str, input_schema: Value, idempotent: bool) -> Value {
    tool_with_hints(name, description, input_schema, false, true, idempotent, false)
}

/// Returns the 61 MCP tool definitions exposed by `tools/list`.
pub fn tool_definitions() -> Vec<Value> {
    vec![
        tool_ro(
            "server_health",
            "Read workbench server health, loaded bundle metadata, test_split_locked, active_pose_model_id, entity counts, and names-only configured_api_key_envs (GET /api/health).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "pipeline_status",
            "Show Training pipeline readiness steps and the exact next action (both CLI command and mcp_tool/mcp_args) via GET /api/pipeline/status.",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "videos_list",
            "List imported videos with optional filters and pagination (GET /api/videos). Returns {total, offset, limit, has_more, videos}.",
            schema(
                json!({
                    "split": { "type": "string", "enum": ["train", "val", "test"], "description": "Optional split filter" },
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "person_id": prop_str("Optional person_id filter"),
                    "has_dots": prop_bool("Optional filter: true for videos with extracted dot tables, false for those without", false),
                    "limit": prop_int_range("Max videos to return (default 100, max 500)", Some(1), Some(500)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_rw(
            "videos_import",
            "Import a single local video file via POST /api/videos/import.",
            schema(
                json!({
                    "path": prop_str("Path to local video file on disk"),
                    "person_id": prop_str("Anonymous person identifier (enforced for strict person-level splits)"),
                    "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog"),
                    "is_reference": prop_bool("Mark this video as a good-form reference clip (generates reference.png on task cards)", false),
                    "camera_view": { "type": "string", "enum": ["side", "front", "other"], "description": "Optional camera view tag" },
                    "dataset": prop_str("Optional source dataset name"),
                    "licence": prop_str("Optional dataset licence string (e.g. CC-BY-4.0)"),
                    "commercial_ok": prop_bool("Optional commercial-use licence flag", false),
                    "skip_existing": prop_bool("If true, skip and return existing entry when this file path is already imported (default false)", false)
                }),
                &["path", "person_id", "exercise_id"],
            ),
            false,
        ),
        tool_rw(
            "videos_update",
            "Update metadata on an imported video via PATCH /api/videos/{video_id}. Respects locked test split.",
            schema(
                json!({
                    "video_id": prop_str("Video ID to update"),
                    "person_id": prop_str("Updated person_id"),
                    "exercise_id": prop_str("Updated exercise_id"),
                    "split": { "type": "string", "enum": ["train", "val", "test"], "description": "Updated split assignment (blocked for test once split is locked)" },
                    "is_reference": prop_bool("Mark or unmark as a good-form reference video", false),
                    "camera_view": { "type": "string", "enum": ["side", "front", "other"], "description": "Updated camera view tag" },
                    "dataset": prop_str("Updated dataset name"),
                    "licence": prop_str("Updated licence string"),
                    "commercial_ok": prop_bool("Updated commercial-use licence flag", false)
                }),
                &["video_id"],
            ),
            true,
        ),
        tool_destructive(
            "videos_delete",
            "Delete an imported video along with its labels, dot table, and rep task cards (DELETE /api/videos/{video_id}). Refused with 409 for test-split videos once test_split_locked is true.",
            schema(
                json!({ "video_id": prop_str("Video ID to delete") }),
                &["video_id"],
            ),
            false,
        ),
        tool_ro(
            "videos_dots_summary",
            "Inspect pose-model provenance (pose_model_id, SHA-256, skeleton_id), frame count, and keypoint confidence stats for a video's dot table without streaming raw coordinates (GET /api/videos/{video_id}/dots/summary).",
            schema(
                json!({ "video_id": prop_str("Video ID whose dot table should be summarized") }),
                &["video_id"],
            ),
        ),
        tool_rw(
            "dataset_import",
            "Import a public dataset from either a manifest JSON file (`manifest_path`) OR an inline manifest (`dataset`, `licence`, `commercial_ok`, `videos`, optional `root_dir`) via POST /api/datasets/import.",
            schema(
                json!({
                    "manifest_path": prop_str("Path to dataset manifest JSON file on disk (alternative to inline fields)"),
                    "dataset": prop_str("Inline dataset name (when omitting manifest_path)"),
                    "licence": prop_str("Inline licence string (when omitting manifest_path)"),
                    "commercial_ok": prop_bool("Inline commercial-use licence flag (required when omitting manifest_path)", false),
                    "root_dir": prop_str("Optional base directory for relative inline video paths"),
                    "skip_missing": prop_bool("If true, skip entries whose video file is missing on disk instead of failing the batch (default false)", false),
                    "videos": {
                        "type": "array",
                        "description": "Inline list of video records (alternative to manifest_path)",
                        "items": {
                            "type": "object",
                            "required": ["path", "person_id", "exercise_id"],
                            "properties": {
                                "path": prop_str("Video file path"),
                                "person_id": prop_str("Anonymous person identifier"),
                                "exercise_id": prop_str("Exercise ID"),
                                "camera_view": { "type": "string", "enum": ["side", "front", "other"] },
                                "is_reference": prop_bool("Reference clip flag", false)
                            }
                        }
                    }
                }),
                &[],
            ),
            true,
        ),
        tool_rw(
            "extract_dots",
            "Start body-dot pose extraction (POST /api/jobs/extract). Prefer wait=false (default) and poll jobs_get for slow runs; when wait=true, MCP defaults to timeout_secs=120.",
            schema(
                json!({
                    "video_id": prop_str("Optional single video ID to extract (defaults to all videos with a registered pose model)"),
                    "video_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional non-empty list of video IDs to extract" },
                    "pose_model_path": prop_str("Optional override path to local ONNX pose model"),
                    "skip_existing": prop_bool("Skip videos whose dot table already exists on disk", false),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer polling jobs_get for slow jobs)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_rw(
            "splits_auto",
            "Automatically assign person-level train/val/test splits (POST /api/splits/auto). Respects locked test split.",
            schema(
                json!({
                    "train_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Optional train ratio override" },
                    "val_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Optional validation ratio override" },
                    "seed": prop_int_range("Optional split seed override", Some(0), None)
                }),
                &[],
            ),
            true,
        ),
        tool_destructive(
            "splits_lock",
            "Permanently lock the test split (POST /api/splits/lock) so no video can move into or out of test.",
            schema(json!({}), &[]),
            true,
        ),
        tool_rw(
            "reps_propose",
            "Find repetitions and build rep evidence task cards (grid.png, chart.png, metrics.json, task.json) via POST /api/jobs/reps. Prefer wait=false (default) and poll jobs_get; when wait=true, MCP defaults to timeout_secs=120.",
            schema(
                json!({
                    "video_id": prop_str("Optional video ID to propose reps for (defaults to all videos with dot tables)"),
                    "keyframes": prop_int_range("Optional keyframes per card (5..=12)", Some(5), Some(12)),
                    "overwrite": prop_bool("Rebuild existing cards", false),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer polling jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_ro(
            "reps_list",
            "List existing rep evidence task cards with pagination and compact mode (GET /api/reps). Defaults to compact=true (omits duplicated rubric object per card) and limit=50.",
            schema(
                json!({
                    "video_id": prop_str("Optional video ID filter"),
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "split": { "type": "string", "enum": ["train", "val", "test"], "description": "Optional split filter" },
                    "compact": prop_bool("Strip duplicated full rubric from each item, keeping rubric_version and code_faults_yes (default true)", true),
                    "limit": prop_int_range("Max task cards to return (default 50, max 500)", Some(1), Some(500)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_ro(
            "reps_inspect",
            "Inspect one rep task card (task.json, optional metrics.json, and optional grid/chart/reference images as MCP image blocks) WITHOUT acquiring a label lease.",
            schema(
                json!({
                    "rep_id": prop_str("Rep/task-card ID to inspect (e.g. vid_123_r0)"),
                    "include_images": prop_bool("Download and attach card images as MCP image blocks", true),
                    "include_reference": prop_bool("Include reference image when present on the card (default true; pass false after seeing reference once)", true),
                    "image_format": { "type": "string", "enum": ["png", "jpeg"], "description": "Encoding for grid/reference images (default jpeg — 5-10x smaller than png; chart.png stays PNG)" },
                    "include_metrics": prop_bool("Also include full metrics.json in the text payload", false)
                }),
                &["rep_id"],
            ),
        ),
        tool_ro(
            "rubrics_list",
            "List all versioned exercise rubrics (GET /api/rubrics).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "rubrics_get",
            "Get one exercise rubric by exercise_id (GET /api/rubrics/{exercise_id}).",
            schema(
                json!({ "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog") }),
                &["exercise_id"],
            ),
        ),
        tool_destructive(
            "rubrics_set_fault",
            "Enable or disable auto_label_enabled on one LLM-decided rubric fault in rubrics/<exercise_id>.json on disk (PATCH /api/rubrics/{exercise_id}/faults/{fault_id}). Useful to re-enable a fault disabled by label_calibrate(apply=true).",
            schema(
                json!({
                    "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog"),
                    "fault_id": prop_str("LLM-decided fault ID inside that rubric"),
                    "auto_label_enabled": prop_bool("Set true to enable LLM auto-labeling for this fault, or false to disable it", true)
                }),
                &["exercise_id", "fault_id", "auto_label_enabled"],
            ),
            true,
        ),
        tool_rw(
            "label_next_task",
            "Lease the next available rep from the label queue (GET /api/label-tasks/next). Requires a non-empty `model` name for independent vote tracking. Pass include_reference=false after viewing an exercise reference once, and image_format='jpeg' to shrink image payloads.",
            schema(
                json!({
                    "model": prop_str("Required non-empty model name of this reviewer (used for lease & independent-vote tracking)"),
                    "actor": prop_str("Optional actor override (defaults to MCP client actor)"),
                    "exercise_id": prop_str("Optional filter by exercise_id"),
                    "split": { "type": "string", "enum": ["train", "val", "test"], "description": "Optional split filter (e.g. 'test' to label held-out test reps first)" },
                    "include_images": prop_bool("Download and attach card images as MCP image blocks", true),
                    "include_reference": prop_bool("Include reference image when present on the card (default true; pass false after seeing reference once)", true),
                    "image_format": { "type": "string", "enum": ["png", "jpeg"], "description": "Encoding for grid/reference images (default png; jpeg shrinks payload 5-10x)" }
                }),
                &["model"],
            ),
            false,
        ),
        tool_rw(
            "label_release",
            "Release an active label task lease early (POST /api/label-tasks/{rep_id}/release) so another reviewer or label_autolabel can claim it immediately.",
            schema(
                json!({
                    "rep_id": prop_str("Rep/task-card ID whose lease should be released"),
                    "model": prop_str("Optional reviewer model name to match on the active lease"),
                    "actor": prop_str("Optional actor override (defaults to MCP client actor)")
                }),
                &["rep_id"],
            ),
            true,
        ),
        tool_rw(
            "label_submit",
            "Submit a label answer for a leased rep to POST /api/label-tasks/{rep_id}/submit. Pass answer fields at top level (`model`, `overall`, `faults`, optional `rubric_version` and `card_sha256` — auto-filled when omitted) or nested in `submission`.",
            schema(
                json!({
                    "rep_id": prop_str("Rep/task-card ID from label_next_task lease"),
                    "submission": { "type": "object", "description": "Optional full SubmitLabelRequest object; top-level fields override or substitute for this" },
                    "model": prop_str("Reviewer model name (must match lease model for this vote)"),
                    "overall": { "type": "string", "enum": ["good", "needs_work"], "description": "Overall rep quality" },
                    "faults": {
                        "type": "array",
                        "description": "One answer per active LLM-decided rubric fault (never code faults)",
                        "items": {
                            "type": "object",
                            "required": ["fault_id", "verdict", "confidence", "reason"],
                            "properties": {
                                "fault_id": { "type": "string" },
                                "verdict": { "type": "string", "enum": ["yes", "no", "cant_tell"] },
                                "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "evidence_frame": { "type": "integer", "minimum": 1, "description": "Optional 1-based keyframe tile number (required when verdict is yes; omit or pass null otherwise)" },
                                "reason": { "type": "string", "minLength": 5 }
                            }
                        }
                    },
                    "rubric_version": prop_str("Required rubric version matching rubric.rubric_version (e.g. \"1.0.0\")"),
                    "card_sha256": prop_str("Task card SHA-256 fingerprint from task.json"),
                    "actor": prop_str("Actor override (defaults to MCP client actor)"),
                    "prompt_version": prop_str("Prompt version (defaults to v1)"),
                    "boundaries_ok": prop_bool("Whether rep boundaries cleanly capture one rep", true),
                    "notes": prop_str("Optional notes"),
                    "raw_response": { "type": "string", "description": "Optional raw text response preserved for provenance" }
                }),
                &["rep_id"],
            ),
            true,
        ),
        tool_ro(
            "label_summary",
            "Get label queue counts by status bucket (GET /api/label-tasks/summary).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "labels_list",
            "List saved rep labels with optional filters and pagination (GET /api/labels). Defaults to include_submissions=false (omitting raw_response blobs) and limit=50.",
            schema(
                json!({
                    "status": { "type": "string", "enum": ["proposed", "accepted", "disputed", "gold"], "description": "Optional status filter" },
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "video_id": prop_str("Optional video_id filter"),
                    "rep_id": prop_str("Optional rep_id filter"),
                    "include_submissions": prop_bool("Include full individual submissions & raw_response objects (default false; returns submission_count instead)", false),
                    "limit": prop_int_range("Max labels to return (default 50, max 500)", Some(1), Some(500)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_rw(
            "label_create",
            "Directly create an accepted rep label for a video timestamp range (POST /api/labels) — useful escape hatch when reps_propose finds 0 reps on a tricky clip. Auto-fills person_id and exercise_id from video_id when omitted.",
            schema(
                json!({
                    "video_id": prop_str("Imported video ID"),
                    "start_ms": prop_int("Rep start timestamp in ms"),
                    "end_ms": prop_int("Rep end timestamp in ms (> start_ms)"),
                    "quality": { "type": "string", "enum": ["good", "needs_work"], "description": "Overall rep quality" },
                    "person_id": prop_str("Optional person_id (auto-filled from video_id when omitted)"),
                    "exercise_id": prop_str("Optional exercise_id (auto-filled from video_id when omitted)"),
                    "fault_joints": { "type": "array", "items": { "type": "string" }, "description": "Optional list of fault/joint names" },
                    "notes": prop_str("Optional label notes")
                }),
                &["video_id", "start_ms", "end_ms", "quality"],
            ),
            false,
        ),
        tool_destructive(
            "labels_delete",
            "Delete a saved rep label by label_id (DELETE /api/labels/{label_id}).",
            schema(
                json!({ "label_id": prop_str("Label ID (lbl_...) to delete") }),
                &["label_id"],
            ),
            false,
        ),
        tool_ro(
            "label_disputed",
            "List labels whose status is disputed (convenience alias for labels_list with status='disputed'). Defaults to include_submissions=false and limit=50.",
            schema(
                json!({
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "video_id": prop_str("Optional video_id filter"),
                    "rep_id": prop_str("Optional rep_id filter"),
                    "include_submissions": prop_bool("Include full individual submissions & raw_response objects (default false)", false),
                    "limit": prop_int_range("Max labels to return (default 50, max 500)", Some(1), Some(500)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_rw(
            "label_resolve",
            "Resolve a disputed label (POST /api/labels/{label_id}/resolve). Flags source='agent' for agent:* actors and source='human' otherwise (plus resolved_by). When resolving a fault-level dispute, pass fault_verdicts too so disagreed faults do not remain cant_tell.",
            schema(
                json!({
                    "label_id": prop_str("Label ID (lbl_...) to resolve"),
                    "overall": { "type": "string", "enum": ["good", "needs_work"], "description": "Corrected overall quality" },
                    "status": { "type": "string", "enum": ["accepted", "gold"], "description": "Target status (default accepted)" },
                    "notes": prop_str("Resolution notes"),
                    "actor": prop_str("Optional actor override (defaults to MCP client actor; agent:* records source='agent')"),
                    "fault_verdicts": {
                        "type": "array",
                        "description": "Optional explicit per-fault verdicts (recommended when resolving a fault dispute)",
                        "items": {
                            "type": "object",
                            "required": ["fault_id", "decided_by", "verdict", "confidence", "reason"],
                            "properties": {
                                "fault_id": { "type": "string" },
                                "decided_by": { "type": "string", "enum": ["code", "llm"] },
                                "verdict": { "type": "string", "enum": ["yes", "no", "cant_tell"] },
                                "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "evidence_frame": { "type": "integer", "minimum": 1, "description": "Optional 1-based keyframe tile number" },
                                "reason": { "type": "string" }
                            }
                        }
                    }
                }),
                &["label_id", "overall"],
            ),
            true,
        ),
        tool_open(
            "label_autolabel",
            "Run the built-in batch vision-LLM auto-labeler job on the server (POST /api/jobs/autolabel). Useful for a second independent reviewer vote. Fails fast on 401/403/404 and fails the job if 0 tasks were labeled. Prefer wait=false (default) and poll jobs_get; when wait=true, MCP defaults to timeout_secs=120.",
            schema(
                json!({
                    "provider": { "type": "string", "enum": ["openai_compat", "gemini"], "description": "Vision LLM provider" },
                    "model": prop_str("Model name (e.g. gpt-4o-mini or gemini-2.5-flash)"),
                    "api_key_env": prop_str("Name of environment variable on the workbench server holding the API key (never pass the secret key itself)"),
                    "base_url": prop_str("Optional custom API base URL"),
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "max_tasks": prop_int_range("Optional max number of task cards to label (default 50)", Some(1), None),
                    "max_retries": prop_int_range("Optional retries on 429/5xx (default 2)", Some(0), None),
                    "delay_ms": prop_int_range("Optional delay between requests in ms (default 200)", Some(0), None),
                    "actor": prop_str("Optional actor name (defaults to agent:autolabel)"),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer polling jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &["provider", "model", "api_key_env"],
            ),
            false,
        ),
        tool_rw(
            "label_import_gold",
            "Import expert gold labels from a JSON file path or inline `labels` array via POST /api/labels/gold/import.",
            schema(
                json!({
                    "path": prop_str("Path to a gold labels JSON file on disk (either an array or {\"labels\": [...]})"),
                    "labels": {
                        "type": "array",
                        "description": "Inline expert gold labels (alternative to path)",
                        "items": {
                            "type": "object",
                            "required": ["video_id", "start_ms", "end_ms", "overall"],
                            "properties": {
                                "rep_id": prop_str("Optional rep task card ID"),
                                "video_id": prop_str("Imported video ID"),
                                "start_ms": prop_int("Rep start timestamp in ms"),
                                "end_ms": prop_int("Rep end timestamp in ms (> start_ms)"),
                                "overall": { "type": "string", "enum": ["good", "needs_work"] },
                                "faults": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["fault_id", "verdict"],
                                        "properties": {
                                            "fault_id": prop_str("Rubric fault ID"),
                                            "verdict": { "type": "string", "enum": ["yes", "no", "cant_tell"] },
                                            "reason": prop_str("Optional expert note")
                                        }
                                    }
                                },
                                "notes": prop_str("Optional label notes")
                            }
                        }
                    }
                }),
                &[],
            ),
            true,
        ),
        tool_destructive(
            "label_calibrate",
            "Compute (and optionally apply) calibration of agent labels against expert gold labels (POST /api/label-tasks/calibrate). Warning: apply=true writes auto_label_enabled=false into tracked rubrics/<exercise>.json files on disk (reversible via rubrics_set_fault).",
            schema(
                json!({
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "kappa_threshold": { "type": "number", "minimum": -1.0, "maximum": 1.0, "description": "Minimum Cohen's kappa for auto-labeling (default 0.60)" },
                    "min_samples": prop_int_range("Minimum check-half sample count (default 5)", Some(1), None),
                    "seed": prop_int_range("Optional deterministic person-split seed (default 42)", Some(0), None),
                    "apply": prop_bool("Disable auto_label_enabled on failing LLM faults in rubric files on disk", false)
                }),
                &[],
            ),
            true,
        ),
        tool_ro(
            "label_calibration_get",
            "Read the latest saved calibration report without recomputing (GET /api/label-tasks/calibration).",
            schema(json!({}), &[]),
        ),
        tool_destructive(
            "train_start",
            "Start training + benchmark + versioned ONNX bundle snapshot (POST /api/jobs/train). Permanently locks the test split once pre-flight checks pass, saves the snapshot under runs/<run_id>/, and auto-promotes to live bundle/ only when the locked-test score beats or ties the current champion unless force_promote=true. Prefer wait=false (default) and use jobs_wait/jobs_get.",
            schema(
                json!({
                    "epochs": prop_int_range("Optional training epochs override (1..=200)", Some(1), Some(200)),
                    "force_promote": prop_bool("Promote to live bundle/ even if the locked-test score is lower than the current champion (default false)", false),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer jobs_wait/jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_ro(
            "runs_list",
            "List saved versioned training runs newest-first with locked-test scores, promotion status, git_commit, and active_run_id (GET /api/runs).",
            schema(
                json!({
                    "limit": prop_int_range("Max runs to return (default 50, max 200)", Some(1), Some(200)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_ro(
            "runs_get",
            "Inspect one saved training run and its full benchmark_report.json (GET /api/runs/{run_id}).",
            schema(
                json!({ "run_id": prop_str("Training run ID (e.g. run_0001)") }),
                &["run_id"],
            ),
        ),
        tool_destructive(
            "runs_promote",
            "Promote or roll back the live shipping bundle/ and Testing view to a verified saved training run snapshot (POST /api/runs/{run_id}/promote).",
            schema(
                json!({ "run_id": prop_str("Training run ID to promote (e.g. run_0001)") }),
                &["run_id"],
            ),
            true,
        ),
        tool_destructive(
            "runs_delete",
            "Delete a non-active archived or superseded training run snapshot from disk (DELETE /api/runs/{run_id}). Refuses to delete the active live champion.",
            schema(
                json!({ "run_id": prop_str("Archived or superseded training run ID to delete") }),
                &["run_id"],
            ),
            false,
        ),
        tool_ro(
            "jobs_list",
            "List background jobs newest-first with pagination and truncated logs (GET /api/jobs). Defaults to limit=20 and max_logs=10.",
            schema(
                json!({
                    "status": { "type": "string", "enum": ["queued", "running", "succeeded", "failed", "cancelled"], "description": "Optional job status filter" },
                    "kind": prop_str("Optional job kind filter (e.g. extract_dots, reps, autolabel, train_benchmark, download_model)"),
                    "limit": prop_int_range("Max jobs to return (default 20, max 200)", Some(1), Some(200)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None),
                    "max_logs": prop_int_range("Max trailing log lines per job (default 10, max 500)", Some(0), Some(500))
                }),
                &[],
            ),
        ),
        tool_ro(
            "jobs_get",
            "Get full status, progress, stats, and logs for one background job (GET /api/jobs/{job_id}).",
            schema(
                json!({ "job_id": prop_str("Job ID returned by a job-starting tool") }),
                &["job_id"],
            ),
        ),
        tool_ro(
            "jobs_wait",
            "Wait up to timeout_secs (default 30, max 120) for an existing background job to finish, emitting notifications/progress updates when _meta.progressToken is supplied.",
            schema(
                json!({
                    "job_id": prop_str("Job ID returned by a job-starting tool"),
                    "timeout_secs": prop_int_range("Maximum seconds to wait (default 30, max 120)", Some(1), Some(120))
                }),
                &["job_id"],
            ),
        ),
        tool_destructive(
            "jobs_cancel",
            "Cancel a queued or running background job cleanly (POST /api/jobs/{job_id}/cancel).",
            schema(
                json!({ "job_id": prop_str("Active job ID to cancel") }),
                &["job_id"],
            ),
            false,
        ),
        tool_ro(
            "bundle_verify",
            "Verify an ONNX judging bundle on disk before loading (GET /api/bundle/verify; defaults to configured bundle_dir).",
            schema(
                json!({ "dir": prop_str("Optional bundle directory path to verify before loading") }),
                &[],
            ),
        ),
        tool_rw(
            "bundle_load",
            "Load a verified ONNX judging bundle into server memory (POST /api/bundle/load).",
            schema(
                json!({ "dir": prop_str("Optional bundle directory override") }),
                &[],
            ),
            true,
        ),
        tool_ro(
            "benchmark_get",
            "Read the latest benchmark report (GET /api/benchmark).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "models_catalog",
            "List curated downloadable Apache-2.0 seeing models (GET /api/models/catalog).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "models_list",
            "List installed/registered seeing models and the active_pose_model_id (GET /api/models?with_active=true).",
            schema(json!({}), &[]),
        ),
        tool_open(
            "models_download",
            "Download and register an allowlisted seeing model by catalog ID (POST /api/models/download). Skips network re-download if already verified on disk. Pass catalog_id or model_id. Prefer wait=false (default) and poll jobs_get; when wait=true, MCP defaults to timeout_secs=120.",
            schema(
                json!({
                    "catalog_id": prop_str("Catalog model ID, e.g. movenet_lightning or movenet_thunder"),
                    "model_id": prop_str("Alias for catalog_id"),
                    "wait": prop_bool("Wait for download job to finish (default false; prefer polling jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            true,
        ),
        tool_rw(
            "models_register",
            "Register a local ONNX seeing (pose) model with SHA-256 verification and set it active (POST /api/models/register). Auto-detects input_size from the ONNX graph when omitted.",
            schema(
                json!({
                    "model_id": prop_str("Unique model identifier"),
                    "local_path": prop_str("Path to local .onnx pose model file on disk"),
                    "name": prop_str("Optional display name (defaults to model_id)"),
                    "skeleton_id": { "type": "string", "enum": ["coco17", "halpe26"], "description": "Skeleton layout (default coco17)" },
                    "licence": prop_str("Model/training-data licence string (default Apache-2.0)"),
                    "commercial_ok": prop_bool("Whether weights & training data permit commercial use (default false until verified)", false),
                    "expected_sha256": prop_str("Optional expected 64-char SHA-256 hex digest"),
                    "output_format": { "type": "string", "enum": ["simple_keypoints", "move_net17", "movenet17", "rtmo_coco17"], "description": "1-stage output tensor layout" },
                    "input_size": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional 4D input tensor shape (e.g. [1, 192, 192, 3] NHWC or [1, 3, 256, 256] NCHW); auto-detected from ONNX when omitted"
                    }
                }),
                &["model_id", "local_path"],
            ),
            true,
        ),
        tool_rw(
            "models_use",
            "Select the active registered seeing model (PUT /api/models/active).",
            schema(
                json!({ "model_id": prop_str("Registered model ID to activate") }),
                &["model_id"],
            ),
            true,
        ),
        tool_ro(
            "settings_get",
            "Read current workbench settings and runtime info (GET /api/settings).",
            schema(json!({}), &[]),
        ),
        tool_ro(
            "settings_schema",
            "Get type, range, and plain-English description for every editable setting (GET /api/settings/schema).",
            schema(json!({}), &[]),
        ),
        tool_rw(
            "settings_set",
            "Update settings via dotted keys with server-side range validation (PUT /api/settings). Supports dry_run=true to preview.",
            schema(
                json!({
                    "updates": { "type": "object", "description": "Map of dotted setting keys to values, e.g. {\"bridge.window.duration_ms\": 6000}" },
                    "pairs": { "type": "object", "description": "Alias for updates object" },
                    "key": prop_str("Single dotted setting key (alternative to updates; requires 'value')"),
                    "value": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "number" },
                            { "type": "integer" },
                            { "type": "boolean" }
                        ],
                        "description": "Value for single 'key' form"
                    },
                    "dry_run": prop_bool("Preview changes without saving", false)
                }),
                &[],
            ),
            true,
        ),
        tool_destructive(
            "settings_reset",
            "Reset all workbench settings to their defaults (POST /api/settings/reset).",
            schema(json!({}), &[]),
            true,
        ),
        tool_ro(
            "agent_log",
            "Read recent agent audit log entries (GET /api/agent-log?limit=N).",
            schema(
                json!({ "limit": prop_int_range("Maximum number of recent entries to return (default 200, max 2000)", Some(0), Some(2000)) }),
                &[],
            ),
        ),
        tool_ro(
            "testing_videos_list",
            "List isolated Testing-only clips that never enter Training datasets or splits (GET /api/testing/videos).",
            schema(json!({}), &[]),
        ),
        tool_rw(
            "testing_videos_import",
            "Copy a local video file into the isolated Testing-only sandbox (POST /api/testing/videos/import). Never affects Training datasets or splits.",
            schema(
                json!({
                    "path": prop_str("Path to local video file on disk"),
                    "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog (default squat)")
                }),
                &["path"],
            ),
            false,
        ),
        tool_rw(
            "testing_videos_extract",
            "Extract body dots for one isolated Testing clip using the active seeing model (POST /api/testing/videos/{video_id}/extract).",
            schema(
                json!({
                    "video_id": prop_str("Testing clip ID (testvid_...)"),
                    "wait": prop_bool("Wait for background extraction job to finish (default false)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &["video_id"],
            ),
            false,
        ),
        tool_destructive(
            "testing_videos_delete",
            "Delete an isolated Testing clip and its extracted dot table from disk (DELETE /api/testing/videos/{video_id}).",
            schema(
                json!({ "video_id": prop_str("Testing clip ID (testvid_...) to delete") }),
                &["video_id"],
            ),
            false,
        ),
        tool_ro(
            "testing_videos_evaluate",
            "Run full-clip judging evaluation on an extracted Testing clip (POST /api/testing/videos/{video_id}/evaluate). Never falls back silently when engine='onnx' and no bundle is loaded.",
            schema(
                json!({
                    "video_id": prop_str("Testing clip ID (testvid_...) with extracted body dots"),
                    "engine": { "type": "string", "enum": ["onnx", "baseline"], "description": "Optional engine override (defaults to settings.default_judging_engine)" },
                    "exercise_id": prop_str("Optional exercise_id override")
                }),
                &["video_id"],
            ),
        ),
        tool_ro(
            "updates_check",
            "Check GitHub Releases for newer motions-lab desktop or standalone CLI versions (POST /api/updates/check).",
            schema(
                json!({
                    "force": prop_bool("Bypass the 6-hour cache and query releases immediately (default true)", true)
                }),
                &[],
            ),
        ),
        tool_open(
            "updates_apply",
            "Download, SHA-256 verify, and install/open a motions-lab or standalone motions CLI update (POST /api/updates/apply). Always fails closed if SHA256SUMS.txt or matching checksum is missing or mismatches.",
            schema(
                json!({
                    "target": { "type": "string", "enum": ["auto", "cli", "desktop"], "description": "Target component to update (default auto)" },
                    "version": prop_str("Optional release tag or version (defaults to latest release)"),
                    "dry_run": prop_bool("Preview asset and expected SHA-256 without downloading or installing", false),
                    "launch_installer": prop_bool("Open DMG/EXE/MSI installer or folder after verification (default true)", true),
                    "wait": prop_bool("Wait for update job to complete (default false)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_open(
            "motions_guide",
            "Read the built-in motions-lab operating manual (overview & rules, 8-step quickstart + dataset manifest schema, rep labeling workflow, or troubleshooting). Call this first if you are unfamiliar with motions-lab.",
            schema(
                json!({
                    "topic": {
                        "type": "string",
                        "enum": ["overview", "quickstart", "labeling", "troubleshooting", "all"],
                        "description": "Guide topic to read (default overview)"
                    }
                }),
                &[],
            ),
            true,
        ),
        tool_open(
            "environment_setup_python",
            "Create or repair the local Python training venv (`training/.venv`), install PyTorch (auto CUDA/MPS/CPU), core deps (`numpy`, `onnx`, `onnxscript`, `onnxruntime`), and the bundled `motions_py` wheel, then verify imports (POST /api/environment/setup-python).",
            schema(
                json!({
                    "python_bin": prop_str("Optional path to a Python 3.11+ interpreter"),
                    "cuda": { "type": "string", "enum": ["auto", "cpu", "cuda"], "description": "PyTorch accelerator selection (default auto)" },
                    "recreate": prop_bool("Delete and recreate training/.venv from scratch (default false)", false),
                    "wait": prop_bool("Wait for setup job to complete (default false)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
    ]
}

fn compact_json(v: &Value) -> String {
    serde_json::to_string(v)
        .unwrap_or_else(|e| format!("{{\"error\":\"serialize failed: {e}\"}}"))
}

fn result_from_parts(content: Vec<Value>, is_error: bool) -> Value {
    json!({ "content": content, "isError": is_error })
}

fn text_block(text: impl Into<String>) -> Value {
    json!({ "type": "text", "text": text.into() })
}

fn image_block(bytes: &[u8], mime_type: &str) -> Value {
    json!({
        "type": "image",
        "data": STANDARD.encode(bytes),
        "mimeType": mime_type,
    })
}

fn ok_json(v: &Value) -> Value {
    result_from_parts(vec![text_block(compact_json(v))], false)
}

fn err_json(e: &ClientError) -> Value {
    result_from_parts(vec![text_block(compact_json(&e.to_json()))], true)
}

fn fail_msg(msg: impl Into<String>) -> Value {
    let m = msg.into();
    result_from_parts(
        vec![text_block(compact_json(&json!({ "error": m, "status": Value::Null })))],
        true,
    )
}

fn from_api(res: Result<Value, ClientError>) -> Value {
    match res {
        Ok(v) => ok_json(&v),
        Err(e) => err_json(&e),
    }
}

fn non_empty_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn wait_for_job_id(
    client: &MotionsClient,
    job_id: &str,
    timeout_secs: u64,
    on_progress: &mut dyn FnMut(f64, &str),
) -> Value {
    let start = Instant::now();
    let timeout = Duration::from_secs(timeout_secs);
    let path = format!("/api/jobs/{}", encode_path_segment(job_id));
    let mut last_progress: Option<u64> = None;
    let mut last_log: Option<String> = None;
    loop {
        let job = match client.get(&path) {
            Ok(j) => j,
            Err(e) => return err_json(&e),
        };
        let progress = job.get("progress").and_then(Value::as_f64).unwrap_or(0.0);
        let latest_log = job
            .get("logs")
            .and_then(Value::as_array)
            .and_then(|arr| arr.last())
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let progress_bits = progress.to_bits();
        if last_progress != Some(progress_bits) || last_log.as_deref() != Some(&latest_log) {
            on_progress(progress, &latest_log);
            last_progress = Some(progress_bits);
            last_log = Some(latest_log);
        }
        match job.get("status").and_then(Value::as_str).unwrap_or("") {
            "succeeded" => return ok_json(&job),
            "failed" | "cancelled" => {
                return result_from_parts(vec![text_block(compact_json(&job))], true);
            }
            _ => {}
        }
        if start.elapsed() >= timeout {
            let last_status = job.get("status").cloned().unwrap_or(Value::Null);
            let progress_val = job.get("progress").cloned().unwrap_or(Value::Null);
            let recent_logs: Vec<Value> = job
                .get("logs")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().rev().take(5).rev().cloned().collect())
                .unwrap_or_default();
            return result_from_parts(
                vec![text_block(compact_json(&json!({
                    "error": format!("timed out waiting for job {job_id} after {timeout_secs} seconds"),
                    "job_id": job_id,
                    "status": Value::Null,
                    "last_status": last_status,
                    "progress": progress_val,
                    "recent_logs": recent_logs,
                    "hint": "Job is still running on the workbench server. Call jobs_wait, jobs_get, or jobs_cancel with this job_id.",
                })))],
                true,
            );
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn start_or_wait_job(
    client: &MotionsClient,
    started: Result<Value, ClientError>,
    wait: bool,
    timeout_secs: u64,
    on_progress: &mut dyn FnMut(f64, &str),
) -> Value {
    let started = match started {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };
    if !wait {
        return ok_json(&started);
    }
    let Some(job_id) = started.get("job_id").and_then(Value::as_str) else {
        return fail_msg(format!(
            "job-start response did not include job_id: {started}"
        ));
    };
    wait_for_job_id(client, job_id, timeout_secs, on_progress)
}

fn timeout_arg(args: &Value) -> u64 {
    args.get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS)
}

fn release_lease_best_effort(client: &MotionsClient, rep_id: &str, actor: &str, model: &str) {
    let _ = client.post(
        &format!("/api/label-tasks/{}/release", encode_path_segment(rep_id)),
        &json!({ "actor": actor, "model": model }),
    );
}

fn strip_task_rubric(task: &mut Value) -> Option<Value> {
    task.as_object_mut()
        .and_then(|obj| obj.remove("rubric"))
        .filter(|v| !v.is_null())
}

/// Refreshes the task rubric against the live `/api/rubrics/{exercise_id}` endpoint so
/// calibration changes (`auto_label_enabled`) and rubric versions stay up to date while
/// preserving the card's pre-computed `code_faults`.
fn resolve_live_rubric(
    client: &MotionsClient,
    exercise_id: Option<&str>,
    embedded: Option<Value>,
) -> Value {
    let live_opt = exercise_id
        .filter(|s| !s.trim().is_empty())
        .and_then(|ex| client.get(&format!("/api/rubrics/{}", encode_path_segment(ex))).ok())
        .filter(Value::is_object);

    match (live_opt, embedded) {
        (Some(mut live), Some(emb)) => {
            if let Some(obj) = live.as_object_mut() {
                if let Some(cf) = emb.get("code_faults").filter(|v| !v.is_null()) {
                    obj.insert("code_faults".to_string(), cf.clone());
                }
                let llm_ids: Vec<Value> = obj
                    .get("faults")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter(|f| {
                                f.get("decided_by").and_then(Value::as_str) == Some("llm")
                                    && f.get("auto_label_enabled")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(true)
                            })
                            .filter_map(|f| f.get("id").cloned())
                            .collect()
                    })
                    .unwrap_or_default();
                obj.insert("llm_faults_to_answer".to_string(), Value::Array(llm_ids));
            }
            live
        }
        (Some(mut live), None) => {
            if let Some(obj) = live.as_object_mut() {
                let llm_ids: Vec<Value> = obj
                    .get("faults")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter(|f| {
                                f.get("decided_by").and_then(Value::as_str) == Some("llm")
                                    && f.get("auto_label_enabled")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(true)
                            })
                            .filter_map(|f| f.get("id").cloned())
                            .collect()
                    })
                    .unwrap_or_default();
                obj.insert("llm_faults_to_answer".to_string(), Value::Array(llm_ids));
            }
            live
        }
        (None, Some(emb)) => emb,
        (None, None) => Value::Null,
    }
}

fn label_next_task_tool(client: &MotionsClient, args: &Value) -> Value {
    let Some(model) = non_empty_str(args, "model") else {
        return fail_msg(
            "label_next_task requires a non-empty 'model' string (used for lease & independent-vote tracking)",
        );
    };
    let mut query: Vec<(&str, &str)> = vec![("model", model)];
    let actor_opt = non_empty_str(args, "actor");
    let exercise_id = non_empty_str(args, "exercise_id");
    if let Some(a) = actor_opt {
        query.push(("actor", a));
    }
    if let Some(e) = exercise_id {
        query.push(("exercise_id", e));
    }
    if let Some(sp) = non_empty_str(args, "split") {
        query.push(("split", sp));
    }
    let resp = match client.get_with_query("/api/label-tasks/next", &query) {
        Ok(r) => r,
        Err(e) => return err_json(&e),
    };

    let mut task = resp.get("task").cloned().unwrap_or(Value::Null);
    if task.is_null() {
        return ok_json(&resp);
    }

    let rep_id = task
        .get("rep_id")
        .and_then(Value::as_str)
        .or_else(|| resp.pointer("/lease/rep_id").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let lease_actor = resp
        .pointer("/lease/actor")
        .and_then(Value::as_str)
        .unwrap_or_else(|| actor_opt.unwrap_or(client.actor()))
        .to_string();
    let lease_model = resp
        .pointer("/lease/model")
        .and_then(Value::as_str)
        .unwrap_or(model)
        .to_string();
    let include_images = args
        .get("include_images")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_reference = args
        .get("include_reference")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let use_jpeg = non_empty_str(args, "image_format").unwrap_or("jpeg") != "png";
    let photo_mime = if use_jpeg { "image/jpeg" } else { "image/png" };
    let photo_query: &[(&str, &str)] = if use_jpeg { &[("format", "jpeg")] } else { &[] };

    // Move `rubric` out of `task` so we never send it twice, and refresh against the live rubric.
    let embedded_rubric = strip_task_rubric(&mut task);
    let task_exercise = task
        .get("exercise_id")
        .and_then(Value::as_str)
        .or(exercise_id);
    let rubric = resolve_live_rubric(client, task_exercise, embedded_rubric);

    let base = if rep_id.is_empty() {
        String::new()
    } else {
        format!("/api/label-tasks/{}/files", encode_path_segment(&rep_id))
    };
    let file_url = |key: &str, fname: &str| -> String {
        resp.pointer(&format!("/files_urls/{key}"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{base}/{fname}"))
    };

    // Fetch metrics.json best-effort so MCP reviewers receive the same keyframe tile index
    // and angle/smoothness summary as the built-in autolabeler.
    let card_metrics_opt = if !rep_id.is_empty() {
        client.get(&file_url("metrics", "metrics.json")).ok()
    } else {
        None
    };
    let keyframes_arr = card_metrics_opt
        .as_ref()
        .and_then(|m| m.get("keyframes"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let num_keyframes = keyframes_arr.len();
    let metrics_summary = card_metrics_opt
        .as_ref()
        .and_then(|m| m.get("metrics"))
        .cloned()
        .unwrap_or(Value::Null);
    let tile_range_hint = if num_keyframes > 0 {
        format!("1..={num_keyframes}")
    } else {
        "1-based tile integer".to_string()
    };

    let instructions = format!(
        "You are reviewing one repetition task card ({rep_id}). Inspect the attached images in order:\n\
         1) grid.png — numbered keyframe tiles ({tile_range_hint}; cite tile number as evidence_frame)\n\
         2) chart.png — joint angle curves with keyframe tiles marked\n\
         3) reference.png (if attached) — good-rep reference grid for comparison.\n\
         Rules:\n\
         - Judge ONLY the LLM-decided faults listed in rubric.llm_faults_to_answer (or faults with decided_by='llm' and auto_label_enabled=true). NEVER include code-decided faults in `faults`.\n\
         - For every LLM fault return an object {{\"fault_id\", \"verdict\" ('yes'|'no'|'cant_tell'), \"confidence\" (0..1), \"evidence_frame\" ({tile_range_hint}, REQUIRED when verdict='yes'; omit or null otherwise), \"reason\" (specific visual reason, >=5 characters)}}.\n\
         - Use 'cant_tell' when camera view, occlusion, cropping, or lighting prevents a reliable judgment — never guess.\n\
         - `overall` must be 'good' or 'needs_work' and must be 'needs_work' if any rubric.code_faults entry has verdict 'yes' (avoids code contradiction).\n\
         - Set `boundaries_ok` to false if the rep clip starts/ends too early or late and cuts off part of the rep (otherwise true).\n\
         - Submit via tool `label_submit` with rep_id=\"{rep_id}\", model=\"{lease_model}\", actor=\"{lease_actor}\", rubric_version (from rubric.rubric_version), card_sha256 (from task.card_sha256), overall, boundaries_ok, and faults. If you cannot label this card now, call `label_release` with rep_id=\"{rep_id}\".",
    );

    if !include_images {
        let text_payload = json!({
            "task": task,
            "lease": resp.get("lease").cloned().unwrap_or(Value::Null),
            "rubric": rubric,
            "num_keyframes": if num_keyframes > 0 { json!(num_keyframes) } else { Value::Null },
            "keyframes": keyframes_arr,
            "metrics": metrics_summary,
            "votes_so_far": resp.get("votes_so_far").cloned().unwrap_or(Value::Null),
            "votes_needed": resp.get("votes_needed").cloned().unwrap_or(Value::Null),
            "files_urls": resp.get("files_urls").cloned().unwrap_or(Value::Null),
            "images_attached": [],
            "instructions": instructions,
        });
        return ok_json(&text_payload);
    }

    if rep_id.is_empty() {
        return fail_msg("label task response did not include a rep_id for downloading card files");
    }

    let (grid_bytes, actual_grid_mime) = match client.get_bytes_with_query(&file_url("grid", "grid.png"), photo_query) {
        Ok(b) => (b, photo_mime),
        Err(_) if use_jpeg => match client.get_bytes(&file_url("grid", "grid.png")) {
            Ok(b) => (b, "image/png"),
            Err(e) => {
                release_lease_best_effort(client, &rep_id, &lease_actor, &lease_model);
                return result_from_parts(
                    vec![text_block(compact_json(&json!({
                        "error": format!("failed to fetch grid.png for {rep_id} (lease released)"),
                        "rep_id": rep_id,
                        "lease_released": true,
                        "details": e.to_json(),
                    })))],
                    true,
                );
            }
        },
        Err(e) => {
            release_lease_best_effort(client, &rep_id, &lease_actor, &lease_model);
            return result_from_parts(
                vec![text_block(compact_json(&json!({
                    "error": format!("failed to fetch grid.png for {rep_id} (lease released)"),
                    "rep_id": rep_id,
                    "lease_released": true,
                    "details": e.to_json(),
                })))],
                true,
            );
        }
    };
    let chart_bytes = match client.get_bytes(&file_url("chart", "chart.png")) {
        Ok(b) => b,
        Err(e) => {
            release_lease_best_effort(client, &rep_id, &lease_actor, &lease_model);
            return result_from_parts(
                vec![text_block(compact_json(&json!({
                    "error": format!("failed to fetch chart.png for {rep_id} (lease released)"),
                    "rep_id": rep_id,
                    "lease_released": true,
                    "details": e.to_json(),
                })))],
                true,
            );
        }
    };

    let mut images_attached = vec!["grid.png", "chart.png"];
    let mut warnings: Vec<String> = Vec::new();
    let has_reference = resp
        .pointer("/files_urls/reference")
        .and_then(Value::as_str)
        .is_some()
        || task
            .pointer("/files/reference")
            .and_then(Value::as_str)
            .is_some();
    let mut actual_ref_mime = photo_mime;
    let ref_bytes_opt = if include_reference && has_reference {
        match client
            .get_bytes_with_query(&file_url("reference", "reference.png"), photo_query)
            .map(|b| (b, photo_mime))
            .or_else(|e| {
                if use_jpeg {
                    client
                        .get_bytes(&file_url("reference", "reference.png"))
                        .map(|b| (b, "image/png"))
                } else {
                    Err(e)
                }
            }) {
            Ok((b, m)) => {
                actual_ref_mime = m;
                images_attached.push("reference.png");
                Some(b)
            }
            Err(e) => {
                warnings.push(format!(
                    "reference.png was listed on task card but could not be downloaded: {}",
                    e.to_json()
                ));
                None
            }
        }
    } else {
        None
    };

    let mut text_payload = json!({
        "task": task,
        "lease": resp.get("lease").cloned().unwrap_or(Value::Null),
        "rubric": rubric,
        "num_keyframes": if num_keyframes > 0 { json!(num_keyframes) } else { Value::Null },
        "keyframes": keyframes_arr,
        "metrics": metrics_summary,
        "votes_so_far": resp.get("votes_so_far").cloned().unwrap_or(Value::Null),
        "votes_needed": resp.get("votes_needed").cloned().unwrap_or(Value::Null),
        "files_urls": resp.get("files_urls").cloned().unwrap_or(Value::Null),
        "images_attached": images_attached,
        "image_format": if actual_grid_mime == "image/jpeg" { "jpeg" } else { "png" },
        "instructions": instructions,
    });
    if !warnings.is_empty() {
        text_payload["warnings"] = json!(warnings);
    }

    let mut content = vec![
        text_block(compact_json(&text_payload)),
        image_block(&grid_bytes, actual_grid_mime),
        image_block(&chart_bytes, "image/png"),
    ];
    if let Some(ref_bytes) = ref_bytes_opt {
        content.push(image_block(&ref_bytes, actual_ref_mime));
    }

    result_from_parts(content, false)
}

fn reps_inspect_tool(client: &MotionsClient, args: &Value) -> Value {
    let Some(rep_id) = non_empty_str(args, "rep_id") else {
        return fail_msg("reps_inspect requires a non-empty 'rep_id' string");
    };
    let include_images = args
        .get("include_images")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_reference = args
        .get("include_reference")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let use_jpeg = non_empty_str(args, "image_format").unwrap_or("jpeg") != "png";
    let photo_mime = if use_jpeg { "image/jpeg" } else { "image/png" };
    let photo_query: &[(&str, &str)] = if use_jpeg { &[("format", "jpeg")] } else { &[] };
    let include_metrics = args
        .get("include_metrics")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let base = format!("/api/label-tasks/{}/files", encode_path_segment(rep_id));
    let mut task = match client.get(&format!("{base}/task.json")) {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };
    let embedded_rubric = strip_task_rubric(&mut task);
    let task_exercise = task.get("exercise_id").and_then(Value::as_str);
    let rubric = resolve_live_rubric(client, task_exercise, embedded_rubric);
    let metrics = if include_metrics {
        match client.get(&format!("{base}/metrics.json")) {
            Ok(m) => m,
            Err(e) => return err_json(&e),
        }
    } else {
        Value::Null
    };

    let mut images_attached: Vec<&str> = Vec::new();
    let mut img_blocks: Vec<Value> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    if include_images {
        let (grid_bytes, grid_mime) = match client.get_bytes_with_query(&format!("{base}/grid.png"), photo_query) {
            Ok(b) => (b, photo_mime),
            Err(_) if use_jpeg => match client.get_bytes(&format!("{base}/grid.png")) {
                Ok(b) => (b, "image/png"),
                Err(e) => return err_json(&e),
            },
            Err(e) => return err_json(&e),
        };
        let chart_bytes = match client.get_bytes(&format!("{base}/chart.png")) {
            Ok(b) => b,
            Err(e) => return err_json(&e),
        };
        images_attached.push("grid.png");
        images_attached.push("chart.png");
        img_blocks.push(image_block(&grid_bytes, grid_mime));
        img_blocks.push(image_block(&chart_bytes, "image/png"));
        if include_reference
            && task
                .pointer("/files/reference")
                .and_then(Value::as_str)
                .is_some()
        {
            match client
                .get_bytes_with_query(&format!("{base}/reference.png"), photo_query)
                .map(|b| (b, photo_mime))
                .or_else(|e| {
                    if use_jpeg {
                        client.get_bytes(&format!("{base}/reference.png")).map(|b| (b, "image/png"))
                    } else {
                        Err(e)
                    }
                }) {
                Ok((ref_bytes, ref_mime)) => {
                    images_attached.push("reference.png");
                    img_blocks.push(image_block(&ref_bytes, ref_mime));
                }
                Err(e) => {
                    warnings.push(format!(
                        "reference.png was listed on task card but could not be downloaded: {}",
                        e.to_json()
                    ));
                }
            }
        }
    }

    let mut payload = json!({
        "rep_id": rep_id,
        "task": task,
        "rubric": rubric,
        "images_attached": images_attached,
        "image_format": if use_jpeg { "jpeg" } else { "png" },
    });
    if include_metrics {
        payload["metrics"] = metrics;
    }
    if !warnings.is_empty() {
        payload["warnings"] = json!(warnings);
    }

    let mut content = vec![text_block(compact_json(&payload))];
    content.extend(img_blocks);
    result_from_parts(content, false)
}

fn label_submit_tool(client: &MotionsClient, args: &Value) -> Value {
    let Some(rep_id) = non_empty_str(args, "rep_id") else {
        return fail_msg("label_submit requires a non-empty 'rep_id' string");
    };
    let mut body_map: Map<String, Value> = match args.get("submission").and_then(Value::as_object) {
        Some(obj) => obj.clone(),
        None => Map::new(),
    };
    let answer_keys = [
        "model",
        "overall",
        "faults",
        "rubric_version",
        "card_sha256",
        "actor",
        "prompt_version",
        "boundaries_ok",
        "notes",
        "raw_response",
    ];
    for k in answer_keys {
        if let Some(v) = args.get(k) {
            body_map.insert(k.to_string(), v.clone());
        }
    }
    let body = Value::Object(body_map);
    from_api(client.post(
        &format!(
            "/api/label-tasks/{}/submit",
            encode_path_segment(rep_id)
        ),
        &body,
    ))
}

fn settings_set_tool(client: &MotionsClient, args: &Value) -> Value {
    let mut updates: Vec<(String, Value)> = Vec::new();
    for key in ["updates", "pairs"] {
        if let Some(obj) = args.get(key).and_then(Value::as_object) {
            for (k, v) in obj {
                updates.push((k.clone(), v.clone()));
            }
        }
    }
    if let Some(k) = non_empty_str(args, "key") {
        let Some(val) = args.get("value") else {
            return fail_msg("settings_set with 'key' also requires 'value'");
        };
        updates.push((k.to_string(), val.clone()));
    }
    if updates.is_empty() {
        return fail_msg(
            "settings_set requires 'updates' (object of dotted_key -> value), 'pairs', or 'key' + 'value'",
        );
    }

    let current = match client.get("/api/settings") {
        Ok(v) => v.get("settings").cloned().unwrap_or(Value::Null),
        Err(e) => return err_json(&e),
    };
    let mut updated = current;

    for (k, v) in updates {
        if let Err(err) = set_dotted_key(&mut updated, &k, v) {
            return fail_msg(err.to_string());
        }
    }
    let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let query: &[(&str, &str)] = if dry_run { &[("dry_run", "true")] } else { &[] };
    from_api(client.put_with_query("/api/settings", query, &updated))
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn value_matches_primitive_type(v: &Value, expected: &str) -> bool {
    match expected {
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "integer" => v.as_i64().is_some() || v.as_u64().is_some(),
        "number" => v.is_number(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => true,
    }
}

fn validate_value_against_prop(tool_name: &str, key: &str, val: &Value, prop_schema: &Value) -> Result<(), String> {
    if let Some(any_of) = prop_schema.get("anyOf").and_then(Value::as_array) {
        let ok = any_of.iter().any(|sub| {
            sub.get("type")
                .and_then(Value::as_str)
                .is_none_or(|t| value_matches_primitive_type(val, t))
        });
        if !ok {
            let allowed: Vec<&str> = any_of
                .iter()
                .filter_map(|s| s.get("type").and_then(Value::as_str))
                .collect();
            return Err(format!(
                "Invalid type for argument '{key}' on tool '{tool_name}': got {}, expected one of [{}]",
                json_type_name(val),
                allowed.join(", ")
            ));
        }
        return Ok(());
    }

    if let Some(expected_type) = prop_schema.get("type").and_then(Value::as_str)
        && !value_matches_primitive_type(val, expected_type)
    {
        return Err(format!(
            "Invalid type for argument '{key}' on tool '{tool_name}': expected {expected_type}, got {}",
            json_type_name(val)
        ));
    }

    if let Some(enum_vals) = prop_schema.get("enum").and_then(Value::as_array)
        && !enum_vals.contains(val)
    {
        let allowed: Vec<String> = enum_vals.iter().map(Value::to_string).collect();
        return Err(format!(
            "Invalid value for argument '{key}' on tool '{tool_name}': got {val}, expected one of [{}]",
            allowed.join(", ")
        ));
    }

    if let Some(num) = val.as_f64() {
        if let Some(min) = prop_schema.get("minimum").and_then(Value::as_f64)
            && num < min
        {
            return Err(format!(
                "Argument '{key}' on tool '{tool_name}' must be >= {min} (got {val})"
            ));
        }
        if let Some(max) = prop_schema.get("maximum").and_then(Value::as_f64)
            && num > max
        {
            return Err(format!(
                "Argument '{key}' on tool '{tool_name}' must be <= {max} (got {val})"
            ));
        }
    }

    if let Some(arr) = val.as_array() {
        if let Some(min_items) = prop_schema.get("minItems").and_then(Value::as_u64)
            && (arr.len() as u64) < min_items
        {
            return Err(format!(
                "Argument '{key}' on tool '{tool_name}' must have at least {min_items} item(s) (got {})",
                arr.len()
            ));
        }
        if let Some(max_items) = prop_schema.get("maxItems").and_then(Value::as_u64)
            && (arr.len() as u64) > max_items
        {
            return Err(format!(
                "Argument '{key}' on tool '{tool_name}' must have at most {max_items} item(s) (got {})",
                arr.len()
            ));
        }
        if let Some(item_schema) = prop_schema.get("items")
            && let Some(item_type) = item_schema.get("type").and_then(Value::as_str)
            && item_type != "object"
        {
            for (i, item) in arr.iter().enumerate() {
                if !value_matches_primitive_type(item, item_type) {
                    return Err(format!(
                        "Invalid type for '{key}[{i}]' on tool '{tool_name}': expected {item_type}, got {}",
                        json_type_name(item)
                    ));
                }
                if let Some(n) = item.as_f64()
                    && let Some(min) = item_schema.get("minimum").and_then(Value::as_f64)
                    && n < min
                {
                    return Err(format!(
                        "Argument '{key}[{i}]' on tool '{tool_name}' must be >= {min} (got {item})"
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Validates tool arguments strictly against the tool's declared `inputSchema` so typos
/// (e.g. `dryRun` instead of `dry_run`) or wrong types (e.g. `"true"` instead of `true`)
/// never silently fall back to dangerous defaults.
fn validate_tool_args(tool_name: &str, input_schema: &Value, args: &Value) -> Result<(), String> {
    let Some(obj) = args.as_object() else {
        return Err(format!("Arguments for tool '{tool_name}' must be a JSON object"));
    };
    let props = input_schema
        .get("properties")
        .and_then(Value::as_object);
    let allowed_keys: Vec<&str> = props
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();

    for (k, v) in obj {
        let Some(prop_schema) = props.and_then(|p| p.get(k)) else {
            let hint = if allowed_keys.is_empty() {
                "This tool accepts no arguments.".to_string()
            } else {
                format!("Allowed arguments: {}.", allowed_keys.join(", "))
            };
            return Err(format!(
                "Unknown argument '{k}' for tool '{tool_name}'. {hint}"
            ));
        };
        if v.is_null() {
            continue;
        }
        validate_value_against_prop(tool_name, k, v, prop_schema)?;
    }

    if let Some(required) = input_schema.get("required").and_then(Value::as_array) {
        for req in required {
            if let Some(req_key) = req.as_str() {
                match obj.get(req_key) {
                    None | Some(Value::Null) => {
                        return Err(format!(
                            "Missing required argument '{req_key}' for tool '{tool_name}'"
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn dispatch_tool(
    client: &MotionsClient,
    name: &str,
    args: &Value,
    on_progress: &mut dyn FnMut(f64, &str),
) -> Result<Value, String> {
    let defs = tool_definitions();
    let Some(tool_def) = defs.iter().find(|t| t.get("name").and_then(Value::as_str) == Some(name)) else {
        return Err(format!("Unknown MCP tool '{name}'"));
    };
    if let Err(validation_msg) = validate_tool_args(name, &tool_def["inputSchema"], args) {
        return Ok(fail_msg(validation_msg));
    }

    let out = match name {
        "server_health" => from_api(client.get("/api/health")),
        "pipeline_status" => from_api(client.get("/api/pipeline/status")),
        "videos_list" => {
            let mut owned: Vec<(&str, String)> = Vec::new();
            if let Some(s) = non_empty_str(args, "split") {
                owned.push(("split", s.to_string()));
            }
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                owned.push(("exercise_id", ex.to_string()));
            }
            if let Some(p) = non_empty_str(args, "person_id") {
                owned.push(("person_id", p.to_string()));
            }
            if let Some(hd) = args.get("has_dots").and_then(Value::as_bool) {
                owned.push(("has_dots", hd.to_string()));
            }
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100);
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            owned.push(("limit", limit.to_string()));
            owned.push(("offset", offset.to_string()));
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/videos", &query))
        }
        "videos_import" => {
            let Some(path) = non_empty_str(args, "path") else {
                return Ok(fail_msg("videos_import requires 'path'"));
            };
            let Some(person_id) = non_empty_str(args, "person_id") else {
                return Ok(fail_msg("videos_import requires 'person_id'"));
            };
            let Some(exercise_id) = non_empty_str(args, "exercise_id") else {
                return Ok(fail_msg("videos_import requires 'exercise_id'"));
            };
            let is_reference = args
                .get("is_reference")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut body = json!({
                "path": path,
                "person_id": person_id,
                "exercise_id": exercise_id,
                "is_reference": is_reference,
            });
            if let Some(obj) = body.as_object_mut() {
                for k in ["camera_view", "dataset", "licence", "commercial_ok"] {
                    if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                        obj.insert(k.to_string(), v.clone());
                    }
                }
            }
            from_api(client.post("/api/videos/import", &body))
        }
        "videos_update" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("videos_update requires 'video_id'"));
            };
            let mut body = Map::new();
            for k in [
                "person_id",
                "exercise_id",
                "split",
                "is_reference",
                "camera_view",
                "dataset",
                "licence",
                "commercial_ok",
            ] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            if body.is_empty() {
                return Ok(fail_msg(
                    "videos_update requires at least one field to update (person_id, exercise_id, split, is_reference, camera_view, dataset, licence, or commercial_ok)",
                ));
            }
            from_api(client.patch(
                &format!("/api/videos/{}", encode_path_segment(vid)),
                &Value::Object(body),
            ))
        }
        "videos_delete" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("videos_delete requires 'video_id'"));
            };
            from_api(client.delete(&format!("/api/videos/{}", encode_path_segment(vid))))
        }
        "videos_dots_summary" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("videos_dots_summary requires 'video_id'"));
            };
            from_api(client.get(&format!(
                "/api/videos/{}/dots/summary",
                encode_path_segment(vid)
            )))
        }
        "dataset_import" => {
            let mut body = Map::new();
            if let Some(path) = non_empty_str(args, "manifest_path") {
                body.insert("manifest_path".to_string(), json!(path));
            } else {
                for k in ["dataset", "licence", "commercial_ok", "root_dir", "videos"] {
                    if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                        body.insert(k.to_string(), v.clone());
                    }
                }
                if !body.contains_key("videos") {
                    return Ok(fail_msg(
                        "dataset_import requires either 'manifest_path' or inline 'dataset', 'licence', 'commercial_ok', and 'videos'",
                    ));
                }
            }
            from_api(client.post("/api/datasets/import", &Value::Object(body)))
        }
        "extract_dots" => {
            let mut body = Map::new();
            if let Some(ids_val) = args.get("video_ids").filter(|v| !v.is_null()) {
                let ids = ids_val.as_array().expect("validated array");
                if ids.is_empty() {
                    return Ok(fail_msg(
                        "extract_dots received an empty 'video_ids' array; omit 'video_ids' to extract all videos, or pass at least one video_id",
                    ));
                }
                body.insert("video_ids".to_string(), Value::Array(ids.clone()));
            } else if let Some(vid) = non_empty_str(args, "video_id") {
                body.insert("video_ids".to_string(), json!([vid]));
            } else if args.get("video_id").is_some_and(|v| !v.is_null()) {
                return Ok(fail_msg("extract_dots 'video_id' must be non-empty when provided"));
            } else {
                body.insert("video_ids".to_string(), json!([]));
            }
            if let Some(p) = non_empty_str(args, "pose_model_path") {
                body.insert("pose_model_path".to_string(), json!(p));
            }
            if let Some(skip) = args.get("skip_existing").and_then(Value::as_bool) {
                body.insert("skip_existing".to_string(), json!(skip));
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/extract", &Value::Object(body)),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "splits_auto" => {
            let mut body = Map::new();
            for k in ["train_ratio", "val_ratio", "seed"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            from_api(client.post("/api/splits/auto", &Value::Object(body)))
        }
        "splits_lock" => from_api(client.post("/api/splits/lock", &json!({}))),
        "reps_propose" => {
            let mut body = Map::new();
            if let Some(vid) = non_empty_str(args, "video_id") {
                body.insert("video_id".to_string(), json!(vid));
            }
            if let Some(kf) = args.get("keyframes").filter(|v| !v.is_null()) {
                body.insert("keyframes".to_string(), kf.clone());
            }
            body.insert(
                "overwrite".to_string(),
                json!(args.get("overwrite").and_then(Value::as_bool).unwrap_or(false)),
            );
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/reps", &Value::Object(body)),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "reps_list" => {
            let mut owned: Vec<(&str, String)> = vec![("envelope", "true".to_string())];
            if let Some(v) = non_empty_str(args, "video_id") {
                owned.push(("video_id", v.to_string()));
            }
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                owned.push(("exercise_id", ex.to_string()));
            }
            if let Some(sp) = non_empty_str(args, "split") {
                owned.push(("split", sp.to_string()));
            }
            let compact = args.get("compact").and_then(Value::as_bool).unwrap_or(true);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(50);
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            owned.push(("compact", compact.to_string()));
            owned.push(("limit", limit.to_string()));
            owned.push(("offset", offset.to_string()));
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/reps", &query))
        }
        "reps_inspect" => reps_inspect_tool(client, args),
        "rubrics_list" => from_api(client.get("/api/rubrics")),
        "rubrics_get" => {
            let Some(ex) = non_empty_str(args, "exercise_id") else {
                return Ok(fail_msg("rubrics_get requires 'exercise_id'"));
            };
            from_api(client.get(&format!("/api/rubrics/{}", encode_path_segment(ex))))
        }
        "rubrics_set_fault" => {
            let Some(ex) = non_empty_str(args, "exercise_id") else {
                return Ok(fail_msg("rubrics_set_fault requires 'exercise_id'"));
            };
            let Some(fid) = non_empty_str(args, "fault_id") else {
                return Ok(fail_msg("rubrics_set_fault requires 'fault_id'"));
            };
            let Some(enabled) = args.get("auto_label_enabled").and_then(Value::as_bool) else {
                return Ok(fail_msg("rubrics_set_fault requires boolean 'auto_label_enabled'"));
            };
            from_api(client.patch(
                &format!(
                    "/api/rubrics/{}/faults/{}",
                    encode_path_segment(ex),
                    encode_path_segment(fid)
                ),
                &json!({ "auto_label_enabled": enabled }),
            ))
        }
        "label_next_task" => label_next_task_tool(client, args),
        "label_release" => {
            let Some(rep_id) = non_empty_str(args, "rep_id") else {
                return Ok(fail_msg("label_release requires a non-empty 'rep_id' string"));
            };
            let mut body = Map::new();
            if let Some(m) = non_empty_str(args, "model") {
                body.insert("model".to_string(), json!(m));
            }
            if let Some(a) = non_empty_str(args, "actor") {
                body.insert("actor".to_string(), json!(a));
            }
            from_api(client.post(
                &format!("/api/label-tasks/{}/release", encode_path_segment(rep_id)),
                &Value::Object(body),
            ))
        }
        "label_submit" => label_submit_tool(client, args),
        "label_summary" => from_api(client.get("/api/label-tasks/summary")),
        "labels_list" => {
            let mut owned: Vec<(&str, String)> = vec![("envelope", "true".to_string())];
            if let Some(st) = non_empty_str(args, "status") {
                owned.push(("status", st.to_string()));
            }
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                owned.push(("exercise_id", ex.to_string()));
            }
            if let Some(vid) = non_empty_str(args, "video_id") {
                owned.push(("video_id", vid.to_string()));
            }
            if let Some(rid) = non_empty_str(args, "rep_id") {
                owned.push(("rep_id", rid.to_string()));
            }
            let include_subs = args
                .get("include_submissions")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(50);
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            owned.push(("include_submissions", include_subs.to_string()));
            owned.push(("limit", limit.to_string()));
            owned.push(("offset", offset.to_string()));
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/labels", &query))
        }
        "label_create" => {
            let mut body = Map::new();
            for k in ["video_id", "person_id", "exercise_id", "quality", "notes"] {
                if let Some(v) = non_empty_str(args, k) {
                    body.insert(k.to_string(), json!(v));
                }
            }
            if let Some(s) = args.get("start_ms").and_then(Value::as_u64) {
                body.insert("start_ms".to_string(), json!(s));
            }
            if let Some(e) = args.get("end_ms").and_then(Value::as_u64) {
                body.insert("end_ms".to_string(), json!(e));
            }
            if let Some(fj) = args.get("fault_joints") {
                body.insert("fault_joints".to_string(), fj.clone());
            }
            from_api(client.post("/api/labels", &Value::Object(body)))
        }
        "labels_delete" => {
            let Some(id) = non_empty_str(args, "label_id") else {
                return Ok(fail_msg("labels_delete requires 'label_id'"));
            };
            from_api(client.delete(&format!("/api/labels/{}", encode_path_segment(id))))
        }
        "label_disputed" => {
            let mut owned: Vec<(&str, String)> = vec![
                ("status", "disputed".to_string()),
                ("envelope", "true".to_string()),
            ];
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                owned.push(("exercise_id", ex.to_string()));
            }
            if let Some(vid) = non_empty_str(args, "video_id") {
                owned.push(("video_id", vid.to_string()));
            }
            if let Some(rid) = non_empty_str(args, "rep_id") {
                owned.push(("rep_id", rid.to_string()));
            }
            let include_subs = args
                .get("include_submissions")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(50);
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            owned.push(("include_submissions", include_subs.to_string()));
            owned.push(("limit", limit.to_string()));
            owned.push(("offset", offset.to_string()));
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/labels", &query))
        }
        "label_resolve" => {
            let Some(id) = non_empty_str(args, "label_id") else {
                return Ok(fail_msg("label_resolve requires 'label_id'"));
            };
            let Some(overall) = non_empty_str(args, "overall") else {
                return Ok(fail_msg("label_resolve requires 'overall' ('good' or 'needs_work')"));
            };
            let mut body = json!({ "overall": overall });
            if let Some(obj) = body.as_object_mut() {
                for k in ["status", "notes", "actor", "fault_verdicts"] {
                    if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                        obj.insert(k.to_string(), v.clone());
                    }
                }
            }
            from_api(client.post(
                &format!("/api/labels/{}/resolve", encode_path_segment(id)),
                &body,
            ))
        }
        "label_autolabel" => {
            let Some(provider) = non_empty_str(args, "provider") else {
                return Ok(fail_msg("label_autolabel requires 'provider' ('openai_compat' or 'gemini')"));
            };
            let Some(model) = non_empty_str(args, "model") else {
                return Ok(fail_msg("label_autolabel requires 'model'"));
            };
            let Some(api_key_env) = non_empty_str(args, "api_key_env") else {
                return Ok(fail_msg("label_autolabel requires 'api_key_env'"));
            };
            let mut body = json!({
                "provider": provider,
                "model": model,
                "api_key_env": api_key_env,
            });
            if let Some(obj) = body.as_object_mut() {
                for k in ["base_url", "exercise_id", "max_tasks", "max_retries", "delay_ms", "actor"] {
                    if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                        obj.insert(k.to_string(), v.clone());
                    }
                }
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/autolabel", &body),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "label_import_gold" => {
            let mut body = Map::new();
            if let Some(p) = non_empty_str(args, "path") {
                body.insert("path".to_string(), json!(p));
            }
            if let Some(labels) = args.get("labels").filter(|v| !v.is_null()) {
                body.insert("labels".to_string(), labels.clone());
            }
            if body.is_empty() {
                return Ok(fail_msg("label_import_gold requires 'path' or inline 'labels' array"));
            }
            from_api(client.post("/api/labels/gold/import", &Value::Object(body)))
        }
        "label_calibrate" => {
            let mut body = Map::new();
            for k in ["exercise_id", "kappa_threshold", "min_samples", "seed"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            body.insert(
                "apply".to_string(),
                json!(args.get("apply").and_then(Value::as_bool).unwrap_or(false)),
            );
            from_api(client.post("/api/label-tasks/calibrate", &Value::Object(body)))
        }
        "label_calibration_get" => from_api(client.get("/api/label-tasks/calibration")),
        "train_start" => {
            let mut body = Map::new();
            if let Some(e) = args.get("epochs").filter(|v| !v.is_null()) {
                body.insert("epochs".to_string(), e.clone());
            }
            if let Some(fp) = args.get("force_promote").and_then(Value::as_bool)
                && fp
            {
                body.insert("force_promote".to_string(), json!(true));
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/train", &Value::Object(body)),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "runs_list" => {
            let mut owned: Vec<(&str, String)> = Vec::new();
            if let Some(l) = args.get("limit").and_then(Value::as_u64) {
                owned.push(("limit", l.to_string()));
            }
            if let Some(o) = args.get("offset").and_then(Value::as_u64) {
                owned.push(("offset", o.to_string()));
            }
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/runs", &query))
        }
        "runs_get" => {
            let Some(id) = non_empty_str(args, "run_id") else {
                return Ok(fail_msg("runs_get requires 'run_id'"));
            };
            from_api(client.get(&format!("/api/runs/{}", encode_path_segment(id))))
        }
        "runs_promote" => {
            let Some(id) = non_empty_str(args, "run_id") else {
                return Ok(fail_msg("runs_promote requires 'run_id'"));
            };
            from_api(client.post(
                &format!("/api/runs/{}/promote", encode_path_segment(id)),
                &json!({}),
            ))
        }
        "runs_delete" => {
            let Some(id) = non_empty_str(args, "run_id") else {
                return Ok(fail_msg("runs_delete requires 'run_id'"));
            };
            from_api(client.delete(&format!("/api/runs/{}", encode_path_segment(id))))
        }
        "jobs_list" => {
            let mut owned: Vec<(&str, String)> = vec![("envelope", "true".to_string())];
            if let Some(st) = non_empty_str(args, "status") {
                owned.push(("status", st.to_string()));
            }
            if let Some(kind) = non_empty_str(args, "kind") {
                owned.push(("kind", kind.to_string()));
            }
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(20);
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            let max_logs = args.get("max_logs").and_then(Value::as_u64).unwrap_or(10);
            owned.push(("limit", limit.to_string()));
            owned.push(("offset", offset.to_string()));
            owned.push(("max_logs", max_logs.to_string()));
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/jobs", &query))
        }
        "jobs_get" => {
            let Some(id) = non_empty_str(args, "job_id") else {
                return Ok(fail_msg("jobs_get requires 'job_id'"));
            };
            from_api(client.get(&format!("/api/jobs/{}", encode_path_segment(id))))
        }
        "jobs_wait" => {
            let Some(id) = non_empty_str(args, "job_id") else {
                return Ok(fail_msg("jobs_wait requires 'job_id'"));
            };
            let timeout = args
                .get("timeout_secs")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_JOBS_WAIT_TIMEOUT_SECS)
                .clamp(1, DEFAULT_WAIT_TIMEOUT_SECS);
            wait_for_job_id(client, id, timeout, on_progress)
        }
        "jobs_cancel" => {
            let Some(id) = non_empty_str(args, "job_id") else {
                return Ok(fail_msg("jobs_cancel requires 'job_id'"));
            };
            from_api(client.post(
                &format!("/api/jobs/{}/cancel", encode_path_segment(id)),
                &json!({}),
            ))
        }
        "bundle_verify" => {
            let query: Vec<(&str, &str)> = match non_empty_str(args, "dir") {
                Some(d) => vec![("dir", d)],
                None => vec![],
            };
            from_api(client.get_with_query("/api/bundle/verify", &query))
        }
        "bundle_load" => {
            let body = match non_empty_str(args, "dir") {
                Some(d) => json!({ "dir": d }),
                None => json!({}),
            };
            from_api(client.post("/api/bundle/load", &body))
        }
        "benchmark_get" => from_api(client.get("/api/benchmark")),
        "models_catalog" => from_api(client.get("/api/models/catalog")),
        "models_list" => from_api(client.get_with_query("/api/models", &[("with_active", "true")])),
        "models_download" => {
            let Some(mid) = non_empty_str(args, "catalog_id").or_else(|| non_empty_str(args, "model_id")) else {
                return Ok(fail_msg("models_download requires 'catalog_id' (or 'model_id')"));
            };
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/models/download", &json!({ "model_id": mid })),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "models_register" => {
            let Some(model_id) = non_empty_str(args, "model_id") else {
                return Ok(fail_msg("models_register requires 'model_id'"));
            };
            let Some(local_path) = non_empty_str(args, "local_path") else {
                return Ok(fail_msg("models_register requires 'local_path'"));
            };
            let name = non_empty_str(args, "name").unwrap_or(model_id);
            let skeleton_id = non_empty_str(args, "skeleton_id").unwrap_or("coco17");
            let licence = non_empty_str(args, "licence").unwrap_or("Apache-2.0");
            let commercial_ok = args
                .get("commercial_ok")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut body = json!({
                "model_id": model_id,
                "name": name,
                "local_path": local_path,
                "skeleton_id": skeleton_id,
                "licence": licence,
                "commercial_ok": commercial_ok,
            });
            if let Some(obj) = body.as_object_mut() {
                if let Some(sha) = non_empty_str(args, "expected_sha256") {
                    obj.insert("expected_sha256".to_string(), json!(sha));
                }
                if let Some(fmt) = non_empty_str(args, "output_format") {
                    obj.insert("output_format".to_string(), json!(fmt));
                }
                if let Some(sz) = args.get("input_size").filter(|v| !v.is_null()) {
                    obj.insert("input_size".to_string(), sz.clone());
                }
            }
            from_api(client.post("/api/models/register", &body))
        }
        "models_use" => {
            let Some(mid) = non_empty_str(args, "model_id") else {
                return Ok(fail_msg("models_use requires 'model_id'"));
            };
            from_api(client.put("/api/models/active", &json!({ "model_id": mid })))
        }
        "settings_get" => from_api(client.get("/api/settings")),
        "settings_schema" => from_api(client.get("/api/settings/schema")),
        "settings_set" => settings_set_tool(client, args),
        "settings_reset" => from_api(client.post("/api/settings/reset", &json!({}))),
        "agent_log" => {
            let limit_str = args.get("limit").and_then(Value::as_u64).map(|n| n.to_string());
            let query: &[(&str, &str)] = match limit_str.as_deref() {
                Some(s) => &[("limit", s)],
                None => &[],
            };
            from_api(client.get_with_query("/api/agent-log", query))
        }
        "testing_videos_list" => from_api(client.get("/api/testing/videos")),
        "testing_videos_import" => {
            let Some(path) = non_empty_str(args, "path") else {
                return Ok(fail_msg("testing_videos_import requires 'path'"));
            };
            let mut body = json!({ "path": path });
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                body["exercise_id"] = json!(ex);
            }
            from_api(client.post("/api/testing/videos/import", &body))
        }
        "testing_videos_extract" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("testing_videos_extract requires 'video_id'"));
            };
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post(
                    &format!("/api/testing/videos/{}/extract", encode_path_segment(vid)),
                    &json!({}),
                ),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "testing_videos_delete" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("testing_videos_delete requires 'video_id'"));
            };
            from_api(client.delete(&format!("/api/testing/videos/{}", encode_path_segment(vid))))
        }
        "testing_videos_evaluate" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("testing_videos_evaluate requires 'video_id'"));
            };
            let mut body = Map::new();
            if let Some(eng) = non_empty_str(args, "engine") {
                body.insert("engine".to_string(), json!(eng));
            }
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                body.insert("exercise_id".to_string(), json!(ex));
            }
            from_api(client.post(
                &format!("/api/testing/videos/{}/evaluate", encode_path_segment(vid)),
                &Value::Object(body),
            ))
        }
        "updates_check" => {
            let force = args.get("force").and_then(Value::as_bool).unwrap_or(true);
            from_api(client.post("/api/updates/check", &json!({ "force": force })))
        }
        "updates_apply" => {
            let mut body = Map::new();
            if let Some(t) = non_empty_str(args, "target") {
                body.insert("target".to_string(), json!(t));
            }
            if let Some(v) = non_empty_str(args, "version") {
                body.insert("version".to_string(), json!(v));
            }
            let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            body.insert("dry_run".to_string(), json!(dry_run));
            if let Some(li) = args.get("launch_installer").and_then(Value::as_bool) {
                body.insert("launch_installer".to_string(), json!(li));
            }
            if dry_run {
                from_api(client.post("/api/updates/apply", &Value::Object(body)))
            } else {
                let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
                start_or_wait_job(
                    client,
                    client.post("/api/updates/apply", &Value::Object(body)),
                    wait,
                    timeout_arg(args),
                    on_progress,
                )
            }
        }
        "motions_guide" => {
            let topic = non_empty_str(args, "topic").unwrap_or("overview");
            match crate::guide::render_guide_json(topic) {
                Ok(val) => result_from_parts(vec![text_block(compact_json(&val))], false),
                Err(msg) => result_from_parts(vec![text_block(msg)], true),
            }
        }
        "environment_setup_python" => {
            let mut body = Map::new();
            if let Some(p) = non_empty_str(args, "python_bin") {
                body.insert("python_bin".to_string(), json!(p));
            }
            if let Some(c) = non_empty_str(args, "cuda") {
                body.insert("cuda".to_string(), json!(c));
            }
            if let Some(r) = args.get("recreate").and_then(Value::as_bool) {
                body.insert("recreate".to_string(), json!(r));
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/environment/setup-python", &Value::Object(body)),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        other => {
            return Err(format!("Unknown MCP tool '{other}'"));
        }
    };
    Ok(out)
}

fn negotiate_protocol_version(params: &Value) -> &'static str {
    match params.get("protocolVersion").and_then(Value::as_str) {
        Some(MCP_LEGACY_PROTOCOL_VERSION) => MCP_LEGACY_PROTOCOL_VERSION,
        _ => MCP_PROTOCOL_VERSION,
    }
}

fn handle_request(
    client: &MotionsClient,
    method: &str,
    params: &Value,
    on_progress: &mut dyn FnMut(f64, &str),
) -> Result<Value, (i64, String)> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": negotiate_protocol_version(params),
            "capabilities": {
                "tools": {},
                "prompts": {},
                "resources": {},
            },
            "serverInfo": {
                "name": MCP_SERVER_NAME,
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": build_server_instructions(client),
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "resources/list" => {
            let resources: Vec<Value> = crate::guide::list_topics()
                .iter()
                .map(|t| {
                    json!({
                        "uri": t.uri,
                        "name": t.title,
                        "description": t.summary,
                        "mimeType": "text/markdown",
                    })
                })
                .collect();
            Ok(json!({ "resources": resources }))
        }
        "resources/read" => {
            let uri = params
                .get("uri")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if uri.is_empty() {
                return Err((-32602, "resources/read params must include non-empty 'uri'".to_string()));
            }
            let Some(topic) = crate::guide::get_topic_by_uri(uri) else {
                let valid: Vec<&str> = crate::guide::list_topics().iter().map(|t| t.uri).collect();
                return Err((
                    -32002,
                    format!("Unknown resource URI '{uri}' (available: {})", valid.join(", ")),
                ));
            };
            Ok(json!({
                "contents": [
                    {
                        "uri": topic.uri,
                        "mimeType": "text/markdown",
                        "text": topic.markdown,
                    }
                ]
            }))
        }
        "prompts/list" => Ok(json!({ "prompts": prompt_definitions() })),
        "prompts/get" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if name.is_empty() {
                return Err((-32602, "prompts/get params must include non-empty 'name'".to_string()));
            }
            let empty = json!({});
            let args = match params.get("arguments") {
                None | Some(Value::Null) => &empty,
                Some(v) if v.is_object() => v,
                Some(_) => {
                    return Err((-32602, "prompts/get 'arguments' must be a JSON object".to_string()));
                }
            };
            get_prompt_messages(name, args)
        }
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if name.is_empty() {
                return Err((-32602, "tools/call params must include non-empty 'name'".to_string()));
            }
            let empty = json!({});
            let args = match params.get("arguments") {
                None | Some(Value::Null) => &empty,
                Some(v) if v.is_object() => v,
                Some(_) => {
                    return Err((-32602, "tools/call 'arguments' must be a JSON object".to_string()));
                }
            };
            dispatch_tool(client, name, args, on_progress).map_err(|msg| (-32602, msg))
        }
        other => Err((-32601, format!("Method not found: {other}"))),
    }
}

fn write_line<W: Write>(writer: &mut W, value: &Value) -> Result<()> {
    let s = serde_json::to_string(value)?;
    writer.write_all(s.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn process_message<W: Write>(
    client: &MotionsClient,
    msg: &Value,
    writer: &mut W,
) -> Option<Value> {
    if !msg.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: expected JSON-RPC object" }
        }));
    }
    if let Some(ver) = msg.get("jsonrpc")
        && ver.as_str() != Some("2.0")
    {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: 'jsonrpc' must be \"2.0\"" }
        }));
    }
    // Notifications (no `id` member) never receive a response.
    let id = msg.get("id").cloned()?;
    if !id.is_string() && !id.is_number() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: 'id' must be a string or number (not null)" }
        }));
    }
    let Some(method) = msg
        .get("method")
        .and_then(Value::as_str)
        .filter(|m| !m.trim().is_empty())
    else {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32600, "message": "Invalid Request: 'method' must be a non-empty string" }
        }));
    };
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    let progress_token = params.pointer("/_meta/progressToken").cloned();
    let mut on_progress = |progress: f64, message: &str| {
        if let Some(token) = &progress_token {
            let note = json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": token,
                    "progress": progress,
                    "total": 1.0,
                    "message": message,
                }
            });
            let _ = write_line(writer, &note);
        }
    };
    Some(match handle_request(client, method, &params, &mut on_progress) {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        }),
    })
}

/// Processes a single JSON-RPC 2.0 MCP message (used by Streamable HTTP `/mcp`
/// and in-process callers). Returns `None` for notifications (no `id`).
pub fn handle_jsonrpc_message(client: &MotionsClient, msg: &Value) -> Option<Value> {
    let mut sink = std::io::sink();
    process_message(client, msg, &mut sink)
}

/// Runs the newline-delimited JSON-RPC 2.0 MCP stdio loop over in-memory or OS streams.
///
/// Diagnostics/errors are returned (caller logs to stderr only); stdout is protocol-only.
/// Exits cleanly on EOF. Notifications (messages without `id`) never produce output.
pub fn run_mcp_stdio<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    client: &MotionsClient,
) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(val) => {
                if let Some(resp) = process_message(client, &val, &mut writer) {
                    write_line(&mut writer, &resp)?;
                }
            }
            Err(e) => {
                write_line(
                    &mut writer,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("Parse error: {e}") }
                    }),
                )?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn tool_list_has_all_47_tools_with_valid_schemas_and_annotations() {
        let tools = tool_definitions();
        assert_eq!(tools.len(), 61);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        for expected in [
            "server_health",
            "pipeline_status",
            "videos_list",
            "videos_import",
            "videos_update",
            "videos_delete",
            "videos_dots_summary",
            "dataset_import",
            "extract_dots",
            "splits_auto",
            "splits_lock",
            "reps_propose",
            "reps_list",
            "reps_inspect",
            "rubrics_list",
            "rubrics_get",
            "rubrics_set_fault",
            "label_next_task",
            "label_release",
            "label_submit",
            "label_summary",
            "labels_list",
            "labels_delete",
            "label_disputed",
            "label_resolve",
            "label_autolabel",
            "label_import_gold",
            "label_calibrate",
            "label_calibration_get",
            "train_start",
            "runs_list",
            "runs_get",
            "runs_promote",
            "runs_delete",
            "jobs_list",
            "jobs_get",
            "jobs_wait",
            "jobs_cancel",
            "bundle_verify",
            "bundle_load",
            "benchmark_get",
            "models_catalog",
            "models_list",
            "models_download",
            "models_register",
            "models_use",
            "settings_get",
            "settings_schema",
            "settings_set",
            "settings_reset",
            "agent_log",
            "testing_videos_list",
            "testing_videos_import",
            "testing_videos_extract",
            "testing_videos_delete",
            "testing_videos_evaluate",
            "updates_check",
            "updates_apply",
            "motions_guide",
            "environment_setup_python",
        ] {
            assert!(names.contains(&expected), "missing MCP tool '{expected}'");
        }
        for t in &tools {
            assert!(t["description"].as_str().is_some_and(|d| d.len() > 15));
            assert_eq!(t["inputSchema"]["type"], json!("object"));
            assert_eq!(t["inputSchema"]["additionalProperties"], json!(false));
            let ann = &t["annotations"];
            assert!(ann["readOnlyHint"].is_boolean(), "missing readOnlyHint on {}", t["name"]);
            assert!(ann["destructiveHint"].is_boolean(), "missing destructiveHint on {}", t["name"]);
            assert!(ann["idempotentHint"].is_boolean(), "missing idempotentHint on {}", t["name"]);
            assert!(ann["openWorldHint"].is_boolean(), "missing openWorldHint on {}", t["name"]);
        }

        let by_name = |n: &str| tools.iter().find(|t| t["name"] == n).unwrap();
        assert_eq!(by_name("label_next_task")["inputSchema"]["required"], json!(["model"]));
        assert_eq!(by_name("label_release")["inputSchema"]["required"], json!(["rep_id"]));
        assert_eq!(by_name("train_start")["annotations"]["destructiveHint"], json!(true));
        assert!(by_name("train_start")["inputSchema"]["properties"]["force_promote"].is_object());
        assert_eq!(by_name("runs_list")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(by_name("runs_get")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(by_name("runs_promote")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("runs_delete")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("label_calibrate")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("videos_delete")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("labels_delete")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("jobs_cancel")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("rubrics_set_fault")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("models_register")["inputSchema"]["properties"]["commercial_ok"]["default"], json!(false));
        assert_eq!(
            by_name("label_submit")["inputSchema"]["properties"]["faults"]["items"]["properties"]["evidence_frame"]["type"],
            json!("integer")
        );
        assert!(by_name("settings_set")["inputSchema"]["properties"]["value"]["anyOf"].is_array());
        assert!(by_name("label_disputed")["inputSchema"]["properties"]["exercise_id"].is_object());
        assert!(by_name("label_calibrate")["inputSchema"]["properties"]["seed"].is_object());
        assert!(
            by_name("label_resolve")["inputSchema"]["properties"]["fault_verdicts"]["items"]["properties"]["decided_by"]
                .is_object()
        );
        assert!(by_name("label_next_task")["inputSchema"]["properties"]["include_reference"].is_object());
        assert!(by_name("label_next_task")["inputSchema"]["properties"]["image_format"].is_object());
        assert!(by_name("bundle_verify")["inputSchema"]["properties"]["dir"].is_object());
    }

    #[test]
    fn protocol_handshake_ping_notifications_and_errors_over_memory_transport() {
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"0\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"no/such/method\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"pipeline_status\",\"arguments\":\"not-an-object\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":6}\n",
            "not valid json\n"
        );
        let mut out = Vec::new();
        run_mcp_stdio(Cursor::new(input.as_bytes()), &mut out, &client).expect("mcp loop runs");
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 9, "notification & blank produce no output: {text}");
        assert_eq!(lines[0]["result"]["protocolVersion"], json!("2024-11-05"));
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], json!("motions-mcp"));
        assert_eq!(
            lines[0]["result"]["serverInfo"]["version"],
            json!(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(lines[0]["result"]["capabilities"]["tools"], json!({}));
        assert_eq!(lines[0]["result"]["capabilities"]["prompts"], json!({}));
        assert!(
            lines[0]["result"]["instructions"]
                .as_str()
                .is_some_and(|s| {
                    s.contains("pipeline_status")
                        && s.contains("server_health")
                        && s.contains("ONBOARDING")
                        && s.contains("agent:mcp")
                })
        );
        assert_eq!(lines[1]["result"]["protocolVersion"], json!("2025-03-26"));
        assert_eq!(lines[2], json!({ "jsonrpc": "2.0", "id": 2, "result": {} }));
        assert_eq!(lines[3]["result"]["tools"].as_array().unwrap().len(), 61);
        assert_eq!(lines[4]["error"]["code"], json!(-32601));
        assert_eq!(lines[5]["error"]["code"], json!(-32602));
        assert_eq!(lines[6]["error"]["code"], json!(-32600)); // id: null rejected
        assert_eq!(lines[7]["error"]["code"], json!(-32600)); // missing method rejected
        assert_eq!(lines[8]["error"]["code"], json!(-32700));
    }

    #[test]
    fn strict_argument_validation_rejects_typos_wrong_types_and_empty_video_ids() {
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"settings_set\",\"arguments\":{\"key\":\"split_seed\",\"value\":7,\"dry_run\":\"true\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"settings_set\",\"arguments\":{\"key\":\"split_seed\",\"value\":7,\"dryRun\":true}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"extract_dots\",\"arguments\":{\"video_ids\":[]}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"extract_dots\",\"arguments\":{\"video_ids\":\"vid_1\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"models_download\",\"arguments\":{\"catalog_id\":\"movenet_lightning\",\"timeout_secs\":-5}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"models_register\",\"arguments\":{\"model_id\":\"m1\",\"local_path\":\"/tmp/m.onnx\",\"commercial_ok\":\"false\"}}}\n"
        );
        let mut out = Vec::new();
        run_mcp_stdio(Cursor::new(input.as_bytes()), &mut out, &client).expect("mcp loop runs");
        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 6);
        for (idx, line) in lines.iter().enumerate() {
            assert_eq!(
                line["result"]["isError"],
                json!(true),
                "case {idx} must fail locally before hitting server: {line}"
            );
            let txt = line["result"]["content"][0]["text"].as_str().unwrap();
            assert!(
                !txt.contains('\n'),
                "case {idx} tool text must be compact JSON (no pretty-print newlines): {txt}"
            );
            assert!(
                !txt.contains("cannot reach workbench"),
                "case {idx} must fail validation locally, not hit network: {txt}"
            );
        }
    }

    #[test]
    fn prompts_list_and_get_and_direct_jsonrpc_handler_work() {
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp-http");
        let list_resp = handle_jsonrpc_message(
            &client,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "prompts/list"}),
        )
        .expect("prompts/list returns response");
        let prompts = list_resp["result"]["prompts"].as_array().unwrap();
        assert_eq!(prompts.len(), 3);
        let names: Vec<&str> = prompts.iter().filter_map(|p| p["name"].as_str()).collect();
        assert!(names.contains(&"motions_get_started"));
        assert!(names.contains(&"motions_run_training_pipeline"));
        assert!(names.contains(&"motions_label_reps"));

        let get_resp = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "prompts/get",
                "params": { "name": "motions_get_started", "arguments": { "user_goal": "train squats" } }
            }),
        )
        .expect("prompts/get returns response");
        let text = get_resp["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap();
        assert!(text.contains("train squats"));
        assert!(text.contains("server_health"));
        assert!(text.contains("pipeline_status"));

        let bad_resp = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompts/get",
                "params": { "name": "no_such_prompt" }
            }),
        )
        .unwrap();
        assert_eq!(bad_resp["error"]["code"], json!(-32602));

        // Notifications return None from direct handler too.
        assert!(
            handle_jsonrpc_message(
                &client,
                &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            )
            .is_none()
        );

        let res_list = handle_jsonrpc_message(
            &client,
            &json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}),
        )
        .expect("resources/list returns response");
        assert_eq!(res_list["result"]["resources"].as_array().unwrap().len(), 4);

        let res_read = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "resources/read",
                "params": {"uri": "motions://guide/quickstart"}
            }),
        )
        .expect("resources/read returns response");
        assert!(
            res_read["result"]["contents"][0]["text"]
                .as_str()
                .unwrap()
                .contains("manifest.json")
        );

        let guide_call = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "motions_guide", "arguments": {"topic": "overview"}}
            }),
        )
        .expect("motions_guide tool call returns response");
        assert_eq!(guide_call["result"]["isError"], json!(false));
        assert!(
            guide_call["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("motions-lab")
        );
    }
}
