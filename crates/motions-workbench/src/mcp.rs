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
         1) First call `server_health` AND `pipeline_status` before making assumptions. Check `environment` (`ffmpeg_available`, `python_training_ready`, `training_scripts_ready`, `motions_cli_on_path`), `active_pose_model_id`, `counts`, `bundle_loaded`, `configured_api_key_envs`, and `next_action`. Then identify the connected Training session with `training_sessions_list` (the entry where `is_connected` is true) and inspect the relevant Experiment line with `experiment_lines_list` / `experiment_lines_get` (pass `line_id` to `pipeline_status`, `runs_list`, `train_start`, and `runs_combine` to scope work to that line). This MCP connection is bound to one connected Training session: creating a new session with `training_sessions_create` does NOT switch this connection, so always pass `session_id` / `line_id` explicitly and update the line's working brief and decisions (`experiment_lines_update`) as you learn. Session and line context is also available as MCP resources `motions://training-sessions/{{id}}/context` and `motions://training-sessions/{{id}}/lines/{{line_id}}/context`; never load every run report into context up front. Need the full manual, dataset manifest JSON schema, labeling loop, or troubleshooting? Call `motions_guide` (topics: `overview`, `quickstart`, `labeling`, `troubleshooting`, `all`) or read MCP resources `motions://guide/*`.\n\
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
         - Use `reps_inspect` to view `grid.png`/`chart.png` without acquiring a lease, and `rubrics_set_fault` to re-enable any fault disabled by `label_calibrate(apply=true)`. Note: `train_start` permanently locks the test split once pre-flight checks pass, saves a versioned snapshot, and auto-promotes to live `bundle/` only when locked-test `combined_score` beats or ties the active champion (use `runs_list`/`runs_promote` to inspect or roll back).\n\
         - Protocol P1 (label consistency): calibrate `code_rule` thresholds from `signals_compute(compare_reference=true)` on reference vs non-reference clips before guessing numbers; run a 20-30 segment pilot via `label_autolabel(max_tasks=30)` or `label_next_task` and check `label_summary.label_quality.per_fault` and `fault_yes_counts` — if any `llm` fault has `cant_tell` rate > 0.30, revise its `description`/`required_views` via `exercises_save` before mass labeling. `label_create` by `agent:*` defaults to `status='proposed'` (human callers default to `'accepted'`). Use `labels_tag` and `tags` filters (`videos_list`, `labels_list`, `label_next_task`, `label_autolabel`) to organize and slice label batches.\n\
         - Protocol P4 (seeing-model uniformity): `train_start` refuses mixed `pose_model_sha256` dot tables before locking `test` with `reason_code: 'mixed_pose_models'` and `suggested_tools`; follow `suggested_tools` (`extract_dots` with `pose_model_id` and `reextract_mismatched: true`) to re-extract mismatches with one seeing model (override only deliberately with `train_start(allow_mixed_pose_models=true)`).{autostart_note}",
        client.server(),
        client.actor()
    )
}

const PROMPT_CONTEXT_MAX_CHARS: usize = 1400;

fn prompt_arg(name: &str, description: &str) -> Value {
    json!({ "name": name, "description": description, "required": false })
}

fn with_prompt_context_args(mut args: Vec<Value>) -> Vec<Value> {
    args.push(prompt_arg(
        "session_id",
        "Optional Training session ID for the compact context (defaults to the connected session; a different session requires reconnecting before live work)",
    ));
    args.push(prompt_arg(
        "line_id",
        "Optional Experiment line ID used to scope status and context (defaults to Main; pass explicitly for non-Main work)",
    ));
    args
}

/// Returns the guided MCP prompts exposed by `prompts/list`.
pub fn prompt_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "motions_get_started",
            "description": "Inspect compact local readiness and pipeline context, explain motions in plain language, and ask before any setup changes.",
            "arguments": with_prompt_context_args(vec![prompt_arg(
                "user_goal",
                "Optional goal stated by the user (e.g., train a squat model, label reps, check readiness)"
            )])
        }),
        json!({
            "name": "motions_run_training_pipeline",
            "description": "Step-by-step playbook with compact session/line/next-action context, checkpoints, and licence/split guardrails; detailed reports stay on demand.",
            "arguments": with_prompt_context_args(vec![
                prompt_arg(
                    "exercise_id",
                    "Optional target exercise ID (e.g., squat, glute_bridge, bird_dog)"
                ),
                prompt_arg(
                    "dataset_path",
                    "Optional path to a local dataset manifest JSON or folder of videos"
                ),
            ])
        }),
        json!({
            "name": "motions_label_reps",
            "description": "Guided vision labeling with compact queue/session/line context, leased task cards, JPEG optimization, and consensus checks.",
            "arguments": with_prompt_context_args(vec![
                prompt_arg(
                    "model",
                    "Optional reviewer identifier for independent vote tracking (defaults to the connected MCP actor)"
                ),
                prompt_arg(
                    "exercise_id",
                    "Optional exercise filter (e.g., squat, glute_bridge, bird_dog)"
                ),
            ])
        }),
    ]
}

fn prompt_arg_string(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn truncate_prompt_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut truncated: String = value
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    truncated.push('…');
    truncated
}

fn compact_prompt_text(value: &str, max_chars: usize) -> String {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_prompt_chars(&normalized, max_chars)
}

fn compact_prompt_json(value: &Value, max_chars: usize) -> String {
    compact_prompt_text(&compact_json(value), max_chars)
}

fn cap_prompt_context(essential: Vec<String>, optional: Vec<String>) -> String {
    let mut block = essential.join("\n");
    for line in optional {
        let candidate = format!("{block}\n{line}");
        if candidate.chars().count() <= PROMPT_CONTEXT_MAX_CHARS {
            block = candidate;
        }
    }
    truncate_prompt_chars(&block, PROMPT_CONTEXT_MAX_CHARS)
}

/// Builds a small live snapshot for `prompts/get`. Full session/line contexts and
/// run reports are deliberately read only by the agent when a task needs them.
fn build_compact_prompt_context(client: &MotionsClient, name: &str, args: &Value) -> String {
    let (connected_session_id, connected_line_id) = connected_session_and_main_line(client)
        .unwrap_or_else(|| {
            (
                FALLBACK_CONNECTED_SESSION_ID.to_string(),
                FALLBACK_MAIN_LINE_ID.to_string(),
            )
        });
    let session_id = prompt_arg_string(args, "session_id").unwrap_or(connected_session_id.clone());
    let line_id = prompt_arg_string(args, "line_id").unwrap_or(connected_line_id);
    let safe_session_id = compact_prompt_text(&session_id, 80);
    let safe_line_id = compact_prompt_text(&line_id, 80);
    let mut essential = vec![
        "[Compact context — live snapshot when available; refresh only if stale]".to_string(),
        format!("Context: session_id=\"{safe_session_id}\" · line_id=\"{safe_line_id}\"."),
        format!(
            "Scope: training_sessions_get(session_id=\"{safe_session_id}\"); experiment_lines_get(line_id=\"{safe_line_id}\"); pass line_id to line-scoped tools."
        ),
    ];

    if session_id != connected_session_id {
        essential.push(format!(
            "Session mismatch: this MCP connection is bound to \"{connected_session_id}\". Reconnect/open \"{safe_session_id}\" before live work; no live status was injected."
        ));
        essential.push(
            "Details on demand: after reconnecting, read only the task-specific session/line context; never dump all runs/reports."
                .to_string(),
        );
        return cap_prompt_context(essential, Vec::new());
    }

    let status = client
        .get_with_query("/api/pipeline/status", &[("line_id", line_id.as_str())])
        .ok();
    let status_matches = status.as_ref().is_some_and(|snapshot| {
        let snapshot_session = snapshot
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or(connected_session_id.as_str());
        let snapshot_line = snapshot
            .get("line_id")
            .and_then(Value::as_str)
            .unwrap_or(line_id.as_str());
        snapshot_session == session_id && snapshot_line == line_id
    });
    if status_matches {
        if let Some(next) = status
            .as_ref()
            .and_then(|snapshot| snapshot.get("next_action"))
        {
            let explanation = compact_prompt_text(
                next.get("explanation").and_then(Value::as_str).unwrap_or(""),
                160,
            );
            let step_id = compact_prompt_text(
                next.get("step_id").and_then(Value::as_str).unwrap_or(""),
                40,
            );
            let tool = compact_prompt_text(
                next.get("mcp_tool").and_then(Value::as_str).unwrap_or(""),
                80,
            );
            let tool_args = compact_prompt_json(next.get("mcp_args").unwrap_or(&Value::Null), 120);
            let command = compact_prompt_text(
                next.get("command").and_then(Value::as_str).unwrap_or(""),
                120,
            );
            essential.push(format!(
                "Pipeline next: {explanation} [{step_id}]. Tool: `{tool}` args `{tool_args}`; CLI: `{command}`."
            ));
        }
    } else {
        essential.push(format!(
            "Pipeline: live scoped status unavailable; call `pipeline_status(line_id=\"{safe_line_id}\")` before acting."
        ));
    }
    essential.push(format!(
        "Details on demand: {} · {}. Fetch only task-specific details; never dump all runs/reports.",
        training_session_resource_uri(&session_id),
        experiment_line_resource_uri(&session_id, &line_id)
    ));

    let mut optional = Vec::new();
    if status_matches
        && let Some(snapshot) = status.as_ref()
    {
        match name {
            "motions_run_training_pipeline" => {
                let facts = json!({
                    "labels": snapshot.get("label_counts").cloned().unwrap_or(Value::Null),
                    "test_split_locked": snapshot.get("test_split_locked").cloned().unwrap_or(Value::Null),
                    "test_budget": snapshot.get("test_budget").cloned().unwrap_or(Value::Null),
                    "completed_runs": snapshot.pointer("/run/completed_runs").cloned().unwrap_or(json!(0)),
                });
                optional.push(format!("Snapshot: `{}`.", compact_prompt_json(&facts, 260)));
            }
            "motions_label_reps" => {
                let facts = snapshot.get("label_counts").cloned().unwrap_or(json!({}));
                optional.push(format!("Queue snapshot: `{}`.", compact_prompt_json(&facts, 260)));
            }
            _ => {}
        }
    }

    if name == "motions_get_started" {
        if let Ok(health) = client.get("/api/health") {
            let environment = health.get("environment").cloned().unwrap_or(json!({}));
            let facts = json!({
                "ffmpeg": environment.get("ffmpeg_available").cloned().unwrap_or(Value::Null),
                "python_training_ready": environment.get("python_training_ready").cloned().unwrap_or(Value::Null),
                "active_pose_model_id": health.get("active_pose_model_id").cloned().unwrap_or(Value::Null),
                "videos": health.pointer("/counts/videos").cloned().unwrap_or(Value::Null),
                "labels": health.pointer("/counts/labels").cloned().unwrap_or(Value::Null),
                "runs": health.pointer("/counts/runs").cloned().unwrap_or(Value::Null),
                "bundle_loaded": health.get("bundle_loaded").cloned().unwrap_or(Value::Null),
            });
            optional.push(format!("Readiness: `{}`.", compact_prompt_json(&facts, 300)));
        }
    } else if let Ok(line_context) = client.get(&format!(
        "/api/experiment-lines/{}/context",
        encode_path_segment(&line_id)
    )) {
        let title = line_context
            .pointer("/experiment_line/title")
            .and_then(Value::as_str)
            .unwrap_or("");
        let brief = line_context
            .pointer("/working_brief/summary")
            .and_then(Value::as_str)
            .unwrap_or("");
        let next = line_context
            .pointer("/working_brief/next_action")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !title.trim().is_empty() {
            optional.push(format!("Line: \"{}\".", compact_prompt_text(title, 80)));
        }
        let brief_parts = [
            (!brief.trim().is_empty()).then(|| format!("brief: {}", compact_prompt_text(brief, 140))),
            (!next.trim().is_empty()).then(|| format!("next: {}", compact_prompt_text(next, 140))),
        ];
        let brief_text = brief_parts
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("; ");
        if !brief_text.is_empty() {
            optional.push(format!("Line {}", compact_prompt_text(&brief_text, 280)));
        }
    }

    cap_prompt_context(essential, optional)
}

fn get_prompt_messages(
    client: &MotionsClient,
    name: &str,
    args: &Value,
) -> Result<Value, (i64, String)> {
    if !matches!(
        name,
        "motions_get_started" | "motions_run_training_pipeline" | "motions_label_reps"
    ) {
        return Err((-32602, format!("Unknown MCP prompt '{name}'")));
    }
    let context = build_compact_prompt_context(client, name, args);
    match name {
        "motions_get_started" => {
            let goal = prompt_arg_string(args, "user_goal")
                .map(|g| format!("The user mentioned this goal: \"{}\".\n", compact_prompt_text(&g, 160)))
                .unwrap_or_default();
            Ok(json!({
                "description": "Onboard the user with compact readiness context and ask clear next-step questions before changes.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "{context}\n\n{goal}Please help me get started with the `motions` MCP workbench:\n\
                                 1. Use the compact readiness context above; refresh `server_health` and scoped `pipeline_status` only for stale or missing facts.\n\
                                 2. Summarize in plain, everyday English what `motions` does, what is ready (ffmpeg, Python training, active seeing model, videos, labels, loaded bundle), and what is missing.\n\
                                 3. Ask my goal, target exercise(s), video/dataset location and licence, preferred labeling method, and whether to proceed step-by-step or end-to-end. Ask whether clinician gold labels exist.\n\
                                 4. Stop after a short plan. Do NOT start downloads, imports, splits, training, or promotion without my confirmation."
                            )
                        }
                    }
                ]
            }))
        }
        "motions_run_training_pipeline" => {
            let ex = prompt_arg_string(args, "exercise_id")
                .map(|value| compact_prompt_text(&value, 80))
                .unwrap_or_else(|| "squat / glute_bridge / bird_dog".to_string());
            let ds = prompt_arg_string(args, "dataset_path")
                .map(|p| format!("Dataset path provided: `{}`.\n", compact_prompt_text(&p, 240)))
                .unwrap_or_default();
            Ok(json!({
                "description": "Guided 8-step execution from compact session/line/next-action context.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "{context}\n\n{ds}Guide me through the `motions` 8-step training pipeline for exercise(s): {ex}.\n\
                                 1. Start from the compact next action above. Explain what is done/next and ask only for missing inputs; refresh status only if stale.\n\
                                 2. Fetch only task-specific details. Enforce `commercial_ok` and strict person-level splits; select on val/internal holdout, never locked test.\n\
                                 3. Use `wait: false` + `jobs_wait`. Confirm before `splits_lock`, `train_start`, `runs_combine`, `runs_promote`, or destructive actions.\n\
                                 4. Ask visual labeling (`label_next_task`/`label_submit`) versus `label_autolabel` (server API key); calibrate only with expert gold labels.\n\
                                 5. Compare `benchmark_get` and line-scoped `runs_list`, fetching finalist `runs_get` reports only as needed. Verify with `bundle_verify`; ask before `bundle_load` or promotion."
                            )
                        }
                    }
                ]
            }))
        }
        "motions_label_reps" => {
            let model = prompt_arg_string(args, "model")
                .map(|value| compact_prompt_text(&value, 80))
                .unwrap_or_else(|| client.actor().to_string());
            let ex = prompt_arg_string(args, "exercise_id")
                .map(|e| format!(" filtered to exercise `{}`", compact_prompt_text(&e, 80)))
                .unwrap_or_default();
            Ok(json!({
                "description": "Guided rep vision labeling from compact queue and session/line context.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "{context}\n\nStart a rep labeling session{ex} using reviewer model `{model}`:\n\
                                 1. Use the compact queue snapshot; call `label_summary` only if stale. Call `rubrics_list` for active faults.\n\
                                 2. Pull one task with `label_next_task(model=\"{model}\", image_format=\"jpeg\")`. After viewing an exercise reference once, pass `include_reference: false`.\n\
                                 3. Inspect only the current card's `grid.png`, `chart.png`, and `metrics.json`; answer every active LLM fault (`yes`, `no`, or `cant_tell`) with frame evidence, then call `label_submit`.\n\
                                 4. Call `label_release` for unfinished leases. Report concise consensus counts and disputed reps (`label_disputed`), not full label history."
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

fn triple_joint_array_schema(desc: &str) -> Value {
    json!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": 3,
        "maxItems": 3,
        "description": desc
    })
}

/// JSON schema for `motions_core::SignalSpec` (`#[serde(tag = "kind", rename_all = "snake_case")]`).
fn signal_spec_schema() -> Value {
    json!({
        "type": "object",
        "description": "SignalSpec tagged by 'kind': angle (joints=[a,b,c]), mean_angle_pair (left=[a,b,c], right=[d,e,f]), distance (from, to, normalize='torso'|'pixels'), torso_tilt, or builtin (name='mean_knee'|'mean_hip'|'bird_dog_extension')",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["angle", "mean_angle_pair", "distance", "torso_tilt", "builtin"],
                "description": "Signal kind discriminator"
            },
            "joints": triple_joint_array_schema("Three joint names [proximal, vertex, distal] for kind='angle'"),
            "left": triple_joint_array_schema("Left-side three joint names for kind='mean_angle_pair'"),
            "right": triple_joint_array_schema("Right-side three joint names for kind='mean_angle_pair'"),
            "from": prop_str("Start joint name for kind='distance'"),
            "to": prop_str("End joint name for kind='distance'"),
            "normalize": { "type": "string", "enum": ["torso", "pixels"], "description": "Normalization basis for kind='distance' (required for distance signals)" },
            "name": { "type": "string", "enum": ["mean_knee", "mean_hip", "bird_dog_extension"], "description": "Built-in preset name for kind='builtin'" }
        },
        "required": ["kind"],
        "additionalProperties": false
    })
}

/// JSON schema for `motions_core::SegmentationSpec` (`#[serde(tag = "mode", rename_all = "snake_case")]`).
fn segmentation_spec_schema() -> Value {
    json!({
        "type": "object",
        "description": "SegmentationSpec tagged by 'mode': cycle (signal, polarity='dip'|'rise', min_amplitude_deg, min_rep_duration_ms, hysteresis_deg, smoothing_window), hold (signal, polarity='above'|'below', threshold, min_duration_ms, min_gap_ms, smoothing_window), or intervals ({mode: 'intervals'})",
        "properties": {
            "mode": { "type": "string", "enum": ["cycle", "hold", "intervals"], "description": "Segmentation mode" },
            "signal": signal_spec_schema(),
            "polarity": { "type": "string", "enum": ["dip", "rise", "above", "below"], "description": "Signal polarity ('dip'/'rise' for cycle; 'above'/'below' for hold)" },
            "min_amplitude_deg": { "type": "number", "description": "Cycle minimum amplitude in degrees (> 0, default 20)" },
            "min_rep_duration_ms": prop_int_range("Cycle minimum repetition duration in ms (>= 100, default 600)", Some(0), None),
            "hysteresis_deg": { "type": "number", "description": "Cycle hysteresis band in degrees (> 0 and < min_amplitude_deg, default 10)" },
            "smoothing_window": prop_int_range("Moving-median smoothing window in frames (>= 1, default 5)", Some(1), None),
            "threshold": { "type": "number", "description": "Hold activation threshold in signal units (required for hold mode)" },
            "min_duration_ms": prop_int_range("Hold minimum duration in ms (>= 100, default 2000)", Some(0), None),
            "min_gap_ms": prop_int_range("Hold gap merge tolerance in ms (< min_duration_ms, default 300)", Some(0), None)
        },
        "required": ["mode"],
        "additionalProperties": false
    })
}

fn code_rule_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "metric": prop_str("Measurable metric or '<signal_name>.<stat>'"),
            "op": { "type": "string", "enum": ["gt", "gte", "lt", "lte"] },
            "threshold": { "type": "number", "description": "Numeric comparison threshold" },
            "explanation_template": prop_str("Human-readable explanation template")
        },
        "required": ["metric", "op", "threshold", "explanation_template"],
        "additionalProperties": false
    })
}

fn reference_rule_schema() -> Value {
    json!({
        "type": "object",
        "description": "Optional reference-deviation rule for decided_by='code' faults (mutually exclusive with code_rule: a code fault defines exactly one of code_rule or reference_rule). Compares the segment pose profile against reference profiles (mean deviation_pct must exceed threshold_pct for verdict='yes').",
        "properties": {
            "threshold_pct": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 500.0, "description": "Mean reference deviation percentage threshold in (0, 500]" },
            "top_n": prop_int_range("Number of top feature deviations to record in 'deviations' (1..=10, default 3)", Some(1), Some(10)),
            "reference_rep_id": prop_str("Optional specific reference rep/segment ID to compare against instead of the exercise/view reference pool")
        },
        "required": ["threshold_pct"],
        "additionalProperties": false
    })
}

fn rubric_fault_schema() -> Value {
    json!({
        "type": "object",
        "description": "One rubric fault checklist entry",
        "properties": {
            "id": prop_str("Unique fault identifier"),
            "title": prop_str("Short fault title"),
            "description": prop_str("Fault description for reviewers"),
            "decided_by": { "type": "string", "enum": ["code", "llm"], "description": "Who decides this fault" },
            "required_views": { "type": "array", "items": { "type": "string", "enum": ["side", "front", "other"] }, "description": "Camera views where this fault applies" },
            "focus_phases": { "type": "array", "items": { "type": "string" }, "description": "Movement phases to focus on" },
            "code_rule": code_rule_schema(),
            "reference_rule": reference_rule_schema(),
            "good_example": prop_str("Optional good-form example note"),
            "bad_example": prop_str("Optional bad-form example note"),
            "auto_label_enabled": { "type": "boolean", "description": "Whether LLM auto-labeling includes this fault (default true)" },
            "target_joints": { "type": "array", "items": { "type": "string" }, "description": "Canonical 12-body-joint targets for training fault loss. Omit (or null) on an existing fault id to inherit its current mapping; omit on a new legacy-named fault to use the built-in starter fallback; pass [] explicitly for an intentional zero-joint target." }
        },
        "required": ["id", "title", "description", "decided_by"],
        "additionalProperties": false
    })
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

/// Returns the 80 MCP tool definitions exposed by `tools/list`.
pub fn tool_definitions() -> Vec<Value> {
    vec![
        tool_ro(
            "server_health",
            "Read workbench server health, loaded bundle metadata, test_split_locked, active_pose_model_id, entity counts, names-only configured_api_key_envs, and the single server-side `accelerator` status object (also at `environment.accelerator`; GET /api/health). `accelerator` has state (none | detected_not_usable | usable), kind (cuda | mps | null), name, label (human summary shared by all doors), detail (plain-English reason), fix (machine-readable setup options or \"none\"), selftest (pass | fail | not_run), selftest_error, torch_version, torch_cuda_build, cuda_channel, and setup_warning. Legacy `gpu_available` is true only when `accelerator.state == \"usable\"`. Pass `refresh_accelerator: true` to force a fresh hardware detection and GPU self-test (Try again) before returning health; default false reads the cached probe/self-test result.",
            schema(
                json!({
                    "refresh_accelerator": prop_bool("Force fresh accelerator detection and GPU self-test before returning health (the Try again re-check action; default false uses cached probe/self-test result)", false)
                }),
                &[],
            ),
        ),
        tool_ro(
            "pipeline_status",
            "Show Training pipeline readiness steps (each with run_state: pending|working|reused|done), active run iteration context (run.current_number, run.current_id, run.phase), and the exact next action (both CLI command and mcp_tool/mcp_args) via GET /api/pipeline/status. Pass optional `line_id` to scope readiness and the next action to one Experiment line (?line_id=...).",
            schema(
                json!({
                    "line_id": prop_str("Optional Experiment line ID (e.g. line_0001 for the Main line) to scope pipeline readiness to that line")
                }),
                &[],
            ),
        ),
        tool_ro(
            "training_sessions_list",
            "List all Training sessions (independent Steps 1-8 workspaces) in the catalog with titles, status, and live summary facts for the connected session (GET /api/training-sessions). The connected session is the entry with is_connected=true; this MCP connection is bound to that one session.",
            schema(json!({}), &[]),
        ),
        tool_rw(
            "training_sessions_create",
            "Create a genuinely empty independent Training session (a brand-new Steps 1-8 workspace) via POST /api/training-sessions. IMPORTANT: this does NOT switch this MCP connection — the connection stays bound to the currently connected session, so inspect or use the new session explicitly via training_sessions_get with its session_id. To work inside it in a separate process, start its own engine with the `serve_cmd` printed by its open instructions (`motions serve --data-dir <session-data-dir> --port-fallback`) or use the browser session switcher; `motions sessions open <id>` only prints that info and never starts a server.",
            schema(
                json!({
                    "title": prop_str("New Training session title (required)"),
                    "notes": prop_str("Optional session notes")
                }),
                &["title"],
            ),
            false,
        ),
        tool_ro(
            "training_sessions_get",
            "Get one Training session's full context (steps, counts, split lock, test budget, experiment lines, runs, jobs, champion) via GET /api/training-sessions/{session_id}/context. Live facts are trusted only for the connected session; other sessions report catalog facts.",
            schema(
                json!({
                    "session_id": prop_str("Training session ID (e.g. session_0001)")
                }),
                &["session_id"],
            ),
        ),
        tool_rw(
            "training_sessions_update",
            "Rename, archive/unarchive, or annotate a Training session via PATCH /api/training-sessions/{session_id}. The same PATCH also exposes guarded storage actions: `purge` (`\"dry_run\"` or `\"apply\"`) permanently deletes one session and its data, and `maintenance` (`\"dry_run\"` or `\"apply\"`) runs catalog-wide GC of shared media and dot-cache stores (the session_id in the URL only locates the workbench; the shared immutable model store is excluded). Always run the matching `dry_run` first. PURGE is only for archived sessions, requires `purge=\"apply\"` together with `purge_confirm=\"<session_id>\"`, and is never allowed for the connected session, the catalog root/default session, or while the target session engine is running. Never combine `purge` and `maintenance`, and never combine either with `title`, `status`, or `notes`.",
            schema(
                json!({
                    "session_id": prop_str("Training session ID (e.g. session_0001)"),
                    "title": prop_str("Optional new session title"),
                    "status": { "type": "string", "enum": ["active", "archived"], "description": "Optional lifecycle status: 'active' or 'archived'" },
                    "notes": prop_str("Optional session notes (full replacement when provided)"),
                    "purge": { "type": "string", "enum": ["dry_run", "apply"], "description": "Optional session purge action: 'dry_run' first to inspect plan/blockers, or 'apply' to permanently purge an archived session (requires purge_confirm=<session_id>; never connected/root/target engine running). Cannot combine with maintenance or title/status/notes" },
                    "purge_confirm": prop_str("Optional confirmation for purge='apply'; must exactly equal session_id"),
                    "maintenance": { "type": "string", "enum": ["dry_run", "apply"], "description": "Optional catalog-wide storage maintenance action: 'dry_run' first to inspect shared media/dot-cache GC candidates, or 'apply' to sweep them (session_id only locates the workbench URL; shared model store excluded). Cannot combine with purge or title/status/notes" }
                }),
                &["session_id"],
            ),
            true,
        ),
        tool_ro(
            "videos_list",
            "List imported videos with optional filters and pagination (GET /api/videos). Returns {total, offset, limit, has_more, videos}.",
            schema(
                json!({
                    "split": { "type": "string", "enum": ["train", "val", "test"], "description": "Optional split filter" },
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "person_id": prop_str("Optional person_id filter"),
                    "has_dots": { "type": "boolean", "description": "Optional filter: true for videos with extracted dot tables, false for those without (omit to return all)" },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional AND-match tag filter: only videos carrying every listed tag" },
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
                    "commercial_ok": { "type": "boolean", "description": "Optional commercial-use licence flag (unset when omitted)" },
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
                    "is_reference": { "type": "boolean", "description": "Mark or unmark as a good-form reference video (omit to leave unchanged)" },
                    "camera_view": { "type": "string", "enum": ["side", "front", "other"], "description": "Updated camera view tag" },
                    "dataset": prop_str("Updated dataset name"),
                    "licence": prop_str("Updated licence string"),
                    "commercial_ok": { "type": "boolean", "description": "Updated commercial-use licence flag (omit to leave unchanged)" },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional full replacement list of tags (normalized lowercase, deduped, validated against profile tag_fields; pass [] to clear)" }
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
                    "pose_model_path": prop_str("Optional override path to local ONNX pose model (mutually exclusive with pose_model_id)"),
                    "pose_model_id": prop_str("Optional registered seeing-model ID to extract with (mutually exclusive with pose_model_path)"),
                    "skip_existing": prop_bool("Skip videos whose dot table already exists on disk", false),
                    "reextract_mismatched": prop_bool("Re-extract videos whose existing dot table pose_model_sha256 differs from the selected target model (skips matching ones; takes precedence over skip_existing, default false)", false),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer polling jobs_get for slow jobs)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_rw(
            "dots_import",
            "Import external landmark frames (e.g. MediaPipe 33-pt) into a canonical pixel-space dot table via POST /api/jobs/import-dots. Research/offline-only unless a matching ONNX seeing model is registered (runs trained on unbacked external:* dots cannot be promoted: external_dots_not_shippable). Saves an immutable content-addressed raw sidecar under dots_raw/. Max 20,000 strictly-increasing frames per call (split longer videos into separate clips); coordinates and scores validated server-side (score_divisor required for 0-100 scores). Prefer wait=false and monitor with jobs_wait.",
            schema(
                json!({
                    "video_id": prop_str("Imported training video ID whose dimensions, person_id, and licence are already recorded in the index"),
                    "source": {
                        "type": "object",
                        "description": "External landmark extractor provenance",
                        "properties": {
                            "model_id": prop_str("External extractor model ID (e.g. mediapipe_pose_landmarker)"),
                            "model_version": prop_str("External extractor model version string (non-empty)"),
                            "licence": prop_str("Landmark/dataset licence string (required non-empty, e.g. CC-BY-4.0 or Apache-2.0)"),
                            "commercial_ok": prop_bool("Whether source licence permits commercial use (default false — never assume commercial cleanliness)", false),
                            "model_sha256": prop_str("Optional real source model weights SHA-256 (64 lowercase hex chars). When omitted, pose_model_id becomes 'external:<model_id>' and pose_model_sha256 is a deterministic descriptor hash"),
                            "source_skeleton_name": prop_str("Source landmark layout name (non-empty, e.g. mediapipe_pose_33)"),
                            "score_divisor": { "type": "number", "exclusiveMinimum": 0.0, "description": "Positive finite divisor applied to raw keypoint scores to map them into 0..=1 (default 1.0; e.g. 100.0 for 0-100 scores)" }
                        },
                        "required": ["model_id", "model_version", "licence", "source_skeleton_name"],
                        "additionalProperties": false
                    },
                    "coordinate_space": { "type": "string", "enum": ["normalized", "pixels"], "description": "Coordinate space of incoming x/y values: 'normalized' (0..1 fractions of video width/height) or 'pixels'" },
                    "joint_map": {
                        "type": "object",
                        "description": "Map from canonical target joint name (target_skeleton_id, default coco17) to 0-based source keypoint index (< keypoints.len() per frame). Unmapped canonical joints get score 0.",
                        "additionalProperties": { "type": "integer", "minimum": 0 }
                    },
                    "target_skeleton_id": { "type": "string", "enum": ["coco17", "halpe26"], "description": "Target canonical skeleton layout (default coco17)" },
                    "frames": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 20000,
                        "description": "1..=20,000 frames with strictly increasing timestamp_ms (first >= 0) and uniform keypoints array length across all frames",
                        "items": {
                            "type": "object",
                            "properties": {
                                "timestamp_ms": prop_int_range("Frame timestamp in milliseconds (>= 0, strictly increasing across frames)", Some(0), None),
                                "keypoints": {
                                    "type": "array",
                                    "description": "Source keypoints for this frame (same length across all frames)",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "x": { "type": "number", "description": "Keypoint x in coordinate_space units" },
                                            "y": { "type": "number", "description": "Keypoint y in coordinate_space units" },
                                            "score": { "type": "number", "description": "Raw keypoint confidence score (divided by source.score_divisor must land in 0..=1)" }
                                        },
                                        "required": ["x", "y", "score"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "required": ["timestamp_ms", "keypoints"],
                            "additionalProperties": false
                        }
                    },
                    "overwrite": prop_bool("Replace an existing dot table for this video (default false; existing dot table without overwrite is rejected 400)", false),
                    "wait": prop_bool("Wait for background import job to finish (default false; prefer polling jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &["video_id", "source", "coordinate_space", "joint_map", "frames"],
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
        tool_ro(
            "signals_compute",
            "Compute 1-8 named joint-angle/distance/tilt signal curves (timestamps, values, min/max/mean/std/range stats) on an extracted dot table via POST /api/signals/compute. Useful for calibrating custom exercise segmentation and thresholds.",
            schema(
                json!({
                    "video_id": prop_str("Imported (or Testing) video ID that already has an extracted dot table"),
                    "signals": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "description": "1..=8 SignalSpec objects to evaluate",
                        "items": signal_spec_schema()
                    },
                    "max_points": prop_int_range("Maximum curve points to return per signal after bucket averaging (1..=1000, default 200)", Some(1), Some(1000)),
                    "compare_reference": prop_bool("Also compute reference_comparison (deviation_pct, comparable_features, top_deviations) comparing this clip's pose profile against a reference pose profile (default false)", false),
                    "reference_segment_id": prop_str("Optional reference label_id, rep_id, or task segment ID to compare against when compare_reference=true (otherwise uses is_reference:true clips for the exercise/view)")
                }),
                &["video_id", "signals"],
            ),
        ),
        tool_rw(
            "reps_propose",
            "Find repetitions (or hold/interval segments per exercise profile or explicit overrides) and build evidence task cards (grid.png, chart.png, metrics.json, task.json with segment_kind) via POST /api/jobs/reps. Prefer wait=false (default) and poll jobs_get; when wait=true, MCP defaults to timeout_secs=120.",
            schema(
                json!({
                    "video_id": prop_str("Optional single video ID to propose reps for (defaults to all videos with dot tables when video_ids is empty)"),
                    "video_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional list of video IDs to propose reps/cards for (merged with video_id)" },
                    "keyframes": prop_int_range("Optional keyframes per card (5..=12)", Some(5), Some(12)),
                    "segmentation": segmentation_spec_schema(),
                    "intervals": {
                        "type": "object",
                        "description": "Optional explicit time ranges per video_id: {video_id: [{start_ms, end_ms}, ...]} (takes precedence over segmentation for listed videos)",
                        "additionalProperties": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_ms": prop_int_range("Interval start timestamp in ms (>= 0)", Some(0), None),
                                    "end_ms": prop_int_range("Interval end timestamp in ms (> start_ms)", Some(0), None)
                                },
                                "required": ["start_ms", "end_ms"],
                                "additionalProperties": false
                            }
                        }
                    },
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
            "Inspect one rep task card by rep_id OR any stateless time interval by (video_id, start_ms, end_ms) without acquiring a lease. Returns metrics and grid/chart(/reference) images as MCP image blocks; optionally includes per-signal stats and overlapping labels.",
            schema(
                json!({
                    "rep_id": prop_str("Optional rep/task-card ID to inspect (e.g. vid_123_r0). Provide either non-empty rep_id OR video_id + start_ms + end_ms."),
                    "video_id": prop_str("Video ID for interval mode (required with start_ms and end_ms when rep_id is omitted)"),
                    "start_ms": prop_int_range("Interval start timestamp in ms (>= 0, must be < end_ms)", Some(0), None),
                    "end_ms": prop_int_range("Interval end timestamp in ms (> start_ms)", Some(0), None),
                    "keyframes": prop_int("Optional keyframe count for interval inspection (default 6)"),
                    "include_images": prop_bool("Attach grid/chart(/reference) images as MCP image blocks (default true)", true),
                    "include_reference": prop_bool("Include reference image in rep_id card mode when present (default true)", true),
                    "image_format": { "type": "string", "enum": ["png", "jpeg"], "description": "Requested encoding for returned images (default jpeg)" },
                    "include_metrics": prop_bool("Include full metrics.json in the text payload for rep_id mode (default false; interval mode always includes metrics)", false),
                    "include_signals": prop_bool("Include evaluated signal stats for the interval/rep range (default false)", false),
                    "include_labels": prop_bool("Include overlapping saved labels for the interval/rep range (default false)", false)
                }),
                &[],
            ),
        ),
        tool_ro(
            "rubrics_list",
            "List all merged exercise profiles / versioned rubrics including segmentation, signals, tag_fields, phase_labels, and source (builtin or project) (GET /api/rubrics). Pass include_exercise_catalog=true to also include the live exercise catalog from GET /api/exercises (detection_supported, clip_count, has_rubric, rubric_errors).",
            schema(
                json!({
                    "include_exercise_catalog": prop_bool("Also return the live exercise catalog from GET /api/exercises under exercise_catalog", false)
                }),
                &[],
            ),
        ),
        tool_ro(
            "rubrics_get",
            "Get one merged exercise profile / versioned rubric by exercise_id including segmentation, signals, tag_fields, phase_labels, faults, and source (GET /api/rubrics/{exercise_id}).",
            schema(
                json!({ "exercise_id": prop_str("Exercise ID (call rubrics_list to see loaded profiles and rubrics)") }),
                &["exercise_id"],
            ),
        ),
        tool_rw(
            "exercises_save",
            "Create or update a versioned exercise profile (cycle, hold, or intervals segmentation, named signals, rubric faults, tags, phase labels) saved atomically to <data_dir>/exercises/{exercise_id}.json via PUT /api/exercises/{exercise_id}. Never modifies repo rubrics/. Per-fault target_joints: omitted/null inherits the existing mapping for that fault id (or starter fallback on legacy IDs); explicit [] intentionally maps to zero joints.",
            schema(
                json!({
                    "exercise_id": prop_str("Exercise ID to create or update (ASCII letters, digits, '-' or '_')"),
                    "faults": {
                        "type": "array",
                        "description": "Rubric fault checklist for this exercise (omitting target_joints on an existing fault id preserves its current target_joints; explicit [] clears them)",
                        "items": rubric_fault_schema()
                    },
                    "segmentation": segmentation_spec_schema(),
                    "signals": {
                        "type": "object",
                        "description": "Optional named auxiliary signals map: {signal_key: SignalSpec} (keys match ^[a-z][a-z0-9_]*$; 'primary' is reserved)",
                        "additionalProperties": signal_spec_schema()
                    },
                    "required_joints": { "type": "array", "items": { "type": "string" }, "description": "Optional required joint names for this skeleton" },
                    "body_region": { "type": "string", "enum": ["full_body", "upper_body", "lower_body", "core"], "description": "Optional body region hint" },
                    "rubric_version": prop_str("Optional MAJOR.MINOR.PATCH version (defaults to '1.0.0' for new profiles; server auto-bumps on structural fault/segmentation changes for existing ones)"),
                    "title": prop_str("Optional exercise display title (defaults to humanized exercise_id or existing title)"),
                    "summary": prop_str("Optional short exercise summary"),
                    "phase_labels": {
                        "type": "object",
                        "description": "Optional custom movement phase display labels",
                        "properties": {
                            "rest": prop_str("Rest phase label"),
                            "initiating": prop_str("Moving-in phase label"),
                            "peak": prop_str("Peak/hold phase label"),
                            "returning": prop_str("Returning phase label")
                        },
                        "required": ["rest", "initiating", "peak", "returning"],
                        "additionalProperties": false
                    },
                    "tag_fields": {
                        "type": "array",
                        "description": "Optional tag field rules for labeling filters",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": prop_str("Tag field key (lowercase token, no ':')"),
                                "values": { "type": "array", "items": { "type": "string" }, "description": "Suggested allowed tag values" },
                                "allow_custom": { "type": "boolean", "description": "Whether custom values outside 'values' are allowed (default true)" }
                            },
                            "required": ["key"],
                            "additionalProperties": false
                        }
                    },
                    "camera_views": { "type": "array", "items": { "type": "string", "enum": ["side", "front", "other"] }, "description": "Optional supported camera views" },
                    "skeleton_id": { "type": "string", "enum": ["coco17", "halpe26"], "description": "Skeleton layout (default coco17)" },
                    "profile_contract": prop_int_range("Profile contract version (only 1 is supported)", Some(1), Some(1))
                }),
                &["exercise_id", "faults"],
            ),
            true,
        ),
        tool_destructive(
            "rubrics_set_fault",
            "Enable or disable auto_label_enabled on one LLM-decided rubric fault via a layered profile override in <data_dir>/exercises/<exercise_id>.json (PATCH /api/rubrics/{exercise_id}/faults/{fault_id}); never mutates repo rubrics/. Useful to re-enable a fault disabled by label_calibrate(apply=true).",
            schema(
                json!({
                    "exercise_id": prop_str("Exercise ID that has a rubric file (call rubrics_list to see loaded rubrics)"),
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
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional AND-match tag filter on video (or existing label) tags: only lease cards carrying every listed tag" },
                    "include_images": prop_bool("Download and attach card images as MCP image blocks", true),
                    "include_reference": prop_bool("Include reference image when present on the card (default true; pass false after seeing reference once)", true),
                    "image_format": { "type": "string", "enum": ["png", "jpeg"], "description": "Encoding for grid/reference images (default jpeg; png for lossless; jpeg shrinks payload 5-10x)" }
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
                    "raw_response": { "description": "Optional raw response preserved for provenance (string or arbitrary JSON, matching POST /api/label-tasks/{rep_id}/submit)" }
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
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional AND-match tag filter: only labels carrying every listed tag" },
                    "include_submissions": prop_bool("Include full individual submissions & raw_response objects (default false; returns submission_count instead)", false),
                    "limit": prop_int_range("Max labels to return (default 50, max 500)", Some(1), Some(500)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_rw(
            "labels_tag",
            "Add, remove, or replace tags on one or more saved labels (loops over label_ids calling PATCH /api/labels/{id}/tags). Requires at least one non-empty array among add, remove, or set; do not mix non-empty set with add/remove. Returns {updated: [...RepLabel], errors: [{label_id, error, status, ...}]} (isError=true if all fail). Enforces tag grammar and profile tag_fields per label.",
            schema(
                json!({
                    "label_ids": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Label IDs (lbl_...) to update (at least 1)" },
                    "add": { "type": "array", "items": { "type": "string" }, "description": "Tags to add to each label's existing tags" },
                    "remove": { "type": "array", "items": { "type": "string" }, "description": "Tags to remove from each label's tags" },
                    "set": { "type": "array", "items": { "type": "string" }, "description": "Replacement tag list for each label (cannot be combined with non-empty add/remove)" }
                }),
                &["label_ids"],
            ),
            true,
        ),
        tool_rw(
            "label_create",
            "Directly create a rep label for a video timestamp range (POST /api/labels) — useful escape hatch when reps_propose finds 0 reps on a tricky clip. Status default when omitted: human callers 'accepted', agent:* callers 'proposed' (pass status='accepted' as a deliberate escape hatch, or 'proposed'; 'gold' is rejected — use label_import_gold). Auto-fills person_id and exercise_id from video_id when omitted. Non-empty fault_verdicts require a rubric for exercise_id and known fault_ids (agents cannot set code-decided faults); omit fault_verdicts to save quality + notes only for any exercise.",
            schema(
                json!({
                    "video_id": prop_str("Imported video ID"),
                    "start_ms": prop_int("Rep start timestamp in ms"),
                    "end_ms": prop_int("Rep end timestamp in ms (> start_ms)"),
                    "quality": { "type": "string", "enum": ["good", "needs_work"], "description": "Overall rep quality" },
                    "status": { "type": "string", "enum": ["proposed", "accepted"], "description": "Optional direct-create status. Default when omitted: human callers -> 'accepted', agent:* callers -> 'proposed' (candidate awaiting consensus/human review, excluded from training until accepted)." },
                    "person_id": prop_str("Optional person_id (auto-filled from video_id when omitted)"),
                    "exercise_id": prop_str("Optional exercise_id (auto-filled from video_id when omitted). Query rubrics_list for available rubric IDs. Non-empty fault_verdicts require a rubric for this exercise."),
                    "fault_joints": { "type": "array", "items": { "type": "string" }, "description": "Optional list of fault/joint names (legacy body-part list, used only when fault_verdicts is omitted or empty)" },
                    "fault_verdicts": {
                        "type": "array",
                        "description": "Optional rubric-based per-fault verdicts: [{fault_id, decided_by, verdict, confidence, evidence_frame?, reason?}]. Non-empty arrays require a rubric for exercise_id and known non-duplicate fault_ids; agents cannot submit code-decided faults. Takes precedence over fault_joints and derives fault_joints from 'yes' verdicts.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "fault_id": prop_str("Rubric fault ID (e.g. shallow_depth)"),
                                "decided_by": { "type": "string", "enum": ["code", "llm"], "description": "Who decides this fault (normalized from rubric when found)" },
                                "verdict": { "type": "string", "enum": ["yes", "no", "cant_tell"], "description": "Whether the fault is present" },
                                "confidence": { "type": "number", "description": "Confidence in 0..=1" },
                                "evidence_frame": { "type": "integer", "description": "Optional frame index" },
                                "reason": prop_str("Optional short reason")
                            },
                            "required": ["fault_id", "verdict"]
                        }
                    },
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
            "Resolve a disputed label (POST /api/labels/{label_id}/resolve). Flags source='agent' for agent:* actors and source='human' otherwise (plus resolved_by). When resolving a fault-level dispute, pass fault_verdicts too so disagreed faults do not remain cant_tell (non-empty fault_ids are validated against the label's exercise rubric when one exists).",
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
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional AND-match tag filter on video/label tags: only auto-label task cards carrying every listed tag" },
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
            "Compute (and optionally apply) calibration of agent labels against expert gold labels (POST /api/label-tasks/calibrate). Warning: apply=true writes auto_label_enabled=false overrides into <data_dir>/exercises/<exercise_id>.json via the layered profile store (reversible via rubrics_set_fault) and never mutates repo rubrics/<exercise>.json files.",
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
        tool_ro(
            "methods_list",
            "List saved custom training methods with method_contract, method_sha256, description, packages, and updated_at_ms (GET /api/methods). Pass `name` to read back one method's full train.py/export.py source via GET /api/methods/{name}. Built-in method is named 'builtin' and is not listed here.",
            schema(
                json!({
                    "name": prop_str("Optional method name to read back full scripts via GET /api/methods/{name}")
                }),
                &[],
            ),
        ),
        tool_rw(
            "methods_save",
            "Create or atomically overwrite a custom training method under <data_dir>/methods/<name>/ via PUT /api/methods/{name} (method_contract=1). Both scripts are syntax-checked with python -m py_compile without executing user code before swapping into place. Running a custom method via train_start requires a loopback-only server bind AND settings.allow_custom_training_methods=true (ADR-035 trusted local execution).",
            schema(
                json!({
                    "name": prop_str("Method name: non-empty ASCII letters, digits, '-' or '_' ('builtin' is reserved)"),
                    "train_py": prop_str("Full Python source of train.py (1..=262144 UTF-8 bytes; must pass python -m py_compile)"),
                    "export_py": prop_str("Full Python source of export.py (1..=262144 UTF-8 bytes; must pass python -m py_compile)"),
                    "description": prop_str("Optional short description of the training method"),
                    "packages": {
                        "type": "array",
                        "description": "Optional Python package names checked via importlib.util.find_spec at train_start pre-flight (each matching ^[A-Za-z0-9_.-]+$)",
                        "items": { "type": "string", "pattern": "^[A-Za-z0-9_.-]+$" }
                    }
                }),
                &["name", "train_py", "export_py"],
            ),
            true,
        ),
        tool_destructive(
            "train_start",
            "Start training + benchmark + versioned ONNX bundle snapshot (POST /api/jobs/train). Permanently locks the test split once pre-flight checks pass, saves the snapshot under runs/<run_id>/, and auto-promotes to live bundle/ only when the locked-test score beats or ties the current champion unless force_promote=true. Accepts `device` (auto | cpu | cuda | mps; default auto) and runs a fresh accelerator self-test pre-flight before any side effect: `auto` warns without blocking and continues on CPU (`gpu_warning` recorded in job stats and logs) when an accelerator is detected but not usable; an explicit `device` naming an unusable accelerator (cuda/mps) fails fast pre-lock with GuardrailError reason_code='accelerator_not_usable', details.accelerator, and suggested_tools, leaving test_split_locked unchanged; an unknown device fails with reason_code='invalid_device'. Run provenance records the device actually used (`TrainingRunEntry.device` and `TrainingRunEntry.accelerator`, plus <run_dir>/run_device.json). Custom methods additionally require loopback bind and allow_custom_training_methods=true. Prefer wait=false (default) and use jobs_wait/jobs_get.",
            schema(
                json!({
                    "epochs": prop_int_range("Optional training epochs override (1..=200)", Some(1), Some(200)),
                    "force_promote": prop_bool("Promote to live bundle/ even if the locked-test score is lower than the current champion (default false)", false),
                    "allow_mixed_pose_models": prop_bool("Explicitly allow training when contributing dot tables were extracted with different seeing models (pose_model_sha256) or differ from the bundled pose model; stamps run metadata (default false — otherwise train_start fails pre-lock with GuardrailError reason_code='mixed_pose_models' and suggested_tools)", false),
                    "method": { "type": "string", "default": "builtin", "description": "Training method name: 'builtin' (default) or a custom method saved via methods_save (custom methods require loopback bind + allow_custom_training_methods=true)" },
                    "config": { "type": "object", "additionalProperties": true, "description": "Optional method configuration JSON object written to method_config.json (default {})" },
                    "acknowledge_test_reuse": prop_bool("Explicitly allow training when locked-test evaluation budget is exhausted (default false; stamps run test_adaptive_reuse metadata; otherwise fails pre-lock with reason_code='test_budget_exhausted')", false),
                    "device": { "type": "string", "enum": ["auto", "cpu", "cuda", "mps"], "default": "auto", "description": "Training device (default auto: uses self-test-verified CUDA/MPS else CPU with gpu_warning recorded in job stats when an accelerator is detected but not usable; explicit cuda/mps fail pre-lock with reason_code='accelerator_not_usable' and suggested_tools when not usable)" },
                    "line_id": prop_str("Optional Experiment line ID this run belongs to (defaults to the session's active/Main line)"),
                    "strategy": { "type": "string", "enum": ["from_scratch", "continue"], "default": "from_scratch", "description": "Run lineage strategy for plain training: 'from_scratch' (default; clean initialization, no parents) or 'continue' (initialize from exactly one parent run in parent_run_ids). Use runs_combine for ensemble / weight_average / distill." },
                    "parent_run_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional parent run IDs for lineage (exactly one compatible parent for strategy='continue'; empty for 'from_scratch')" },
                    "rationale": prop_str("Optional human/agent rationale recorded on the run's lineage/decision metadata"),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer jobs_wait/jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &[],
            ),
            false,
        ),
        tool_ro(
            "runs_list",
            "List saved versioned training runs newest-first with locked-test scores, promotion status, git_commit, and active_run_id (GET /api/runs). Optional `line_id` and `strategy` filters are forwarded as query params.",
            schema(
                json!({
                    "line_id": prop_str("Optional Experiment line ID filter (e.g. line_0001 for the Main line)"),
                    "strategy": prop_str("Optional run strategy filter (e.g. from_scratch, continue, ensemble, weight_average, distill)"),
                    "limit": prop_int_range("Max runs to return (default 50, max 200)", Some(1), Some(200)),
                    "offset": prop_int_range("Pagination offset (default 0)", Some(0), None)
                }),
                &[],
            ),
        ),
        tool_ro(
            "experiment_lines_list",
            "List Experiment lines in the connected Training session (branches forked from run lineage that share the session's Steps 1-6 data, test lock, and champion), optionally filtered by status (GET /api/experiment-lines). The migration Main line is line_0001.",
            schema(
                json!({
                    "status": { "type": "string", "enum": ["active", "paused", "completed", "archived"], "description": "Optional lifecycle status filter" }
                }),
                &[],
            ),
        ),
        tool_rw(
            "experiment_lines_create",
            "Create a new Experiment line under the connected Training session via POST /api/experiment-lines. A line is a branch forked from run lineage (base_run_ids are its starting point) that shares the session's Steps 1-6 data (unless data_mode='pinned' freezes a snapshot), test-split lock, and live champion — unlike a Training session, it is not a separate data workspace.",
            schema(
                json!({
                    "title": prop_str("New Experiment line title (required)"),
                    "goal": prop_str("Optional line goal/hypothesis"),
                    "base_run_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional parent run IDs this line forks from (its immutable starting point; may be namespaced '<session_id>:<run_id>' when forking from another session's run in the same catalog)" },
                    "data_mode": { "type": "string", "enum": ["follow_session", "pinned"], "description": "Optional data mode: 'follow_session' (default; newly matching session videos/labels contribute, drift reported) or 'pinned' (contributing IDs/hashes frozen at creation)" },
                    "data_scope": { "type": "object", "description": "Optional data-scope JSON object (default {}; e.g. video_ids / label_ids / exercise filters for this line)" },
                    "recipe": { "type": "object", "description": "Optional recipe JSON object (default {}; planned method/config for this line)" },
                    "working_brief": prop_str("Optional initial working-brief summary for this line"),
                    "next_action": prop_str("Optional initial next-action note for the working brief"),
                    "rationale": prop_str("Optional rationale recorded as the line's initial decision-log entry")
                }),
                &["title"],
            ),
            false,
        ),
        tool_ro(
            "experiment_lines_get",
            "Get one Experiment line's two-level agent context (session summary, starting point, working brief, lineage, evidence, constraints, recent decisions) via GET /api/experiment-lines/{line_id}/context. Lines live inside the connected Training session.",
            schema(
                json!({
                    "line_id": prop_str("Experiment line ID (e.g. line_0001 for the Main line); call experiment_lines_list for the connected session's lines")
                }),
                &["line_id"],
            ),
        ),
        tool_rw(
            "experiment_lines_update",
            "Update an Experiment line's title, goal, status, outcome, data scope/recipe, or working brief, and append a decision-log entry, via PATCH /api/experiment-lines/{line_id}. Lineage (base_run_ids, data_mode, session) is immutable and never edited here. Pass clear_outcome=true to reset a recorded outcome; otherwise pass outcome plus decision_rationale / decision_evidence_run_ids / decision_strategy to record a decision.",
            schema(
                json!({
                    "line_id": prop_str("Experiment line ID (e.g. line_0001 for the Main line)"),
                    "title": prop_str("Optional new line title"),
                    "goal": prop_str("Optional updated line goal/hypothesis"),
                    "status": { "type": "string", "enum": ["active", "paused", "completed", "archived"], "description": "Optional lifecycle status" },
                    "outcome": { "type": "string", "enum": ["promoted", "rejected", "inconclusive", "superseded"], "description": "Optional final outcome recorded for the line" },
                    "clear_outcome": prop_bool("Clear any recorded outcome (default false; overrides outcome when true)", false),
                    "data_scope": { "type": "object", "description": "Optional replacement data-scope JSON object" },
                    "recipe": { "type": "object", "description": "Optional replacement recipe JSON object" },
                    "working_brief": prop_str("Optional updated working-brief summary"),
                    "next_action": prop_str("Optional updated next-action note for the working brief"),
                    "decision_rationale": prop_str("Optional rationale appended to the line's decision log"),
                    "decision_evidence_run_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional run IDs cited as evidence in the appended decision entry" },
                    "decision_strategy": prop_str("Optional strategy name recorded on the appended decision entry (e.g. from_scratch, continue, ensemble, weight_average, distill)")
                }),
                &["line_id"],
            ),
            true,
        ),
        tool_destructive(
            "experiment_lines_delete",
            "Delete an empty non-Main Experiment line from the connected Training session (DELETE /api/experiment-lines/{line_id}). Refuses to delete Main line_0001 or any line that still has runs (archive those instead with experiment_lines_update status='archived'). Removes only the line record (brief/decisions/lineage); session data, runs and the live champion are untouched.",
            schema(
                json!({
                    "line_id": prop_str("Experiment line ID to delete (must not be Main and must have zero runs)")
                }),
                &["line_id"],
            ),
            false,
        ),
        tool_rw(
            "runs_combine",
            "Combine 1+ (typically 2+) existing parent runs into a new run under one Experiment line via POST /api/jobs/combine-runs: strategy 'ensemble' keeps parent models live and combines calibrated predictions, 'weight_average' averages compatible parent weights (model soup), and 'distill' trains one student from labels plus teacher predictions. Parents must belong to the connected Training session; lineage compatibility and untouched-val guardrails are enforced server-side before locking test. Prefer wait=false (default) and poll jobs_wait/jobs_get; when wait=true, MCP defaults to timeout_secs=120 like train_start.",
            schema(
                json!({
                    "parent_run_ids": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Parent run IDs to combine (2+ for ensemble/weight_average, 1+ teachers for distill; all in the connected Training session)" },
                    "strategy": { "type": "string", "enum": ["ensemble", "weight_average", "distill"], "description": "Combine strategy: 'ensemble', 'weight_average', or 'distill'" },
                    "line_id": prop_str("Optional Experiment line ID the combined run belongs to (defaults to the active/Main line)"),
                    "config": { "type": "object", "additionalProperties": true, "description": "Optional strategy configuration JSON object written to the run snapshot (default {})" },
                    "epochs": prop_int_range("Optional training epochs override for distill student training (ignored/validated server-side for ensemble and weight_average)", Some(1), Some(200)),
                    "seed": prop_int_range("Optional deterministic seed override (>= 0)", Some(0), None),
                    "device": { "type": "string", "enum": ["auto", "cpu", "cuda", "mps"], "default": "auto", "description": "Training device (default auto; same accelerator pre-flight semantics as train_start)" },
                    "rationale": prop_str("Optional human/agent rationale recorded on the combined run's lineage/decision metadata"),
                    "force_promote": prop_bool("Promote to live bundle/ even if the locked-test score is lower than the current champion (default false)", false),
                    "acknowledge_test_reuse": prop_bool("Explicitly allow when locked-test evaluation budget is exhausted (default false; stamps run test_adaptive_reuse metadata)", false),
                    "wait": prop_bool("Wait for background job to finish (default false; prefer jobs_wait/jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &["parent_run_ids", "strategy"],
            ),
            false,
        ),
        tool_ro(
            "runs_get",
            "Inspect one saved training run and its full benchmark_report.json (GET /api/runs/{run_id}).",
            schema(
                json!({ "run_id": prop_str("Training run ID (e.g. run_0001)") }),
                &["run_id"],
            ),
        ),
        tool_rw(
            "runs_evaluate",
            "Evaluate a saved training run snapshot on 'val' (default; updates run last_val_metrics without consuming test budget) or locked 'test' (consumes locked-test budget; blocked with reason_code='test_budget_exhausted' once budget is exhausted unless acknowledge_test_reuse=true). 'train' is never allowed (POST /api/jobs/evaluate-run). Prefer wait=false and poll jobs_wait/jobs_get.",
            schema(
                json!({
                    "run_id": prop_str("Saved training run ID to evaluate (e.g. run_0001)"),
                    "split": { "type": "string", "enum": ["val", "test"], "default": "val", "description": "Evaluation split: 'val' (default) or 'test' ('train' is rejected)" },
                    "acknowledge_test_reuse": prop_bool("Explicitly acknowledge locked-test budget reuse when test budget is exhausted (default false)", false),
                    "wait": prop_bool("Wait for background evaluation job to finish (default false; prefer jobs_wait/jobs_get)", false),
                    "timeout_secs": prop_int_range("Maximum seconds to wait when wait=true (default 120)", Some(1), None)
                }),
                &["run_id"],
            ),
            false,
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
                    },
                    "joint_map": {
                        "type": "object",
                        "additionalProperties": { "type": "integer", "minimum": 0 },
                        "description": "Optional map from canonical target joint name (for skeleton_id) to 0-based source keypoint index for models emitting non-canonical keypoint layouts (e.g. MediaPipe 33 -> coco17). Must include all 4 core bridge anchors (left_shoulder, right_shoulder, left_hip, right_hip); every index must be < source_keypoint_count when given. Unmapped canonical joints get score 0."
                    },
                    "source_keypoint_count": prop_int_range("Optional number of keypoints emitted by the source model (>= 1, e.g. 33); joint_map indices must be < this value", Some(1), None)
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
            "Copy a local video file into the isolated Testing-only sandbox (POST /api/testing/videos/import). Never affects Training datasets or splits. Pass extract=true to also start body-dot extraction right after importing (like the Testing page Add Video button).",
            schema(
                json!({
                    "path": prop_str("Path to local video file on disk"),
                    "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog (default squat)"),
                    "extract": prop_bool("Also start body-dot extraction on the imported Testing clip immediately (default false)", false)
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
        tool_ro(
            "updates_status",
            "Read cached software update status, auto_check preference, and dismissed_version without forcing a network fetch (GET /api/updates/status). Use updates_check to query GitHub Releases now.",
            schema(json!({}), &[]),
        ),
        tool_rw(
            "updates_prefs",
            "Update software update preferences (PUT /api/updates/prefs): enable/disable automatic startup update checks (`auto_check`), dismiss a specific version (`dismissed_version`), or clear the dismissal (`clear_dismissed=true`).",
            schema(
                json!({
                    "auto_check": { "type": "boolean", "description": "Enable or disable automatic update checks on startup (omit to leave unchanged)" },
                    "dismissed_version": prop_str("Release tag/version to hide from update prompts (e.g. 'v0.0.7-prototype')"),
                    "clear_dismissed": prop_bool("Clear any dismissed version so update notifications show again (overrides dismissed_version when true)", false)
                }),
                &[],
            ),
            true,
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
            "Create or repair the local Python training venv (`training/.venv`), install PyTorch (auto CUDA/MPS/CPU), core deps (`numpy`, `onnx`, `onnxscript`, `onnxruntime`), and the bundled `motions_py` wheel, then run a real accelerator self-test and verify imports (POST /api/environment/setup-python). CUDA repair is deliberate: an existing CPU-only PyTorch is uninstalled and replaced instead of being skipped as pip 'already satisfied'. `cuda_channel` defaults to `auto` (newest NVIDIA-driver-supported channel with a compatible wheel for this Python/OS, preferring the installed PyTorch version) or an explicit `cu124`..`cu132`. Final success only says GPU/Metal ready when the self-test passes; an `auto` CPU fallback is recorded in `accelerator.setup_warning` (see job `stats.accelerator`). Downgrade protection: if the only compatible GPU wheel is an older PyTorch than installed, setup stops with job `stats.reason_code = \"downgrade_requires_confirmation\"` (with installed_version, candidate_version, channel) unless `allow_downgrade: true` is passed. Apple silicon repairs MPS once (plain PyPI torch) and training children get `PYTORCH_ENABLE_MPS_FALLBACK=1`; Intel Macs stay CPU-only. When `wait=true` or via `jobs_get`, job `stats.accelerator` carries the full accelerator status object.",
            schema(
                json!({
                    "python_bin": prop_str("Optional path to a Python 3.11+ interpreter"),
                    "cuda": { "type": "string", "enum": ["auto", "cpu", "cuda"], "description": "PyTorch accelerator selection (default auto)" },
                    "cuda_channel": { "type": "string", "enum": ["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"], "default": "auto", "description": "CUDA wheel channel (default auto: newest channel supported by NVIDIA driver with a compatible wheel, preferring installed PyTorch version)" },
                    "recreate": prop_bool("Delete and recreate training/.venv from scratch (default false)", false),
                    "allow_downgrade": prop_bool("Allow replacing an installed newer PyTorch with an older GPU build (default false: stop and ask via downgrade_requires_confirmation)", false),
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
        Err(ClientError::Api { status, body }) => {
            // Preserve every field of the non-2xx HTTP JSON body verbatim (including
            // GuardrailError `error`, `reason_code`, `details`, `suggested_tools`). Add
            // `status` only when the server body did not already carry one so existing
            // status-checking clients keep working without altering server fields.
            let payload = match &body {
                Value::Object(map) => {
                    let mut out = map.clone();
                    if !out.contains_key("status") {
                        out.insert("status".to_string(), json!(status));
                    }
                    Value::Object(out)
                }
                other => crate::client::api_error_json(status, other),
            };
            result_from_parts(vec![text_block(compact_json(&payload))], true)
        }
        Err(e) => err_json(&e),
    }
}

fn non_empty_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Joins a `tags` array argument into a comma-separated query parameter value
/// (returns `None` when omitted or containing no non-empty tag strings).
fn tags_csv_query(args: &Value) -> Option<String> {
    let items: Vec<&str> = args
        .get("tags")?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items.join(","))
    }
}

fn non_empty_array_arg(args: &Value, key: &str) -> bool {
    args.get(key)
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty())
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
    let tags_csv = tags_csv_query(args);
    if let Some(t) = tags_csv.as_deref() {
        query.push(("tags", t));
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

fn decode_inline_image(
    inline: &Value,
    b64_key: &str,
    mime_key: &str,
    fallback_mime: &str,
) -> Option<(Vec<u8>, String)> {
    let encoded = inline.get(b64_key).and_then(Value::as_str)?;
    let bytes = STANDARD.decode(encoded).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let mime = inline
        .get(mime_key)
        .and_then(Value::as_str)
        .unwrap_or(fallback_mime)
        .to_string();
    Some((bytes, mime))
}

/// Shared inline-image -> MCP image block path used identically by `reps_inspect`
/// card (`rep_id`) mode and stateless interval (`video_id` + range) mode.
fn inline_images_mcp_blocks(
    resp: &Value,
    include_images: bool,
    include_reference: bool,
    use_jpeg: bool,
) -> (Vec<Value>, Vec<&'static str>, Vec<String>) {
    let mut images_attached: Vec<&'static str> = Vec::new();
    let mut img_blocks: Vec<Value> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    if !include_images {
        return (img_blocks, images_attached, warnings);
    }
    let photo_mime = if use_jpeg { "image/jpeg" } else { "image/png" };
    let Some(inline) = resp.get("inline_images").filter(|v| v.is_object()) else {
        warnings.push("server did not return inline_images for this inspection".to_string());
        return (img_blocks, images_attached, warnings);
    };
    if let Some((bytes, mime)) = decode_inline_image(inline, "grid_base64", "grid_mime", photo_mime) {
        images_attached.push("grid.png");
        img_blocks.push(image_block(&bytes, &mime));
    }
    if let Some((bytes, mime)) = decode_inline_image(inline, "chart_base64", "chart_mime", "image/png") {
        images_attached.push("chart.png");
        img_blocks.push(image_block(&bytes, &mime));
    }
    if include_reference
        && let Some((bytes, mime)) =
            decode_inline_image(inline, "reference_base64", "reference_mime", photo_mime)
    {
        images_attached.push("reference.png");
        img_blocks.push(image_block(&bytes, &mime));
    }
    (img_blocks, images_attached, warnings)
}

fn reps_inspect_tool(client: &MotionsClient, args: &Value) -> Value {
    let rep_id = non_empty_str(args, "rep_id");
    let include_images = args
        .get("include_images")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_reference = args
        .get("include_reference")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let use_jpeg = non_empty_str(args, "image_format").unwrap_or("jpeg") != "png";
    let include_metrics = args
        .get("include_metrics")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_signals = args
        .get("include_signals")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_labels = args
        .get("include_labels")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if let Some(rep_id) = rep_id {
        // Card mode: GET /api/reps/{rep_id}
        let query = [
            ("include_images", if include_images { "true" } else { "false" }),
            ("include_reference", if include_reference { "true" } else { "false" }),
            ("image_format", if use_jpeg { "jpeg" } else { "png" }),
            ("include_signals", if include_signals { "true" } else { "false" }),
            ("include_labels", if include_labels { "true" } else { "false" }),
        ];
        let resp = match client
            .get_with_query(&format!("/api/reps/{}", encode_path_segment(rep_id)), &query)
        {
            Ok(v) => v,
            Err(e) => return from_api(Err(e)),
        };
        let mut task = resp.get("task").cloned().unwrap_or(Value::Null);
        let embedded_rubric = strip_task_rubric(&mut task);
        let task_exercise = task.get("exercise_id").and_then(Value::as_str);
        let fallback_rubric = embedded_rubric.or_else(|| resp.get("rubric").cloned());
        let rubric = resolve_live_rubric(client, task_exercise, fallback_rubric);

        let (img_blocks, images_attached, mut warnings) =
            inline_images_mcp_blocks(&resp, include_images, include_reference, use_jpeg);
        if let Some(server_warnings) = resp.get("warnings").and_then(Value::as_array) {
            for w in server_warnings.iter().filter_map(Value::as_str) {
                warnings.push(w.to_string());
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
            payload["metrics"] = resp.get("metrics").cloned().unwrap_or(Value::Null);
        }
        if let Some(signals) = resp.get("signals").filter(|v| !v.is_null()) {
            payload["signals"] = signals.clone();
        }
        if let Some(labels) = resp.get("labels").filter(|v| !v.is_null()) {
            payload["labels"] = labels.clone();
        }
        if !warnings.is_empty() {
            payload["warnings"] = json!(warnings);
        }

        let mut content = vec![text_block(compact_json(&payload))];
        content.extend(img_blocks);
        return result_from_parts(content, false);
    }

    // Stateless interval mode: POST /api/intervals/inspect
    let (Some(video_id), Some(start_ms), Some(end_ms)) = (
        non_empty_str(args, "video_id"),
        args.get("start_ms").and_then(Value::as_u64),
        args.get("end_ms").and_then(Value::as_u64),
    )
    else {
        return fail_msg(
            "reps_inspect requires either a non-empty 'rep_id' OR ('video_id', 'start_ms', and 'end_ms' with 0 <= start_ms < end_ms)",
        );
    };
    if start_ms >= end_ms {
        return fail_msg(format!(
            "reps_inspect interval mode requires start_ms < end_ms (got start_ms={start_ms}, end_ms={end_ms})"
        ));
    }

    let mut body = json!({
        "video_id": video_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "inline": include_images,
        "image_format": if use_jpeg { "jpeg" } else { "png" },
        "include_signals": include_signals,
        "include_labels": include_labels,
    });
    if let Some(kf) = args.get("keyframes").and_then(Value::as_u64)
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("keyframes".to_string(), json!(kf));
    }

    let resp = match client.post("/api/intervals/inspect", &body) {
        Ok(v) => v,
        Err(e) => return from_api(Err(e)),
    };
    let (img_blocks, images_attached, mcp_warnings) =
        inline_images_mcp_blocks(&resp, include_images, include_reference, use_jpeg);
    let mut payload = resp;
    if let Some(obj) = payload.as_object_mut() {
        obj.remove("inline_images");
        obj.insert("images_attached".to_string(), json!(images_attached));
        obj.insert(
            "image_format".to_string(),
            json!(if use_jpeg { "jpeg" } else { "png" }),
        );
        if !mcp_warnings.is_empty() {
            let entry = obj
                .entry("warnings".to_string())
                .or_insert_with(|| json!([]));
            if let Some(arr) = entry.as_array_mut() {
                arr.extend(mcp_warnings.into_iter().map(Value::String));
            }
        }
    }

    let mut content = vec![text_block(compact_json(&payload))];
    content.extend(img_blocks);
    result_from_parts(content, false)
}

fn exercises_save_tool(client: &MotionsClient, args: &Value) -> Value {
    let Some(exercise_id) = non_empty_str(args, "exercise_id") else {
        return fail_msg("exercises_save requires a non-empty 'exercise_id' string");
    };
    let path = format!("/api/exercises/{}", encode_path_segment(exercise_id));
    // Best-effort load of an existing profile so omitted optional fields (notably
    // segmentation and faults defaults) are inherited rather than silently wiped.
    let existing = client.get(&path).ok();

    let pick = |key: &str, default: Value| -> Value {
        if let Some(v) = args.get(key).filter(|v| !v.is_null()) {
            return v.clone();
        }
        if let Some(ex) = existing.as_ref().and_then(|e| e.get(key)).filter(|v| !v.is_null()) {
            return ex.clone();
        }
        default
    };

    let rubric_version = if let Some(v) = args.get("rubric_version").and_then(Value::as_str) {
        json!(v)
    } else if existing.is_some() {
        // Let the server's save_profile_atomic auto-bump / preserve logic decide.
        json!("")
    } else {
        json!("1.0.0")
    };
    let default_title = {
        let mut s = String::with_capacity(exercise_id.len() + 1);
        for (i, part) in exercise_id.split(['_', '-']).filter(|p| !p.is_empty()).enumerate() {
            if i > 0 {
                s.push(' ');
            }
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                s.extend(first.to_uppercase());
                s.push_str(chars.as_str());
            }
        }
        if s.trim().is_empty() {
            exercise_id.to_string()
        } else {
            s
        }
    };

    let mut body = Map::new();
    body.insert("exercise_id".to_string(), json!(exercise_id));
    body.insert("faults".to_string(), args.get("faults").cloned().unwrap_or(json!([])));
    body.insert("profile_contract".to_string(), pick("profile_contract", json!(1)));
    body.insert("rubric_version".to_string(), rubric_version);
    body.insert("title".to_string(), pick("title", json!(default_title)));
    body.insert("summary".to_string(), pick("summary", json!("")));
    body.insert("skeleton_id".to_string(), pick("skeleton_id", json!("coco17")));
    body.insert("camera_views".to_string(), pick("camera_views", json!([])));
    body.insert(
        "segmentation".to_string(),
        pick("segmentation", json!({ "mode": "intervals" })),
    );
    body.insert("signals".to_string(), pick("signals", json!({})));
    body.insert("required_joints".to_string(), pick("required_joints", json!([])));
    body.insert("tag_fields".to_string(), pick("tag_fields", json!([])));
    for opt_key in ["body_region", "phase_labels"] {
        if let Some(v) = args.get(opt_key).filter(|v| !v.is_null()) {
            body.insert(opt_key.to_string(), v.clone());
        } else if let Some(v) = existing
            .as_ref()
            .and_then(|e| e.get(opt_key))
            .filter(|v| !v.is_null())
        {
            body.insert(opt_key.to_string(), v.clone());
        }
    }

    from_api(client.put(&path, &Value::Object(body)))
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
        if let Some(item_schema) = prop_schema.get("items").filter(|s| s.is_object()) {
            for (i, item) in arr.iter().enumerate() {
                validate_value_against_prop(
                    tool_name,
                    &format!("{key}[{i}]"),
                    item,
                    item_schema,
                )?;
            }
        }
    }

    if let Some(obj) = val.as_object() {
        let props = prop_schema.get("properties").and_then(Value::as_object);
        let additional = prop_schema.get("additionalProperties");

        if let Some(required) = prop_schema.get("required").and_then(Value::as_array) {
            for req in required {
                if let Some(req_key) = req.as_str()
                    && matches!(obj.get(req_key), None | Some(Value::Null))
                {
                    return Err(format!(
                        "Missing required argument '{key}.{req_key}' for tool '{tool_name}'"
                    ));
                }
            }
        }

        for (k, v) in obj {
            if v.is_null() {
                continue;
            }
            let child_key = format!("{key}.{k}");
            if let Some(sub_schema) = props.and_then(|p| p.get(k)) {
                validate_value_against_prop(tool_name, &child_key, v, sub_schema)?;
            } else if let Some(map_val_schema) = additional.filter(|a| a.is_object()) {
                validate_value_against_prop(tool_name, &child_key, v, map_val_schema)?;
            } else if additional == Some(&Value::Bool(false)) {
                let allowed: Vec<&str> = props
                    .map(|p| p.keys().map(String::as_str).collect())
                    .unwrap_or_default();
                return Err(format!(
                    "Unknown argument '{key}.{k}' for tool '{tool_name}'. Allowed properties here: {}.",
                    allowed.join(", ")
                ));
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
        "server_health" => {
            let refresh_accelerator = args
                .get("refresh_accelerator")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if refresh_accelerator {
                match client.post("/api/environment/accelerator/check", &json!({})) {
                    Ok(_) => from_api(client.get("/api/health")),
                    Err(e) => from_api(Err(e)),
                }
            } else {
                from_api(client.get("/api/health"))
            }
        }
        "pipeline_status" => {
            let query: Vec<(&str, &str)> = match non_empty_str(args, "line_id") {
                Some(l) => vec![("line_id", l)],
                None => vec![],
            };
            from_api(client.get_with_query("/api/pipeline/status", &query))
        }
        "training_sessions_list" => from_api(client.get("/api/training-sessions")),
        "training_sessions_create" => {
            let Some(title) = non_empty_str(args, "title") else {
                return Ok(fail_msg(
                    "training_sessions_create requires a non-empty 'title' (creating a session does not switch this MCP connection!)",
                ));
            };
            let mut body = json!({ "title": title });
            if let Some(n) = non_empty_str(args, "notes") {
                body["notes"] = json!(n);
            }
            from_api(client.post("/api/training-sessions", &body))
        }
        "training_sessions_get" => {
            let Some(session_id) = non_empty_str(args, "session_id") else {
                return Ok(fail_msg("training_sessions_get requires a non-empty 'session_id'"));
            };
            from_api(client.get(&format!(
                "/api/training-sessions/{}/context",
                encode_path_segment(session_id)
            )))
        }
        "training_sessions_update" => {
            let Some(session_id) = non_empty_str(args, "session_id") else {
                return Ok(fail_msg("training_sessions_update requires a non-empty 'session_id'"));
            };
            let present = |key: &str| args.get(key).is_some_and(|v| !v.is_null());
            let has_purge = present("purge");
            let has_purge_confirm = present("purge_confirm");
            let has_maintenance = present("maintenance");
            let has_metadata = present("title") || present("status") || present("notes");
            if has_purge && has_maintenance {
                return Ok(fail_msg(
                    "training_sessions_update cannot combine 'purge' and 'maintenance'; send one storage action at a time",
                ));
            }
            if (has_purge || has_purge_confirm || has_maintenance) && has_metadata {
                return Ok(fail_msg(
                    "training_sessions_update storage actions ('purge', 'purge_confirm', 'maintenance') cannot be combined with 'title', 'status', or 'notes'",
                ));
            }
            let mut body = Map::new();
            if let Some(t) = non_empty_str(args, "title") {
                body.insert("title".to_string(), json!(t));
            }
            if let Some(s) = non_empty_str(args, "status") {
                body.insert("status".to_string(), json!(s));
            }
            if let Some(n) = args.get("notes").filter(|v| !v.is_null()) {
                body.insert("notes".to_string(), n.clone());
            }
            for key in ["purge", "purge_confirm", "maintenance"] {
                if let Some(v) = args.get(key).filter(|v| !v.is_null()) {
                    body.insert(key.to_string(), v.clone());
                }
            }
            if body.is_empty() {
                return Ok(fail_msg(
                    "training_sessions_update requires at least one field to update (title, status, notes, purge, purge_confirm, or maintenance)",
                ));
            }
            from_api(client.patch(
                &format!(
                    "/api/training-sessions/{}",
                    encode_path_segment(session_id)
                ),
                &Value::Object(body),
            ))
        }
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
            if let Some(t) = tags_csv_query(args) {
                owned.push(("tags", t));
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
                for k in ["camera_view", "dataset", "licence", "commercial_ok", "skip_existing"] {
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
                "tags",
            ] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            if body.is_empty() {
                return Ok(fail_msg(
                    "videos_update requires at least one field to update (person_id, exercise_id, split, is_reference, camera_view, dataset, licence, commercial_ok, or tags)",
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
            if let Some(sm) = args.get("skip_missing").filter(|v| !v.is_null()) {
                body.insert("skip_missing".to_string(), sm.clone());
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
            if let Some(pmid) = non_empty_str(args, "pose_model_id") {
                body.insert("pose_model_id".to_string(), json!(pmid));
            }
            if let Some(skip) = args.get("skip_existing").and_then(Value::as_bool) {
                body.insert("skip_existing".to_string(), json!(skip));
            }
            if let Some(rem) = args.get("reextract_mismatched").and_then(Value::as_bool) {
                body.insert("reextract_mismatched".to_string(), json!(rem));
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
        "dots_import" => {
            let Some(video_id) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("dots_import requires a non-empty 'video_id'"));
            };
            let mut body = Map::new();
            body.insert("video_id".to_string(), json!(video_id));
            for k in ["source", "coordinate_space", "joint_map", "target_skeleton_id", "frames", "overwrite"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/import-dots", &Value::Object(body)),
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
        "signals_compute" => {
            let Some(vid) = non_empty_str(args, "video_id") else {
                return Ok(fail_msg("signals_compute requires a non-empty 'video_id'"));
            };
            let signals = args.get("signals").cloned().unwrap_or_else(|| json!([]));
            let mut body = json!({
                "video_id": vid,
                "signals": signals,
            });
            if let Some(mp) = args.get("max_points").filter(|v| !v.is_null()) {
                body["max_points"] = mp.clone();
            }
            if let Some(cr) = args.get("compare_reference").and_then(Value::as_bool) {
                body["compare_reference"] = json!(cr);
            }
            if let Some(rsid) = non_empty_str(args, "reference_segment_id") {
                body["reference_segment_id"] = json!(rsid);
            }
            from_api(client.post("/api/signals/compute", &body))
        }
        "reps_propose" => {
            let mut body = Map::new();
            if let Some(vid) = non_empty_str(args, "video_id") {
                body.insert("video_id".to_string(), json!(vid));
            }
            for k in ["video_ids", "segmentation", "intervals", "keyframes"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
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
        "rubrics_list" => {
            let base = client.get("/api/rubrics");
            if args.get("include_exercise_catalog").and_then(Value::as_bool) == Some(true) {
                match (base, client.get("/api/exercises")) {
                    (Ok(rubrics), Ok(catalog)) => ok_json(&json!({
                        "rubrics": rubrics,
                        "exercise_catalog": catalog
                    })),
                    (Err(e), _) => err_json(&e),
                    (_, Err(e)) => err_json(&e),
                }
            } else {
                from_api(base)
            }
        }
        "rubrics_get" => {
            let Some(ex) = non_empty_str(args, "exercise_id") else {
                return Ok(fail_msg("rubrics_get requires 'exercise_id'"));
            };
            from_api(client.get(&format!("/api/rubrics/{}", encode_path_segment(ex))))
        }
        "exercises_save" => exercises_save_tool(client, args),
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
            if let Some(t) = tags_csv_query(args) {
                owned.push(("tags", t));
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
        "labels_tag" => {
            if !non_empty_array_arg(args, "add")
                && !non_empty_array_arg(args, "remove")
                && !non_empty_array_arg(args, "set")
            {
                return Ok(fail_msg(
                    "labels_tag requires at least one non-empty array among 'add', 'remove', or 'set'",
                ));
            }
            if non_empty_array_arg(args, "set")
                && (non_empty_array_arg(args, "add") || non_empty_array_arg(args, "remove"))
            {
                return Ok(fail_msg(
                    "labels_tag cannot combine a non-empty 'set' with 'add' or 'remove'; pass only 'set' or only 'add'/'remove'",
                ));
            }
            let label_ids: Vec<&str> = args
                .get("label_ids")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if label_ids.is_empty() {
                return Ok(fail_msg("labels_tag requires at least one non-empty label ID in 'label_ids'"));
            }
            let mut patch_body = Map::new();
            for k in ["add", "remove", "set"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    patch_body.insert(k.to_string(), v.clone());
                }
            }
            let body = Value::Object(patch_body);
            let mut updated = Vec::new();
            let mut errors = Vec::new();
            for lid in label_ids {
                match client.patch(
                    &format!("/api/labels/{}/tags", encode_path_segment(lid)),
                    &body,
                ) {
                    Ok(v) => updated.push(v),
                    Err(e) => {
                        let mut err_obj = e.to_json();
                        if let Some(obj) = err_obj.as_object_mut() {
                            obj.insert("label_id".to_string(), json!(lid));
                        }
                        errors.push(err_obj);
                    }
                }
            }
            let all_failed = updated.is_empty() && !errors.is_empty();
            result_from_parts(
                vec![text_block(compact_json(&json!({
                    "updated": updated,
                    "errors": errors,
                })))],
                all_failed,
            )
        }
        "label_create" => {
            let mut body = Map::new();
            for k in ["video_id", "person_id", "exercise_id", "quality", "notes", "status"] {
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
            if let Some(fv) = args.get("fault_verdicts") {
                body.insert("fault_verdicts".to_string(), fv.clone());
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
                for k in ["base_url", "exercise_id", "tags", "max_tasks", "max_retries", "delay_ms", "actor"] {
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
        "methods_list" => {
            if let Some(name) = non_empty_str(args, "name") {
                from_api(client.get(&format!(
                    "/api/methods/{}",
                    encode_path_segment(name)
                )))
            } else {
                from_api(client.get("/api/methods"))
            }
        }
        "methods_save" => {
            let Some(name) = non_empty_str(args, "name") else {
                return Ok(fail_msg("methods_save requires a non-empty 'name'"));
            };
            let mut body = Map::new();
            for k in ["train_py", "export_py", "description", "packages"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            from_api(client.put(
                &format!("/api/methods/{}", encode_path_segment(name)),
                &Value::Object(body),
            ))
        }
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
            if let Some(am) = args.get("allow_mixed_pose_models").and_then(Value::as_bool) {
                body.insert("allow_mixed_pose_models".to_string(), json!(am));
            }
            if let Some(m) = non_empty_str(args, "method") {
                body.insert("method".to_string(), json!(m));
            }
            if let Some(cfg) = args.get("config").filter(|v| !v.is_null()) {
                body.insert("config".to_string(), cfg.clone());
            }
            if let Some(atr) = args.get("acknowledge_test_reuse").and_then(Value::as_bool) {
                body.insert("acknowledge_test_reuse".to_string(), json!(atr));
            }
            if let Some(d) = non_empty_str(args, "device") {
                body.insert("device".to_string(), json!(d));
            }
            if let Some(lid) = non_empty_str(args, "line_id") {
                body.insert("line_id".to_string(), json!(lid));
            }
            if let Some(s) = non_empty_str(args, "strategy") {
                body.insert("strategy".to_string(), json!(s));
            }
            if let Some(pr) = args.get("parent_run_ids").filter(|v| !v.is_null()) {
                body.insert("parent_run_ids".to_string(), pr.clone());
            }
            if let Some(r) = non_empty_str(args, "rationale") {
                body.insert("rationale".to_string(), json!(r));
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
            if let Some(lid) = non_empty_str(args, "line_id") {
                owned.push(("line_id", lid.to_string()));
            }
            if let Some(s) = non_empty_str(args, "strategy") {
                owned.push(("strategy", s.to_string()));
            }
            if let Some(l) = args.get("limit").and_then(Value::as_u64) {
                owned.push(("limit", l.to_string()));
            }
            if let Some(o) = args.get("offset").and_then(Value::as_u64) {
                owned.push(("offset", o.to_string()));
            }
            let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            from_api(client.get_with_query("/api/runs", &query))
        }
        "experiment_lines_list" => {
            let query: Vec<(&str, &str)> = match non_empty_str(args, "status") {
                Some(s) => vec![("status", s)],
                None => vec![],
            };
            from_api(client.get_with_query("/api/experiment-lines", &query))
        }
        "experiment_lines_create" => {
            let Some(title) = non_empty_str(args, "title") else {
                return Ok(fail_msg("experiment_lines_create requires a non-empty 'title'"));
            };
            let mut body = Map::new();
            body.insert("title".to_string(), json!(title));
            if let Some(g) = non_empty_str(args, "goal") {
                body.insert("goal".to_string(), json!(g));
            }
            if let Some(br) = args.get("base_run_ids").filter(|v| !v.is_null()) {
                body.insert("base_run_ids".to_string(), br.clone());
            }
            if let Some(dm) = non_empty_str(args, "data_mode") {
                body.insert("data_mode".to_string(), json!(dm));
            }
            for k in ["data_scope", "recipe"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            if let Some(wb) = non_empty_str(args, "working_brief") {
                body.insert("working_brief".to_string(), json!(wb));
            }
            if let Some(na) = non_empty_str(args, "next_action") {
                body.insert("next_action".to_string(), json!(na));
            }
            if let Some(r) = non_empty_str(args, "rationale") {
                body.insert("rationale".to_string(), json!(r));
            }
            from_api(client.post("/api/experiment-lines", &Value::Object(body)))
        }
        "experiment_lines_get" => {
            let Some(line_id) = non_empty_str(args, "line_id") else {
                return Ok(fail_msg("experiment_lines_get requires a non-empty 'line_id'"));
            };
            from_api(client.get(&format!(
                "/api/experiment-lines/{}/context",
                encode_path_segment(line_id)
            )))
        }
        "experiment_lines_update" => {
            let Some(line_id) = non_empty_str(args, "line_id") else {
                return Ok(fail_msg("experiment_lines_update requires a non-empty 'line_id'"));
            };
            let mut body = Map::new();
            for k in ["title", "goal", "status", "outcome", "working_brief", "next_action", "decision_rationale", "decision_strategy"] {
                // Empty strings are accepted by PATCH /api/experiment-lines/{id} to clear
                // optional text fields (goal, working_brief, next_action); forward them
                // instead of silently dropping them like non_empty_str would.
                if let Some(v) = args.get(k).and_then(Value::as_str) {
                    body.insert(k.to_string(), json!(v));
                }
            }
            if args.get("clear_outcome").and_then(Value::as_bool) == Some(true) {
                body.insert("clear_outcome".to_string(), json!(true));
            }
            for k in ["data_scope", "recipe", "decision_evidence_run_ids"] {
                if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                    body.insert(k.to_string(), v.clone());
                }
            }
            if body.is_empty() {
                return Ok(fail_msg(
                    "experiment_lines_update requires at least one field to update (title, goal, status, outcome, clear_outcome, data_scope, recipe, working_brief, next_action, decision_rationale, decision_evidence_run_ids, or decision_strategy)",
                ));
            }
            from_api(client.patch(
                &format!(
                    "/api/experiment-lines/{}",
                    encode_path_segment(line_id)
                ),
                &Value::Object(body),
            ))
        }
        "experiment_lines_delete" => {
            let Some(line_id) = non_empty_str(args, "line_id") else {
                return Ok(fail_msg("experiment_lines_delete requires a non-empty 'line_id'"));
            };
            from_api(client.delete(&format!(
                "/api/experiment-lines/{}",
                encode_path_segment(line_id)
            )))
        }
        "runs_combine" => {
            let parent_run_ids = args
                .get("parent_run_ids")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if parent_run_ids.is_empty()
                || parent_run_ids
                    .iter()
                    .any(|v| v.as_str().is_none_or(|s| s.trim().is_empty()))
            {
                return Ok(fail_msg(
                    "runs_combine requires a non-empty 'parent_run_ids' array of non-empty run ID strings",
                ));
            }
            let Some(strategy) = non_empty_str(args, "strategy") else {
                return Ok(fail_msg(
                    "runs_combine requires 'strategy' ('ensemble', 'weight_average', or 'distill')",
                ));
            };
            let mut body = json!({
                "parent_run_ids": parent_run_ids,
                "strategy": strategy,
            });
            if let Some(obj) = body.as_object_mut() {
                if let Some(cfg) = args.get("config").filter(|v| !v.is_null()) {
                    obj.insert("config".to_string(), cfg.clone());
                }
                for k in ["epochs", "seed"] {
                    if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                        obj.insert(k.to_string(), v.clone());
                    }
                }
                if let Some(lid) = non_empty_str(args, "line_id") {
                    obj.insert("line_id".to_string(), json!(lid));
                }
                if let Some(d) = non_empty_str(args, "device") {
                    obj.insert("device".to_string(), json!(d));
                }
                if let Some(r) = non_empty_str(args, "rationale") {
                    obj.insert("rationale".to_string(), json!(r));
                }
                if let Some(fp) = args.get("force_promote").and_then(Value::as_bool) {
                    obj.insert("force_promote".to_string(), json!(fp));
                }
                if let Some(atr) = args.get("acknowledge_test_reuse").and_then(Value::as_bool) {
                    obj.insert("acknowledge_test_reuse".to_string(), json!(atr));
                }
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/combine-runs", &body),
                wait,
                timeout_arg(args),
                on_progress,
            )
        }
        "runs_get" => {
            let Some(id) = non_empty_str(args, "run_id") else {
                return Ok(fail_msg("runs_get requires 'run_id'"));
            };
            from_api(client.get(&format!("/api/runs/{}", encode_path_segment(id))))
        }
        "runs_evaluate" => {
            let Some(run_id) = non_empty_str(args, "run_id") else {
                return Ok(fail_msg("runs_evaluate requires a non-empty 'run_id'"));
            };
            let split = non_empty_str(args, "split").unwrap_or("val");
            let acknowledge_test_reuse = args
                .get("acknowledge_test_reuse")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let body = json!({
                "run_id": run_id,
                "split": split,
                "acknowledge_test_reuse": acknowledge_test_reuse,
            });
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/evaluate-run", &body),
                wait,
                timeout_arg(args),
                on_progress,
            )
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
                if let Some(jm) = args.get("joint_map").filter(|v| !v.is_null()) {
                    obj.insert("joint_map".to_string(), jm.clone());
                }
                if let Some(k) = args.get("source_keypoint_count").filter(|v| !v.is_null()) {
                    obj.insert("source_keypoint_count".to_string(), k.clone());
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
            let do_extract = args.get("extract").and_then(Value::as_bool).unwrap_or(false);
            let mut body = json!({ "path": path });
            if let Some(ex) = non_empty_str(args, "exercise_id") {
                body["exercise_id"] = json!(ex);
            }
            match client.post("/api/testing/videos/import", &body) {
                Ok(video) if do_extract => {
                    let vid = video.get("video_id").and_then(Value::as_str).unwrap_or("");
                    match client.post(
                        &format!("/api/testing/videos/{}/extract", encode_path_segment(vid)),
                        &json!({}),
                    ) {
                        Ok(job) => ok_json(&json!({
                            "video": video,
                            "extract_started": true,
                            "extract_job": job,
                        })),
                        Err(e) => result_from_parts(
                            vec![text_block(compact_json(&json!({
                                "error": format!("Testing clip imported as {vid}, but dot extraction could not start: {}", e.to_json().get("error").and_then(Value::as_str).unwrap_or("extract failed")),
                                "video": video,
                                "extract_started": false,
                                "status": e.to_json().get("status").cloned().unwrap_or(Value::Null),
                            })))],
                            true,
                        ),
                    }
                }
                Ok(video) => ok_json(&video),
                Err(e) => err_json(&e),
            }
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
        "updates_status" => from_api(client.get("/api/updates/status")),
        "updates_prefs" => {
            let mut body = Map::new();
            if let Some(v) = args.get("auto_check").filter(|v| !v.is_null()) {
                body.insert("auto_check".to_string(), v.clone());
            }
            if let Some(v) = non_empty_str(args, "dismissed_version") {
                body.insert("dismissed_version".to_string(), json!(v));
            }
            if args.get("clear_dismissed").and_then(Value::as_bool) == Some(true) {
                body.insert("clear_dismissed".to_string(), json!(true));
            }
            if body.is_empty() {
                return Ok(fail_msg(
                    "updates_prefs requires at least one of 'auto_check', 'dismissed_version', or 'clear_dismissed'",
                ));
            }
            from_api(client.put("/api/updates/prefs", &Value::Object(body)))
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
            if let Some(ch) = non_empty_str(args, "cuda_channel") {
                body.insert("cuda_channel".to_string(), json!(ch));
            }
            if let Some(r) = args.get("recreate").and_then(Value::as_bool) {
                body.insert("recreate".to_string(), json!(r));
            }
            if let Some(ad) = args.get("allow_downgrade").and_then(Value::as_bool) {
                body.insert("allow_downgrade".to_string(), json!(ad));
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

/// ADR-038 v2 guidance defaults used when the live catalog cannot be fetched
/// (for example in offline/unit contexts): the migration Main Training session
/// and Main Experiment line.
const FALLBACK_CONNECTED_SESSION_ID: &str = "session_0001";
const FALLBACK_MAIN_LINE_ID: &str = "line_0001";

fn training_session_resource_uri(session_id: &str) -> String {
    format!("motions://training-sessions/{session_id}/context")
}

fn experiment_line_resource_uri(session_id: &str, line_id: &str) -> String {
    format!("motions://training-sessions/{session_id}/lines/{line_id}/context")
}

/// Best-effort lookup of (connected session_id, Main line_id) from the live
/// session catalog. Returns `None` when the catalog is unreachable or shaped
/// unexpectedly so callers can fall back to the ADR-038 guidance defaults.
fn connected_session_and_main_line(client: &MotionsClient) -> Option<(String, String)> {
    let catalog = client.get("/api/training-sessions").ok()?;
    // The catalog `sessions` array is the source of truth; tolerate a nested
    // `catalog.sessions` envelope if the route wraps the catalog.
    let sessions = catalog
        .get("sessions")
        .and_then(Value::as_array)
        .or_else(|| {
            catalog
                .get("catalog")
                .and_then(|c| c.get("sessions"))
                .and_then(Value::as_array)
        })?;
    let connected = sessions
        .iter()
        .find(|s| s.get("is_connected").and_then(Value::as_bool) == Some(true))
        .or_else(|| sessions.first())?;
    let session_id = connected
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let mut line_id = FALLBACK_MAIN_LINE_ID.to_string();
    if let Some(lines) = connected.get("experiment_lines").and_then(Value::as_array)
        && let Some(main) = lines
            .iter()
            .find(|l| l.get("line_id").and_then(Value::as_str) == Some(FALLBACK_MAIN_LINE_ID))
            .or_else(|| lines.first())
        && let Some(id) = main
            .get("line_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        line_id = id.to_string();
    }
    Some((session_id, line_id))
}

fn session_line_resource_error(
    code: i64,
    message: impl Into<String>,
) -> Result<Value, (i64, String)> {
    Err((code, message.into()))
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
            let mut resources: Vec<Value> = crate::guide::list_topics()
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
            // ADR-038 v2: connected Training session + Main line context URIs
            // (live catalog lookup with guidance defaults when unreachable), plus
            // static templates so clients can discover the URI shapes without
            // loading every session/line into context.
            let (connected_session_id, main_line_id) = connected_session_and_main_line(client)
                .unwrap_or_else(|| {
                    (
                        FALLBACK_CONNECTED_SESSION_ID.to_string(),
                        FALLBACK_MAIN_LINE_ID.to_string(),
                    )
                });
            resources.push(json!({
                "uri": training_session_resource_uri(&connected_session_id),
                "name": "Connected Training session context",
                "description": "Full context JSON for the Training session this MCP connection is bound to (steps, counts, split lock, test budget, experiment lines, runs, jobs, champion). Use training_sessions_get with any session_id for other sessions.",
                "mimeType": "application/json",
            }));
            resources.push(json!({
                "uri": experiment_line_resource_uri(&connected_session_id, &main_line_id),
                "name": "Main Experiment line context",
                "description": "Two-level agent context JSON for the Main Experiment line in the connected Training session (starting point, working brief, lineage, evidence, constraints, recent decisions). Use experiment_lines_get for other lines.",
                "mimeType": "application/json",
            }));
            Ok(json!({
                "resources": resources,
                "resourceTemplates": [
                    {
                        "uriTemplate": "motions://training-sessions/{id}/context",
                        "name": "Training session context",
                        "description": "Full context JSON for any Training session by session_id (GET /api/training-sessions/{id}/context).",
                        "mimeType": "application/json",
                    },
                    {
                        "uriTemplate": "motions://training-sessions/{id}/lines/{line_id}/context",
                        "name": "Experiment line context",
                        "description": "Two-level agent context JSON for an Experiment line by line_id within a Training session (GET /api/experiment-lines/{line_id}/context when the session matches the connected session; otherwise this MCP connection is bound to one session — use experiment_lines_get or reconnect to that session).",
                        "mimeType": "application/json",
                    }
                ],
            }))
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
            if let Some(topic) = crate::guide::get_topic_by_uri(uri) {
                return Ok(json!({
                    "contents": [
                        {
                            "uri": topic.uri,
                            "mimeType": "text/markdown",
                            "text": topic.markdown,
                        }
                    ]
                }));
            }
            // ADR-038 v2 session/line context resources (dynamic URIs).
            if let Some(rest) = uri.strip_prefix("motions://training-sessions/") {
                let parts: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
                let is_line_uri = parts.len() == 4 && parts[1] == "lines" && parts[3] == "context";
                let is_session_uri = parts.len() == 2 && parts[1] == "context";
                if !is_line_uri && !is_session_uri {
                    return session_line_resource_error(
                        -32002,
                        format!(
                            "Unknown resource URI '{uri}' (expected motions://training-sessions/{{id}}/context or motions://training-sessions/{{id}}/lines/{{line_id}}/context, or a motions://guide/* topic)"
                        ),
                    );
                }
                let session_id = parts[0].trim();
                if session_id.is_empty() || session_id.contains('{') || session_id.contains('}') {
                    return session_line_resource_error(
                        -32602,
                        format!(
                            "Resource '{uri}' must name a concrete session id — substitute a real session_id (for example session_0001) for {{id}}"
                        ),
                    );
                }
                if is_session_uri {
                    return match client.get(&format!(
                        "/api/training-sessions/{}/context",
                        encode_path_segment(session_id)
                    )) {
                        Ok(v) => Ok(json!({
                            "contents": [
                                {
                                    "uri": uri,
                                    "mimeType": "application/json",
                                    "text": compact_json(&v),
                                }
                            ]
                        })),
                        Err(e) => session_line_resource_error(
                            -32002,
                            format!(
                                "Training session context for '{session_id}' could not be read: {}",
                                e.to_json()
                                    .get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("read failed")
                            ),
                        ),
                    };
                }
                let line_id = parts[2].trim();
                if line_id.is_empty() || line_id.contains('{') || line_id.contains('}') {
                    return session_line_resource_error(
                        -32602,
                        format!(
                            "Resource '{uri}' must name a concrete line id — substitute a real line_id (for example line_0001) for {{line_id}}"
                        ),
                    );
                }
                let connected_session_id = connected_session_and_main_line(client)
                    .map(|(sid, _)| sid)
                    .unwrap_or_else(|| FALLBACK_CONNECTED_SESSION_ID.to_string());
                if session_id != connected_session_id {
                    return session_line_resource_error(
                        -32002,
                        format!(
                            "Experiment line context for '{line_id}' cannot be read through this MCP connection: it is bound to Training session '{connected_session_id}', not '{session_id}'. Use experiment_lines_get(line_id=\"{line_id}\") for the connected session's line context, or reconnect/open session '{session_id}' in a new connection and retry."
                        ),
                    );
                }
                return match client.get(&format!(
                    "/api/experiment-lines/{}/context",
                    encode_path_segment(line_id)
                )) {
                    Ok(v) => Ok(json!({
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": compact_json(&v),
                            }
                        ]
                    })),
                    Err(e) => session_line_resource_error(
                        -32002,
                        format!(
                            "Experiment line context for '{line_id}' could not be read: {}",
                            e.to_json()
                                .get("error")
                                .and_then(Value::as_str)
                                .unwrap_or("read failed")
                        ),
                    ),
                };
            }
            let valid: Vec<&str> = crate::guide::list_topics().iter().map(|t| t.uri).collect();
            Err((
                -32002,
                format!("Unknown resource URI '{uri}' (available: {}, motions://training-sessions/{{id}}/context, motions://training-sessions/{{id}}/lines/{{line_id}}/context)", valid.join(", ")),
            ))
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
            get_prompt_messages(client, name, args)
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
    fn tool_list_has_all_80_tools_with_valid_schemas_and_annotations() {
        let tools = tool_definitions();
        assert_eq!(tools.len(), 80);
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
            "dots_import",
            "splits_auto",
            "splits_lock",
            "signals_compute",
            "reps_propose",
            "reps_list",
            "reps_inspect",
            "rubrics_list",
            "rubrics_get",
            "exercises_save",
            "rubrics_set_fault",
            "label_next_task",
            "label_release",
            "label_submit",
            "label_summary",
            "labels_list",
            "labels_tag",
            "labels_delete",
            "label_disputed",
            "label_resolve",
            "label_autolabel",
            "label_import_gold",
            "label_calibrate",
            "label_calibration_get",
            "methods_list",
            "methods_save",
            "train_start",
            "runs_list",
            "runs_get",
            "runs_evaluate",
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
            "updates_status",
            "updates_check",
            "updates_apply",
            "updates_prefs",
            "motions_guide",
            "environment_setup_python",
            "training_sessions_list",
            "training_sessions_create",
            "training_sessions_get",
            "training_sessions_update",
            "experiment_lines_list",
            "experiment_lines_create",
            "experiment_lines_get",
            "experiment_lines_update",
            "experiment_lines_delete",
            "runs_combine",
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

        assert_eq!(by_name("signals_compute")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(by_name("signals_compute")["inputSchema"]["required"], json!(["video_id", "signals"]));
        assert_eq!(by_name("signals_compute")["inputSchema"]["properties"]["signals"]["minItems"], json!(1));
        assert_eq!(by_name("signals_compute")["inputSchema"]["properties"]["signals"]["maxItems"], json!(8));
        assert_eq!(by_name("exercises_save")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("exercises_save")["inputSchema"]["required"], json!(["exercise_id", "faults"]));
        assert!(by_name("reps_inspect")["inputSchema"].get("required").is_none());
        assert_eq!(by_name("reps_inspect")["inputSchema"]["properties"]["include_signals"]["default"], json!(false));
        assert_eq!(by_name("reps_inspect")["inputSchema"]["properties"]["include_labels"]["default"], json!(false));
        for rname in ["rubrics_list", "rubrics_get"] {
            let desc = by_name(rname)["description"].as_str().unwrap();
            assert!(desc.contains("merged") && desc.contains("profile"), "{rname} description must note merged profiles: {desc}");
        }

        // Slice 1B schemas (ADR-035).
        assert_eq!(by_name("labels_tag")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("labels_tag")["inputSchema"]["required"], json!(["label_ids"]));
        assert_eq!(by_name("labels_tag")["inputSchema"]["properties"]["label_ids"]["minItems"], json!(1));
        for field in ["add", "remove", "set"] {
            assert_eq!(by_name("labels_tag")["inputSchema"]["properties"][field]["type"], json!("array"));
        }
        for tname in ["videos_list", "videos_update", "labels_list", "label_next_task", "label_autolabel"] {
            assert_eq!(by_name(tname)["inputSchema"]["properties"]["tags"]["type"], json!("array"), "{tname} tags");
        }
        assert_eq!(by_name("label_create")["inputSchema"]["properties"]["status"]["enum"], json!(["proposed", "accepted"]));
        assert!(by_name("label_create")["inputSchema"]["properties"]["status"]["description"].as_str().unwrap().contains("agent:*"));
        assert!(by_name("extract_dots")["inputSchema"]["properties"]["pose_model_id"].is_object());
        assert_eq!(by_name("extract_dots")["inputSchema"]["properties"]["reextract_mismatched"]["default"], json!(false));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["allow_mixed_pose_models"]["default"], json!(false));
        assert_eq!(by_name("signals_compute")["inputSchema"]["properties"]["compare_reference"]["default"], json!(false));
        assert!(by_name("signals_compute")["inputSchema"]["properties"]["reference_segment_id"].is_object());
        let ref_rule = &by_name("exercises_save")["inputSchema"]["properties"]["faults"]["items"]["properties"]["reference_rule"];
        assert_eq!(ref_rule["additionalProperties"], json!(false));
        assert_eq!(ref_rule["required"], json!(["threshold_pct"]));
        for p in ["threshold_pct", "top_n", "reference_rep_id"] {
            assert!(ref_rule["properties"][p].is_object(), "reference_rule missing {p}");
        }

        // Slice 2 + Slice 3 schemas (ADR-035): 66 -> 70 tools.
        assert_eq!(by_name("methods_list")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(by_name("methods_list")["inputSchema"]["additionalProperties"], json!(false));
        assert_eq!(by_name("methods_save")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(
            by_name("methods_save")["inputSchema"]["required"],
            json!(["name", "train_py", "export_py"])
        );
        assert_eq!(by_name("methods_save")["inputSchema"]["properties"]["packages"]["type"], json!("array"));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["method"]["type"], json!("string"));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["config"]["type"], json!("object"));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["config"]["additionalProperties"], json!(true));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["acknowledge_test_reuse"]["default"], json!(false));

        assert_eq!(by_name("runs_evaluate")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("runs_evaluate")["inputSchema"]["required"], json!(["run_id"]));
        assert_eq!(by_name("runs_evaluate")["inputSchema"]["properties"]["split"]["enum"], json!(["val", "test"]));
        assert_eq!(by_name("runs_evaluate")["inputSchema"]["properties"]["split"]["default"], json!("val"));
        assert_eq!(by_name("runs_evaluate")["inputSchema"]["properties"]["wait"]["default"], json!(false));

        assert_eq!(by_name("models_register")["inputSchema"]["properties"]["joint_map"]["additionalProperties"]["type"], json!("integer"));
        assert_eq!(by_name("models_register")["inputSchema"]["properties"]["joint_map"]["additionalProperties"]["minimum"], json!(0));
        assert_eq!(by_name("models_register")["inputSchema"]["properties"]["source_keypoint_count"]["minimum"], json!(1));

        assert_eq!(by_name("dots_import")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(
            by_name("dots_import")["inputSchema"]["required"],
            json!(["video_id", "source", "coordinate_space", "joint_map", "frames"])
        );
        let di_props = &by_name("dots_import")["inputSchema"]["properties"];
        assert_eq!(di_props["coordinate_space"]["enum"], json!(["normalized", "pixels"]));
        assert_eq!(di_props["target_skeleton_id"]["enum"], json!(["coco17", "halpe26"]));
        assert_eq!(di_props["joint_map"]["additionalProperties"]["minimum"], json!(0));
        assert_eq!(di_props["frames"]["maxItems"], json!(20000));
        assert_eq!(di_props["frames"]["items"]["additionalProperties"], json!(false));
        assert_eq!(di_props["source"]["required"], json!(["model_id", "model_version", "licence", "source_skeleton_name"]));
        assert_eq!(di_props["source"]["additionalProperties"], json!(false));

        // Slice 1A/1B/3 (ADR-038 v2) + ADR-039 MCP parity: 70 -> 80 tools (Training sessions, Experiment lines incl. delete, runs_combine; pipeline_status/runs_list/train_start line_id/strategy extensions).
        assert_eq!(by_name("training_sessions_list")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(by_name("training_sessions_create")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("training_sessions_create")["inputSchema"]["required"], json!(["title"]));
        assert!(
            by_name("training_sessions_create")["description"]
                .as_str()
                .unwrap()
                .contains("does NOT switch this MCP connection")
        );
        assert_eq!(by_name("training_sessions_get")["inputSchema"]["required"], json!(["session_id"]));
        assert_eq!(by_name("training_sessions_update")["inputSchema"]["required"], json!(["session_id"]));
        let session_update = &by_name("training_sessions_update");
        assert_eq!(session_update["inputSchema"]["properties"]["status"]["enum"], json!(["active", "archived"]));
        assert_eq!(session_update["inputSchema"]["properties"]["purge"]["enum"], json!(["dry_run", "apply"]));
        assert_eq!(session_update["inputSchema"]["properties"]["purge_confirm"]["type"], json!("string"));
        assert_eq!(session_update["inputSchema"]["properties"]["maintenance"]["enum"], json!(["dry_run", "apply"]));
        assert_eq!(session_update["annotations"]["destructiveHint"], json!(false));
        let update_desc = session_update["description"].as_str().unwrap();
        for expected in ["archived", "purge=\"apply\"", "purge_confirm", "connected", "root", "engine", "catalog", "dry_run", "model store"] {
            assert!(update_desc.contains(expected), "training_sessions_update description missing '{expected}': {update_desc}");
        }
        assert_eq!(by_name("experiment_lines_list")["inputSchema"]["properties"]["status"]["enum"], json!(["active", "paused", "completed", "archived"]));
        assert_eq!(by_name("experiment_lines_create")["inputSchema"]["required"], json!(["title"]));
        assert_eq!(by_name("experiment_lines_create")["inputSchema"]["properties"]["data_mode"]["enum"], json!(["follow_session", "pinned"]));
        assert_eq!(by_name("experiment_lines_get")["inputSchema"]["required"], json!(["line_id"]));
        assert_eq!(by_name("experiment_lines_update")["inputSchema"]["required"], json!(["line_id"]));
        assert_eq!(
            by_name("experiment_lines_update")["inputSchema"]["properties"]["outcome"]["enum"],
            json!(["promoted", "rejected", "inconclusive", "superseded"])
        );
        assert_eq!(by_name("experiment_lines_delete")["inputSchema"]["required"], json!(["line_id"]));
        assert_eq!(by_name("experiment_lines_delete")["annotations"]["destructiveHint"], json!(true));
        assert_eq!(by_name("experiment_lines_delete")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("runs_combine")["annotations"]["readOnlyHint"], json!(false));
        assert_eq!(by_name("runs_combine")["inputSchema"]["required"], json!(["parent_run_ids", "strategy"]));
        assert_eq!(by_name("runs_combine")["inputSchema"]["properties"]["strategy"]["enum"], json!(["ensemble", "weight_average", "distill"]));
        assert_eq!(by_name("runs_combine")["inputSchema"]["properties"]["parent_run_ids"]["minItems"], json!(1));
        assert!(by_name("pipeline_status")["inputSchema"]["properties"]["line_id"].is_object());
        assert!(by_name("runs_list")["inputSchema"]["properties"]["line_id"].is_object());
        assert!(by_name("runs_list")["inputSchema"]["properties"]["strategy"].is_object());
        assert!(by_name("train_start")["inputSchema"]["properties"]["line_id"].is_object());
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["strategy"]["enum"], json!(["from_scratch", "continue"]));
        assert_eq!(by_name("train_start")["inputSchema"]["properties"]["parent_run_ids"]["type"], json!("array"));
        assert!(by_name("train_start")["inputSchema"]["properties"]["rationale"].is_object());
    }

    #[test]
    fn slice_2_and_3_tool_args_validate_locally() {
        let defs = tool_definitions();
        let schema_for = |name: &str| {
            defs.iter()
                .find(|t| t["name"] == json!(name))
                .unwrap_or_else(|| panic!("tool {name} exists"))["inputSchema"]
                .clone()
        };

        // Valid payloads pass local schema validation.
        assert!(validate_tool_args("methods_save", &schema_for("methods_save"), &json!({
            "name": "my_method", "train_py": "print(1)\n", "export_py": "print(2)\n",
            "description": "test", "packages": ["numpy", "torch"]
        })).is_ok());
        assert!(validate_tool_args("methods_list", &schema_for("methods_list"), &json!({})).is_ok());
        assert!(validate_tool_args("runs_evaluate", &schema_for("runs_evaluate"), &json!({
            "run_id": "run_0001"
        })).is_ok());
        assert!(validate_tool_args("runs_evaluate", &schema_for("runs_evaluate"), &json!({
            "run_id": "run_0001", "split": "test", "acknowledge_test_reuse": true, "wait": true, "timeout_secs": 30
        })).is_ok());
        let di_valid = json!({
            "video_id": "vid_1",
            "source": {
                "model_id": "mp", "model_version": "1", "licence": "Apache-2.0",
                "source_skeleton_name": "mediapipe_33", "score_divisor": 100.0
            },
            "coordinate_space": "normalized",
            "joint_map": {"left_hip": 23, "right_hip": 24},
            "target_skeleton_id": "coco17",
            "frames": [{"timestamp_ms": 0, "keypoints": [{"x": 0.5, "y": 0.5, "score": 90.0}]}],
            "overwrite": false, "wait": true, "timeout_secs": 30
        });
        assert!(validate_tool_args("dots_import", &schema_for("dots_import"), &di_valid).is_ok());
        assert!(validate_tool_args("train_start", &schema_for("train_start"), &json!({
            "method": "my_method", "config": {"lr": 0.001, "layers": [2, 3]}, "acknowledge_test_reuse": true
        })).is_ok());
        assert!(validate_tool_args("models_register", &schema_for("models_register"), &json!({
            "model_id": "m33", "local_path": "/tmp/m.onnx",
            "joint_map": {"left_hip": 23, "right_hip": 24}, "source_keypoint_count": 33
        })).is_ok());

        // Invalid payloads fail local schema validation (no network round-trip).
        let bad_cases: Vec<(&str, Value)> = vec![
            ("methods_save", json!({"name": "m", "train_py": "x"})),
            ("methods_save", json!({"name": "m", "train_py": "x", "export_py": "y", "packages": "numpy"})),
            ("methods_list", json!({"extra": 1})),
            ("runs_evaluate", json!({})),
            ("runs_evaluate", json!({"run_id": "r1", "split": "train"})),
            ("train_start", json!({"config": "not_an_object"})),
            ("train_start", json!({"acknowledge_test_reuse": "yes"})),
            ("models_register", json!({"model_id": "m", "local_path": "/tmp/m.onnx", "joint_map": {"left_hip": -1}})),
            ("models_register", json!({"model_id": "m", "local_path": "/tmp/m.onnx", "source_keypoint_count": 0})),
        ];
        for (tool, bad_args) in bad_cases {
            assert!(
                validate_tool_args(tool, &schema_for(tool), &bad_args).is_err(),
                "{tool} must reject invalid args {bad_args}"
            );
        }
        let mut di_bad_coord = di_valid.clone();
        di_bad_coord["coordinate_space"] = json!("uv");
        assert!(validate_tool_args("dots_import", &schema_for("dots_import"), &di_bad_coord).is_err());
        let mut di_missing_licence = di_valid.clone();
        di_missing_licence["source"].as_object_mut().unwrap().remove("licence");
        assert!(validate_tool_args("dots_import", &schema_for("dots_import"), &di_missing_licence).is_err());
        let mut di_bad_frame_prop = di_valid.clone();
        di_bad_frame_prop["frames"][0]["bogus"] = json!(1);
        assert!(validate_tool_args("dots_import", &schema_for("dots_import"), &di_bad_frame_prop).is_err());
        let mut di_neg_index = di_valid.clone();
        di_neg_index["joint_map"]["left_hip"] = json!(-3);
        assert!(validate_tool_args("dots_import", &schema_for("dots_import"), &di_neg_index).is_err());

        // End-to-end local guard: MCP tools/call rejects dots_import missing licence without hitting network.
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        let res = handle_jsonrpc_message(
            &client,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "dots_import", "arguments": di_missing_licence}}),
        )
        .expect("response");
        assert_eq!(res["result"]["isError"], json!(true));
        let txt = res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!txt.contains("cannot reach workbench"), "must fail locally before network: {txt}");
    }

    #[test]
    fn labels_tag_local_guards_and_slice_1b_arg_validation() {
        let defs = tool_definitions();
        let schema_for = |name: &str| {
            defs.iter()
                .find(|t| t["name"] == json!(name))
                .unwrap_or_else(|| panic!("tool {name} exists"))["inputSchema"]
                .clone()
        };
        let tag_schema = schema_for("labels_tag");
        assert!(validate_tool_args("labels_tag", &tag_schema, &json!({
            "label_ids": ["lbl_1", "lbl_2"], "add": ["round:pilot"]
        })).is_ok());
        assert!(validate_tool_args("labels_tag", &tag_schema, &json!({
            "label_ids": []
        })).is_err(), "minItems 1 rejects empty label_ids");
        assert!(validate_tool_args("labels_tag", &tag_schema, &json!({
            "label_ids": ["lbl_1"], "extra": true
        })).is_err(), "additionalProperties false rejects unknown keys");

        let ref_schema = schema_for("exercises_save");
        assert!(validate_tool_args("exercises_save", &ref_schema, &json!({
            "exercise_id": "lunge",
            "faults": [{
                "id": "ref_dev", "title": "Reference deviation", "description": "Pose differs from reference",
                "decided_by": "code", "reference_rule": {"threshold_pct": 12.5, "top_n": 3}
            }]
        })).is_ok());
        assert!(validate_tool_args("exercises_save", &ref_schema, &json!({
            "exercise_id": "lunge",
            "faults": [{
                "id": "ref_dev", "title": "Reference deviation", "description": "Pose differs from reference",
                "decided_by": "code", "reference_rule": {"threshold_pct": 12.5, "bogus": 1}
            }]
        })).is_err(), "reference_rule additionalProperties false must reject typos");

        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        for bad_args in [
            json!({"label_ids": ["lbl_1"]}),
            json!({"label_ids": ["lbl_1"], "add": [], "remove": []}),
            json!({"label_ids": ["lbl_1"], "set": ["a"], "add": ["b"]}),
        ] {
            let res = handle_jsonrpc_message(
                &client,
                &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "labels_tag", "arguments": bad_args}}),
            )
            .expect("response");
            assert_eq!(res["result"]["isError"], json!(true), "must fail locally: {res}");
            let txt = res["result"]["content"][0]["text"].as_str().unwrap();
            assert!(!txt.contains("cannot reach workbench"), "must fail before network: {txt}");
        }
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
        assert_eq!(lines[3]["result"]["tools"].as_array().unwrap().len(), 80);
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
        assert_eq!(res_list["result"]["resources"].as_array().unwrap().len(), 6);
        let res_uris: Vec<&str> = res_list["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["uri"].as_str())
            .collect();
        assert!(
            res_uris.contains(&"motions://training-sessions/session_0001/context"),
            "connected session context advertised (fallback defaults offline): {res_uris:?}"
        );
        assert!(
            res_uris.contains(&"motions://training-sessions/session_0001/lines/line_0001/context"),
            "Main line context advertised (fallback defaults offline): {res_uris:?}"
        );
        let templates = res_list["result"]["resourceTemplates"].as_array().unwrap();
        assert_eq!(templates.len(), 2);
        assert_eq!(templates[0]["uriTemplate"], json!("motions://training-sessions/{id}/context"));
        assert_eq!(templates[1]["uriTemplate"], json!("motions://training-sessions/{id}/lines/{line_id}/context"));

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

    #[test]
    fn guided_prompts_have_lean_scoped_context_and_arguments() {
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp-http");
        let definitions = prompt_definitions();
        assert_eq!(definitions.len(), 3);
        for definition in &definitions {
            let args = definition["arguments"].as_array().unwrap();
            for context_arg in ["session_id", "line_id"] {
                let arg = args
                    .iter()
                    .find(|arg| arg["name"].as_str() == Some(context_arg))
                    .expect("guided prompt context argument");
                assert_eq!(arg["required"], json!(false));
            }
        }

        for (name, args) in [
            (
                "motions_get_started",
                json!({"user_goal": "train squats", "session_id": "session_0001", "line_id": "line_0002"}),
            ),
            (
                "motions_run_training_pipeline",
                json!({"exercise_id": "squat", "dataset_path": "/data/squats", "session_id": "session_0001", "line_id": "line_0002"}),
            ),
            (
                "motions_label_reps",
                json!({"exercise_id": "squat", "session_id": "session_0001", "line_id": "line_0002"}),
            ),
        ] {
            let response = get_prompt_messages(&client, name, &args).expect("guided prompt");
            let text = response["messages"][0]["content"]["text"]
                .as_str()
                .unwrap();
            assert!(text.starts_with("[Compact context"), "{name}: {text}");
            assert!(text.contains("session_0001"), "{name}: {text}");
            assert!(text.contains("line_0002"), "{name}: {text}");
            assert!(!text.contains("recent_decisions"), "{name}: full line context leaked");
            assert!(!text.contains("parent_comparisons"), "{name}: run evidence leaked");
            let context = text.split("\n\n").next().unwrap();
            assert!(
                context.chars().count() <= PROMPT_CONTEXT_MAX_CHARS,
                "{name}: context has {} chars",
                context.chars().count()
            );
            if name == "motions_get_started" {
                assert!(text.contains("train squats"));
            }
            if name == "motions_run_training_pipeline" {
                assert!(text.contains("squat"));
                assert!(text.contains("/data/squats"));
            }
            if name == "motions_label_reps" {
                assert!(text.contains("agent:mcp-http"));
                assert!(!text.contains("<your-model-name>"));
            }
        }

        let mismatch = build_compact_prompt_context(
            &client,
            "motions_get_started",
            &json!({"session_id": "session_0002", "line_id": "line_0001"}),
        );
        assert!(mismatch.contains("Session mismatch"));
        assert!(mismatch.contains("no live status was injected"));
    }

    #[test]
    fn ui_copy_tool_count_matches_mcp_definitions() {
        let n = tool_definitions().len();
        assert_eq!(n, 80);
        let ui_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("ui");
        let html = std::fs::read_to_string(ui_dir.join("index.html")).expect("read ui/index.html");
        let js = std::fs::read_to_string(ui_dir.join("app.js")).expect("read ui/app.js");
        let expected = format!("{n} tools");
        assert!(html.contains(&format!("all {expected}")), "ui/index.html missing '{expected}'");
        assert!(js.contains(&format!("all {expected}")), "ui/app.js missing '{expected}'");
        for stale in ["all 51 tools", "all 56 tools", "all 58 tools", "all 59 tools", "all 60 tools", "all 61 tools", "all 63 tools", "all 65 tools", "all 66 tools", "all 69 tools", "all 70 tools", "all 79 tools"] {
            assert!(!html.contains(stale), "stale '{stale}' in ui/index.html");
            assert!(!js.contains(stale), "stale '{stale}' in ui/app.js");
        }
    }

    #[test]
    fn ui_prompts_have_first_time_setup_and_shared_lean_context() {
        let ui_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("ui");
        let html = std::fs::read_to_string(ui_dir.join("index.html")).expect("read ui/index.html");
        let js = std::fs::read_to_string(ui_dir.join("app.js")).expect("read ui/app.js");
        assert_eq!(html.matches("data-tr-preset=").count(), 5);
        for preset in ["setup", "import", "prep", "label", "train"] {
            assert!(
                html.contains(&format!("data-tr-preset=\"{preset}\"")),
                "missing Overview preset {preset}"
            );
        }
        assert!(js.contains("function buildFirstTimeSetupPrompt()"));
        assert!(js.contains("const ADR_HANDOFF_CONTEXT_MAX_CHARS = 1400"));
        assert!(js.contains("if (presetKey === \"setup\") return adrWithHandoffContext"));
        assert!(js.contains("if (presetKey === \"prep\") {"));
        assert!(js.contains("return adrWithHandoffContext("));
        assert!(js.contains("/api/pipeline/status?line_id="));
        assert!(js.contains("if (requestedLineId !== adrSelectedLineId()) return;"));
        assert!(!js.contains("Verified MCP tools for this context"));
    }

    #[test]
    fn guide_backtick_tool_references_exist_in_mcp() {
        let tools = tool_definitions();
        let names: std::collections::BTreeSet<&str> = tools
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        let md = crate::guide::render_guide_markdown("all").unwrap();
        const PREFIXES: &[&str] = &[
            "server_", "pipeline_", "videos_", "dataset_", "extract_", "splits_",
            "reps_", "rubrics_", "exercises_", "signals_", "label_", "labels_", "train_", "runs_", "jobs_",
            "bundle_", "benchmark_", "models_", "settings_", "agent_", "testing_videos_",
            "updates_", "environment_setup_", "training_sessions_", "experiment_lines_",
            "methods_", "dots_",
        ];
        let mut checked = 0usize;
        let mut rest = md.as_str();
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            let span = after[..close].trim();
            rest = &after[close + 1..];
            if span.contains('/') || span.contains('.') || span.contains('*') || span.contains('<') {
                continue;
            }
            let token = span
                .split(|c: char| c == '(' || c == ',' || c == '=' || c.is_whitespace())
                .next()
                .unwrap_or("");
            if token == "motions_guide" || (token.contains('_') && PREFIXES.iter().any(|p| token.starts_with(p))) {
                assert!(names.contains(token), "guide references unknown MCP tool '{token}' in `{span}`");
                checked += 1;
            }
        }
        assert!(checked >= 40, "expected to verify many guide tool references, got {checked}");
    }

    #[test]
    fn backend_suggested_tools_all_exist_in_mcp_definitions() {
        let defs = tool_definitions();
        let names: std::collections::BTreeSet<&str> = defs
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut checked = 0usize;
        let mut rest = String::new();
        for file in ["routes.rs", "sessions.rs", "lines.rs", "lineage.rs", "guide.rs"] {
            rest.push_str(&std::fs::read_to_string(src_dir.join(file)).expect("read backend source"));
            rest.push('\n');
        }
        let mut scanner = rest.as_str();
        while let Some(pos) = scanner.find("\"tool\": \"") {
            let after = &scanner[pos + 9..];
            let Some(end) = after.find('"') else { break };
            let tool = &after[..end];
            assert!(names.contains(tool), "suggested_tools references unknown MCP tool '{tool}'");
            checked += 1;
            scanner = &after[end + 1..];
        }
        assert!(checked >= 8, "expected to check suggested tool hints, got {checked}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn training_sessions_update_forwards_storage_actions_and_rejects_mixed_actions() {
        use axum::{body::Bytes, extract::Path, routing::any, Json, Router};
        use std::sync::{Arc, Mutex};
        let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap = captured.clone();
        let app = Router::new().route(
            "/api/training-sessions/{id}",
            any(move |Path(id): Path<String>, body: Bytes| {
                let cap = cap.clone();
                async move {
                    cap.lock().unwrap().push(json!({
                        "id": id,
                        "body": serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null)
                    }));
                    Json(json!({ "ok": true }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = MotionsClient::new(&format!("http://{addr}"), "agent:mcp");
        let cases = [
            (json!({"session_id": "session_0002", "purge": "dry_run"}), json!({"purge": "dry_run"})),
            (
                json!({"session_id": "session_0002", "purge": "apply", "purge_confirm": "session_0002"}),
                json!({"purge": "apply", "purge_confirm": "session_0002"}),
            ),
            (json!({"session_id": "session_0001", "maintenance": "apply"}), json!({"maintenance": "apply"})),
            (json!({"session_id": "session_0001", "title": "Renamed", "notes": "hello"}), json!({"title": "Renamed", "notes": "hello"})),
        ];
        for (args, expected_body) in cases {
            let res = handle_jsonrpc_message(
                &client,
                &json!({
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "training_sessions_update", "arguments": args.clone()}
                }),
            )
            .expect("response");
            assert_eq!(res["result"]["isError"], json!(false), "{res}");
            let seen = captured.lock().unwrap();
            let last = seen.last().expect("captured request");
            assert_eq!(last["id"], args["session_id"]);
            assert_eq!(last["body"], expected_body);
        }

        // Schema rejects unknown storage-action values.
        let defs = tool_definitions();
        let schema = defs
            .iter()
            .find(|t| t["name"] == json!("training_sessions_update"))
            .expect("tool exists")["inputSchema"]
            .clone();
        assert!(validate_tool_args("training_sessions_update", &schema, &json!({"session_id": "session_0002", "purge": "purge"})).is_err());
        assert!(validate_tool_args("training_sessions_update", &schema, &json!({"session_id": "session_0001", "maintenance": "sweep"})).is_err());

        // Mixed action/update arguments fail locally before any network round-trip.
        let offline = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        for bad_args in [
            json!({"session_id": "session_0002", "purge": "dry_run", "maintenance": "dry_run"}),
            json!({"session_id": "session_0002", "purge": "dry_run", "title": "Nope"}),
            json!({"session_id": "session_0002", "purge": "apply", "purge_confirm": "session_0002", "notes": "nope"}),
            json!({"session_id": "session_0001", "maintenance": "dry_run", "status": "archived"}),
            json!({"session_id": "session_0002", "purge_confirm": "session_0002", "title": "Nope"}),
        ] {
            let res = handle_jsonrpc_message(
                &offline,
                &json!({
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "training_sessions_update", "arguments": bad_args}
                }),
            )
            .expect("response");
            assert_eq!(res["result"]["isError"], json!(true), "{res}");
            let txt = res["result"]["content"][0]["text"].as_str().unwrap();
            assert!(!txt.contains("cannot reach workbench"), "must fail locally before network: {txt}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn experiment_lines_update_forwards_empty_strings_to_clear_fields() {
        use axum::{body::Bytes, extract::Path, routing::any, Json, Router};
        use std::sync::{Arc, Mutex};
        let captured: Arc<Mutex<Value>> = Arc::new(Mutex::new(Value::Null));
        let cap = captured.clone();
        let app = Router::new().route(
            "/api/experiment-lines/{id}",
            any(move |Path(id): Path<String>, body: Bytes| {
                let cap = cap.clone();
                async move {
                    *cap.lock().unwrap() = json!({
                        "id": id,
                        "body": serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null)
                    });
                    Json(json!({ "line_id": id }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = MotionsClient::new(&format!("http://{addr}"), "agent:mcp");
        let res = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "experiment_lines_update", "arguments": {
                    "line_id": "line_0002", "goal": "", "working_brief": "", "next_action": ""
                }}
            }),
        )
        .expect("response");
        assert_eq!(res["result"]["isError"], json!(false), "{res}");
        let seen = captured.lock().unwrap();
        assert_eq!(seen["id"], json!("line_0002"));
        assert_eq!(seen["body"]["goal"], json!(""));
        assert_eq!(seen["body"]["working_brief"], json!(""));
        assert_eq!(seen["body"]["next_action"], json!(""));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn methods_list_and_rubrics_list_reach_http_readback_endpoints() {
        use axum::{body::Bytes, http::Method, routing::any, Json, Router};
        use std::sync::{Arc, Mutex};
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let cap = seen.clone();
        let app = Router::new().route(
            "/api/{*tail}",
            any(move |method: Method, axum::extract::Path(tail): axum::extract::Path<String>, _body: Bytes| {
                let cap = cap.clone();
                async move {
                    cap.lock().unwrap().push(format!("{} /api/{tail}", method.as_str()));
                    Json(json!({ "ok": true }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = MotionsClient::new(&format!("http://{addr}"), "agent:mcp");
        for (tool, args) in [
            ("methods_list", json!({ "name": "my_method" })),
            ("rubrics_list", json!({ "include_exercise_catalog": true })),
        ] {
            let res = handle_jsonrpc_message(&client, &json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            }))
            .expect("response");
            assert_eq!(res["result"]["isError"], json!(false), "{tool}: {res}");
        }
        let paths = seen.lock().unwrap().clone();
        assert!(paths.contains(&"GET /api/methods/my_method".to_string()), "{paths:?}");
        assert!(paths.contains(&"GET /api/rubrics".to_string()), "{paths:?}");
        assert!(paths.contains(&"GET /api/exercises".to_string()), "{paths:?}");
    }

    #[test]
    fn mcp_label_submit_accepts_structured_raw_response() {
        let defs = tool_definitions();
        let schema = defs
            .iter()
            .find(|t| t["name"] == "label_submit")
            .map(|t| &t["inputSchema"])
            .expect("label_submit tool");
        let validate = |args: &Value| validate_tool_args("label_submit", schema, args);
        assert!(
            validate(&json!({
                "rep_id": "rep_1", "raw_response": {"model": "vision", "votes": [1, 2]}
            }))
            .is_ok()
        );
        assert!(
            validate(&json!({
                "rep_id": "rep_1", "raw_response": "plain text"
            }))
            .is_ok()
        );
    }

    #[test]
    fn from_api_preserves_non_2xx_guardrail_json_verbatim() {
        let guardrail = json!({
            "error": "Training dot tables come from 2 seeing models; refusing before locking test split.",
            "reason_code": "mixed_pose_models",
            "details": {
                "pose_models": [
                    {"pose_model_id": "movenet_thunder", "sha256_prefix": "ab12", "video_count": 40},
                    {"pose_model_id": "external:mediapipe_33", "sha256_prefix": "ff90", "video_count": 12}
                ]
            },
            "suggested_tools": [
                {
                    "tool": "extract_dots",
                    "args": {"pose_model_id": "movenet_thunder", "reextract_mismatched": true, "wait": false}
                }
            ]
        });

        let out = from_api(Err(ClientError::Api {
            status: 400,
            body: guardrail.clone(),
        }));
        assert_eq!(out["isError"], json!(true));
        assert_eq!(out["content"].as_array().unwrap().len(), 1);
        assert_eq!(out["content"][0]["type"], json!("text"));
        let text = out["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).expect("error text is valid JSON");
        for key in ["error", "reason_code", "details", "suggested_tools"] {
            assert_eq!(parsed[key], guardrail[key], "field '{key}' must be preserved verbatim: {text}");
        }
        assert_eq!(parsed["status"], json!(400));

        // If the server body already includes its own status (or non-guardrail extra fields), keep it verbatim too.
        let custom_status = json!({"error": "locked", "status": 423, "reason_code": "split_locked", "extra": [1, 2, 3]});
        let out2 = from_api(Err(ClientError::Api { status: 423, body: custom_status.clone() }));
        let parsed2: Value = serde_json::from_str(out2["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed2, custom_status);

        // End-to-end through a real MotionsClient HTTP request against a minimal local HTTP server.
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let addr = listener.local_addr().unwrap();
        let body_str = guardrail.to_string();
        let server_thread = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_str.len(),
                    body_str
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        let client = MotionsClient::new(&format!("http://{addr}"), "agent:mcp-test");
        let out3 = from_api(client.get("/api/train/preflight"));
        server_thread.join().expect("mock server thread");
        assert_eq!(out3["isError"], json!(true));
        let parsed3: Value = serde_json::from_str(out3["content"][0]["text"].as_str().unwrap()).unwrap();
        for key in ["error", "reason_code", "details", "suggested_tools"] {
            assert_eq!(parsed3[key], guardrail[key], "roundtrip field '{key}' preserved: {parsed3}");
        }
    }

    #[test]
    fn nested_object_and_map_validation_covers_valid_and_invalid_shapes() {
        let defs = tool_definitions();
        let schema_for = |name: &str| {
            defs.iter()
                .find(|t| t["name"] == json!(name))
                .unwrap_or_else(|| panic!("tool {name} exists"))["inputSchema"]
                .clone()
        };

        // 1) signals_compute: array of fixed nested SignalSpec objects.
        let sig_schema = schema_for("signals_compute");
        let valid_sig = json!({
            "video_id": "vid_1",
            "signals": [
                {"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"]},
                {"kind": "mean_angle_pair", "left": ["left_hip", "left_knee", "left_ankle"], "right": ["right_hip", "right_knee", "right_ankle"]},
                {"kind": "distance", "from": "left_wrist", "to": "left_shoulder", "normalize": "torso"},
                {"kind": "torso_tilt"},
                {"kind": "builtin", "name": "mean_knee"}
            ],
            "max_points": 100
        });
        assert!(validate_tool_args("signals_compute", &sig_schema, &valid_sig).is_ok());

        let bad_cases = [
            (json!({"video_id": "v", "signals": []}), "empty signals array"),
            (
                json!({"video_id": "v", "signals": [{"kind": "angle", "joints": ["a", "b", "c"]}], "max_points": 0}),
                "max_points below 1",
            ),
            (
                json!({"video_id": "v", "signals": [{"kind": "angle", "joints": ["a", "b", "c"]}], "max_points": 1001}),
                "max_points above 1000",
            ),
            (
                json!({"video_id": "v", "signals": [{"joints": ["left_hip", "left_knee", "left_ankle"]}]}),
                "missing nested kind",
            ),
            (
                json!({"video_id": "v", "signals": [{"kind": "squiggly"}]}),
                "invalid kind enum",
            ),
            (
                json!({"video_id": "v", "signals": [{"kind": "angle", "joints": ["left_hip", "left_knee"]}]}),
                "too few joints",
            ),
            (
                json!({"video_id": "v", "signals": [{"kind": "angle", "joints": ["left_hip", 7, "left_ankle"]}]}),
                "non-string joint element",
            ),
            (
                json!({"video_id": "v", "signals": [{"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"], "joint_typo": 1}]}),
                "unknown nested property on SignalSpec",
            ),
            (
                json!({"video_id": "v", "signals": "not_an_array"}),
                "signals wrong primitive type",
            ),
        ];
        for (args, label) in bad_cases {
            let err = validate_tool_args("signals_compute", &sig_schema, &args)
                .expect_err("invalid nested signal args must be rejected: {label}");
            assert!(!err.is_empty(), "{label}");
        }

        // 2) exercises_save: nested faults, code_rule object, and `signals` map of SignalSpec objects.
        let ex_schema = schema_for("exercises_save");
        let base_fault = json!({
            "id": "shallow_lunge",
            "title": "Shallow lunge depth",
            "description": "Back knee does not lower enough",
            "decided_by": "code",
            "code_rule": {"metric": "primary.min", "op": "gt", "threshold": 130.0, "explanation_template": "Knee stayed high"},
            "target_joints": ["left_knee"]
        });
        let valid_ex = json!({
            "exercise_id": "front_lunge",
            "faults": [base_fault],
            "segmentation": {
                "mode": "cycle",
                "signal": {"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"]},
                "polarity": "dip",
                "min_amplitude_deg": 30
            },
            "signals": {
                "hip_open": {"kind": "angle", "joints": ["left_shoulder", "left_hip", "left_knee"]}
            },
            "phase_labels": {"rest": "Stand", "initiating": "Step", "peak": "Lunge", "returning": "Push back"},
            "tag_fields": [{"key": "stance", "values": ["short", "long"], "allow_custom": false}]
        });
        assert!(validate_tool_args("exercises_save", &ex_schema, &valid_ex).is_ok());

        let mut bad_fault_extra = valid_ex.clone();
        bad_fault_extra["faults"][0]["severity"] = json!("high");
        assert!(validate_tool_args("exercises_save", &ex_schema, &bad_fault_extra).is_err());

        let mut bad_code_rule = valid_ex.clone();
        bad_code_rule["faults"][0]["code_rule"]["op"] = json!("eq");
        assert!(validate_tool_args("exercises_save", &ex_schema, &bad_code_rule).is_err());

        let mut missing_code_threshold = valid_ex.clone();
        missing_code_threshold["faults"][0]["code_rule"]
            .as_object_mut()
            .unwrap()
            .remove("threshold");
        assert!(validate_tool_args("exercises_save", &ex_schema, &missing_code_threshold).is_err());

        let mut bad_map_signal = valid_ex.clone();
        bad_map_signal["signals"]["hip_open"]["kind"] = json!("unknown_kind");
        assert!(validate_tool_args("exercises_save", &ex_schema, &bad_map_signal).is_err());

        let mut bad_phase_labels = valid_ex.clone();
        bad_phase_labels["phase_labels"].as_object_mut().unwrap().remove("peak");
        assert!(validate_tool_args("exercises_save", &ex_schema, &bad_phase_labels).is_err());

        // 3) Pure map object (`additionalProperties` schema) like joint_map.
        let joint_map_tool_schema = schema(json!({
            "joint_map": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 0}
            }
        }), &["joint_map"]);
        assert!(validate_tool_args(
            "map_test",
            &joint_map_tool_schema,
            &json!({"joint_map": {"left_knee": 13, "right_knee": 14}})
        ).is_ok());
        assert!(validate_tool_args(
            "map_test",
            &joint_map_tool_schema,
            &json!({"joint_map": {"left_knee": "thirteen"}})
        ).is_err());
        assert!(validate_tool_args(
            "map_test",
            &joint_map_tool_schema,
            &json!({"joint_map": {"left_knee": -2}})
        ).is_err());

        // 4) reps_propose `intervals` map of arrays of nested {start_ms, end_ms} objects.
        let rp_schema = schema_for("reps_propose");
        assert!(validate_tool_args(
            "reps_propose",
            &rp_schema,
            &json!({
                "video_ids": ["v1", "v2"],
                "segmentation": {"mode": "hold", "signal": {"kind": "torso_tilt"}, "polarity": "below", "threshold": 20.0, "min_duration_ms": 1500},
                "intervals": {"v1": [{"start_ms": 100, "end_ms": 900}, {"start_ms": 1200, "end_ms": 2400}]}
            })
        ).is_ok());
        for bad_intervals in [
            json!({"intervals": {"v1": [{"start_ms": 100}]}}),
            json!({"intervals": {"v1": [{"start_ms": 100, "end_ms": 900, "unit": "ms"}]}}),
            json!({"intervals": {"v1": [{"start_ms": -10, "end_ms": 900}]}}),
            json!({"intervals": {"v1": "bad"}}),
        ] {
            assert!(validate_tool_args("reps_propose", &rp_schema, &bad_intervals).is_err());
        }

        // 5) reps_inspect optional args validate and handler enforces mode combinations locally.
        let ri_schema = schema_for("reps_inspect");
        assert!(validate_tool_args("reps_inspect", &ri_schema, &json!({})).is_ok());
        assert!(validate_tool_args("reps_inspect", &ri_schema, &json!({
            "video_id": "v1", "start_ms": 0, "end_ms": 1000, "keyframes": 6, "include_signals": true, "include_labels": true
        })).is_ok());
        assert!(validate_tool_args("reps_inspect", &ri_schema, &json!({
            "video_id": "v1", "start_ms": -1, "end_ms": 1000
        })).is_err());

        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp-validate");
        for bad_args in [
            json!({}),
            json!({"video_id": "v1", "start_ms": 1000, "end_ms": 1000}),
            json!({"video_id": "v1", "start_ms": 2000, "end_ms": 1000}),
            json!({"video_id": "v1", "start_ms": 100}),
            json!({"video_id": "   ", "start_ms": 0, "end_ms": 100}),
        ] {
            let res = handle_jsonrpc_message(
                &client,
                &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "reps_inspect", "arguments": bad_args}}),
            )
            .expect("response");
            assert_eq!(res["result"]["isError"], json!(true), "bad reps_inspect args {bad_args} must fail: {res}");
            let txt = res["result"]["content"][0]["text"].as_str().unwrap();
            assert!(!txt.contains("cannot reach workbench"), "must fail locally before network: {txt}");
        }

        // Invalid nested SignalSpec must also fail locally via tools/call (isError: true, no network attempt).
        let res = handle_jsonrpc_message(
            &client,
            &json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "signals_compute", "arguments": {"video_id": "v1", "signals": [{"kind": "angle", "joints": ["left_hip"]}]}}
            }),
        )
        .expect("response");
        assert_eq!(res["result"]["isError"], json!(true));
        let txt = res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(txt.contains("signals[0].joints"), "nested path should be reported: {txt}");
        assert!(!txt.contains("cannot reach workbench"));
    }

    #[test]
    fn adr_036_accelerator_and_device_schemas_validate_locally() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 80, "MCP tool count must stay 80");
        let schema_for = |name: &str| {
            defs.iter()
                .find(|t| t["name"] == json!(name))
                .unwrap_or_else(|| panic!("tool {name} exists"))["inputSchema"]
                .clone()
        };

        // server_health: refresh_accelerator (Try again).
        let health = schema_for("server_health");
        let refresh = &health["properties"]["refresh_accelerator"];
        assert_eq!(refresh["type"], json!("boolean"));
        assert_eq!(refresh["default"], json!(false));
        assert!(validate_tool_args("server_health", &health, &json!({})).is_ok());
        assert!(validate_tool_args("server_health", &health, &json!({"refresh_accelerator": true})).is_ok());
        assert!(validate_tool_args("server_health", &health, &json!({"refresh_accelerator": "yes"})).is_err());

        // train_start: device enum + default.
        let train = schema_for("train_start");
        let device = &train["properties"]["device"];
        assert_eq!(device["type"], json!("string"));
        assert_eq!(device["enum"], json!(["auto", "cpu", "cuda", "mps"]));
        assert_eq!(device["default"], json!("auto"));
        for ok_dev in ["auto", "cpu", "cuda", "mps"] {
            assert!(
                validate_tool_args("train_start", &train, &json!({"device": ok_dev})).is_ok(),
                "train_start must accept device={ok_dev}"
            );
        }
        assert!(validate_tool_args("train_start", &train, &json!({"device": "cuda"})).is_ok());
        assert!(validate_tool_args("train_start", &train, &json!({"device": "tpu"})).is_err());

        // environment_setup_python: cuda_channel enum + allow_downgrade bool.
        let setup = schema_for("environment_setup_python");
        let channel = &setup["properties"]["cuda_channel"];
        assert_eq!(channel["type"], json!("string"));
        assert_eq!(
            channel["enum"],
            json!(["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"])
        );
        assert_eq!(channel["default"], json!("auto"));
        let allow_downgrade = &setup["properties"]["allow_downgrade"];
        assert_eq!(allow_downgrade["type"], json!("boolean"));
        assert_eq!(allow_downgrade["default"], json!(false));
        assert!(validate_tool_args(
            "environment_setup_python",
            &setup,
            &json!({"cuda_channel": "cu128", "allow_downgrade": true})
        )
        .is_ok());
        assert!(validate_tool_args(
            "environment_setup_python",
            &setup,
            &json!({"cuda_channel": "cu999"})
        )
        .is_err());
        assert!(validate_tool_args(
            "environment_setup_python",
            &setup,
            &json!({"allow_downgrade": "yes"})
        )
        .is_err());
    }
}
