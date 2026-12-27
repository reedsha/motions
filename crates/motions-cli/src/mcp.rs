//! JSON-RPC 2.0 stdio MCP (Model Context Protocol) server for `motions` (protocol `2024-11-05`).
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

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
pub const MCP_SERVER_NAME: &str = "motions-mcp";

fn schema(props: Value, required: &[&str]) -> Value {
    if required.is_empty() {
        json!({ "type": "object", "properties": props })
    } else {
        json!({ "type": "object", "properties": props, "required": required })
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

fn tool(name: &str, description: &str, input_schema: Value) -> Value {
    json!({ "name": name, "description": description, "inputSchema": input_schema })
}

/// Returns the MCP tool definitions exposed by `tools/list`.
pub fn tool_definitions() -> Vec<Value> {
    vec![
        tool(
            "pipeline_status",
            "Show Training pipeline readiness steps and the exact next command to run (GET /api/pipeline/status).",
            schema(json!({}), &[]),
        ),
        tool(
            "videos_list",
            "List imported videos from the project index (GET /api/index -> videos).",
            schema(json!({}), &[]),
        ),
        tool(
            "dataset_import",
            "Import a public dataset manifest (videos + licence metadata) via POST /api/datasets/import.",
            schema(
                json!({ "manifest_path": prop_str("Path to dataset manifest JSON file on disk") }),
                &["manifest_path"],
            ),
        ),
        tool(
            "extract_dots",
            "Start body-dot pose extraction (POST /api/jobs/extract). Set wait=true to wait until the job finishes.",
            schema(
                json!({
                    "video_id": prop_str("Optional single video ID to extract (defaults to all videos with a registered pose model)"),
                    "video_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional list of video IDs to extract" },
                    "pose_model_path": prop_str("Optional override path to local ONNX pose model"),
                    "wait": prop_bool("Wait for background job to finish", false),
                    "timeout_secs": prop_int("Maximum seconds to wait when wait=true (default 3600)")
                }),
                &[],
            ),
        ),
        tool(
            "splits_auto",
            "Automatically assign person-level train/val/test splits (POST /api/splits/auto). Respects locked test split.",
            schema(
                json!({
                    "train_ratio": { "type": "number", "description": "Optional train ratio override" },
                    "val_ratio": { "type": "number", "description": "Optional validation ratio override" },
                    "seed": { "type": "integer", "description": "Optional split seed override" }
                }),
                &[],
            ),
        ),
        tool(
            "reps_propose",
            "Find repetitions and build rep evidence task cards (grid.png, chart.png, metrics.json, task.json) via POST /api/jobs/reps. Set wait=true to wait for completion.",
            schema(
                json!({
                    "video_id": prop_str("Optional video ID to propose reps for (defaults to all videos with dot tables)"),
                    "keyframes": prop_int("Optional keyframes per card (5..=12)"),
                    "overwrite": prop_bool("Rebuild existing cards", false),
                    "wait": prop_bool("Wait for background job to finish", false),
                    "timeout_secs": prop_int("Maximum seconds to wait when wait=true (default 3600)")
                }),
                &[],
            ),
        ),
        tool(
            "reps_list",
            "List existing rep evidence task cards (GET /api/reps, optionally filtered by video_id).",
            schema(
                json!({ "video_id": prop_str("Optional video ID filter") }),
                &[],
            ),
        ),
        tool(
            "rubrics_list",
            "List all versioned exercise rubrics (GET /api/rubrics).",
            schema(json!({}), &[]),
        ),
        tool(
            "rubrics_get",
            "Get one exercise rubric by exercise_id (GET /api/rubrics/{exercise_id}).",
            schema(
                json!({ "exercise_id": prop_str("Exercise ID, e.g. squat, glute_bridge, bird_dog") }),
                &["exercise_id"],
            ),
        ),
        tool(
            "label_next_task",
            "Lease the next available rep from the label queue (GET /api/label-tasks/next). When include_images=true (default), returns the task/rubric/instructions JSON plus grid.png, chart.png (and reference.png if present) as MCP image content blocks. Returns task=null text when the queue is empty.",
            schema(
                json!({
                    "model": prop_str("Model name of this reviewer (used for lease & independent-vote tracking)"),
                    "exercise_id": prop_str("Optional filter by exercise_id"),
                    "include_images": prop_bool("Download and attach card images as MCP image blocks", true)
                }),
                &[],
            ),
        ),
        tool(
            "label_submit",
            "Submit a label answer for a leased rep to POST /api/label-tasks/{rep_id}/submit. Pass answer fields at top level (model, overall, faults, plus rubric_version/card_sha256 from task.json) or nested in `submission`.",
            schema(
                json!({
                    "rep_id": prop_str("Rep/task-card ID from label_next_task lease"),
                    "submission": { "type": "object", "description": "Optional full SubmitLabelRequest object; top-level fields override or substitute for this" },
                    "model": prop_str("Reviewer model name (must match lease model for this vote)"),
                    "overall": { "type": "string", "enum": ["good", "needs_work"], "description": "Overall rep quality" },
                    "faults": {
                        "type": "array",
                        "description": "One answer per LLM-decided rubric fault (never code faults)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "fault_id": { "type": "string" },
                                "verdict": { "type": "string", "enum": ["yes", "no", "cant_tell"] },
                                "confidence": { "type": "number" },
                                "evidence_frame": { "type": ["integer", "null"], "description": "1-based keyframe tile number (required when verdict is yes)" },
                                "reason": { "type": "string" }
                            }
                        }
                    },
                    "rubric_version": prop_str("Rubric version from task.json (defaults to current if omitted only when server fills it; pass explicitly)"),
                    "card_sha256": prop_str("Task card SHA-256 fingerprint from task.json"),
                    "actor": prop_str("Actor override (defaults to MCP client actor)"),
                    "prompt_version": prop_str("Prompt version (defaults to v1)"),
                    "boundaries_ok": prop_bool("Whether rep boundaries cleanly capture one rep", true),
                    "notes": prop_str("Optional notes")
                }),
                &["rep_id"],
            ),
        ),
        tool(
            "label_summary",
            "Get label queue counts by status bucket (GET /api/label-tasks/summary).",
            schema(json!({}), &[]),
        ),
        tool(
            "label_disputed",
            "List labels whose status is disputed (GET /api/labels?status=disputed).",
            schema(json!({}), &[]),
        ),
        tool(
            "label_resolve",
            "Resolve a disputed label with a human override (POST /api/labels/{label_id}/resolve).",
            schema(
                json!({
                    "label_id": prop_str("Label ID (lbl_...) to resolve"),
                    "overall": { "type": "string", "enum": ["good", "needs_work"], "description": "Corrected overall quality" },
                    "status": { "type": "string", "enum": ["accepted", "gold"], "description": "Target status (default accepted)" },
                    "notes": prop_str("Resolution notes"),
                    "fault_verdicts": { "type": "array", "items": { "type": "object" }, "description": "Optional explicit per-fault verdicts" }
                }),
                &["label_id", "overall"],
            ),
        ),
        tool(
            "label_calibrate",
            "Compute (and optionally apply) calibration of agent labels against expert gold labels (POST /api/label-tasks/calibrate).",
            schema(
                json!({
                    "exercise_id": prop_str("Optional exercise_id filter"),
                    "kappa_threshold": { "type": "number", "description": "Minimum Cohen's kappa for auto-labeling (default 0.60)" },
                    "min_samples": prop_int("Minimum check-half sample count (default 5)"),
                    "apply": prop_bool("Disable auto_label_enabled on failing LLM faults in rubric files", false)
                }),
                &[],
            ),
        ),
        tool(
            "train_start",
            "Start training + benchmark + ONNX bundle export (POST /api/jobs/train). Locks the test split. Set wait=true to wait for completion.",
            schema(
                json!({
                    "epochs": prop_int("Optional training epochs override"),
                    "wait": prop_bool("Wait for background job to finish", false),
                    "timeout_secs": prop_int("Maximum seconds to wait when wait=true (default 3600)")
                }),
                &[],
            ),
        ),
        tool(
            "jobs_get",
            "Get status, progress, and logs for a background job (GET /api/jobs/{job_id}).",
            schema(
                json!({ "job_id": prop_str("Job ID returned by a job-starting tool") }),
                &["job_id"],
            ),
        ),
        tool(
            "bundle_verify",
            "Verify the ONNX judging bundle on disk (GET /api/bundle/verify).",
            schema(json!({}), &[]),
        ),
        tool(
            "bundle_load",
            "Load a verified ONNX judging bundle into server memory (POST /api/bundle/load).",
            schema(
                json!({ "dir": prop_str("Optional bundle directory override") }),
                &[],
            ),
        ),
        tool(
            "benchmark_get",
            "Read the latest benchmark report (GET /api/benchmark).",
            schema(json!({}), &[]),
        ),
        tool(
            "models_catalog",
            "List curated downloadable Apache-2.0 seeing models (GET /api/models/catalog).",
            schema(json!({}), &[]),
        ),
        tool(
            "models_download",
            "Download and register an allowlisted seeing model by catalog ID (POST /api/models/download). Pass catalog_id or model_id.",
            schema(
                json!({
                    "catalog_id": prop_str("Catalog model ID, e.g. movenet_lightning or movenet_thunder"),
                    "model_id": prop_str("Alias for catalog_id"),
                    "wait": prop_bool("Wait for download job to finish", false),
                    "timeout_secs": prop_int("Maximum seconds to wait when wait=true (default 3600)")
                }),
                &[],
            ),
        ),
        tool(
            "models_use",
            "Select the active registered seeing model (PUT /api/models/active).",
            schema(
                json!({ "model_id": prop_str("Registered model ID to activate") }),
                &["model_id"],
            ),
        ),
        tool(
            "settings_get",
            "Read current workbench settings and runtime info (GET /api/settings).",
            schema(json!({}), &[]),
        ),
        tool(
            "settings_schema",
            "Get type, range, and plain-English description for every editable setting (GET /api/settings/schema).",
            schema(json!({}), &[]),
        ),
        tool(
            "settings_set",
            "Update settings via dotted keys with server-side range validation (PUT /api/settings). Supports dry_run=true to preview.",
            schema(
                json!({
                    "updates": { "type": "object", "description": "Map of dotted setting keys to values, e.g. {\"bridge.window.duration_ms\": 6000}" },
                    "pairs": { "type": "object", "description": "Alias for updates object" },
                    "key": prop_str("Single dotted setting key (alternative to updates)"),
                    "value": { "description": "Value for single 'key' form (any JSON value)" },
                    "dry_run": prop_bool("Preview changes without saving", false)
                }),
                &[],
            ),
        ),
        tool(
            "agent_log",
            "Read recent agent audit log entries (GET /api/agent-log?limit=N).",
            schema(
                json!({ "limit": prop_int("Maximum number of recent entries to return (default 200, max 2000)") }),
                &[],
            ),
        ),
    ]
}

fn pretty_text(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|e| format!("{{\"error\":\"serialize failed: {e}\"}}"))
}

fn result_from_parts(content: Vec<Value>, is_error: bool) -> Value {
    json!({ "content": content, "isError": is_error })
}

fn text_block(text: impl Into<String>) -> Value {
    json!({ "type": "text", "text": text.into() })
}

fn ok_json(v: &Value) -> Value {
    result_from_parts(vec![text_block(pretty_text(v))], false)
}

fn err_json(e: &ClientError) -> Value {
    result_from_parts(vec![text_block(pretty_text(&e.to_json()))], true)
}

fn fail_msg(msg: impl Into<String>) -> Value {
    let m = msg.into();
    result_from_parts(
        vec![text_block(pretty_text(&json!({ "error": m, "status": Value::Null })))],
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

fn start_or_wait_job(
    client: &MotionsClient,
    started: Result<Value, ClientError>,
    wait: bool,
    timeout_secs: u64,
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
    let start = Instant::now();
    let timeout = Duration::from_secs(timeout_secs);
    let path = format!("/api/jobs/{}", encode_path_segment(job_id));
    loop {
        match client.get(&path) {
            Ok(job) => match job.get("status").and_then(Value::as_str).unwrap_or("") {
                "succeeded" => return ok_json(&job),
                "failed" => return result_from_parts(vec![text_block(pretty_text(&job))], true),
                _ => {}
            },
            Err(e) => return err_json(&e),
        }
        if start.elapsed() >= timeout {
            return fail_msg(format!(
                "timed out waiting for job {job_id} after {timeout_secs} seconds"
            ));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn timeout_arg(args: &Value) -> u64 {
    args.get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(3600)
}

fn label_next_task_tool(client: &MotionsClient, args: &Value) -> Value {
    let mut query: Vec<(&str, &str)> = Vec::new();
    let model = non_empty_str(args, "model");
    let exercise_id = non_empty_str(args, "exercise_id");
    if let Some(m) = model {
        query.push(("model", m));
    }
    if let Some(e) = exercise_id {
        query.push(("exercise_id", e));
    }
    let resp = match client.get_with_query("/api/label-tasks/next", &query) {
        Ok(r) => r,
        Err(e) => return err_json(&e),
    };

    let task = resp.get("task").cloned().unwrap_or(Value::Null);
    if task.is_null() {
        // Spec: if task is null, return a text content block with the JSON.
        return ok_json(&resp);
    }

    let rep_id = task
        .get("rep_id")
        .and_then(Value::as_str)
        .or_else(|| resp.pointer("/lease/rep_id").and_then(Value::as_str))
        .unwrap_or("");
    let include_images = args
        .get("include_images")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let rubric = match task.get("rubric").filter(|r| !r.is_null()) {
        Some(r) => r.clone(),
        None => {
            if let Some(ex) = task
                .get("exercise_id")
                .and_then(Value::as_str)
                .or(exercise_id)
            {
                client
                    .get(&format!("/api/rubrics/{}", encode_path_segment(ex)))
                    .unwrap_or(Value::Null)
            } else {
                Value::Null
            }
        }
    };

    let instructions = format!(
        "You are reviewing one repetition task card ({rep_id}). Inspect the attached images in order:\n\
         1) grid.png — numbered keyframe tiles (cite tile number as evidence_frame)\n\
         2) chart.png — joint angle curves with keyframe tiles marked\n\
         3) reference.png (if attached) — good-rep reference grid for comparison.\n\
         Rules:\n\
         - Judge ONLY the LLM-decided faults listed in rubric.llm_faults_to_answer (or faults with decided_by='llm' and auto_label_enabled=true). NEVER include code-decided faults in `faults`.\n\
         - For every LLM fault return an object {{\"fault_id\", \"verdict\" ('yes'|'no'|'cant_tell'), \"confidence\" (0..1), \"evidence_frame\" (1-based tile integer, REQUIRED when verdict='yes'), \"reason\" (specific visual reason, >=5 characters)}}.\n\
         - Use 'cant_tell' when camera view, occlusion, cropping, or lighting prevents a reliable judgment — never guess.\n\
         - `overall` must be 'good' or 'needs_work' and must be 'needs_work' if any rubric.code_faults entry has verdict 'yes' (avoids code contradiction).\n\
         - Submit via tool `label_submit` with rep_id=\"{rep_id}\", model (match the lease model), actor=\"{lease_actor}\", rubric_version, card_sha256 (from task), overall, and faults.",
        lease_actor = resp
            .pointer("/lease/actor")
            .and_then(Value::as_str)
            .unwrap_or(client.actor()),
    );

    let text_payload = json!({
        "task": task,
        "lease": resp.get("lease").cloned().unwrap_or(Value::Null),
        "rubric": rubric,
        "votes_so_far": resp.get("votes_so_far").cloned().unwrap_or(Value::Null),
        "votes_needed": resp.get("votes_needed").cloned().unwrap_or(Value::Null),
        "files_urls": resp.get("files_urls").cloned().unwrap_or(Value::Null),
        "instructions": instructions,
    });

    if !include_images {
        return ok_json(&text_payload);
    }

    if rep_id.is_empty() {
        return fail_msg("label task response did not include a rep_id for downloading card files");
    }
    let base = format!("/api/label-tasks/{}/files", encode_path_segment(rep_id));
    let file_url = |key: &str, fname: &str| -> String {
        resp.pointer(&format!("/files_urls/{key}"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{base}/{fname}"))
    };

    let grid_bytes = match client.get_bytes(&file_url("grid", "grid.png")) {
        Ok(b) => b,
        Err(e) => {
            return result_from_parts(
                vec![text_block(format!(
                    "Downloaded label task metadata but failed to fetch grid.png for {rep_id}: {}",
                    pretty_text(&e.to_json())
                ))],
                true,
            );
        }
    };
    let chart_bytes = match client.get_bytes(&file_url("chart", "chart.png")) {
        Ok(b) => b,
        Err(e) => {
            return result_from_parts(
                vec![text_block(format!(
                    "Downloaded label task metadata but failed to fetch chart.png for {rep_id}: {}",
                    pretty_text(&e.to_json())
                ))],
                true,
            );
        }
    };

    let image_block = |bytes: &[u8]| -> Value {
        json!({
            "type": "image",
            "data": STANDARD.encode(bytes),
            "mimeType": "image/png",
        })
    };

    let mut content = vec![text_block(pretty_text(&text_payload)), image_block(&grid_bytes), image_block(&chart_bytes)];
    // reference.png is optional: include when present on server.
    if let Ok(ref_bytes) = client.get_bytes(&file_url("reference", "reference.png")) {
        content.push(image_block(&ref_bytes));
    }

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
    let current = match client.get("/api/settings") {
        Ok(v) => v.get("settings").cloned().unwrap_or(Value::Null),
        Err(e) => return err_json(&e),
    };
    let mut updated = current;

    let mut updates: Vec<(String, Value)> = Vec::new();
    for key in ["updates", "pairs"] {
        if let Some(obj) = args.get(key).and_then(Value::as_object) {
            for (k, v) in obj {
                updates.push((k.clone(), v.clone()));
            }
        }
    }
    if let Some(k) = non_empty_str(args, "key") {
        updates.push((k.to_string(), args.get("value").cloned().unwrap_or(Value::Null)));
    }
    if updates.is_empty() {
        return fail_msg(
            "settings_set requires 'updates' (object of dotted_key -> value), 'pairs', or 'key' + 'value'",
        );
    }

    for (k, v) in updates {
        if let Err(err) = set_dotted_key(&mut updated, &k, v) {
            return fail_msg(err.to_string());
        }
    }
    let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let query: &[(&str, &str)] = if dry_run { &[("dry_run", "true")] } else { &[] };
    from_api(client.put_with_query("/api/settings", query, &updated))
}

fn dispatch_tool(client: &MotionsClient, name: &str, args: &Value) -> Result<Value, String> {
    let out = match name {
        "pipeline_status" => from_api(client.get("/api/pipeline/status")),
        "videos_list" => match client.get("/api/index") {
            Ok(index) => ok_json(&index.get("videos").cloned().unwrap_or(Value::Array(vec![]))),
            Err(e) => err_json(&e),
        },
        "dataset_import" => {
            let Some(path) = non_empty_str(args, "manifest_path").or_else(|| non_empty_str(args, "manifest")) else {
                return Ok(fail_msg("dataset_import requires 'manifest_path'"));
            };
            from_api(client.post("/api/datasets/import", &json!({ "manifest_path": path })))
        }
        "extract_dots" => {
            let mut body = Map::new();
            if let Some(ids) = args.get("video_ids").and_then(Value::as_array).filter(|a| !a.is_empty()) {
                body.insert("video_ids".to_string(), Value::Array(ids.clone()));
            } else if let Some(vid) = non_empty_str(args, "video_id") {
                body.insert("video_ids".to_string(), json!([vid]));
            } else {
                body.insert("video_ids".to_string(), json!([]));
            }
            if let Some(p) = non_empty_str(args, "pose_model_path") {
                body.insert("pose_model_path".to_string(), json!(p));
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/extract", &Value::Object(body)),
                wait,
                timeout_arg(args),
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
            )
        }
        "reps_list" => {
            let query_val = non_empty_str(args, "video_id");
            let query: &[(&str, &str)] = match query_val {
                Some(v) => &[("video_id", v)],
                None => &[],
            };
            from_api(client.get_with_query("/api/reps", query))
        }
        "rubrics_list" => from_api(client.get("/api/rubrics")),
        "rubrics_get" => {
            let Some(ex) = non_empty_str(args, "exercise_id") else {
                return Ok(fail_msg("rubrics_get requires 'exercise_id'"));
            };
            from_api(client.get(&format!("/api/rubrics/{}", encode_path_segment(ex))))
        }
        "label_next_task" => label_next_task_tool(client, args),
        "label_submit" => label_submit_tool(client, args),
        "label_summary" => from_api(client.get("/api/label-tasks/summary")),
        "label_disputed" => {
            let query = match non_empty_str(args, "exercise_id") {
                Some(ex) => vec![("status", "disputed"), ("exercise_id", ex)],
                None => vec![("status", "disputed")],
            };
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
                for k in ["status", "notes", "fault_verdicts"] {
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
        "train_start" => {
            let mut body = Map::new();
            if let Some(e) = args.get("epochs").filter(|v| !v.is_null()) {
                body.insert("epochs".to_string(), e.clone());
            }
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            start_or_wait_job(
                client,
                client.post("/api/jobs/train", &Value::Object(body)),
                wait,
                timeout_arg(args),
            )
        }
        "jobs_get" => {
            let Some(id) = non_empty_str(args, "job_id") else {
                return Ok(fail_msg("jobs_get requires 'job_id'"));
            };
            from_api(client.get(&format!("/api/jobs/{}", encode_path_segment(id))))
        }
        "bundle_verify" => from_api(client.get("/api/bundle/verify")),
        "bundle_load" => {
            let body = match non_empty_str(args, "dir") {
                Some(d) => json!({ "dir": d }),
                None => json!({}),
            };
            from_api(client.post("/api/bundle/load", &body))
        }
        "benchmark_get" => from_api(client.get("/api/benchmark")),
        "models_catalog" => from_api(client.get("/api/models/catalog")),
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
            )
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
        "agent_log" => {
            let limit_str = args.get("limit").and_then(Value::as_u64).map(|n| n.to_string());
            let query: &[(&str, &str)] = match limit_str.as_deref() {
                Some(s) => &[("limit", s)],
                None => &[],
            };
            from_api(client.get_with_query("/api/agent-log", query))
        }
        other => {
            return Err(format!("Unknown MCP tool '{other}'"));
        }
    };
    Ok(out)
}

fn handle_request(client: &MotionsClient, method: &str, params: &Value) -> Result<Value, (i64, String)> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": MCP_SERVER_NAME,
                "version": env!("CARGO_PKG_VERSION"),
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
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
            let args = params
                .get("arguments")
                .filter(|v| v.is_object())
                .unwrap_or(&empty);
            dispatch_tool(client, name, args).map_err(|msg| (-32602, msg))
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

fn process_message(client: &MotionsClient, msg: &Value) -> Option<Value> {
    if !msg.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: expected JSON-RPC object" }
        }));
    }
    // Notifications (no `id` member) never receive a response.
    let id = msg.get("id").cloned()?;
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    Some(match handle_request(client, method, &params) {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        }),
    })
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
                if let Some(resp) = process_message(client, &val) {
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
    fn tool_list_has_all_27_tools_with_valid_schemas() {
        let tools = tool_definitions();
        assert_eq!(tools.len(), 27);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        for expected in [
            "pipeline_status",
            "videos_list",
            "dataset_import",
            "extract_dots",
            "splits_auto",
            "reps_propose",
            "reps_list",
            "rubrics_list",
            "rubrics_get",
            "label_next_task",
            "label_submit",
            "label_summary",
            "label_disputed",
            "label_resolve",
            "label_calibrate",
            "train_start",
            "jobs_get",
            "bundle_verify",
            "bundle_load",
            "benchmark_get",
            "models_catalog",
            "models_download",
            "models_use",
            "settings_get",
            "settings_schema",
            "settings_set",
            "agent_log",
        ] {
            assert!(names.contains(&expected), "missing MCP tool '{expected}'");
        }
        for t in &tools {
            assert!(t["description"].as_str().is_some_and(|d| d.len() > 15));
            assert_eq!(t["inputSchema"]["type"], json!("object"));
        }
    }

    #[test]
    fn protocol_handshake_ping_notifications_and_errors_over_memory_transport() {
        let client = MotionsClient::new("http://127.0.0.1:9", "agent:mcp");
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"0\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"no/such/method\"}\n",
            "not valid json\n"
        );
        let mut out = Vec::new();
        run_mcp_stdio(Cursor::new(input.as_bytes()), &mut out, &client).expect("mcp loop runs");
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 5, "notification & blank produce no output: {text}");
        assert_eq!(lines[0]["result"]["protocolVersion"], json!("2024-11-05"));
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], json!("motions-mcp"));
        assert_eq!(
            lines[0]["result"]["serverInfo"]["version"],
            json!(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(lines[0]["result"]["capabilities"]["tools"], json!({}));
        assert_eq!(lines[1], json!({ "jsonrpc": "2.0", "id": 2, "result": {} }));
        assert_eq!(lines[2]["result"]["tools"].as_array().unwrap().len(), 27);
        assert_eq!(lines[3]["error"]["code"], json!(-32601));
        assert_eq!(lines[4]["error"]["code"], json!(-32700));
    }
}
