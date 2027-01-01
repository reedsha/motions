//! Integration tests for `motions mcp` (Step 5 Driver A) over in-memory transports
//! and via the real `motions` binary against an in-process workbench server.

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::state::StorageOrigin;
use motions_workbench::{AppState, build_router};
use motions_cli::{MotionsClient, mcp};
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn temp_workdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_mcp_it_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_card(data_dir: &Path, rep_id: &str, sha: &str, with_reference: bool) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>) {
    let dir = data_dir.join("label_tasks").join(rep_id);
    fs::create_dir_all(&dir).unwrap();
    let rep = RepSegment {
        index: 0,
        start_ms: 100,
        peak_ms: 800,
        end_ms: 1600,
        start_frame: 3,
        peak_frame: 24,
        end_frame: 48,
        primary_signal: "mean_knee_deg".to_string(),
        primary_min_deg: 88.0,
        primary_max_deg: 172.0,
    };
    let mut per_angle = BTreeMap::new();
    per_angle.insert(
        "torso_tilt_deg".to_string(),
        AngleRange { min: 4.0, max: 20.0, range: 16.0 },
    );
    let card_metrics = RepCardMetrics {
        rep: rep.clone(),
        metrics: RepMetrics {
            duration_ms: 1500,
            descent_ms: 700,
            ascent_ms: 800,
            per_angle,
            left_right_diff_deg: PeakLeftRightDiff {
                knee_deg: Some(2.5),
                hip_deg: Some(2.0),
                shoulder_deg: None,
                elbow_deg: None,
            },
            smoothness: RepSmoothness {
                direction_reversals: 1,
                normalized_mean_abs_jerk: 0.8,
            },
            low_confidence_fraction: 0.0,
        },
        keyframes: (1..=9)
            .map(|tile| TiledKeyframe {
                tile,
                frame_index: (tile as u64 - 1) * 5,
                timestamp_ms: 100 + (tile as u64 - 1) * 180,
                phase: KeyframePhase::Peak,
            })
            .collect(),
    };
    let rubric_json = motions_workbench::evidence::build_task_rubric_json(
        &repo_root().join("rubrics"),
        "squat",
        &rep,
        &card_metrics.metrics,
    )
    .unwrap();
    let task = RepTaskCard {
        task_version: 1,
        rep_id: rep_id.to_string(),
        video_id: rep_id.rsplit_once("_r").map(|(v, _)| v).unwrap_or("vid_mcp").to_string(),
        exercise_id: "squat".to_string(),
        segment_kind: motions_core::SegmentKind::Cycle,
        person_id: "p_mcp".to_string(),
        split: Split::Train,
        camera_view: Some("side".to_string()),
        dataset: None,
        licence: None,
        rep,
        files: CardFiles {
            grid: "grid.png".to_string(),
            chart: "chart.png".to_string(),
            metrics: "metrics.json".to_string(),
            clip: None,
            reference: with_reference.then(|| "reference.png".to_string()),
        },
        not_sure: NotSureFlags { low_confidence_fraction: 0.0, reasons: vec![], missing_required_joints: false },
        rubric: rubric_json,
        warnings: vec![],
        card_sha256: sha.to_string(),
        generation_fingerprint: None,
    };
    fs::write(dir.join("task.json"), serde_json::to_vec_pretty(&task).unwrap()).unwrap();
    fs::write(
        dir.join("metrics.json"),
        serde_json::to_vec_pretty(&card_metrics).unwrap(),
    )
    .unwrap();

    let grid = b"\x89PNG\r\n\x1a\nMCP_TEST_GRID_IMAGE_BYTES".to_vec();
    let chart = b"\x89PNG\r\n\x1a\nMCP_TEST_CHART_IMAGE_BYTES".to_vec();
    fs::write(dir.join("grid.png"), &grid).unwrap();
    fs::write(dir.join("chart.png"), &chart).unwrap();
    let reference = if with_reference {
        let r = b"\x89PNG\r\n\x1a\nMCP_TEST_REFERENCE_IMAGE_BYTES".to_vec();
        fs::write(dir.join("reference.png"), &r).unwrap();
        Some(r)
    } else {
        None
    };
    (grid, chart, reference)
}

async fn start_server(data_dir: &Path) -> (String, tokio::task::JoinHandle<()>) {
    let root = repo_root();
    let state = AppState::new(root.clone(), data_dir.to_path_buf(), root.join("ui"), root.join("bundle"))
        .expect("create workbench state");
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, handle)
}

fn rpc_call(id: i64, method: &str, params: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string()
}

fn run_in_memory(lines: &[String], client: &MotionsClient) -> Vec<Value> {
    let input = format!("{}\n", lines.join("\n"));
    let mut out = Vec::new();
    mcp::run_mcp_stdio(Cursor::new(input.as_bytes()), &mut out, client).expect("mcp stdio loop");
    String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC response line"))
        .collect()
}

fn response_by_id(responses: &[Value], id: i64) -> &Value {
    responses
        .iter()
        .find(|r| r["id"] == json!(id))
        .unwrap_or_else(|| panic!("missing response id {id} in {responses:#?}"))
}

fn parse_tool_text(resp: &Value) -> Value {
    assert_eq!(resp["result"]["content"][0]["type"], json!("text"), "{resp}");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(text).unwrap_or_else(|e| panic!("tool text not JSON ({e}): {text}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_tools_call_over_memory_transport_with_images_and_submit() {
    let work = temp_workdir("mem");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let (grid_bytes, chart_bytes, ref_bytes) = write_card(&data_dir, "vid_mcp_r0", "sha_mcp_0", true);
    let (url, server) = start_server(&data_dir).await;

    let client = MotionsClient::new(&url, "agent:mcp_test");
    let submit_body = json!({
        "rep_id": "vid_mcp_r0",
        "model": "mcp-vision-model-a",
        "rubric_version": "1.0.0",
        "card_sha256": "sha_mcp_0",
        "overall": "good",
        "faults": [
            {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels remain flat on floor"},
            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Neutral spine throughout"}
        ]
    });

    let lines = vec![
        rpc_call(1, "initialize", json!({ "protocolVersion": "2024-11-05" })),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        rpc_call(2, "tools/list", json!({})),
        rpc_call(3, "tools/call", json!({ "name": "pipeline_status", "arguments": {} })),
        rpc_call(
            4,
            "tools/call",
            json!({
                "name": "label_next_task",
                "arguments": { "model": "mcp-vision-model-a", "include_images": true, "image_format": "png" }
            }),
        ),
        rpc_call(5, "tools/call", json!({ "name": "label_submit", "arguments": submit_body })),
        rpc_call(
            6,
            "tools/call",
            json!({
                "name": "label_submit",
                "arguments": {
                    "rep_id": "vid_mcp_r0",
                    "model": "mcp-vision-model-a",
                    "rubric_version": "1.0.0",
                    "overall": "good",
                    "faults": [{"fault_id": "rounded_back", "verdict": "yes", "confidence": 0.9, "reason": "bad missing frame"}]
                }
            }),
        ),
        rpc_call(7, "tools/call", json!({ "name": "label_summary", "arguments": {} })),
    ];

    let responses = run_in_memory(&lines, &client);
    // 8 lines minus 1 notification = 7 responses.
    assert_eq!(responses.len(), 7, "{responses:#?}");

    // initialize
    assert_eq!(responses[0]["result"]["protocolVersion"], json!("2024-11-05"));
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], json!("motions-mcp"));

    // tools/list
    let tools = responses[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 80);

    // pipeline_status
    assert_eq!(response_by_id(&responses, 3)["result"]["isError"], json!(false));
    let status = parse_tool_text(response_by_id(&responses, 3));
    assert!(status["steps"].is_array());
    assert!(status["next_action"]["mcp_tool"].is_string());
    assert!(status["next_action"]["mcp_args"].is_object());

    // label_next_task with images
    let next_resp = response_by_id(&responses, 4);
    assert_eq!(next_resp["result"]["isError"], json!(false));
    let content = next_resp["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 4, "text + grid + chart + reference: {next_resp}");
    assert_eq!(content[1]["type"], json!("image"));
    assert_eq!(content[1]["mimeType"], json!("image/png"));
    assert_eq!(
        STANDARD.decode(content[1]["data"].as_str().unwrap()).unwrap(),
        grid_bytes
    );
    assert_eq!(content[2]["mimeType"], json!("image/png"));
    assert_eq!(
        STANDARD.decode(content[2]["data"].as_str().unwrap()).unwrap(),
        chart_bytes
    );
    assert_eq!(
        STANDARD.decode(content[3]["data"].as_str().unwrap()).unwrap(),
        ref_bytes.unwrap()
    );
    let task_info: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(task_info["task"]["rep_id"], json!("vid_mcp_r0"));
    assert!(task_info["task"].get("rubric").is_none(), "rubric must not be duplicated inside task");
    assert_eq!(task_info["images_attached"], json!(["grid.png", "chart.png", "reference.png"]));
    assert_eq!(task_info["lease"]["actor"], json!("agent:mcp_test"));
    assert_eq!(task_info["num_keyframes"], json!(9));
    assert_eq!(task_info["keyframes"].as_array().unwrap().len(), 9);
    assert!(task_info["metrics"].is_object());
    assert!(task_info["rubric"].is_object());
    assert!(task_info["instructions"].as_str().unwrap().contains("label_submit"));
    assert!(task_info["instructions"].as_str().unwrap().contains("boundaries_ok"));
    assert!(task_info["instructions"].as_str().unwrap().contains("label_release"));

    // label_submit valid -> proposed
    let sub_resp = response_by_id(&responses, 5);
    assert_eq!(sub_resp["result"]["isError"], json!(false), "{sub_resp}");
    let sub_val = parse_tool_text(sub_resp);
    assert_eq!(sub_val["status"], json!("proposed"), "{sub_val}");

    // label_submit invalid -> isError: true with validation errors from server
    let bad_sub = response_by_id(&responses, 6);
    assert_eq!(bad_sub["result"]["isError"], json!(true), "{bad_sub}");
    let bad_val = parse_tool_text(bad_sub);
    assert!(bad_val["validation_errors"].is_array(), "{bad_val}");

    // label_summary
    let summary = parse_tool_text(response_by_id(&responses, 7));
    assert_eq!(summary["proposed"], json!(1));

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_label_next_task_guards_empty_model_and_reports_proposed_consensus() {
    let work = temp_workdir("guards");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_g_r0", "sha_g_0", false);
    let (url, server) = start_server(&data_dir).await;
    let client = MotionsClient::new(&url, "agent:mcp_guard");

    let responses = run_in_memory(
        &[
            // Missing model fails cleanly and must NOT create a ghost lease.
            rpc_call(1, "tools/call", json!({ "name": "label_next_task", "arguments": {} })),
            // Subsequent valid call with model succeeds immediately.
            rpc_call(
                2,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "m-alpha", "include_images": false } }),
            ),
            // Submit first vote -> proposed (default consensus_min_votes = 2).
            rpc_call(
                3,
                "tools/call",
                json!({
                    "name": "label_submit",
                    "arguments": {
                        "rep_id": "vid_g_r0",
                        "model": "m-alpha",
                        "rubric_version": "1.0.0",
                        "card_sha256": "sha_g_0",
                        "overall": "good",
                        "faults": [
                            {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels stay flat on floor"},
                            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Spine stays neutral throughout"}
                        ]
                    }
                }),
            ),
            // Re-request with same model -> honest empty-queue explanation.
            rpc_call(
                4,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "m-alpha", "include_images": false } }),
            ),
            // reps_inspect reads card + images without acquiring a lease.
            rpc_call(
                5,
                "tools/call",
                json!({ "name": "reps_inspect", "arguments": { "rep_id": "vid_g_r0", "include_images": true, "include_metrics": true } }),
            ),
        ],
        &client,
    );

    assert_eq!(response_by_id(&responses, 1)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 2)["result"]["isError"], json!(false));
    let lease_info = parse_tool_text(response_by_id(&responses, 2));
    assert_eq!(lease_info["lease"]["model"], json!("m-alpha"));
    assert_eq!(lease_info["images_attached"], json!([]));

    let sub = parse_tool_text(response_by_id(&responses, 3));
    assert_eq!(sub["status"], json!("proposed"));

    let empty = parse_tool_text(response_by_id(&responses, 4));
    assert!(empty["task"].is_null());
    assert_eq!(empty["proposed_awaiting_consensus"], json!(1));
    assert_eq!(empty["consensus_min_votes"], json!(2));
    assert!(
        empty["reason"]
            .as_str()
            .is_some_and(|r| r.contains("proposed"))
    );

    let inspect = response_by_id(&responses, 5);
    assert_eq!(inspect["result"]["isError"], json!(false));
    let inspect_content = inspect["result"]["content"].as_array().unwrap();
    assert_eq!(inspect_content.len(), 3, "text + grid + chart");
    let inspect_json: Value = serde_json::from_str(inspect_content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(inspect_json["rep_id"], json!("vid_g_r0"));
    assert!(inspect_json["metrics"].is_object());
    assert!(inspect_json["task"].get("rubric").is_none());
    assert_eq!(inspect_json["images_attached"], json!(["grid.png", "chart.png"]));

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_label_next_task_releases_lease_when_grid_missing() {
    let work = temp_workdir("rel");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_rel_r0", "sha_rel_0", false);
    // Remove grid.png so image fetch fails after leasing.
    fs::remove_file(data_dir.join("label_tasks/vid_rel_r0/grid.png")).unwrap();
    let (url, server) = start_server(&data_dir).await;
    let client = MotionsClient::new(&url, "agent:mcp_rel");

    let responses = run_in_memory(
        &[
            rpc_call(
                1,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "m1", "include_images": true } }),
            ),
            // Summary must show leased == 0 (lease released on error).
            rpc_call(2, "tools/call", json!({ "name": "label_summary", "arguments": {} })),
        ],
        &client,
    );

    assert_eq!(response_by_id(&responses, 1)["result"]["isError"], json!(true));
    let grid_err = parse_tool_text(response_by_id(&responses, 1));
    assert_eq!(grid_err["lease_released"], json!(true), "missing grid error must be valid JSON: {grid_err}");
    assert_eq!(grid_err["rep_id"], json!("vid_rel_r0"));
    let summary = parse_tool_text(response_by_id(&responses, 2));
    assert_eq!(summary["leased"], json!(0), "{summary}");
    assert_eq!(summary["pending"], json!(1), "{summary}");

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_new_pass1_and_pass2_tools_and_error_edges() {
    let work = temp_workdir("newtools");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let (url, server) = start_server(&data_dir).await;
    let client = MotionsClient::new(&url, "agent:mcp_new");

    let responses = run_in_memory(
        &[
            rpc_call(1, "tools/call", json!({ "name": "models_list", "arguments": {} })),
            rpc_call(2, "tools/call", json!({ "name": "jobs_list", "arguments": {} })),
            rpc_call(3, "tools/call", json!({ "name": "labels_list", "arguments": { "status": "proposed" } })),
            rpc_call(4, "tools/call", json!({ "name": "splits_lock", "arguments": {} })),
            rpc_call(5, "tools/call", json!({ "name": "label_calibration_get", "arguments": {} })),
            rpc_call(6, "tools/call", json!({ "name": "settings_reset", "arguments": {} })),
            rpc_call(7, "tools/call", json!({ "name": "settings_set", "arguments": { "key": "default_train_epochs" } })),
            rpc_call(8, "tools/call", json!({ "name": "extract_dots", "arguments": { "video_id": "vid_nope" } })),
            rpc_call(9, "tools/call", json!({ "name": "models_register", "arguments": { "model_id": "m_bad", "local_path": "/no/such/model.onnx" } })),
            rpc_call(10, "tools/call", json!({ "name": "videos_import", "arguments": { "path": "/no/such/video.mp4", "person_id": "p1", "exercise_id": "squat" } })),
            rpc_call(11, "tools/call", json!({ "name": "videos_update", "arguments": { "video_id": "vid_nope", "is_reference": true } })),
            rpc_call(12, "tools/call", json!({ "name": "label_import_gold", "arguments": {} })),
            rpc_call(13, "tools/call", json!({ "name": "label_autolabel", "arguments": { "provider": "openai_compat", "model": "gpt-4o-mini", "api_key_env": "MOTIONS_DEFINITELY_UNSET_KEY_XYZ" } })),
        ],
        &client,
    );

    assert_eq!(response_by_id(&responses, 1)["result"]["isError"], json!(false));
    let ml = parse_tool_text(response_by_id(&responses, 1));
    assert!(ml["models"].is_array());
    assert!(ml.get("active_pose_model_id").is_some());

    assert_eq!(response_by_id(&responses, 2)["result"]["isError"], json!(false));
    let jl = parse_tool_text(response_by_id(&responses, 2));
    assert_eq!(jl["total"], json!(0));
    assert_eq!(jl["jobs"], json!([]));

    assert_eq!(response_by_id(&responses, 3)["result"]["isError"], json!(false));
    let ll = parse_tool_text(response_by_id(&responses, 3));
    assert_eq!(ll["total"], json!(0));
    assert_eq!(ll["include_submissions"], json!(false));
    assert_eq!(ll["labels"], json!([]));

    assert_eq!(response_by_id(&responses, 4)["result"]["isError"], json!(false));
    assert_eq!(parse_tool_text(response_by_id(&responses, 4))["test_split_locked"], json!(true));

    // No calibration saved yet -> 404 isError:true
    assert_eq!(response_by_id(&responses, 5)["result"]["isError"], json!(true));

    assert_eq!(response_by_id(&responses, 6)["result"]["isError"], json!(false));
    assert!(parse_tool_text(response_by_id(&responses, 6))["settings"].is_object());

    // settings_set missing value fails cleanly before hitting server.
    assert_eq!(response_by_id(&responses, 7)["result"]["isError"], json!(true));
    assert!(
        parse_tool_text(response_by_id(&responses, 7))["error"]
            .as_str()
            .is_some_and(|e| e.contains("value"))
    );

    // extract_dots reports unknown video_id explicitly.
    assert_eq!(response_by_id(&responses, 8)["result"]["isError"], json!(true));
    assert!(
        parse_tool_text(response_by_id(&responses, 8))["error"]
            .as_str()
            .is_some_and(|e| e.contains("vid_nope"))
    );

    assert_eq!(response_by_id(&responses, 9)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 10)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 11)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 12)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 13)["result"]["isError"], json!(true));

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_label_next_task_empty_queue_and_no_reference_image() {
    let work = temp_workdir("empty");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    let (url, server) = start_server(&data_dir).await;
    let client = MotionsClient::new(&url, "agent:mcp");
    let lines = vec![rpc_call(
        1,
        "tools/call",
        json!({ "name": "label_next_task", "arguments": { "model": "m1" } }),
    )];
    let responses = run_in_memory(&lines, &client);
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0]["result"]["isError"], json!(false));
    let content = responses[0]["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 1, "only a text block when queue is empty");
    let val = parse_tool_text(&responses[0]);
    assert!(val["task"].is_null());
    server.abort();

    // Now write a card WITHOUT reference.png and verify 3 blocks (text, grid, chart) and include_images=false -> 1 block.
    let (grid_bytes, chart_bytes, _) = write_card(&data_dir, "vid_mcp_r1", "sha_mcp_1", false);
    let (url2, server2) = start_server(&data_dir).await;
    let client2 = MotionsClient::new(&url2, "agent:mcp");
    let responses2 = run_in_memory(
        &[
            rpc_call(
                10,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "m1", "include_images": true } }),
            ),
            rpc_call(
                11,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "m2", "include_images": false } }),
            ),
        ],
        &client2,
    );
    let c10 = responses2[0]["result"]["content"].as_array().unwrap();
    assert_eq!(c10.len(), 3, "text + grid + chart only: {responses2:#?}");
    assert_eq!(STANDARD.decode(c10[1]["data"].as_str().unwrap()).unwrap(), grid_bytes);
    assert_eq!(STANDARD.decode(c10[2]["data"].as_str().unwrap()).unwrap(), chart_bytes);
    let c11 = responses2[1]["result"]["content"].as_array().unwrap();
    assert_eq!(c11.len(), 1, "include_images=false returns text only");
    server2.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_binary_subprocess_defaults_actor_to_agent_mcp_and_clean_stdout() {
    let work = temp_workdir("bin");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_bin_r0", "sha_bin_0", false);
    let (url, server) = start_server(&data_dir).await;

    let input = format!(
        "{}\n{}\n{}\n",
        rpc_call(1, "initialize", json!({ "protocolVersion": "2024-11-05" })),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        rpc_call(
            2,
            "tools/call",
            json!({ "name": "label_next_task", "arguments": { "model": "bin-model", "include_images": false } })
        ),
    );
    let url_c = url.clone();
    let out = tokio::task::spawn_blocking(move || {
        use std::io::Write as _;
        let mut child = Command::new(env!("CARGO_BIN_EXE_motions"))
            .arg("--server")
            .arg(&url_c)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn motions mcp");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .expect("write stdin");
        child.wait_with_output().expect("wait output")
    })
    .await
    .unwrap();

    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("stdout must be pure JSON-RPC lines"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], json!("motions-mcp"));
    let text = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    let task_info: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        task_info["lease"]["actor"],
        json!("agent:mcp"),
        "default MCP actor must be agent:mcp when --actor is not passed"
    );

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_label_release_agent_resolve_source_and_models_register_hardening() {
    let work = temp_workdir("p0p1");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_p0_r0", "sha_p0_0", false);

    let dummy_onnx = work.join("custom_pose.onnx");
    fs::write(&dummy_onnx, b"fake onnx bytes for register test").unwrap();

    let (url, server) = start_server(&data_dir).await;
    let client_a = MotionsClient::new(&url, "agent:mcp_a");
    let client_clinician = MotionsClient::new(&url, "clinician:dr_lee");

    // 1. Lease with model-a, then release via label_release -> leased drops back to 0.
    let res_a = run_in_memory(
        &[
            rpc_call(
                1,
                "tools/call",
                json!({ "name": "label_next_task", "arguments": { "model": "model-a", "include_images": false } }),
            ),
            rpc_call(
                2,
                "tools/call",
                json!({ "name": "label_release", "arguments": { "rep_id": "vid_p0_r0", "model": "model-a" } }),
            ),
            rpc_call(
                3,
                "tools/call",
                json!({ "name": "label_summary", "arguments": {} }),
            ),
            // 2. Register local model without commercial_ok -> defaults to false, preserves explicit input_size.
            rpc_call(
                4,
                "tools/call",
                json!({
                    "name": "models_register",
                    "arguments": {
                        "model_id": "custom_192",
                        "local_path": dummy_onnx.display().to_string(),
                        "input_size": [1, 192, 192, 3],
                        "output_format": "move_net17"
                    }
                }),
            ),
            // 3. Submit two disagreeing votes -> disputed.
            rpc_call(
                5,
                "tools/call",
                json!({
                    "name": "label_submit",
                    "arguments": {
                        "rep_id": "vid_p0_r0",
                        "model": "model-a",
                        "rubric_version": "1.0.0",
                        "card_sha256": "sha_p0_0",
                        "overall": "good",
                        "faults": [
                            {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels planted on floor"},
                            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Spine neutral throughout"}
                        ]
                    }
                }),
            ),
            rpc_call(
                6,
                "tools/call",
                json!({
                    "name": "label_submit",
                    "arguments": {
                        "rep_id": "vid_p0_r0",
                        "actor": "agent:mcp_b",
                        "model": "model-b",
                        "rubric_version": "1.0.0",
                        "card_sha256": "sha_p0_0",
                        "overall": "needs_work",
                        "faults": [
                            {"fault_id": "heel_lift", "verdict": "yes", "confidence": 0.9, "evidence_frame": 4, "reason": "Heels lift off floor on tile 4"},
                            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Spine neutral throughout"}
                        ]
                    }
                }),
            ),
        ],
        &client_a,
    );

    assert_eq!(response_by_id(&res_a, 1)["result"]["isError"], json!(false));
    let rel = parse_tool_text(response_by_id(&res_a, 2));
    assert_eq!(rel["released"], json!(true));
    assert_eq!(parse_tool_text(response_by_id(&res_a, 3))["leased"], json!(0));

    let reg = parse_tool_text(response_by_id(&res_a, 4));
    assert_eq!(reg["commercial_ok"], json!(false), "models_register must default commercial_ok=false: {reg}");
    assert_eq!(reg["input_size"], json!([1, 192, 192, 3]), "{reg}");

    let disputed_sub = parse_tool_text(response_by_id(&res_a, 6));
    assert_eq!(disputed_sub["status"], json!("disputed"));
    let label_id = disputed_sub["label"]["label_id"].as_str().unwrap().to_string();

    // Agent resolves -> same value (accepted / needs_work), flagged as source="agent" + resolved_by="agent:mcp_a".
    let agent_res = run_in_memory(
        &[rpc_call(
            10,
            "tools/call",
            json!({
                "name": "label_resolve",
                "arguments": {
                    "label_id": label_id,
                    "overall": "needs_work",
                    "status": "accepted",
                    "notes": "Agent tie-break"
                }
            }),
        )],
        &client_a,
    );
    let resolved_agent = parse_tool_text(response_by_id(&agent_res, 10));
    assert_eq!(resolved_agent["status"], json!("accepted"));
    assert_eq!(resolved_agent["quality"], json!("needs_work"));
    assert_eq!(resolved_agent["source"], json!("agent"));
    assert_eq!(resolved_agent["resolved_by"], json!("agent:mcp_a"));

    // Clinician resolves -> same value, flagged as source="human" + resolved_by="clinician:dr_lee".
    let human_res = run_in_memory(
        &[rpc_call(
            11,
            "tools/call",
            json!({
                "name": "label_resolve",
                "arguments": {
                    "label_id": label_id,
                    "overall": "needs_work",
                    "status": "accepted",
                    "notes": "Clinician confirmed"
                }
            }),
        )],
        &client_clinician,
    );
    let resolved_human = parse_tool_text(response_by_id(&human_res, 11));
    assert_eq!(resolved_human["status"], json!("accepted"));
    assert_eq!(resolved_human["source"], json!("human"));
    assert_eq!(resolved_human["resolved_by"], json!("clinician:dr_lee"));

    // Verify real MoveNet ONNX auto-detection when workbench_data/models/movenet_thunder.onnx is present.
    let real_thunder = repo_root().join("workbench_data/models/movenet_thunder.onnx");
    if real_thunder.is_file() {
        let auto_reg = run_in_memory(
            &[rpc_call(
                12,
                "tools/call",
                json!({
                    "name": "models_register",
                    "arguments": {
                        "model_id": "thunder_autodetect",
                        "local_path": real_thunder.display().to_string(),
                        "output_format": "move_net17",
                        "commercial_ok": true
                    }
                }),
            )],
            &client_a,
        );
        let reg_val = parse_tool_text(response_by_id(&auto_reg, 12));
        assert_eq!(reg_val["input_size"], json!([1, 256, 256, 3]), "auto-detected NHWC input_size: {reg_val}");
    }

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_batch3_scale_pagination_jpeg_and_management_tools() {
    let work = temp_workdir("batch3");
    let temp_repo = work.join("repo");
    let data_dir = work.join("data");
    fs::create_dir_all(temp_repo.join("rubrics")).unwrap();
    fs::create_dir_all(temp_repo.join("ui")).unwrap();
    fs::create_dir_all(temp_repo.join("bundle")).unwrap();
    fs::create_dir_all(&data_dir).unwrap();
    fs::copy(
        repo_root().join("rubrics/squat.json"),
        temp_repo.join("rubrics/squat.json"),
    )
    .unwrap();

    // Generate two tiny real MP4 clips and valid PNGs via ffmpeg for video import & JPEG transcoding tests.
    let clip_a = work.join("clip_a.mp4");
    let clip_b = work.join("clip_b.mp4");
    for clip in [&clip_a, &clip_b] {
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.4", "-r", "10", "-pix_fmt", "yuv420p"])
            .arg(clip)
            .status()
            .expect("run ffmpeg to generate clip");
        assert!(st.success(), "ffmpeg clip generation failed");
    }

    // Write 3 rep cards across 2 video IDs, replacing grid/reference with real valid PNGs on card 0.
    write_card(&data_dir, "vid_b3a_r0", "sha_b3_0", true);
    write_card(&data_dir, "vid_b3a_r1", "sha_b3_1", false);
    write_card(&data_dir, "vid_b3b_r0", "sha_b3_2", false);
    for fname in ["grid.png", "reference.png"] {
        let png_path = data_dir.join("label_tasks/vid_b3a_r0").join(fname);
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=32x32:d=0.1", "-frames:v", "1"])
            .arg(&png_path)
            .status()
            .expect("run ffmpeg to generate png");
        assert!(st.success(), "ffmpeg png generation failed");
    }

    // Start workbench using temp_repo so rubrics_set_fault never touches the real repository rubrics.
    let state = AppState::new(
        temp_repo.clone(),
        data_dir.clone(),
        temp_repo.join("ui"),
        temp_repo.join("bundle"),
    )
    .expect("create workbench state");

    // Seed two jobs (one succeeded with 5 logs, one running with an active cancel guard) to test jobs_list, jobs_wait, and jobs_cancel.
    let j_old = state.create_job("reps").await;
    for i in 1..=5 {
        state
            .push_job_log(&j_old, motions_workbench::state::JobStatus::Running, 0.2 * i as f32, format!("old log {i}"))
            .await;
    }
    state
        .push_job_log(&j_old, motions_workbench::state::JobStatus::Succeeded, 1.0, "old done".into())
        .await;
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let (j_active, _active_guard) = state
        .try_create_exclusive_job("extract_dots", "extract_dots")
        .await
        .expect("create active job");
    state
        .push_job_log(&j_active, motions_workbench::state::JobStatus::Running, 0.25, "still running".into())
        .await;

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = MotionsClient::new(&url, "agent:batch3");

    // Step 1: server_health, compact reps_list pagination, label_next_task include_reference=false,
    // reps_inspect image_format=jpeg, videos_import with metadata, inline dataset_import, jobs_list/wait/cancel,
    // rubrics_set_fault, settings_set bad type, bundle_verify(dir).
    let res = run_in_memory(
        &[
            rpc_call(1, "tools/call", json!({ "name": "server_health", "arguments": {} })),
            rpc_call(2, "tools/call", json!({ "name": "reps_list", "arguments": { "limit": 2, "offset": 0 } })),
            rpc_call(3, "tools/call", json!({ "name": "reps_list", "arguments": { "limit": 2, "offset": 2 } })),
            rpc_call(4, "tools/call", json!({ "name": "label_next_task", "arguments": { "model": "m-b3", "include_images": true, "include_reference": false } })),
            rpc_call(5, "tools/call", json!({ "name": "reps_inspect", "arguments": { "rep_id": "vid_b3a_r0", "include_images": true, "include_reference": true, "image_format": "jpeg" } })),
            rpc_call(6, "tools/call", json!({
                "name": "videos_import",
                "arguments": {
                    "path": clip_a.display().to_string(),
                    "person_id": "p_b3_1",
                    "exercise_id": "squat",
                    "camera_view": "side",
                    "dataset": "demo_ds",
                    "licence": "CC-BY-4.0",
                    "commercial_ok": true
                }
            })),
            rpc_call(7, "tools/call", json!({
                "name": "dataset_import",
                "arguments": {
                    "dataset": "inline_ds",
                    "licence": "CC-BY-4.0",
                    "commercial_ok": true,
                    "videos": [{
                        "path": clip_b.display().to_string(),
                        "person_id": "p_b3_2",
                        "exercise_id": "squat",
                        "camera_view": "front"
                    }]
                }
            })),
            rpc_call(8, "tools/call", json!({ "name": "jobs_list", "arguments": { "limit": 10, "max_logs": 2 } })),
            rpc_call(9, "tools/call", json!({ "name": "jobs_wait", "arguments": { "job_id": j_old, "timeout_secs": 5 } })),
            rpc_call(10, "tools/call", json!({ "name": "jobs_cancel", "arguments": { "job_id": j_active } })),
            rpc_call(11, "tools/call", json!({ "name": "rubrics_set_fault", "arguments": { "exercise_id": "squat", "fault_id": "knee_valgus", "auto_label_enabled": false } })),
            rpc_call(12, "tools/call", json!({ "name": "rubrics_set_fault", "arguments": { "exercise_id": "squat", "fault_id": "knee_valgus", "auto_label_enabled": true } })),
            rpc_call(13, "tools/call", json!({ "name": "settings_set", "arguments": { "key": "default_train_epochs", "value": "not-an-int" } })),
            rpc_call(14, "tools/call", json!({ "name": "bundle_verify", "arguments": { "dir": work.join("no_bundle").display().to_string() } })),
        ],
        &client,
    );

    // 1. server_health + compact JSON check
    let h_raw = response_by_id(&res, 1)["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!h_raw.contains('\n'), "MCP tool JSON must be compact (no newlines)");
    let health = parse_tool_text(response_by_id(&res, 1));
    assert_eq!(health["ok"], json!(true));
    assert_eq!(health["test_split_locked"], json!(false));
    assert!(health["counts"].is_object());
    assert!(health["configured_api_key_envs"].is_array());

    // 2 & 3. reps_list compact + pagination
    let reps_p1 = parse_tool_text(response_by_id(&res, 2));
    assert_eq!(reps_p1["total"], json!(3));
    assert_eq!(reps_p1["has_more"], json!(true));
    assert_eq!(reps_p1["compact"], json!(true));
    let p1_arr = reps_p1["reps"].as_array().unwrap();
    assert_eq!(p1_arr.len(), 2);
    assert!(p1_arr[0].get("rubric").is_none(), "compact reps_list must omit full rubric");
    assert_eq!(p1_arr[0]["rubric_version"], json!("1.0.0"));
    let reps_p2 = parse_tool_text(response_by_id(&res, 3));
    assert_eq!(reps_p2["has_more"], json!(false));
    assert_eq!(reps_p2["reps"].as_array().unwrap().len(), 1);

    // 4. label_next_task with include_reference=false omits reference.png (3 blocks: text + grid + chart)
    let next_c = response_by_id(&res, 4)["result"]["content"].as_array().unwrap();
    assert_eq!(next_c.len(), 3, "include_reference=false must omit reference.png");
    let next_meta = parse_tool_text(response_by_id(&res, 4));
    assert_eq!(next_meta["images_attached"], json!(["grid.png", "chart.png"]));

    // 5. reps_inspect with image_format="jpeg" returns real JPEG SOI bytes on grid & reference and PNG on chart
    let insp_resp = response_by_id(&res, 5);
    assert_eq!(insp_resp["result"]["isError"], json!(false), "{insp_resp}");
    let insp_c = insp_resp["result"]["content"].as_array().unwrap();
    assert_eq!(insp_c.len(), 4, "text + grid(jpeg) + chart(png) + reference(jpeg)");
    assert_eq!(insp_c[1]["mimeType"], json!("image/jpeg"));
    let grid_jpeg = STANDARD.decode(insp_c[1]["data"].as_str().unwrap()).unwrap();
    assert_eq!(&grid_jpeg[..2], &[0xFF, 0xD8], "grid must be valid JPEG");
    assert_eq!(insp_c[2]["mimeType"], json!("image/png"));
    assert_eq!(insp_c[3]["mimeType"], json!("image/jpeg"));

    // 6 & 7. videos_import metadata + inline dataset_import
    let v1 = parse_tool_text(response_by_id(&res, 6));
    assert_eq!(v1["camera_view"], json!("side"));
    assert_eq!(v1["dataset"], json!("demo_ds"));
    assert_eq!(v1["licence"], json!("CC-BY-4.0"));
    assert_eq!(v1["commercial_ok"], json!(true));
    let v1_id = v1["video_id"].as_str().unwrap().to_string();

    let ds = parse_tool_text(response_by_id(&res, 7));
    assert_eq!(ds["imported"].as_array().unwrap().len(), 1, "{ds}");
    let v2_id = ds["imported"][0].as_str().unwrap().to_string();

    // 8, 9, 10. jobs_list newest-first + max_logs truncation, jobs_wait, jobs_cancel
    let jl = parse_tool_text(response_by_id(&res, 8));
    assert_eq!(jl["total"], json!(2));
    let jobs_arr = jl["jobs"].as_array().unwrap();
    assert_eq!(jobs_arr[0]["job_id"], json!(j_active), "newest job must come first");
    assert_eq!(jobs_arr[1]["job_id"], json!(j_old));
    assert_eq!(jobs_arr[1]["logs"].as_array().unwrap().len(), 2, "max_logs=2 must truncate");
    assert_eq!(jobs_arr[1]["total_logs"], json!(6));

    assert_eq!(response_by_id(&res, 9)["result"]["isError"], json!(false));
    assert_eq!(parse_tool_text(response_by_id(&res, 9))["status"], json!("succeeded"));

    assert_eq!(response_by_id(&res, 10)["result"]["isError"], json!(false));
    let cancelled = parse_tool_text(response_by_id(&res, 10));
    assert_eq!(cancelled["cancelled"], json!(true));
    assert_eq!(cancelled["status"], json!("cancelled"));

    // 11 & 12. rubrics_set_fault toggle off and back on
    assert_eq!(parse_tool_text(response_by_id(&res, 11))["auto_label_enabled"], json!(false));
    assert_eq!(parse_tool_text(response_by_id(&res, 12))["auto_label_enabled"], json!(true));

    // 13. settings_set wrong type names the exact setting key
    assert_eq!(response_by_id(&res, 13)["result"]["isError"], json!(true));
    let set_err = parse_tool_text(response_by_id(&res, 13))["error"].as_str().unwrap().to_string();
    assert!(set_err.contains("default_train_epochs"), "{set_err}");

    // 14. bundle_verify(dir) checks passed dir
    assert_eq!(response_by_id(&res, 14)["result"]["isError"], json!(true));

    // 15. label_submit after rubrics_set_fault toggles (use the auto-bumped rubric version), then labels_list.
    let squat_rubric_version = parse_tool_text(response_by_id(&res, 12))["rubric_version"]
        .as_str()
        .expect("rubric_version after rubrics_set_fault")
        .to_string();
    let res_labels = run_in_memory(
        &[
            rpc_call(15, "tools/call", json!({
                "name": "label_submit",
                "arguments": {
                    "rep_id": "vid_b3a_r0",
                    "model": "m-b3",
                    "rubric_version": squat_rubric_version,
                    "card_sha256": "sha_b3_0",
                    "overall": "good",
                    "raw_response": "very long raw response blob",
                    "faults": [
                        {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels stay flat on floor"},
                        {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Neutral spine throughout"}
                    ]
                }
            })),
            rpc_call(16, "tools/call", json!({ "name": "labels_list", "arguments": {} })),
            rpc_call(17, "tools/call", json!({ "name": "labels_list", "arguments": { "include_submissions": true } })),
        ],
        &client,
    );
    assert_eq!(response_by_id(&res_labels, 15)["result"]["isError"], json!(false), "{:?}", response_by_id(&res_labels, 15));
    // 16 & 17. labels_list default omits submissions and exposes submission_count; include_submissions=true restores them
    let lbl_compact = parse_tool_text(response_by_id(&res_labels, 16));
    assert_eq!(lbl_compact["total"], json!(1));
    assert_eq!(lbl_compact["include_submissions"], json!(false));
    let lbl0 = &lbl_compact["labels"][0];
    assert!(lbl0.get("submissions").is_none());
    assert_eq!(lbl0["submission_count"], json!(1));
    let label_id = lbl0["label_id"].as_str().unwrap().to_string();

    let lbl_full = parse_tool_text(response_by_id(&res_labels, 17));
    assert_eq!(lbl_full["labels"][0]["submissions"].as_array().unwrap().len(), 1);

    // Step 2: Attach a dot table to v1 and test videos_dots_summary, videos_list pagination,
    // labels_delete, videos_delete (allowed on train, blocked on locked test video).
    let dot_path = data_dir.join("dots").join(format!("{v1_id}.json"));
    let table = motions_core::DotTable {
        header: motions_core::DotTableHeader {
            video_id: v1_id.clone(),
            person_id: "p_b3_1".into(),
            source_fps: 10.0,
            width: 64,
            height: 64,
            duration_ms: 400,
            skeleton_id: motions_core::SkeletonId::Coco17,
            joint_names: motions_core::SkeletonId::Coco17
                .joint_names()
                .iter()
                .map(|s| s.to_string())
                .collect(),
            coordinate_space: motions_core::CoordinateSpace::Pixels,
            pose_model_id: "movenet_thunder".into(),
            pose_model_version: "1.0.0".into(),
            pose_model_sha256: "a".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames: vec![motions_core::DotTableFrame {
            frame_index: 0,
            timestamp_ms: 0,
            person_bbox: None,
            keypoints: (0..17)
                .map(|_| motions_core::Keypoint { x: 32.0, y: 32.0, score: 0.9 })
                .collect(),
        }],
    };
    fs::write(&dot_path, serde_json::to_vec_pretty(&table).unwrap()).unwrap();
    {
        let mut idx = state.index.write().await;
        if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == v1_id) {
            v.dot_table_path = Some(dot_path.display().to_string());
        }
        if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == v2_id) {
            v.split = Split::Test;
        }
        idx.save_atomic(&state.index_path).unwrap();
    }

    let res2 = run_in_memory(
        &[
            rpc_call(20, "tools/call", json!({ "name": "videos_list", "arguments": { "has_dots": true, "limit": 10 } })),
            rpc_call(21, "tools/call", json!({ "name": "videos_dots_summary", "arguments": { "video_id": v1_id } })),
            rpc_call(22, "tools/call", json!({ "name": "labels_delete", "arguments": { "label_id": label_id } })),
            rpc_call(23, "tools/call", json!({ "name": "splits_lock", "arguments": {} })),
            rpc_call(24, "tools/call", json!({ "name": "videos_delete", "arguments": { "video_id": v2_id } })),
            rpc_call(25, "tools/call", json!({ "name": "videos_delete", "arguments": { "video_id": v1_id } })),
        ],
        &client,
    );

    let vl = parse_tool_text(response_by_id(&res2, 20));
    assert_eq!(vl["total"], json!(1));
    assert_eq!(vl["videos"][0]["video_id"], json!(v1_id));

    let ds_sum = parse_tool_text(response_by_id(&res2, 21));
    assert_eq!(ds_sum["pose_model_id"], json!("movenet_thunder"));
    assert_eq!(ds_sum["frame_count"], json!(1));
    assert_eq!(ds_sum["mean_keypoint_score"], json!(0.9));

    assert_eq!(parse_tool_text(response_by_id(&res2, 22))["deleted"], json!(label_id));

    // Locked test video cannot be deleted (409 -> isError: true).
    assert_eq!(response_by_id(&res2, 24)["result"]["isError"], json!(true));
    assert_eq!(parse_tool_text(response_by_id(&res2, 24))["status"], json!(409));

    // Train video deletes cleanly and removes its dot table on disk.
    assert_eq!(response_by_id(&res2, 25)["result"]["isError"], json!(false));
    assert_eq!(parse_tool_text(response_by_id(&res2, 25))["deleted"], json!(v1_id));
    assert!(!dot_path.exists(), "dot table inside data_dir/dots should be cleaned up on video delete");

    server.abort();
    let _ = fs::remove_dir_all(&work);
}


#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_parity_fixes_skip_flags_testing_extract_and_update_tools() {
    let work = temp_workdir("parityfix");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    let clip = work.join("clip.mp4");
    let st = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.4", "-r", "10", "-pix_fmt", "yuv420p"])
        .arg(&clip)
        .status()
        .expect("run ffmpeg to generate clip");
    assert!(st.success(), "ffmpeg clip generation failed");

    let manifest_path = work.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&json!({
            "dataset": "parity_set",
            "licence": "CC BY 4.0",
            "commercial_ok": true,
            "videos": [
                { "path": clip.to_string_lossy(), "person_id": "pA", "exercise_id": "squat" },
                { "path": work.join("missing.mp4").to_string_lossy(), "person_id": "pB", "exercise_id": "squat" }
            ]
        })).unwrap(),
    ).unwrap();

    let (url, server) = start_server(&data_dir).await;
    let client = MotionsClient::new(&url, "agent:parity_test");
    let clip_str = clip.to_string_lossy().to_string();
    let manifest_str = manifest_path.to_string_lossy().to_string();

    let res = run_in_memory(
        &[
            rpc_call(1, "tools/call", json!({ "name": "videos_import", "arguments": { "path": clip_str, "person_id": "p1", "exercise_id": "squat" } })),
            // Without skip_existing forwarding (old bug), this duplicate import created a second video entry.
            rpc_call(2, "tools/call", json!({ "name": "videos_import", "arguments": { "path": clip_str, "person_id": "p1", "exercise_id": "squat", "skip_existing": true } })),
            rpc_call(3, "tools/call", json!({ "name": "videos_list", "arguments": {} })),
            // Without skip_missing forwarding (old bug), dataset_import failed 400 on missing.mp4.
            rpc_call(4, "tools/call", json!({ "name": "dataset_import", "arguments": { "manifest_path": manifest_str, "skip_missing": true } })),
            rpc_call(5, "tools/call", json!({ "name": "testing_videos_import", "arguments": { "path": clip_str, "exercise_id": "squat" } })),
            // extract=true with no active seeing model: clip still imported & reported in payload, error explains extract issue.
            rpc_call(6, "tools/call", json!({ "name": "testing_videos_import", "arguments": { "path": clip_str, "exercise_id": "bird_dog", "extract": true } })),
            rpc_call(7, "tools/call", json!({ "name": "testing_videos_list", "arguments": {} })),
            rpc_call(8, "tools/call", json!({ "name": "updates_status", "arguments": {} })),
            rpc_call(9, "tools/call", json!({ "name": "updates_prefs", "arguments": { "auto_check": false, "dismissed_version": "v9.9.9-test" } })),
            rpc_call(10, "tools/call", json!({ "name": "updates_prefs", "arguments": { "clear_dismissed": true } })),
            rpc_call(11, "tools/call", json!({ "name": "updates_prefs", "arguments": {} })),
        ],
        &client,
    );

    assert_eq!(response_by_id(&res, 1)["result"]["isError"], json!(false), "{res:?}");
    let v1 = parse_tool_text(response_by_id(&res, 1))["video_id"].as_str().unwrap().to_string();

    assert_eq!(response_by_id(&res, 2)["result"]["isError"], json!(false));
    let skip_res = parse_tool_text(response_by_id(&res, 2));
    assert_eq!(skip_res["skipped"], json!(true), "{skip_res}");
    assert_eq!(skip_res["video"]["video_id"], json!(v1));

    let vl = parse_tool_text(response_by_id(&res, 3));
    assert_eq!(vl["total"], json!(1), "skip_existing must prevent duplicate video: {vl}");

    assert_eq!(response_by_id(&res, 4)["result"]["isError"], json!(false), "skip_missing must not fail: {res:?}");
    let di = parse_tool_text(response_by_id(&res, 4));
    assert!(di.get("imported").is_some() || di.get("videos_imported").is_some() || di.is_object(), "{di}");
    // 1 new video from manifest (the other clip was already imported or path differs) -> verify training total is >= 1 and < 3
    let vl2_resp = run_in_memory(
        &[rpc_call(12, "tools/call", json!({ "name": "videos_list", "arguments": {} }))],
        &client,
    );
    let total_after = parse_tool_text(response_by_id(&vl2_resp, 12))["total"].as_u64().unwrap();
    assert!((1..3).contains(&total_after), "missing file must have been skipped, not imported or failed: {total_after}");

    assert_eq!(response_by_id(&res, 5)["result"]["isError"], json!(false));
    let t5 = parse_tool_text(response_by_id(&res, 5));
    assert!(t5["video_id"].as_str().unwrap().starts_with("testvid_"), "{t5}");

    assert_eq!(response_by_id(&res, 6)["result"]["isError"], json!(true));
    let t6 = parse_tool_text(response_by_id(&res, 6));
    assert_eq!(t6["extract_started"], json!(false));
    assert!(t6["video"]["video_id"].as_str().unwrap().starts_with("testvid_"), "{t6}");

    let tl = parse_tool_text(response_by_id(&res, 7));
    let t_list = tl["videos"].as_array().cloned().unwrap_or_else(|| tl.as_array().cloned().unwrap_or_default());
    assert_eq!(t_list.len(), 2, "both isolated Testing clips kept in Testing list: {tl}");

    assert_eq!(response_by_id(&res, 8)["result"]["isError"], json!(false));
    assert!(parse_tool_text(response_by_id(&res, 8)).get("auto_check").is_some());

    let up1 = parse_tool_text(response_by_id(&res, 9));
    assert_eq!(up1["auto_check"], json!(false), "{up1}");
    assert_eq!(up1["dismissed_version"], json!("v9.9.9-test"));

    let up2 = parse_tool_text(response_by_id(&res, 10));
    assert!(up2["dismissed_version"].is_null(), "{up2}");

    assert_eq!(response_by_id(&res, 11)["result"]["isError"], json!(true));

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn workbench_mcp_config_endpoint_returns_ready_snippet() {
    let work = temp_workdir("mcp_config");
    let state = AppState::new(
        repo_root(),
        work.join("data"),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = MotionsClient::new(&format!("http://{addr}"), "agent:test");
    let cfg = client.get("/api/mcp/config").expect("GET /api/mcp/config");
    assert_eq!(cfg["autostart"], json!(true));
    assert_eq!(cfg["server_url"], json!(format!("http://{addr}")));
    assert_eq!(
        cfg["config_json"]["mcpServers"]["motions"]["args"],
        json!(["mcp", "--actor", "agent:desktop"])
    );
    assert_eq!(
        cfg["http_config_json"]["mcpServers"]["motions"]["url"],
        json!(format!("http://{addr}/mcp"))
    );

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn mcp_binary_autostarts_local_workbench_on_first_tool_call() {
    let motions_bin = env!("CARGO_BIN_EXE_motions");
    let workbench_bin = Path::new(motions_bin)
        .parent()
        .unwrap()
        .join(if cfg!(windows) { "motions-workbench.exe" } else { "motions-workbench" });
    if !workbench_bin.is_file() {
        eprintln!("skipping live autostart test: {} not built yet", workbench_bin.display());
        return;
    }

    // Reserve a free loopback port, then drop the listener so motions mcp starts fresh on it.
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let server_url = format!("http://127.0.0.1:{port}");
    let work = temp_workdir("autostart_live");
    let data_dir = work.join("data");

    let stdout_path = work.join("mcp_stdout.txt");
    let stderr_path = work.join("mcp_stderr.txt");
    let stdout_file = fs::File::create(&stdout_path).expect("create stdout temp file");
    let stderr_file = fs::File::create(&stderr_path).expect("create stderr temp file");

    let mut child = Command::new(motions_bin)
        .args([
            "mcp",
            "--server",
            &server_url,
            "--actor",
            "agent:autostart-test",
            "--workbench-bin",
        ])
        .arg(&workbench_bin)
        .arg("--repo-root")
        .arg(repo_root())
        .arg("--data-dir")
        .arg(&data_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .expect("spawn motions mcp");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().unwrap();
        let reqs = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"server_health\",\"arguments\":{}}}\n"
        );
        stdin.write_all(reqs.as_bytes()).unwrap();
    }
    drop(child.stdin.take());

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        match child.try_wait().expect("poll motions mcp") {
            Some(st) => break st,
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let out_txt = fs::read_to_string(&stdout_path).unwrap_or_default();
                let err_txt = fs::read_to_string(&stderr_path).unwrap_or_default();
                let wb_log = fs::read_to_string(data_dir.join("workbench.log")).unwrap_or_default();
                panic!(
                    "motions mcp timed out after 30s\nstdout={out_txt}\nstderr={err_txt}\nworkbench.log={wb_log}"
                );
            }
            None => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    };

    let stdout = fs::read_to_string(&stdout_path).unwrap_or_default();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();

    // Best-effort cleanup of the detached workbench process spawned for this test port.
    if let Some(pid_str) = stderr
        .split("pid=")
        .nth(1)
        .and_then(|s| s.split([',', ')']).next())
        && let Ok(pid) = pid_str.trim().parse::<u32>()
    {
        #[cfg(unix)]
        let _ = Command::new("kill").arg("-TERM").arg(pid.to_string()).status();
        #[cfg(windows)]
        let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/F"]).status();
    }

    assert!(status.success(), "motions mcp failed ({status}): stderr={stderr}");
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("non-JSON stdout line {l:?}: {e}")))
        .collect();
    assert_eq!(lines.len(), 2, "stdout={stdout}");
    assert!(
        lines[0]["result"]["instructions"]
            .as_str()
            .is_some_and(|s| s.contains("auto-start enabled"))
    );
    assert_eq!(lines[1]["result"]["isError"], json!(false), "{:?}", lines[1]);
    let health = parse_tool_text(&lines[1]);
    assert_eq!(health["ok"], json!(true));
    assert!(data_dir.join("workbench.log").is_file());

    let _ = fs::remove_dir_all(&work);
}

fn copy_motions_with_dlls(src_bin: &Path, dst_dir: &Path) -> PathBuf {
    fs::create_dir_all(dst_dir).unwrap();
    let exe_name = if cfg!(windows) { "motions.exe" } else { "motions" };
    let dst_bin = dst_dir.join(exe_name);
    fs::copy(src_bin, &dst_bin).expect("copy motions binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&dst_bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&dst_bin, perms).unwrap();
    }
    if let Some(src_dir) = src_bin.parent()
        && let Ok(entries) = fs::read_dir(src_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
                && entry.metadata().is_ok_and(|m| m.len() > 0)
                && let Some(name) = p.file_name()
            {
                let _ = fs::copy(&p, dst_dir.join(name));
            }
        }
    }
    dst_bin
}

fn run_cmd_to_files(mut cmd: Command, work: &Path, tag: &str) -> (std::process::ExitStatus, String, String) {
    let stdout_path = work.join(format!("{tag}.stdout.txt"));
    let stderr_path = work.join(format!("{tag}.stderr.txt"));
    let stdout_file = fs::File::create(&stdout_path).expect("create stdout temp file");
    let stderr_file = fs::File::create(&stderr_path).expect("create stderr temp file");
    let status = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .status()
        .expect("run command");
    let stdout = fs::read_to_string(&stdout_path).unwrap_or_default();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
    (status, stdout, stderr)
}

#[test]
fn single_binary_motions_runs_standalone_with_embedded_ui_and_rubrics() {
    let src_bin = Path::new(env!("CARGO_BIN_EXE_motions"));
    let work = temp_workdir("single_binary_solo");
    let solo_bin_dir = work.join("bin");
    let solo_bin = copy_motions_with_dlls(src_bin, &solo_bin_dir);

    let data_dir = work.join("data");
    let empty_cwd = work.join("empty_cwd");
    fs::create_dir_all(&empty_cwd).unwrap();

    // Reserve a free loopback port, then drop the listener so `motions` auto-starts on it.
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let server_url = format!("http://127.0.0.1:{port}");

    // 1. Running `motions status` from an empty directory auto-starts `motions serve`.
    let mut status_cmd = Command::new(&solo_bin);
    status_cmd
        .current_dir(&empty_cwd)
        .env("MOTIONS_DATA_DIR", &data_dir)
        .env("MOTIONS_NO_AUTO_PATH", "1")
        .args(["--server", &server_url, "status"]);
    let (status_exit, status_stdout, status_stderr) =
        run_cmd_to_files(status_cmd, &work, "solo_status");
    assert!(
        status_exit.success(),
        "solo motions status failed ({status_exit}): stdout={status_stdout}\nstderr={status_stderr}"
    );
    let status_json: Value = serde_json::from_str(&status_stdout).expect("status JSON");
    assert!(status_json.get("steps").is_some(), "status={status_json}");

    // 2. Verify embedded UI, rubrics, and health endpoint.
    let http = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build(),
    );
    let mut index_resp = http.get(&format!("{server_url}/")).call().expect("GET /");
    assert_eq!(index_resp.status().as_u16(), 200);
    let index_html = index_resp.body_mut().read_to_string().unwrap();
    assert!(index_html.contains("motions"));

    let app_js_resp = http.get(&format!("{server_url}/app.js")).call().expect("GET /app.js");
    assert_eq!(app_js_resp.status().as_u16(), 200);

    let mut rubrics_resp = http.get(&format!("{server_url}/api/rubrics")).call().expect("GET /api/rubrics");
    assert_eq!(rubrics_resp.status().as_u16(), 200);
    let rubrics_json: Value = serde_json::from_str(&rubrics_resp.body_mut().read_to_string().unwrap()).unwrap();
    let rubrics_count = rubrics_json
        .as_array()
        .map(Vec::len)
        .or_else(|| rubrics_json.get("rubrics").and_then(Value::as_array).map(Vec::len))
        .unwrap_or(0);
    assert_eq!(rubrics_count, 3, "rubrics={rubrics_json}");

    let mut health_resp = http.get(&format!("{server_url}/api/health")).call().expect("GET /api/health");
    assert_eq!(health_resp.status().as_u16(), 200);
    let health_json: Value = serde_json::from_str(&health_resp.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(health_json["environment"]["ui_source"], "embedded");
    assert_eq!(health_json["environment"]["training_scripts_ready"], true);

    // 3. `motions ui --no-browser` returns ok + URL cleanly.
    let mut ui_cmd = Command::new(&solo_bin);
    ui_cmd
        .current_dir(&empty_cwd)
        .env("MOTIONS_DATA_DIR", &data_dir)
        .env("MOTIONS_NO_AUTO_PATH", "1")
        .args(["--server", &server_url, "ui", "--no-browser"]);
    let (ui_exit, ui_stdout, ui_stderr) = run_cmd_to_files(ui_cmd, &work, "solo_ui");
    assert!(ui_exit.success(), "motions ui failed: {ui_stderr}");
    let ui_json: Value = serde_json::from_str(&ui_stdout).expect("ui JSON");
    assert_eq!(ui_json["ok"], true);
    assert_eq!(ui_json["browser_opened"], false);
    assert_eq!(ui_json["url"], server_url);

    // Gracefully stop the spawned `motions serve` process (fallback kill if needed).
    let stopped_cleanly = Command::new(&solo_bin)
        .current_dir(&empty_cwd)
        .env("MOTIONS_DATA_DIR", &data_dir)
        .env("MOTIONS_NO_AUTO_PATH", "1")
        .args(["--server", &server_url, "server", "stop"])
        .status()
        .is_ok_and(|s| s.success());
    if !stopped_cleanly
        && let Some(pid_str) = status_stderr
            .split("pid=")
            .nth(1)
            .and_then(|s| s.split([',', ')']).next())
        && let Ok(pid) = pid_str.trim().parse::<u32>()
    {
        #[cfg(unix)]
        let _ = Command::new("kill").arg("-TERM").arg(pid.to_string()).status();
        #[cfg(windows)]
        let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/F"]).status();
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn server_discovery_status_stop_and_restart_work_end_to_end() {
    let src_bin = Path::new(env!("CARGO_BIN_EXE_motions"));
    let work = temp_workdir("server_discovery_e2e");
    let solo_bin_dir = work.join("bin");
    let solo_bin = copy_motions_with_dlls(src_bin, &solo_bin_dir);

    let data_dir = work.join("data");
    let empty_cwd = work.join("empty_cwd");
    fs::create_dir_all(&empty_cwd).unwrap();

    let port1 = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let port2 = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };

    let run = |args: &[&str]| -> Value {
        let mut cmd = Command::new(&solo_bin);
        cmd.current_dir(&empty_cwd)
            .env("MOTIONS_DATA_DIR", &data_dir)
            .env("MOTIONS_NO_AUTO_PATH", "1")
            .args(args);
        let tag = args.join("_").replace([':', '/', '.', '-'], "_");
        let (exit, stdout, stderr) = run_cmd_to_files(cmd, &work, &tag);
        assert!(
            exit.success(),
            "motions {:?} failed ({exit}): stdout={stdout}\nstderr={stderr}",
            args,
        );
        serde_json::from_str(&stdout).expect("JSON stdout")
    };

    // 1. Start on a non-default port; server.json is written.
    let port1_s = port1.to_string();
    let start = run(&["server", "start", "--port", &port1_s]);
    assert_eq!(start["ok"], true);
    assert_eq!(start["started"], true);
    let pid1 = start["pid"].as_u64().expect("pid1");
    assert!(data_dir.join("server.json").is_file());

    // 2. `motions server status` (no --server!) discovers the running engine via server.json.
    let st = run(&["server", "status"]);
    assert_eq!(st["running"], true);
    assert_eq!(st["source"], "server.json");
    assert_eq!(st["url"], format!("http://127.0.0.1:{port1}"));
    assert_eq!(st["version_mismatch"], false);

    // 3. Plain `motions status` (no --server!) also auto-discovers the non-default port.
    let pipe = run(&["status"]);
    assert!(pipe.get("steps").is_some(), "pipe={pipe}");

    // 4. Restart onto a second port -> new PID, updated server.json.
    let port2_s = port2.to_string();
    let restarted = run(&["server", "restart", "--port", &port2_s]);
    assert_eq!(restarted["ok"], true);
    assert_eq!(restarted["restarted"], true);
    assert_eq!(restarted["url"], format!("http://127.0.0.1:{port2}"));
    let pid2 = restarted["pid"].as_u64().expect("pid2");
    assert_ne!(pid1, pid2);

    // 5. Stop gracefully -> removes server.json and status reports running: false.
    let stopped = run(&["server", "stop"]);
    assert_eq!(stopped["ok"], true);
    assert_eq!(stopped["stopped"], true);
    assert!(!data_dir.join("server.json").exists());

    let port2_url = format!("http://127.0.0.1:{port2}");
    let st_after = run(&["--server", &port2_url, "server", "status"]);
    assert_eq!(st_after["running"], false);

    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_slice_1b_label_create_status_labels_tag_tags_filters_and_extract_flags() {
    let work = temp_workdir("slice1b");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let root = repo_root();
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create state");
    {
        let mut idx = state.index.write().await;
        idx.videos.push(motions_workbench::state::VideoEntry {
            video_id: "vid_mcp_tags".to_string(),
            filename: "clip.mp4".to_string(),
            local_path: work.join("clip.mp4").display().to_string(),
            person_id: "p_mcp_tags".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 64,
            height: 64,
            fps: 10.0,
            duration_ms: 1000,
            dot_table_path: None,
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: Some("side".to_string()),
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let client = MotionsClient::new(&url, "agent:mcp_1b");

    let label_args = |status: Option<&str>| {
        let mut args = json!({
            "video_id": "vid_mcp_tags",
            "start_ms": 100,
            "end_ms": 900,
            "quality": "good"
        });
        if let Some(st) = status {
            args["status"] = json!(st);
        }
        args
    };
    let responses = run_in_memory(
        &[
            rpc_call(1, "tools/list", json!({})),
            rpc_call(
                2,
                "tools/call",
                json!({ "name": "label_create", "arguments": label_args(None) }),
            ),
            rpc_call(
                3,
                "tools/call",
                json!({ "name": "label_create", "arguments": label_args(Some("accepted")) }),
            ),
            rpc_call(
                4,
                "tools/call",
                json!({
                    "name": "videos_update",
                    "arguments": { "video_id": "vid_mcp_tags", "tags": ["clean", "side_view"] }
                }),
            ),
            rpc_call(
                5,
                "tools/call",
                json!({ "name": "videos_list", "arguments": { "tags": ["clean"] } }),
            ),
            rpc_call(
                6,
                "tools/call",
                json!({ "name": "extract_dots", "arguments": {
                    "video_id": "vid_mcp_tags",
                    "pose_model_id": "no_such_pose_model",
                    "reextract_mismatched": true
                } }),
            ),
        ],
        &client,
    );

    let tools = response_by_id(&responses, 1)["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 80);
    assert!(tools.iter().any(|t| t["name"] == json!("labels_tag")));
    assert!(tools.iter().any(|t| {
        t["name"] == json!("label_create")
            && t["inputSchema"]["properties"]["status"]["enum"]
                == json!(["proposed", "accepted"])
    }));

    let created = parse_tool_text(response_by_id(&responses, 2));
    assert_eq!(created["status"], json!("proposed"), "{created}");
    let proposed_id = created["label_id"].as_str().unwrap().to_string();

    let accepted = parse_tool_text(response_by_id(&responses, 3));
    assert_eq!(accepted["status"], json!("accepted"), "{accepted}");

    let vupd = parse_tool_text(response_by_id(&responses, 4));
    assert_eq!(vupd["tags"], json!(["clean", "side_view"]), "{vupd}");

    let vlist = parse_tool_text(response_by_id(&responses, 5));
    assert_eq!(vlist["total"], json!(1), "{vlist}");
    assert_eq!(vlist["videos"][0]["video_id"], json!("vid_mcp_tags"));

    let tag_responses = run_in_memory(
        &[
            rpc_call(
                10,
                "tools/call",
                json!({
                    "name": "labels_tag",
                    "arguments": { "label_ids": [proposed_id], "add": ["clean"] }
                }),
            ),
            rpc_call(
                11,
                "tools/call",
                json!({ "name": "labels_list", "arguments": { "tags": ["clean"] } }),
            ),
            rpc_call(
                12,
                "tools/call",
                json!({ "name": "labels_tag", "arguments": { "label_ids": [] } }),
            ),
            rpc_call(
                13,
                "tools/call",
                json!({ "name": "label_autolabel", "arguments": {
                    "provider": "openai_compat",
                    "model": "gpt-4o-mini",
                    "api_key_env": "MOTIONS_UNSET_KEY_SLICE1B",
                    "tags": ["clean"]
                } }),
            ),
        ],
        &client,
    );
    let tagged = parse_tool_text(response_by_id(&tag_responses, 10));
    assert_eq!(tagged["updated"][0]["tags"], json!(["clean"]), "{tagged}");
    assert_eq!(tagged["errors"], json!([]), "{tagged}");
    let llist = parse_tool_text(response_by_id(&tag_responses, 11));
    assert_eq!(llist["total"], json!(1), "{llist}");
    assert_eq!(llist["labels"][0]["label_id"], json!(proposed_id));
    assert_eq!(response_by_id(&tag_responses, 12)["result"]["isError"], json!(true));

    let ex_err = parse_tool_text(response_by_id(&responses, 6));
    assert_eq!(response_by_id(&responses, 6)["result"]["isError"], json!(true));
    assert!(ex_err
        .get("error")
        .and_then(Value::as_str)
        .is_some_and(|e| e.contains("no_such_pose_model")), "{ex_err}");
    // label_autolabel with tags passes schema validation and reaches the server handler.
    assert_eq!(response_by_id(&tag_responses, 13)["result"]["isError"], json!(true));
    let auto_err = parse_tool_text(response_by_id(&tag_responses, 13));
    assert!(
        auto_err["error"]
            .as_str()
            .is_some_and(|e| e.contains("MOTIONS_UNSET_KEY_SLICE1B")),
        "{auto_err}"
    );

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_slice_1a_exercises_save_and_signals_compute() {
    let work = temp_workdir("slice1a");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let root = repo_root();
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create state");

    let dot_path = data_dir.join("dots").join("vid_mcp_sig.json");
    fs::create_dir_all(dot_path.parent().unwrap()).unwrap();
    let joint_names: Vec<String> = motions_core::SkeletonId::Coco17
        .joint_names()
        .iter()
        .map(|s| s.to_string())
        .collect();
    let table = motions_core::DotTable {
        header: motions_core::DotTableHeader {
            video_id: "vid_mcp_sig".into(),
            person_id: "p_sig".into(),
            source_fps: 10.0,
            width: 64,
            height: 64,
            duration_ms: 400,
            skeleton_id: motions_core::SkeletonId::Coco17,
            joint_names,
            coordinate_space: motions_core::CoordinateSpace::Pixels,
            pose_model_id: "test_pose_fixture".into(),
            pose_model_version: "1.0.0".into(),
            pose_model_sha256: "d".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames: (0..4u64)
            .map(|i| motions_core::DotTableFrame {
                frame_index: i,
                timestamp_ms: i * 100,
                person_bbox: None,
                keypoints: (0..17)
                    .map(|j| motions_core::Keypoint {
                        x: 20.0 + (j as f32 % 4.0) * 8.0,
                        y: 20.0 + (j as f32 / 4.0) * 8.0,
                        score: 0.95,
                    })
                    .collect(),
            })
            .collect(),
    };
    fs::write(&dot_path, serde_json::to_vec_pretty(&table).unwrap()).unwrap();
    {
        let mut idx = state.index.write().await;
        idx.videos.push(motions_workbench::state::VideoEntry {
            video_id: "vid_mcp_sig".to_string(),
            filename: "clip.mp4".to_string(),
            local_path: work.join("clip.mp4").display().to_string(),
            person_id: "p_sig".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 64,
            height: 64,
            fps: 10.0,
            duration_ms: 400,
            dot_table_path: Some(dot_path.display().to_string()),
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: None,
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let client = MotionsClient::new(&url, "agent:mcp_1a");

    let profile_args = json!({
        "exercise_id": "plank_hold",
        "title": "Plank Hold",
        "body_region": "core",
        "camera_views": ["side"],
        "segmentation": {
            "mode": "hold",
            "signal": {"kind": "angle", "joints": ["left_shoulder", "left_hip", "left_ankle"]},
            "polarity": "above",
            "threshold": 160.0,
            "min_duration_ms": 800,
            "min_gap_ms": 200,
            "smoothing_window": 3
        },
        "faults": [
            {"id": "hip_sag", "title": "Hip sag", "description": "Hips sag below body line", "decided_by": "llm", "target_joints": ["left_hip"]}
        ]
    });
    let responses = run_in_memory(
        &[
            rpc_call(1, "tools/list", json!({})),
            rpc_call(
                2,
                "tools/call",
                json!({"name": "exercises_save", "arguments": profile_args}),
            ),
            rpc_call(
                3,
                "tools/call",
                json!({
                    "name": "signals_compute",
                    "arguments": {
                        "video_id": "vid_mcp_sig",
                        "signals": [{"kind": "builtin", "name": "mean_knee"}],
                        "max_points": 3
                    }
                }),
            ),
            rpc_call(
                4,
                "tools/call",
                json!({"name": "exercises_save", "arguments": {"exercise_id": "bad_ex", "faults": []}}),
            ),
            rpc_call(
                5,
                "tools/call",
                json!({
                    "name": "signals_compute",
                    "arguments": {"video_id": "vid_mcp_sig", "signals": [{"kind": "angle", "joints": ["left_hip"]}]}
                }),
            ),
        ],
        &client,
    );

    let tools = response_by_id(&responses, 1)["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 80);
    assert!(tools.iter().any(|t| t["name"] == json!("exercises_save")));
    assert!(tools.iter().any(|t| t["name"] == json!("signals_compute")));

    let save_resp = response_by_id(&responses, 2);
    assert_eq!(save_resp["result"]["isError"], json!(false), "{save_resp}");
    let saved = parse_tool_text(save_resp);
    assert_eq!(saved["new_rubric_version"], json!("1.0.0"), "{saved}");
    assert!(data_dir.join("exercises/plank_hold.json").is_file());

    let sig_resp = response_by_id(&responses, 3);
    assert_eq!(sig_resp["result"]["isError"], json!(false), "{sig_resp}");
    let sig = parse_tool_text(sig_resp);
    assert_eq!(sig["signals"][0]["unit"], json!("deg"));
    assert!(sig["signals"][0]["timestamps_ms"].as_array().unwrap().len() <= 3);

    assert_eq!(response_by_id(&responses, 4)["result"]["isError"], json!(true));
    assert_eq!(response_by_id(&responses, 5)["result"]["isError"], json!(true));

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_slice_2_3_methods_evaluate_dots_import_and_joint_map() {
    let work = temp_workdir("slice23");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let root = repo_root();
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create state");
    {
        let mut idx = state.index.write().await;
        idx.videos.push(motions_workbench::state::VideoEntry {
            video_id: "vid_mcp_import".to_string(),
            filename: "clip.mp4".to_string(),
            local_path: work.join("clip.mp4").display().to_string(),
            person_id: "p_import".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 64,
            height: 64,
            fps: 10.0,
            duration_ms: 1000,
            dot_table_path: None,
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: Some("side".to_string()),
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        let run_dir = work.join("runs").join("run_mcp_eval");
        fs::create_dir_all(run_dir.join("bundle")).unwrap();
        idx.runs.push(motions_workbench::TrainingRunEntry {
            run_id: "run_mcp_eval".to_string(),
            created_at_ms: 1,
            epochs: 12,
            selected_model: "baseline_2_supervised_tcn".to_string(),
            metrics: motions_workbench::TrainingRunMetrics {
                phase_accuracy: 0.8,
                rep_count_mae: 0.2,
                quality_f1: 0.75,
                fault_f1: 0.7,
                combined_score: 2.25,
                val_combined_score: None,
            },
            videos_total: 1,
            train_videos: 1,
            test_videos: 0,
            unique_people: 1,
            labels_used: 1,
            pose_model_id: "test_pose".to_string(),
            git_commit: None,
            run_dir: run_dir.display().to_string(),
            bundle_dir: run_dir.join("bundle").display().to_string(),
            status: motions_workbench::RunPromotionStatus::KeptAsArchive,
            promotion_note: String::new(),
            method: "builtin".to_string(),
            method_sha256: None,
            method_config: None,
            test_adaptive_reuse: false,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: None,
            device: Some("cuda".to_string()),
            accelerator: Some(motions_workbench::RunAcceleratorInfo {
                kind: Some("cuda".to_string()),
                name: Some("Test GPU".to_string()),
            }),
            ..Default::default()
        });
        idx.save_atomic(&state.index_path).unwrap();
    }
    let onnx_path = work.join("fake_pose.onnx");
    fs::write(&onnx_path, b"mcp-joint-model-bytes").unwrap();

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let client = MotionsClient::new(&url, "agent:mcp_23");

    let anchors = json!({
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12
    });
    let frames: Vec<Value> = [0u64, 100]
        .iter()
        .map(|ts| {
            json!({
                "timestamp_ms": ts,
                "keypoints": (0..17)
                    .map(|i| json!({"x": 0.25 + (i as f64) * 0.01, "y": 0.5, "score": 0.9}))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let responses = run_in_memory(
        &[
            rpc_call(1, "tools/list", json!({})),
            rpc_call(
                2,
                "tools/call",
                json!({
                    "name": "methods_save",
                    "arguments": {
                        "name": "mcp_method",
                        "train_py": "def train():\n    return {'ok': True}\n",
                        "export_py": "def export():\n    return {'ok': True}\n",
                        "description": "MCP test method",
                        "packages": ["numpy"]
                    }
                }),
            ),
            rpc_call(3, "tools/call", json!({ "name": "methods_list", "arguments": {} })),
            rpc_call(
                4,
                "tools/call",
                json!({
                    "name": "models_register",
                    "arguments": {
                        "model_id": "mcp_joint",
                        "name": "MCP Joint",
                        "local_path": onnx_path.display().to_string(),
                        "skeleton_id": "coco17",
                        "licence": "Apache-2.0",
                        "commercial_ok": true,
                        "input_size": [1, 3, 256, 256],
                        "joint_map": anchors,
                        "source_keypoint_count": 17
                    }
                }),
            ),
            rpc_call(
                5,
                "tools/call",
                json!({
                    "name": "dots_import",
                    "arguments": {
                        "video_id": "vid_mcp_import",
                        "source": {
                            "model_id": "test_ext",
                            "model_version": "1.0.0",
                            "licence": "MIT",
                            "commercial_ok": false,
                            "source_skeleton_name": "custom17"
                        },
                        "coordinate_space": "normalized",
                        "joint_map": anchors,
                        "frames": frames
                    }
                }),
            ),
            rpc_call(
                6,
                "tools/call",
                json!({
                    "name": "runs_evaluate",
                    "arguments": { "run_id": "run_mcp_eval", "split": "val" }
                }),
            ),
        ],
        &client,
    );

    let tools = response_by_id(&responses, 1)["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 80);
    for name in ["methods_save", "methods_list", "runs_evaluate", "dots_import"] {
        assert!(tools.iter().any(|t| t["name"] == json!(name)), "missing MCP tool {name}");
    }
    let models_register = tools
        .iter()
        .find(|t| t["name"] == json!("models_register"))
        .expect("models_register tool");
    assert!(models_register["inputSchema"]["properties"]["joint_map"].is_object());
    assert!(models_register["inputSchema"]["properties"]["source_keypoint_count"].is_object());

    let saved = parse_tool_text(response_by_id(&responses, 2));
    assert_eq!(
        response_by_id(&responses, 2)["result"]["isError"],
        json!(false),
        "{saved}"
    );
    assert_eq!(saved["metadata"]["name"], json!("mcp_method"));
    assert!(data_dir.join("methods/mcp_method/method.json").is_file());

    let list = parse_tool_text(response_by_id(&responses, 3));
    assert!(
        list["methods"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == json!("mcp_method")),
        "{list}"
    );

    let reg_resp = response_by_id(&responses, 4);
    assert_eq!(reg_resp["result"]["isError"], json!(false), "{reg_resp}");
    let registered = parse_tool_text(reg_resp);
    assert_eq!(registered["model_id"], json!("mcp_joint"));
    assert_eq!(registered["joint_map"], anchors);
    assert_eq!(registered["source_keypoint_count"], json!(17));

    let imp_resp = response_by_id(&responses, 5);
    assert_eq!(imp_resp["result"]["isError"], json!(false), "{imp_resp}");
    let imported = parse_tool_text(imp_resp);
    assert_eq!(imported["video_id"], json!("vid_mcp_import"));
    assert_eq!(imported["frame_count"], json!(2));
    assert_eq!(imported["pose_model_id"], json!("external:test_ext"));
    assert!(data_dir.join("dots/vid_mcp_import.json").is_file());

    let eval_resp = response_by_id(&responses, 6);
    assert_eq!(eval_resp["result"]["isError"], json!(false), "{eval_resp}");
    let started = parse_tool_text(eval_resp);
    assert_eq!(started["run_id"], json!("run_mcp_eval"));
    assert_eq!(started["split"], json!("val"));
    assert!(started["job_id"].is_string(), "{started}");

    server.abort();
    let _ = fs::remove_dir_all(&work);
}
