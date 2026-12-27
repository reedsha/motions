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
        not_sure: NotSureFlags { low_confidence_fraction: 0.0, reasons: vec![] },
        rubric: rubric_json,
        warnings: vec![],
        card_sha256: sha.to_string(),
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
            {"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.9, "reason": "Knees track over toes on all tiles"},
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
                "arguments": { "model": "mcp-vision-model-a", "include_images": true }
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
                    "faults": [{"fault_id": "knee_valgus", "verdict": "yes", "reason": "bad missing frame"}]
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
    assert_eq!(tools.len(), 27);

    // pipeline_status
    assert_eq!(response_by_id(&responses, 3)["result"]["isError"], json!(false));
    let status = parse_tool_text(response_by_id(&responses, 3));
    assert!(status["steps"].is_array());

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
    assert_eq!(task_info["lease"]["actor"], json!("agent:mcp_test"));
    assert!(task_info["rubric"].is_object());
    assert!(task_info["instructions"].as_str().unwrap().contains("label_submit"));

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
