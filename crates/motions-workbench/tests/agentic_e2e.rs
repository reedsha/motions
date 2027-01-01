//! Step 9 — Automated end-to-end proof of the entire agentic pipeline on isolated temp data.
//!
//! Drives one live workbench server (bound to an ephemeral `127.0.0.1:0` port, with
//! `--data-dir` / `--bundle-dir` equivalents pointing into a fresh temp workspace and
//! `repo_root` at the real repo root so `rubrics/` and `training/` are found) through:
//!
//! import dataset -> register COCO-17 dot tables -> auto person-level splits -> rep task cards
//! (with deterministic `card_sha256`) -> two-model batch autolabel against a local mock
//! OpenAI-compatible server -> gold import on test-split reps -> calibration (`apply: false`)
//! -> test-split lock (409 on test->train move) -> real Python `train_and_eval.py` benchmark ->
//! agent audit log -> real `motions` CLI front door.
//!
//! Nothing touches `workbench_data/`, `bundle/`, `training/artifacts/`, or `rubrics/*.json`:
//! all outputs land in the temp workspace, which is deleted on completion (and on panic).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::response::IntoResponse;
use motions_core::{
    BoundingBox, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId,
};
use motions_inference::write_dot_table;
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Cleans up spawned tasks and the entire temp workspace even if an assertion panics.
struct TempWorkspace {
    dir: PathBuf,
    handles: Vec<tokio::task::JoinHandle<()>>,
}

impl TempWorkspace {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "motions_agentic_e2e_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp workspace dir");
        Self { dir, handles: Vec::new() }
    }

    fn push_handle(&mut self, handle: tokio::task::JoinHandle<()>) {
        self.handles.push(handle);
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        for h in self.handles.drain(..) {
            h.abort();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct RawResponse {
    status: u16,
    body: Vec<u8>,
}

impl RawResponse {
    fn json(&self) -> Value {
        let text = std::str::from_utf8(&self.body)
            .unwrap_or_else(|_| panic!("response body is not UTF-8 (status {}): {:?}", self.status, self.body));
        serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("invalid JSON ({e}) from status {}: {text}", self.status))
    }
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    actor: &str,
    body: Option<&Value>,
) -> RawResponse {
    let mut stream = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect to live workbench server");
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Motions-Actor: {actor}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.expect("write HTTP request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read HTTP response");

    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header terminator");
    let head_str = String::from_utf8_lossy(&raw[..sep]).to_string();
    let mut lines = head_str.lines();
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .expect("numeric HTTP status");
    let is_chunked = lines.any(|l| {
        l.to_ascii_lowercase().starts_with("transfer-encoding:")
            && l.to_ascii_lowercase().contains("chunked")
    });
    let body_bytes = raw[sep + 4..].to_vec();
    let final_body = if is_chunked { decode_chunked(&body_bytes) } else { body_bytes };
    RawResponse { status, body: final_body }
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(nl) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = String::from_utf8_lossy(&raw[pos..pos + nl]);
        let hex_part = size_str.split(';').next().unwrap_or("0").trim();
        let Ok(size) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        pos += nl + 2;
        if size == 0 || pos + size > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2;
    }
    out
}

/// Waits for a background job to reach `JobStatus::Succeeded` (`"succeeded"` in JSON).
async fn wait_job_succeeded(addr: SocketAddr, job_id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let resp = http_req(addr, "GET", &format!("/api/jobs/{job_id}"), "agent:e2e", None).await;
        assert_eq!(resp.status, 200, "GET /api/jobs/{job_id} status {}", resp.status);
        let job = resp.json();
        match job["status"].as_str().unwrap_or("") {
            "succeeded" => return job,
            "failed" => panic!("job {job_id} failed: {job:#}"),
            _ => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for job {job_id}: {job}"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

async fn run_job_and_wait(addr: SocketAddr, path: &str, body: &Value) -> Value {
    let resp = http_req(addr, "POST", path, "agent:e2e", Some(body)).await;
    assert_eq!(
        resp.status,
        202,
        "POST {path} expected 202 Accepted, got {}: {}",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
    let job_id = resp.json()["job_id"]
        .as_str()
        .expect("job_id string in job start response")
        .to_string();
    wait_job_succeeded(addr, &job_id).await
}

fn card_sha_map(cards: &Value, data_dir: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for c in cards.as_array().expect("cards JSON array") {
        let rep_id = c["rep_id"].as_str().expect("rep_id string").to_string();
        let sha = c["card_sha256"].as_str().expect("card_sha256 string");
        assert_eq!(sha.len(), 64, "card_sha256 must be 64 hex chars: {sha}");
        assert!(sha.chars().all(|ch| ch.is_ascii_hexdigit()), "hex sha: {sha}");

        // Independently recompute card_sha256 over grid.png + chart.png + metrics.json.
        let card_dir = data_dir.join("label_tasks").join(&rep_id);
        let mut h = Sha256::new();
        for name in ["grid.png", "chart.png", "metrics.json"] {
            h.update(fs::read(card_dir.join(name)).expect("read card file for sha256"));
        }
        let expected = format!("{:x}", h.finalize());
        assert_eq!(sha, expected, "card_sha256 mismatch for {rep_id}");

        map.insert(rep_id, sha.to_string());
    }
    map
}

fn leg_points(ax: f32, ay: f32, theta_deg: f32, shift: f32, lt: f32, ls: f32) -> ([f32; 2], [f32; 2]) {
    let th = theta_deg.to_radians();
    let d = (lt * lt + ls * ls - 2.0 * lt * ls * th.cos()).sqrt();
    let sh = shift.clamp(-0.85 * d, 0.85 * d);
    let hy = ay - (d * d - sh * sh).max(1.0).sqrt();
    let hx = ax - sh;
    let (dx, dy) = (ax - hx, ay - hy);
    let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
    let a = (lt * lt - ls * ls + dist * dist) / (2.0 * dist);
    let h = (lt * lt - a * a).max(0.0).sqrt();
    let mx = hx + a * dx / dist;
    let my = hy + a * dy / dist;
    let (px, py) = (dy / dist, -dx / dist);
    ([hx, hy], [mx + h * px, my + h * py])
}

/// Deterministic COCO-17 squat dot table in 320x240 pixel space: 3 cosine dips per 3 s clip
/// (900 ms period, ~172 -> ~88 deg mean knee angle). Clean on every squat code fault:
/// shallow depth (< 105 deg threshold never crossed below ~88), torso lean (~32 deg max vs
/// 45 deg limit), and knee L/R symmetry (~4 deg vs 15 deg limit), with high-confidence joints
/// well inside the frame (so `overall = "good"` from the mock LLM never contradicts code).
fn make_squat_dot_table(video_id: &str, person_id: &str) -> DotTable {
    let skeleton = SkeletonId::Coco17;
    let period_ms: u64 = 900;
    let mut frames = Vec::with_capacity(90);
    for i in 0..90u64 {
        let ts = (i * 1000) / 30;
        let phase = ((ts % period_ms) as f32 / period_ms as f32) * std::f32::consts::TAU;
        let theta_mean = 172.0 - 42.0 * (1.0 - phase.cos());
        let depth = (172.0 - theta_mean) / 84.0;
        let theta_l = theta_mean - 2.0 * depth;
        let theta_r = theta_mean + 2.0 * depth;

        let ay = 212.0f32;
        let (hl, kl) = leg_points(132.0, ay, theta_l, 7.0, 45.0, 43.0);
        let (hr, kr) = leg_points(156.0, ay, theta_r, 7.5, 45.0, 43.0);
        let tilt = (5.0 + 0.32 * (172.0 - theta_mean)).to_radians();
        let (tdx, tdy) = (48.0 * tilt.sin(), -48.0 * tilt.cos());
        let (sl, sr) = ([hl[0] + tdx, hl[1] + tdy], [hr[0] + tdx, hr[1] + tdy]);
        let mx = (sl[0] + sr[0]) * 0.5;
        let my = (sl[1] + sr[1]) * 0.5;
        let nose = [mx + 8.0 * tilt.sin(), my - 13.0 * tilt.cos()];

        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.98); 17];
        kps[0] = Keypoint::new(nose[0], nose[1], 0.98);
        kps[1] = Keypoint::new(nose[0] + 3.0, nose[1] - 2.0, 0.97);
        kps[2] = Keypoint::new(nose[0] - 3.0, nose[1] - 2.0, 0.97);
        kps[3] = Keypoint::new(nose[0] + 5.0, nose[1] + 1.0, 0.97);
        kps[4] = Keypoint::new(nose[0] - 5.0, nose[1] + 1.0, 0.97);
        kps[5] = Keypoint::new(sl[0], sl[1], 0.99);
        kps[6] = Keypoint::new(sr[0], sr[1], 0.99);
        kps[7] = Keypoint::new(sl[0] + 10.0, sl[1] + 19.0, 0.96);
        kps[8] = Keypoint::new(sr[0] + 9.0, sr[1] + 19.0, 0.96);
        kps[9] = Keypoint::new(sl[0] + 21.0, sl[1] + 31.0, 0.95);
        kps[10] = Keypoint::new(sr[0] + 20.0, sr[1] + 31.0, 0.95);
        kps[11] = Keypoint::new(hl[0], hl[1], 0.99);
        kps[12] = Keypoint::new(hr[0], hr[1], 0.99);
        kps[13] = Keypoint::new(kl[0], kl[1], 0.98);
        kps[14] = Keypoint::new(kr[0], kr[1], 0.98);
        kps[15] = Keypoint::new(132.0, ay, 0.98);
        kps[16] = Keypoint::new(156.0, ay, 0.98);

        let (mut x1, mut y1, mut x2, mut y2) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for kp in &kps {
            x1 = x1.min(kp.x);
            y1 = y1.min(kp.y);
            x2 = x2.max(kp.x);
            y2 = y2.max(kp.y);
        }

        frames.push(DotTableFrame {
            frame_index: i,
            timestamp_ms: ts,
            person_bbox: Some(BoundingBox::new(x1 - 8.0, y1 - 8.0, x2 + 8.0, y2 + 8.0, 0.98)),
            keypoints: kps,
        });
    }

    DotTable {
        header: DotTableHeader {
            video_id: video_id.to_string(),
            person_id: person_id.to_string(),
            source_fps: 30.0,
            width: 320,
            height: 240,
            duration_ms: 3000,
            skeleton_id: skeleton,
            joint_names: skeleton.joint_names().iter().map(|s| s.to_string()).collect(),
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: "e2e_fixture_pose_movenet17".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "a".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames,
    }
}

fn llm_answer_text(model: &str, user_prompt: &str) -> String {
    // Like a well-behaved vision reviewer, answer exactly `llm_faults_to_answer` from the
    // prompt (view-excluded faults such as front-only knee_valgus on side cards are omitted).
    const MARKER: &str = "LLM FAULTS YOU MUST JUDGE (`llm_faults_to_answer` — one `faults` entry per ID below):\n";
    const END_MARKER: &str = "\nRubric details for each LLM fault:";
    let requested_ids: Vec<String> = user_prompt
        .split_once(MARKER)
        .and_then(|(_, tail)| tail.split_once(END_MARKER).map(|(json_part, _)| json_part))
        .and_then(|json_part| serde_json::from_str::<Vec<String>>(json_part.trim()).ok())
        .unwrap_or_else(|| vec!["heel_lift".to_string(), "rounded_back".to_string()]);
    let candidate = [
        json!({"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.95, "evidence_frame": Value::Null, "reason": "Knees track in line with second toes across all tiles"}),
        json!({"fault_id": "heel_lift", "verdict": "no", "confidence": 0.95, "evidence_frame": Value::Null, "reason": "Both heels remain planted flat on the ground"}),
        json!({"fault_id": "rounded_back", "verdict": "no", "confidence": 0.95, "evidence_frame": Value::Null, "reason": "Lower back keeps a neutral curve at the bottom"}),
    ];
    let faults: Vec<Value> = requested_ids
        .iter()
        .map(|fid| {
            candidate
                .iter()
                .find(|f| f["fault_id"] == json!(fid))
                .cloned()
                .unwrap_or_else(|| json!({"fault_id": fid, "verdict": "no", "confidence": 0.9, "evidence_frame": Value::Null, "reason": "No visible form fault in the reviewed keyframes"}))
        })
        .collect();
    json!({
        "overall": "good",
        "boundaries_ok": true,
        "notes": format!("Clean squat verdict from local mock {model}"),
        "faults": faults
    })
    .to_string()
}

#[derive(Debug, Clone)]
struct MockCall {
    path: String,
    model: String,
    auth: Option<String>,
}

async fn mock_openai_handler(
    axum::extract::State(calls): axum::extract::State<Arc<Mutex<Vec<MockCall>>>>,
    req: axum::extract::Request,
) -> axum::response::Response {
    let path = req.uri().path().to_string();
    let auth = req
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024)
        .await
        .expect("read mock request body");
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();

    calls.lock().expect("mock calls mutex").push(MockCall {
        path: path.clone(),
        model: model.clone(),
        auth,
    });

    let user_prompt = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["role"] == json!("user"))
        .map(|m| match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
            _ => String::new(),
        })
        .unwrap_or_default();
    let content = llm_answer_text(&model, &user_prompt);
    axum::Json(json!({
        "id": "chatcmpl-e2e-local-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [ { "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" } ]
    }))
    .into_response()
}

fn find_motions_cli_binary() -> Option<PathBuf> {
    if let Some(p) = option_env!("CARGO_BIN_EXE_motions") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let exe_name = if cfg!(windows) {
        "motions.exe"
    } else {
        "motions"
    };
    // Sibling of the `motions-workbench` binary inside `target/debug/` (built by `cargo test --workspace`).
    if let Some(sibling_dir) = Path::new(env!("CARGO_BIN_EXE_motions-workbench")).parent() {
        let sibling = sibling_dir.join(exe_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    // Fallback for custom CARGO_TARGET_DIR layouts.
    if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        let cand = PathBuf::from(target_dir).join("debug").join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

async fn run_motions_cli(bin: &Path, server_url: &str, actor: &str, args: &[&str]) -> Value {
    let mut full_args = vec![
        "--server".to_string(),
        server_url.to_string(),
        "--actor".to_string(),
        actor.to_string(),
    ];
    full_args.extend(args.iter().map(|s| (*s).to_string()));
    let out = tokio::process::Command::new(bin)
        .args(&full_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .expect("spawn real `motions` CLI binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.code() == Some(0),
        "`motions {:?}` exited {:?}\nstdout: {stdout}\nstderr: {stderr}",
        args,
        out.status.code()
    );
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("`motions {:?}` stdout not JSON ({e}): {stdout}", args))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agentic_pipeline_end_to_end_proof() {
    let root = repo_root();
    let mut ws = TempWorkspace::new();

    // Snapshot repo rubric files so we can prove `apply: false` leaves them byte-identical.
    let rubrics_dir = root.join("rubrics");
    let mut repo_rubrics_before: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for entry in fs::read_dir(&rubrics_dir).expect("read repo rubrics dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            let key = path.file_name().unwrap().to_string_lossy().to_string();
            repo_rubrics_before.insert(key, fs::read(&path).unwrap());
        }
    }

    // -----------------------------------------------------------------------
    // 1. Temp workspace: 3 real ffmpeg `testsrc` videos + dataset manifest + live server.
    // -----------------------------------------------------------------------
    let videos_dir = ws.dir.join("videos");
    fs::create_dir_all(&videos_dir).unwrap();
    let people = ["p_train_1", "p_train_2", "p_test_1"];
    let mut manifest_videos = Vec::new();
    for (idx, person) in people.iter().enumerate() {
        let mp4 = videos_dir.join(format!("{person}_squat.mp4"));
        let status = tokio::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x240:rate=30",
                "-t",
                "3",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&mp4)
            .status()
            .await
            .expect("spawn ffmpeg testsrc");
        assert!(status.success(), "ffmpeg failed to create {mp4:?}");
        manifest_videos.push(json!({
            "path": format!("videos/{person}_squat.mp4"),
            "person_id": person,
            "exercise_id": "squat",
            "camera_view": "side",
            "is_reference": idx == 0,
        }));
    }
    let manifest_path = ws.dir.join("dataset_manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&json!({
            "dataset": "e2e_public_test",
            "licence": "CC-BY-4.0",
            "commercial_ok": true,
            "videos": manifest_videos,
        }))
        .unwrap(),
    )
    .unwrap();

    let data_dir = ws.dir.join("workbench_data");
    let bundle_dir = ws.dir.join("bundle");
    fs::create_dir_all(&bundle_dir).unwrap();
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        bundle_dir.clone(),
    )
    .expect("create isolated AppState");
    assert_eq!(state.data_dir, data_dir);
    assert_eq!(state.bundle_dir, bundle_dir);
    assert_eq!(state.repo_root, root);
    assert!(state.index_path.starts_with(&data_dir));

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral 127.0.0.1:0");
    let addr = listener.local_addr().unwrap();
    let wb_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve workbench");
    });
    ws.push_handle(wb_handle);

    // POST /api/datasets/import -> 3 videos imported with licence metadata.
    let imp = http_req(
        addr,
        "POST",
        "/api/datasets/import",
        "agent:e2e",
        Some(&json!({ "manifest_path": manifest_path.to_string_lossy() })),
    )
    .await;
    assert_eq!(
        imp.status,
        200,
        "dataset import failed: {}",
        String::from_utf8_lossy(&imp.body)
    );
    let imp_json = imp.json();
    assert_eq!(imp_json["imported"].as_array().map(Vec::len), Some(3), "{imp_json}");
    assert_eq!(imp_json["skipped"].as_array().map(Vec::len), Some(0));
    assert_eq!(imp_json["errors"].as_array().map(Vec::len), Some(0));

    let idx_resp = http_req(addr, "GET", "/api/index", "agent:e2e", None).await;
    assert_eq!(idx_resp.status, 200);
    let videos = idx_resp.json()["videos"].as_array().unwrap().clone();
    assert_eq!(videos.len(), 3, "expected exactly 3 imported videos");
    let mut by_person: BTreeMap<String, (String, String)> = BTreeMap::new();
    for v in &videos {
        assert_eq!(v["dataset"], json!("e2e_public_test"), "dataset tag on {v}");
        assert_eq!(v["licence"], json!("CC-BY-4.0"), "licence tag on {v}");
        assert_eq!(v["commercial_ok"], json!(true), "commercial_ok tag on {v}");
        assert_eq!(v["exercise_id"], json!("squat"));
        assert_eq!(v["camera_view"], json!("side"));
        assert_eq!(v["width"], json!(320));
        assert_eq!(v["height"], json!(240));
        let person = v["person_id"].as_str().unwrap().to_string();
        let vid_id = v["video_id"].as_str().unwrap().to_string();
        assert!(people.contains(&person.as_str()), "unexpected person {person}");
        by_person.insert(person, (vid_id, v["filename"].as_str().unwrap().to_string()));
    }
    assert_eq!(by_person.len(), 3, "3 distinct people imported");

    // Write deterministic COCO-17 dot tables into <temp data dir>/dots/ and register them
    // on the imported videos in the live server's project index (no network pose download).
    for (person, (vid_id, _)) in &by_person {
        let dot_path = data_dir.join("dots").join(format!("{vid_id}.json"));
        let table = make_squat_dot_table(vid_id, person);
        write_dot_table(&dot_path, &table).expect("write valid COCO-17 dot table");
        {
            let mut idx = state.index.write().await;
            let v = idx
                .videos
                .iter_mut()
                .find(|v| &v.video_id == vid_id)
                .expect("video in index");
            v.dot_table_path = Some(dot_path.display().to_string());
            idx.save_atomic(&state.index_path).expect("persist dot_table_path");
        }

        let dots_http = http_req(
            addr,
            "GET",
            &format!("/api/videos/{vid_id}/dots"),
            "agent:e2e",
            None,
        )
        .await;
        assert_eq!(dots_http.status, 200, "GET dots for {vid_id}");
        assert_eq!(dots_http.json()["header"]["skeleton_id"], json!("coco17"));
        assert_eq!(dots_http.json()["header"]["person_id"], json!(person));
        assert_eq!(dots_http.json()["frames"].as_array().map(Vec::len), Some(90));
    }

    // -----------------------------------------------------------------------
    // 2. POST /api/splits/auto -> strict person-level split health OK, train & test non-empty.
    // -----------------------------------------------------------------------
    let auto = http_req(
        addr,
        "POST",
        "/api/splits/auto",
        "agent:e2e",
        // 3 people with train_ratio 0.67, val_ratio 0.0 -> round(2.01)=2 train people, 1 test person.
        Some(&json!({ "train_ratio": 0.67, "val_ratio": 0.0, "seed": 42 })),
    )
    .await;
    assert_eq!(auto.status, 200, "auto splits failed: {}", String::from_utf8_lossy(&auto.body));
    let auto_json = auto.json();
    assert_eq!(auto_json["split_health"]["ok"], json!(true), "{auto_json}");
    assert_eq!(auto_json["split_health"]["error"], Value::Null);
    let assigned_videos = auto_json["videos"].as_array().unwrap();
    let train_videos: Vec<&Value> = assigned_videos
        .iter()
        .filter(|v| v["split"] == json!("train"))
        .collect();
    let test_videos: Vec<&Value> = assigned_videos
        .iter()
        .filter(|v| v["split"] == json!("test"))
        .collect();
    assert!(!train_videos.is_empty(), "train split must be non-empty");
    assert!(!test_videos.is_empty(), "test split must be non-empty");
    assert_eq!(train_videos.len() + test_videos.len(), 3, "all 3 videos split into train/test");
    let train_people: BTreeSet<&str> = train_videos.iter().map(|v| v["person_id"].as_str().unwrap()).collect();
    let test_people: BTreeSet<&str> = test_videos.iter().map(|v| v["person_id"].as_str().unwrap()).collect();
    assert!(train_people.is_disjoint(&test_people), "strict person-level splits: no shared people");

    // -----------------------------------------------------------------------
    // 3. POST /api/jobs/reps -> task cards for all 3 videos, squat rubric, deterministic sha.
    // -----------------------------------------------------------------------
    let reps_job = run_job_and_wait(addr, "/api/jobs/reps", &json!({ "keyframes": 9, "overwrite": true })).await;
    assert_eq!(reps_job["kind"], json!("reps"));

    let cards_resp = http_req(addr, "GET", "/api/reps", "agent:e2e", None).await;
    assert_eq!(cards_resp.status, 200);
    let cards = cards_resp.json();
    let cards_arr = cards.as_array().expect("GET /api/reps returns array");
    assert!(cards_arr.len() >= 3, "expected >=3 rep cards, got {}", cards_arr.len());
    let card_video_ids: BTreeSet<&str> = cards_arr.iter().map(|c| c["video_id"].as_str().unwrap()).collect();
    let expected_vid_ids: BTreeSet<&str> = by_person.values().map(|(id, _)| id.as_str()).collect();
    assert_eq!(card_video_ids, expected_vid_ids, "task cards exist for all 3 videos");

    for c in cards_arr {
        assert_eq!(c["exercise_id"], json!("squat"));
        assert_eq!(c["dataset"], json!("e2e_public_test"));
        assert_eq!(c["licence"], json!("CC-BY-4.0"));
        assert_eq!(c["rubric"]["exercise_id"], json!("squat"));
        assert_eq!(c["rubric"]["rubric_version"], json!("1.0.0"));
        assert!(c["rubric"]["faults"].as_array().is_some_and(|a| a.len() == 6), "6 squat rubric faults in {c}");
        let code_faults = c["rubric"]["code_faults"].as_array().expect("code_faults array");
        assert!(!code_faults.is_empty(), "code fault evaluations populated");
        assert!(
            code_faults.iter().all(|cf| cf["verdict"] != json!("yes")),
            "clean synthetic squat must not trigger code faults: {code_faults:#?}"
        );
    }

    let sha_map_1 = card_sha_map(&cards, &data_dir);
    let reps_job_2 = run_job_and_wait(addr, "/api/jobs/reps", &json!({ "keyframes": 9, "overwrite": true })).await;
    assert_eq!(reps_job_2["status"], json!("succeeded"));
    let cards_2 = http_req(addr, "GET", "/api/reps", "agent:e2e", None).await.json();
    let sha_map_2 = card_sha_map(&cards_2, &data_dir);
    assert_eq!(sha_map_1, sha_map_2, "card_sha256 is deterministic across card rebuilds");

    // -----------------------------------------------------------------------
    // 4. Local mock OpenAI-compatible server + two batch autolabel runs (model-a, model-b).
    // -----------------------------------------------------------------------
    let mock_calls: Arc<Mutex<Vec<MockCall>>> = Arc::new(Mutex::new(Vec::new()));
    let mock_app = axum::Router::new()
        .fallback(mock_openai_handler)
        .with_state(mock_calls.clone());
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_url = format!("http://127.0.0.1:{}", mock_listener.local_addr().unwrap().port());
    let mock_handle = tokio::spawn(async move {
        axum::serve(mock_listener, mock_app).await.expect("serve mock LLM");
    });
    ws.push_handle(mock_handle);

    let api_key = "e2e-local-mock-secret-key-12345";
    let env_name = format!("MOTIONS_TEST_AGENTIC_E2E_KEY_{}", std::process::id());
    // SAFETY: unique env var name per test process; set before autolabel jobs read it.
    unsafe { std::env::set_var(&env_name, api_key) };

    for model in ["model-a", "model-b"] {
        let job = run_job_and_wait(
            addr,
            "/api/jobs/autolabel",
            &json!({
                "provider": "openai_compat",
                "model": model,
                "api_key_env": env_name,
                "base_url": format!("{mock_url}/v1"),
                "exercise_id": "squat",
                "max_tasks": 100,
                "max_retries": 1,
                "delay_ms": 0,
                "actor": format!("agent:autolabel-{model}"),
            }),
        )
        .await;
        assert_eq!(job["kind"], json!("autolabel"));
        let logs: Vec<&str> = job["logs"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert!(
            logs.iter().any(|l| l.contains("failed 0") && l.contains("labeled ")),
            "autolabel run for {model} should label with 0 failures: {logs:?}"
        );
        assert!(!job.to_string().contains(api_key), "autolabel job must not leak API key");
    }

    let summary = http_req(addr, "GET", "/api/label-tasks/summary", "agent:e2e", None).await.json();
    assert_eq!(summary["disputed"], json!(0), "no disputed labels: {summary}");
    assert!(summary["accepted"].as_u64().unwrap_or(0) >= 3, "accepted >= 3: {summary}");
    assert_eq!(summary["pending"], json!(0), "all cards labeled after 2 runs: {summary}");
    assert_eq!(summary["proposed"], json!(0), "all proposals promoted to accepted: {summary}");
    assert_eq!(
        summary["accepted"].as_u64().unwrap() as usize,
        cards_arr.len(),
        "every rep card accepted by 2-model consensus"
    );

    {
        let calls = mock_calls.lock().unwrap();
        for model in ["model-a", "model-b"] {
            let model_calls: Vec<&MockCall> = calls.iter().filter(|c| c.model == model).collect();
            assert!(model_calls.len() >= 3, "mock server called for {model}: {calls:?}");
            for mc in &model_calls {
                assert_eq!(mc.path, "/v1/chat/completions");
                assert_eq!(mc.auth.as_deref(), Some(format!("Bearer {api_key}").as_str()));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. Gold import on test-split reps -> calibrate (apply:false) -> calibration accuracy 1.0.
    // -----------------------------------------------------------------------
    let test_video = test_videos[0];
    let test_video_id = test_video["video_id"].as_str().unwrap();
    let test_cards: Vec<&Value> = cards_arr
        .iter()
        .filter(|c| c["video_id"] == json!(test_video_id))
        .collect();
    assert!(!test_cards.is_empty(), "test video has rep cards for gold import");

    let gold_labels: Vec<Value> = test_cards
        .iter()
        .map(|c| {
            // Gold annotates only view-applicable LLM faults (front-only knee_valgus is
            // masked not_applicable on side-view cards and excluded from calibration keys).
            let active_ids: std::collections::BTreeSet<&str> = c["rubric"]["llm_faults_to_answer"]
                .as_array()
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_else(|| ["heel_lift", "rounded_back"].into_iter().collect());
            let all_faults = [
                json!({"fault_id": "knee_valgus", "verdict": "no", "reason": "Expert: knees aligned over toes"}),
                json!({"fault_id": "heel_lift", "verdict": "no", "reason": "Expert: heels flat throughout"}),
                json!({"fault_id": "rounded_back", "verdict": "no", "reason": "Expert: neutral lumbar spine"}),
            ];
            let faults: Vec<Value> = all_faults
                .into_iter()
                .filter(|f| active_ids.contains(f["fault_id"].as_str().unwrap_or("")))
                .collect();
            json!({
                "rep_id": c["rep_id"],
                "video_id": test_video_id,
                "start_ms": c["rep"]["start_ms"],
                "end_ms": c["rep"]["end_ms"],
                "overall": "good",
                "faults": faults,
                "notes": "Synthetic dataset-expert gold annotation for e2e test-split reps"
            })
        })
        .collect();
    let gold_import = http_req(
        addr,
        "POST",
        "/api/labels/gold/import",
        "clinician:e2e_expert",
        Some(&json!({ "labels": gold_labels })),
    )
    .await;
    assert_eq!(
        gold_import.status,
        200,
        "gold import failed: {}",
        String::from_utf8_lossy(&gold_import.body)
    );
    assert_eq!(gold_import.json()["imported"], json!(test_cards.len()));
    assert_eq!(gold_import.json()["updated"], json!(test_cards.len()));
    for l in gold_import.json()["labels"].as_array().unwrap() {
        assert_eq!(l["status"], json!("gold"));
        assert_eq!(l["source"], json!("dataset_expert"));
        assert_eq!(l["submissions"].as_array().map(Vec::len), Some(2), "agent votes preserved");
    }

    let cal = http_req(
        addr,
        "POST",
        "/api/label-tasks/calibrate",
        "agent:e2e",
        Some(&json!({ "exercise_id": "squat", "kappa_threshold": 0.60, "min_samples": 1, "apply": false })),
    )
    .await;
    assert_eq!(cal.status, 200, "calibrate failed: {}", String::from_utf8_lossy(&cal.body));
    let cal_report = cal.json();
    assert_eq!(cal_report["applied"], json!(false));
    assert!(cal_report["check_reps"].as_u64().unwrap() >= 1, "non-empty check half: {cal_report}");
    assert_eq!(cal_report["total_gold_labels"], json!(test_cards.len()));

    let get_cal = http_req(addr, "GET", "/api/label-tasks/calibration", "agent:e2e", None).await;
    assert_eq!(get_cal.status, 200, "GET calibration must return 200");
    let saved_report = get_cal.json();
    // `CalibrationReport` stores per-metric `accuracy` (equal to `check.accuracy`) in `metrics[]`
    // for `"overall"` and each LLM fault. Agent consensus matches expert gold 100% here.
    let metrics = saved_report["metrics"].as_array().expect("calibration metrics array");
    assert!(!metrics.is_empty(), "calibration metrics populated");
    assert!(metrics.iter().any(|m| m["fault_id"] == json!("overall")));
    for m in metrics {
        let acc = m["accuracy"].as_f64().expect("metric accuracy number");
        assert!(
            (acc - 1.0).abs() < 1e-6,
            "expected accuracy == 1.0 for fault {}, got {acc} ({m})",
            m["fault_id"]
        );
        assert!(m["n_evaluated"].as_u64().unwrap() >= 1, "metric evaluated on >=1 pair: {m}");
    }

    // Repo rubrics must be completely untouched by apply:false calibration.
    for (name, bytes_before) in &repo_rubrics_before {
        assert_eq!(
            &fs::read(rubrics_dir.join(name)).unwrap(),
            bytes_before,
            "repo rubric {name} modified — apply:false must never touch repo rubrics"
        );
    }

    // -----------------------------------------------------------------------
    // 6. POST /api/splits/lock -> PATCH test video -> train returns 409 Conflict.
    // -----------------------------------------------------------------------
    let lock = http_req(addr, "POST", "/api/splits/lock", "agent:e2e", Some(&json!({}))).await;
    assert_eq!(lock.status, 200, "split lock failed: {}", String::from_utf8_lossy(&lock.body));
    assert_eq!(lock.json()["test_split_locked"], json!(true));
    assert_eq!(lock.json()["split_health"]["ok"], json!(true));

    let move_test_to_train = http_req(
        addr,
        "PATCH",
        &format!("/api/videos/{test_video_id}"),
        "agent:e2e",
        Some(&json!({ "split": "train" })),
    )
    .await;
    assert_eq!(
        move_test_to_train.status,
        409,
        "moving locked test video to train must return 409 Conflict, got {}: {}",
        move_test_to_train.status,
        String::from_utf8_lossy(&move_test_to_train.body)
    );
    assert_eq!(move_test_to_train.json()["test_split_locked"], json!(true));

    let idx_after_lock = http_req(addr, "GET", "/api/index", "agent:e2e", None).await.json();
    let test_video_after = idx_after_lock["videos"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["video_id"] == json!(test_video_id))
        .unwrap();
    assert_eq!(test_video_after["split"], json!("test"), "test video still in test on disk/memory");

    // -----------------------------------------------------------------------
    // 7. Real Python training run on temp index + temp out-dir (never training/artifacts).
    // -----------------------------------------------------------------------
    let index_path = data_dir.join("project_index.json");
    assert!(index_path.is_file(), "temp project_index.json persisted");
    let temp_artifacts = ws.dir.join("artifacts");
    let venv_python = if cfg!(windows) {
        root.join("training")
            .join(".venv")
            .join("Scripts")
            .join("python.exe")
    } else {
        root.join("training")
            .join(".venv")
            .join("bin")
            .join("python")
    };
    if !venv_python.is_file() {
        eprintln!(
            "skipping python training sub-step: {} not installed",
            venv_python.display()
        );
    } else {
        let train_out = tokio::time::timeout(
            Duration::from_secs(300),
            tokio::process::Command::new(&venv_python)
                .arg(root.join("training").join("train_and_eval.py"))
                .arg("--index-path")
                .arg(&index_path)
                .arg("--out-dir")
                .arg(&temp_artifacts)
                .arg("--epochs")
                .arg("2")
                .current_dir(&root)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("train_and_eval.py timed out after 300s")
        .expect("spawn training python train_and_eval.py");

        let train_stdout = String::from_utf8_lossy(&train_out.stdout);
        let train_stderr = String::from_utf8_lossy(&train_out.stderr);
        assert!(
            train_out.status.code() == Some(0),
            "train_and_eval.py failed (exit {:?})\nstdout:\n{train_stdout}\nstderr:\n{train_stderr}",
            train_out.status.code()
        );

        let bench_path = temp_artifacts.join("benchmark_report.json");
        assert!(bench_path.is_file(), "benchmark_report.json written inside temp out-dir");
        assert!(temp_artifacts.join("best_encoder.pt").is_file(), "best_encoder.pt written to temp out-dir");
        let bench_report: Value = serde_json::from_str(&fs::read_to_string(&bench_path).unwrap())
            .expect("parse benchmark_report.json");
        let label_summary = &bench_report["label_summary"];
        assert!(label_summary.is_object(), "benchmark report has label_summary: {bench_report}");
        assert_eq!(
            label_summary["test_split_used_gold_only"],
            json!(true),
            "test split uses gold-only labels: {label_summary}"
        );
        assert!(
            label_summary["used_for_training"].as_u64().unwrap_or(0) >= 3,
            "used_for_training >= 3: {label_summary}"
        );
        assert_eq!(label_summary["skipped_disputed"], json!(0));
    }

    // -----------------------------------------------------------------------
    // 8. GET /api/agent-log recorded the agent actions.
    // -----------------------------------------------------------------------
    let log_resp = http_req(addr, "GET", "/api/agent-log?limit=500", "agent:e2e", None).await;
    assert_eq!(log_resp.status, 200);
    let entries = log_resp.json();
    let log_entries = entries.as_array().expect("agent log is JSON array");
    assert!(log_entries.len() >= 10, "agent log recorded many actions: {}", log_entries.len());
    let logged_paths: BTreeSet<&str> = log_entries.iter().filter_map(|e| e["path"].as_str()).collect();
    for expected_path in [
        "/api/datasets/import",
        "/api/splits/auto",
        "/api/jobs/reps",
        "/api/jobs/autolabel",
        "/api/labels/gold/import",
        "/api/label-tasks/calibrate",
        "/api/splits/lock",
    ] {
        assert!(logged_paths.contains(expected_path), "agent log missing {expected_path}: {logged_paths:?}");
    }
    let logged_actors: BTreeSet<&str> = log_entries.iter().filter_map(|e| e["actor"].as_str()).collect();
    assert!(logged_actors.contains("agent:e2e"));
    assert!(logged_actors.contains("clinician:e2e_expert"));
    assert!(
        log_entries
            .iter()
            .any(|e| e["path"] == json!(format!("/api/videos/{test_video_id}")) && e["status"] == json!(409)),
        "409 test-split lock rejection recorded in audit log"
    );
    assert!(data_dir.join("agent_log.jsonl").is_file(), "agent_log.jsonl lives in temp data_dir");

    // -----------------------------------------------------------------------
    // 9. Real `motions` CLI front door against the live server (plus HTTP fallback note).
    // -----------------------------------------------------------------------
    let server_url = format!("http://127.0.0.1:{}", addr.port());
    if let Some(cli_bin) = find_motions_cli_binary() {
        let cli_status = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["status"]).await;
        assert!(cli_status["steps"].as_array().is_some_and(|a| a.len() == 8), "CLI status steps: {cli_status}");

        let cli_videos = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["videos", "list"]).await;
        assert_eq!(cli_videos.as_array().map(Vec::len), Some(3), "CLI videos list shows 3 videos");

        let cli_summary = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["label", "summary"]).await;
        assert!(cli_summary["accepted"].as_u64().unwrap_or(0) >= 3, "CLI label summary: {cli_summary}");
        assert_eq!(cli_summary["disputed"], json!(0));

        // Mutating command through the real CLI -> reaches live server and is audit-logged.
        let cli_lock = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["splits", "lock"]).await;
        assert_eq!(cli_lock["test_split_locked"], json!(true), "CLI splits lock: {cli_lock}");

        let cli_cal = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["label", "calibration"]).await;
        assert_eq!(cli_cal["applied"], json!(false), "CLI label calibration reads saved report");

        let cli_log = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["log", "--limit", "100"]).await;
        assert!(cli_log.as_array().is_some_and(|a| !a.is_empty()), "CLI log returns entries");
        assert!(
            cli_log
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["actor"] == json!("agent:e2e-cli") && e["path"] == json!("/api/splits/lock")),
            "CLI actor recorded in server audit log: {cli_log}"
        );

        let cli_index = run_motions_cli(&cli_bin, &server_url, "agent:e2e-cli", &["index"]).await;
        assert_eq!(cli_index["test_split_locked"], json!(true));
    } else {
        // `motions` binary belongs to the `motions-cli` package, so `CARGO_BIN_EXE_motions` is
        // not set here; CLI binary tests live in `motions-cli/tests/` (prompt-blessed fallback).
        let http_status = http_req(addr, "GET", "/api/pipeline/status", "agent:e2e-cli", None).await;
        assert_eq!(http_status.status, 200);
        assert!(http_status.json()["steps"].as_array().is_some_and(|a| a.len() == 8));
    }

    // SAFETY: same unique env var name set for this test process only.
    unsafe { std::env::remove_var(&env_name) };
    // Normal exit: TempWorkspace Drop aborts both spawned servers and removes the temp dir.
}
