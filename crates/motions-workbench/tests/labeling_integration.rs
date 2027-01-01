//! End-to-end HTTP integration test for Steps 3 & 4:
//! rubrics endpoints, task cards carrying rubric + code_faults, lease queue,
//! strict answer checker (400s), idempotency, 2-vote consensus -> accepted,
//! disagreeing votes -> disputed -> human resolve -> accepted, code-metric
//! contradiction -> disputed, settings schema ranges, and legacy label compatibility.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use motions_core::{
    BoundingBox, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId, Split,
};
use motions_inference::write_dot_table;
use motions_workbench::state::{StorageOrigin, VideoEntry};
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

struct RawResponse {
    status: u16,
    body: Vec<u8>,
}

impl RawResponse {
    fn json(&self) -> Value {
        let text = std::str::from_utf8(&self.body)
            .unwrap_or_else(|_| panic!("response not utf8 ({}): {:?}", self.status, self.body));
        serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("parse json ({e}) from status {}: {text}", self.status))
    }
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    actor: Option<&str>,
    body: Option<&Value>,
) -> RawResponse {
    let mut stream = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect to test server");
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let actor_hdr = actor
        .map(|a| format!("X-Motions-Actor: {a}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{actor_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write http request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read http response");

    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("http header terminator");
    let head_str = String::from_utf8_lossy(&raw[..sep]).to_string();
    let mut lines = head_str.lines();
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("numeric http status");
    let is_chunked = lines.any(|line| {
        line.to_ascii_lowercase()
            .starts_with("transfer-encoding:")
            && line.to_ascii_lowercase().contains("chunked")
    });
    let body_bytes = raw[sep + 4..].to_vec();
    let final_body = if is_chunked {
        decode_chunked(&body_bytes)
    } else {
        body_bytes
    };
    RawResponse {
        status,
        body: final_body,
    }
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

async fn start_reps_and_wait(addr: SocketAddr, body: &Value) -> Value {
    let resp = http_req(addr, "POST", "/api/jobs/reps", Some("agent:importer"), Some(body)).await;
    assert_eq!(
        resp.status, 202,
        "POST /api/jobs/reps failed: {}",
        String::from_utf8_lossy(&resp.body)
    );
    let job_id = resp.json()["job_id"]
        .as_str()
        .expect("job_id string")
        .to_string();
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let job = http_req(addr, "GET", &format!("/api/jobs/{job_id}"), None, None).await.json();
        match job["status"].as_str().unwrap_or("") {
            "succeeded" => return job,
            "failed" => panic!("reps job failed: {job:#}"),
            _ => {
                assert!(Instant::now() < deadline, "timed out waiting for reps job");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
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

/// Builds a dot table with two shallow squat dips (min mean knee angle ~112 deg,
/// which is above the 105 deg shallow_depth threshold -> code fault `yes`).
fn make_shallow_squat_dot_table(video_id: &str, person_id: &str) -> DotTable {
    let skeleton = SkeletonId::Coco17;
    let period_ms: u64 = 1200;
    let mut frames = Vec::with_capacity(90);
    for i in 0..90u64 {
        let ts = (i * 1000) / 30;
        // Standing (172 deg) at t=0, 1200, 2400 ms; bottom (~112 deg) at t=600 and 1800 ms.
        let phase = ((ts % period_ms) as f32 / period_ms as f32) * std::f32::consts::TAU;
        let theta_mean = 172.0 - 30.0 * (1.0 - phase.cos());
        let depth = (172.0 - theta_mean) / 60.0;
        let theta_l = theta_mean - 2.0 * depth;
        let theta_r = theta_mean + 2.0 * depth;

        let ay = 216.0f32;
        let (hl, kl) = leg_points(136.0, ay, theta_l, 8.0, 46.0, 44.0);
        let (hr, kr) = leg_points(160.0, ay, theta_r, 9.5, 46.0, 44.0);
        let tilt = (6.0 + 0.2 * (172.0 - theta_mean)).to_radians();
        let (tdx, tdy) = (52.0 * tilt.sin(), -52.0 * tilt.cos());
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
        kps[7] = Keypoint::new(sl[0] + 11.0, sl[1] + 21.0, 0.96);
        kps[8] = Keypoint::new(sr[0] + 10.0, sr[1] + 21.0, 0.96);
        kps[9] = Keypoint::new(sl[0] + 23.0, sl[1] + 35.0, 0.95);
        kps[10] = Keypoint::new(sr[0] + 22.0, sr[1] + 35.0, 0.95);
        kps[11] = Keypoint::new(hl[0], hl[1], 0.99);
        kps[12] = Keypoint::new(hr[0], hr[1], 0.99);
        kps[13] = Keypoint::new(kl[0], kl[1], 0.98);
        kps[14] = Keypoint::new(kr[0], kr[1], 0.98);
        kps[15] = Keypoint::new(136.0, ay, 0.98);
        kps[16] = Keypoint::new(160.0, ay, 0.98);

        let (mut x1, mut y1, mut x2, mut y2) = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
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
            pose_model_id: "test_pose_fixture".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "c".repeat(64),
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

fn video_entry(video_id: &str, path: &Path, person_id: &str, split: Split, dot_path: &Path) -> VideoEntry {
    VideoEntry {
        video_id: video_id.to_string(),
        filename: path.file_name().unwrap().to_string_lossy().to_string(),
        local_path: path.display().to_string(),
        person_id: person_id.to_string(),
        exercise_id: "squat".to_string(),
        split,
        is_reference: false,
        width: 320,
        height: 240,
        fps: 30.0,
        duration_ms: 3000,
        dot_table_path: Some(dot_path.display().to_string()),
        imported_at_ms: 1_700_000_000_000,
        dataset: Some("labeling_integration_fixture".to_string()),
        licence: Some("CC-BY-4.0".to_string()),
        commercial_ok: Some(true),
        camera_view: None,
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    }
}

fn llm_fault_answers(verdict_valgus: &str, evidence_frame: Option<usize>) -> Vec<Value> {
    vec![
        json!({
            "fault_id": "knee_valgus",
            "verdict": verdict_valgus,
            "confidence": 0.88,
            "evidence_frame": evidence_frame,
            "reason": if verdict_valgus == "yes" { "Both knees visibly move inward past toes" } else { "Knees track cleanly over the feet" },
        }),
        json!({
            "fault_id": "heel_lift",
            "verdict": "no",
            "confidence": 0.92,
            "evidence_frame": Value::Null,
            "reason": "Heels stay planted on the floor throughout",
        }),
        json!({
            "fault_id": "rounded_back",
            "verdict": "no",
            "confidence": 0.86,
            "evidence_frame": Value::Null,
            "reason": "Lumbar curve stays neutral at the bottom",
        }),
    ]
}

fn submission_body(
    actor: &str,
    model: &str,
    rubric_version: &str,
    card_sha256: &str,
    overall: &str,
    faults: Vec<Value>,
) -> Value {
    json!({
        "actor": actor,
        "model": model,
        "prompt_version": "v1",
        "rubric_version": rubric_version,
        "card_sha256": card_sha256,
        "boundaries_ok": true,
        "overall": overall,
        "faults": faults,
        "notes": "integration test vote",
        "raw_response": null
    })
}

#[tokio::test]
async fn labeling_queue_checker_and_consensus_end_to_end() {
    let root = repo_root();
    let unique = format!(
        "motions_step34_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let work_dir = std::env::temp_dir().join(unique);
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create work dir");

    let mp4_path = work_dir.join("subject.mp4");
    let status = Command::new("ffmpeg")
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
        .arg(&mp4_path)
        .status()
        .expect("run ffmpeg");
    assert!(status.success());

    let dots_path = work_dir.join("dots/subj_a.json");
    write_dot_table(&dots_path, &make_shallow_squat_dot_table("vid_a", "p_a"))
        .expect("write dot table");
    let dots_b_path = work_dir.join("dots/subj_b.json");
    write_dot_table(&dots_b_path, &make_shallow_squat_dot_table("vid_b", "p_b"))
        .expect("write dot table b");

    let data_dir = work_dir.join("data");
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create AppState");
    let index_path = state.index_path.clone();

    {
        let mut idx = state.index.write().await;
        idx.videos.push(video_entry("vid_a", &mp4_path, "p_a", Split::Train, &dots_path));
        idx.videos.push(video_entry("vid_b", &mp4_path, "p_b", Split::Test, &dots_b_path));
        let dummy_model = work_dir.join("pose.onnx");
        fs::write(&dummy_model, b"fake onnx").unwrap();
        idx.models.push(motions_workbench::state::ModelEntry {
            model_id: "pose_test".to_string(),
            name: "Pose Test".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(dummy_model.display().to_string()),
            sha256: None,
            input_size: vec![1, 192, 192, 3],
            output_format: motions_inference::OneStageFormat::MoveNet17,
            joint_map: None,
            source_keypoint_count: None,
            notes: String::new(),
        });
        idx.active_pose_model_id = Some("pose_test".to_string());
        idx.save_atomic(&state.index_path).unwrap();
    }

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // --- Rubric endpoints ---
    let rubrics_resp = http_req(addr, "GET", "/api/rubrics", None, None).await;
    assert_eq!(rubrics_resp.status, 200);
    let rubrics_list = rubrics_resp.json();
    let rubric_ids: Vec<&str> = rubrics_list
        .as_array()
        .expect("rubrics array")
        .iter()
        .map(|r| r["exercise_id"].as_str().unwrap())
        .collect();
    assert_eq!(rubric_ids, vec!["bird_dog", "glute_bridge", "squat"]);

    let squat_rubric = http_req(addr, "GET", "/api/rubrics/squat", None, None).await;
    assert_eq!(squat_rubric.status, 200);
    let squat_rubric_json = squat_rubric.json();
    assert_eq!(squat_rubric_json["rubric_version"], json!("1.0.0"));
    assert_eq!(http_req(addr, "GET", "/api/rubrics/unknown_ex", None, None).await.status, 404);

    // Settings schema includes new fields with bounds and rejects out-of-range values.
    let schema = http_req(addr, "GET", "/api/settings/schema", None, None).await.json();
    let cm_entry = schema
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["key"] == "consensus_min_votes")
        .expect("consensus_min_votes in schema");
    assert_eq!(cm_entry["min"], json!(1));
    assert_eq!(cm_entry["max"], json!(5));
    assert_eq!(cm_entry["default"], json!(2));
    let lease_entry = schema
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["key"] == "label_lease_secs")
        .expect("label_lease_secs in schema");
    assert_eq!(lease_entry["min"], json!(30));
    assert_eq!(lease_entry["max"], json!(3600));

    let settings_now = http_req(addr, "GET", "/api/settings", None, None).await.json()["settings"].clone();
    let mut bad_settings = settings_now.clone();
    bad_settings["consensus_min_votes"] = json!(6);
    assert_eq!(
        http_req(addr, "PUT", "/api/settings", None, Some(&bad_settings)).await.status,
        400
    );
    let mut bad_lease = settings_now.clone();
    bad_lease["label_lease_secs"] = json!(5);
    assert_eq!(
        http_req(addr, "PUT", "/api/settings", None, Some(&bad_lease)).await.status,
        400
    );

    // Assign splits and build rep task cards for all videos with dot tables.
    assert_eq!(
        http_req(addr, "POST", "/api/splits/auto", Some("agent:importer"), Some(&json!({}))).await.status,
        200
    );
    start_reps_and_wait(addr, &json!({ "keyframes": 9 })).await;

    let cards = http_req(addr, "GET", "/api/reps?video_id=vid_a", None, None).await.json();
    let cards_arr = cards.as_array().expect("cards array");
    assert!(cards_arr.len() >= 2, "expected >=2 rep cards from fixture, got {}", cards_arr.len());

    let card0 = &cards_arr[0];
    let rep0_id = card0["rep_id"].as_str().unwrap().to_string();
    assert_eq!(card0["rubric"]["exercise_id"], json!("squat"));
    assert_eq!(card0["rubric"]["rubric_version"], json!("1.0.0"));
    assert!(card0["rubric"]["faults"].is_array());
    let code_faults_card0 = card0["rubric"]["code_faults"].as_array().expect("code_faults array");
    assert_eq!(code_faults_card0.len(), 3);
    let shallow0 = code_faults_card0
        .iter()
        .find(|f| f["fault_id"] == "shallow_depth")
        .expect("shallow_depth code fault");
    assert_eq!(shallow0["verdict"], json!("yes"), "shallow fixture should trigger shallow_depth=yes: {code_faults_card0:?}");

    let card_sha0 = card0["card_sha256"].as_str().unwrap().to_string();

    // Pipeline status: reps done, labels next with `motions label next`.
    let st_before = http_req(addr, "GET", "/api/pipeline/status", None, None).await.json();
    assert_eq!(st_before["next_action"]["step_id"], json!("labels"), "status={st_before}");
    assert_eq!(st_before["next_action"]["command"], json!("motions label next"));

    let all_cards = http_req(addr, "GET", "/api/reps", None, None).await.json();
    let total_cards = all_cards.as_array().unwrap().len();
    assert!(total_cards >= cards_arr.len());

    // Initial summary: all cards pending.
    let sum0 = http_req(addr, "GET", "/api/label-tasks/summary", None, None).await.json();
    assert_eq!(sum0["total"], json!(total_cards));
    assert_eq!(sum0["pending"], json!(total_cards));
    assert_eq!(sum0["accepted"], json!(0));

    // --- Lease queue ---
    // actor from X-Motions-Actor header when query actor omitted; model via query.
    let lease_a = http_req(
        addr,
        "GET",
        "/api/label-tasks/next?model=model_a",
        Some("agent_a"),
        None,
    )
    .await;
    assert_eq!(lease_a.status, 200);
    let lease_a_json = lease_a.json();
    assert_eq!(lease_a_json["task"]["rep_id"], json!(rep0_id));
    assert_eq!(lease_a_json["lease"]["actor"], json!("agent_a"));
    assert_eq!(lease_a_json["lease"]["model"], json!("model_a"));
    assert_eq!(lease_a_json["votes_so_far"], json!(0));
    assert_eq!(lease_a_json["votes_needed"], json!(2));
    assert!(lease_a_json["lease"]["expires_at_ms"].as_u64().unwrap() > 0);
    assert_eq!(
        lease_a_json["files_urls"]["grid"],
        json!(format!("/api/label-tasks/{rep0_id}/files/grid.png"))
    );

    // Another (actor, model) must NOT receive the leased rep0; gets a different rep.
    let lease_other = http_req(
        addr,
        "GET",
        "/api/label-tasks/next?actor=agent_b&model=model_b&exercise_id=squat",
        None,
        None,
    )
    .await
    .json();
    assert!(lease_other["task"].is_object(), "another rep should be available");
    assert_ne!(lease_other["task"]["rep_id"], json!(rep0_id));

    let sum_leased = http_req(addr, "GET", "/api/label-tasks/summary", None, None).await.json();
    assert_eq!(sum_leased["leased"], json!(2));
    assert_eq!(sum_leased["pending"], json!(total_cards - 2));

    // --- Strict answer checker (400 with error + validation_errors) ---
    let bad_cases = [
        // yes without evidence_frame
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            &card_sha0,
            "needs_work",
            llm_fault_answers("yes", None),
        ),
        // short reason
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            &card_sha0,
            "needs_work",
            vec![
                json!({"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.8, "reason": "ok"}),
                json!({"fault_id": "heel_lift", "verdict": "no", "confidence": 0.8, "reason": "Heels stay flat"}),
                json!({"fault_id": "rounded_back", "verdict": "no", "confidence": 0.8, "reason": "Back is neutral"}),
            ],
        ),
        // unknown fault_id
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            &card_sha0,
            "needs_work",
            vec![
                json!({"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.8, "reason": "Knees track fine"}),
                json!({"fault_id": "heel_lift", "verdict": "no", "confidence": 0.8, "reason": "Heels stay flat"}),
                json!({"fault_id": "rounded_back", "verdict": "no", "confidence": 0.8, "reason": "Back is neutral"}),
                json!({"fault_id": "fake_fault_xyz", "verdict": "no", "confidence": 0.8, "reason": "Not in rubric"}),
            ],
        ),
        // voting on a code fault
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            &card_sha0,
            "needs_work",
            {
                let mut fs = llm_fault_answers("no", None);
                fs.push(json!({"fault_id": "shallow_depth", "verdict": "no", "confidence": 0.9, "reason": "Looks deep to me"}));
                fs
            },
        ),
        // missing required LLM fault
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            &card_sha0,
            "needs_work",
            llm_fault_answers("no", None).into_iter().take(2).collect(),
        ),
        // wrong rubric_version
        submission_body(
            "agent_a",
            "model_a",
            "0.0.0",
            &card_sha0,
            "needs_work",
            llm_fault_answers("no", None),
        ),
        // wrong card_sha256
        submission_body(
            "agent_a",
            "model_a",
            "1.0.0",
            "bad_hash_value",
            "needs_work",
            llm_fault_answers("no", None),
        ),
    ];

    for (i, bad) in bad_cases.iter().enumerate() {
        let r = http_req(
            addr,
            "POST",
            &format!("/api/label-tasks/{rep0_id}/submit"),
            Some("agent_a"),
            Some(bad),
        )
        .await;
        assert_eq!(r.status, 400, "bad case {i} should be 400, body={:?}", r.json());
        let b = r.json();
        assert!(b["error"].is_string(), "bad case {i} missing error");
        assert!(
            b["validation_errors"].as_array().is_some_and(|a| !a.is_empty()),
            "bad case {i} missing validation_errors: {b}"
        );
    }

    // Nonexistent task.json -> 400 with validation_errors.
    let missing_r = http_req(
        addr,
        "POST",
        "/api/label-tasks/vid_nonexistent_r99/submit",
        Some("agent_a"),
        Some(&submission_body("agent_a", "model_a", "1.0.0", "x", "good", vec![])),
    )
    .await;
    assert_eq!(missing_r.status, 400);
    assert!(missing_r.json()["validation_errors"].is_array());

    // Nothing persisted by invalid submissions.
    assert_eq!(http_req(addr, "GET", "/api/labels", None, None).await.json(), json!([]));

    // --- Valid vote 1 from model_a -> Proposed ---
    let vote1 = submission_body(
        "agent_a",
        "model_a",
        "1.0.0",
        &card_sha0,
        "needs_work",
        llm_fault_answers("yes", Some(4)),
    );
    let r_v1 = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep0_id}/submit"),
        Some("agent_a"),
        Some(&vote1),
    )
    .await;
    assert_eq!(r_v1.status, 200, "valid vote1 failed: {:?}", r_v1.json());
    let v1_json = r_v1.json();
    assert_eq!(v1_json["idempotent"], json!(false));
    assert_eq!(v1_json["status"], json!("proposed"));
    assert_eq!(v1_json["label"]["status"], json!("proposed"));
    assert_eq!(v1_json["label"]["rep_id"], json!(rep0_id));
    assert_eq!(v1_json["label"]["submissions"].as_array().unwrap().len(), 1);
    assert_eq!(v1_json["label"]["fault_verdicts"].as_array().unwrap().len(), 6);
    assert!(v1_json["label"]["fault_joints"].as_array().unwrap().contains(&json!("knee_valgus")));

    // Idempotent exact resubmission -> 200 idempotent=true, still 1 submission.
    let r_dup = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep0_id}/submit"),
        Some("agent_a"),
        Some(&vote1),
    )
    .await;
    assert_eq!(r_dup.status, 200);
    assert_eq!(r_dup.json()["idempotent"], json!(true));
    assert_eq!(r_dup.json()["label"]["submissions"].as_array().unwrap().len(), 1);

    // Filter GET /api/labels?status=proposed finds it.
    let proposed_list = http_req(addr, "GET", "/api/labels?status=proposed", None, None).await.json();
    assert_eq!(proposed_list.as_array().unwrap().len(), 1);
    assert_eq!(http_req(addr, "GET", "/api/labels?status=accepted", None, None).await.json(), json!([]));

    // Queue skips rep0 for the SAME (actor, model) that already voted (model_a).
    let model_a_again = http_req(
        addr,
        "GET",
        "/api/label-tasks/next?actor=agent_a&model=model_a",
        None,
        None,
    )
    .await
    .json();
    if model_a_again["task"].is_object() {
        assert_ne!(
            model_a_again["task"]["rep_id"], json!(rep0_id),
            "model_a already voted on rep0 and must not be offered it again"
        );
    }

    // --- Valid agreeing vote 2 from different (actor, model) -> Accepted + persisted ---
    let vote2 = submission_body(
        "agent_b",
        "model_b",
        "1.0.0",
        &card_sha0,
        "needs_work",
        llm_fault_answers("yes", Some(5)),
    );
    let r_v2 = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep0_id}/submit"),
        Some("agent_b"),
        Some(&vote2),
    )
    .await;
    assert_eq!(r_v2.status, 200, "vote2 failed: {:?}", r_v2.json());
    let v2_json = r_v2.json();
    assert_eq!(v2_json["status"], json!("accepted"));
    assert_eq!(v2_json["label"]["status"], json!("accepted"));
    assert_eq!(v2_json["label"]["quality"], json!("needs_work"));
    assert_eq!(v2_json["label"]["source"], json!("agent"));
    assert_eq!(v2_json["label"]["submissions"].as_array().unwrap().len(), 2);

    // Verify on-disk project_index.json contains accepted label with both submissions.
    let disk_index: Value =
        serde_json::from_str(&fs::read_to_string(&index_path).unwrap()).expect("parse disk index");
    let disk_labels = disk_index["labels"].as_array().expect("disk labels array");
    assert_eq!(disk_labels.len(), 1);
    assert_eq!(disk_labels[0]["rep_id"], json!(rep0_id));
    assert_eq!(disk_labels[0]["status"], json!("accepted"));
    assert_eq!(disk_labels[0]["submissions"].as_array().unwrap().len(), 2);

    // Pipeline labels step stays false with only 1 split labeled (train or test missing), preventing premature training.
    let st_after_accept = http_req(addr, "GET", "/api/pipeline/status", None, None).await.json();
    let labels_step = st_after_accept["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "labels")
        .unwrap();
    assert_eq!(labels_step["done"], json!(false), "single-split accepted label must wait for both train & test labels: {st_after_accept}");
    let tr = st_after_accept["label_counts"]["accepted_train"].as_u64().unwrap();
    let te = st_after_accept["label_counts"]["accepted_test"].as_u64().unwrap();
    assert_eq!(tr + te, 1, "{st_after_accept}");
    assert!(tr == 0 || te == 0, "only one split has an accepted label so far: {st_after_accept}");

    // Accepted reps are skipped by the queue for everyone.
    for probe in [
        "/api/label-tasks/next?actor=agent_new1&model=model_new1",
        "/api/label-tasks/next?actor=agent_new2&model=model_new2",
    ] {
        let n = http_req(addr, "GET", probe, None, None).await.json();
        if n["task"].is_object() {
            assert_ne!(n["task"]["rep_id"], json!(rep0_id), "accepted rep must not be leased again");
        }
    }

    // --- Disagreeing votes on rep1 -> Disputed -> Resolve -> Accepted ---
    // agent_b/model_b already holds a non-expired lease on rep1 from earlier -> renewal returns rep1.
    let renew_b = http_req(
        addr,
        "GET",
        "/api/label-tasks/next?actor=agent_b&model=model_b",
        None,
        None,
    )
    .await
    .json();
    let rep1_id = lease_other["task"]["rep_id"].as_str().unwrap().to_string();
    assert_eq!(renew_b["task"]["rep_id"], json!(rep1_id));

    let card1_sha = lease_other["task"]["card_sha256"].as_str().unwrap().to_string();
    let r_d1 = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep1_id}/submit"),
        Some("agent_b"),
        Some(&submission_body(
            "agent_b",
            "model_b",
            "1.0.0",
            &card1_sha,
            "needs_work",
            llm_fault_answers("yes", Some(4)),
        )),
    )
    .await;
    assert_eq!(r_d1.status, 200);
    assert_eq!(r_d1.json()["label"]["status"], json!("proposed"));

    // Second model disagrees on knee_valgus -> Disputed.
    let r_d2 = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep1_id}/submit"),
        Some("agent_c"),
        Some(&submission_body(
            "agent_c",
            "model_c",
            "1.0.0",
            &card1_sha,
            "needs_work",
            llm_fault_answers("no", None),
        )),
    )
    .await;
    assert_eq!(r_d2.status, 200);
    assert_eq!(r_d2.json()["label"]["status"], json!("disputed"));
    let disputed_label_id = r_d2.json()["label"]["label_id"].as_str().unwrap().to_string();

    let disputed_list = http_req(addr, "GET", "/api/labels?status=disputed", None, None).await.json();
    assert_eq!(disputed_list.as_array().unwrap().len(), 1);
    assert_eq!(disputed_list[0]["rep_id"], json!(rep1_id));

    // Disputed label with invalid resolve body rejected (400); valid resolve -> 200 accepted + Human.
    let bad_resolve = http_req(
        addr,
        "POST",
        &format!("/api/labels/{disputed_label_id}/resolve"),
        Some("clinician:dr_smith"),
        Some(&json!({"overall": "maybe", "status": "accepted"})),
    )
    .await;
    assert_eq!(bad_resolve.status, 400);

    let good_resolve = http_req(
        addr,
        "POST",
        &format!("/api/labels/{disputed_label_id}/resolve"),
        Some("clinician:dr_smith"),
        Some(&json!({
            "overall": "needs_work",
            "status": "accepted",
            "notes": "Human clinician confirmed valgus present"
        })),
    )
    .await;
    assert_eq!(good_resolve.status, 200, "resolve failed: {:?}", good_resolve.json());
    assert_eq!(good_resolve.json()["status"], json!("accepted"));
    assert_eq!(good_resolve.json()["source"], json!("human"));
    assert_eq!(good_resolve.json()["quality"], json!("needs_work"));
    assert_eq!(good_resolve.json()["notes"], json!("Human clinician confirmed valgus present"));

    assert_eq!(http_req(addr, "GET", "/api/labels?status=disputed", None, None).await.json(), json!([]));
    let disk_after_resolve: Value =
        serde_json::from_str(&fs::read_to_string(&index_path).unwrap()).unwrap();
    let persisted_resolved = disk_after_resolve["labels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["label_id"] == json!(disputed_label_id))
        .expect("resolved label persisted");
    assert_eq!(persisted_resolved["status"], json!("accepted"));
    assert_eq!(persisted_resolved["source"], json!("human"));

    // --- Code-metric contradiction via HTTP (overall='good' vs shallow_depth=yes) ---
    // Set consensus_min_votes = 1 so a single contradicting vote reaches consensus threshold immediately.
    let mut settings_min1 = http_req(addr, "GET", "/api/settings", None, None).await.json()["settings"].clone();
    settings_min1["consensus_min_votes"] = json!(1);
    assert_eq!(
        http_req(addr, "PUT", "/api/settings", None, Some(&settings_min1)).await.status,
        200
    );
    let contra_resp = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep0_id}/submit"),
        Some("agent_contra"),
        Some(&submission_body(
            "agent_contra",
            "model_contra",
            "1.0.0",
            &card_sha0,
            "good", // code fault shallow_depth is 'yes' on this rep -> contradiction!
            llm_fault_answers("no", None),
        )),
    )
    .await;
    assert_eq!(contra_resp.status, 200);
    let contra_json = contra_resp.json();
    assert_eq!(contra_json["label"]["status"], json!("disputed"));
    let c_list = contra_json["contradictions"].as_array().expect("contradictions array");
    assert_eq!(c_list.len(), 1);
    assert_eq!(
        c_list[0],
        json!("overall='good' contradicts code fault 'shallow_depth' (yes)")
    );

    // Resolve back to gold with explicit fault_verdicts.
    let gold_resolve = http_req(
        addr,
        "POST",
        &format!("/api/labels/{}/resolve", contra_json["label"]["label_id"].as_str().unwrap()),
        None,
        Some(&json!({
            "overall": "needs_work",
            "status": "gold",
            "notes": "Expert gold label"
        })),
    )
    .await;
    assert_eq!(gold_resolve.status, 200);
    assert_eq!(gold_resolve.json()["status"], json!("gold"));
    assert_eq!(http_req(addr, "GET", "/api/labels?status=gold", None, None).await.json().as_array().unwrap().len(), 1);

    // --- Legacy POST /api/labels still works with v1 body and defaults to accepted/human ---
    let legacy_create = http_req(
        addr,
        "POST",
        "/api/labels",
        None,
        Some(&json!({
            "video_id": "vid_a",
            "person_id": "p_a",
            "exercise_id": "squat",
            "start_ms": 0,
            "end_ms": 1500,
            "quality": "good",
            "fault_joints": [],
            "notes": "legacy clinician label"
        })),
    )
    .await;
    assert_eq!(legacy_create.status, 201);
    assert_eq!(legacy_create.json()["status"], json!("accepted"));
    assert_eq!(legacy_create.json()["source"], json!("human"));

    // GET /api/labels with no params returns all labels.
    let all_labels = http_req(addr, "GET", "/api/labels", None, None).await.json();
    assert_eq!(all_labels.as_array().unwrap().len(), 3);

    // GET /api/label-tasks/next without model is rejected (400) to avoid ghost leases.
    let missing_model = http_req(addr, "GET", "/api/label-tasks/next", None, None).await;
    assert_eq!(missing_model.status, 400);

    // POST /api/label-tasks/{rep_id}/release returns released=false when no lease exists.
    let rel_none = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{rep0_id}/release"),
        Some("agent_a"),
        Some(&json!({ "model": "model_a" })),
    )
    .await;
    assert_eq!(rel_none.status, 200);
    assert_eq!(rel_none.json()["released"], json!(false));

    server.abort();
    let _ = fs::remove_dir_all(&work_dir);
}
