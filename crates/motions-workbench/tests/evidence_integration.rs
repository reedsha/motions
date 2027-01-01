//! End-to-end integration test for Step 2 (Evidence engine):
//! builds a real `testsrc` MP4 via ffmpeg + a matching hand-built dot table in a
//! temp project, runs the rep job and endpoints over HTTP, and verifies card
//! files, dimensions, reference grids, allowlists, and byte-level determinism.

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use motions_core::{
    BoundingBox, BuiltinSignalName, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader,
    ExerciseId, Keypoint, RepFinderConfig, RepSegment, SegmentKind, SignalSpec, SignalStats,
    SkeletonId, Split, find_reps,
};
use motions_inference::{read_dot_table, write_dot_table};
use motions_workbench::evidence::{
    BuildVideoOptions, CardGenerationFingerprintInputs, EVIDENCE_CACHE_FORMAT_VERSION,
    EvidenceBuilder, ReferenceGenerationFingerprint, ReferenceVideoFingerprint, RepTaskCard,
    compute_generation_fingerprint, profile_rubric_content_hash, sha256_file_hex,
    validate_card_cache_reuse,
};
use motions_workbench::state::{ModelEntry, StorageOrigin, VideoEntry};
use motions_workbench::{AppState, build_router, starter_profile};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

struct RawResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl RawResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        let text = std::str::from_utf8(&self.body)
            .unwrap_or_else(|_e| panic!("response not utf8 ({}): {:?}", self.status, self.body));
        serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("parse json ({e}): {text}"))
    }
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> RawResponse {
    let mut stream = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect to test server");
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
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
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let body_bytes = raw[sep + 4..].to_vec();

    // Handle chunked transfer encoding if present (ServeFile uses Content-Length, JSON uses Content-Length,
    // but axum may chunk responses without Content-Length).
    let is_chunked = headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.contains("chunked"));
    let final_body = if is_chunked {
        decode_chunked(&body_bytes)
    } else {
        body_bytes
    };

    RawResponse {
        status,
        headers,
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

async fn wait_for_job(addr: SocketAddr, job_id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let resp = http_req(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
        assert_eq!(resp.status, 200, "get job status={}", resp.status);
        let job = resp.json();
        match job["status"].as_str().unwrap_or("") {
            "succeeded" => return job,
            "failed" => panic!("job {job_id} failed: {job:#}"),
            _ => {
                if Instant::now() >= deadline {
                    panic!("timed out waiting for job {job_id}: {job:#}");
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

async fn start_reps_and_wait(
    addr: SocketAddr,
    body: &Value,
) -> (Value, Vec<String>) {
    let resp = http_req(addr, "POST", "/api/jobs/reps", Some(body)).await;
    assert_eq!(
        resp.status, 202,
        "POST /api/jobs/reps failed: {}",
        String::from_utf8_lossy(&resp.body)
    );
    let job_id = resp.json()["job_id"]
        .as_str()
        .expect("job_id string")
        .to_string();
    let job = wait_for_job(addr, &job_id).await;
    let logs: Vec<String> = job["logs"]
        .as_array()
        .expect("logs array")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    (job, logs)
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

fn make_test_dot_table(video_id: &str, person_id: &str) -> DotTable {
    let skeleton = SkeletonId::Coco17;
    let period_ms: u64 = 1400;
    let mut frames = Vec::with_capacity(90);
    for i in 0..90u64 {
        let ts = (i * 1000) / 30;
        // 2 squat dips with peaks at t = 700 ms and t = 2100 ms inside a 3 s clip.
        let shifted = ts + period_ms - 700;
        let phase = ((shifted % period_ms) as f32 / period_ms as f32) * std::f32::consts::TAU;
        let theta_mean = 172.0 - 40.0 * (1.0 - phase.cos());
        let depth = (172.0 - theta_mean) / 80.0;
        let theta_l = theta_mean - 2.0 * depth;
        let theta_r = theta_mean + 2.0 * depth;

        let ay = 216.0f32;
        let (hl, kl) = leg_points(136.0, ay, theta_l, 8.0, 46.0, 44.0);
        let (hr, kr) = leg_points(160.0, ay, theta_r, 9.5, 46.0, 44.0);
        let tilt = (6.0 + 0.35 * (170.0 - theta_mean)).to_radians();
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

        // A few low-confidence core joint frames inside the first rep descent (0.9..1.15s)
        // so hollow/grey joints and not_sure flags are exercised.
        if (28..=34).contains(&i) || (65..=67).contains(&i) {
            kps[7].score = 0.12;
        }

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
            pose_model_id: "test_pose_fixture".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "b".repeat(64),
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

fn video_entry(
    video_id: &str,
    path: &Path,
    person_id: &str,
    split: Split,
    is_reference: bool,
    dot_path: Option<&Path>,
) -> VideoEntry {
    VideoEntry {
        video_id: video_id.to_string(),
        filename: path.file_name().unwrap().to_string_lossy().to_string(),
        local_path: path.display().to_string(),
        person_id: person_id.to_string(),
        exercise_id: "squat".to_string(),
        split,
        is_reference,
        width: 320,
        height: 240,
        fps: 30.0,
        duration_ms: 3000,
        dot_table_path: dot_path.map(|p| p.display().to_string()),
        imported_at_ms: 1_700_000_000_000,
        dataset: Some("step2_unit_dataset".to_string()),
        licence: Some("CC-BY-4.0".to_string()),
        commercial_ok: Some(true),
        camera_view: Some("side".to_string()),
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    }
}

fn png_size(bytes: &[u8]) -> (u32, u32) {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .expect("decode PNG bytes with image crate")
        .into_rgb8();
    (img.width(), img.height())
}

#[tokio::test]
async fn evidence_cards_end_to_end() {
    let root = repo_root();
    let unique = format!(
        "motions_step2_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let work_dir = std::env::temp_dir().join(unique);
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create work dir");

    // 1. Create small real test videos with ffmpeg (never inside workbench_data/).
    let subj_mp4 = work_dir.join("subject.mp4");
    let ref_mp4 = work_dir.join("reference.mp4");
    for out in [&subj_mp4, &ref_mp4] {
        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30", "-t", "3", "-pix_fmt", "yuv420p"])
            .arg(out)
            .status()
            .expect("run ffmpeg to create test video");
        assert!(status.success(), "ffmpeg testsrc failed");
    }

    // Hand-built dot tables into temp test project dots dir.
    let subj_dots = work_dir.join("dots/subj_dots.json");
    let ref_dots = work_dir.join("dots/ref_dots.json");
    write_dot_table(&subj_dots, &make_test_dot_table("vid_subj", "p_subj")).expect("write subject dots");
    write_dot_table(&ref_dots, &make_test_dot_table("vid_ref", "p_ref")).expect("write ref dots");

    let data_dir = work_dir.join("data");
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create AppState");

    // Put subject FIRST and reference SECOND so reference card is built before reference's own cards exist.
    {
        let mut idx = state.index.write().await;
        idx.videos.push(video_entry(
            "vid_subj",
            &subj_mp4,
            "p_subj",
            Split::Train,
            false,
            Some(&subj_dots),
        ));
        idx.videos.push(video_entry(
            "vid_ref",
            &ref_mp4,
            "p_ref",
            Split::Test,
            true,
            Some(&ref_dots),
        ));
        // Dummy registered model so seeing_model pipeline step is done.
        let dummy_model = work_dir.join("dummy_pose.onnx");
        fs::write(&dummy_model, b"not used by reps").unwrap();
        idx.models.push(ModelEntry {
            model_id: "test_pose".to_string(),
            name: "Test Pose".to_string(),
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
        idx.active_pose_model_id = Some("test_pose".to_string());
        idx.save_atomic(&state.index_path).expect("save index");
    }

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // 2. Error cases on missing dot tables, bad keyframes, unknown video.
    {
        let mut idx = state.index.write().await;
        idx.videos.push(video_entry(
            "vid_nodots",
            &work_dir.join("nodots.mp4"),
            "p_subj",
            Split::Train,
            false,
            None,
        ));
        idx.save_atomic(&state.index_path).unwrap();
    }
    let r = http_req(
        addr,
        "POST",
        "/api/jobs/reps",
        Some(&json!({ "video_id": "vid_nodots" })),
    )
    .await;
    assert_eq!(r.status, 400, "missing dot table must be 400: {:?}", r.json());
    assert!(
        r.json()["error"]
            .as_str()
            .is_some_and(|s| s.contains("dot table")),
        "error message should mention dot table: {:?}",
        r.json()
    );

    for bad_body in [
        json!({ "video_id": "vid_subj", "keyframes": 3 }),
        json!({ "video_id": "vid_subj", "keyframes": 15 }),
        json!({ "video_id": "missing_video_id" }),
    ] {
        let rb = http_req(addr, "POST", "/api/jobs/reps", Some(&bad_body)).await;
        assert_eq!(rb.status, 400, "expected 400 for {bad_body}, got {}", rb.status);
    }

    // Remove temporary no-dots video so every imported video has dots.
    {
        let mut idx = state.index.write().await;
        idx.videos.retain(|v| v.video_id != "vid_nodots");
        idx.save_atomic(&state.index_path).unwrap();
    }

    // 3. Pipeline status before rep cards: reps step sits between splits and labels, not done.
    let st_before = http_req(addr, "GET", "/api/pipeline/status", None).await.json();
    let ids_before: Vec<&str> = st_before["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids_before,
        vec!["seeing_model", "videos", "dots", "splits", "reps", "labels", "trained", "bundle"]
    );
    assert_eq!(st_before["steps"][4]["done"], json!(false));
    assert_eq!(st_before["next_action"]["step_id"], json!("reps"));
    assert_eq!(
        st_before["next_action"]["command"],
        json!("motions reps propose --wait")
    );

    // 4. Build cards for subject video only (reference card built first internally!).
    let (_, _logs) = start_reps_and_wait(
        addr,
        &json!({ "video_id": "vid_subj", "keyframes": 9, "overwrite": false }),
    )
    .await;

    let list_subj = http_req(addr, "GET", "/api/reps?video_id=vid_subj", None).await;
    assert_eq!(list_subj.status, 200);
    let subj_cards = list_subj.json();
    let cards_arr = subj_cards.as_array().expect("cards array");
    assert!(!cards_arr.is_empty(), "expected at least one rep card for subject");
    for c in cards_arr {
        assert_eq!(c["video_id"], json!("vid_subj"));
        assert_eq!(c["task_version"], json!(1));
        // Rubric data (Step 3) is embedded for squat, including code_faults and faults.
        assert_eq!(c["rubric"]["exercise_id"], json!("squat"));
        assert_eq!(c["rubric"]["rubric_version"], json!("1.0.0"));
        assert!(c["rubric"]["faults"].as_array().is_some_and(|a| !a.is_empty()));
        assert!(c["rubric"]["code_faults"].as_array().is_some_and(|a| !a.is_empty()));
        assert_eq!(c["camera_view"], json!("side"));
        assert_eq!(c["dataset"], json!("step2_unit_dataset"));
        assert_eq!(c["licence"], json!("CC-BY-4.0"));
        assert_eq!(c["files"]["reference"], json!("reference.png"));
        assert_eq!(c["files"]["clip"], json!("clip.mp4"));
    }

    // Verify card files and dimensions on disk for rep 0.
    let rep_id_0 = cards_arr[0]["rep_id"].as_str().unwrap().to_string();
    assert_eq!(
        cards_arr[0]["rep_id"],
        json!(format!("vid_subj_r{}", cards_arr[0]["rep"]["index"]))
    );
    let dir_0 = data_dir.join("label_tasks").join(&rep_id_0);
    for f in ["grid.png", "chart.png", "metrics.json", "task.json", "reference.png", "clip.mp4"] {
        assert!(dir_0.join(f).is_file(), "missing card file {f}");
    }
    let grid_bytes_1 = fs::read(dir_0.join("grid.png")).unwrap();
    let chart_bytes_1 = fs::read(dir_0.join("chart.png")).unwrap();
    let metrics_bytes_1 = fs::read(dir_0.join("metrics.json")).unwrap();
    let task_bytes_1 = fs::read(dir_0.join("task.json")).unwrap();

    let (gw, gh) = png_size(&grid_bytes_1);
    assert_eq!(gw, motions_workbench::evidence::compute_grid_layout(9).total_w);
    assert!(gh > 700 && gw >= 360 * 3, "grid size {gw}x{gh}");
    let (cw, ch) = png_size(&chart_bytes_1);
    assert_eq!((cw, ch), (1000, 360));

    let clip_meta = motions_inference::probe_video(&dir_0.join("clip.mp4")).expect("probe clip.mp4");
    assert!(clip_meta.height <= 640 && clip_meta.height >= 100, "clip height {}", clip_meta.height);

    let metrics_json: Value = serde_json::from_slice(&metrics_bytes_1).unwrap();
    assert!(metrics_json["metrics"]["duration_ms"].as_u64().unwrap() > 0);
    assert_eq!(metrics_json["keyframes"].as_array().unwrap().len(), 9);
    assert_eq!(metrics_json["keyframes"][0]["tile"], json!(1));
    assert_eq!(metrics_json["keyframes"][8]["tile"], json!(9));

    // card_sha256 check over grid.png + chart.png + metrics.json bytes.
    let mut h = Sha256::new();
    h.update(&grid_bytes_1);
    h.update(&chart_bytes_1);
    h.update(&metrics_bytes_1);
    let expected_sha = format!("{:x}", h.finalize());
    assert_eq!(
        serde_json::from_slice::<Value>(&task_bytes_1).unwrap()["card_sha256"],
        json!(expected_sha)
    );

    // metrics.json in run 1 must match what we saved; test two runs with overwrite=true.
    let (_, logs2) = start_reps_and_wait(
        addr,
        &json!({ "video_id": "vid_subj", "overwrite": false }),
    )
    .await;
    assert!(
        logs2.iter().any(|l| l.contains("skipped")),
        "expected skip log on overwrite=false: {logs2:?}"
    );
    assert_eq!(
        fs::read(dir_0.join("task.json")).unwrap(),
        task_bytes_1,
        "overwrite=false must not rewrite cards"
    );

    start_reps_and_wait(
        addr,
        &json!({ "video_id": "vid_subj", "overwrite": true }),
    )
    .await;
    assert_eq!(
        fs::read(dir_0.join("metrics.json")).unwrap(),
        metrics_bytes_1,
        "metrics.json must be byte-identical across two runs"
    );
    assert_eq!(
        fs::read(dir_0.join("grid.png")).unwrap(),
        grid_bytes_1,
        "grid.png must be byte-identical across two runs"
    );
    assert_eq!(
        fs::read(dir_0.join("chart.png")).unwrap(),
        chart_bytes_1,
        "chart.png must be byte-identical across two runs"
    );

    // 5. Build cards for reference video too (via overwrite=false skip or all-videos run).
    start_reps_and_wait(addr, &json!({ "video_id": Value::Null, "keyframes": 9 })).await;
    let ref_dir_0 = data_dir.join("label_tasks/vid_ref_r0");
    assert!(ref_dir_0.join("grid.png").is_file());
    assert_eq!(
        fs::read(ref_dir_0.join("grid.png")).unwrap(),
        fs::read(dir_0.join("reference.png")).unwrap(),
        "subject's reference.png must equal reference video's first rep grid.png"
    );

    // 6. File serving endpoint: allowlist, binary fidelity, traversal rejection.
    let get_grid = http_req(
        addr,
        "GET",
        &format!("/api/label-tasks/{rep_id_0}/files/grid.png"),
        None,
    )
    .await;
    assert_eq!(get_grid.status, 200);
    assert!(
        get_grid
            .header("content-type")
            .is_some_and(|ct| ct.contains("image/png")),
        "grid content-type = {:?}",
        get_grid.header("content-type")
    );
    assert_eq!(get_grid.body, fs::read(dir_0.join("grid.png")).unwrap());

    let get_task = http_req(
        addr,
        "GET",
        &format!("/api/label-tasks/{rep_id_0}/files/task.json"),
        None,
    )
    .await;
    assert_eq!(get_task.status, 200);
    assert_eq!(get_task.json()["card_sha256"], json!(expected_sha));

    for bad_name in ["foo.txt", "task.json.bak", "clip.mp4.exe", "task.JSON", ".env"] {
        let rb = http_req(
            addr,
            "GET",
            &format!("/api/label-tasks/{rep_id_0}/files/{bad_name}"),
            None,
        )
        .await;
        assert_eq!(rb.status, 400, "file name {bad_name} must return 400, got {}", rb.status);
    }
    let traversal = http_req(
        addr,
        "GET",
        "/api/label-tasks/%2E%2E/files/task.json",
        None,
    )
    .await;
    assert_eq!(traversal.status, 400, "encoded .. rep_id must return 400, got {}", traversal.status);

    let missing_file = http_req(
        addr,
        "GET",
        "/api/label-tasks/vid_nonexistent_r99/files/grid.png",
        None,
    )
    .await;
    assert_eq!(missing_file.status, 404);

    // 7. Pipeline status after cards: reps done when every video with dots has >=1 card dir.
    let st_after = http_req(addr, "GET", "/api/pipeline/status", None).await.json();
    assert_eq!(st_after["steps"][4]["id"], json!("reps"));
    assert_eq!(st_after["steps"][4]["done"], json!(true));
    assert_eq!(st_after["steps"][5]["id"], json!("labels"));
    assert_eq!(st_after["next_action"]["step_id"], json!("labels"));
    assert_eq!(st_after["next_action"]["command"], json!("motions label next"));

    // Optionally export sample images for visual inspection when requested via env var.
    if let Ok(out_dir) = std::env::var("MOTIONS_SAMPLE_OUT_DIR") {
        let out_p = PathBuf::from(out_dir);
        fs::create_dir_all(&out_p).ok();
        fs::copy(dir_0.join("grid.png"), out_p.join("step2_grid.png")).unwrap();
        fs::copy(dir_0.join("chart.png"), out_p.join("step2_chart.png")).unwrap();
        if dir_0.join("reference.png").is_file() {
            fs::copy(dir_0.join("reference.png"), out_p.join("step2_reference.png")).ok();
        }
    }

    server.abort();
    if std::env::var("MOTIONS_KEEP_TEST_DIR").as_deref() != Ok("1") {
        let _ = fs::remove_dir_all(&work_dir);
    } else {
        eprintln!("kept test dir: {}", work_dir.display());
    }
}

// ---------------------------------------------------------------------------
// Focused, ffmpeg-free evidence freshness/reuse tests
// ---------------------------------------------------------------------------

fn test_rep() -> RepSegment {
    RepSegment {
        index: 0,
        start_ms: 1000,
        peak_ms: 1800,
        end_ms: 2600,
        start_frame: 30,
        peak_frame: 54,
        end_frame: 78,
        primary_signal: "mean_knee_deg".to_string(),
        primary_min_deg: 92.0,
        primary_max_deg: 171.0,
    }
}

fn test_signal() -> SignalSpec {
    SignalSpec::Builtin {
        name: BuiltinSignalName::MeanKnee,
    }
}

fn test_named_stats() -> BTreeMap<String, SignalStats> {
    let mut stats = BTreeMap::new();
    stats.insert(
        "trunk_sway".to_string(),
        SignalStats {
            min: 1.0,
            max: 5.0,
            mean: 3.0,
            std: 1.0,
            range: 4.0,
        },
    );
    stats
}

#[allow(clippy::too_many_arguments)]
fn fingerprint_for_with_reference(
    source_video_sha256: &str,
    dot_table_sha256: &str,
    segment_kind: SegmentKind,
    rep: &RepSegment,
    primary_signal: &SignalSpec,
    named_signal_stats: &BTreeMap<String, SignalStats>,
    keyframes: usize,
    finder: &RepFinderConfig,
    profile_rubric_sha256: &str,
    reference: &ReferenceGenerationFingerprint,
) -> String {
    let inputs = CardGenerationFingerprintInputs {
        cache_format_version: EVIDENCE_CACHE_FORMAT_VERSION,
        video_id: "vid_test",
        source_video_sha256,
        dot_table_sha256,
        exercise_id: "squat",
        person_id: "p1",
        camera_view: Some("side"),
        dataset: Some("unit_dataset"),
        licence: Some("CC-BY-4.0"),
        width: 320,
        height: 240,
        segment_kind,
        rep,
        primary_signal,
        named_signal_stats,
        keyframes,
        finder,
        profile_rubric_sha256,
        reference,
    };
    compute_generation_fingerprint(&inputs).expect("compute generation fingerprint")
}

#[allow(clippy::too_many_arguments)]
fn fingerprint_for(
    source_video_sha256: &str,
    dot_table_sha256: &str,
    segment_kind: SegmentKind,
    rep: &RepSegment,
    primary_signal: &SignalSpec,
    named_signal_stats: &BTreeMap<String, SignalStats>,
    keyframes: usize,
    finder: &RepFinderConfig,
    profile_rubric_sha256: &str,
) -> String {
    fingerprint_for_with_reference(
        source_video_sha256,
        dot_table_sha256,
        segment_kind,
        rep,
        primary_signal,
        named_signal_stats,
        keyframes,
        finder,
        profile_rubric_sha256,
        &ReferenceGenerationFingerprint::default(),
    )
}

fn base_fingerprint() -> String {
    let rep = test_rep();
    let signal = test_signal();
    let stats = test_named_stats();
    let finder = RepFinderConfig::default();
    let profile_hash = profile_rubric_content_hash(None, None, None).unwrap();
    fingerprint_for(
        &"a".repeat(64),
        &"b".repeat(64),
        SegmentKind::Cycle,
        &rep,
        &signal,
        &stats,
        9,
        &finder,
        &profile_hash,
    )
}

fn temp_card_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_evidence_reuse_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp card dir");
    dir
}

fn write_card_files(
    dir: &Path,
    fingerprint: Option<&str>,
    include_clip: bool,
    include_reference: bool,
) -> String {
    let grid = b"\x89PNG\r\n\x1a\nfake-grid".to_vec();
    let chart = b"\x89PNG\r\n\x1a\nfake-chart".to_vec();
    let metrics = b"{\"rep\":{\"index\":0}}\n".to_vec();
    fs::write(dir.join("grid.png"), &grid).unwrap();
    fs::write(dir.join("chart.png"), &chart).unwrap();
    fs::write(dir.join("metrics.json"), &metrics).unwrap();
    let mut h = Sha256::new();
    h.update(&grid);
    h.update(&chart);
    h.update(&metrics);
    let card_sha256 = format!("{:x}", h.finalize());

    if include_clip {
        fs::write(dir.join("clip.mp4"), b"fake-mp4-bytes").unwrap();
    }
    if include_reference {
        fs::write(dir.join("reference.png"), b"\x89PNG\r\n\x1a\nfake-ref").unwrap();
    }

    let mut task = json!({
        "task_version": 1,
        "rep_id": "vid_test_r0",
        "video_id": "vid_test",
        "exercise_id": "squat",
        "segment_kind": "cycle",
        "person_id": "p1",
        "split": "train",
        "camera_view": "side",
        "dataset": "unit_dataset",
        "licence": "CC-BY-4.0",
        "rep": serde_json::to_value(test_rep()).unwrap(),
        "files": {
            "grid": "grid.png",
            "chart": "chart.png",
            "metrics": "metrics.json",
            "clip": include_clip.then_some("clip.mp4"),
            "reference": include_reference.then_some("reference.png"),
        },
        "not_sure": {
            "low_confidence_fraction": 0.0,
            "reasons": [],
        },
        "rubric": null,
        "warnings": [],
        "card_sha256": card_sha256,
    });
    if let Some(fp) = fingerprint {
        task["generation_fingerprint"] = json!(fp);
    }
    fs::write(
        dir.join("task.json"),
        serde_json::to_vec_pretty(&task).unwrap(),
    )
    .unwrap();
    card_sha256
}

#[test]
fn unchanged_card_reuses_and_fingerprint_is_deterministic() {
    let fp1 = base_fingerprint();
    let fp2 = base_fingerprint();
    assert_eq!(fp1, fp2, "same inputs must produce identical fingerprints");

    let dir = temp_card_dir("unchanged");
    write_card_files(&dir, Some(&fp1), true, true);
    let card = validate_card_cache_reuse(&dir, &fp1).expect("unchanged card should be reusable");
    assert_eq!(card.generation_fingerprint.as_deref(), Some(fp1.as_str()));
    assert_eq!(card.files.clip.as_deref(), Some("clip.mp4"));
    assert_eq!(card.files.reference.as_deref(), Some("reference.png"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn source_dot_config_profile_and_signal_changes_alter_fingerprint_and_reject_reuse() {
    let base_fp = base_fingerprint();
    let rep = test_rep();
    let signal = test_signal();
    let stats = test_named_stats();
    let finder = RepFinderConfig::default();
    let profile_hash = profile_rubric_content_hash(None, None, None).unwrap();

    // Source video bytes change.
    let changed_source = fingerprint_for(
        &"c".repeat(64),
        &"b".repeat(64),
        SegmentKind::Cycle,
        &rep,
        &signal,
        &stats,
        9,
        &finder,
        &profile_hash,
    );
    assert_ne!(base_fp, changed_source);

    // Dot table bytes change.
    let changed_dot = fingerprint_for(
        &"a".repeat(64),
        &"d".repeat(64),
        SegmentKind::Cycle,
        &rep,
        &signal,
        &stats,
        9,
        &finder,
        &profile_hash,
    );
    assert_ne!(base_fp, changed_dot);

    // Rep boundaries/kind change.
    let mut changed_rep = rep.clone();
    changed_rep.end_ms += 40;
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &changed_rep,
            &signal,
            &stats,
            9,
            &finder,
            &profile_hash,
        )
    );
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Hold,
            &rep,
            &signal,
            &stats,
            9,
            &finder,
            &profile_hash,
        )
    );

    // Primary signal input changes.
    let changed_signal = SignalSpec::Builtin {
        name: BuiltinSignalName::MeanHip,
    };
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &changed_signal,
            &stats,
            9,
            &finder,
            &profile_hash,
        )
    );

    // Named-signal stats change.
    let mut changed_stats = stats.clone();
    changed_stats
        .get_mut("trunk_sway")
        .unwrap()
        .max = 6.0;
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &signal,
            &changed_stats,
            9,
            &finder,
            &profile_hash,
        )
    );

    // Keyframe count / finder options change.
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &signal,
            &stats,
            8,
            &finder,
            &profile_hash,
        )
    );
    let mut changed_finder = finder.clone();
    changed_finder.smoothing_window = 7;
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &signal,
            &stats,
            9,
            &changed_finder,
            &profile_hash,
        )
    );

    // Linked profile/rubric content changes.
    let starter = starter_profile("squat", None).expect("starter squat profile");
    let mut changed_profile = starter.clone();
    changed_profile.title = "Changed title".to_string();
    let starter_hash =
        profile_rubric_content_hash(Some(&starter), None, None).unwrap();
    let changed_profile_hash =
        profile_rubric_content_hash(Some(&changed_profile), None, None).unwrap();
    let error_profile_hash =
        profile_rubric_content_hash(None, None, Some("profile load failed")).unwrap();
    assert_ne!(profile_hash, starter_hash);
    assert_ne!(starter_hash, changed_profile_hash);
    assert_ne!(profile_hash, error_profile_hash);
    assert_ne!(
        base_fp,
        fingerprint_for(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &signal,
            &stats,
            9,
            &finder,
            &changed_profile_hash,
        )
    );

    // A card provenanced with the old fingerprint is rejected when current
    // inputs changed, so the builder regenerates it honestly.
    let dir = temp_card_dir("changed");
    write_card_files(&dir, Some(&base_fp), false, false);
    let err = validate_card_cache_reuse(&dir, &changed_source)
        .expect_err("changed source fingerprint must reject reuse");
    assert!(err.contains("changed"), "unexpected error: {err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_and_incomplete_cards_are_readable_but_refreshed() {
    let fp = base_fingerprint();

    // Legacy card without generation_fingerprint remains deserializable.
    let legacy_dir = temp_card_dir("legacy");
    write_card_files(&legacy_dir, None, false, false);
    let legacy_raw = fs::read(legacy_dir.join("task.json")).unwrap();
    let legacy: RepTaskCard = serde_json::from_slice(&legacy_raw).expect("legacy card readable");
    assert!(legacy.generation_fingerprint.is_none());
    let err = validate_card_cache_reuse(&legacy_dir, &fp)
        .expect_err("legacy/unprovenanced card must be refreshed");
    assert!(err.contains("legacy") || err.contains("missing generation_fingerprint"), "{err}");
    let _ = fs::remove_dir_all(&legacy_dir);

    // Missing required files, corrupt PNG/JSON/hash, and missing referenced
    // optional files all reject reuse.
    let dir = temp_card_dir("invalid");
    write_card_files(&dir, Some(&fp), false, false);
    validate_card_cache_reuse(&dir, &fp).expect("baseline card valid");

    fs::remove_file(dir.join("grid.png")).unwrap();
    assert!(validate_card_cache_reuse(&dir, &fp).is_err());
    write_card_files(&dir, Some(&fp), false, false);

    fs::write(dir.join("chart.png"), b"not-a-png").unwrap();
    assert!(validate_card_cache_reuse(&dir, &fp).is_err());
    write_card_files(&dir, Some(&fp), false, false);

    fs::write(dir.join("metrics.json"), b"not json").unwrap();
    assert!(validate_card_cache_reuse(&dir, &fp).is_err());
    write_card_files(&dir, Some(&fp), false, false);

    fs::write(dir.join("grid.png"), b"\x89PNG\r\n\x1a\ntampered").unwrap();
    assert!(validate_card_cache_reuse(&dir, &fp).is_err());
    write_card_files(&dir, Some(&fp), false, false);

    // Card references clip/reference but files are absent -> refresh.
    write_card_files(&dir, Some(&fp), false, false);
    let task_path = dir.join("task.json");
    let mut task: Value = serde_json::from_slice(&fs::read(&task_path).unwrap()).unwrap();
    task["files"]["clip"] = json!("clip.mp4");
    fs::write(&task_path, serde_json::to_vec_pretty(&task).unwrap()).unwrap();
    assert!(validate_card_cache_reuse(&dir, &fp).is_err());
    write_card_files(&dir, Some(&fp), false, true);
    let mut task: Value = serde_json::from_slice(&fs::read(&task_path).unwrap()).unwrap();
    task["files"]["reference"] = json!("reference.png");
    fs::write(&task_path, serde_json::to_vec_pretty(&task).unwrap()).unwrap();
    validate_card_cache_reuse(&dir, &fp).expect("reference file present");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reference_fingerprint_changes_only_with_reference_content() {
    let rep = test_rep();
    let signal = test_signal();
    let stats = test_named_stats();
    let finder = RepFinderConfig::default();
    let profile_hash = profile_rubric_content_hash(None, None, None).unwrap();

    let reference_digest = |source: &str, dots: &str| ReferenceGenerationFingerprint {
        grid_video: Some(ReferenceVideoFingerprint {
            video_id: "vid_ref".to_string(),
            source_video_sha256: source.to_string(),
            dot_table_sha256: dots.to_string(),
            width: 320,
            height: 240,
            camera_view: Some("side".to_string()),
        }),
        profile_videos: Vec::new(),
    };

    let fp = |reference: &ReferenceGenerationFingerprint| {
        fingerprint_for_with_reference(
            &"a".repeat(64),
            &"b".repeat(64),
            SegmentKind::Cycle,
            &rep,
            &signal,
            &stats,
            9,
            &finder,
            &profile_hash,
            reference,
        )
    };

    let base = reference_digest(&"1".repeat(64), &"2".repeat(64));
    assert_eq!(fp(&base), fp(&base), "same reference inputs are deterministic");
    assert_ne!(
        fp(&base),
        fp(&reference_digest(&"3".repeat(64), &"2".repeat(64))),
        "changed reference video must change fingerprint"
    );
    assert_ne!(
        fp(&base),
        fp(&reference_digest(&"1".repeat(64), &"4".repeat(64))),
        "changed reference dot table must change fingerprint"
    );
    assert_ne!(
        fp(&base),
        fp(&ReferenceGenerationFingerprint::default()),
        "adding/removing selected reference must change fingerprint"
    );
}

fn make_test_video(path: &Path, source: &str) {
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            source,
            "-t",
            "3",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(path)
        .status()
        .expect("run ffmpeg to create test video");
    assert!(status.success(), "ffmpeg failed creating {}", path.display());
}

#[test]
fn reference_provenance_rebuilds_cards_on_content_change_and_ignores_unrelated_changes() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_evidence_reference_fp_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(work_dir.join("dots")).expect("create dots dir");

    let subj_mp4 = work_dir.join("subject.mp4");
    let ref_mp4 = work_dir.join("reference.mp4");
    make_test_video(&subj_mp4, "testsrc=size=320x240:rate=30");
    make_test_video(&ref_mp4, "testsrc=size=320x240:rate=30");

    let subj_dots = work_dir.join("dots/subj_dots.json");
    let ref_dots = work_dir.join("dots/ref_dots.json");
    write_dot_table(&subj_dots, &make_test_dot_table("vid_subject", "p_subj"))
        .expect("write subject dots");
    write_dot_table(&ref_dots, &make_test_dot_table("vid_ref", "p_ref"))
        .expect("write reference dots");

    let data_dir = work_dir.join("data");
    let subject = video_entry(
        "vid_subject",
        &subj_mp4,
        "p_subj",
        Split::Train,
        false,
        Some(&subj_dots),
    );
    let reference = video_entry(
        "vid_ref",
        &ref_mp4,
        "p_ref",
        Split::Test,
        true,
        Some(&ref_dots),
    );
    let all_videos = vec![subject.clone(), reference.clone()];

    let signal = SignalSpec::Builtin {
        name: BuiltinSignalName::MeanKnee,
    };
    let finder = RepFinderConfig::default();
    let subj_table = read_dot_table(&subj_dots).expect("read subject dots");
    let rep = find_reps(&subj_table, ExerciseId::Squat, &finder)
        .into_iter()
        .next()
        .expect("at least one subject rep");

    let build = |videos: &[VideoEntry]| {
        let mut builder = EvidenceBuilder::new(
            data_dir.clone(),
            BuildVideoOptions {
                keyframes: 5,
                overwrite: false,
                finder: RepFinderConfig::default(),
            },
        )
        .with_repo_root(root.clone());
        builder
            .build_for_video_with_segments(
                &subject,
                videos,
                "squat",
                &signal,
                SegmentKind::Cycle,
                std::slice::from_ref(&rep),
                &BTreeMap::new(),
            )
            .expect("build subject card")
    };

    let first = build(&all_videos);
    assert_eq!((first.cards_built, first.cards_skipped), (1, 0));
    let card_dir = data_dir
        .join("label_tasks")
        .join(format!("{}_r{}", subject.video_id, rep.index));
    assert!(card_dir.join("reference.png").is_file());
    let task_first = fs::read(card_dir.join("task.json")).expect("read task.json");
    let fp_first = serde_json::from_slice::<Value>(&task_first).unwrap()
        ["generation_fingerprint"]
        .as_str()
        .expect("stored fingerprint")
        .to_string();

    // Unchanged references reuse the existing card byte-for-byte.
    let unchanged = build(&all_videos);
    assert_eq!((unchanged.cards_built, unchanged.cards_skipped), (0, 1));
    assert_eq!(
        fs::read(card_dir.join("task.json")).unwrap(),
        task_first,
        "unchanged references must reuse task.json"
    );

    // Split-only metadata changes on the reference must not invalidate the card.
    let mut split_changed = all_videos.clone();
    split_changed[1].split = Split::Val;
    let split_only = build(&split_changed);
    assert_eq!((split_only.cards_built, split_only.cards_skipped), (0, 1));
    assert_eq!(
        fs::read(card_dir.join("task.json")).unwrap(),
        task_first,
        "reference split-only change must not regenerate"
    );

    // Unrelated references (different exercise or not selected) must not churn.
    let extra_mp4 = work_dir.join("extra_reference.mp4");
    fs::copy(&ref_mp4, &extra_mp4).unwrap();
    let late_dots = work_dir.join("dots/late_dots.json");
    write_dot_table(&late_dots, &make_test_dot_table("vid_zzz_late", "p_late"))
        .expect("write late ref dots");
    let other_dots = work_dir.join("dots/other_dots.json");
    write_dot_table(
        &other_dots,
        &make_test_dot_table("vid_zzz_other", "p_other"),
    )
    .expect("write other exercise dots");
    let late_reference = video_entry(
        "vid_zzz_late",
        &extra_mp4,
        "p_late",
        Split::Test,
        true,
        Some(&late_dots),
    );
    let mut other_exercise_reference = video_entry(
        "vid_zzz_other",
        &extra_mp4,
        "p_other",
        Split::Test,
        true,
        Some(&other_dots),
    );
    other_exercise_reference.exercise_id = "glute_bridge".to_string();
    let mut with_unrelated = all_videos.clone();
    with_unrelated.push(late_reference);
    with_unrelated.push(other_exercise_reference);
    let unrelated = build(&with_unrelated);
    assert_eq!((unrelated.cards_built, unrelated.cards_skipped), (0, 1));
    assert_eq!(
        fs::read(card_dir.join("task.json")).unwrap(),
        task_first,
        "unselected/unrelated references must not regenerate"
    );

    // Changed reference dot table invalidates and regenerates when overwrite=false.
    let mut changed_table = make_test_dot_table("vid_ref", "p_ref");
    changed_table.header.pose_model_version = "1.0.1-changed".to_string();
    changed_table.frames[0].keypoints[0].score = 0.5;
    write_dot_table(&ref_dots, &changed_table).unwrap();
    let dots_changed = build(&all_videos);
    assert_eq!((dots_changed.cards_built, dots_changed.cards_skipped), (1, 0));
    let task_after_dots = fs::read(card_dir.join("task.json")).unwrap();
    assert_ne!(task_after_dots, task_first);
    let fp_after_dots = serde_json::from_slice::<Value>(&task_after_dots).unwrap()
        ["generation_fingerprint"]
        .as_str()
        .expect("stored fingerprint after dots change")
        .to_string();
    assert_ne!(fp_after_dots, fp_first);

    // Changed reference video bytes invalidate and regenerate when overwrite=false.
    let alt_ref_mp4 = work_dir.join("reference_alt.mp4");
    make_test_video(&alt_ref_mp4, "testsrc2=size=320x240:rate=30");
    fs::copy(&alt_ref_mp4, &ref_mp4).unwrap();
    let video_changed = build(&all_videos);
    assert_eq!((video_changed.cards_built, video_changed.cards_skipped), (1, 0));
    let task_after_video = fs::read(card_dir.join("task.json")).unwrap();
    assert_ne!(task_after_video, task_after_dots);
    let fp_after_video = serde_json::from_slice::<Value>(&task_after_video).unwrap()
        ["generation_fingerprint"]
        .as_str()
        .expect("stored fingerprint after video change")
        .to_string();
    assert_ne!(fp_after_video, fp_after_dots);

    if std::env::var("MOTIONS_KEEP_TEST_DIR").as_deref() != Ok("1") {
        let _ = fs::remove_dir_all(&work_dir);
    }
}

fn dot_table_canonical_hash(table: &DotTable) -> String {
    let bytes = serde_json::to_vec(table).expect("serialize dot table for canonical hash");
    let mut hasher = Sha256::new();
    hasher.update(b"motions-evidence-dot-table-v1\n");
    hasher.update(&bytes);
    format!("{:x}", hasher.finalize())
}

fn temp_test_work_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_evidence_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test work dir");
    dir
}

fn stored_fingerprint(card_dir: &Path) -> String {
    serde_json::from_slice::<Value>(&fs::read(card_dir.join("task.json")).unwrap())
        .unwrap()["generation_fingerprint"]
        .as_str()
        .expect("stored generation_fingerprint")
        .to_string()
}

#[test]
fn dot_table_fingerprint_uses_parameter_content_not_video_path() {
    let root = repo_root();
    let work_dir = temp_test_work_dir("divergent_dot_table");
    let dots_dir = work_dir.join("dots");
    fs::create_dir_all(&dots_dir).unwrap();
    let subj_mp4 = work_dir.join("subject.mp4");
    make_test_video(&subj_mp4, "testsrc=size=320x240:rate=30");

    let param_table = make_test_dot_table("vid_subject", "p_subj");
    let path_table = make_test_dot_table("vid_subject", "p_from_path");
    let param_dots = dots_dir.join("param_dots.json");
    let path_dots = dots_dir.join("path_dots.json");
    write_dot_table(&param_dots, &param_table).unwrap();
    write_dot_table(&path_dots, &path_table).unwrap();
    assert_ne!(
        dot_table_canonical_hash(&param_table),
        sha256_file_hex(&path_dots).unwrap(),
        "test fixture must make parameter and path content diverge"
    );

    let data_dir = work_dir.join("data");
    let subject = video_entry(
        "vid_subject",
        &subj_mp4,
        "p_subj",
        Split::Train,
        false,
        Some(&path_dots),
    );
    let rep = test_rep();
    let signal = test_signal();
    let finder = RepFinderConfig::default();
    let keyframes = 5usize;

    // Resolve profile/rubric exactly like the builder does for the expected digest.
    let (profile, rubric) =
        match motions_workbench::profiles::load_profile_layered(&data_dir, &root, "squat") {
            Ok(Some((profile, _source))) => {
                let rubric = profile.to_rubric();
                (Some(profile), Some(rubric))
            }
            Ok(None) => (
                None,
                motions_workbench::rubrics::load_rubric(&root.join("rubrics"), "squat").unwrap(),
            ),
            Err(err) => panic!("load profile failed: {err}"),
        };
    let profile_hash =
        profile_rubric_content_hash(profile.as_ref(), rubric.as_ref(), None).unwrap();
    let source_hash = sha256_file_hex(&subj_mp4).unwrap();
    let param_dot_hash = dot_table_canonical_hash(&param_table);
    let empty_stats = BTreeMap::new();
    let expected = compute_generation_fingerprint(&CardGenerationFingerprintInputs {
        cache_format_version: EVIDENCE_CACHE_FORMAT_VERSION,
        video_id: &subject.video_id,
        source_video_sha256: &source_hash,
        dot_table_sha256: &param_dot_hash,
        exercise_id: "squat",
        person_id: &subject.person_id,
        camera_view: subject.camera_view.as_deref(),
        dataset: subject.dataset.as_deref(),
        licence: subject.licence.as_deref(),
        width: subject.width,
        height: subject.height,
        segment_kind: SegmentKind::Cycle,
        rep: &rep,
        primary_signal: &signal,
        named_signal_stats: &empty_stats,
        keyframes,
        finder: &finder,
        profile_rubric_sha256: &profile_hash,
        reference: &ReferenceGenerationFingerprint::default(),
    })
    .unwrap();

    let mut builder = EvidenceBuilder::new(
        data_dir.clone(),
        BuildVideoOptions {
            keyframes,
            overwrite: false,
            finder: RepFinderConfig::default(),
        },
    )
    .with_repo_root(root.clone());
    let card_dir = data_dir.join("label_tasks/vid_subject_r0");
    let card = builder
        .build_rep_task_card(
            &subject,
            ExerciseId::Squat,
            &param_table,
            &rep,
            &card_dir,
            &[],
        )
        .expect("build direct card from parameter table");
    assert_eq!(
        card.generation_fingerprint.as_deref(),
        Some(expected.as_str()),
        "fingerprint must hash the in-memory table parameter, never video.dot_table_path"
    );
    assert_eq!(stored_fingerprint(&card_dir), expected);

    // Pointing video.dot_table_path elsewhere (or nowhere) does not change the
    // fingerprint while the rendered table parameter stays the same.
    let mut no_path_subject = subject.clone();
    no_path_subject.dot_table_path = None;
    let no_path_dir = data_dir.join("label_tasks/vid_subject_r1");
    let mut builder = EvidenceBuilder::new(
        data_dir.clone(),
        BuildVideoOptions {
            keyframes,
            overwrite: false,
            finder: RepFinderConfig::default(),
        },
    )
    .with_repo_root(root);
    builder
        .build_rep_task_card(
            &no_path_subject,
            ExerciseId::Squat,
            &param_table,
            &rep,
            &no_path_dir,
            &[],
        )
        .expect("build direct card without dot path");
    assert_eq!(stored_fingerprint(&no_path_dir), expected);

    if std::env::var("MOTIONS_KEEP_TEST_DIR").as_deref() != Ok("1") {
        let _ = fs::remove_dir_all(&work_dir);
    }
}

#[test]
fn broken_reference_dots_warn_and_rebuild_when_reference_becomes_available() {
    let root = repo_root();
    let work_dir = temp_test_work_dir("broken_reference");
    let dots_dir = work_dir.join("dots");
    fs::create_dir_all(&dots_dir).unwrap();

    let subj_mp4 = work_dir.join("subject.mp4");
    let ref_mp4 = work_dir.join("reference.mp4");
    make_test_video(&subj_mp4, "testsrc=size=320x240:rate=30");
    make_test_video(&ref_mp4, "testsrc=size=320x240:rate=30");

    let subj_dots = dots_dir.join("subj_dots.json");
    let ref_dots = dots_dir.join("ref_dots.json");
    write_dot_table(&subj_dots, &make_test_dot_table("vid_subject", "p_subj"))
        .expect("write subject dots");
    write_dot_table(&ref_dots, &make_test_dot_table("vid_ref", "p_ref"))
        .expect("write reference dots");

    let data_dir = work_dir.join("data");
    let subject = video_entry(
        "vid_subject",
        &subj_mp4,
        "p_subj",
        Split::Train,
        false,
        Some(&subj_dots),
    );
    let reference = video_entry(
        "vid_ref",
        &ref_mp4,
        "p_ref",
        Split::Test,
        true,
        Some(&ref_dots),
    );
    let all_videos = vec![subject.clone(), reference.clone()];

    let signal = SignalSpec::Builtin {
        name: BuiltinSignalName::MeanKnee,
    };
    let finder = RepFinderConfig::default();
    let subj_table = read_dot_table(&subj_dots).expect("read subject dots");
    let rep = find_reps(&subj_table, ExerciseId::Squat, &finder)
        .into_iter()
        .next()
        .expect("at least one subject rep");

    let build = |videos: &[VideoEntry]| {
        let mut builder = EvidenceBuilder::new(
            data_dir.clone(),
            BuildVideoOptions {
                keyframes: 5,
                overwrite: false,
                finder: RepFinderConfig::default(),
            },
        )
        .with_repo_root(root.clone());
        builder
            .build_for_video_with_segments(
                &subject,
                videos,
                "squat",
                &signal,
                SegmentKind::Cycle,
                std::slice::from_ref(&rep),
                &BTreeMap::new(),
            )
            .expect("subject card must still build when reference is broken")
    };

    let card_dir = data_dir
        .join("label_tasks")
        .join(format!("{}_r{}", subject.video_id, rep.index));

    // Valid reference baseline.
    let baseline = build(&all_videos);
    assert_eq!((baseline.cards_built, baseline.cards_skipped), (1, 0));
    assert!(card_dir.join("reference.png").is_file());
    let fp_valid = stored_fingerprint(&card_dir);

    // Corrupt/unreadable reference dots warn but do not fail the subject card.
    fs::write(&ref_dots, b"{ not valid dot table json").unwrap();
    let corrupt = build(&all_videos);
    assert_eq!((corrupt.cards_built, corrupt.cards_skipped), (1, 0));
    assert!(
        corrupt
            .warnings
            .iter()
            .any(|w| w.to_lowercase().contains("reference")),
        "expected reference warning, got {:?}",
        corrupt.warnings
    );
    assert!(!card_dir.join("reference.png").exists());
    let fp_corrupt = stored_fingerprint(&card_dir);
    assert_ne!(fp_corrupt, fp_valid);

    // Same broken content stays deterministic and reuses the card.
    let corrupt_again = build(&all_videos);
    assert_eq!(
        (corrupt_again.cards_built, corrupt_again.cards_skipped),
        (0, 1)
    );

    // Restoring valid reference content rebuilds back to the original fingerprint.
    write_dot_table(&ref_dots, &make_test_dot_table("vid_ref", "p_ref")).unwrap();
    let restored = build(&all_videos);
    assert_eq!((restored.cards_built, restored.cards_skipped), (1, 0));
    assert!(card_dir.join("reference.png").is_file());
    assert_eq!(stored_fingerprint(&card_dir), fp_valid);

    // Permission-unreadable reference dots (existing file, open fails) become a
    // deterministic unavailable marker and later recover naturally.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let set_mode = |path: &Path, mode: u32| {
            let mut perms = fs::metadata(path).unwrap().permissions();
            perms.set_mode(mode);
            fs::set_permissions(path, perms).unwrap();
        };

        set_mode(&ref_dots, 0o000);
        let unreadable = build(&all_videos);
        set_mode(&ref_dots, 0o644);
        assert_eq!((unreadable.cards_built, unreadable.cards_skipped), (1, 0));
        assert!(
            unreadable
                .warnings
                .iter()
                .any(|w| w.to_lowercase().contains("reference")),
            "expected reference warning, got {:?}",
            unreadable.warnings
        );
        assert!(!card_dir.join("reference.png").exists());
        let fp_unreadable = stored_fingerprint(&card_dir);
        assert_ne!(fp_unreadable, fp_valid);

        set_mode(&ref_dots, 0o000);
        let unreadable_again = build(&all_videos);
        set_mode(&ref_dots, 0o644);
        assert_eq!(
            (unreadable_again.cards_built, unreadable_again.cards_skipped),
            (0, 1),
            "unavailable-reference marker must be deterministic"
        );

        let readable_again = build(&all_videos);
        assert_eq!(
            (readable_again.cards_built, readable_again.cards_skipped),
            (1, 0)
        );
        assert!(card_dir.join("reference.png").is_file());
        assert_eq!(stored_fingerprint(&card_dir), fp_valid);
    }

    // Missing reference dot file is excluded while unavailable, then selected
    // and rendered once it appears, changing the fingerprint naturally.
    let missing_dots = dots_dir.join("missing_ref_dots.json");
    let mut missing_ref_videos = all_videos.clone();
    missing_ref_videos[1].dot_table_path = Some(missing_dots.display().to_string());
    let missing = build(&missing_ref_videos);
    assert_eq!((missing.cards_built, missing.cards_skipped), (1, 0));
    assert!(!card_dir.join("reference.png").exists());
    let fp_missing = stored_fingerprint(&card_dir);
    assert_ne!(fp_missing, fp_valid);

    write_dot_table(&missing_dots, &make_test_dot_table("vid_ref", "p_ref")).unwrap();
    let appeared = build(&missing_ref_videos);
    assert_eq!((appeared.cards_built, appeared.cards_skipped), (1, 0));
    assert!(card_dir.join("reference.png").is_file());
    assert_eq!(stored_fingerprint(&card_dir), fp_valid);

    if std::env::var("MOTIONS_KEEP_TEST_DIR").as_deref() != Ok("1") {
        let _ = fs::remove_dir_all(&work_dir);
    }
}
