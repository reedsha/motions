//! Step 5 Driver B integration tests: built-in batch auto-labeler against a local
//! recorded-answer mock LLM HTTP server (test code only!), consensus pending ->
//! proposed -> accepted across two model runs, retries on 429, fast-fail 400s,
//! Gemini request/response protocol, and test-split lock guardrails.

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::state::{ModelEntry, ProjectIndex, StorageOrigin, VideoEntry, now_ms};
use axum::response::IntoResponse;
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};


fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn temp_workdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_autolabel_it_{tag}_{}_{}",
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

struct RawResponse {
    status: u16,
    body: Vec<u8>,
}

impl RawResponse {
    fn json(&self) -> Value {
        let text = std::str::from_utf8(&self.body).unwrap_or("");
        serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("invalid JSON ({e}) from status {}: {text}", self.status))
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
    stream.write_all(req.as_bytes()).await.expect("write request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");

    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("http header end");
    let head_str = String::from_utf8_lossy(&raw[..sep]).to_string();
    let mut lines = head_str.lines();
    let status: u16 = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let is_chunked = lines.any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_bytes = raw[sep + 4..].to_vec();
    let final_body = if is_chunked { decode_chunked(&body_bytes) } else { body_bytes };
    RawResponse { status, body: final_body }
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(nl) = raw[pos..].windows(2).position(|w| w == b"\r\n") else { break; };
        let size_str = String::from_utf8_lossy(&raw[pos..pos + nl]);
        let hex_part = size_str.split(';').next().unwrap_or("0").trim();
        let Ok(size) = usize::from_str_radix(hex_part, 16) else { break; };
        pos += nl + 2;
        if size == 0 || pos + size > raw.len() { break; }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2;
    }
    out
}

async fn wait_job(addr: SocketAddr, job_id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let job = http_req(addr, "GET", &format!("/api/jobs/{job_id}"), None, None).await.json();
        match job["status"].as_str().unwrap_or("") {
            "succeeded" => return job,
            "failed" => panic!("job {job_id} failed: {job:#}"),
            _ => {
                assert!(Instant::now() < deadline, "timed out waiting for job {job_id}: {job}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

fn write_card(data_dir: &Path, video_id: &str, rep_id: &str, person_id: &str, sha: &str) {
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
        video_id: video_id.to_string(),
        exercise_id: "squat".to_string(),
        segment_kind: motions_core::SegmentKind::Cycle,
        person_id: person_id.to_string(),
        split: Split::Train,
        camera_view: None,
        dataset: None,
        licence: None,
        rep,
        files: CardFiles {
            grid: "grid.png".to_string(),
            chart: "chart.png".to_string(),
            metrics: "metrics.json".to_string(),
            clip: None,
            reference: Some("reference.png".to_string()),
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
    fs::write(dir.join("grid.png"), b"\x89PNG\r\n\x1a\ngrid").unwrap();
    fs::write(dir.join("chart.png"), b"\x89PNG\r\n\x1a\nchart").unwrap();
    fs::write(dir.join("reference.png"), b"\x89PNG\r\n\x1a\nref").unwrap();
}

#[derive(Clone)]
struct MockCall {
    path: String,
    query: Option<String>,
    auth: Option<String>,
    model: String,
    body: Value,
}

#[derive(Default)]
struct MockShared {
    calls: Vec<MockCall>,
    per_model_attempts: BTreeMap<String, usize>,
}

fn mock_answer_text(model: &str) -> String {
    let ans = json!({
        "overall": "good",
        "boundaries_ok": true,
        "notes": format!("Recorded mock answer from {model}"),
        "faults": [
            {"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.93, "evidence_frame": null, "reason": "Knees stay aligned over second toes across tiles"},
            {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.95, "evidence_frame": null, "reason": "Both heels stay planted on the ground"},
            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.91, "evidence_frame": null, "reason": "Lower back maintains neutral curve at bottom"}
        ]
    })
    .to_string();
    if model.starts_with("fenced") {
        format!("```json\n{ans}\n```")
    } else {
        ans
    }
}

async fn mock_llm_fallback(
    axum::extract::State(shared): axum::extract::State<Arc<Mutex<MockShared>>>,
    req: axum::extract::Request,
) -> axum::response::Response {
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(str::to_string);
    let auth = req
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);

    let model = if path.contains(":generateContent") {
        path.split("/models/")
            .nth(1)
            .and_then(|s| s.split(":generateContent").next())
            .unwrap_or("")
            .to_string()
    } else {
        body.get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };

    let attempt_idx = {
        let mut guard = shared.lock().unwrap();
        guard.calls.push(MockCall {
            path: path.clone(),
            query: query.clone(),
            auth: auth.clone(),
            model: model.clone(),
            body: body.clone(),
        });
        let entry = guard.per_model_attempts.entry(model.clone()).or_insert(0);
        *entry += 1;
        *entry
    };

    // Simulate rate limiting (HTTP 429) on the first call for models named "flaky*".
    if model.starts_with("flaky") && attempt_idx == 1 {
        return (
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            axum::Json(json!({ "error": { "message": "rate limit, retry later" } })),
        )
            .into_response();
    }
    // Simulate invalid credentials (HTTP 401) for models named "unauth*".
    if model.starts_with("unauth") {
        return (
            axum::http::StatusCode::UNAUTHORIZED,
            axum::Json(json!({ "error": { "message": "invalid API key" } })),
        )
            .into_response();
    }

    let content = mock_answer_text(&model);
    if path.ends_with(":generateContent") {
        axum::Json(json!({
            "candidates": [ { "content": { "role": "model", "parts": [ { "text": content } ] } } ]
        }))
        .into_response()
    } else {
        axum::Json(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": model,
            "choices": [ { "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" } ]
        }))
        .into_response()
    }
}

async fn start_mock_llm() -> (String, Arc<Mutex<MockShared>>, tokio::task::JoinHandle<()>) {
    let shared = Arc::new(Mutex::new(MockShared::default()));
    let app = axum::Router::new()
        .fallback(mock_llm_fallback)
        .with_state(shared.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, shared, handle)
}

async fn start_workbench(data_dir: &Path) -> (AppState, SocketAddr, tokio::task::JoinHandle<()>) {
    let root = repo_root();
    let state = AppState::new(root.clone(), data_dir.to_path_buf(), root.join("ui"), root.join("bundle"))
        .expect("workbench state");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (state, addr, handle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autolabel_two_models_move_rep_pending_to_proposed_to_accepted() {
    let work = temp_workdir("e2e");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_al1", "vid_al1_r0", "person_al1", "sha_al1");

    let api_key = "test-secret-key-autolabel-XYZ987";
    let env_name = format!("MOTIONS_TEST_AUTOLABEL_KEY_{}", std::process::id());
    // SAFETY: unique env var name per process/test, set before spawning any child env readers.
    unsafe { std::env::set_var(&env_name, api_key) };

    let (mock_url, mock_shared, mock_handle) = start_mock_llm().await;
    let (_state, addr, wb_handle) = start_workbench(&data_dir).await;

    // Initially queue has 1 pending task.
    let summary0 = http_req(addr, "GET", "/api/label-tasks/summary", None, None).await.json();
    assert_eq!(summary0["pending"], json!(1));

    // Fail-fast 400 validations (none should reach the mock server).
    let bad_bodies = vec![
        json!({"provider": "openai_compat", "model": "m", "api_key_env": "", "max_tasks": 1}),
        json!({"provider": "openai_compat", "model": "m", "api_key_env": "MOTIONS_UNSET_ENV_DEFINITELY_12345", "max_tasks": 1}),
        json!({"provider": "openai_compat", "model": "", "api_key_env": env_name, "max_tasks": 1}),
        json!({"provider": "openai_compat", "model": "m", "api_key_env": env_name, "max_tasks": 0}),
        json!({"provider": "unknown_provider", "model": "m", "api_key_env": env_name, "max_tasks": 1}),
    ];
    for b in &bad_bodies {
        let r = http_req(addr, "POST", "/api/jobs/autolabel", Some("agent:test"), Some(b)).await;
        assert_eq!(r.status, 400, "expected 400 for {b}, got {}: {}", r.status, String::from_utf8_lossy(&r.body));
        let body_text = String::from_utf8_lossy(&r.body);
        assert!(!body_text.contains(api_key), "API key must never appear in error body!");
    }
    assert_eq!(mock_shared.lock().unwrap().calls.len(), 0);

    // Run 1: openai_compat model A -> pending becomes proposed.
    let r1 = http_req(
        addr,
        "POST",
        "/api/jobs/autolabel",
        Some("agent:test"),
        Some(&json!({
            "provider": "openai_compat",
            "model": "mock-vision-a",
            "api_key_env": env_name,
            "base_url": format!("{mock_url}/v1"),
            "max_tasks": 10,
            "max_retries": 1,
            "delay_ms": 0
        })),
    )
    .await;
    assert_eq!(r1.status, 202, "{}", String::from_utf8_lossy(&r1.body));
    let job1_id = r1.json()["job_id"].as_str().unwrap().to_string();
    let job1 = wait_job(addr, &job1_id).await;
    assert_eq!(job1["kind"], json!("autolabel"));
    let logs1 = job1["logs"].as_array().unwrap();
    assert!(
        logs1.iter().any(|l| l.as_str().is_some_and(|s| s.contains("labeled 1, failed 0, remaining 0"))),
        "job logs should report labeled/failed/remaining counts: {logs1:#?}"
    );
    assert!(!job1.to_string().contains(api_key), "job logs must not leak API key");

    let summary1 = http_req(addr, "GET", "/api/label-tasks/summary", None, None).await.json();
    assert_eq!(summary1["proposed"], json!(1), "after 1 model vote label is proposed: {summary1}");
    assert_eq!(summary1["pending"], json!(0));

    // Run 2: openai_compat model B returning fenced JSON -> proposed becomes accepted.
    let r2 = http_req(
        addr,
        "POST",
        "/api/jobs/autolabel",
        Some("agent:test"),
        Some(&json!({
            "provider": "openai_compat",
            "model": "fenced-vision-b",
            "api_key_env": env_name,
            "base_url": format!("{mock_url}/v1"),
            "max_tasks": 10,
            "max_retries": 1,
            "delay_ms": 0
        })),
    )
    .await;
    assert_eq!(r2.status, 202);
    let job2_id = r2.json()["job_id"].as_str().unwrap().to_string();
    wait_job(addr, &job2_id).await;

    let summary2 = http_req(addr, "GET", "/api/label-tasks/summary", None, None).await.json();
    assert_eq!(summary2["accepted"], json!(1), "after 2 agreeing model votes label is accepted: {summary2}");

    let labels = http_req(addr, "GET", "/api/labels", None, None).await.json();
    let lbl = labels
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["rep_id"] == json!("vid_al1_r0"))
        .unwrap();
    assert_eq!(lbl["status"], json!("accepted"));
    assert_eq!(lbl["source"], json!("agent"));
    let subs = lbl["submissions"].as_array().unwrap();
    assert_eq!(subs.len(), 2);
    let models: Vec<&str> = subs.iter().filter_map(|s| s["model"].as_str()).collect();
    assert!(models.contains(&"mock-vision-a") && models.contains(&"fenced-vision-b"));
    assert!(subs.iter().all(|s| s["prompt_version"] == json!("v1")));
    assert!(subs[1]["raw_response"].as_str().unwrap().contains("```json"));

    // Verify mock received proper OpenAI-compatible requests (auth header, response_format, 3 image parts).
    {
        let shared = mock_shared.lock().unwrap();
        assert_eq!(shared.calls.len(), 2);
        for (i, m) in ["mock-vision-a", "fenced-vision-b"].iter().enumerate() {
            let c = &shared.calls[i];
            assert_eq!(c.path, "/v1/chat/completions");
            assert_eq!(c.auth.as_deref(), Some(format!("Bearer {api_key}").as_str()));
            assert_eq!(c.model, *m);
            assert_eq!(c.body["response_format"]["type"], json!("json_object"));
            let content = c.body["messages"][1]["content"].as_array().unwrap();
            let img_parts = content.iter().filter(|p| p["type"] == json!("image_url")).count();
            assert_eq!(img_parts, 3, "grid + chart + reference images sent");
            assert!(c.body["messages"][1]["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,"));
        }
    }

    // Run 3: Gemini provider with a 429 on first attempt -> retries -> labels a new card.
    write_card(&data_dir, "vid_al2", "vid_al2_r0", "person_al2", "sha_al2");
    let r3 = http_req(
        addr,
        "POST",
        "/api/jobs/autolabel",
        Some("agent:test"),
        Some(&json!({
            "provider": "gemini",
            "model": "flaky-gemini-2.5-flash",
            "api_key_env": env_name,
            "base_url": mock_url,
            "max_tasks": 5,
            "max_retries": 2,
            "delay_ms": 10
        })),
    )
    .await;
    assert_eq!(r3.status, 202);
    let job3_id = r3.json()["job_id"].as_str().unwrap().to_string();
    let job3 = wait_job(addr, &job3_id).await;
    assert!(!job3.to_string().contains(api_key), "gemini job logs must not leak API key even on 429");

    {
        let shared = mock_shared.lock().unwrap();
        let gemini_calls: Vec<&MockCall> = shared
            .calls
            .iter()
            .filter(|c| c.model == "flaky-gemini-2.5-flash")
            .collect();
        assert_eq!(gemini_calls.len(), 2, "one 429 + one successful retry");
        for c in &gemini_calls {
            assert!(c.path.contains("/models/flaky-gemini-2.5-flash:generateContent"));
            assert!(c.query.as_deref().unwrap_or("").contains(&format!("key={api_key}")));
            assert_eq!(c.body["generationConfig"]["responseMimeType"], json!("application/json"));
            let parts = c.body["contents"][0]["parts"].as_array().unwrap();
            let inline_count = parts.iter().filter(|p| p.get("inline_data").is_some()).count();
            assert_eq!(inline_count, 3);
        }
    }
    let labels_after3 = http_req(addr, "GET", "/api/labels", None, None).await.json();
    let lbl2 = labels_after3
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["rep_id"] == json!("vid_al2_r0"))
        .unwrap();
    assert_eq!(lbl2["status"], json!("proposed"));
    assert_eq!(lbl2["submissions"][0]["model"], json!("flaky-gemini-2.5-flash"));

    mock_handle.abort();
    wb_handle.abort();
    let _ = fs::remove_dir_all(&work);
}

fn test_video(video_id: &str, person_id: &str, split: Split, dot_path: Option<String>) -> VideoEntry {
    VideoEntry {
        video_id: video_id.to_string(),
        filename: format!("{video_id}.mp4"),
        local_path: format!("/tmp/{video_id}.mp4"),
        person_id: person_id.to_string(),
        exercise_id: "squat".to_string(),
        split,
        is_reference: false,
        width: 320,
        height: 240,
        fps: 30.0,
        duration_ms: 3000,
        dot_table_path: dot_path,
        imported_at_ms: now_ms(),
        dataset: Some("test".to_string()),
        licence: Some("CC-BY-4.0".to_string()),
        commercial_ok: Some(true),
        camera_view: None,
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_split_lock_blocks_test_moves_and_preserves_test_on_auto() {
    let work = temp_workdir("splits");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    let (state, addr, wb_handle) = start_workbench(&data_dir).await;

    {
        let mut idx = state.index.write().await;
        for i in 1..=6 {
            idx.videos.push(test_video(
                &format!("vid_{i}"),
                &format!("person_{i}"),
                Split::Train,
                None,
            ));
        }
    }

    // Before lock: moving into test is allowed (and auto splits assign test videos).
    let auto0 = http_req(addr, "POST", "/api/splits/auto", Some("agent:test"), Some(&json!({"seed": 7}))).await;
    assert_eq!(auto0.status, 200);
    let test_ids_before: Vec<String> = auto0.json()["videos"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["split"] == json!("test"))
        .map(|v| v["video_id"].as_str().unwrap().to_string())
        .collect();
    assert!(!test_ids_before.is_empty(), "auto splits produced test videos");

    // Lock via POST /api/splits/lock.
    let lock_resp = http_req(addr, "POST", "/api/splits/lock", Some("agent:test"), None).await;
    assert_eq!(lock_resp.status, 200);
    assert_eq!(lock_resp.json()["test_split_locked"], json!(true));

    // Verify persisted to project_index.json on disk.
    let disk_index: ProjectIndex =
        serde_json::from_str(&fs::read_to_string(&state.index_path).unwrap()).unwrap();
    assert!(disk_index.test_split_locked);

    let test_vid = &test_ids_before[0];
    let non_test_vid = (1..=6)
        .map(|i| format!("vid_{i}"))
        .find(|v| !test_ids_before.contains(v))
        .unwrap();

    // Moving test -> train rejected with 409.
    let move_out = http_req(
        addr,
        "PATCH",
        &format!("/api/videos/{test_vid}"),
        Some("agent:test"),
        Some(&json!({ "split": "train" })),
    )
    .await;
    assert_eq!(move_out.status, 409, "moving out of Test must be 409: {}", String::from_utf8_lossy(&move_out.body));
    assert!(move_out.json()["error"].as_str().unwrap().contains("test split"));

    // Moving train -> test rejected with 409.
    let move_in = http_req(
        addr,
        "PATCH",
        &format!("/api/videos/{non_test_vid}"),
        Some("agent:test"),
        Some(&json!({ "split": "test" })),
    )
    .await;
    assert_eq!(move_in.status, 409, "moving into Test must be 409");

    // Non-split PATCH still works while locked.
    let patch_other = http_req(
        addr,
        "PATCH",
        &format!("/api/videos/{test_vid}"),
        Some("agent:test"),
        Some(&json!({ "is_reference": true })),
    )
    .await;
    assert_eq!(patch_other.status, 200);
    assert_eq!(patch_other.json()["is_reference"], json!(true));

    // splits/auto while locked preserves existing Test videos and test-split people.
    let auto1 = http_req(
        addr,
        "POST",
        "/api/splits/auto",
        Some("agent:test"),
        Some(&json!({ "train_ratio": 0.5, "val_ratio": 0.2, "seed": 99 })),
    )
    .await;
    assert_eq!(auto1.status, 200);
    let vids = auto1.json()["videos"].as_array().unwrap().clone();
    for tid in &test_ids_before {
        let v = vids.iter().find(|v| v["video_id"].as_str().unwrap() == tid.as_str()).unwrap();
        assert_eq!(v["split"], json!("test"), "locked test video {tid} changed split!");
    }
    let test_people: std::collections::BTreeSet<String> = vids
        .iter()
        .filter(|v| v["split"] == json!("test"))
        .map(|v| v["person_id"].as_str().unwrap().to_string())
        .collect();
    for v in &vids {
        if v["split"] == json!("train") || v["split"] == json!("val") {
            assert!(!test_people.contains(v["person_id"].as_str().unwrap()));
        }
    }
    assert_eq!(auto1.json()["split_health"]["ok"], json!(true));

    wb_handle.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn train_job_start_locks_test_split() {
    let work = temp_workdir("train_lock");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // Use a temp repo_root so the spawned background training job does NOT find the real
    // training/.venv/bin/python and exits immediately without touching real repo files.
    let temp_repo = work.join("temp_repo");
    fs::create_dir_all(temp_repo.join("rubrics")).unwrap();
    fs::copy(
        repo_root().join("rubrics/squat.json"),
        temp_repo.join("rubrics/squat.json"),
    )
    .unwrap();
    let mut state_for_build = AppState::new(
        temp_repo.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    state_for_build.repo_root = temp_repo.clone();
    let state = state_for_build.clone();
    let app = build_router(state_for_build);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let wb_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // Prepare pre-flight requirements for POST /api/jobs/train (valid dot table header on disk
    // with matching pose_model_sha256, label exists, active model registered with local_path file).
    use sha2::{Digest, Sha256};
    let onnx_path = data_dir.join("models/fake.onnx");
    fs::write(&onnx_path, b"fake-onnx-bytes").unwrap();
    let onnx_sha = format!("{:x}", Sha256::digest(b"fake-onnx-bytes"));
    let dot_path = data_dir.join("dots/vid_t.json");
    let hdr = motions_core::DotTableHeader {
        video_id: "vid_t".to_string(),
        person_id: "p_train".to_string(),
        source_fps: 30.0,
        width: 320,
        height: 240,
        duration_ms: 3000,
        skeleton_id: motions_core::SkeletonId::Coco17,
        joint_names: motions_core::SkeletonId::Coco17.joint_names().iter().map(|s| (*s).to_string()).collect(),
        coordinate_space: motions_core::CoordinateSpace::Pixels,
        pose_model_id: "fake_pose".to_string(),
        pose_model_version: "1.0.0".to_string(),
        pose_model_sha256: onnx_sha.clone(),
        detector_model_id: None,
        detector_model_sha256: None,
        source_joint_map: None,
        source_landmarks_sha256: None,
        source_video_sha256: None,
        extraction_config_fingerprint: None,
    };
    fs::write(&dot_path, serde_json::to_vec_pretty(&json!({"header": hdr, "frames": []})).unwrap()).unwrap();

    {
        let mut idx = state.index.write().await;
        idx.videos.push(test_video("vid_t", "p_train", Split::Train, Some(dot_path.display().to_string())));
        idx.videos.push(test_video("vid_s", "p_test", Split::Test, Some(dot_path.display().to_string())));
        idx.models.push(ModelEntry {
            model_id: "fake_pose".to_string(),
            name: "fake".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: motions_core::SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(onnx_path.display().to_string()),
            sha256: Some(onnx_sha),
            input_size: vec![1, 192, 192, 3],
            output_format: motions_inference::OneStageFormat::MoveNet17,
            joint_map: None,
            source_keypoint_count: None,
            notes: String::new(),
        });
        idx.active_pose_model_id = Some("fake_pose".to_string());
        idx.save_atomic(&state.index_path).unwrap();
    }

    // Create a label on train only -> POST /api/jobs/train refuses (400) and leaves test_split_locked false!
    let lbl = http_req(
        addr,
        "POST",
        "/api/labels",
        Some("clinician:1"),
        Some(&json!({
            "video_id": "vid_t",
            "person_id": "p_train",
            "exercise_id": "squat",
            "start_ms": 0,
            "end_ms": 1000,
            "quality": "good",
            "fault_joints": []
        })),
    )
    .await;
    assert!(lbl.status == 200 || lbl.status == 201, "{}", String::from_utf8_lossy(&lbl.body));

    let premature_train = http_req(addr, "POST", "/api/jobs/train", Some("agent:test"), Some(&json!({}))).await;
    assert_eq!(premature_train.status, 400, "missing test-split label must refuse train before locking: {}", String::from_utf8_lossy(&premature_train.body));
    assert!(!state.index.read().await.test_split_locked, "refused train must NOT lock test split");

    // Add a label on the test split video too -> now POST /api/jobs/train accepts and locks test split.
    let lbl_test = http_req(
        addr,
        "POST",
        "/api/labels",
        Some("clinician:1"),
        Some(&json!({
            "video_id": "vid_s",
            "person_id": "p_test",
            "exercise_id": "squat",
            "start_ms": 0,
            "end_ms": 1000,
            "quality": "good",
            "fault_joints": []
        })),
    )
    .await;
    assert!(lbl_test.status == 200 || lbl_test.status == 201, "{}", String::from_utf8_lossy(&lbl_test.body));

    // Start training -> 202 Accepted -> test_split_locked becomes true immediately.
    let train = http_req(addr, "POST", "/api/jobs/train", Some("agent:test"), Some(&json!({}))).await;
    assert_eq!(train.status, 202, "{}", String::from_utf8_lossy(&train.body));
    assert!(state.index.read().await.test_split_locked);
    let disk_index: ProjectIndex =
        serde_json::from_str(&fs::read_to_string(&state.index_path).unwrap()).unwrap();
    assert!(disk_index.test_split_locked);

    // Now test video cannot move out of test -> 409.
    let mv = http_req(
        addr,
        "PATCH",
        "/api/videos/vid_s",
        Some("agent:test"),
        Some(&json!({ "split": "train" })),
    )
    .await;
    assert_eq!(mv.status, 409);

    wb_handle.abort();
    let _ = fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autolabel_fails_fast_on_401_and_marks_job_failed() {
    let work = temp_workdir("failfast");
    let data_dir = work.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_ff1", "vid_ff1_r0", "p_ff1", "sha_ff1");
    write_card(&data_dir, "vid_ff2", "vid_ff2_r0", "p_ff2", "sha_ff2");
    write_card(&data_dir, "vid_ff3", "vid_ff3_r0", "p_ff3", "sha_ff3");

    let env_name = format!("MOTIONS_TEST_AUTOLABEL_401_{}", std::process::id());
    // SAFETY: unique env var name per process/test.
    unsafe { std::env::set_var(&env_name, "bad-key-secret") };

    let (mock_url, mock_shared, mock_handle) = start_mock_llm().await;
    let (_state, addr, wb_handle) = start_workbench(&data_dir).await;

    let resp = http_req(
        addr,
        "POST",
        "/api/jobs/autolabel",
        Some("agent:test"),
        Some(&json!({
            "provider": "openai_compat",
            "model": "unauth-model",
            "api_key_env": env_name,
            "base_url": format!("{mock_url}/v1"),
            "max_tasks": 10,
            "max_retries": 2,
            "delay_ms": 0
        })),
    )
    .await;
    assert_eq!(resp.status, 202);
    let job_id = resp.json()["job_id"].as_str().unwrap().to_string();

    let deadline = Instant::now() + Duration::from_secs(30);
    let final_job = loop {
        let j = http_req(addr, "GET", &format!("/api/jobs/{job_id}"), None, None).await.json();
        if matches!(j["status"].as_str(), Some("succeeded" | "failed")) {
            break j;
        }
        assert!(Instant::now() < deadline, "timed out waiting for failfast job: {j}");
        tokio::time::sleep(Duration::from_millis(30)).await;
    };

    assert_eq!(final_job["status"], json!("failed"), "401 must fail job, not succeed: {final_job}");
    assert_eq!(final_job["stats"]["labeled"], json!(0));
    assert_eq!(final_job["stats"]["failed"], json!(1));
    assert_eq!(final_job["stats"]["aborted_early"], json!(true));
    assert!(!final_job.to_string().contains("bad-key-secret"));
    assert_eq!(
        mock_shared.lock().unwrap().calls.len(),
        1,
        "must abort after 1st 401 instead of burning calls on remaining cards"
    );

    mock_handle.abort();
    wb_handle.abort();
    let _ = fs::remove_dir_all(&work);
}
