//! Integration tests for `motions-workbench` HTTP API and static offline UI serving.

use std::net::SocketAddr;
use std::path::PathBuf;

use motions_workbench::{AppState, build_router};
use serde_json::json;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

#[tokio::test]
async fn workbench_api_and_static_ui_smoke() {
    let root = repo_root();
    let data_dir = std::env::temp_dir().join(format!("motions_wb_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);

    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create workbench state");

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");

    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // Simple raw HTTP/1.1 GET helper using Tokio TCP (zero extra test dependencies).
    let raw_get = |path: &str| {
        let path = path.to_string();
        async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
            let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            stream.write_all(req.as_bytes()).await.expect("write");
            let mut resp = String::new();
            stream.read_to_string(&mut resp).await.expect("read");
            resp
        }
    };

    let health = raw_get("/api/health").await;
    assert!(health.starts_with("HTTP/1.1 200"), "health={health}");
    assert!(health.contains("\"local_only\":true"));
    assert!(health.contains("\"bundle_loaded\":false"));
    assert!(health.contains("\"bundle_info\":null"));

    let index = raw_get("/api/index").await;
    assert!(index.starts_with("HTTP/1.1 200"), "index={index}");
    assert!(index.contains("\"models\":[]"));
    assert!(!index.contains("rtmo_s_coco17"));

    let ui = raw_get("/").await;
    assert!(ui.starts_with("HTTP/1.1 200"), "ui={ui}");
    assert!(ui.contains("motions-lab — Training &amp; Evaluation"));

    let verify = raw_get("/api/bundle/verify").await;
    assert!(verify.starts_with("HTTP/1.1 400"), "verify={verify}");

    let benchmark = raw_get("/api/benchmark").await;
    assert!(benchmark.starts_with("HTTP/1.1 404"), "benchmark={benchmark}");

    // Verify POST /api/labels saves cleanly
    let body = json!({
        "video_id": "test_video_01",
        "person_id": "p1",
        "exercise_id": "squat",
        "start_ms": 100,
        "end_ms": 1600,
        "quality": "good",
        "fault_joints": [],
        "notes": "smoke test"
    })
    .to_string();
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let req = format!(
            "POST /api/labels HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.expect("read");
        assert!(resp.starts_with("HTTP/1.1 201"), "create_label={resp}");
    }

    let labels = raw_get("/api/labels").await;
    assert!(labels.contains("smoke test"));

    // Verify GET /api/settings, PUT /api/settings, validation error, and POST /api/settings/reset
    let settings_resp = raw_get("/api/settings").await;
    assert!(settings_resp.starts_with("HTTP/1.1 200"), "settings={settings_resp}");
    assert!(settings_resp.contains("\"default_train_epochs\":12"));
    assert!(settings_resp.contains("\"duration_ms\":5000"));

    let settings_body = settings_resp
        .split("\r\n\r\n")
        .nth(1)
        .expect("settings json body");
    let mut parsed: serde_json::Value = serde_json::from_str(settings_body).expect("parse settings");
    let mut updated = parsed["settings"].clone();
    updated["default_train_epochs"] = json!(16);
    let updated_str = updated.to_string();
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let req = format!(
            "PUT /api/settings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            updated_str.len(),
            updated_str
        );
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.expect("read");
        assert!(resp.starts_with("HTTP/1.1 200"), "put_settings={resp}");
    }
    let after_put = raw_get("/api/settings").await;
    assert!(after_put.contains("\"default_train_epochs\":16"));

    // Invalid split ratios must be rejected with 400
    parsed["settings"]["split_train_ratio"] = json!(0.8);
    parsed["settings"]["split_val_ratio"] = json!(0.5);
    let bad_str = parsed["settings"].to_string();
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let req = format!(
            "PUT /api/settings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_str.len(),
            bad_str
        );
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.expect("read");
        assert!(resp.starts_with("HTTP/1.1 400"), "bad_settings={resp}");
    }

    // Reset restores default 12 epochs
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let req = "POST /api/settings/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.expect("read");
        assert!(resp.starts_with("HTTP/1.1 200"), "reset_settings={resp}");
        assert!(resp.contains("\"default_train_epochs\":12"));
    }

    let raw_json_req = |method: &'static str, path: &str, body: String| {
        let path = path.to_string();
        async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).await.expect("write");
            let mut resp = String::new();
            stream.read_to_string(&mut resp).await.expect("read");
            resp
        }
    };

    // Evaluate frame: ONNX must fail loudly (400) with no trained bundle loaded, never silently fall back.
    let zero_keypoints: Vec<serde_json::Value> = (0..17)
        .map(|_| json!({ "x": 0.0, "y": 0.0, "score": 1.0 }))
        .collect();
    let evaluate_body = |engine: &str| {
        json!({
            "exercise_id": "squat",
            "engine": engine,
            "frame_width": 640,
            "frame_height": 480,
            "skeleton_id": "coco17",
            "end_timestamp_ms": 1000,
            "frames": [
                {
                    "frame_index": 0,
                    "timestamp_ms": 1000,
                    "person_bbox": null,
                    "keypoints": zero_keypoints
                }
            ]
        })
        .to_string()
    };

    let onnx_eval = raw_json_req("POST", "/api/evaluate/frame", evaluate_body("onnx")).await;
    assert!(
        onnx_eval.starts_with("HTTP/1.1 400"),
        "onnx_eval={onnx_eval}"
    );
    assert!(
        onnx_eval.contains("No trained ONNX judging bundle is loaded"),
        "onnx_eval={onnx_eval}"
    );

    let baseline_eval =
        raw_json_req("POST", "/api/evaluate/frame", evaluate_body("baseline")).await;
    assert!(
        baseline_eval.starts_with("HTTP/1.1 200"),
        "baseline_eval={baseline_eval}"
    );

    // Downloadable seeing-model catalog contains both verified Apache-2.0 MoveNet models.
    let catalog = raw_get("/api/models/catalog").await;
    assert!(catalog.starts_with("HTTP/1.1 200"), "catalog={catalog}");
    assert!(catalog.contains("\"movenet_lightning\""), "catalog={catalog}");
    assert!(catalog.contains("\"movenet_thunder\""), "catalog={catalog}");
    assert!(catalog.contains("\"Apache-2.0\""), "catalog={catalog}");

    // Unknown download requests must be rejected without hitting the network.
    let unknown_download = raw_json_req(
        "POST",
        "/api/models/download",
        json!({ "model_id": "not_a_real_model" }).to_string(),
    )
    .await;
    assert!(
        unknown_download.starts_with("HTTP/1.1 400"),
        "unknown_download={unknown_download}"
    );

    // Register two local model files and switch the active model via PUT.
    let model_a_path = data_dir.join("local_model_a.onnx");
    let model_b_path = data_dir.join("local_model_b.onnx");
    std::fs::write(&model_a_path, b"fake onnx model a").expect("write model a");
    std::fs::write(&model_b_path, b"fake onnx model b").expect("write model b");

    for (id, name, path) in [
        ("local_model_a", "Local Model A", &model_a_path),
        ("local_model_b", "Local Model B", &model_b_path),
    ] {
        let register = raw_json_req(
            "POST",
            "/api/models/register",
            json!({
                "model_id": id,
                "name": name,
                "local_path": path.display().to_string(),
                "skeleton_id": "coco17",
                "licence": "Apache-2.0",
                "commercial_ok": true
            })
            .to_string(),
        )
        .await;
        assert!(
            register.starts_with("HTTP/1.1 201"),
            "register={register}"
        );
    }

    let set_active = raw_json_req(
        "PUT",
        "/api/models/active",
        json!({ "model_id": "local_model_a" }).to_string(),
    )
    .await;
    assert!(set_active.starts_with("HTTP/1.1 200"), "set_active={set_active}");
    assert!(set_active.contains("\"active_pose_model_id\":\"local_model_a\""));

    let index_after_switch = raw_get("/api/index").await;
    assert!(index_after_switch.starts_with("HTTP/1.1 200"));
    assert!(index_after_switch.contains("\"active_pose_model_id\":\"local_model_a\""));
    assert!(index_after_switch.contains("\"local_model_a\""));
    assert!(index_after_switch.contains("\"local_model_b\""));

    let missing_active = raw_json_req(
        "PUT",
        "/api/models/active",
        json!({ "model_id": "nonexistent_model" }).to_string(),
    )
    .await;
    assert!(
        missing_active.starts_with("HTTP/1.1 404"),
        "missing_active={missing_active}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&data_dir);
}


async fn raw_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &str,
    body: Option<&serde_json::Value>,
) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.expect("read");
    resp
}

fn json_body(resp: &str) -> serde_json::Value {
    let raw = resp.split("\r\n\r\n").nth(1).expect("http response body");
    serde_json::from_str(raw).unwrap_or_else(|e| panic!("parse json body ({e}): {raw}"))
}

#[tokio::test]
async fn create_label_with_fault_verdicts_uses_exercise_rubric() {
    let repo_root = repo_root();
    let tmp = std::env::temp_dir().join(format!("motions_wb_verdict_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let fake_root = tmp.join("root");
    let data_dir = tmp.join("data");
    std::fs::create_dir_all(&fake_root).expect("create fake root");
    std::fs::create_dir_all(&data_dir).expect("create data dir");
    // Only the rubrics directory is needed from the repo; keep bundle dir empty.
    #[cfg(unix)]
    std::os::unix::fs::symlink(repo_root.join("rubrics"), fake_root.join("rubrics"))
        .expect("symlink rubrics");

    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root.join("ui"),
        fake_root.join("bundle"),
    )
    .expect("create workbench state");
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    let verdict_body = json!({
        "video_id": "test_video_01",
        "person_id": "p1",
        "exercise_id": "squat",
        "start_ms": 2000,
        "end_ms": 3200,
        "quality": "needs_work",
        "fault_joints": ["legacy_joint_ignored"],
        "fault_verdicts": [
            { "fault_id": "knee_valgus", "verdict": "yes", "confidence": 0.9, "evidence_frame": 12, "reason": "knees cave in" },
            { "fault_id": "shallow_depth", "verdict": "no", "decided_by": "llm" }
        ],
        "notes": "verdict test"
    });
    let verdict_resp = raw_http(addr, "POST", "/api/labels", "", Some(&verdict_body)).await;
    assert!(verdict_resp.starts_with("HTTP/1.1 201"), "verdict label={verdict_resp}");
    let verdict_json = json_body(&verdict_resp);
    assert_eq!(verdict_json["fault_joints"], json!(["knee_valgus"]));
    assert_eq!(verdict_json["rubric_version"], json!("1.0.0"));
    assert_eq!(verdict_json["fault_verdicts"][0]["decided_by"], json!("llm"));
    assert_eq!(verdict_json["fault_verdicts"][1]["decided_by"], json!("code"));

    let labels_resp = raw_http(addr, "GET", "/api/labels", "", None).await;
    assert!(labels_resp.contains("verdict test"));

    let bad_confidence = json!({
        "video_id": "test_video_01",
        "person_id": "p1",
        "exercise_id": "squat",
        "start_ms": 0,
        "end_ms": 1000,
        "quality": "good",
        "fault_verdicts": [{ "fault_id": "knee_valgus", "verdict": "no", "confidence": 2.0 }]
    });
    let bad_resp = raw_http(addr, "POST", "/api/labels", "", Some(&bad_confidence)).await;
    assert!(bad_resp.starts_with("HTTP/1.1 400"), "bad confidence={bad_resp}");

    let empty_fault = json!({
        "video_id": "test_video_01",
        "person_id": "p1",
        "exercise_id": "squat",
        "start_ms": 0,
        "end_ms": 1000,
        "quality": "good",
        "fault_verdicts": [{ "fault_id": "  ", "verdict": "no" }]
    });
    let empty_resp = raw_http(addr, "POST", "/api/labels", "", Some(&empty_fault)).await;
    assert!(empty_resp.starts_with("HTTP/1.1 400"), "empty fault_id={empty_resp}");

    server.abort();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn phase_a_label_rules_exercises_catalog_and_rubric_isolation() {
    let repo = repo_root();
    let tmp = std::env::temp_dir().join(format!("motions_wb_phase_a_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let fake_root = tmp.join("root");
    let data_dir = tmp.join("data");
    let rubrics_dir = fake_root.join("rubrics");
    std::fs::create_dir_all(&rubrics_dir).expect("create rubrics dir");
    std::fs::create_dir_all(&data_dir).expect("create data dir");
    for entry in std::fs::read_dir(repo.join("rubrics")).expect("read repo rubrics") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            let name = path.file_name().expect("filename");
            std::fs::copy(&path, rubrics_dir.join(name)).expect("copy rubric");
        }
    }
    // Custom rubric for an exercise outside the starter 3.
    std::fs::write(
        rubrics_dir.join("custom_lunge.json"),
        serde_json::to_string_pretty(&json!({
            "exercise_id": "custom_lunge",
            "rubric_version": "2.3.0",
            "title": "Custom Lunge Rubric",
            "summary": "Test custom lunge rubric.",
            "faults": [{
                "id": "lunge_valgus",
                "title": "Lunge knee valgus",
                "description": "Knee caves inward during lunge.",
                "decided_by": "llm",
                "target_joints": ["left_knee", "right_knee"]
            }]
        }))
        .expect("serialize custom rubric"),
    )
    .expect("write custom rubric");

    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo.join("ui"),
        fake_root.join("bundle"),
    )
    .expect("create workbench state");
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // 1. quality validation and no-rubric non-empty fault_verdicts rejection.
    for (body, needle) in [
        (
            json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":0,"end_ms":1000,"quality":"excellent"}),
            "quality must be",
        ),
        (
            json!({"video_id":"v1","person_id":"p1","exercise_id":"plank","start_ms":0,"end_ms":1000,"quality":"good","fault_verdicts":[{"fault_id":"core_sag","verdict":"yes"}]}),
            "no rubric for exercise",
        ),
        (
            json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":0,"end_ms":1000,"quality":"needs_work","fault_verdicts":[{"fault_id":"not_a_squat_fault","verdict":"yes"}]}),
            "unknown fault_id",
        ),
        (
            json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":0,"end_ms":1000,"quality":"needs_work","fault_verdicts":[{"fault_id":"knee_valgus","verdict":"yes"},{"fault_id":"knee_valgus","verdict":"no"}]}),
            "duplicate fault_id",
        ),
    ] {
        let resp = raw_http(addr, "POST", "/api/labels", "", Some(&body)).await;
        assert!(resp.starts_with("HTTP/1.1 400"), "expected 400, got: {resp}");
        assert!(resp.contains(needle), "missing '{needle}' in {resp}");
    }

    // 2. Quality-only manual label works for a pose without a rubric.
    let plank_label = json!({"video_id":"v1","person_id":"p1","exercise_id":"plank","start_ms":0,"end_ms":4000,"quality":"good","notes":"plank quality only"});
    let plank_resp = raw_http(addr, "POST", "/api/labels", "", Some(&plank_label)).await;
    assert!(plank_resp.starts_with("HTTP/1.1 201"), "plank quality label: {plank_resp}");
    let plank_json = json_body(&plank_resp);
    assert_eq!(plank_json["rubric_version"], serde_json::Value::Null);
    assert_eq!(plank_json["fault_verdicts"], json!([]));
    let plank_label_id = plank_json["label_id"].as_str().expect("label_id").to_string();

    // 3. Agent vs human code-fault voting rules on label_create.
    let agent_code = json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":1000,"end_ms":2000,"quality":"needs_work","fault_verdicts":[{"fault_id":"shallow_depth","verdict":"yes"}]});
    let agent_resp = raw_http(addr, "POST", "/api/labels", "X-Motions-Actor: agent:reviewer\r\n", Some(&agent_code)).await;
    assert!(agent_resp.starts_with("HTTP/1.1 400"), "agent code vote rejected: {agent_resp}");
    assert!(agent_resp.contains("decided by code"), "{agent_resp}");

    let human_code = raw_http(addr, "POST", "/api/labels", "", Some(&agent_code)).await;
    assert!(human_code.starts_with("HTTP/1.1 201"), "human code override allowed: {human_code}");
    let human_json = json_body(&human_code);
    assert_eq!(human_json["source"], json!("human"));
    assert_eq!(human_json["fault_verdicts"][0]["decided_by"], json!("code"));

    let agent_llm = json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":2100,"end_ms":3100,"quality":"needs_work","fault_verdicts":[{"fault_id":"knee_valgus","verdict":"yes"}]});
    let agent_llm_resp = raw_http(addr, "POST", "/api/labels", "X-Motions-Actor: agent:reviewer\r\n", Some(&agent_llm)).await;
    assert!(agent_llm_resp.starts_with("HTTP/1.1 201"), "agent llm vote allowed: {agent_llm_resp}");

    // 4. Custom rubric labels use its fault_ids and rubric_version.
    let custom_lbl = json!({"video_id":"v1","person_id":"p1","exercise_id":"custom_lunge","start_ms":4000,"end_ms":6000,"quality":"needs_work","fault_verdicts":[{"fault_id":"lunge_valgus","verdict":"yes","confidence":1.0}]});
    let custom_resp = raw_http(addr, "POST", "/api/labels", "", Some(&custom_lbl)).await;
    assert!(custom_resp.starts_with("HTTP/1.1 201"), "custom rubric label: {custom_resp}");
    let custom_json = json_body(&custom_resp);
    assert_eq!(custom_json["rubric_version"], json!("2.3.0"));
    assert_eq!(custom_json["fault_joints"], json!(["lunge_valgus"]));

    // 5. /resolve validates fault membership against the label's rubric.
    let bad_resolve = json!({"overall":"needs_work","status":"gold","fault_verdicts":[{"fault_id":"wrong_fault","verdict":"yes"}]});
    let bad_resolve_resp = raw_http(
        addr,
        "POST",
        &format!("/api/labels/{plank_label_id}/resolve"),
        "",
        Some(&bad_resolve),
    )
    .await;
    // plank label has no rubric -> allowed by ADR-034 when no rubric exists; now test on squat label.
    assert!(bad_resolve_resp.starts_with("HTTP/1.1 200"), "no-rubric resolve allowed: {bad_resolve_resp}");

    let squat_lbl = json!({"video_id":"v1","person_id":"p1","exercise_id":"squat","start_ms":6200,"end_ms":7200,"quality":"needs_work"});
    let squat_created = raw_http(addr, "POST", "/api/labels", "", Some(&squat_lbl)).await;
    let squat_id = json_body(&squat_created)["label_id"].as_str().unwrap().to_string();
    let squat_bad_resolve = raw_http(
        addr,
        "POST",
        &format!("/api/labels/{squat_id}/resolve"),
        "",
        Some(&bad_resolve),
    )
    .await;
    assert!(squat_bad_resolve.starts_with("HTTP/1.1 400"), "squat unknown fault resolve: {squat_bad_resolve}");
    assert!(squat_bad_resolve.contains("unknown fault_id"), "{squat_bad_resolve}");

    let good_resolve = json!({"overall":"good","status":"gold","fault_verdicts":[{"fault_id":"shallow_depth","verdict":"no"}]});
    let good_resolve_resp = raw_http(
        addr,
        "POST",
        &format!("/api/labels/{squat_id}/resolve"),
        "",
        Some(&good_resolve),
    )
    .await;
    assert!(good_resolve_resp.starts_with("HTTP/1.1 200"), "valid resolve: {good_resolve_resp}");
    let gr = json_body(&good_resolve_resp);
    assert_eq!(gr["fault_verdicts"][0]["decided_by"], json!("code"));
    assert_eq!(gr["rubric_version"], json!("1.0.0"));

    // 6. Unknown exercise never silently evaluates as squat.
    let eval_body = json!({
        "exercise_id": "plank",
        "engine": "baseline",
        "frame_width": 640,
        "frame_height": 480,
        "skeleton_id": "coco17",
        "end_timestamp_ms": 1000,
        "frames": []
    });
    let eval_resp = raw_http(addr, "POST", "/api/evaluate/frame", "", Some(&eval_body)).await;
    assert!(eval_resp.starts_with("HTTP/1.1 400"), "unknown exercise eval: {eval_resp}");
    assert!(eval_resp.contains("not supported for evaluation"), "{eval_resp}");

    // 7. A broken custom rubric file cannot break squat reads or the rubric list.
    std::fs::write(rubrics_dir.join("zzz_broken.json"), "{ broken json").expect("write broken rubric");
    let rubrics_resp = raw_http(addr, "GET", "/api/rubrics", "", None).await;
    assert!(rubrics_resp.starts_with("HTTP/1.1 200"), "rubrics still 200: {rubrics_resp}");
    let rubrics_arr: serde_json::Value = json_body(&rubrics_resp);
    assert!(rubrics_arr.as_array().unwrap().iter().any(|r| r["exercise_id"] == "squat"));

    let ex_resp = raw_http(addr, "GET", "/api/exercises", "", None).await;
    assert!(ex_resp.starts_with("HTTP/1.1 200"), "exercises: {ex_resp}");
    let ex_json = json_body(&ex_resp);
    let items = ex_json["exercises"].as_array().expect("exercises array");
    let find_ex = |id: &str| items.iter().find(|e| e["exercise_id"] == id).cloned();
    let squat_ex = find_ex("squat").expect("squat in catalog");
    assert_eq!(squat_ex["has_rubric"], json!(true));
    assert_eq!(squat_ex["detection_supported"], json!(true));
    let plank_ex = find_ex("plank").expect("plank in catalog from saved label");
    assert_eq!(plank_ex["has_rubric"], json!(false));
    assert_eq!(plank_ex["detection_supported"], json!(false));
    let lunge_ex = find_ex("custom_lunge").expect("custom_lunge in catalog");
    assert_eq!(lunge_ex["has_rubric"], json!(true));
    assert_eq!(lunge_ex["detection_supported"], json!(false));
    let errors = ex_json["rubric_errors"].as_array().expect("rubric_errors");
    assert!(errors.iter().any(|e| e["file"] == "zzz_broken.json"), "{errors:?}");

    // Squat label creation still succeeds even while broken rubric file exists.
    let after_broken = raw_http(addr, "POST", "/api/labels", "", Some(&squat_lbl)).await;
    assert!(after_broken.starts_with("HTTP/1.1 201"), "squat unaffected by broken custom rubric: {after_broken}");

    server.abort();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn agent_control_layer_endpoints_smoke() {
    let root = repo_root();
    let data_dir = std::env::temp_dir().join(format!("motions_wb_step1_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);

    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create workbench state");
    let index_path = state.index_path.clone();

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // 1. Pipeline status on an empty project.
    let status_resp = raw_http(addr, "GET", "/api/pipeline/status", "", None).await;
    assert!(status_resp.starts_with("HTTP/1.1 200"), "status={status_resp}");
    let status = json_body(&status_resp);
    let steps = status["steps"].as_array().expect("steps array");
    let step_ids: Vec<&str> = steps.iter().map(|s| s["id"].as_str().unwrap()).collect();
    assert_eq!(
        step_ids,
        vec![
            "seeing_model",
            "videos",
            "dots",
            "splits",
            "reps",
            "labels",
            "trained",
            "bundle"
        ]
    );
    assert_eq!(steps[0]["done"], json!(false));
    assert!(steps.iter().all(|s| !s["done"].as_bool().unwrap()));
    let next_action = &status["next_action"];
    assert_eq!(next_action["step_id"], json!("seeing_model"));
    assert!(
        next_action["command"]
            .as_str()
            .is_some_and(|c| c.starts_with("motions models")),
        "next_action={next_action}"
    );

    // 2. Settings schema is non-empty and well formed.
    let schema_resp = raw_http(addr, "GET", "/api/settings/schema", "", None).await;
    assert!(schema_resp.starts_with("HTTP/1.1 200"), "schema={schema_resp}");
    let schema = json_body(&schema_resp);
    let schema_arr = schema.as_array().expect("schema list");
    assert!(!schema_arr.is_empty());
    let duration_entry = schema_arr
        .iter()
        .find(|e| e["key"] == "bridge.window.duration_ms")
        .expect("duration_ms schema entry");
    assert_eq!(duration_entry["min"], json!(500));
    assert_eq!(duration_entry["max"], json!(30000));
    assert!(schema_arr.iter().all(|e| {
        e["key"].is_string()
            && e["type"].is_string()
            && e["description"].as_str().is_some_and(|s| !s.is_empty())
            && e.get("default").is_some()
    }));

    // 3. Dry-run settings returns changes and does NOT persist.
    let settings_before = json_body(&raw_http(addr, "GET", "/api/settings", "", None).await)["settings"]
        .clone();
    let mut proposed = settings_before.clone();
    proposed["default_train_epochs"] = json!(27);
    proposed["split_seed"] = json!(7);
    proposed["bridge"]["window"]["duration_ms"] = json!(6000);

    let dry_resp = raw_http(
        addr,
        "PUT",
        "/api/settings?dry_run=true",
        "",
        Some(&proposed),
    )
    .await;
    assert!(dry_resp.starts_with("HTTP/1.1 200"), "dry={dry_resp}");
    let dry_body = json_body(&dry_resp);
    assert_eq!(dry_body["dry_run"], json!(true));
    assert_eq!(dry_body["valid"], json!(true));
    let changes = dry_body["changes"].as_array().expect("changes array");
    assert_eq!(changes.len(), 3, "changes={changes:?}");
    assert!(changes.iter().any(|c| {
        c["key"] == "default_train_epochs" && c["old"] == json!(12) && c["new"] == json!(27)
    }));
    assert!(
        changes
            .iter()
            .any(|c| c["key"] == "bridge.window.duration_ms" && c["new"] == json!(6000))
    );

    let settings_after_dry = json_body(&raw_http(addr, "GET", "/api/settings", "", None).await)["settings"]
        .clone();
    assert_eq!(settings_after_dry, settings_before, "dry-run must not mutate settings");
    let typed_before: motions_workbench::WorkbenchSettings =
        serde_json::from_value(settings_before.clone()).expect("typed settings before");
    let disk_index: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&index_path).expect("read index file from disk"),
    )
    .expect("parse disk index");
    let disk_settings: motions_workbench::WorkbenchSettings =
        serde_json::from_value(disk_index["settings"].clone()).expect("typed disk settings");
    assert_eq!(
        disk_settings, typed_before,
        "dry-run must not write index file"
    );

    // 4. Invalid dry-run returns 400 with an error and still does not persist.
    let mut invalid = settings_before.clone();
    invalid["bridge"]["window"]["duration_ms"] = json!(100);
    let bad_dry = raw_http(
        addr,
        "PUT",
        "/api/settings?dry_run=true",
        "",
        Some(&invalid),
    )
    .await;
    assert!(bad_dry.starts_with("HTTP/1.1 400"), "bad_dry={bad_dry}");
    let bad_body = json_body(&bad_dry);
    assert_eq!(bad_body["valid"], json!(false));
    assert!(bad_body["error"].as_str().is_some_and(|s| !s.is_empty()));
    let settings_after_bad =
        json_body(&raw_http(addr, "GET", "/api/settings", "", None).await)["settings"].clone();
    assert_eq!(settings_after_bad, settings_before);

    // 5. Audit log entries are appended for non-GET /api/* requests with the actor header.
    let put_resp = raw_http(
        addr,
        "PUT",
        "/api/settings?dry_run=true",
        "X-Motions-Actor: agent:test-agent\r\n",
        Some(&proposed),
    )
    .await;
    assert!(put_resp.starts_with("HTTP/1.1 200"), "put_resp={put_resp}");

    // Non-GET without X-Motions-Actor header records actor "ui".
    let reset_resp = raw_http(addr, "POST", "/api/settings/reset", "", None).await;
    assert!(reset_resp.starts_with("HTTP/1.1 200"), "reset={reset_resp}");

    // GET requests must not be logged.
    let _ = raw_http(addr, "GET", "/api/health", "", None).await;

    let log_resp = raw_http(addr, "GET", "/api/agent-log", "", None).await;
    assert!(log_resp.starts_with("HTTP/1.1 200"), "log={log_resp}");
    let log_entries = json_body(&log_resp);
    let entries = log_entries.as_array().expect("log array");
    assert!(entries.iter().all(|e| e["method"] != "GET"));

    let agent_entry = entries
        .iter()
        .find(|e| e["actor"] == "agent:test-agent")
        .expect("entry with actor from X-Motions-Actor header");
    assert_eq!(agent_entry["method"], json!("PUT"));
    assert_eq!(agent_entry["path"], json!("/api/settings"));
    assert_eq!(agent_entry["query"], json!("dry_run=true"));
    assert_eq!(agent_entry["status"], json!(200));
    assert!(agent_entry["ts_ms"].is_u64());

    let ui_entry = entries
        .iter()
        .rev()
        .find(|e| e["method"] == "POST" && e["path"] == "/api/settings/reset")
        .expect("reset entry");
    assert_eq!(ui_entry["actor"], json!("ui"));
    assert!(ui_entry["query"].is_null());

    // Last N entries are newest last, and limit is respected.
    let last_two: Vec<serde_json::Value> = entries[entries.len().saturating_sub(2)..].to_vec();
    let limited_resp = raw_http(addr, "GET", "/api/agent-log?limit=2", "", None).await;
    assert!(limited_resp.starts_with("HTTP/1.1 200"));
    assert_eq!(json_body(&limited_resp).as_array().unwrap(), &last_two);

    let max_limited = raw_http(addr, "GET", "/api/agent-log?limit=99999", "", None).await;
    assert!(max_limited.starts_with("HTTP/1.1 200"));
    assert!(json_body(&max_limited).is_array());
    assert!(data_dir.join("agent_log.jsonl").is_file());

    // 6. Dataset import with a missing file returns 400 with all problems and imports nothing.
    assert_eq!(json_body(&raw_http(addr, "GET", "/api/index", "", None).await)["videos"], json!([]));

    // An existing dummy file that would pass existence validation, plus a missing file entry.
    std::fs::write(data_dir.join("exists_but_never_imported.mp4"), b"placeholder bytes")
        .expect("write placeholder file");
    let manifest = json!({
        "dataset": "public_ds",
        "licence": "CC-BY-4.0",
        "commercial_ok": true,
        "root_dir": data_dir.display().to_string(),
        "videos": [
            { "path": "exists_but_never_imported.mp4", "person_id": "p1", "exercise_id": "squat" },
            { "path": "missing_video.mp4", "person_id": "p2", "exercise_id": "squat" }
        ]
    });
    let manifest_path = data_dir.join("bad_manifest.json");
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap())
        .expect("write manifest");

    let ds_resp = raw_http(
        addr,
        "POST",
        "/api/datasets/import",
        "X-Motions-Actor: agent:importer\r\n",
        Some(&json!({ "manifest_path": manifest_path.display().to_string() })),
    )
    .await;
    assert!(ds_resp.starts_with("HTTP/1.1 400"), "ds_resp={ds_resp}");
    let ds_body = json_body(&ds_resp);
    assert!(ds_body["error"].as_str().is_some_and(|s| !s.is_empty()));
    let problems = ds_body["errors"].as_array().expect("errors list on 400");
    assert!(
        problems
            .iter()
            .any(|p| p.as_str().is_some_and(|s| s.contains("missing_video.mp4"))),
        "problems={problems:?}"
    );

    let index_after_ds = json_body(&raw_http(addr, "GET", "/api/index", "", None).await);
    assert_eq!(index_after_ds["videos"], json!([]), "nothing should be imported on invalid manifest");
    let disk_after_ds: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&index_path).expect("read index file from disk"),
    )
    .expect("parse disk index");
    assert_eq!(disk_after_ds["videos"], json!([]));

    server.abort();
    let _ = std::fs::remove_dir_all(&data_dir);
}



#[tokio::test]
async fn streamable_http_mcp_and_client_service_endpoints_work() {
    let root = repo_root();
    let data_dir = std::env::temp_dir().join(format!(
        "motions_mcp_http_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&data_dir);

    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        data_dir.join("bundle"),
    )
    .expect("create workbench state");

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    state.set_listen_addr(addr);

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    async fn raw_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &str,
        body: Option<&serde_json::Value>,
    ) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let payload = body.map(|b| b.to_string()).unwrap_or_default();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            addr.port(),
            payload.len()
        );
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.expect("read");
        resp
    }

    fn json_body(raw: &str) -> serde_json::Value {
        let sep = raw.find("\r\n\r\n").expect("http header separator");
        serde_json::from_str(&raw[sep + 4..]).expect("json body")
    }

    // 1. /api/health reports environment readiness and mcp_http_url
    let health = json_body(&raw_http(addr, "GET", "/api/health", "", None).await);
    assert_eq!(health["ok"], json!(true));
    assert!(health["environment"]["ffmpeg_available"].is_boolean());
    assert!(health["environment"]["mcp_http_url"].as_str().is_some());

    // 2. /api/mcp/clients lists all 8 AI agents
    let clients = json_body(&raw_http(addr, "GET", "/api/mcp/clients", "", None).await);
    assert_eq!(clients["clients"].as_array().unwrap().len(), 8);

    // 3. /api/service/status responds 200
    let svc = raw_http(addr, "GET", "/api/service/status", "", None).await;
    assert!(svc.starts_with("HTTP/1.1 200"), "svc={svc}");

    // 4. Non-loopback Origin is rejected with 403
    let bad_origin = raw_http(
        addr,
        "POST",
        "/mcp",
        "Origin: https://evil.example\r\n",
        Some(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})),
    )
    .await;
    assert!(bad_origin.starts_with("HTTP/1.1 403"), "bad_origin={bad_origin}");

    // 5. POST /mcp initialize returns 200, Mcp-Session-Id, onboarding instructions, and prompts capability
    let init_resp = raw_http(
        addr,
        "POST",
        "/mcp",
        "",
        Some(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})),
    )
    .await;
    assert!(init_resp.starts_with("HTTP/1.1 200"), "init_resp={init_resp}");
    assert!(
        init_resp.to_ascii_lowercase().contains("mcp-session-id:"),
        "missing Mcp-Session-Id header: {init_resp}"
    );
    let init_json = json_body(&init_resp);
    assert_eq!(init_json["result"]["capabilities"]["prompts"], json!({}));
    assert!(
        init_json["result"]["instructions"]
            .as_str()
            .is_some_and(|s| s.contains("ONBOARDING"))
    );

    // 6. POST /mcp notifications/initialized returns 202 Accepted
    let notif = raw_http(
        addr,
        "POST",
        "/mcp",
        "",
        Some(&json!({"jsonrpc":"2.0","method":"notifications/initialized"})),
    )
    .await;
    assert!(notif.starts_with("HTTP/1.1 202"), "notif={notif}");

    // 7. POST /mcp tools/list returns all 80 tools, prompts/list returns 3 prompts & resources/list returns 4 guide topics + 2 ADR-038 session/line context URIs
    let tools = json_body(
        &raw_http(
            addr,
            "POST",
            "/mcp",
            "",
            Some(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})),
        )
        .await,
    );
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 80);

    let resources = json_body(
        &raw_http(
            addr,
            "POST",
            "/mcp",
            "",
            Some(&json!({"jsonrpc":"2.0","id":20,"method":"resources/list"})),
        )
        .await,
    );
    assert_eq!(resources["result"]["resources"].as_array().unwrap().len(), 6);
    let res_uris: Vec<&str> = resources["result"]["resources"].as_array().unwrap().iter().filter_map(|r| r["uri"].as_str()).collect();
    assert!(res_uris.contains(&"motions://training-sessions/session_0001/context"), "{res_uris:?}");
    assert!(res_uris.contains(&"motions://training-sessions/session_0001/lines/line_0001/context"), "{res_uris:?}");

    let prompts = json_body(
        &raw_http(
            addr,
            "POST",
            "/mcp",
            "",
            Some(&json!({"jsonrpc":"2.0","id":3,"method":"prompts/list"})),
        )
        .await,
    );
    assert_eq!(prompts["result"]["prompts"].as_array().unwrap().len(), 3);

    // 8. prompts/get returns fresh but capped session/line/readiness context, not full reports.
    let guided = json_body(
        &raw_http(
            addr,
            "POST",
            "/mcp",
            "",
            Some(&json!({
                "jsonrpc":"2.0",
                "id":30,
                "method":"prompts/get",
                "params": {
                    "name":"motions_get_started",
                    "arguments": {
                        "user_goal":"train squats",
                        "session_id":"session_0001",
                        "line_id":"line_0001"
                    }
                }
            })),
        )
        .await,
    );
    let guided_text = guided["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(guided_text.starts_with("[Compact context"), "{guided_text}");
    assert!(guided_text.contains("session_0001"), "{guided_text}");
    assert!(guided_text.contains("line_0001"), "{guided_text}");
    assert!(guided_text.contains("Pipeline next:"), "{guided_text}");
    assert!(guided_text.contains("Readiness:"), "{guided_text}");
    assert!(guided_text.contains("train squats"), "{guided_text}");
    assert!(!guided_text.contains("recent_decisions"), "{guided_text}");
    let guided_context = guided_text.split("\n\n").next().unwrap();
    assert!(guided_context.chars().count() <= 1400, "{guided_context}");

    // 9. POST /mcp tools/call server_health works end-to-end against this server
    let call = json_body(
        &raw_http(
            addr,
            "POST",
            "/mcp",
            "",
            Some(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "server_health", "arguments": {} }
            })),
        )
        .await,
    );
    assert_eq!(call["result"]["isError"], json!(false), "call={call}");
    let tool_text = call["result"]["content"][0]["text"].as_str().unwrap();
    let parsed_health: serde_json::Value = serde_json::from_str(tool_text).unwrap();
    assert_eq!(parsed_health["ok"], json!(true));
    assert!(parsed_health["environment"]["ffmpeg_available"].is_boolean());

    // 10. DELETE /mcp closes session cleanly with 204
    let del = raw_http(addr, "DELETE", "/mcp", "Mcp-Session-Id: motions-test\r\n", None).await;
    assert!(del.starts_with("HTTP/1.1 204"), "del={del}");

    server.abort();
    let _ = std::fs::remove_dir_all(&data_dir);
}


#[tokio::test]
async fn testing_videos_stay_isolated_from_training_pipeline() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let data_dir = std::env::temp_dir().join(format!(
        "motions_testing_videos_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&data_dir);
    std::fs::create_dir_all(&data_dir).unwrap();

    // Generate a tiny real MP4 clip locally via ffmpeg.
    let sample_mp4 = data_dir.join("sample_clip.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=10:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            sample_mp4.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("ffmpeg must be installed to run testing video upload test");
    assert!(status.success(), "ffmpeg failed generating sample_clip.mp4");
    let mp4_bytes = std::fs::read(&sample_mp4).unwrap();

    let root = repo_root();
    let ui_dir = root.join("ui");
    let bundle_dir = data_dir.join("bundle");
    let state = AppState::new(root, data_dir.clone(), ui_dir, bundle_dir).unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Build raw multipart/form-data upload request to POST /api/testing/videos/upload.
    let boundary = "----MotionsTestingBoundary7MA4YWxkTrZu0gW";
    let mut mp_body: Vec<u8> = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"exercise_id\"\r\n\r\nglute_bridge\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"quick_test.mp4\"\r\nContent-Type: video/mp4\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&mp4_bytes);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /api/testing/videos/upload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        mp_body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(&mp_body).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let upload_resp = String::from_utf8_lossy(&raw).to_string();
    assert!(
        upload_resp.starts_with("HTTP/1.1 201"),
        "expected 201 Created, got: {upload_resp}"
    );
    let sep = upload_resp.find("\r\n\r\n").unwrap();
    let created: serde_json::Value = serde_json::from_str(&upload_resp[sep + 4..]).unwrap();
    let video_id = created["video_id"].as_str().unwrap().to_string();
    assert!(video_id.starts_with("testvid_"), "video_id={video_id}");
    assert_eq!(created["exercise_id"], json!("glute_bridge"));
    let saved_path = PathBuf::from(created["local_path"].as_str().unwrap());
    assert!(saved_path.is_file(), "uploaded testing file must exist on disk");

    // Helper for simple JSON GET/DELETE requests.
    async fn req(addr: SocketAddr, method: &str, path: &str) -> (u16, String) {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req_str = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req_str.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf).to_string();
        let code: u16 = text
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let body = text
            .find("\r\n\r\n")
            .map(|i| text[i + 4..].to_string())
            .unwrap_or_default();
        (code, body)
    }

    // 1. Testing list contains the clip, while Training videos list & pipeline stay completely clean.
    let (code, body) = req(addr, "GET", "/api/testing/videos").await;
    assert_eq!(code, 200);
    let tv: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(tv["total"], json!(1));
    assert_eq!(tv["videos"][0]["video_id"], json!(video_id));

    let (code, body) = req(addr, "GET", "/api/videos").await;
    assert_eq!(code, 200);
    let train_vids: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(train_vids["total"], json!(0), "testing upload must never appear in /api/videos");

    let (code, body) = req(addr, "GET", "/api/index").await;
    assert_eq!(code, 200);
    let idx_json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(idx_json["videos"].as_array().unwrap().len(), 0);
    assert_eq!(idx_json["testing_videos"].as_array().unwrap().len(), 1);

    let (code, body) = req(addr, "GET", "/api/pipeline/status").await;
    assert_eq!(code, 200);
    let pipe: serde_json::Value = serde_json::from_str(&body).unwrap();
    let vids_step = pipe["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "videos")
        .unwrap();
    assert_eq!(vids_step["done"], json!(false), "testing clip must not advance Training videos step");

    // 2. Streaming works from /api/testing/videos/{id}/stream.
    let (code, _) = req(addr, "GET", &format!("/api/testing/videos/{video_id}/stream")).await;
    assert_eq!(code, 200);

    // 3. Even if training test split is locked, deleting a testing clip succeeds and cleans up disk.
    {
        let mut idx = state.index.write().await;
        idx.test_split_locked = true;
    }
    let (code, _) = req(addr, "DELETE", &format!("/api/testing/videos/{video_id}")).await;
    assert_eq!(code, 200);
    assert!(!saved_path.exists(), "deleted testing clip file should be removed from disk");

    let (code, body) = req(addr, "GET", "/api/testing/videos").await;
    assert_eq!(code, 200);
    let tv_after: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(tv_after["total"], json!(0));

    server.abort();
    let _ = std::fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn updates_status_check_prefs_and_dry_run_apply_work_against_mock_release_server() {
    use axum::routing::get;

    let work = std::env::temp_dir().join(format!(
        "motions_updates_api_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    let data_dir = work.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    // Local mock GitHub Releases endpoint returning a newer version + SHA256SUMS.txt.
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let mock_base = format!("http://{mock_addr}");
    let archive_name = if cfg!(target_os = "macos") {
        "motions-cli-macos-arm64.tar.gz"
    } else if cfg!(windows) {
        "motions-cli-windows-x86_64.zip"
    } else {
        "motions-cli-linux-x86_64.tar.gz"
    };
    let good_sha = "f".repeat(64);
    let sums_body = format!("{good_sha}  {archive_name}\n");
    let rel_json = json!({
        "tag_name": "v9.9.9",
        "name": "motions-lab v9.9.9",
        "html_url": format!("{mock_base}/tag/v9.9.9"),
        "body": "Mock release notes",
        "published_at": "2026-12-29T00:00:00Z",
        "prerelease": false,
        "assets": [
            { "name": archive_name, "browser_download_url": format!("{mock_base}/dl/{archive_name}"), "size": 1234 },
            { "name": "SHA256SUMS.txt", "browser_download_url": format!("{mock_base}/dl/SHA256SUMS.txt"), "size": 80 }
        ]
    });
    let mock_app = axum::Router::new()
        .route("/releases/latest", get({ let r = rel_json.clone(); move || async move { axum::Json(r) } }))
        .route("/dl/SHA256SUMS.txt", get({ let s = sums_body.clone(); move || async move { s } }));
    let mock_server = tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

    // Seed cache via race-free helper so test never needs process-global env mutation.
    let seeded = tokio::task::spawn_blocking({
        let d = data_dir.clone();
        let u = mock_base.clone();
        move || motions_workbench::updater::check_for_updates_with_url(&d, true, Some(&u))
    })
    .await
    .unwrap();
    assert!(seeded.update_available);

    let root = repo_root();
    let state = AppState::new(root.clone(), data_dir.clone(), root.join("ui"), work.join("bundle")).unwrap();
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let (code, st_text) = tokio::task::spawn_blocking(move || {
        let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder().http_status_as_error(false).build());
        let mut r = agent.get(&format!("http://{addr}/api/updates/status")).call().unwrap();
        let c = r.status().as_u16();
        let t = r.body_mut().read_to_string().unwrap();
        (c, t)
    })
    .await
    .unwrap();
    assert_eq!(code, 200);
    let st: serde_json::Value = serde_json::from_str(&st_text).unwrap();
    assert_eq!(st["latest_tag"], json!("v9.9.9"));
    assert_eq!(st["update_available"], json!(true));
    assert_eq!(st["checksums_available"], json!(true));

    // Toggle prefs (disable auto_check + dismiss v9.9.9).
    let (code, prefs_text) = tokio::task::spawn_blocking(move || {
        let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder().http_status_as_error(false).build());
        let mut r = agent
            .put(&format!("http://{addr}/api/updates/prefs"))
            .header("Content-Type", "application/json")
            .send(r#"{"auto_check":false,"dismissed_version":"v9.9.9"}"#.as_bytes())
            .unwrap();
        (r.status().as_u16(), r.body_mut().read_to_string().unwrap())
    })
    .await
    .unwrap();
    assert_eq!(code, 200);
    let prefs: serde_json::Value = serde_json::from_str(&prefs_text).unwrap();
    assert_eq!(prefs["auto_check"], json!(false));
    assert_eq!(prefs["dismissed_version"], json!("v9.9.9"));

    // Dry-run apply via race-free helper verifies SHA256SUMS.txt parsing without writing files.
    let dry = tokio::task::spawn_blocking({
        let d = data_dir.clone();
        let u = mock_base.clone();
        move || {
            motions_workbench::updater::apply_update_with_url(
                &d,
                &motions_workbench::updater::ApplyUpdateOptions {
                    target: "cli".into(),
                    dry_run: true,
                    ..motions_workbench::updater::ApplyUpdateOptions::default()
                },
                Some(&u),
                |_, _| {},
                || false,
            )
        }
    })
    .await
    .unwrap()
    .unwrap();
    assert!(dry.dry_run && dry.action_taken == "dry_run" && dry.sha256 == good_sha);

    server.abort();
    mock_server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn testing_videos_import_and_evaluate_enforce_isolation_and_no_fallback() {
    use motions_core::{CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId};
    use motions_inference::write_dot_table;

    let work = std::env::temp_dir().join(format!(
        "motions_testing_import_eval_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    let sample_mp4 = work.join("local_test.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=10:d=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            sample_mp4.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("ffmpeg must be installed");
    assert!(status.success());

    let root = repo_root();
    let data_dir = work.join("data");
    let bundle_dir = work.join("empty_bundle");
    let state = AppState::new(root.clone(), data_dir.clone(), root.join("ui"), bundle_dir).unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let post_json = |path: String, body: serde_json::Value| {
        let url = format!("http://{addr}{path}");
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder()
                    .http_status_as_error(false)
                    .build(),
            );
            let mut resp = agent
                .post(&url)
                .header("Content-Type", "application/json")
                .send(body.to_string().as_bytes())
                .unwrap();
            let code = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            (code, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
        })
    };

    // Missing file -> 400.
    let (code, _) = post_json(
        "/api/testing/videos/import".to_string(),
        json!({ "path": work.join("missing.mp4").display().to_string() }),
    )
    .await
    .unwrap();
    assert_eq!(code, 400);

    // Valid import copies into testing_videos/ without touching Training videos.
    let (code, created) = post_json(
        "/api/testing/videos/import".to_string(),
        json!({ "path": sample_mp4.display().to_string(), "exercise_id": "squat" }),
    )
    .await
    .unwrap();
    assert_eq!(code, 201, "{created}");
    let vid = created["video_id"].as_str().unwrap().to_string();
    let copied = PathBuf::from(created["local_path"].as_str().unwrap());
    assert!(copied.is_file() && copied != sample_mp4);
    assert!(state.index.read().await.videos.is_empty());

    // Evaluating before dot extraction -> 400.
    let (code, _) = post_json(
        format!("/api/testing/videos/{vid}/evaluate"),
        json!({ "engine": "baseline" }),
    )
    .await
    .unwrap();
    assert_eq!(code, 400);

    // Attach a minimal dot table to exercise ONNX no-fallback & baseline evaluation.
    let dot_path = data_dir.join("testing_dots").join(format!("{vid}.json"));
    std::fs::create_dir_all(dot_path.parent().unwrap()).unwrap();
    let kp = Keypoint { x: 80.0, y: 60.0, score: 0.9 };
    let frames: Vec<DotTableFrame> = (0..10)
        .map(|i| DotTableFrame {
            frame_index: i as u64,
            timestamp_ms: i as u64 * 100,
            person_bbox: None,
            keypoints: vec![kp; 17],
        })
        .collect();
    let table = DotTable {
        header: DotTableHeader {
            video_id: vid.clone(),
            person_id: "testing_sandbox".to_string(),
            source_fps: 10.0,
            width: 160,
            height: 120,
            duration_ms: 1000,
            skeleton_id: SkeletonId::Coco17,
            joint_names: SkeletonId::Coco17.joint_names().iter().map(|s| (*s).to_string()).collect(),
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: "test_pose".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "0".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames,
    };
    write_dot_table(&dot_path, &table).unwrap();
    {
        let mut idx = state.index.write().await;
        idx.testing_videos[0].dot_table_path = Some(dot_path.display().to_string());
    }

    // engine="onnx" with no bundle loaded MUST return 400 (no silent fallback!).
    let (code, err_val) = post_json(
        format!("/api/testing/videos/{vid}/evaluate"),
        json!({ "engine": "onnx" }),
    )
    .await
    .unwrap();
    assert_eq!(code, 400, "{err_val}");

    // engine="baseline" succeeds with structured evaluation summary.
    let (code, eval_val) = post_json(
        format!("/api/testing/videos/{vid}/evaluate"),
        json!({ "engine": "baseline" }),
    )
    .await
    .unwrap();
    assert_eq!(code, 200, "{eval_val}");
    assert_eq!(eval_val["video_id"], json!(vid));
    assert_eq!(eval_val["engine"], json!("baseline"));
    assert_eq!(eval_val["total_frames"], json!(10));
    assert!(eval_val["evaluated_windows"].as_u64().unwrap() >= 1);

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn serves_embedded_ui_when_ui_dir_does_not_exist() {
    let work = std::env::temp_dir().join(format!(
        "motions_embedded_ui_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    let data_dir = work.join("data");
    let missing_ui = work.join("no_such_ui");
    let bundle_dir = work.join("bundle");
    motions_workbench::embedded::materialize_runtime_files(&work).expect("materialize");

    let state = AppState::new(work.clone(), data_dir, missing_ui, bundle_dir).expect("state");
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let get_url = |path: &str| {
        let url = format!("http://{addr}{path}");
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder()
                    .http_status_as_error(false)
                    .build(),
            );
            let mut resp = agent.get(&url).call().expect("HTTP GET");
            let code = resp.status().as_u16();
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            (code, ct, body)
        })
    };

    let (code, ct, body) = get_url("/").await.unwrap();
    assert_eq!(code, 200);
    assert!(ct.starts_with("text/html"), "ct={ct}");
    assert!(body.contains("motions"));

    let (code, ct, _) = get_url("/app.js").await.unwrap();
    assert_eq!(code, 200);
    assert!(ct.contains("javascript"), "ct={ct}");

    let (code, ct, _) = get_url("/assets/logo.png").await.unwrap();
    assert_eq!(code, 200);
    assert_eq!(ct, "image/png");

    let (code, _, _) = get_url("/does-not-exist.xyz").await.unwrap();
    assert_eq!(code, 404);

    let (code, _, body) = get_url("/api/health").await.unwrap();
    assert_eq!(code, 200);
    let health: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["environment"]["ui_source"], "embedded");
    assert_eq!(health["environment"]["training_scripts_ready"], true);

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn shutdown_endpoint_blocks_active_jobs_unless_forced_and_triggers_notify() {
    let work = std::env::temp_dir().join(format!(
        "motions_shutdown_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    let state = AppState::new(
        work.clone(),
        work.join("data"),
        work.join("missing_ui"),
        work.join("bundle"),
    )
    .expect("state");
    let shutdown_notify = state.shutdown_notify.clone();
    let (_job_id, guard) = state
        .try_create_exclusive_job("extract_dots", "extract_dots")
        .await
        .expect("acquire active scope");

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let post_shutdown = |origin: Option<&'static str>, force: bool| {
        let url = format!("http://{addr}/api/shutdown");
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder()
                    .http_status_as_error(false)
                    .build(),
            );
            let mut req = agent.post(&url).header("Content-Type", "application/json");
            if let Some(o) = origin {
                req = req.header("Origin", o);
            }
            let mut resp = req
                .send(serde_json::json!({ "force": force }).to_string().as_bytes())
                .expect("POST /api/shutdown");
            let code = resp.status().as_u16();
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            (code, body)
        })
    };

    // 1. Health exposes version, pid, bin_path, and active_mcp_sessions.
    let health_url = format!("http://{addr}/api/health");
    let health_json: serde_json::Value = tokio::task::spawn_blocking(move || {
        let mut r = ureq::get(&health_url).call().unwrap();
        serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap()
    })
    .await
    .unwrap();
    assert!(health_json["version"].as_str().is_some_and(|v| !v.is_empty()));
    assert!(health_json["pid"].as_u64().is_some_and(|p| p > 0));
    assert_eq!(health_json["counts"]["active_jobs"], 1);
    assert_eq!(health_json["counts"]["active_mcp_sessions"], 0);

    // 2. Rejects non-loopback Origin.
    let (code, _) = post_shutdown(Some("https://evil.example"), false).await.unwrap();
    assert_eq!(code, 403);

    // 3. Refuses shutdown while a background job is active (force: false).
    let (code, body) = post_shutdown(None, false).await.unwrap();
    assert_eq!(code, 409, "body={body}");

    // 4. Releasing the job allows graceful shutdown and wakes shutdown_notify.
    drop(guard);
    let (code, body) = post_shutdown(None, false).await.unwrap();
    assert_eq!(code, 200, "body={body}");
    tokio::time::timeout(std::time::Duration::from_secs(2), shutdown_notify.notified())
        .await
        .expect("shutdown_notify should fire");

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

fn piecewise_linear(points: &[(f32, f32)], t: f32) -> f32 {
    if t <= points[0].0 {
        return points[0].1;
    }
    for w in points.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if t <= t1 {
            let f = (t - t0) / (t1 - t0).max(1e-6);
            return v0 + (v1 - v0) * f;
        }
    }
    points.last().map(|p| p.1).unwrap_or(170.0)
}

fn repo_rubrics_files(repo_root: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(repo_root.join("rubrics")).expect("read repo rubrics dir") {
        let path = entry.expect("dir entry").path();
        if path.is_file() {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            out.insert(name, std::fs::read(&path).expect("read rubric file"));
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_1a_custom_exercises_signals_cards_intervals_and_mcp_e2e() {
    use std::time::{Duration, Instant};
    use motions_core::{BoundingBox, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId};
    use motions_inference::write_dot_table;

    let work = std::env::temp_dir().join(format!(
        "motions_slice1a_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    let root = repo_root();
    let rubrics_before = repo_rubrics_files(&root);

    // Generate two real MP4 clips matching our synthetic dot-table durations.
    let make_mp4 = |name: &str, dur: &str| -> PathBuf {
        let p = work.join(name);
        let out = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f", "lavfi",
                "-i", &format!("testsrc=size=320x240:rate=30:duration={dur}"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                p.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("ffmpeg installed");
        assert!(out.success(), "ffmpeg failed creating {name}");
        p
    };
    let lunge_mp4 = make_mp4("front_lunge.mp4", "4.5");
    let plank_mp4 = make_mp4("plank_hold.mp4", "5.0");

    let data_dir = work.join("data");
    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        work.join("bundle"),
    )
    .expect("create workbench state");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Simple async HTTP helpers returning (status_code, parsed_json).
    async fn req_json(addr: SocketAddr, method: &str, path: &str, body: Option<&serde_json::Value>) -> (u16, serde_json::Value) {
        let path = path.to_string();
        let method = method.to_string();
        let body = body.cloned();
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder().http_status_as_error(false).build(),
            );
            let url = format!("http://{addr}{path}");
            let payload = body.map(|b| b.to_string()).unwrap_or_else(|| "{}".to_string());
            let mut resp = match method.as_str() {
                "GET" => agent.get(&url).header("Content-Type", "application/json").call(),
                "POST" => agent.post(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                "PUT" => agent.put(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                "PATCH" => agent.patch(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                other => panic!("bad method {other}"),
            }
            .unwrap();
            let code = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            (code, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
        })
        .await
        .unwrap()
    }
    async fn post_json(addr: SocketAddr, path: &str, body: &serde_json::Value) -> (u16, serde_json::Value) {
        req_json(addr, "POST", path, Some(body)).await
    }
    async fn mcp_tool(addr: SocketAddr, id: i64, name: &str, args: serde_json::Value) -> serde_json::Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        });
        let (code, resp) = post_json(addr, "/mcp", &body).await;
        assert_eq!(code, 200, "MCP HTTP status {code} for {name}: {resp}");
        resp["result"].clone()
    }
    fn mcp_text_json(res: &serde_json::Value) -> serde_json::Value {
        let txt = res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("MCP result missing text content: {res}"));
        serde_json::from_str(txt).unwrap_or_else(|e| panic!("MCP text not JSON ({e}): {txt}"))
    }
    async fn wait_job(addr: SocketAddr, job_id: &str) -> serde_json::Value {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let (code, job) = req_json(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
            assert_eq!(code, 200, "GET job {job_id}: {job}");
            match job["status"].as_str().unwrap_or("") {
                "succeeded" => return job,
                "failed" | "cancelled" => panic!("job {job_id} failed: {job}"),
                _ => {
                    assert!(Instant::now() < deadline, "job {job_id} timed out: {job}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }

    // --- 1. exercises_save for front_lunge (cycle) and plank_hold (hold) via MCP ---
    let lunge_profile_args = json!({
        "exercise_id": "front_lunge",
        "title": "Front Lunge",
        "summary": "Forward lunge on the front knee.",
        "body_region": "lower_body",
        "camera_views": ["side"],
        "phase_labels": {"rest": "Stand", "initiating": "Step down", "peak": "Lunge bottom", "returning": "Drive up"},
        "tag_fields": [{"key": "lead_leg", "values": ["left", "right"], "allow_custom": false}],
        "segmentation": {
            "mode": "cycle",
            "signal": {"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"]},
            "polarity": "dip",
            "min_amplitude_deg": 25.0,
            "min_rep_duration_ms": 400,
            "hysteresis_deg": 10.0,
            "smoothing_window": 3
        },
        "signals": {
            "hip_flex": {"kind": "angle", "joints": ["left_shoulder", "left_hip", "left_knee"]}
        },
        "faults": [
            {"id": "knee_cave", "title": "Knee valgus", "description": "Front knee caves inward", "decided_by": "llm", "target_joints": ["left_knee"]},
            {"id": "shallow_depth", "title": "Shallow lunge", "description": "Front knee bends too little", "decided_by": "code", "code_rule": {"metric": "primary.min", "op": "gt", "threshold": 125.0, "explanation_template": "Knee angle stayed too high"}, "target_joints": ["left_knee"]}
        ]
    });
    let save_lunge = mcp_tool(addr, 1, "exercises_save", lunge_profile_args.clone()).await;
    assert_eq!(save_lunge["isError"], json!(false), "exercises_save front_lunge failed: {save_lunge}");
    let save_lunge_json = mcp_text_json(&save_lunge);
    assert_eq!(save_lunge_json["new_rubric_version"], json!("1.0.0"));
    assert!(data_dir.join("exercises/front_lunge.json").is_file());

    let save_plank = mcp_tool(addr, 2, "exercises_save", json!({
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
    })).await;
    assert_eq!(save_plank["isError"], json!(false), "exercises_save plank_hold failed: {save_plank}");
    assert!(data_dir.join("exercises/plank_hold.json").is_file());

    // GuardrailError envelope is preserved verbatim via MCP on invalid profile (400).
    let bad_save = mcp_tool(addr, 3, "exercises_save", json!({
        "exercise_id": "front_lunge",
        "segmentation": {
            "mode": "cycle",
            "signal": {"kind": "torso_tilt"},
            "polarity": "dip",
            "min_amplitude_deg": 5.0,
            "hysteresis_deg": 20.0
        },
        "faults": lunge_profile_args["faults"]
    })).await;
    assert_eq!(bad_save["isError"], json!(true), "expected guardrail failure: {bad_save}");
    let bad_save_body = mcp_text_json(&bad_save);
    assert_eq!(bad_save_body["reason_code"], json!("invalid_profile"), "{bad_save_body}");
    assert!(bad_save_body["error"].as_str().is_some_and(|s| !s.is_empty()));

    // --- 2. GET /api/exercises shows segmentation_mode & profile_source ---
    let (code, ex_list) = req_json(addr, "GET", "/api/exercises", None).await;
    assert_eq!(code, 200);
    let ex_items = ex_list["exercises"].as_array().unwrap();
    let lunge_item = ex_items.iter().find(|e| e["exercise_id"] == json!("front_lunge")).expect("front_lunge listed");
    assert_eq!(lunge_item["segmentation_mode"], json!("cycle"));
    assert_eq!(lunge_item["profile_source"], json!("project"));
    let plank_item = ex_items.iter().find(|e| e["exercise_id"] == json!("plank_hold")).expect("plank_hold listed");
    assert_eq!(plank_item["segmentation_mode"], json!("hold"));
    assert_eq!(plank_item["profile_source"], json!("project"));

    // Merged rubrics_get returns profile superset.
    let rub_get = mcp_tool(addr, 4, "rubrics_get", json!({"exercise_id": "front_lunge"})).await;
    assert_eq!(rub_get["isError"], json!(false));
    let rub_get_json = mcp_text_json(&rub_get);
    assert_eq!(rub_get_json["segmentation"]["mode"], json!("cycle"));
    assert!(rub_get_json["tag_fields"].is_array());

    // --- 3. Import videos & attach deterministic dot tables ---
    let (code, lunge_imp) = post_json(addr, "/api/videos/import", &json!({
        "path": lunge_mp4.display().to_string(),
        "person_id": "p_lunge",
        "exercise_id": "front_lunge",
        "camera_view": "side",
        "licence": "CC-BY-4.0",
        "commercial_ok": true
    })).await;
    assert!(code == 200 || code == 201, "import lunge failed ({code}): {lunge_imp}");
    let lunge_vid = lunge_imp["video_id"].as_str().unwrap().to_string();

    let (code, plank_imp) = post_json(addr, "/api/videos/import", &json!({
        "path": plank_mp4.display().to_string(),
        "person_id": "p_plank",
        "exercise_id": "plank_hold",
        "camera_view": "side",
        "licence": "CC-BY-4.0",
        "commercial_ok": true
    })).await;
    assert!(code == 200 || code == 201, "import plank failed ({code}): {plank_imp}");
    let plank_vid = plank_imp["video_id"].as_str().unwrap().to_string();

    let skeleton = SkeletonId::Coco17;
    let joint_names: Vec<String> = skeleton.joint_names().iter().map(|s| (*s).to_string()).collect();
    let make_table = |vid: &str, person: &str, duration_ms: u64, n_frames: u64, target_idx: [usize; 3], place: &dyn Fn(f32) -> ([f32; 2], [f32; 2], [f32; 2])| -> DotTable {
        let mut frames = Vec::with_capacity(n_frames as usize);
        for i in 0..n_frames {
            let ts = (i * duration_ms) / n_frames;
            let (pa, pb, pc) = place(ts as f32);
            let mut kps = vec![
                Keypoint::new(125.0, 30.0, 0.98),  // 0 nose
                Keypoint::new(122.0, 27.0, 0.98),  // 1 left_eye
                Keypoint::new(128.0, 27.0, 0.98),  // 2 right_eye
                Keypoint::new(118.0, 29.0, 0.98),  // 3 left_ear
                Keypoint::new(132.0, 29.0, 0.98),  // 4 right_ear
                Keypoint::new(110.0, 50.0, 0.98),  // 5 left_shoulder
                Keypoint::new(140.0, 50.0, 0.98),  // 6 right_shoulder
                Keypoint::new(100.0, 85.0, 0.98),  // 7 left_elbow
                Keypoint::new(150.0, 85.0, 0.98),  // 8 right_elbow
                Keypoint::new(95.0, 120.0, 0.98),  // 9 left_wrist
                Keypoint::new(155.0, 120.0, 0.98), // 10 right_wrist
                Keypoint::new(110.0, 100.0, 0.98), // 11 left_hip
                Keypoint::new(140.0, 100.0, 0.98), // 12 right_hip
                Keypoint::new(110.0, 155.0, 0.98), // 13 left_knee
                Keypoint::new(140.0, 155.0, 0.98), // 14 right_knee
                Keypoint::new(110.0, 210.0, 0.98), // 15 left_ankle
                Keypoint::new(140.0, 210.0, 0.98), // 16 right_ankle
            ];
            kps[target_idx[0]] = Keypoint::new(pa[0], pa[1], 0.99);
            kps[target_idx[1]] = Keypoint::new(pb[0], pb[1], 0.99);
            kps[target_idx[2]] = Keypoint::new(pc[0], pc[1], 0.99);
            let (mut x1, mut y1, mut x2, mut y2) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for kp in &kps {
                x1 = x1.min(kp.x);
                y1 = y1.min(kp.y);
                x2 = x2.max(kp.x);
                y2 = y2.max(kp.y);
            }
            frames.push(DotTableFrame {
                frame_index: i,
                timestamp_ms: ts,
                person_bbox: Some(BoundingBox::new(x1 - 8.0, y1 - 8.0, x2 + 8.0, y2 + 8.0, 0.99)),
                keypoints: kps,
            });
        }
        DotTable {
            header: DotTableHeader {
                video_id: vid.to_string(),
                person_id: person.to_string(),
                source_fps: 30.0,
                width: 320,
                height: 240,
                duration_ms,
                skeleton_id: skeleton,
                joint_names: joint_names.clone(),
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
    };

    let lunge_knee_curve = |t_ms: f32| -> f32 {
        piecewise_linear(&[
            (0.0, 170.0), (600.0, 170.0), (1200.0, 95.0), (1450.0, 95.0), (2050.0, 170.0),
            (2950.0, 170.0), (3550.0, 95.0), (3750.0, 95.0), (4350.0, 170.0), (4500.0, 170.0),
        ], t_ms)
    };
    let lunge_place = move |t_ms: f32| -> ([f32; 2], [f32; 2], [f32; 2]) {
        let th = lunge_knee_curve(t_ms).to_radians();
        ([110.0, 90.0], [110.0, 150.0], [110.0 + 55.0 * th.sin(), 150.0 - 55.0 * th.cos()])
    };
    let plank_body_curve = |t_ms: f32| -> f32 {
        piecewise_linear(&[(0.0, 135.0), (1000.0, 135.0), (1100.0, 175.0), (3500.0, 175.0), (3600.0, 135.0), (5000.0, 135.0)], t_ms)
    };
    let plank_place = move |t_ms: f32| -> ([f32; 2], [f32; 2], [f32; 2]) {
        let th = plank_body_curve(t_ms).to_radians();
        ([110.0, 70.0], [110.0, 130.0], [110.0 + 80.0 * th.sin(), 130.0 - 80.0 * th.cos()])
    };

    let lunge_dots = data_dir.join("dots").join(format!("{lunge_vid}.json"));
    let plank_dots = data_dir.join("dots").join(format!("{plank_vid}.json"));
    std::fs::create_dir_all(lunge_dots.parent().unwrap()).unwrap();
    write_dot_table(&lunge_dots, &make_table(&lunge_vid, "p_lunge", 4500, 135, [11, 13, 15], &lunge_place)).unwrap();
    write_dot_table(&plank_dots, &make_table(&plank_vid, "p_plank", 5000, 150, [5, 11, 15], &plank_place)).unwrap();
    {
        let mut idx = state.index.write().await;
        for v in idx.videos.iter_mut() {
            if v.video_id == lunge_vid {
                v.dot_table_path = Some(lunge_dots.display().to_string());
            } else if v.video_id == plank_vid {
                v.dot_table_path = Some(plank_dots.display().to_string());
            }
        }
        idx.save_atomic(&state.index_path).unwrap();
    }

    // --- 4. signals_compute curves (HTTP + MCP) ---
    let (code, sig_http) = post_json(addr, "/api/signals/compute", &json!({
        "video_id": plank_vid,
        "signals": [{"kind": "angle", "joints": ["left_shoulder", "left_hip", "left_ankle"]}],
        "max_points": 80
    })).await;
    assert_eq!(code, 200, "signals compute HTTP failed: {sig_http}");
    assert_eq!(sig_http["video_id"], json!(plank_vid));
    let sig_series = &sig_http["signals"][0];
    assert_eq!(sig_series["unit"], json!("deg"));
    let n_ts = sig_series["timestamps_ms"].as_array().unwrap().len();
    assert!(n_ts > 0 && n_ts <= 80);
    assert_eq!(sig_series["values"].as_array().unwrap().len(), n_ts);
    assert!(sig_series["stats"]["min"].as_f64().unwrap() < 145.0);
    assert!(sig_series["stats"]["max"].as_f64().unwrap() > 170.0);

    let sig_mcp = mcp_tool(addr, 5, "signals_compute", json!({
        "video_id": lunge_vid,
        "signals": [
            {"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"]},
            {"kind": "builtin", "name": "mean_knee"}
        ],
        "max_points": 40
    })).await;
    assert_eq!(sig_mcp["isError"], json!(false), "signals_compute MCP failed: {sig_mcp}");
    let sig_mcp_json = mcp_text_json(&sig_mcp);
    assert_eq!(sig_mcp_json["signals"].as_array().unwrap().len(), 2);
    assert!(sig_mcp_json["signals"][0]["timestamps_ms"].as_array().unwrap().len() <= 40);

    // Local MCP nested validation rejects malformed SignalSpec without hitting network.
    let bad_sig_mcp = mcp_tool(addr, 6, "signals_compute", json!({
        "video_id": lunge_vid,
        "signals": [{"kind": "angle", "joints": ["left_hip"]}]
    })).await;
    assert_eq!(bad_sig_mcp["isError"], json!(true));

    // --- 5. POST /api/jobs/reps builds cycle & hold cards (+ MCP reps_propose intervals) ---
    let (code, job_start) = post_json(addr, "/api/jobs/reps", &json!({
        "video_ids": [lunge_vid, plank_vid],
        "overwrite": true,
        "keyframes": 6
    })).await;
    assert_eq!(code, 202, "start reps job failed: {job_start}");
    let job = wait_job(addr, job_start["job_id"].as_str().unwrap()).await;
    assert!(job["stats"]["reps_found"].as_u64().unwrap_or(0) >= 3, "expected cycle + hold segments: {job}");

    let (_, lunge_cards_resp) = req_json(addr, "GET", "/api/reps?exercise_id=front_lunge", None).await;
    let lunge_cards = lunge_cards_resp.as_array().cloned().or_else(|| lunge_cards_resp["reps"].as_array().cloned()).unwrap_or_default();
    assert!(lunge_cards.iter().any(|c| c["segment_kind"] == json!("cycle")), "expected cycle cards for front_lunge: {lunge_cards_resp}");
    let cycle_rep_id = lunge_cards.iter().find(|c| c["segment_kind"] == json!("cycle")).unwrap()["rep_id"].as_str().unwrap().to_string();

    let (_, plank_cards_resp) = req_json(addr, "GET", "/api/reps?exercise_id=plank_hold", None).await;
    let plank_cards = plank_cards_resp.as_array().cloned().or_else(|| plank_cards_resp["reps"].as_array().cloned()).unwrap_or_default();
    assert!(plank_cards.iter().any(|c| c["segment_kind"] == json!("hold")), "expected hold cards for plank_hold: {plank_cards_resp}");

    // MCP reps_propose with explicit intervals map exercises extended properties forwarding.
    let prop_mcp = mcp_tool(addr, 7, "reps_propose", json!({
        "video_id": lunge_vid,
        "intervals": { lunge_vid.clone(): [{"start_ms": 250, "end_ms": 1750}] },
        "overwrite": false,
        "wait": true,
        "timeout_secs": 90
    })).await;
    assert_eq!(prop_mcp["isError"], json!(false), "MCP reps_propose with intervals failed: {prop_mcp}");
    let prop_job = mcp_text_json(&prop_mcp);
    assert_eq!(prop_job["status"], json!("succeeded"), "{prop_job}");

    // --- 6. Create overlapping label, then interval inspection + rep inspection ---
    let (code, label_created) = post_json(addr, "/api/labels", &json!({
        "video_id": lunge_vid,
        "person_id": "p_lunge",
        "exercise_id": "front_lunge",
        "start_ms": 300,
        "end_ms": 2200,
        "quality": "good",
        "fault_joints": [],
        "notes": "overlapping lunge label"
    })).await;
    assert_eq!(code, 201, "create label failed: {label_created}");
    let label_id = label_created["label_id"].as_str().unwrap().to_string();

    let (code, interval_http) = post_json(addr, "/api/intervals/inspect", &json!({
        "video_id": lunge_vid,
        "start_ms": 400,
        "end_ms": 2400,
        "keyframes": 6,
        "include_signals": true,
        "include_labels": true
    })).await;
    assert_eq!(code, 200, "interval inspect HTTP failed: {interval_http}");
    assert_eq!(interval_http["segment_kind"], json!("interval"));
    assert!(interval_http["metrics"].is_object());
    assert!(interval_http["inline_images"]["grid_base64"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(interval_http["signals"].as_array().is_some_and(|a| !a.is_empty()), "include_signals must return signals: {interval_http}");
    let labels_arr = interval_http["labels"].as_array().expect("labels array");
    assert!(labels_arr.iter().any(|l| l["label_id"] == json!(label_id)), "include_labels must return overlapping label: {interval_http}");

    // MCP reps_inspect interval mode -> inline image blocks + signals + labels.
    let insp_interval = mcp_tool(addr, 8, "reps_inspect", json!({
        "video_id": lunge_vid,
        "start_ms": 400,
        "end_ms": 2400,
        "keyframes": 6,
        "include_signals": true,
        "include_labels": true
    })).await;
    assert_eq!(insp_interval["isError"], json!(false), "MCP interval inspect failed: {insp_interval}");
    let content = insp_interval["content"].as_array().unwrap();
    let img_blocks: Vec<&serde_json::Value> = content.iter().filter(|b| b["type"] == json!("image")).collect();
    assert!(img_blocks.len() >= 2, "expected grid+chart image blocks, got {content:?}");
    for b in &img_blocks {
        assert!(b["mimeType"].as_str().unwrap_or("").starts_with("image/"));
        assert!(b["data"].as_str().is_some_and(|s| s.len() > 100));
    }
    let insp_interval_json = mcp_text_json(&insp_interval);
    assert!(insp_interval_json["metrics"].is_object());
    assert!(insp_interval_json["signals"].as_array().is_some_and(|a| !a.is_empty()));
    assert!(insp_interval_json["labels"].as_array().is_some_and(|a| !a.is_empty()));

    // MCP reps_inspect rep_id mode -> GET /api/reps/{rep_id} path with inline image blocks.
    let insp_rep = mcp_tool(addr, 9, "reps_inspect", json!({
        "rep_id": cycle_rep_id,
        "include_metrics": true,
        "include_signals": true,
        "include_labels": true
    })).await;
    assert_eq!(insp_rep["isError"], json!(false), "MCP rep_id inspect failed: {insp_rep}");
    let rep_imgs: Vec<&serde_json::Value> = insp_rep["content"].as_array().unwrap().iter().filter(|b| b["type"] == json!("image")).collect();
    assert!(rep_imgs.len() >= 2, "expected card images in rep_id mode: {insp_rep}");
    let insp_rep_json = mcp_text_json(&insp_rep);
    assert_eq!(insp_rep_json["rep_id"], json!(cycle_rep_id));
    assert!(insp_rep_json["metrics"].is_object());
    assert!(insp_rep_json["task"].get("rubric").is_none());
    assert!(insp_rep_json["signals"].as_array().is_some_and(|a| !a.is_empty()));
    assert!(insp_rep_json["labels"].is_array());

    // --- 7. PATCH /api/rubrics/{id}/faults/{fid} writes data_dir/exercises/ without mutating repo rubrics/ ---
    let patch_custom = mcp_tool(addr, 10, "rubrics_set_fault", json!({
        "exercise_id": "front_lunge",
        "fault_id": "knee_cave",
        "auto_label_enabled": false
    })).await;
    assert_eq!(patch_custom["isError"], json!(false), "PATCH custom fault failed: {patch_custom}");
    let saved_custom_profile: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data_dir.join("exercises/front_lunge.json")).unwrap(),
    ).unwrap();
    let kc_fault = saved_custom_profile["faults"].as_array().unwrap().iter().find(|f| f["id"] == json!("knee_cave")).unwrap();
    assert_eq!(kc_fault["auto_label_enabled"], json!(false));

    // Starter rubric toggle must also land in <data_dir>/exercises/, never repo rubrics/squat.json.
    let squat_bytes_before = std::fs::read(root.join("rubrics/squat.json")).unwrap();
    let squat_rubric_before: serde_json::Value = serde_json::from_slice(&squat_bytes_before).unwrap();
    let squat_llm_fault = squat_rubric_before["faults"].as_array().unwrap().iter()
        .find(|f| f["decided_by"] == json!("llm")).expect("squat has llm fault");
    let squat_fid = squat_llm_fault["id"].as_str().unwrap().to_string();
    let (code, patch_squat) = req_json(
        addr,
        "PATCH",
        &format!("/api/rubrics/squat/faults/{squat_fid}"),
        Some(&json!({"auto_label_enabled": false})),
    ).await;
    assert_eq!(code, 200, "PATCH squat fault failed: {patch_squat}");
    assert_eq!(patch_squat["auto_label_enabled"], json!(false));
    assert!(data_dir.join("exercises/squat.json").is_file(), "override profile must be written under data_dir/exercises/");
    assert_eq!(std::fs::read(root.join("rubrics/squat.json")).unwrap(), squat_bytes_before);
    assert_eq!(
        repo_rubrics_files(&root),
        rubrics_before,
        "repo rubrics/ files must never be added or modified"
    );

    // --- 8. Testing evaluate with engine="baseline" on front_lunge -> clear 400 ---
    let (code, t_imp) = post_json(addr, "/api/testing/videos/import", &json!({
        "path": lunge_mp4.display().to_string(),
        "exercise_id": "front_lunge"
    })).await;
    assert_eq!(code, 201, "testing import failed: {t_imp}");
    let test_vid = t_imp["video_id"].as_str().unwrap().to_string();
    let (code, eval_baseline) = post_json(addr, &format!("/api/testing/videos/{test_vid}/evaluate"), &json!({
        "engine": "baseline",
        "exercise_id": "front_lunge"
    })).await;
    assert_eq!(code, 400, "baseline on front_lunge must be 400: {eval_baseline}");
    let err_msg = eval_baseline["error"].as_str().unwrap_or("");
    assert!(err_msg.contains("Angle Rules") && err_msg.contains("front_lunge"), "error must be clear: {eval_baseline}");

    let mcp_eval_bad = mcp_tool(addr, 11, "testing_videos_evaluate", json!({
        "video_id": test_vid,
        "engine": "baseline",
        "exercise_id": "front_lunge"
    })).await;
    assert_eq!(mcp_eval_bad["isError"], json!(true));
    assert!(mcp_text_json(&mcp_eval_bad)["error"].as_str().unwrap_or("").contains("Angle Rules"));

    // --- 9. MCP /mcp tools/list returns 80 tools ---
    let (code, tools_resp) = post_json(addr, "/mcp", &json!({
        "jsonrpc": "2.0", "id": 99, "method": "tools/list"
    })).await;
    assert_eq!(code, 200);
    let tool_list = tools_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tool_list.len(), 80);
    assert!(tool_list.iter().any(|t| t["name"] == json!("signals_compute")));
    assert!(tool_list.iter().any(|t| t["name"] == json!("exercises_save")));
    assert!(tool_list.iter().any(|t| t["name"] == json!("labels_tag")));

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_1b_tags_reference_rule_p1_p4_and_mcp_tools_e2e() {
    use std::time::{Duration, Instant};
    use motions_core::{BoundingBox, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId};
    use motions_inference::write_dot_table;
    use sha2::{Digest, Sha256};

    let work = std::env::temp_dir().join(format!(
        "motions_slice1b_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    let root = repo_root();
    let fake_root = work.join("root");
    std::fs::create_dir_all(fake_root.join("rubrics")).unwrap();
    for name in ["squat.json", "glute_bridge.json", "bird_dog.json"] {
        std::fs::copy(root.join("rubrics").join(name), fake_root.join("rubrics").join(name)).unwrap();
    }
    let rubrics_before = repo_rubrics_files(&root);

    // One tiny real MP4 rendered by ffmpeg, then copied to distinct paths for isolated imports.
    let base_mp4 = work.join("base.mp4");
    let out = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f", "lavfi",
            "-i", "testsrc=size=320x240:rate=30:duration=4",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            base_mp4.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("ffmpeg installed");
    assert!(out.success(), "ffmpeg failed creating base.mp4");
    let clip_path = |name: &str| -> PathBuf {
        let p = work.join(name);
        std::fs::copy(&base_mp4, &p).unwrap();
        p
    };

    let data_dir = work.join("data");
    // Use fake_root as repo_root so background jobs can never touch repo training/artifacts or bundle/.
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        root.join("ui"),
        work.join("bundle"),
    )
    .expect("create workbench state");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    async fn req_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        actor: Option<&str>,
        body: Option<&serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let path = path.to_string();
        let method = method.to_string();
        let actor = actor.map(str::to_string);
        let body = body.cloned();
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder().http_status_as_error(false).build(),
            );
            let url = format!("http://{addr}{path}");
            let payload = body.map(|b| b.to_string()).unwrap_or_else(|| "{}".to_string());
            let mut resp = match method.as_str() {
                "GET" => {
                    let mut b = agent.get(&url).header("Content-Type", "application/json");
                    if let Some(a) = actor.as_deref() {
                        b = b.header("X-Motions-Actor", a);
                    }
                    b.call()
                }
                "POST" => {
                    let mut b = agent.post(&url).header("Content-Type", "application/json");
                    if let Some(a) = actor.as_deref() {
                        b = b.header("X-Motions-Actor", a);
                    }
                    b.send(payload.as_bytes())
                }
                "PUT" => {
                    let mut b = agent.put(&url).header("Content-Type", "application/json");
                    if let Some(a) = actor.as_deref() {
                        b = b.header("X-Motions-Actor", a);
                    }
                    b.send(payload.as_bytes())
                }
                "PATCH" => {
                    let mut b = agent.patch(&url).header("Content-Type", "application/json");
                    if let Some(a) = actor.as_deref() {
                        b = b.header("X-Motions-Actor", a);
                    }
                    b.send(payload.as_bytes())
                }
                other => panic!("bad method {other}"),
            }
            .unwrap();
            let code = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            (code, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
        })
        .await
        .unwrap()
    }

    async fn mcp_tool_as(addr: SocketAddr, id: i64, actor: Option<&str>, name: &str, args: serde_json::Value) -> serde_json::Value {
        let body = json!({
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": { "name": name, "arguments": args }
        });
        let (code, resp) = req_json(addr, "POST", "/mcp", actor, Some(&body)).await;
        assert_eq!(code, 200, "MCP HTTP status {code} for {name}: {resp}");
        resp["result"].clone()
    }
    async fn mcp_tool(addr: SocketAddr, id: i64, name: &str, args: serde_json::Value) -> serde_json::Value {
        mcp_tool_as(addr, id, None, name, args).await
    }
    fn mcp_text_json(res: &serde_json::Value) -> serde_json::Value {
        let txt = res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("MCP result missing text content: {res}"));
        serde_json::from_str(txt).unwrap_or_else(|e| panic!("MCP text not JSON ({e}): {txt}"))
    }
    fn label_tags(v: &serde_json::Value) -> Vec<String> {
        v.get("tags")
            .and_then(|t| t.as_array())
            .into_iter()
            .flatten()
            .filter_map(|t| t.as_str())
            .map(str::to_string)
            .collect()
    }

    // =====================================================================
    // 0. /mcp tools/list returns 80 tools and labels_tag schema is exposed
    // =====================================================================
    let (code, tools_resp) = req_json(addr, "POST", "/mcp", None, Some(&json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/list"
    }))).await;
    assert_eq!(code, 200);
    let tool_list = tools_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tool_list.len(), 80, "ADR-038 must expose 79 MCP tools");
    let lt_def = tool_list.iter().find(|t| t["name"] == json!("labels_tag")).expect("labels_tag in tools/list");
    assert_eq!(lt_def["inputSchema"]["required"], json!(["label_ids"]));
    assert_eq!(lt_def["inputSchema"]["properties"]["label_ids"]["minItems"], json!(1));

    // =====================================================================
    // 1. Save profile with reference_rule, required_views, tag_fields via MCP
    // =====================================================================
    let save_prof = mcp_tool(addr, 10, "exercises_save", json!({
        "exercise_id": "lunge_1b",
        "title": "Slice 1B Lunge",
        "summary": "Lunge profile for Slice 1B integration test",
        "camera_views": ["side", "front"],
        "tag_fields": [
            {"key": "stance", "values": ["narrow", "wide"], "allow_custom": false},
            {"key": "round", "values": ["pilot"], "allow_custom": true}
        ],
        "segmentation": {"mode": "intervals"},
        "faults": [
            {
                "id": "ref_dev_fault",
                "title": "Reference pose deviation",
                "description": "Pose profile deviates from reference",
                "decided_by": "code",
                "reference_rule": {"threshold_pct": 5.0, "top_n": 3},
                "target_joints": ["left_knee"]
            },
            {
                "id": "view_limited_fault",
                "title": "Front-view knee valgus",
                "description": "Knee caves inward (visible from front only)",
                "decided_by": "llm",
                "required_views": ["front"],
                "target_joints": ["left_knee"]
            },
            {
                "id": "any_view_fault",
                "title": "Trunk lean",
                "description": "Excessive trunk lean",
                "decided_by": "llm",
                "required_views": ["side", "front"],
                "target_joints": ["left_hip"]
            }
        ]
    })).await;
    assert_eq!(save_prof["isError"], json!(false), "exercises_save with reference_rule failed: {save_prof}");
    assert_eq!(mcp_text_json(&save_prof)["new_rubric_version"], json!("1.0.0"));

    let rub_get = mcp_text_json(&mcp_tool(addr, 11, "rubrics_get", json!({"exercise_id": "lunge_1b"})).await);
    let ref_fault_in_profile = rub_get["faults"].as_array().unwrap().iter()
        .find(|f| f["id"] == json!("ref_dev_fault")).expect("ref_dev_fault in merged profile");
    assert_eq!(ref_fault_in_profile["reference_rule"]["threshold_pct"], json!(5.0));
    assert_eq!(ref_fault_in_profile["reference_rule"]["top_n"], json!(3));
    assert!(ref_fault_in_profile.get("code_rule").is_none() || ref_fault_in_profile["code_rule"].is_null());

    // Invalid reference_rule (mixing code_rule + reference_rule, or top_n out of range) rejected.
    let both_rules = mcp_tool(addr, 12, "exercises_save", json!({
        "exercise_id": "lunge_1b",
        "faults": [{
            "id": "bad_both", "title": "Bad", "description": "Both rules defined", "decided_by": "code",
            "code_rule": {"metric": "primary.min", "op": "gt", "threshold": 120.0, "explanation_template": "x"},
            "reference_rule": {"threshold_pct": 10.0}
        }]
    })).await;
    assert_eq!(both_rules["isError"], json!(true), "code fault with both code_rule and reference_rule must fail: {both_rules}");
    let bad_top_n = mcp_tool(addr, 13, "exercises_save", json!({
        "exercise_id": "lunge_1b",
        "faults": [{
            "id": "bad_topn", "title": "Bad", "description": "top_n too high", "decided_by": "code",
            "reference_rule": {"threshold_pct": 10.0, "top_n": 99}
        }]
    })).await;
    assert_eq!(bad_top_n["isError"], json!(true), "reference_rule top_n=99 must fail schema/server validation");

    // =====================================================================
    // 2. Import videos & attach deterministic dot tables
    // =====================================================================
    async fn import_vid(addr: SocketAddr, path: &std::path::Path, person: &str, ex: &str, camera_view: &str, is_ref: bool) -> String {
        let body = json!({
            "path": path.display().to_string(),
            "person_id": person,
            "exercise_id": ex,
            "camera_view": camera_view,
            "is_reference": is_ref,
            "licence": "CC-BY-4.0",
            "commercial_ok": true
        });
        let (code, resp) = req_json(addr, "POST", "/api/videos/import", None, Some(&body)).await;
        assert!(code == 200 || code == 201, "import {person} failed ({code}): {resp}");
        resp["video_id"].as_str().unwrap().to_string()
    }
    let ref_vid = import_vid(addr, &clip_path("ref.mp4"), "p_ref", "lunge_1b", "side", true).await;
    let vid_a = import_vid(addr, &clip_path("subj_a.mp4"), "p_a", "lunge_1b", "side", false).await;
    let vid_b = import_vid(addr, &clip_path("subj_b.mp4"), "p_b", "lunge_1b", "side", false).await;
    let p4_tr_vid = import_vid(addr, &clip_path("p4_tr.mp4"), "p4_person_train", "p4_ex", "side", false).await;
    let p4_te_vid = import_vid(addr, &clip_path("p4_te.mp4"), "p4_person_test", "p4_ex", "side", false).await;
    let ex1_vid = import_vid(addr, &clip_path("ex1.mp4"), "p_ex1", "lunge_1b", "side", false).await;
    let ex2_vid = import_vid(addr, &clip_path("ex2.mp4"), "p_ex2", "lunge_1b", "side", false).await;

    // Move P4 test video into test split (before any split lock).
    let (code, te_upd) = req_json(addr, "PATCH", &format!("/api/videos/{p4_te_vid}"), None, Some(&json!({"split": "test"}))).await;
    assert_eq!(code, 200, "move P4 test video to test split failed: {te_upd}");
    assert_eq!(te_upd["split"], json!("test"));

    let skeleton = SkeletonId::Coco17;
    let joint_names: Vec<String> = skeleton.joint_names().iter().map(|s| (*s).to_string()).collect();
    // Symmetric sagittal pose with controlled knee angle (both knees = knee_deg).
    let make_table = |vid: &str, person: &str, knee_deg: f32, pose_model_id: &str, pose_sha: &str| -> DotTable {
        let duration_ms = 4000u64;
        let n_frames = 120u64;
        let th = knee_deg.to_radians();
        let mut frames = Vec::with_capacity(n_frames as usize);
        for i in 0..n_frames {
            let ts = (i * duration_ms) / n_frames;
            let kps = vec![
                Keypoint::new(125.0, 30.0, 0.99), // 0 nose
                Keypoint::new(122.0, 27.0, 0.99), // 1 left_eye
                Keypoint::new(128.0, 27.0, 0.99), // 2 right_eye
                Keypoint::new(118.0, 29.0, 0.99), // 3 left_ear
                Keypoint::new(132.0, 29.0, 0.99), // 4 right_ear
                Keypoint::new(110.0, 50.0, 0.99), // 5 left_shoulder
                Keypoint::new(140.0, 50.0, 0.99), // 6 right_shoulder
                Keypoint::new(98.0, 85.0, 0.99),  // 7 left_elbow
                Keypoint::new(152.0, 85.0, 0.99), // 8 right_elbow
                Keypoint::new(92.0, 122.0, 0.99), // 9 left_wrist
                Keypoint::new(158.0, 122.0, 0.99),// 10 right_wrist
                Keypoint::new(110.0, 100.0, 0.99),// 11 left_hip
                Keypoint::new(140.0, 100.0, 0.99),// 12 right_hip
                Keypoint::new(110.0, 155.0, 0.99),// 13 left_knee
                Keypoint::new(140.0, 155.0, 0.99),// 14 right_knee
                Keypoint::new(110.0 + 55.0 * th.sin(), 155.0 - 55.0 * th.cos(), 0.99), // 15 left_ankle
                Keypoint::new(140.0 + 55.0 * th.sin(), 155.0 - 55.0 * th.cos(), 0.99), // 16 right_ankle
            ];
            let (mut x1, mut y1, mut x2, mut y2) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for kp in &kps {
                x1 = x1.min(kp.x);
                y1 = y1.min(kp.y);
                x2 = x2.max(kp.x);
                y2 = y2.max(kp.y);
            }
            frames.push(DotTableFrame {
                frame_index: i,
                timestamp_ms: ts,
                person_bbox: Some(BoundingBox::new(x1 - 8.0, y1 - 8.0, x2 + 8.0, y2 + 8.0, 0.99)),
                keypoints: kps,
            });
        }
        DotTable {
            header: DotTableHeader {
                video_id: vid.to_string(),
                person_id: person.to_string(),
                source_fps: 30.0,
                width: 320,
                height: 240,
                duration_ms,
                skeleton_id: skeleton,
                joint_names: joint_names.clone(),
                coordinate_space: CoordinateSpace::Pixels,
                pose_model_id: pose_model_id.to_string(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: pose_sha.to_string(),
                detector_model_id: None,
                detector_model_sha256: None,
                source_joint_map: None,
                source_landmarks_sha256: None,
                source_video_sha256: None,
                extraction_config_fingerprint: None,
            },
            frames,
        }
    };

    let sha_a = "a".repeat(64);
    let p4_dots_dir = data_dir.join("dots_fixture");
    std::fs::create_dir_all(&p4_dots_dir).unwrap();
    let specs = [
        (&ref_vid, "p_ref", 165.0f32, "mv_ref", sha_a.clone()),
        (&vid_a, "p_a", 100.0f32, "mv_main", sha_a.clone()),
        (&vid_b, "p_b", 100.0f32, "mv_main", sha_a.clone()),
        (&p4_tr_vid, "p4_person_train", 160.0f32, "mv_alpha", "1".repeat(64)),
        (&p4_te_vid, "p4_person_test", 160.0f32, "mv_beta", "2".repeat(64)),
    ];
    let mut dot_paths = std::collections::BTreeMap::new();
    for (vid, person, knee, pmid, psha) in specs {
        let p = p4_dots_dir.join(format!("{vid}.json"));
        write_dot_table(&p, &make_table(vid, person, knee, pmid, &psha)).unwrap();
        dot_paths.insert(vid.clone(), p.display().to_string());
    }
    {
        let mut idx = state.index.write().await;
        for v in idx.videos.iter_mut() {
            if let Some(p) = dot_paths.get(&v.video_id) {
                v.dot_table_path = Some(p.clone());
            }
        }
        idx.save_atomic(&state.index_path).unwrap();
    }

    // =====================================================================
    // 3. Tags + tag_fields + PATCH /api/labels/{id}/tags + labels_tag + AND filters
    // =====================================================================
    // videos_update tags full-replace + normalization.
    let vu = mcp_tool(addr, 20, "videos_update", json!({"video_id": vid_a, "tags": ["Stance:Wide", "round:pilot"]})).await;
    assert_eq!(vu["isError"], json!(false), "videos_update tags failed: {vu}");
    assert_eq!(label_tags(&mcp_text_json(&vu)), vec!["round:pilot".to_string(), "stance:wide".to_string()]);

    let vb_up = mcp_tool(addr, 21, "videos_update", json!({"video_id": vid_b, "tags": ["stance:narrow"]})).await;
    assert_eq!(vb_up["isError"], json!(false));

    // tag_fields rejects disallowed value on video tags.
    let vu_bad = mcp_tool(addr, 22, "videos_update", json!({"video_id": vid_a, "tags": ["stance:twisted"]})).await;
    assert_eq!(vu_bad["isError"], json!(true), "disallowed tag_fields value must fail: {vu_bad}");
    assert!(mcp_text_json(&vu_bad)["error"].as_str().unwrap_or("").contains("not allowed for key"));

    // videos_list MCP CSV query AND-match.
    let vl_one = mcp_text_json(&mcp_tool(addr, 23, "videos_list", json!({"tags": ["round:pilot"]})).await);
    assert_eq!(vl_one["total"], json!(1), "round:pilot videos: {vl_one}");
    assert_eq!(vl_one["videos"][0]["video_id"], json!(vid_a));
    let vl_and_hit = mcp_text_json(&mcp_tool(addr, 24, "videos_list", json!({"tags": ["round:pilot", "stance:wide"]})).await);
    assert_eq!(vl_and_hit["total"], json!(1), "AND both tags on vid_a must match: {vl_and_hit}");
    let vl_and_miss = mcp_text_json(&mcp_tool(addr, 25, "videos_list", json!({"tags": ["round:pilot", "stance:narrow"]})).await);
    assert_eq!(vl_and_miss["total"], json!(0), "AND tags on different videos must not match: {vl_and_miss}");
    let (_, vl_http) = req_json(addr, "GET", "/api/videos?tags=round:pilot,stance:wide", None, None).await;
    assert_eq!(vl_http["total"], json!(1));

    // Labels L1 and L2 via human HTTP label_create.
    let (code, l1) = req_json(addr, "POST", "/api/labels", None, Some(&json!({
        "video_id": vid_a, "start_ms": 100, "end_ms": 1600, "quality": "good", "notes": "L1 tags"
    }))).await;
    assert_eq!(code, 201, "{l1}");
    let l1_id = l1["label_id"].as_str().unwrap().to_string();
    let (code, l2) = req_json(addr, "POST", "/api/labels", None, Some(&json!({
        "video_id": vid_b, "start_ms": 100, "end_ms": 1600, "quality": "good", "notes": "L2 tags"
    }))).await;
    assert_eq!(code, 201, "{l2}");
    let l2_id = l2["label_id"].as_str().unwrap().to_string();
    assert!(label_tags(&l1).is_empty());

    // Direct HTTP PATCH /api/labels/{id}/tags add, tag_fields rejection, and set/add mixing rejection.
    let (code, p1) = req_json(addr, "PATCH", &format!("/api/labels/{l1_id}/tags"), None, Some(&json!({"add": ["stance:wide", "round:pilot"]}))).await;
    assert_eq!(code, 200, "PATCH label tags add failed: {p1}");
    assert_eq!(label_tags(&p1), vec!["round:pilot".to_string(), "stance:wide".to_string()]);
    let (code, p_bad) = req_json(addr, "PATCH", &format!("/api/labels/{l1_id}/tags"), None, Some(&json!({"add": ["stance:invalid"]}))).await;
    assert_eq!(code, 400, "tag_fields must reject invalid label tag value: {p_bad}");
    let (code, p_mix) = req_json(addr, "PATCH", &format!("/api/labels/{l1_id}/tags"), None, Some(&json!({"set": ["round:pilot"], "add": ["extra"]}))).await;
    assert_eq!(code, 400, "mixing set with add must be rejected: {p_mix}");

    // MCP labels_tag add across two labels.
    let lt_add = mcp_tool(addr, 26, "labels_tag", json!({"label_ids": [l1_id, l2_id], "add": ["round:pilot"]})).await;
    assert_eq!(lt_add["isError"], json!(false), "labels_tag add failed: {lt_add}");
    let lt_add_j = mcp_text_json(&lt_add);
    assert_eq!(lt_add_j["updated"].as_array().unwrap().len(), 2);
    assert_eq!(lt_add_j["errors"], json!([]));

    // labels_tag remove.
    let lt_rm = mcp_text_json(&mcp_tool(addr, 27, "labels_tag", json!({"label_ids": [l1_id], "remove": ["round:pilot"]})).await);
    assert_eq!(lt_rm["updated"].as_array().unwrap().len(), 1);
    assert_eq!(label_tags(&lt_rm["updated"][0]), vec!["stance:wide".to_string()]);

    // labels_tag set full replacement.
    let lt_set = mcp_text_json(&mcp_tool(addr, 28, "labels_tag", json!({"label_ids": [l2_id], "set": ["stance:wide", "cohort:clean"]})).await);
    assert_eq!(label_tags(&lt_set["updated"][0]), vec!["cohort:clean".to_string(), "stance:wide".to_string()]);

    // labels_tag partial failure -> {updated, errors} with per-label error entries.
    let lt_part = mcp_tool(addr, 29, "labels_tag", json!({
        "label_ids": [l1_id, "lbl_missing_partial"], "add": ["batch:extra"]
    })).await;
    assert_eq!(lt_part["isError"], json!(false), "partial labels_tag failure is non-fatal: {lt_part}");
    let lt_part_j = mcp_text_json(&lt_part);
    assert_eq!(lt_part_j["updated"].as_array().unwrap().len(), 1);
    assert_eq!(lt_part_j["errors"].as_array().unwrap().len(), 1);
    assert_eq!(lt_part_j["errors"][0]["label_id"], json!("lbl_missing_partial"));
    assert_eq!(lt_part_j["errors"][0]["status"], json!(404));

    // labels_tag total failure -> isError true with errors populated.
    let lt_all_fail = mcp_tool(addr, 30, "labels_tag", json!({"label_ids": ["lbl_missing_only"], "add": ["batch:x"]})).await;
    assert_eq!(lt_all_fail["isError"], json!(true), "all-failed labels_tag should flag isError: {lt_all_fail}");
    let lt_all_fail_j = mcp_text_json(&lt_all_fail);
    assert_eq!(lt_all_fail_j["updated"].as_array().unwrap().len(), 0);
    assert_eq!(lt_all_fail_j["errors"].as_array().unwrap().len(), 1);

    // labels_tag local validation failures (no network needed, isError true).
    for bad in [
        json!({"label_ids": []}),
        json!({"label_ids": [l1_id]}),
        json!({"label_ids": [l1_id], "add": [], "remove": []}),
        json!({"label_ids": [l1_id], "set": ["round:pilot"], "add": ["batch:x"]}),
        json!({"label_ids": [l1_id], "unknown_key": [1]}),
    ] {
        let r = mcp_tool(addr, 31, "labels_tag", bad.clone()).await;
        assert_eq!(r["isError"], json!(true), "labels_tag bad args must fail: {bad}");
    }

    // labels_list MCP tags AND-match and HTTP CSV tags filter.
    // Current label tags: L1 = ["batch:extra", "stance:wide"], L2 = ["cohort:clean", "stance:wide"].
    let ll_and1 = mcp_text_json(&mcp_tool(addr, 32, "labels_list", json!({"tags": ["stance:wide"]})).await);
    assert_eq!(ll_and1["total"], json!(2));
    let ll_and2 = mcp_text_json(&mcp_tool(addr, 33, "labels_list", json!({"tags": ["stance:wide", "cohort:clean"]})).await);
    assert_eq!(ll_and2["total"], json!(1));
    assert_eq!(ll_and2["labels"][0]["label_id"], json!(l2_id));
    let ll_and_none = mcp_text_json(&mcp_tool(addr, 34, "labels_list", json!({"tags": ["stance:wide", "cohort:clean", "batch:extra"]})).await);
    assert_eq!(ll_and_none["total"], json!(0));
    let (_, ll_http) = req_json(addr, "GET", "/api/labels?tags=cohort:clean,stance:wide", None, None).await;
    assert_eq!(ll_http.as_array().unwrap().len(), 1);
    assert_eq!(ll_http[0]["label_id"], json!(l2_id));

    // label_autolabel tags schema + JSON array body forwarding (server rejects invalid tag grammar after parsing tags array).
    let al_bad_tag = mcp_tool(addr, 35, "label_autolabel", json!({
        "provider": "gemini", "model": "gemini-2.5-flash", "api_key_env": "PATH",
        "tags": ["Bad Tag With Spaces!"]
    })).await;
    assert_eq!(al_bad_tag["isError"], json!(true), "server must reject malformed tag in autolabel tags array: {al_bad_tag}");
    let al_err_txt = mcp_text_json(&al_bad_tag)["error"].as_str().unwrap_or("").to_string();
    assert!(al_err_txt.contains("invalid tag") && al_err_txt.contains("Bad Tag With Spaces!"), "autolabel tags array must reach AutolabelRequest.tags: {al_err_txt}");
    // Also confirm valid tags array passes MCP schema validation and reaches env check.
    let al_valid_tags = mcp_tool(addr, 36, "label_autolabel", json!({
        "provider": "gemini", "model": "gemini-2.5-flash", "api_key_env": "MOTIONS_TEST_UNSET_KEY_S1B_999",
        "tags": ["round:pilot"]
    })).await;
    assert_eq!(al_valid_tags["isError"], json!(true));
    assert!(mcp_text_json(&al_valid_tags)["error"].as_str().unwrap_or("").contains("MOTIONS_TEST_UNSET_KEY_S1B_999"));

    // =====================================================================
    // 4. reference_rule + signals_compute compare_reference + reference_segment_id
    // =====================================================================
    // Reference segment label on ref_vid for explicit reference_segment_id comparison.
    let (code, ref_lbl) = req_json(addr, "POST", "/api/labels", None, Some(&json!({
        "video_id": ref_vid, "start_ms": 0, "end_ms": 3800, "quality": "good", "notes": "reference segment"
    }))).await;
    assert_eq!(code, 201, "{ref_lbl}");
    let ref_label_id = ref_lbl["label_id"].as_str().unwrap().to_string();

    let knee_sig = json!([{"kind": "angle", "joints": ["left_hip", "left_knee", "left_ankle"]}]);
    let sig_plain = mcp_text_json(&mcp_tool(addr, 40, "signals_compute", json!({
        "video_id": vid_a, "signals": knee_sig
    })).await);
    assert!(sig_plain.get("reference_comparison").is_none() || sig_plain["reference_comparison"].is_null(), "compare_reference default false -> null: {sig_plain}");

    let sig_ref = mcp_tool(addr, 41, "signals_compute", json!({
        "video_id": vid_a, "signals": knee_sig, "compare_reference": true, "max_points": 60
    })).await;
    assert_eq!(sig_ref["isError"], json!(false), "signals_compute compare_reference failed: {sig_ref}");
    let sig_ref_j = mcp_text_json(&sig_ref);
    let rc = &sig_ref_j["reference_comparison"];
    assert!(rc.is_object(), "reference_comparison must be present when compare_reference=true: {sig_ref_j}");
    let dev_pct = rc["deviation_pct"].as_f64().unwrap();
    assert!(dev_pct > 5.0, "subject (100 deg knees) vs reference (165 deg knees) deviation should exceed 5% (got {dev_pct}): {rc}");
    assert!(rc["comparable_features"].as_u64().unwrap() >= 4);
    let top_dev = rc["top_deviations"].as_array().unwrap();
    assert!(!top_dev.is_empty() && top_dev.len() <= 3);
    for td in top_dev {
        assert!(td["feature"].is_string() && td["measured"].is_number() && td["reference"].is_number() && td["diff_pct"].is_number());
    }

    // Reference clip compared against its own reference pool -> very small deviation.
    let sig_self = mcp_text_json(&mcp_tool(addr, 42, "signals_compute", json!({
        "video_id": ref_vid, "signals": knee_sig, "compare_reference": true
    })).await);
    let self_dev = sig_self["reference_comparison"]["deviation_pct"].as_f64().unwrap();
    assert!(self_dev < 1.0 && self_dev < dev_pct, "reference clip vs itself should deviate near 0 ({self_dev} vs {dev_pct})");

    // Explicit reference_segment_id (label_id) forwarding.
    let sig_seg = mcp_tool(addr, 43, "signals_compute", json!({
        "video_id": vid_a, "signals": knee_sig, "compare_reference": true,
        "reference_segment_id": ref_label_id
    })).await;
    assert_eq!(sig_seg["isError"], json!(false), "signals_compute with reference_segment_id failed: {sig_seg}");
    let seg_dev = mcp_text_json(&sig_seg)["reference_comparison"]["deviation_pct"].as_f64().unwrap_or(0.0);
    assert!(seg_dev > 5.0, "comparison against explicit reference segment should detect deviation: {seg_dev}");

    // Build cards on vid_a and vid_b via deterministic explicit intervals -> reference_rule evaluated in cards.
    let prop = mcp_tool(addr, 44, "reps_propose", json!({
        "video_ids": [vid_a, vid_b],
        "intervals": {
            vid_a.clone(): [{"start_ms": 200, "end_ms": 1800}],
            vid_b.clone(): [{"start_ms": 200, "end_ms": 1800}]
        },
        "keyframes": 6,
        "overwrite": true,
        "wait": true,
        "timeout_secs": 90
    })).await;
    assert_eq!(prop["isError"], json!(false), "reps_propose failed: {prop}");
    assert_eq!(mcp_text_json(&prop)["status"], json!("succeeded"), "reps job failed: {prop}");

    let (_, cards_resp) = req_json(addr, "GET", "/api/reps?exercise_id=lunge_1b", None, None).await;
    let cards_arr = cards_resp.as_array().cloned().or_else(|| cards_resp["reps"].as_array().cloned()).unwrap_or_default();
    let rep_a = cards_arr.iter().find(|c| c["video_id"] == json!(vid_a)).expect("card on vid_a")["rep_id"].as_str().unwrap().to_string();
    let rep_b = cards_arr.iter().find(|c| c["video_id"] == json!(vid_b)).expect("card on vid_b")["rep_id"].as_str().unwrap().to_string();

    let task_a: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data_dir.join("label_tasks").join(&rep_a).join("task.json")).unwrap(),
    ).unwrap();
    assert_eq!(task_a["camera_view"], json!("side"));
    let code_faults_a = task_a["rubric"]["code_faults"].as_array().expect("rubric.code_faults array");
    let ref_eval = code_faults_a.iter().find(|cf| cf["fault_id"] == json!("ref_dev_fault")).expect("ref_dev_fault in card code_faults");
    assert_eq!(ref_eval["verdict"], json!("yes"), "reference_rule fault should fire on 100 deg vs 165 deg clip: {ref_eval}");
    let measured = ref_eval["measured_value"].as_f64().expect("measured_value deviation_pct");
    assert!(measured > 5.0);
    assert_eq!(ref_eval["deviations"].as_array().unwrap().len(), 3, "top_n=3 deviations recorded on card");
    assert!(ref_eval["deviations"][0]["feature"].is_string() && ref_eval["deviations"][0]["diff_pct"].is_number());

    // required_views exclusion visible in card rubric metadata on a "side" camera card.
    let na_faults = task_a["rubric"]["not_applicable_faults"].as_array().expect("not_applicable_faults array");
    assert!(na_faults.iter().any(|f| f["fault_id"] == json!("view_limited_fault")), "view_limited_fault must be view-excluded on side card: {na_faults:?}");
    let llm_to_answer = task_a["rubric"]["llm_faults_to_answer"].as_array().expect("llm_faults_to_answer array");
    assert!(!llm_to_answer.iter().any(|f| f == &json!("view_limited_fault")));
    assert!(llm_to_answer.iter().any(|f| f == &json!("any_view_fault")));

    // label_next_task MCP tags filter (AND-match over video tags) + label_release.
    let nt_hit = mcp_tool(addr, 45, "label_next_task", json!({
        "model": "tag-filter-model", "tags": ["round:pilot", "stance:wide"], "include_images": false
    })).await;
    assert_eq!(nt_hit["isError"], json!(false), "label_next_task with tags failed: {nt_hit}");
    let nt_hit_j = mcp_text_json(&nt_hit);
    assert_eq!(nt_hit_j["task"]["video_id"], json!(vid_a), "tags filter must select vid_a card: {nt_hit_j}");
    let nt_miss = mcp_text_json(&mcp_tool(addr, 46, "label_next_task", json!({
        "model": "tag-filter-model-2", "tags": ["round:pilot", "stance:narrow"], "include_images": false
    })).await);
    assert!(nt_miss["task"].is_null(), "no card has both round:pilot and stance:narrow: {nt_miss}");
    let rel = mcp_tool(addr, 47, "label_release", json!({"rep_id": nt_hit_j["task"]["rep_id"], "model": "tag-filter-model"})).await;
    assert_eq!(rel["isError"], json!(false), "label_release failed: {rel}");

    // =====================================================================
    // 5. P1: label_create default status (agent proposed vs human accepted),
    //    required_views exclusion on submit, label_quality summary
    // =====================================================================
    // Agent via MCP label_create (default MCP actor is agent:mcp-http) -> proposed.
    let lc_agent_default = mcp_tool(addr, 50, "label_create", json!({
        "video_id": vid_a, "start_ms": 2000, "end_ms": 2900, "quality": "needs_work"
    })).await;
    assert_eq!(lc_agent_default["isError"], json!(false), "{lc_agent_default}");
    let lc_agent_j = mcp_text_json(&lc_agent_default);
    assert_eq!(lc_agent_j["status"], json!("proposed"), "agent:* label_create must default to proposed: {lc_agent_j}");
    assert_eq!(lc_agent_j["source"], json!("agent"));

    // Explicit agent label_create(status="accepted") escape hatch.
    let lc_agent_acc = mcp_tool(addr, 51, "label_create", json!({
        "video_id": vid_a, "start_ms": 3000, "end_ms": 3900, "quality": "good", "status": "accepted"
    })).await;
    assert_eq!(lc_agent_acc["isError"], json!(false));
    assert_eq!(mcp_text_json(&lc_agent_acc)["status"], json!("accepted"));

    // Human via HTTP (no X-Motions-Actor) label_create -> accepted.
    let (code, lc_human_http) = req_json(addr, "POST", "/api/labels", None, Some(&json!({
        "video_id": vid_a, "start_ms": 500, "end_ms": 1400, "quality": "good"
    }))).await;
    assert_eq!(code, 201);
    assert_eq!(lc_human_http["status"], json!("accepted"));
    assert_eq!(lc_human_http["source"], json!("human"));

    // Human via MCP label_create (non agent:* actor header) -> accepted.
    let lc_human_mcp = mcp_tool_as(addr, 52, Some("human:clinician"), "label_create", json!({
        "video_id": vid_b, "start_ms": 2000, "end_ms": 2900, "quality": "good"
    })).await;
    assert_eq!(lc_human_mcp["isError"], json!(false));
    assert_eq!(mcp_text_json(&lc_human_mcp)["status"], json!("accepted"));

    // HTTP agent explicit "proposed" / gold rejection.
    let (_, lc_agent_explicit_prop) = req_json(addr, "POST", "/api/labels", Some("agent:p1_reviewer"), Some(&json!({
        "video_id": vid_b, "start_ms": 3000, "end_ms": 3900, "quality": "good", "status": "proposed"
    }))).await;
    assert_eq!(lc_agent_explicit_prop["status"], json!("proposed"));
    let (code, lc_gold_rej) = req_json(addr, "POST", "/api/labels", Some("agent:p1_reviewer"), Some(&json!({
        "video_id": vid_b, "start_ms": 3100, "end_ms": 3800, "quality": "good", "status": "gold"
    }))).await;
    assert_eq!(code, 400);
    assert!(lc_gold_rej["error"].as_str().unwrap_or("").contains("label_import_gold"), "{lc_gold_rej}");
    // MCP schema enum rejects "gold" locally too.
    let lc_gold_mcp = mcp_tool(addr, 53, "label_create", json!({
        "video_id": vid_b, "start_ms": 3100, "end_ms": 3800, "quality": "good", "status": "gold"
    })).await;
    assert_eq!(lc_gold_mcp["isError"], json!(true));

    // required_views exclusion on label_submit: answering excluded fault -> 400.
    let sub_excluded = mcp_tool(addr, 54, "label_submit", json!({
        "rep_id": rep_b, "model": "excl-check", "actor": "agent:excl-check",
        "overall": "needs_work",
        "faults": [
            {"fault_id": "any_view_fault", "verdict": "no", "confidence": 0.9, "reason": "Trunk stays upright"},
            {"fault_id": "view_limited_fault", "verdict": "no", "confidence": 0.9, "reason": "Should not be answered on side view"}
        ]
    })).await;
    assert_eq!(sub_excluded["isError"], json!(true), "answering view-excluded fault must be rejected: {sub_excluded}");
    let sub_ex_j = mcp_text_json(&sub_excluded);
    let verrs = sub_ex_j["validation_errors"].as_array().cloned().unwrap_or_default();
    assert!(verrs.iter().any(|e| e.as_str().unwrap_or("").contains("not applicable to camera view")), "{sub_ex_j}");

    // required_views omission on side card -> consensus masks it as cant_tell with not_applicable reason.
    let min_votes = state.index.read().await.settings.consensus_min_votes.max(1) as usize;
    for i in 0..min_votes {
        let sub_ok = mcp_tool(addr, 60 + i as i64, "label_submit", json!({
            "rep_id": rep_a,
            "model": format!("p1-consensus-model-{i}"),
            "actor": format!("agent:p1-consensus-voter-{i}"),
            "overall": "needs_work",
            "faults": [
                {"fault_id": "any_view_fault", "verdict": "yes", "confidence": 0.92, "evidence_frame": 1, "reason": "Trunk visibly leans forward past hip"}
            ]
        })).await;
        assert_eq!(sub_ok["isError"], json!(false), "label_submit vote {i} failed: {sub_ok}");
    }

    // Fetch stored consensus label for rep_a and verify fields in index.
    let (code, labels_for_rep) = req_json(addr, "GET", &format!("/api/labels?rep_id={rep_a}"), None, None).await;
    assert_eq!(code, 200);
    let http_lbl = labels_for_rep.as_array().unwrap().iter().find(|l| l["rep_id"] == json!(rep_a)).expect("consensus label via HTTP").clone();
    assert_eq!(http_lbl["status"], json!("accepted"), "consensus label via HTTP must be accepted: {http_lbl}");
    let (status_str, fvs_json) = {
        let idx = state.index.read().await;
        let lbl = idx.labels.iter().find(|l| l.rep_id.as_deref() == Some(rep_a.as_str())).expect("consensus label in index");
        (lbl.status.as_str(), serde_json::to_value(&lbl.fault_verdicts).unwrap())
    };
    assert_eq!(status_str, "accepted", "consensus after {min_votes} agreeing votes should be accepted (got {status_str}, label {http_lbl})");
    let fvs = fvs_json.as_array().unwrap();
    let excl_fv = fvs.iter().find(|fv| fv["fault_id"] == json!("view_limited_fault")).expect("view_limited_fault in consensus fault_verdicts");
    assert_eq!(excl_fv["verdict"], json!("cant_tell"), "excluded fault masked as cant_tell: {excl_fv}");
    assert!(excl_fv["reason"].as_str().unwrap_or("").to_ascii_lowercase().starts_with("not_applicable:"), "reason must carry not_applicable: {excl_fv}");
    let any_fv = fvs.iter().find(|fv| fv["fault_id"] == json!("any_view_fault")).expect("any_view_fault in consensus fault_verdicts");
    assert_eq!(any_fv["verdict"], json!("yes"));

    // label_quality summary via MCP label_summary.
    let ls = mcp_tool(addr, 70, "label_summary", json!({})).await;
    assert_eq!(ls["isError"], json!(false));
    let summary = mcp_text_json(&ls);
    let lq = &summary["label_quality"];
    assert!(lq.is_object(), "label_summary must include label_quality: {summary}");
    assert_eq!(lq["per_fault"]["any_view_fault"]["yes"], json!(1), "per_fault any_view_fault yes count: {lq}");
    assert_eq!(lq["per_fault"]["view_limited_fault"]["not_applicable"], json!(1), "not_applicable counted separately: {lq}");
    assert_eq!(lq["per_fault"]["view_limited_fault"]["cant_tell"], json!(0), "view-excluded not_applicable must not inflate cant_tell: {lq}");
    assert_eq!(lq["fault_yes_counts"]["any_view_fault"], json!(1));
    assert_eq!(summary["fault_yes_counts"]["any_view_fault"], json!(1));

    // Direct-create provenance counts only accepted/gold labels without submissions (proposed agent label_create excluded).
    let (expected_direct, expected_without_subs) = {
        let idx = state.index.read().await;
        use motions_workbench::state::LabelStatus;
        let mut direct = 0u64;
        let mut without = 0u64;
        for l in &idx.labels {
            if matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold) && l.submissions.is_empty() {
                without += 1;
                if l.rep_id.as_deref().unwrap_or("").trim().is_empty() {
                    direct += 1;
                }
            }
        }
        assert!(direct >= 5, "expected several human/explicit-accepted direct-create labels, got {direct}");
        (direct, without)
    };
    assert_eq!(lq["direct_create_labels"], json!(expected_direct));
    assert_eq!(lq["labels_without_submissions"], json!(expected_without_subs));
    assert_eq!(summary["direct_create_labels"], json!(expected_direct));

    // =====================================================================
    // 6. extract_dots pose_model_id + reextract_mismatched forwarding
    // =====================================================================
    let p4_pose_path = work.join("p4_pose_model.onnx");
    std::fs::write(&p4_pose_path, b"dummy onnx weights for slice 1b guardrail tests").unwrap();
    let (code, reg) = req_json(addr, "POST", "/api/models/register", None, Some(&json!({
        "model_id": "p4_pose_model",
        "name": "P4 Test Pose Model",
        "local_path": p4_pose_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "commercial_ok": true
    }))).await;
    assert_eq!(code, 201, "register pose model failed: {reg}");
    let (code, act) = req_json(addr, "PUT", "/api/models/active", None, Some(&json!({"model_id": "p4_pose_model"}))).await;
    assert_eq!(code, 200, "set active pose model failed: {act}");
    let p4_model_sha = format!("{:x}", Sha256::digest(std::fs::read(&p4_pose_path).unwrap()));

    // Two extra videos whose dot tables already match p4_pose_model SHA.
    let ex_paths: Vec<(String, String)> = {
        let mut out_v = Vec::new();
        for (vid, person) in [(&ex1_vid, "p_ex1"), (&ex2_vid, "p_ex2")] {
            let p = p4_dots_dir.join(format!("{vid}_p4model.json"));
            write_dot_table(&p, &make_table(vid, person, 150.0, "p4_pose_model", &p4_model_sha)).unwrap();
            out_v.push((vid.clone(), p.display().to_string()));
        }
        let mut idx = state.index.write().await;
        for v in idx.videos.iter_mut() {
            if let Some((_, p)) = out_v.iter().find(|(id, _)| id == &v.video_id) {
                v.dot_table_path = Some(p.clone());
            }
        }
        idx.save_atomic(&state.index_path).unwrap();
        out_v
    };
    let ex1 = &ex_paths[0].0;
    let ex2 = &ex_paths[1].0;

    // Unknown pose_model_id proves pose_model_id is forwarded (server validates it by ID).
    let ext_unknown = mcp_tool(addr, 80, "extract_dots", json!({
        "video_ids": [ex1], "pose_model_id": "definitely_not_registered_model_xyz", "reextract_mismatched": true
    })).await;
    assert_eq!(ext_unknown["isError"], json!(true));
    assert!(mcp_text_json(&ext_unknown)["error"].as_str().unwrap_or("").contains("Unknown pose_model_id"), "{ext_unknown}");

    // reextract_mismatched: true skips dot tables whose SHA already matches target -> job succeeds with skipped=2, extracted=0
    // without ever invoking ONNX on the dummy model file.
    let ext_job = mcp_tool(addr, 81, "extract_dots", json!({
        "video_ids": [ex1, ex2],
        "pose_model_id": "p4_pose_model",
        "reextract_mismatched": true,
        "wait": false
    })).await;
    assert_eq!(ext_job["isError"], json!(false), "extract_dots job start failed: {ext_job}");
    let ext_job_id = mcp_text_json(&ext_job)["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(15);
    let finished_job = loop {
        let (code, j) = req_json(addr, "GET", &format!("/api/jobs/{ext_job_id}"), None, None).await;
        assert_eq!(code, 200);
        if matches!(j["status"].as_str().unwrap_or(""), "succeeded" | "failed" | "cancelled") {
            break j;
        }
        assert!(Instant::now() < deadline, "extract job timed out: {j}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(finished_job["status"], json!("succeeded"), "reextract_mismatched should skip matching-SHA videos and succeed: {finished_job}");
    assert_eq!(finished_job["stats"]["skipped"], json!(2));
    assert_eq!(finished_job["stats"]["extracted"], json!(0));

    // =====================================================================
    // 7. P4: mixed_pose_models pre-flight GuardrailError + suggested_tools
    //    and allow_mixed_pose_models override
    // =====================================================================
    // Accepted labels on extracted train and test videos (human HTTP label_create -> accepted).
    for (vid, person, s_ms) in [(&p4_tr_vid, "p4_person_train", 100u64), (&p4_te_vid, "p4_person_test", 200u64)] {
        let (code, l) = req_json(addr, "POST", "/api/labels", None, Some(&json!({
            "video_id": vid, "person_id": person, "exercise_id": "p4_ex",
            "start_ms": s_ms, "end_ms": s_ms + 1200, "quality": "good"
        }))).await;
        assert_eq!(code, 201, "P4 accepted label failed: {l}");
        assert_eq!(l["status"], json!("accepted"));
    }

    // Ensure P4 contributing dot tables still have the two different SHA headers (they were not overwritten).
    assert!(!state.index.read().await.test_split_locked);

    let (code, train_refused) = req_json(addr, "POST", "/api/jobs/train", None, Some(&json!({"epochs": 1}))).await;
    assert_eq!(code, 400, "mixed_pose_models train_start must be 400: {train_refused}");
    assert_eq!(train_refused["reason_code"], json!("mixed_pose_models"), "{train_refused}");
    assert!(train_refused["error"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(train_refused["details"].is_object(), "GuardrailError must include details: {train_refused}");
    let sugg = train_refused["suggested_tools"].as_array().expect("suggested_tools array");
    assert!(!sugg.is_empty(), "GuardrailError must carry non-empty suggested_tools: {train_refused}");
    assert_eq!(sugg[0]["tool"], json!("extract_dots"));
    assert_eq!(sugg[0]["args"]["reextract_mismatched"], json!(true));
    assert!(sugg[0]["args"]["pose_model_id"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(!state.index.read().await.test_split_locked, "mixed_pose_models refusal must happen BEFORE test split lock");

    // Same GuardrailError verbatim through MCP train_start (from_api preservation).
    let mcp_train_refused = mcp_tool(addr, 85, "train_start", json!({"epochs": 1})).await;
    assert_eq!(mcp_train_refused["isError"], json!(true));
    let mcp_tr_body = mcp_text_json(&mcp_train_refused);
    assert_eq!(mcp_tr_body["reason_code"], json!("mixed_pose_models"), "{mcp_tr_body}");
    assert!(mcp_tr_body["suggested_tools"].as_array().is_some_and(|a| !a.is_empty()));
    assert!(!state.index.read().await.test_split_locked);

    // Override with allow_mixed_pose_models: true -> pre-flight passes, job starts (202 job_id via MCP).
    // Job fails fast inside isolated data_dir (fake_root has no training scripts / venv); cancel immediately.
    let mcp_train_override = mcp_tool(addr, 86, "train_start", json!({
        "epochs": 1, "allow_mixed_pose_models": true, "wait": false
    })).await;
    assert_eq!(mcp_train_override["isError"], json!(false), "allow_mixed_pose_models=true must override mixed_pose_models guardrail: {mcp_train_override}");
    let override_j = mcp_text_json(&mcp_train_override);
    let override_job_id = override_j["job_id"].as_str().expect("override train_start must return job_id").to_string();
    assert_ne!(override_j["reason_code"], json!("mixed_pose_models"));
    assert!(state.index.read().await.test_split_locked, "accepted train_start locks test split");

    let (code, _) = req_json(addr, "POST", &format!("/api/jobs/{override_job_id}/cancel"), None, Some(&json!({}))).await;
    assert!(code == 200 || code == 409 || code == 404, "cancel override job status {code}");
    // Give the background task a brief moment to observe cancellation / exit cleanly before aborting server.
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(repo_rubrics_files(&root), rubrics_before, "repo rubrics/ must never be modified");
    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

// ============================================================================
// ADR-035 Slice 2 + Slice 3 Wave 3 integration tests (methods, runs_evaluate,
// models_register joint_map, dots_import & 79 MCP tools).
// ============================================================================

fn s23_work_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s23_fake_root(work: &std::path::Path) -> PathBuf {
    let root = repo_root();
    let fake_root = work.join("root");
    std::fs::create_dir_all(fake_root.join("rubrics")).unwrap();
    for name in ["squat.json", "glute_bridge.json", "bird_dog.json"] {
        std::fs::copy(root.join("rubrics").join(name), fake_root.join("rubrics").join(name)).unwrap();
    }
    fake_root
}

async fn s23_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&serde_json::Value>,
) -> (u16, serde_json::Value) {
    let path = path.to_string();
    let method = method.to_string();
    let body = body.cloned();
    tokio::task::spawn_blocking(move || {
        let agent = ureq::Agent::new_with_config(
            ureq::Agent::config_builder().http_status_as_error(false).build(),
        );
        let url = format!("http://{addr}{path}");
        let payload = body.map(|b| b.to_string()).unwrap_or_else(|| "{}".to_string());
        let mut resp = match method.as_str() {
            "GET" => agent.get(&url).header("Content-Type", "application/json").call(),
            "POST" => agent.post(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
            "PUT" => agent.put(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
            "PATCH" => agent.patch(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
            other => panic!("unsupported test method {other}"),
        }
        .unwrap();
        let code = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        (code, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
    })
    .await
    .unwrap()
}

async fn s23_mcp(addr: SocketAddr, id: i64, name: &str, args: serde_json::Value) -> serde_json::Value {
    let body = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let (code, resp) = s23_http(addr, "POST", "/mcp", Some(&body)).await;
    assert_eq!(code, 200, "MCP HTTP status {code} for {name}: {resp}");
    resp["result"].clone()
}

fn s23_mcp_json(res: &serde_json::Value) -> serde_json::Value {
    let txt = res["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("MCP result missing text content: {res}"));
    serde_json::from_str(txt).unwrap_or_else(|e| panic!("MCP text not JSON ({e}): {txt}"))
}

async fn s23_cancel_and_settle(addr: SocketAddr, state: &AppState, job_id: &str) {
    let _ = s23_http(addr, "POST", &format!("/api/jobs/{job_id}/cancel"), Some(&json!({}))).await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let (code, j) = s23_http(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
        let terminal = code != 200
            || matches!(j["status"].as_str().unwrap_or(""), "succeeded" | "failed" | "cancelled");
        let scopes_free = state
            .active_job_scopes
            .lock()
            .map(|m| m.is_empty())
            .unwrap_or(true);
        if terminal && scopes_free {
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

fn s23_run_fixture(run_id: &str, run_dir: &std::path::Path, external_dots_only: bool) -> motions_workbench::TrainingRunEntry {
    motions_workbench::TrainingRunEntry {
        run_id: run_id.to_string(),
        created_at_ms: 1_700_000_000_000,
        epochs: 1,
        selected_model: "supervised_tcn".to_string(),
        metrics: motions_workbench::TrainingRunMetrics {
            phase_accuracy: 0.8,
            rep_count_mae: 0.2,
            quality_f1: 0.7,
            fault_f1: 0.6,
            combined_score: 2.1,
            val_combined_score: Some(2.0),
        },
        videos_total: 10,
        train_videos: 6,
        test_videos: 2,
        unique_people: 8,
        labels_used: 20,
        pose_model_id: "test_pose".to_string(),
        git_commit: None,
        run_dir: run_dir.display().to_string(),
        bundle_dir: run_dir.join("bundle").display().to_string(),
        status: motions_workbench::RunPromotionStatus::KeptAsArchive,
        promotion_note: "integration fixture".to_string(),
        method: "builtin".to_string(),
        method_sha256: None,
        method_config: None,
        test_adaptive_reuse: false,
        external_dots_only,
        last_val_metrics: None,
        selected_per_tag: None,
        device: None,
        accelerator: None,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_2_methods_save_list_and_train_start_gates_e2e() {
    let work = s23_work_dir("s2_methods_it");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    assert!(!state.index.read().await.settings.allow_custom_training_methods);

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 0. /mcp tools/list exposes exactly 80 tools including the 4 new Slice 2/3 tools.
    let (code, tools_resp) = s23_http(addr, "POST", "/mcp", Some(&json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/list"
    }))).await;
    assert_eq!(code, 200);
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 80, "ADR-038 must expose exactly 80 MCP tools");
    for name in ["methods_save", "methods_list", "runs_evaluate", "dots_import"] {
        let def = tools.iter().find(|t| t["name"] == json!(name)).unwrap_or_else(|| panic!("{name} missing from tools/list"));
        assert_eq!(def["inputSchema"]["additionalProperties"], json!(false), "{name} must enforce additionalProperties:false");
        assert!(def["annotations"]["readOnlyHint"].is_boolean());
    }
    let method_save_def = tools.iter().find(|t| t["name"] == json!("methods_save")).unwrap();
    assert_eq!(method_save_def["inputSchema"]["required"], json!(["name", "train_py", "export_py"]));

    // 1. methods_list empty initially.
    let list0 = s23_mcp(addr, 2, "methods_list", json!({})).await;
    assert_eq!(list0["isError"], json!(false), "methods_list failed: {list0}");
    assert_eq!(s23_mcp_json(&list0)["methods"], json!([]));

    // 2. methods_save py_compile pass via MCP.
    let train_py = "import json\n\ndef run():\n    return json.dumps({'ok': True})\n";
    let export_py = "def export():\n    return 'onnx'\n";
    let save_ok = s23_mcp(addr, 3, "methods_save", json!({
        "name": "my_custom_method",
        "train_py": train_py,
        "export_py": export_py,
        "description": "Slice 2 integration custom method",
        "packages": ["json"]
    })).await;
    assert_eq!(save_ok["isError"], json!(false), "methods_save valid failed: {save_ok}");
    let saved_meta = s23_mcp_json(&save_ok)["metadata"].clone();
    assert_eq!(saved_meta["method_contract"], json!(1));
    assert_eq!(saved_meta["name"], json!("my_custom_method"));
    assert_eq!(saved_meta["description"], json!("Slice 2 integration custom method"));
    assert_eq!(saved_meta["packages"], json!(["json"]));
    let method_sha = saved_meta["method_sha256"].as_str().unwrap().to_string();
    assert_eq!(method_sha.len(), 64);

    let mdir = data_dir.join("methods").join("my_custom_method");
    assert!(mdir.join("method.json").is_file());
    assert!(mdir.join("train.py").is_file());
    assert!(mdir.join("export.py").is_file());
    assert!(!mdir.join("__pycache__").exists(), "py_compile bytecode cache must be cleaned from live method dir");
    assert_eq!(std::fs::read_to_string(mdir.join("train.py")).unwrap(), train_py);

    // 3. methods_save syntax-error reject via MCP and HTTP (and atomic preservation of live version).
    let bad_mcp = s23_mcp(addr, 4, "methods_save", json!({
        "name": "syntax_bad_mcp",
        "train_py": "def broken(:\n    pass\n",
        "export_py": export_py
    })).await;
    assert_eq!(bad_mcp["isError"], json!(true), "syntax error must fail: {bad_mcp}");
    let bad_mcp_body = s23_mcp_json(&bad_mcp);
    assert_eq!(bad_mcp_body["status"], json!(400), "{bad_mcp_body}");
    assert!(bad_mcp_body["error"].as_str().unwrap().contains("syntax") || bad_mcp_body["error"].as_str().unwrap().contains("SyntaxError"));
    assert!(!data_dir.join("methods/syntax_bad_mcp").exists());

    let (code, bad_http) = s23_http(addr, "PUT", "/api/methods/syntax_bad_http", Some(&json!({
        "train_py": train_py,
        "export_py": "def export(:\n"
    }))).await;
    assert_eq!(code, 400, "bad export_py must 400: {bad_http}");
    assert!(bad_http["error"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(!data_dir.join("methods/syntax_bad_http").exists());

    // Broken overwrite leaves previous live method intact.
    let (code, _) = s23_http(addr, "PUT", "/api/methods/my_custom_method", Some(&json!({
        "train_py": "this is not python !!!\n",
        "export_py": export_py
    }))).await;
    assert_eq!(code, 400);
    let (code, detail_after_bad) = s23_http(addr, "GET", "/api/methods/my_custom_method", None).await;
    assert_eq!(code, 200);
    assert_eq!(detail_after_bad["train_py"], json!(train_py));
    assert_eq!(detail_after_bad["metadata"]["method_sha256"], json!(method_sha));

    // Reserved name & invalid package name rejected.
    let (code, _) = s23_http(addr, "PUT", "/api/methods/builtin", Some(&json!({
        "train_py": train_py, "export_py": export_py
    }))).await;
    assert_eq!(code, 400, "'builtin' is reserved");
    let (code, _) = s23_http(addr, "PUT", "/api/methods/bad_pkg", Some(&json!({
        "train_py": train_py, "export_py": export_py, "packages": ["os;system"]
    }))).await;
    assert_eq!(code, 400, "invalid package name rejected");

    // 4. methods_list & GET /api/methods/{name}.
    let list1 = s23_mcp(addr, 5, "methods_list", json!({})).await;
    assert_eq!(list1["isError"], json!(false));
    let list1_json = s23_mcp_json(&list1);
    let m_arr = list1_json["methods"].as_array().unwrap();
    assert_eq!(m_arr.len(), 1, "only 1 valid custom method should exist: {m_arr:?}");
    assert_eq!(m_arr[0]["name"], json!("my_custom_method"));
    assert_eq!(m_arr[0]["method_sha256"], json!(method_sha));
    assert_eq!(m_arr[0]["method_contract"], json!(1));

    let (code, methods_http) = s23_http(addr, "GET", "/api/methods", None).await;
    assert_eq!(code, 200);
    assert_eq!(methods_http["methods"].as_array().unwrap().len(), 1);

    let (code, detail) = s23_http(addr, "GET", "/api/methods/my_custom_method", None).await;
    assert_eq!(code, 200);
    assert_eq!(detail["train_py"], json!(train_py));
    assert_eq!(detail["export_py"], json!(export_py));
    assert_eq!(detail["metadata"]["method_sha256"], json!(method_sha));
    let (code, _) = s23_http(addr, "GET", "/api/methods/absent_method_xyz", None).await;
    assert_eq!(code, 404, "missing method detail must 404");

    // 5. train_start refuses custom method when allow_custom_training_methods == false (default).
    assert!(!state.index.read().await.settings.allow_custom_training_methods);
    let (code, dis_http) = s23_http(addr, "POST", "/api/jobs/train", Some(&json!({
        "method": "my_custom_method", "config": {"lr": 0.001}, "acknowledge_test_reuse": false
    }))).await;
    assert_eq!(code, 400, "custom_methods_disabled expected: {dis_http}");
    assert_eq!(dis_http["reason_code"], json!("custom_methods_disabled"), "{dis_http}");
    assert_eq!(dis_http["details"]["method"], json!("my_custom_method"));
    assert!(dis_http["suggested_tools"].as_array().is_some_and(|a| !a.is_empty()));
    assert!(!state.index.read().await.test_split_locked);

    let dis_mcp = s23_mcp(addr, 6, "train_start", json!({
        "method": "my_custom_method", "config": {"lr": 0.001}
    })).await;
    assert_eq!(dis_mcp["isError"], json!(true), "{dis_mcp}");
    let dis_mcp_json = s23_mcp_json(&dis_mcp);
    assert_eq!(dis_mcp_json["reason_code"], json!("custom_methods_disabled"), "{dis_mcp_json}");
    assert_eq!(dis_mcp_json["status"], json!(400));

    // acknowledge_test_reuse does NOT bypass custom-method opt-in gate.
    let dis_ack = s23_mcp(addr, 7, "train_start", json!({
        "method": "my_custom_method", "acknowledge_test_reuse": true
    })).await;
    assert_eq!(s23_mcp_json(&dis_ack)["reason_code"], json!("custom_methods_disabled"));
    assert!(!state.index.read().await.test_split_locked);

    // 6. Enable opt-in on loopback via settings; train_start passes method/package gates.
    let mut settings = s23_http(addr, "GET", "/api/settings", None).await.1["settings"].clone();
    settings["allow_custom_training_methods"] = json!(true);
    let (code, put_s) = s23_http(addr, "PUT", "/api/settings", Some(&settings)).await;
    assert_eq!(code, 200, "enable allow_custom_training_methods: {put_s}");
    assert!(state.index.read().await.settings.allow_custom_training_methods);

    // Missing custom method on disk -> clean 400 not-found.
    let missing_m = s23_mcp(addr, 8, "train_start", json!({"method": "never_saved_method"})).await;
    assert_eq!(missing_m["isError"], json!(true));
    assert!(s23_mcp_json(&missing_m)["error"].as_str().unwrap_or("").contains("not found"));

    // Missing declared Python package -> find_spec pre-flight rejects without executing method code.
    let pkg_save = s23_http(addr, "PUT", "/api/methods/needs_missing_pkg", Some(&json!({
        "train_py": "raise RuntimeError('must never be executed during preflight')\n",
        "export_py": export_py,
        "packages": ["motions_nonexistent_pkg_zzz_999"]
    }))).await;
    assert_eq!(pkg_save.0, 200, "methods_save with well-formed package name succeeds (packages checked at train_start): {pkg_save:?}");
    let pkg_train = s23_mcp(addr, 9, "train_start", json!({
        "method": "needs_missing_pkg", "config": {"epochs": 1}
    })).await;
    assert_eq!(pkg_train["isError"], json!(true));
    let pkg_err = s23_mcp_json(&pkg_train);
    assert!(pkg_err["error"].as_str().unwrap_or("").contains("motions_nonexistent_pkg_zzz_999"), "{pkg_err}");
    assert!(!state.index.read().await.test_split_locked);

    // Valid custom method with opt-in passes method + package pre-flight (on empty dataset it then stops
    // at data pre-flight with a plain 400 reason_code=null error, never locking test).
    let pass_method_gates = s23_mcp(addr, 10, "train_start", json!({
        "method": "my_custom_method",
        "config": {"lr": 0.001, "head": "custom"},
        "acknowledge_test_reuse": false
    })).await;
    assert_eq!(pass_method_gates["isError"], json!(true), "empty dataset cannot train: {pass_method_gates}");
    let pm_body = s23_mcp_json(&pass_method_gates);
    assert_ne!(pm_body["reason_code"], json!("custom_methods_disabled"));
    assert_ne!(pm_body["reason_code"], json!("custom_method_non_loopback"));
    assert!(pm_body["reason_code"].is_null(), "should be past GuardrailError method/budget gates: {pm_body}");
    assert!(pm_body["error"].as_str().unwrap_or("").contains("Extract dot tables"), "expected data pre-flight error after method gates passed: {pm_body}");
    assert!(!state.index.read().await.test_split_locked, "data pre-flight refusal leaves test unlocked");

    // 7. Non-loopback server bind refuses custom methods with custom_method_non_loopback even when opted in.
    let mut state_nl = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle_nl"),
    )
    .unwrap();
    state_nl.is_loopback_bind = false;
    {
        let mut idx = state_nl.index.write().await;
        idx.settings.allow_custom_training_methods = true;
    }
    let app_nl = build_router(state_nl.clone());
    let listener_nl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_nl = listener_nl.local_addr().unwrap();
    state_nl.set_listen_addr(addr_nl);
    let server_nl = tokio::spawn(async move {
        let _ = axum::serve(listener_nl, app_nl).await;
    });

    let (code, nl_http) = s23_http(addr_nl, "POST", "/api/jobs/train", Some(&json!({
        "method": "my_custom_method", "config": {"lr": 0.01}
    }))).await;
    assert_eq!(code, 400, "non-loopback custom method must 400: {nl_http}");
    assert_eq!(nl_http["reason_code"], json!("custom_method_non_loopback"), "{nl_http}");
    assert!(nl_http["suggested_tools"].as_array().unwrap().iter().any(|s| s["tool"] == json!("train_start") && s["args"]["method"] == json!("builtin")));

    let nl_mcp = s23_mcp(addr_nl, 11, "train_start", json!({
        "method": "my_custom_method", "config": {"lr": 0.01}, "acknowledge_test_reuse": true
    })).await;
    assert_eq!(nl_mcp["isError"], json!(true));
    let nl_mcp_json = s23_mcp_json(&nl_mcp);
    assert_eq!(nl_mcp_json["reason_code"], json!("custom_method_non_loopback"), "{nl_mcp_json}");
    assert_eq!(nl_mcp_json["status"], json!(400));

    // Builtin method on non-loopback is NOT rejected by custom-method loopback gate.
    let (code, nl_builtin) = s23_http(addr_nl, "POST", "/api/jobs/train", Some(&json!({
        "method": "builtin", "config": {}
    }))).await;
    assert_eq!(code, 400, "empty dataset builtin preflight 400: {nl_builtin}");
    assert_ne!(nl_builtin["reason_code"], json!("custom_method_non_loopback"));
    assert!(nl_builtin["error"].as_str().unwrap_or("").contains("Extract dot tables"));
    assert!(!state_nl.index.read().await.test_split_locked);

    server_nl.abort();
    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_2_runs_evaluate_split_and_test_budget_e2e() {
    let work = s23_work_dir("s2_eval_budget_it");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. test_budget present in pipeline_status and GET /api/runs (and MCP equivalents).
    let (code, pipe) = s23_http(addr, "GET", "/api/pipeline/status", None).await;
    assert_eq!(code, 200);
    let tb_pipe = &pipe["test_budget"];
    assert_eq!(tb_pipe["used"], json!(0), "{pipe}");
    assert_eq!(tb_pipe["limit"], json!(10), "default max_test_evals_per_lock is 10: {pipe}");
    assert_eq!(tb_pipe["fingerprint"].as_str().unwrap().len(), 64);
    let fingerprint = tb_pipe["fingerprint"].as_str().unwrap().to_string();

    let (code, runs_http) = s23_http(addr, "GET", "/api/runs", None).await;
    assert_eq!(code, 200);
    assert_eq!(&runs_http["test_budget"], tb_pipe);
    assert!(runs_http["runs"].is_array());

    let mcp_pipe = s23_mcp(addr, 1, "pipeline_status", json!({})).await;
    assert_eq!(s23_mcp_json(&mcp_pipe)["test_budget"], *tb_pipe);
    let mcp_runs = s23_mcp(addr, 2, "runs_list", json!({})).await;
    assert_eq!(s23_mcp_json(&mcp_runs)["test_budget"], *tb_pipe);

    // 2. POST /api/jobs/evaluate-run rejects split "train" with 400; MCP schema also rejects locally.
    for bad_split in ["train", "TRAIN", "bogus"] {
        let (code, body) = s23_http(addr, "POST", "/api/jobs/evaluate-run", Some(&json!({
            "run_id": "run_whatever", "split": bad_split
        }))).await;
        assert_eq!(code, 400, "split {bad_split} must be rejected 400: {body}");
        assert!(body["error"].as_str().unwrap_or("").contains("invalid split"), "{body}");
    }

    let mcp_train_split = s23_mcp(addr, 3, "runs_evaluate", json!({
        "run_id": "run_whatever", "split": "train"
    })).await;
    assert_eq!(mcp_train_split["isError"], json!(true));
    let mcp_train_txt = mcp_train_split["content"][0]["text"].as_str().unwrap();
    assert!(!mcp_train_txt.contains("cannot reach workbench"), "MCP enum rejects split='train' locally: {mcp_train_txt}");
    assert!(mcp_train_txt.contains("val") && mcp_train_txt.contains("test"));

    // Omitting split defaults to "val" (unknown run then 404s from server, proving HTTP round-trip).
    let mcp_unknown_run = s23_mcp(addr, 4, "runs_evaluate", json!({"run_id": "run_does_not_exist"})).await;
    assert_eq!(mcp_unknown_run["isError"], json!(true));
    let mur = s23_mcp_json(&mcp_unknown_run);
    assert_eq!(mur["status"], json!(404), "{mur}");
    assert!(mur["error"].as_str().unwrap_or("").contains("run_does_not_exist"));

    // 3. Seed a saved run in the project index.
    let run_dir = data_dir.join("runs/run_eval_0001");
    std::fs::create_dir_all(&run_dir).unwrap();
    let run_entry = s23_run_fixture("run_eval_0001", &run_dir, false);
    {
        let mut idx = state.index.write().await;
        idx.runs.push(run_entry);
        idx.save_atomic(&state.index_path).unwrap();
    }

    // Default val evaluation starts without consuming test budget.
    let val_eval = s23_mcp(addr, 5, "runs_evaluate", json!({"run_id": "run_eval_0001"})).await;
    assert_eq!(val_eval["isError"], json!(false), "runs_evaluate default val failed: {val_eval}");
    let val_job = s23_mcp_json(&val_eval);
    assert_eq!(val_job["split"], json!("val"), "omitted split must default to 'val': {val_job}");
    assert_eq!(val_job["run_id"], json!("run_eval_0001"));
    let val_job_id = val_job["job_id"].as_str().unwrap().to_string();
    assert_eq!(state.index.read().await.test_eval_counts.get(&fingerprint).copied().unwrap_or(0), 0);
    s23_cancel_and_settle(addr, &state, &val_job_id).await;

    // Explicit test evaluation on non-exhausted budget is allowed (starts job; test budget consumed only on success).
    let test_eval_ok = s23_mcp(addr, 6, "runs_evaluate", json!({
        "run_id": "run_eval_0001", "split": "test"
    })).await;
    assert_eq!(test_eval_ok["isError"], json!(false), "test eval within budget should start: {test_eval_ok}");
    let test_job_id = s23_mcp_json(&test_eval_ok)["job_id"].as_str().unwrap().to_string();
    s23_cancel_and_settle(addr, &state, &test_job_id).await;

    // 4. Simulate exhausted locked-test budget and verify guardrails.
    {
        let mut idx = state.index.write().await;
        idx.test_eval_counts.insert(fingerprint.clone(), 10);
        idx.save_atomic(&state.index_path).unwrap();
    }

    let (code, pipe2) = s23_http(addr, "GET", "/api/pipeline/status", None).await;
    assert_eq!(code, 200);
    assert_eq!(pipe2["test_budget"]["used"], json!(10));
    let (_, runs2) = s23_http(addr, "GET", "/api/runs", None).await;
    assert_eq!(runs2["test_budget"]["used"], json!(10));

    let (code, test_exhausted) = s23_http(addr, "POST", "/api/jobs/evaluate-run", Some(&json!({
        "run_id": "run_eval_0001", "split": "test"
    }))).await;
    assert_eq!(code, 400, "{test_exhausted}");
    assert_eq!(test_exhausted["reason_code"], json!("test_budget_exhausted"), "{test_exhausted}");
    assert_eq!(test_exhausted["details"]["test_eval_count"], json!(10));
    assert_eq!(test_exhausted["details"]["budget"], json!(10));
    assert!(test_exhausted["suggested_tools"].as_array().unwrap().iter().any(|s| s["tool"] == json!("runs_evaluate") && s["args"]["split"] == json!("val")));

    // MCP runs_evaluate preserves GuardrailError verbatim both with wait=false and wait=true.
    for wait_flag in [false, true] {
        let r = s23_mcp(addr, 7, "runs_evaluate", json!({
            "run_id": "run_eval_0001", "split": "test", "acknowledge_test_reuse": false, "wait": wait_flag, "timeout_secs": 5
        })).await;
        assert_eq!(r["isError"], json!(true), "wait={wait_flag}: {r}");
        let rj = s23_mcp_json(&r);
        assert_eq!(rj["reason_code"], json!("test_budget_exhausted"), "{rj}");
        assert_eq!(rj["status"], json!(400));
        assert!(rj["suggested_tools"].is_array());
    }

    // val evaluation still works when test budget is exhausted.
    let val_when_exhausted = s23_mcp(addr, 8, "runs_evaluate", json!({
        "run_id": "run_eval_0001", "split": "val"
    })).await;
    assert_eq!(val_when_exhausted["isError"], json!(false), "val eval must not be blocked by test budget: {val_when_exhausted}");
    let vjid = s23_mcp_json(&val_when_exhausted)["job_id"].as_str().unwrap().to_string();
    s23_cancel_and_settle(addr, &state, &vjid).await;

    // Explicit acknowledge_test_reuse=true bypasses the budget block on runs_evaluate(split="test").
    let test_ack = s23_mcp(addr, 9, "runs_evaluate", json!({
        "run_id": "run_eval_0001", "split": "test", "acknowledge_test_reuse": true
    })).await;
    assert_eq!(test_ack["isError"], json!(false), "acknowledge_test_reuse=true must pass budget gate: {test_ack}");
    let tajid = s23_mcp_json(&test_ack)["job_id"].as_str().unwrap().to_string();
    s23_cancel_and_settle(addr, &state, &tajid).await;

    // train_start respects the test budget by default and honors acknowledge_test_reuse=true.
    let train_exhausted = s23_mcp(addr, 10, "train_start", json!({"epochs": 1})).await;
    assert_eq!(train_exhausted["isError"], json!(true));
    assert_eq!(s23_mcp_json(&train_exhausted)["reason_code"], json!("test_budget_exhausted"));
    assert!(!state.index.read().await.test_split_locked);

    let train_ack = s23_mcp(addr, 11, "train_start", json!({
        "epochs": 1, "method": "builtin", "config": {}, "acknowledge_test_reuse": true
    })).await;
    assert_eq!(train_ack["isError"], json!(true), "empty dataset stops at data preflight: {train_ack}");
    let train_ack_body = s23_mcp_json(&train_ack);
    assert_ne!(train_ack_body["reason_code"], json!("test_budget_exhausted"), "{train_ack_body}");
    assert!(train_ack_body["error"].as_str().unwrap_or("").contains("Extract dot tables"), "{train_ack_body}");
    assert!(!state.index.read().await.test_split_locked);

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_3_models_register_joint_map_validation_e2e() {
    let work = s23_work_dir("s3_joint_map_it");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let onnx_path = work.join("pose33.onnx");
    std::fs::write(&onnx_path, b"synthetic 33-keypoint ONNX seeing model bytes").unwrap();

    // Full 33-point MediaPipe-style map to canonical coco17 (all 4 anchors included, all indices < 33).
    let full_map = json!({
        "nose": 0,
        "left_eye": 2,
        "right_eye": 5,
        "left_ear": 7,
        "right_ear": 8,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28
    });

    // 1. Valid 33-point map via MCP models_register -> 201 accepted and persisted.
    let reg_mcp = s23_mcp(addr, 1, "models_register", json!({
        "model_id": "mp_pose33_mcp",
        "name": "MediaPipe 33 MCP",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "input_size": [1, 256, 256, 3],
        "joint_map": full_map,
        "source_keypoint_count": 33
    })).await;
    assert_eq!(reg_mcp["isError"], json!(false), "valid models_register with joint_map failed: {reg_mcp}");
    let reg_entry = s23_mcp_json(&reg_mcp);
    assert_eq!(reg_entry["model_id"], json!("mp_pose33_mcp"));
    assert_eq!(reg_entry["joint_map"], full_map);
    assert_eq!(reg_entry["source_keypoint_count"], json!(33));
    assert_eq!(reg_entry["commercial_ok"], json!(false), "commercial_ok must default false");

    let (code, models_active) = s23_http(addr, "GET", "/api/models?with_active=true", None).await;
    assert_eq!(code, 200);
    assert_eq!(models_active["active_pose_model_id"], json!("mp_pose33_mcp"));
    let found = models_active["models"].as_array().unwrap().iter().find(|m| m["model_id"] == json!("mp_pose33_mcp")).unwrap();
    assert_eq!(found["joint_map"], full_map);
    assert_eq!(found["source_keypoint_count"], json!(33));

    // 2. Partial map (only 4 anchors + knees) is valid via HTTP too — unmapped joints get score 0 at extraction.
    let anchors_map = json!({
        "left_shoulder": 11, "right_shoulder": 12, "left_hip": 23, "right_hip": 24,
        "left_knee": 25, "right_knee": 26
    });
    let (code, reg_http) = s23_http(addr, "POST", "/api/models/register", Some(&json!({
        "model_id": "anchors_only_model",
        "name": "Anchors Only",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "input_size": [1, 192, 192, 3],
        "joint_map": anchors_map,
        "source_keypoint_count": 33
    }))).await;
    assert_eq!(code, 201, "valid partial anchor map should register 201: {reg_http}");
    assert_eq!(reg_http["joint_map"], anchors_map);
    assert_eq!(reg_http["source_keypoint_count"], json!(33));

    // 3. Missing anchor joint rejected with 400 via HTTP and MCP; index not mutated.
    let mut missing_left_hip = full_map.clone();
    missing_left_hip.as_object_mut().unwrap().remove("left_hip");
    let (code, miss_hip) = s23_http(addr, "POST", "/api/models/register", Some(&json!({
        "model_id": "bad_missing_left_hip",
        "name": "Bad",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "joint_map": missing_left_hip,
        "source_keypoint_count": 33
    }))).await;
    assert_eq!(code, 400, "missing left_hip anchor must 400: {miss_hip}");
    assert!(miss_hip["error"].as_str().unwrap_or("").contains("anchor"), "{miss_hip}");
    assert!(miss_hip["error"].as_str().unwrap_or("").contains("left_hip"), "{miss_hip}");

    let mut missing_r_shoulder = full_map.clone();
    missing_r_shoulder.as_object_mut().unwrap().remove("right_shoulder");
    let reg_mcp_bad = s23_mcp(addr, 2, "models_register", json!({
        "model_id": "bad_missing_r_shoulder",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "joint_map": missing_r_shoulder,
        "source_keypoint_count": 33
    })).await;
    assert_eq!(reg_mcp_bad["isError"], json!(true));
    let rmb_body = s23_mcp_json(&reg_mcp_bad);
    assert_eq!(rmb_body["status"], json!(400), "{rmb_body}");
    assert!(rmb_body["error"].as_str().unwrap_or("").contains("right_shoulder"), "{rmb_body}");
    assert!(rmb_body["error"].as_str().unwrap_or("").contains("anchor"), "{rmb_body}");

    // 4. Out-of-range source indices, unknown canonical joints, and invalid source_keypoint_count.
    let mut oob_map = full_map.clone();
    oob_map["left_knee"] = json!(33);
    let (code, oob) = s23_http(addr, "POST", "/api/models/register", Some(&json!({
        "model_id": "bad_oob_index",
        "name": "OOB",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "joint_map": oob_map,
        "source_keypoint_count": 33
    }))).await;
    assert_eq!(code, 400, "index 33 >= source_keypoint_count 33 must 400: {oob}");
    assert!(oob["error"].as_str().unwrap_or("").contains("out of range"), "{oob}");

    let (code, bad_key) = s23_http(addr, "POST", "/api/models/register", Some(&json!({
        "model_id": "bad_joint_key",
        "name": "BadKey",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "joint_map": {"not_a_canonical_joint": 0, "left_shoulder": 11, "right_shoulder": 12, "left_hip": 23, "right_hip": 24}
    }))).await;
    assert_eq!(code, 400, "unknown canonical joint key must 400: {bad_key}");

    let (code, zero_k) = s23_http(addr, "POST", "/api/models/register", Some(&json!({
        "model_id": "bad_zero_k",
        "name": "ZeroK",
        "local_path": onnx_path.display().to_string(),
        "skeleton_id": "coco17",
        "licence": "Apache-2.0",
        "joint_map": anchors_map,
        "source_keypoint_count": 0
    }))).await;
    assert_eq!(code, 400, "source_keypoint_count 0 must 400: {zero_k}");

    // Negative joint_map values rejected locally by MCP minimum:0 schema (never reaches server).
    let neg_local = s23_mcp(addr, 3, "models_register", json!({
        "model_id": "neg_local",
        "local_path": onnx_path.display().to_string(),
        "joint_map": {"left_hip": -1}
    })).await;
    assert_eq!(neg_local["isError"], json!(true));
    assert!(!neg_local["content"][0]["text"].as_str().unwrap().contains("cannot reach workbench"));

    // Confirm failed registrations never entered index or changed active model.
    let idx_models = &state.index.read().await.models;
    assert_eq!(idx_models.len(), 2, "only the 2 valid models should be registered: {idx_models:?}");
    assert_eq!(state.index.read().await.active_pose_model_id.as_deref(), Some("anchors_only_model"));

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slice_3_dots_import_canonical_raw_sidecar_and_promotion_boundary_e2e() {
    use std::collections::BTreeMap;
    use motions_core::{CoordinateSpace, SkeletonId, Split};
    use motions_workbench::state::{StorageOrigin, VideoEntry};
    use sha2::{Digest, Sha256};

    let work = s23_work_dir("s3_import_dots_it");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Seed an imported training VideoEntry with known 640x480 dimensions and 30 fps.
    let video_id = "vid_ext_landmarks";
    let dummy_mp4 = work.join("external_source.mp4");
    std::fs::write(&dummy_mp4, b"placeholder video container").unwrap();
    {
        let mut idx = state.index.write().await;
        idx.videos.push(VideoEntry {
            video_id: video_id.to_string(),
            filename: "external_source.mp4".to_string(),
            local_path: dummy_mp4.display().to_string(),
            person_id: "person_ext_1".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 1000,
            dot_table_path: None,
            imported_at_ms: 1_700_000_000_000,
            dataset: Some("external_landmarks_test".to_string()),
            licence: Some("CC-BY-4.0".to_string()),
            commercial_ok: Some(true),
            camera_view: Some("side".to_string()),
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }

    // 33 MediaPipe-style source keypoints per frame: raw 0-100 scores (score_divisor=100 -> 0..1).
    let make_kps = |x_shift: f32| -> Vec<serde_json::Value> {
        (0..33)
            .map(|k| {
                let x = ((k as f32) + 1.0) / 100.0 + x_shift;
                let y = ((k as f32) + 1.0) / 200.0;
                json!({ "x": x, "y": y, "score": 80.0 + (k % 15) as f32 })
            })
            .collect()
    };
    let frames_json = json!([
        {"timestamp_ms": 0, "keypoints": make_kps(0.0)},
        {"timestamp_ms": 33, "keypoints": make_kps(0.0)},
        {"timestamp_ms": 66, "keypoints": make_kps(0.0)}
    ]);
    // Map 16 of 17 coco17 joints, deliberately leaving right_ear unmapped (score 0 expected).
    let joint_map = json!({
        "nose": 0,
        "left_eye": 2,
        "left_ear": 7,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28
    });
    let source = json!({
        "model_id": "mp_pose_landmarker",
        "model_version": "1.0.0",
        "licence": "Apache-2.0",
        "source_skeleton_name": "mediapipe_pose_33",
        "score_divisor": 100.0
        // commercial_ok omitted -> defaults false
    });
    let import_args = json!({
        "video_id": video_id,
        "source": source,
        "coordinate_space": "normalized",
        "joint_map": joint_map,
        "target_skeleton_id": "coco17",
        "frames": frames_json
    });

    // 1. Missing licence (absent key or blank string) rejected 400 on HTTP and MCP.
    let mut no_lic_source = source.clone();
    no_lic_source.as_object_mut().unwrap().remove("licence");
    let (code, no_lic_http) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&json!({
        "video_id": video_id, "source": no_lic_source, "coordinate_space": "normalized",
        "joint_map": joint_map, "frames": frames_json
    }))).await;
    assert_eq!(code, 400, "missing source.licence must 400: {no_lic_http}");

    let (code, blank_lic_http) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&json!({
        "video_id": video_id,
        "source": {"model_id": "m", "model_version": "1", "licence": "   ", "source_skeleton_name": "mp33"},
        "coordinate_space": "normalized", "joint_map": joint_map, "frames": frames_json
    }))).await;
    assert_eq!(code, 400, "blank source.licence must 400: {blank_lic_http}");
    assert!(blank_lic_http["error"].as_str().unwrap_or("").contains("licence"), "{blank_lic_http}");

    let mcp_blank_lic = s23_mcp(addr, 1, "dots_import", {
        let mut a = import_args.clone();
        a["source"]["licence"] = json!("");
        a
    }).await;
    assert_eq!(mcp_blank_lic["isError"], json!(true));
    assert_eq!(s23_mcp_json(&mcp_blank_lic)["status"], json!(400));

    let mcp_missing_lic = s23_mcp(addr, 2, "dots_import", {
        let mut a = import_args.clone();
        a["source"].as_object_mut().unwrap().remove("licence");
        a
    }).await;
    assert_eq!(mcp_missing_lic["isError"], json!(true));
    assert!(mcp_missing_lic["content"][0]["text"].as_str().unwrap().contains("licence"));

    // Score normalization rejection: score 150 with score_divisor 100 -> 1.5 outside 0..1 (400 with hint).
    let (code, bad_score) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&json!({
        "video_id": video_id,
        "source": {"model_id": "m", "model_version": "1", "licence": "Apache-2.0", "source_skeleton_name": "mp33", "score_divisor": 100.0},
        "coordinate_space": "normalized",
        "joint_map": {"left_shoulder": 0},
        "frames": [{"timestamp_ms": 0, "keypoints": [{"x": 0.5, "y": 0.5, "score": 150.0}]}]
    }))).await;
    assert_eq!(code, 400, "score scaling outside 0..1 must 400: {bad_score}");
    assert!(bad_score["error"].as_str().unwrap_or("").contains("score_divisor"), "{bad_score}");

    // Non-monotonic timestamps rejected 400.
    let (code, non_mono) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&json!({
        "video_id": video_id, "source": source, "coordinate_space": "normalized",
        "joint_map": joint_map,
        "frames": [{"timestamp_ms": 50, "keypoints": make_kps(0.0)}, {"timestamp_ms": 50, "keypoints": make_kps(0.0)}]
    }))).await;
    assert_eq!(code, 400, "non-monotonic timestamps must 400: {non_mono}");
    assert!(non_mono["error"].as_str().unwrap_or("").contains("non_monotonic_timestamps"));

    // 2. Valid normalized import via MCP dots_import with wait=true -> canonical pixel DotTable.
    let imported = s23_mcp(addr, 3, "dots_import", {
        let mut a = import_args.clone();
        a["wait"] = json!(true);
        a["timeout_secs"] = json!(30);
        a
    }).await;
    assert_eq!(imported["isError"], json!(false), "dots_import failed: {imported}");
    let job_json = s23_mcp_json(&imported);
    assert_eq!(job_json["status"], json!("succeeded"), "{job_json}");
    let stats = &job_json["stats"];
    let dot_table_path = PathBuf::from(stats["dot_table_path"].as_str().expect("dot_table_path in job stats"));
    let raw_landmarks_path = PathBuf::from(stats["raw_landmarks_path"].as_str().expect("raw_landmarks_path in job stats"));
    let raw_sha = stats["source_landmarks_sha256"].as_str().unwrap().to_string();
    let pose_sha_1 = stats["pose_model_sha256"].as_str().unwrap().to_string();
    assert_eq!(stats["pose_model_id"], json!("external:mp_pose_landmarker"), "no model_sha256 -> external:<model_id> id: {stats}");
    assert_eq!(pose_sha_1.len(), 64);
    assert_eq!(stats["frame_count"], json!(3));

    let table = motions_inference::read_dot_table(&dot_table_path).expect("read canonical dot table");
    assert_eq!(table.header.coordinate_space, CoordinateSpace::Pixels);
    assert_eq!(table.header.width, 640);
    assert_eq!(table.header.height, 480);
    assert_eq!(table.header.skeleton_id, SkeletonId::Coco17);
    assert_eq!(table.header.joint_names.len(), 17);
    assert_eq!(table.header.person_id, "person_ext_1");
    assert_eq!(table.header.pose_model_id, "external:mp_pose_landmarker");
    assert_eq!(table.header.pose_model_sha256, pose_sha_1);
    assert_eq!(table.header.source_landmarks_sha256.as_deref(), Some(raw_sha.as_str()));
    let expected_map: BTreeMap<String, usize> = serde_json::from_value(joint_map.clone()).unwrap();
    assert_eq!(table.header.source_joint_map.as_ref(), Some(&expected_map));
    assert_eq!(table.frames.len(), 3);

    let names = SkeletonId::Coco17.joint_names();
    let l_sh_idx = names.iter().position(|n| *n == "left_shoulder").unwrap();
    let r_ear_idx = names.iter().position(|n| *n == "right_ear").unwrap();
    let f0 = &table.frames[0];
    assert_eq!(f0.timestamp_ms, 0);
    assert_eq!(f0.keypoints.len(), 17);
    let l_sh = f0.keypoints[l_sh_idx];
    // Source index 11 -> x = 0.12 * 640 = 76.8, y = 0.06 * 480 = 28.8, score = 91 / 100 = 0.91.
    assert!((l_sh.x - 0.12 * 640.0).abs() < 1e-3, "left_shoulder x: {l_sh:?}");
    assert!((l_sh.y - 0.06 * 480.0).abs() < 1e-3, "left_shoulder y: {l_sh:?}");
    assert!((l_sh.score - 0.91).abs() < 1e-5, "left_shoulder score: {l_sh:?}");
    // Unmapped right_ear must be zero-filled.
    let r_ear = f0.keypoints[r_ear_idx];
    assert_eq!((r_ear.x, r_ear.y, r_ear.score), (0.0, 0.0, 0.0), "unmapped joint must be (0,0,0)");
    assert_eq!(table.frames[2].timestamp_ms, 66);
    assert_eq!(table.frames[2].frame_index, 2);

    // Immutable content-addressed raw sidecar in dots_raw/ preserves raw unscaled values.
    let expected_raw_path = data_dir.join("dots_raw").join(format!("{video_id}_{raw_sha}.json"));
    assert_eq!(raw_landmarks_path, expected_raw_path);
    assert!(raw_landmarks_path.is_file());
    let raw_bytes = std::fs::read(&raw_landmarks_path).unwrap();
    let raw_file_sha = format!("{:x}", Sha256::digest(&raw_bytes));
    assert_eq!(raw_file_sha, raw_sha, "raw sidecar filename/hash must be content-addressed");
    let raw_parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap();
    assert_eq!(raw_parsed.as_array().unwrap().len(), 3);
    assert_eq!(raw_parsed[0]["timestamp_ms"], json!(0));
    let raw_kp11_x = raw_parsed[0]["keypoints"][11]["x"].as_f64().unwrap();
    assert!((raw_kp11_x - 0.12).abs() < 1e-6, "raw sidecar must keep unscaled normalized x=0.12, got {raw_kp11_x}");
    let raw_kp11_score = raw_parsed[0]["keypoints"][11]["score"].as_f64().unwrap();
    assert!((raw_kp11_score - 91.0).abs() < 1e-4, "raw sidecar must keep raw score 91, got {raw_kp11_score}");

    // video.dot_table_path updated in index.
    {
        let idx = state.index.read().await;
        let v = idx.videos.iter().find(|v| v.video_id == video_id).unwrap();
        assert_eq!(v.dot_table_path.as_deref(), dot_table_path.to_str());
        assert!(!v.reps_proposed);
    }

    // 3. Overwrite protection, deterministic descriptor hash, and immutable raw sidecars.
    // Without overwrite=true -> 400.
    let (code, overwrite_needed) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&import_args)).await;
    assert_eq!(code, 400, "existing dot table without overwrite must 400: {overwrite_needed}");
    assert!(overwrite_needed["error"].as_str().unwrap_or("").contains("overwrite=true"));

    // Identical import with overwrite=true -> same descriptor pose_model_sha256 and same raw content hash.
    let mut ow_same = import_args.clone();
    ow_same["overwrite"] = json!(true);
    let (code, same_res) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&ow_same)).await;
    assert_eq!(code, 202, "overwrite import runs synchronously and returns 202: {same_res}");
    assert_eq!(same_res["pose_model_sha256"], json!(pose_sha_1), "same extractor config must yield same descriptor hash");
    assert_eq!(same_res["source_landmarks_sha256"], json!(raw_sha));
    assert_eq!(same_res["raw_landmarks_path"], json!(raw_landmarks_path.display().to_string()));
    assert_eq!(std::fs::read(&raw_landmarks_path).unwrap(), raw_bytes, "re-importing identical frames must not mutate raw sidecar");

    // Changed frame coordinates -> new raw sidecar file; old raw sidecar remains untouched; descriptor hash unchanged.
    let mut ow_changed = import_args.clone();
    ow_changed["overwrite"] = json!(true);
    ow_changed["frames"] = json!([
        {"timestamp_ms": 0, "keypoints": make_kps(0.01)},
        {"timestamp_ms": 33, "keypoints": make_kps(0.01)},
        {"timestamp_ms": 66, "keypoints": make_kps(0.01)}
    ]);
    let (code, changed_res) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&ow_changed)).await;
    assert_eq!(code, 202, "{changed_res}");
    let raw_sha_2 = changed_res["source_landmarks_sha256"].as_str().unwrap().to_string();
    assert_ne!(raw_sha_2, raw_sha, "different raw frames must produce a different content hash");
    assert_eq!(changed_res["pose_model_sha256"], json!(pose_sha_1), "descriptor hash covers extractor config, not frame values");
    assert_eq!(std::fs::read(&raw_landmarks_path).unwrap(), raw_bytes, "old raw sidecar must remain immutable on disk");
    assert!(PathBuf::from(changed_res["raw_landmarks_path"].as_str().unwrap()).is_file());

    let raw_count = std::fs::read_dir(data_dir.join("dots_raw"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(&format!("{video_id}_")))
        .count();
    assert_eq!(raw_count, 2, "two distinct content-addressed raw sidecars must coexist in dots_raw/");

    // Explicit model_sha256 branch: pose_model_id uses plain model_id and pose_model_sha256 equals supplied weights SHA.
    let weights_sha = "ab".repeat(32);
    let mut with_sha = import_args.clone();
    with_sha["overwrite"] = json!(true);
    with_sha["source"]["model_sha256"] = json!(weights_sha);
    let (code, sha_res) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&with_sha)).await;
    assert_eq!(code, 202, "{sha_res}");
    assert_eq!(sha_res["pose_model_id"], json!("mp_pose_landmarker"));
    assert_eq!(sha_res["pose_model_sha256"], json!(weights_sha));

    // pixels coordinate_space branch passes x/y through unscaled.
    let mut pixel_import = import_args.clone();
    pixel_import["coordinate_space"] = json!("pixels");
    pixel_import["overwrite"] = json!(true);
    pixel_import["frames"] = json!([
        {"timestamp_ms": 0, "keypoints": [{"x": 123.0, "y": 234.0, "score": 1.0}]}
    ]);
    pixel_import["joint_map"] = json!({"left_shoulder": 0});
    pixel_import["source"]["score_divisor"] = json!(1.0);
    let (code, px_res) = s23_http(addr, "POST", "/api/jobs/import-dots", Some(&pixel_import)).await;
    assert_eq!(code, 202, "pixel-space import failed: {px_res}");
    let px_table = motions_inference::read_dot_table(&PathBuf::from(px_res["dot_table_path"].as_str().unwrap())).unwrap();
    let px_sh = px_table.frames[0].keypoints[l_sh_idx];
    assert_eq!((px_sh.x, px_sh.y, px_sh.score), (123.0, 234.0, 1.0));

    // 4. Promotion of a run with external_dots_only: true is blocked (HTTP + MCP) with external_dots_not_shippable.
    let ext_run_dir = data_dir.join("runs/run_external_only");
    std::fs::create_dir_all(&ext_run_dir).unwrap();
    let ext_run = s23_run_fixture("run_external_only", &ext_run_dir, true);
    {
        let mut idx = state.index.write().await;
        idx.runs.push(ext_run);
        idx.save_atomic(&state.index_path).unwrap();
    }

    let (code, promo_http) = s23_http(addr, "POST", "/api/runs/run_external_only/promote", Some(&json!({}))).await;
    assert_eq!(code, 400, "external_dots_only promotion must 400: {promo_http}");
    assert_eq!(promo_http["reason_code"], json!("external_dots_not_shippable"), "{promo_http}");
    assert_eq!(promo_http["details"]["external_dots_only"], json!(true));
    assert_eq!(promo_http["details"]["run_id"], json!("run_external_only"));
    let sugg_tools: Vec<&str> = promo_http["suggested_tools"].as_array().unwrap().iter().filter_map(|s| s["tool"].as_str()).collect();
    assert!(sugg_tools.contains(&"models_register") && sugg_tools.contains(&"extract_dots"), "{sugg_tools:?}");

    let promo_mcp = s23_mcp(addr, 4, "runs_promote", json!({"run_id": "run_external_only"})).await;
    assert_eq!(promo_mcp["isError"], json!(true), "MCP runs_promote must fail for external dots run: {promo_mcp}");
    let promo_mcp_body = s23_mcp_json(&promo_mcp);
    assert_eq!(promo_mcp_body["reason_code"], json!("external_dots_not_shippable"), "{promo_mcp_body}");
    assert_eq!(promo_mcp_body["status"], json!(400));

    {
        let idx = state.index.read().await;
        let r = idx.runs.iter().find(|r| r.run_id == "run_external_only").unwrap();
        assert_eq!(r.status, motions_workbench::RunPromotionStatus::KeptAsArchive, "blocked run must not become Promoted");
        assert!(idx.active_run_id.is_none());
    }

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn adr_036_accelerator_health_check_pipeline_and_train_preflight() {
    let root = repo_root();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "motions_wb_adr036_{}_{}",
        std::process::id(),
        nonce
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let fake_root = tmp.join("root");
    let data_dir = tmp.join("data");
    std::fs::create_dir_all(&fake_root).expect("create fake root");
    std::fs::create_dir_all(&data_dir).expect("create data dir");

    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        root.join("ui"),
        fake_root.join("bundle"),
    )
    .expect("create workbench state");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // 1) GET /api/health exposes the single server-side accelerator object top-level and under environment.
    let health_resp = raw_http(addr, "GET", "/api/health", "", None).await;
    assert!(
        health_resp.starts_with("HTTP/1.1 200"),
        "health={health_resp}"
    );
    let health = json_body(&health_resp);
    let acc = health
        .get("accelerator")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| panic!("health missing accelerator object: {health}"));
    for key in [
        "state",
        "kind",
        "name",
        "label",
        "detail",
        "fix",
        "torch_version",
        "torch_cuda_build",
        "cuda_channel",
        "selftest",
        "selftest_error",
    ] {
        assert!(
            acc.get(key).is_some(),
            "accelerator missing key {key}: {acc}"
        );
    }
    let acc_state = acc["state"].as_str().expect("accelerator.state string");
    assert!(
        matches!(acc_state, "none" | "detected_not_usable" | "usable"),
        "unexpected accelerator state: {acc_state}"
    );
    assert_eq!(health["environment"]["accelerator"], acc);
    assert_eq!(
        health["environment"]["gpu_available"],
        json!(acc_state == "usable"),
        "legacy gpu_available must derive from accelerator.state: {health}"
    );
    assert_eq!(health["test_split_locked"], json!(false));

    // 2) POST /api/environment/accelerator/check is the "Try again" re-check.
    let check_resp = raw_http(
        addr,
        "POST",
        "/api/environment/accelerator/check",
        "",
        Some(&json!({})),
    )
    .await;
    assert!(
        check_resp.starts_with("HTTP/1.1 200"),
        "accelerator check={check_resp}"
    );
    let check = json_body(&check_resp);
    assert_eq!(check["ok"], json!(true));
    assert!(check["accelerator"].is_object(), "check={check}");
    for key in [
        "python_training_ready",
        "gpu_available",
        "gpu_name",
        "nvidia_gpu_detected",
        "python_env",
    ] {
        assert!(check.get(key).is_some(), "check missing {key}: {check}");
    }
    assert_eq!(check["accelerator"]["state"], json!(acc_state));
    assert_eq!(check["python_env"]["accelerator"], check["accelerator"]);

    // 3) GET /api/pipeline/status also carries the accelerator object.
    let pipe_resp = raw_http(addr, "GET", "/api/pipeline/status", "", None).await;
    assert!(
        pipe_resp.starts_with("HTTP/1.1 200"),
        "pipeline status={pipe_resp}"
    );
    let pipe = json_body(&pipe_resp);
    assert!(pipe["accelerator"].is_object(), "pipeline={pipe}");
    assert_eq!(pipe["accelerator"]["state"], json!(acc_state));
    assert!(pipe["steps"].is_array(), "pipeline={pipe}");

    // 4) MCP server_health returns the same accelerator; refresh_accelerator=true triggers a fresh check.
    for (id, args) in [(1, json!({})), (2, json!({"refresh_accelerator": true}))] {
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": "server_health", "arguments": args }
        });
        let resp = raw_http(addr, "POST", "/mcp", "", Some(&body)).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "mcp health={resp}");
        let v = json_body(&resp);
        assert_eq!(v["result"]["isError"], json!(false), "mcp health={v}");
        let txt = v["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("mcp health missing text: {v}"));
        let parsed: serde_json::Value = serde_json::from_str(txt).expect("mcp health JSON");
        assert!(parsed["accelerator"].is_object(), "mcp health={parsed}");
        assert_eq!(parsed["accelerator"]["state"], json!(acc_state));
        assert_eq!(parsed["environment"]["accelerator"], parsed["accelerator"]);
    }

    // 5) Explicit unusable accelerator device fails fast pre-lock with a structured guardrail.
    let acc_kind = acc["kind"].as_str();
    let unusable = if acc_state == "usable" && acc_kind == Some("mps") {
        "cuda"
    } else {
        "mps"
    };
    let train_resp = raw_http(
        addr,
        "POST",
        "/api/jobs/train",
        "",
        Some(&json!({"device": unusable})),
    )
    .await;
    assert!(
        train_resp.starts_with("HTTP/1.1 400"),
        "train with {unusable}={train_resp}"
    );
    let err = json_body(&train_resp);
    assert_eq!(
        err["reason_code"],
        json!("accelerator_not_usable"),
        "guardrail={err}"
    );
    assert_eq!(err["details"]["requested_device"], json!(unusable));
    assert_eq!(
        err["details"]["accelerator"]["state"],
        json!(acc_state),
        "guardrail={err}"
    );
    assert!(err["error"].as_str().is_some_and(|s| !s.is_empty()));
    let tools: Vec<&str> = err["suggested_tools"]
        .as_array()
        .expect("suggested_tools array")
        .iter()
        .filter_map(|s| s["tool"].as_str())
        .collect();
    assert!(
        tools.contains(&"server_health"),
        "must suggest server_health refresh: {tools:?}"
    );
    let health_sugg = err["suggested_tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["tool"] == json!("server_health"))
        .unwrap();
    assert_eq!(
        health_sugg["args"]["refresh_accelerator"],
        json!(true),
        "health suggestion: {health_sugg}"
    );
    if err["details"]["fix"] == json!("none") {
        assert!(
            tools.contains(&"train_start"),
            "fix none must suggest train_start device=cpu: {tools:?}"
        );
        let cpu_sugg = err["suggested_tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["tool"] == json!("train_start"))
            .unwrap();
        assert_eq!(cpu_sugg["args"]["device"], json!("cpu"));
    }
    if let Some(fix_obj) = err["details"]["fix"].as_object()
        && fix_obj.get("action").and_then(|v| v.as_str()) == Some("setup_python")
    {
        let setup_sugg = err["suggested_tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["tool"] == json!("environment_setup_python"))
            .unwrap_or_else(|| panic!("must suggest environment_setup_python: {err}"));
        assert_eq!(setup_sugg["args"]["cuda"], fix_obj["cuda"]);
        assert_eq!(setup_sugg["args"]["wait"], json!(false));
    }
    // Refusal must leave the index and test split lock untouched.
    let idx_after = json_body(&raw_http(addr, "GET", "/api/index", "", None).await);
    assert_eq!(idx_after["test_split_locked"], json!(false));
    let health_after = json_body(&raw_http(addr, "GET", "/api/health", "", None).await);
    assert_eq!(health_after["test_split_locked"], json!(false));
    assert_eq!(
        health_after["counts"]["runs"],
        json!(0),
        "no runs must be created on pre-flight refusal: {health_after}"
    );

    // Unknown device is rejected with invalid_device and the same pre-lock guarantee.
    let bad_dev_resp = raw_http(
        addr,
        "POST",
        "/api/jobs/train",
        "",
        Some(&json!({"device": "tpu"})),
    )
    .await;
    assert!(
        bad_dev_resp.starts_with("HTTP/1.1 400"),
        "invalid device={bad_dev_resp}"
    );
    let bad_dev = json_body(&bad_dev_resp);
    assert_eq!(bad_dev["reason_code"], json!("invalid_device"), "{bad_dev}");
    let bad_tools: Vec<&str> = bad_dev["suggested_tools"]
        .as_array()
        .expect("suggested_tools")
        .iter()
        .filter_map(|s| s["tool"].as_str())
        .collect();
    assert!(
        bad_tools.contains(&"server_health") && bad_tools.contains(&"train_start"),
        "{bad_tools:?}"
    );

    // 6) MCP train_start with an explicit unusable device returns the guardrail verbatim (isError: true).
    let mcp_body = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": { "name": "train_start", "arguments": { "device": unusable } }
    });
    let mcp_resp = raw_http(addr, "POST", "/mcp", "", Some(&mcp_body)).await;
    assert!(mcp_resp.starts_with("HTTP/1.1 200"), "mcp train={mcp_resp}");
    let mcp_v = json_body(&mcp_resp);
    assert_eq!(mcp_v["result"]["isError"], json!(true), "{mcp_v}");
    let mcp_txt = mcp_v["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("mcp train missing text: {mcp_v}"));
    let mcp_err: serde_json::Value = serde_json::from_str(mcp_txt).expect("mcp train error JSON");
    assert_eq!(
        mcp_err["reason_code"],
        json!("accelerator_not_usable"),
        "{mcp_err}"
    );
    assert_eq!(mcp_err["details"]["requested_device"], json!(unusable));

    server.abort();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn adr036_runs_list_and_get_expose_device_and_accelerator() {
    let root = repo_root();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "motions_wb_adr036_runs_{}_{}",
        std::process::id(),
        nonce
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let fake_root = tmp.join("root");
    let data_dir = tmp.join("data");
    std::fs::create_dir_all(&fake_root).expect("create fake root");
    std::fs::create_dir_all(&data_dir).expect("create data dir");

    let bundle_dir = fake_root.join("bundle");
    let benchmark_path = fake_root
        .join("training")
        .join("artifacts")
        .join("benchmark_report.json");
    let base = motions_workbench::ProjectIndex::default_with_paths(&bundle_dir, &benchmark_path);

    let run_a_dir = data_dir.join("runs").join("run_0001");
    let run_b_dir = data_dir.join("runs").join("run_0002");
    let run_c_dir = data_dir.join("runs").join("run_0003");

    let mut run_a = s23_run_fixture("run_0001", &run_a_dir, false);
    run_a.created_at_ms = 100;
    run_a.device = Some("cuda".to_string());
    run_a.accelerator = Some(motions_workbench::RunAcceleratorInfo {
        kind: Some("cuda".to_string()),
        name: Some("NVIDIA GeForce RTX 4070".to_string()),
    });

    let mut run_b = s23_run_fixture("run_0002", &run_b_dir, false);
    run_b.created_at_ms = 200;
    run_b.device = Some("cpu".to_string());
    run_b.accelerator = None;

    let mut run_c = s23_run_fixture("run_0003", &run_c_dir, false);
    run_c.created_at_ms = 300;
    let mut runs_json = vec![
        serde_json::to_value(&run_a).expect("serialize run A"),
        serde_json::to_value(&run_b).expect("serialize run B"),
        serde_json::to_value(&run_c).expect("serialize run C"),
    ];
    // Legacy on-disk run entry: device/accelerator keys absent entirely.
    if let Some(obj) = runs_json[2].as_object_mut() {
        obj.remove("device");
        obj.remove("accelerator");
    }
    let mut idx_val = serde_json::to_value(&base).expect("serialize base index");
    idx_val["runs"] = serde_json::Value::Array(runs_json);
    idx_val["active_run_id"] = json!("run_0001");
    std::fs::write(
        data_dir.join("project_index.json"),
        serde_json::to_vec_pretty(&idx_val).expect("index json"),
    )
    .expect("write legacy project index");

    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        root.join("ui"),
        bundle_dir,
    )
    .expect("create workbench state");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    // GET /api/runs exposes device + accelerator for both new runs and tolerates legacy entries.
    let list_resp = raw_http(addr, "GET", "/api/runs", "", None).await;
    assert!(list_resp.starts_with("HTTP/1.1 200"), "runs list={list_resp}");
    let list = json_body(&list_resp);
    assert_eq!(list["active_run_id"], json!("run_0001"));
    let runs = list["runs"].as_array().expect("runs array");
    assert_eq!(runs.len(), 3, "runs={list}");
    let by_id = |id: &str| {
        runs.iter()
            .find(|r| r["run_id"] == json!(id))
            .unwrap_or_else(|| panic!("run {id} missing from list: {list}"))
    };

    let list_a = by_id("run_0001");
    assert_eq!(list_a["device"], json!("cuda"));
    assert_eq!(list_a["accelerator"]["kind"], json!("cuda"));
    assert_eq!(list_a["accelerator"]["name"], json!("NVIDIA GeForce RTX 4070"));

    let list_b = by_id("run_0002");
    assert_eq!(list_b["device"], json!("cpu"));
    assert!(list_b["accelerator"].is_null(), "run B must have no accelerator: {list_b}");

    let list_c = by_id("run_0003");
    assert!(
        list_c.get("device").map(|v| v.is_null()).unwrap_or(true),
        "legacy run C must serialize device as null/absent: {list_c}"
    );
    assert!(
        list_c.get("accelerator").map(|v| v.is_null()).unwrap_or(true),
        "legacy run C must serialize accelerator as null/absent: {list_c}"
    );

    // GET /api/runs/{id} returns the { run, is_active, benchmark_report } envelope.
    for (id, expected_device, expected_acc_kind, expected_active) in [
        ("run_0001", Some("cuda"), Some("cuda"), true),
        ("run_0002", Some("cpu"), None, false),
        ("run_0003", None, None, false),
    ] {
        let resp = raw_http(addr, "GET", &format!("/api/runs/{id}"), "", None).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "run {id} get={resp}");
        let body = json_body(&resp);
        assert_eq!(body["is_active"], json!(expected_active), "run {id}: {body}");
        let run = body["run"].as_object().expect("run object");
        assert_eq!(run.get("run_id"), Some(&json!(id)));
        match expected_device {
            Some(dev) => assert_eq!(run.get("device"), Some(&json!(dev)), "run {id}: {body}"),
            None => assert!(
                run.get("device").map(|v| v.is_null()).unwrap_or(true),
                "legacy run {id} device must be null/absent: {body}"
            ),
        }
        match expected_acc_kind {
            Some(kind) => {
                let acc = run.get("accelerator").expect("accelerator object");
                assert_eq!(acc["kind"], json!(kind), "run {id}: {body}");
                assert_eq!(acc["name"], json!("NVIDIA GeForce RTX 4070"), "run {id}: {body}");
            }
            None => assert!(
                run.get("accelerator").map(|v| v.is_null()).unwrap_or(true),
                "run {id} accelerator must be null/absent: {body}"
            ),
        }
    }

    server.abort();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v011_rubric_target_joints_roundtrip_migration_and_card_split_freshness() {
    use std::fs;
    use motions_core::Split;
    use motions_workbench::migrate_legacy_data_rubrics;
    use motions_workbench::state::{StorageOrigin, VideoEntry};

    let work = std::env::temp_dir().join(format!(
        "motions_v011_rubric_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work);
    // Simulate Desktop install where repo_root == data_dir and older versions seeded rubrics/.
    let data_dir = work.join("data");
    fs::create_dir_all(data_dir.join("rubrics")).unwrap();

    // Legacy v0.0.6-style starter rubric copy: omits target_joints, has a calibration toggle.
    let mut legacy_squat: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(repo_root().join("rubrics/squat.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(legacy_squat["rubric_version"], json!("1.0.0"));
    for f in legacy_squat["faults"].as_array_mut().unwrap() {
        f.as_object_mut().unwrap().remove("target_joints");
        if f["id"] == json!("knee_valgus") {
            f["auto_label_enabled"] = json!(false);
        }
    }
    fs::write(
        data_dir.join("rubrics/squat.json"),
        serde_json::to_vec_pretty(&legacy_squat).unwrap(),
    )
    .unwrap();

    // Legacy custom plain rubric omitting target_joints on a custom fault ID.
    fs::write(
        data_dir.join("rubrics/custom_legacy.json"),
        serde_json::to_vec_pretty(&json!({
            "exercise_id": "custom_legacy",
            "rubric_version": "1.0.0",
            "title": "Custom Legacy",
            "summary": "Legacy custom rubric.",
            "faults": [{
                "id": "special_cave",
                "title": "Special cave",
                "description": "Custom fault without target_joints.",
                "decided_by": "llm"
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let report = migrate_legacy_data_rubrics(&data_dir, &data_dir);
    assert!(
        report.warnings.is_empty(),
        "migration warnings: {:?}",
        report.warnings
    );
    assert_eq!(report.migrated_to_exercises, vec!["custom_legacy", "squat"]);
    assert!(data_dir.join("migrated_rubrics/squat.json").is_file());
    assert!(data_dir.join("migrated_rubrics/custom_legacy.json").is_file());
    assert!(!data_dir.join("rubrics/squat.json").exists());
    assert!(!data_dir.join("rubrics/custom_legacy.json").exists());

    // Starter migration preserves rubric_version and auto_label_enabled, restores target_joints.
    let squat_override: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(data_dir.join("exercises/squat.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(squat_override["rubric_version"], json!("1.0.0"));
    for f in squat_override["faults"].as_array().unwrap() {
        let tj = f["target_joints"].as_array().expect("target_joints present");
        assert!(!tj.is_empty(), "migrated starter fault {} has non-empty target_joints", f["id"]);
    }
    let kv = squat_override["faults"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["id"] == json!("knee_valgus"))
        .unwrap();
    assert_eq!(kv["auto_label_enabled"], json!(false));

    // Custom omitted target_joints stays omitted (None), never serialized as explicit [].
    let custom_override: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(data_dir.join("exercises/custom_legacy.json")).unwrap(),
    )
    .unwrap();
    assert!(custom_override["faults"][0].get("target_joints").is_none());

    // Idempotency: second migration run moves nothing and leaves profiles byte-identical.
    let before_second = fs::read_to_string(data_dir.join("exercises/squat.json")).unwrap();
    let report2 = migrate_legacy_data_rubrics(&data_dir, &data_dir);
    assert!(report2.migrated_to_exercises.is_empty() && report2.archived_only.is_empty());
    assert_eq!(
        fs::read_to_string(data_dir.join("exercises/squat.json")).unwrap(),
        before_second
    );

    let state = AppState::new(
        data_dir.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    async fn req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let path = path.to_string();
        let method = method.to_string();
        let body = body.cloned();
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder().http_status_as_error(false).build(),
            );
            let url = format!("http://{addr}{path}");
            let payload = body.map(|b| b.to_string()).unwrap_or_else(|| "{}".to_string());
            let mut resp = match method.as_str() {
                "GET" => agent.get(&url).call(),
                "PUT" => agent.put(&url).send(payload.as_bytes()),
                _ => agent.post(&url).send(payload.as_bytes()),
            }
            .unwrap_or_else(|e| panic!("request {method} {url} failed: {e}"));
            let code = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            let val = serde_json::from_str(&text).unwrap_or_else(|e| {
                panic!("non-JSON response {code} for {method} {path} ({e}): {text}")
            });
            (code, val)
        })
        .await
        .unwrap()
    }

    // Effective rubric via HTTP has restored target_joints and preserved toggle.
    let (code, rubric) = req(addr, "GET", "/api/rubrics/squat", None).await;
    assert_eq!(code, 200, "{rubric}");
    for f in rubric["faults"].as_array().unwrap() {
        assert!(f["target_joints"].as_array().is_some_and(|a| !a.is_empty()), "GET /api/rubrics/squat non-empty target_joints: {f}");
    }

    // 1. exercises_save / PUT inheritance: omitted inherits, explicit [] clears, list replaces.
    let base_fault = |desc: &str| {
        json!({
            "id": "wrist_drop",
            "title": "Wrist drop",
            "description": desc,
            "decided_by": "llm"
        })
    };
    let mut f1 = base_fault("Initial wrist drop");
    f1["target_joints"] = json!(["left_wrist"]);
    let profile_body = |faults: Vec<serde_json::Value>| {
        json!({
            "exercise_id": "wrist_pose",
            "rubric_version": "1.0.0",
            "title": "Wrist Pose",
            "summary": "Test profile",
            "segmentation": {"mode": "intervals"},
            "faults": faults
        })
    };
    let (c1, r1) = req(addr, "PUT", "/api/exercises/wrist_pose", Some(&profile_body(vec![f1]))).await;
    assert_eq!(c1, 200, "{r1}");
    assert_eq!(r1["profile"]["faults"][0]["target_joints"], json!(["left_wrist"]));

    // Omit target_joints on update -> inherits existing ["left_wrist"].
    let (c2, r2) = req(
        addr,
        "PUT",
        "/api/exercises/wrist_pose",
        Some(&profile_body(vec![base_fault("Updated via description-only edit")])),
    )
    .await;
    assert_eq!(c2, 200, "{r2}");
    assert_eq!(r2["profile"]["faults"][0]["target_joints"], json!(["left_wrist"]));
    assert_eq!(r2["profile"]["faults"][0]["description"], json!("Updated via description-only edit"));

    // Explicit [] -> intentional zero-joint target preserved as [].
    let mut f_empty = base_fault("Intentional no joint target");
    f_empty["target_joints"] = json!([]);
    let (c3, r3) = req(addr, "PUT", "/api/exercises/wrist_pose", Some(&profile_body(vec![f_empty]))).await;
    assert_eq!(c3, 200, "{r3}");
    assert_eq!(r3["profile"]["faults"][0]["target_joints"], json!([]));

    // Via MCP exercises_save omitting target_joints inherits from explicit [] (stays []) and
    // then set list and confirm MCP omission inherits list.
    let (mc, _) = req(
        addr,
        "POST",
        "/mcp",
        Some(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "exercises_save", "arguments": {
                "exercise_id": "wrist_pose",
                "faults": [base_fault("MCP description edit")]
            }}
        })),
    )
    .await;
    assert_eq!(mc, 200);
    let (_, get_p) = req(addr, "GET", "/api/exercises/wrist_pose", None).await;
    assert_eq!(get_p["faults"][0]["target_joints"], json!([]), "MCP omission must inherit explicit [] (not fallback or None): {get_p}");

    // 2. Current split freshness without rebuilding cards after split change.
    let dummy_mp4 = work.join("vid_move.mp4");
    fs::write(&dummy_mp4, b"placeholder").unwrap();
    {
        let mut idx = state.index.write().await;
        idx.videos.push(VideoEntry {
            video_id: "vid_move".to_string(),
            filename: "vid_move.mp4".to_string(),
            local_path: dummy_mp4.display().to_string(),
            person_id: "person_move".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 2000,
            dot_table_path: None,
            imported_at_ms: 1_700_000_000_000,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: Some("side".to_string()),
            reps_proposed: true,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }
    let card_dir = data_dir.join("label_tasks/vid_move_r0");
    fs::create_dir_all(&card_dir).unwrap();
    fs::write(
        card_dir.join("task.json"),
        serde_json::to_vec_pretty(&json!({
            "task_version": 1,
            "rep_id": "vid_move_r0",
            "video_id": "vid_move",
            "exercise_id": "squat",
            "person_id": "person_move",
            "split": "train",
            "card_sha256": "deadbeef",
            "files": {"grid": "grid.png", "chart": "chart.png", "metrics": "metrics.json"}
        }))
        .unwrap(),
    )
    .unwrap();

    // Initially train filter finds it and task.split is "train".
    let (ltc, lt_train) = req(
        addr,
        "GET",
        "/api/label-tasks/next?model=m-init&exercise_id=squat&split=train",
        None,
    )
    .await;
    assert_eq!(ltc, 200);
    assert_eq!(lt_train["task"]["rep_id"], json!("vid_move_r0"), "{lt_train}");
    assert_eq!(lt_train["task"]["split"], json!("train"));

    // Move video to test in project_index.json WITHOUT rebuilding task.json.
    {
        let mut idx = state.index.write().await;
        idx.videos.iter_mut().find(|v| v.video_id == "vid_move").unwrap().split = Split::Test;
        idx.save_atomic(&state.index_path).unwrap();
    }
    state.label_leases.write().await.clear();
    // Confirm on-disk task.json still says "train" (stale build-time snapshot).
    let on_disk: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(card_dir.join("task.json")).unwrap()).unwrap();
    assert_eq!(on_disk["split"], json!("train"));

    // label_next_task(split="test") selects it AND returns task.split == "test".
    state.label_leases.write().await.clear();
    let (ltc2, lt_test) = req(
        addr,
        "GET",
        "/api/label-tasks/next?model=m-test&exercise_id=squat&split=test",
        None,
    )
    .await;
    assert_eq!(ltc2, 200);
    assert_eq!(lt_test["task"]["video_id"], json!("vid_move"), "{lt_test}");
    assert_eq!(lt_test["task"]["split"], json!("test"), "returned task.split must be current test: {lt_test}");

    // label_next_task(split="train") finds nothing now.
    state.label_leases.write().await.clear();
    let (_, lt_none) = req(
        addr,
        "GET",
        "/api/label-tasks/next?model=m-train2&exercise_id=squat&split=train",
        None,
    )
    .await;
    assert!(lt_none["task"].is_null(), "train filter must not return video now in test: {lt_none}");

    // MCP label_next_task(split="test") returns current split in task JSON text.
    state.label_leases.write().await.clear();
    let (mc2, mcp_nt) = req(
        addr,
        "POST",
        "/mcp",
        Some(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "label_next_task", "arguments": {
                "model": "m-mcp-test", "exercise_id": "squat", "split": "test", "include_images": false
            }}
        })),
    )
    .await;
    assert_eq!(mc2, 200);
    let mcp_nt_text = mcp_nt["result"]["content"][0]["text"].as_str().unwrap();
    let mcp_nt_json: serde_json::Value = serde_json::from_str(mcp_nt_text).unwrap();
    assert_eq!(mcp_nt_json["task"]["split"], json!("test"), "MCP label_next_task split mismatch: {mcp_nt_json}");

    // reps_list split filter and returned split both use current project_index split.
    let (rc_test, reps_test) = req(addr, "GET", "/api/reps?split=test", None).await;
    assert_eq!(rc_test, 200);
    let rt_arr = reps_test.as_array().cloned().unwrap_or_default();
    assert_eq!(rt_arr.len(), 1, "{reps_test}");
    assert_eq!(rt_arr[0]["split"], json!("test"));
    let (rc_train, reps_train) = req(addr, "GET", "/api/reps?split=train", None).await;
    assert_eq!(rc_train, 200);
    assert!(reps_train.as_array().is_none_or(|a| a.is_empty()), "{reps_train}");

    server.abort();
    let _ = fs::remove_dir_all(&work);
}

// ============================================================================
// ADR-038 E2E integration test (Training sessions, Experiment lines, lineage
// guards, and the 79-tool Streamable HTTP `/mcp` surface).
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adr038_sessions_lines_lineage_and_combine_e2e() {
    use motions_core::{CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, Split};
    use motions_inference::write_dot_table;
    use motions_workbench::state::{
        LabelStatus, ModelEntry, RepLabel, StorageOrigin, TrainingRunEntry, TrainingRunMetrics,
        VideoEntry,
    };
    use motions_workbench::{RunPromotionStatus, TrainingSessionStatus};

    let work = std::env::temp_dir().join(format!(
        "motions_adr038_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    assert_eq!(state.session_id, "session_0001");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // ADR-038-adapted http+MCP helpers (s23_http cannot DELETE, and this test
    // is long-lived above the s23 helpers without disturbing them).
    async fn req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let path = path.to_string();
        let method = method.to_string();
        let body = body.cloned();
        tokio::task::spawn_blocking(move || {
            let agent = ureq::Agent::new_with_config(
                ureq::Agent::config_builder().http_status_as_error(false).build(),
            );
            let url = format!("http://{addr}{path}");
            let payload = body.map(|b| b.to_string()).unwrap_or_else(|| "{}".to_string());
            let mut resp = match method.as_str() {
                "GET" => agent.get(&url).header("Content-Type", "application/json").call(),
                "POST" => agent.post(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                "PUT" => agent.put(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                "PATCH" => agent.patch(&url).header("Content-Type", "application/json").send(payload.as_bytes()),
                "DELETE" => agent.delete(&url).header("Content-Type", "application/json").call(),
                other => panic!("unsupported test method {other}"),
            }
            .unwrap_or_else(|e| panic!("request {method} {url} failed: {e}"));
            let code = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            (code, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
        })
        .await
        .unwrap()
    }

    async fn mcp(
        addr: std::net::SocketAddr,
        id: i64,
        name: &str,
        args: serde_json::Value,
    ) -> serde_json::Value {
        let (code, resp) = req(
            addr,
            "POST",
            "/mcp",
            Some(&json!({
                "jsonrpc": "2.0", "id": id, "method": "tools/call",
                "params": { "name": name, "arguments": args }
            })),
        )
        .await;
        assert_eq!(code, 200, "MCP HTTP status {code} for {name}: {resp}");
        resp["result"].clone()
    }

    fn mcp_json(res: &serde_json::Value) -> serde_json::Value {
        let txt = res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("MCP result missing text content: {res}"));
        serde_json::from_str(txt).unwrap_or_else(|e| panic!("MCP text not JSON ({e}): {txt}"))
    }

    // Seed a minimal trainable project so /api/jobs/train pre-flight reaches
    // the ADR-038 lineage guards: person-disjoint train/val/test videos with
    // existing dot tables, accepted labels in train and test, and an active
    // registered pose model whose SHA matches every contributing dot table.
    let pose_path = work.join("adr038_pose.onnx");
    std::fs::write(&pose_path, b"adr038 synthetic pose model bytes").unwrap();
    let pose_sha = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(std::fs::read(&pose_path).unwrap()))
    };
    let kp = Keypoint { x: 80.0, y: 60.0, score: 0.9 };
    let make_dot = |path: &std::path::Path, video_id: &str, person_id: &str| {
        let frames: Vec<DotTableFrame> = (0..5)
            .map(|i| DotTableFrame {
                frame_index: i as u64,
                timestamp_ms: i as u64 * 100,
                person_bbox: None,
                keypoints: vec![kp; 17],
            })
            .collect();
        let table = DotTable {
            header: DotTableHeader {
                video_id: video_id.to_string(),
                person_id: person_id.to_string(),
                source_fps: 10.0,
                width: 160,
                height: 120,
                duration_ms: 500,
                skeleton_id: motions_core::SkeletonId::Coco17,
                joint_names: motions_core::SkeletonId::Coco17
                    .joint_names()
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                coordinate_space: CoordinateSpace::Pixels,
                pose_model_id: "adr038_pose".to_string(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: pose_sha.clone(),
                detector_model_id: None,
                detector_model_sha256: None,
                source_joint_map: None,
                source_landmarks_sha256: None,
                source_video_sha256: None,
                extraction_config_fingerprint: None,
            },
            frames,
        };
        write_dot_table(path, &table).unwrap();
    };
    {
        let dots_dir = data_dir.join("dots");
        std::fs::create_dir_all(&dots_dir).unwrap();
        let mk_video = |video_id: &str, person_id: &str, split: Split| VideoEntry {
            video_id: video_id.to_string(),
            filename: format!("{video_id}.mp4"),
            local_path: data_dir.join(format!("videos/{video_id}.mp4")).display().to_string(),
            person_id: person_id.to_string(),
            exercise_id: "squat".to_string(),
            split,
            is_reference: false,
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 500,
            dot_table_path: Some(dots_dir.join(format!("{video_id}.json")).display().to_string()),
            imported_at_ms: 1_700_000_000_000,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: None,
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        };
        let mut idx = state.index.write().await;
        idx.videos = vec![
            mk_video("vid_train", "person_train", Split::Train),
            mk_video("vid_val", "person_val", Split::Val),
            mk_video("vid_test", "person_test", Split::Test),
        ];
        idx.labels = vec![
            RepLabel {
                label_id: "label_train".to_string(),
                video_id: "vid_train".to_string(),
                person_id: "person_train".to_string(),
                exercise_id: "squat".to_string(),
                start_ms: 0,
                end_ms: 400,
                quality: "good".to_string(),
                fault_joints: Vec::new(),
                notes: "adr038 fixture".to_string(),
                created_at_ms: 1_700_000_000_000,
                rep_id: None,
                status: LabelStatus::Accepted,
                ..Default::default()
            },
            RepLabel {
                label_id: "label_val".to_string(),
                video_id: "vid_val".to_string(),
                person_id: "person_val".to_string(),
                exercise_id: "squat".to_string(),
                start_ms: 0,
                end_ms: 400,
                quality: "good".to_string(),
                fault_joints: Vec::new(),
                notes: "adr038 fixture".to_string(),
                created_at_ms: 1_700_000_000_000,
                rep_id: None,
                status: LabelStatus::Accepted,
                ..Default::default()
            },
            RepLabel {
                label_id: "label_test".to_string(),
                video_id: "vid_test".to_string(),
                person_id: "person_test".to_string(),
                exercise_id: "squat".to_string(),
                start_ms: 0,
                end_ms: 400,
                quality: "good".to_string(),
                fault_joints: Vec::new(),
                notes: "adr038 fixture".to_string(),
                created_at_ms: 1_700_000_000_000,
                rep_id: None,
                status: LabelStatus::Accepted,
                ..Default::default()
            },
        ];
        idx.models = vec![ModelEntry {
            model_id: "adr038_pose".to_string(),
            name: "ADR-038 Test Pose".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: motions_core::SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(pose_path.display().to_string()),
            sha256: Some(pose_sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: motions_inference::OneStageFormat::SimpleKeypoints,
            joint_map: None,
            source_keypoint_count: None,
            notes: "adr038 e2e fixture".to_string(),
        }];
        idx.active_pose_model_id = Some("adr038_pose".to_string());
        idx.test_split_locked = false;
        idx.runs = vec![TrainingRunEntry {
            run_id: "run_0001".to_string(),
            created_at_ms: 1_700_000_000_000,
            epochs: 1,
            selected_model: "supervised_tcn".to_string(),
            metrics: TrainingRunMetrics {
                phase_accuracy: 0.8,
                rep_count_mae: 0.2,
                quality_f1: 0.7,
                fault_f1: 0.6,
                combined_score: 2.1,
                val_combined_score: Some(2.0),
            },
            videos_total: 3,
            train_videos: 1,
            test_videos: 1,
            unique_people: 3,
            labels_used: 3,
            pose_model_id: "adr038_pose".to_string(),
            git_commit: None,
            run_dir: data_dir.join("runs/run_0001").display().to_string(),
            bundle_dir: data_dir.join("runs/run_0001/bundle").display().to_string(),
            status: RunPromotionStatus::KeptAsArchive,
            promotion_note: "adr038 fixture".to_string(),
            method: "builtin".to_string(),
            session_id: Some("session_0001".to_string()),
            line_id: "line_0001".to_string(),
            ..Default::default()
        }];
        idx.save_atomic(&state.index_path).unwrap();
    }
    for (vid, person) in [
        ("vid_train", "person_train"),
        ("vid_val", "person_val"),
        ("vid_test", "person_test"),
    ] {
        make_dot(&data_dir.join("dots").join(format!("{vid}.json")), vid, person);
    }
    // Untouched-val guard input: the seeded parent has no run-report
    // train-person evidence, so inherited people are empty and the val
    // person passes; bundle manifest carries the current pose SHA etc.
    {
        let bundle_dir = data_dir.join("runs/run_0001/bundle");
        std::fs::create_dir_all(&bundle_dir).unwrap();
        std::fs::write(
            bundle_dir.join("manifest.json"),
            json!({
                "bundle_version": "0.1.0",
                "bridge_version": motions_core::BRIDGE_VERSION,
                "skeleton_id": "coco17",
                "pose_model_sha256": pose_sha,
                "output_spec": {"output_spec_version": 1},
                "models": {"judging": {"path": "movement_encoder.onnx"}}
            })
            .to_string(),
        )
        .unwrap();
    }

    // 1. GET /api/health exposes the connected session + Main line facts.
    let (code, health) = req(addr, "GET", "/api/health", None).await;
    assert_eq!(code, 200, "{health}");
    assert_eq!(health["session_id"], json!("session_0001"), "{health}");
    assert!(health["session_title"].as_str().is_some_and(|s| !s.is_empty()), "{health}");
    assert!(health["shared_models_dir"].as_str().is_some_and(|s| !s.is_empty()), "{health}");
    assert!(health["catalog_root"].as_str().is_some_and(|s| !s.is_empty()), "{health}");
    assert!(
        health["experiment_lines_count"].as_u64().is_some_and(|n| n >= 1),
        "{health}"
    );

    // 2. POST /api/training-sessions creates a genuinely empty session_0002
    //    without switching the connected session_0001.
    let (code, created) = req(addr, "POST", "/api/training-sessions", Some(&json!({"title": "Fresh Pilates"}))).await;
    assert_eq!(code, 201, "{created}");
    assert_eq!(created["session"]["session_id"], json!("session_0002"), "{created}");
    assert_eq!(created["session"]["title"], json!("Fresh Pilates"), "{created}");
    assert!(created["open_instructions"].is_object(), "{created}");
    assert_eq!(
        created["open_instructions"]["session_id"],
        json!("session_0002"),
        "{created}"
    );
    let (_, sessions) = req(addr, "GET", "/api/training-sessions", None).await;
    assert_eq!(sessions["connected_session_id"], json!("session_0001"), "{sessions}");
    let s2 = sessions["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["session_id"] == json!("session_0002"))
        .expect("session_0002 listed")
        .clone();
    assert_eq!(s2["is_empty"], json!(true), "{s2}");
    assert_eq!(s2["videos_total"], json!(0), "{s2}");
    assert_eq!(s2["labels_total"], json!(0), "{s2}");
    assert_eq!(s2["completed_runs"], json!(0), "{s2}");
    assert_eq!(s2["test_split_locked"], json!(false), "{s2}");
    assert_eq!(s2["is_connected"], json!(false), "{s2}");

    // 3. Session context (11 ADR-038 keys), PATCH rename + archive/restore,
    //    and open-info safe_to_switch_away.
    let (code, ctx1) = req(addr, "GET", "/api/training-sessions/session_0001/context", None).await;
    assert_eq!(code, 200, "{ctx1}");
    let ctx1_keys: std::collections::BTreeSet<&str> = ctx1.as_object().unwrap().keys().map(String::as_str).collect();
    let expected_session_keys: std::collections::BTreeSet<&str> = [
        "training_session",
        "catalog",
        "steps",
        "data_counts",
        "split_lock",
        "test_budget",
        "experiment_lines",
        "runs",
        "jobs",
        "champion",
        "suggested_tools",
    ]
    .into_iter()
    .collect();
    assert_eq!(ctx1_keys, expected_session_keys, "{ctx1}");
    assert_eq!(ctx1["training_session"]["session_id"], json!("session_0001"), "{ctx1}");

    let (code, renamed) = req(addr, "PATCH", "/api/training-sessions/session_0002", Some(&json!({"title": "Pilates Renamed"}))).await;
    assert_eq!(code, 200, "{renamed}");
    assert_eq!(renamed["session"]["title"], json!("Pilates Renamed"), "{renamed}");
    let (code, archived) = req(addr, "PATCH", "/api/training-sessions/session_0002", Some(&json!({"status": "archived"}))).await;
    assert_eq!(code, 200, "{archived}");
    assert_eq!(archived["session"]["status"], json!(TrainingSessionStatus::Archived.as_str()), "{archived}");
    let (code, restored) = req(addr, "PATCH", "/api/training-sessions/session_0002", Some(&json!({"status": "active"}))).await;
    assert_eq!(code, 200, "{restored}");
    assert_eq!(restored["session"]["status"], json!(TrainingSessionStatus::Active.as_str()), "{restored}");

    let (code, open_info) = req(addr, "POST", "/api/training-sessions/session_0002/open-info", Some(&json!({}))).await;
    assert_eq!(code, 200, "{open_info}");
    assert_eq!(open_info["safe_to_switch_away"], json!(true), "{open_info}");
    assert_eq!(
        open_info["open_instructions"]["safe_to_switch_away"],
        json!(true),
        "{open_info}"
    );
    let (code, open_current) = req(addr, "POST", "/api/training-sessions/session_0001/open", Some(&json!({}))).await;
    assert_eq!(code, 200, "{open_current}");
    assert_eq!(open_current["current"], json!(true), "{open_current}");
    assert_eq!(open_current["started"], json!(false), "{open_current}");

    // 4. Experiment lines: Main exists, blank create, wrong-session parent
    //    rejection, PATCH brief/outcome, decision append, 9-key context,
    //    and the two DELETE guards.
    let (code, lines) = req(addr, "GET", "/api/experiment-lines", None).await;
    assert_eq!(code, 200, "{lines}");
    let main_line = lines["lines"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["line_id"] == json!("line_0001"))
        .expect("line_0001 Main listed")
        .clone();
    assert_eq!(main_line["title"], json!("Main"), "{lines}");
    assert_eq!(main_line["session_id"], json!("session_0001"), "{lines}");

    let (code, blank) = req(addr, "POST", "/api/experiment-lines", Some(&json!({"title": "Branch B"}))).await;
    assert_eq!(code, 201, "{blank}");
    assert_eq!(blank["line"]["line_id"], json!("line_0002"), "{blank}");
    assert_eq!(blank["line"]["title"], json!("Branch B"), "{blank}");
    assert_eq!(blank["line"]["base_run_ids"], json!([]), "{blank}");
    assert_eq!(blank["line"]["session_id"], json!("session_0001"), "{blank}");

    let (code, wrong_parent) = req(addr, "POST", "/api/experiment-lines", Some(&json!({
        "title": "Cross Session",
        "base_run_ids": ["session_0002:run_0001"]
    }))).await;
    assert_eq!(code, 400, "{wrong_parent}");
    assert_eq!(wrong_parent["reason_code"], json!("wrong_session_parent"), "{wrong_parent}");

    let (code, patched) = req(addr, "PATCH", "/api/experiment-lines/line_0002", Some(&json!({
        "working_brief": "Branch B brief summary",
        "next_action": "Run val evaluation",
        "goal": "Beat champion on val",
        "outcome": "inconclusive"
    }))).await;
    assert_eq!(code, 200, "{patched}");
    assert_eq!(patched["line"]["working_brief"]["summary"], json!("Branch B brief summary"), "{patched}");
    assert_eq!(patched["line"]["working_brief"]["next_action"], json!("Run val evaluation"), "{patched}");
    assert_eq!(patched["line"]["goal"], json!("Beat champion on val"), "{patched}");
    assert_eq!(patched["line"]["outcome"], json!("inconclusive"), "{patched}");
    // Lineage stays immutable through PATCH.
    assert_eq!(patched["line"]["base_run_ids"], json!([]), "{patched}");

    let (code, decision) = req(addr, "POST", "/api/experiment-lines/line_0002/decisions", Some(&json!({
        "rationale": "Keep branch pinned to val evidence",
        "evidence_run_ids": ["run_0001"],
        "strategy": "from_scratch"
    }))).await;
    assert_eq!(code, 200, "{decision}");
    assert_eq!(decision["decision"]["rationale"], json!("Keep branch pinned to val evidence"), "{decision}");
    assert_eq!(decision["decision"]["evidence_run_ids"], json!(["run_0001"]), "{decision}");

    let (code, line_ctx) = req(addr, "GET", "/api/experiment-lines/line_0002/context", None).await;
    assert_eq!(code, 200, "{line_ctx}");
    let line_ctx_keys: std::collections::BTreeSet<&str> = line_ctx.as_object().unwrap().keys().map(String::as_str).collect();
    let expected_line_keys: std::collections::BTreeSet<&str> = [
        "training_session",
        "experiment_line",
        "starting_point",
        "working_brief",
        "lineage",
        "evidence",
        "constraints",
        "recent_decisions",
        "suggested_tools",
    ]
    .into_iter()
    .collect();
    assert_eq!(line_ctx_keys, expected_line_keys, "{line_ctx}");
    assert_eq!(line_ctx["experiment_line"]["line_id"], json!("line_0002"), "{line_ctx}");
    assert_eq!(line_ctx["working_brief"]["summary"], json!("Branch B brief summary"), "{line_ctx}");
    assert_eq!(line_ctx["recent_decisions"].as_array().unwrap().len(), 1, "{line_ctx}");
    assert_eq!(
        line_ctx["recent_decisions"][0]["rationale"],
        json!("Keep branch pinned to val evidence"),
        "{line_ctx}"
    );

    let (code, del_main) = req(addr, "DELETE", "/api/experiment-lines/line_0001", None).await;
    assert_eq!(code, 409, "{del_main}");
    assert_eq!(del_main["reason_code"], json!("cannot_delete_main_line"), "{del_main}");
    let (code, del_line) = req(addr, "DELETE", "/api/experiment-lines/line_0002", None).await;
    assert_eq!(code, 200, "{del_line}");
    assert_eq!(del_line["deleted"]["line_id"], json!("line_0002"), "{del_line}");
    let (code, lines_after) = req(addr, "GET", "/api/experiment-lines", None).await;
    assert_eq!(code, 200);
    assert!(
        !lines_after["lines"].as_array().unwrap().iter().any(|l| l["line_id"] == json!("line_0002")),
        "line_0002 must be deleted: {lines_after}"
    );

    // 5. Lineage cardinalities, unknown-parent classification, and zero
    //    test-budget consumption (test split stays unlocked, budget stays 0).
    //    NOTE: on /api/jobs/train the ADR-038 lineage guards run after the
    //    data/split/pose pre-flight, so a trainable fixture is required here.
    let (code, cont_zero) = req(addr, "POST", "/api/jobs/train", Some(&json!({
        "strategy": "continue",
        "parent_run_ids": []
    }))).await;
    assert_eq!(code, 400, "{cont_zero}");
    assert_eq!(cont_zero["reason_code"], json!("invalid_parent_cardinality"), "{cont_zero}");

    let (code, ens_one) = req(addr, "POST", "/api/jobs/combine-runs", Some(&json!({
        "strategy": "ensemble",
        "parent_run_ids": ["run_0001"]
    }))).await;
    assert_eq!(code, 400, "{ens_one}");
    assert_eq!(ens_one["reason_code"], json!("invalid_parent_cardinality"), "{ens_one}");

    let (code, distill_unknown) = req(addr, "POST", "/api/jobs/combine-runs", Some(&json!({
        "strategy": "distill",
        "parent_run_ids": ["run_does_not_exist_adr038"]
    }))).await;
    assert_eq!(code, 400, "{distill_unknown}");
    assert_eq!(distill_unknown["reason_code"], json!("unknown_parent_run"), "{distill_unknown}");
    assert_ne!(distill_unknown["reason_code"], json!("invalid_parent_cardinality"), "{distill_unknown}");

    {
        let idx = state.index.read().await;
        assert!(!idx.test_split_locked, "lineage refusals must not lock the test split");
        assert!(idx.test_eval_counts.values().all(|&n| n == 0), "lineage refusals use zero test budget");
    }
    let (code, pipe) = req(addr, "GET", "/api/pipeline/status?line_id=line_0001", None).await;
    assert_eq!(code, 200, "{pipe}");
    assert_eq!(pipe["test_budget"]["used"], json!(0), "{pipe}");
    assert_eq!(pipe["session_id"], json!("session_0001"), "{pipe}");
    assert_eq!(pipe["line_id"], json!("line_0001"), "{pipe}");
    assert_eq!(pipe["experiment_line"]["line_id"], json!("line_0001"), "{pipe}");
    assert_eq!(pipe["experiment_line"]["title"], json!("Main"), "{pipe}");

    // 7. Streamable HTTP /mcp: 80 tools, ADR-038 tools present, and JSON
    //    context resources for the connected session + Main line.
    let (code, tools_resp) = req(addr, "POST", "/mcp", Some(&json!({
        "jsonrpc": "2.0", "id": 100, "method": "tools/list"
    }))).await;
    assert_eq!(code, 200, "{tools_resp}");
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 80, "ADR-038 must expose exactly 80 MCP tools");
    for name in [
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
        assert!(tools.iter().any(|t| t["name"] == json!(name)), "{name} missing from tools/list");
    }

    // MCP mirrors of the HTTP session/line surface (same server, 80 tools).
    let mcp_sessions = mcp(addr, 101, "training_sessions_list", json!({})).await;
    assert_eq!(mcp_sessions["isError"], json!(false), "{mcp_sessions}");
    assert_eq!(mcp_json(&mcp_sessions)["connected_session_id"], json!("session_0001"));
    let mcp_sess_ctx = mcp(addr, 102, "training_sessions_get", json!({"session_id": "session_0001"})).await;
    assert_eq!(mcp_sess_ctx["isError"], json!(false), "{mcp_sess_ctx}");
    assert_eq!(mcp_json(&mcp_sess_ctx)["training_session"]["session_id"], json!("session_0001"));
    let mcp_lines = mcp(addr, 103, "experiment_lines_list", json!({})).await;
    assert_eq!(mcp_lines["isError"], json!(false), "{mcp_lines}");
    assert!(mcp_json(&mcp_lines)["lines"].as_array().unwrap().iter().any(|l| l["line_id"] == json!("line_0001")));
    let mcp_line_ctx = mcp(addr, 104, "experiment_lines_get", json!({"line_id": "line_0001"})).await;
    assert_eq!(mcp_line_ctx["isError"], json!(false), "{mcp_line_ctx}");
    assert_eq!(mcp_json(&mcp_line_ctx)["experiment_line"]["line_id"], json!("line_0001"));
    let mcp_line_created = mcp(addr, 105, "experiment_lines_create", json!({"title": "MCP temp line"})).await;
    assert_eq!(mcp_line_created["isError"], json!(false), "{mcp_line_created}");
    let temp_line_id = mcp_json(&mcp_line_created)["line"]["line_id"].as_str().expect("created line id").to_string();
    let mcp_line_deleted = mcp(addr, 106, "experiment_lines_delete", json!({"line_id": temp_line_id})).await;
    assert_eq!(mcp_line_deleted["isError"], json!(false), "{mcp_line_deleted}");
    assert_eq!(mcp_json(&mcp_line_deleted)["deleted"]["line_id"], json!(temp_line_id));
    let mcp_delete_main = mcp(addr, 107, "experiment_lines_delete", json!({"line_id": "line_0001"})).await;
    assert_eq!(mcp_delete_main["isError"], json!(true), "{mcp_delete_main}");

    for (id, uri, must_contain) in [
        (110i64, "motions://training-sessions/session_0001/context", "session_0001"),
        (111i64, "motions://training-sessions/session_0001/lines/line_0001/context", "line_0001"),
    ] {
        let (code, read_resp) = req(addr, "POST", "/mcp", Some(&json!({
            "jsonrpc": "2.0", "id": id, "method": "resources/read",
            "params": { "uri": uri }
        }))).await;
        assert_eq!(code, 200, "{uri}: {read_resp}");
        assert!(read_resp["error"].is_null(), "{uri}: {read_resp}");
        let contents = read_resp["result"]["contents"].as_array().expect("contents array");
        assert_eq!(contents.len(), 1, "{uri}: {read_resp}");
        assert_eq!(contents[0]["uri"], json!(uri), "{read_resp}");
        assert_eq!(contents[0]["mimeType"], json!("application/json"), "{read_resp}");
        let text = contents[0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).expect("resource text is JSON");
        assert!(parsed.is_object(), "{uri} context must be a JSON object: {parsed}");
        assert!(text.contains(must_contain), "{uri} context must mention {must_contain}: {text}");
    }

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_model_registry_dedupes_local_registration_and_new_session_discovers_without_active() {
    use sha2::{Digest, Sha256};

    let work = s23_work_dir("shared_models_it");
    let fake_root = s23_fake_root(&work);
    let catalog = work.join("catalog");
    let data_dir2_parent = catalog.join("sessions");
    let state1 = AppState::new(
        fake_root.clone(),
        catalog.clone(),
        repo_root().join("ui"),
        work.join("bundle1"),
    )
    .unwrap();
    let shared_models = state1.shared_models_dir.clone();
    assert_eq!(shared_models, catalog.join("models"));
    let app = build_router(state1.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state1.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let source = work.join("local_pose.onnx");
    let bytes = b"synthetic shared-registry pose model weights";
    std::fs::write(&source, bytes).unwrap();
    let sha = format!("{:x}", Sha256::digest(bytes));
    let expected_blob = shared_models.join("blobs").join(format!("{sha}.onnx"));
    let anchors_map = json!({
        "left_shoulder": 0,
        "right_shoulder": 1,
        "left_hip": 2,
        "right_hip": 3
    });

    let (code, reg_a) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "local_alias_a",
            "name": "Local Alias A",
            "local_path": source.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Apache-2.0",
            "commercial_ok": true,
            "input_size": [1, 128, 128, 3],
            "output_format": "move_net17",
            "joint_map": anchors_map,
            "source_keypoint_count": 4
        })),
    )
    .await;
    assert_eq!(code, 201, "register alias A failed: {reg_a}");
    assert_eq!(
        reg_a["local_path"],
        json!(expected_blob.display().to_string()),
        "local registration must point at content-addressed shared blob: {reg_a}"
    );
    assert_eq!(reg_a["sha256"], json!(sha));

    let (code, reg_b) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "local_alias_b",
            "name": "Local Alias B",
            "local_path": source.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Apache-2.0",
            "commercial_ok": false,
            "input_size": [1, 256, 256, 3],
            "output_format": "simple_keypoints"
        })),
    )
    .await;
    assert_eq!(code, 201, "register alias B failed: {reg_b}");
    assert_eq!(
        reg_b["local_path"],
        json!(expected_blob.display().to_string())
    );
    assert_eq!(reg_b["sha256"], json!(sha));

    assert_eq!(std::fs::read(&expected_blob).unwrap(), bytes);
    assert!(source.is_file(), "original local model file must be preserved");
    let blob_count = std::fs::read_dir(shared_models.join("blobs"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("onnx"))
        .count();
    assert_eq!(blob_count, 1, "identical weights registered twice must share one blob");

    {
        let idx = state1.index.read().await;
        assert_eq!(idx.models.len(), 2, "both aliases stay separate entries");
        let a = idx.models.iter().find(|m| m.model_id == "local_alias_a").unwrap();
        let b = idx.models.iter().find(|m| m.model_id == "local_alias_b").unwrap();
        assert_eq!(a.name, "Local Alias A");
        assert_eq!(a.output_format, motions_inference::OneStageFormat::MoveNet17);
        assert_eq!(
            a.joint_map,
            Some(
                anchors_map
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_u64().unwrap() as usize))
                    .collect()
            )
        );
        assert_eq!(a.source_keypoint_count, Some(4));
        assert_eq!(b.name, "Local Alias B");
        assert_eq!(b.output_format, motions_inference::OneStageFormat::SimpleKeypoints);
        assert_eq!(b.joint_map, None);
        assert!(!b.commercial_ok);
        assert_eq!(idx.active_pose_model_id.as_deref(), Some("local_alias_b"));
    }

    // Create a genuinely empty second session, then open it with AppState::new.
    let (code, created) = s23_http(
        addr,
        "POST",
        "/api/training-sessions",
        Some(&json!({ "title": "Second Shared Session" })),
    )
    .await;
    assert_eq!(code, 201, "create session 2 failed: {created}");
    assert_eq!(created["session"]["session_id"], json!("session_0002"));
    let data_dir2 = PathBuf::from(created["session"]["data_dir"].as_str().unwrap());
    assert!(data_dir2.starts_with(&data_dir2_parent));
    let session2_file_text = std::fs::read_to_string(data_dir2.join("project_index.json")).unwrap();
    let session2_file_index: motions_workbench::ProjectIndex =
        serde_json::from_str(&session2_file_text).unwrap();
    assert!(session2_file_index.models.is_empty());
    assert_eq!(
        session2_file_index.benchmark_report_path,
        motions_workbench::state::session_benchmark_report_path(&data_dir2)
            .display()
            .to_string()
    );

    let state2 = AppState::new(
        fake_root.clone(),
        data_dir2.clone(),
        repo_root().join("ui"),
        work.join("bundle2"),
    )
    .unwrap();
    assert_eq!(state2.shared_models_dir, shared_models);
    {
        let idx2 = state2.index.read().await;
        assert!(
            idx2.active_pose_model_id.is_none(),
            "new session must not inherit active_pose_model_id"
        );
        assert!(
            !idx2.step_updated_at_ms.contains_key("seeing_model"),
            "new session must not mark Step 1 chosen/updated"
        );
        let a = idx2
            .models
            .iter()
            .find(|m| m.model_id == "local_alias_a")
            .expect("alias_a discovered from shared registry");
        let b = idx2
            .models
            .iter()
            .find(|m| m.model_id == "local_alias_b")
            .expect("alias_b discovered from shared registry");
        assert_eq!(a.local_path.as_deref(), Some(expected_blob.to_str().unwrap()));
        assert_eq!(b.local_path.as_deref(), Some(expected_blob.to_str().unwrap()));
        assert_eq!(a.name, "Local Alias A");
        assert_eq!(a.output_format, motions_inference::OneStageFormat::MoveNet17);
        assert_eq!(a.source_keypoint_count, Some(4));
        assert!(a.joint_map.is_some());
        assert_eq!(b.name, "Local Alias B");
        assert_eq!(b.output_format, motions_inference::OneStageFormat::SimpleKeypoints);
        assert_eq!(b.joint_map, None);
        let pipeline = motions_workbench::compute_pipeline_status(&idx2, false, false, 0);
        assert!(
            !pipeline.steps[0].done,
            "available binaries must not mark seeing_model done: {pipeline:?}"
        );
        assert_eq!(pipeline.next_action.unwrap().step_id, "seeing_model");
    }
    assert_eq!(
        std::fs::read_dir(shared_models.join("blobs"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("onnx"))
            .count(),
        1,
        "second session must not create duplicate blobs"
    );
    let session2_models_dir = data_dir2.join("models");
    if let Ok(entries) = std::fs::read_dir(&session2_models_dir) {
        assert!(
            entries
                .filter_map(|e| e.ok())
                .all(|e| e.path().extension().and_then(|s| s.to_str()) != Some("onnx")),
            "second session must not copy ONNX bytes into its local models dir"
        );
    }

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_model_metadata_conflict_rejects_same_id_different_sha_without_overwriting_state() {
    use sha2::{Digest, Sha256};

    let work = s23_work_dir("shared_model_conflict_it");
    let fake_root = s23_fake_root(&work);
    let catalog = work.join("catalog");
    let state = AppState::new(
        fake_root,
        catalog.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let shared_models = state.shared_models_dir.clone();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let source_a = work.join("conflict_a.onnx");
    let bytes_a = b"synthetic shared conflict weights A";
    std::fs::write(&source_a, bytes_a).unwrap();
    let sha_a = format!("{:x}", Sha256::digest(bytes_a));
    let expected_blob_a = shared_models.join("blobs").join(format!("{sha_a}.onnx"));

    let (code, reg_a) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "conflict_alias",
            "name": "Conflict Alias",
            "local_path": source_a.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Apache-2.0",
            "commercial_ok": true,
            "input_size": [1, 192, 192, 3],
            "output_format": "simple_keypoints"
        })),
    )
    .await;
    assert_eq!(code, 201, "initial register failed: {reg_a}");
    assert_eq!(reg_a["sha256"], json!(sha_a));
    assert_eq!(
        reg_a["local_path"],
        json!(expected_blob_a.display().to_string())
    );

    let source_b = work.join("conflict_b.onnx");
    let bytes_b = b"different bytes for the same model_id";
    std::fs::write(&source_b, bytes_b).unwrap();
    let sha_b = format!("{:x}", Sha256::digest(bytes_b));
    assert_ne!(sha_a, sha_b);

    let (code, conflict) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "conflict_alias",
            "name": "Conflict Alias",
            "local_path": source_b.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Apache-2.0",
            "commercial_ok": true,
            "input_size": [1, 192, 192, 3],
            "output_format": "simple_keypoints"
        })),
    )
    .await;
    assert_eq!(
        code, 409,
        "same-ID/different-SHA registration must be a CONFLICT, not a 500: {conflict}"
    );
    let err_text = conflict["error"].as_str().unwrap_or_default();
    assert!(
        err_text.contains("shared model metadata conflict"),
        "conflict error must surface clearly: {conflict}"
    );
    assert!(
        err_text.contains(&sha_a) && err_text.contains(&sha_b),
        "conflict error should mention both SHAs: {conflict}"
    );

    // Same id/SHA but conflicting provenance metadata is also a 409 conflict.
    let (code, config_conflict) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "conflict_alias",
            "name": "Conflict Alias",
            "local_path": source_a.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Proprietary",
            "commercial_ok": false,
            "input_size": [1, 192, 192, 3],
            "output_format": "simple_keypoints"
        })),
    )
    .await;
    assert_eq!(
        code, 409,
        "same-ID/same-SHA metadata conflict must be a CONFLICT: {config_conflict}"
    );
    assert!(
        config_conflict["error"]
            .as_str()
            .unwrap_or_default()
            .contains("shared model metadata conflict"),
        "config conflict error must surface clearly: {config_conflict}"
    );

    // Existing index entry and metadata remain pinned to the original SHA.
    {
        let idx = state.index.read().await;
        let entries: Vec<_> = idx
            .models
            .iter()
            .filter(|m| m.model_id == "conflict_alias")
            .collect();
        assert_eq!(entries.len(), 1, "conflicting registration must not add an entry");
        assert_eq!(entries[0].sha256.as_deref(), Some(sha_a.as_str()));
        assert_eq!(
            entries[0].local_path.as_deref(),
            Some(expected_blob_a.to_str().unwrap())
        );
        assert_eq!(idx.active_pose_model_id.as_deref(), Some("conflict_alias"));
    }
    let discovered = motions_workbench::sessions::discover_shared_models(&shared_models);
    let discovered_conflicts: Vec<_> = discovered
        .iter()
        .filter(|m| m.model_id == "conflict_alias")
        .collect();
    assert_eq!(discovered_conflicts.len(), 1);
    assert_eq!(discovered_conflicts[0].sha256.as_deref(), Some(sha_a.as_str()));

    let (code, models_resp) = s23_http(addr, "GET", "/api/models", None).await;
    assert_eq!(code, 200, "{models_resp}");
    let listed = models_resp.as_array().expect("models array");
    let listed_conflicts: Vec<_> = listed
        .iter()
        .filter(|m| m["model_id"] == json!("conflict_alias"))
        .collect();
    assert_eq!(listed_conflicts.len(), 1);
    assert_eq!(listed_conflicts[0]["sha256"], json!(sha_a));

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn official_downloadable_same_sha_local_registration_returns_created_when_cached() {
    use sha2::{Digest, Sha256};

    let spec = motions_workbench::state::downloadable_seeing_models()
        .into_iter()
        .find(|m| m.model_id == "movenet_lightning")
        .expect("official movenet_lightning spec");
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("MOTIONS_TEST_OFFICIAL_MOVENET_LIGHTNING") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        candidates.push(
            PathBuf::from(xdg)
                .join("org.motions.lab")
                .join("models")
                .join("movenet_lightning.onnx"),
        );
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("org.motions.lab")
                .join("models")
                .join("movenet_lightning.onnx"),
        );
    }
    let Some(official_path) = candidates.into_iter().find(|p| p.is_file()) else {
        eprintln!(
            "skipping official same-SHA local registration test: no cached movenet_lightning.onnx"
        );
        return;
    };
    let actual_sha = {
        use std::io::Read as _;
        let mut file = std::fs::File::open(&official_path).expect("open cached official model");
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf).expect("read cached official model");
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        format!("{:x}", hasher.finalize())
    };
    if !actual_sha.eq_ignore_ascii_case(&spec.sha256) {
        eprintln!(
            "skipping official same-SHA local registration test: cached file SHA mismatch"
        );
        return;
    }

    let work = s23_work_dir("official_local_register_it");
    let fake_root = s23_fake_root(&work);
    let catalog = work.join("catalog");
    let state = AppState::new(
        fake_root,
        catalog.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let shared_models = state.shared_models_dir.clone();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (code, created) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": spec.model_id.clone(),
            "name": spec.name.clone(),
            "local_path": official_path.display().to_string(),
            "skeleton_id": "coco17",
            "licence": spec.licence.clone(),
            "commercial_ok": spec.commercial_ok,
            "input_size": spec.input_size.clone(),
            "output_format": "move_net17"
        })),
    )
    .await;
    assert_eq!(
        code, 201,
        "official same-SHA local registration must return 201 CREATED: {created}"
    );
    assert_eq!(created["model_id"], json!(spec.model_id));
    assert_eq!(created["sha256"], json!(actual_sha));
    let expected_blob = shared_models.join("blobs").join(format!("{actual_sha}.onnx"));
    assert_eq!(
        created["local_path"],
        json!(expected_blob.display().to_string())
    );
    assert!(expected_blob.is_file());
    {
        let idx = state.index.read().await;
        assert_eq!(
            idx.active_pose_model_id.as_deref(),
            Some(spec.model_id.as_str())
        );
        let entry = idx
            .models
            .iter()
            .find(|m| m.model_id == spec.model_id)
            .expect("official local model entry");
        assert_eq!(entry.sha256.as_deref(), Some(actual_sha.as_str()));
    }

    // Conflicting provenance for an official id is a 409 and leaves state unchanged.
    let (code, conflict) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": spec.model_id.clone(),
            "name": spec.name.clone(),
            "local_path": official_path.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Proprietary",
            "commercial_ok": false,
            "input_size": spec.input_size.clone(),
            "output_format": "move_net17"
        })),
    )
    .await;
    assert_eq!(
        code, 409,
        "official metadata conflict must be 409 CONFLICT: {conflict}"
    );
    assert!(
        conflict["error"].as_str().unwrap_or_default().contains("reserved"),
        "official conflict error must clearly name the conflict: {conflict}"
    );
    {
        let idx = state.index.read().await;
        let entries: Vec<_> = idx
            .models
            .iter()
            .filter(|m| m.model_id == spec.model_id)
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].sha256.as_deref(), Some(actual_sha.as_str()));
        assert_eq!(entries[0].licence, spec.licence);
        assert_eq!(
            idx.active_pose_model_id.as_deref(),
            Some(spec.model_id.as_str())
        );
    }

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn model_metadata_io_failure_stays_internal_server_error() {
    let work = s23_work_dir("model_metadata_io_it");
    let fake_root = s23_fake_root(&work);
    let catalog = work.join("catalog");
    let state = AppState::new(
        fake_root,
        catalog.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let shared_models = state.shared_models_dir.clone();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let source = work.join("io_fail.onnx");
    std::fs::write(&source, b"synthetic IO failure weights").unwrap();
    // Make metadata persistence fail with an IO error after blob ingest succeeds.
    std::fs::create_dir_all(&shared_models).unwrap();
    std::fs::write(shared_models.join("metadata"), b"not a directory").unwrap();

    let (code, body) = s23_http(
        addr,
        "POST",
        "/api/models/register",
        Some(&json!({
            "model_id": "io_fail_alias",
            "name": "IO Fail Alias",
            "local_path": source.display().to_string(),
            "skeleton_id": "coco17",
            "licence": "Apache-2.0",
            "commercial_ok": true,
            "input_size": [1, 192, 192, 3],
            "output_format": "simple_keypoints"
        })),
    )
    .await;
    assert_eq!(
        code, 500,
        "non-conflict metadata IO failure must remain 500: {body}"
    );
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("failed to record shared model metadata"),
        "IO failure body must surface metadata persistence error: {body}"
    );
    assert!(state.index.read().await.models.is_empty());

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extract_job_waits_for_fingerprint_lock_cancels_cleanly_and_reuses_published_cache() {
    use motions_core::{
        CoordinateSpace, DotTable, DotTableFrame, DotTableHeader, Keypoint, SkeletonId, Split,
    };
    use motions_inference::OneStageFormat;
    use motions_workbench::dot_cache::{
        DOT_EXTRACTION_CACHE_VERSION, ExtractionDecoderConfig, ExtractionFingerprintInputs,
        compute_extraction_fingerprint, dot_cache_lock_path, dot_cache_path,
        publish_cached_dot_table, stamp_table_provenance,
    };
    use motions_workbench::state::{ModelEntry, StorageOrigin, VideoEntry};

    let work = s23_work_dir("extract_lock_it");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root,
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Deliberately invalid media/ONNX bytes: only cache reuse paths may succeed.
    let source_path = work.join("shared_source.mp4");
    std::fs::write(&source_path, b"api integration shared source bytes").unwrap();
    let model_path = work.join("fake_pose.onnx");
    std::fs::write(&model_path, b"api integration invalid onnx bytes").unwrap();
    let source_sha = motions_inference::sha256_file(&source_path).unwrap();
    let model_sha = motions_inference::sha256_file(&model_path).unwrap();
    let model_id = "lock_pose".to_string();
    let tracker_cfg = state.index.read().await.settings.tracker;
    {
        let mut idx = state.index.write().await;
        idx.models.push(ModelEntry {
            model_id: model_id.clone(),
            name: "Lock Pose".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(model_path.display().to_string()),
            sha256: Some(model_sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: OneStageFormat::MoveNet17,
            joint_map: None,
            source_keypoint_count: None,
            notes: "lock integration fixture".to_string(),
        });
        idx.active_pose_model_id = Some(model_id.clone());
        idx.videos.push(VideoEntry {
            video_id: "vid_lock".to_string(),
            filename: "vid_lock.mp4".to_string(),
            local_path: source_path.display().to_string(),
            person_id: "person_lock".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 1000,
            dot_table_path: None,
            imported_at_ms: 1_700_000_000_000,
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
    let inputs = ExtractionFingerprintInputs {
        cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
        source_video_sha256: source_sha.clone(),
        pose_model_id: model_id.clone(),
        pose_model_version: "1.0.0".to_string(),
        pose_model_sha256: model_sha.clone(),
        detector_model_id: None,
        detector_model_sha256: None,
        skeleton_id: SkeletonId::Coco17,
        decoder: ExtractionDecoderConfig {
            output_format: OneStageFormat::MoveNet17,
            input_width: 192,
            input_height: 192,
        },
        joint_map: None,
        tracker: tracker_cfg,
    };
    let fp = compute_extraction_fingerprint(&inputs);
    let lock_path = dot_cache_lock_path(&state.catalog_root, &fp);
    std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    lock_file.try_lock().expect("hold extraction fingerprint lock");

    async fn wait_for_started(addr: SocketAddr, job_id: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let (code, job) = s23_http(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
            assert_eq!(code, 200, "{job}");
            let started = job["logs"].as_array().is_some_and(|logs| {
                logs.iter().any(|line| {
                    line.as_str()
                        .is_some_and(|l| l.contains("Starting Rust dot extraction"))
                })
            });
            if started {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "job did not start: {job}");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    // 1) Cancellation while waiting on the lock settles promptly without committing output.
    let (code, started) = s23_http(
        addr,
        "POST",
        "/api/jobs/extract",
        Some(&json!({
            "video_ids": ["vid_lock"],
            "pose_model_id": model_id.clone(),
            "skip_existing": false,
            "reextract_mismatched": false
        })),
    )
    .await;
    assert_eq!(code, 202, "{started}");
    let job_id = started["job_id"].as_str().unwrap().to_string();
    wait_for_started(addr, &job_id).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    let cancel_started = std::time::Instant::now();
    let (code, cancelled) =
        s23_http(addr, "POST", &format!("/api/jobs/{job_id}/cancel"), Some(&json!({}))).await;
    assert_eq!(code, 200, "{cancelled}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let (_, job) = s23_http(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
        if job["status"] == json!("cancelled") && state.active_job_count() == 0 {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "cancel did not settle: {job}");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        cancel_started.elapsed() < std::time::Duration::from_secs(3),
        "cancellation while waiting for lock must be prompt"
    );
    assert!(!data_dir.join("dots/vid_lock.json").exists());
    assert!(!dot_cache_path(&state.catalog_root, &fp).exists());
    assert!(lock_path.is_file(), "lock file must remain stable");

    // 2) Another extractor publishes while this job waits; the waiter re-checks the cache
    // after acquiring the lock and reuses the result without running ffmpeg/ONNX.
    let (code, started) = s23_http(
        addr,
        "POST",
        "/api/jobs/extract",
        Some(&json!({
            "video_ids": ["vid_lock"],
            "pose_model_id": model_id.clone(),
            "skip_existing": false,
            "reextract_mismatched": false
        })),
    )
    .await;
    assert_eq!(code, 202, "{started}");
    let job_id = started["job_id"].as_str().unwrap().to_string();
    wait_for_started(addr, &job_id).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    let skeleton = SkeletonId::Coco17;
    let mut cached_table = DotTable {
        header: DotTableHeader {
            video_id: "origin_video".to_string(),
            person_id: "origin_person".to_string(),
            source_fps: 30.0,
            width: 640,
            height: 480,
            duration_ms: 33,
            skeleton_id: skeleton,
            joint_names: skeleton
                .joint_names()
                .iter()
                .map(|s| s.to_string())
                .collect(),
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: model_id.clone(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: model_sha.clone(),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames: vec![DotTableFrame {
            frame_index: 0,
            timestamp_ms: 0,
            person_bbox: None,
            keypoints: vec![Keypoint::new(12.0, 34.0, 0.9); skeleton.num_joints()],
        }],
    };
    stamp_table_provenance(&mut cached_table, &inputs).unwrap();
    publish_cached_dot_table(&state.catalog_root, &inputs, &cached_table).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let (_, waiting_job) = s23_http(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
    assert_eq!(
        waiting_job["status"],
        json!("running"),
        "publication must not let the waiter bypass the still-held lock: {waiting_job}"
    );
    drop(lock_file);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let finished = loop {
        let (_, job) = s23_http(addr, "GET", &format!("/api/jobs/{job_id}"), None).await;
        if matches!(
            job["status"].as_str().unwrap_or(""),
            "succeeded" | "failed" | "cancelled"
        ) {
            break job;
        }
        assert!(std::time::Instant::now() < deadline, "job did not finish: {job}");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    };
    assert_eq!(finished["status"], json!("succeeded"), "{finished}");
    assert_eq!(finished["stats"]["extracted"], json!(1), "{finished}");
    assert_eq!(finished["stats"]["cache_hits"], json!(1), "{finished}");
    assert!(
        finished["logs"].as_array().is_some_and(|logs| logs.iter().any(|l| {
            l.as_str()
                .is_some_and(|line| line.contains("Reused cached dot table"))
        })),
        "{finished}"
    );
    let session_dots = data_dir.join("dots/vid_lock.json");
    assert!(session_dots.is_file(), "session dot table must be committed from cache");
    let table = motions_inference::read_dot_table(&session_dots).unwrap();
    assert_eq!(table.header.video_id, "vid_lock");
    assert_eq!(table.header.person_id, "person_lock");
    assert_eq!(table.header.source_video_sha256, Some(source_sha));
    assert_eq!(table.header.extraction_config_fingerprint, Some(fp));

    // Wait for the background job scope to release before cleanup.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while state.active_job_count() > 0 {
        assert!(std::time::Instant::now() < deadline, "job scope did not release");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_waits_bounded_for_shared_python_env_lock_and_recovers() {
    let work = s23_work_dir("health_python_lock_it");
    let fake_root = s23_fake_root(&work);
    let catalog = work.join("catalog");
    let state = AppState::new(
        fake_root,
        catalog.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let lock_path = catalog.join("training").join(".venv.lock");
    std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    lock_file.try_lock().expect("hold exclusive python env lock");

    let started = std::time::Instant::now();
    let (code, health) = s23_http(addr, "GET", "/api/health", None).await;
    let elapsed = started.elapsed();
    assert_eq!(code, 200, "health schema remains 200: {health}");
    assert_eq!(health["ok"], json!(true));
    assert!(
        elapsed < std::time::Duration::from_secs(6),
        "health must not wait unbounded for python env lock: elapsed={elapsed:?}"
    );
    assert_eq!(health["environment"]["python_training_ready"], json!(false));
    let issue = health["environment"]["python_issue"]
        .as_str()
        .unwrap_or_default();
    assert!(
        issue.contains("busy") && issue.contains("lock"),
        "health must report the bounded lock wait clearly: {health}"
    );
    assert!(health["environment"]["training_scripts_ready"].is_boolean());

    drop(lock_file);
    let (code, health_after) = s23_http(addr, "GET", "/api/health", None).await;
    assert_eq!(code, 200, "{health_after}");
    let issue_after = health_after["environment"]["python_issue"]
        .as_str()
        .unwrap_or_default();
    assert!(
        !issue_after.contains("busy"),
        "health must recover once the exclusive lock is released: {health_after}"
    );
    assert_eq!(
        health_after["environment"]["training_scripts_ready"],
        json!(true),
        "health must refresh runtime training files after acquiring the shared lock: {health_after}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

// ============================================================================
// Bounded raw media storage & ownership semantics.
// ============================================================================

#[tokio::test]
async fn video_deletion_cleans_only_owned_or_contained_legacy_media() {
    use motions_core::Split;
    use motions_workbench::state::{StorageOrigin, TestingVideoEntry, VideoEntry};

    let work = s23_work_dir("media_delete_policy");
    let data_dir = work.join("data");
    let state = AppState::new(
        repo_root(),
        data_dir.clone(),
        repo_root().join("ui"),
        data_dir.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let videos_dir = data_dir.join("videos");
    let testing_dir = data_dir.join("testing_videos");
    let media_blobs = state.catalog_root.join("media_blobs");
    std::fs::create_dir_all(&videos_dir).unwrap();
    std::fs::create_dir_all(&testing_dir).unwrap();
    std::fs::create_dir_all(&media_blobs).unwrap();

    let external = work.join("external_source.mp4");
    std::fs::write(&external, b"external source").unwrap();
    let legacy_outside = work.join("legacy_outside.mp4");
    std::fs::write(&legacy_outside, b"legacy outside").unwrap();
    let legacy_inside = videos_dir.join("vid_legacy_upload.mp4");
    std::fs::write(&legacy_inside, b"legacy owned upload").unwrap();
    let legacy_testing_inside = testing_dir.join("testvid_legacy_upload.mp4");
    std::fs::write(&legacy_testing_inside, b"legacy owned testing upload").unwrap();

    let managed_bytes = b"managed blob bytes";
    let managed_sha = motions_inference::sha256_bytes(managed_bytes);
    let global_blob = media_blobs.join(&managed_sha);
    std::fs::write(&global_blob, managed_bytes).unwrap();
    let managed_train_link = videos_dir.join("vid_managed_clip.mp4");
    let managed_test_link = testing_dir.join("testvid_managed_clip.mp4");
    std::fs::hard_link(&global_blob, &managed_train_link).unwrap();
    std::fs::hard_link(&global_blob, &managed_test_link).unwrap();

    let testing_external = work.join("testing_external.mp4");
    std::fs::write(&testing_external, b"testing external").unwrap();

    let make_video = |id: &str, path: &std::path::Path, origin: StorageOrigin, sha: Option<String>| {
        let mut v = VideoEntry {
            video_id: id.to_string(),
            filename: "clip.mp4".to_string(),
            local_path: path.display().to_string(),
            person_id: "p_media".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 300,
            dot_table_path: None,
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: None,
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        };
        v.set_media_storage(sha, origin);
        v
    };
    {
        let mut idx = state.index.write().await;
        idx.videos.push(make_video(
            "vid_external",
            &external,
            StorageOrigin::ExternalReference,
            Some("a".repeat(64)),
        ));
        idx.videos.push(make_video(
            "vid_legacy_outside",
            &legacy_outside,
            StorageOrigin::ExternalReference,
            None,
        ));
        idx.videos.push(make_video(
            "vid_legacy_inside",
            &legacy_inside,
            StorageOrigin::ExternalReference,
            None,
        ));
        idx.videos.push(make_video(
            "vid_managed",
            &managed_train_link,
            StorageOrigin::ManagedBlobLink,
            Some(managed_sha.clone()),
        ));
        idx.testing_videos.push(TestingVideoEntry {
            video_id: "testvid_external".to_string(),
            filename: "testing_external.mp4".to_string(),
            local_path: testing_external.display().to_string(),
            exercise_id: "squat".to_string(),
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 300,
            dot_table_path: None,
            uploaded_at_ms: 1,
            source_sha256: Some("b".repeat(64)),
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.testing_videos.push(TestingVideoEntry {
            video_id: "testvid_legacy_inside".to_string(),
            filename: "testvid_legacy_upload.mp4".to_string(),
            local_path: legacy_testing_inside.display().to_string(),
            exercise_id: "squat".to_string(),
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 300,
            dot_table_path: None,
            uploaded_at_ms: 1,
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.testing_videos.push(TestingVideoEntry {
            video_id: "testvid_managed".to_string(),
            filename: "testvid_managed_clip.mp4".to_string(),
            local_path: managed_test_link.display().to_string(),
            exercise_id: "squat".to_string(),
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 300,
            dot_table_path: None,
            uploaded_at_ms: 1,
            source_sha256: Some(managed_sha.clone()),
            storage_origin: StorageOrigin::ManagedBlobLink,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }

    for id in [
        "vid_external",
        "vid_legacy_outside",
        "vid_legacy_inside",
        "vid_managed",
    ] {
        let resp = raw_http(addr, "DELETE", &format!("/api/videos/{id}"), "", None).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "delete {id}: {resp}");
    }
    for id in [
        "testvid_external",
        "testvid_legacy_inside",
        "testvid_managed",
    ] {
        let resp = raw_http(addr, "DELETE", &format!("/api/testing/videos/{id}"), "", None).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "delete {id}: {resp}");
    }

    assert!(external.is_file(), "explicit external reference must be preserved");
    assert!(legacy_outside.is_file(), "arbitrary external legacy path must never be deleted");
    assert!(!legacy_inside.exists(), "contained legacy training upload should be cleaned");
    assert!(
        !legacy_testing_inside.exists(),
        "contained legacy testing upload should be cleaned"
    );
    assert!(!managed_train_link.exists(), "managed training link should be removed");
    assert!(!managed_test_link.exists(), "managed testing link should be removed");
    assert!(testing_external.is_file(), "testing external reference must be preserved");
    assert!(global_blob.is_file(), "shared global media blob must never be deleted");
    assert_eq!(std::fs::read(&global_blob).unwrap(), managed_bytes);

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

async fn post_media_multipart(
    addr: SocketAddr,
    path: &str,
    fields: &[(&str, &str)],
    file_name: &str,
    file_bytes: &[u8],
) -> (u16, serde_json::Value) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let boundary = "----MotionsMediaStoreBoundary";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: video/mp4\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(&body).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).to_string();
    let code: u16 = text
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body = text
        .find("\r\n\r\n")
        .map(|idx| text[idx + 4..].to_string())
        .unwrap_or_default();
    let parsed = serde_json::from_str(&body).unwrap_or_else(|_| json!({ "raw": body }));
    (code, parsed)
}

#[tokio::test]
async fn managed_media_uploads_dedupe_across_sessions_and_pipelines() {
    use std::os::unix::fs::MetadataExt;

    let work = s23_work_dir("media_upload_dedupe");
    let sample_mp4 = work.join("sample.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=10:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            sample_mp4.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("ffmpeg must be installed to run media upload test");
    assert!(status.success(), "ffmpeg failed generating sample.mp4");
    let mp4_bytes = std::fs::read(&sample_mp4).unwrap();
    let mp4_sha = motions_inference::sha256_bytes(&mp4_bytes);

    let catalog_root = work.join("catalog");
    let state1 = AppState::new(
        repo_root(),
        catalog_root.clone(),
        repo_root().join("ui"),
        catalog_root.join("bundle"),
    )
    .unwrap();
    let session2_dir = catalog_root.join("sessions/session_0002");
    let state2 = AppState::new(
        repo_root(),
        session2_dir.clone(),
        repo_root().join("ui"),
        session2_dir.join("bundle"),
    )
    .unwrap();
    assert_eq!(state1.catalog_root, state2.catalog_root);
    assert_eq!(state1.catalog_root, catalog_root);

    let start = |state: AppState| async move {
        let app = build_router(state.clone());
        let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        state.set_listen_addr(addr);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, server)
    };
    let (addr1, server1) = start(state1.clone()).await;
    let (addr2, server2) = start(state2.clone()).await;

    let import_body = json!({ "path": sample_mp4.display().to_string(), "exercise_id": "squat" });
    let resp1 = raw_http(addr1, "POST", "/api/testing/videos/import", "", Some(&import_body)).await;
    assert!(resp1.starts_with("HTTP/1.1 201"), "session1 testing import: {resp1}");
    let tv1 = json_body(&resp1);
    let resp2 = raw_http(addr2, "POST", "/api/testing/videos/import", "", Some(&import_body)).await;
    assert!(resp2.starts_with("HTTP/1.1 201"), "session2 testing import: {resp2}");
    let tv2 = json_body(&resp2);

    let local1 = PathBuf::from(tv1["local_path"].as_str().unwrap());
    let local2 = PathBuf::from(tv2["local_path"].as_str().unwrap());
    assert_ne!(local1, local2);
    assert_ne!(local1, catalog_root.join("media_blobs").join(&mp4_sha));
    assert_ne!(local2, catalog_root.join("media_blobs").join(&mp4_sha));
    assert!(local1.starts_with(catalog_root.join("testing_videos")));
    assert!(local2.starts_with(session2_dir.join("testing_videos")));
    assert_eq!(tv1["source_sha256"], json!(mp4_sha));
    assert_eq!(tv2["source_sha256"], json!(mp4_sha));
    assert_eq!(tv1["storage_origin"], json!("managed_blob_link"));
    assert_eq!(tv2["storage_origin"], json!("managed_blob_link"));
    assert!(sample_mp4.is_file(), "testing import must preserve the source path");

    let global_blob = catalog_root.join("media_blobs").join(&mp4_sha);
    assert!(global_blob.is_file());
    assert_eq!(std::fs::read(&global_blob).unwrap(), mp4_bytes);
    assert_eq!(std::fs::read(&local1).unwrap(), mp4_bytes);
    assert_eq!(std::fs::read(&local2).unwrap(), mp4_bytes);
    let global_ino = std::fs::metadata(&global_blob).unwrap().ino();
    assert_eq!(std::fs::metadata(&local1).unwrap().ino(), global_ino);
    assert_eq!(std::fs::metadata(&local2).unwrap().ino(), global_ino);
    let blob_files: Vec<_> = std::fs::read_dir(catalog_root.join("media_blobs"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(blob_files, vec![mp4_sha.clone()], "identical content must share one global blob");

    // Training multipart upload of the same bytes reuses the same global blob while
    // staying isolated in the Training pipeline list.
    let (upload_code, train_created) = post_media_multipart(
        addr1,
        "/api/videos/upload",
        &[("person_id", "p_shared"), ("exercise_id", "squat")],
        "train_clip.mp4",
        &mp4_bytes,
    )
    .await;
    assert_eq!(upload_code, 201, "training upload: {train_created}");
    assert_eq!(train_created["source_sha256"], json!(mp4_sha));
    assert_eq!(train_created["storage_origin"], json!("managed_blob_link"));
    let train_local = PathBuf::from(train_created["local_path"].as_str().unwrap());
    assert!(train_local.is_file());
    assert!(train_local.starts_with(catalog_root.join("videos")));
    assert_ne!(train_local, local1);
    assert_eq!(std::fs::metadata(&train_local).unwrap().ino(), global_ino);
    let blob_files_after_train: Vec<_> = std::fs::read_dir(catalog_root.join("media_blobs"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(blob_files_after_train, vec![mp4_sha.clone()]);

    // Training/Testing lists stay isolated even though both entries share one blob.
    let train_list = raw_http(addr1, "GET", "/api/videos", "", None).await;
    assert!(train_list.starts_with("HTTP/1.1 200"));
    let train_list = json_body(&train_list);
    assert_eq!(train_list["total"], json!(1));
    assert_eq!(train_list["videos"][0]["video_id"], train_created["video_id"]);
    let testing_list = raw_http(addr1, "GET", "/api/testing/videos", "", None).await;
    assert!(testing_list.starts_with("HTTP/1.1 200"));
    let testing_list = json_body(&testing_list);
    assert_eq!(testing_list["total"], json!(1));
    assert_eq!(testing_list["videos"][0]["video_id"], tv1["video_id"]);

    // Deleting one session's entry removes only its own link/copy.
    let del_test = raw_http(
        addr1,
        "DELETE",
        &format!("/api/testing/videos/{}", tv1["video_id"].as_str().unwrap()),
        "",
        None,
    )
    .await;
    assert!(del_test.starts_with("HTTP/1.1 200"), "{del_test}");
    assert!(!local1.exists());
    assert!(local2.is_file());
    assert!(train_local.is_file());
    assert!(global_blob.is_file());
    assert!(sample_mp4.is_file());

    // Save failure after managed ingestion removes the newly created session link
    // without deleting the global blob or the user's source.
    let session3_dir = catalog_root.join("sessions/session_0003");
    let state3 = AppState::new(
        repo_root(),
        session3_dir.clone(),
        repo_root().join("ui"),
        session3_dir.join("bundle"),
    )
    .unwrap();
    let stuck_index = session3_dir.join("blocked_index_target");
    std::fs::create_dir_all(&stuck_index).unwrap();
    let mut broken_state = state3.clone();
    broken_state.index_path = stuck_index;
    let (addr3, server3) = start(broken_state).await;
    let failed_import = raw_http(
        addr3,
        "POST",
        "/api/testing/videos/import",
        "",
        Some(&import_body),
    )
    .await;
    assert!(
        failed_import.starts_with("HTTP/1.1 500"),
        "save failure should return 500: {failed_import}"
    );
    let leftover_links: Vec<_> = std::fs::read_dir(session3_dir.join("testing_videos"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert!(
        leftover_links.is_empty(),
        "failed index save must clean up session link: {leftover_links:?}"
    );
    assert!(
        state3.index.read().await.testing_videos.is_empty(),
        "failed index save must not leave a ghost in-memory entry"
    );
    assert!(global_blob.is_file(), "global blob must remain for catalog-aware GC");
    assert!(sample_mp4.is_file(), "user source must remain untouched");

    server1.abort();
    server2.abort();
    server3.abort();
    let _ = std::fs::remove_dir_all(&work);
}


#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn storage_maintenance_and_purge_routes_e2e() {
    use motions_core::Split;
    use motions_workbench::autostart::{ServerRecord, write_server_record};
    use motions_workbench::state::{ProjectIndex, StorageOrigin, VideoEntry};

    fn age_path(path: &std::path::Path) {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap_or_else(|e| panic!("open {} to age mtime: {e}", path.display()));
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        file.set_times(std::fs::FileTimes::new().set_modified(old))
            .expect("set old mtime");
    }

    fn add_managed_video(
        data_dir: &std::path::Path,
        video_id: &str,
        local_link: &std::path::Path,
        sha: &str,
    ) {
        let index_path = data_dir.join("project_index.json");
        let mut idx: ProjectIndex =
            serde_json::from_str(&std::fs::read_to_string(&index_path).unwrap()).unwrap();
        idx.videos.push(VideoEntry {
            video_id: video_id.to_string(),
            filename: format!("{video_id}.mp4"),
            local_path: local_link.display().to_string(),
            person_id: "person_e2e".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 160,
            height: 120,
            fps: 10.0,
            duration_ms: 300,
            dot_table_path: None,
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: None,
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: Some(sha.to_string()),
            storage_origin: StorageOrigin::ManagedBlobLink,
        });
        idx.save_atomic(&index_path).unwrap();
    }

    let work = s23_work_dir("storage_maintenance_routes_e2e");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root,
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    assert_eq!(state.session_id, "session_0001");
    let catalog_root = state.catalog_root.clone();

    let (code, created2) = s23_http(
        addr,
        "POST",
        "/api/training-sessions",
        Some(&json!({ "title": "Disposable" })),
    )
    .await;
    assert_eq!(code, 201, "create session_0002: {created2}");
    let session2_id = created2["session"]["session_id"].as_str().unwrap().to_string();
    let session2_dir = PathBuf::from(created2["session"]["data_dir"].as_str().unwrap());

    let (code, created3) = s23_http(
        addr,
        "POST",
        "/api/training-sessions",
        Some(&json!({ "title": "Keeper" })),
    )
    .await;
    assert_eq!(code, 201, "create session_0003: {created3}");
    let session3_id = created3["session"]["session_id"].as_str().unwrap().to_string();
    let session3_dir = PathBuf::from(created3["session"]["data_dir"].as_str().unwrap());

    // --- action field conflict + confirmation validation ---
    let patch_session = |sid: String, body: serde_json::Value| async move {
        s23_http(
            addr,
            "PATCH",
            &format!("/api/training-sessions/{sid}"),
            Some(&body),
        )
        .await
    };
    let (code, conflict1) = patch_session(
        session2_id.clone(),
        json!({ "purge": "dry_run", "title": "Mixed" }),
    )
    .await;
    assert_eq!(code, 400, "purge+title conflict: {conflict1}");
    assert_eq!(conflict1["reason_code"], json!("storage_action_fields_conflict"));
    let (code, conflict2) = patch_session(
        session2_id.clone(),
        json!({
            "maintenance": "dry_run",
            "purge": "apply",
            "purge_confirm": session2_id,
        }),
    )
    .await;
    assert_eq!(code, 400, "purge+maintenance conflict: {conflict2}");
    assert_eq!(conflict2["reason_code"], json!("storage_action_fields_conflict"));
    let (code, stale_confirm) = patch_session(
        session2_id.clone(),
        json!({ "purge": "dry_run", "purge_confirm": session2_id }),
    )
    .await;
    assert_eq!(code, 400, "stale purge_confirm: {stale_confirm}");
    assert_eq!(stale_confirm["reason_code"], json!("storage_action_fields_conflict"));
    let (code, missing_confirm) =
        patch_session(session2_id.clone(), json!({ "purge": "apply" })).await;
    assert_eq!(code, 400, "missing purge_confirm: {missing_confirm}");
    assert_eq!(missing_confirm["reason_code"], json!("purge_confirmation_required"));
    let (code, mismatch_confirm) = patch_session(
        session2_id.clone(),
        json!({ "purge": "apply", "purge_confirm": "session_9999" }),
    )
    .await;
    assert_eq!(code, 400, "mismatched purge_confirm: {mismatch_confirm}");
    assert_eq!(mismatch_confirm["reason_code"], json!("purge_confirmation_mismatch"));
    let (code, missing_session) = patch_session(
        "session_9999".to_string(),
        json!({ "maintenance": "dry_run" }),
    )
    .await;
    assert_eq!(code, 404, "missing session maintenance: {missing_session}");
    assert_eq!(missing_session["reason_code"], json!("session_not_found"));

    // --- seed orphan global dot/media entries + old GC trash, then maintenance dry-run ---
    let blobs_dir = catalog_root.join("media_blobs");
    let dot_cache_dir = catalog_root.join("dot_cache");
    std::fs::create_dir_all(&blobs_dir).unwrap();
    std::fs::create_dir_all(&dot_cache_dir).unwrap();
    let orphan_blob = blobs_dir.join("1".repeat(64));
    std::fs::write(&orphan_blob, b"orphan media bytes").unwrap();
    age_path(&orphan_blob);
    let orphan_dot = dot_cache_dir.join(format!("{}.json", "2".repeat(64)));
    std::fs::write(&orphan_dot, b"{}").unwrap();
    age_path(&orphan_dot);
    let gc_old_dir = catalog_root.join(".maintenance_trash").join("gc-old");
    std::fs::create_dir_all(&gc_old_dir).unwrap();
    std::fs::write(gc_old_dir.join("leftover"), b"old").unwrap();

    let (code, dry) = patch_session(
        "session_0001".to_string(),
        json!({ "maintenance": "dry_run" }),
    )
    .await;
    assert_eq!(code, 200, "maintenance dry_run: {dry}");
    assert_eq!(dry["maintenance"]["dry_run"], json!(true));
    assert_eq!(dry["maintenance"]["applied"], json!(false));
    let dry_candidates = dry["maintenance"]["candidates"].as_array().unwrap();
    assert!(
        dry_candidates
            .iter()
            .any(|c| c["path"] == json!(orphan_blob.display().to_string())),
        "orphan media blob should be a dry-run candidate: {dry}"
    );
    assert!(
        dry_candidates
            .iter()
            .any(|c| c["path"] == json!(orphan_dot.display().to_string())),
        "orphan dot cache file should be a dry-run candidate: {dry}"
    );
    assert!(orphan_blob.exists());
    assert!(orphan_dot.exists());
    assert!(gc_old_dir.exists(), "dry-run must not delete old GC trash");

    // --- purge guards: connected, nonarchived, root ---
    let (code, connected_purge) = patch_session(
        "session_0001".to_string(),
        json!({ "purge": "apply", "purge_confirm": "session_0001" }),
    )
    .await;
    assert_eq!(code, 409, "connected purge must refuse: {connected_purge}");
    assert_eq!(
        connected_purge["reason_code"],
        json!("cannot_purge_connected_session")
    );
    let (code, active_purge) = patch_session(
        session2_id.clone(),
        json!({ "purge": "apply", "purge_confirm": session2_id }),
    )
    .await;
    assert_eq!(code, 409, "nonarchived purge must refuse: {active_purge}");
    assert_eq!(active_purge["reason_code"], json!("session_not_archived"));

    let catalog_file = catalog_root.join("sessions.json");
    let catalog_before_root_test = std::fs::read_to_string(&catalog_file).unwrap();
    let mut catalog_json: serde_json::Value =
        serde_json::from_str(&catalog_before_root_test).unwrap();
    catalog_json["default_session_id"] = json!(session3_id);
    std::fs::write(&catalog_file, serde_json::to_string_pretty(&catalog_json).unwrap()).unwrap();
    let (code, root_purge) = patch_session(
        session3_id.clone(),
        json!({ "purge": "apply", "purge_confirm": session3_id }),
    )
    .await;
    assert_eq!(code, 409, "root/default purge must refuse: {root_purge}");
    assert_eq!(root_purge["reason_code"], json!("cannot_purge_root_session"));
    std::fs::write(&catalog_file, catalog_before_root_test).unwrap();

    // Archive the disposable session.
    let (code, archived) = patch_session(
        session2_id.clone(),
        json!({ "status": "archived" }),
    )
    .await;
    assert_eq!(code, 200, "archive session_0002: {archived}");
    assert_eq!(archived["session"]["status"], json!("archived"));

    // Seed a stale/dead-PID engine record on the archived safe target.
    let mut dead_child = std::process::Command::new("sh")
        .arg("-c")
        .arg("exit 0")
        .spawn()
        .expect("spawn short-lived helper child");
    let dead_pid = dead_child.id();
    dead_child.wait().expect("wait helper child");
    let make_dead_record = |dir: &std::path::Path| ServerRecord {
        url: "http://127.0.0.1:9".to_string(),
        host: "127.0.0.1".to_string(),
        port: 9,
        pid: dead_pid,
        version: "test".to_string(),
        bin_path: "/bin/false".to_string(),
        data_dir: dir.display().to_string(),
        started_at_ms: 1,
    };
    std::fs::create_dir_all(&session2_dir).unwrap();
    write_server_record(&session2_dir, &make_dead_record(&session2_dir)).unwrap();
    std::fs::create_dir_all(&session3_dir).unwrap();
    write_server_record(&session3_dir, &make_dead_record(&session3_dir)).unwrap();

    // Seed shared global media blobs: A becomes unreferenced after purge,
    // B stays referenced by session_0003.
    let shared_a = "a".repeat(64);
    let shared_b = "b".repeat(64);
    let blob_a = blobs_dir.join(&shared_a);
    let blob_b = blobs_dir.join(&shared_b);
    std::fs::write(&blob_a, b"shared a bytes").unwrap();
    age_path(&blob_a);
    std::fs::write(&blob_b, b"shared b bytes").unwrap();
    age_path(&blob_b);
    let session2_videos = session2_dir.join("videos");
    std::fs::create_dir_all(&session2_videos).unwrap();
    let session2_link = session2_videos.join("vid_shared_a.mp4");
    std::fs::hard_link(&blob_a, &session2_link).unwrap();
    add_managed_video(&session2_dir, "vid_shared_a", &session2_link, &shared_a);
    let session3_link = session3_dir.join("videos").join("vid_shared_b.mp4");
    add_managed_video(&session3_dir, "vid_shared_b", &session3_link, &shared_b);

    // Active-job guard blocks maintenance apply and purge apply with 409.
    let (_job_id, job_guard) = state
        .try_create_exclusive_job("test_guard_job", "storage_test_scope")
        .await
        .expect("create active job guard");
    let (code, busy_maint) = patch_session(
        "session_0001".to_string(),
        json!({ "maintenance": "apply" }),
    )
    .await;
    assert_eq!(code, 409, "active job must block maintenance apply: {busy_maint}");
    assert_eq!(busy_maint["reason_code"], json!("catalog_engines_busy"));
    let (code, busy_purge) = patch_session(
        session2_id.clone(),
        json!({ "purge": "apply", "purge_confirm": session2_id }),
    )
    .await;
    assert_eq!(code, 409, "active job must block purge apply: {busy_purge}");
    assert_eq!(busy_purge["reason_code"], json!("catalog_engines_busy"));
    assert!(session2_dir.is_dir());
    drop(job_guard);

    // --- purge dry-run (no removal even with stale dead-PID record), then apply ---
    let (code, purge_dry) = patch_session(
        session2_id.clone(),
        json!({ "purge": "dry_run" }),
    )
    .await;
    assert_eq!(code, 200, "purge dry_run: {purge_dry}");
    assert_eq!(purge_dry["purge"]["dry_run"], json!(true));
    assert_eq!(purge_dry["purge"]["purged"], json!(false));
    assert_eq!(purge_dry["purge"]["session_id"], json!(session2_id));
    assert!(session2_dir.is_dir(), "dry-run must not remove session dir");
    assert!(catalog_root.join("media_blobs").join(&shared_a).is_file());
    let (_, listed_before_purge) =
        s23_http(addr, "GET", "/api/training-sessions", None).await;
    assert!(
        listed_before_purge["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["session_id"] == json!(session2_id)),
        "dry-run must keep catalog record"
    );

    let (code, purge_applied) = patch_session(
        session2_id.clone(),
        json!({ "purge": "apply", "purge_confirm": session2_id }),
    )
    .await;
    assert_eq!(code, 200, "purge apply: {purge_applied}");
    assert_eq!(purge_applied["purged"], json!(true));
    assert_eq!(purge_applied["delete"], json!(true));
    assert_eq!(purge_applied["purge"]["purged"], json!(true));
    assert_eq!(purge_applied["purge"]["catalog_record_removed"], json!(true));
    assert!(!session2_dir.exists(), "purged per-session dir must be removed");
    assert!(session3_dir.is_dir());
    assert!(blob_a.is_file(), "shared global blob must survive purge");
    assert!(blob_b.is_file());
    assert!(orphan_blob.is_file() && orphan_dot.is_file());
    let (_, listed_after_purge) =
        s23_http(addr, "GET", "/api/training-sessions", None).await;
    assert!(
        !listed_after_purge["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["session_id"] == json!(session2_id)),
        "purged catalog record must be removed: {listed_after_purge}"
    );
    let (code, open_purged) = s23_http(
        addr,
        "POST",
        &format!("/api/training-sessions/{session2_id}/open"),
        Some(&json!({})),
    )
    .await;
    assert_eq!(
        code, 404,
        "open after completed purge must report session_not_found: {open_purged}"
    );
    assert_eq!(open_purged["reason_code"], json!("session_not_found"));
    assert!(
        !session2_dir.exists(),
        "open must not relaunch or recreate a purged session directory"
    );

    // --- maintenance apply refusal path with a blocker, then clean success ---
    let idx3_path = session3_dir.join("project_index.json");
    let idx3_good = std::fs::read_to_string(&idx3_path).unwrap();
    std::fs::write(&idx3_path, "{not valid json").unwrap();
    let (code, refused) = patch_session(
        "session_0001".to_string(),
        json!({ "maintenance": "apply" }),
    )
    .await;
    assert_eq!(code, 409, "blocked maintenance apply: {refused}");
    assert_eq!(refused["reason_code"], json!("maintenance_apply_refused"));
    assert_eq!(refused["maintenance"]["applied"], json!(false));
    assert!(
        refused["details"]["blockers"]
            .as_array()
            .is_some_and(|b| !b.is_empty()),
        "details must contain full report/blockers: {refused}"
    );
    assert_eq!(refused["details"]["maintenance"]["applied"], json!(false));
    assert!(orphan_blob.is_file() && orphan_dot.is_file());
    std::fs::write(&idx3_path, idx3_good).unwrap();

    let (code, maint_applied) = patch_session(
        "session_0001".to_string(),
        json!({ "maintenance": "apply" }),
    )
    .await;
    assert_eq!(code, 200, "clean maintenance apply: {maint_applied}");
    assert_eq!(maint_applied["maintenance"]["dry_run"], json!(false));
    assert_eq!(maint_applied["maintenance"]["applied"], json!(true));
    let swept: Vec<&str> = maint_applied["maintenance"]["swept"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        swept.contains(&orphan_blob.display().to_string().as_str()),
        "orphan media blob should be swept: {swept:?}"
    );
    assert!(
        swept.contains(&orphan_dot.display().to_string().as_str()),
        "orphan dot cache should be swept: {swept:?}"
    );
    assert!(
        swept.contains(&blob_a.display().to_string().as_str()),
        "now-unreferenced shared blob should be swept: {swept:?}"
    );
    assert!(
        !swept.contains(&blob_b.display().to_string().as_str()),
        "referenced shared blob must not be swept: {swept:?}"
    );
    assert!(!orphan_blob.exists());
    assert!(!orphan_dot.exists());
    assert!(!blob_a.exists());
    assert!(blob_b.is_file(), "referenced shared blob must remain");
    assert!(!gc_old_dir.exists(), "leftover gc-* trash should be recovered");

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn catalog_writers_and_uploads_refuse_while_maintenance_lock_is_held() {
    let work = s23_work_dir("maintenance_lock_writers_e2e");
    let fake_root = s23_fake_root(&work);
    let data_dir = work.join("data");
    let state = AppState::new(
        fake_root,
        data_dir.clone(),
        repo_root().join("ui"),
        work.join("bundle"),
    )
    .unwrap();
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    state.set_listen_addr(addr);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let catalog_root = state.catalog_root.clone();
    std::fs::create_dir_all(&catalog_root).unwrap();
    let lock_path = catalog_root.join(".maintenance.lock");
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    lock_file.try_lock().expect("hold exclusive maintenance lock");
    let catalog_before = std::fs::read_to_string(catalog_root.join("sessions.json")).unwrap();

    let blocked_update_body = json!({ "title": "Blocked rename" });
    let blocked_create_body = json!({ "title": "Blocked create" });
    let update_fut = s23_http(
        addr,
        "PATCH",
        "/api/training-sessions/session_0001",
        Some(&blocked_update_body),
    );
    let create_fut = s23_http(
        addr,
        "POST",
        "/api/training-sessions",
        Some(&blocked_create_body),
    );
    let upload_testing_fut = post_media_multipart(
        addr,
        "/api/testing/videos/upload",
        &[("exercise_id", "squat")],
        "blocked_test.mp4",
        b"not a real video",
    );
    let upload_training_fut = post_media_multipart(
        addr,
        "/api/videos/upload",
        &[("person_id", "p_blocked"), ("exercise_id", "squat")],
        "blocked_train.mp4",
        b"not a real video",
    );
    let list_sessions_fut = s23_http(addr, "GET", "/api/training-sessions", None);
    let open_session_fut = s23_http(
        addr,
        "POST",
        "/api/training-sessions/session_0001/open",
        None,
    );
    let (
        (code_u, upd),
        (code_c, created),
        (code_t, testing_up),
        (code_v, video_up),
        (code_l, listed),
        (code_o, opened),
    ) = tokio::join!(
        update_fut,
        create_fut,
        upload_testing_fut,
        upload_training_fut,
        list_sessions_fut,
        open_session_fut
    );
    assert_eq!(code_u, 409, "update should refuse while maintenance lock held: {upd}");
    assert_eq!(upd["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(code_c, 409, "create should refuse while maintenance lock held: {created}");
    assert_eq!(created["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(code_t, 409, "testing upload should refuse while lock held: {testing_up}");
    assert_eq!(testing_up["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(code_v, 409, "training upload should refuse while lock held: {video_up}");
    assert_eq!(video_up["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(
        code_l, 409,
        "session list/ensure should refuse while maintenance lock held: {listed}"
    );
    assert_eq!(listed["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(
        code_o, 409,
        "session open should refuse while maintenance lock held: {opened}"
    );
    assert_eq!(opened["reason_code"], json!("catalog_maintenance_busy"));
    assert_eq!(
        std::fs::read_to_string(catalog_root.join("sessions.json")).unwrap(),
        catalog_before,
        "failed maintenance lock acquisition must never mutate sessions.json"
    );
    assert!(
        state.index.read().await.videos.is_empty(),
        "failed upload lock must not mutate index"
    );
    assert!(
        state.index.read().await.testing_videos.is_empty(),
        "failed testing upload lock must not mutate index"
    );
    assert!(!catalog_root.join("sessions/session_0002").exists());
    drop(lock_file);

    let (code_ok, renamed) = s23_http(
        addr,
        "PATCH",
        "/api/training-sessions/session_0001",
        Some(&json!({ "title": "Allowed rename" })),
    )
    .await;
    assert_eq!(code_ok, 200, "update should succeed after lock release: {renamed}");
    assert_eq!(renamed["session"]["title"], json!("Allowed rename"));

    server.abort();
    let _ = std::fs::remove_dir_all(&work);
}
