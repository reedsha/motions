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

    // 7. POST /mcp tools/list returns all 51 tools & prompts/list returns 3 prompts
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
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 51);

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

    // 8. POST /mcp tools/call server_health works end-to-end against this server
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

    // 9. DELETE /mcp closes session cleanly with 204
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
