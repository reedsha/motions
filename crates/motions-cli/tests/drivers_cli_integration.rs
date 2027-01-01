//! End-to-end test of the Step 5 & Step 6 `motions` CLI subcommands against an
//! in-process workbench server and a test-only local mock vision LLM HTTP server.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::state::{StorageOrigin, VideoEntry, now_ms};
use axum::response::IntoResponse;
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

async fn run_motions(server: &str, actor: &str, args: &[&str]) -> (i32, Value) {
    let mut cmd_args = vec![
        "--server".to_string(),
        server.to_string(),
        "--actor".to_string(),
        actor.to_string(),
    ];
    cmd_args.extend(args.iter().map(|s| s.to_string()));
    let out = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(env!("CARGO_BIN_EXE_motions"))
            .args(&cmd_args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn motions binary");
        let _ = child.stdin.take();
        child.wait_with_output().expect("wait for motions binary")
    })
    .await
    .expect("join cli task");
    let code = out.status.code().unwrap_or(-1);
    let text = String::from_utf8_lossy(&out.stdout);
    let val: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("CLI stdout not JSON ({e}); stderr={}; stdout={text}", String::from_utf8_lossy(&out.stderr)));
    (code, val)
}

fn write_card(repo_root: &Path, data_dir: &Path, video_id: &str, rep_id: &str, person_id: &str, sha: &str) {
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
        &repo_root.join("rubrics"),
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
        camera_view: Some("side".to_string()),
        dataset: None,
        licence: None,
        rep,
        files: CardFiles {
            grid: "grid.png".to_string(),
            chart: "chart.png".to_string(),
            metrics: "metrics.json".to_string(),
            clip: None,
            reference: None,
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
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn new_driver_and_calibration_cli_commands_work_end_to_end() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_drivers_cli_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    let data_dir = work_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    write_card(&root, &data_dir, "vid_c1", "vid_c1_r0", "p_c1", "sha_c1");
    write_card(&root, &data_dir, "vid_c2", "vid_c2_r0", "p_c2", "sha_c2");

    let state = AppState::new(root.clone(), data_dir.clone(), root.join("ui"), root.join("bundle"))
        .expect("create state");
    {
        let mut idx = state.index.write().await;
        for (vid, p) in [("vid_c1", "p_c1"), ("vid_c2", "p_c2")] {
            idx.videos.push(VideoEntry {
                video_id: vid.to_string(),
                filename: format!("{vid}.mp4"),
                local_path: format!("/tmp/{vid}.mp4"),
                person_id: p.to_string(),
                exercise_id: "squat".to_string(),
                split: Split::Train,
                is_reference: false,
                width: 320,
                height: 240,
                fps: 30.0,
                duration_ms: 3000,
                dot_table_path: None,
                imported_at_ms: now_ms(),
                dataset: None,
                licence: None,
                commercial_ok: None,
                camera_view: Some("side".to_string()),
                reps_proposed: false,
                tags: Vec::new(),
                source_sha256: None,
                storage_origin: StorageOrigin::ExternalReference,
            });
        }
        idx.save_atomic(&state.index_path).unwrap();
    }

    // Test-only mock OpenAI-compatible LLM server (records valid answers).
    let mock_app = axum::Router::new().fallback(|body: axum::body::Bytes| async move {
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let model = v.get("model").and_then(Value::as_str).unwrap_or("mock").to_string();
        let answer = json!({
            "overall": "good",
            "faults": [
                {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels planted firmly"},
                {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Back stays neutral"}
            ]
        })
        .to_string();
        axum::Json(json!({
            "model": model,
            "choices": [ { "message": { "role": "assistant", "content": answer } } ]
        }))
        .into_response()
    });
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_url = format!("http://127.0.0.1:{}", mock_listener.local_addr().unwrap().port());
    let mock_handle = tokio::spawn(async move {
        axum::serve(mock_listener, mock_app).await.unwrap();
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // 1. `motions label calibration` before any report -> exit 1 with status 404.
    let (code, val) = run_motions(&server_url, "agent:cli", &["label", "calibration"]).await;
    assert_eq!(code, 1, "{val}");
    assert_eq!(val["status"], json!(404));

    // 2. `motions label autolabel --wait` -> labels both cards to proposed.
    let env_name = format!("MOTIONS_TEST_DRIVERS_CLI_KEY_{}", std::process::id());
    // SAFETY: unique env var name per process/test; set before spawning the CLI child.
    unsafe { std::env::set_var(&env_name, "cli-test-api-key-abc") };
    let (code, val) = run_motions(
        &server_url,
        "agent:cli",
        &[
            "label", "autolabel",
            "--provider", "openai_compat",
            "--model", "cli-model-a",
            "--api-key-env", &env_name,
            "--base-url", &mock_url,
            "--max-tasks", "5",
            "--max-retries", "0",
            "--delay-ms", "0",
            "--wait",
        ],
    )
    .await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["kind"], json!("autolabel"));
    assert_eq!(val["status"], json!("succeeded"));

    // Run second model via CLI -> both accepted (but import-gold on 1 keeps gold; test calibrate on both).
    let (code, val2) = run_motions(
        &server_url,
        "agent:cli",
        &[
            "label", "autolabel",
            "--provider", "openai_compat",
            "--model", "cli-model-b",
            "--api-key-env", &env_name,
            "--base-url", &mock_url,
            "--max-tasks", "5",
            "--delay-ms", "0",
            "--wait",
        ],
    )
    .await;
    assert_eq!(code, 0, "{val2}");

    // 3. `motions label import-gold --file PATH` -> imports expert gold alongside agent submissions.
    let gold_path = work_dir.join("gold.json");
    fs::write(
        &gold_path,
        serde_json::to_vec_pretty(&json!({
            "labels": [
                {
                    "rep_id": "vid_c1_r0",
                    "video_id": "vid_c1",
                    "start_ms": 100,
                    "end_ms": 1600,
                    "overall": "good",
                    "faults": [
                        {"fault_id": "heel_lift", "verdict": "no"},
                        {"fault_id": "rounded_back", "verdict": "no"}
                    ]
                },
                {
                    "rep_id": "vid_c2_r0",
                    "video_id": "vid_c2",
                    "start_ms": 100,
                    "end_ms": 1600,
                    "overall": "good",
                    "faults": [
                        {"fault_id": "heel_lift", "verdict": "no"},
                        {"fault_id": "rounded_back", "verdict": "no"}
                    ]
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let (code, gold_val) = run_motions(
        &server_url,
        "agent:cli",
        &["label", "import-gold", "--file", &gold_path.to_string_lossy()],
    )
    .await;
    assert_eq!(code, 0, "{gold_val}");
    assert_eq!(gold_val["imported"], json!(2));

    // 4. `motions label calibrate --min-samples 1` -> saves report, and `motions label calibration` reads it.
    let (code, cal_val) = run_motions(
        &server_url,
        "agent:cli",
        &["label", "calibrate", "--min-samples", "1", "--kappa-threshold", "0.6"],
    )
    .await;
    assert_eq!(code, 0, "{cal_val}");
    assert!(cal_val["metrics"].as_array().unwrap().iter().any(|m| m["fault_id"] == json!("heel_lift") && m["recommended_enabled"] == json!(true)));

    let (code, latest) = run_motions(&server_url, "agent:cli", &["label", "calibration"]).await;
    assert_eq!(code, 0, "{latest}");
    assert_eq!(latest, cal_val);

    // 5. `motions splits lock` -> locks test split on server.
    let (code, lock_val) = run_motions(&server_url, "agent:cli", &["splits", "lock"]).await;
    assert_eq!(code, 0, "{lock_val}");
    assert_eq!(lock_val["test_split_locked"], json!(true));

    server_handle.abort();
    mock_handle.abort();
    let _ = fs::remove_dir_all(&work_dir);
}
