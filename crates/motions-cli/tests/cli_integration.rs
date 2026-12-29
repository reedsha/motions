//! End-to-end test of the `motions` binary against an in-process workbench server.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn write_card(data_dir: &Path, rep_id: &str, index: usize, sha: &str) {
    let dir = data_dir.join("label_tasks").join(rep_id);
    fs::create_dir_all(&dir).unwrap();
    let rep = RepSegment {
        index,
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
    let task = RepTaskCard {
        task_version: 1,
        rep_id: rep_id.to_string(),
        video_id: "vid_cli".to_string(),
        exercise_id: "squat".to_string(),
        person_id: "p_cli".to_string(),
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
        not_sure: NotSureFlags { low_confidence_fraction: 0.0, reasons: vec![] },
        rubric: None,
        warnings: vec![],
        card_sha256: sha.to_string(),
    };
    fs::write(dir.join("task.json"), serde_json::to_vec_pretty(&task).unwrap()).unwrap();
    fs::write(
        dir.join("metrics.json"),
        serde_json::to_vec_pretty(&card_metrics).unwrap(),
    )
    .unwrap();
}

fn fault_list() -> Value {
    // Clean code metrics -> all LLM faults "no" is consistent with either overall value.
    json!([
        {"fault_id": "knee_valgus", "verdict": "no", "confidence": 0.9, "reason": "Knees stay aligned over feet"},
        {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.9, "reason": "Heels stay flat on floor"},
        {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "reason": "Back stays neutral"}
    ])
}

fn vote_json(actor: &str, model: &str, sha: &str, overall: &str) -> Value {
    json!({
        "actor": actor,
        "model": model,
        "prompt_version": "v1",
        "rubric_version": "1.0.0",
        "card_sha256": sha,
        "boundaries_ok": true,
        "overall": overall,
        "faults": fault_list()
    })
}

async fn run_motions(
    server: &str,
    actor: &str,
    args: &[&str],
    stdin_data: Option<&str>,
) -> (i32, Value) {
    let mut cmd_args = vec!["--server".to_string(), server.to_string(), "--actor".to_string(), actor.to_string()];
    cmd_args.extend(args.iter().map(|s| s.to_string()));
    let stdin_str = stdin_data.map(str::to_string);

    let out = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(env!("CARGO_BIN_EXE_motions"))
            .args(&cmd_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn motions binary");
        if let Some(input) = stdin_str {
            child
                .stdin
                .take()
                .expect("stdin handle")
                .write_all(input.as_bytes())
                .expect("write stdin");
        }
        child.wait_with_output().expect("wait for motions binary")
    })
    .await
    .expect("join cli task");

    let code = out.status.code().unwrap_or(-1);
    let stdout_text = String::from_utf8_lossy(&out.stdout);
    let val: Value = serde_json::from_str(&stdout_text).unwrap_or_else(|e| {
        panic!(
            "CLI stdout not JSON ({e}); code={code}; stderr={}; stdout={stdout_text}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (code, val)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_rubrics_and_label_commands_work_against_live_server() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_cli_it_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    let data_dir = work_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    write_card(&data_dir, "vid_cli_r0", 0, "sha_cli_0");
    write_card(&data_dir, "vid_cli_r1", 1, "sha_cli_1");

    let state = AppState::new(root.clone(), data_dir.clone(), root.join("ui"), root.join("bundle"))
        .expect("create state");
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // rubrics list / get
    let (code, val) = run_motions(&server_url, "agent:test", &["rubrics", "list"], None).await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val.as_array().unwrap().len(), 3);

    let (code, val) = run_motions(&server_url, "agent:test", &["rubrics", "get", "bird_dog"], None).await;
    assert_eq!(code, 0);
    assert_eq!(val["exercise_id"], json!("bird_dog"));

    let (code, val) = run_motions(&server_url, "agent:test", &["rubrics", "get", "unknown_ex"], None).await;
    assert_eq!(code, 1);
    assert_eq!(val["status"], json!(404));

    // label next / summary
    let (code, val) = run_motions(&server_url, "agent:cli_a", &["label", "next", "--model", "model_a"], None).await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["task"]["rep_id"], json!("vid_cli_r0"));
    assert_eq!(val["lease"]["actor"], json!("agent:cli_a"));
    assert_eq!(val["votes_needed"], json!(2));

    let (code, val) = run_motions(&server_url, "agent:test", &["label", "summary"], None).await;
    assert_eq!(code, 0);
    assert_eq!(val["total"], json!(2));
    assert_eq!(val["leased"], json!(1));

    // Invalid submit via --file -> exit 1 with validation_errors.
    let bad_path = work_dir.join("bad_submission.json");
    fs::write(
        &bad_path,
        serde_json::to_vec_pretty(&json!({
            "model": "model_a",
            "rubric_version": "1.0.0",
            "overall": "good",
            "faults": []
        }))
        .unwrap(),
    )
    .unwrap();
    let bad_str = bad_path.to_string_lossy().to_string();
    let (code, val) = run_motions(
        &server_url,
        "agent:cli_a",
        &["label", "submit", "vid_cli_r0", "--file", &bad_str],
        None,
    )
    .await;
    assert_eq!(code, 1, "{val}");
    assert!(!val["validation_errors"].as_array().unwrap().is_empty());

    // Valid vote 1 via --file -> proposed.
    let good_path = work_dir.join("good_submission.json");
    fs::write(&good_path, serde_json::to_vec_pretty(&vote_json("agent:cli_a", "model_a", "sha_cli_0", "good")).unwrap()).unwrap();
    let good_str = good_path.to_string_lossy().to_string();
    let (code, val) = run_motions(
        &server_url,
        "agent:cli_a",
        &["label", "submit", "vid_cli_r0", "--file", &good_str],
        None,
    )
    .await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["label"]["status"], json!("proposed"));

    // Valid vote 2 via --stdin from second model -> accepted.
    let stdin_vote = vote_json("agent:cli_b", "model_b", "sha_cli_0", "good").to_string();
    let (code, val) = run_motions(
        &server_url,
        "agent:cli_b",
        &["label", "submit", "vid_cli_r0", "--stdin"],
        Some(&stdin_vote),
    )
    .await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["label"]["status"], json!("accepted"));

    let (_, summary) = run_motions(&server_url, "agent:test", &["label", "summary"], None).await;
    assert_eq!(summary["accepted"], json!(1));

    // Disagreeing votes on vid_cli_r1 -> disputed -> CLI label disputed -> resolve.
    let v1 = vote_json("agent:cli_a", "model_a", "sha_cli_1", "good").to_string();
    let (code, _) = run_motions(
        &server_url,
        "agent:cli_a",
        &["label", "submit", "vid_cli_r1", "--stdin"],
        Some(&v1),
    )
    .await;
    assert_eq!(code, 0);

    let v2 = vote_json("agent:cli_b", "model_b", "sha_cli_1", "needs_work").to_string();
    let (code, val) = run_motions(
        &server_url,
        "agent:cli_b",
        &["label", "submit", "vid_cli_r1", "--stdin"],
        Some(&v2),
    )
    .await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["label"]["status"], json!("disputed"));
    let label_id = val["label"]["label_id"].as_str().unwrap().to_string();

    let (code, disp) = run_motions(&server_url, "agent:test", &["label", "disputed"], None).await;
    assert_eq!(code, 0);
    assert_eq!(disp.as_array().unwrap().len(), 1);
    assert_eq!(disp[0]["rep_id"], json!("vid_cli_r1"));

    let (code, resolved) = run_motions(
        &server_url,
        "clinician:1",
        &["label", "resolve", &label_id, "--overall", "good", "--status", "accepted", "--notes", "resolved by cli"],
        None,
    )
    .await;
    assert_eq!(code, 0, "{resolved}");
    assert_eq!(resolved["status"], json!("accepted"));
    assert_eq!(resolved["source"], json!("human"));

    let (_, disp_after) = run_motions(&server_url, "agent:test", &["label", "disputed"], None).await;
    assert_eq!(disp_after, json!([]));

    // New CLI parity commands:
    let (code, vids) = run_motions(&server_url, "agent:test", &["videos", "list", "--split", "train"], None).await;
    assert_eq!(code, 0, "{vids}");
    assert!(vids.is_array(), "videos list must return bare array without --envelope");

    let (code, vids_env) = run_motions(&server_url, "agent:test", &["videos", "list", "--envelope"], None).await;
    assert_eq!(code, 0, "{vids_env}");
    assert!(vids_env.get("videos").is_some() && vids_env.get("total").is_some());

    let (code, cancel_val) = run_motions(&server_url, "agent:test", &["jobs", "cancel", "no_such_job"], None).await;
    assert_eq!(code, 1, "{cancel_val}");
    assert_eq!(cancel_val["status"], json!(404));

    let (code, insp) = run_motions(&server_url, "agent:test", &["reps", "inspect", "vid_cli_r0", "--include-metrics"], None).await;
    assert_eq!(code, 0, "{insp}");
    assert_eq!(insp["rep_id"], json!("vid_cli_r0"));
    assert!(insp["task"].is_object() && insp["metrics"].is_object());

    let (code, rel) = run_motions(&server_url, "agent:test", &["label", "release", "vid_cli_r0"], None).await;
    assert_eq!(code, 0, "{rel}");

    let (code, mcp_cfg) = run_motions(&server_url, "agent:test", &["mcp", "config"], None).await;
    assert_eq!(code, 0, "{mcp_cfg}");
    assert!(mcp_cfg["config_json"]["mcpServers"]["motions"].is_object());

    let (code, tlist) = run_motions(&server_url, "agent:test", &["testing", "list"], None).await;
    assert_eq!(code, 0, "{tlist}");
    assert_eq!(tlist["total"], json!(0));

    let (code, del_err) = run_motions(&server_url, "agent:test", &["videos", "delete", "missing_vid"], None).await;
    assert_eq!(code, 1, "{del_err}");
    assert_eq!(del_err["status"], json!(404));

    // --human prints readable text (not JSON) and exits 0.
    let human_url = server_url.clone();
    let human_out = tokio::task::spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_motions"))
            .args(["--server", &human_url, "--human", "status"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("run --human status")
    })
    .await
    .unwrap();
    assert_eq!(human_out.status.code(), Some(0));
    let human_txt = String::from_utf8_lossy(&human_out.stdout);
    assert!(human_txt.contains("motions Pipeline Status"), "{human_txt}");

    // Non-TTY bare `motions` prints help and exits 2 without hanging.
    let bare_out = tokio::task::spawn_blocking(|| {
        Command::new(env!("CARGO_BIN_EXE_motions"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("run bare motions")
    })
    .await
    .unwrap();
    assert_eq!(bare_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bare_out.stdout).contains("Usage:"));

    server.abort();
    let _ = fs::remove_dir_all(&work_dir);
}
