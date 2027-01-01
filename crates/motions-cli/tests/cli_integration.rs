//! End-to-end test of the `motions` binary against an in-process workbench server.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::Parser as _;
use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::state::StorageOrigin;
use motions_workbench::{
    AppState, RunPromotionStatus, TrainingRunEntry, TrainingRunMetrics, build_router,
};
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
        segment_kind: motions_core::SegmentKind::Cycle,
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
        not_sure: NotSureFlags { low_confidence_fraction: 0.0, reasons: vec![], missing_required_joints: false },
        rubric: None,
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
}

fn fault_list() -> Value {
    // Clean code metrics -> all side-view LLM faults "no" is consistent with either overall value.
    json!([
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

async fn run_motions_text(server: &str, args: &[&str]) -> (i32, String, String) {
    let mut cmd_args = vec!["--server".to_string(), server.to_string()];
    cmd_args.extend(args.iter().map(|s| s.to_string()));
    let out = tokio::task::spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_motions"))
            .args(&cmd_args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("run motions binary")
    })
    .await
    .expect("join cli task");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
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


#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_parity_fixes_labels_create_next_model_json_submit_and_updates() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_cli_parity_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    let data_dir = work_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_card(&data_dir, "vid_seed_r0", 0, "sha_parity_0");

    // Real tiny mp4 for dataset/testing import
    let mp4 = work_dir.join("sample.mp4");
    let st = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.4", "-r", "10", "-pix_fmt", "yuv420p"])
        .arg(&mp4)
        .status()
        .expect("run ffmpeg");
    assert!(st.success());

    let state = AppState::new(root.clone(), data_dir.clone(), root.join("ui"), root.join("bundle"))
        .expect("create state");
    {
        let mut idx = state.index.write().await;
        idx.videos.push(motions_workbench::state::VideoEntry {
            video_id: "vid_seed".to_string(),
            filename: "sample.mp4".to_string(),
            local_path: mp4.display().to_string(),
            person_id: "person_seed_42".to_string(),
            exercise_id: "bird_dog".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 64,
            height: 64,
            fps: 10.0,
            duration_ms: 400,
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
        });
        idx.save_atomic(&state.index_path).unwrap();
    }
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // 1. labels create without --person-id / --exercise-id auto-fills from video_id.
    let (code, val) = run_motions(
        &server_url,
        "human:cli",
        &["labels", "create", "--video-id", "vid_seed", "--start-ms", "100", "--end-ms", "1500", "--quality", "good"],
        None,
    ).await;
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["person_id"], json!("person_seed_42"));
    assert_eq!(val["exercise_id"], json!("bird_dog"));

    // 2. `label create` alias also works and accepts explicit --person-id override.
    let (code, val2) = run_motions(
        &server_url,
        "human:cli",
        &["label", "create", "--video-id", "vid_seed", "--start-ms", "1600", "--end-ms", "2800", "--quality", "needs_work", "--person-id", "override_p"],
        None,
    ).await;
    assert_eq!(code, 0, "{val2}");
    assert_eq!(val2["person_id"], json!("override_p"));
    assert_eq!(val2["exercise_id"], json!("bird_dog"));

    // 2b. `--status` on labels/label create + agent default proposed.
    let (code, proposed) = run_motions(
        &server_url,
        "human:cli",
        &["labels", "create", "--video-id", "vid_seed", "--start-ms", "3000", "--end-ms", "3600", "--quality", "good", "--status", "proposed"],
        None,
    ).await;
    assert_eq!(code, 0, "{proposed}");
    assert_eq!(proposed["status"], json!("proposed"), "{proposed}");
    let proposed_id = proposed["label_id"].as_str().unwrap().to_string();

    let (code, agent_default) = run_motions(
        &server_url,
        "agent:cli",
        &["label", "create", "--video-id", "vid_seed", "--start-ms", "3700", "--end-ms", "3900", "--quality", "good"],
        None,
    ).await;
    assert_eq!(code, 0, "{agent_default}");
    assert_eq!(agent_default["status"], json!("proposed"), "{agent_default}");

    let (code, agent_accepted) = run_motions(
        &server_url,
        "agent:cli",
        &["label", "create", "--video-id", "vid_seed", "--start-ms", "4000", "--end-ms", "4200", "--quality", "good", "--status", "accepted"],
        None,
    ).await;
    assert_eq!(code, 0, "{agent_accepted}");
    assert_eq!(agent_accepted["status"], json!("accepted"), "{agent_accepted}");

    // 2c. `labels tag` add/list/replace; local validation exit 2; --tags / --tag filters.
    let (code, tagged) = run_motions(
        &server_url,
        "human:cli",
        &["labels", "tag", &proposed_id, "--add", "clean,side_view"],
        None,
    ).await;
    assert_eq!(code, 0, "{tagged}");
    assert_eq!(tagged["updated"][0]["label_id"], json!(proposed_id));
    assert_eq!(tagged["updated"][0]["tags"], json!(["clean", "side_view"]));
    assert_eq!(tagged["errors"], json!([]));

    let (code, filt) = run_motions(&server_url, "human:cli", &["labels", "list", "--tags", "clean"], None).await;
    assert_eq!(code, 0, "{filt}");
    let filt_labels = filt.as_array().unwrap();
    assert_eq!(filt_labels.len(), 1, "{filt}");
    assert_eq!(filt_labels[0]["label_id"], json!(proposed_id));

    let (code, filt_alias) = run_motions(&server_url, "human:cli", &["labels", "list", "--tag", "side_view"], None).await;
    assert_eq!(code, 0, "{filt_alias}");
    assert_eq!(filt_alias.as_array().unwrap().len(), 1);

    let (code, no_match) = run_motions(&server_url, "human:cli", &["labels", "list", "--tags", "missing_tag"], None).await;
    assert_eq!(code, 0, "{no_match}");
    assert_eq!(no_match.as_array().unwrap().len(), 0);

    let (code, replaced) = run_motions(
        &server_url,
        "human:cli",
        &["labels", "tag", &proposed_id, "--set", "final"],
        None,
    ).await;
    assert_eq!(code, 0, "{replaced}");
    assert_eq!(replaced["updated"][0]["tags"], json!(["final"]));

    // None of --add/--remove/--set or mixing --set with --add is local exit 2.
    let (code, no_flags) = run_motions(&server_url, "human:cli", &["labels", "tag", &proposed_id], None).await;
    assert_eq!(code, 2, "{no_flags}");
    let (code, mixed) = run_motions(&server_url, "human:cli", &["labels", "tag", &proposed_id, "--set", "a", "--add", "b"], None).await;
    assert_eq!(code, 2, "{mixed}");

    // Video tags update + --tags / --tag filters.
    let (code, tagged_video) = run_motions(
        &server_url,
        "human:cli",
        &["videos", "update", "vid_seed", "--tags", "clean,side_view"],
        None,
    ).await;
    assert_eq!(code, 0, "{tagged_video}");
    assert_eq!(tagged_video["tags"], json!(["clean", "side_view"]));

    let (code, vlist) = run_motions(&server_url, "human:cli", &["videos", "list", "--tags", "clean"], None).await;
    assert_eq!(code, 0, "{vlist}");
    assert!(vlist.as_array().unwrap().iter().any(|v| v["video_id"] == json!("vid_seed")));
    let (code, vlist_alias) = run_motions(&server_url, "human:cli", &["videos", "list", "--tag", "side_view"], None).await;
    assert_eq!(code, 0, "{vlist_alias}");
    assert_eq!(vlist_alias.as_array().unwrap().len(), 1);
    let (code, vlist_none) = run_motions(&server_url, "human:cli", &["videos", "list", "--tags", "missing_tag"], None).await;
    assert_eq!(code, 0, "{vlist_none}");
    assert_eq!(vlist_none.as_array().unwrap().len(), 0);

    // Extract forwards --pose-model-id / --reextract-mismatched (unknown ID rejected by server).
    let (code, ex_err) = run_motions(
        &server_url,
        "human:cli",
        &["extract", "--pose-model-id", "no_such_pose_model", "--reextract-mismatched"],
        None,
    ).await;
    assert_eq!(code, 1, "{ex_err}");
    assert!(ex_err["error"].as_str().unwrap_or("").contains("no_such_pose_model"), "{ex_err}");

    // 3. `label next` without --model is a clean Usage error (exit 2) on stdout JSON.
    let (code, next_err) = run_motions(&server_url, "human:cli", &["label", "next"], None).await;
    assert_eq!(code, 2, "{next_err}");
    assert!(next_err["error"].as_str().unwrap().contains("--model"), "{next_err}");

    // 4. `label submit --json` inline submission works without temp file.
    let inline_json = json!({
        "model": "human_reviewer",
        "overall": "good",
        "faults": fault_list(),
        "notes": "submitted via inline --json"
    }).to_string();
    let (code, sub) = run_motions(
        &server_url,
        "human:cli",
        &["label", "submit", "vid_seed_r0", "--json", &inline_json],
        None,
    ).await;
    assert_eq!(code, 0, "{sub}");
    assert!(sub.get("label").is_some(), "{sub}");

    // Clap usage check in-process (no subprocess stdout parsing needed):
    let no_src = motions_cli::run_from(["motions", "label", "submit", "vid_seed_r0"]);
    assert_eq!(no_src, 2);
    let conflict = motions_cli::run_from(["motions", "label", "submit", "vid_seed_r0", "--stdin", "--json", "{}"]);
    assert_eq!(conflict, 2);

    // 5. `dataset import --file` alias + --skip-missing.
    let manifest_path = work_dir.join("manifest.json");
    fs::write(&manifest_path, json!({
        "dataset": "cli_alias_ds", "licence": "CC BY 4.0", "commercial_ok": true,
        "videos": [{ "path": work_dir.join("does_not_exist.mp4").to_string_lossy(), "person_id": "p9", "exercise_id": "squat" }]
    }).to_string()).unwrap();
    let mf = manifest_path.to_string_lossy().to_string();
    let (code, dimp) = run_motions(&server_url, "human:cli", &["dataset", "import", "--file", &mf, "--skip-missing"], None).await;
    assert_eq!(code, 0, "{dimp}");

    // 6. `update` bare and `update status` read cached status (no forced network call); `update prefs` updates via server.
    let (code, st1) = run_motions(&server_url, "human:cli", &["update"], None).await;
    assert_eq!(code, 0, "{st1}");
    assert!(st1.get("auto_check").is_some());
    let (code, st2) = run_motions(&server_url, "human:cli", &["update", "status"], None).await;
    assert_eq!(code, 0, "{st2}");
    assert!(st2.get("latest_tag").is_some() || st2.get("current_version").is_some());
    let (code, prefs) = run_motions(&server_url, "human:cli", &["update", "prefs", "--auto-check", "false", "--dismiss", "v1.2.3"], None).await;
    assert_eq!(code, 0, "{prefs}");
    assert_eq!(prefs["auto_check"], json!(false));
    assert_eq!(prefs["dismissed_version"], json!("v1.2.3"));
    let (code, st3) = run_motions(&server_url, "human:cli", &["update", "status"], None).await;
    assert_eq!(code, 0);
    assert_eq!(st3["auto_check"], json!(false));
    assert_eq!(st3["dismissed_version"], json!("v1.2.3"));

    // 7. `testing import --extract` partial failure contract includes imported video info.
    let (code, timp) = run_motions(
        &server_url, "human:cli",
        &["testing", "import", "--path", &mp4.to_string_lossy(), "--exercise-id", "squat", "--extract"],
        None,
    ).await;
    assert_eq!(code, 1, "{timp}");
    assert_eq!(timp["extract_started"], json!(false));
    assert!(timp["video"]["video_id"].as_str().unwrap().starts_with("testvid_"));

    // 8. New TUI tab names accepted by --tab (non-TTY still exits 2 cleanly without clap invalid-value error).
    let tab_ok = motions_cli::Cli::try_parse_from(["motions", "tui", "--tab", "labels"]).is_ok();
    assert!(tab_ok);

    server.abort();
    let _ = fs::remove_dir_all(&work_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_slice_1a_exercises_signals_and_interval_inspect() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_cli_1a_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    let data_dir = work_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    let mp4 = work_dir.join("clip.mp4");
    let st = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "lavfi", "-i",
            "color=c=blue:s=64x64:d=0.4", "-r", "10", "-pix_fmt", "yuv420p",
        ])
        .arg(&mp4)
        .status()
        .expect("run ffmpeg");
    assert!(st.success());

    let state = AppState::new(
        root.clone(),
        data_dir.clone(),
        root.join("ui"),
        root.join("bundle"),
    )
    .expect("create state");

    let dot_path = data_dir.join("dots").join("vid_sig.json");
    fs::create_dir_all(dot_path.parent().unwrap()).unwrap();
    let joint_names: Vec<String> = motions_core::SkeletonId::Coco17
        .joint_names()
        .iter()
        .map(|s| s.to_string())
        .collect();
    let table = motions_core::DotTable {
        header: motions_core::DotTableHeader {
            video_id: "vid_sig".into(),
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
            pose_model_sha256: "b".repeat(64),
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
            video_id: "vid_sig".to_string(),
            filename: "clip.mp4".to_string(),
            local_path: mp4.display().to_string(),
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
            camera_view: Some("side".into()),
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        });
        idx.save_atomic(&state.index_path).unwrap();
    }

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // exercises list includes starter profiles.
    let (code, list) = run_motions(&server_url, "agent:test", &["exercises", "list"], None).await;
    assert_eq!(code, 0, "{list}");
    let items = list["exercises"].as_array().expect("exercises array");
    assert!(items.iter().any(|e| e["exercise_id"] == json!("squat")), "{list}");

    // exercises save local malformed JSON -> exit code 2.
    let (code, bad) = run_motions(
        &server_url,
        "agent:test",
        &["exercises", "save", "--json", "{not valid json"],
        None,
    )
    .await;
    assert_eq!(code, 2, "{bad}");

    let profile = json!({
        "exercise_id": "front_lunge",
        "rubric_version": "1.0.0",
        "title": "Front Lunge",
        "summary": "Forward lunge on the front knee.",
        "skeleton_id": "coco17",
        "camera_views": ["side"],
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
            {"id": "knee_cave", "title": "Knee valgus", "description": "Front knee caves inward", "decided_by": "llm", "target_joints": ["left_knee"]}
        ],
        "profile_contract": 1
    });
    let profile_path = work_dir.join("front_lunge.json");
    fs::write(&profile_path, serde_json::to_vec_pretty(&profile).unwrap()).unwrap();
    let profile_str = profile_path.to_string_lossy().to_string();
    let (code, saved) = run_motions(
        &server_url,
        "agent:test",
        &["exercises", "save", "--file", &profile_str],
        None,
    )
    .await;
    assert_eq!(code, 0, "{saved}");
    assert_eq!(saved["new_rubric_version"], json!("1.0.0"), "{saved}");
    assert!(data_dir.join("exercises/front_lunge.json").is_file());

    // Inline --json save also works (same body returns success).
    let inline = profile.to_string();
    let (code, saved_inline) = run_motions(
        &server_url,
        "agent:test",
        &["exercises", "save", "--json", &inline],
        None,
    )
    .await;
    assert_eq!(code, 0, "{saved_inline}");

    // list surfaces segmentation_mode / profile_source; get returns full profile.
    let (code, list2) = run_motions(&server_url, "agent:test", &["exercises", "list"], None).await;
    assert_eq!(code, 0, "{list2}");
    let lunge = list2["exercises"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["exercise_id"] == json!("front_lunge"))
        .expect("front_lunge listed");
    assert_eq!(lunge["segmentation_mode"], json!("cycle"));
    assert_eq!(lunge["profile_source"], json!("project"));

    let (code, got) = run_motions(&server_url, "agent:test", &["exercises", "get", "front_lunge"], None).await;
    assert_eq!(code, 0, "{got}");
    assert_eq!(got["segmentation"]["mode"], json!("cycle"));
    assert_eq!(got["profile_contract"], json!(1));

    let (code, missing) = run_motions(&server_url, "agent:test", &["exercises", "get", "no_such_profile"], None).await;
    assert_eq!(code, 1, "{missing}");

    // signals compute inline + @file, and malformed JSON -> exit 2.
    let signal_json = json!([{"kind": "builtin", "name": "mean_knee"}]).to_string();
    let (code, sig) = run_motions(
        &server_url,
        "agent:test",
        &["signals", "compute", "--video-id", "vid_sig", "--signals", &signal_json, "--max-points", "3"],
        None,
    )
    .await;
    assert_eq!(code, 0, "{sig}");
    assert_eq!(sig["video_id"], json!("vid_sig"));
    let series = &sig["signals"][0];
    assert_eq!(series["unit"], json!("deg"));
    assert!(series["timestamps_ms"].as_array().unwrap().len() <= 3);
    assert!(series["stats"].is_object());

    let sig_file = work_dir.join("signals.json");
    fs::write(&sig_file, &signal_json).unwrap();
    let sig_arg = format!("@{}", sig_file.to_string_lossy());
    let (code, sig2) = run_motions(
        &server_url,
        "agent:test",
        &["signals", "compute", "--video-id", "vid_sig", "--signals", &sig_arg],
        None,
    )
    .await;
    assert_eq!(code, 0, "{sig2}");
    assert_eq!(sig2["signals"][0]["name"], json!("mean_knee_deg"));

    let (code, bad_sig) = run_motions(
        &server_url,
        "agent:test",
        &["signals", "compute", "--video-id", "vid_sig", "--signals", "[{\"kind\":"],
        None,
    )
    .await;
    assert_eq!(code, 2, "{bad_sig}");

    // reps inspect interval mode routes to POST /api/intervals/inspect.
    let (code, interval) = run_motions(
        &server_url,
        "agent:test",
        &[
            "reps", "inspect", "--video-id", "vid_sig", "--start-ms", "0", "--end-ms", "400",
            "--keyframes", "4", "--include-signals", "--include-labels",
        ],
        None,
    )
    .await;
    assert_eq!(code, 0, "{interval}");
    assert_eq!(interval["segment_kind"], json!("interval"));
    assert!(interval["metrics"].is_object(), "{interval}");
    assert!(interval["signals"].is_array(), "{interval}");
    assert!(interval["labels"].is_array(), "{interval}");

    // Missing rep_id and incomplete interval -> local usage exit 2.
    let (code, usage) = run_motions(&server_url, "agent:test", &["reps", "inspect"], None).await;
    assert_eq!(code, 2, "{usage}");

    // Malformed --segmentation / --intervals also exit 2 locally before job start.
    let (code, bad_seg) = run_motions(
        &server_url,
        "agent:test",
        &["reps", "propose", "--segmentation", "{bad"],
        None,
    )
    .await;
    assert_eq!(code, 2, "{bad_seg}");

    server.abort();
    let _ = fs::remove_dir_all(&work_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_slice_2_3_methods_evaluate_dots_import_and_joint_map() {
    let root = repo_root();
    let work_dir = std::env::temp_dir().join(format!(
        "motions_cli_23_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    let data_dir = work_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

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
            video_id: "vid_dots_import".to_string(),
            filename: "clip.mp4".to_string(),
            local_path: work_dir.join("clip.mp4").display().to_string(),
            person_id: "p_imp".to_string(),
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
        let run_dir = work_dir.join("runs").join("run_cli_eval");
        fs::create_dir_all(run_dir.join("bundle")).unwrap();
        idx.runs.push(TrainingRunEntry {
            run_id: "run_cli_eval".to_string(),
            created_at_ms: 1,
            epochs: 12,
            selected_model: "baseline_2_supervised_tcn".to_string(),
            metrics: TrainingRunMetrics {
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
            status: RunPromotionStatus::KeptAsArchive,
            promotion_note: String::new(),
            method: "builtin".to_string(),
            method_sha256: None,
            method_config: None,
            test_adaptive_reuse: false,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: None,
            device: Some("cpu".to_string()),
            accelerator: None,
            ..Default::default()
        });
        idx.save_atomic(&state.index_path).unwrap();
    }

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // --- methods list / save ---
    let (code, list0) = run_motions(&server_url, "agent:test", &["methods", "list"], None).await;
    assert_eq!(code, 0, "{list0}");
    assert_eq!(list0["methods"].as_array().unwrap().len(), 0);

    let train_py = work_dir.join("train_method.py");
    let export_py = work_dir.join("export_method.py");
    fs::write(&train_py, "def train():\n    return {'ok': True}\n").unwrap();
    fs::write(&export_py, "def export():\n    return {'ok': True}\n").unwrap();

    // Missing train file fails locally as a usage error (exit 2, JSON error envelope).
    let (code, missing) = run_motions(
        &server_url,
        "agent:test",
        &[
            "methods", "save",
            "--name", "cli_method",
            "--train-file", &work_dir.join("missing.py").display().to_string(),
            "--export-file", &export_py.display().to_string(),
        ],
        None,
    )
    .await;
    assert_eq!(code, 2, "{missing}");

    let (code, saved) = run_motions(
        &server_url,
        "agent:test",
        &[
            "methods", "save",
            "--name", "cli_method",
            "--train-file", &train_py.display().to_string(),
            "--export-file", &export_py.display().to_string(),
            "--description", "CLI test method",
            "--packages", "numpy,torch",
        ],
        None,
    )
    .await;
    assert_eq!(code, 0, "{saved}");
    assert_eq!(saved["metadata"]["name"], json!("cli_method"));
    assert_eq!(saved["metadata"]["packages"], json!(["numpy", "torch"]));
    assert_eq!(saved["metadata"]["method_sha256"].as_str().unwrap().len(), 64);
    assert!(data_dir.join("methods/cli_method/method.json").is_file());

    let (code, list1) = run_motions(&server_url, "agent:test", &["methods", "list"], None).await;
    assert_eq!(code, 0, "{list1}");
    assert!(
        list1["methods"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == json!("cli_method")),
        "{list1}"
    );

    // --- dots import (external landmark JSON merged with video_id) ---
    let anchors = json!({
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12
    });
    let landmarks = json!({
        "source": {
            "model_id": "test_ext",
            "model_version": "1.0.0",
            "licence": "MIT",
            "commercial_ok": false,
            "source_skeleton_name": "custom17"
        },
        "coordinate_space": "normalized",
        "joint_map": anchors,
        "frames": [
            {
                "timestamp_ms": 0,
                "keypoints": (0..17).map(|i| json!({"x": 0.25 + (i as f64) * 0.01, "y": 0.5, "score": 0.9})).collect::<Vec<_>>()
            },
            {
                "timestamp_ms": 100,
                "keypoints": (0..17).map(|i| json!({"x": 0.26 + (i as f64) * 0.01, "y": 0.5, "score": 0.9})).collect::<Vec<_>>()
            }
        ]
    });
    let landmarks_path = work_dir.join("landmarks.json");
    fs::write(&landmarks_path, serde_json::to_vec_pretty(&landmarks).unwrap()).unwrap();
    let (code, imported) = run_motions(
        &server_url,
        "agent:test",
        &[
            "dots", "import",
            "--video-id", "vid_dots_import",
            "--file", &landmarks_path.display().to_string(),
        ],
        None,
    )
    .await;
    assert_eq!(code, 0, "{imported}");
    assert_eq!(imported["video_id"], json!("vid_dots_import"));
    assert_eq!(imported["frame_count"], json!(2));
    assert_eq!(imported["pose_model_id"], json!("external:test_ext"));
    assert!(imported["job_id"].is_string(), "{imported}");
    let dot_path = data_dir.join("dots/vid_dots_import.json");
    assert!(dot_path.is_file());
    let dot_table: motions_core::DotTable =
        serde_json::from_slice(&fs::read(&dot_path).unwrap()).unwrap();
    assert_eq!(dot_table.header.source_joint_map.as_ref().unwrap().get("left_shoulder"), Some(&5));
    assert!(dot_table.header.source_landmarks_sha256.is_some());
    assert!((dot_table.frames[0].keypoints[5].x - 19.2).abs() < 0.01);

    // A second import without overwrite is rejected by the server.
    let (code, dup) = run_motions(
        &server_url,
        "agent:test",
        &[
            "dots", "import",
            "--video-id", "vid_dots_import",
            "--file", &landmarks_path.display().to_string(),
        ],
        None,
    )
    .await;
    assert_eq!(code, 1, "{dup}");
    assert!(dup["error"].as_str().unwrap_or("").contains("overwrite"), "{dup}");

    // --- runs evaluate ---
    let (code, started) = run_motions(
        &server_url,
        "agent:test",
        &["runs", "evaluate", "run_cli_eval", "--split", "val"],
        None,
    )
    .await;
    assert_eq!(code, 0, "{started}");
    assert_eq!(started["run_id"], json!("run_cli_eval"));
    assert_eq!(started["split"], json!("val"));
    assert!(started["job_id"].is_string(), "{started}");

    let (code, missing_run) = run_motions(
        &server_url,
        "agent:test",
        &["runs", "evaluate", "run_does_not_exist", "--split", "val"],
        None,
    )
    .await;
    assert_eq!(code, 1, "{missing_run}");
    assert_eq!(missing_run["status"], json!(404));

    // --- models register with joint_map + source_keypoint_count ---
    let onnx = work_dir.join("fake_pose.onnx");
    fs::write(&onnx, b"not-a-real-onnx-but-hashable").unwrap();
    let joint_map_path = work_dir.join("joint_map.json");
    fs::write(&joint_map_path, anchors.to_string()).unwrap();
    let (code, registered) = run_motions(
        &server_url,
        "agent:test",
        &[
            "models", "register",
            "--model-id", "joint_model",
            "--local-path", &onnx.display().to_string(),
            "--skeleton-id", "coco17",
            "--licence", "Apache-2.0",
            "--input-size", "1,3,256,256",
            "--joint-map", &format!("@{}", joint_map_path.display()),
            "--source-keypoint-count", "17",
        ],
        None,
    )
    .await;
    assert_eq!(code, 0, "{registered}");
    assert_eq!(registered["model_id"], json!("joint_model"));
    assert_eq!(registered["joint_map"], anchors);
    assert_eq!(registered["source_keypoint_count"], json!(17));

    // Malformed local JSON args exit 2 before hitting the server.
    let (code, bad_jm) = run_motions(
        &server_url,
        "agent:test",
        &[
            "models", "register",
            "--model-id", "bad_joint",
            "--local-path", &onnx.display().to_string(),
            "--joint-map", "{bad json",
        ],
        None,
    )
    .await;
    assert_eq!(code, 2, "{bad_jm}");

    let (code, bad_cfg) = run_motions(
        &server_url,
        "agent:test",
        &["train", "--config", "{bad json"],
        None,
    )
    .await;
    assert_eq!(code, 2, "{bad_cfg}");

    server.abort();
    let _ = fs::remove_dir_all(&work_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adr036_cli_device_accelerator_and_setup_command_chain() {
    let captured: std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let cap = captured.clone();
    let app = axum::Router::new().fallback(
        move |uri: axum::http::Uri, body: axum::body::Bytes| {
            let cap = cap.clone();
            async move {
                let path = uri.path().to_string();
                let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                cap.lock().unwrap().push((path.clone(), v));
                match path.as_str() {
                    "/api/jobs/train" => axum::Json(json!({ "job_id": "j_train", "ok": true })),
                    "/api/environment/setup-python" => {
                        axum::Json(json!({ "job_id": "j_py", "ok": true, "kind": "setup_python" }))
                    }
                    "/api/environment/accelerator/check" => axum::Json(json!({
                        "ok": true,
                        "accelerator": {
                            "state": "detected_not_usable",
                            "kind": "cuda",
                            "name": "NVIDIA GeForce RTX 4070",
                            "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
                            "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
                            "fix": {
                                "action": "setup_python",
                                "cuda": "cuda",
                                "cuda_channel": "auto",
                                "recreate": false
                            },
                            "selftest": "not_run",
                            "torch_version": "2.16.0+cpu"
                        },
                        "python_training_ready": true,
                        "gpu_available": false
                    })),
                    "/api/runs" => axum::Json(json!({
                        "runs": [{
                            "run_id": "run_0001",
                            "device": "cuda",
                            "status": "promoted",
                            "winner": "baseline_2_supervised_tcn",
                            "git_commit": "abc1234",
                            "metrics": { "combined_score": 1.25 }
                        }],
                        "total": 1
                    })),
                    "/api/pipeline/status" => axum::Json(json!({
                        "steps": [],
                        "accelerator": {
                            "state": "detected_not_usable",
                            "kind": "cuda",
                            "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
                            "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
                            "fix": {
                                "action": "setup_python",
                                "cuda": "cuda",
                                "cuda_channel": "auto",
                                "recreate": false
                            }
                        }
                    })),
                    _ => axum::Json(json!({})),
                }
            }
        },
    );
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let server_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // motions train --device cuda posts device to /api/jobs/train.
    let (code, out) = run_motions(
        &server_url,
        "agent:test",
        &["train", "--device", "cuda"],
        None,
    )
    .await;
    assert_eq!(code, 0, "{out}");
    let train_req = captured
        .lock()
        .unwrap()
        .iter()
        .find(|(p, _)| p == "/api/jobs/train")
        .cloned()
        .expect("train request captured");
    assert_eq!(train_req.1["device"], json!("cuda"));

    // setup python posts cuda_channel and allow_downgrade.
    let (code, out) = run_motions(
        &server_url,
        "agent:test",
        &[
            "setup", "python", "--cuda", "cuda", "--cuda-channel", "cu128", "--allow-downgrade",
        ],
        None,
    )
    .await;
    assert_eq!(code, 0, "{out}");
    let setup_req = captured
        .lock()
        .unwrap()
        .iter()
        .find(|(p, _)| p == "/api/environment/setup-python")
        .cloned()
        .expect("setup-python request captured");
    assert_eq!(setup_req.1["cuda"], json!("cuda"));
    assert_eq!(setup_req.1["cuda_channel"], json!("cu128"));
    assert_eq!(setup_req.1["allow_downgrade"], json!(true));
    assert_eq!(setup_req.1["recreate"], json!(false));

    // setup check hits the accelerator re-check endpoint and reports the server label.
    let (code, check) = run_motions(&server_url, "agent:test", &["setup", "check"], None).await;
    assert_eq!(code, 0, "{check}");
    assert_eq!(check["accelerator"]["state"], json!("detected_not_usable"));
    assert_eq!(
        check["accelerator"]["label"],
        json!("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only")
    );
    assert!(
        captured
            .lock()
            .unwrap()
            .iter()
            .any(|(p, _)| p == "/api/environment/accelerator/check")
    );

    let (code, human_check, stderr) = run_motions_text(&server_url, &["--human", "setup", "check"]).await;
    assert_eq!(code, 0, "{human_check} {stderr}");
    assert!(
        human_check.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"),
        "{human_check}"
    );
    assert!(human_check.contains("motions setup check"), "{human_check}");

    // runs list --human shows the DEVICE column.
    let (code, human_runs, stderr) = run_motions_text(&server_url, &["--human", "runs", "list"]).await;
    assert_eq!(code, 0, "{human_runs} {stderr}");
    assert!(human_runs.contains("DEVICE"), "{human_runs}");
    assert!(human_runs.contains("cuda"), "{human_runs}");

    // status --human renders the accelerator label and Try again hint.
    let (code, human_status, stderr) = run_motions_text(&server_url, &["--human", "status"]).await;
    assert_eq!(code, 0, "{human_status} {stderr}");
    assert!(
        human_status.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"),
        "{human_status}"
    );
    assert!(human_status.contains("motions setup check"), "{human_status}");

    server.abort();
}
