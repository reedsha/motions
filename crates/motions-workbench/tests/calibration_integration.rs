//! Step 6 integration test: gold import (inline & file, with & without rep_id),
//! coexistence of gold ground truth with agent submissions in both import orders,
//! calibration endpoint, apply=true rubric auto-disable on a temp rubric copy, and
//! GET latest calibration report.

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
use motions_workbench::evidence::{CardFiles, NotSureFlags, RepCardMetrics, RepTaskCard, TiledKeyframe};
use motions_workbench::rubrics::Rubric;
use motions_workbench::state::{ProjectIndex, StorageOrigin, VideoEntry, now_ms};
use motions_workbench::{AppState, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};


fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn temp_workdir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "motions_calib_it_{}_{}",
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

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> RawResponse {
    let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Motions-Actor: agent:calib_it\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();

    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head_str = String::from_utf8_lossy(&raw[..sep]).to_string();
    let mut lines = head_str.lines();
    let status: u16 = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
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

fn write_video_and_cards(
    data_dir: &Path,
    idx_videos: &mut Vec<VideoEntry>,
    video_id: &str,
    person_id: &str,
    num_reps: usize,
) -> Vec<String> {
    let rep_ids = Vec::new();
    let mut rep_ids = rep_ids;
    for i in 0..num_reps {
        let rep_id = format!("{video_id}_r{i}");
        rep_ids.push(rep_id.clone());
        let dir = data_dir.join("label_tasks").join(&rep_id);
        fs::create_dir_all(&dir).unwrap();
        let start = 100 + (i as u64) * 1200;
        let rep = RepSegment {
            index: i,
            start_ms: start,
            peak_ms: start + 500,
            end_ms: start + 1000,
            start_frame: 3,
            peak_frame: 18,
            end_frame: 33,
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
                duration_ms: 1000,
                descent_ms: 500,
                ascent_ms: 500,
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
                    timestamp_ms: start + (tile as u64 - 1) * 110,
                    phase: KeyframePhase::Peak,
                })
                .collect(),
        };
        let rubric_json = motions_workbench::evidence::build_task_rubric_json(
            &repo_root().join("rubrics"),
            "squat",
            &card_metrics.rep,
            &card_metrics.metrics,
        )
        .unwrap();
        let task = RepTaskCard {
            task_version: 1,
            rep_id: rep_id.clone(),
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
                reference: None,
            },
            not_sure: NotSureFlags { low_confidence_fraction: 0.0, reasons: vec![], missing_required_joints: false },
            rubric: rubric_json,
            warnings: vec![],
            card_sha256: format!("sha_{rep_id}"),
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

    idx_videos.push(VideoEntry {
        video_id: video_id.to_string(),
        filename: format!("{video_id}.mp4"),
        local_path: format!("/tmp/{video_id}.mp4"),
        person_id: person_id.to_string(),
        exercise_id: "squat".to_string(),
        split: Split::Train,
        is_reference: false,
        width: 320,
        height: 240,
        fps: 30.0,
        duration_ms: 5000,
        dot_table_path: None,
        imported_at_ms: now_ms(),
        dataset: Some("gold_fixture".to_string()),
        licence: Some("CC-BY-4.0".to_string()),
        commercial_ok: Some(true),
        camera_view: None,
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    });
    rep_ids
}

fn agent_submission(rep_id: &str, model: &str, knee_valgus_yes: bool, heel_lift_yes: bool) -> Value {
    let kv = if knee_valgus_yes { "yes" } else { "no" };
    let hl = if heel_lift_yes { "yes" } else { "no" };
    json!({
        "model": model,
        "prompt_version": "v1",
        "rubric_version": "1.0.0",
        "card_sha256": format!("sha_{rep_id}"),
        "overall": if knee_valgus_yes || heel_lift_yes { "needs_work" } else { "good" },
        "faults": [
            {"fault_id": "knee_valgus", "verdict": kv, "confidence": 0.9, "evidence_frame": if knee_valgus_yes { json!(5) } else { Value::Null }, "reason": "Agent knee alignment assessment"},
            {"fault_id": "heel_lift", "verdict": hl, "confidence": 0.9, "evidence_frame": if heel_lift_yes { json!(5) } else { Value::Null }, "reason": "Agent heel contact assessment"},
            {"fault_id": "rounded_back", "verdict": "no", "confidence": 0.9, "evidence_frame": Value::Null, "reason": "Back looks neutral on tiles"}
        ]
    })
}

fn gold_entry(video_id: &str, rep_id: Option<&str>, start_ms: u64, end_ms: u64, knee_yes: bool) -> Value {
    json!({
        "rep_id": rep_id,
        "video_id": video_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "overall": if knee_yes { "needs_work" } else { "good" },
        "faults": [
            {"fault_id": "knee_valgus", "verdict": if knee_yes { "yes" } else { "no" }, "reason": "Expert physio knee verdict"},
            {"fault_id": "heel_lift", "verdict": "no"},
            {"fault_id": "rounded_back", "verdict": "no"}
        ],
        "notes": "expert gold note"
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gold_import_calibration_apply_and_report_end_to_end() {
    let work = temp_workdir();
    let repo_dir = work.join("repo");
    let data_dir = work.join("data");
    fs::create_dir_all(repo_dir.join("rubrics")).unwrap();
    fs::create_dir_all(&data_dir).unwrap();
    let src_rubric = repo_root().join("rubrics/squat.json");
    let dst_rubric = repo_dir.join("rubrics/squat.json");
    fs::copy(&src_rubric, &dst_rubric).unwrap();
    let original_rubric_text = fs::read_to_string(&dst_rubric).unwrap();

    let mut state = AppState::new(
        repo_dir.clone(),
        data_dir.clone(),
        repo_root().join("ui"),
        repo_root().join("bundle"),
    )
    .unwrap();
    state.repo_root = repo_dir.clone();

    {
        let mut idx = state.index.write().await;
        write_video_and_cards(&data_dir, &mut idx.videos, "vid_ga", "person_a", 3);
        write_video_and_cards(&data_dir, &mut idx.videos, "vid_gb", "person_b", 3);
        write_video_and_cards(&data_dir, &mut idx.videos, "vid_gc", "person_c", 1);
        idx.save_atomic(&state.index_path).unwrap();
    }

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // 1. No report yet -> GET calibration is 404.
    let before = http_req(addr, "GET", "/api/label-tasks/calibration", None).await;
    assert_eq!(before.status, 404);

    // 2. Agent submissions first on vid_ga_r0..2 and vid_gb_r0..2:
    // knee_valgus alternates yes/no and matches gold; heel_lift agent says "yes" (gold says "no" -> fails calibration).
    for (i, rid) in ["vid_ga_r0", "vid_ga_r1", "vid_ga_r2", "vid_gb_r0", "vid_gb_r1", "vid_gb_r2"]
        .iter()
        .enumerate()
    {
        let kv_yes = i % 2 == 1;
        let r = http_req(
            addr,
            "POST",
            &format!("/api/label-tasks/{rid}/submit"),
            Some(&agent_submission(rid, "agent-model-1", kv_yes, true)),
        )
        .await;
        assert_eq!(r.status, 200, "agent submit failed: {}", String::from_utf8_lossy(&r.body));
        assert_eq!(r.json()["status"], json!("proposed"));
    }

    // 3. Import gold inline for those 6 (rep_id supplied) -> matches existing labels, preserves submissions.
    let mut gold_list: Vec<Value> = Vec::new();
    for (i, rid) in ["vid_ga_r0", "vid_ga_r1", "vid_ga_r2", "vid_gb_r0", "vid_gb_r1", "vid_gb_r2"]
        .iter()
        .enumerate()
    {
        let vid = if rid.starts_with("vid_ga") { "vid_ga" } else { "vid_gb" };
        let local_i = (i % 3) as u64;
        gold_list.push(gold_entry(vid, Some(rid), 100 + local_i * 1200, 1100 + local_i * 1200, i % 2 == 1));
    }
    let imp = http_req(
        addr,
        "POST",
        "/api/labels/gold/import",
        Some(&json!({ "labels": gold_list })),
    )
    .await;
    assert_eq!(imp.status, 200, "gold import failed: {}", String::from_utf8_lossy(&imp.body));
    assert_eq!(imp.json()["imported"], json!(6));
    assert_eq!(imp.json()["updated"], json!(6));
    assert_eq!(imp.json()["created"], json!(0));

    // Persisted to project_index.json on disk with gold_reference + submissions coexisting.
    let disk_idx: ProjectIndex =
        serde_json::from_str(&fs::read_to_string(state.index_path.clone()).unwrap()).unwrap();
    let disk_lbl = disk_idx
        .labels
        .iter()
        .find(|l| l.rep_id.as_deref() == Some("vid_ga_r1"))
        .unwrap();
    assert_eq!(disk_lbl.status, motions_workbench::LabelStatus::Gold);
    assert!(disk_lbl.gold_reference.is_some());
    assert_eq!(disk_lbl.submissions.len(), 1);

    let labels = http_req(addr, "GET", "/api/labels", None).await.json();
    for l in labels.as_array().unwrap() {
        if l["rep_id"] == json!("vid_ga_r1") || l["rep_id"] == json!("vid_gb_r2") {
            assert_eq!(l["status"], json!("gold"));
            assert_eq!(l["source"], json!("dataset_expert"));
            assert!(l["gold_reference"].is_object());
            assert_eq!(l["submissions"].as_array().unwrap().len(), 1, "agent submissions preserved on gold import");
            assert_eq!(l["submissions"][0]["model"], json!("agent-model-1"));
        }
    }

    // 4. Gold FIRST for vid_gc_r0 (imported via file path as bare JSON array, without rep_id -> matched by interval),
    //    then agent votes AFTER -> status stays gold, gold_reference & submissions coexist.
    let vid_gc_start = 100u64;
    let gold_file = work.join("gold_vid_gc.json");
    fs::write(
        &gold_file,
        serde_json::to_vec_pretty(&json!([gold_entry("vid_gc", None, vid_gc_start, vid_gc_start + 1000, true)])).unwrap(),
    )
    .unwrap();
    let imp_file = http_req(
        addr,
        "POST",
        "/api/labels/gold/import",
        Some(&json!({ "path": gold_file.to_string_lossy() })),
    )
    .await;
    assert_eq!(imp_file.status, 200, "file gold import failed: {}", String::from_utf8_lossy(&imp_file.body));
    assert_eq!(imp_file.json()["imported"], json!(1));
    // Matches either the card rep_id via interval lookup or interval label.
    let gc_labels = http_req(addr, "GET", "/api/labels", None).await.json();
    let gc_lbl = gc_labels
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["video_id"] == json!("vid_gc") && l["start_ms"] == json!(100))
        .expect("vid_gc gold label exists");
    let gc_rep_id = gc_lbl["rep_id"].as_str().expect("linked to card rep_id").to_string();
    assert_eq!(gc_rep_id, "vid_gc_r0");

    let post_vote = http_req(
        addr,
        "POST",
        &format!("/api/label-tasks/{gc_rep_id}/submit"),
        Some(&agent_submission(&gc_rep_id, "agent-model-after-gold", true, true)),
    )
    .await;
    assert_eq!(post_vote.status, 200, "{}", String::from_utf8_lossy(&post_vote.body));
    assert_eq!(post_vote.json()["label"]["status"], json!("gold"), "submitting on a gold label keeps gold status");
    assert_eq!(post_vote.json()["label"]["source"], json!("dataset_expert"));
    assert_eq!(post_vote.json()["label"]["submissions"].as_array().unwrap().len(), 1);
    assert!(post_vote.json()["label"]["gold_reference"].is_object());

    // 5. Validation failures on gold import (all-or-nothing 400).
    for bad_labels in [
        vec![json!({"video_id": "does_not_exist", "start_ms": 0, "end_ms": 500, "overall": "good", "faults": []})],
        vec![json!({"video_id": "vid_ga", "start_ms": 0, "end_ms": 500, "overall": "good", "faults": [{"fault_id": "not_a_fault", "verdict": "yes"}]})],
        vec![json!({"video_id": "vid_ga", "start_ms": 0, "end_ms": 500, "overall": "okay", "faults": []})],
        // Atomic: valid + invalid together -> 400 and valid one NOT imported.
        vec![
            gold_entry("vid_ga", Some("vid_ga_r0"), 100, 1100, true),
            json!({"video_id": "vid_missing", "start_ms": 0, "end_ms": 500, "overall": "good", "faults": []}),
        ],
    ] {
        let r = http_req(addr, "POST", "/api/labels/gold/import", Some(&json!({ "labels": bad_labels }))).await;
        assert_eq!(r.status, 400, "expected 400 for invalid gold labels: {}", String::from_utf8_lossy(&r.body));
    }

    // 6. Calibrate (apply=false first): person-level tune/check split and per-fault metrics.
    let cal = http_req(
        addr,
        "POST",
        "/api/label-tasks/calibrate",
        Some(&json!({ "exercise_id": "squat", "kappa_threshold": 0.60, "min_samples": 1, "apply": false })),
    )
    .await;
    assert_eq!(cal.status, 200, "calibrate failed: {}", String::from_utf8_lossy(&cal.body));
    let report = cal.json();
    let tune_people = report["tune_people"].as_array().unwrap();
    let check_people = report["check_people"].as_array().unwrap();
    assert!(!tune_people.is_empty() && !check_people.is_empty(), "3 people -> non-empty tune & check halves");
    for tp in tune_people {
        assert!(!check_people.contains(tp), "person leaked between tune and check");
    }
    let metrics = report["metrics"].as_array().unwrap();
    let kv_m = metrics.iter().find(|m| m["fault_id"] == json!("knee_valgus")).unwrap();
    assert_eq!(kv_m["decided_by"], json!("llm"));
    assert!((kv_m["cohen_kappa"].as_f64().unwrap() - 1.0).abs() < 1e-5, "agent knee_valgus matches gold 100%: {kv_m}");
    assert_eq!(kv_m["recommended_enabled"], json!(true));
    let hl_m = metrics.iter().find(|m| m["fault_id"] == json!("heel_lift")).unwrap();
    assert!(hl_m["cohen_kappa"].as_f64().unwrap() < 0.60);
    assert_eq!(hl_m["recommended_enabled"], json!(false));
    assert!(metrics.iter().any(|m| m["fault_id"] == json!("overall")));

    // Rubric file must NOT have been modified by apply=false.
    assert_eq!(fs::read_to_string(&dst_rubric).unwrap(), original_rubric_text);

    // 7. Calibrate with apply=true -> disables heel_lift (failing LLM fault), preserves everything else.
    let cal_apply = http_req(
        addr,
        "POST",
        "/api/label-tasks/calibrate",
        Some(&json!({ "exercise_id": "squat", "kappa_threshold": 0.60, "min_samples": 1, "apply": true })),
    )
    .await;
    assert_eq!(cal_apply.status, 200);
    let applied_report = cal_apply.json();
    assert_eq!(applied_report["applied"], json!(true));
    let disabled = applied_report["disabled_faults"].as_array().unwrap();
    assert!(disabled.iter().any(|d| d["fault_id"] == json!("heel_lift")), "heel_lift recorded in disabled_faults: {disabled:?}");
    assert!(!disabled.iter().any(|d| d["fault_id"] == json!("knee_valgus")));

    // apply=true writes layered overrides to <data_dir>/exercises/, never mutating repo_root/rubrics/.
    assert_eq!(
        fs::read_to_string(&dst_rubric).unwrap(),
        original_rubric_text,
        "apply=true must leave repo_root/rubrics/squat.json byte-identical"
    );
    assert!(!repo_dir.join("rubrics").join("squat.json.tmp").exists());
    let override_profile_path = data_dir.join("exercises/squat.json");
    assert!(override_profile_path.is_file(), "layered profile override written to <data_dir>/exercises/");
    let updated_rubric: Rubric = serde_json::from_str(&fs::read_to_string(&override_profile_path).unwrap()).unwrap();
    updated_rubric.validate().unwrap();
    assert!(!updated_rubric.fault("heel_lift").unwrap().auto_label_enabled);
    assert!(updated_rubric.fault("knee_valgus").unwrap().auto_label_enabled);
    assert!(updated_rubric.fault("rounded_back").unwrap().auto_label_enabled);
    assert_eq!(updated_rubric.faults.len(), 6);
    for f in &updated_rubric.faults {
        assert!(f.target_joints.as_ref().is_some_and(|j| !j.is_empty()), "target_joints preserved on {}", f.id);
    }
    // Effective rubric via layered GET /api/rubrics/squat reflects the override.
    let get_r = http_req(addr, "GET", "/api/rubrics/squat", None).await;
    assert_eq!(get_r.status, 200);
    let get_r_json = get_r.json();
    let heel_json = get_r_json["faults"].as_array().unwrap().iter().find(|f| f["id"] == json!("heel_lift")).unwrap();
    assert_eq!(heel_json["auto_label_enabled"], json!(false));
    assert!(!data_dir.join("rubrics/squat.json").exists(), "apply=true must not create Layer 2 data_dir/rubrics files");

    // 8. GET /api/label-tasks/calibration returns saved report identical to last calibrate response.
    let get_cal = http_req(addr, "GET", "/api/label-tasks/calibration", None).await;
    assert_eq!(get_cal.status, 200);
    assert_eq!(get_cal.json(), applied_report);
    assert!(data_dir.join("calibration_report.json").is_file());

    server_handle.abort();
    let _ = fs::remove_dir_all(&work);
}
