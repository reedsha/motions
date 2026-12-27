//! HTTP & WebSocket API routes for the local `motions` workbench (`axum 0.8`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path as FsPath, PathBuf};
use std::process::Stdio;

use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, Path, Query, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post, put};
use axum::{Json, Router};
use motions_core::{
    AngleRuleEvaluator, CoordinateSpace, DotTableFrame, ExerciseId, SkeletonId, Split,
    assign_person_splits, build_window,
};
use motions_inference::{
    OneStageFormat, OneStageOnnxPoseBackend, extract_dot_table, probe_video, read_dot_table,
    verify_bundle, write_dot_table,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

use crate::autolabel;
use crate::calibration;
use crate::evidence::{
    self, BuildVideoOptions, CardFileError, EvidenceBuilder,
};
use crate::labeling;
use crate::rubrics;
use crate::state::{
    AppState, JobStatus, LabelSource, LabelStatus, LiveSession, ModelEntry, ProjectIndex, RepLabel,
    VideoEntry, WorkbenchSettings, downloadable_seeing_models, now_ms,
};

/// Builds the complete `axum` router (API + WebSocket + offline `ui/` static files).
pub fn build_router(state: AppState) -> Router {
    let ui_dir = state.ui_dir.clone();
    Router::new()
        .route("/api/health", get(health))
        .route("/api/pipeline/status", get(get_pipeline_status))
        .route("/api/index", get(get_index))
        .route("/api/videos/import", post(import_video))
        .route("/api/datasets/import", post(import_dataset))
        .route("/api/videos/upload", post(upload_video))
        .route("/api/videos/{id}", patch(update_video))
        .route("/api/videos/{id}/stream", get(stream_video))
        .route("/api/videos/{id}/dots", get(get_video_dots))
        .route("/api/splits/auto", post(auto_assign_splits))
        .route("/api/splits/lock", post(lock_splits))
        .route("/api/jobs/reps", post(start_reps_job))
        .route("/api/reps", get(list_reps_cards))
        .route("/api/rubrics", get(rubrics::list_rubrics))
        .route("/api/rubrics/{exercise_id}", get(rubrics::get_rubric))
        .route("/api/label-tasks/next", get(labeling::next_label_task))
        .route("/api/label-tasks/summary", get(labeling::label_tasks_summary))
        .route("/api/label-tasks/calibrate", post(calibration::calibrate_labels))
        .route("/api/label-tasks/calibration", get(calibration::get_calibration_report))
        .route("/api/label-tasks/{rep_id}/submit", post(labeling::submit_label_task))
        .route("/api/label-tasks/{rep_id}/files/{name}", get(serve_label_task_file))
        .route("/api/labels", get(labeling::list_labels_filtered).post(create_label))
        .route("/api/labels/gold/import", post(calibration::import_gold_labels))
        .route("/api/labels/{id}", delete(delete_label))
        .route("/api/labels/{id}/resolve", post(labeling::resolve_label))
        .route("/api/models", get(list_models))
        .route("/api/models/register", post(register_model))
        .route("/api/models/catalog", get(list_model_catalog))
        .route("/api/models/download", post(start_download_model_job))
        .route("/api/models/active", put(set_active_model))
        .route("/api/jobs", get(list_jobs))
        .route("/api/jobs/{id}", get(get_job))
        .route("/api/jobs/extract", post(start_extract_job))
        .route("/api/jobs/train", post(start_train_job))
        .route("/api/jobs/autolabel", post(autolabel::start_autolabel_job))
        .route("/ws/jobs/{id}", get(ws_job_logs))
        .route("/api/benchmark", get(get_benchmark))
        .route("/api/bundle/verify", get(api_verify_bundle))
        .route("/api/bundle/load", post(api_load_bundle))
        .route("/api/settings", get(get_settings).put(update_settings))
        .route("/api/settings/schema", get(get_settings_schema))
        .route("/api/settings/reset", post(reset_settings))
        .route("/api/agent-log", get(get_agent_log))
        .route("/api/evaluate/frame", post(evaluate_frame))
        .route("/ws/live", get(ws_live))
        .fallback_service(ServeDir::new(ui_dir))
        .layer(from_fn_with_state(state.clone(), audit_log_middleware))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    let bundle_loaded = state.judging.lock().expect("judging mutex").is_some();
    Json(serde_json::json!({
        "ok": true,
        "bridge_version": motions_core::BRIDGE_VERSION,
        "bundle_loaded": bundle_loaded,
        "bundle_info": state.bundle_info.lock().expect("bundle_info mutex").clone(),
        "local_only": true,
    }))
}

async fn get_index(State(state): State<AppState>) -> impl IntoResponse {
    let idx = state.index.read().await;
    let split_health = idx.split_health();
    Json(serde_json::json!({
        "videos": idx.videos,
        "labels": idx.labels,
        "models": idx.models,
        "downloadable_models": downloadable_seeing_models(),
        "active_pose_model_id": idx.active_pose_model_id,
        "active_bundle_dir": idx.active_bundle_dir,
        "split_health": split_health,
        "test_split_locked": idx.test_split_locked,
    }))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStep {
    pub id: String,
    pub title: String,
    pub done: bool,
    pub blocked_reason: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineNextAction {
    pub step_id: String,
    pub command: String,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStatus {
    pub steps: Vec<PipelineStep>,
    pub next_action: Option<PipelineNextAction>,
}

/// Computes deterministic Training-pipeline readiness and the exact next CLI command.
pub fn compute_pipeline_status(
    idx: &ProjectIndex,
    benchmark_exists: bool,
    bundle_loaded: bool,
    videos_with_reps_cards: usize,
) -> PipelineStatus {
    let seeing_model_done = idx.active_pose_model_id.as_ref().is_some_and(|aid| {
        idx.models
            .iter()
            .any(|m| m.model_id == *aid && m.local_path.as_deref().is_some_and(|p| !p.trim().is_empty()))
    });

    let video_count = idx.videos.len();
    let videos_done = video_count >= 1;

    let videos_with_dots = idx
        .videos
        .iter()
        .filter(|v| v.dot_table_path.as_deref().is_some_and(|p| !p.trim().is_empty()))
        .count();
    let dots_done = videos_done && videos_with_dots == video_count;

    let split_health = idx.split_health();
    let count_in_split = |split: Split| -> usize {
        split_health
            .summary
            .as_ref()
            .and_then(|s| s.recordings_per_split.get(&split).copied())
            .unwrap_or(0)
    };
    let train_count = count_in_split(Split::Train);
    let val_count = count_in_split(Split::Val);
    let test_count = count_in_split(Split::Test);
    let splits_done = split_health.ok && train_count > 0 && test_count > 0;

    let label_count = idx.labels.len();
    let accepted_label_count = idx
        .labels
        .iter()
        .filter(|l| matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold))
        .count();
    let labels_done = accepted_label_count >= 1;
    let trained_done = benchmark_exists;
    let bundle_done = bundle_loaded;

    let mut entries: Vec<(PipelineStep, String, String)> = Vec::with_capacity(8);
    let mut push = |id: &str,
                    title: &str,
                    done: bool,
                    blocked_reason: Option<String>,
                    detail: String,
                    command: &str,
                    explanation: &str| {
        entries.push((
            PipelineStep {
                id: id.to_string(),
                title: title.to_string(),
                done,
                blocked_reason: if done { None } else { blocked_reason },
                detail,
            },
            command.to_string(),
            explanation.to_string(),
        ));
    };

    let seeing_detail = match &idx.active_pose_model_id {
        Some(aid) if seeing_model_done => format!("Active seeing model registered: {aid}."),
        Some(aid) => {
            format!("active_pose_model_id is '{aid}' but no matching registered model file was found.")
        }
        None => "No active pose model registered.".to_string(),
    };
    push(
        "seeing_model",
        "Register an active seeing (pose) model",
        seeing_model_done,
        None,
        seeing_detail,
        "motions models download movenet_lightning --wait",
        "Download, SHA-256 verify, and activate the Apache-2.0 MoveNet Lightning pose model (or run `motions models register` for a local ONNX file).",
    );

    push(
        "videos",
        "Import videos",
        videos_done,
        (!videos_done).then(|| "Import at least one video before extracting dot tables.".to_string()),
        if videos_done {
            format!("{video_count} video(s) imported.")
        } else {
            "No videos imported yet.".to_string()
        },
        "motions videos import --path ./video.mp4 --person-id person_01 --exercise-id squat",
        "Import a local video with its person and exercise IDs (replace path and IDs; or use `motions dataset import --manifest <file>`).",
    );

    push(
        "dots",
        "Extract body-dot tables",
        dots_done,
        (!dots_done && !videos_done)
            .then(|| "Import at least one video first so there are dot tables to extract.".to_string()),
        format!("{videos_with_dots}/{video_count} videos have dot tables extracted."),
        "motions extract --wait",
        "Run pose extraction in the background and wait until all imported videos have dot tables.",
    );

    let splits_blocked = if splits_done {
        None
    } else if !split_health.ok {
        Some(format!(
            "Person-level split validation failed: {}",
            split_health.error.clone().unwrap_or_default()
        ))
    } else if !videos_done {
        Some("Import videos before assigning splits.".to_string())
    } else if train_count == 0 || test_count == 0 {
        Some(format!(
            "Train and test splits must both be non-empty (currently train={train_count}, test={test_count})."
        ))
    } else {
        None
    };
    push(
        "splits",
        "Assign person-level train/val/test splits",
        splits_done,
        splits_blocked,
        if split_health.ok {
            format!(
                "Split health ok: train={train_count}, val={val_count}, test={test_count} recordings."
            )
        } else {
            format!(
                "Split health check failed: {}",
                split_health.error.clone().unwrap_or_default()
            )
        },
        "motions splits auto",
        "Assign splits by person using the configured train/val ratios and split_seed so test people never appear in train.",
    );

    let reps_done = videos_with_dots > 0 && videos_with_reps_cards >= videos_with_dots;
    let reps_blocked = if reps_done || videos_with_dots > 0 {
        None
    } else {
        Some("Extract dot tables before proposing rep task cards.".to_string())
    };
    push(
        "reps",
        "Propose rep evidence task cards",
        reps_done,
        reps_blocked,
        format!(
            "{videos_with_reps_cards}/{videos_with_dots} videos with dot tables have at least one rep card."
        ),
        "motions reps propose --wait",
        "Find repetitions in each dot table and build fixed-layout LLM task cards (keyframe grid, angle chart, metrics, clip).",
    );

    let labels_blocked = if labels_done {
        None
    } else if !dots_done {
        Some("Extract dot tables so rep boundaries can be reviewed before labeling.".to_string())
    } else if !reps_done {
        Some("Propose rep task cards before labeling so agents can pull tasks from the queue.".to_string())
    } else {
        Some("At least one accepted (or gold) rep label is required before training.".to_string())
    };
    let label_command = if reps_done {
        "motions label next".to_string()
    } else {
        "motions reps propose --wait".to_string()
    };
    push(
        "labels",
        "Label reps (agent queue or clinician)",
        labels_done,
        labels_blocked,
        format!("{accepted_label_count} accepted/gold label(s) out of {label_count} total rep label(s)."),
        &label_command,
        "Pull a leased task card from the label queue (`motions label next`) and submit votes (`motions label submit`), or save a human label directly with `motions labels create`.",
    );

    push(
        "trained",
        "Train and benchmark the judging model",
        trained_done,
        (!trained_done && !labels_done)
            .then(|| "Save clinician labels before running training.".to_string()),
        if trained_done {
            format!("Benchmark report found at {}.", idx.benchmark_report_path)
        } else {
            format!(
                "Benchmark report not found at {}.",
                idx.benchmark_report_path
            )
        },
        "motions train --wait",
        "Run the angle-rule, supervised and JEPA/MAE training benchmark on person-level splits and export the ONNX bundle.",
    );

    push(
        "bundle",
        "Load the trained ONNX bundle",
        bundle_done,
        (!bundle_done && !trained_done)
            .then(|| "Train and export a bundle before loading it.".to_string()),
        if bundle_done {
            "A trained ONNX judging bundle is loaded in memory.".to_string()
        } else {
            "No trained ONNX bundle is currently loaded.".to_string()
        },
        "motions bundle load",
        "Load the verified ONNX judging bundle into memory so the Testing view can evaluate movement.",
    );

    let next_action = entries
        .iter()
        .find(|(step, _, _)| !step.done)
        .map(|(step, command, explanation)| PipelineNextAction {
            step_id: step.id.clone(),
            command: command.clone(),
            explanation: explanation.clone(),
        });

    PipelineStatus {
        steps: entries.into_iter().map(|(step, _, _)| step).collect(),
        next_action,
    }
}

async fn get_pipeline_status(State(state): State<AppState>) -> Response {
    let (idx, dot_video_ids) = {
        let idx = state.index.read().await;
        let ids: Vec<String> = idx
            .videos
            .iter()
            .filter(|v| v.dot_table_path.as_deref().is_some_and(|p| !p.trim().is_empty()))
            .map(|v| v.video_id.clone())
            .collect();
        (idx.clone(), ids)
    };
    let benchmark_exists = FsPath::new(&idx.benchmark_report_path).is_file();
    let bundle_loaded = state
        .bundle_info
        .lock()
        .expect("bundle_info mutex")
        .is_some();
    let data_dir = state.data_dir.clone();
    let videos_with_cards = tokio::task::spawn_blocking(move || {
        dot_video_ids
            .iter()
            .filter(|vid| evidence::video_has_rep_cards(&data_dir, vid))
            .count()
    })
    .await
    .unwrap_or(0);
    Json(compute_pipeline_status(
        &idx,
        benchmark_exists,
        bundle_loaded,
        videos_with_cards,
    ))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ImportVideoRequest {
    path: String,
    person_id: String,
    exercise_id: String,
    #[serde(default)]
    is_reference: bool,
}

#[derive(Debug, Default, Clone)]
struct VideoImportMetadata {
    dataset: Option<String>,
    licence: Option<String>,
    commercial_ok: Option<bool>,
    camera_view: Option<String>,
}

fn next_video_id(existing: &[VideoEntry]) -> String {
    let base = now_ms();
    let mut candidate = format!("vid_{base}");
    let mut suffix: u64 = 1;
    while existing.iter().any(|v| v.video_id == candidate) {
        candidate = format!("vid_{base}_{suffix}");
        suffix += 1;
    }
    candidate
}

/// Shared video import logic used by `/api/videos/import` and `/api/datasets/import`.
async fn import_video_shared(
    state: &AppState,
    path_str: &str,
    person_id: &str,
    exercise_id: &str,
    is_reference: bool,
    extra: VideoImportMetadata,
) -> Result<VideoEntry, (StatusCode, String)> {
    if person_id.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "person_id is required".to_string()));
    }
    if exercise_id.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "exercise_id is required".to_string(),
        ));
    }
    let path = PathBuf::from(path_str.trim());
    let meta = probe_video(&path)
        .map_err(|err| (StatusCode::BAD_REQUEST, format!("failed to probe video: {err}")))?;

    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("video.mp4")
        .to_string();

    let mut idx = state.index.write().await;
    let video_id = next_video_id(&idx.videos);
    let entry = VideoEntry {
        video_id,
        filename,
        local_path: path.display().to_string(),
        person_id: person_id.trim().to_string(),
        exercise_id: exercise_id.trim().to_string(),
        split: Split::Train,
        is_reference,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        imported_at_ms: now_ms(),
        dataset: extra.dataset,
        licence: extra.licence,
        commercial_ok: extra.commercial_ok,
        camera_view: extra.camera_view,
    };
    idx.videos.push(entry.clone());
    if let Err(err) = idx.save_atomic(&state.index_path) {
        return Err((StatusCode::INTERNAL_SERVER_ERROR, err.to_string()));
    }
    Ok(entry)
}

async fn import_video(
    State(state): State<AppState>,
    payload: Result<Json<ImportVideoRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid import request body: {err}"),
            );
        }
    };
    match import_video_shared(
        &state,
        &req.path,
        &req.person_id,
        &req.exercise_id,
        req.is_reference,
        VideoImportMetadata::default(),
    )
    .await
    {
        Ok(entry) => (StatusCode::CREATED, Json(entry)).into_response(),
        Err((status, msg)) => json_err(status, msg),
    }
}

#[derive(Debug, Deserialize)]
struct DatasetImportRequest {
    manifest_path: String,
}

#[derive(Debug, Deserialize)]
struct DatasetManifest {
    dataset: String,
    licence: String,
    commercial_ok: bool,
    #[serde(default)]
    root_dir: String,
    videos: Vec<DatasetManifestVideo>,
}

#[derive(Debug, Deserialize)]
struct DatasetManifestVideo {
    path: String,
    person_id: String,
    exercise_id: String,
    #[serde(default)]
    camera_view: Option<String>,
    #[serde(default)]
    is_reference: bool,
}

fn dataset_bad_request(problems: Vec<String>) -> Response {
    let msg = format!(
        "dataset import rejected ({} problem{}); nothing was imported",
        problems.len(),
        if problems.len() == 1 { "" } else { "s" }
    );
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": msg,
            "errors": problems,
        })),
    )
        .into_response()
}

fn normalize_local_path(path: &FsPath) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn resolve_against(base: &FsPath, candidate: &str) -> PathBuf {
    let p = PathBuf::from(candidate);
    if p.is_absolute() {
        p
    } else {
        base.join(p)
    }
}

async fn import_dataset(
    State(state): State<AppState>,
    payload: Result<Json<DatasetImportRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => {
            return dataset_bad_request(vec![format!("invalid request body: {err}")]);
        }
    };
    if req.manifest_path.trim().is_empty() {
        return dataset_bad_request(vec!["manifest_path must not be empty".to_string()]);
    }
    let manifest_path = PathBuf::from(req.manifest_path.trim());
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(r) => r,
        Err(err) => {
            return dataset_bad_request(vec![format!(
                "cannot read manifest file {}: {err}",
                manifest_path.display()
            )]);
        }
    };
    let manifest: DatasetManifest = match serde_json::from_str(&raw) {
        Ok(m) => m,
        Err(err) => {
            return dataset_bad_request(vec![format!(
                "invalid dataset manifest JSON schema: {err}"
            )]);
        }
    };

    let manifest_dir = fs::canonicalize(&manifest_path)
        .ok()
        .and_then(|p| p.parent().map(FsPath::to_path_buf))
        .or_else(|| {
            let parent = manifest_path.parent()?;
            if parent.as_os_str().is_empty() {
                std::env::current_dir().ok()
            } else {
                Some(parent.to_path_buf())
            }
        })
        .unwrap_or_else(|| PathBuf::from("."));

    let mut problems: Vec<String> = Vec::new();
    if manifest.dataset.trim().is_empty() {
        problems.push("dataset must not be empty".to_string());
    }
    if manifest.licence.trim().is_empty() {
        problems.push("licence must not be empty".to_string());
    }

    let root_dir = if manifest.root_dir.trim().is_empty() {
        manifest_dir.clone()
    } else {
        resolve_against(&manifest_dir, manifest.root_dir.trim())
    };

    // Pre-validate every video entry before importing anything.
    let mut resolved_paths: Vec<PathBuf> = Vec::with_capacity(manifest.videos.len());
    let mut seen_paths: BTreeMap<String, usize> = BTreeMap::new();
    for (i, v) in manifest.videos.iter().enumerate() {
        let trimmed_path = v.path.trim();
        let mut resolved = PathBuf::new();
        if trimmed_path.is_empty() {
            problems.push(format!("videos[{i}].path must not be empty"));
        } else {
            resolved = resolve_against(&root_dir, trimmed_path);
            if !resolved.is_file() {
                problems.push(format!(
                    "videos[{i}].path file does not exist: {}",
                    resolved.display()
                ));
            }
            let key = normalize_local_path(&resolved);
            if let Some(first_idx) = seen_paths.get(&key) {
                problems.push(format!(
                    "videos[{i}].path is a duplicate path of videos[{first_idx}].path: {}",
                    resolved.display()
                ));
            } else {
                seen_paths.insert(key, i);
            }
        }
        if v.person_id.trim().is_empty() {
            problems.push(format!("videos[{i}].person_id must not be empty"));
        }
        if v.exercise_id.trim().is_empty() {
            problems.push(format!("videos[{i}].exercise_id must not be empty"));
        }
        if let Some(cv) = &v.camera_view
            && !matches!(cv.trim().to_ascii_lowercase().as_str(), "side" | "front" | "other")
        {
            problems.push(format!(
                "videos[{i}].camera_view must be 'side', 'front', or 'other' (got '{cv}')"
            ));
        }
        resolved_paths.push(resolved);
    }

    if !problems.is_empty() {
        return dataset_bad_request(problems);
    }

    // Build a lookup of already-imported local paths (both as stored and canonicalized).
    let mut existing_by_path: HashMap<String, String> = HashMap::new();
    {
        let idx = state.index.read().await;
        for v in &idx.videos {
            existing_by_path.insert(v.local_path.clone(), v.video_id.clone());
            existing_by_path.insert(
                normalize_local_path(FsPath::new(&v.local_path)),
                v.video_id.clone(),
            );
        }
    }

    let dataset_name = manifest.dataset.trim().to_string();
    let licence = manifest.licence.trim().to_string();
    let mut imported: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for (i, (v, resolved)) in manifest
        .videos
        .iter()
        .zip(resolved_paths.iter())
        .enumerate()
    {
        let local_path_str = resolved.display().to_string();
        let canonical_key = normalize_local_path(resolved);
        if let Some(existing_id) = existing_by_path
            .get(&local_path_str)
            .or_else(|| existing_by_path.get(&canonical_key))
            .cloned()
        {
            skipped.push(existing_id);
            continue;
        }

        let camera_view = v
            .camera_view
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let extra = VideoImportMetadata {
            dataset: Some(dataset_name.clone()),
            licence: Some(licence.clone()),
            commercial_ok: Some(manifest.commercial_ok),
            camera_view,
        };
        match import_video_shared(
            &state,
            &local_path_str,
            &v.person_id,
            &v.exercise_id,
            v.is_reference,
            extra,
        )
        .await
        {
            Ok(entry) => {
                existing_by_path.insert(local_path_str, entry.video_id.clone());
                existing_by_path.insert(canonical_key, entry.video_id.clone());
                imported.push(entry.video_id);
            }
            Err((_, msg)) => {
                errors.push(format!("videos[{i}] ({local_path_str}): {msg}"));
            }
        }
    }

    Json(serde_json::json!({
        "imported": imported,
        "skipped": skipped,
        "errors": errors,
    }))
    .into_response()
}

async fn upload_video(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    let mut person_id = String::new();
    let mut exercise_id = "squat".to_string();
    let mut saved_path: Option<PathBuf> = None;
    let mut filename = "upload.mp4".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "person_id" => {
                person_id = field.text().await.unwrap_or_default();
            }
            "exercise_id" => {
                exercise_id = field.text().await.unwrap_or_else(|_| "squat".to_string());
            }
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.replace(['/', '\\'], "_");
                }
                let data = match field.bytes().await {
                    Ok(b) => b,
                    Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
                };
                let dst = state
                    .data_dir
                    .join("videos")
                    .join(format!("{}_{}", now_ms(), filename));
                if let Err(e) = fs::write(&dst, &data) {
                    return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
                }
                saved_path = Some(dst);
            }
            _ => {}
        }
    }

    let Some(dst) = saved_path else {
        return json_err(StatusCode::BAD_REQUEST, "missing file field");
    };
    if person_id.trim().is_empty() {
        let _ = fs::remove_file(&dst);
        return json_err(StatusCode::BAD_REQUEST, "person_id is required");
    }
    let meta = match probe_video(&dst) {
        Ok(m) => m,
        Err(e) => {
            let _ = fs::remove_file(&dst);
            return json_err(StatusCode::BAD_REQUEST, format!("invalid video file: {e}"));
        }
    };

    let entry = VideoEntry {
        video_id: format!("vid_{}", now_ms()),
        filename,
        local_path: dst.display().to_string(),
        person_id: person_id.trim().to_string(),
        exercise_id: exercise_id.trim().to_string(),
        split: Split::Train,
        is_reference: false,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        imported_at_ms: now_ms(),
        dataset: None,
        licence: None,
        commercial_ok: None,
        camera_view: None,
    };

    let mut idx = state.index.write().await;
    idx.videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(entry)).into_response()
}

#[derive(Debug, Deserialize)]
struct UpdateVideoRequest {
    person_id: Option<String>,
    exercise_id: Option<String>,
    split: Option<Split>,
    is_reference: Option<bool>,
}

async fn update_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpdateVideoRequest>,
) -> Response {
    let mut idx = state.index.write().await;
    let locked = idx.test_split_locked;
    let Some(video) = idx.videos.iter_mut().find(|v| v.video_id == id) else {
        return json_err(StatusCode::NOT_FOUND, "video not found");
    };
    if let Some(s) = req.split
        && locked
        && s != video.split
        && (s == Split::Test || video.split == Split::Test)
    {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": "The test split is locked (after training start or /api/splits/lock). Moving videos into or out of the test split is disabled so test data stays fixed.",
                "test_split_locked": true,
            })),
        )
            .into_response();
    }
    if let Some(p) = req.person_id {
        if p.trim().is_empty() {
            return json_err(StatusCode::BAD_REQUEST, "person_id cannot be empty");
        }
        video.person_id = p.trim().to_string();
    }
    if let Some(ex) = req.exercise_id {
        video.exercise_id = ex.trim().to_string();
    }
    if let Some(s) = req.split {
        video.split = s;
    }
    if let Some(r) = req.is_reference {
        video.is_reference = r;
    }
    let updated = video.clone();
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(updated).into_response()
}

async fn stream_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
    req: axum::http::Request<axum::body::Body>,
) -> Response {
    let local_path = {
        let idx = state.index.read().await;
        idx.videos
            .iter()
            .find(|v| v.video_id == id)
            .map(|v| PathBuf::from(&v.local_path))
    };
    let Some(path) = local_path else {
        return json_err(StatusCode::NOT_FOUND, "video not found");
    };
    if !path.exists() {
        return json_err(StatusCode::NOT_FOUND, "video file missing on disk");
    }
    use tower_http::services::fs::ServeFileSystemResponseBody;
    let svc = ServeFile::new(path);
    match tower_service_call(svc, req).await {
        Ok(res) => res.map(|b: ServeFileSystemResponseBody| axum::body::Body::new(b)).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn tower_service_call(
    mut svc: ServeFile,
    req: axum::http::Request<axum::body::Body>,
) -> std::io::Result<Response<tower_http::services::fs::ServeFileSystemResponseBody>> {
    svc.try_call(req).await
}

async fn get_video_dots(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let dot_path = {
        let idx = state.index.read().await;
        idx.videos
            .iter()
            .find(|v| v.video_id == id)
            .and_then(|v| v.dot_table_path.clone())
    };
    let Some(p) = dot_path else {
        return json_err(StatusCode::NOT_FOUND, "dot table not extracted yet");
    };
    match read_dot_table(std::path::Path::new(&p)) {
        Ok(table) => Json(table).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct AutoSplitRequest {
    train_ratio: Option<f32>,
    val_ratio: Option<f32>,
    seed: Option<u64>,
}

async fn auto_assign_splits(
    State(state): State<AppState>,
    Json(req): Json<AutoSplitRequest>,
) -> Response {
    let mut idx = state.index.write().await;
    let train_ratio = req.train_ratio.unwrap_or(idx.settings.split_train_ratio);
    let val_ratio = req.val_ratio.unwrap_or(idx.settings.split_val_ratio);
    let seed = req.seed.unwrap_or(idx.settings.split_seed);
    if !train_ratio.is_finite()
        || !val_ratio.is_finite()
        || train_ratio < 0.0
        || val_ratio < 0.0
        || train_ratio + val_ratio > 1.0 + 1e-6
    {
        return json_err(
            StatusCode::BAD_REQUEST,
            "train_ratio and val_ratio must be >= 0 and sum to <= 1.0",
        );
    }

    if idx.test_split_locked {
        // Test split is frozen: keep every Split::Test video in Test, never assign any
        // test-split person to train/val, and only split non-test people across train/val.
        let test_people: BTreeSet<String> = idx
            .videos
            .iter()
            .filter(|v| v.split == Split::Test)
            .map(|v| v.person_id.clone())
            .collect();
        let tuples: Vec<(String, String, String)> = idx
            .videos
            .iter()
            .filter(|v| v.split != Split::Test && !test_people.contains(&v.person_id))
            .map(|v| (v.video_id.clone(), v.person_id.clone(), v.exercise_id.clone()))
            .collect();
        let sum = train_ratio + val_ratio;
        let (tr, vr) = if sum > 0.0 {
            (train_ratio / sum, val_ratio / sum)
        } else {
            (1.0, 0.0)
        };
        let assigned = match assign_person_splits(&tuples, tr, vr, seed) {
            Ok(a) => a,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
        };
        for v in idx.videos.iter_mut() {
            if v.split == Split::Test || test_people.contains(&v.person_id) {
                v.split = Split::Test;
            }
        }
        for rec in assigned {
            if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == rec.video_id) {
                v.split = rec.split;
            }
        }
    } else {
        let tuples: Vec<(String, String, String)> = idx
            .videos
            .iter()
            .map(|v| (v.video_id.clone(), v.person_id.clone(), v.exercise_id.clone()))
            .collect();
        let assigned = match assign_person_splits(&tuples, train_ratio, val_ratio, seed) {
            Ok(a) => a,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
        };
        for rec in assigned {
            if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == rec.video_id) {
                v.split = rec.split;
            }
        }
    }

    let health = idx.split_health();
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({
        "split_health": health,
        "videos": idx.videos,
        "test_split_locked": idx.test_split_locked,
    }))
    .into_response()
}

/// `POST /api/splits/lock` — permanently locks test-split membership on disk.
async fn lock_splits(State(state): State<AppState>) -> Response {
    let mut idx = state.index.write().await;
    idx.test_split_locked = true;
    let health = idx.split_health();
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({
        "test_split_locked": true,
        "split_health": health,
        "videos": idx.videos,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct CreateLabelRequest {
    video_id: String,
    person_id: String,
    exercise_id: String,
    start_ms: u64,
    end_ms: u64,
    quality: String,
    #[serde(default)]
    fault_joints: Vec<String>,
    #[serde(default)]
    notes: String,
}

async fn create_label(
    State(state): State<AppState>,
    Json(req): Json<CreateLabelRequest>,
) -> Response {
    if req.video_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "video_id is required");
    }
    if req.person_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "person_id is required");
    }
    if req.end_ms <= req.start_ms {
        return json_err(StatusCode::BAD_REQUEST, "end_ms must be > start_ms");
    }
    let label = RepLabel {
        label_id: format!("lbl_{}", now_ms()),
        video_id: req.video_id,
        person_id: req.person_id,
        exercise_id: req.exercise_id,
        start_ms: req.start_ms,
        end_ms: req.end_ms,
        quality: req.quality,
        fault_joints: req.fault_joints,
        notes: req.notes,
        created_at_ms: now_ms(),
        rep_id: None,
        status: LabelStatus::Accepted,
        source: LabelSource::Human,
        rubric_version: None,
        card_sha256: None,
        fault_verdicts: Vec::new(),
        submissions: Vec::new(),
        gold_reference: None,
    };
    let mut idx = state.index.write().await;
    idx.labels.push(label.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(label)).into_response()
}

async fn delete_label(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let mut idx = state.index.write().await;
    let before = idx.labels.len();
    idx.labels.retain(|l| l.label_id != id);
    if idx.labels.len() == before {
        return json_err(StatusCode::NOT_FOUND, "label not found");
    }
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({ "deleted": id })).into_response()
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.index.read().await.models.clone())
}

async fn list_model_catalog() -> impl IntoResponse {
    Json(downloadable_seeing_models())
}

#[derive(Debug, Deserialize)]
struct RegisterModelRequest {
    model_id: String,
    name: String,
    local_path: String,
    skeleton_id: SkeletonId,
    licence: String,
    #[serde(default)]
    commercial_ok: bool,
    #[serde(default)]
    expected_sha256: Option<String>,
    #[serde(default)]
    output_format: Option<OneStageFormat>,
}

async fn register_model(
    State(state): State<AppState>,
    Json(req): Json<RegisterModelRequest>,
) -> Response {
    let path = PathBuf::from(req.local_path.trim());
    let actual_sha = match AppState::register_local_model_sha(&path) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("cannot hash model: {e}")),
    };
    if let Some(exp) = &req.expected_sha256
        && !exp.trim().is_empty()
        && !actual_sha.eq_ignore_ascii_case(exp.trim())
    {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("SHA-256 mismatch: expected {exp}, got {actual_sha}"),
        );
    }
    let entry = ModelEntry {
        model_id: req.model_id.clone(),
        name: req.name,
        architecture: "1-stage".into(),
        skeleton_id: req.skeleton_id,
        licence: req.licence,
        commercial_ok: req.commercial_ok,
        status: "registered".into(),
        local_path: Some(path.display().to_string()),
        sha256: Some(actual_sha),
        input_size: vec![1, 3, 256, 256],
        output_format: req.output_format.unwrap_or(OneStageFormat::SimpleKeypoints),
        notes: "Locally registered ONNX pose model (SHA-256 verified).".into(),
    };
    let mut idx = state.index.write().await;
    idx.models.retain(|m| m.model_id != req.model_id);
    idx.models.push(entry.clone());
    idx.active_pose_model_id = Some(req.model_id);
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(entry)).into_response()
}

#[derive(Debug, Deserialize)]
struct DownloadModelRequest {
    model_id: String,
}

async fn start_download_model_job(
    State(state): State<AppState>,
    Json(req): Json<DownloadModelRequest>,
) -> Response {
    let Some(spec) = downloadable_seeing_models()
        .into_iter()
        .find(|m| m.model_id == req.model_id)
    else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Unknown downloadable model_id: {}", req.model_id),
        );
    };

    let job_id = state.create_job("download_model").await;
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let spec_bg = spec.clone();
    let model_dir = state.data_dir.join("models");
    let part_path = model_dir.join(format!("{}.onnx.part", spec.model_id));
    let final_path = model_dir.join(format!("{}.onnx", spec.model_id));

    tokio::spawn(async move {
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.05,
                format!("Downloading {} from {}...", spec_bg.name, spec_bg.url),
            )
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(f32, String)>();
        let url = spec_bg.url.clone();
        let expected_sha = spec_bg.sha256.clone();
        let task_model_id = spec_bg.model_id.clone();
        let part_path_bg = part_path.clone();

        let dl_task = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            if let Some(parent) = part_path_bg.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut resp = ureq::get(&url)
                .call()
                .map_err(|e| anyhow::anyhow!("HTTP download failed: {e}"))?;
            let total_len = resp
                .headers()
                .get("Content-Length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            let mut reader = resp.body_mut().as_reader();
            let mut file = fs::File::create(&part_path_bg)?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 64 * 1024];
            let mut downloaded: u64 = 0;
            let mut last_report: u64 = 0;

            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                file.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
                downloaded += n as u64;
                if downloaded - last_report >= 256 * 1024 {
                    last_report = downloaded;
                    let frac = total_len
                        .filter(|&t| t > 0)
                        .map(|t| (downloaded as f32 / t as f32).clamp(0.0, 1.0))
                        .unwrap_or(0.0);
                    let progress = 0.05 + frac * 0.90;
                    let msg = format!(
                        "Downloading {}: {:.1} MB{}{}",
                        task_model_id,
                        downloaded as f64 / (1024.0 * 1024.0),
                        total_len
                            .map(|t| format!(" / {:.1} MB", t as f64 / (1024.0 * 1024.0)))
                            .unwrap_or_default(),
                        total_len
                            .filter(|&t| t > 0)
                            .map(|t| format!(" ({:.0}%)", 100.0 * downloaded as f64 / t as f64))
                            .unwrap_or_default(),
                    );
                    let _ = tx.send((progress, msg));
                }
            }
            file.flush()?;
            drop(file);

            let actual_sha = format!("{:x}", hasher.finalize());
            if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
                let _ = fs::remove_file(&part_path_bg);
                anyhow::bail!(
                    "SHA-256 mismatch for {}: expected {}, got {}",
                    task_model_id,
                    expected_sha,
                    actual_sha
                );
            }
            Ok(actual_sha)
        });

        while let Some((progress, line)) = rx.recv().await {
            state_bg
                .push_job_log(&job_id_bg, JobStatus::Running, progress, line)
                .await;
        }

        match dl_task.await {
            Ok(Ok(actual_sha)) => {
                if let Err(e) = fs::rename(&part_path, &final_path) {
                    let _ = fs::remove_file(&part_path);
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                    return;
                }
                let entry = ModelEntry {
                    model_id: spec_bg.model_id.clone(),
                    name: spec_bg.name.clone(),
                    architecture: spec_bg.architecture.clone(),
                    skeleton_id: spec_bg.skeleton_id,
                    licence: spec_bg.licence.clone(),
                    commercial_ok: spec_bg.commercial_ok,
                    status: "registered".to_string(),
                    local_path: Some(final_path.display().to_string()),
                    sha256: Some(actual_sha.clone()),
                    input_size: spec_bg.input_size.clone(),
                    output_format: spec_bg.output_format,
                    notes: spec_bg.description.clone(),
                };
                {
                    let mut idx = state_bg.index.write().await;
                    idx.models.retain(|m| m.model_id != spec_bg.model_id);
                    idx.models.push(entry);
                    if idx.active_pose_model_id.is_none() {
                        idx.active_pose_model_id = Some(spec_bg.model_id.clone());
                    }
                    if let Err(e) = idx.save_atomic(&state_bg.index_path) {
                        state_bg.fail_job(&job_id_bg, e.to_string()).await;
                        return;
                    }
                }
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Succeeded,
                        1.0,
                        format!(
                            "Downloaded and verified {} (SHA-256 {})",
                            spec_bg.name, actual_sha
                        ),
                    )
                    .await;
            }
            Ok(Err(e)) => {
                let _ = fs::remove_file(&part_path);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
            Err(e) => {
                let _ = fs::remove_file(&part_path);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id, "model_id": spec.model_id })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct SetActiveModelRequest {
    model_id: String,
}

async fn set_active_model(
    State(state): State<AppState>,
    Json(req): Json<SetActiveModelRequest>,
) -> Response {
    let mut idx = state.index.write().await;
    let Some(entry) = idx
        .models
        .iter()
        .find(|m| m.model_id == req.model_id)
        .cloned()
    else {
        return json_err(
            StatusCode::NOT_FOUND,
            format!("Seeing model is not registered: {}", req.model_id),
        );
    };
    let Some(local_path) = entry.local_path.as_deref() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered model {} has no local path", req.model_id),
        );
    };
    if !std::path::Path::new(local_path).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered model file not found on disk: {local_path}"),
        );
    }
    idx.active_pose_model_id = Some(req.model_id.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({
        "active_pose_model_id": req.model_id,
        "model": entry,
    }))
    .into_response()
}

async fn list_jobs(State(state): State<AppState>) -> impl IntoResponse {
    let jobs: Vec<_> = state.jobs.read().await.values().cloned().collect();
    Json(jobs)
}

async fn get_job(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.jobs.read().await.get(&id).cloned() {
        Some(j) => Json(j).into_response(),
        None => json_err(StatusCode::NOT_FOUND, "job not found"),
    }
}

#[derive(Debug, Deserialize, Default)]
struct ExtractJobRequest {
    #[serde(default)]
    video_ids: Vec<String>,
    #[serde(default)]
    pose_model_path: Option<String>,
}

async fn start_extract_job(
    State(state): State<AppState>,
    Json(req): Json<ExtractJobRequest>,
) -> Response {
    let (targets, tracker_cfg, active_model): (Vec<VideoEntry>, motions_core::TrackerConfig, Option<ModelEntry>) = {
        let idx = state.index.read().await;
        let list = idx
            .videos
            .iter()
            .filter(|v| req.video_ids.is_empty() || req.video_ids.contains(&v.video_id))
            .cloned()
            .collect();
        let reg = idx.active_pose_model_id.as_ref().and_then(|aid| {
            idx.models.iter().find(|m| &m.model_id == aid).cloned()
        });
        (list, idx.settings.tracker, reg)
    };

    if targets.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No imported videos found to extract. Import a local video first.",
        );
    }

    let model_path_opt = req
        .pose_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| active_model.as_ref().and_then(|m| m.local_path.clone()));

    let Some(model_path_str) = model_path_opt else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No local ONNX seeing model registered. Register an Apache-2.0 pose .onnx file in Settings first.",
        );
    };
    if !std::path::Path::new(&model_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {model_path_str}. Register a valid local .onnx file in Settings."),
        );
    }

    let model_id = active_model
        .as_ref()
        .map(|m| m.model_id.clone())
        .unwrap_or_else(|| "registered_pose".to_string());
    let skeleton_id = active_model
        .as_ref()
        .map(|m| m.skeleton_id)
        .unwrap_or(SkeletonId::Coco17);
    let (input_h, input_w) = active_model
        .as_ref()
        .map(|m| {
            if m.input_size.len() == 4 && m.input_size[3] == 3 {
                (m.input_size[1], m.input_size[2])
            } else {
                (
                    m.input_size.get(2).copied().unwrap_or(256),
                    m.input_size.get(3).copied().unwrap_or(256),
                )
            }
        })
        .unwrap_or((256, 256));
    let output_format = active_model
        .as_ref()
        .map(|m| m.output_format)
        .unwrap_or(OneStageFormat::SimpleKeypoints);

    let job_id = state.create_job("extract_dots").await;
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();

    tokio::spawn(async move {
        state_bg
            .push_job_log(&job_id_bg, JobStatus::Running, 0.05, "Starting Rust dot extraction...".into())
            .await;

        let total = targets.len();
        for (i, video) in targets.into_iter().enumerate() {
            let model_path = model_path_str.clone();
            let model_id = model_id.clone();
            let vid_id = video.video_id.clone();
            let vid_name = video.filename.clone();
            let dots_out = state_bg
                .data_dir
                .join("dots")
                .join(format!("{vid_id}.json"));
            let res = tokio::task::spawn_blocking(move || -> anyhow::Result<usize> {
                let mut backend = OneStageOnnxPoseBackend::load(
                    std::path::Path::new(&model_path),
                    &model_id,
                    "1.0.0",
                    skeleton_id,
                    input_w,
                    input_h,
                    output_format,
                )?;
                let (table, _, _) = extract_dot_table(
                    std::path::Path::new(&video.local_path),
                    &video.video_id,
                    &video.person_id,
                    &mut backend,
                    tracker_cfg,
                    None,
                )?;
                write_dot_table(&dots_out, &table)?;
                Ok(table.frames.len())
            })
            .await;

            match res {
                Ok(Ok(count)) => {
                    let dot_str = state_bg
                        .data_dir
                        .join("dots")
                        .join(format!("{vid_id}.json"))
                        .display()
                        .to_string();
                    let mut idx = state_bg.index.write().await;
                    if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == vid_id) {
                        v.dot_table_path = Some(dot_str);
                    }
                    let _ = idx.save_atomic(&state_bg.index_path);
                    let prog = (i + 1) as f32 / total as f32;
                    state_bg
                        .push_job_log(
                            &job_id_bg,
                            JobStatus::Running,
                            prog,
                            format!("Extracted {count} frames for {vid_id} ({vid_name})"),
                        )
                        .await;
                }
                Ok(Err(e)) => {
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                    return;
                }
                Err(e) => {
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                    return;
                }
            }
        }

        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                "All dot tables extracted and verified.".into(),
            )
            .await;
    });

    (StatusCode::ACCEPTED, Json(serde_json::json!({ "job_id": job_id }))).into_response()
}

#[derive(Debug, Deserialize, Default)]
struct RepsJobRequest {
    #[serde(default)]
    video_id: Option<String>,
    #[serde(default)]
    keyframes: Option<usize>,
    #[serde(default)]
    overwrite: bool,
}

async fn start_reps_job(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: RepsJobRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        RepsJobRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("invalid reps job request body: {e}"),
                );
            }
        }
    };

    if let Some(k) = req.keyframes
        && !(motions_core::MIN_KEYFRAMES..=motions_core::MAX_KEYFRAMES).contains(&k)
    {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "keyframes must be between {} and {} (got {k}).",
                motions_core::MIN_KEYFRAMES,
                motions_core::MAX_KEYFRAMES
            ),
        );
    }

    let requested_video_id = req
        .video_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (targets, all_videos): (Vec<VideoEntry>, Vec<VideoEntry>) = {
        let idx = state.index.read().await;
        let all = idx.videos.clone();
        match requested_video_id.as_deref() {
            Some(want) => {
                let Some(v) = all.iter().find(|v| v.video_id == want) else {
                    return json_err(
                        StatusCode::BAD_REQUEST,
                        format!("Video '{want}' is not imported in the project index."),
                    );
                };
                let has_dots = v.dot_table_path.as_deref().is_some_and(|p| {
                    !p.trim().is_empty() && FsPath::new(p).is_file()
                });
                if !has_dots {
                    return json_err(
                        StatusCode::BAD_REQUEST,
                        format!(
                            "Video '{want}' has no dot table extracted yet. Run 'motions extract --video-id {want} --wait' first so reps can be found."
                        ),
                    );
                }
                (vec![v.clone()], all)
            }
            None => {
                let with_dots: Vec<VideoEntry> = all
                    .iter()
                    .filter(|v| {
                        v.dot_table_path
                            .as_deref()
                            .is_some_and(|p| !p.trim().is_empty())
                    })
                    .cloned()
                    .collect();
                (with_dots, all)
            }
        }
    };

    if targets.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No videos with dot tables were found. Extract dot tables first with 'motions extract --wait', or pass a video_id that already has dots."
                .to_string(),
        );
    }

    for v in &targets {
        if evidence::parse_card_exercise(&v.exercise_id).is_none() {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "Video '{}' has unsupported exercise_id '{}' for rep finding. Supported exercises: squat, glute_bridge, bird_dog.",
                    v.video_id, v.exercise_id
                ),
            );
        }
    }

    let keyframes = req
        .keyframes
        .unwrap_or(motions_core::DEFAULT_KEYFRAMES)
        .clamp(motions_core::MIN_KEYFRAMES, motions_core::MAX_KEYFRAMES);
    let overwrite = req.overwrite;
    let job_id = state.create_job("reps").await;
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let job_id_resp = job_id.clone();

    tokio::spawn(async move {
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.03,
                format!(
                    "Proposing reps and building task cards for {} video(s) (keyframes={keyframes}, overwrite={overwrite})...",
                    targets.len()
                ),
            )
            .await;

        let builder = std::sync::Arc::new(std::sync::Mutex::new(
            EvidenceBuilder::new(
                state_bg.data_dir.clone(),
                BuildVideoOptions {
                    keyframes,
                    overwrite,
                    finder: motions_core::RepFinderConfig::default(),
                },
            )
            .with_repo_root(state_bg.repo_root.clone()),
        ));

        let total_videos = targets.len();
        let mut summaries = Vec::with_capacity(total_videos);
        for (i, video) in targets.into_iter().enumerate() {
            let vid_id = video.video_id.clone();
            let vid_name = video.filename.clone();
            let b_clone = std::sync::Arc::clone(&builder);
            let all_videos_bg = all_videos.clone();
            let res = tokio::task::spawn_blocking(move || {
                let mut guard = b_clone.lock().expect("evidence builder mutex");
                guard.build_for_video(&video, &all_videos_bg)
            })
            .await;

            match res {
                Ok(Ok(summary)) => {
                    let line = if summary.reps_found == 0 {
                        format!(
                            "No reps detected in {vid_id} ({vid_name}). Built 0 cards."
                        )
                    } else {
                        format!(
                            "{} ({}): {} rep(s) found, {} card(s) built, {} existing card(s) skipped.",
                            vid_id,
                            vid_name,
                            summary.reps_found,
                            summary.cards_built,
                            summary.cards_skipped
                        )
                    };
                    let prog = 0.05 + 0.92 * ((i + 1) as f32 / total_videos.max(1) as f32);
                    state_bg
                        .push_job_log(&job_id_bg, JobStatus::Running, prog, line)
                        .await;
                    summaries.push(summary);
                }
                Ok(Err(e)) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!("Failed to build rep task cards for video '{vid_id}': {e:#}"),
                        )
                        .await;
                    return;
                }
                Err(e) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!("Rep card worker task failed for video '{vid_id}': {e}"),
                        )
                        .await;
                    return;
                }
            }
        }

        let total_built: usize = summaries.iter().map(|s| s.cards_built).sum();
        let total_skipped: usize = summaries.iter().map(|s| s.cards_skipped).sum();
        let total_reps: usize = summaries.iter().map(|s| s.reps_found).sum();
        let total_warnings: usize = summaries.iter().map(|s| s.warnings.len()).sum();

        if let Ok(json_line) = serde_json::to_string(&summaries) {
            state_bg
                .push_job_log(&job_id_bg, JobStatus::Running, 0.99, json_line)
                .await;
        }
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                format!(
                    "Rep task cards finished: {total_reps} rep(s) found, {total_built} card(s) built, {total_skipped} skipped, {total_warnings} warning(s)."
                ),
            )
            .await;
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id_resp, "kind": "reps" })),
    )
        .into_response()
}

#[derive(Debug, Deserialize, Default)]
struct RepsListQuery {
    #[serde(default)]
    video_id: Option<String>,
}

async fn list_reps_cards(
    State(state): State<AppState>,
    query: Result<Query<RepsListQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let video_id = match query {
        Ok(q) => q.0.video_id.filter(|s| !s.trim().is_empty()),
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let data_dir = state.data_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        evidence::list_task_cards(&data_dir, video_id.as_deref())
    })
    .await;
    match res {
        Ok(Ok(cards)) => Json(cards).into_response(),
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn serve_label_task_file(
    State(state): State<AppState>,
    Path((rep_id, name)): Path<(String, String)>,
    req: axum::http::Request<axum::body::Body>,
) -> Response {
    let path = match evidence::resolve_card_file(&state.data_dir, &rep_id, &name) {
        Ok(p) => p,
        Err(CardFileError::BadRequest(msg)) => return json_err(StatusCode::BAD_REQUEST, msg),
        Err(CardFileError::NotFound(msg)) => return json_err(StatusCode::NOT_FOUND, msg),
    };
    use tower_http::services::fs::ServeFileSystemResponseBody;
    let svc = ServeFile::new(path);
    match tower_service_call(svc, req).await {
        Ok(res) => res
            .map(|b: ServeFileSystemResponseBody| axum::body::Body::new(b))
            .into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct TrainJobRequest {
    epochs: Option<u32>,
}

async fn start_train_job(
    State(state): State<AppState>,
    Json(req): Json<TrainJobRequest>,
) -> Response {
    // Rule #4 hard gate: refuse to train if person leakage or missing real data exists.
    let (split_health, default_epochs, bundle_dir, has_extracted, label_count, active_model) = {
        let idx = state.index.read().await;
        let extracted = idx.videos.iter().any(|v| {
            v.dot_table_path
                .as_deref()
                .is_some_and(|p| std::path::Path::new(p).exists())
        });
        let reg = idx.active_pose_model_id.as_ref().and_then(|aid| {
            idx.models.iter().find(|m| &m.model_id == aid).cloned()
        });
        (
            idx.split_health(),
            idx.settings.default_train_epochs,
            idx.settings.bundle_dir.clone(),
            extracted,
            idx.labels
                .iter()
                .filter(|l| matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold))
                .count(),
            reg,
        )
    };
    let epochs = req.epochs.unwrap_or(default_epochs);
    if !split_health.ok {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Refusing to start training due to person-level split error: {}",
                split_health.error.unwrap_or_default()
            ),
        );
    }
    if !has_extracted {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Extract dot tables from imported videos before training.",
        );
    }
    if label_count == 0 {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No accepted or gold rep labels found. Wait for agent label consensus, import expert gold labels, or resolve disputed labels before training.",
        );
    }
    let Some(pose_model) = active_model else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Register a local ONNX seeing model in Settings before training and exporting a shipping bundle.",
        );
    };
    let Some(pose_path_str) = pose_model.local_path.clone() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Register a local ONNX seeing model in Settings before training and exporting a shipping bundle.",
        );
    };
    if !std::path::Path::new(&pose_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {pose_path_str}."),
        );
    }
    let pose_licence = pose_model.licence.clone();
    let pose_input_csv = pose_model
        .input_size
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let resolved_bundle_dir = state.resolve_bundle_dir(&bundle_dir);

    // Guardrail: freeze test split once a training run is accepted and started.
    {
        let mut idx = state.index.write().await;
        if !idx.test_split_locked {
            idx.test_split_locked = true;
            if let Err(e) = idx.save_atomic(&state.index_path) {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to lock test split before training: {e}"),
                );
            }
        }
    }

    let job_id = state.create_job("train_benchmark").await;
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();

    tokio::spawn(async move {
        let python = state_bg
            .repo_root
            .join("training")
            .join(".venv")
            .join("bin")
            .join("python");
        let train_script = state_bg.repo_root.join("training").join("train_and_eval.py");
        let export_script = state_bg.repo_root.join("training").join("export_bundle.py");
        let artifacts_dir = state_bg.repo_root.join("training").join("artifacts");

        if !python.exists() {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!("Python venv not found at {}", python.display()),
                )
                .await;
            return;
        }

        state_bg
            .push_job_log(&job_id_bg, JobStatus::Running, 0.1, "Running 3-way + MAE benchmark...".into())
            .await;

        let mut child = match Command::new(&python)
            .arg(&train_script)
            .arg("--index-path")
            .arg(&state_bg.index_path)
            .arg("--out-dir")
            .arg(&artifacts_dir)
            .args(["--epochs", &epochs.to_string()])
            .current_dir(&state_bg.repo_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };

        let stderr_handle = child.stderr.take().map(|stderr| {
            let st = state_bg.clone();
            let jid = job_id_bg.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    st.push_job_log(&jid, JobStatus::Running, 0.5, line).await;
                }
            })
        });

        if let Some(stdout) = child.stdout.take() {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                state_bg
                    .push_job_log(&job_id_bg, JobStatus::Running, 0.5, line)
                    .await;
            }
        }
        if let Some(h) = stderr_handle {
            let _ = h.await;
        }
        match child.wait().await {
            Ok(s) if s.success() => {}
            Ok(s) => {
                state_bg
                    .fail_job(&job_id_bg, format!("train_and_eval.py exited with {s}"))
                    .await;
                return;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        }

        state_bg
            .push_job_log(&job_id_bg, JobStatus::Running, 0.8, "Exporting ONNX shipping bundle...".into())
            .await;
        let export_out = Command::new(&python)
            .arg(&export_script)
            .arg("--artifacts-dir")
            .arg(&artifacts_dir)
            .arg("--bundle-dir")
            .arg(&resolved_bundle_dir)
            .arg("--pose-model")
            .arg(&pose_path_str)
            .arg("--pose-licence")
            .arg(&pose_licence)
            .arg("--pose-input-size")
            .arg(&pose_input_csv)
            .current_dir(&state_bg.repo_root)
            .output()
            .await;

        match export_out {
            Ok(out) if out.status.success() => {
                let _ = state_bg.load_bundle_from(&resolved_bundle_dir);
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Succeeded,
                        1.0,
                        "Training, 3-way benchmark, and ONNX bundle export completed.".into(),
                    )
                    .await;
            }
            Ok(out) => {
                let stderr_msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let detail = if stderr_msg.is_empty() {
                    format!("export_bundle.py exited with {}", out.status)
                } else {
                    format!("export_bundle.py failed: {stderr_msg}")
                };
                state_bg.fail_job(&job_id_bg, detail).await;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
        }
    });

    (StatusCode::ACCEPTED, Json(serde_json::json!({ "job_id": job_id }))).into_response()
}

async fn ws_job_logs(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    ws.on_upgrade(move |socket| handle_job_ws(socket, state, id))
}

async fn handle_job_ws(mut socket: WebSocket, state: AppState, job_id: String) {
    let mut rx = state.job_tx.subscribe();
    if let Some(existing) = state.jobs.read().await.get(&job_id).cloned() {
        for line in existing.logs {
            let msg = serde_json::json!({
                "job_id": job_id,
                "status": existing.status,
                "progress": existing.progress,
                "line": line,
            });
            if socket.send(Message::Text(msg.to_string().into())).await.is_err() {
                return;
            }
        }
    }
    while let Ok(evt) = rx.recv().await {
        if evt.job_id == job_id {
            let text = serde_json::to_string(&evt).unwrap_or_default();
            if socket.send(Message::Text(text.into())).await.is_err() {
                break;
            }
        }
    }
}

async fn get_benchmark(State(state): State<AppState>) -> Response {
    let path = state.index.read().await.benchmark_report_path.clone();
    match fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => Json(v).into_response(),
            Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        },
        Err(_) => json_err(StatusCode::NOT_FOUND, "benchmark report not generated yet"),
    }
}

async fn api_verify_bundle(State(state): State<AppState>) -> Response {
    let dir_str = state.index.read().await.settings.bundle_dir.clone();
    let bundle_dir = state.resolve_bundle_dir(&dir_str);
    let res = tokio::task::spawn_blocking(move || verify_bundle(&bundle_dir)).await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => json_err(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct LoadBundleRequest {
    #[serde(default)]
    dir: Option<String>,
}

async fn api_load_bundle(State(state): State<AppState>, body: axum::body::Bytes) -> Response {
    let req: LoadBundleRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        LoadBundleRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid bundle load body: {e}")),
        }
    };
    let custom_dir = req
        .dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dir_str = match &custom_dir {
        Some(d) => d.clone(),
        None => state.index.read().await.settings.bundle_dir.clone(),
    };
    let bundle_dir = state.resolve_bundle_dir(&dir_str);
    match state.load_bundle_from(&bundle_dir) {
        Ok(ver) => {
            if let Some(d) = custom_dir {
                let mut idx = state.index.write().await;
                idx.settings.bundle_dir = d.clone();
                idx.active_bundle_dir = d;
                let _ = idx.save_atomic(&state.index_path);
            }
            Json(serde_json::json!({ "loaded": true, "bundle_version": ver })).into_response()
        }
        Err(e) => json_err(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn get_settings(State(state): State<AppState>) -> impl IntoResponse {
    let settings = state.index.read().await.settings.clone();
    let bundle_loaded = state.judging.lock().expect("judging mutex").is_some();
    Json(serde_json::json!({
        "settings": settings,
        "runtime": {
            "bridge_version": motions_core::BRIDGE_VERSION,
            "data_dir": state.data_dir.display().to_string(),
            "ui_dir": state.ui_dir.display().to_string(),
            "bundle_loaded": bundle_loaded,
            "local_only": true,
        }
    }))
}

/// Returns the schema for every editable leaf field of [`WorkbenchSettings`].
pub fn settings_schema() -> Vec<serde_json::Value> {
    type FieldSpec = (
        &'static str,
        &'static str,
        Option<serde_json::Value>,
        Option<serde_json::Value>,
        Option<Vec<&'static str>>,
        &'static str,
    );
    let specs: Vec<FieldSpec> = vec![
        (
            "bridge.window.duration_ms",
            "int",
            Some(serde_json::json!(500)),
            Some(serde_json::json!(30_000)),
            None,
            "Length of each judging window in milliseconds; must be between 500 and 30000.",
        ),
        (
            "bridge.window.num_steps",
            "int",
            Some(serde_json::json!(5)),
            Some(serde_json::json!(300)),
            None,
            "Number of resampled time steps in each judging window; must be between 5 and 300.",
        ),
        (
            "bridge.window.sample_rate_hz",
            "float",
            None,
            None,
            None,
            "Target sampling frequency of the judging window in Hz; must be finite and greater than 0.",
        ),
        (
            "bridge.window.step_stride_ms",
            "int",
            Some(serde_json::json!(1)),
            None,
            None,
            "Stride in milliseconds between live window evaluations; must be an integer greater than 0.",
        ),
        (
            "bridge.min_keypoint_score",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Keypoints with confidence strictly below this score are treated as missing (0.0 to 1.0).",
        ),
        (
            "bridge.max_interp_gap_ms",
            "int",
            Some(serde_json::json!(0)),
            None,
            None,
            "Largest timestamp gap in milliseconds allowed between frames when interpolating a window step (>= 0).",
        ),
        (
            "bridge.min_history_coverage",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum fraction of window duration covered by real frames before judging (0.0 to 1.0).",
        ),
        (
            "bridge.min_valid_steps_fraction",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum fraction of target window steps populated after interpolation (0.0 to 1.0).",
        ),
        (
            "bridge.min_core_visibility_fraction",
            "float",
            Some(serde_json::json!(0.05)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum mean visible fraction of core body joints across valid steps; must be between 0.05 and 1.0.",
        ),
        (
            "bridge.edge_margin_ratio",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(0.25)),
            None,
            "Border margin ratio used to detect limbs cut off by the screen edge; must be between 0.0 and 0.25.",
        ),
        (
            "bridge.max_clipped_step_fraction",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Maximum fraction of valid steps allowed to touch frame edges before flagging clipped_edge (0.0 to 1.0).",
        ),
        (
            "bridge.min_person_size_ratio",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum median person extent relative to the smaller frame dimension before flagging too small (0.0 to 1.0).",
        ),
        (
            "bridge.min_scale_px",
            "float",
            None,
            None,
            None,
            "Minimum raw median torso scale in pixels; must be finite and >= bridge.scale_floor_px.",
        ),
        (
            "bridge.scale_floor_px",
            "float",
            None,
            None,
            None,
            "Safety floor in pixels applied to scale so foreshortening never divides by zero; must be finite and greater than 0.",
        ),
        (
            "bridge.max_camera_tilt_rad",
            "float",
            Some(serde_json::json!(0.02)),
            Some(serde_json::json!(1.57)),
            None,
            "Maximum allowed camera roll angle in radians before flagging camera_tilted; must be between 0.02 and 1.57.",
        ),
        (
            "bridge.max_step_jump_norm",
            "float",
            Some(serde_json::json!(0.0)),
            None,
            None,
            "Maximum normalized movement of a core joint in one step before flagging large_jump (>= 0).",
        ),
        (
            "bridge.min_jump_events",
            "int",
            Some(serde_json::json!(1)),
            None,
            None,
            "Minimum number of jump events in a window required to trigger large_jump (>= 1).",
        ),
        (
            "tracker.min_detection_score",
            "float",
            Some(serde_json::json!(0.05)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum detector score for a person bounding box; must be between 0.05 and 1.0.",
        ),
        (
            "tracker.min_match_score",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Minimum combined match score to associate a detection with the tracked person (0.0 to 1.0).",
        ),
        (
            "tracker.iou_weight",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Weight of bounding-box overlap (IoU) in the tracking match score (0.0 to 1.0).",
        ),
        (
            "tracker.center_weight",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Weight of bounding-box center proximity in the tracking match score (0.0 to 1.0).",
        ),
        (
            "tracker.max_missed_frames",
            "int",
            Some(serde_json::json!(0)),
            None,
            None,
            "Consecutive missed frames tolerated before dropping the tracked person (>= 0).",
        ),
        (
            "tracker.crop_pad_ratio",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Padding ratio applied around the tracked crop box; must be between 0.0 and 1.0.",
        ),
        (
            "tracker.re_detect_interval",
            "int",
            Some(serde_json::json!(1)),
            None,
            None,
            "Number of consecutive tracked frames between full-frame detector refreshes; must be >= 1.",
        ),
        (
            "default_train_epochs",
            "int",
            Some(serde_json::json!(1)),
            Some(serde_json::json!(200)),
            None,
            "Default number of training epochs when none is passed to train; must be between 1 and 200.",
        ),
        (
            "split_train_ratio",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Fraction of people assigned to the training split (>= 0; split_train_ratio + split_val_ratio must be <= 1.0).",
        ),
        (
            "split_val_ratio",
            "float",
            Some(serde_json::json!(0.0)),
            Some(serde_json::json!(1.0)),
            None,
            "Fraction of people assigned to the validation split (>= 0; split_train_ratio + split_val_ratio must be <= 1.0).",
        ),
        (
            "split_seed",
            "int",
            Some(serde_json::json!(0)),
            None,
            None,
            "Random seed used when automatically assigning person-level splits (>= 0).",
        ),
        (
            "default_judging_engine",
            "enum",
            None,
            None,
            Some(vec!["baseline", "onnx"]),
            "Default movement judging engine: 'baseline' uses fixed angle rules and 'onnx' uses the trained model bundle.",
        ),
        (
            "bundle_dir",
            "string",
            None,
            None,
            None,
            "Folder containing the exported ONNX bundle (manifest.json and model files); must not be empty.",
        ),
        (
            "consensus_min_votes",
            "int",
            Some(serde_json::json!(1)),
            Some(serde_json::json!(5)),
            None,
            "Number of independent (actor, model) votes required before an agent label reaches consensus and becomes accepted; must be between 1 and 5.",
        ),
        (
            "label_lease_secs",
            "int",
            Some(serde_json::json!(30)),
            Some(serde_json::json!(3600)),
            None,
            "Duration in seconds that a leased label task card is reserved for one (actor, model) before another reviewer can claim it; must be between 30 and 3600.",
        ),
    ];

    let defaults = serde_json::to_value(WorkbenchSettings::default()).unwrap_or_default();
    specs
        .into_iter()
        .map(|(key, field_type, min, max, options, description)| {
            let mut default_val = &defaults;
            for part in key.split('.') {
                default_val = &default_val[part];
            }
            let mut obj = serde_json::Map::new();
            obj.insert("key".to_string(), serde_json::json!(key));
            obj.insert("type".to_string(), serde_json::json!(field_type));
            obj.insert("min".to_string(), min.unwrap_or(serde_json::Value::Null));
            obj.insert("max".to_string(), max.unwrap_or(serde_json::Value::Null));
            if let Some(opts) = options {
                obj.insert("options".to_string(), serde_json::json!(opts));
            }
            obj.insert("default".to_string(), default_val.clone());
            obj.insert("description".to_string(), serde_json::json!(description));
            serde_json::Value::Object(obj)
        })
        .collect()
}

async fn get_settings_schema() -> impl IntoResponse {
    Json(settings_schema())
}

fn diff_json_values(prefix: &str, old: &serde_json::Value, new: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
    if let (Some(old_map), Some(new_map)) = (old.as_object(), new.as_object()) {
        for (k, new_v) in new_map {
            let key = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}.{k}")
            };
            match old_map.get(k) {
                Some(old_v) => diff_json_values(&key, old_v, new_v, out),
                None => out.push(serde_json::json!({ "key": key, "old": serde_json::Value::Null, "new": new_v })),
            }
        }
    } else if old != new {
        out.push(serde_json::json!({ "key": prefix, "old": old, "new": new }));
    }
}

#[derive(Debug, Deserialize, Default)]
struct UpdateSettingsQuery {
    #[serde(default)]
    dry_run: bool,
}

async fn update_settings(
    State(state): State<AppState>,
    query: Result<Query<UpdateSettingsQuery>, axum::extract::rejection::QueryRejection>,
    payload: Result<Json<WorkbenchSettings>, JsonRejection>,
) -> Response {
    let dry_run = query.ok().is_some_and(|q| q.0.dry_run);
    let Json(settings) = match payload {
        Ok(j) => j,
        Err(err) => {
            let msg = format!("invalid settings body: {err}");
            if dry_run {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "dry_run": true,
                        "valid": false,
                        "error": msg,
                        "changes": [],
                    })),
                )
                    .into_response();
            }
            return json_err(StatusCode::BAD_REQUEST, msg);
        }
    };
    if dry_run {
        let old_settings = state.index.read().await.settings.clone();
        let old_json = serde_json::to_value(&old_settings).unwrap_or_default();
        let new_json = serde_json::to_value(&settings).unwrap_or_default();
        let mut changes = Vec::new();
        diff_json_values("", &old_json, &new_json, &mut changes);
        if let Err(err) = settings.validate() {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "dry_run": true,
                    "valid": false,
                    "error": err.to_string(),
                    "changes": changes,
                })),
            )
                .into_response();
        }
        return Json(serde_json::json!({
            "dry_run": true,
            "valid": true,
            "changes": changes,
        }))
        .into_response();
    }

    if let Err(err) = settings.validate() {
        return json_err(StatusCode::BAD_REQUEST, err.to_string());
    }
    let bundle_changed = {
        let mut idx = state.index.write().await;
        let changed = idx.settings.bundle_dir != settings.bundle_dir;
        idx.settings = settings.clone();
        idx.active_bundle_dir = settings.bundle_dir.clone();
        if let Err(err) = idx.save_atomic(&state.index_path) {
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
        }
        changed
    };

    let bundle_reloaded = if bundle_changed {
        let dir = state.resolve_bundle_dir(&settings.bundle_dir);
        state.load_bundle_from(&dir).is_ok()
    } else {
        false
    };

    Json(serde_json::json!({
        "settings": settings,
        "bundle_reloaded": bundle_reloaded,
    }))
    .into_response()
}

async fn reset_settings(State(state): State<AppState>) -> Response {
    let defaults = WorkbenchSettings {
        bundle_dir: state.bundle_dir.display().to_string(),
        ..WorkbenchSettings::default()
    };
    let mut idx = state.index.write().await;
    idx.settings = defaults.clone();
    idx.active_bundle_dir = defaults.bundle_dir.clone();
    if let Err(err) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
    }
    Json(serde_json::json!({ "settings": defaults })).into_response()
}

#[derive(Debug, Deserialize)]
struct EvaluateFrameRequest {
    exercise_id: String,
    #[serde(default = "default_engine")]
    engine: String, // "baseline" | "onnx"
    frame_width: u32,
    frame_height: u32,
    skeleton_id: SkeletonId,
    end_timestamp_ms: u64,
    #[serde(default)]
    camera_roll_rad: Option<f32>,
    frames: Vec<DotTableFrame>,
}
fn default_engine() -> String {
    "baseline".into()
}

async fn evaluate_frame(
    State(state): State<AppState>,
    Json(req): Json<EvaluateFrameRequest>,
) -> Response {
    let exercise = parse_exercise(&req.exercise_id);
    let bridge_cfg = state.index.read().await.settings.bridge.clone();
    let window = build_window(
        &req.frames,
        req.frame_width,
        req.frame_height,
        req.skeleton_id,
        CoordinateSpace::Pixels,
        req.end_timestamp_ms,
        req.camera_roll_rad,
        &bridge_cfg,
    );

    if req.engine == "onnx" {
        let mut guard = state.judging.lock().expect("judging mutex");
        let Some(backend) = guard.as_mut() else {
            return json_err(
                StatusCode::BAD_REQUEST,
                "No trained ONNX judging bundle is loaded. Complete Training Steps 1–5 to train and export a model first.",
            );
        };
        return match backend.evaluate_window(exercise, &window) {
            Ok(out) => Json(out).into_response(),
            Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }

    let mut eval = AngleRuleEvaluator::new(exercise);
    let out = eval.evaluate_window(&window);
    Json(out).into_response()
}

#[derive(Debug, Deserialize)]
struct LiveFrameMessage {
    exercise_id: String,
    #[serde(default = "default_engine")]
    engine: String,
    frame_width: u32,
    frame_height: u32,
    skeleton_id: SkeletonId,
    #[serde(default)]
    camera_roll_rad: Option<f32>,
    frame: DotTableFrame,
}

#[derive(Debug, Serialize)]
struct LiveErrorMessage {
    error: String,
}

async fn ws_live(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_live_ws(socket, state))
}

async fn handle_live_ws(mut socket: WebSocket, state: AppState) {
    let mut session: Option<LiveSession> = None;

    while let Some(Ok(msg)) = socket.recv().await {
        let Message::Text(text) = msg else { continue };
        let parsed: LiveFrameMessage = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                let err = serde_json::to_string(&LiveErrorMessage {
                    error: e.to_string(),
                })
                .unwrap_or_default();
                let _ = socket.send(Message::Text(err.into())).await;
                continue;
            }
        };

        let exercise = parse_exercise(&parsed.exercise_id);
        let bridge_cfg = if session.is_none() {
            Some(state.index.read().await.settings.bridge.clone())
        } else {
            None
        };
        let s = session.get_or_insert_with(|| {
            LiveSession::new(
                exercise,
                parsed.frame_width,
                parsed.frame_height,
                parsed.skeleton_id,
                bridge_cfg.unwrap_or_default(),
            )
        });
        s.buffer.push(parsed.frame);

        if let Some(window) = s.buffer.build_latest(parsed.camera_roll_rad) {
            let payload = if parsed.engine == "onnx" {
                let mut guard = state.judging.lock().expect("judging mutex");
                match guard.as_mut() {
                    Some(backend) => match backend.evaluate_window(exercise, &window) {
                        Ok(out) => serde_json::to_string(&out).unwrap_or_default(),
                        Err(e) => serde_json::to_string(&LiveErrorMessage {
                            error: e.to_string(),
                        })
                        .unwrap_or_default(),
                    },
                    None => serde_json::to_string(&LiveErrorMessage {
                        error: "No trained ONNX judging bundle is loaded. Complete Training Steps 1–5 to train and export a model first.".into(),
                    })
                    .unwrap_or_default(),
                }
            } else {
                let out = s.baseline.evaluate_window(&window);
                serde_json::to_string(&out).unwrap_or_default()
            };

            if socket.send(Message::Text(payload.into())).await.is_err() {
                break;
            }
        }
    }
}

fn parse_exercise(id: &str) -> ExerciseId {
    match id {
        "glute_bridge" => ExerciseId::GluteBridge,
        "bird_dog" => ExerciseId::BirdDog,
        _ => ExerciseId::Squat,
    }
}

/// Appends one JSON line per non-GET `/api/*` request to `<data_dir>/agent_log.jsonl`.
/// Logging failures are deliberately ignored so they never break a request.
async fn audit_log_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let should_log = req.method() != Method::GET && req.uri().path().starts_with("/api/");
    let pending = if should_log {
        let actor = req
            .headers()
            .get("x-motions-actor")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("ui")
            .to_string();
        Some((
            actor,
            req.method().as_str().to_string(),
            req.uri().path().to_string(),
            req.uri().query().map(str::to_string),
        ))
    } else {
        None
    };

    let resp = next.run(req).await;

    if let Some((actor, method, path, query)) = pending {
        let status = resp.status().as_u16();
        let log_path = state.data_dir.join("agent_log.jsonl");
        let _ = tokio::task::spawn_blocking(move || {
            let entry = serde_json::json!({
                "ts_ms": now_ms(),
                "actor": actor,
                "method": method,
                "path": path,
                "query": query,
                "status": status,
            });
            let Ok(line) = serde_json::to_string(&entry) else {
                return;
            };
            let mut buf = line.into_bytes();
            buf.push(b'\n');
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let _ = file.write_all(&buf);
            }
        })
        .await;
    }

    resp
}

#[derive(Debug, Deserialize, Default)]
struct AgentLogQuery {
    limit: Option<usize>,
}

async fn get_agent_log(
    State(state): State<AppState>,
    query: Result<Query<AgentLogQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let limit = query
        .ok()
        .and_then(|q| q.0.limit)
        .unwrap_or(200)
        .min(2000);
    if limit == 0 {
        return Json(Vec::<serde_json::Value>::new()).into_response();
    }
    let log_path = state.data_dir.join("agent_log.jsonl");
    let entries = tokio::task::spawn_blocking(move || {
        let Ok(raw) = fs::read_to_string(&log_path) else {
            return Vec::new();
        };
        let all: Vec<serde_json::Value> = raw
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .collect();
        let skip = all.len().saturating_sub(limit);
        all.into_iter().skip(skip).collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
    Json(entries).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use motions_core::SkeletonId;

    fn test_project() -> ProjectIndex {
        ProjectIndex::default_with_paths(FsPath::new("bundle"), FsPath::new("bench.json"))
    }

    fn test_model(model_id: &str) -> ModelEntry {
        ModelEntry {
            model_id: model_id.to_string(),
            name: model_id.to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(format!("/models/{model_id}.onnx")),
            sha256: None,
            input_size: vec![1, 192, 192, 3],
            output_format: OneStageFormat::MoveNet17,
            notes: String::new(),
        }
    }

    fn test_video(id: &str, person: &str, split: Split, has_dots: bool) -> VideoEntry {
        VideoEntry {
            video_id: id.to_string(),
            filename: format!("{id}.mp4"),
            local_path: format!("/videos/{id}.mp4"),
            person_id: person.to_string(),
            exercise_id: "squat".to_string(),
            split,
            is_reference: false,
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 3000,
            dot_table_path: has_dots.then(|| format!("/dots/{id}.json")),
            imported_at_ms: 1,
            dataset: Some("ds".to_string()),
            licence: Some("CC-BY-4.0".to_string()),
            commercial_ok: Some(true),
            camera_view: Some("side".to_string()),
        }
    }

    #[test]
    fn pipeline_status_empty_project_starts_with_seeing_model() {
        let idx = test_project();
        let status = compute_pipeline_status(&idx, false, false, 0);
        let ids: Vec<&str> = status.steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            ids,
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
        assert!(status.steps.iter().all(|s| !s.done));
        assert_eq!(status.steps[0].blocked_reason, None);
        assert!(status.steps[1].blocked_reason.is_some());
        assert!(status.steps[4].blocked_reason.is_some()); // reps blocked until dots exist
        let next = status.next_action.expect("next action on empty project");
        assert_eq!(next.step_id, "seeing_model");
        assert!(next.command.starts_with("motions models"));
    }

    #[test]
    fn pipeline_status_progresses_in_order_to_done() {
        let mut idx = test_project();
        idx.models.push(test_model("mv2"));
        idx.active_pose_model_id = Some("mv2".to_string());
        assert_eq!(
            compute_pipeline_status(&idx, false, false, 0)
                .next_action
                .unwrap()
                .step_id,
            "videos"
        );

        idx.videos.push(test_video("v1", "p1", Split::Train, false));
        let s = compute_pipeline_status(&idx, false, false, 0);
        assert!(s.steps[0].done && s.steps[1].done && !s.steps[2].done);
        assert_eq!(s.next_action.unwrap().step_id, "dots");

        idx.videos[0].dot_table_path = Some("/dots/v1.json".to_string());
        // Only train split present so far -> splits step not done.
        let s = compute_pipeline_status(&idx, false, false, 0);
        assert!(!s.steps[3].done);
        assert_eq!(s.next_action.unwrap().step_id, "splits");

        idx.videos.push(test_video("v2", "p2", Split::Test, true));
        let s = compute_pipeline_status(&idx, false, false, 0);
        assert!(s.steps[3].done);
        assert_eq!(s.next_action.as_ref().unwrap().step_id, "reps");
        assert_eq!(
            s.next_action.as_ref().unwrap().command,
            "motions reps propose --wait"
        );
        // Partial cards (only 1 of 2 videos with dots) -> reps step still not done.
        let partial = compute_pipeline_status(&idx, false, false, 1);
        assert!(!partial.steps[4].done);
        assert_eq!(partial.next_action.as_ref().unwrap().step_id, "reps");

        // Both videos with dots have >=1 card dir -> reps done, next is labels.
        let with_reps = compute_pipeline_status(&idx, false, false, 2);
        assert!(with_reps.steps[4].done);
        assert_eq!(with_reps.next_action.as_ref().unwrap().step_id, "labels");
        assert_eq!(
            with_reps.next_action.as_ref().unwrap().command,
            "motions label next"
        );

        // A Proposed or Disputed label alone does NOT mark labels done.
        idx.labels.push(RepLabel {
            label_id: "l_prop".to_string(),
            video_id: "v1".to_string(),
            person_id: "p1".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "good".to_string(),
            fault_joints: vec![],
            notes: String::new(),
            created_at_ms: 1,
            status: LabelStatus::Proposed,
            source: LabelSource::Agent,
            ..RepLabel::default()
        });
        let with_proposed = compute_pipeline_status(&idx, false, false, 2);
        assert!(!with_proposed.steps[5].done);
        assert_eq!(
            with_proposed.next_action.as_ref().unwrap().command,
            "motions label next"
        );
        idx.labels.pop();

        idx.labels.push(RepLabel {
            label_id: "l1".to_string(),
            video_id: "v1".to_string(),
            person_id: "p1".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "good".to_string(),
            fault_joints: vec![],
            notes: String::new(),
            created_at_ms: 1,
            ..RepLabel::default()
        });
        assert!(matches!(idx.labels[0].status, LabelStatus::Accepted));
        assert_eq!(
            compute_pipeline_status(&idx, false, false, 2)
                .next_action
                .unwrap()
                .step_id,
            "trained"
        );
        assert_eq!(
            compute_pipeline_status(&idx, true, false, 2)
                .next_action
                .unwrap()
                .step_id,
            "bundle"
        );
        let all_done = compute_pipeline_status(&idx, true, true, 2);
        assert!(all_done.steps.iter().all(|s| s.done));
        assert!(all_done.next_action.is_none());
    }

    #[test]
    fn pipeline_status_checks_split_leakage_and_train_test_non_empty() {
        let mut idx = test_project();
        idx.videos.push(test_video("v1", "p1", Split::Train, true));
        idx.videos.push(test_video("v2", "p1", Split::Test, true));
        let status = compute_pipeline_status(&idx, false, false, 0);
        assert!(!status.steps[3].done);
        assert!(status.steps[3].blocked_reason.is_some());

        // Same split for one person is valid for split_health, but test is now empty.
        idx.videos[1].split = Split::Train;
        let status = compute_pipeline_status(&idx, false, false, 0);
        assert!(!status.steps[3].done);
        assert!(status.steps[3].blocked_reason.is_some());
    }

    fn collect_leaf_keys(value: &serde_json::Value, prefix: &str, out: &mut BTreeSet<String>) {
        if let Some(map) = value.as_object() {
            for (k, v) in map {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                collect_leaf_keys(v, &key, out);
            }
        } else {
            out.insert(prefix.to_string());
        }
    }

    fn put_at_path(cur: &mut serde_json::Value, key: &str, val: serde_json::Value) {
        let parts: Vec<&str> = key.split('.').collect();
        let mut node = cur;
        for part in &parts[..parts.len() - 1] {
            node = &mut node[*part];
        }
        node[parts[parts.len() - 1]] = val;
    }

    #[test]
    fn settings_schema_covers_every_field_and_matches_validate() {
        let defaults = WorkbenchSettings::default();
        assert!(defaults.validate().is_ok());
        let defaults_json = serde_json::to_value(&defaults).unwrap();

        let schema = settings_schema();
        assert!(!schema.is_empty());

        let mut schema_keys = BTreeSet::new();
        for entry in &schema {
            let key = entry["key"].as_str().expect("schema key string").to_string();
            assert!(schema_keys.insert(key.clone()), "duplicate schema key {key}");
            assert!(
                matches!(
                    entry["type"].as_str(),
                    Some("int" | "float" | "string" | "enum")
                ),
                "unexpected type for {key}: {}",
                entry["type"]
            );
            assert!(entry.get("min").is_some() && entry.get("max").is_some());
            assert!(entry.get("default").is_some());
            assert!(entry["description"].as_str().is_some_and(|s| !s.trim().is_empty()));

            // Every schema key exists in serialized default settings, with matching default value.
            let mut cur = &defaults_json;
            for seg in key.split('.') {
                cur = cur.get(seg).unwrap_or_else(|| panic!("missing segment {seg} in {key}"));
            }
            assert_eq!(&entry["default"], cur, "default mismatch for {key}");

            if entry["type"] == "enum" {
                let opts = entry["options"].as_array().expect("enum options");
                assert!(opts.contains(&entry["default"]));
            }
        }

        // And every leaf in WorkbenchSettings is present in the schema.
        let mut all_leaf_keys = BTreeSet::new();
        collect_leaf_keys(&defaults_json, "", &mut all_leaf_keys);
        assert_eq!(schema_keys, all_leaf_keys);

        // Inclusive min bounds accepted by WorkbenchSettings::validate.
        for entry in &schema {
            let key = entry["key"].as_str().unwrap();
            if !entry["min"].is_null() {
                let mut candidate = defaults_json.clone();
                put_at_path(&mut candidate, key, entry["min"].clone());
                let parsed: WorkbenchSettings =
                    serde_json::from_value(candidate).expect("schema min deserializes");
                assert!(
                    parsed.validate().is_ok(),
                    "schema min for {key} rejected by validate: {:?}",
                    parsed.validate()
                );
            }
            if !entry["max"].is_null() {
                let mut candidate = defaults_json.clone();
                put_at_path(&mut candidate, key, entry["max"].clone());
                if key == "split_train_ratio" || key == "split_val_ratio" {
                    let other = if key == "split_train_ratio" {
                        "split_val_ratio"
                    } else {
                        "split_train_ratio"
                    };
                    put_at_path(&mut candidate, other, serde_json::json!(0.0));
                }
                let parsed: WorkbenchSettings =
                    serde_json::from_value(candidate).expect("schema max deserializes");
                assert!(
                    parsed.validate().is_ok(),
                    "schema max for {key} rejected by validate: {:?}",
                    parsed.validate()
                );
            }
        }

        let duration = schema
            .iter()
            .find(|e| e["key"] == "bridge.window.duration_ms")
            .unwrap();
        assert_eq!(duration["min"], serde_json::json!(500));
        assert_eq!(duration["max"], serde_json::json!(30_000));
    }

    #[test]
    fn diff_json_values_reports_changed_leaves_only() {
        let old = serde_json::json!({ "a": 1, "nested": { "x": 10, "y": 20 } });
        let new = serde_json::json!({ "a": 1, "nested": { "x": 11, "y": 20 } });
        let mut changes = Vec::new();
        diff_json_values("", &old, &new, &mut changes);
        assert_eq!(
            changes,
            vec![serde_json::json!({ "key": "nested.x", "old": 10, "new": 11 })]
        );
    }
}
