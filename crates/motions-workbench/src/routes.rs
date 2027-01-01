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
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use motions_core::{
    AngleRuleEvaluator, BridgeBuffer, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader,
    ExerciseId, RepFinderConfig, RepSegment, SegmentationSpec, SignalSpec, SignalStats,
    SkeletonId, Split, TimeRange, assign_person_splits, build_window,
    compute_rep_metrics_for_signal, compute_segment_pose_profile, compute_signal_stats_in_range,
    evaluate_signal_series, find_segments_for_spec,
};
use motions_inference::{
    OneStageFormat, OneStageOnnxPoseBackend, extract_dot_table_with_joint_map,
    inspect_onnx_input_size, probe_video, read_dot_table, sha256_file,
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
use crate::dot_cache::{
    DOT_CACHE_LOCK_WAIT_TIMEOUT, DOT_EXTRACTION_CACHE_VERSION, DotCacheLockError, DotCacheLockGuard,
    ExistingDotDecision, ExistingDotMode, ExtractionDecoderConfig, ExtractionFingerprintInputs,
    acquire_dot_cache_lock, clone_table_for_session, decide_existing_dot_table_without_source,
    is_legacy_pose_sha_skip, lookup_cached_dot_table, publish_cached_dot_table_best_effort,
    stamp_table_provenance, validate_table_provenance, verify_expected_model_unchanged,
    verify_expected_source_unchanged,
};
use crate::evidence::{
    self, BuildVideoOptions, CardFileError, EvidenceBuilder,
};
use crate::labeling;
use crate::media_store::{
    cleanup_session_media, ingest_blob_bytes, ingest_blob_from_source, install_session_media_link,
    safe_media_filename, session_link_path,
};
use crate::profiles::{self, ExerciseProfile, ProfileSource};
use crate::rubrics::{self, CodeFaultEvaluation, FaultDecider};
use crate::state::{
    ActivityEvent, AppState, CancelJobResult, JobCancelHandle, JobRecord, JobStatus, LabelSource, LabelStatus,
    LiveEvent, LiveSession, ModelEntry, ProjectIndex, RepLabel, RunAcceleratorInfo,
    RunPromotionStatus, SplitHealth, StorageOrigin, TestingVideoEntry, TrainingRunEntry, TrainingRunMetrics,
    Verdict, VideoEntry, WorkbenchSettings, decide_run_promotion, detect_git_commit,
    downloadable_seeing_models, job_kind_to_step_id, next_run_id, now_ms, parse_run_number,
    sync_dir_files,
};

/// Standard LLM API-key environment variable names checked (presence-only, never values) by `/api/health`.
const KNOWN_API_KEY_ENVS: [&str; 8] = [
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "TOGETHER_API_KEY",
    "GROQ_API_KEY",
];

/// Builds the complete `axum` router (API + WebSocket + offline `ui/` static files).
pub fn build_router(state: AppState) -> Router {
    let ui_dir = state.ui_dir.clone();
    let base = Router::new()
        .route("/mcp", post(mcp_http_post).get(mcp_http_get).delete(mcp_http_delete))
        .route("/api/health", get(health))
        .route("/api/shutdown", post(shutdown_server))
        .route("/api/mcp/config", get(get_mcp_config))
        .route("/api/mcp/clients", get(get_mcp_clients))
        .route("/api/mcp/install", post(install_mcp_clients))
        .route("/api/mcp/uninstall", post(uninstall_mcp_clients))
        .route("/api/service/status", get(get_service_status))
        .route("/api/service/install", post(install_background_service))
        .route("/api/service/uninstall", post(uninstall_background_service))
        .route("/api/path/status", get(get_path_status))
        .route("/api/path/install", post(install_cli_path))
        .route("/api/path/uninstall", post(uninstall_cli_path))
        .route("/api/updates/status", get(get_update_status))
        .route("/api/updates/check", post(check_updates_now))
        .route("/api/updates/apply", post(start_update_apply_job))
        .route("/api/updates/prefs", put(put_update_prefs))
        .route("/api/environment/python", get(get_python_env_status))
        .route("/api/environment/setup-python", post(start_setup_python_job))
        .route(
            "/api/environment/accelerator/check",
            post(check_accelerator_endpoint),
        )
        .route("/api/guide", get(get_guide_index))
        .route("/api/guide/{topic}", get(get_guide_topic))
        .route("/api/pipeline/status", get(get_pipeline_status))
        .route(
            "/api/training-sessions",
            get(list_training_sessions).post(create_training_session),
        )
        .route(
            "/api/training-sessions/{id}",
            get(get_training_session).patch(patch_training_session),
        )
        .route(
            "/api/training-sessions/{id}/context",
            get(get_training_session_context),
        )
        .route(
            "/api/training-sessions/{id}/open-info",
            post(training_session_open_info),
        )
        .route(
            "/api/training-sessions/{id}/open",
            post(open_training_session),
        )
        .route(
            "/api/experiment-lines",
            get(list_experiment_lines).post(create_experiment_line),
        )
        .route(
            "/api/experiment-lines/{id}",
            get(get_experiment_line)
                .patch(patch_experiment_line)
                .delete(delete_experiment_line),
        )
        .route(
            "/api/experiment-lines/{id}/context",
            get(get_experiment_line_context),
        )
        .route(
            "/api/experiment-lines/{id}/decisions",
            post(post_experiment_line_decision),
        )
        .route("/api/index", get(get_index))
        .route("/api/videos", get(list_videos))
        .route("/api/videos/import", post(import_video))
        .route("/api/datasets/import", post(import_dataset))
        .route(
            "/api/videos/upload",
            post(upload_video).layer(axum::extract::DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/api/videos/{id}", patch(update_video).delete(delete_video))
        .route("/api/videos/{id}/stream", get(stream_video))
        .route("/api/videos/{id}/dots", get(get_video_dots))
        .route("/api/videos/{id}/dots/summary", get(get_video_dots_summary))
        .route("/api/testing/videos", get(list_testing_videos))
        .route("/api/testing/videos/import", post(import_testing_video))
        .route(
            "/api/testing/videos/upload",
            post(upload_testing_video)
                .layer(axum::extract::DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/api/testing/videos/{id}", delete(delete_testing_video))
        .route("/api/testing/videos/{id}/stream", get(stream_testing_video))
        .route("/api/testing/videos/{id}/dots", get(get_testing_video_dots))
        .route("/api/testing/videos/{id}/extract", post(start_testing_extract_job))
        .route("/api/testing/videos/{id}/evaluate", post(evaluate_testing_video))
        .route("/api/splits/auto", post(auto_assign_splits))
        .route("/api/splits/lock", post(lock_splits))
        .route("/api/jobs/reps", post(start_reps_job))
        .route("/api/reps", get(list_reps_cards))
        .route("/api/reps/{rep_id}", get(inspect_rep_card))
        .route("/api/rubrics", get(api_list_rubrics))
        .route("/api/exercises", get(api_list_exercises))
        .route(
            "/api/exercises/{exercise_id}",
            get(api_get_exercise).put(api_put_exercise),
        )
        .route("/api/rubrics/{exercise_id}", get(api_get_rubric))
        .route(
            "/api/rubrics/{exercise_id}/faults/{fault_id}",
            patch(api_set_rubric_fault),
        )
        .route("/api/signals/compute", post(compute_signals))
        .route("/api/intervals/inspect", post(inspect_interval))
        .route("/api/label-tasks/next", get(labeling::next_label_task))
        .route("/api/label-tasks/summary", get(labeling::label_tasks_summary))
        .route("/api/label-tasks/calibrate", post(calibration::calibrate_labels))
        .route("/api/label-tasks/calibration", get(calibration::get_calibration_report))
        .route("/api/label-tasks/{rep_id}/submit", post(labeling::submit_label_task))
        .route("/api/label-tasks/{rep_id}/release", post(labeling::release_label_task))
        .route("/api/label-tasks/{rep_id}/files/{name}", get(serve_label_task_file))
        .route("/api/labels", get(labeling::list_labels_filtered).post(create_label))
        .route("/api/labels/gold/import", post(calibration::import_gold_labels))
        .route("/api/labels/{id}", delete(delete_label))
        .route("/api/labels/{id}/tags", patch(update_label_tags))
        .route("/api/labels/{id}/resolve", post(labeling::resolve_label))
        .route("/api/methods", get(api_list_methods))
        .route("/api/methods/{name}", get(api_get_method).put(api_put_method))
        .route("/api/models", get(list_models))
        .route("/api/models/register", post(register_model))
        .route("/api/models/catalog", get(list_model_catalog))
        .route("/api/models/download", post(start_download_model_job))
        .route("/api/models/active", put(set_active_model))
        .route("/api/jobs", get(list_jobs))
        .route("/api/jobs/{id}", get(get_job))
        .route("/api/jobs/{id}/cancel", post(cancel_job))
        .route("/api/jobs/extract", post(start_extract_job))
        .route("/api/jobs/train", post(start_train_job))
        .route("/api/jobs/combine-runs", post(start_combine_runs_job))
        .route("/api/jobs/evaluate-run", post(start_evaluate_run_job))
        .route("/api/jobs/import-dots", post(start_import_dots_job))
        .route("/api/jobs/autolabel", post(autolabel::start_autolabel_job))
        .route("/ws/jobs/{id}", get(ws_job_logs))
        .route("/ws/activity", get(ws_activity))
        .route("/api/benchmark", get(get_benchmark))
        .route("/api/runs", get(list_runs))
        .route("/api/runs/{id}", get(get_run).delete(delete_run))
        .route("/api/runs/{id}/promote", post(promote_run))
        .route("/api/bundle/verify", get(api_verify_bundle))
        .route("/api/bundle/load", post(api_load_bundle))
        .route("/api/settings", get(get_settings).put(update_settings))
        .route("/api/settings/schema", get(get_settings_schema))
        .route("/api/settings/reset", post(reset_settings))
        .route("/api/agent-log", get(get_agent_log))
        .route("/api/evaluate/frame", post(evaluate_frame))
        .route("/ws/live", get(ws_live));

    let with_ui = if ui_dir.join("index.html").is_file() {
        base.fallback_service(ServeDir::new(ui_dir))
    } else {
        base.fallback(serve_embedded_ui)
    };

    with_ui
        .layer(from_fn_with_state(state.clone(), audit_log_middleware))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_embedded_ui(method: Method, uri: axum::http::Uri) -> Response {
    if method != Method::GET && method != Method::HEAD {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let Some((bytes, content_type)) = crate::embedded::lookup_ui_asset(uri.path()) else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    let builder = Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, content_type);
    if method == Method::HEAD {
        builder
            .body(axum::body::Body::empty())
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    } else {
        builder
            .body(axum::body::Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    }
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

// --------------------------------------------------------------------------- //
// ADR-038 v2 Wave 3A: training-session + experiment-line HTTP helpers.
// --------------------------------------------------------------------------- //

/// Loads the experiment-line store for the connected session, ensuring the
/// Main line exists when `ensure_main` is set (idempotent migration).
fn load_lines_store(
    state: &AppState,
    ensure_main: bool,
) -> Result<crate::lines::ExperimentLinesStore, (StatusCode, Json<serde_json::Value>)> {
    if ensure_main {
        let latest = state
            .index
            .try_read()
            .ok()
            .and_then(|idx| idx.runs.last().map(|r| r.run_id.clone()));
        crate::lines::ensure_main_line(
            &state.data_dir,
            &state.session_id,
            latest.as_deref(),
        )
        .map_err(|e| {
            guardrail_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "line_store_unavailable",
                format!("failed to load experiment lines: {e:#}"),
                Some(serde_json::json!({ "session_id": state.session_id })),
                vec![GuardrailSuggestedTool {
                    tool: "experiment_lines_list".to_string(),
                    args: None,
                }],
            )
        })
    } else {
        match crate::lines::load_store(&state.data_dir) {
            Ok(Some(store)) => Ok(store),
            Ok(None) => Ok(crate::lines::ExperimentLinesStore {
                version: 1,
                lines: Vec::new(),
            }),
            Err(e) => Err(guardrail_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "line_store_unavailable",
                format!("failed to load experiment lines: {e:#}"),
                Some(serde_json::json!({ "session_id": state.session_id })),
                vec![GuardrailSuggestedTool {
                    tool: "experiment_lines_list".to_string(),
                    args: None,
                }],
            )),
        }
    }
}

/// Actor identity for line mutations: `X-Motions-Actor` header, default `"human"`.
fn line_actor(headers: &axum::http::HeaderMap) -> String {
    headers
        .get("X-Motions-Actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("human")
        .to_string()
}

/// All runs of the connected session as lightweight line refs (legacy runs
/// without a line count as Main via `count_runs_in_line`).
fn run_line_refs(runs: &[TrainingRunEntry]) -> Vec<crate::lines::RunLineRef> {
    runs.iter()
        .map(|r| {
            let mut reference = crate::lines::RunLineRef::new(
                r.run_id.clone(),
                r.session_id.clone().unwrap_or_default(),
            );
            reference.line_id = Some(r.line_id.clone());
            reference
        })
        .collect()
}

/// Current session video/label IDs plus seeing-model SHA for drift/pinned math.
fn current_line_drift_inputs(
    idx: &ProjectIndex,
) -> (Vec<String>, Vec<String>, Option<String>, Option<String>) {
    let video_ids: Vec<String> = idx.videos.iter().map(|v| v.video_id.clone()).collect();
    let label_ids: Vec<String> = idx.labels.iter().map(|l| l.label_id.clone()).collect();
    let pose_sha = idx.active_pose_model_id.as_ref().and_then(|aid| {
        idx.models
            .iter()
            .find(|m| m.model_id == *aid)
            .and_then(|m| m.sha256.clone())
    });
    (
        video_ids,
        label_ids,
        Some(compute_test_lock_fingerprint(idx)),
        pose_sha,
    )
}

/// Ensures a line id exists in the store; returns the standard refusal body.
fn require_line_exists(
    store: &crate::lines::ExperimentLinesStore,
    line_id: &str,
    session_id: &str,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if store.lines.iter().any(|l| l.line_id == line_id) {
        return Ok(());
    }
    Err(guardrail_error(
        StatusCode::BAD_REQUEST,
        "line_not_found",
        format!(
            "Experiment line '{line_id}' does not exist in training session '{session_id}'."
        ),
        Some(serde_json::json!({ "line_id": line_id, "session_id": session_id })),
        vec![
            GuardrailSuggestedTool {
                tool: "experiment_lines_list".to_string(),
                args: None,
            },
            GuardrailSuggestedTool {
                tool: "experiment_lines_create".to_string(),
                args: Some(serde_json::json!({ "title": "<new line title>" })),
            },
        ],
    ))
}

/// Builds decoupled [`crate::lineage::ParentRunInfo`] snapshots for every run in
/// `index`, probing bundle manifests and artifact presence (ADR-038).
fn build_parent_run_infos(index: &ProjectIndex) -> Vec<crate::lineage::ParentRunInfo> {
    index
        .runs
        .iter()
        .map(|run| {
            let run_dir = FsPath::new(&run.run_dir).to_path_buf();
            let bundle_dir = FsPath::new(&run.bundle_dir).to_path_buf();
            let (pose_sha, skeleton, bridge, output_spec, encoder_bytes) =
                crate::lineage::read_bundle_compat_meta(&bundle_dir);
            let train_people = crate::lineage::extract_run_train_person_ids(&run_dir);
            crate::lineage::ParentRunInfo {
                run_id: run.run_id.clone(),
                session_id: run
                    .session_id
                    .clone()
                    .unwrap_or_else(|| crate::sessions::DEFAULT_SESSION_ID.to_string()),
                line_id: run.line_id.clone(),
                run_dir: run.run_dir.clone(),
                bundle_dir: run.bundle_dir.clone(),
                pose_model_id: run.pose_model_id.clone(),
                pose_model_sha256: pose_sha,
                skeleton_id: skeleton,
                bridge_version: bridge,
                output_spec,
                selected_model: run.selected_model.clone(),
                epochs: run.epochs,
                inherited_epochs: run.inherited_epochs.unwrap_or(0),
                parent_run_ids: run.parent_run_ids.clone(),
                train_person_ids: train_people,
                val_combined_score: run.metrics.val_combined_score,
                test_combined_score: Some(run.metrics.combined_score as f32),
                model_bytes: encoder_bytes,
                has_best_encoder_pt: run_dir
                    .join("artifacts")
                    .join("best_encoder.pt")
                    .is_file(),
                has_onnx: bundle_dir.join("movement_encoder.onnx").is_file(),
                external_dots_only: run.external_dots_only,
            }
        })
        .collect()
}

/// Current connected contract expectations: `(active pose SHA, skeleton, bridge)`.
fn current_compat_expectations(
    index: &ProjectIndex,
) -> (Option<String>, Option<String>, Option<String>) {
    let pose_sha = index.active_pose_model_id.as_ref().and_then(|aid| {
        index
            .models
            .iter()
            .find(|m| m.model_id == *aid)
            .and_then(|m| m.sha256.clone())
            .or_else(|| {
                index
                    .models
                    .iter()
                    .find(|m| m.model_id == *aid)
                    .and_then(|m| m.local_path.clone())
                    .and_then(|p| sha256_file(FsPath::new(&p)).ok())
            })
    });
    // Exported bundles always record the coco17 skeleton; when a pose model is
    // registered, trust its declared skeleton instead of hard-coding.
    let skeleton = index
        .active_pose_model_id
        .as_ref()
        .and_then(|aid| index.models.iter().find(|m| m.model_id == *aid))
        .map(|m| match m.skeleton_id {
            SkeletonId::Coco17 => "coco17".to_string(),
            SkeletonId::Halpe26 => "halpe_26".to_string(),
        });
    (pose_sha, skeleton, Some(motions_core::BRIDGE_VERSION.to_string()))
}

/// People with usable (accepted/gold) labeled val evidence + usable label count.
fn val_evidence(index: &ProjectIndex) -> (BTreeSet<String>, usize) {
    let split_by_video: HashMap<&str, Split> = index
        .videos
        .iter()
        .map(|v| (v.video_id.as_str(), v.split))
        .collect();
    let person_by_video: HashMap<&str, &str> = index
        .videos
        .iter()
        .map(|v| (v.video_id.as_str(), v.person_id.as_str()))
        .collect();
    let mut people: BTreeSet<String> = BTreeSet::new();
    let mut count = 0usize;
    for label in &index.labels {
        if !matches!(label.status, LabelStatus::Accepted | LabelStatus::Gold) {
            continue;
        }
        if split_by_video.get(label.video_id.as_str()).copied() != Some(Split::Val) {
            continue;
        }
        count += 1;
        if let Some(person) = person_by_video.get(label.video_id.as_str()) {
            if !person.trim().is_empty() {
                people.insert(person.to_string());
            }
        } else if !label.person_id.trim().is_empty() {
            people.insert(label.person_id.clone());
        }
    }
    (people, count)
}

/// Runs the shared ADR-038 lineage guards (parents → compatibility →
/// untouched-val) before any test lock or job spawn. Zero test-budget use on
/// refusal; the returned report carries inherited epochs/people + cost.
#[allow(clippy::too_many_arguments)]
fn validate_lineage_guards(
    state: &AppState,
    index: &ProjectIndex,
    strategy: crate::lineage::RunStrategy,
    requested_parent_ids: &[String],
) -> Result<
    (
        crate::lineage::CompatibilityReport,
        Vec<crate::lineage::ParentRunInfo>,
    ),
    Response,
> {
    let all_infos = build_parent_run_infos(index);
    let parents = match crate::lineage::parse_and_validate_parents(
        &state.session_id,
        strategy,
        requested_parent_ids,
        &all_infos,
    ) {
        Ok(p) => p,
        Err(e) => {
            return Err((StatusCode::BAD_REQUEST, Json(e.to_json())).into_response());
        }
    };
    let by_id: BTreeMap<String, &crate::lineage::ParentRunInfo> = all_infos
        .iter()
        .map(|info| (info.run_id.clone(), info))
        .collect();
    let (expected_pose, expected_skeleton, expected_bridge) =
        current_compat_expectations(index);
    let report = crate::lineage::check_compatibility(
        strategy,
        &parents,
        &by_id,
        expected_pose.as_deref(),
        expected_skeleton.as_deref(),
        expected_bridge.as_deref(),
    );
    if let Err(e) = crate::lineage::validate_compatibility_guard(&report) {
        return Err((StatusCode::BAD_REQUEST, Json(e.to_json())).into_response());
    }
    let (val_people, val_count) = val_evidence(index);
    let inherited: BTreeSet<String> = report
        .inherited_train_person_ids
        .iter()
        .cloned()
        .collect();
    if let Err(e) = crate::lineage::validate_untouched_val_guard(
        strategy,
        &val_people,
        val_count,
        &inherited,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(e.to_json())).into_response());
    }
    Ok((report, all_infos))
}

/// Parses a lineage strategy name; on failure returns the standard refusal body.
fn parse_run_strategy(raw: &str) -> Result<crate::lineage::RunStrategy, Response> {
    crate::lineage::RunStrategy::parse(raw).ok_or_else(|| {
        guardrail_error(
            StatusCode::BAD_REQUEST,
            "invalid_strategy",
            format!(
                "Unknown run strategy '{raw}' (expected from_scratch, continue, ensemble, weight_average, or distill)."
            ),
            Some(serde_json::json!({ "strategy": raw })),
            vec![GuardrailSuggestedTool {
                tool: "train_start".to_string(),
                args: Some(serde_json::json!({ "strategy": "from_scratch" })),
            }],
        )
        .into_response()
    })
}

/// Record for one catalog session by id (404 guardrail when absent).
fn find_session_record(
    catalog: &crate::sessions::SessionCatalog,
    session_id: &str,
) -> Result<crate::sessions::TrainingSessionRecord, Response> {
    catalog
        .sessions
        .iter()
        .find(|r| r.session_id == session_id)
        .cloned()
        .ok_or_else(|| {
            guardrail_error(
                StatusCode::NOT_FOUND,
                "session_not_found",
                format!("Training session '{session_id}' was not found in the catalog."),
                Some(serde_json::json!({ "session_id": session_id })),
                vec![GuardrailSuggestedTool {
                    tool: "training_sessions_list".to_string(),
                    args: None,
                }],
            )
            .into_response()
        })
}

/// Live current pipeline step id for the connected session (best effort).
fn live_current_step(idx: &ProjectIndex) -> Option<String> {
    let status = compute_pipeline_status(idx, false, false, 0);
    status
        .steps
        .iter()
        .find(|s| s.run_state == StepRunState::Working)
        .map(|s| s.id.clone())
        .or_else(|| status.steps.iter().find(|s| !s.done).map(|s| s.id.clone()))
}

/// One concrete tool call an agent can execute immediately after a guardrail refusal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardrailSuggestedTool {
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_json::Value>,
}

/// Universal structured refusal envelope (`ADR-035` §2B). Always includes the legacy
/// `"error"` string so existing UI/CLI/MCP clients keep working unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardrailError {
    pub error: String,
    pub reason_code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_tools: Vec<GuardrailSuggestedTool>,
}

/// Builds a standardized guardrail rejection response.
pub fn guardrail_error(
    status: StatusCode,
    reason_code: &str,
    error: impl Into<String>,
    details: Option<serde_json::Value>,
    suggested_tools: Vec<GuardrailSuggestedTool>,
) -> (StatusCode, Json<serde_json::Value>) {
    let err = error.into();
    let body = GuardrailError {
        error: err.clone(),
        reason_code: reason_code.to_string(),
        details,
        suggested_tools,
    };
    let value = serde_json::to_value(&body)
        .unwrap_or_else(|_| serde_json::json!({ "error": err, "reason_code": reason_code }));
    (status, Json(value))
}

async fn load_layered_profile(
    state: &AppState,
    exercise_id: &str,
) -> std::result::Result<Option<(ExerciseProfile, ProfileSource)>, String> {
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let ex = exercise_id.to_string();
    tokio::task::spawn_blocking(move || {
        profiles::load_profile_layered(&data_dir, &repo_root, &ex)
    })
    .await
    .map_err(|e| format!("profile loader task failed: {e}"))?
}

fn segmentation_mode(segmentation: &SegmentationSpec) -> &'static str {
    match segmentation {
        SegmentationSpec::Cycle { .. } => "cycle",
        SegmentationSpec::Hold { .. } => "hold",
        SegmentationSpec::Intervals {} => "intervals",
    }
}

fn profile_segmentation_signal(segmentation: &SegmentationSpec) -> Option<SignalSpec> {
    match segmentation {
        SegmentationSpec::Cycle { signal, .. } | SegmentationSpec::Hold { signal, .. } => {
            Some(signal.clone())
        }
        SegmentationSpec::Intervals {} => None,
    }
}

fn profile_primary_signal(profile: &ExerciseProfile) -> Option<SignalSpec> {
    profile_segmentation_signal(&profile.segmentation)
        .or_else(|| profile.signals.values().next().cloned())
}

fn profile_superset_json(profile: &ExerciseProfile, source: ProfileSource) -> serde_json::Value {
    let mut value = serde_json::to_value(profile).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "source".to_string(),
            serde_json::Value::String(source.as_str().to_string()),
        );
    }
    value
}

fn humanize_exercise_id(exercise_id: &str) -> String {
    exercise_id
        .split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

async fn api_list_exercises(State(state): State<AppState>) -> Response {
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let listed = tokio::task::spawn_blocking(move || {
        profiles::list_profiles_layered(&data_dir, &repo_root)
    })
    .await;
    let (profiles_list, errors) = match listed {
        Ok(v) => v,
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("profile loader task failed: {e}"),
            );
        }
    };
    let profile_map: BTreeMap<String, (ExerciseProfile, ProfileSource)> = profiles_list
        .into_iter()
        .map(|(p, source)| (p.exercise_id.clone(), (p, source)))
        .collect();

    let idx = state.index.read().await;
    let mut clip_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ids: BTreeSet<String> = profile_map.keys().cloned().collect();
    for v in &idx.videos {
        let ex = v.exercise_id.trim();
        if !ex.is_empty() {
            *clip_counts.entry(ex.to_string()).or_insert(0) += 1;
            ids.insert(ex.to_string());
        }
    }
    for l in &idx.labels {
        let ex = l.exercise_id.trim();
        if !ex.is_empty() {
            ids.insert(ex.to_string());
        }
    }
    drop(idx);

    let items: Vec<serde_json::Value> = ids
        .into_iter()
        .map(|id| {
            let entry = profile_map.get(&id);
            let profile = entry.map(|(p, _)| p);
            let title = profile
                .map(|p| p.title.clone())
                .unwrap_or_else(|| humanize_exercise_id(&id));
            serde_json::json!({
                "exercise_id": id,
                "title": title,
                "has_rubric": profile.is_some(),
                "rubric_version": profile.map(|p| p.rubric_version.clone()),
                "detection_supported": matches!(id.as_str(), "squat" | "glute_bridge" | "bird_dog"),
                "clip_count": clip_counts.get(&id).copied().unwrap_or(0),
                "segmentation_mode": profile.map(|p| segmentation_mode(&p.segmentation)),
                "profile_source": entry.map(|(_, source)| source.as_str()),
            })
        })
        .collect();
    let rubric_errors: Vec<serde_json::Value> = errors
        .into_iter()
        .map(|(file, error)| serde_json::json!({ "file": file, "error": error }))
        .collect();
    Json(serde_json::json!({
        "exercises": items,
        "rubric_errors": rubric_errors,
    }))
    .into_response()
}

async fn api_get_exercise(
    State(state): State<AppState>,
    Path(exercise_id): Path<String>,
) -> Response {
    match load_layered_profile(&state, &exercise_id).await {
        Ok(Some((profile, source))) => Json(profile_superset_json(&profile, source)).into_response(),
        Ok(None) => json_err(
            StatusCode::NOT_FOUND,
            format!("No exercise profile found for exercise_id '{exercise_id}'"),
        ),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load exercise profile '{exercise_id}': {e}"),
        ),
    }
}

async fn api_put_exercise(
    State(state): State<AppState>,
    Path(exercise_id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let mut profile: ExerciseProfile = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "invalid_profile",
                format!("invalid exercise profile JSON: {e}"),
                Some(serde_json::json!({ "exercise_id": exercise_id })),
                Vec::new(),
            )
            .into_response();
        }
    };
    if profile.exercise_id.trim() != exercise_id.trim() {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "invalid_profile",
            format!(
                "profile exercise_id '{}' does not match path exercise_id '{}'",
                profile.exercise_id, exercise_id
            ),
            Some(serde_json::json!({
                "path_exercise_id": exercise_id,
                "body_exercise_id": profile.exercise_id,
            })),
            Vec::new(),
        )
        .into_response();
    }
    profile.exercise_id = exercise_id.clone();

    // Inherit per-fault `target_joints` for matching fault IDs when omitted (`None`), so
    // partial edits (e.g. Protocol P1 description/required_views changes via `exercises_save`)
    // never silently drop existing joint supervision. Explicit `[]` (`Some(vec![])`) still clears.
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let existing_profile = {
        let data_dir = data_dir.clone();
        let repo_root = repo_root.clone();
        let id = exercise_id.clone();
        tokio::task::spawn_blocking(move || {
            profiles::load_profile_layered(&data_dir, &repo_root, &id)
        })
        .await
        .ok()
        .and_then(Result::ok)
        .flatten()
        .map(|(p, _)| p)
    };
    if let Some(existing) = existing_profile {
        for fault in &mut profile.faults {
            if fault.target_joints.is_none()
                && let Some(old_fault) = existing.faults.iter().find(|f| f.id == fault.id)
                && let Some(old_joints) = &old_fault.target_joints
            {
                fault.target_joints = Some(old_joints.clone());
            }
        }
    }

    if let Err(e) = profile.validate() {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "invalid_profile",
            format!("invalid exercise profile: {e}"),
            Some(serde_json::json!({ "exercise_id": exercise_id })),
            Vec::new(),
        )
        .into_response();
    }

    let saved = tokio::task::spawn_blocking(move || {
        profiles::save_profile_atomic(&data_dir, &repo_root, profile)
    })
    .await;
    let outcome = match saved {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(e)) => {
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "invalid_profile",
                format!("failed to save exercise profile: {e}"),
                Some(serde_json::json!({ "exercise_id": exercise_id })),
                Vec::new(),
            )
            .into_response();
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("profile save task failed: {e}"),
            );
        }
    };

    let new_version = outcome.profile.rubric_version.clone();
    let labels_on_older_version;
    {
        let mut idx = state.index.write().await;
        labels_on_older_version = idx
            .labels
            .iter()
            .filter(|l| {
                l.exercise_id == exercise_id
                    && l.rubric_version.as_deref() != Some(new_version.as_str())
            })
            .count();
        idx.mark_step_updated("labels");
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist project index after profile save: {e}"),
            );
        }
    }

    Json(serde_json::json!({
        "profile": outcome.profile,
        "old_rubric_version": outcome.old_rubric_version,
        "new_rubric_version": outcome.new_rubric_version,
        "auto_bumped": outcome.auto_bumped,
        "labels_on_older_version": labels_on_older_version,
    }))
    .into_response()
}

async fn api_list_rubrics(State(state): State<AppState>) -> Response {
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let listed = tokio::task::spawn_blocking(move || {
        profiles::list_profiles_layered(&data_dir, &repo_root)
    })
    .await;
    match listed {
        Ok((profiles_list, errors)) => {
            for (file, error) in &errors {
                eprintln!("warning: skipping invalid rubric/profile {file}: {error}");
            }
            let list: Vec<serde_json::Value> = profiles_list
                .into_iter()
                .map(|(profile, source)| profile_superset_json(&profile, source))
                .collect();
            Json(list).into_response()
        }
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("rubric loader task failed: {e}"),
        ),
    }
}

async fn api_get_rubric(
    State(state): State<AppState>,
    Path(exercise_id): Path<String>,
) -> Response {
    match load_layered_profile(&state, &exercise_id).await {
        Ok(Some((profile, source))) => Json(profile_superset_json(&profile, source)).into_response(),
        Ok(None) => json_err(
            StatusCode::NOT_FOUND,
            format!("No rubric found for exercise_id '{exercise_id}'"),
        ),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load rubric '{exercise_id}': {e}"),
        ),
    }
}

async fn api_set_rubric_fault(
    State(state): State<AppState>,
    Path((exercise_id, fault_id)): Path<(String, String)>,
    payload: Result<Json<rubrics::SetRubricFaultRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(e) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid rubric fault update body: {e}"),
            );
        }
    };
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let enabled = req.auto_label_enabled;
    let res = tokio::task::spawn_blocking(move || -> std::result::Result<serde_json::Value, (StatusCode, String)> {
        let Some((mut profile, _source)) =
            profiles::load_profile_layered(&data_dir, &repo_root, &exercise_id)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?
        else {
            return Err((
                StatusCode::NOT_FOUND,
                format!("No rubric found for exercise_id '{exercise_id}'"),
            ));
        };
        let Some(fault) = profile.faults.iter_mut().find(|f| f.id == fault_id) else {
            return Err((
                StatusCode::NOT_FOUND,
                format!("Fault '{fault_id}' not found in rubric '{exercise_id}'"),
            ));
        };
        if fault.decided_by != FaultDecider::Llm {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "Fault '{fault_id}' in rubric '{exercise_id}' is code-decided; auto_label_enabled only applies to LLM-decided faults."
                ),
            ));
        }
        let previous = fault.auto_label_enabled;
        fault.auto_label_enabled = enabled;
        let updated_fault = fault.clone();
        let outcome = profiles::save_profile_atomic(&data_dir, &repo_root, profile)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("failed to save profile: {e}")))?;
        Ok(serde_json::json!({
            "exercise_id": outcome.profile.exercise_id,
            "rubric_version": outcome.new_rubric_version,
            "fault_id": fault_id,
            "previous_auto_label_enabled": previous,
            "auto_label_enabled": enabled,
            "fault": updated_fault,
            "auto_bumped": outcome.auto_bumped,
            "old_rubric_version": outcome.old_rubric_version,
            "new_rubric_version": outcome.new_rubric_version,
            "profile": outcome.profile,
        }))
    })
    .await;
    match res {
        Ok(Ok(val)) => {
            let mut idx = state.index.write().await;
            idx.mark_step_updated("labels");
            let _ = idx.save_atomic(&state.index_path);
            Json(val).into_response()
        }
        Ok(Err((status, msg))) => json_err(status, msg),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("rubric update task failed: {e}"),
        ),
    }
}

#[derive(Debug, Deserialize)]
struct SignalsComputeRequest {
    video_id: String,
    signals: Vec<SignalSpec>,
    #[serde(default)]
    max_points: Option<usize>,
    #[serde(default)]
    compare_reference: bool,
    #[serde(default)]
    reference_segment_id: Option<String>,
}

fn profile_smoothing_window(profile: Option<&ExerciseProfile>) -> usize {
    match profile.map(|p| &p.segmentation) {
        Some(SegmentationSpec::Cycle { smoothing_window, .. })
        | Some(SegmentationSpec::Hold { smoothing_window, .. }) => (*smoothing_window).max(1),
        _ => RepFinderConfig::default().smoothing_window,
    }
}

fn collect_inspection_signal_specs(
    profile: Option<&ExerciseProfile>,
    exercise_id: &str,
) -> Vec<(String, SignalSpec)> {
    let primary = profile
        .and_then(profile_primary_signal)
        .or_else(|| evidence::starter_signal_spec_for(exercise_id))
        .unwrap_or(SignalSpec::TorsoTilt);
    let mut out = vec![("primary".to_string(), primary)];
    if let Some(p) = profile {
        for (name, signal) in &p.signals {
            out.push((name.clone(), signal.clone()));
        }
    }
    out
}

fn inspection_signals_json(
    table: &DotTable,
    profile: Option<&ExerciseProfile>,
    exercise_id: &str,
    start_ms: u64,
    end_ms: u64,
    min_keypoint_score: f32,
) -> Vec<serde_json::Value> {
    let smoothing_window = profile_smoothing_window(profile);
    collect_inspection_signal_specs(profile, exercise_id)
        .into_iter()
        .map(|(name, signal)| {
            let stats = compute_signal_stats_in_range(
                table,
                &signal,
                start_ms,
                end_ms,
                smoothing_window,
                min_keypoint_score,
            );
            serde_json::json!({
                "name": name,
                "role": if name == "primary" { "primary" } else { "named" },
                "signal": signal,
                "signal_name": signal.name(),
                "unit": signal.unit(),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "stats": stats,
            })
        })
        .collect()
}

fn overlapping_labels_json(
    labels: &[RepLabel],
    video_id: &str,
    start_ms: u64,
    end_ms: u64,
) -> Vec<serde_json::Value> {
    let mut matched: Vec<&RepLabel> = labels
        .iter()
        .filter(|l| l.video_id == video_id && l.start_ms < end_ms && l.end_ms > start_ms)
        .collect();
    matched.sort_by(|a, b| {
        a.start_ms
            .cmp(&b.start_ms)
            .then_with(|| a.end_ms.cmp(&b.end_ms))
            .then_with(|| a.label_id.cmp(&b.label_id))
    });
    matched
        .into_iter()
        .map(|l| serde_json::to_value(l).unwrap_or(serde_json::Value::Null))
        .collect()
}

fn inline_images_json(
    grid_bytes: &[u8],
    grid_mime: &str,
    chart_bytes: Option<(&[u8], &str)>,
    reference: Option<(&[u8], &str)>,
) -> serde_json::Value {
    let is_jpeg = grid_mime.to_ascii_lowercase().contains("jpeg");
    let ext = if is_jpeg { "jpeg" } else { "png" };
    let mut obj = serde_json::Map::new();
    obj.insert("format".to_string(), serde_json::json!(ext));
    obj.insert(
        "grid_base64".to_string(),
        serde_json::json!(BASE64_STANDARD.encode(grid_bytes)),
    );
    obj.insert("grid_mime".to_string(), serde_json::json!(grid_mime));
    obj.insert(
        format!("grid_{ext}_base64"),
        serde_json::json!(BASE64_STANDARD.encode(grid_bytes)),
    );
    if let Some((chart_bytes, chart_mime)) = chart_bytes {
        obj.insert(
            "chart_base64".to_string(),
            serde_json::json!(BASE64_STANDARD.encode(chart_bytes)),
        );
        obj.insert("chart_mime".to_string(), serde_json::json!(chart_mime));
        let chart_ext = if chart_mime.to_ascii_lowercase().contains("jpeg") {
            "jpeg"
        } else {
            "png"
        };
        obj.insert(
            format!("chart_{chart_ext}_base64"),
            serde_json::json!(BASE64_STANDARD.encode(chart_bytes)),
        );
    }
    if let Some((ref_bytes, ref_mime)) = reference {
        obj.insert(
            "reference_base64".to_string(),
            serde_json::json!(BASE64_STANDARD.encode(ref_bytes)),
        );
        obj.insert("reference_mime".to_string(), serde_json::json!(ref_mime));
    }
    serde_json::Value::Object(obj)
}

struct InspectVideoInfo {
    video_id: String,
    local_path: String,
    dot_table_path: Option<String>,
    exercise_id: String,
}

async fn resolve_inspect_video(
    state: &AppState,
    video_id: &str,
) -> Option<InspectVideoInfo> {
    let idx = state.index.read().await;
    if let Some(v) = idx.videos.iter().find(|v| v.video_id == video_id) {
        return Some(InspectVideoInfo {
            video_id: v.video_id.clone(),
            local_path: v.local_path.clone(),
            dot_table_path: v.dot_table_path.clone(),
            exercise_id: v.exercise_id.clone(),
        });
    }
    idx.testing_videos
        .iter()
        .find(|v| v.video_id == video_id)
        .map(|v| InspectVideoInfo {
            video_id: v.video_id.clone(),
            local_path: v.local_path.clone(),
            dot_table_path: v.dot_table_path.clone(),
            exercise_id: v.exercise_id.clone(),
        })
}

async fn compute_signals(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: SignalsComputeRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid signals compute request body: {e}"),
            );
        }
    };
    let video_id = req.video_id.trim().to_string();
    if video_id.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "video_id must not be empty");
    }
    if req.signals.is_empty() || req.signals.len() > 8 {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "signals must contain 1..=8 SignalSpec entries (got {})",
                req.signals.len()
            ),
        );
    }
    let max_points = req.max_points.unwrap_or(200);
    if !(1..=1000).contains(&max_points) {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("max_points must be between 1 and 1000 (got {max_points})"),
        );
    }
    let (dot_path, min_score, exercise_id, camera_view, all_videos, labels) = {
        let idx = state.index.read().await;
        let project_video = idx.videos.iter().find(|v| v.video_id == video_id);
        let testing_video = idx.testing_videos.iter().find(|v| v.video_id == video_id);
        let dot_path = project_video
            .and_then(|v| v.dot_table_path.clone())
            .or_else(|| testing_video.and_then(|v| v.dot_table_path.clone()));
        let exercise_id = project_video
            .map(|v| v.exercise_id.clone())
            .or_else(|| testing_video.map(|v| v.exercise_id.clone()))
            .unwrap_or_default();
        let camera_view = project_video.and_then(|v| v.camera_view.clone());
        (
            dot_path,
            idx.settings.bridge.min_keypoint_score,
            exercise_id,
            camera_view,
            idx.videos.clone(),
            idx.labels.clone(),
        )
    };
    let Some(dot_path) = dot_path.filter(|p| !p.trim().is_empty()) else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Video '{video_id}' has no dot table extracted yet."),
        );
    };
    if !FsPath::new(&dot_path).is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Dot table file for video '{video_id}' is missing on disk: {dot_path}"),
        );
    }
    let profile = match load_layered_profile(&state, &exercise_id).await {
        Ok(p) => p.map(|(profile, _)| profile),
        Err(_) => None,
    };
    let compare_reference = req.compare_reference;
    let reference_segment_id = req
        .reference_segment_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let data_dir = state.data_dir.clone();

    let signals = req.signals;
    let vid = video_id.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<serde_json::Value> {
        let table = read_dot_table(FsPath::new(&dot_path))?;
        let mut out = Vec::with_capacity(signals.len());
        for spec in signals {
            let series = evaluate_signal_series(&table, &spec, min_score, max_points);
            out.push(serde_json::json!({
                "signal": spec,
                "name": series.name,
                "unit": series.unit,
                "timestamps_ms": series.timestamps_ms,
                "values": series.values,
                "stats": series.stats,
                "min_ms": series.min_ms,
                "max_ms": series.max_ms,
                "valid_fraction": series.valid_fraction,
            }));
        }
        let reference_comparison = if compare_reference {
            let min_ts = table.frames.iter().map(|f| f.timestamp_ms).min();
            let max_ts = table.frames.iter().map(|f| f.timestamp_ms).max();
            let segment_profile = match (min_ts, max_ts) {
                (Some(start), Some(end)) => {
                    compute_segment_pose_profile(&table, start, end, min_score)
                }
                _ => BTreeMap::new(),
            };
            let mut reference_profile: Option<BTreeMap<String, f32>> = None;
            if let Some(segment_id) = reference_segment_id.as_deref() {
                let label = labels.iter().find(|l| {
                    l.label_id == segment_id
                        || l.rep_id.as_deref() == Some(segment_id)
                });
                if let Some(label) = label
                    && let Some(ref_video) =
                        all_videos.iter().find(|v| v.video_id == label.video_id)
                    && let Some(ref_dot) = ref_video.dot_table_path.as_deref()
                    && FsPath::new(ref_dot).is_file()
                    && let Ok(ref_table) = read_dot_table(FsPath::new(ref_dot))
                {
                    let profile = compute_segment_pose_profile(
                        &ref_table,
                        label.start_ms,
                        label.end_ms,
                        min_score,
                    );
                    if !profile.is_empty() {
                        reference_profile = Some(profile);
                    }
                }
                if reference_profile.is_none()
                    && !segment_id.contains('/')
                    && !segment_id.contains("..")
                {
                    let task_path = data_dir
                        .join("label_tasks")
                        .join(segment_id)
                        .join("task.json");
                    if let Ok(raw) = fs::read_to_string(&task_path)
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
                        && let Some(video_id) = val.get("video_id").and_then(|v| v.as_str())
                        && let Some(rep) = val.get("rep")
                        && let (Some(start_ms), Some(end_ms)) = (
                            rep.get("start_ms").and_then(|v| v.as_u64()),
                            rep.get("end_ms").and_then(|v| v.as_u64()),
                        )
                        && let Some(ref_video) =
                            all_videos.iter().find(|v| v.video_id == video_id)
                        && let Some(ref_dot) = ref_video.dot_table_path.as_deref()
                        && FsPath::new(ref_dot).is_file()
                        && let Ok(ref_table) = read_dot_table(FsPath::new(ref_dot))
                    {
                        let profile = compute_segment_pose_profile(
                            &ref_table, start_ms, end_ms, min_score,
                        );
                        if !profile.is_empty() {
                            reference_profile = Some(profile);
                        }
                    }
                }
            }
            if reference_profile.is_none() {
                reference_profile = evidence::compute_reference_pose_profile(
                    &all_videos,
                    &exercise_id,
                    camera_view.as_deref(),
                    profile.as_ref(),
                    min_score,
                    &RepFinderConfig::default(),
                )
                .ok()
                .flatten();
            }
            match (segment_profile.is_empty(), reference_profile) {
                (false, Some(reference)) => {
                    rubrics::compare_pose_profiles(&segment_profile, &reference, 3)
                        .ok()
                        .and_then(|summary| serde_json::to_value(summary).ok())
                }
                _ => None,
            }
        } else {
            None
        };
        Ok(serde_json::json!({
            "video_id": vid,
            "signals": out,
            "reference_comparison": reference_comparison,
        }))
    })
    .await;
    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => json_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("signal evaluation task failed: {e}"),
        ),
    }
}

#[derive(Debug, Deserialize)]
struct IntervalInspectRequest {
    video_id: String,
    start_ms: u64,
    end_ms: u64,
    #[serde(default)]
    keyframes: Option<usize>,
    #[serde(default = "default_true_bool")]
    inline: bool,
    #[serde(default)]
    image_format: Option<String>,
    #[serde(default)]
    include_signals: bool,
    #[serde(default)]
    include_labels: bool,
}

async fn inspect_interval(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: IntervalInspectRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid interval inspect request body: {e}"),
            );
        }
    };
    if req.video_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "video_id must not be empty");
    }
    if req.start_ms >= req.end_ms {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "invalid interval: require 0 <= start_ms < end_ms (got start_ms={}, end_ms={})",
                req.start_ms, req.end_ms
            ),
        );
    }
    let image_format = req
        .image_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("jpeg")
        .to_ascii_lowercase();
    if !matches!(image_format.as_str(), "jpeg" | "jpg" | "png") {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "unsupported image_format '{image_format}': expected \"jpeg\" or \"png\""
            ),
        );
    }
    let Some(video) = resolve_inspect_video(&state, &req.video_id).await else {
        return json_err(
            StatusCode::NOT_FOUND,
            format!("Video '{}' not found in project or testing videos.", req.video_id),
        );
    };
    let Some(dot_path) = video
        .dot_table_path
        .clone()
        .filter(|p| !p.trim().is_empty())
    else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Video '{}' has no dot table extracted yet. Run dot extraction first.",
                req.video_id
            ),
        );
    };
    if !FsPath::new(&dot_path).is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Dot table file for video '{}' is missing on disk: {dot_path}",
                req.video_id
            ),
        );
    }
    if !FsPath::new(&video.local_path).is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Video file for '{}' is missing on disk: {}",
                req.video_id, video.local_path
            ),
        );
    }

    let profile = match load_layered_profile(&state, &video.exercise_id).await {
        Ok(p) => p.map(|(profile, _)| profile),
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load profile '{}': {e}", video.exercise_id),
            );
        }
    };
    let min_score = state.index.read().await.settings.bridge.min_keypoint_score;
    let keyframes = req.keyframes.unwrap_or(6);
    let include_signals = req.include_signals;
    let start_ms = req.start_ms;
    let end_ms = req.end_ms;
    let video_id = video.video_id.clone();
    let exercise_id = video.exercise_id.clone();
    let local_path = video.local_path.clone();
    let dot_path_clone = dot_path.clone();
    let image_format_clone = image_format.clone();

    let res = tokio::task::spawn_blocking(
        move || -> anyhow::Result<(evidence::StatelessIntervalEvidence, Option<Vec<serde_json::Value>>)> {
            let table = read_dot_table(FsPath::new(&dot_path_clone))?;
            let signal_spec = profile.as_ref().and_then(profile_primary_signal);
            let ev = evidence::build_stateless_interval_evidence(
                FsPath::new(&local_path),
                &table,
                &video_id,
                &exercise_id,
                start_ms,
                end_ms,
                keyframes,
                signal_spec.as_ref(),
                &image_format_clone,
                min_score,
            )?;
            let signals = if include_signals {
                Some(inspection_signals_json(
                    &table,
                    profile.as_ref(),
                    &exercise_id,
                    start_ms,
                    end_ms,
                    min_score,
                ))
            } else {
                None
            };
            Ok((ev, signals))
        },
    )
    .await;
    let (ev, signals) = match res {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return json_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("interval evidence task failed: {e}"),
            );
        }
    };

    let mut map = serde_json::Map::new();
    map.insert("video_id".to_string(), serde_json::json!(ev.video_id));
    map.insert("exercise_id".to_string(), serde_json::json!(ev.exercise_id));
    map.insert("start_ms".to_string(), serde_json::json!(ev.start_ms));
    map.insert("end_ms".to_string(), serde_json::json!(ev.end_ms));
    map.insert(
        "segment_kind".to_string(),
        serde_json::json!("interval"),
    );
    map.insert(
        "metrics".to_string(),
        serde_json::to_value(&ev.metrics).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "segment".to_string(),
        serde_json::to_value(&ev.segment).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "keyframes".to_string(),
        serde_json::to_value(&ev.keyframes).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "timestamps_ms".to_string(),
        serde_json::json!(ev.timestamps_ms),
    );
    map.insert("signal_name".to_string(), serde_json::json!(ev.signal_name));
    map.insert("signal_unit".to_string(), serde_json::json!(ev.signal_unit));
    map.insert(
        "signal_stats".to_string(),
        serde_json::to_value(ev.signal_stats).unwrap_or(serde_json::Value::Null),
    );
    map.insert("warnings".to_string(), serde_json::json!(ev.warnings));
    if req.inline {
        let inline = inline_images_json(
            &ev.grid_bytes,
            &ev.grid_mime,
            Some((&ev.chart_bytes, &ev.chart_mime)),
            None,
        );
        map.insert("inline_images".to_string(), inline);
    }
    if let Some(signals) = signals {
        map.insert("signals".to_string(), serde_json::json!(signals));
    }
    if req.include_labels {
        let labels = state.index.read().await;
        let matching = overlapping_labels_json(&labels.labels, &req.video_id, start_ms, end_ms);
        map.insert("labels".to_string(), serde_json::json!(matching));
    }
    Json(serde_json::Value::Object(map)).into_response()
}

#[derive(Debug, Deserialize, Default)]
struct RepInspectQuery {
    #[serde(default)]
    include_signals: bool,
    #[serde(default)]
    include_labels: bool,
    #[serde(default)]
    include_images: Option<bool>,
    #[serde(default)]
    include_reference: Option<bool>,
    #[serde(default)]
    image_format: Option<String>,
}

async fn inspect_rep_card(
    State(state): State<AppState>,
    Path(rep_id): Path<String>,
    query: Result<Query<RepInspectQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    if !labeling::is_safe_rep_id(&rep_id) {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("invalid rep_id '{rep_id}': must be a task card folder name like '<video_id>_r0'"),
        );
    }
    let (mut task_val, task, card_metrics) =
        match labeling::load_card_files(state.data_dir.clone(), rep_id.clone()).await {
            Ok(v) => v,
            Err(msg) => {
                let status = if msg.contains("not found") {
                    StatusCode::NOT_FOUND
                } else {
                    StatusCode::BAD_REQUEST
                };
                return json_err(status, msg);
            }
        };
    let profile = match load_layered_profile(&state, &task.exercise_id).await {
        Ok(p) => p.map(|(profile, _)| profile),
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load profile '{}': {e}", task.exercise_id),
            );
        }
    };
    let (min_score, current_split) = {
        let idx = state.index.read().await;
        let split = idx
            .videos
            .iter()
            .find(|v| v.video_id == task.video_id)
            .map(|v| v.split);
        (idx.settings.bridge.min_keypoint_score, split)
    };
    if let Some(sp) = current_split
        && let Ok(val) = serde_json::to_value(sp)
        && let Some(obj) = task_val.as_object_mut()
    {
        obj.insert("split".to_string(), val);
    }

    let mut map = serde_json::Map::new();
    map.insert("rep_id".to_string(), serde_json::json!(rep_id));
    let rubric_json = task_val
        .get("rubric")
        .cloned()
        .filter(|v| !v.is_null())
        .or_else(|| {
            profile
                .as_ref()
                .and_then(|p| serde_json::to_value(p.to_rubric()).ok())
        });
    map.insert(
        "task".to_string(),
        task_val.clone(),
    );
    map.insert(
        "rubric".to_string(),
        rubric_json.unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "metrics".to_string(),
        serde_json::to_value(&card_metrics).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "card_files".to_string(),
        serde_json::to_value(&task.files).unwrap_or(serde_json::Value::Null),
    );
    let mut warnings: Vec<String> = Vec::new();

    let include_images = q.include_images.unwrap_or(true);
    if include_images {
        let image_format = q
            .image_format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("jpeg")
            .to_ascii_lowercase();
        if !matches!(image_format.as_str(), "jpeg" | "jpg" | "png") {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "unsupported image_format '{image_format}': expected \"jpeg\" or \"png\""
                ),
            );
        }
        let use_jpeg = matches!(image_format.as_str(), "jpeg" | "jpg");
        let mut read_image = |name: &str| -> Option<(Vec<u8>, String)> {
            let path = match evidence::resolve_card_file(&state.data_dir, &rep_id, name) {
                Ok(p) => p,
                Err(_) => return None,
            };
            let raw = fs::read(&path).ok()?;
            if use_jpeg && name.ends_with(".png") {
                match transcode_png_to_jpeg(&path, 85) {
                    Ok(jpeg) => Some((jpeg, "image/jpeg".to_string())),
                    Err(e) => {
                        warnings.push(format!("JPEG transcode failed for {name}: {e}"));
                        Some((raw, "image/png".to_string()))
                    }
                }
            } else {
                let mime = if name.ends_with(".png") {
                    "image/png"
                } else {
                    "image/jpeg"
                };
                Some((raw, mime.to_string()))
            }
        };
        let grid = read_image("grid.png");
        let chart = read_image("chart.png");
        let reference = if q.include_reference.unwrap_or(true) {
            read_image("reference.png")
        } else {
            None
        };
        if let Some((grid_bytes, grid_mime)) = grid {
            map.insert(
                "inline_images".to_string(),
                inline_images_json(
                    &grid_bytes,
                    &grid_mime,
                    chart
                        .as_ref()
                        .map(|(b, m)| (b.as_slice(), m.as_str())),
                    reference
                        .as_ref()
                        .map(|(b, m)| (b.as_slice(), m.as_str())),
                ),
            );
        } else if chart.is_some() {
            warnings.push("grid.png missing from card; inline_images omitted".to_string());
        }
    }

    if q.include_signals {
        let dot_path = {
            let idx = state.index.read().await;
            idx.videos
                .iter()
                .find(|v| v.video_id == task.video_id)
                .and_then(|v| v.dot_table_path.clone())
                .or_else(|| {
                    idx.testing_videos
                        .iter()
                        .find(|v| v.video_id == task.video_id)
                        .and_then(|v| v.dot_table_path.clone())
                })
        };
        if let Some(dot_path) = dot_path.filter(|p| FsPath::new(p).is_file()) {
            let exercise_id = task.exercise_id.clone();
            let start_ms = task.rep.start_ms;
            let end_ms = task.rep.end_ms;
            let profile_clone = profile.clone();
            let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<serde_json::Value>> {
                let table = read_dot_table(FsPath::new(&dot_path))?;
                Ok(inspection_signals_json(
                    &table,
                    profile_clone.as_ref(),
                    &exercise_id,
                    start_ms,
                    end_ms,
                    min_score,
                ))
            })
            .await;
            match res {
                Ok(Ok(signals)) => {
                    map.insert("signals".to_string(), serde_json::json!(signals));
                }
                Ok(Err(e)) => {
                    warnings.push(format!("signal computation failed: {e:#}"));
                    map.insert("signals".to_string(), serde_json::json!([]));
                }
                Err(e) => {
                    warnings.push(format!("signal task failed: {e}"));
                    map.insert("signals".to_string(), serde_json::json!([]));
                }
            }
        } else {
            map.insert("signals".to_string(), serde_json::json!([]));
            warnings.push(format!(
                "dot table missing for video '{}' so signals could not be computed",
                task.video_id
            ));
        }
    }

    if q.include_labels {
        let labels = state.index.read().await;
        let matching = overlapping_labels_json(
            &labels.labels,
            &task.video_id,
            task.rep.start_ms,
            task.rep.end_ms,
        );
        map.insert("labels".to_string(), serde_json::json!(matching));
    }
    if !warnings.is_empty() {
        map.insert("warnings".to_string(), serde_json::json!(warnings));
    }
    Json(serde_json::Value::Object(map)).into_response()
}

fn configured_api_key_envs() -> Vec<&'static str> {
    KNOWN_API_KEY_ENVS
        .iter()
        .copied()
        .filter(|name| {
            std::env::var(name)
                .ok()
                .is_some_and(|val| !val.trim().is_empty())
        })
        .collect()
}

/// Locates `ffmpeg` (explicit `MOTIONS_FFMPEG`, bundled sibling/sidecar, `<data_dir>/bin`, or `PATH`).
pub fn find_ffmpeg_binary() -> Option<PathBuf> {
    motions_inference::find_ffmpeg_binary()
}

/// Locates `ffprobe` (explicit `MOTIONS_FFPROBE`, bundled sibling/sidecar, `<data_dir>/bin`, or `PATH`).
pub fn find_ffprobe_binary() -> Option<PathBuf> {
    motions_inference::find_ffprobe_binary()
}

/// Resolves the cross-platform Python interpreter used for local model training.
pub fn resolve_training_python(repo_root: &FsPath, data_dir: &FsPath) -> PathBuf {
    crate::python_env::resolve_training_python(repo_root, data_dir)
}

#[derive(Debug, Deserialize, Default)]
struct GuideQuery {
    #[serde(default)]
    topic: Option<String>,
}

async fn get_guide_index(Query(query): Query<GuideQuery>) -> Response {
    let topic = query.topic.as_deref().unwrap_or("overview");
    match crate::guide::render_guide_json(topic) {
        Ok(mut val) => {
            if let Some(obj) = val.as_object_mut() {
                let summaries: Vec<serde_json::Value> = crate::guide::list_topics()
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "id": t.id,
                            "title": t.title,
                            "uri": t.uri,
                            "summary": t.summary,
                        })
                    })
                    .collect();
                obj.insert("topics".to_string(), serde_json::Value::Array(summaries));
            }
            Json(val).into_response()
        }
        Err(msg) => json_err(StatusCode::NOT_FOUND, msg),
    }
}

async fn get_guide_topic(Path(topic): Path<String>) -> Response {
    match crate::guide::render_guide_json(&topic) {
        Ok(val) => Json(val).into_response(),
        Err(msg) => json_err(StatusCode::NOT_FOUND, msg),
    }
}

#[derive(Debug, Deserialize, Default)]
struct PythonEnvQuery {
    #[serde(default)]
    refresh: bool,
}

async fn get_python_env_status(
    State(state): State<AppState>,
    Query(query): Query<PythonEnvQuery>,
) -> impl IntoResponse {
    let repo_root = state.repo_root.clone();
    let data_dir = state.data_dir.clone();
    let status = tokio::task::spawn_blocking(move || {
        match crate::python_env::acquire_shared_python_env_lock(
            &repo_root,
            &data_dir,
            "environment_status",
        ) {
            Ok(_guard) => {
                if query.refresh {
                    crate::python_env::invalidate_python_env_cache();
                }
                crate::python_env::inspect_python_env_under_lock(&repo_root, &data_dir)
            }
            Err(e) => crate::python_env::python_env_busy_status(
                &repo_root,
                &data_dir,
                format!("Python environment is busy (could not acquire shared lock): {e:#}"),
            ),
        }
    })
    .await
    .unwrap_or_else(|_| crate::python_env::PythonEnvStatus {
        ready: false,
        python_exists: false,
        python_path: None,
        venv_dir: String::new(),
        python_version: None,
        missing_packages: Vec::new(),
        gpu_available: false,
        gpu_name: None,
        nvidia_gpu_detected: false,
        system_python: None,
        bundled_wheel: None,
        issue: Some("Python environment probe task panicked".to_string()),
        accelerator: crate::python_env::AcceleratorStatus::default(),
    });
    Json(status)
}

async fn check_accelerator_endpoint(State(state): State<AppState>) -> Response {
    let repo_root = state.repo_root.clone();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || -> std::result::Result<_, String> {
        let _guard = crate::python_env::acquire_shared_python_env_lock(
            &repo_root,
            &data_dir,
            "accelerator_check",
        )
        .map_err(|e| format!("{e:#}"))?;
        Ok(crate::python_env::check_accelerator_python_env_under_lock(
            &repo_root, &data_dir,
        ))
    })
    .await
    {
        Ok(Ok(env)) => {
            let accelerator = env.accelerator.clone();
            let python_training_ready = env.ready;
            let gpu_available = env.gpu_available;
            let gpu_name = env.gpu_name.clone();
            let nvidia_gpu_detected = env.nvidia_gpu_detected;
            Json(serde_json::json!({
                "ok": true,
                "accelerator": accelerator,
                "python_training_ready": python_training_ready,
                "gpu_available": gpu_available,
                "gpu_name": gpu_name,
                "nvidia_gpu_detected": nvidia_gpu_detected,
                "python_env": env,
            }))
            .into_response()
        }
        Ok(Err(e)) => json_err(
            StatusCode::CONFLICT,
            format!("Cannot check accelerator while the Python environment is locked: {e}"),
        ),
        Err(join_err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Accelerator check failed: {join_err}"),
        ),
    }
}

async fn start_setup_python_job(
    State(state): State<AppState>,
    body: Option<Json<crate::python_env::SetupPythonOptions>>,
) -> Response {
    let opts = body.map(|Json(o)| o).unwrap_or_default();
    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("setup_python", "env:setup_python".to_string())
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("Python setup is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let repo_root = state.repo_root.clone();
    let data_dir = state.data_dir.clone();
    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.02,
                "Starting Python training environment setup".to_string(),
            )
            .await;
        let rt = tokio::runtime::Handle::current();
        let s_prog = state_bg.clone();
        let j_prog = job_id_bg.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut last_bucket: i32 = -1;
            crate::python_env::run_setup_python(
                &repo_root,
                &data_dir,
                &opts,
                |frac, msg| {
                    let bucket = (frac * 20.0) as i32;
                    if bucket != last_bucket || frac >= 1.0 {
                        last_bucket = bucket;
                        let s = s_prog.clone();
                        let j = j_prog.clone();
                        let m = msg.to_string();
                        rt.block_on(async move {
                            s.push_job_log(&j, JobStatus::Running, frac, m).await;
                        });
                    }
                },
                || cancel.is_cancelled(),
            )
        })
        .await;

        match res {
            Ok(Ok(status)) => {
                let gpu_ready = status.accelerator.state == "usable"
                    && status.accelerator.selftest == "pass";
                let msg = if gpu_ready {
                    format!("Python training environment ready — {}", status.accelerator.label)
                } else {
                    let mut m = format!(
                        "Python training environment ready on CPU — {}",
                        status.accelerator.detail
                    );
                    if let Some(w) = status.accelerator.setup_warning.as_deref() {
                        m.push_str(&format!(" (warning: {w})"));
                    }
                    m
                };
                if let Ok(stats) = serde_json::to_value(&status) {
                    state_bg.set_job_stats(&job_id_bg, stats).await;
                }
                state_bg
                    .push_job_log(&job_id_bg, JobStatus::Succeeded, 1.0, msg)
                    .await;
            }
            Ok(Err(e)) => {
                if let Some(d) = e.downcast_ref::<crate::python_env::DowngradeRequiredError>() {
                    state_bg
                        .set_job_stats(
                            &job_id_bg,
                            serde_json::json!({
                                "reason_code": "downgrade_requires_confirmation",
                                "installed_version": d.installed_version,
                                "candidate_version": d.candidate_version,
                                "channel": d.channel,
                                "fix": { "action": "setup_python", "allow_downgrade": true },
                            }),
                        )
                        .await;
                }
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "ok": true,
            "job_id": job_id,
            "kind": "setup_python",
        })),
    )
        .into_response()
}

async fn health(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
) -> impl IntoResponse {
    let bundle_loaded = state.judging.lock().expect("judging mutex").is_some();
    let bundle_info = state.bundle_info.lock().expect("bundle_info mutex").clone();
    let active_jobs = state.active_job_count();
    let (
        test_split_locked,
        active_pose_model_id,
        active_run_id,
        videos,
        videos_with_dots,
        labels,
        models,
        runs,
    ) = {
        let idx = state.index.read().await;
        let with_dots = idx
            .videos
            .iter()
            .filter(|v| {
                v.dot_table_path
                    .as_deref()
                    .is_some_and(|p| !p.trim().is_empty() && FsPath::new(p).is_file())
            })
            .count();
        (
            idx.test_split_locked,
            idx.active_pose_model_id.clone(),
            idx.active_run_id.clone(),
            idx.videos.len(),
            with_dots,
            idx.labels.len(),
            idx.models.len(),
            idx.runs.len(),
        )
    };
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1:8765");
    let mcp_http_url = format!("http://{host}/mcp");
    let ffmpeg_path = find_ffmpeg_binary();
    let ffprobe_path = find_ffprobe_binary();
    let py_repo = state.repo_root.clone();
    let py_data = state.data_dir.clone();
    let (py_status, runtime_training_root) = tokio::task::spawn_blocking(move || {
        match crate::python_env::acquire_shared_python_env_lock(&py_repo, &py_data, "health") {
            Ok(_guard) => {
                let status = crate::python_env::inspect_python_env_under_lock(&py_repo, &py_data);
                let runtime_root = crate::python_env::refresh_runtime_training_files(
                    &py_repo, &py_data,
                )
                .unwrap_or_else(|_| {
                    crate::python_env::runtime_training_root(&py_repo, &py_data)
                });
                (status, runtime_root)
            }
            Err(e) => (
                crate::python_env::python_env_busy_status(
                    &py_repo,
                    &py_data,
                    format!("Python environment is busy (could not acquire shared lock): {e:#}"),
                ),
                crate::python_env::runtime_training_root(&py_repo, &py_data),
            ),
        }
    })
    .await
    .unwrap_or_else(|_| {
        (
            crate::python_env::PythonEnvStatus {
                ready: false,
                python_exists: false,
                python_path: None,
                venv_dir: String::new(),
                python_version: None,
                missing_packages: Vec::new(),
                gpu_available: false,
                gpu_name: None,
                nvidia_gpu_detected: false,
                system_python: None,
                bundled_wheel: None,
                issue: Some("Python environment probe failed".to_string()),
                accelerator: crate::python_env::AcceleratorStatus::default(),
            },
            crate::python_env::runtime_training_root(&state.repo_root, &state.data_dir),
        )
    });
    let training_scripts_ready = runtime_training_root
        .join("training")
        .join("train_and_eval.py")
        .is_file()
        && runtime_training_root
            .join("training")
            .join("export_bundle.py")
            .is_file();
    let path_env = crate::path_install::PathEnv::current();
    let near_cli = crate::path_install::find_motions_binary_near_current_exe();
    let path_st = crate::path_install::path_status(&path_env, near_cli.as_deref());
    let cli_available = path_st.cli_available;
    let motions_cli_path = path_st
        .resolved_on_path
        .clone()
        .or_else(|| path_st.managed_installed.then(|| path_st.managed_target.clone()))
        .or_else(|| near_cli.as_ref().map(|p| p.display().to_string()));
    let active_mcp_sessions = state.mcp_sessions.lock().map(|s| s.len()).unwrap_or(0);
    let bin_path = std::env::current_exe()
        .ok()
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
        .map(|p| p.display().to_string());
    let accelerator = py_status.accelerator.clone();
    let env_json = serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "ffmpeg_available": ffmpeg_path.is_some(),
        "ffmpeg_path": ffmpeg_path.as_ref().map(|p| p.display().to_string()),
        "ffprobe_available": ffprobe_path.is_some(),
        "ffprobe_path": ffprobe_path.as_ref().map(|p| p.display().to_string()),
        "python_training_ready": py_status.ready,
        "python_path": py_status.python_path,
        "python_version": py_status.python_version,
        "python_missing_packages": py_status.missing_packages,
        "python_issue": py_status.issue,
        "python_venv_dir": py_status.venv_dir,
        "accelerator": accelerator.clone(),
        "gpu_available": py_status.gpu_available,
        "gpu_name": py_status.gpu_name,
        "nvidia_gpu_detected": py_status.nvidia_gpu_detected,
        "system_python": py_status.system_python,
        "bundled_motions_py_wheel": py_status.bundled_wheel,
        "training_scripts_ready": training_scripts_ready,
        "motions_cli_on_path": path_st.on_path,
        "motions_cli_available": cli_available,
        "motions_cli_in_current_path": path_st.in_current_path,
        "motions_cli_path": motions_cli_path,
        "default_mcp_transport": default_mcp_transport(cli_available),
        "server_kind": if is_running_from_cli_binary() { "cli" } else { "desktop" },
        "data_dir": state.data_dir.display().to_string(),
        "bundle_dir": state.bundle_dir.display().to_string(),
        "mcp_http_url": mcp_http_url,
        "ui_source": if state.ui_dir.join("index.html").is_file() { "disk" } else { "embedded" },
    });
    Json(serde_json::json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "pid": std::process::id(),
        "bin_path": bin_path,
        "bridge_version": motions_core::BRIDGE_VERSION,
        "bundle_loaded": bundle_loaded,
        "bundle_info": bundle_info,
        "local_only": true,
        "test_split_locked": test_split_locked,
        "active_pose_model_id": active_pose_model_id,
        "active_run_id": active_run_id,
        "counts": {
            "videos": videos,
            "videos_with_dots": videos_with_dots,
            "labels": labels,
            "models": models,
            "runs": runs,
            "active_jobs": active_jobs,
            "active_mcp_sessions": active_mcp_sessions,
        },
        "configured_api_key_envs": configured_api_key_envs(),
        "accelerator": accelerator,
        "environment": env_json,
        "session_id": state.session_id,
        "session_title": crate::sessions::load_catalog(&state.catalog_root)
            .ok()
            .flatten()
            .and_then(|c| {
                c.sessions
                    .iter()
                    .find(|r| r.session_id == state.session_id)
                    .map(|r| r.title.clone())
            }),
        "shared_models_dir": state.shared_models_dir.display().to_string(),
        "catalog_root": state.catalog_root.display().to_string(),
        "experiment_lines_count": crate::lines::load_store(&state.data_dir)
            .ok()
            .flatten()
            .map(|s| s.lines.len())
            .unwrap_or(0),
    }))
}

#[derive(Debug, Deserialize, Default)]
struct ShutdownReq {
    #[serde(default)]
    force: bool,
}

async fn shutdown_server(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    body: Option<Json<ShutdownReq>>,
) -> Response {
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok())
        && !is_allowed_mcp_origin(origin)
    {
        return json_err(StatusCode::FORBIDDEN, "rejected non-loopback Origin header on /api/shutdown");
    }
    if let Some(host) = headers.get(axum::http::header::HOST).and_then(|v| v.to_str().ok())
        && !host.trim().is_empty()
        && crate::autostart::parse_loopback_host_port(&format!("http://{host}")).is_none()
    {
        return json_err(StatusCode::FORBIDDEN, "rejected non-loopback Host header on /api/shutdown");
    }
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let active_jobs = state.active_job_count();
    let active_mcp_sessions = state.mcp_sessions.lock().map(|s| s.len()).unwrap_or(0);
    if !req.force && active_jobs > 0 {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "ok": false,
                "error": format!("{active_jobs} background job(s) still running; pass force=true to stop anyway"),
                "active_jobs": active_jobs,
                "active_mcp_sessions": active_mcp_sessions,
            })),
        )
            .into_response();
    }
    let notify = state.shutdown_notify.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        notify.notify_waiters();
    });
    Json(serde_json::json!({
        "ok": true,
        "stopping": true,
        "pid": std::process::id(),
        "active_jobs": active_jobs,
        "active_mcp_sessions": active_mcp_sessions,
    }))
    .into_response()
}

fn is_running_from_cli_binary() -> bool {
    std::env::current_exe()
        .ok()
        .is_some_and(|p| crate::autostart::is_motions_cli_executable(&p))
}

fn installed_motions_cli_path() -> Option<String> {
    let env = crate::path_install::PathEnv::current();
    crate::path_install::find_installed_motions_cli_binary(&env)
        .map(|p| p.display().to_string())
}

fn default_mcp_transport(cli_available: bool) -> &'static str {
    if is_running_from_cli_binary() && cli_available {
        "stdio"
    } else {
        "http"
    }
}

fn resolve_motions_cli_path() -> String {
    installed_motions_cli_path().unwrap_or_else(crate::mcp_install::resolve_motions_binary)
}

async fn get_mcp_config(headers: axum::http::HeaderMap) -> impl IntoResponse {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1:8765");
    let server_url = format!("http://{host}");
    let mcp_http_url = format!("{server_url}/mcp");
    let cli_available = installed_motions_cli_path().is_some();
    let default_transport = default_mcp_transport(cli_available);
    let motions_bin = resolve_motions_cli_path();
    let args = if crate::autostart::parse_loopback_host_port(&server_url).is_some() {
        vec![
            "mcp".to_string(),
            "--actor".to_string(),
            "agent:desktop".to_string(),
        ]
    } else {
        vec![
            "mcp".to_string(),
            "--server".to_string(),
            server_url.clone(),
            "--actor".to_string(),
            "agent:desktop".to_string(),
        ]
    };
    let command_line = format!("\"{motions_bin}\" {}", args.join(" "));
    let cli_install_command = format!("\"{motions_bin}\" mcp install --server {server_url}");
    let config_json = serde_json::json!({
        "mcpServers": {
            "motions": {
                "command": motions_bin,
                "args": args,
            }
        }
    });
    let http_config_json = serde_json::json!({
        "mcpServers": {
            "motions": {
                "url": mcp_http_url,
            }
        }
    });
    Json(serde_json::json!({
        "server_url": server_url,
        "mcp_http_url": mcp_http_url,
        "motions_bin": motions_bin,
        "cli_available": cli_available,
        "default_transport": default_transport,
        "autostart": true,
        "args": args,
        "command_line": command_line,
        "cli_install_command": cli_install_command,
        "config_json": config_json,
        "http_config_json": http_config_json,
    }))
}

fn is_allowed_mcp_origin(origin: &str) -> bool {
    let o = origin.trim().to_ascii_lowercase();
    if o.is_empty() || o == "null" || o == "tauri://localhost" || o == "https://tauri.localhost" {
        return true;
    }
    let Some(rest) = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")) else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    authority == "localhost"
        || authority.starts_with("localhost:")
        || authority == "127.0.0.1"
        || authority.starts_with("127.0.0.1:")
        || authority == "[::1]"
        || authority.starts_with("[::1]:")
}

fn next_mcp_session_id() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("motions-{:x}-{:x}", now_ms(), seq)
}

async fn mcp_http_get() -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [(axum::http::header::ALLOW, "POST, DELETE")],
        Json(serde_json::json!({
            "error": "GET /mcp SSE stream is not required; send JSON-RPC 2.0 requests via POST /mcp."
        })),
    )
        .into_response()
}

async fn mcp_http_delete(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
) -> Response {
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok())
        && !is_allowed_mcp_origin(origin)
    {
        return json_err(StatusCode::FORBIDDEN, "rejected non-loopback Origin header on /mcp");
    }
    if let Some(sid) = headers.get("mcp-session-id").and_then(|v| v.to_str().ok())
        && let Ok(mut sessions) = state.mcp_sessions.lock()
    {
        sessions.remove(sid.trim());
    }
    StatusCode::NO_CONTENT.into_response()
}

/// Streamable HTTP MCP endpoint (`2025-03-26` / `2024-11-05`) sharing the exact same
/// JSON-RPC handler, 63 tools, prompts, and onboarding instructions as stdio `motions mcp`.
async fn mcp_http_post(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok())
        && !is_allowed_mcp_origin(origin)
    {
        return json_err(StatusCode::FORBIDDEN, "rejected non-loopback Origin header on /mcp");
    }

    let parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": serde_json::Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                })),
            )
                .into_response();
        }
    };

    let base_url = state.loopback_base_url().unwrap_or_else(|| {
        let host = headers
            .get(axum::http::header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .unwrap_or("127.0.0.1:8765");
        let candidate = format!("http://{host}");
        if crate::autostart::parse_loopback_host_port(&candidate).is_some() {
            candidate
        } else {
            "http://127.0.0.1:8765".to_string()
        }
    });

    let actor = headers
        .get("x-motions-actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("agent:mcp-http")
        .to_string();

    let is_batch = parsed.is_array();
    let messages: Vec<serde_json::Value> = match parsed {
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": serde_json::Value::Null,
                        "error": { "code": -32600, "message": "Invalid Request: empty JSON-RPC batch" }
                    })),
                )
                    .into_response();
            }
            items
        }
        other => vec![other],
    };

    let has_initialize = messages
        .iter()
        .any(|m| m.get("method").and_then(|v| v.as_str()) == Some("initialize"));

    let responses = tokio::task::spawn_blocking(move || {
        let client = crate::MotionsClient::new(&base_url, &actor);
        let mut out = Vec::new();
        for msg in &messages {
            if let Some(resp) = crate::mcp::handle_jsonrpc_message(&client, msg) {
                out.push(resp);
            }
        }
        out
    })
    .await;

    let responses = match responses {
        Ok(r) => r,
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("MCP HTTP worker failed: {e}"),
            );
        }
    };

    let new_session_id = if has_initialize {
        let sid = next_mcp_session_id();
        if let Ok(mut sessions) = state.mcp_sessions.lock() {
            sessions.insert(sid.clone());
        }
        Some(sid)
    } else {
        None
    };

    if responses.is_empty() {
        return StatusCode::ACCEPTED.into_response();
    }

    let payload = if is_batch {
        serde_json::Value::Array(responses)
    } else {
        responses.into_iter().next().unwrap_or(serde_json::Value::Null)
    };

    let mut resp = (StatusCode::OK, Json(payload)).into_response();
    if let Some(sid) = new_session_id
        && let Ok(val) = axum::http::HeaderValue::from_str(&sid)
    {
        resp.headers_mut().insert("mcp-session-id", val);
    }
    resp.headers_mut().insert(
        "mcp-protocol-version",
        axum::http::HeaderValue::from_static(crate::mcp::MCP_PROTOCOL_VERSION),
    );
    resp
}

#[derive(Debug, Deserialize, Default)]
struct McpInstallReq {
    #[serde(default)]
    clients: Vec<String>,
    #[serde(default)]
    all: bool,
    #[serde(default)]
    transport: Option<String>,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Deserialize, Default)]
struct McpUninstallReq {
    #[serde(default)]
    clients: Vec<String>,
    #[serde(default)]
    all: bool,
    #[serde(default)]
    dry_run: bool,
}

async fn get_mcp_clients(headers: axum::http::HeaderMap) -> impl IntoResponse {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1:8765");
    let server_url = format!("http://{host}");
    let env = crate::mcp_install::PlatformEnv::current();
    let clients = crate::mcp_install::list_client_statuses_for_server(&env, Some(&server_url));
    let detected_count = clients.iter().filter(|c| c.detected).count();
    let installed_count = clients.iter().filter(|c| c.installed).count();
    let unhealthy_count = clients.iter().filter(|c| c.installed && !c.healthy).count();
    let cli_available = installed_motions_cli_path().is_some();
    let default_transport = default_mcp_transport(cli_available);
    Json(serde_json::json!({
        "os": env.os,
        "motions_bin": resolve_motions_cli_path(),
        "cli_available": cli_available,
        "default_transport": default_transport,
        "server_url": server_url,
        "mcp_http_url": format!("{server_url}/mcp"),
        "detected_count": detected_count,
        "installed_count": installed_count,
        "unhealthy_count": unhealthy_count,
        "clients": clients,
    }))
}

async fn install_mcp_clients(
    headers: axum::http::HeaderMap,
    Json(req): Json<McpInstallReq>,
) -> Response {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1:8765");
    let server_url = format!("http://{host}");
    let cli_available = installed_motions_cli_path().is_some();
    let default_tr = default_mcp_transport(cli_available);
    let transport_raw = req.transport.as_deref().unwrap_or(default_tr);
    let Some(transport) = crate::mcp_install::McpTransport::parse(transport_raw) else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("invalid transport '{transport_raw}' (expected 'stdio' or 'http')"),
        );
    };
    if transport == crate::mcp_install::McpTransport::Stdio && !cli_available {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Stdio MCP requires the standalone `motions` CLI. Download the CLI from GitHub Releases or use Streamable HTTP (/mcp).",
        );
    }
    let env = crate::mcp_install::PlatformEnv::current();
    let selected = match crate::mcp_install::select_target_clients(
        &env,
        &req.clients,
        req.all,
        false,
    ) {
        Ok(list) => list,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let target = crate::mcp_install::InstallTarget {
        motions_bin: resolve_motions_cli_path(),
        server_url: server_url.clone(),
        transport,
        cli_available,
    };
    let results: Vec<_> = selected
        .iter()
        .map(|&c| crate::mcp_install::install_for_client(&env, c, &target, req.dry_run))
        .collect();
    let any_err = results.iter().any(|r| r.error.is_some());
    let updated_clients = crate::mcp_install::list_client_statuses_for_server(&env, Some(&server_url));
    Json(serde_json::json!({
        "ok": !any_err,
        "dry_run": req.dry_run,
        "transport": transport.as_str(),
        "selected_count": selected.len(),
        "results": results,
        "clients": updated_clients,
    }))
    .into_response()
}

async fn uninstall_mcp_clients(
    headers: axum::http::HeaderMap,
    Json(req): Json<McpUninstallReq>,
) -> Response {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1:8765");
    let server_url = format!("http://{host}");
    let env = crate::mcp_install::PlatformEnv::current();
    let selected = match crate::mcp_install::select_target_clients(
        &env,
        &req.clients,
        req.all,
        true,
    ) {
        Ok(list) => list,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let results: Vec<_> = selected
        .iter()
        .map(|&c| crate::mcp_install::uninstall_for_client(&env, c, req.dry_run))
        .collect();
    let any_err = results.iter().any(|r| r.error.is_some());
    let updated_clients =
        crate::mcp_install::list_client_statuses_for_server(&env, Some(&server_url));
    Json(serde_json::json!({
        "ok": !any_err,
        "dry_run": req.dry_run,
        "selected_count": selected.len(),
        "results": results,
        "clients": updated_clients,
    }))
    .into_response()
}

#[derive(Debug, Deserialize, Default)]
struct ServiceActionReq {
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    dry_run: bool,
}

fn workbench_service_options(state: &AppState, port_override: Option<u16>, dry_run: bool) -> crate::service::ServiceOptions {
    let port = port_override
        .or_else(|| state.listen_addr.lock().ok().and_then(|g| g.map(|a| a.port())))
        .unwrap_or(8765);
    let current_bin = std::env::current_exe().ok();
    crate::service::ServiceOptions {
        port,
        workbench_bin: current_bin,
        repo_root: Some(state.repo_root.clone()),
        data_dir: Some(state.data_dir.clone()),
        dry_run,
        apply_os_commands: true,
    }
}

async fn get_service_status(State(state): State<AppState>) -> impl IntoResponse {
    let env = crate::mcp_install::PlatformEnv::current();
    let opts = workbench_service_options(&state, None, false);
    let status = tokio::task::spawn_blocking(move || crate::service::service_status(&env, &opts))
        .await
        .unwrap_or_else(|_| crate::service::ServiceStatus {
            os: std::env::consts::OS.to_string(),
            mechanism: "unknown".to_string(),
            service_file: String::new(),
            installed: false,
            server_url: "http://127.0.0.1:8765".to_string(),
            running: true,
            workbench_bin: None,
            data_dir: None,
            note: Some("Unable to query service status.".to_string()),
        });
    Json(status)
}

async fn install_background_service(
    State(state): State<AppState>,
    Json(req): Json<ServiceActionReq>,
) -> Response {
    let env = crate::mcp_install::PlatformEnv::current();
    let opts = workbench_service_options(&state, req.port, req.dry_run);
    match tokio::task::spawn_blocking(move || crate::service::install_service(&env, &opts)).await {
        Ok(Ok(res)) => Json(res).into_response(),
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn uninstall_background_service(
    State(state): State<AppState>,
    Json(req): Json<ServiceActionReq>,
) -> Response {
    let env = crate::mcp_install::PlatformEnv::current();
    let opts = workbench_service_options(&state, req.port, req.dry_run);
    match tokio::task::spawn_blocking(move || crate::service::uninstall_service(&env, &opts)).await {
        Ok(Ok(res)) => Json(res).into_response(),
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct PathActionReq {
    #[serde(default)]
    force: bool,
    #[serde(default)]
    dry_run: bool,
}

async fn get_path_status() -> impl IntoResponse {
    let env = crate::path_install::PathEnv::current();
    let near = crate::path_install::find_motions_binary_near_current_exe();
    let status = crate::path_install::path_status(&env, near.as_deref());
    Json(status)
}

async fn install_cli_path(body: Option<Json<PathActionReq>>) -> Response {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let env = crate::path_install::PathEnv::current();
    let source_bin = crate::path_install::find_motions_binary_near_current_exe()
        .or_else(|| crate::path_install::find_installed_motions_cli_binary(&env));
    if source_bin.is_none() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "The standalone motions CLI is not installed on this machine. Download motions-cli from GitHub Releases to enable terminal commands.",
        );
    }
    let opts = crate::path_install::PathOptions {
        source_bin,
        auto_mode: false,
        force: req.force,
        dry_run: req.dry_run,
        apply_os_commands: true,
    };
    match tokio::task::spawn_blocking(move || crate::path_install::install_to_path(&env, &opts)).await {
        Ok(Ok(res)) => Json(res).into_response(),
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn uninstall_cli_path(body: Option<Json<PathActionReq>>) -> Response {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let env = crate::path_install::PathEnv::current();
    match tokio::task::spawn_blocking(move || {
        crate::path_install::uninstall_from_path(&env, req.dry_run, true)
    })
    .await
    {
        Ok(Ok(res)) => Json(res).into_response(),
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

static UPDATE_BG_CHECK_RUNNING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

async fn get_update_status(State(state): State<AppState>) -> impl IntoResponse {
    let data_dir = state.data_dir.clone();
    let (status, is_stale) = crate::updater::get_cached_status(&data_dir);
    if is_stale
        && status.auto_check
        && !crate::updater::auto_check_disabled_by_env()
        && UPDATE_BG_CHECK_RUNNING
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
    {
        let bg_dir = data_dir;
        tokio::task::spawn_blocking(move || {
            let _ = crate::updater::check_for_updates(&bg_dir, false);
            UPDATE_BG_CHECK_RUNNING.store(false, std::sync::atomic::Ordering::Release);
        });
    }
    Json(status)
}

#[derive(Debug, Deserialize, Default)]
struct CheckUpdatesReq {
    #[serde(default = "default_true_bool")]
    force: bool,
}

fn default_true_bool() -> bool {
    true
}

async fn check_updates_now(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: CheckUpdatesReq = if body.iter().all(|b| b.is_ascii_whitespace()) {
        CheckUpdatesReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
        }
    };
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || crate::updater::check_for_updates(&data_dir, req.force)).await {
        Ok(status) => Json(status).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct UpdatePrefsReq {
    #[serde(default)]
    auto_check: Option<bool>,
    #[serde(default)]
    dismissed_version: Option<String>,
    #[serde(default)]
    clear_dismissed: Option<bool>,
}

async fn put_update_prefs(
    State(state): State<AppState>,
    payload: Result<Json<UpdatePrefsReq>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let dismissed_opt = if req.clear_dismissed == Some(true) {
        Some(None)
    } else {
        req.dismissed_version.map(Some)
    };
    match crate::updater::update_prefs(&state.data_dir, req.auto_check, dismissed_opt) {
        Ok(status) => Json(status).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
struct ApplyUpdateReq {
    #[serde(default = "default_update_target")]
    target: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    launch_installer: Option<bool>,
    #[serde(default)]
    target_cli_path: Option<String>,
}

fn default_update_target() -> String {
    "auto".to_string()
}

async fn start_update_apply_job(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: ApplyUpdateReq = if body.iter().all(|b| b.is_ascii_whitespace()) {
        ApplyUpdateReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
        }
    };
    let opts = crate::updater::ApplyUpdateOptions {
        target: req.target.clone(),
        version: req.version,
        dry_run: req.dry_run,
        launch_installer: req.launch_installer.unwrap_or(true),
        target_cli_path: req.target_cli_path.map(PathBuf::from),
    };
    if opts.dry_run {
        let data_dir = state.data_dir.clone();
        return match tokio::task::spawn_blocking(move || {
            crate::updater::apply_update(&data_dir, &opts, |_, _| {}, || false)
        })
        .await
        {
            Ok(Ok(res)) => Json(res).into_response(),
            Ok(Err(e)) => json_err(StatusCode::BAD_REQUEST, e.to_string()),
            Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("update_install", "update:install".to_string())
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("An update is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let data_dir = state.data_dir.clone();
    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.05,
                "Preparing software update".to_string(),
            )
            .await;
        let rt = tokio::runtime::Handle::current();
        let s_prog = state_bg.clone();
        let j_prog = job_id_bg.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut last_bucket: i32 = -1;
            crate::updater::apply_update(
                &data_dir,
                &opts,
                |frac, msg| {
                    let bucket = (frac * 20.0) as i32;
                    if bucket != last_bucket || frac >= 1.0 {
                        last_bucket = bucket;
                        let s = s_prog.clone();
                        let j = j_prog.clone();
                        let m = msg.to_string();
                        rt.block_on(async move {
                            s.push_job_log(&j, JobStatus::Running, frac, m).await;
                        });
                    }
                },
                || cancel.is_cancelled(),
            )
        })
        .await;

        let mut should_exit = false;
        match res {
            Ok(Ok(outcome)) => {
                should_exit = outcome.server_shutdown_required;
                let msg = outcome.next_step.clone();
                if let Ok(stats) = serde_json::to_value(&outcome) {
                    state_bg.set_job_stats(&job_id_bg, stats).await;
                }
                state_bg
                    .push_job_log(&job_id_bg, JobStatus::Succeeded, 1.0, msg)
                    .await;
            }
            Ok(Err(e)) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
        }
        drop(_guard);
        if should_exit && state_bg.active_job_count() == 0 {
            let notify = state_bg.shutdown_notify.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(750)).await;
                notify.notify_one();
            });
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "job_id": job_id,
            "target": req.target,
        })),
    )
        .into_response()
}

async fn get_index(State(state): State<AppState>) -> impl IntoResponse {
    let idx = state.index.read().await;
    let split_health = idx.split_health();
    Json(serde_json::json!({
        "videos": idx.videos,
        "testing_videos": idx.testing_videos,
        "labels": idx.labels,
        "models": idx.models,
        "downloadable_models": downloadable_seeing_models(),
        "active_pose_model_id": idx.active_pose_model_id,
        "active_bundle_dir": idx.active_bundle_dir,
        "split_health": split_health,
        "test_split_locked": idx.test_split_locked,
    }))
}

/// Per-run visual/semantic state of a pipeline step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepRunState {
    #[default]
    Pending,
    Working,
    Reused,
    Done,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStep {
    pub id: String,
    pub title: String,
    pub done: bool,
    pub blocked_reason: Option<String>,
    pub detail: String,
    #[serde(default)]
    pub run_state: StepRunState,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineNextAction {
    pub step_id: String,
    pub command: String,
    pub mcp_tool: String,
    pub mcp_args: serde_json::Value,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PipelineLabelCounts {
    pub total: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub disputed: usize,
    pub gold: usize,
    pub accepted_train: usize,
    pub accepted_test: usize,
}

/// Lifecycle phase of the current training run iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineRunPhase {
    #[default]
    InProgress,
    Training,
    Complete,
}

/// Run-iteration context exposed on `GET /api/pipeline/status` (`pipeline_status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineRunInfo {
    pub current_number: u32,
    pub current_id: String,
    pub phase: PipelineRunPhase,
    pub completed_runs: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_number: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_run_number: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_run_status: Option<String>,
    pub has_changes_since_last_run: bool,
    #[serde(default)]
    pub change_reasons: Vec<String>,
    #[serde(default)]
    pub working_steps: Vec<String>,
    #[serde(default)]
    pub new_videos_since_last_run: usize,
    #[serde(default)]
    pub new_labels_since_last_run: usize,
}

impl Default for PipelineRunInfo {
    fn default() -> Self {
        Self {
            current_number: 1,
            current_id: "run_0001".to_string(),
            phase: PipelineRunPhase::InProgress,
            completed_runs: 0,
            active_run_id: None,
            active_run_number: None,
            latest_run_id: None,
            latest_run_number: None,
            latest_run_status: None,
            has_changes_since_last_run: false,
            change_reasons: Vec::new(),
            working_steps: Vec::new(),
            new_videos_since_last_run: 0,
            new_labels_since_last_run: 0,
        }
    }
}

/// Live in-flight activity fed into [`compute_pipeline_status_with_activity`].
#[derive(Debug, Clone, Default)]
pub struct PipelineLiveActivity {
    pub working_steps: Vec<String>,
    pub in_flight_train_run_id: Option<String>,
    pub next_run_id_hint: Option<String>,
    pub new_video_unlabeled_cards: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ExerciseSplitCounts {
    pub people: usize,
    pub videos: usize,
    pub with_dots: usize,
    pub reps: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub disputed: usize,
    pub gold: usize,
}

/// Locked-test evaluation budget snapshot exposed on pipeline status and runs endpoints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestBudgetInfo {
    pub used: u32,
    pub limit: u32,
    pub fingerprint: String,
}

/// Canonical fingerprint of the frozen test set: sorted unique test person IDs and video IDs.
pub fn compute_test_lock_fingerprint(index: &ProjectIndex) -> String {
    let person_ids: BTreeSet<String> = index
        .videos
        .iter()
        .filter(|v| v.split == Split::Test)
        .map(|v| v.person_id.clone())
        .collect();
    let video_ids: BTreeSet<String> = index
        .videos
        .iter()
        .filter(|v| v.split == Split::Test)
        .map(|v| v.video_id.clone())
        .collect();
    let canonical = serde_json::json!({
        "person_ids": person_ids.into_iter().collect::<Vec<_>>(),
        "video_ids": video_ids.into_iter().collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Computes the current locked-test evaluation budget usage for `index`.
pub fn compute_test_budget(index: &ProjectIndex) -> TestBudgetInfo {
    let fingerprint = compute_test_lock_fingerprint(index);
    let used = index
        .test_eval_counts
        .get(&fingerprint)
        .copied()
        .unwrap_or(0);
    TestBudgetInfo {
        used,
        limit: index.settings.max_test_evals_per_lock,
        fingerprint,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStatus {
    pub steps: Vec<PipelineStep>,
    pub next_action: Option<PipelineNextAction>,
    pub test_split_locked: bool,
    pub split_health: SplitHealth,
    pub calibration_available: bool,
    pub label_counts: PipelineLabelCounts,
    #[serde(default)]
    pub by_exercise: BTreeMap<String, BTreeMap<String, ExerciseSplitCounts>>,
    #[serde(default)]
    pub run: PipelineRunInfo,
    #[serde(default)]
    pub test_budget: TestBudgetInfo,
}

/// Computes deterministic Training-pipeline readiness and the exact next CLI/MCP action.
pub fn compute_pipeline_status(
    idx: &ProjectIndex,
    benchmark_exists: bool,
    bundle_loaded: bool,
    videos_with_reps_cards: usize,
) -> PipelineStatus {
    compute_pipeline_status_detailed(
        idx,
        benchmark_exists,
        bundle_loaded,
        videos_with_reps_cards,
        videos_with_reps_cards,
        videos_with_reps_cards,
        false,
    )
}

fn split_key(split: Split) -> &'static str {
    match split {
        Split::Train => "train",
        Split::Val => "val",
        Split::Test => "test",
    }
}

fn build_by_exercise_matrix(
    idx: &ProjectIndex,
    reps_by_video: &HashMap<String, usize>,
) -> BTreeMap<String, BTreeMap<String, ExerciseSplitCounts>> {
    let mut people_sets: BTreeMap<(String, &'static str), std::collections::BTreeSet<String>> =
        BTreeMap::new();
    let mut matrix: BTreeMap<String, BTreeMap<String, ExerciseSplitCounts>> = BTreeMap::new();
    let mut video_lookup: HashMap<&str, (&str, &'static str)> = HashMap::new();

    for v in &idx.videos {
        let sk = split_key(v.split);
        video_lookup.insert(v.video_id.as_str(), (v.exercise_id.as_str(), sk));
        let cell = matrix
            .entry(v.exercise_id.clone())
            .or_default()
            .entry(sk.to_string())
            .or_default();
        cell.videos += 1;
        if v.dot_table_path.as_deref().is_some_and(|p| !p.trim().is_empty()) {
            cell.with_dots += 1;
        }
        cell.reps += reps_by_video.get(&v.video_id).copied().unwrap_or(0);
        people_sets
            .entry((v.exercise_id.clone(), sk))
            .or_default()
            .insert(v.person_id.clone());
    }

    for ((ex, sk), set) in people_sets {
        if let Some(cell) = matrix.get_mut(&ex).and_then(|m| m.get_mut(sk)) {
            cell.people = set.len();
        }
    }

    for l in &idx.labels {
        let (ex, sk) = video_lookup
            .get(l.video_id.as_str())
            .copied()
            .unwrap_or((l.exercise_id.as_str(), "train"));
        let cell = matrix
            .entry(ex.to_string())
            .or_default()
            .entry(sk.to_string())
            .or_default();
        match l.status {
            LabelStatus::Proposed => cell.proposed += 1,
            LabelStatus::Accepted => cell.accepted += 1,
            LabelStatus::Disputed => cell.disputed += 1,
            LabelStatus::Gold => cell.gold += 1,
        }
    }

    matrix
}

/// Full pipeline status computation including 0-rep processed tracking, total cards, and calibration.
#[allow(clippy::too_many_arguments)]
pub fn compute_pipeline_status_detailed(
    idx: &ProjectIndex,
    benchmark_exists: bool,
    bundle_loaded: bool,
    videos_with_reps_cards: usize,
    videos_reps_processed: usize,
    total_rep_cards: usize,
    calibration_available: bool,
) -> PipelineStatus {
    compute_pipeline_status_with_activity(
        idx,
        benchmark_exists,
        bundle_loaded,
        videos_with_reps_cards,
        videos_reps_processed,
        total_rep_cards,
        calibration_available,
        &PipelineLiveActivity::default(),
    )
}

/// Run-aware pipeline status computation incorporating live jobs, leases, and new-clip cards.
#[allow(clippy::too_many_arguments)]
pub fn compute_pipeline_status_with_activity(
    idx: &ProjectIndex,
    benchmark_exists: bool,
    bundle_loaded: bool,
    videos_with_reps_cards: usize,
    videos_reps_processed: usize,
    total_rep_cards: usize,
    calibration_available: bool,
    activity: &PipelineLiveActivity,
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

    let video_splits: HashMap<&str, Split> = idx
        .videos
        .iter()
        .map(|v| (v.video_id.as_str(), v.split))
        .collect();

    let label_count = idx.labels.len();
    let mut proposed_label_count = 0usize;
    let mut accepted_only_count = 0usize;
    let mut disputed_label_count = 0usize;
    let mut gold_label_count = 0usize;
    let mut accepted_train = 0usize;
    let mut accepted_test = 0usize;
    for l in &idx.labels {
        match l.status {
            LabelStatus::Proposed => proposed_label_count += 1,
            LabelStatus::Accepted => {
                accepted_only_count += 1;
                match video_splits.get(l.video_id.as_str()).copied() {
                    Some(Split::Train) => accepted_train += 1,
                    Some(Split::Test) => accepted_test += 1,
                    _ => {}
                }
            }
            LabelStatus::Disputed => disputed_label_count += 1,
            LabelStatus::Gold => {
                gold_label_count += 1;
                match video_splits.get(l.video_id.as_str()).copied() {
                    Some(Split::Train) => accepted_train += 1,
                    Some(Split::Test) => accepted_test += 1,
                    _ => {}
                }
            }
        }
    }
    let accepted_label_count = accepted_only_count + gold_label_count;
    let base_labels_done = if train_count > 0 && test_count > 0 {
        accepted_train >= 1 && accepted_test >= 1
    } else {
        accepted_label_count >= 1
    };

    // Determine run-iteration context relative to the latest completed run.
    let latest_run = idx
        .runs
        .iter()
        .max_by_key(|r| (r.created_at_ms, parse_run_number(&r.run_id).unwrap_or(0)));
    let active_run_id = idx.active_run_id.clone();
    let active_run_number = active_run_id.as_deref().and_then(parse_run_number);
    let latest_run_id = latest_run.map(|r| r.run_id.clone());
    let latest_run_number = latest_run.and_then(|r| {
        parse_run_number(&r.run_id).or(Some(idx.runs.len() as u32))
    });
    let latest_run_status = latest_run.map(|r| r.status.as_str().to_string());

    let mut model_changed = false;
    let mut videos_changed = false;
    let mut dots_changed = false;
    let mut splits_changed = false;
    let mut reps_changed = false;
    let mut labels_changed = false;
    let mut new_videos_since_last_run = 0usize;
    let mut new_labels_since_last_run = 0usize;
    let mut change_reasons: Vec<String> = Vec::new();
    let has_active_work =
        !activity.working_steps.is_empty() || activity.in_flight_train_run_id.is_some();

    let starting_next_run = if let Some(lr) = latest_run {
        let lr_ts = lr.created_at_ms;
        let step_touched = |step_id: &str| {
            idx.step_updated_at_ms
                .get(step_id)
                .is_some_and(|&ts| ts > lr_ts)
        };
        model_changed = (!lr.pose_model_id.is_empty()
            && idx.active_pose_model_id.as_deref() != Some(lr.pose_model_id.as_str()))
            || step_touched("seeing_model");
        if model_changed {
            change_reasons.push("seeing model changed".to_string());
        }

        new_videos_since_last_run = idx
            .videos
            .iter()
            .filter(|v| v.imported_at_ms > lr_ts)
            .count();
        videos_changed = new_videos_since_last_run > 0
            || idx.videos.len() != lr.videos_total
            || step_touched("videos");
        if new_videos_since_last_run > 0 {
            change_reasons.push(format!(
                "{new_videos_since_last_run} new video{}",
                if new_videos_since_last_run == 1 { "" } else { "s" }
            ));
        } else if videos_changed {
            change_reasons.push("videos updated".to_string());
        }

        dots_changed = (video_count > 0 && videos_with_dots < video_count) || step_touched("dots");
        if step_touched("dots") {
            change_reasons.push("re-extracted body dots".to_string());
        }

        splits_changed = !split_health.ok
            || train_count != lr.train_videos
            || test_count != lr.test_videos
            || step_touched("splits");
        if splits_changed {
            change_reasons.push("splits updated".to_string());
        }

        reps_changed =
            (videos_with_dots > 0 && videos_reps_processed < videos_with_dots) || step_touched("reps");
        if step_touched("reps") {
            change_reasons.push("rep cards regenerated".to_string());
        }

        let label_ts = |l: &RepLabel| -> u64 {
            let sub_max = l
                .submissions
                .iter()
                .map(|s| s.submitted_at_ms)
                .max()
                .unwrap_or(0);
            let gold_ts = l
                .gold_reference
                .as_ref()
                .map(|g| g.imported_at_ms)
                .unwrap_or(0);
            l.updated_at_ms
                .unwrap_or(0)
                .max(l.created_at_ms)
                .max(sub_max)
                .max(gold_ts)
        };
        new_labels_since_last_run = idx.labels.iter().filter(|l| label_ts(l) > lr_ts).count();
        labels_changed = new_labels_since_last_run > 0
            || step_touched("labels")
            || activity.new_video_unlabeled_cards > 0;
        if new_labels_since_last_run > 0 {
            change_reasons.push(format!(
                "{new_labels_since_last_run} new/updated label{}",
                if new_labels_since_last_run == 1 { "" } else { "s" }
            ));
        }
        if activity.new_video_unlabeled_cards > 0 {
            change_reasons.push(format!(
                "{} unlabeled rep{} on new clips",
                activity.new_video_unlabeled_cards,
                if activity.new_video_unlabeled_cards == 1 { "" } else { "s" }
            ));
        }

        model_changed
            || videos_changed
            || dots_changed
            || splits_changed
            || reps_changed
            || labels_changed
            || has_active_work
    } else {
        false
    };

    let (current_id, current_number) = if let Some(lr) = latest_run {
        if starting_next_run {
            let latest_num = parse_run_number(&lr.run_id).unwrap_or(idx.runs.len() as u32);
            let cid = activity
                .in_flight_train_run_id
                .clone()
                .or_else(|| activity.next_run_id_hint.clone())
                .unwrap_or_else(|| format!("run_{:04}", latest_num + 1));
            let cnum = parse_run_number(&cid).unwrap_or(latest_num + 1);
            (cid, cnum)
        } else {
            let cnum = parse_run_number(&lr.run_id).unwrap_or(idx.runs.len() as u32);
            (lr.run_id.clone(), cnum)
        }
    } else {
        let cid = activity
            .in_flight_train_run_id
            .clone()
            .unwrap_or_else(|| "run_0001".to_string());
        let cnum = parse_run_number(&cid).unwrap_or(1);
        (cid, cnum)
    };

    if let Some(ref train_rid) = activity.in_flight_train_run_id {
        change_reasons.push(format!("training {train_rid}"));
    }
    let has_changes_since_last_run = latest_run.is_some() && starting_next_run;

    let is_working = |id: &str| activity.working_steps.iter().any(|s| s == id);
    let step_state_for = |id: &str, step_done: bool, changed_since_last: bool| {
        if is_working(id) {
            StepRunState::Working
        } else if !step_done {
            StepRunState::Pending
        } else if starting_next_run && !changed_since_last {
            StepRunState::Reused
        } else {
            StepRunState::Done
        }
    };

    let all_dots_processed = videos_with_dots > 0 && videos_reps_processed >= videos_with_dots;
    let reps_done = all_dots_processed && total_rep_cards > 0;
    let labels_done =
        base_labels_done && !(starting_next_run && activity.new_video_unlabeled_cards > 0);
    let trained_done = if starting_next_run || activity.in_flight_train_run_id.is_some() {
        false
    } else {
        benchmark_exists
    };
    let bundle_done = if starting_next_run || activity.in_flight_train_run_id.is_some() {
        false
    } else {
        bundle_loaded
    };

    let mut entries: Vec<(PipelineStep, String, String, serde_json::Value, String)> =
        Vec::with_capacity(8);
    #[allow(clippy::too_many_arguments)]
    let mut push = |id: &str,
                    title: &str,
                    done: bool,
                    run_state: StepRunState,
                    blocked_reason: Option<String>,
                    detail: String,
                    command: &str,
                    mcp_tool: &str,
                    mcp_args: serde_json::Value,
                    explanation: &str| {
        entries.push((
            PipelineStep {
                id: id.to_string(),
                title: title.to_string(),
                done,
                blocked_reason: if done { None } else { blocked_reason },
                detail,
                run_state,
            },
            command.to_string(),
            mcp_tool.to_string(),
            mcp_args,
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
        step_state_for("seeing_model", seeing_model_done, model_changed),
        None,
        seeing_detail,
        "motions models download movenet_lightning --wait",
        "models_download",
        serde_json::json!({ "catalog_id": "movenet_lightning", "wait": false }),
        "Download, SHA-256 verify, and activate the Apache-2.0 MoveNet Lightning pose model (or call `models_register` for a local ONNX file).",
    );

    push(
        "videos",
        "Import videos",
        videos_done,
        step_state_for("videos", videos_done, videos_changed),
        (!videos_done).then(|| "Import at least one video before extracting dot tables.".to_string()),
        if videos_done {
            format!("{video_count} video(s) imported.")
        } else {
            "No videos imported yet.".to_string()
        },
        "motions videos import --path ./video.mp4 --person-id person_01 --exercise-id squat",
        "dataset_import",
        serde_json::json!({ "manifest_path": "./dataset_manifest.json" }),
        "Import videos with person and exercise IDs via `dataset_import` (recommended, keeps licence & camera_view metadata) or `videos_import`.",
    );

    push(
        "dots",
        "Extract body-dot tables",
        dots_done,
        step_state_for("dots", dots_done, dots_changed),
        (!dots_done && !videos_done)
            .then(|| "Import at least one video first so there are dot tables to extract.".to_string()),
        format!("{videos_with_dots}/{video_count} videos have dot tables extracted."),
        "motions extract --wait",
        "extract_dots",
        serde_json::json!({ "wait": false }),
        "Start pose extraction in the background and poll `jobs_get` until all imported videos have dot tables.",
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
        step_state_for("splits", splits_done, splits_changed),
        splits_blocked,
        if split_health.ok {
            format!(
                "Split health ok: train={train_count}, val={val_count}, test={test_count} recordings (test_split_locked={}).",
                idx.test_split_locked
            )
        } else {
            format!(
                "Split health check failed: {}",
                split_health.error.clone().unwrap_or_default()
            )
        },
        "motions splits auto",
        "splits_auto",
        serde_json::json!({}),
        "Assign splits by person using the configured train/val ratios and split_seed so test people never appear in train.",
    );

    let reps_blocked = if reps_done {
        None
    } else if videos_with_dots == 0 {
        Some("Extract dot tables before proposing rep task cards.".to_string())
    } else if all_dots_processed && total_rep_cards == 0 {
        Some(
            "Rep detection ran on all videos with dot tables, but 0 reps were found. Check dot-table quality, camera view, or exercise_id."
                .to_string(),
        )
    } else {
        None
    };
    push(
        "reps",
        "Propose rep evidence task cards",
        reps_done,
        step_state_for("reps", reps_done, reps_changed),
        reps_blocked,
        format!(
            "{videos_with_reps_cards}/{videos_with_dots} videos with dot tables have rep cards ({videos_reps_processed}/{videos_with_dots} processed, {total_rep_cards} card(s) total)."
        ),
        "motions reps propose --wait",
        "reps_propose",
        serde_json::json!({ "wait": false }),
        "Find repetitions in each dot table and build fixed-layout LLM task cards (keyframe grid, angle chart, metrics, clip).",
    );

    let only_disputed_left = reps_done
        && disputed_label_count > 0
        && proposed_label_count == 0
        && total_rep_cards > 0
        && (accepted_label_count + disputed_label_count) >= total_rep_cards;
    let waiting_on_new_video_labels =
        starting_next_run && activity.new_video_unlabeled_cards > 0 && !labels_done;
    let labels_blocked = if labels_done {
        None
    } else if !dots_done {
        Some("Extract dot tables so rep boundaries can be reviewed before labeling.".to_string())
    } else if !reps_done {
        Some("Propose rep task cards before labeling so agents can pull tasks from the queue.".to_string())
    } else if waiting_on_new_video_labels {
        Some(format!(
            "{} rep card(s) on newly imported videos still need accepted/gold labels for {current_id}.",
            activity.new_video_unlabeled_cards
        ))
    } else if train_count > 0 && test_count > 0 {
        Some(format!(
            "Training requires at least 1 accepted or gold label in BOTH train and test splits (currently train={accepted_train}, test={accepted_test}; proposed={proposed_label_count}, disputed={disputed_label_count})."
        ))
    } else {
        Some("At least one accepted (or gold) rep label is required before training.".to_string())
    };
    let (label_command, label_mcp_tool, label_mcp_args, label_explanation) = if !reps_done {
        (
            "motions reps propose --wait".to_string(),
            "reps_propose",
            serde_json::json!({ "wait": false }),
            "Propose rep task cards first so the label queue has cards to review.".to_string(),
        )
    } else if only_disputed_left {
        (
            "motions label disputed".to_string(),
            "labels_list",
            serde_json::json!({ "status": "disputed" }),
            format!(
                "No unlabeled or proposed cards remain; {disputed_label_count} label(s) are disputed. Inspect them via `labels_list` + `reps_inspect` and resolve with `label_resolve`."
            ),
        )
    } else if waiting_on_new_video_labels {
        (
            "motions label next".to_string(),
            "label_next_task",
            serde_json::json!({ "model": "<your-model-name>" }),
            format!(
                "{} rep card(s) on newly imported videos still need accepted/gold labels before training {current_id}. Pull tasks via `label_next_task` + `label_submit` (or `label_autolabel`).",
                activity.new_video_unlabeled_cards
            ),
        )
    } else if proposed_label_count > 0 {
        (
            "motions label next".to_string(),
            "label_next_task",
            serde_json::json!({ "model": "<your-model-name>" }),
            format!(
                "{proposed_label_count} card(s) are in 'proposed' status awaiting additional independent votes (consensus_min_votes={}). Pull with another model via `label_next_task` or run `label_autolabel`; both train and test splits need accepted/gold labels before training.",
                idx.settings.consensus_min_votes
            ),
        )
    } else {
        (
            "motions label next".to_string(),
            "label_next_task",
            serde_json::json!({ "model": "<your-model-name>" }),
            "Pull a leased task card via `label_next_task` and submit votes with `label_submit` (or run `label_autolabel` / import expert labels with `label_import_gold`). Both train and test splits need accepted/gold labels before training.".to_string(),
        )
    };
    push(
        "labels",
        "Label reps (agent queue or expert gold)",
        labels_done,
        step_state_for("labels", labels_done, labels_changed),
        labels_blocked,
        format!(
            "{accepted_label_count} accepted/gold label(s) (train={accepted_train}, test={accepted_test}, gold={gold_label_count}, proposed={proposed_label_count}, disputed={disputed_label_count}) out of {label_count} total."
        ),
        &label_command,
        label_mcp_tool,
        label_mcp_args,
        &label_explanation,
    );

    let trained_run_state = if is_working("trained") || activity.in_flight_train_run_id.is_some() {
        StepRunState::Working
    } else if trained_done {
        StepRunState::Done
    } else {
        StepRunState::Pending
    };
    let trained_detail = if trained_run_state == StepRunState::Working {
        format!("Training {current_id} in progress...")
    } else if starting_next_run {
        let reasons_txt = if change_reasons.is_empty() {
            "new changes".to_string()
        } else {
            change_reasons.join(", ")
        };
        if let Some(lr) = latest_run {
            format!("Ready to train {current_id} (changes since {}: {reasons_txt}).", lr.run_id)
        } else {
            format!("Ready to train {current_id} ({reasons_txt}).")
        }
    } else if trained_done {
        if let Some(lr) = latest_run {
            format!("Latest completed run: {} ({}).", lr.run_id, idx.benchmark_report_path)
        } else {
            format!("Benchmark report found at {}.", idx.benchmark_report_path)
        }
    } else {
        format!("Benchmark report not found at {}.", idx.benchmark_report_path)
    };
    push(
        "trained",
        "Train and benchmark the judging model",
        trained_done,
        trained_run_state,
        (!trained_done && !labels_done)
            .then(|| "Reach at least 1 accepted or gold label in both train and test splits before running training.".to_string()),
        trained_detail,
        "motions train --wait",
        "train_start",
        serde_json::json!({ "wait": false }),
        "Run the angle-rule, supervised and JEPA/MAE training benchmark on person-level splits and export the ONNX bundle (locks the test split).",
    );

    let bundle_run_state = if is_working("bundle") {
        StepRunState::Working
    } else if bundle_done {
        StepRunState::Done
    } else {
        StepRunState::Pending
    };
    let bundle_detail = if starting_next_run || activity.in_flight_train_run_id.is_some() {
        if let Some(ref aid) = active_run_id {
            format!("Pending {current_id} (live in Testing: {aid}).")
        } else {
            format!("Pending {current_id}.")
        }
    } else if bundle_done {
        if let Some(ref aid) = active_run_id {
            format!("Trained ONNX judging bundle is loaded in memory (live: {aid}).")
        } else {
            "A trained ONNX judging bundle is loaded in memory.".to_string()
        }
    } else {
        "No trained ONNX bundle is currently loaded.".to_string()
    };
    push(
        "bundle",
        "Load the trained ONNX bundle",
        bundle_done,
        bundle_run_state,
        (!bundle_done && !trained_done)
            .then(|| "Train and export a bundle before loading it.".to_string()),
        bundle_detail,
        "motions bundle load",
        "bundle_load",
        serde_json::json!({}),
        "Load the verified ONNX judging bundle into memory so the Testing view can evaluate movement.",
    );

    let phase = if activity.in_flight_train_run_id.is_some() {
        PipelineRunPhase::Training
    } else if !starting_next_run && entries.iter().all(|(step, ..)| step.done) {
        PipelineRunPhase::Complete
    } else {
        PipelineRunPhase::InProgress
    };

    let next_action = entries
        .iter()
        .find(|(step, _, _, _, _)| !step.done)
        .map(|(step, command, mcp_tool, mcp_args, explanation)| PipelineNextAction {
            step_id: step.id.clone(),
            command: command.clone(),
            mcp_tool: mcp_tool.clone(),
            mcp_args: mcp_args.clone(),
            explanation: explanation.clone(),
        });

    PipelineStatus {
        steps: entries.into_iter().map(|(step, _, _, _, _)| step).collect(),
        next_action,
        test_split_locked: idx.test_split_locked,
        split_health,
        calibration_available,
        label_counts: PipelineLabelCounts {
            total: label_count,
            proposed: proposed_label_count,
            accepted: accepted_only_count,
            disputed: disputed_label_count,
            gold: gold_label_count,
            accepted_train,
            accepted_test,
        },
        by_exercise: build_by_exercise_matrix(idx, &HashMap::new()),
        run: PipelineRunInfo {
            current_number,
            current_id,
            phase,
            completed_runs: idx.runs.len(),
            active_run_id,
            active_run_number,
            latest_run_id,
            latest_run_number,
            latest_run_status,
            has_changes_since_last_run,
            change_reasons,
            working_steps: activity.working_steps.clone(),
            new_videos_since_last_run,
            new_labels_since_last_run,
        },
        test_budget: compute_test_budget(idx),
    }
}

#[derive(Debug, Deserialize, Default)]
struct PipelineStatusQuery {
    #[serde(default)]
    line_id: Option<String>,
}

async fn get_pipeline_status(
    State(state): State<AppState>,
    query: Result<Query<PipelineStatusQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let line_id = match query {
        Ok(Query(q)) => q
            .line_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| crate::lines::MAIN_LINE_ID.to_string()),
        Err(_) => crate::lines::MAIN_LINE_ID.to_string(),
    };
    let acc_repo = state.repo_root.clone();
    let acc_data = state.data_dir.clone();
    let accelerator = tokio::task::spawn_blocking(move || {
        match crate::python_env::acquire_shared_python_env_lock(
            &acc_repo,
            &acc_data,
            "pipeline_status",
        ) {
            Ok(_guard) => {
                crate::python_env::inspect_python_env_under_lock(&acc_repo, &acc_data).accelerator
            }
            Err(_) => crate::python_env::AcceleratorStatus::default(),
        }
    })
    .await
    .unwrap_or_default();
    let (idx, dot_videos, latest_run_ts) = {
        let idx = state.index.read().await;
        let vids: Vec<(String, bool)> = idx
            .videos
            .iter()
            .filter(|v| v.dot_table_path.as_deref().is_some_and(|p| !p.trim().is_empty()))
            .map(|v| (v.video_id.clone(), v.reps_proposed))
            .collect();
        let lr_ts = idx
            .runs
            .iter()
            .max_by_key(|r| (r.created_at_ms, parse_run_number(&r.run_id).unwrap_or(0)))
            .map(|r| r.created_at_ms);
        let mut idx = idx.clone();
        idx.benchmark_report_path = state.benchmark_report_path().display().to_string();
        (idx, vids, lr_ts)
    };
    let mut working_steps: Vec<String> = Vec::new();
    let mut in_flight_train_run_id: Option<String> = None;
    {
        let jobs = state.jobs.read().await;
        for j in jobs.values() {
            if j.status.is_terminal() {
                continue;
            }
            if let Some(sid) = job_kind_to_step_id(&j.kind)
                && !working_steps.iter().any(|s| s == sid)
            {
                working_steps.push(sid.to_string());
            }
            if j.kind == "train_benchmark"
                && in_flight_train_run_id.is_none()
            {
                in_flight_train_run_id = j
                    .stats
                    .as_ref()
                    .and_then(|s| s.get("run_id"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
            }
        }
    }
    if !state.active_leases_snapshot().await.is_empty()
        && !working_steps.iter().any(|s| s == "labels")
    {
        working_steps.push("labels".to_string());
    }

    let benchmark_exists = FsPath::new(&idx.benchmark_report_path).is_file();
    let bundle_loaded = state
        .bundle_info
        .lock()
        .expect("bundle_info mutex")
        .is_some();
    let data_dir = state.data_dir.clone();
    let runs_dir = data_dir.join("runs");
    let next_run_id_hint = Some(next_run_id(&idx.runs, &runs_dir));
    let new_video_ids: std::collections::HashSet<String> = latest_run_ts
        .map(|ts| {
            idx.videos
                .iter()
                .filter(|v| v.imported_at_ms > ts)
                .map(|v| v.video_id.clone())
                .collect()
        })
        .unwrap_or_default();
    let accepted_rep_ids: std::collections::HashSet<String> = idx
        .labels
        .iter()
        .filter(|l| matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold))
        .filter_map(|l| l.rep_id.clone())
        .collect();

    let (
        videos_with_cards,
        videos_processed,
        total_cards,
        reps_by_video,
        calibration_available,
        new_video_unlabeled_cards,
    ) = tokio::task::spawn_blocking(move || {
        let mut with_cards = 0usize;
        let mut processed = 0usize;
        for (vid, was_proposed) in &dot_videos {
            let has_card = evidence::video_has_rep_cards(&data_dir, vid);
            if has_card {
                with_cards += 1;
                processed += 1;
            } else if *was_proposed {
                processed += 1;
            }
        }
        let cards = evidence::list_task_cards(&data_dir, None).unwrap_or_default();
        let total_cards = cards.len();
        let mut by_video: HashMap<String, usize> = HashMap::new();
        let mut new_unlabeled = 0usize;
        for c in &cards {
            let vid = c.get("video_id").and_then(|v| v.as_str());
            if let Some(vid) = vid {
                *by_video.entry(vid.to_string()).or_insert(0) += 1;
                if new_video_ids.contains(vid) {
                    let is_labeled = c
                        .get("rep_id")
                        .and_then(|v| v.as_str())
                        .is_some_and(|rid| accepted_rep_ids.contains(rid));
                    if !is_labeled {
                        new_unlabeled += 1;
                    }
                }
            }
        }
        let cal_avail = data_dir.join("calibration_report.json").is_file();
        (with_cards, processed, total_cards, by_video, cal_avail, new_unlabeled)
    })
    .await
    .unwrap_or((0, 0, 0, HashMap::new(), false, 0));

    let activity = PipelineLiveActivity {
        working_steps,
        in_flight_train_run_id,
        next_run_id_hint,
        new_video_unlabeled_cards,
    };
    let mut status = compute_pipeline_status_with_activity(
        &idx,
        benchmark_exists,
        bundle_loaded,
        videos_with_cards,
        videos_processed,
        total_cards,
        calibration_available,
        &activity,
    );
    status.by_exercise = build_by_exercise_matrix(&idx, &reps_by_video);
    let mut value = serde_json::to_value(&status).unwrap_or_else(|_| serde_json::json!({}));
    let experiment_line = crate::lines::load_store(&state.data_dir)
        .ok()
        .flatten()
        .and_then(|store| {
            store
                .lines
                .iter()
                .find(|l| l.line_id == line_id)
                .map(|l| {
                    serde_json::json!({
                        "line_id": l.line_id,
                        "title": l.title,
                        "status": l.status,
                        "outcome": l.outcome,
                        "latest_run_id": l.latest_run_id,
                    })
                })
        })
        .unwrap_or(serde_json::json!({ "line_id": line_id }));
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "accelerator".to_string(),
            serde_json::to_value(&accelerator).unwrap_or_default(),
        );
        obj.insert(
            "session_id".to_string(),
            serde_json::json!(state.session_id),
        );
        obj.insert("line_id".to_string(), serde_json::json!(line_id));
        obj.insert("experiment_line".to_string(), experiment_line);
    }
    Json(value).into_response()
}

#[derive(Debug, Deserialize, Default)]
struct ListVideosQuery {
    #[serde(default)]
    split: Option<String>,
    #[serde(default)]
    exercise_id: Option<String>,
    #[serde(default)]
    person_id: Option<String>,
    #[serde(default)]
    has_dots: Option<bool>,
    /// Comma-separated tags; all listed tags must be present on the video (AND-match).
    #[serde(default)]
    tags: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
}

fn parse_split_filter(raw: &str) -> Option<Split> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "train" => Some(Split::Train),
        "val" => Some(Split::Val),
        "test" => Some(Split::Test),
        _ => None,
    }
}

async fn list_videos(
    State(state): State<AppState>,
    query: Result<Query<ListVideosQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(q) = match query {
        Ok(q) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let split_filter = match q.split.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => match parse_split_filter(raw) {
            Some(s) => Some(s),
            None => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("invalid split filter '{raw}' (expected train, val, or test)"),
                );
            }
        },
        None => None,
    };
    let ex_filter = q.exercise_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let person_filter = q.person_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let tags_filter = labeling::parse_tags_filter(q.tags.as_deref());
    let offset = q.offset.unwrap_or(0);

    let idx = state.index.read().await;
    let filtered: Vec<VideoEntry> = idx
        .videos
        .iter()
        .filter(|v| split_filter.is_none_or(|s| v.split == s))
        .filter(|v| ex_filter.is_none_or(|ex| v.exercise_id == ex))
        .filter(|v| person_filter.is_none_or(|p| v.person_id == p))
        .filter(|v| {
            tags_filter
                .iter()
                .all(|tag| v.tags.iter().any(|vt| vt == tag))
        })
        .filter(|v| {
            q.has_dots.is_none_or(|want| {
                let present = v
                    .dot_table_path
                    .as_deref()
                    .is_some_and(|p| !p.trim().is_empty() && FsPath::new(p).is_file());
                present == want
            })
        })
        .cloned()
        .collect();
    let total = filtered.len();
    let page: Vec<VideoEntry> = match q.limit {
        Some(lim) => filtered.into_iter().skip(offset).take(lim).collect(),
        None => filtered.into_iter().skip(offset).collect(),
    };
    let has_more = offset.saturating_add(page.len()) < total;
    Json(serde_json::json!({
        "total": total,
        "offset": offset,
        "limit": q.limit,
        "has_more": has_more,
        "videos": page,
    }))
    .into_response()
}

fn validate_camera_view_opt(raw: Option<&str>) -> Result<Option<String>, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(cv) => {
            let lower = cv.to_ascii_lowercase();
            if matches!(lower.as_str(), "side" | "front" | "other") {
                Ok(Some(lower))
            } else {
                Err(format!(
                    "camera_view must be 'side', 'front', or 'other' (got '{cv}')"
                ))
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct ImportVideoRequest {
    path: String,
    person_id: String,
    exercise_id: String,
    #[serde(default)]
    is_reference: bool,
    #[serde(default)]
    camera_view: Option<String>,
    #[serde(default)]
    dataset: Option<String>,
    #[serde(default)]
    licence: Option<String>,
    #[serde(default)]
    commercial_ok: Option<bool>,
    #[serde(default)]
    skip_existing: bool,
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
    let hash_path = path.clone();
    let source_sha256 = match tokio::task::spawn_blocking(move || sha256_file(&hash_path)).await {
        Ok(Ok(sha)) => sha,
        Ok(Err(err)) => {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("failed to hash video: {err}"),
            ));
        }
        Err(err) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("video hash task failed: {err}"),
            ));
        }
    };

    let mut idx = state.index.write().await;
    let video_id = next_video_id(&idx.videos);
    let mut entry = VideoEntry {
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
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    };
    entry.set_media_storage(Some(source_sha256), StorageOrigin::ExternalReference);
    let entry_id = entry.video_id.clone();
    idx.videos.push(entry.clone());
    idx.mark_step_updated("videos");
    if let Err(err) = idx.save_atomic(&state.index_path) {
        idx.videos.retain(|v| v.video_id != entry_id);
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
    let camera_view = match validate_camera_view_opt(req.camera_view.as_deref()) {
        Ok(cv) => cv,
        Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
    };
    let extra = VideoImportMetadata {
        dataset: req.dataset.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        licence: req.licence.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        commercial_ok: req.commercial_ok,
        camera_view,
    };
    if req.skip_existing {
        let target_norm = normalize_local_path(FsPath::new(req.path.trim()));
        let existing = {
            let idx = state.index.read().await;
            idx.videos
                .iter()
                .find(|v| {
                    v.local_path == req.path.trim()
                        || normalize_local_path(FsPath::new(&v.local_path)) == target_norm
                })
                .cloned()
        };
        if let Some(entry) = existing {
            return (
                StatusCode::OK,
                Json(serde_json::json!({
                    "skipped": true,
                    "video": entry,
                })),
            )
                .into_response();
        }
    }
    match import_video_shared(
        &state,
        &req.path,
        &req.person_id,
        &req.exercise_id,
        req.is_reference,
        extra,
    )
    .await
    {
        Ok(entry) => (StatusCode::CREATED, Json(entry)).into_response(),
        Err((status, msg)) => json_err(status, msg),
    }
}

#[derive(Debug, Deserialize)]
struct DatasetImportRequest {
    #[serde(default)]
    manifest_path: Option<String>,
    #[serde(default)]
    dataset: Option<String>,
    #[serde(default)]
    licence: Option<String>,
    #[serde(default)]
    commercial_ok: Option<bool>,
    #[serde(default)]
    root_dir: Option<String>,
    #[serde(default)]
    videos: Option<Vec<DatasetManifestVideo>>,
    #[serde(default)]
    skip_missing: bool,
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
    let skip_missing = req.skip_missing;
    let (manifest, manifest_dir) = if let Some(mp_raw) = req
        .manifest_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let manifest_path = PathBuf::from(mp_raw);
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
        let dir = fs::canonicalize(&manifest_path)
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
        (manifest, dir)
    } else if let Some(videos) = req.videos {
        let mut inline_problems = Vec::new();
        let dataset = req.dataset.unwrap_or_default();
        let licence = req.licence.unwrap_or_default();
        let commercial_ok = match req.commercial_ok {
            Some(b) => b,
            None => {
                inline_problems.push("commercial_ok is required for inline dataset import".to_string());
                false
            }
        };
        if !inline_problems.is_empty() {
            return dataset_bad_request(inline_problems);
        }
        let manifest = DatasetManifest {
            dataset,
            licence,
            commercial_ok,
            root_dir: req.root_dir.unwrap_or_default(),
            videos,
        };
        (manifest, state.repo_root.clone())
    } else {
        return dataset_bad_request(vec![
            "either manifest_path or inline dataset/licence/commercial_ok/videos must be provided"
                .to_string(),
        ]);
    };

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
    let mut resolved_paths: Vec<Option<PathBuf>> = Vec::with_capacity(manifest.videos.len());
    let mut skipped_missing: Vec<String> = Vec::new();
    let mut seen_paths: BTreeMap<String, usize> = BTreeMap::new();
    for (i, v) in manifest.videos.iter().enumerate() {
        let trimmed_path = v.path.trim();
        let mut resolved_opt: Option<PathBuf> = None;
        if trimmed_path.is_empty() {
            problems.push(format!("videos[{i}].path must not be empty"));
        } else {
            let resolved = resolve_against(&root_dir, trimmed_path);
            if !resolved.is_file() {
                if skip_missing {
                    skipped_missing.push(resolved.display().to_string());
                } else {
                    problems.push(format!(
                        "videos[{i}].path file does not exist: {}",
                        resolved.display()
                    ));
                }
            } else {
                let key = normalize_local_path(&resolved);
                if let Some(first_idx) = seen_paths.get(&key) {
                    problems.push(format!(
                        "videos[{i}].path is a duplicate path of videos[{first_idx}].path: {}",
                        resolved.display()
                    ));
                } else {
                    seen_paths.insert(key, i);
                }
                resolved_opt = Some(resolved);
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
        resolved_paths.push(resolved_opt);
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

    for (i, (v, resolved_opt)) in manifest
        .videos
        .iter()
        .zip(resolved_paths.iter())
        .enumerate()
    {
        let Some(resolved) = resolved_opt else {
            continue;
        };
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

    if imported.is_empty() && skipped.is_empty() && skipped_missing.is_empty() && !errors.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("dataset import failed for all {} video(s)", errors.len()),
                "imported": imported,
                "skipped": skipped,
                "skipped_missing": skipped_missing,
                "errors": errors,
            })),
        )
            .into_response();
    }

    Json(serde_json::json!({
        "imported": imported,
        "skipped": skipped,
        "skipped_missing": skipped_missing,
        "errors": errors,
    }))
    .into_response()
}

fn catalog_maintenance_busy_response(lock_error: impl Into<String>) -> Response {
    let lock_error = lock_error.into();
    guardrail_error(
        StatusCode::CONFLICT,
        "catalog_maintenance_busy",
        format!(
            "Catalog maintenance is currently running; wait for the active storage operation to finish and retry ({lock_error})"
        ),
        Some(serde_json::json!({ "error": lock_error })),
        vec![
            GuardrailSuggestedTool {
                tool: "training_sessions_list".to_string(),
                args: None,
            },
            GuardrailSuggestedTool {
                tool: "jobs_list".to_string(),
                args: None,
            },
        ],
    )
    .into_response()
}

async fn acquire_shared_maintenance_guard_for_writer(
    catalog_root: PathBuf,
    operation: &'static str,
) -> std::result::Result<crate::maintenance::CatalogMaintenanceGuard, Response> {
    match tokio::task::spawn_blocking(move || {
        crate::maintenance::acquire_catalog_maintenance_shared_lock(
            &catalog_root,
            operation,
            crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
            &|| false,
        )
    })
    .await
    {
        Ok(Ok(guard)) => Ok(guard),
        Ok(Err(err)) => Err(catalog_maintenance_busy_response(err.to_string())),
        Err(join_err) => Err(json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("catalog maintenance lock task failed: {join_err}"),
        )),
    }
}

async fn upload_video(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    let mut person_id = String::new();
    let mut exercise_id = "squat".to_string();
    let mut uploaded_file: Option<(String, Vec<u8>)> = None;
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
                uploaded_file = Some((filename.clone(), data.to_vec()));
            }
            _ => {}
        }
    }

    let Some((_, data)) = uploaded_file else {
        return json_err(StatusCode::BAD_REQUEST, "missing file field");
    };
    if person_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "person_id is required");
    }
    let filename = safe_media_filename(&filename);
    let maintenance_guard =
        match acquire_shared_maintenance_guard_for_writer(state.catalog_root.clone(), "upload_video")
            .await
        {
            Ok(guard) => guard,
            Err(resp) => return resp,
        };
    let ingested = match ingest_blob_bytes(&state.catalog_root, &data) {
        Ok(ingested) => ingested,
        Err(e) => {
            drop(maintenance_guard);
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to store uploaded media: {e}"),
            );
        }
    };

    let mut idx = state.index.write().await;
    let video_id = next_video_id(&idx.videos);
    let session_dir = state.data_dir.join("videos");
    let local_path = session_link_path(&session_dir, &video_id, &filename);
    if let Err(e) = install_session_media_link(&ingested.blob_path, &local_path) {
        drop(maintenance_guard);
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to create session media link: {e}"),
        );
    }
    let meta = match probe_video(&local_path) {
        Ok(m) => m,
        Err(e) => {
            let _ = cleanup_session_media(
                &local_path,
                &session_dir,
                StorageOrigin::ManagedBlobLink,
                Some(&ingested.sha256),
            );
            drop(maintenance_guard);
            return json_err(StatusCode::BAD_REQUEST, format!("invalid video file: {e}"));
        }
    };
    let mut entry = VideoEntry {
        video_id,
        filename,
        local_path: local_path.display().to_string(),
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
        reps_proposed: false,
        tags: Vec::new(),
        source_sha256: None,
        storage_origin: StorageOrigin::ExternalReference,
    };
    entry.set_media_storage(
        Some(ingested.sha256.clone()),
        StorageOrigin::ManagedBlobLink,
    );
    let entry_id = entry.video_id.clone();
    idx.videos.push(entry.clone());
    idx.mark_step_updated("videos");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        idx.videos.retain(|v| v.video_id != entry_id);
        let _ = cleanup_session_media(
            &local_path,
            &session_dir,
            StorageOrigin::ManagedBlobLink,
            Some(&ingested.sha256),
        );
        drop(maintenance_guard);
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    drop(maintenance_guard);
    (StatusCode::CREATED, Json(entry)).into_response()
}

async fn list_testing_videos(State(state): State<AppState>) -> impl IntoResponse {
    let idx = state.index.read().await;
    Json(serde_json::json!({
        "total": idx.testing_videos.len(),
        "videos": idx.testing_videos,
    }))
}

fn default_testing_exercise() -> String {
    "squat".to_string()
}

#[derive(Debug, Deserialize)]
struct ImportTestingVideoRequest {
    path: String,
    #[serde(default = "default_testing_exercise")]
    exercise_id: String,
}

fn next_testing_video_id(existing: &[TestingVideoEntry]) -> String {
    let base = now_ms();
    let mut candidate = format!("testvid_{base}");
    let mut suffix: u64 = 1;
    while existing.iter().any(|v| v.video_id == candidate) {
        candidate = format!("testvid_{base}_{suffix}");
        suffix += 1;
    }
    candidate
}

async fn import_testing_video(
    State(state): State<AppState>,
    payload: Result<Json<ImportTestingVideoRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let path_trimmed = req.path.trim();
    if path_trimmed.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "path is required");
    }
    let src_path = PathBuf::from(path_trimmed);
    if !src_path.is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("video file not found: {}", src_path.display()),
        );
    }
    let exercise_id = if req.exercise_id.trim().is_empty() {
        default_testing_exercise()
    } else {
        req.exercise_id.trim().to_string()
    };
    let meta = match probe_video(&src_path) {
        Ok(m) => m,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid video file: {e}")),
    };
    let filename = safe_media_filename(
        src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("clip.mp4"),
    );
    let maintenance_guard = match acquire_shared_maintenance_guard_for_writer(
        state.catalog_root.clone(),
        "import_testing_video",
    )
    .await
    {
        Ok(guard) => guard,
        Err(resp) => return resp,
    };
    let catalog_root = state.catalog_root.clone();
    let ingest_src = src_path.clone();
    let ingested =
        match tokio::task::spawn_blocking(move || ingest_blob_from_source(&catalog_root, &ingest_src))
            .await
        {
            Ok(Ok(ingested)) => ingested,
            Ok(Err(e)) => {
                drop(maintenance_guard);
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to ingest testing video into media store: {e}"),
                );
            }
            Err(e) => {
                drop(maintenance_guard);
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("testing video ingest task failed: {e}"),
                );
            }
        };

    let mut idx = state.index.write().await;
    let video_id = next_testing_video_id(&idx.testing_videos);
    let testing_dir = state.data_dir.join("testing_videos");
    let dst = session_link_path(&testing_dir, &video_id, &filename);
    if let Err(e) = install_session_media_link(&ingested.blob_path, &dst) {
        drop(maintenance_guard);
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to create testing session media link: {e}"),
        );
    }
    let entry = TestingVideoEntry {
        video_id,
        filename,
        local_path: dst.display().to_string(),
        exercise_id,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        uploaded_at_ms: now_ms(),
        source_sha256: Some(ingested.sha256.clone()),
        storage_origin: StorageOrigin::ManagedBlobLink,
    };
    idx.testing_videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        idx.testing_videos
            .retain(|v| v.video_id != entry.video_id);
        let _ = cleanup_session_media(
            &dst,
            &testing_dir,
            StorageOrigin::ManagedBlobLink,
            Some(&ingested.sha256),
        );
        drop(maintenance_guard);
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    drop(maintenance_guard);
    (StatusCode::CREATED, Json(entry)).into_response()
}

fn cant_tell_code_faults(
    rubric: &rubrics::Rubric,
    reason: &str,
) -> Vec<CodeFaultEvaluation> {
    rubric
        .faults
        .iter()
        .filter(|f| f.decided_by == FaultDecider::Code)
        .map(|f| CodeFaultEvaluation {
            fault_id: f.id.clone(),
            decided_by: FaultDecider::Code,
            verdict: Verdict::CantTell,
            metric: f
                .code_rule
                .as_ref()
                .map(|r| r.metric.clone())
                .unwrap_or_default(),
            measured_value: None,
            threshold: f
                .code_rule
                .as_ref()
                .map(|r| r.threshold)
                .or_else(|| f.reference_rule.as_ref().map(|r| r.threshold_pct)),
            reason: reason.to_string(),
            deviations: Vec::new(),
        })
        .collect()
}

fn nearest_frame_for_ts(frames: &[DotTableFrame], ts_ms: u64) -> u64 {
    frames
        .iter()
        .min_by_key(|f| (f.timestamp_ms.abs_diff(ts_ms), f.frame_index))
        .map(|f| f.frame_index)
        .unwrap_or(0)
}

/// Computes deterministic live `code_rule` fault evaluations over a rolling window
/// using the layered exercise profile/rubric plus the recent raw dot-table frames.
/// Metrics that cannot be measured from the window yield `cant_tell` honestly.
#[allow(clippy::too_many_arguments)]
fn compute_live_rubric_code_faults(
    profile: Option<&ExerciseProfile>,
    exercise_id: &str,
    frames: &[DotTableFrame],
    start_ms: u64,
    end_ms: u64,
    skeleton: SkeletonId,
    min_keypoint_score: f32,
    reference_profile: Option<&BTreeMap<String, f32>>,
) -> Vec<CodeFaultEvaluation> {
    let Some(profile) = profile else {
        return Vec::new();
    };
    let rubric = profile.to_rubric();
    if !rubric.faults.iter().any(|f| f.decided_by == FaultDecider::Code) {
        return Vec::new();
    }
    let selected: Vec<DotTableFrame> = frames
        .iter()
        .filter(|f| f.timestamp_ms >= start_ms && f.timestamp_ms <= end_ms)
        .cloned()
        .collect();
    let mut window_frames = if selected.is_empty() {
        frames.to_vec()
    } else {
        selected
    };
    if window_frames.is_empty() {
        return cant_tell_code_faults(
            &rubric,
            "Rolling window has no pose frames yet, so this code rule cannot be measured.",
        );
    }
    window_frames.sort_by_key(|f| (f.timestamp_ms, f.frame_index));
    let actual_start = start_ms.min(window_frames.first().map(|f| f.timestamp_ms).unwrap_or(start_ms));
    let actual_end = end_ms.max(window_frames.last().map(|f| f.timestamp_ms).unwrap_or(end_ms));
    if actual_end <= actual_start {
        return cant_tell_code_faults(
            &rubric,
            "Rolling window duration is zero, so this code rule cannot be measured.",
        );
    }
    let joint_names: Vec<String> = skeleton
        .joint_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let table = DotTable {
        header: DotTableHeader {
            video_id: "live_window".to_string(),
            person_id: "live".to_string(),
            source_fps: 1.0,
            width: 640,
            height: 480,
            duration_ms: actual_end.saturating_sub(actual_start),
            skeleton_id: skeleton,
            joint_names,
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: "live".to_string(),
            pose_model_version: "live".to_string(),
            pose_model_sha256: "0".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames: window_frames,
    };
    let signal = profile_primary_signal(profile)
        .or_else(|| evidence::starter_signal_spec_for(exercise_id))
        .unwrap_or(SignalSpec::TorsoTilt);
    let smoothing_window = profile_smoothing_window(Some(profile));
    let primary_stats = compute_signal_stats_in_range(
        &table,
        &signal,
        actual_start,
        actual_end,
        smoothing_window,
        min_keypoint_score,
    );
    let (primary_min, primary_max) = match &primary_stats {
        Some(stats) => (stats.min, stats.max),
        None => (f32::NAN, f32::NAN),
    };
    let peak_ms = actual_start + (actual_end - actual_start) / 2;
    let segment = RepSegment {
        index: 0,
        start_ms: actual_start,
        peak_ms,
        end_ms: actual_end,
        start_frame: nearest_frame_for_ts(&table.frames, actual_start),
        peak_frame: nearest_frame_for_ts(&table.frames, peak_ms),
        end_frame: nearest_frame_for_ts(&table.frames, actual_end),
        primary_signal: signal.name(),
        primary_min_deg: primary_min,
        primary_max_deg: primary_max,
    };
    let metrics = compute_rep_metrics_for_signal(&table, &segment, &signal, min_keypoint_score);
    let mut signal_stats: BTreeMap<String, SignalStats> = BTreeMap::new();
    if let Some(stats) = primary_stats {
        signal_stats.insert("primary".to_string(), stats);
    }
    for (name, spec) in &profile.signals {
        if let Some(stats) = compute_signal_stats_in_range(
            &table,
            spec,
            actual_start,
            actual_end,
            smoothing_window,
            min_keypoint_score,
        ) {
            signal_stats.insert(name.clone(), stats);
        }
    }
    let segment_profile =
        compute_segment_pose_profile(&table, actual_start, actual_end, min_keypoint_score);
    rubrics::evaluate_code_faults_full(
        &rubric,
        &segment,
        &metrics,
        &signal_stats,
        reference_profile,
        Some(&segment_profile),
    )
}

fn attach_rubric_code_faults(
    output: serde_json::Value,
    faults: Vec<CodeFaultEvaluation>,
) -> serde_json::Value {
    let mut value = output;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "rubric_code_faults".to_string(),
            serde_json::to_value(faults).unwrap_or_else(|_| serde_json::json!([])),
        );
    }
    value
}

#[derive(Debug, Deserialize, Default)]
struct EvaluateTestingVideoRequest {
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    exercise_id: Option<String>,
}

async fn evaluate_testing_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let req: EvaluateTestingVideoRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        EvaluateTestingVideoRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
        }
    };

    let (entry, default_engine, bridge_cfg, min_score, all_videos) = {
        let idx = state.index.read().await;
        let found = idx.testing_videos.iter().find(|v| v.video_id == id).cloned();
        (
            found,
            idx.settings.default_judging_engine.clone(),
            idx.settings.bridge.clone(),
            idx.settings.bridge.min_keypoint_score,
            idx.videos.clone(),
        )
    };
    let Some(entry) = entry else {
        return json_err(StatusCode::NOT_FOUND, format!("testing video not found: {id}"));
    };

    let engine = req
        .engine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_engine.as_str())
        .to_ascii_lowercase();

    let exercise_id_str = req
        .exercise_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(entry.exercise_id.as_str())
        .to_string();
    let baseline_exercise = match validate_evaluation_exercise(&engine, &exercise_id_str) {
        Ok(ex) => ex,
        Err((status, msg)) => return json_err(status, msg),
    };

    let Some(dot_path_str) = entry.dot_table_path.clone() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Dot table not extracted yet for this testing video. Run testing extract first.",
        );
    };
    let dot_path = PathBuf::from(&dot_path_str);
    if !dot_path.is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Dot table file is missing on disk for this testing video. Re-run testing extract.",
        );
    }
    let profile = match load_layered_profile(&state, &exercise_id_str).await {
        Ok(p) => p.map(|(profile, _)| profile),
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load profile '{exercise_id_str}': {e}"),
            );
        }
    };

    let judging = std::sync::Arc::clone(&state.judging);
    let video_id = entry.video_id.clone();
    let exercise_id_for_faults = exercise_id_str.clone();
    let engine_for_faults = engine.clone();
    let needs_reference_profile = profile
        .as_ref()
        .is_some_and(|p| p.faults.iter().any(|f| f.reference_rule.is_some()));
    let reference_profile = if needs_reference_profile {
        let videos_for_refs = all_videos.clone();
        let ex_for_refs = exercise_id_str.clone();
        let profile_for_refs = profile.clone();
        tokio::task::spawn_blocking(move || {
            evidence::compute_reference_pose_profile(
                &videos_for_refs,
                &ex_for_refs,
                None,
                profile_for_refs.as_ref(),
                min_score,
                &RepFinderConfig::default(),
            )
            .ok()
            .flatten()
        })
        .await
        .ok()
        .flatten()
    } else {
        None
    };
    let eval_res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, (StatusCode, String)> {
        let table = read_dot_table(&dot_path)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("failed reading dot table: {e}")))?;
        let total_frames = table.frames.len();
        let window_duration_ms = bridge_cfg.window.duration_ms;
        let mut buffer = BridgeBuffer::new(
            table.header.width,
            table.header.height,
            table.header.skeleton_id,
            table.header.coordinate_space,
            bridge_cfg,
        );

        let mut evaluated_windows: usize = 0;
        let mut not_sure_windows: usize = 0;
        let mut not_sure_reason_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut max_rep_count: u32 = 0;
        let mut quality_scores: Vec<f32> = Vec::new();
        let mut joint_feedback_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut last_phase: Option<String> = None;
        let mut last_evaluation: Option<serde_json::Value> = None;
        let mut last_named_faults: Option<serde_json::Value> = None;

        if engine == "onnx" {
            let mut guard = judging.lock().expect("judging mutex");
            let Some(backend) = guard.as_mut() else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "No trained ONNX judging bundle is loaded. Complete Training or switch engine to 'baseline' first.".to_string(),
                ));
            };
            backend.reset_counters();
            for frame in table.frames.iter().cloned() {
                buffer.push(frame);
                if let Some(window) = buffer.build_latest(None) {
                    let out = backend
                        .evaluate_window(&exercise_id_str, &window)
                        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                    evaluated_windows += 1;
                    max_rep_count = max_rep_count.max(out.rep_count);
                    if !out.not_sure_reasons.is_empty() {
                        not_sure_windows += 1;
                        for r in &out.not_sure_reasons {
                            *not_sure_reason_counts.entry(format!("{r:?}")).or_insert(0) += 1;
                        }
                    } else if let Some(q) = out.quality_score {
                        quality_scores.push(q);
                    }
                    for fb in &out.joint_feedback {
                        *joint_feedback_counts.entry(fb.joint_name.clone()).or_insert(0) += 1;
                    }
                    last_phase = Some(out.phase_label.clone());
                    if !out.named_faults.is_empty() {
                        last_named_faults = serde_json::to_value(&out.named_faults).ok();
                    }
                    last_evaluation = serde_json::to_value(&out).ok();
                }
            }
        } else {
            let exercise = baseline_exercise
                .ok_or_else(|| (StatusCode::BAD_REQUEST, "baseline engine requires a starter exercise".to_string()))?;
            let mut eval = AngleRuleEvaluator::new(exercise);
            for frame in table.frames.iter().cloned() {
                buffer.push(frame);
                if let Some(window) = buffer.build_latest(None) {
                    let out = eval.evaluate_window(&window);
                    evaluated_windows += 1;
                    max_rep_count = max_rep_count.max(out.rep_count);
                    if !out.not_sure_reasons.is_empty() {
                        not_sure_windows += 1;
                        for r in &out.not_sure_reasons {
                            *not_sure_reason_counts.entry(format!("{r:?}")).or_insert(0) += 1;
                        }
                    } else if let Some(q) = out.quality_score {
                        quality_scores.push(q);
                    }
                    for fb in &out.joint_feedback {
                        *joint_feedback_counts.entry(fb.joint_name.clone()).or_insert(0) += 1;
                    }
                    last_phase = Some(out.phase_label.clone());
                    last_evaluation = serde_json::to_value(&out).ok();
                }
            }
        }

        let (avg_quality_score, min_quality_score, max_quality_score) = if quality_scores.is_empty() {
            (None, None, None)
        } else {
            let sum: f32 = quality_scores.iter().copied().sum();
            let min = quality_scores.iter().copied().fold(f32::INFINITY, f32::min);
            let max = quality_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (Some(sum / quality_scores.len() as f32), Some(min), Some(max))
        };
        let last_ts = table.frames.last().map(|f| f.timestamp_ms).unwrap_or(0);
        let rolling_start = last_ts.saturating_sub(window_duration_ms);
        let rubric_code_faults = compute_live_rubric_code_faults(
            profile.as_ref(),
            &exercise_id_for_faults,
            &table.frames,
            rolling_start,
            last_ts,
            table.header.skeleton_id,
            min_score,
            reference_profile.as_ref(),
        );

        let mut summary = serde_json::json!({
            "video_id": video_id,
            "exercise_id": exercise_id_str,
            "engine": engine_for_faults,
            "total_frames": total_frames,
            "evaluated_windows": evaluated_windows,
            "rep_count": max_rep_count,
            "avg_quality_score": avg_quality_score,
            "min_quality_score": min_quality_score,
            "max_quality_score": max_quality_score,
            "not_sure_windows": not_sure_windows,
            "not_sure_reason_counts": not_sure_reason_counts,
            "last_phase": last_phase,
            "joint_feedback_counts": joint_feedback_counts,
            "last_evaluation": last_evaluation,
            "rubric_code_faults": rubric_code_faults,
        });
        if let Some(named) = last_named_faults
            && let Some(obj) = summary.as_object_mut()
        {
            obj.insert("named_faults".to_string(), named);
        }
        Ok(summary)
    })
    .await;

    match eval_res {
        Ok(Ok(summary)) => Json(summary).into_response(),
        Ok(Err((status, msg))) => json_err(status, msg),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn upload_testing_video(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let mut exercise_id = "squat".to_string();
    let mut uploaded_file: Option<(String, Vec<u8>)> = None;
    let mut filename = "upload.mp4".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "exercise_id" => {
                let text = field.text().await.unwrap_or_default();
                if !text.trim().is_empty() {
                    exercise_id = text.trim().to_string();
                }
            }
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.replace(['/', '\\'], "_");
                }
                let data = match field.bytes().await {
                    Ok(b) => b,
                    Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
                };
                uploaded_file = Some((filename.clone(), data.to_vec()));
            }
            _ => {}
        }
    }

    let Some((_, data)) = uploaded_file else {
        return json_err(StatusCode::BAD_REQUEST, "missing file field");
    };
    let filename = safe_media_filename(&filename);
    let maintenance_guard = match acquire_shared_maintenance_guard_for_writer(
        state.catalog_root.clone(),
        "upload_testing_video",
    )
    .await
    {
        Ok(guard) => guard,
        Err(resp) => return resp,
    };
    let ingested = match ingest_blob_bytes(&state.catalog_root, &data) {
        Ok(ingested) => ingested,
        Err(e) => {
            drop(maintenance_guard);
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to store uploaded testing media: {e}"),
            );
        }
    };

    let mut idx = state.index.write().await;
    let video_id = next_testing_video_id(&idx.testing_videos);
    let testing_dir = state.data_dir.join("testing_videos");
    let dst = session_link_path(&testing_dir, &video_id, &filename);
    if let Err(e) = install_session_media_link(&ingested.blob_path, &dst) {
        drop(maintenance_guard);
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to create testing session media link: {e}"),
        );
    }
    let meta = match probe_video(&dst) {
        Ok(m) => m,
        Err(e) => {
            let _ = cleanup_session_media(
                &dst,
                &testing_dir,
                StorageOrigin::ManagedBlobLink,
                Some(&ingested.sha256),
            );
            drop(maintenance_guard);
            return json_err(StatusCode::BAD_REQUEST, format!("invalid video file: {e}"));
        }
    };
    let entry = TestingVideoEntry {
        video_id,
        filename,
        local_path: dst.display().to_string(),
        exercise_id,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        uploaded_at_ms: now_ms(),
        source_sha256: Some(ingested.sha256.clone()),
        storage_origin: StorageOrigin::ManagedBlobLink,
    };
    let entry_id = entry.video_id.clone();
    idx.testing_videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        idx.testing_videos.retain(|v| v.video_id != entry_id);
        let _ = cleanup_session_media(
            &dst,
            &testing_dir,
            StorageOrigin::ManagedBlobLink,
            Some(&ingested.sha256),
        );
        drop(maintenance_guard);
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    drop(maintenance_guard);
    (StatusCode::CREATED, Json(entry)).into_response()
}

async fn delete_testing_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let removed = {
        let mut idx = state.index.write().await;
        let Some(pos) = idx.testing_videos.iter().position(|v| v.video_id == id) else {
            return json_err(StatusCode::NOT_FOUND, format!("testing video not found: {id}"));
        };
        let entry = idx.testing_videos.remove(pos);
        if let Err(e) = idx.save_atomic(&state.index_path) {
            idx.testing_videos.insert(pos, entry);
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        entry
    };

    let testing_root = state.data_dir.join("testing_videos");
    let _ = cleanup_session_media(
        FsPath::new(&removed.local_path),
        &testing_root,
        removed.storage_origin,
        removed.source_sha256.as_deref(),
    );
    if let Some(dot_path) = removed.dot_table_path.as_deref() {
        let _ = fs::remove_file(dot_path);
    }

    Json(serde_json::json!({
        "deleted": id,
    }))
    .into_response()
}

async fn stream_testing_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
    req: axum::http::Request<axum::body::Body>,
) -> Response {
    let local_path = {
        let idx = state.index.read().await;
        idx.testing_videos
            .iter()
            .find(|v| v.video_id == id)
            .map(|v| PathBuf::from(&v.local_path))
    };
    let Some(path) = local_path else {
        return json_err(StatusCode::NOT_FOUND, "testing video not found");
    };
    if !path.exists() {
        return json_err(StatusCode::NOT_FOUND, "testing video file missing on disk");
    }
    use tower_http::services::fs::ServeFileSystemResponseBody;
    let svc = ServeFile::new(path);
    match tower_service_call(svc, req).await {
        Ok(res) => res
            .map(|b: ServeFileSystemResponseBody| axum::body::Body::new(b))
            .into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn get_testing_video_dots(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let dot_path = {
        let idx = state.index.read().await;
        idx.testing_videos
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

struct ExtractionCommitOutcome {
    frames: usize,
    cache_publish_warning: Option<String>,
    cancelled: bool,
    maintenance_guard: Option<crate::maintenance::CatalogMaintenanceGuard>,
}

impl std::fmt::Debug for ExtractionCommitOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractionCommitOutcome")
            .field("frames", &self.frames)
            .field("cache_publish_warning", &self.cache_publish_warning)
            .field("cancelled", &self.cancelled)
            .field("maintenance_guard_held", &self.maintenance_guard.is_some())
            .finish()
    }
}

struct ExtractionCommitPaths<'a> {
    source: &'a FsPath,
    model: &'a FsPath,
    session_dots_out: &'a FsPath,
    catalog_root: &'a FsPath,
}

/// Commits an extracted or cached dot table after provenance re-verification.
///
/// Verification happens before any provenance stamp, session write, cache publication, or
/// index mutation. The session table is written first; shared cache publication is
/// best-effort and returns a warning instead of failing the extraction.
fn commit_extracted_dot_table(
    paths: ExtractionCommitPaths<'_>,
    table: &mut DotTable,
    inputs: &ExtractionFingerprintInputs,
    publish_shared_cache: bool,
    cancel: &JobCancelHandle,
) -> anyhow::Result<ExtractionCommitOutcome> {
    if cancel.is_cancelled() {
        return Ok(ExtractionCommitOutcome {
            frames: 0,
            cache_publish_warning: None,
            cancelled: true,
            maintenance_guard: None,
        });
    }
    verify_expected_source_unchanged(paths.source, inputs)?;
    verify_expected_model_unchanged(paths.model, inputs)?;
    if cancel.is_cancelled() {
        return Ok(ExtractionCommitOutcome {
            frames: 0,
            cache_publish_warning: None,
            cancelled: true,
            maintenance_guard: None,
        });
    }
    stamp_table_provenance(table, inputs)?;
    if cancel.is_cancelled() {
        return Ok(ExtractionCommitOutcome {
            frames: 0,
            cache_publish_warning: None,
            cancelled: true,
            maintenance_guard: None,
        });
    }
    write_dot_table(paths.session_dots_out, table)?;
    let mut cache_publish_warning = None;
    let mut maintenance_guard = None;
    if publish_shared_cache && !cancel.is_cancelled() {
        match crate::maintenance::acquire_catalog_maintenance_shared_lock(
            paths.catalog_root,
            "dot_cache_publish",
            crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
            &|| cancel.is_cancelled(),
        ) {
            Ok(guard) => {
                cache_publish_warning =
                    publish_cached_dot_table_best_effort(paths.catalog_root, inputs, table);
                maintenance_guard = Some(guard);
            }
            Err(err) => {
                cache_publish_warning = Some(format!(
                    "shared dot cache publication skipped because the catalog maintenance shared lock was unavailable: {err}"
                ));
            }
        }
    }
    Ok(ExtractionCommitOutcome {
        frames: table.frames.len(),
        cache_publish_warning,
        cancelled: false,
        maintenance_guard,
    })
}

/// Commits a validated cached table into a session with local identity, never re-publishing
/// the shared cache entry (only an actual newly computed result may publish best-effort).
fn commit_cached_dot_table_for_session(
    cached: &DotTable,
    paths: ExtractionCommitPaths<'_>,
    video_id: &str,
    person_id: &str,
    inputs: &ExtractionFingerprintInputs,
    cancel: &JobCancelHandle,
) -> anyhow::Result<ExtractionCommitOutcome> {
    let mut table = clone_table_for_session(cached, video_id, person_id)?;
    validate_table_provenance(&table, inputs)?;
    commit_extracted_dot_table(paths, &mut table, inputs, false, cancel)
}

type SharedPoseBackend = std::sync::Arc<std::sync::Mutex<OneStageOnnxPoseBackend>>;

struct ExtractionTargetExecution {
    catalog_root: PathBuf,
    inputs: ExtractionFingerprintInputs,
    source_path: PathBuf,
    model_path: PathBuf,
    session_dots_out: PathBuf,
    video_id: String,
    person_id: String,
    model_id: String,
    skeleton_id: SkeletonId,
    input_w: usize,
    input_h: usize,
    output_format: OneStageFormat,
    tracker: motions_core::TrackerConfig,
    cancel: JobCancelHandle,
}

struct ExtractionTargetTaskResult {
    outcome: ExtractionCommitOutcome,
    cache_hit: bool,
    backend: Option<SharedPoseBackend>,
}

impl ExtractionTargetTaskResult {
    fn cancelled(backend: Option<SharedPoseBackend>) -> Self {
        Self {
            outcome: ExtractionCommitOutcome {
                frames: 0,
                cache_publish_warning: None,
                cancelled: true,
                maintenance_guard: None,
            },
            cache_hit: false,
            backend,
        }
    }
}

/// Runs one target's locked cache double-check, compute, and commit inside `spawn_blocking`.
///
/// The optional per-fingerprint OS lock guard is owned here for the whole blocking scope
/// (including ffmpeg/ONNX extraction and cache publication) and drops at return. The guard
/// never spans unrelated targets, and the shared cache is re-checked after acquiring it so
/// a process that waited on another extractor reuses the published result without computing.
fn execute_extraction_target_blocking(
    spec: ExtractionTargetExecution,
    lock_guard: Option<DotCacheLockGuard>,
    backend: Option<SharedPoseBackend>,
) -> anyhow::Result<ExtractionTargetTaskResult> {
    let _lock_guard = lock_guard;
    if spec.cancel.is_cancelled() {
        return Ok(ExtractionTargetTaskResult::cancelled(backend));
    }
    if let Some(cached_table) = lookup_cached_dot_table(&spec.catalog_root, &spec.inputs) {
        let mut table = clone_table_for_session(&cached_table, &spec.video_id, &spec.person_id)?;
        validate_table_provenance(&table, &spec.inputs)?;
        let outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &spec.source_path,
                model: &spec.model_path,
                session_dots_out: &spec.session_dots_out,
                catalog_root: &spec.catalog_root,
            },
            &mut table,
            &spec.inputs,
            false,
            &spec.cancel,
        )?;
        return Ok(ExtractionTargetTaskResult {
            outcome,
            cache_hit: true,
            backend,
        });
    }
    if spec.cancel.is_cancelled() {
        return Ok(ExtractionTargetTaskResult::cancelled(backend));
    }
    let backend = match backend {
        Some(backend) => backend,
        None => {
            let loaded = OneStageOnnxPoseBackend::load(
                &spec.model_path,
                &spec.model_id,
                "1.0.0",
                spec.skeleton_id,
                spec.input_w,
                spec.input_h,
                spec.output_format,
            )?;
            std::sync::Arc::new(std::sync::Mutex::new(loaded))
        }
    };
    if spec.cancel.is_cancelled() {
        return Ok(ExtractionTargetTaskResult::cancelled(Some(backend)));
    }
    let mut table = {
        let mut guard = backend.lock().expect("pose backend mutex");
        let (table, _, _) = extract_dot_table_with_joint_map(
            &spec.source_path,
            &spec.video_id,
            &spec.person_id,
            &mut *guard,
            spec.tracker,
            None,
            spec.inputs.joint_map.as_ref(),
        )?;
        table
    };
    if spec.cancel.is_cancelled() {
        return Ok(ExtractionTargetTaskResult::cancelled(Some(backend)));
    }
    let outcome = commit_extracted_dot_table(
        ExtractionCommitPaths {
            source: &spec.source_path,
            model: &spec.model_path,
            session_dots_out: &spec.session_dots_out,
            catalog_root: &spec.catalog_root,
        },
        &mut table,
        &spec.inputs,
        true,
        &spec.cancel,
    )?;
    Ok(ExtractionTargetTaskResult {
        outcome,
        cache_hit: false,
        backend: Some(backend),
    })
}

enum DotExtractionLockAttempt {
    Acquired(DotCacheLockGuard),
    Unavailable(String),
    Cancelled,
    Failed(String),
}

fn dot_cache_lock_timeout_warning(message: &str) -> String {
    format!(
        "timeout: timed out waiting for shared dot cache lock ({message}); continuing without a fingerprint lock because shared cache publication is race-safe"
    )
}

fn dot_cache_lock_io_warning(err: &anyhow::Error) -> String {
    format!(
        "lock I/O error (not a timeout): {err:#}; continuing without a fingerprint lock because shared cache publication is race-safe"
    )
}

/// Classifies a per-fingerprint lock failure. Timeout and lock-storage I/O
/// failures are nonfatal: extraction proceeds without cross-process
/// single-flight because shared cache publication is race-safe. Cancellation
/// remains a hard stop.
fn classify_dot_cache_lock_error(
    err: DotCacheLockError,
    cancelled: bool,
) -> DotExtractionLockAttempt {
    if cancelled {
        return DotExtractionLockAttempt::Cancelled;
    }
    match err {
        DotCacheLockError::Cancelled(_) => DotExtractionLockAttempt::Cancelled,
        DotCacheLockError::TimedOut(message) => {
            DotExtractionLockAttempt::Unavailable(dot_cache_lock_timeout_warning(&message))
        }
        DotCacheLockError::Io(err) => {
            DotExtractionLockAttempt::Unavailable(dot_cache_lock_io_warning(&err))
        }
    }
}

/// Waits for a per-fingerprint extraction lock without blocking the Tokio runtime.
async fn acquire_dot_extraction_lock_with_timeout(
    catalog_root: PathBuf,
    inputs: ExtractionFingerprintInputs,
    operation: &'static str,
    cancel: JobCancelHandle,
    timeout: std::time::Duration,
) -> DotExtractionLockAttempt {
    let cancel_check = cancel.clone();
    let result = tokio::task::spawn_blocking(move || {
        acquire_dot_cache_lock(
            &catalog_root,
            &inputs,
            operation,
            timeout,
            &|| cancel_check.is_cancelled(),
        )
    })
    .await;
    match result {
        Ok(Ok(guard)) => DotExtractionLockAttempt::Acquired(guard),
        Ok(Err(err)) => classify_dot_cache_lock_error(err, cancel.is_cancelled()),
        Err(join_err) => {
            if cancel.is_cancelled() {
                DotExtractionLockAttempt::Cancelled
            } else {
                DotExtractionLockAttempt::Failed(format!(
                    "dot extraction lock task failed: {join_err}"
                ))
            }
        }
    }
}

/// Waits for a per-fingerprint extraction lock without blocking the Tokio runtime.
async fn acquire_dot_extraction_lock(
    catalog_root: PathBuf,
    inputs: ExtractionFingerprintInputs,
    operation: &'static str,
    cancel: JobCancelHandle,
) -> DotExtractionLockAttempt {
    acquire_dot_extraction_lock_with_timeout(
        catalog_root,
        inputs,
        operation,
        cancel,
        DOT_CACHE_LOCK_WAIT_TIMEOUT,
    )
    .await
}

async fn hash_source_video_for_extraction(
    label: &str,
    local_path: &str,
    stored_sha256: Option<&str>,
) -> std::result::Result<String, (StatusCode, String)> {
    let path = PathBuf::from(local_path);
    let label_owned = label.to_string();
    let path_for_task = path.clone();
    let stored_sha = stored_sha256
        .map(str::trim)
        .filter(|sha| {
            sha.len() == 64 && sha.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
        .map(|sha| sha.to_ascii_lowercase());
    match tokio::task::spawn_blocking(move || {
        if !path_for_task.is_file() {
            return Err(format!(
                "Source video not found for '{label_owned}' ({}). It may have been moved or deleted; restore the file or update the video path.",
                path_for_task.display()
            ));
        }
        if let Some(sha) = stored_sha {
            return Ok(sha);
        }
        sha256_file(&path_for_task).map_err(|e| {
            format!(
                "cannot hash source video for '{label_owned}' ({}): {e}",
                path_for_task.display()
            )
        })
    })
    .await
    {
        Ok(Ok(sha)) => Ok(sha),
        Ok(Err(msg)) => Err((StatusCode::BAD_REQUEST, msg)),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("source video hash task failed: {e}"),
        )),
    }
}

async fn start_testing_extract_job(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let (target, tracker_cfg, active_model): (
        Option<TestingVideoEntry>,
        motions_core::TrackerConfig,
        Option<ModelEntry>,
    ) = {
        let idx = state.index.read().await;
        let vid = idx.testing_videos.iter().find(|v| v.video_id == id).cloned();
        let reg = idx
            .active_pose_model_id
            .as_ref()
            .and_then(|aid| idx.models.iter().find(|m| &m.model_id == aid).cloned());
        (vid, idx.settings.tracker, reg)
    };

    let Some(video) = target else {
        return json_err(StatusCode::NOT_FOUND, format!("testing video not found: {id}"));
    };
    let Some(active) = active_model else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No local ONNX seeing model active. Download or register one in Settings › Seeing Models first.",
        );
    };
    let Some(model_path_str) = active.local_path.clone() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Active seeing model has no local .onnx path.",
        );
    };
    if !FsPath::new(&model_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {model_path_str}"),
        );
    }

    let model_id = active.model_id.clone();
    let skeleton_id = active.skeleton_id;
    let input_size_vec = if active.input_size.len() == 4 {
        active.input_size.clone()
    } else {
        vec![1, 3, 256, 256]
    };
    let (input_h, input_w) = if input_size_vec.len() == 4 && input_size_vec[3] == 3 {
        (input_size_vec[1], input_size_vec[2])
    } else {
        (
            input_size_vec.get(2).copied().unwrap_or(256),
            input_size_vec.get(3).copied().unwrap_or(256),
        )
    };
    let output_format = active.output_format;
    let joint_map_for_extract = active.joint_map.clone();

    let model_hash_path = PathBuf::from(&model_path_str);
    let target_model_sha = match tokio::task::spawn_blocking(move || sha256_file(&model_hash_path)).await
    {
        Ok(Ok(sha)) => sha,
        Ok(Err(e)) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("cannot hash pose model file: {e}"),
            );
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("testing extraction hash task failed: {e}"),
            );
        }
    };
    let source_video_sha256 = match hash_source_video_for_extraction(
        &video.video_id,
        &video.local_path,
        video.source_sha256.as_deref(),
    )
    .await
    {
        Ok(sha) => sha,
        Err((status, msg)) => return json_err(status, msg),
    };
    let inputs = ExtractionFingerprintInputs {
        cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
        source_video_sha256,
        pose_model_id: model_id.clone(),
        pose_model_version: "1.0.0".to_string(),
        pose_model_sha256: target_model_sha,
        detector_model_id: None,
        detector_model_sha256: None,
        skeleton_id,
        decoder: ExtractionDecoderConfig {
            output_format,
            input_width: input_w,
            input_height: input_h,
        },
        joint_map: joint_map_for_extract,
        tracker: tracker_cfg,
    };

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("extract_testing_dots", "extract_testing_dots")
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A testing clip extraction job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let catalog_root = crate::sessions::resolve_catalog_root(&state.data_dir);
    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.08,
                format!("Extracting body dots for testing clip {}...", video.filename),
            )
            .await;

        if cancel.is_cancelled() {
            return;
        }

        let vid_id = video.video_id.clone();
        let vid_name = video.filename.clone();
        let dots_dir = state_bg.data_dir.join("testing_dots");
        let _ = fs::create_dir_all(&dots_dir);
        let dots_out = dots_dir.join(format!("{vid_id}.json"));

        let cached = {
            let root = catalog_root.clone();
            let lookup_inputs = inputs.clone();
            match tokio::task::spawn_blocking(move || {
                lookup_cached_dot_table(&root, &lookup_inputs)
            })
            .await
            {
                Ok(found) => found,
                Err(e) => {
                    state_bg
                        .fail_job(&job_id_bg, format!("dot cache lookup task failed: {e}"))
                        .await;
                    return;
                }
            }
        };

        let mut cache_hit = false;
        let mut cache_publish_warnings: Vec<String> = Vec::new();
        let res: anyhow::Result<ExtractionCommitOutcome> = if let Some(cached_table) = cached {
            cache_hit = true;
            if cancel.is_cancelled() {
                return;
            }
            let dots_out_task = dots_out.clone();
            let vid_id_task = vid_id.clone();
            let inputs_copy = inputs.clone();
            let source_path = PathBuf::from(&video.local_path);
            let model_path = PathBuf::from(&model_path_str);
            let catalog_root_task = catalog_root.clone();
            let cancel_task = cancel.clone();
            match tokio::task::spawn_blocking(move || {
                commit_cached_dot_table_for_session(
                    &cached_table,
                    ExtractionCommitPaths {
                        source: &source_path,
                        model: &model_path,
                        session_dots_out: &dots_out_task,
                        catalog_root: &catalog_root_task,
                    },
                    &vid_id_task,
                    "testing_sandbox",
                    &inputs_copy,
                    &cancel_task,
                )
            })
            .await
            {
                Ok(outcome) => outcome,
                Err(join_err) => Err(anyhow::anyhow!(
                    "testing dot cache commit task failed: {join_err}"
                )),
            }
        } else {
            let lock_guard = match acquire_dot_extraction_lock(
                catalog_root.clone(),
                inputs.clone(),
                "extract_testing_dots",
                cancel.clone(),
            )
            .await
            {
                DotExtractionLockAttempt::Acquired(guard) => Some(guard),
                DotExtractionLockAttempt::Unavailable(warning) => {
                    state_bg
                        .push_job_log(
                            &job_id_bg,
                            JobStatus::Running,
                            0.12,
                            format!(
                                "WARNING: shared dot cache lock unavailable for {vid_id}: {warning}; continuing without cross-process single-flight"
                            ),
                        )
                        .await;
                    None
                }
                DotExtractionLockAttempt::Cancelled => return,
                DotExtractionLockAttempt::Failed(message) => {
                    state_bg.fail_job(&job_id_bg, message).await;
                    return;
                }
            };
            if cancel.is_cancelled() {
                drop(lock_guard);
                return;
            }
            let spec = ExtractionTargetExecution {
                catalog_root: catalog_root.clone(),
                inputs: inputs.clone(),
                source_path: PathBuf::from(&video.local_path),
                model_path: PathBuf::from(&model_path_str),
                session_dots_out: dots_out.clone(),
                video_id: video.video_id.clone(),
                person_id: "testing_sandbox".to_string(),
                model_id: model_id.clone(),
                skeleton_id,
                input_w,
                input_h,
                output_format,
                tracker: tracker_cfg,
                cancel: cancel.clone(),
            };
            match tokio::task::spawn_blocking(move || {
                execute_extraction_target_blocking(spec, lock_guard, None)
            })
            .await
            {
                Ok(Ok(task_result)) => {
                    cache_hit = task_result.cache_hit;
                    Ok(task_result.outcome)
                }
                Ok(Err(err)) => Err(err),
                Err(join_err) => Err(anyhow::anyhow!(
                    "testing dot extraction task failed: {join_err}"
                )),
            }
        };

        match res {
            Ok(mut outcome) => {
                if outcome.cancelled || cancel.is_cancelled() {
                    return;
                }
                let maintenance_guard = outcome.maintenance_guard.take();
                let count = outcome.frames;
                if let Some(warning) = outcome.cache_publish_warning {
                    cache_publish_warnings.push(warning.clone());
                    state_bg
                        .push_job_log(
                            &job_id_bg,
                            JobStatus::Running,
                            0.95,
                            format!("WARNING: shared dot cache publication failed: {warning}"),
                        )
                        .await;
                }
                let dot_str = dots_out.display().to_string();
                let mut idx = state_bg.index.write().await;
                if let Some(v) = idx.testing_videos.iter_mut().find(|v| v.video_id == vid_id) {
                    v.dot_table_path = Some(dot_str);
                }
                let _ = idx.save_atomic(&state_bg.index_path);
                drop(maintenance_guard);
                state_bg
                    .set_job_stats(
                        &job_id_bg,
                        serde_json::json!({
                            "video_id": vid_id,
                            "frames": count,
                            "testing_only": true,
                            "cache_hit": cache_hit,
                            "cache_publish_warnings": cache_publish_warnings.len(),
                        }),
                    )
                    .await;
                let detail = if cache_hit {
                    format!("Reused cached dot table ({count} frames) for testing clip {vid_name}")
                } else {
                    format!("Extracted {count} frames for testing clip {vid_name}")
                };
                state_bg
                    .push_job_log(&job_id_bg, JobStatus::Succeeded, 1.0, detail)
                    .await;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id, "video_id": id })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct UpdateVideoRequest {
    person_id: Option<String>,
    exercise_id: Option<String>,
    split: Option<Split>,
    is_reference: Option<bool>,
    #[serde(default)]
    camera_view: Option<String>,
    #[serde(default)]
    dataset: Option<String>,
    #[serde(default)]
    licence: Option<String>,
    #[serde(default)]
    commercial_ok: Option<bool>,
    #[serde(default)]
    tags: Option<Vec<String>>,
}

async fn update_video(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpdateVideoRequest>,
) -> Response {
    let validated_camera_view = if let Some(cv) = req.camera_view.as_deref() {
        match validate_camera_view_opt(Some(cv)) {
            Ok(v) => Some(v),
            Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
        }
    } else {
        None
    };
    let normalized_tags = if let Some(raw_tags) = req.tags.as_ref() {
        match profiles::normalize_and_validate_tags(raw_tags) {
            Ok(t) => Some(t),
            Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
        }
    } else {
        None
    };
    if let Some(tags) = normalized_tags.as_ref() {
        let effective_exercise = {
            let idx = state.index.read().await;
            let Some(video) = idx.videos.iter().find(|v| v.video_id == id) else {
                return json_err(StatusCode::NOT_FOUND, "video not found");
            };
            req.exercise_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| video.exercise_id.clone())
        };
        match load_layered_profile(&state, &effective_exercise).await {
            Ok(Some((profile, _))) => {
                if let Err(msg) = profiles::validate_tags_against_profile(&profile, tags) {
                    return json_err(StatusCode::BAD_REQUEST, msg);
                }
            }
            Ok(None) => {}
            Err(e) => {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to load profile '{effective_exercise}': {e}"),
                );
            }
        }
    }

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
        if ex.trim().is_empty() {
            return json_err(StatusCode::BAD_REQUEST, "exercise_id cannot be empty");
        }
        video.exercise_id = ex.trim().to_string();
    }
    let mut split_changed = false;
    if let Some(s) = req.split {
        if video.split != s {
            split_changed = true;
        }
        video.split = s;
    }
    if let Some(r) = req.is_reference {
        video.is_reference = r;
    }
    if let Some(cv) = validated_camera_view {
        video.camera_view = cv;
    }
    if let Some(ds) = req.dataset {
        video.dataset = Some(ds.trim().to_string()).filter(|s| !s.is_empty());
    }
    if let Some(lic) = req.licence {
        video.licence = Some(lic.trim().to_string()).filter(|s| !s.is_empty());
    }
    if let Some(ok) = req.commercial_ok {
        video.commercial_ok = Some(ok);
    }
    if let Some(tags) = normalized_tags {
        video.tags = tags;
    }
    let updated = video.clone();
    idx.mark_step_updated("videos");
    if split_changed {
        idx.mark_step_updated("splits");
    }
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(updated).into_response()
}

async fn delete_video(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (dot_path_opt, labels_removed, removed_local_path, removed_origin, removed_source_sha) = {
        let mut idx = state.index.write().await;
        let Some(pos) = idx.videos.iter().position(|v| v.video_id == id) else {
            return json_err(StatusCode::NOT_FOUND, "video not found");
        };
        if idx.test_split_locked && idx.videos[pos].split == Split::Test {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": "The test split is locked. Deleting a test-split video is disabled so test data stays fixed.",
                    "test_split_locked": true,
                })),
            )
                .into_response();
        }
        let removed = idx.videos.remove(pos);
        let before_labels = idx.labels.len();
        idx.labels.retain(|l| l.video_id != id);
        let removed_labels = before_labels - idx.labels.len();
        idx.mark_step_updated("videos");
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        (
            removed.dot_table_path,
            removed_labels,
            removed.local_path,
            removed.storage_origin,
            removed.source_sha256.clone(),
        )
    };

    // Only remove this session's managed link/copy (or a contained legacy upload);
    // external references and shared global media blobs are preserved.
    let videos_root = state.data_dir.join("videos");
    let _ = cleanup_session_media(
        FsPath::new(&removed_local_path),
        &videos_root,
        removed_origin,
        removed_source_sha.as_deref(),
    );

    // Release any active label leases for reps belonging to this video.
    let rep_prefix = format!("{id}_r");
    {
        let mut leases = state.label_leases.write().await;
        leases.retain(|rid, _| !rid.starts_with(&rep_prefix));
    }

    // Best-effort cleanup of extracted dot table (only inside data_dir/dots) and rep task cards.
    let data_dir = state.data_dir.clone();
    let id_clone = id.clone();
    let cards_removed = tokio::task::spawn_blocking(move || -> usize {
        if let Some(dp) = dot_path_opt {
            let dot_p = PathBuf::from(&dp);
            let dots_root = data_dir.join("dots");
            if let (Ok(canon_p), Ok(canon_root)) = (fs::canonicalize(&dot_p), fs::canonicalize(&dots_root))
                && canon_p.starts_with(&canon_root)
            {
                let _ = fs::remove_file(canon_p);
            }
        }
        let tasks_root = data_dir.join("label_tasks");
        let mut removed_cards = 0usize;
        if let Ok(entries) = fs::read_dir(&tasks_root) {
            let prefix = format!("{id_clone}_r");
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && name.starts_with(&prefix)
                    && entry.path().is_dir()
                    && fs::remove_dir_all(entry.path()).is_ok()
                {
                    removed_cards += 1;
                }
            }
        }
        removed_cards
    })
    .await
    .unwrap_or(0);

    Json(serde_json::json!({
        "deleted": id,
        "labels_removed": labels_removed,
        "task_cards_removed": cards_removed,
    }))
    .into_response()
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

async fn get_video_dots_summary(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (video_exists, dot_path, min_score) = {
        let idx = state.index.read().await;
        let vid = idx.videos.iter().find(|v| v.video_id == id);
        (
            vid.is_some(),
            vid.and_then(|v| v.dot_table_path.clone()),
            idx.settings.bridge.min_keypoint_score,
        )
    };
    if !video_exists {
        return json_err(StatusCode::NOT_FOUND, "video not found");
    }
    let Some(p) = dot_path else {
        return json_err(StatusCode::NOT_FOUND, "dot table not extracted yet");
    };
    let path_clone = p.clone();
    let res = tokio::task::spawn_blocking(move || read_dot_table(FsPath::new(&path_clone))).await;
    let table = match res {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let frame_count = table.frames.len();
    let mut frames_with_bbox = 0usize;
    let mut low_conf_frames = 0usize;
    let mut total_score = 0.0f64;
    let mut total_kpts = 0usize;
    let mut min_frame_mean: Option<f64> = None;
    for f in &table.frames {
        if f.person_bbox.is_some() {
            frames_with_bbox += 1;
        }
        if !f.keypoints.is_empty() {
            let sum: f64 = f.keypoints.iter().map(|k| f64::from(k.score)).sum();
            let mean = sum / f.keypoints.len() as f64;
            total_score += sum;
            total_kpts += f.keypoints.len();
            min_frame_mean = Some(min_frame_mean.map_or(mean, |cur| cur.min(mean)));
            if mean < f64::from(min_score) {
                low_conf_frames += 1;
            }
        }
    }
    let mean_keypoint_score = if total_kpts > 0 {
        total_score / total_kpts as f64
    } else {
        0.0
    };
    let low_conf_fraction = if frame_count > 0 {
        low_conf_frames as f64 / frame_count as f64
    } else {
        0.0
    };
    let h = &table.header;
    Json(serde_json::json!({
        "video_id": h.video_id,
        "person_id": h.person_id,
        "dot_table_path": p,
        "pose_model_id": h.pose_model_id,
        "pose_model_version": h.pose_model_version,
        "pose_model_sha256": h.pose_model_sha256,
        "detector_model_id": h.detector_model_id,
        "detector_model_sha256": h.detector_model_sha256,
        "skeleton_id": h.skeleton_id,
        "coordinate_space": h.coordinate_space,
        "width": h.width,
        "height": h.height,
        "source_fps": h.source_fps,
        "duration_ms": h.duration_ms,
        "frame_count": frame_count,
        "frames_with_bbox": frames_with_bbox,
        "mean_keypoint_score": (mean_keypoint_score * 1000.0).round() / 1000.0,
        "min_frame_mean_score": min_frame_mean.map(|v| (v * 1000.0).round() / 1000.0),
        "low_confidence_frame_fraction": (low_conf_fraction * 1000.0).round() / 1000.0,
        "timestamp_start_ms": table.frames.first().map(|f| f.timestamp_ms),
        "timestamp_end_ms": table.frames.last().map(|f| f.timestamp_ms),
    }))
    .into_response()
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
    idx.mark_step_updated("splits");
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
    #[serde(default)]
    person_id: String,
    #[serde(default)]
    exercise_id: String,
    start_ms: u64,
    end_ms: u64,
    quality: String,
    #[serde(default)]
    fault_joints: Vec<String>,
    /// Optional per-fault verdicts (same shape agents submit). When present, these take
    /// precedence over `fault_joints`: they are validated against the exercise rubric,
    /// stored on `label.fault_verdicts`, and `fault_joints` is derived from them.
    #[serde(default)]
    fault_verdicts: Option<Vec<crate::state::FaultVerdict>>,
    #[serde(default)]
    notes: String,
    /// Optional direct-create status (`"proposed"` or `"accepted"`). Omitted defaults
    /// to `accepted` for humans and `proposed` for `agent:*` callers.
    #[serde(default)]
    status: Option<String>,
}

async fn create_label(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<CreateLabelRequest>,
) -> Response {
    if req.video_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "video_id is required");
    }
    if req.end_ms <= req.start_ms {
        return json_err(StatusCode::BAD_REQUEST, "end_ms must be > start_ms");
    }
    if req.quality != "good" && req.quality != "needs_work" {
        return json_err(StatusCode::BAD_REQUEST, "quality must be 'good' or 'needs_work'");
    }
    let actor = headers
        .get("x-motions-actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let is_agent = actor.as_deref().is_some_and(|a| a.starts_with("agent:"));
    let status = match req
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => {
            if is_agent {
                LabelStatus::Proposed
            } else {
                LabelStatus::Accepted
            }
        }
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "proposed" => LabelStatus::Proposed,
            "accepted" => LabelStatus::Accepted,
            "gold" => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    "use label_import_gold for gold labels",
                );
            }
            other => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "invalid status '{other}' (expected 'proposed' or 'accepted'; use label_import_gold for gold labels)"
                    ),
                );
            }
        },
    };
    // Resolve person/exercise from video metadata without holding the index lock across awaits.
    let video_meta = {
        let idx = state.index.read().await;
        idx.videos
            .iter()
            .find(|v| v.video_id == req.video_id)
            .map(|v| (v.person_id.clone(), v.exercise_id.clone()))
    };
    let person_id = if !req.person_id.trim().is_empty() {
        req.person_id.trim().to_string()
    } else if let Some((p, _)) = &video_meta {
        p.clone()
    } else {
        return json_err(StatusCode::BAD_REQUEST, "person_id is required (video_id not found to auto-fill)");
    };
    let exercise_id = if !req.exercise_id.trim().is_empty() {
        req.exercise_id.trim().to_string()
    } else if let Some((_, ex)) = &video_meta {
        ex.clone()
    } else {
        return json_err(StatusCode::BAD_REQUEST, "exercise_id is required (video_id not found to auto-fill)");
    };

    // Rubric-based per-fault verdicts (ADR-034 Phase A). Non-empty `fault_verdicts` require a
    // rubric for `exercise_id`, known non-duplicate `fault_id`s, and no `code`-fault votes from
    // agents. Humans may override any rubric fault. Quality-only labels (no `fault_verdicts`) are
    // allowed for any `exercise_id`, including poses without a rubric.
    let rubric = match labeling::load_rubric_for(&state, &exercise_id).await {
        Ok(r) => r,
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load rubric for '{exercise_id}': {e}"),
            );
        }
    };
    let rubric_version = rubric.as_ref().map(|r| r.rubric_version.clone());
    let mut fault_verdicts: Vec<crate::state::FaultVerdict> = Vec::new();
    if let Some(fvs) = req.fault_verdicts.filter(|v| !v.is_empty()) {
        let Some(r) = &rubric else {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "no rubric for exercise '{exercise_id}'; omit fault_verdicts or add rubrics/{exercise_id}.json"
                ),
            );
        };
        let fault_map: BTreeMap<&str, &rubrics::RubricFault> =
            r.faults.iter().map(|f| (f.id.as_str(), f)).collect();
        let mut seen = BTreeSet::new();
        let mut normalized = Vec::with_capacity(fvs.len());
        for mut fv in fvs {
            fv.fault_id = fv.fault_id.trim().to_string();
            if fv.fault_id.is_empty()
                || !fv.confidence.is_finite()
                || !(0.0..=1.0).contains(&fv.confidence)
            {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "invalid fault_verdicts entry: fault_id must be non-empty and confidence in 0..=1 (fault '{}')",
                        fv.fault_id
                    ),
                );
            }
            if !seen.insert(fv.fault_id.clone()) {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("duplicate fault_id '{}' in fault_verdicts", fv.fault_id),
                );
            }
            let Some(rf) = fault_map.get(fv.fault_id.as_str()) else {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "unknown fault_id '{}' for exercise '{}' rubric",
                        fv.fault_id, exercise_id
                    ),
                );
            };
            if is_agent && rf.decided_by == crate::state::FaultDecider::Code {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "fault '{}' is decided by code and cannot be voted on by agents",
                        fv.fault_id
                    ),
                );
            }
            fv.decided_by = rf.decided_by;
            normalized.push(fv);
        }
        fault_verdicts = normalized;
    }
    let fault_joints = if !fault_verdicts.is_empty() {
        labeling::fault_joints_from_verdicts(&fault_verdicts)
    } else {
        req.fault_joints
    };

    let label = RepLabel {
        label_id: format!("lbl_{}", now_ms()),
        video_id: req.video_id,
        person_id,
        exercise_id,
        start_ms: req.start_ms,
        end_ms: req.end_ms,
        quality: req.quality,
        fault_joints,
        notes: req.notes,
        created_at_ms: now_ms(),
        rep_id: None,
        status,
        source: if is_agent { LabelSource::Agent } else { LabelSource::Human },
        rubric_version,
        card_sha256: None,
        fault_verdicts,
        submissions: Vec::new(),
        gold_reference: None,
        resolved_by: is_agent.then_some(actor).flatten(),
        updated_at_ms: Some(now_ms()),
        tags: Vec::new(),
    };
    let mut idx = state.index.write().await;
    idx.labels.push(label.clone());
    idx.mark_step_updated("labels");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(label)).into_response()
}

#[derive(Debug, Default, Deserialize)]
struct LabelTagsRequest {
    #[serde(default)]
    add: Option<Vec<String>>,
    #[serde(default)]
    remove: Option<Vec<String>>,
    #[serde(default)]
    set: Option<Vec<String>>,
}

/// `PATCH /api/labels/{id}/tags` — add, remove, or replace a label's tags only.
/// Rejects mixing `set` with `add`/`remove`; enforces tag grammar and profile `tag_fields`.
async fn update_label_tags(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let req: LabelTagsRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid label tags request body: {e}"),
            );
        }
    };
    let add_raw = req.add.unwrap_or_default();
    let remove_raw = req.remove.unwrap_or_default();
    let set_raw = req.set;
    if set_raw.is_some() && (!add_raw.is_empty() || !remove_raw.is_empty()) {
        return json_err(
            StatusCode::BAD_REQUEST,
            "cannot mix 'set' with 'add' or 'remove' in the same request",
        );
    }
    let set_norm = match set_raw {
        Some(list) => match profiles::normalize_and_validate_tags(&list) {
            Ok(t) => Some(t),
            Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
        },
        None => None,
    };
    let add_norm = match profiles::normalize_and_validate_tags(&add_raw) {
        Ok(t) => t,
        Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
    };
    let remove_norm = match profiles::normalize_and_validate_tags(&remove_raw) {
        Ok(t) => t,
        Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
    };

    let (exercise_id, existing_tags) = {
        let idx = state.index.read().await;
        let Some(label) = idx.labels.iter().find(|l| l.label_id == id) else {
            return json_err(StatusCode::NOT_FOUND, "label not found");
        };
        (label.exercise_id.clone(), label.tags.clone())
    };
    let final_tags = if let Some(set_tags) = set_norm {
        set_tags
    } else {
        let mut cur = existing_tags;
        if !remove_norm.is_empty() {
            cur.retain(|tag| !remove_norm.iter().any(|r| r == tag));
        }
        cur.extend(add_norm);
        match profiles::normalize_and_validate_tags(&cur) {
            Ok(t) => t,
            Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
        }
    };
    match load_layered_profile(&state, &exercise_id).await {
        Ok(Some((profile, _))) => {
            if let Err(msg) = profiles::validate_tags_against_profile(&profile, &final_tags) {
                return json_err(StatusCode::BAD_REQUEST, msg);
            }
        }
        Ok(None) => {}
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load profile '{exercise_id}': {e}"),
            );
        }
    }

    let mut idx = state.index.write().await;
    let Some(label) = idx.labels.iter_mut().find(|l| l.label_id == id) else {
        return json_err(StatusCode::NOT_FOUND, "label not found");
    };
    label.tags = final_tags;
    label.updated_at_ms = Some(now_ms());
    let updated = label.clone();
    idx.mark_step_updated("labels");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(updated).into_response()
}

async fn delete_label(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let mut idx = state.index.write().await;
    let before = idx.labels.len();
    idx.labels.retain(|l| l.label_id != id);
    if idx.labels.len() == before {
        return json_err(StatusCode::NOT_FOUND, "label not found");
    }
    idx.mark_step_updated("labels");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({ "deleted": id })).into_response()
}

#[derive(Debug, Deserialize, Default)]
struct SaveMethodRequest {
    #[serde(default)]
    train_py: String,
    #[serde(default)]
    export_py: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    packages: Vec<String>,
}

fn resolve_methods_python(state: &AppState) -> PathBuf {
    let resolved = resolve_training_python(&state.repo_root, &state.data_dir);
    if resolved.is_file() {
        resolved
    } else {
        PathBuf::from("python3")
    }
}

async fn api_list_methods(State(state): State<AppState>) -> Response {
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || crate::methods::list_methods(&data_dir)).await {
        Ok(methods) => Json(serde_json::json!({ "methods": methods })).into_response(),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("method listing task failed: {e}"),
        ),
    }
}

async fn api_get_method(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let data_dir = state.data_dir.clone();
    let res =
        tokio::task::spawn_blocking(move || crate::methods::load_method(&data_dir, &name)).await;
    match res {
        Ok(Ok(Some(detail))) => Json(detail).into_response(),
        Ok(Ok(None)) => json_err(StatusCode::NOT_FOUND, "method not found"),
        Ok(Err(e)) => json_err(StatusCode::BAD_REQUEST, e),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("method load task failed: {e}"),
        ),
    }
}

async fn api_put_method(
    State(state): State<AppState>,
    Path(name): Path<String>,
    headers: axum::http::HeaderMap,
    Json(req): Json<SaveMethodRequest>,
) -> Response {
    let actor = headers
        .get("x-motions-actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("ui")
        .to_string();
    let python_bin = resolve_methods_python(&state);
    let data_dir = state.data_dir.clone();
    let description = req.description.unwrap_or_default();
    let result = tokio::task::spawn_blocking(move || {
        crate::methods::save_method_atomic(
            &data_dir,
            &python_bin,
            &name,
            &req.train_py,
            &req.export_py,
            &description,
            &req.packages,
            &actor,
        )
    })
    .await;
    match result {
        Ok(Ok(metadata)) => Json(serde_json::json!({ "metadata": metadata })).into_response(),
        Ok(Err(e)) => json_err(StatusCode::BAD_REQUEST, e),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("method save task failed: {e}"),
        ),
    }
}

#[derive(Debug, Deserialize, Default)]
struct ListModelsQuery {
    #[serde(default)]
    with_active: bool,
}

async fn list_models(
    State(state): State<AppState>,
    query: Result<Query<ListModelsQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let with_active = query.ok().is_some_and(|q| q.0.with_active);
    let idx = state.index.read().await;
    if with_active {
        Json(serde_json::json!({
            "active_pose_model_id": idx.active_pose_model_id,
            "models": idx.models,
        }))
        .into_response()
    } else {
        Json(idx.models.clone()).into_response()
    }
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
    #[serde(default)]
    input_size: Option<Vec<usize>>,
    #[serde(default)]
    joint_map: Option<BTreeMap<String, usize>>,
    #[serde(default)]
    source_keypoint_count: Option<usize>,
}

fn validate_model_joint_map(
    skeleton_id: SkeletonId,
    joint_map: &BTreeMap<String, usize>,
    source_keypoint_count: Option<usize>,
) -> Result<(), String> {
    let joint_names = skeleton_id.joint_names();
    let bad_keys: Vec<&str> = joint_map
        .keys()
        .map(String::as_str)
        .filter(|k| !joint_names.contains(k))
        .collect();
    if !bad_keys.is_empty() {
        return Err(format!(
            "joint_map contains unknown joint name(s) for skeleton {:?}: {}",
            skeleton_id,
            bad_keys.join(", ")
        ));
    }
    let anchors = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"];
    let missing: Vec<&str> = anchors
        .iter()
        .copied()
        .filter(|a| !joint_map.contains_key(*a))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "joint_map is missing required core bridge anchor joint(s): {}",
            missing.join(", ")
        ));
    }
    if let Some(k) = source_keypoint_count {
        if k == 0 {
            return Err("source_keypoint_count must be >= 1".to_string());
        }
        let bad_indices: Vec<String> = joint_map
            .iter()
            .filter(|(_, idx)| **idx >= k)
            .map(|(joint, idx)| format!("{joint}={idx}"))
            .collect();
        if !bad_indices.is_empty() {
            return Err(format!(
                "joint_map source index out of range for source_keypoint_count {k}: {}",
                bad_indices.join(", ")
            ));
        }
    }
    Ok(())
}

/// True when shared model metadata persistence rejected a conflicting model id/SHA/
/// provenance combination (as opposed to an IO or validation failure).
fn is_shared_model_metadata_conflict(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        let msg = cause.to_string();
        msg.contains("shared model metadata conflict")
            || msg.contains("refusing conflicting shared metadata")
            || msg.contains("is reserved for downloadable seeing model")
    })
}

async fn register_model(
    State(state): State<AppState>,
    Json(req): Json<RegisterModelRequest>,
) -> Response {
    if let Some(sz) = &req.input_size
        && (sz.len() != 4 || sz.contains(&0))
    {
        return json_err(
            StatusCode::BAD_REQUEST,
            "input_size must be a 4-element array of positive integers (e.g. [1, 192, 192, 3] or [1, 3, 256, 256])",
        );
    }
    if let Some(map) = &req.joint_map
        && let Err(msg) = validate_model_joint_map(req.skeleton_id, map, req.source_keypoint_count)
    {
        return json_err(StatusCode::BAD_REQUEST, msg);
    }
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
    let resolved_input_size = match req.input_size {
        Some(sz) => sz,
        None => {
            let p_clone = path.clone();
            tokio::task::spawn_blocking(move || inspect_onnx_input_size(&p_clone))
                .await
                .ok()
                .and_then(std::result::Result::ok)
                .flatten()
                .unwrap_or_else(|| vec![1, 3, 256, 256])
        }
    };
    let shared_models_dir = state.shared_models_dir.clone();
    let source_path = path.clone();
    let sha_for_ingest = actual_sha.clone();
    let blob_path = match tokio::task::spawn_blocking(move || {
        crate::sessions::ingest_shared_model_blob(&shared_models_dir, &source_path, &sha_for_ingest)
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("cannot ingest model into shared registry: {e:#}"),
            );
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("model ingest task failed: {e}"),
            );
        }
    };
    let entry = ModelEntry {
        model_id: req.model_id.clone(),
        name: req.name,
        architecture: "1-stage".into(),
        skeleton_id: req.skeleton_id,
        licence: req.licence,
        commercial_ok: req.commercial_ok,
        status: "registered".into(),
        local_path: Some(blob_path.display().to_string()),
        sha256: Some(actual_sha),
        input_size: resolved_input_size,
        output_format: req.output_format.unwrap_or(OneStageFormat::SimpleKeypoints),
        joint_map: req.joint_map,
        source_keypoint_count: req.source_keypoint_count,
        notes: "Locally registered ONNX pose model (SHA-256 verified).".into(),
    };
    {
        let shared = state.shared_models_dir.clone();
        let meta_entry = entry.clone();
        match tokio::task::spawn_blocking(move || {
            crate::sessions::record_shared_model_metadata(&shared, &meta_entry)
        })
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let status = if is_shared_model_metadata_conflict(&e) {
                    StatusCode::CONFLICT
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return json_err(
                    status,
                    format!("failed to record shared model metadata: {e:#}"),
                );
            }
            Err(e) => {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("shared model metadata task failed: {e}"),
                );
            }
        }
    }
    let mut idx = state.index.write().await;
    idx.models.retain(|m| m.model_id != req.model_id);
    idx.models.push(entry.clone());
    idx.active_pose_model_id = Some(req.model_id);
    idx.mark_step_updated("seeing_model");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(entry)).into_response()
}

#[derive(Debug, Deserialize)]
struct DownloadModelRequest {
    model_id: String,
}

/// Persists shared metadata for a downloaded model and surfaces conflicts clearly.
fn record_downloaded_model_metadata(
    shared_models_dir: &FsPath,
    entry: &ModelEntry,
) -> std::result::Result<(), String> {
    crate::sessions::record_shared_model_metadata(shared_models_dir, entry).map_err(|e| {
        format!(
            "failed to record shared model metadata for '{}': {e:#}",
            entry.model_id
        )
    })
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

    let dl_scope = format!("download_model:{}", spec.model_id);
    let (job_id, scope_guard) = match state.try_create_exclusive_job("download_model", dl_scope).await {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("Model '{}' is already being downloaded (job_id: {active_job_id})", spec.model_id),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let spec_bg = spec.clone();
    let shared_models_dir = state.shared_models_dir.clone();
    let legacy_model_path = state.data_dir.join("models").join(format!("{}.onnx", spec.model_id));

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        // Skip network re-download when the verified shared blob already exists.
        // A verified legacy <data_dir>/models/<model_id>.onnx copy is published once
        // into the shared registry without deleting or moving the legacy file.
        let existing_blob = {
            let shared = shared_models_dir.clone();
            let legacy = legacy_model_path.clone();
            let sha = spec_bg.sha256.clone();
            tokio::task::spawn_blocking(move || {
                crate::sessions::resolve_existing_download_blob(&shared, &legacy, &sha)
            })
            .await
            .ok()
            .flatten()
        };
        if cancel.is_cancelled() {
            return;
        }
        if let Some(blob_path) = existing_blob {
            let entry = ModelEntry {
                model_id: spec_bg.model_id.clone(),
                name: spec_bg.name.clone(),
                architecture: spec_bg.architecture.clone(),
                skeleton_id: spec_bg.skeleton_id,
                licence: spec_bg.licence.clone(),
                commercial_ok: spec_bg.commercial_ok,
                status: "registered".to_string(),
                local_path: Some(blob_path.display().to_string()),
                sha256: Some(spec_bg.sha256.clone()),
                input_size: spec_bg.input_size.clone(),
                output_format: spec_bg.output_format,
                joint_map: None,
                source_keypoint_count: None,
                notes: spec_bg.description.clone(),
            };
            if let Err(e) =
                record_downloaded_model_metadata(&state_bg.shared_models_dir, &entry)
            {
                state_bg.fail_job(&job_id_bg, e).await;
                return;
            }
            {
                let mut idx = state_bg.index.write().await;
                let active_missing = idx.active_pose_model_id.as_ref().is_none_or(|aid| {
                    !idx.models.iter().any(|m| {
                        m.model_id == *aid
                            && m.local_path
                                .as_deref()
                                .is_some_and(|p| FsPath::new(p).is_file())
                    })
                });
                idx.models.retain(|m| m.model_id != spec_bg.model_id);
                idx.models.push(entry);
                if active_missing {
                    idx.active_pose_model_id = Some(spec_bg.model_id.clone());
                    idx.mark_step_updated("seeing_model");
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
                        "Verified existing {} on disk (SHA-256 {}); skipped re-download.",
                        spec_bg.name, spec_bg.sha256
                    ),
                )
                .await;
            return;
        }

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
        let blobs_dir = crate::sessions::shared_model_blobs_dir(&state_bg.shared_models_dir);

        let dl_cancel = cancel.clone();
        let dl_task = tokio::task::spawn_blocking(move || -> anyhow::Result<(String, PathBuf)> {
            if dl_cancel.is_cancelled() {
                anyhow::bail!("cancelled");
            }
            let (temp_path, mut file) =
                crate::sessions::create_unique_temp_file(&blobs_dir, &task_model_id)?;
            let result = (|| -> anyhow::Result<String> {
                let mut resp = ureq::get(&url)
                    .call()
                    .map_err(|e| anyhow::anyhow!("HTTP download failed: {e}"))?;
                let total_len = resp
                    .headers()
                    .get("Content-Length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                let mut reader = resp.body_mut().as_reader();
                let mut hasher = Sha256::new();
                let mut buf = vec![0u8; 64 * 1024];
                let mut downloaded: u64 = 0;
                let mut last_report: u64 = 0;

                loop {
                    if dl_cancel.is_cancelled() {
                        anyhow::bail!("cancelled");
                    }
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
                file.sync_all()?;

                let actual_sha = format!("{:x}", hasher.finalize());
                if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
                    anyhow::bail!(
                        "SHA-256 mismatch for {}: expected {}, got {}",
                        task_model_id,
                        expected_sha,
                        actual_sha
                    );
                }
                Ok(actual_sha)
            })();
            drop(file);
            match result {
                Ok(actual_sha) => Ok((actual_sha, temp_path)),
                Err(e) => {
                    let _ = fs::remove_file(&temp_path);
                    Err(e)
                }
            }
        });

        while let Some((progress, line)) = rx.recv().await {
            state_bg
                .push_job_log(&job_id_bg, JobStatus::Running, progress, line)
                .await;
        }

        match dl_task.await {
            Ok(Ok((actual_sha, temp_path))) if !cancel.is_cancelled() => {
                let publish_res = {
                    let shared = shared_models_dir.clone();
                    let sha = actual_sha.clone();
                    let temp = temp_path.clone();
                    tokio::task::spawn_blocking(move || {
                        crate::sessions::publish_verified_blob(&shared, &sha, &temp)
                    })
                    .await
                };
                let blob_path = match publish_res {
                    Ok(Ok(path)) => path,
                    Ok(Err(e)) => {
                        let _ = fs::remove_file(&temp_path);
                        state_bg
                            .fail_job(
                                &job_id_bg,
                                format!("failed to publish verified model blob: {e:#}"),
                            )
                            .await;
                        return;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&temp_path);
                        state_bg
                            .fail_job(
                                &job_id_bg,
                                format!("model blob publication task failed: {e}"),
                            )
                            .await;
                        return;
                    }
                };
                if cancel.is_cancelled() {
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
                    local_path: Some(blob_path.display().to_string()),
                    sha256: Some(actual_sha.clone()),
                    input_size: spec_bg.input_size.clone(),
                    output_format: spec_bg.output_format,
                    joint_map: None,
                    source_keypoint_count: None,
                    notes: spec_bg.description.clone(),
                };
                if let Err(e) =
                    record_downloaded_model_metadata(&state_bg.shared_models_dir, &entry)
                {
                    state_bg.fail_job(&job_id_bg, e).await;
                    return;
                }
                {
                    let mut idx = state_bg.index.write().await;
                    let active_missing = idx.active_pose_model_id.as_ref().is_none_or(|aid| {
                        !idx.models.iter().any(|m| {
                            m.model_id == *aid
                                && m.local_path
                                    .as_deref()
                                    .is_some_and(|p| FsPath::new(p).is_file())
                        })
                    });
                    idx.models.retain(|m| m.model_id != spec_bg.model_id);
                    idx.models.push(entry);
                    if active_missing {
                        idx.active_pose_model_id = Some(spec_bg.model_id.clone());
                        idx.mark_step_updated("seeing_model");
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
            Ok(Ok((_, temp_path))) => {
                let _ = fs::remove_file(&temp_path);
            }
            Ok(Err(e)) => {
                if !cancel.is_cancelled() {
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                }
            }
            Err(e) => {
                if !cancel.is_cancelled() {
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                }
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
    idx.mark_step_updated("seeing_model");
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(serde_json::json!({
        "active_pose_model_id": req.model_id,
        "model": entry,
    }))
    .into_response()
}

#[derive(Debug, Deserialize, Default)]
struct ListJobsQuery {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    max_logs: Option<usize>,
    #[serde(default)]
    envelope: Option<bool>,
}

async fn list_jobs(
    State(state): State<AppState>,
    query: Result<Query<ListJobsQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(q) = match query {
        Ok(q) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let status_filter = q
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    if let Some(st) = status_filter.as_deref()
        && !matches!(st, "queued" | "running" | "succeeded" | "failed" | "cancelled")
    {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("invalid status filter '{st}' (expected queued, running, succeeded, failed, or cancelled)"),
        );
    }
    let kind_filter = q.kind.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let offset = q.offset.unwrap_or(0);
    let use_envelope = q.envelope.unwrap_or(false) || q.limit.is_some() || q.offset.is_some();

    let mut jobs: Vec<JobRecord> = state
        .jobs
        .read()
        .await
        .values()
        .filter(|j| status_filter.as_deref().is_none_or(|s| j.status.as_str() == s))
        .filter(|j| kind_filter.is_none_or(|k| j.kind == k))
        .cloned()
        .collect();
    // Sort newest-first (created_at_ms desc, then job_id desc for deterministic tie-breaking).
    jobs.sort_by(|a, b| {
        b.created_at_ms
            .cmp(&a.created_at_ms)
            .then_with(|| b.job_id.cmp(&a.job_id))
    });

    let total = jobs.len();
    let page: Vec<JobRecord> = match q.limit {
        Some(lim) => jobs.into_iter().skip(offset).take(lim).collect(),
        None => jobs.into_iter().skip(offset).collect(),
    };
    let has_more = offset.saturating_add(page.len()) < total;

    let items: Vec<serde_json::Value> = page
        .into_iter()
        .map(|mut j| {
            let total_logs = j.logs.len();
            if let Some(max_l) = q.max_logs
                && j.logs.len() > max_l
            {
                let start = j.logs.len() - max_l;
                j.logs = j.logs.split_off(start);
            }
            let mut val = serde_json::to_value(&j).unwrap_or(serde_json::Value::Null);
            if q.max_logs.is_some()
                && let Some(obj) = val.as_object_mut()
            {
                obj.insert("total_logs".to_string(), serde_json::json!(total_logs));
            }
            val
        })
        .collect();

    if use_envelope {
        Json(serde_json::json!({
            "total": total,
            "offset": offset,
            "limit": q.limit,
            "has_more": has_more,
            "jobs": items,
        }))
        .into_response()
    } else {
        Json(items).into_response()
    }
}

async fn get_job(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.jobs.read().await.get(&id).cloned() {
        Some(j) => Json(j).into_response(),
        None => json_err(StatusCode::NOT_FOUND, "job not found"),
    }
}

async fn cancel_job(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.cancel_job(&id).await {
        CancelJobResult::Cancelled(job) => Json(serde_json::json!({
            "cancelled": true,
            "job_id": job.job_id,
            "status": job.status,
            "job": job,
        }))
        .into_response(),
        CancelJobResult::AlreadyFinished(st) => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": format!("Job '{id}' is already finished with status '{}'", st.as_str()),
                "status": st,
            })),
        )
            .into_response(),
        CancelJobResult::NotFound => json_err(StatusCode::NOT_FOUND, "job not found"),
    }
}

#[derive(Debug, Deserialize, Default)]
struct ExtractJobRequest {
    #[serde(default)]
    video_ids: Vec<String>,
    #[serde(default)]
    pose_model_path: Option<String>,
    #[serde(default)]
    pose_model_id: Option<String>,
    #[serde(default)]
    skip_existing: bool,
    #[serde(default)]
    reextract_mismatched: bool,
}

struct PreparedExtractTarget {
    video: VideoEntry,
    inputs: ExtractionFingerprintInputs,
}

async fn start_extract_job(
    State(state): State<AppState>,
    Json(req): Json<ExtractJobRequest>,
) -> Response {
    let requested_pose_model_id = req
        .pose_model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let override_path = req
        .pose_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if requested_pose_model_id.is_some() && override_path.is_some() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "pose_model_id and pose_model_path are mutually exclusive; pass only one",
        );
    }

    let (all_targets, missing_ids, tracker_cfg, active_model, requested_model): (
        Vec<VideoEntry>,
        Vec<String>,
        motions_core::TrackerConfig,
        Option<ModelEntry>,
        Option<ModelEntry>,
    ) = {
        let idx = state.index.read().await;
        let missing: Vec<String> = req
            .video_ids
            .iter()
            .filter(|id| !idx.videos.iter().any(|v| &v.video_id == *id))
            .cloned()
            .collect();
        let list = idx
            .videos
            .iter()
            .filter(|v| req.video_ids.is_empty() || req.video_ids.contains(&v.video_id))
            .cloned()
            .collect();
        let reg = idx.active_pose_model_id.as_ref().and_then(|aid| {
            idx.models.iter().find(|m| &m.model_id == aid).cloned()
        });
        let requested = requested_pose_model_id.as_ref().and_then(|mid| {
            idx.models.iter().find(|m| &m.model_id == mid).cloned()
        });
        (list, missing, idx.settings.tracker, reg, requested)
    };

    if !missing_ids.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Unknown video_id(s) not found in project index: {}",
                missing_ids.join(", ")
            ),
        );
    }
    if all_targets.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No imported videos found to extract. Import a local video first.",
        );
    }
    let using_pose_model_id = requested_pose_model_id.is_some();
    if using_pose_model_id && requested_model.is_none() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Unknown pose_model_id '{}'. Register or register one via models_list first.",
                requested_pose_model_id.as_deref().unwrap_or("")
            ),
        );
    }

    let model_path_opt = if using_pose_model_id {
        requested_model
            .as_ref()
            .and_then(|m| m.local_path.clone())
            .filter(|p| !p.trim().is_empty())
    } else {
        override_path
            .clone()
            .or_else(|| active_model.as_ref().and_then(|m| m.local_path.clone()))
    };
    let Some(model_path_str) = model_path_opt else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No local ONNX seeing model registered. Download one via models_download (e.g. movenet_lightning), register a local Apache-2.0 pose .onnx file via models_register, or register one in Settings first.",
        );
    };
    if !std::path::Path::new(&model_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {model_path_str}. Register a valid local .onnx file via models_register."),
        );
    }

    let using_different_override = !using_pose_model_id
        && override_path.as_deref().is_some_and(|ov| {
            active_model
                .as_ref()
                .and_then(|m| m.local_path.as_deref())
                != Some(ov)
        });

    let model_id = if using_pose_model_id {
        requested_model
            .as_ref()
            .map(|m| m.model_id.clone())
            .unwrap_or_else(|| "registered_pose".to_string())
    } else if using_different_override {
        let stem = FsPath::new(&model_path_str)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("pose_override");
        format!("override:{stem}")
    } else {
        active_model
            .as_ref()
            .map(|m| m.model_id.clone())
            .unwrap_or_else(|| "registered_pose".to_string())
    };
    let skeleton_id = if using_pose_model_id {
        requested_model
            .as_ref()
            .map(|m| m.skeleton_id)
            .unwrap_or(SkeletonId::Coco17)
    } else if using_different_override {
        SkeletonId::Coco17
    } else {
        active_model
            .as_ref()
            .map(|m| m.skeleton_id)
            .unwrap_or(SkeletonId::Coco17)
    };
    let override_detected_size = if using_different_override {
        let p = PathBuf::from(&model_path_str);
        tokio::task::spawn_blocking(move || inspect_onnx_input_size(&p))
            .await
            .ok()
            .and_then(std::result::Result::ok)
            .flatten()
    } else {
        None
    };
    let input_size_vec = if using_pose_model_id {
        requested_model
            .as_ref()
            .map(|m| m.input_size.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![1, 3, 256, 256])
    } else {
        override_detected_size
            .or_else(|| active_model.as_ref().map(|m| m.input_size.clone()))
            .unwrap_or_else(|| vec![1, 3, 256, 256])
    };
    let (input_h, input_w) = if input_size_vec.len() == 4 && input_size_vec[3] == 3 {
        (input_size_vec[1], input_size_vec[2])
    } else {
        (
            input_size_vec.get(2).copied().unwrap_or(256),
            input_size_vec.get(3).copied().unwrap_or(256),
        )
    };
    let output_format = if using_pose_model_id {
        requested_model
            .as_ref()
            .map(|m| m.output_format)
            .unwrap_or(OneStageFormat::SimpleKeypoints)
    } else if using_different_override {
        if input_size_vec.len() == 4 && input_size_vec[3] == 3 {
            OneStageFormat::MoveNet17
        } else {
            OneStageFormat::SimpleKeypoints
        }
    } else {
        active_model
            .as_ref()
            .map(|m| m.output_format)
            .unwrap_or(OneStageFormat::SimpleKeypoints)
    };

    let joint_map_for_extract: Option<BTreeMap<String, usize>> = if using_pose_model_id {
        requested_model.as_ref().and_then(|m| m.joint_map.clone())
    } else if using_different_override {
        None
    } else {
        active_model.as_ref().and_then(|m| m.joint_map.clone())
    };

    let hash_path = PathBuf::from(&model_path_str);
    let target_model_sha = match tokio::task::spawn_blocking(move || sha256_file(&hash_path)).await {
        Ok(Ok(sha)) => sha,
        Ok(Err(e)) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("cannot hash pose model file: {e}"),
            );
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("pose model hash task failed: {e}"),
            );
        }
    };

    let skip_mode = if req.reextract_mismatched {
        Some(ExistingDotMode::ReextractMismatched)
    } else if req.skip_existing {
        Some(ExistingDotMode::SkipExisting)
    } else {
        None
    };
    let build_inputs = |source_video_sha256: String| ExtractionFingerprintInputs {
        cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
        source_video_sha256,
        pose_model_id: model_id.clone(),
        pose_model_version: "1.0.0".to_string(),
        pose_model_sha256: target_model_sha.clone(),
        detector_model_id: None,
        detector_model_sha256: None,
        skeleton_id,
        decoder: ExtractionDecoderConfig {
            output_format,
            input_width: input_w,
            input_height: input_h,
        },
        joint_map: joint_map_for_extract.clone(),
        tracker: tracker_cfg,
    };
    let mut targets: Vec<PreparedExtractTarget> = Vec::with_capacity(all_targets.len());
    let mut skipped_existing = 0usize;
    for video in all_targets {
        let existing = video
            .dot_table_path
            .as_deref()
            .filter(|p| !p.trim().is_empty() && FsPath::new(p).is_file())
            .and_then(|p| read_dot_table(FsPath::new(p)).ok());

        // Preserve the legacy `reextract_mismatched` contract: a valid unprovenanced
        // table with matching pose SHA is skipped without requiring source hashing or
        // ONNX loading, even if the recorded source path moved.
        if req.reextract_mismatched
            && existing
                .as_ref()
                .is_some_and(|table| is_legacy_pose_sha_skip(table, &target_model_sha))
        {
            skipped_existing += 1;
            continue;
        }

        // Decide skips without hashing the current source bytes: provenanced tables
        // validate model/config against their stored source SHA, preserving skip behavior
        // when the source moved or is missing. Only a needed re-extraction hashes (and
        // requires) the current source file.
        if let Some(mode) = skip_mode {
            let decision_inputs = build_inputs(String::new());
            if decide_existing_dot_table_without_source(
                existing.as_ref(),
                &decision_inputs,
                mode,
            ) == ExistingDotDecision::Skip
            {
                skipped_existing += 1;
                continue;
            }
        }

        let source_video_sha256 = match hash_source_video_for_extraction(
            &video.video_id,
            &video.local_path,
            video.source_sha256.as_deref(),
        )
        .await
        {
            Ok(sha) => sha,
            Err((status, msg)) => return json_err(status, msg),
        };
        targets.push(PreparedExtractTarget {
            video,
            inputs: build_inputs(source_video_sha256),
        });
    }

    let (job_id, scope_guard) = match state.try_create_exclusive_job("extract_dots", "extract_dots").await {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A dot extraction job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let catalog_root = crate::sessions::resolve_catalog_root(&state.data_dir);

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        if targets.is_empty() {
            state_bg
                .set_job_stats(
                    &job_id_bg,
                    serde_json::json!({
                        "extracted": 0,
                        "skipped": skipped_existing,
                        "cache_hits": 0,
                    }),
                )
                .await;
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Succeeded,
                    1.0,
                    format!("All requested videos already have dot tables (skipped {skipped_existing})."),
                )
                .await;
            return;
        }
        state_bg
            .push_job_log(&job_id_bg, JobStatus::Running, 0.05, "Starting Rust dot extraction...".into())
            .await;

        let mut backend: Option<std::sync::Arc<std::sync::Mutex<OneStageOnnxPoseBackend>>> = None;
        let total = targets.len();
        let mut extracted_count = 0usize;
        let mut cache_hits = 0usize;
        let mut cache_publish_warnings = 0usize;
        for (i, prepared) in targets.into_iter().enumerate() {
            let PreparedExtractTarget { video, inputs } = prepared;
            if cancel.is_cancelled() {
                state_bg
                    .set_job_stats(
                        &job_id_bg,
                        serde_json::json!({
                            "extracted": extracted_count,
                            "skipped": skipped_existing,
                            "cache_hits": cache_hits,
                            "cache_publish_warnings": cache_publish_warnings,
                            "cancelled": true,
                        }),
                    )
                    .await;
                return;
            }
            let vid_id = video.video_id.clone();
            let vid_name = video.filename.clone();
            let dots_out = state_bg
                .data_dir
                .join("dots")
                .join(format!("{vid_id}.json"));

            let cached = {
                let root = catalog_root.clone();
                let lookup_inputs = inputs.clone();
                match tokio::task::spawn_blocking(move || {
                    lookup_cached_dot_table(&root, &lookup_inputs)
                })
                .await
                {
                    Ok(found) => found,
                    Err(e) => {
                        state_bg
                            .fail_job(&job_id_bg, format!("dot cache lookup task failed: {e}"))
                            .await;
                        return;
                    }
                }
            };

            let mut cache_hit = false;
            let res: anyhow::Result<ExtractionCommitOutcome> = if let Some(cached_table) = cached {
                cache_hit = true;
                if cancel.is_cancelled() {
                    state_bg
                        .set_job_stats(
                            &job_id_bg,
                            serde_json::json!({
                                "extracted": extracted_count,
                                "skipped": skipped_existing,
                                "cache_hits": cache_hits,
                                "cache_publish_warnings": cache_publish_warnings,
                                "cancelled": true,
                            }),
                        )
                        .await;
                    return;
                }
                let vid_id_copy = video.video_id.clone();
                let person_id_copy = video.person_id.clone();
                let dots_out_task = dots_out.clone();
                let inputs_copy = inputs.clone();
                let source_path = PathBuf::from(&video.local_path);
                let model_path = PathBuf::from(&model_path_str);
                let catalog_root_task = catalog_root.clone();
                let cancel_task = cancel.clone();
                match tokio::task::spawn_blocking(move || {
                    commit_cached_dot_table_for_session(
                        &cached_table,
                        ExtractionCommitPaths {
                            source: &source_path,
                            model: &model_path,
                            session_dots_out: &dots_out_task,
                            catalog_root: &catalog_root_task,
                        },
                        &vid_id_copy,
                        &person_id_copy,
                        &inputs_copy,
                        &cancel_task,
                    )
                })
                .await
                {
                    Ok(outcome) => outcome,
                    Err(join_err) => Err(anyhow::anyhow!(
                        "dot cache commit task failed: {join_err}"
                    )),
                }
            } else {
                let lock_guard = match acquire_dot_extraction_lock(
                    catalog_root.clone(),
                    inputs.clone(),
                    "extract_dots",
                    cancel.clone(),
                )
                .await
                {
                    DotExtractionLockAttempt::Acquired(guard) => Some(guard),
                    DotExtractionLockAttempt::Unavailable(warning) => {
                        state_bg
                            .push_job_log(
                                &job_id_bg,
                                JobStatus::Running,
                                i as f32 / total as f32,
                                format!(
                                    "WARNING: shared dot cache lock unavailable for {vid_id}: {warning}; continuing without cross-process single-flight"
                                ),
                            )
                            .await;
                        None
                    }
                    DotExtractionLockAttempt::Cancelled => {
                        state_bg
                            .set_job_stats(
                                &job_id_bg,
                                serde_json::json!({
                                    "extracted": extracted_count,
                                    "skipped": skipped_existing,
                                    "cache_hits": cache_hits,
                                    "cache_publish_warnings": cache_publish_warnings,
                                    "cancelled": true,
                                }),
                            )
                            .await;
                        return;
                    }
                    DotExtractionLockAttempt::Failed(message) => {
                        state_bg
                            .set_job_stats(
                                &job_id_bg,
                                serde_json::json!({
                                    "extracted": extracted_count,
                                    "skipped": skipped_existing,
                                    "cache_hits": cache_hits,
                                    "cache_publish_warnings": cache_publish_warnings,
                                    "failed_video_id": vid_id,
                                }),
                            )
                            .await;
                        state_bg.fail_job(&job_id_bg, message).await;
                        return;
                    }
                };
                if cancel.is_cancelled() {
                    drop(lock_guard);
                    state_bg
                        .set_job_stats(
                            &job_id_bg,
                            serde_json::json!({
                                "extracted": extracted_count,
                                "skipped": skipped_existing,
                                "cache_hits": cache_hits,
                                "cache_publish_warnings": cache_publish_warnings,
                                "cancelled": true,
                            }),
                        )
                        .await;
                    return;
                }
                let spec = ExtractionTargetExecution {
                    catalog_root: catalog_root.clone(),
                    inputs: inputs.clone(),
                    source_path: PathBuf::from(&video.local_path),
                    model_path: PathBuf::from(&model_path_str),
                    session_dots_out: dots_out.clone(),
                    video_id: video.video_id.clone(),
                    person_id: video.person_id.clone(),
                    model_id: model_id.clone(),
                    skeleton_id,
                    input_w,
                    input_h,
                    output_format,
                    tracker: tracker_cfg,
                    cancel: cancel.clone(),
                };
                let backend_slot = backend.take();
                match tokio::task::spawn_blocking(move || {
                    execute_extraction_target_blocking(spec, lock_guard, backend_slot)
                })
                .await
                {
                    Ok(Ok(mut task_result)) => {
                        backend = task_result.backend.take();
                        cache_hit = task_result.cache_hit;
                        Ok(task_result.outcome)
                    }
                    Ok(Err(err)) => Err(err),
                    Err(join_err) => Err(anyhow::anyhow!(
                        "dot extraction task failed: {join_err}"
                    )),
                }
            };

            match res {
                Ok(mut outcome) => {
                    if outcome.cancelled || cancel.is_cancelled() {
                        state_bg
                            .set_job_stats(
                                &job_id_bg,
                                serde_json::json!({
                                    "extracted": extracted_count,
                                    "skipped": skipped_existing,
                                    "cache_hits": cache_hits,
                                    "cache_publish_warnings": cache_publish_warnings,
                                    "cancelled": true,
                                }),
                            )
                            .await;
                        return;
                    }
                    let maintenance_guard = outcome.maintenance_guard.take();
                    let count = outcome.frames;
                    extracted_count += 1;
                    if cache_hit {
                        cache_hits += 1;
                    }
                    if let Some(warning) = outcome.cache_publish_warning {
                        cache_publish_warnings += 1;
                        state_bg
                            .push_job_log(
                                &job_id_bg,
                                JobStatus::Running,
                                (i + 1) as f32 / total as f32,
                                format!(
                                    "WARNING: shared dot cache publication failed for {vid_id}: {warning}"
                                ),
                            )
                            .await;
                    }
                    let dot_str = state_bg
                        .data_dir
                        .join("dots")
                        .join(format!("{vid_id}.json"))
                        .display()
                        .to_string();
                    let mut idx = state_bg.index.write().await;
                    if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == vid_id) {
                        v.dot_table_path = Some(dot_str);
                        v.reps_proposed = false;
                    }
                    idx.mark_step_updated("dots");
                    let _ = idx.save_atomic(&state_bg.index_path);
                    let prog = (i + 1) as f32 / total as f32;
                    let detail = if cache_hit {
                        format!("Reused cached dot table ({count} frames) for {vid_id} ({vid_name})")
                    } else {
                        format!("Extracted {count} frames for {vid_id} ({vid_name})")
                    };
                    state_bg
                        .push_job_log(&job_id_bg, JobStatus::Running, prog, detail)
                        .await;
                    drop(maintenance_guard);
                }
                Err(e) => {
                    state_bg
                        .set_job_stats(
                            &job_id_bg,
                            serde_json::json!({
                                "extracted": extracted_count,
                                "skipped": skipped_existing,
                                "cache_hits": cache_hits,
                                "cache_publish_warnings": cache_publish_warnings,
                                "failed_video_id": vid_id,
                            }),
                        )
                        .await;
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                    return;
                }
            }
        }

        state_bg
            .set_job_stats(
                &job_id_bg,
                serde_json::json!({
                    "extracted": extracted_count,
                    "skipped": skipped_existing,
                    "cache_hits": cache_hits,
                    "cache_publish_warnings": cache_publish_warnings,
                }),
            )
            .await;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                format!(
                    "All dot tables extracted and verified (extracted {extracted_count}, skipped {skipped_existing}, cache hits {cache_hits})."
                ),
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
    video_ids: Vec<String>,
    #[serde(default)]
    keyframes: Option<usize>,
    #[serde(default)]
    overwrite: bool,
    #[serde(default)]
    segmentation: Option<SegmentationSpec>,
    #[serde(default)]
    intervals: Option<BTreeMap<String, Vec<TimeRange>>>,
}

#[derive(Clone)]
struct ResolvedRepsTarget {
    video: VideoEntry,
    segmentation: SegmentationSpec,
    explicit_intervals: Option<Vec<TimeRange>>,
    primary_signal: SignalSpec,
    named_signals: BTreeMap<String, SignalSpec>,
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

    let mut requested_video_ids: Vec<String> = Vec::new();
    if let Some(vid) = req
        .video_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        requested_video_ids.push(vid.to_string());
    }
    for vid in &req.video_ids {
        let trimmed = vid.trim();
        if !trimmed.is_empty() && !requested_video_ids.iter().any(|v| v == trimmed) {
            requested_video_ids.push(trimmed.to_string());
        }
    }

    let (targets, all_videos): (Vec<VideoEntry>, Vec<VideoEntry>) = {
        let idx = state.index.read().await;
        let all = idx.videos.clone();
        if !requested_video_ids.is_empty() {
            let mut picked = Vec::with_capacity(requested_video_ids.len());
            for want in &requested_video_ids {
                let Some(v) = all.iter().find(|v| v.video_id == *want) else {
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
                picked.push(v.clone());
            }
            (picked, all)
        } else {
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
    };

    if targets.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "No videos with dot tables were found. Extract dot tables first with 'motions extract --wait', or pass a video_id that already has dots."
                .to_string(),
        );
    }

    let explicit_map = req.intervals.unwrap_or_default();
    let request_segmentation = req.segmentation;
    let mut resolved_targets: Vec<ResolvedRepsTarget> = Vec::with_capacity(targets.len());
    for video in targets {
        let explicit_intervals = explicit_map.get(&video.video_id).cloned();
        if let Some(ranges) = &explicit_intervals {
            for (idx, range) in ranges.iter().enumerate() {
                if range.end_ms <= range.start_ms {
                    return json_err(
                        StatusCode::BAD_REQUEST,
                        format!(
                            "Invalid interval {idx} for video '{}': end_ms ({}) must be greater than start_ms ({}).",
                            video.video_id, range.end_ms, range.start_ms
                        ),
                    );
                }
            }
        }
        let profile = match load_layered_profile(&state, &video.exercise_id).await {
            Ok(p) => p.map(|(profile, _)| profile),
            Err(e) => {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to load profile '{}': {e}", video.exercise_id),
                );
            }
        };
        let segmentation = if explicit_intervals.is_some() {
            SegmentationSpec::Intervals {}
        } else if let Some(seg) = request_segmentation.clone() {
            seg
        } else if let Some(profile) = profile.as_ref() {
            profile.segmentation.clone()
        } else {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "no segmentation profile for exercise '{}'",
                    video.exercise_id
                ),
            );
        };
        if matches!(segmentation, SegmentationSpec::Intervals {})
            && explicit_intervals.is_none()
        {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "intervals segmentation requires explicit intervals for video '{}'",
                    video.video_id
                ),
            );
        }
        let primary_signal = match &segmentation {
            SegmentationSpec::Cycle { signal, .. }
            | SegmentationSpec::Hold { signal, .. } => signal.clone(),
            SegmentationSpec::Intervals {} => profile
                .as_ref()
                .and_then(profile_primary_signal)
                .or_else(|| evidence::starter_signal_spec_for(&video.exercise_id))
                .unwrap_or(SignalSpec::TorsoTilt),
        };
        let named_signals = profile
            .as_ref()
            .map(|p| p.signals.clone())
            .unwrap_or_default();
        resolved_targets.push(ResolvedRepsTarget {
            video,
            segmentation,
            explicit_intervals,
            primary_signal,
            named_signals,
        });
    }
    let targets = resolved_targets;

    let keyframes = req
        .keyframes
        .unwrap_or(motions_core::DEFAULT_KEYFRAMES)
        .clamp(motions_core::MIN_KEYFRAMES, motions_core::MAX_KEYFRAMES);
    let overwrite = req.overwrite;
    let (job_id, scope_guard) = match state.try_create_exclusive_job("reps", "reps").await {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A rep proposal job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let job_id_resp = job_id.clone();

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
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
        for (i, target) in targets.into_iter().enumerate() {
            if cancel.is_cancelled() {
                state_bg
                    .set_job_stats(
                        &job_id_bg,
                        serde_json::json!({
                            "videos_processed": summaries.len(),
                            "cancelled": true,
                        }),
                    )
                    .await;
                return;
            }
            let video = target.video;
            let vid_id = video.video_id.clone();
            let vid_name = video.filename.clone();
            let b_clone = std::sync::Arc::clone(&builder);
            let all_videos_bg = all_videos.clone();
            let res = tokio::task::spawn_blocking(move || {
                let dot_path = video
                    .dot_table_path
                    .clone()
                    .filter(|p| !p.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("video '{}' has no dot table path", video.video_id))?;
                let table = read_dot_table(FsPath::new(&dot_path))
                    .map_err(|e| anyhow::anyhow!("failed reading dot table for '{}': {e}", video.video_id))?;
                let min_score = motions_core::RepFinderConfig::default().min_keypoint_score;
                let (segments, segment_kind, merged_count) = find_segments_for_spec(
                    &table,
                    &target.segmentation,
                    target.explicit_intervals.as_deref(),
                    min_score,
                )
                .map_err(|e| anyhow::anyhow!(e))?;
                let extra_signal_stats: BTreeMap<String, SignalStats> = if target.named_signals.is_empty() {
                    BTreeMap::new()
                } else {
                    let start_ms = table.frames.first().map(|f| f.timestamp_ms).unwrap_or(0);
                    let end_ms = table.frames.last().map(|f| f.timestamp_ms).unwrap_or(0);
                    let smoothing_window = match &target.segmentation {
                        SegmentationSpec::Cycle { smoothing_window, .. }
                        | SegmentationSpec::Hold { smoothing_window, .. } => (*smoothing_window).max(1),
                        SegmentationSpec::Intervals {} => {
                            motions_core::RepFinderConfig::default().smoothing_window
                        }
                    };
                    target
                        .named_signals
                        .iter()
                        .filter_map(|(name, spec)| {
                            compute_signal_stats_in_range(
                                &table,
                                spec,
                                start_ms,
                                end_ms,
                                smoothing_window,
                                min_score,
                            )
                            .map(|stats| (name.clone(), stats))
                        })
                        .collect()
                };
                let mut guard = b_clone.lock().expect("evidence builder mutex");
                let mut summary = guard.build_for_video_with_segments(
                    &video,
                    &all_videos_bg,
                    &video.exercise_id,
                    &target.primary_signal,
                    segment_kind,
                    &segments,
                    &extra_signal_stats,
                )?;
                if merged_count > 0 {
                    summary.warnings.push(format!(
                        "Merged or dropped {merged_count} overlapping/empty interval(s)."
                    ));
                }
                Ok::<_, anyhow::Error>(summary)
            })
            .await;

            match res {
                Ok(Ok(summary)) => {
                    {
                        let mut idx = state_bg.index.write().await;
                        if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == vid_id)
                            && !v.reps_proposed
                        {
                            v.reps_proposed = true;
                        }
                        idx.mark_step_updated("reps");
                        let _ = idx.save_atomic(&state_bg.index_path);
                    }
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

        state_bg
            .set_job_stats(
                &job_id_bg,
                serde_json::json!({
                    "videos_processed": summaries.len(),
                    "reps_found": total_reps,
                    "cards_built": total_built,
                    "cards_skipped": total_skipped,
                    "warnings": total_warnings,
                }),
            )
            .await;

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
    #[serde(default)]
    exercise_id: Option<String>,
    #[serde(default)]
    split: Option<String>,
    #[serde(default)]
    compact: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    envelope: Option<bool>,
}

async fn list_reps_cards(
    State(state): State<AppState>,
    query: Result<Query<RepsListQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(q) = match query {
        Ok(q) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let split_filter = match q.split.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => match parse_split_filter(raw) {
            Some(s) => Some(s),
            None => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("invalid split filter '{raw}' (expected train, val, or test)"),
                );
            }
        },
        None => None,
    };
    let video_id = q
        .video_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let exercise_filter = q
        .exercise_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let compact = q.compact.unwrap_or(false);
    let offset = q.offset.unwrap_or(0);
    let use_envelope = q.envelope.unwrap_or(false) || q.limit.is_some() || q.offset.is_some();

    let data_dir = state.data_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        evidence::list_task_cards(&data_dir, video_id.as_deref())
    })
    .await;
    let mut cards = match res {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    // `split` filter and returned metadata use each video's current `project_index.json` split,
    // not the build-time snapshot frozen inside on-disk `task.json`.
    {
        let idx = state.index.read().await;
        let video_splits: std::collections::BTreeMap<String, Split> = idx
            .videos
            .iter()
            .map(|v| (v.video_id.clone(), v.split))
            .collect();
        for c in &mut cards {
            evidence::refresh_card_split(c, &video_splits);
        }
    }

    let filtered: Vec<_> = cards
        .into_iter()
        .filter(|c| {
            exercise_filter
                .as_deref()
                .is_none_or(|ex| c.get("exercise_id").and_then(|v| v.as_str()) == Some(ex))
        })
        .filter(|c| {
            split_filter.is_none_or(|s| {
                c.get("split")
                    .and_then(|v| v.as_str())
                    .and_then(parse_split_filter)
                    == Some(s)
            })
        })
        .collect();
    let total = filtered.len();
    let page: Vec<_> = match q.limit {
        Some(lim) => filtered.into_iter().skip(offset).take(lim).collect(),
        None => filtered.into_iter().skip(offset).collect(),
    };
    let has_more = offset.saturating_add(page.len()) < total;

    let items: Vec<serde_json::Value> = page
        .into_iter()
        .map(|mut val| {
            if compact
                && let Some(obj) = val.as_object_mut()
                && let Some(rubric_val) = obj.remove("rubric")
            {
                if let Some(ver) = rubric_val.get("rubric_version").and_then(|v| v.as_str()) {
                    obj.insert("rubric_version".to_string(), serde_json::json!(ver));
                }
                if let Some(cf) = rubric_val.get("code_faults").and_then(|v| v.as_array()) {
                    let yes_ids: Vec<serde_json::Value> = cf
                        .iter()
                        .filter(|f| f.get("verdict").and_then(|v| v.as_str()) == Some("yes"))
                        .filter_map(|f| f.get("fault_id").cloned())
                        .collect();
                    obj.insert("code_faults_yes".to_string(), serde_json::Value::Array(yes_ids));
                }
            }
            val
        })
        .collect();

    if use_envelope {
        Json(serde_json::json!({
            "total": total,
            "offset": offset,
            "limit": q.limit,
            "has_more": has_more,
            "compact": compact,
            "reps": items,
        }))
        .into_response()
    } else {
        Json(items).into_response()
    }
}

#[derive(Debug, Deserialize, Default)]
struct CardFileQuery {
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    quality: Option<u8>,
}

fn transcode_png_to_jpeg(path: &FsPath, quality: u8) -> anyhow::Result<Vec<u8>> {
    // Map quality 1..=100 to ffmpeg mjpeg qscale 31..=2 (quality 85 -> q:v 4).
    let q = quality.clamp(1, 100);
    let qscale = ((100 - u32::from(q)) * 29 / 99 + 2).clamp(2, 31);
    let ffmpeg_bin = find_ffmpeg_binary().unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let mut cmd = std::process::Command::new(ffmpeg_bin);
    motions_inference::configure_hidden_command(&mut cmd);
    let out = cmd
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            &qscale.to_string(),
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    if !out.status.success() || out.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!("ffmpeg JPEG transcode failed: {}", stderr.trim());
    }
    Ok(out.stdout)
}

async fn serve_label_task_file(
    State(state): State<AppState>,
    Path((rep_id, name)): Path<(String, String)>,
    query: Result<Query<CardFileQuery>, axum::extract::rejection::QueryRejection>,
    req: axum::http::Request<axum::body::Body>,
) -> Response {
    let path = match evidence::resolve_card_file(&state.data_dir, &rep_id, &name) {
        Ok(p) => p,
        Err(CardFileError::BadRequest(msg)) => return json_err(StatusCode::BAD_REQUEST, msg),
        Err(CardFileError::NotFound(msg)) => return json_err(StatusCode::NOT_FOUND, msg),
    };
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    if let Some(fmt) = q
        .format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let fmt_lower = fmt.to_ascii_lowercase();
        if fmt_lower == "jpeg" || fmt_lower == "jpg" {
            if !name.ends_with(".png") {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("format=jpeg is only supported for PNG card images (got '{name}')"),
                );
            }
            let quality = q.quality.unwrap_or(85);
            let p_clone = path.clone();
            let res =
                tokio::task::spawn_blocking(move || transcode_png_to_jpeg(&p_clone, quality)).await;
            return match res {
                Ok(Ok(bytes)) => (
                    StatusCode::OK,
                    [(axum::http::header::CONTENT_TYPE, "image/jpeg")],
                    bytes,
                )
                    .into_response(),
                Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            };
        } else if fmt_lower != "png" {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("unsupported image format '{fmt}' (expected png or jpeg)"),
            );
        }
    }
    use tower_http::services::fs::ServeFileSystemResponseBody;
    let svc = ServeFile::new(path);
    match tower_service_call(svc, req).await {
        Ok(res) => res
            .map(|b: ServeFileSystemResponseBody| axum::body::Body::new(b))
            .into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn default_method_name() -> String {
    "builtin".to_string()
}

fn default_train_device_mode() -> String {
    "auto".to_string()
}

#[derive(Debug, Deserialize)]
struct TrainJobRequest {
    epochs: Option<u32>,
    #[serde(default)]
    force_promote: bool,
    #[serde(default)]
    allow_mixed_pose_models: bool,
    #[serde(default = "default_method_name")]
    method: String,
    #[serde(default)]
    config: serde_json::Value,
    #[serde(default)]
    acknowledge_test_reuse: bool,
    #[serde(default = "default_train_device_mode")]
    device: String,
    /// ADR-038 v2: experiment line to train in (default Main `line_0001`).
    #[serde(default)]
    line_id: Option<String>,
    /// ADR-038 v2: lineage strategy (default `from_scratch`).
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    parent_run_ids: Vec<String>,
    #[serde(default)]
    rationale: Option<String>,
}

#[derive(Debug, Clone)]
struct ContributingDotHeader {
    video_id: String,
    filename: String,
    pose_model_id: String,
    pose_model_sha256: String,
    skeleton_id: SkeletonId,
}

/// Reads header provenance for every dot table contributing to training:
/// videos carrying accepted/gold labels plus `is_reference` videos in the train split.
fn collect_contributing_dot_headers(
    index: &ProjectIndex,
) -> Result<Vec<ContributingDotHeader>, String> {
    let mut wanted: BTreeMap<String, &VideoEntry> = BTreeMap::new();
    for label in &index.labels {
        if matches!(label.status, LabelStatus::Accepted | LabelStatus::Gold)
            && let Some(video) = index.videos.iter().find(|v| v.video_id == label.video_id)
        {
            wanted.insert(video.video_id.clone(), video);
        }
    }
    for video in &index.videos {
        if video.split == Split::Train && video.is_reference {
            wanted.insert(video.video_id.clone(), video);
        }
    }
    let mut out = Vec::new();
    for (_id, video) in wanted {
        let Some(dot_path) = video
            .dot_table_path
            .as_deref()
            .filter(|p| !p.trim().is_empty() && FsPath::new(p).is_file())
        else {
            continue;
        };
        #[derive(Deserialize)]
        struct HeaderEnvelope {
            header: DotTableHeader,
        }
        let raw = fs::read_to_string(dot_path).map_err(|e| {
            format!(
                "failed to read dot table header for video '{}' ({}): {e}",
                video.video_id, dot_path
            )
        })?;
        let env: HeaderEnvelope = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "failed to parse dot table header for video '{}' ({}): {e}",
                video.video_id, dot_path
            )
        })?;
        out.push(ContributingDotHeader {
            video_id: video.video_id.clone(),
            filename: video.filename.clone(),
            pose_model_id: env.header.pose_model_id,
            pose_model_sha256: env.header.pose_model_sha256.to_ascii_lowercase(),
            skeleton_id: env.header.skeleton_id,
        });
    }
    Ok(out)
}

struct ParsedBenchmarkSummary {
    selected_model: String,
    metrics: TrainingRunMetrics,
    unique_people: usize,
    labels_used: usize,
    selected_per_tag: Option<serde_json::Value>,
}

fn parse_benchmark_summary(report_path: &FsPath) -> anyhow::Result<ParsedBenchmarkSummary> {
    let raw = fs::read_to_string(report_path)?;
    let report: serde_json::Value = serde_json::from_str(&raw)?;
    let bridge_version = report
        .get("bridge_version")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if bridge_version != motions_core::BRIDGE_VERSION {
        anyhow::bail!(
            "benchmark_report.json bridge_version '{}' does not match required BRIDGE_VERSION '{}'",
            bridge_version,
            motions_core::BRIDGE_VERSION
        );
    }
    let split_summary = report
        .get("split_summary")
        .ok_or_else(|| anyhow::anyhow!("benchmark_report.json missing split_summary"))?;
    if !split_summary.is_object() {
        anyhow::bail!("benchmark_report.json split_summary must be an object");
    }
    if split_summary
        .get("unique_people")
        .and_then(|v| v.as_u64())
        .is_none()
    {
        anyhow::bail!(
            "benchmark_report.json split_summary missing numeric unique_people"
        );
    }
    let selected_model = report
        .get("selected_model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let results = report
        .get("results")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let pick_row = results
        .iter()
        .find(|r| {
            r.get("model").and_then(|v| v.as_str()) == Some(selected_model.as_str())
                && r.get("label_budget")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|b| (b - 1.0).abs() < 1e-6)
        })
        .or_else(|| {
            results
                .iter()
                .find(|r| r.get("model").and_then(|v| v.as_str()) == Some(selected_model.as_str()))
        })
        .or_else(|| results.first());

    let (phase_accuracy, rep_count_mae, quality_f1, fault_f1) = match pick_row {
        Some(r) => (
            r.get("phase_accuracy").and_then(|v| v.as_f64()).unwrap_or(0.0),
            r.get("rep_count_mae").and_then(|v| v.as_f64()).unwrap_or(0.0),
            r.get("quality_f1").and_then(|v| v.as_f64()).unwrap_or(0.0),
            r.get("fault_f1").and_then(|v| v.as_f64()).unwrap_or(0.0),
        ),
        None => (0.0, 0.0, 0.0, 0.0),
    };
    let combined_score = phase_accuracy + quality_f1 + fault_f1;
    let val_combined_score = pick_row
        .and_then(|r| r.get("val_combined_score"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let unique_people = report
        .get("split_summary")
        .and_then(|s| s.get("unique_people"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let labels_used = report
        .get("label_summary")
        .and_then(|s| s.get("used_for_training"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let selected_per_tag = report
        .get("selected_per_tag")
        .filter(|v| !v.is_null())
        .cloned();

    Ok(ParsedBenchmarkSummary {
        selected_model,
        metrics: TrainingRunMetrics {
            phase_accuracy,
            rep_count_mae,
            quality_f1,
            fault_f1,
            combined_score,
            val_combined_score,
        },
        unique_people,
        labels_used,
        selected_per_tag,
    })
}

/// Uniform training argv shared by the built-in `train_and_eval.py` and custom `train.py` methods
/// (ADR-036 item 6): every argument, including `--device <cuda|mps|cpu>`, is passed uniformly.
struct TrainCommandSpec<'a> {
    train_script: &'a FsPath,
    index_path: &'a FsPath,
    out_dir: &'a FsPath,
    rubrics_dir: &'a FsPath,
    profiles_dir: &'a FsPath,
    config_path: &'a FsPath,
    epochs: u32,
    device: &'a str,
    /// ADR-038 v2 lineage flags appended after the uniform core argv
    /// (`--strategy`, `--line-id`, `--session-id`, `--parent-run-dir`).
    extra_args: Vec<String>,
}

fn build_train_command_args(spec: &TrainCommandSpec<'_>) -> Vec<std::ffi::OsString> {
    let mut args = vec![
        spec.train_script.as_os_str().to_os_string(),
        std::ffi::OsString::from("--index-path"),
        spec.index_path.as_os_str().to_os_string(),
        std::ffi::OsString::from("--out-dir"),
        spec.out_dir.as_os_str().to_os_string(),
        std::ffi::OsString::from("--rubrics-dir"),
        spec.rubrics_dir.as_os_str().to_os_string(),
        std::ffi::OsString::from("--profiles-dir"),
        spec.profiles_dir.as_os_str().to_os_string(),
        std::ffi::OsString::from("--config"),
        spec.config_path.as_os_str().to_os_string(),
        std::ffi::OsString::from("--epochs"),
        std::ffi::OsString::from(spec.epochs.to_string()),
        std::ffi::OsString::from("--device"),
        std::ffi::OsString::from(spec.device),
    ];
    args.extend(
        spec.extra_args
            .iter()
            .map(|s| std::ffi::OsString::from(s.as_str())),
    );
    args
}

/// Extra environment for every training child process (Apple Metal fallback for missing ops).
fn build_train_command_env() -> [(&'static str, &'static str); 1] {
    [("PYTORCH_ENABLE_MPS_FALLBACK", "1")]
}

/// Reads `report["device"]` when present and non-empty, otherwise returns `fallback`.
fn report_device_or_fallback(report: &serde_json::Value, fallback: &str) -> String {
    report
        .get("device")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

async fn start_train_job(
    State(state): State<AppState>,
    Json(req): Json<TrainJobRequest>,
) -> Response {
    let method = {
        let trimmed = req.method.trim();
        if trimmed.is_empty() {
            default_method_name()
        } else {
            trimmed.to_string()
        }
    };
    let method_config = match &req.config {
        serde_json::Value::Null => serde_json::json!({}),
        serde_json::Value::Object(_) => req.config.clone(),
        _ => {
            return json_err(
                StatusCode::BAD_REQUEST,
                "config must be a JSON object when provided",
            );
        }
    };

    // ADR-036 item 6: device/accelerator pre-flight runs at the very top, before any
    // side effects (custom-method checks, split checks, job creation, test-split lock).
    let requested_device = req.device.clone();
    let py_repo = state.repo_root.clone();
    let py_data = state.data_dir.clone();
    let (pre_env, python_env_lock) = match tokio::task::spawn_blocking(move || {
        let guard = crate::python_env::acquire_python_env_lock(
            &py_repo,
            &py_data,
            crate::python_env::PythonEnvLockMode::Shared,
            "train_preflight",
            crate::python_env::DEFAULT_PYTHON_ENV_LOCK_TIMEOUT,
            &|| false,
        )
        .map_err(|e| format!("{e:#}"))?;
        let env = crate::python_env::check_accelerator_python_env_under_lock(&py_repo, &py_data);
        Ok::<_, String>((env, guard))
    })
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            return json_err(
                StatusCode::CONFLICT,
                format!("Cannot start training while the Python environment is locked: {e}"),
            );
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Accelerator pre-flight task failed: {e}"),
            );
        }
    };
    let decision = crate::python_env::plan_train_device(&requested_device, &pre_env.accelerator);
    if !decision.ok {
        let mut suggested_tools: Vec<GuardrailSuggestedTool> = Vec::new();
        if let Some(fix_obj) = decision.suggested_fix.as_object()
            && fix_obj.get("action").and_then(serde_json::Value::as_str) == Some("setup_python")
        {
            let mut args = serde_json::Map::new();
            for key in ["cuda", "cuda_channel", "recreate"] {
                if let Some(v) = fix_obj.get(key) {
                    args.insert(key.to_string(), v.clone());
                }
            }
            if let Some(v) = fix_obj.get("allow_downgrade") {
                args.insert("allow_downgrade".to_string(), v.clone());
            }
            args.insert("wait".to_string(), serde_json::json!(false));
            suggested_tools.push(GuardrailSuggestedTool {
                tool: "environment_setup_python".to_string(),
                args: Some(serde_json::Value::Object(args)),
            });
        }
        suggested_tools.push(GuardrailSuggestedTool {
            tool: "server_health".to_string(),
            args: Some(serde_json::json!({ "refresh_accelerator": true })),
        });
        let fix_none = decision
            .suggested_fix
            .as_str()
            .is_some_and(|s| s == "none");
        if fix_none {
            suggested_tools.push(GuardrailSuggestedTool {
                tool: "train_start".to_string(),
                args: Some(serde_json::json!({ "device": "cpu" })),
            });
        }
        let reason_code = decision
            .reason_code
            .clone()
            .unwrap_or_else(|| "accelerator_not_usable".to_string());
        let error_message = decision
            .error_message
            .clone()
            .unwrap_or_else(|| "Training device is not usable".to_string());
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            &reason_code,
            error_message,
            Some(serde_json::json!({
                "requested_device": requested_device,
                "accelerator": pre_env.accelerator.clone(),
                "fix": decision.suggested_fix.clone(),
            })),
            suggested_tools,
        )
        .into_response();
    }
    let resolved_device = decision.device_arg.clone();
    let gpu_warning = decision.gpu_warning.clone();
    let acc_kind = pre_env.accelerator.kind.clone();
    let acc_name = pre_env.accelerator.name.clone();

    if method != "builtin" {
        if !state.is_loopback_bind {
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "custom_method_non_loopback",
                format!(
                    "Custom training method '{method}' cannot run because the server is bound to a non-loopback address. Custom Python methods are only allowed on a loopback-only bind."
                ),
                Some(serde_json::json!({ "method": method })),
                vec![GuardrailSuggestedTool {
                    tool: "train_start".to_string(),
                    args: Some(serde_json::json!({ "method": "builtin" })),
                }],
            )
            .into_response();
        }
        let allow_custom = state.index.read().await.settings.allow_custom_training_methods;
        if !allow_custom {
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "custom_methods_disabled",
                format!(
                    "Custom training methods are disabled (allow_custom_training_methods=false). Enable it in Settings to run trusted local Python method '{method}' on loopback, or use method='builtin'."
                ),
                Some(serde_json::json!({ "method": method })),
                vec![
                    GuardrailSuggestedTool {
                        tool: "settings_set".to_string(),
                        args: Some(serde_json::json!({ "allow_custom_training_methods": true })),
                    },
                    GuardrailSuggestedTool {
                        tool: "train_start".to_string(),
                        args: Some(serde_json::json!({ "method": "builtin" })),
                    },
                ],
            )
            .into_response();
        }
        let method_for_check = method.clone();
        let data_dir_for_check = state.data_dir.clone();
        let python_for_check = resolve_methods_python(&state);
        let check = tokio::task::spawn_blocking(move || -> Result<Option<crate::methods::MethodDetail>, String> {
            let detail = crate::methods::load_method(&data_dir_for_check, &method_for_check)?;
            let Some(detail) = detail else {
                return Ok(None);
            };
            if let Err(missing) =
                crate::methods::check_method_packages(&python_for_check, &detail.metadata.packages)
            {
                return Err(format!(
                    "method '{}' requires Python package(s) not installed in the training environment: {}",
                    method_for_check,
                    missing.join(", ")
                ));
            }
            Ok(Some(detail))
        })
        .await;
        match check {
            Ok(Ok(Some(_))) => {}
            Ok(Ok(None)) => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("Custom training method '{method}' not found. Save it first via PUT /api/methods/{method}."),
                );
            }
            Ok(Err(e)) => return json_err(StatusCode::BAD_REQUEST, e),
            Err(e) => {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("custom method pre-flight task failed: {e}"),
                );
            }
        }
    }

    let (test_budget, latest_run_id) = {
        let idx = state.index.read().await;
        (
            compute_test_budget(&idx),
            idx.runs.last().map(|r| r.run_id.clone()),
        )
    };
    if test_budget.used >= test_budget.limit && !req.acknowledge_test_reuse {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "test_budget_exhausted",
            format!(
                "Locked-test evaluation budget exhausted ({}/{} used for test set {}). Iterate on split='val' via runs_evaluate, or pass acknowledge_test_reuse=true.",
                test_budget.used, test_budget.limit, test_budget.fingerprint
            ),
            Some(serde_json::json!({
                "test_eval_count": test_budget.used,
                "budget": test_budget.limit,
                "test_lock_fingerprint": test_budget.fingerprint,
                "val_hint": "Use runs_evaluate with split='val' to iterate on validation data without consuming the locked-test budget.",
            })),
            vec![
                GuardrailSuggestedTool {
                    tool: "runs_evaluate".to_string(),
                    args: Some(serde_json::json!({
                        "run_id": latest_run_id.unwrap_or_else(|| "<latest>".to_string()),
                        "split": "val"
                    })),
                },
                GuardrailSuggestedTool {
                    tool: "train_start".to_string(),
                    args: Some(serde_json::json!({
                        "method": method,
                        "config": method_config,
                        "acknowledge_test_reuse": true
                    })),
                },
            ],
        )
        .into_response();
    }

    // Rule #4 hard gate: refuse to train if person leakage or missing real data exists.
    let (
        split_health,
        default_epochs,
        bundle_dir,
        has_extracted,
        label_count,
        train_usable_labels,
        test_usable_labels,
        missing_test_exercises,
        active_model,
    ) = {
        let idx = state.index.read().await;
        let dot_video_splits: HashMap<&str, Split> = idx
            .videos
            .iter()
            .filter(|v| {
                v.dot_table_path
                    .as_deref()
                    .is_some_and(|p| std::path::Path::new(p).exists())
            })
            .map(|v| (v.video_id.as_str(), v.split))
            .collect();
        let extracted = !dot_video_splits.is_empty();
        let reg = idx.active_pose_model_id.as_ref().and_then(|aid| {
            idx.models.iter().find(|m| &m.model_id == aid).cloned()
        });
        let mut usable = 0usize;
        let mut train_usable = 0usize;
        let mut test_usable = 0usize;
        let mut per_ex_counts: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        for l in &idx.labels {
            if matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold) {
                usable += 1;
                let entry = per_ex_counts.entry(l.exercise_id.clone()).or_insert((0, 0));
                match dot_video_splits.get(l.video_id.as_str()).copied() {
                    Some(Split::Train) => {
                        train_usable += 1;
                        entry.0 += 1;
                    }
                    Some(Split::Test) => {
                        test_usable += 1;
                        entry.1 += 1;
                    }
                    _ => {}
                }
            }
        }
        let missing_test_exercises: Vec<String> = per_ex_counts
            .into_iter()
            .filter(|(_, (tr, te))| *tr > 0 && *te == 0)
            .map(|(ex, _)| ex)
            .collect();
        (
            idx.split_health(),
            idx.settings.default_train_epochs,
            idx.settings.bundle_dir.clone(),
            extracted,
            usable,
            train_usable,
            test_usable,
            missing_test_exercises,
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
    if train_usable_labels == 0 || test_usable_labels == 0 {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Refusing to start training (test split left unlocked): need at least 1 accepted or gold label on extracted videos in BOTH train and test splits (currently train={train_usable_labels}, test={test_usable_labels})."
            ),
        );
    }
    let Some(pose_model) = active_model else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Register a local ONNX seeing model (via models_download e.g. movenet_lightning, models_register, or Settings) before training and exporting a shipping bundle.",
        );
    };
    let Some(pose_path_str) = pose_model.local_path.clone() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Register a local ONNX seeing model (via models_download e.g. movenet_lightning, models_register, or Settings) before training and exporting a shipping bundle.",
        );
    };
    if !std::path::Path::new(&pose_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {pose_path_str}."),
        );
    }
    let pose_model_id = pose_model.model_id.clone();
    let pose_licence = pose_model.licence.clone();
    let pose_input_csv = pose_model
        .input_size
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let allow_mixed_pose_models = req.allow_mixed_pose_models;
    let contributing_headers = {
        let idx = state.index.read().await;
        match collect_contributing_dot_headers(&idx) {
            Ok(headers) => headers,
            Err(e) => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("failed to read contributing dot table headers: {e}"),
                );
            }
        }
    };
    let external_dots_only = contributing_headers
        .iter()
        .any(|h| h.pose_model_id.trim().starts_with("external:"));
    if !allow_mixed_pose_models && !contributing_headers.is_empty() {
        let mut groups: BTreeMap<String, Vec<&ContributingDotHeader>> = BTreeMap::new();
        for header in &contributing_headers {
            groups
                .entry(header.pose_model_sha256.to_ascii_lowercase())
                .or_default()
                .push(header);
        }
        if groups.len() > 1 {
            let dominant = groups
                .iter()
                .max_by(|(sha_a, list_a), (sha_b, list_b)| {
                    list_a.len().cmp(&list_b.len()).then_with(|| sha_b.cmp(sha_a))
                })
                .map(|(sha, list)| (sha.clone(), list.clone()))
                .expect("non-empty groups");
            let dominant_sha = dominant.0;
            let dominant_model_id = dominant
                .1
                .iter()
                .find(|h| !h.pose_model_id.trim().is_empty())
                .map(|h| h.pose_model_id.clone())
                .unwrap_or_else(|| pose_model_id.clone());
            let groups_json: Vec<serde_json::Value> = groups
                .iter()
                .map(|(sha, list)| {
                    let video_ids: Vec<&str> = list
                        .iter()
                        .take(20)
                        .map(|h| h.video_id.as_str())
                        .collect();
                    let filenames: Vec<&str> = list
                        .iter()
                        .take(20)
                        .map(|h| h.filename.as_str())
                        .collect();
                    serde_json::json!({
                        "pose_model_sha256": sha,
                        "sha_prefix": sha.chars().take(12).collect::<String>(),
                        "pose_model_id": list.first().map(|h| h.pose_model_id.clone()).unwrap_or_default(),
                        "skeleton_id": list.first().map(|h| h.skeleton_id),
                        "count": list.len(),
                        "video_ids": video_ids,
                        "filenames": filenames,
                        "truncated": list.len() > 20,
                    })
                })
                .collect();
            let details = serde_json::json!({
                "distinct_pose_model_count": groups.len(),
                "total_videos": contributing_headers.len(),
                "dominant_pose_model_sha256": dominant_sha,
                "dominant_pose_model_id": dominant_model_id,
                "groups": groups_json,
            });
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "mixed_pose_models",
                format!(
                    "Training dot tables use {} different seeing models (pose_model_sha256); re-extract mismatched videos with one registered pose_model_id or set allow_mixed_pose_models=true.",
                    groups.len()
                ),
                Some(details),
                vec![GuardrailSuggestedTool {
                    tool: "extract_dots".to_string(),
                    args: Some(serde_json::json!({
                        "pose_model_id": dominant_model_id,
                        "reextract_mismatched": true,
                        "wait": false,
                    })),
                }],
            )
            .into_response();
        }
        let target_sha = pose_model
            .sha256
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| sha256_file(FsPath::new(&pose_path_str)).ok())
            .unwrap_or_default();
        let mismatched: Vec<&ContributingDotHeader> = contributing_headers
            .iter()
            .filter(|h| {
                !h.pose_model_id.trim().starts_with("external:")
                    && !h.pose_model_sha256.eq_ignore_ascii_case(&target_sha)
            })
            .collect();
        if !mismatched.is_empty() {
            let groups_json: Vec<serde_json::Value> = groups
                .iter()
                .map(|(sha, list)| {
                    let video_ids: Vec<&str> = list
                        .iter()
                        .take(20)
                        .map(|h| h.video_id.as_str())
                        .collect();
                    let filenames: Vec<&str> = list
                        .iter()
                        .take(20)
                        .map(|h| h.filename.as_str())
                        .collect();
                    serde_json::json!({
                        "pose_model_sha256": sha,
                        "sha_prefix": sha.chars().take(12).collect::<String>(),
                        "pose_model_id": list.first().map(|h| h.pose_model_id.clone()).unwrap_or_default(),
                        "count": list.len(),
                        "video_ids": video_ids,
                        "filenames": filenames,
                        "truncated": list.len() > 20,
                    })
                })
                .collect();
            let mismatched_video_ids: Vec<&str> = mismatched
                .iter()
                .take(20)
                .map(|h| h.video_id.as_str())
                .collect();
            let mismatched_filenames: Vec<&str> = mismatched
                .iter()
                .take(20)
                .map(|h| h.filename.as_str())
                .collect();
            let details = serde_json::json!({
                "target_pose_model_id": pose_model_id,
                "target_pose_model_sha256": target_sha,
                "total_mismatched": mismatched.len(),
                "mismatched_video_ids": mismatched_video_ids,
                "mismatched_filenames": mismatched_filenames,
                "truncated": mismatched.len() > 20,
                "groups": groups_json,
            });
            return guardrail_error(
                StatusCode::BAD_REQUEST,
                "bundle_pose_model_mismatch",
                format!(
                    "{} contributing dot table(s) were extracted with a different seeing model than the bundled pose model '{}' ({}). Re-extract them with pose_model_id='{}' and reextract_mismatched=true, or set allow_mixed_pose_models=true.",
                    mismatched.len(),
                    pose_model_id,
                    target_sha.chars().take(12).collect::<String>(),
                    pose_model_id
                ),
                Some(details),
                vec![GuardrailSuggestedTool {
                    tool: "extract_dots".to_string(),
                    args: Some(serde_json::json!({
                        "pose_model_id": pose_model_id,
                        "reextract_mismatched": true,
                        "wait": false,
                    })),
                }],
            )
            .into_response();
        }
    }
    // ADR-038 v2 lineage pre-flight: strategy/line/parents/compatibility/
    // untouched-val are all validated BEFORE the exclusive job is created or
    // the test split is locked, so every refusal consumes zero test budget.
    let strategy = match parse_run_strategy(
        req.strategy.as_deref().unwrap_or("from_scratch"),
    ) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if strategy.is_combine_strategy() {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "combine_strategy_on_train",
            format!(
                "Strategy '{}' combines existing parent runs and cannot run via plain training; use runs_combine (POST /api/jobs/combine-runs).",
                strategy.as_str()
            ),
            Some(serde_json::json!({
                "strategy": strategy.as_str(),
                "parent_run_ids": req.parent_run_ids,
            })),
            vec![GuardrailSuggestedTool {
                tool: "runs_combine".to_string(),
                args: Some(serde_json::json!({
                    "strategy": strategy.as_str(),
                    "parent_run_ids": req.parent_run_ids,
                })),
            }],
        )
        .into_response();
    }
    let line_id = req
        .line_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| crate::lines::MAIN_LINE_ID.to_string());
    let lines_store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    if let Err((status, body)) = require_line_exists(&lines_store, &line_id, &state.session_id) {
        return (status, body).into_response();
    }
    let compatibility_report = {
        let idx = state.index.read().await;
        match validate_lineage_guards(&state, &idx, strategy, &req.parent_run_ids) {
            Ok((report, _infos)) => report,
            Err(resp) => return resp,
        }
    };
    let parent_run_dir_for_continue: Option<String> = if strategy
        == crate::lineage::RunStrategy::Continue
    {
        let parent_id = req.parent_run_ids.first().cloned().unwrap_or_default();
        let idx = state.index.read().await;
        idx.runs
            .iter()
            .find(|r| r.run_id == parent_id)
            .map(|r| r.run_dir.clone())
    } else {
        None
    };
    let rationale_text = req
        .rationale
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let resolved_bundle_dir = state.resolve_bundle_dir(&bundle_dir);
    let force_promote = req.force_promote;

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("train_benchmark", "train_benchmark")
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A training job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };

    // Guardrail: freeze test split once a training run passes pre-flight checks and is accepted,
    // and reserve a sequential snapshot run_id under <data_dir>/runs/<run_id>/.
    let runs_root = state.data_dir.join("runs");
    let (run_id, videos_total, train_videos, test_videos, val_videos) = {
        let mut idx = state.index.write().await;
        if !idx.test_split_locked {
            idx.test_split_locked = true;
            if let Err(e) = idx.save_atomic(&state.index_path) {
                drop(scope_guard);
                state.jobs.write().await.remove(&job_id);
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to lock test split before training: {e}"),
                );
            }
        }
        let rid = next_run_id(&idx.runs, &runs_root);
        let total = idx.videos.len();
        let tr = idx.videos.iter().filter(|v| v.split == Split::Train).count();
        let te = idx.videos.iter().filter(|v| v.split == Split::Test).count();
        let va = idx.videos.iter().filter(|v| v.split == Split::Val).count();
        (rid, total, tr, te, va)
    };
    let mut initial_stats = serde_json::Map::new();
    initial_stats.insert("run_id".to_string(), serde_json::json!(run_id));
    initial_stats.insert(
        "device".to_string(),
        serde_json::json!(resolved_device.clone()),
    );
    if let Some(w) = &gpu_warning {
        initial_stats.insert("gpu_warning".to_string(), serde_json::json!(w));
    }
    state
        .set_job_stats(&job_id, serde_json::Value::Object(initial_stats))
        .await;

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let run_id_bg = run_id.clone();
    let method_name_bg = method.clone();
    let method_config_bg = method_config.clone();
    let test_adaptive_reuse = req.acknowledge_test_reuse;
    let test_fingerprint_bg = test_budget.fingerprint.clone();
    let resolved_device_bg = resolved_device.clone();
    let requested_device_bg = requested_device.clone();
    let gpu_warning_bg = gpu_warning.clone();
    let acc_kind_bg = acc_kind.clone();
    let acc_name_bg = acc_name.clone();
    // ADR-038 v2 lineage provenance carried into the background completion path.
    let line_id_bg = line_id.clone();
    let strategy_bg = strategy.as_str().to_string();
    let parent_run_ids_bg = req.parent_run_ids.clone();
    let inherited_epochs_bg = compatibility_report.inherited_epochs_total;
    let inference_cost_bg = serde_json::to_value(&compatibility_report.inference_cost)
        .unwrap_or(serde_json::Value::Null);
    let ancestry_summary_bg = serde_json::json!({
        "strategy": strategy.as_str(),
        "parent_run_ids": compatibility_report.parent_run_ids,
        "common_ancestors": compatibility_report.common_ancestors,
        "inherited_epochs_total": compatibility_report.inherited_epochs_total,
        "inherited_train_person_ids": compatibility_report.inherited_train_person_ids,
        "warnings": compatibility_report.warnings,
    });
    let mut train_extra_args_bg: Vec<String> = vec![
        "--strategy".to_string(),
        strategy.as_str().to_string(),
        "--line-id".to_string(),
        line_id.clone(),
        "--session-id".to_string(),
        state.session_id.clone(),
    ];
    if strategy == crate::lineage::RunStrategy::Continue
        && let Some(parent_dir) = parent_run_dir_for_continue.clone()
    {
        train_extra_args_bg.push("--parent-run-dir".to_string());
        train_extra_args_bg.push(parent_dir);
    }
    let rationale_bg = rationale_text.clone();

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        let _python_env_lock = python_env_lock;
        if let Some(ref w) = gpu_warning_bg {
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Running,
                    0.1,
                    format!("GPU warning: {w}"),
                )
                .await;
        }
        let python = resolve_training_python(&state_bg.repo_root, &state_bg.data_dir);
        let live_artifacts_dir = state_bg.training_artifacts_dir();
        let run_dir = runs_root.join(&run_id_bg);
        let run_artifacts_dir = run_dir.join("artifacts");
        let run_bundle_dir = run_dir.join("bundle");

        let py_status = crate::python_env::inspect_python_env_under_lock(&state_bg.repo_root, &state_bg.data_dir);
        if !py_status.ready {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!(
                        "{} (run `motions setup python`, call `environment_setup_python`, or click Set Up Python Env in Settings)",
                        py_status.issue.unwrap_or_else(|| format!(
                            "Python training environment not ready at {}",
                            python.display()
                        ))
                    ),
                )
                .await;
            return;
        }
        let rubrics_snapshot_dir = run_dir.join("rubrics_snapshot");
        let profiles_snapshot_dir = run_dir.join("profiles_snapshot");
        if let Err(e) = fs::create_dir_all(&run_dir)
            .and_then(|_| fs::create_dir_all(&run_artifacts_dir))
            .and_then(|_| fs::create_dir_all(&run_bundle_dir))
            .and_then(|_| fs::create_dir_all(&rubrics_snapshot_dir))
            .and_then(|_| fs::create_dir_all(&profiles_snapshot_dir))
        {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!("Failed to create snapshot directory {}: {e}", run_dir.display()),
                )
                .await;
            return;
        }
        let method_snapshot_dir = run_dir.join("method_snapshot");
        let method_sha256 = if method_name_bg == "builtin" {
            None
        } else {
            match crate::methods::snapshot_method_to(
                &state_bg.data_dir,
                &method_name_bg,
                &method_snapshot_dir,
            ) {
                Ok(meta) => Some(meta.method_sha256),
                Err(e) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!("Failed to snapshot custom method '{}': {e}", method_name_bg),
                        )
                        .await;
                    return;
                }
            }
        };
        let (train_script, export_script, training_work_dir) = if method_name_bg == "builtin" {
            let runtime_root = match crate::python_env::refresh_runtime_training_files(
                &state_bg.repo_root,
                &state_bg.data_dir,
            ) {
                Ok(root) => root,
                Err(e) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!("Failed to refresh training runtime scripts: {e:#}"),
                        )
                        .await;
                    return;
                }
            };
            (
                runtime_root.join("training").join("train_and_eval.py"),
                runtime_root.join("training").join("export_bundle.py"),
                runtime_root,
            )
        } else {
            (
                method_snapshot_dir.join("train.py"),
                method_snapshot_dir.join("export.py"),
                state_bg.repo_root.clone(),
            )
        };
        let method_config_path = run_dir.join("method_config.json");
        match serde_json::to_vec_pretty(&method_config_bg) {
            Ok(bytes) => {
                if let Err(e) = fs::write(&method_config_path, bytes) {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!(
                                "Failed to write method_config.json at {}: {e}",
                                method_config_path.display()
                            ),
                        )
                        .await;
                    return;
                }
            }
            Err(e) => {
                state_bg
                    .fail_job(&job_id_bg, format!("Failed to serialize method config: {e}"))
                    .await;
                return;
            }
        }

        // Freeze all resolved linked profiles as both plain Rubric JSON (Phase A
        // `training/dataset.py` shape) and full ExerciseProfile JSON before spawning Python.
        let snapshot_data_dir = state_bg.data_dir.clone();
        let snapshot_repo_root = state_bg.repo_root.clone();
        let snapshot_rubrics_dir = rubrics_snapshot_dir.clone();
        let snapshot_profiles_dir = profiles_snapshot_dir.clone();
        let snap_res = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            // Defensive: archive any legacy `<data_dir>/rubrics/*.json` before freezing snapshots so
            // stale pre-`target_joints` files never enter `rubrics_snapshot/`.
            let migration =
                profiles::migrate_legacy_data_rubrics(&snapshot_data_dir, &snapshot_repo_root);
            for w in &migration.warnings {
                eprintln!("warning: legacy rubric migration before snapshot: {w}");
            }
            let (profiles_list, errors) =
                profiles::list_profiles_layered(&snapshot_data_dir, &snapshot_repo_root);
            for (file, err) in errors {
                eprintln!("warning: skipping invalid profile during training snapshot {file}: {err}");
            }
            for (profile, _source) in profiles_list {
                let rubric = profile.to_rubric();
                let rubric_bytes = serde_json::to_vec_pretty(&rubric)?;
                fs::write(
                    snapshot_rubrics_dir.join(format!("{}.json", profile.exercise_id)),
                    rubric_bytes,
                )?;
                let profile_bytes = serde_json::to_vec_pretty(&profile)?;
                fs::write(
                    snapshot_profiles_dir.join(format!("{}.json", profile.exercise_id)),
                    profile_bytes,
                )?;
            }
            Ok(())
        })
        .await;
        match snap_res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Failed to write frozen profile snapshot: {e}"),
                    )
                    .await;
                return;
            }
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Profile snapshot task failed: {e}"),
                    )
                    .await;
                return;
            }
        }

        if val_videos == 0 && method_name_bg == "builtin" {
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Running,
                    0.09,
                    "Protocol P3 note: val has 0 clips (split_val_ratio=0.15 rounds to 0 for exercise groups of <=5 people). Winner will be selected on a person-level internal holdout from train and then refit on 100% of train for export. For a fixed val split instead, run splits_auto with a larger val_ratio before locking test.".to_string(),
                )
                .await;
        }
        if !missing_test_exercises.is_empty() {
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Running,
                    0.09,
                    format!(
                        "Warning: exercise(s) with train labels but 0 accepted/gold test labels: {}. Per-exercise test metrics will be unavailable for them.",
                        missing_test_exercises.join(", ")
                    ),
                )
                .await;
        }
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.1,
                format!("Running 3-way + MAE benchmark for snapshot {run_id_bg}..."),
            )
            .await;

        let mut child = match Command::new(&python)
            .args(build_train_command_args(&TrainCommandSpec {
                train_script: &train_script,
                index_path: &state_bg.index_path,
                out_dir: &run_artifacts_dir,
                rubrics_dir: &rubrics_snapshot_dir,
                profiles_dir: &profiles_snapshot_dir,
                config_path: &method_config_path,
                epochs,
                device: &resolved_device_bg,
                extra_args: train_extra_args_bg.clone(),
            }))
            .envs(build_train_command_env())
            .current_dir(&training_work_dir)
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

        let last_reason_code_json: std::sync::Arc<std::sync::Mutex<Option<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let stderr_handle = child.stderr.take().map(|stderr| {
            let st = state_bg.clone();
            let jid = job_id_bg.clone();
            let reason_slot = last_reason_code_json.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.starts_with('{')
                        && trimmed.contains("\"reason_code\"")
                        && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
                        && let Ok(mut slot) = reason_slot.lock()
                    {
                        *slot = Some(trimmed.to_string());
                    }
                    st.push_job_log(&jid, JobStatus::Running, 0.5, line).await;
                }
            })
        });

        let stdout_handle = child.stdout.take().map(|stdout| {
            let st = state_bg.clone();
            let jid = job_id_bg.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    st.push_job_log(&jid, JobStatus::Running, 0.5, line).await;
                }
            })
        });
        let train_wait = tokio::select! {
            res = child.wait() => Some(res),
            _ = cancel.cancelled() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                None
            }
        };
        if let Some(h) = stdout_handle {
            let _ = h.await;
        }
        if let Some(h) = stderr_handle {
            let _ = h.await;
        }
        let Some(wait_res) = train_wait else {
            let _ = fs::remove_dir_all(&run_dir);
            return;
        };
        match wait_res {
            Ok(s) if s.success() => {}
            Ok(s) => {
                let reason_json = last_reason_code_json
                    .lock()
                    .ok()
                    .and_then(|slot| slot.clone());
                if let Some(ref j) = reason_json
                    && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(j)
                {
                    // Merge reason_code/details into existing job.stats (set_job_stats replaces,
                    // so read-modify-write keeps run_id/device intact).
                    let mut merged = state_bg
                        .jobs
                        .read()
                        .await
                        .get(&job_id_bg)
                        .and_then(|job| job.stats.clone())
                        .and_then(|v| v.as_object().cloned())
                        .unwrap_or_default();
                    if let Some(rc) = parsed.get("reason_code") {
                        merged.insert("reason_code".to_string(), rc.clone());
                    }
                    if let Some(d) = parsed.get("details") {
                        merged.insert("details".to_string(), d.clone());
                    }
                    state_bg
                        .set_job_stats(&job_id_bg, serde_json::Value::Object(merged))
                        .await;
                }
                let detail = reason_json.map(|j| format!(": {j}")).unwrap_or_default();
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(&job_id_bg, format!("train_and_eval.py exited with {s}{detail}"))
                    .await;
                return;
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        }

        if cancel.is_cancelled() {
            let _ = fs::remove_dir_all(&run_dir);
            return;
        }

        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.78,
                format!("Exporting ONNX shipping bundle snapshot for {run_id_bg}..."),
            )
            .await;
        let mut export_cmd = Command::new(&python);
        export_cmd
            .arg(&export_script)
            .arg("--artifacts-dir")
            .arg(&run_artifacts_dir)
            .arg("--bundle-dir")
            .arg(&run_bundle_dir)
            .arg("--pose-model")
            .arg(&pose_path_str)
            .arg("--pose-licence")
            .arg(&pose_licence)
            .arg("--pose-input-size")
            .arg(&pose_input_csv)
            .arg("--rubrics-dir")
            .arg(&rubrics_snapshot_dir)
            .arg("--profiles-dir")
            .arg(&profiles_snapshot_dir)
            .arg("--training-method")
            .arg(&method_name_bg);
        if let Some(sha) = &method_sha256 {
            export_cmd.arg("--method-sha256").arg(sha);
        }
        if test_adaptive_reuse {
            export_cmd.arg("--test-adaptive-reuse");
        }
        let export_child = match export_cmd
            .current_dir(&training_work_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };
        let export_out = tokio::select! {
            res = export_child.wait_with_output() => Some(res),
            _ = cancel.cancelled() => None,
        };
        let Some(export_out) = export_out else {
            let _ = fs::remove_dir_all(&run_dir);
            return;
        };

        match export_out {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                let _ = fs::remove_dir_all(&run_dir);
                let stderr_msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let detail = if stderr_msg.is_empty() {
                    format!("export_bundle.py exited with {}", out.status)
                } else {
                    format!("export_bundle.py failed: {stderr_msg}")
                };
                state_bg.fail_job(&job_id_bg, detail).await;
                return;
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        }

        if method_name_bg != "builtin" {
            let probe_path = run_bundle_dir.join("parity_probe.json");
            if !probe_path.is_file() {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!(
                            "Custom method '{}' export must produce {} (bridge parity probe contract, Protocol P2).",
                            method_name_bg,
                            probe_path.display()
                        ),
                    )
                    .await;
                return;
            }
        }
        let verify_target = run_bundle_dir.clone();
        match tokio::task::spawn_blocking(move || verify_bundle(&verify_target)).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Exported bundle failed verification: {e}"),
                    )
                    .await;
                return;
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(&job_id_bg, format!("Bundle verification task failed: {e}"))
                    .await;
                return;
            }
        }

        let report_path = run_artifacts_dir.join("benchmark_report.json");
        let parsed = match parse_benchmark_summary(&report_path) {
            Ok(p) => p,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Training finished, but parsing benchmark_report.json failed: {e}"),
                    )
                    .await;
                return;
            }
        };
        let actual_device = fs::read(&report_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .map(|report| report_device_or_fallback(&report, &resolved_device_bg))
            .unwrap_or_else(|| resolved_device_bg.clone());

        let git_commit = detect_git_commit(&state_bg.repo_root);
        let live_bundle_exists = resolved_bundle_dir.join("manifest.json").is_file();
        let (decision, prev_champion_id, prev_champion_score) = {
            let idx = state_bg.index.read().await;
            let champ = idx
                .active_run_id
                .as_deref()
                .and_then(|aid| idx.runs.iter().find(|r| r.run_id == aid));
            let mut dec = decide_run_promotion(
                parsed.metrics.combined_score,
                champ,
                live_bundle_exists,
                force_promote,
            );
            if external_dots_only {
                dec.promote = false;
                dec.note = "Blocked promotion: contributing dot tables contain research/offline-only external landmarks (external_dots_not_shippable). Register a matching ONNX seeing model and re-extract dots before shipping.".to_string();
            }
            (
                dec,
                champ.map(|c| c.run_id.clone()),
                champ.map(|c| c.metrics.combined_score),
            )
        };

        let mut loaded_bundle_ver: Option<String> = None;
        if decision.promote {
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Running,
                    0.92,
                    format!("Promoting {run_id_bg} to live bundle ({})...", resolved_bundle_dir.display()),
                )
                .await;
            if let Err(e) = sync_dir_files(&run_bundle_dir, &resolved_bundle_dir) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Snapshot {run_id_bg} exported, but syncing to live bundle failed: {e}"),
                    )
                    .await;
                return;
            }
            if let Err(e) = sync_dir_files(&run_artifacts_dir, &live_artifacts_dir) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Snapshot {run_id_bg} exported, but syncing live benchmark artifacts failed: {e}"),
                    )
                    .await;
                return;
            }
            match state_bg.load_bundle_from(&resolved_bundle_dir) {
                Ok(ver) => loaded_bundle_ver = Some(ver),
                Err(e) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!(
                                "Training and export finished, but loading the promoted bundle failed: {e}"
                            ),
                        )
                        .await;
                    return;
                }
            }
        }

        let entry = TrainingRunEntry {
            run_id: run_id_bg.clone(),
            created_at_ms: now_ms(),
            epochs,
            selected_model: parsed.selected_model.clone(),
            metrics: parsed.metrics.clone(),
            videos_total,
            train_videos,
            test_videos,
            unique_people: parsed.unique_people,
            labels_used: parsed.labels_used,
            pose_model_id: pose_model_id.clone(),
            git_commit: git_commit.clone(),
            run_dir: run_dir.display().to_string(),
            bundle_dir: run_bundle_dir.display().to_string(),
            status: if decision.promote {
                RunPromotionStatus::Promoted
            } else {
                RunPromotionStatus::KeptAsArchive
            },
            promotion_note: decision.note.clone(),
            method: method_name_bg.clone(),
            method_sha256: method_sha256.clone(),
            method_config: Some(method_config_bg.clone()),
            test_adaptive_reuse,
            external_dots_only,
            last_val_metrics: None,
            selected_per_tag: parsed.selected_per_tag.clone(),
            device: Some(actual_device.clone()),
            accelerator: Some(RunAcceleratorInfo {
                kind: acc_kind_bg.clone(),
                name: acc_name_bg.clone(),
            }),
            session_id: Some(state_bg.session_id.clone()),
            line_id: line_id_bg.clone(),
            parent_run_ids: parent_run_ids_bg.clone(),
            strategy: strategy_bg.clone(),
            strategy_config: Some(serde_json::json!({
                "strategy": strategy_bg,
                "parent_run_ids": parent_run_ids_bg,
                "line_id": line_id_bg,
                "session_id": state_bg.session_id,
            })),
            inherited_epochs: Some(inherited_epochs_bg),
            ancestry_summary: Some(ancestry_summary_bg.clone()),
            inference_cost: Some(inference_cost_bg.clone()),
        };

        let run_device_payload = serde_json::json!({
            "run_id": run_id_bg.clone(),
            "device": actual_device.clone(),
            "requested_device": requested_device_bg.clone(),
            "accelerator": {
                "kind": acc_kind_bg.clone(),
                "name": acc_name_bg.clone(),
            },
            "gpu_warning": gpu_warning_bg.clone(),
        });
        match serde_json::to_vec_pretty(&run_device_payload) {
            Ok(bytes) => {
                if let Err(e) = fs::write(run_dir.join("run_device.json"), bytes) {
                    state_bg
                        .push_job_log(
                            &job_id_bg,
                            JobStatus::Running,
                            0.95,
                            format!("Warning: failed to write run_device.json: {e}"),
                        )
                        .await;
                }
            }
            Err(e) => {
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Running,
                        0.95,
                        format!("Warning: failed to serialize run_device.json: {e}"),
                    )
                    .await;
            }
        }

        let test_eval_count_after = {
            let mut idx = state_bg.index.write().await;
            if decision.promote {
                for r in idx.runs.iter_mut() {
                    if r.status == RunPromotionStatus::Promoted {
                        r.status = RunPromotionStatus::Superseded;
                    }
                }
                idx.active_run_id = Some(run_id_bg.clone());
            }
            let next_count = idx
                .test_eval_counts
                .get(&test_fingerprint_bg)
                .copied()
                .unwrap_or(0)
                + 1;
            idx.test_eval_counts
                .insert(test_fingerprint_bg.clone(), next_count);
            idx.runs.push(entry);
            if let Err(e) = idx.save_atomic(&state_bg.index_path) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Run {run_id_bg} completed, but failed to persist project_index.json: {e}"),
                    )
                    .await;
                return;
            }
            next_count
        };

        // ADR-038 v2: advance the owning line's latest-run pointer and record
        // the optional training rationale as an append-only line decision.
        {
            let mut store = crate::lines::load_store(&state_bg.data_dir)
                .ok()
                .flatten()
                .unwrap_or(crate::lines::ExperimentLinesStore {
                    version: 1,
                    lines: Vec::new(),
                });
            if let Err(e) = crate::lines::set_latest_run_id(
                &mut store,
                &line_id_bg,
                &run_id_bg,
            ) {
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Running,
                        0.97,
                        format!(
                            "Warning: failed to update latest_run_id on experiment line '{line_id_bg}': {}",
                            e.error
                        ),
                    )
                    .await;
            } else if let Some(rationale) = rationale_bg.as_deref() {
                let _ = crate::lines::append_decision(
                    &mut store,
                    &line_id_bg,
                    "human",
                    rationale,
                    parent_run_ids_bg.clone(),
                    Some(strategy_bg.clone()),
                );
            }
            if let Err(e) = crate::lines::save_store_atomic(&state_bg.data_dir, &store) {
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Running,
                        0.97,
                        format!("Warning: failed to persist experiment lines: {e:#}"),
                    )
                    .await;
            }
        }

        let mut final_stats = serde_json::json!({
            "run_id": run_id_bg,
            "device": actual_device,
            "promoted": decision.promote,
            "status": if decision.promote { "promoted" } else { "kept_as_archive" },
            "selected_model": parsed.selected_model,
            "combined_score": parsed.metrics.combined_score,
            "phase_accuracy": parsed.metrics.phase_accuracy,
            "rep_count_mae": parsed.metrics.rep_count_mae,
            "quality_f1": parsed.metrics.quality_f1,
            "fault_f1": parsed.metrics.fault_f1,
            "git_commit": git_commit,
            "previous_champion_run_id": prev_champion_id,
            "previous_champion_score": prev_champion_score,
            "bundle_version": loaded_bundle_ver,
            "promotion_note": decision.note,
            "method": method_name_bg,
            "method_sha256": method_sha256,
            "test_adaptive_reuse": test_adaptive_reuse,
            "external_dots_only": external_dots_only,
            "test_eval_count_after": test_eval_count_after,
            "promotion_reason_code": if external_dots_only {
                Some("external_dots_not_shippable")
            } else {
                None
            },
        });
        if let Some(w) = &gpu_warning_bg
            && let Some(obj) = final_stats.as_object_mut()
        {
            obj.insert("gpu_warning".to_string(), serde_json::json!(w));
        }
        state_bg.set_job_stats(&job_id_bg, final_stats).await;

        let final_line = if let Some(ver) = loaded_bundle_ver {
            format!(
                "Run {run_id_bg} complete and promoted to live bundle ({ver}). {}",
                decision.note
            )
        } else {
            format!("Run {run_id_bg} complete (saved as archive). {}", decision.note)
        };
        state_bg
            .push_job_log(&job_id_bg, JobStatus::Succeeded, 1.0, final_line)
            .await;
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id, "run_id": run_id })),
    )
        .into_response()
}

#[derive(Debug, Deserialize, Default)]
struct EvaluateRunRequest {
    run_id: String,
    #[serde(default)]
    split: Option<String>,
    #[serde(default)]
    acknowledge_test_reuse: bool,
}

fn parse_eval_metrics_report(
    report: &serde_json::Value,
    expected_split: &str,
) -> anyhow::Result<TrainingRunMetrics> {
    let report_split = report
        .get("split")
        .and_then(|v| v.as_str())
        .unwrap_or(expected_split);
    if report_split != expected_split {
        anyhow::bail!(
            "eval_report.json split '{}' does not match requested split '{}'",
            report_split,
            expected_split
        );
    }
    if let Some(ver) = report.get("bridge_version").and_then(|v| v.as_str())
        && ver != motions_core::BRIDGE_VERSION
    {
        anyhow::bail!(
            "eval_report.json bridge_version '{}' does not match {}",
            ver,
            motions_core::BRIDGE_VERSION
        );
    }
    let phase_accuracy = report
        .get("phase_accuracy")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("eval_report.json missing numeric phase_accuracy"))?;
    let rep_count_mae = report
        .get("rep_count_mae")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("eval_report.json missing numeric rep_count_mae"))?;
    let quality_f1 = report
        .get("quality_f1")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("eval_report.json missing numeric quality_f1"))?;
    let fault_f1 = report
        .get("fault_f1")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("eval_report.json missing numeric fault_f1"))?;
    let combined_score = report
        .get("combined_score")
        .and_then(|v| v.as_f64())
        .unwrap_or(phase_accuracy + quality_f1 + fault_f1);
    if ![
        phase_accuracy,
        rep_count_mae,
        quality_f1,
        fault_f1,
        combined_score,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        anyhow::bail!("eval_report.json contains non-finite metrics");
    }
    Ok(TrainingRunMetrics {
        phase_accuracy,
        rep_count_mae,
        quality_f1,
        fault_f1,
        combined_score,
        val_combined_score: if expected_split == "val" {
            Some(combined_score as f32)
        } else {
            None
        },
    })
}

async fn start_evaluate_run_job(
    State(state): State<AppState>,
    Json(req): Json<EvaluateRunRequest>,
) -> Response {
    let run_id = req.run_id.trim().to_string();
    if run_id.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "run_id is required");
    }
    let split = req
        .split
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("val")
        .to_ascii_lowercase();
    if split != "val" && split != "test" {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("invalid split '{split}' (expected 'val' or 'test'; 'train' is never allowed for evaluation)"),
        );
    }

    let (run_opt, budget) = {
        let idx = state.index.read().await;
        (
            idx.runs.iter().find(|r| r.run_id == run_id).cloned(),
            compute_test_budget(&idx),
        )
    };
    let Some(run) = run_opt else {
        return json_err(
            StatusCode::NOT_FOUND,
            format!("Training run '{run_id}' not found."),
        );
    };

    if split == "test" && budget.used >= budget.limit && !req.acknowledge_test_reuse {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "test_budget_exhausted",
            format!(
                "Locked-test evaluation budget exhausted ({}/{} used for test set {}). Iterate on split='val' or pass acknowledge_test_reuse=true.",
                budget.used, budget.limit, budget.fingerprint
            ),
            Some(serde_json::json!({
                "test_eval_count": budget.used,
                "budget": budget.limit,
                "test_lock_fingerprint": budget.fingerprint,
                "val_hint": "Run evaluate-run with split='val' to iterate without consuming locked-test budget.",
            })),
            vec![
                GuardrailSuggestedTool {
                    tool: "runs_evaluate".to_string(),
                    args: Some(serde_json::json!({ "run_id": run_id, "split": "val" })),
                },
                GuardrailSuggestedTool {
                    tool: "runs_evaluate".to_string(),
                    args: Some(serde_json::json!({
                        "run_id": run_id,
                        "split": "test",
                        "acknowledge_test_reuse": true
                    })),
                },
            ],
        )
        .into_response();
    }

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("run_eval", "train_benchmark")
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A training or evaluation job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    state
        .set_job_stats(
            &job_id,
            serde_json::json!({ "run_id": run_id, "split": split }),
        )
        .await;

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let run_id_bg = run_id.clone();
    let split_bg = split.clone();
    let fingerprint_bg = budget.fingerprint.clone();
    let run_dir = PathBuf::from(&run.run_dir);
    let bundle_dir = PathBuf::from(&run.bundle_dir);
    let rubrics_dir = run_dir.join("rubrics_snapshot");

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        let python_env_lock = {
            let repo = state_bg.repo_root.clone();
            let data = state_bg.data_dir.clone();
            let lock_cancel = cancel.clone();
            tokio::task::spawn_blocking(move || {
                crate::python_env::acquire_python_env_lock(
                    &repo,
                    &data,
                    crate::python_env::PythonEnvLockMode::Shared,
                    "evaluate_run",
                    crate::python_env::DEFAULT_PYTHON_ENV_LOCK_TIMEOUT,
                    &|| lock_cancel.is_cancelled(),
                )
                .map_err(|e| format!("{e:#}"))
            })
            .await
        };
        let _python_env_lock = match python_env_lock {
            Ok(Ok(guard)) => guard,
            Ok(Err(e)) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Cannot evaluate run while the Python environment is locked: {e}"),
                    )
                    .await;
                return;
            }
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Python environment lock task failed: {e}"),
                    )
                    .await;
                return;
            }
        };
        let python = resolve_training_python(&state_bg.repo_root, &state_bg.data_dir);
        let runtime_root = match crate::python_env::refresh_runtime_training_files(
            &state_bg.repo_root,
            &state_bg.data_dir,
        ) {
            Ok(root) => root,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Failed to refresh training runtime scripts: {e:#}"),
                    )
                    .await;
                return;
            }
        };
        let train_script = runtime_root.join("training").join("train_and_eval.py");
        let py_status =
            crate::python_env::inspect_python_env_under_lock(&state_bg.repo_root, &state_bg.data_dir);
        if !py_status.ready {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!(
                        "{} (run `motions setup python` or call `environment_setup_python`)",
                        py_status.issue.unwrap_or_else(|| format!(
                            "Python training environment not ready at {}",
                            python.display()
                        ))
                    ),
                )
                .await;
            return;
        }
        if !run_dir.is_dir() {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!("Run directory not found: {}", run_dir.display()),
                )
                .await;
            return;
        }
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.1,
                format!("Evaluating run {run_id_bg} on split '{split_bg}'..."),
            )
            .await;
        let out = Command::new(&python)
            .arg(&train_script)
            .arg("--eval-only-bundle")
            .arg(&bundle_dir)
            .arg("--index-path")
            .arg(&state_bg.index_path)
            .arg("--split")
            .arg(&split_bg)
            .arg("--rubrics-dir")
            .arg(&rubrics_dir)
            .arg("--out-dir")
            .arg(&run_dir)
            .current_dir(&runtime_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn();
        let child = match out {
            Ok(c) => c,
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };
        let output = tokio::select! {
            res = child.wait_with_output() => Some(res),
            _ = cancel.cancelled() => None,
        };
        let Some(output) = output else {
            return;
        };
        match output {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                let stderr_msg = String::from_utf8_lossy(&o.stderr).trim().to_string();
                let stdout_msg = String::from_utf8_lossy(&o.stdout).trim().to_string();
                let detail = if !stderr_msg.is_empty() {
                    format!("train_and_eval.py --eval-only-bundle failed: {stderr_msg}")
                } else if !stdout_msg.is_empty() {
                    format!("train_and_eval.py --eval-only-bundle failed: {stdout_msg}")
                } else {
                    format!("train_and_eval.py --eval-only-bundle exited with {}", o.status)
                };
                state_bg.fail_job(&job_id_bg, detail).await;
                return;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        }

        let report_path = run_dir.join("eval_report.json");
        let report_raw = match fs::read_to_string(&report_path) {
            Ok(raw) => raw,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!(
                            "Evaluation finished but failed to read {}: {e}",
                            report_path.display()
                        ),
                    )
                    .await;
                return;
            }
        };
        let report: serde_json::Value = match serde_json::from_str(&report_raw) {
            Ok(v) => v,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Evaluation report {} is invalid JSON: {e}", report_path.display()),
                    )
                    .await;
                return;
            }
        };
        let metrics = match parse_eval_metrics_report(&report, &split_bg) {
            Ok(m) => m,
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };

        let test_eval_count_after = {
            let mut idx = state_bg.index.write().await;
            if split_bg == "test" {
                let next = idx
                    .test_eval_counts
                    .get(&fingerprint_bg)
                    .copied()
                    .unwrap_or(0)
                    + 1;
                idx.test_eval_counts.insert(fingerprint_bg.clone(), next);
            } else if let Some(r) = idx.runs.iter_mut().find(|r| r.run_id == run_id_bg) {
                r.last_val_metrics = Some(metrics.clone());
            }
            if let Err(e) = idx.save_atomic(&state_bg.index_path) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Failed to persist evaluation results to project_index.json: {e}"),
                    )
                    .await;
                return;
            }
            if split_bg == "test" {
                idx.test_eval_counts.get(&fingerprint_bg).copied()
            } else {
                None
            }
        };

        state_bg
            .set_job_stats(
                &job_id_bg,
                serde_json::json!({
                    "run_id": run_id_bg,
                    "split": split_bg,
                    "eval_report_path": report_path.display().to_string(),
                    "metrics": metrics,
                    "test_eval_count_after": test_eval_count_after,
                }),
            )
            .await;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                format!(
                    "Evaluation of {run_id_bg} on split '{split_bg}' finished (combined_score={:.3}).",
                    metrics.combined_score
                ),
            )
            .await;
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id, "run_id": run_id, "split": split })),
    )
        .into_response()
}

// --------------------------------------------------------------------------- //
// ADR-038 v2 Wave 3A: training-session routes.
// --------------------------------------------------------------------------- //

/// Loads (or ensures) the session catalog for the connected session while
/// holding the shared catalog maintenance guard. The guard is held until the
/// loaded/ensured catalog value is ready, so a read cannot race an exclusive
/// maintenance/purge sweep that removes or rewrites the catalog.
fn ensure_catalog(state: &AppState) -> Result<crate::sessions::SessionCatalog, Response> {
    let _maintenance_guard = crate::maintenance::acquire_catalog_maintenance_shared_lock(
        &state.catalog_root,
        "session_catalog_read_or_ensure",
        crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
        &|| false,
    )
    .map_err(|err| catalog_maintenance_busy_response(err.to_string()))?;
    load_or_ensure_catalog(state)
}

/// Caller must already hold the catalog maintenance shared guard.
fn load_or_ensure_catalog(
    state: &AppState,
) -> Result<crate::sessions::SessionCatalog, Response> {
    match crate::sessions::load_catalog(&state.catalog_root) {
        Ok(Some(catalog)) => Ok(catalog),
        Ok(None) => {
            let (_root, catalog, _id) =
                crate::sessions::ensure_catalog_for_connected_dir(&state.data_dir, None)
                    .map_err(|e| {
                        json_err(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("failed to ensure session catalog: {e:#}"),
                        )
                    })?;
            Ok(catalog)
        }
        Err(e) => Err(json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to read session catalog: {e:#}"),
        )),
    }
}

async fn list_training_sessions(State(state): State<AppState>) -> Response {
    let catalog = match ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let (live_jobs, live_step) = {
        let active = state.active_job_count();
        let step = {
            let idx = state.index.read().await;
            live_current_step(&idx)
        };
        (active, step)
    };
    let sessions: Vec<serde_json::Value> = catalog
        .sessions
        .iter()
        .map(|record| {
            let is_connected = record.session_id == state.session_id;
            let summary = crate::sessions::summarize_session(
                record,
                &state.session_id,
                if is_connected { live_jobs } else { 0 },
                if is_connected {
                    live_step.as_deref()
                } else {
                    None
                },
                if is_connected { Some(true) } else { None },
            );
            serde_json::to_value(&summary).unwrap_or(serde_json::Value::Null)
        })
        .collect();
    Json(serde_json::json!({
        "connected_session_id": state.session_id,
        "catalog_root": state.catalog_root.display().to_string(),
        "default_session_id": catalog.default_session_id,
        "last_opened_session_id": catalog.last_opened_session_id,
        "sessions": sessions,
    }))
    .into_response()
}

async fn create_training_session(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<crate::sessions::CreateSessionRequest>,
) -> Response {
    let _ = line_actor(&headers); // actor accepted for audit symmetry; creation never switches the engine.
    let catalog_root = state.catalog_root.clone();
    let result = tokio::task::spawn_blocking(move || {
        let maintenance_guard = crate::maintenance::acquire_catalog_maintenance_shared_lock(
            &catalog_root,
            "create_training_session",
            crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
            &|| false,
        )?;
        let outcome = crate::sessions::create_empty_session(&catalog_root, req);
        drop(maintenance_guard);
        Ok::<_, crate::maintenance::CatalogMaintenanceLockError>(outcome)
    })
    .await;
    match result {
        Ok(Ok(Ok((record, _catalog)))) => {
            let summary = crate::sessions::summarize_session(
                &record,
                &state.session_id,
                0,
                None,
                None,
            );
            let open_instructions =
                crate::sessions::session_open_instructions(&record, &summary);
            (
                StatusCode::CREATED,
                Json(serde_json::json!({
                    "session": serde_json::to_value(&record).unwrap_or(serde_json::Value::Null),
                    "open_instructions": open_instructions,
                })),
            )
                .into_response()
        }
        Ok(Ok(Err(err))) => (StatusCode::BAD_REQUEST, Json(err.to_json())).into_response(),
        Ok(Err(lock_err)) => catalog_maintenance_busy_response(lock_err.to_string()),
        Err(join_err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("session create task failed: {join_err}"),
        ),
    }
}

async fn get_training_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let catalog = match ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let record = match find_session_record(&catalog, &id) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let is_connected = record.session_id == state.session_id;
    let (live_jobs, live_step) = if is_connected {
        let step = {
            let idx = state.index.read().await;
            live_current_step(&idx)
        };
        (state.active_job_count(), step)
    } else {
        (0, None)
    };
    let summary = crate::sessions::summarize_session(
        &record,
        &state.session_id,
        live_jobs,
        live_step.as_deref(),
        if is_connected { Some(true) } else { None },
    );
    let open_instructions = crate::sessions::session_open_instructions(&record, &summary);
    Json(serde_json::json!({
        "session": serde_json::to_value(&record).unwrap_or(serde_json::Value::Null),
        "open_instructions": open_instructions,
    }))
    .into_response()
}

fn purge_route_status(reason_code: &str) -> StatusCode {
    match reason_code {
        "invalid_session_id"
        | "purge_confirmation_mismatch"
        | "purge_confirmation_required"
        | "storage_action_fields_conflict" => StatusCode::BAD_REQUEST,
        "session_not_found" => StatusCode::NOT_FOUND,
        _ => StatusCode::CONFLICT,
    }
}

fn session_guard_route_response(err: crate::sessions::SessionGuardError) -> Response {
    let status = purge_route_status(&err.reason_code);
    (status, Json(err.to_json())).into_response()
}

fn suggested_tool(tool: &str, args: Option<serde_json::Value>) -> crate::sessions::SessionSuggestedTool {
    crate::sessions::SessionSuggestedTool::new(tool, args)
}

fn storage_fields_conflict_error(
    session_id: &str,
    message: impl Into<String>,
    fields: Vec<String>,
) -> crate::sessions::SessionGuardError {
    crate::sessions::SessionGuardError::new("storage_action_fields_conflict", message)
        .with_details(serde_json::json!({
            "session_id": session_id,
            "fields": fields,
        }))
        .with_suggested_tools(vec![
            suggested_tool("training_sessions_list", None),
            suggested_tool(
                "training_sessions_update",
                Some(serde_json::json!({ "session_id": session_id })),
            ),
        ])
}

fn catalog_other_live_engines(
    catalog: &crate::sessions::SessionCatalog,
    connected_session_id: &str,
) -> Vec<serde_json::Value> {
    let mut live = Vec::new();
    for record in &catalog.sessions {
        if record.session_id == connected_session_id {
            continue;
        }
        let Some(server) = crate::autostart::read_server_record(FsPath::new(&record.data_dir))
        else {
            continue;
        };
        if server.pid == 0 || server.pid == std::process::id() {
            continue;
        }
        if session_pid_alive(server.pid) {
            live.push(serde_json::json!({
                "session_id": record.session_id,
                "pid": server.pid,
                "url": server.url,
            }));
        }
    }
    live
}

fn catalog_engines_busy_response(
    message: impl Into<String>,
    details: serde_json::Value,
) -> Response {
    guardrail_error(
        StatusCode::CONFLICT,
        "catalog_engines_busy",
        message,
        Some(details),
        vec![
            GuardrailSuggestedTool {
                tool: "jobs_list".to_string(),
                args: None,
            },
            GuardrailSuggestedTool {
                tool: "jobs_wait".to_string(),
                args: None,
            },
            GuardrailSuggestedTool {
                tool: "training_sessions_list".to_string(),
                args: None,
            },
        ],
    )
    .into_response()
}

fn maintenance_apply_refused_response(report: crate::maintenance::CatalogMaintenanceReport) -> Response {
    let reason_code = report
        .reason_code
        .clone()
        .unwrap_or_else(|| "maintenance_apply_refused".to_string());
    let error = report
        .errors
        .first()
        .cloned()
        .or_else(|| report.blockers.first().map(|b| b.message.clone()))
        .unwrap_or_else(|| "Catalog maintenance apply was refused; no files were swept.".to_string());
    let report_value =
        serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
    let mut details = report_value.clone();
    if let Some(obj) = details.as_object_mut() {
        obj.insert("maintenance".to_string(), report_value.clone());
    }
    (
        StatusCode::CONFLICT,
        Json(serde_json::json!({
            "error": error,
            "reason_code": reason_code,
            "details": details,
            "maintenance": report_value,
            "suggested_tools": [
                { "tool": "training_sessions_list" },
                { "tool": "jobs_list" },
            ],
        })),
    )
        .into_response()
}

fn purge_not_applied_response(report: crate::maintenance::SessionPurgeReport) -> Response {
    let reason_code = report
        .reason_code
        .clone()
        .unwrap_or_else(|| "purge_not_applied".to_string());
    let error = if !report.errors.is_empty() {
        report.errors.join("; ")
    } else if let Some(blocker) = report.blockers.first() {
        blocker.message.clone()
    } else {
        "Session purge was not applied.".to_string()
    };
    let report_value =
        serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
    let mut details = report_value.clone();
    if let Some(obj) = details.as_object_mut() {
        obj.insert("purge".to_string(), report_value.clone());
    }
    (
        StatusCode::CONFLICT,
        Json(serde_json::json!({
            "error": error,
            "reason_code": reason_code,
            "details": details,
            "purge": report_value,
            "suggested_tools": [
                { "tool": "training_sessions_list" },
                { "tool": "training_sessions_update" },
                { "tool": "jobs_list" },
            ],
        })),
    )
        .into_response()
}

async fn handle_training_session_storage_action(
    state: AppState,
    id: String,
    req: crate::sessions::UpdateSessionRequest,
) -> Response {
    let has_benign_fields = req.title.is_some() || req.status.is_some() || req.notes.is_some();
    let has_both_actions = req.purge.is_some() && req.maintenance.is_some();
    let stale_confirm =
        req.purge_confirm.is_some() && req.purge != Some(crate::sessions::StorageMaintenanceMode::Apply);
    if has_both_actions || has_benign_fields || stale_confirm {
        let mut fields: Vec<String> = req
            .storage_action_field_names()
            .into_iter()
            .map(str::to_string)
            .collect();
        if req.title.is_some() {
            fields.push("title".to_string());
        }
        if req.status.is_some() {
            fields.push("status".to_string());
        }
        if req.notes.is_some() {
            fields.push("notes".to_string());
        }
        let message = if has_both_actions {
            "Storage action fields purge and maintenance cannot be combined in one request."
        } else if has_benign_fields {
            "Storage action fields (purge, purge_confirm, maintenance) cannot be mixed with title, status, or notes updates."
        } else {
            "purge_confirm is only valid together with purge=apply."
        };
        return session_guard_route_response(storage_fields_conflict_error(
            &id, message, fields,
        ));
    }

    if !crate::sessions::is_valid_session_id(&id) {
        return session_guard_route_response(
            crate::sessions::SessionGuardError::new(
                "invalid_session_id",
                format!("Invalid training session id: {id}"),
            )
            .with_details(serde_json::json!({ "session_id": id }))
            .with_suggested_tools(vec![suggested_tool("training_sessions_list", None)]),
        );
    }

    let catalog = match ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let target = match find_session_record(&catalog, &id) {
        Ok(record) => record,
        Err(resp) => return resp,
    };

    match (req.purge, req.maintenance) {
        (None, Some(mode)) => {
            let connected_index = state.index.read().await.clone();
            match mode {
                crate::sessions::StorageMaintenanceMode::DryRun => {
                    let root = state.catalog_root.clone();
                    let connected_session_id = state.session_id.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        crate::maintenance::run_catalog_maintenance_dry_run(
                            &root,
                            &connected_session_id,
                            &connected_index,
                        )
                    })
                    .await;
                    match result {
                        Ok(report) => {
                            Json(serde_json::json!({ "maintenance": report })).into_response()
                        }
                        Err(join_err) => json_err(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("catalog maintenance dry-run task failed: {join_err}"),
                        ),
                    }
                }
                crate::sessions::StorageMaintenanceMode::Apply => {
                    let active_jobs = state.active_job_count();
                    let live_engines =
                        catalog_other_live_engines(&catalog, &state.session_id);
                    if active_jobs > 0 || !live_engines.is_empty() {
                        return catalog_engines_busy_response(
                            "Catalog maintenance apply requires idle catalog engines: wait for active jobs to finish and stop any other running session engine, then retry.",
                            serde_json::json!({
                                "active_job_count": active_jobs,
                                "connected_session_id": state.session_id,
                                "live_engines": live_engines,
                            }),
                        );
                    }
                    let root = state.catalog_root.clone();
                    let connected_session_id = state.session_id.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        crate::maintenance::run_catalog_maintenance_apply(
                            &root,
                            &connected_session_id,
                            &connected_index,
                            &|| false,
                        )
                    })
                    .await;
                    match result {
                        Ok(report) if report.applied => {
                            Json(serde_json::json!({ "maintenance": report })).into_response()
                        }
                        Ok(report) => maintenance_apply_refused_response(report),
                        Err(join_err) => json_err(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("catalog maintenance apply task failed: {join_err}"),
                        ),
                    }
                }
            }
        }
        (Some(mode), None) => match mode {
            crate::sessions::StorageMaintenanceMode::DryRun => {
                let root = state.catalog_root.clone();
                let session_id = id.clone();
                let connected_session_id = state.session_id.clone();
                let result = tokio::task::spawn_blocking(move || {
                    crate::maintenance::purge_dry_run(
                        &root,
                        &session_id,
                        &connected_session_id,
                    )
                })
                .await;
                match result {
                    Ok(Ok(report)) => {
                        Json(serde_json::json!({ "purge": report })).into_response()
                    }
                    Ok(Err(err)) => session_guard_route_response(err),
                    Err(join_err) => json_err(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("session purge dry-run task failed: {join_err}"),
                    ),
                }
            }
            crate::sessions::StorageMaintenanceMode::Apply => {
                let confirm = match req.purge_confirm {
                    Some(confirm) if confirm == id => confirm,
                    Some(confirm) => {
                        return session_guard_route_response(
                            crate::sessions::SessionGuardError::new(
                                "purge_confirmation_mismatch",
                                format!(
                                    "Apply purge requires purge_confirm to exactly match session id {id}"
                                ),
                            )
                            .with_details(serde_json::json!({
                                "session_id": id,
                                "purge_confirm": confirm,
                            }))
                            .with_suggested_tools(vec![suggested_tool(
                                "training_sessions_update",
                                Some(serde_json::json!({
                                    "session_id": id,
                                    "purge": "apply",
                                    "purge_confirm": id,
                                })),
                            )]),
                        );
                    }
                    None => {
                        return session_guard_route_response(
                            crate::sessions::SessionGuardError::new(
                                "purge_confirmation_required",
                                format!(
                                    "Apply purge requires purge_confirm to exactly match session id {id}"
                                ),
                            )
                            .with_details(serde_json::json!({
                                "session_id": id,
                                "purge_confirm": serde_json::Value::Null,
                            }))
                            .with_suggested_tools(vec![suggested_tool(
                                "training_sessions_update",
                                Some(serde_json::json!({
                                    "session_id": id,
                                    "purge": "apply",
                                    "purge_confirm": id,
                                })),
                            )]),
                        );
                    }
                };
                let active_jobs = state.active_job_count();
                if active_jobs > 0 {
                    return catalog_engines_busy_response(
                        format!(
                            "Cannot purge session {id}: the connected engine has {active_jobs} active job(s). Wait for jobs to finish, then retry."
                        ),
                        serde_json::json!({
                            "session_id": id,
                            "active_job_count": active_jobs,
                            "connected_session_id": state.session_id,
                        }),
                    );
                }
                if id != state.session_id
                    && let Some(server) =
                        crate::autostart::read_server_record(FsPath::new(&target.data_dir))
                    && server.pid != 0
                    && session_pid_alive(server.pid)
                {
                    return catalog_engines_busy_response(
                        format!(
                            "Cannot purge session {id}: its engine process (pid {}) is still running. Stop that session engine, then retry.",
                            server.pid
                        ),
                        serde_json::json!({
                            "session_id": id,
                            "target_engine_pid": server.pid,
                            "target_engine_url": server.url,
                        }),
                    );
                }
                let root = state.catalog_root.clone();
                let session_id = id.clone();
                let connected_session_id = state.session_id.clone();
                let result = tokio::task::spawn_blocking(move || {
                    crate::maintenance::execute_purge(
                        &root,
                        &session_id,
                        &connected_session_id,
                        &confirm,
                        &|| false,
                    )
                })
                .await;
                match result {
                    Ok(Ok(report)) if report.purged => Json(serde_json::json!({
                        "purged": true,
                        "delete": true,
                        "purge": report,
                    }))
                    .into_response(),
                    Ok(Ok(report)) => purge_not_applied_response(report),
                    Ok(Err(err)) => session_guard_route_response(err),
                    Err(join_err) => json_err(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("session purge task failed: {join_err}"),
                    ),
                }
            }
        },
        _ => session_guard_route_response(storage_fields_conflict_error(
            &id,
            "Exactly one storage action (purge or maintenance) is required.",
            req.storage_action_field_names()
                .into_iter()
                .map(str::to_string)
                .collect(),
        )),
    }
}

async fn patch_training_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<crate::sessions::UpdateSessionRequest>,
) -> Response {
    if req.has_storage_action_fields() {
        return handle_training_session_storage_action(state, id, req).await;
    }
    let catalog_root = state.catalog_root.clone();
    let session_id = id.clone();
    let result = tokio::task::spawn_blocking(move || {
        let maintenance_guard = crate::maintenance::acquire_catalog_maintenance_shared_lock(
            &catalog_root,
            "update_training_session",
            crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
            &|| false,
        )?;
        let outcome = crate::sessions::update_session(&catalog_root, &session_id, req);
        drop(maintenance_guard);
        Ok::<_, crate::maintenance::CatalogMaintenanceLockError>(outcome)
    })
    .await;
    match result {
        Ok(Ok(Ok((record, _catalog)))) => Json(serde_json::json!({
            "session": serde_json::to_value(&record).unwrap_or(serde_json::Value::Null),
        }))
        .into_response(),
        Ok(Ok(Err(err))) => {
            let status = if err.reason_code == "session_not_found" {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(err.to_json())).into_response()
        }
        Ok(Err(lock_err)) => catalog_maintenance_busy_response(lock_err.to_string()),
        Err(join_err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("session update task failed: {join_err}"),
        ),
    }
}

async fn get_training_session_context(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let catalog = match ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let record = match find_session_record(&catalog, &id) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let is_connected = record.session_id == state.session_id;
    if is_connected {
        let idx = state.index.read().await;
        let summary = crate::sessions::summarize_session(
            &record,
            &state.session_id,
            state.active_job_count(),
            live_current_step(&idx).as_deref(),
            Some(true),
        );
        let status = compute_pipeline_status(&idx, false, false, 0);
        let steps = serde_json::json!({
            "steps": status.steps,
            "next_action": status.next_action,
            "current_step": summary.current_step,
        });
        let data_counts = serde_json::json!({
            "videos": idx.videos.len(),
            "testing_videos": idx.testing_videos.len(),
            "labels": idx.labels.len(),
            "models": idx.models.len(),
            "runs": idx.runs.len(),
        });
        let split_lock = serde_json::json!({
            "test_split_locked": idx.test_split_locked,
            "fingerprint": compute_test_lock_fingerprint(&idx),
        });
        let test_budget = serde_json::json!(compute_test_budget(&idx));
        drop(idx);
        let store = match load_lines_store(&state, true) {
            Ok(s) => s,
            Err((status, body)) => return (status, body).into_response(),
        };
        let experiment_lines: Vec<serde_json::Value> = store
            .lines
            .iter()
            .map(|l| serde_json::to_value(l).unwrap_or(serde_json::Value::Null))
            .collect();
        let (runs_json, jobs_json, champion_json) = {
            let idx = state.index.read().await;
            let runs: Vec<serde_json::Value> = idx
                .runs
                .iter()
                .map(|r| serde_json::to_value(r).unwrap_or(serde_json::Value::Null))
                .collect();
            let champion = idx.active_run_id.as_deref().and_then(|aid| {
                idx.runs
                    .iter()
                    .find(|r| r.run_id == aid)
                    .map(|r| serde_json::to_value(r).unwrap_or(serde_json::Value::Null))
            });
            drop(idx);
            let jobs = state.jobs.read().await;
            let jobs_json: Vec<serde_json::Value> = jobs
                .values()
                .map(|j| serde_json::to_value(j).unwrap_or(serde_json::Value::Null))
                .collect();
            (runs, jobs_json, champion.unwrap_or(serde_json::Value::Null))
        };
        let suggested_tools = serde_json::json!([
            { "tool": "experiment_lines_list" },
            { "tool": "runs_list" },
            { "tool": "pipeline_status" },
        ]);
        let ctx = crate::sessions::build_session_context(
            &record,
            &summary,
            steps,
            data_counts,
            split_lock,
            test_budget,
            serde_json::Value::Array(experiment_lines),
            serde_json::Value::Array(runs_json),
            serde_json::Value::Array(jobs_json),
            champion_json,
            suggested_tools,
        );
        Json(ctx).into_response()
    } else {
        // Safe disk-summary for non-connected sessions: never network-probed,
        // no live index/job state is invented.
        let summary = crate::sessions::summarize_session(&record, &state.session_id, 0, None, None);
        let idx_path = PathBuf::from(&record.data_dir).join("project_index.json");
        let disk_index: Option<ProjectIndex> = fs::read_to_string(&idx_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok());
        let (runs_json, champion_json, data_counts, split_lock, test_budget) = match &disk_index
        {
            Some(disk) => {
                let runs: Vec<serde_json::Value> = disk
                    .runs
                    .iter()
                    .map(|r| serde_json::to_value(r).unwrap_or(serde_json::Value::Null))
                    .collect();
                let champion = disk.active_run_id.as_deref().and_then(|aid| {
                    disk.runs
                        .iter()
                        .find(|r| r.run_id == aid)
                        .map(|r| serde_json::to_value(r).unwrap_or(serde_json::Value::Null))
                });
                (
                    runs,
                    champion.unwrap_or(serde_json::Value::Null),
                    serde_json::json!({
                        "videos": disk.videos.len(),
                        "testing_videos": disk.testing_videos.len(),
                        "labels": disk.labels.len(),
                        "models": disk.models.len(),
                        "runs": disk.runs.len(),
                    }),
                    serde_json::json!({
                        "test_split_locked": disk.test_split_locked,
                        "fingerprint": compute_test_lock_fingerprint(disk),
                    }),
                    serde_json::json!(compute_test_budget(disk)),
                )
            }
            None => (
                Vec::new(),
                serde_json::Value::Null,
                serde_json::json!({ "videos": 0, "labels": 0, "runs": 0 }),
                serde_json::json!({ "test_split_locked": false }),
                serde_json::json!({ "used": 0, "limit": 0, "fingerprint": "" }),
            ),
        };
        let steps = serde_json::json!({ "current_step": summary.current_step });
        let ctx = crate::sessions::build_session_context(
            &record,
            &summary,
            steps,
            data_counts,
            split_lock,
            test_budget,
            serde_json::json!([]),
            serde_json::Value::Array(runs_json),
            serde_json::json!([]),
            champion_json,
            serde_json::json!([
                { "tool": "training_sessions_list" },
                { "tool": "training_sessions_get" },
            ]),
        );
        Json(ctx).into_response()
    }
}

async fn training_session_open_info(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let catalog = match ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let record = match find_session_record(&catalog, &id) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let is_connected = record.session_id == state.session_id;
    let summary = if is_connected {
        let step = {
            let idx = state.index.read().await;
            live_current_step(&idx)
        };
        crate::sessions::summarize_session(
            &record,
            &state.session_id,
            state.active_job_count(),
            step.as_deref(),
            Some(true),
        )
    } else {
        crate::sessions::summarize_session(&record, &state.session_id, 0, None, None)
    };
    let mut instructions = crate::sessions::session_open_instructions(&record, &summary);
    let connected_jobs = state.active_job_count();
    let safe = connected_jobs == 0;
    if let Some(obj) = instructions.as_object_mut() {
        obj.insert("safe_to_switch_away".to_string(), serde_json::json!(safe));
        obj.insert(
            "switch_warning".to_string(),
            if safe {
                serde_json::Value::Null
            } else {
                serde_json::json!(format!(
                    "Connected session '{}' has {} active job(s); switching away must never kill or restart its running engine — wait for jobs to finish or leave the engine running.",
                    state.session_id, connected_jobs
                ))
            },
        );
        obj.insert(
            "connected_session_id".to_string(),
            serde_json::json!(state.session_id),
        );
        obj.insert(
            "connected_active_jobs".to_string(),
            serde_json::json!(connected_jobs),
        );
    }
    Json(serde_json::json!({
        "session": serde_json::to_value(&record).unwrap_or(serde_json::Value::Null),
        "open_instructions": instructions,
        "safe_to_switch_away": safe,
    }))
    .into_response()
}

static OPEN_SESSION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn session_host_is_loopback(host: &str) -> bool {
    let trimmed = host.trim().trim_matches(|c| c == '[' || c == ']');
    trimmed.eq_ignore_ascii_case("localhost")
        || trimmed
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

fn session_log_tail(path: &FsPath, max_bytes: usize) -> String {
    let Ok(bytes) = fs::read(path) else {
        return String::new();
    };
    let start = bytes.len().saturating_sub(max_bytes);
    String::from_utf8_lossy(&bytes[start..]).trim().to_string()
}

#[cfg(unix)]
pub(crate) fn session_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let status = std::process::Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    status.map(|s| s.success()).unwrap_or(false)
}

#[cfg(windows)]
pub(crate) fn session_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let h = unsafe { OpenProcess(0x1000, 0, pid) };
    if h.is_null() {
        return false;
    }
    unsafe { CloseHandle(h) };
    true
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn session_pid_alive(_pid: u32) -> bool {
    false
}

#[cfg(windows)]
unsafe extern "system" {
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut core::ffi::c_void;
    fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
}

/// Starts a sibling workbench server for another session on an ephemeral port,
/// using the same binary, repository/UI roots and bind host as the current engine.
/// Never kills or restarts any existing engine.
fn ensure_session_server_running(
    exe: &FsPath,
    bind_host: &str,
    repo_root: &FsPath,
    ui_dir: &FsPath,
    data_dir: &FsPath,
    bundle_dir: &FsPath,
) -> Result<(crate::autostart::ServerRecord, bool), String> {
    let _guard = OPEN_SESSION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rec) = crate::autostart::read_server_record(data_dir) {
        if crate::autostart::is_workbench_healthy(&rec.url) {
            let compatible = rec.host == bind_host
                || (session_host_is_loopback(&rec.host) && session_host_is_loopback(bind_host))
                || rec
                    .host
                    .parse::<std::net::IpAddr>()
                    .map(|ip| ip.is_unspecified())
                    .unwrap_or(false);
            if !compatible {
                return Err(format!(
                    "The target session engine is already running on {} ({}) which is not reachable from this {} bind. Stop that engine or open it locally.",
                    rec.host, rec.url, bind_host
                ));
            }
            return Ok((rec, false));
        }
        if session_pid_alive(rec.pid) {
            return Err(format!(
                "The target session engine (pid {}) is recorded at {} but is not answering /api/health yet. Wait a moment and retry.",
                rec.pid, rec.url
            ));
        }
        let _ = fs::remove_file(crate::autostart::server_record_path(data_dir));
    }
    let _ = fs::create_dir_all(data_dir);
    let log_path = data_dir.join("workbench.log");
    let stdout = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let stderr = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let mut cmd = std::process::Command::new(exe);
    if crate::autostart::is_motions_cli_executable(exe) {
        cmd.arg("serve");
    }
    cmd.arg("--host")
        .arg(bind_host)
        .arg("--port")
        .arg("0")
        .arg("--repo-root")
        .arg(repo_root)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--ui-dir")
        .arg(ui_dir)
        .arg("--bundle-dir")
        .arg(bundle_dir)
        .arg("--no-auto-path")
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", exe.display()))?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        if let Some(rec) = crate::autostart::read_server_record(data_dir)
            && crate::autostart::is_workbench_healthy(&rec.url)
        {
            return Ok((rec, true));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let tail = session_log_tail(&log_path, 2048);
            return Err(format!(
                "Target session server exited early ({status}). Log ({}): {tail}",
                log_path.display()
            ));
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let tail = session_log_tail(&log_path, 2048);
            return Err(format!(
                "Timed out waiting for target session server on {}. Log ({}): {tail}",
                bind_host,
                log_path.display()
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// Opens (or reuses) the engine for another session so the browser can switch to it.
async fn open_training_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    // Hold the shared catalog maintenance guard across the catalog re-fetch and
    // session-engine launch. A completed exclusive purge cannot be undone from
    // a stale pre-lock record, and this open cannot launch a deleted session.
    let _maintenance_guard = match acquire_shared_maintenance_guard_for_writer(
        state.catalog_root.clone(),
        "open_training_session",
    )
    .await
    {
        Ok(guard) => guard,
        Err(resp) => return resp,
    };
    let catalog = match load_or_ensure_catalog(&state) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let record = match find_session_record(&catalog, &id) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let bind_host = state
        .listen_addr
        .lock()
        .ok()
        .and_then(|g| *g)
        .map(|a| a.ip().to_string())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    if record.session_id == state.session_id {
        let port = state
            .listen_addr
            .lock()
            .ok()
            .and_then(|g| g.map(|a| a.port()))
            .unwrap_or(0);
        return Json(serde_json::json!({
            "session": record,
            "url": format!("http://127.0.0.1:{port}"),
            "host": bind_host,
            "port": port,
            "started": false,
            "already_running": true,
            "current": true,
        }))
        .into_response();
    }
    let Ok(exe) = std::env::current_exe() else {
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Could not resolve the current workbench binary.".to_string(),
        );
    };
    let repo_root = state.repo_root.clone();
    let ui_dir = state.ui_dir.clone();
    let data_dir = PathBuf::from(record.data_dir.clone());
    let bundle_dir = data_dir.join("bundle");
    let bind_host_bg = bind_host.clone();
    let result = tokio::task::spawn_blocking(move || {
        ensure_session_server_running(
            &exe,
            &bind_host_bg,
            &repo_root,
            &ui_dir,
            &data_dir,
            &bundle_dir,
        )
    })
    .await;
    match result {
        Ok(Ok((srv, started))) => Json(serde_json::json!({
            "session": record,
            "url": srv.url,
            "host": srv.host,
            "port": srv.port,
            "started": started,
            "already_running": !started,
            "current": false,
        }))
        .into_response(),
        Ok(Err(message)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, message),
        Err(join_err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("session open task failed: {join_err}"),
        ),
    }
}

// --------------------------------------------------------------------------- //
// ADR-038 v2 Wave 3A: experiment-line routes.
// --------------------------------------------------------------------------- //

#[derive(Debug, Deserialize, Default)]
struct ListLinesQuery {
    #[serde(default)]
    status: Option<String>,
}

fn line_list_entry(
    line: &crate::lines::ExperimentLineRecord,
    drift: &crate::lines::LineDriftSummary,
    run_count: usize,
) -> serde_json::Value {
    let mut value = serde_json::to_value(line).unwrap_or(serde_json::Value::Null);
    if let Some(obj) = value.as_object_mut() {
        obj.insert("run_count".to_string(), serde_json::json!(run_count));
        obj.insert(
            "drift".to_string(),
            serde_json::to_value(drift).unwrap_or(serde_json::Value::Null),
        );
    }
    value
}

async fn list_experiment_lines(
    State(state): State<AppState>,
    query: Result<Query<ListLinesQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    let (refs, drift_inputs) = {
        let idx = state.index.read().await;
        (run_line_refs(&idx.runs), current_line_drift_inputs(&idx))
    };
    let (video_ids, label_ids, test_fp, pose_sha) = drift_inputs;
    let status_filter = q
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let lines: Vec<serde_json::Value> = store
        .lines
        .iter()
        .filter(|l| {
            status_filter
                .as_deref()
                .is_none_or(|s| format!("{:?}", l.status).to_ascii_lowercase() == *s)
        })
        .map(|l| {
            let drift = crate::lines::compute_drift(
                l,
                &video_ids,
                &label_ids,
                test_fp.as_deref(),
                pose_sha.as_deref(),
            );
            let rc = crate::lines::count_runs_in_line(&refs, &l.line_id);
            line_list_entry(l, &drift, rc)
        })
        .collect();
    Json(serde_json::json!({
        "session_id": state.session_id,
        "lines": lines,
    }))
    .into_response()
}

async fn create_experiment_line(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<crate::lines::CreateLineRequest>,
) -> Response {
    let actor = line_actor(&headers);
    let mut store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    let (known_ids, pinned_snapshot) = {
        let idx = state.index.read().await;
        let known: Vec<String> = idx.runs.iter().map(|r| r.run_id.clone()).collect();
        let snapshot = if req.data_mode == Some(crate::lines::LineDataMode::Pinned) {
            let (video_ids, label_ids, test_fp, pose_sha) =
                current_line_drift_inputs(&idx);
            let rubric_versions: BTreeMap<String, String> = BTreeMap::new();
            Some(crate::lines::build_pinned_snapshot(
                &video_ids,
                &label_ids,
                test_fp.as_deref(),
                pose_sha.as_deref(),
                rubric_versions,
            ))
        } else {
            None
        };
        (known, snapshot)
    };
    match crate::lines::create_line(
        &mut store,
        &state.session_id,
        &actor,
        req,
        &known_ids,
        pinned_snapshot,
    ) {
        Ok(line) => {
            if let Err(e) = crate::lines::save_store_atomic(&state.data_dir, &store) {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to persist experiment lines: {e:#}"),
                );
            }
            (
                StatusCode::CREATED,
                Json(serde_json::json!({ "line": line })),
            )
                .into_response()
        }
        Err(err) => (StatusCode::BAD_REQUEST, Json(err.to_json())).into_response(),
    }
}

async fn get_experiment_line(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    let Some(line) = store.lines.iter().find(|l| l.line_id == id).cloned() else {
        return guardrail_error(
            StatusCode::NOT_FOUND,
            "line_not_found",
            format!("Experiment line '{id}' does not exist in this training session."),
            Some(serde_json::json!({ "line_id": id })),
            vec![GuardrailSuggestedTool {
                tool: "experiment_lines_list".to_string(),
                args: None,
            }],
        )
        .into_response();
    };
    let (refs, drift_inputs) = {
        let idx = state.index.read().await;
        (run_line_refs(&idx.runs), current_line_drift_inputs(&idx))
    };
    let (video_ids, label_ids, test_fp, pose_sha) = drift_inputs;
    let drift = crate::lines::compute_drift(
        &line,
        &video_ids,
        &label_ids,
        test_fp.as_deref(),
        pose_sha.as_deref(),
    );
    let run_count = crate::lines::count_runs_in_line(&refs, &line.line_id);
    Json(serde_json::json!({
        "line": line,
        "drift": drift,
        "run_count": run_count,
    }))
    .into_response()
}

async fn patch_experiment_line(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: axum::http::HeaderMap,
    Json(req): Json<crate::lines::UpdateLineRequest>,
) -> Response {
    let actor = line_actor(&headers);
    let mut store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    match crate::lines::update_line(&mut store, &id, &actor, req) {
        Ok(line) => {
            if let Err(e) = crate::lines::save_store_atomic(&state.data_dir, &store) {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to persist experiment lines: {e:#}"),
                );
            }
            Json(serde_json::json!({ "line": line })).into_response()
        }
        Err(err) => {
            let status = if err.reason_code == "line_not_found" {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(err.to_json())).into_response()
        }
    }
}

async fn delete_experiment_line(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let mut store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    let run_count = {
        let idx = state.index.read().await;
        crate::lines::count_runs_in_line(&run_line_refs(&idx.runs), &id)
    };
    match crate::lines::delete_empty_line(&mut store, &id, run_count) {
        Ok(deleted) => {
            if let Err(e) = crate::lines::save_store_atomic(&state.data_dir, &store) {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to persist experiment lines: {e:#}"),
                );
            }
            Json(serde_json::json!({ "deleted": deleted })).into_response()
        }
        Err(err) => {
            let status = match err.reason_code.as_str() {
                "line_not_found" => StatusCode::NOT_FOUND,
                "line_has_runs" | "cannot_delete_main_line" => StatusCode::CONFLICT,
                _ => StatusCode::BAD_REQUEST,
            };
            (status, Json(err.to_json())).into_response()
        }
    }
}

async fn get_experiment_line_context(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    let Some(line) = store.lines.iter().find(|l| l.line_id == id).cloned() else {
        return guardrail_error(
            StatusCode::NOT_FOUND,
            "line_not_found",
            format!("Experiment line '{id}' does not exist in this training session."),
            Some(serde_json::json!({ "line_id": id })),
            vec![GuardrailSuggestedTool {
                tool: "experiment_lines_list".to_string(),
                args: None,
            }],
        )
        .into_response();
    };
    let (training_session, lineage, evidence, constraints, drift_value) = {
        let idx = state.index.read().await;
        let catalog = match ensure_catalog(&state) {
            Ok(c) => c,
            Err(resp) => return resp,
        };
        let record = catalog
            .sessions
            .iter()
            .find(|r| r.session_id == state.session_id)
            .cloned();
        let training_session = match record {
            Some(rec) => {
                let summary = crate::sessions::summarize_session(
                    &rec,
                    &state.session_id,
                    state.active_job_count(),
                    live_current_step(&idx).as_deref(),
                    Some(true),
                );
                serde_json::json!({
                    "session_id": rec.session_id,
                    "title": rec.title,
                    "data_dir": rec.data_dir,
                    "status": rec.status.as_str(),
                    "is_connected": summary.is_connected,
                    "current_step": summary.current_step,
                    "active_jobs": summary.active_jobs,
                    "completed_runs": summary.completed_runs,
                })
            }
            None => serde_json::json!({ "session_id": state.session_id }),
        };
        let refs = run_line_refs(&idx.runs);
        let in_line: Vec<serde_json::Value> = idx
            .runs
            .iter()
            .filter(|r| r.line_id == line.line_id)
            .map(|r| {
                serde_json::json!({
                    "run_id": r.run_id,
                    "strategy": r.strategy,
                    "parent_run_ids": r.parent_run_ids,
                    "combined_score": r.metrics.combined_score,
                    "status": r.status.as_str(),
                })
            })
            .collect();
        let lineage = serde_json::json!({
            "line_id": line.line_id,
            "run_count": crate::lines::count_runs_in_line(&refs, &line.line_id),
            "runs": in_line,
            "base_run_ids": line.base_run_ids,
            "latest_run_id": line.latest_run_id,
            "active_run_id": idx.active_run_id,
        });
        let (video_ids, label_ids, test_fp, pose_sha) = current_line_drift_inputs(&idx);
        let drift = crate::lines::compute_drift(
            &line,
            &video_ids,
            &label_ids,
            test_fp.as_deref(),
            pose_sha.as_deref(),
        );
        let latest_in_line = idx
            .runs
            .iter()
            .filter(|r| r.line_id == line.line_id)
            .max_by_key(|r| (r.created_at_ms, parse_run_number(&r.run_id).unwrap_or(0)));
        let best_val = idx
            .runs
            .iter()
            .filter(|r| r.line_id == line.line_id)
            .filter_map(|r| r.metrics.val_combined_score)
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let evidence = serde_json::json!({
            "best_val": best_val,
            "best_val_combined_score": best_val,
            "parent_comparisons": latest_in_line
                .and_then(|r| r.ancestry_summary.clone())
                .unwrap_or(serde_json::Value::Null),
            "drift": drift,
            "changes_since_latest_run": {
                "latest_run_id": latest_in_line.map(|r| r.run_id.clone()),
                "new_videos": latest_in_line.map_or(0, |r| {
                    idx.videos
                        .iter()
                        .filter(|v| v.imported_at_ms > r.created_at_ms)
                        .count()
                }),
                "new_labels": latest_in_line.map_or(0, |r| {
                    idx.labels
                        .iter()
                        .filter(|l| l.created_at_ms > r.created_at_ms)
                        .count()
                }),
            },
        });
        let drift_warnings = drift.warnings.clone();
        let constraints = serde_json::json!({
            "test_budget": compute_test_budget(&idx),
            "test_split_locked": idx.test_split_locked,
            "warnings": drift_warnings,
        });
        (training_session, lineage, evidence, constraints, drift)
    };
    let _ = drift_value;
    let suggested_tools = serde_json::json!([
        { "tool": "runs_list", "args": { "line_id": line.line_id } },
        { "tool": "pipeline_status", "args": { "line_id": line.line_id } },
        { "tool": "experiment_lines_update", "args": { "line_id": line.line_id } },
    ]);
    let ctx = crate::lines::build_line_context(
        training_session,
        &line,
        lineage,
        evidence,
        constraints,
        suggested_tools,
        10,
    );
    Json(ctx).into_response()
}

#[derive(Debug, Deserialize)]
struct AppendDecisionRequest {
    rationale: String,
    #[serde(default)]
    evidence_run_ids: Vec<String>,
    #[serde(default)]
    strategy: Option<String>,
}

async fn post_experiment_line_decision(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: axum::http::HeaderMap,
    Json(req): Json<AppendDecisionRequest>,
) -> Response {
    let actor = line_actor(&headers);
    let mut store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    match crate::lines::append_decision(
        &mut store,
        &id,
        &actor,
        &req.rationale,
        req.evidence_run_ids.clone(),
        req.strategy.clone(),
    ) {
        Ok(decision) => {
            if let Err(e) = crate::lines::save_store_atomic(&state.data_dir, &store) {
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to persist experiment lines: {e:#}"),
                );
            }
            let line = store
                .lines
                .iter()
                .find(|l| l.line_id == id)
                .cloned();
            Json(serde_json::json!({ "decision": decision, "line": line })).into_response()
        }
        Err(err) => {
            let status = if err.reason_code == "line_not_found" {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(err.to_json())).into_response()
        }
    }
}

// --------------------------------------------------------------------------- //
// ADR-038 v2 Wave 3A: multi-parent combine route.
// --------------------------------------------------------------------------- //

#[derive(Debug, Deserialize)]
struct CombineRunsRequest {
    #[serde(default)]
    line_id: Option<String>,
    parent_run_ids: Vec<String>,
    strategy: String,
    #[serde(default)]
    config: Option<serde_json::Value>,
    #[serde(default)]
    epochs: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    rationale: Option<String>,
    #[serde(default)]
    force_promote: Option<bool>,
    #[serde(default)]
    acknowledge_test_reuse: bool,
    #[serde(default)]
    wait: Option<bool>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

fn combine_config_json(req: &CombineRunsRequest) -> String {
    match &req.config {
        Some(v) if !v.is_null() => v.to_string(),
        _ => "{}".to_string(),
    }
}

async fn start_combine_runs_job(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<CombineRunsRequest>,
) -> Response {
    let actor = line_actor(&headers);
    let requested_device = req
        .device
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_string();
    let py_repo = state.repo_root.clone();
    let py_data = state.data_dir.clone();
    let (pre_env, python_env_lock) = match tokio::task::spawn_blocking(move || {
        let guard = crate::python_env::acquire_python_env_lock(
            &py_repo,
            &py_data,
            crate::python_env::PythonEnvLockMode::Shared,
            "combine_preflight",
            crate::python_env::DEFAULT_PYTHON_ENV_LOCK_TIMEOUT,
            &|| false,
        )
        .map_err(|e| format!("{e:#}"))?;
        let env = crate::python_env::check_accelerator_python_env_under_lock(&py_repo, &py_data);
        Ok::<_, String>((env, guard))
    })
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            return json_err(
                StatusCode::CONFLICT,
                format!("Cannot start run combine while the Python environment is locked: {e}"),
            );
        }
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Accelerator pre-flight task failed: {e}"),
            );
        }
    };
    let decision = crate::python_env::plan_train_device(&requested_device, &pre_env.accelerator);
    if !decision.ok {
        let reason_code = decision
            .reason_code
            .clone()
            .unwrap_or_else(|| "accelerator_not_usable".to_string());
        let error_message = decision
            .error_message
            .clone()
            .unwrap_or_else(|| "Training device is not usable".to_string());
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            &reason_code,
            error_message,
            Some(serde_json::json!({
                "requested_device": requested_device,
                "accelerator": pre_env.accelerator.clone(),
                "fix": decision.suggested_fix.clone(),
            })),
            vec![GuardrailSuggestedTool {
                tool: "server_health".to_string(),
                args: Some(serde_json::json!({ "refresh_accelerator": true })),
            }],
        )
        .into_response();
    }
    let resolved_device = decision.device_arg.clone();
    let acc_kind_bg = pre_env.accelerator.kind.clone();
    let acc_name_bg = pre_env.accelerator.name.clone();
    let gpu_warning_bg = decision.gpu_warning.clone();

    let strategy = match parse_run_strategy(&req.strategy) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if !strategy.is_combine_strategy() {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "invalid_combine_strategy",
            format!(
                "Strategy '{}' is not a combine strategy; runs_combine requires ensemble, weight_average, or distill.",
                strategy.as_str()
            ),
            Some(serde_json::json!({ "strategy": req.strategy })),
            vec![GuardrailSuggestedTool {
                tool: "runs_combine".to_string(),
                args: Some(serde_json::json!({ "strategy": "ensemble" })),
            }],
        )
        .into_response();
    }
    let line_id = req
        .line_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| crate::lines::MAIN_LINE_ID.to_string());
    let store = match load_lines_store(&state, true) {
        Ok(s) => s,
        Err((status, body)) => return (status, body).into_response(),
    };
    if let Err((status, body)) = require_line_exists(&store, &line_id, &state.session_id) {
        return (status, body).into_response();
    }
    let (test_budget, compatibility_report, parent_infos) = {
        let idx = state.index.read().await;
        let budget = compute_test_budget(&idx);
        match validate_lineage_guards(&state, &idx, strategy, &req.parent_run_ids) {
            Ok((report, infos)) => (budget, report, infos),
            Err(resp) => return resp,
        }
    };
    if test_budget.used >= test_budget.limit && !req.acknowledge_test_reuse {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "test_budget_exhausted",
            format!(
                "Locked-test evaluation budget exhausted ({}/{} used for test set {}). Iterate on split='val', or pass acknowledge_test_reuse=true.",
                test_budget.used, test_budget.limit, test_budget.fingerprint
            ),
            Some(serde_json::json!({
                "test_eval_count": test_budget.used,
                "budget": test_budget.limit,
                "test_lock_fingerprint": test_budget.fingerprint,
            })),
            vec![GuardrailSuggestedTool {
                tool: "runs_combine".to_string(),
                args: Some(serde_json::json!({
                    "strategy": strategy.as_str(),
                    "parent_run_ids": req.parent_run_ids,
                    "acknowledge_test_reuse": true,
                })),
            }],
        )
        .into_response();
    }
    let (pose_model, bundle_dir_setting) = {
        let idx = state.index.read().await;
        let reg = idx.active_pose_model_id.as_ref().and_then(|aid| {
            idx.models.iter().find(|m| &m.model_id == aid).cloned()
        });
        (reg, idx.settings.bundle_dir.clone())
    };
    let Some(pose_model) = pose_model else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Register a local ONNX seeing model before combining parent runs.",
        );
    };
    let Some(pose_path_str) = pose_model.local_path.clone() else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "Registered pose model file not found on disk; register a local ONNX seeing model before combining parent runs.",
        );
    };
    if !FsPath::new(&pose_path_str).exists() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Registered pose model file not found on disk: {pose_path_str}."),
        );
    }
    let pose_model_id = pose_model.model_id.clone();
    let resolved_bundle_dir = state.resolve_bundle_dir(&bundle_dir_setting);
    let force_promote = req.force_promote.unwrap_or(false);
    let device_arg = resolved_device.clone();
    let epochs_req = req.epochs;
    let seed_req = req.seed;
    let config_json = combine_config_json(&req);
    let config_for_entry = req.config.clone();
    let parent_dirs: Vec<String> = compatibility_report
        .parent_run_ids
        .iter()
        .filter_map(|pid| {
            parent_infos
                .iter()
                .find(|i| i.run_id == *pid)
                .map(|i| i.run_dir.clone())
        })
        .collect();
    let parent_run_ids_bg = req.parent_run_ids.clone();
    let line_id_bg = line_id.clone();
    let strategy_bg = strategy.as_str().to_string();
    let inherited_epochs_bg = compatibility_report.inherited_epochs_total;
    let inference_cost_guard = serde_json::to_value(&compatibility_report.inference_cost)
        .unwrap_or(serde_json::Value::Null);
    let ancestry_summary_bg = serde_json::json!({
        "strategy": strategy.as_str(),
        "parent_run_ids": compatibility_report.parent_run_ids,
        "common_ancestors": compatibility_report.common_ancestors,
        "inherited_epochs_total": compatibility_report.inherited_epochs_total,
        "inherited_train_person_ids": compatibility_report.inherited_train_person_ids,
        "warnings": compatibility_report.warnings,
    });
    let rationale_bg = req
        .rationale
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("combine_runs", "train_benchmark")
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A training job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    let runs_root = state.data_dir.join("runs");
    let (run_id, videos_total, train_videos, test_videos) = {
        let mut idx = state.index.write().await;
        if !idx.test_split_locked {
            idx.test_split_locked = true;
            if let Err(e) = idx.save_atomic(&state.index_path) {
                drop(scope_guard);
                state.jobs.write().await.remove(&job_id);
                return json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to lock test split before combining runs: {e}"),
                );
            }
        }
        let rid = next_run_id(&idx.runs, &runs_root);
        let total = idx.videos.len();
        let tr = idx.videos.iter().filter(|v| v.split == Split::Train).count();
        let te = idx.videos.iter().filter(|v| v.split == Split::Test).count();
        (rid, total, tr, te)
    };
    let mut initial_stats = serde_json::Map::new();
    initial_stats.insert("run_id".to_string(), serde_json::json!(run_id));
    initial_stats.insert("device".to_string(), serde_json::json!(device_arg.clone()));
    initial_stats.insert("strategy".to_string(), serde_json::json!(strategy_bg.clone()));
    initial_stats.insert(
        "parent_run_ids".to_string(),
        serde_json::json!(parent_run_ids_bg.clone()),
    );
    state
        .set_job_stats(&job_id, serde_json::Value::Object(initial_stats))
        .await;

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let run_id_bg = run_id.clone();
    let test_fingerprint_bg = test_budget.fingerprint.clone();
    let pose_path_bg = pose_path_str.clone();
    let actor_bg = actor.clone();
    let test_adaptive_reuse_bg = req.acknowledge_test_reuse;
    let force_promote_bg = force_promote;
    let gpu_warning_bg2 = gpu_warning_bg.clone();
    let _ = &gpu_warning_bg2;

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        let _python_env_lock = python_env_lock;
        let acc_kind_bg = acc_kind_bg.clone();
        let acc_name_bg = acc_name_bg.clone();
        let pose_model_id_bg = pose_model_id.clone();
        let python = resolve_training_python(&state_bg.repo_root, &state_bg.data_dir);
        let live_artifacts_dir = state_bg.training_artifacts_dir();
        let run_dir = runs_root.join(&run_id_bg);
        let run_artifacts_dir = run_dir.join("artifacts");
        let run_bundle_dir = run_dir.join("bundle");
        let runtime_root = match crate::python_env::refresh_runtime_training_files(
            &state_bg.repo_root,
            &state_bg.data_dir,
        ) {
            Ok(root) => root,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Failed to refresh training runtime scripts: {e:#}"),
                    )
                    .await;
                return;
            }
        };
        let combine_script = runtime_root.join("training").join("combine_runs.py");
        let py_status =
            crate::python_env::inspect_python_env_under_lock(&state_bg.repo_root, &state_bg.data_dir);
        if !py_status.ready {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!(
                        "{} (run `motions setup python`, call `environment_setup_python`, or click Set Up Python Env in Settings)",
                        py_status.issue.unwrap_or_else(|| format!(
                            "Python training environment not ready at {}",
                            python.display()
                        ))
                    ),
                )
                .await;
            return;
        }
        if let Err(e) = fs::create_dir_all(&run_dir)
            .and_then(|_| fs::create_dir_all(&run_artifacts_dir))
            .and_then(|_| fs::create_dir_all(&run_bundle_dir))
        {
            state_bg
                .fail_job(
                    &job_id_bg,
                    format!("Failed to create snapshot directory {}: {e}", run_dir.display()),
                )
                .await;
            return;
        }
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Running,
                0.1,
                format!(
                    "Combining {} parent run(s) via strategy '{strategy_bg}' into snapshot {run_id_bg}...",
                    parent_run_ids_bg.len()
                ),
            )
            .await;
        let mut cmd = Command::new(&python);
        cmd.arg(&combine_script)
            .arg("--strategy")
            .arg(&strategy_bg)
            .arg("--index-path")
            .arg(&state_bg.index_path)
            .arg("--out-dir")
            .arg(&run_artifacts_dir)
            .arg("--bundle-dir")
            .arg(&run_bundle_dir)
            .arg("--pose-model")
            .arg(&pose_path_bg)
            .arg("--rubrics-dir")
            .arg(run_dir.join("rubrics_snapshot"))
            .arg("--profiles-dir")
            .arg(run_dir.join("profiles_snapshot"))
            .arg("--config-json")
            .arg(&config_json)
            .arg("--device")
            .arg(&device_arg);
        for parent_dir in &parent_dirs {
            cmd.arg("--parent-run-dir").arg(parent_dir);
        }
        if let Some(ep) = epochs_req {
            cmd.arg("--epochs").arg(ep.to_string());
        }
        if let Some(sd) = seed_req {
            cmd.arg("--seed").arg(sd.to_string());
        }
        cmd.arg("--line-id")
            .arg(&line_id_bg)
            .arg("--session-id")
            .arg(state_bg.session_id.as_str());
        let mut child = match cmd
            .envs(build_train_command_env())
            .current_dir(&runtime_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };
        let last_reason_code_json: std::sync::Arc<std::sync::Mutex<Option<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let stderr_handle = child.stderr.take().map(|stderr| {
            let st = state_bg.clone();
            let jid = job_id_bg.clone();
            let reason_slot = last_reason_code_json.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.starts_with('{')
                        && trimmed.contains("\"reason_code\"")
                        && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
                        && let Ok(mut slot) = reason_slot.lock()
                    {
                        *slot = Some(trimmed.to_string());
                    }
                    st.push_job_log(&jid, JobStatus::Running, 0.5, line).await;
                }
            })
        });
        let stdout_handle = child.stdout.take().map(|stdout| {
            let st = state_bg.clone();
            let jid = job_id_bg.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    st.push_job_log(&jid, JobStatus::Running, 0.5, line).await;
                }
            })
        });
        let combine_wait = tokio::select! {
            res = child.wait() => Some(res),
            _ = cancel.cancelled() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                None
            }
        };
        if let Some(h) = stdout_handle {
            let _ = h.await;
        }
        if let Some(h) = stderr_handle {
            let _ = h.await;
        }
        let Some(wait_res) = combine_wait else {
            let _ = fs::remove_dir_all(&run_dir);
            return;
        };
        match wait_res {
            Ok(s) if s.success() => {}
            Ok(s) => {
                let reason_json = last_reason_code_json
                    .lock()
                    .ok()
                    .and_then(|slot| slot.clone());
                let detail = reason_json.map(|j| format!(": {j}")).unwrap_or_default();
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(&job_id_bg, format!("combine_runs.py exited with {s}{detail}"))
                    .await;
                return;
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        }
        if cancel.is_cancelled() {
            let _ = fs::remove_dir_all(&run_dir);
            return;
        }
        let verify_target = run_bundle_dir.clone();
        match tokio::task::spawn_blocking(move || verify_bundle(&verify_target)).await {
            Ok(Ok(report)) => {
                if !report.parity_probe_ok {
                    let _ = fs::remove_dir_all(&run_dir);
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            "Combined bundle failed verification: parity_probe.json check did not pass (parity_probe_ok=false).".to_string(),
                        )
                        .await;
                    return;
                }
            }
            Ok(Err(e)) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Combined bundle failed verification: {e}"),
                    )
                    .await;
                return;
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(&job_id_bg, format!("Bundle verification task failed: {e}"))
                    .await;
                return;
            }
        }
        let report_path = run_artifacts_dir.join("benchmark_report.json");
        let parsed = match parse_benchmark_summary(&report_path) {
            Ok(p) => p,
            Err(e) => {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Combine finished, but parsing benchmark_report.json failed: {e}"),
                    )
                    .await;
                return;
            }
        };
        let report_value: serde_json::Value = fs::read(&report_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(serde_json::Value::Null);
        let inference_cost_value = report_value
            .get("inference_cost")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| inference_cost_guard.clone());
        let experimental = report_value
            .get("experimental")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let report_warnings: Vec<String> = report_value
            .get("warnings")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let actual_device =
            report_device_or_fallback(&report_value, &device_arg);
        let git_commit = detect_git_commit(&state_bg.repo_root);
        let live_bundle_exists = resolved_bundle_dir.join("manifest.json").is_file();
        let (decision, _prev_id, _prev_score) = {
            let idx = state_bg.index.read().await;
            let champ = idx
                .active_run_id
                .as_deref()
                .and_then(|aid| idx.runs.iter().find(|r| r.run_id == aid));
            let dec = decide_run_promotion(
                parsed.metrics.combined_score,
                champ,
                live_bundle_exists,
                force_promote_bg,
            );
            (dec, champ.map(|c| c.run_id.clone()), champ.map(|c| c.metrics.combined_score))
        };
        let mut loaded_bundle_ver: Option<String> = None;
        if decision.promote {
            state_bg
                .push_job_log(
                    &job_id_bg,
                    JobStatus::Running,
                    0.92,
                    format!("Promoting {run_id_bg} to live bundle ({})...", resolved_bundle_dir.display()),
                )
                .await;
            if let Err(e) = sync_dir_files(&run_bundle_dir, &resolved_bundle_dir) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Snapshot {run_id_bg} combined, but syncing to live bundle failed: {e}"),
                    )
                    .await;
                return;
            }
            if let Err(e) = sync_dir_files(&run_artifacts_dir, &live_artifacts_dir) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Snapshot {run_id_bg} combined, but syncing live benchmark artifacts failed: {e}"),
                    )
                    .await;
                return;
            }
            match state_bg.load_bundle_from(&resolved_bundle_dir) {
                Ok(ver) => loaded_bundle_ver = Some(ver),
                Err(e) => {
                    state_bg
                        .fail_job(
                            &job_id_bg,
                            format!(
                                "Combine finished, but loading the promoted bundle failed: {e}"
                            ),
                        )
                        .await;
                    return;
                }
            }
        }
        let entry = TrainingRunEntry {
            run_id: run_id_bg.clone(),
            created_at_ms: now_ms(),
            epochs: epochs_req.unwrap_or(0),
            selected_model: parsed.selected_model.clone(),
            metrics: parsed.metrics.clone(),
            videos_total,
            train_videos,
            test_videos,
            unique_people: parsed.unique_people,
            labels_used: parsed.labels_used,
            pose_model_id: pose_model_id_bg.clone(),
            git_commit: git_commit.clone(),
            run_dir: run_dir.display().to_string(),
            bundle_dir: run_bundle_dir.display().to_string(),
            status: if decision.promote {
                RunPromotionStatus::Promoted
            } else {
                RunPromotionStatus::KeptAsArchive
            },
            promotion_note: decision.note.clone(),
            method: "builtin".to_string(),
            method_sha256: None,
            method_config: config_for_entry.clone(),
            test_adaptive_reuse: test_adaptive_reuse_bg,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: parsed.selected_per_tag.clone(),
            device: Some(actual_device.clone()),
            accelerator: Some(RunAcceleratorInfo {
                kind: acc_kind_bg.clone(),
                name: acc_name_bg.clone(),
            }),
            session_id: Some(state_bg.session_id.clone()),
            line_id: line_id_bg.clone(),
            parent_run_ids: parent_run_ids_bg.clone(),
            strategy: strategy_bg.clone(),
            strategy_config: Some(serde_json::json!({
                "strategy": strategy_bg,
                "parent_run_ids": parent_run_ids_bg,
                "line_id": line_id_bg,
                "session_id": state_bg.session_id,
                "experimental": experimental,
                "warnings": report_warnings,
                "config": config_for_entry,
            })),
            inherited_epochs: Some(inherited_epochs_bg),
            ancestry_summary: Some(ancestry_summary_bg.clone()),
            inference_cost: Some(inference_cost_value.clone()),
        };
        let test_eval_count_after = {
            let mut idx = state_bg.index.write().await;
            if decision.promote {
                for r in idx.runs.iter_mut() {
                    if r.status == RunPromotionStatus::Promoted {
                        r.status = RunPromotionStatus::Superseded;
                    }
                }
                idx.active_run_id = Some(run_id_bg.clone());
            }
            let next_count = idx
                .test_eval_counts
                .get(&test_fingerprint_bg)
                .copied()
                .unwrap_or(0)
                + 1;
            idx.test_eval_counts
                .insert(test_fingerprint_bg.clone(), next_count);
            idx.runs.push(entry);
            if let Err(e) = idx.save_atomic(&state_bg.index_path) {
                state_bg
                    .fail_job(
                        &job_id_bg,
                        format!("Run {run_id_bg} combined, but failed to persist project_index.json: {e}"),
                    )
                    .await;
                return;
            }
            next_count
        };
        {
            let mut store = crate::lines::load_store(&state_bg.data_dir)
                .ok()
                .flatten()
                .unwrap_or(crate::lines::ExperimentLinesStore {
                    version: 1,
                    lines: Vec::new(),
                });
            let _ = crate::lines::set_latest_run_id(&mut store, &line_id_bg, &run_id_bg);
            if let Some(rationale) = rationale_bg.as_deref() {
                let _ = crate::lines::append_decision(
                    &mut store,
                    &line_id_bg,
                    &actor_bg,
                    rationale,
                    parent_run_ids_bg.clone(),
                    Some(strategy_bg.clone()),
                );
            }
            if let Err(e) = crate::lines::save_store_atomic(&state_bg.data_dir, &store) {
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Running,
                        0.97,
                        format!("Warning: failed to persist experiment lines: {e:#}"),
                    )
                    .await;
            }
        }
        let final_stats = serde_json::json!({
            "run_id": run_id_bg,
            "device": actual_device,
            "promoted": decision.promote,
            "status": if decision.promote { "promoted" } else { "kept_as_archive" },
            "selected_model": parsed.selected_model.clone(),
            "combined_score": parsed.metrics.combined_score,
            "strategy": strategy_bg,
            "line_id": line_id_bg,
            "parent_run_ids": parent_run_ids_bg,
            "inherited_epochs": inherited_epochs_bg,
            "inference_cost": inference_cost_value,
            "experimental": experimental,
            "warnings": report_warnings,
            "git_commit": git_commit,
            "bundle_version": loaded_bundle_ver,
            "promotion_note": decision.note,
            "test_eval_count_after": test_eval_count_after,
        });
        state_bg.set_job_stats(&job_id_bg, final_stats).await;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                format!("Combine run {run_id_bg} complete."),
            )
            .await;
    });

    if wait_requested(&req) {
        let timeout = req.timeout_secs.unwrap_or(120);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout);
        loop {
            let (status, stats) = {
                let jobs = state.jobs.read().await;
                match jobs.get(&job_id) {
                    Some(j) => (j.status.clone(), j.stats.clone()),
                    None => (JobStatus::Failed, None),
                }
            };
            if status.is_terminal() {
                if status == JobStatus::Succeeded {
                    return (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "job_id": job_id,
                            "run_id": run_id,
                            "status": "succeeded",
                            "stats": stats,
                        })),
                    )
                        .into_response();
                }
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "job_id": job_id,
                        "run_id": run_id,
                        "status": status.as_str(),
                        "stats": stats,
                    })),
                )
                    .into_response();
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        return (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "job_id": job_id,
                "run_id": run_id,
                "status": "running",
                "timed_out_waiting": true,
            })),
        )
            .into_response();
    }
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "job_id": job_id, "run_id": run_id })),
    )
        .into_response()
}

fn wait_requested(req: &CombineRunsRequest) -> bool {
    req.wait.unwrap_or(false)
}

#[derive(Debug, Deserialize, Serialize, Clone)]
struct ImportDotsKeypoint {
    x: f32,
    y: f32,
    score: f32,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
struct ImportDotsFrame {
    timestamp_ms: u64,
    keypoints: Vec<ImportDotsKeypoint>,
}

#[derive(Debug, Deserialize)]
struct ImportDotsSource {
    model_id: String,
    model_version: String,
    licence: String,
    #[serde(default)]
    commercial_ok: bool,
    #[serde(default)]
    model_sha256: Option<String>,
    source_skeleton_name: String,
    #[serde(default)]
    score_divisor: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct ImportDotsRequest {
    video_id: String,
    source: ImportDotsSource,
    coordinate_space: String,
    joint_map: BTreeMap<String, usize>,
    #[serde(default)]
    target_skeleton_id: Option<SkeletonId>,
    frames: Vec<ImportDotsFrame>,
    #[serde(default)]
    overwrite: bool,
}

fn is_lowercase_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

async fn start_import_dots_job(
    State(state): State<AppState>,
    payload: Result<Json<ImportDotsRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(json) => json,
        Err(err) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid import-dots request body: {err}"),
            );
        }
    };
    // Validate video and dimensions.
    let video = {
        let idx = state.index.read().await;
        idx.videos.iter().find(|v| v.video_id == req.video_id).cloned()
    };
    let Some(video) = video else {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("video '{}' not found in project index", req.video_id),
        );
    };
    if video.width == 0 || video.height == 0 {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "video '{}' has unknown dimensions ({}x{}); width and height must be > 0",
                video.video_id, video.width, video.height
            ),
        );
    }
    if req.source.licence.trim().is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "source.licence is required and must be non-empty",
        );
    }
    if req.source.model_id.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "source.model_id is required");
    }
    if req.source.model_version.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "source.model_version is required");
    }
    if req.source.source_skeleton_name.trim().is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "source.source_skeleton_name is required",
        );
    }
    let coord_space_normalized = match req.coordinate_space.trim().to_ascii_lowercase().as_str() {
        "normalized" => true,
        "pixels" => false,
        other => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid coordinate_space '{other}' (expected 'normalized' or 'pixels')"),
            );
        }
    };
    let coord_space_str = if coord_space_normalized { "normalized" } else { "pixels" };
    if req.frames.is_empty() || req.frames.len() > 20_000 {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "frames must contain between 1 and 20000 frames (got {})",
                req.frames.len()
            ),
        );
    }
    for i in 1..req.frames.len() {
        if req.frames[i].timestamp_ms <= req.frames[i - 1].timestamp_ms {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "non_monotonic_timestamps: frame {i} timestamp_ms {} must be strictly greater than frame {} timestamp_ms {}",
                    req.frames[i].timestamp_ms,
                    i - 1,
                    req.frames[i - 1].timestamp_ms
                ),
            );
        }
    }
    let frame_kp_count = req.frames[0].keypoints.len();
    for (i, frame) in req.frames.iter().enumerate() {
        if frame.keypoints.len() != frame_kp_count {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "ragged frames: frame {i} has {} keypoints, expected uniform {} from frame 0",
                    frame.keypoints.len(),
                    frame_kp_count
                ),
            );
        }
    }
    let target_skeleton = req.target_skeleton_id.unwrap_or(SkeletonId::Coco17);
    let joint_names = target_skeleton.joint_names();
    let bad_keys: Vec<&str> = req
        .joint_map
        .keys()
        .map(String::as_str)
        .filter(|k| !joint_names.contains(k))
        .collect();
    if !bad_keys.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "joint_map contains unknown joint name(s) for skeleton {:?}: {}",
                target_skeleton,
                bad_keys.join(", ")
            ),
        );
    }
    if let Some(max_idx) = req.joint_map.values().copied().max()
        && max_idx >= frame_kp_count
    {
        let offending: Vec<String> = req
            .joint_map
            .iter()
            .filter(|(_, idx)| **idx >= frame_kp_count)
            .map(|(joint, idx)| format!("{joint}={idx}"))
            .collect();
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "joint_map source index out of range for frame keypoint count {frame_kp_count}: {}",
                offending.join(", ")
            ),
        );
    }
    let score_divisor = req.source.score_divisor.unwrap_or(1.0);
    if !score_divisor.is_finite() || score_divisor <= 0.0 {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "source.score_divisor must be finite and > 0 (got {score_divisor})"
            ),
        );
    }
    for (fi, frame) in req.frames.iter().enumerate() {
        for (ki, kp) in frame.keypoints.iter().enumerate() {
            if !kp.x.is_finite() || !kp.y.is_finite() || !kp.score.is_finite() {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "non-finite keypoint value at frame {fi} keypoint {ki}: x={}, y={}, score={}",
                        kp.x, kp.y, kp.score
                    ),
                );
            }
            let scaled = kp.score / score_divisor;
            if !scaled.is_finite() || !(0.0..=1.0).contains(&scaled) {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "keypoint score {} at frame {fi} keypoint {ki} scales to {scaled} which is outside 0.0..=1.0 after dividing by score_divisor={score_divisor}; pass an explicit source.score_divisor (e.g. 100.0 for 0-100 scores) so scores normalize to 0..=1",
                        kp.score
                    ),
                );
            }
        }
    }

    let dot_path = state
        .data_dir
        .join("dots")
        .join(format!("{}.json", video.video_id));
    let existing_dot = video
        .dot_table_path
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty() && FsPath::new(p).is_file())
        .is_some()
        || dot_path.is_file();
    if existing_dot && !req.overwrite {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "video '{}' already has a dot table; pass overwrite=true to replace it",
                video.video_id
            ),
        );
    }

    let (job_id, scope_guard) = match state
        .try_create_exclusive_job("import_dots", "extract_dots")
        .await
    {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": format!("A dot extraction/import job is already running (job_id: {active_job_id})"),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    {
        let _guard = scope_guard;
        state
            .push_job_log(
                &job_id,
                JobStatus::Running,
                0.2,
                format!(
                    "Importing {} external landmark frame(s) for {}...",
                    req.frames.len(),
                    video.video_id
                ),
            )
            .await;

        // Raw frames JSON sidecar + provenance hash.
        let frames_bytes = match serde_json::to_vec(&req.frames) {
            Ok(b) => b,
            Err(e) => {
                state.fail_job(&job_id, format!("serialize raw frames: {e}")).await;
                return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        };
        let mut hasher = Sha256::new();
        hasher.update(&frames_bytes);
        let source_landmarks_sha256 = format!("{:x}", hasher.finalize());

        let (pose_model_id, pose_model_sha256) =
            if let Some(raw_sha) = req.source.model_sha256.as_deref() {
                let sha = raw_sha.trim();
                if !is_lowercase_sha256_hex(sha) {
                    state
                        .fail_job(
                            &job_id,
                            "source.model_sha256 must be 64 lowercase hex characters".to_string(),
                        )
                        .await;
                    return json_err(
                        StatusCode::BAD_REQUEST,
                        "source.model_sha256 must be 64 lowercase hex characters",
                    );
                }
                (req.source.model_id.clone(), sha.to_string())
            } else {
                let mut descriptor: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
                descriptor.insert("external_model_id", serde_json::json!(req.source.model_id));
                descriptor.insert("model_version", serde_json::json!(req.source.model_version));
                descriptor.insert(
                    "source_skeleton_name",
                    serde_json::json!(req.source.source_skeleton_name),
                );
                descriptor.insert("joint_map", serde_json::json!(req.joint_map));
                descriptor.insert("coordinate_space", serde_json::json!(coord_space_str));
                descriptor.insert("score_divisor", serde_json::json!(score_divisor));
                let bytes = serde_json::to_vec(&descriptor).unwrap_or_default();
                let mut h = Sha256::new();
                h.update(bytes);
                let sha = format!("{:x}", h.finalize());
                (format!("external:{}", req.source.model_id), sha)
            };

        let raw_dir = state.data_dir.join("dots_raw");
        if let Err(e) = fs::create_dir_all(&raw_dir) {
            state.fail_job(&job_id, e.to_string()).await;
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        let raw_path = raw_dir.join(format!(
            "{}_{}.json",
            video.video_id, source_landmarks_sha256
        ));
        if !raw_path.is_file() {
            let tmp = raw_path.with_extension("json.tmp");
            if let Err(e) = fs::write(&tmp, &frames_bytes).and_then(|_| fs::rename(&tmp, &raw_path))
            {
                let _ = fs::remove_file(&tmp);
                state.fail_job(&job_id, e.to_string()).await;
                return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }

        let width = video.width as f32;
        let height = video.height as f32;
        let canonical_names: Vec<String> =
            target_skeleton.joint_names().iter().map(|s| s.to_string()).collect();
        let mut frames = Vec::with_capacity(req.frames.len());
        for (i, frame) in req.frames.iter().enumerate() {
            let mut keypoints = Vec::with_capacity(canonical_names.len());
            for joint in target_skeleton.joint_names() {
                if let Some(&src_idx) = req.joint_map.get(*joint) {
                    let kp = &frame.keypoints[src_idx];
                    let x = if coord_space_normalized {
                        kp.x * width
                    } else {
                        kp.x
                    };
                    let y = if coord_space_normalized {
                        kp.y * height
                    } else {
                        kp.y
                    };
                    let score = (kp.score / score_divisor).clamp(0.0, 1.0);
                    keypoints.push(motions_core::Keypoint::new(x, y, score));
                } else {
                    keypoints.push(motions_core::Keypoint::new(0.0, 0.0, 0.0));
                }
            }
            frames.push(DotTableFrame {
                frame_index: i as u64,
                timestamp_ms: frame.timestamp_ms,
                person_bbox: None,
                keypoints,
            });
        }
        let duration_ms = req.frames.last().map(|f| f.timestamp_ms).unwrap_or(0);
        let table = DotTable {
            header: DotTableHeader {
                video_id: video.video_id.clone(),
                person_id: video.person_id.clone(),
                source_fps: video.fps,
                width: video.width,
                height: video.height,
                duration_ms,
                skeleton_id: target_skeleton,
                joint_names: canonical_names,
                coordinate_space: CoordinateSpace::Pixels,
                pose_model_id: pose_model_id.clone(),
                pose_model_version: req.source.model_version.clone(),
                pose_model_sha256: pose_model_sha256.clone(),
                detector_model_id: None,
                detector_model_sha256: None,
                source_joint_map: Some(req.joint_map.clone()),
                source_landmarks_sha256: Some(source_landmarks_sha256.clone()),
                source_video_sha256: None,
                extraction_config_fingerprint: None,
            },
            frames,
        };
        if let Err(e) = write_dot_table(&dot_path, &table) {
            state.fail_job(&job_id, e.to_string()).await;
            return json_err(StatusCode::BAD_REQUEST, e.to_string());
        }
        let dot_path_str = dot_path.display().to_string();
        let raw_path_str = raw_path.display().to_string();
        let frame_count = table.frames.len();
        {
            let mut idx = state.index.write().await;
            if let Some(v) = idx
                .videos
                .iter_mut()
                .find(|v| v.video_id == video.video_id)
            {
                v.dot_table_path = Some(dot_path_str.clone());
                v.reps_proposed = false;
            }
            idx.mark_step_updated("dots");
            if let Err(e) = idx.save_atomic(&state.index_path) {
                state.fail_job(&job_id, e.to_string()).await;
                return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }
        let result = serde_json::json!({
            "video_id": video.video_id,
            "dot_table_path": dot_path_str,
            "raw_landmarks_path": raw_path_str,
            "pose_model_id": pose_model_id,
            "pose_model_sha256": pose_model_sha256,
            "source_landmarks_sha256": source_landmarks_sha256,
            "frame_count": frame_count,
        });
        state.set_job_stats(&job_id, result.clone()).await;
        state
            .push_job_log(
                &job_id,
                JobStatus::Succeeded,
                1.0,
                format!(
                    "Imported {frame_count} external landmark frame(s) for {} (pose_model_id={}{}).",
                    video.video_id,
                    pose_model_id,
                    if req.source.commercial_ok { ", commercial_ok=true" } else { "" }
                ),
            )
            .await;
        let mut response = result;
        if let Some(obj) = response.as_object_mut() {
            obj.insert("job_id".to_string(), serde_json::json!(job_id));
        }
        (StatusCode::ACCEPTED, Json(response)).into_response()
    }
}

async fn ws_job_logs(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    ws.on_upgrade(move |socket| handle_job_ws(socket, state, id))
}

async fn ws_activity(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_activity_ws(socket, state))
}

async fn handle_activity_ws(mut socket: WebSocket, state: AppState) {
    // Subscribe before building the snapshot so no event fired in between is missed.
    let mut live_rx = state.live_tx.subscribe();
    let mut job_rx = state.job_tx.subscribe();

    let jobs_snapshot: Vec<serde_json::Value> = {
        let mut all: Vec<JobRecord> = state.jobs.read().await.values().cloned().collect();
        all.sort_by(|a, b| {
            b.created_at_ms
                .cmp(&a.created_at_ms)
                .then_with(|| b.job_id.cmp(&a.job_id))
        });
        let mut picked: Vec<JobRecord> = all
            .iter()
            .filter(|j| !j.status.is_terminal())
            .cloned()
            .collect();
        if let Some(latest_terminal) = all.into_iter().find(|j| j.status.is_terminal()) {
            picked.push(latest_terminal);
        }
        picked
            .into_iter()
            .map(|mut j| {
                if j.logs.len() > 200 {
                    let keep_from = j.logs.len() - 200;
                    j.logs = j.logs.split_off(keep_from);
                }
                let step_id = job_kind_to_step_id(&j.kind);
                let mut val = serde_json::to_value(&j).unwrap_or_default();
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "step_id".to_string(),
                        step_id
                            .map(|s| serde_json::Value::String(s.to_string()))
                            .unwrap_or(serde_json::Value::Null),
                    );
                }
                val
            })
            .collect()
    };
    let leases_snapshot = state.active_leases_snapshot().await;
    let init_msg = serde_json::json!({
        "type": "snapshot",
        "jobs": jobs_snapshot,
        "leases": leases_snapshot,
    });
    if socket
        .send(Message::Text(init_msg.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            live_evt = live_rx.recv() => {
                match live_evt {
                    Ok(evt) => {
                        let Ok(text) = serde_json::to_string(&evt) else { continue; };
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let leases = state.active_leases_snapshot().await;
                        let Ok(text) = serde_json::to_string(&LiveEvent::Leases { leases }) else {
                            continue;
                        };
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            job_evt = job_rx.recv() => {
                match job_evt {
                    Ok(evt) => {
                        let (kind, run_id) = {
                            let jobs = state.jobs.read().await;
                            match jobs.get(&evt.job_id) {
                                Some(j) => (
                                    Some(j.kind.clone()),
                                    j.stats
                                        .as_ref()
                                        .and_then(|s| s.get("run_id"))
                                        .and_then(|v| v.as_str())
                                        .map(str::to_string),
                                ),
                                None => (None, None),
                            }
                        };
                        let step_id = kind.as_deref().and_then(job_kind_to_step_id);
                        let msg = serde_json::json!({
                            "type": "job",
                            "event": evt,
                            "kind": kind,
                            "step_id": step_id,
                            "run_id": run_id,
                        });
                        if socket.send(Message::Text(msg.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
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
    let path = state.benchmark_report_path();
    match fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => Json(v).into_response(),
            Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        },
        Err(_) => json_err(StatusCode::NOT_FOUND, "benchmark report not generated yet"),
    }
}

#[derive(Debug, Deserialize, Default)]
struct ListRunsQuery {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
    /// ADR-038 v2: filter runs to one experiment line.
    #[serde(default)]
    line_id: Option<String>,
    /// ADR-038 v2: filter runs to one lineage strategy.
    #[serde(default)]
    strategy: Option<String>,
}

async fn list_runs(
    State(state): State<AppState>,
    query: Result<Query<ListRunsQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let (active_run_id, mut runs, test_budget) = {
        let idx = state.index.read().await;
        (
            idx.active_run_id.clone(),
            idx.runs.clone(),
            compute_test_budget(&idx),
        )
    };
    // ADR-038 v2 optional line/strategy filters (absent = legacy behavior).
    let line_filter = q
        .line_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let strategy_filter = q
        .strategy
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(line) = &line_filter {
        runs.retain(|r| &r.line_id == line);
    }
    if let Some(strategy) = &strategy_filter {
        runs.retain(|r| &r.strategy == strategy);
    }
    runs.reverse(); // newest first
    let total = runs.len();
    let offset = q.offset.unwrap_or(0);
    let limit = q.limit.unwrap_or(50).clamp(1, 200);
    let slice: Vec<TrainingRunEntry> = runs.into_iter().skip(offset).take(limit).collect();
    Json(serde_json::json!({
        "active_run_id": active_run_id,
        "total": total,
        "offset": offset,
        "limit": limit,
        "runs": slice,
        "test_budget": test_budget,
    }))
    .into_response()
}

async fn get_run(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (run, active_run_id, lineage_info) = {
        let idx = state.index.read().await;
        let found = idx.runs.iter().find(|r| r.run_id == id).cloned();
        let info = found.as_ref().map(|run| {
            let infos = build_parent_run_infos(&idx);
            let by_id: BTreeMap<String, &crate::lineage::ParentRunInfo> = infos
                .iter()
                .map(|info| (info.run_id.clone(), info))
                .collect();
            let ancestors = crate::lineage::compute_ancestors(&run.run_id, &by_id);
            let inherited_people: BTreeSet<String> = ancestors
                .iter()
                .filter_map(|aid| by_id.get(aid))
                .flat_map(|info| info.train_person_ids.iter().cloned())
                .collect();
            let (expected_pose, expected_skeleton, expected_bridge) =
                current_compat_expectations(&idx);
            let own = by_id.get(&run.run_id).copied();
            let compatible_now = own.is_some_and(|info| {
                expected_pose
                    .as_deref()
                    .is_none_or(|e| info.pose_model_sha256.as_deref() == Some(e))
                    && expected_skeleton
                        .as_deref()
                        .is_none_or(|e| info.skeleton_id.as_deref() == Some(e))
                    && expected_bridge
                        .as_deref()
                        .is_none_or(|e| info.bridge_version.as_deref() == Some(e))
            });
            serde_json::json!({
                "run_id": run.run_id,
                "session_id": run.session_id,
                "line_id": run.line_id,
                "strategy": run.strategy,
                "parent_run_ids": run.parent_run_ids,
                "ancestors": ancestors.into_iter().collect::<Vec<_>>(),
                "inherited_train_people": inherited_people.into_iter().collect::<Vec<_>>(),
                "compatibility": {
                    "pose_model_sha256": own.and_then(|i| i.pose_model_sha256.clone()),
                    "skeleton_id": own.and_then(|i| i.skeleton_id.clone()),
                    "bridge_version": own.and_then(|i| i.bridge_version.clone()),
                    "active_pose_model_id": idx.active_pose_model_id,
                    "expected_pose_model_sha256": expected_pose,
                    "expected_skeleton_id": expected_skeleton,
                    "expected_bridge_version": expected_bridge,
                    "compatible_with_current": compatible_now,
                },
            })
        });
        (found, idx.active_run_id.clone(), info)
    };
    let Some(run) = run else {
        return json_err(StatusCode::NOT_FOUND, format!("Training run '{id}' not found."));
    };
    let report_path = PathBuf::from(&run.run_dir)
        .join("artifacts")
        .join("benchmark_report.json");
    let benchmark_report: Option<serde_json::Value> = fs::read_to_string(&report_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    Json(serde_json::json!({
        "run": run,
        "is_active": active_run_id.as_deref() == Some(id.as_str()),
        "benchmark_report": benchmark_report,
        "lineage_info": lineage_info.unwrap_or(serde_json::Value::Null),
    }))
    .into_response()
}

async fn promote_run(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if let Ok(scopes) = state.active_job_scopes.lock()
        && let Some(active_job_id) = scopes.get("train_benchmark")
    {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": format!("Cannot promote run while training job {active_job_id} is running."),
                "active_job_id": active_job_id,
            })),
        )
            .into_response();
    }

    let (run_opt, bundle_dir_setting) = {
        let idx = state.index.read().await;
        (
            idx.runs.iter().find(|r| r.run_id == id).cloned(),
            idx.settings.bundle_dir.clone(),
        )
    };
    let Some(run) = run_opt else {
        return json_err(StatusCode::NOT_FOUND, format!("Training run '{id}' not found."));
    };
    if run.external_dots_only {
        return guardrail_error(
            StatusCode::BAD_REQUEST,
            "external_dots_not_shippable",
            format!(
                "Run '{id}' was trained on research/offline-only external landmark dots and cannot be promoted to the live shipping bundle. Register a matching ONNX seeing model and re-extract dot tables, then train again."
            ),
            Some(serde_json::json!({
                "run_id": id,
                "external_dots_only": true,
            })),
            vec![
                GuardrailSuggestedTool {
                    tool: "models_register".to_string(),
                    args: Some(serde_json::json!({})),
                },
                GuardrailSuggestedTool {
                    tool: "models_catalog".to_string(),
                    args: None,
                },
                GuardrailSuggestedTool {
                    tool: "extract_dots".to_string(),
                    args: Some(serde_json::json!({
                        "reextract_mismatched": true,
                        "wait": false
                    })),
                },
            ],
        )
        .into_response();
    }
    let src_bundle_dir = PathBuf::from(&run.bundle_dir);
    if !src_bundle_dir.join("manifest.json").is_file() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Snapshot bundle for run '{id}' is missing manifest.json at {}",
                src_bundle_dir.display()
            ),
        );
    }

    // Verify snapshot integrity before touching live bundle/.
    let verify_target = src_bundle_dir.clone();
    match tokio::task::spawn_blocking(move || verify_bundle(&verify_target)).await {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("Snapshot bundle for run '{id}' failed verification: {e}"),
            );
        }
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }

    let live_bundle_dir = state.resolve_bundle_dir(&bundle_dir_setting);
    if let Err(e) = sync_dir_files(&src_bundle_dir, &live_bundle_dir) {
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to sync run '{id}' bundle into live bundle dir: {e}"),
        );
    }
    let src_artifacts_dir = PathBuf::from(&run.run_dir).join("artifacts");
    let live_artifacts_dir = state.training_artifacts_dir();
    if src_artifacts_dir.is_dir() {
        let _ = sync_dir_files(&src_artifacts_dir, &live_artifacts_dir);
    }

    let bundle_version = match state.load_bundle_from(&live_bundle_dir) {
        Ok(ver) => ver,
        Err(e) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("Synced run '{id}', but loading bundle failed: {e}"),
            );
        }
    };

    let updated_run = {
        let mut idx = state.index.write().await;
        let mut out = None;
        for r in idx.runs.iter_mut() {
            if r.run_id == id {
                r.status = RunPromotionStatus::Promoted;
                r.promotion_note = format!(
                    "Manually promoted to live bundle (locked-test score {:.3}).",
                    r.metrics.combined_score
                );
                out = Some(r.clone());
            } else if r.status == RunPromotionStatus::Promoted {
                r.status = RunPromotionStatus::Superseded;
            }
        }
        idx.active_run_id = Some(id.clone());
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        out
    };

    Json(serde_json::json!({
        "promoted": true,
        "active_run_id": id,
        "bundle_version": bundle_version,
        "run": updated_run,
    }))
    .into_response()
}

async fn delete_run(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if let Ok(scopes) = state.active_job_scopes.lock()
        && let Some(active_job_id) = scopes.get("train_benchmark")
    {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": format!("Cannot delete run while training job {active_job_id} is running."),
                "active_job_id": active_job_id,
            })),
        )
            .into_response();
    }

    let removed_dir = {
        let mut idx = state.index.write().await;
        if idx.active_run_id.as_deref() == Some(id.as_str()) {
            return json_err(
                StatusCode::CONFLICT,
                format!(
                    "Cannot delete active live champion run '{id}'. Promote another run first."
                ),
            );
        }
        let Some(pos) = idx.runs.iter().position(|r| r.run_id == id) else {
            return json_err(StatusCode::NOT_FOUND, format!("Training run '{id}' not found."));
        };
        let entry = idx.runs.remove(pos);
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        PathBuf::from(entry.run_dir)
    };

    // Only delete on disk if the snapshot lives inside `<data_dir>/runs/`.
    let runs_root = state.data_dir.join("runs");
    if let (Ok(canon_root), Ok(canon_target)) =
        (fs::canonicalize(&runs_root), fs::canonicalize(&removed_dir))
        && canon_target.starts_with(&canon_root)
        && canon_target != canon_root
    {
        let _ = fs::remove_dir_all(&canon_target);
    }

    Json(serde_json::json!({
        "deleted": true,
        "run_id": id,
    }))
    .into_response()
}

#[derive(Debug, Deserialize, Default)]
struct VerifyBundleQuery {
    #[serde(default)]
    dir: Option<String>,
}

async fn api_verify_bundle(
    State(state): State<AppState>,
    query: Result<Query<VerifyBundleQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let custom_dir = match query {
        Ok(Query(q)) => q
            .dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let dir_str = match custom_dir {
        Some(d) => d,
        None => state.index.read().await.settings.bundle_dir.clone(),
    };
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
        (
            "distinct_models_for_consensus",
            "bool",
            None,
            None,
            None,
            "When true, agent label consensus only promotes to accepted when agreeing votes span at least consensus_min_votes distinct model strings.",
        ),
        (
            "max_test_evals_per_lock",
            "int",
            Some(serde_json::json!(1)),
            Some(serde_json::json!(1000)),
            None,
            "Maximum number of locked-test evaluations allowed per frozen test set fingerprint before an explicit acknowledge_test_reuse override is required; must be between 1 and 1000.",
        ),
        (
            "allow_custom_training_methods",
            "bool",
            None,
            None,
            None,
            "Allow train_start to execute custom Python training methods saved under <data_dir>/methods/. When enabled, custom methods run as trusted local Python code with your OS user permissions (this is not an OS security sandbox). Requires a loopback-only server bind; default false.",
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

fn merge_json_values(base: &mut serde_json::Value, patch: &serde_json::Value) {
    match (base, patch) {
        (serde_json::Value::Object(base_map), serde_json::Value::Object(patch_map)) => {
            for (k, v) in patch_map {
                match base_map.get_mut(k) {
                    Some(existing) if existing.is_object() && v.is_object() => {
                        merge_json_values(existing, v);
                    }
                    _ => {
                        base_map.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (base_slot, patch_val) => {
            *base_slot = patch_val.clone();
        }
    }
}

async fn update_settings(
    State(state): State<AppState>,
    query: Result<Query<UpdateSettingsQuery>, axum::extract::rejection::QueryRejection>,
    payload: Result<Json<serde_json::Value>, JsonRejection>,
) -> Response {
    let dry_run = query.ok().is_some_and(|q| q.0.dry_run);
    let Json(patch) = match payload {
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
    if !patch.is_object() {
        let msg = "invalid settings body: expected a JSON object".to_string();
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
    let old_settings = state.index.read().await.settings.clone();
    let old_json = serde_json::to_value(&old_settings).unwrap_or_default();
    let mut merged_json = old_json.clone();
    merge_json_values(&mut merged_json, &patch);
    let settings: WorkbenchSettings = match serde_json::from_value(merged_json) {
        Ok(s) => s,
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
    let engine = req.engine.trim().to_ascii_lowercase();
    let exercise_id = req.exercise_id.trim().to_string();
    let baseline_exercise = match validate_evaluation_exercise(&engine, &exercise_id) {
        Ok(ex) => ex,
        Err((status, msg)) => return json_err(status, msg),
    };
    let (bridge_cfg, min_score, all_videos) = {
        let idx = state.index.read().await;
        (
            idx.settings.bridge.clone(),
            idx.settings.bridge.min_keypoint_score,
            idx.videos.clone(),
        )
    };
    let profile = match load_layered_profile(&state, &exercise_id).await {
        Ok(p) => p.map(|(profile, _)| profile),
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to load profile '{exercise_id}': {e}"),
            );
        }
    };
    let needs_reference_profile = profile
        .as_ref()
        .is_some_and(|p| p.faults.iter().any(|f| f.reference_rule.is_some()));
    let reference_profile = if needs_reference_profile {
        let videos_for_refs = all_videos;
        let ex_for_refs = exercise_id.clone();
        let profile_for_refs = profile.clone();
        tokio::task::spawn_blocking(move || {
            evidence::compute_reference_pose_profile(
                &videos_for_refs,
                &ex_for_refs,
                None,
                profile_for_refs.as_ref(),
                min_score,
                &RepFinderConfig::default(),
            )
            .ok()
            .flatten()
        })
        .await
        .ok()
        .flatten()
    } else {
        None
    };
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
    let rolling_start = window
        .end_timestamp_ms
        .saturating_sub(window.window_config.duration_ms);
    let rolling_end = window.end_timestamp_ms;
    let code_faults = || {
        compute_live_rubric_code_faults(
            profile.as_ref(),
            &exercise_id,
            &req.frames,
            rolling_start,
            rolling_end,
            req.skeleton_id,
            min_score,
            reference_profile.as_ref(),
        )
    };

    if engine == "onnx" {
        let mut guard = state.judging.lock().expect("judging mutex");
        let Some(backend) = guard.as_mut() else {
            return json_err(
                StatusCode::BAD_REQUEST,
                "No trained ONNX judging bundle is loaded. Complete Training Steps 1–5 to train and export a model first.",
            );
        };
        return match backend.evaluate_window(&exercise_id, &window) {
            Ok(out) => {
                let value = serde_json::to_value(&out)
                    .unwrap_or_else(|_| serde_json::json!({ "error": "failed to serialize evaluation" }));
                Json(attach_rubric_code_faults(value, code_faults())).into_response()
            }
            Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }

    let Some(exercise) = baseline_exercise else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "baseline engine requires one of the starter exercises".to_string(),
        );
    };
    let mut eval = AngleRuleEvaluator::new(exercise);
    let out = eval.evaluate_window(&window);
    let value = serde_json::to_value(&out)
        .unwrap_or_else(|_| serde_json::json!({ "error": "failed to serialize evaluation" }));
    Json(attach_rubric_code_faults(value, code_faults())).into_response()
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
    let mut session_profile: Option<ExerciseProfile> = None;
    let mut session_reference_profile: Option<BTreeMap<String, f32>> = None;
    let mut session_min_score: f32 = 0.3;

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

        let engine = parsed.engine.trim().to_ascii_lowercase();
        if let Err((_, msg)) =
            validate_evaluation_exercise(&engine, &parsed.exercise_id)
        {
            let err = serde_json::to_string(&LiveErrorMessage { error: msg })
                .unwrap_or_default();
            let _ = socket.send(Message::Text(err.into())).await;
            continue;
        }
        let exercise_id = parsed.exercise_id.trim().to_string();

        // Recreate the session (and reset baseline counters) whenever the incoming
        // exercise_id, engine, or geometry changes mid-connection.
        let needs_recreate = session.as_ref().is_none_or(|s| {
            s.exercise_id != exercise_id
                || s.engine != engine
                || s.width != parsed.frame_width
                || s.height != parsed.frame_height
                || s.skeleton_id != parsed.skeleton_id
        });
        if needs_recreate {
            if engine == "onnx" {
                let mut guard = state.judging.lock().expect("judging mutex");
                if let Some(backend) = guard.as_mut() {
                    backend.reset_counters();
                }
            }
            let (bridge_cfg, min_score, all_videos) = {
                let idx = state.index.read().await;
                (
                    idx.settings.bridge.clone(),
                    idx.settings.bridge.min_keypoint_score,
                    idx.videos.clone(),
                )
            };
            let profile = match load_layered_profile(&state, &exercise_id).await {
                Ok(p) => p.map(|(profile, _)| profile),
                Err(e) => {
                    let err = serde_json::to_string(&LiveErrorMessage {
                        error: format!("failed to load profile '{exercise_id}': {e}"),
                    })
                    .unwrap_or_default();
                    let _ = socket.send(Message::Text(err.into())).await;
                    continue;
                }
            };
            let needs_reference_profile = profile
                .as_ref()
                .is_some_and(|p| p.faults.iter().any(|f| f.reference_rule.is_some()));
            let reference_profile = if needs_reference_profile {
                let videos_for_refs = all_videos;
                let ex_for_refs = exercise_id.clone();
                let profile_for_refs = profile.clone();
                tokio::task::spawn_blocking(move || {
                    evidence::compute_reference_pose_profile(
                        &videos_for_refs,
                        &ex_for_refs,
                        None,
                        profile_for_refs.as_ref(),
                        min_score,
                        &RepFinderConfig::default(),
                    )
                    .ok()
                    .flatten()
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            };
            session = Some(LiveSession::new(
                exercise_id.clone(),
                engine.clone(),
                parsed.frame_width,
                parsed.frame_height,
                parsed.skeleton_id,
                bridge_cfg,
            ));
            session_profile = profile;
            session_reference_profile = reference_profile;
            session_min_score = min_score;
        }

        let s = session.as_mut().expect("session exists");
        s.push_frame(parsed.frame);

        if let Some(window) = s.build_window(parsed.camera_roll_rad) {
            let rolling_end = window.end_timestamp_ms;
            let rolling_start = rolling_end.saturating_sub(window.window_config.duration_ms);
            let faults = compute_live_rubric_code_faults(
                session_profile.as_ref(),
                &exercise_id,
                &s.recent_frames,
                rolling_start,
                rolling_end,
                s.skeleton_id,
                session_min_score,
                session_reference_profile.as_ref(),
            );

            let payload = if engine == "onnx" {
                let mut guard = state.judging.lock().expect("judging mutex");
                match guard.as_mut() {
                    Some(backend) => match backend.evaluate_window(&exercise_id, &window) {
                        Ok(out) => {
                            let value = serde_json::to_value(&out)
                                .unwrap_or_else(|_| serde_json::json!({}));
                            serde_json::to_string(&attach_rubric_code_faults(value, faults))
                                .unwrap_or_default()
                        }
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
                match s.evaluate(&window) {
                    Some(out) => {
                        let value = serde_json::to_value(&out)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        serde_json::to_string(&attach_rubric_code_faults(value, faults))
                            .unwrap_or_default()
                    }
                    None => serde_json::to_string(&LiveErrorMessage {
                        error: "Angle Rules baseline only available for squat, glute_bridge, bird_dog"
                            .to_string(),
                    })
                    .unwrap_or_default(),
                }
            };

            if socket.send(Message::Text(payload.into())).await.is_err() {
                break;
            }
        }
    }
}

fn parse_exercise(id: &str) -> Option<ExerciseId> {
    match id.trim() {
        "squat" => Some(ExerciseId::Squat),
        "glute_bridge" => Some(ExerciseId::GluteBridge),
        "bird_dog" => Some(ExerciseId::BirdDog),
        _ => None,
    }
}

/// Validates `(engine, exercise_id)` for Testing and `/ws/live` evaluation:
/// `onnx` accepts any non-empty `exercise_id`; `baseline` (Angle Rules) stays starter-3 only.
fn validate_evaluation_exercise(
    engine: &str,
    exercise_id: &str,
) -> Result<Option<ExerciseId>, (StatusCode, String)> {
    let engine_lower = engine.trim().to_ascii_lowercase();
    if engine_lower != "onnx" && engine_lower != "baseline" {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("invalid engine '{engine}' (expected 'onnx' or 'baseline')"),
        ));
    }
    let ex = exercise_id.trim();
    if ex.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "exercise_id must not be empty".to_string(),
        ));
    }
    if engine_lower == "onnx" {
        return Ok(parse_exercise(ex));
    }
    match parse_exercise(ex) {
        Some(exercise) => Ok(Some(exercise)),
        None => Err((
            StatusCode::BAD_REQUEST,
            format!(
                "exercise '{ex}' is not supported for evaluation: Angle Rules baseline only available for squat, glute_bridge, bird_dog"
            ),
        )),
    }
}

/// Maps an API request into `(pipeline_step_id, rep_id, human_readable_summary)`.
pub fn classify_activity(
    method: &str,
    path: &str,
    status: u16,
) -> (Option<String>, Option<String>, String) {
    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let failed = status >= 400;
    let wrap = |base: String| {
        if failed {
            format!("{base} (failed · {status})")
        } else {
            base
        }
    };

    let (step, rep_id, summary) = match (method, segs.as_slice()) {
        ("POST", ["api", "shutdown"]) => {
            (None, None, "Stopped local motions server".to_string())
        }
        ("POST", ["api", "models", "download"]) => {
            (Some("seeing_model"), None, "Started seeing model download".to_string())
        }
        ("POST", ["api", "models", "register"]) => {
            (Some("seeing_model"), None, "Registered local seeing model".to_string())
        }
        ("PUT", ["api", "models", "active"]) => {
            (Some("seeing_model"), None, "Switched active seeing model".to_string())
        }
        ("POST", ["api", "videos", "import"]) | ("POST", ["api", "videos", "upload"]) => {
            (Some("videos"), None, "Imported video".to_string())
        }
        ("POST", ["api", "datasets", "import"]) => {
            (Some("videos"), None, "Imported dataset manifest".to_string())
        }
        ("PATCH", ["api", "videos", id]) => {
            (Some("videos"), None, format!("Updated video {id}"))
        }
        ("DELETE", ["api", "videos", id]) => {
            (Some("videos"), None, format!("Deleted video {id}"))
        }
        ("POST", ["api", "testing", "videos", "import"]) => {
            (None, None, "Imported testing clip (Testing only)".to_string())
        }
        ("POST", ["api", "testing", "videos", "upload"]) => {
            (None, None, "Uploaded testing clip (Testing only)".to_string())
        }
        ("DELETE", ["api", "testing", "videos", id]) => {
            (None, None, format!("Deleted testing clip {id}"))
        }
        ("POST", ["api", "testing", "videos", id, "extract"]) => {
            (None, None, format!("Extracted body dots for testing clip {id}"))
        }
        ("POST", ["api", "testing", "videos", id, "evaluate"]) => {
            (None, None, format!("Evaluated testing clip {id}"))
        }
        ("POST", ["api", "jobs", "extract"]) => {
            (Some("dots"), None, "Started body-dot extraction job".to_string())
        }
        ("POST", ["api", "splits", "auto"]) => {
            (Some("splits"), None, "Auto-assigned person-level splits".to_string())
        }
        ("POST", ["api", "splits", "lock"]) => {
            (Some("splits"), None, "Locked test split".to_string())
        }
        ("POST", ["api", "jobs", "reps"]) => {
            (Some("reps"), None, "Started rep task-card job".to_string())
        }
        ("POST", ["api", "label-tasks", rep_id, "submit"]) => (
            Some("labels"),
            Some((*rep_id).to_string()),
            format!("Submitted verdict for rep {rep_id}"),
        ),
        ("POST", ["api", "label-tasks", rep_id, "release"]) => (
            Some("labels"),
            Some((*rep_id).to_string()),
            format!("Released lease on rep {rep_id}"),
        ),
        ("POST", ["api", "label-tasks", "calibrate"]) => {
            (Some("labels"), None, "Ran gold-label calibration".to_string())
        }
        ("POST", ["api", "labels", "gold", "import"]) => {
            (Some("labels"), None, "Imported expert gold labels".to_string())
        }
        ("POST", ["api", "labels", id, "resolve"]) => {
            (Some("labels"), None, format!("Resolved disputed label {id}"))
        }
        ("POST", ["api", "labels"]) => {
            (Some("labels"), None, "Saved rep label".to_string())
        }
        ("DELETE", ["api", "labels", id]) => {
            (Some("labels"), None, format!("Deleted rep label {id}"))
        }
        ("POST", ["api", "jobs", "autolabel"]) => {
            (Some("labels"), None, "Started batch auto-labeling job".to_string())
        }
        ("PATCH", ["api", "rubrics", ex, "faults", fault]) => (
            Some("labels"),
            None,
            format!("Updated rubric fault {fault} ({ex})"),
        ),
        ("POST", ["api", "jobs", "train"]) => {
            (Some("trained"), None, "Started judging model training job".to_string())
        }
        ("POST", ["api", "runs", id, "promote"]) => {
            (Some("bundle"), None, format!("Promoted training run {id} to live bundle"))
        }
        ("DELETE", ["api", "runs", id]) => {
            (Some("trained"), None, format!("Deleted archived training run {id}"))
        }
        ("POST", ["api", "bundle", "load"]) => {
            (Some("bundle"), None, "Loaded trained ONNX bundle".to_string())
        }
        ("GET", ["api", "bundle", "verify"]) => {
            (Some("bundle"), None, "Verified ONNX bundle".to_string())
        }
        ("POST", ["api", "jobs", id, "cancel"]) => {
            (None, None, format!("Cancelled job {id}"))
        }
        ("PUT", ["api", "settings"]) => (None, None, "Updated workbench settings".to_string()),
        ("POST", ["api", "settings", "reset"]) => {
            (None, None, "Reset workbench settings".to_string())
        }
        ("POST", ["api", "mcp", "install"]) => {
            (None, None, "Connected motions MCP to AI agents".to_string())
        }
        ("POST", ["api", "mcp", "uninstall"]) => {
            (None, None, "Disconnected motions MCP from AI agents".to_string())
        }
        ("POST", ["api", "service", "install"]) => {
            (None, None, "Enabled background server auto-start on login".to_string())
        }
        ("POST", ["api", "service", "uninstall"]) => {
            (None, None, "Disabled background server auto-start on login".to_string())
        }
        ("POST", ["api", "path", "install"]) => {
            (None, None, "Added motions CLI to PATH".to_string())
        }
        ("POST", ["api", "path", "uninstall"]) => {
            (None, None, "Removed motions CLI from PATH".to_string())
        }
        ("POST", ["api", "updates", "check"]) => {
            (None, None, "Checked for software updates".to_string())
        }
        ("POST", ["api", "updates", "apply"]) => {
            (None, None, "Started software update install".to_string())
        }
        ("PUT", ["api", "updates", "prefs"]) => {
            (None, None, "Updated software update preferences".to_string())
        }
        ("GET", ["api", "environment", "python"]) => {
            (None, None, "Checked Python training environment".to_string())
        }
        ("POST", ["api", "environment", "setup-python"]) => {
            (None, None, "Started Python training environment setup".to_string())
        }
        ("POST", ["api", "environment", "accelerator", "check"]) => {
            (None, None, "Re-checked accelerator (GPU self-test)".to_string())
        }
        ("GET", ["api", "guide"]) => (None, None, "Read motions-lab guide".to_string()),
        ("GET", ["api", "guide", topic]) => {
            (None, None, format!("Read motions-lab guide ({topic})"))
        }
        _ => (None, None, format!("{method} {path}")),
    };

    (step.map(str::to_string), rep_id, wrap(summary))
}

/// Appends one JSON line per non-GET `/api/*` request to `<data_dir>/agent_log.jsonl`,
/// and broadcasts live activity events (including selected non-UI read checks) to `/ws/activity`.
/// Logging failures are deliberately ignored so they never break a request.
async fn audit_log_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    let is_api = path.starts_with("/api/");
    let is_write = method != Method::GET && is_api;
    let is_tracked_agent_get = method == Method::GET && path == "/api/bundle/verify";

    let pending = if is_write || is_tracked_agent_get {
        let actor = req
            .headers()
            .get("x-motions-actor")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("ui")
            .to_string();
        if is_tracked_agent_get && actor == "ui" {
            None
        } else {
            Some((
                actor,
                method.as_str().to_string(),
                path,
                req.uri().query().map(str::to_string),
                is_write,
            ))
        }
    } else {
        None
    };

    let resp = next.run(req).await;

    if let Some((actor, method_s, path_s, query, persist)) = pending {
        let status = resp.status().as_u16();
        let (step_id, rep_id, summary) = classify_activity(&method_s, &path_s, status);
        let entry = ActivityEvent {
            ts_ms: now_ms(),
            actor,
            method: method_s,
            path: path_s,
            query,
            status,
            step_id,
            rep_id,
            summary,
            is_read: !persist,
        };
        state.emit_activity(entry.clone());

        if persist {
            let log_path = state.data_dir.join("agent_log.jsonl");
            let _ = tokio::task::spawn_blocking(move || {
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

    use crate::dot_cache::publish_cached_dot_table;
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
            joint_map: None,
            source_keypoint_count: None,
            notes: String::new(),
        }
    }

    fn dot_test_table(
        video_id: &str,
        person_id: &str,
        pose_model_id: &str,
        pose_model_sha256: &str,
    ) -> DotTable {
        let skeleton = SkeletonId::Coco17;
        DotTable {
            header: DotTableHeader {
                video_id: video_id.to_string(),
                person_id: person_id.to_string(),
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
                pose_model_id: pose_model_id.to_string(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: pose_model_sha256.to_string(),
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
                keypoints: vec![motions_core::Keypoint::new(10.0, 20.0, 0.9); skeleton.num_joints()],
            }],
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
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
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

        // Only 1 train label (0 test labels) must NOT mark labels done (prevents premature train_start).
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
        let train_only = compute_pipeline_status(&idx, false, false, 2);
        assert!(!train_only.steps[5].done, "train-only labels must not mark labels step done");
        assert_eq!(train_only.next_action.as_ref().unwrap().step_id, "labels");

        // Adding an accepted/gold label on the test split video completes Step 6 -> trained.
        idx.labels.push(RepLabel {
            label_id: "l2".to_string(),
            video_id: "v2".to_string(),
            person_id: "p2".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "good".to_string(),
            fault_joints: vec![],
            notes: String::new(),
            created_at_ms: 2,
            ..RepLabel::default()
        });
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

    #[test]
    fn pipeline_status_handles_zero_rep_processed_video_and_all_disputed_queue() {
        let mut idx = test_project();
        idx.models.push(test_model("mv2"));
        idx.active_pose_model_id = Some("mv2".to_string());
        idx.videos.push(test_video("v1", "p1", Split::Train, true));
        idx.videos.push(test_video("v2", "p2", Split::Test, true));

        // Video 1 has 1 card, video 2 was processed with 0 reps -> reps step is done (no infinite loop!).
        let st_reps = compute_pipeline_status_detailed(&idx, false, false, 1, 2, 1, false);
        assert!(st_reps.steps[4].done, "processed 0-rep clip must not stall reps step: {st_reps:?}");
        assert_eq!(st_reps.next_action.as_ref().unwrap().step_id, "labels");

        // All 1 card is disputed -> next_action points to labels_list(status=disputed), not label_next_task!
        idx.labels.push(RepLabel {
            label_id: "lbl_d1".to_string(),
            video_id: "v1".to_string(),
            person_id: "p1".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "needs_work".to_string(),
            status: LabelStatus::Disputed,
            source: LabelSource::Agent,
            ..RepLabel::default()
        });
        let st_disp = compute_pipeline_status_detailed(&idx, false, false, 1, 2, 1, false);
        assert!(!st_disp.steps[5].done);
        let next = st_disp.next_action.as_ref().unwrap();
        assert_eq!(next.step_id, "labels");
        assert_eq!(next.mcp_tool, "labels_list");
        assert_eq!(next.mcp_args, serde_json::json!({ "status": "disputed" }));
        assert_eq!(st_disp.label_counts.disputed, 1);
    }

    fn completed_run_fixture(run_id: &str, created_at_ms: u64, videos_total: usize, train_videos: usize, test_videos: usize) -> TrainingRunEntry {
        TrainingRunEntry {
            run_id: run_id.to_string(),
            created_at_ms,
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
            videos_total,
            train_videos,
            test_videos,
            unique_people: 2,
            labels_used: 2,
            pose_model_id: "mv2".to_string(),
            git_commit: None,
            run_dir: format!("/runs/{run_id}"),
            bundle_dir: format!("/runs/{run_id}/bundle"),
            status: RunPromotionStatus::Promoted,
            promotion_note: String::new(),
            method: "builtin".to_string(),
            method_sha256: None,
            method_config: None,
            test_adaptive_reuse: false,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: None,
            device: None,
            accelerator: None,
            ..Default::default()
        }
    }

    #[test]
    fn train_command_args_and_env_are_uniform_for_builtin_and_custom_methods() {
        let dir = FsPath::new("/tmp/motions_run_0001");
        let index = FsPath::new("/tmp/data/project_index.json");
        let out = dir.join("artifacts");
        let rubrics = dir.join("rubrics_snapshot");
        let profiles = dir.join("profiles_snapshot");
        let config = dir.join("method_config.json");
        let builtin_script = FsPath::new("/repo/training/train_and_eval.py");
        let custom_script = dir.join("method_snapshot").join("train.py");

        for script in [builtin_script, custom_script.as_path()] {
            for dev in ["cuda", "mps", "cpu"] {
                let args = build_train_command_args(&TrainCommandSpec {
                    train_script: script,
                    index_path: index,
                    out_dir: &out,
                    rubrics_dir: &rubrics,
                    profiles_dir: &profiles,
                    config_path: &config,
                    epochs: 12,
                    device: dev,
                    extra_args: Vec::new(),
                });
                assert_eq!(args[0], script.as_os_str());
                // Exact uniform shape ending in --device <dev>.
                let expected_tail: Vec<std::ffi::OsString> = vec![
                    "--rubrics-dir".into(),
                    rubrics.as_os_str().to_os_string(),
                    "--profiles-dir".into(),
                    profiles.as_os_str().to_os_string(),
                    "--config".into(),
                    config.as_os_str().to_os_string(),
                    "--epochs".into(),
                    "12".into(),
                    "--device".into(),
                    dev.into(),
                ];
                assert!(args.ends_with(&expected_tail), "args={args:?}");
                assert_eq!(
                    args.iter().filter(|a| *a == "--device").count(),
                    1,
                    "exactly one --device for {script:?} / {dev}"
                );
                let device_pos = args.iter().position(|a| a == "--device").unwrap();
                assert_eq!(args[device_pos + 1], std::ffi::OsString::from(dev));
                for required in ["--index-path", "--out-dir", "--rubrics-dir", "--profiles-dir", "--config", "--epochs"] {
                    assert_eq!(args.iter().filter(|a| *a == required).count(), 1, "missing/duplicate {required}");
                }
            }
        }

        let env = build_train_command_env();
        assert!(env.contains(&("PYTORCH_ENABLE_MPS_FALLBACK", "1")));
        assert_eq!(env.len(), 1);
    }

    fn ready_project_after_run1() -> ProjectIndex {
        let mut idx = test_project();
        idx.models.push(test_model("mv2"));
        idx.active_pose_model_id = Some("mv2".to_string());
        let mut v1 = test_video("v1", "p1", Split::Train, true);
        v1.imported_at_ms = 100;
        let mut v2 = test_video("v2", "p2", Split::Test, true);
        v2.imported_at_ms = 110;
        idx.videos.push(v1);
        idx.videos.push(v2);
        idx.labels.push(RepLabel {
            label_id: "l1".to_string(),
            video_id: "v1".to_string(),
            person_id: "p1".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "good".to_string(),
            created_at_ms: 200,
            ..RepLabel::default()
        });
        idx.labels.push(RepLabel {
            label_id: "l2".to_string(),
            video_id: "v2".to_string(),
            person_id: "p2".to_string(),
            exercise_id: "squat".to_string(),
            start_ms: 0,
            end_ms: 1000,
            quality: "good".to_string(),
            created_at_ms: 210,
            ..RepLabel::default()
        });
        idx.runs.push(completed_run_fixture("run_0001", 1000, 2, 1, 1));
        idx.active_run_id = Some("run_0001".to_string());
        idx
    }

    #[test]
    fn pipeline_status_tracks_run1_complete_and_run2_transitions() {
        // 1) Run 1 complete with no changes since run_0001.
        let idx = ready_project_after_run1();
        let st1 = compute_pipeline_status_with_activity(
            &idx,
            true,
            true,
            2,
            2,
            2,
            false,
            &PipelineLiveActivity::default(),
        );
        assert_eq!(st1.run.current_number, 1);
        assert_eq!(st1.run.current_id, "run_0001");
        assert_eq!(st1.run.phase, PipelineRunPhase::Complete);
        assert!(st1.steps.iter().all(|s| s.done && s.run_state == StepRunState::Done));
        assert!(st1.next_action.is_none());

        // 2) Run 2 triggered by importing a new video after run_0001.
        let mut idx2 = ready_project_after_run1();
        let mut v3 = test_video("v3", "p3", Split::Train, false);
        v3.imported_at_ms = 2000;
        idx2.videos.push(v3);
        idx2.step_updated_at_ms.insert("videos".to_string(), 2000);
        let st2 = compute_pipeline_status_with_activity(
            &idx2,
            true,
            true,
            2,
            2,
            2,
            false,
            &PipelineLiveActivity::default(),
        );
        assert_eq!(st2.run.current_number, 2);
        assert_eq!(st2.run.current_id, "run_0002");
        assert_eq!(st2.run.phase, PipelineRunPhase::InProgress);
        assert_eq!(st2.steps[0].run_state, StepRunState::Reused); // seeing_model
        assert_eq!(st2.steps[1].run_state, StepRunState::Done); // videos
        assert_eq!(st2.steps[2].run_state, StepRunState::Pending); // dots
        assert!(!st2.steps[6].done && st2.steps[6].run_state == StepRunState::Pending); // trained
        assert!(!st2.steps[7].done && st2.steps[7].run_state == StepRunState::Pending); // bundle
        assert_eq!(st2.next_action.as_ref().unwrap().step_id, "dots");

        // 3) New video has dots & rep cards, but cards are still unlabeled -> blocks labels step.
        idx2.videos[2].dot_table_path = Some("/dots/v3.json".to_string());
        idx2.videos[2].reps_proposed = true;
        let st3 = compute_pipeline_status_with_activity(
            &idx2,
            true,
            true,
            3,
            3,
            3,
            false,
            &PipelineLiveActivity {
                new_video_unlabeled_cards: 1,
                ..PipelineLiveActivity::default()
            },
        );
        assert!(!st3.steps[5].done);
        assert_eq!(st3.steps[5].run_state, StepRunState::Pending);
        assert_eq!(st3.next_action.as_ref().unwrap().step_id, "labels");

        // 4) Run 2 triggered by active train_benchmark job with no new videos.
        let st4 = compute_pipeline_status_with_activity(
            &idx,
            true,
            true,
            2,
            2,
            2,
            false,
            &PipelineLiveActivity {
                working_steps: vec!["trained".to_string()],
                in_flight_train_run_id: Some("run_0002".to_string()),
                ..PipelineLiveActivity::default()
            },
        );
        assert_eq!(st4.run.current_number, 2);
        assert_eq!(st4.run.current_id, "run_0002");
        assert_eq!(st4.run.phase, PipelineRunPhase::Training);
        assert!((0..6).all(|i| st4.steps[i].run_state == StepRunState::Reused));
        assert!(!st4.steps[6].done && st4.steps[6].run_state == StepRunState::Working);
        assert!(!st4.steps[7].done && st4.steps[7].run_state == StepRunState::Pending);

        // 5) Run 2 triggered by re-extracting dots (stays Run 2 after job completes).
        let mut idx5 = ready_project_after_run1();
        idx5.step_updated_at_ms.insert("dots".to_string(), 2500);
        let st5 = compute_pipeline_status_with_activity(
            &idx5,
            true,
            true,
            2,
            2,
            2,
            false,
            &PipelineLiveActivity::default(),
        );
        assert_eq!(st5.run.current_number, 2);
        assert_eq!(st5.run.phase, PipelineRunPhase::InProgress);
        assert_eq!(st5.steps[2].run_state, StepRunState::Done); // dots
        assert_eq!(st5.steps[0].run_state, StepRunState::Reused); // seeing_model
        assert!(!st5.steps[6].done && st5.steps[6].run_state == StepRunState::Pending);
        assert!(!st5.steps[7].done && st5.steps[7].run_state == StepRunState::Pending);
        assert_eq!(st5.next_action.as_ref().unwrap().step_id, "trained");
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
                    Some("int" | "float" | "string" | "enum" | "bool")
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

    #[test]
    fn classify_activity_and_job_kind_map_to_expected_steps() {
        assert_eq!(job_kind_to_step_id("download_model"), Some("seeing_model"));
        assert_eq!(job_kind_to_step_id("extract_dots"), Some("dots"));
        assert_eq!(job_kind_to_step_id("reps"), Some("reps"));
        assert_eq!(job_kind_to_step_id("autolabel"), Some("labels"));
        assert_eq!(job_kind_to_step_id("train_benchmark"), Some("trained"));
        assert_eq!(job_kind_to_step_id("other"), None);

        let (step, rep_id, summary) =
            classify_activity("POST", "/api/label-tasks/vid1_r2/submit", 200);
        assert_eq!(step.as_deref(), Some("labels"));
        assert_eq!(rep_id.as_deref(), Some("vid1_r2"));
        assert_eq!(summary, "Submitted verdict for rep vid1_r2");

        let (step, rep_id, summary) = classify_activity("POST", "/api/jobs/extract", 409);
        assert_eq!(step.as_deref(), Some("dots"));
        assert!(rep_id.is_none());
        assert_eq!(summary, "Started body-dot extraction job (failed · 409)");

        let (step, _, summary) = classify_activity("GET", "/api/bundle/verify", 200);
        assert_eq!(step.as_deref(), Some("bundle"));
        assert_eq!(summary, "Verified ONNX bundle");

        let (step, _, summary) = classify_activity("PUT", "/api/settings", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Updated workbench settings");

        let (step, _, summary) = classify_activity("POST", "/api/runs/run_0002/promote", 200);
        assert_eq!(step.as_deref(), Some("bundle"));
        assert_eq!(summary, "Promoted training run run_0002 to live bundle");

        let (step, _, summary) = classify_activity("DELETE", "/api/runs/run_0001", 200);
        assert_eq!(step.as_deref(), Some("trained"));
        assert_eq!(summary, "Deleted archived training run run_0001");

        let (step, _, summary) = classify_activity("POST", "/api/mcp/install", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Connected motions MCP to AI agents");

        let (step, _, summary) = classify_activity("POST", "/api/service/install", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Enabled background server auto-start on login");

        let (step, _, summary) = classify_activity("POST", "/api/path/install", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Added motions CLI to PATH");

        let (step, _, summary) = classify_activity("POST", "/api/path/uninstall", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Removed motions CLI from PATH");

        assert_eq!(job_kind_to_step_id("extract_testing_dots"), None);
        let (step, _, summary) = classify_activity("POST", "/api/testing/videos/upload", 201);
        assert!(step.is_none());
        assert_eq!(summary, "Uploaded testing clip (Testing only)");

        let (step, _, summary) = classify_activity("DELETE", "/api/testing/videos/testvid_1", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Deleted testing clip testvid_1");

        let (step, _, summary) =
            classify_activity("POST", "/api/testing/videos/testvid_1/extract", 202);
        assert!(step.is_none());
        assert_eq!(summary, "Extracted body dots for testing clip testvid_1");

        let (step, _, summary) = classify_activity("POST", "/api/testing/videos/import", 201);
        assert!(step.is_none());
        assert_eq!(summary, "Imported testing clip (Testing only)");

        let (step, _, summary) =
            classify_activity("POST", "/api/testing/videos/testvid_1/evaluate", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Evaluated testing clip testvid_1");

        let (step, _, summary) = classify_activity("POST", "/api/updates/check", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Checked for software updates");

        let (step, _, summary) = classify_activity("POST", "/api/updates/apply", 202);
        assert!(step.is_none());
        assert_eq!(summary, "Started software update install");

        let (step, _, summary) = classify_activity("PUT", "/api/updates/prefs", 200);
        assert!(step.is_none());
        assert_eq!(summary, "Updated software update preferences");
    }

    #[tokio::test]
    async fn session_live_benchmark_artifacts_are_isolated_per_data_dir() {
        let base = std::env::temp_dir().join(format!(
            "motions_session_artifacts_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("shared_repo");
        let data_root = base.join("data_root");
        let nested = data_root.join("sessions").join("session_0007");
        let legacy_shared_dir = repo.join("training").join("artifacts");
        fs::create_dir_all(&legacy_shared_dir).unwrap();
        let legacy_shared_report = legacy_shared_dir.join("benchmark_report.json");
        fs::write(&legacy_shared_report, r#"{"report":"legacy_shared"}"#).unwrap();

        // Pre-upgrade root session (catalog-root data_dir) owns the legacy index path and
        // migrates the legacy shared report into its own session-owned artifacts directory.
        fs::create_dir_all(&data_root).unwrap();
        let root_legacy_index =
            ProjectIndex::default_with_paths(&data_root.join("bundle"), &legacy_shared_report);
        root_legacy_index
            .save_atomic(&data_root.join("project_index.json"))
            .unwrap();

        // Nested session pointing at the same legacy shared path must NOT inherit it.
        fs::create_dir_all(&nested).unwrap();
        let nested_legacy_index =
            ProjectIndex::default_with_paths(&nested.join("bundle"), &legacy_shared_report);
        nested_legacy_index
            .save_atomic(&nested.join("project_index.json"))
            .unwrap();

        let root_state = AppState::new(
            repo.clone(),
            data_root.clone(),
            base.join("ui"),
            data_root.join("bundle"),
        )
        .unwrap();
        let nested_state = AppState::new(
            repo.clone(),
            nested.clone(),
            base.join("ui"),
            nested.join("bundle"),
        )
        .unwrap();

        assert_eq!(
            root_state.benchmark_report_path(),
            crate::state::session_benchmark_report_path(&data_root)
        );
        assert_eq!(
            nested_state.benchmark_report_path(),
            crate::state::session_benchmark_report_path(&nested)
        );
        assert_ne!(
            root_state.training_artifacts_dir(),
            nested_state.training_artifacts_dir()
        );
        assert!(root_state.training_artifacts_dir().starts_with(&data_root));
        assert!(nested_state.training_artifacts_dir().starts_with(&nested));
        assert_eq!(
            nested_state.index.read().await.benchmark_report_path,
            nested_state.benchmark_report_path().display().to_string()
        );

        assert!(
            root_state.benchmark_report_path().is_file(),
            "root session must inherit the legacy shared report once"
        );
        assert_eq!(
            fs::read_to_string(root_state.benchmark_report_path()).unwrap(),
            r#"{"report":"legacy_shared"}"#
        );
        assert!(
            !nested_state.benchmark_report_path().is_file(),
            "nested session must not inherit the legacy shared report"
        );

        let resp_root = get_benchmark(State(root_state.clone())).await;
        assert_eq!(resp_root.status(), StatusCode::OK);
        let body_root = axum::body::to_bytes(resp_root.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let value_root: serde_json::Value = serde_json::from_slice(&body_root).unwrap();
        assert_eq!(value_root["report"], serde_json::json!("legacy_shared"));

        let resp_nested = get_benchmark(State(nested_state.clone())).await;
        assert_eq!(resp_nested.status(), StatusCode::NOT_FOUND);

        assert_eq!(
            fs::read_to_string(&legacy_shared_report).unwrap(),
            r#"{"report":"legacy_shared"}"#,
            "legacy shared user file must stay untouched"
        );

        // Simulate training/combine/promotion mirroring each session's run artifacts into its
        // session-owned live artifacts dir. The two data_dirs share repo_root but stay isolated.
        let src_root = base.join("run_root_artifacts");
        let src_nested = base.join("run_nested_artifacts");
        fs::create_dir_all(&src_root).unwrap();
        fs::create_dir_all(&src_nested).unwrap();
        fs::write(
            src_root.join("benchmark_report.json"),
            r#"{"report":"root_session_only"}"#,
        )
        .unwrap();
        fs::write(
            src_nested.join("benchmark_report.json"),
            r#"{"report":"nested_session_only"}"#,
        )
        .unwrap();
        sync_dir_files(&src_root, &root_state.training_artifacts_dir()).unwrap();
        sync_dir_files(&src_nested, &nested_state.training_artifacts_dir()).unwrap();

        assert_eq!(
            fs::read_to_string(root_state.benchmark_report_path()).unwrap(),
            r#"{"report":"root_session_only"}"#
        );
        assert_eq!(
            fs::read_to_string(nested_state.benchmark_report_path()).unwrap(),
            r#"{"report":"nested_session_only"}"#
        );
        assert_eq!(
            fs::read_to_string(&legacy_shared_report).unwrap(),
            r#"{"report":"legacy_shared"}"#,
            "legacy shared user file must stay untouched"
        );
        let shared_entries: Vec<_> = fs::read_dir(&legacy_shared_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .collect();
        assert_eq!(
            shared_entries,
            vec![std::ffi::OsString::from("benchmark_report.json")]
        );

        let resp_root = get_benchmark(State(root_state.clone())).await;
        assert_eq!(resp_root.status(), StatusCode::OK);
        let body_root = axum::body::to_bytes(resp_root.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let value_root: serde_json::Value = serde_json::from_slice(&body_root).unwrap();
        assert_eq!(value_root["report"], serde_json::json!("root_session_only"));

        let resp_nested = get_benchmark(State(nested_state.clone())).await;
        assert_eq!(resp_nested.status(), StatusCode::OK);
        let body_nested = axum::body::to_bytes(resp_nested.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let value_nested: serde_json::Value = serde_json::from_slice(&body_nested).unwrap();
        assert_eq!(value_nested["report"], serde_json::json!("nested_session_only"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn model_metadata_conflict_classifier_distinguishes_conflicts_from_io_errors() {
        let same_id_diff_sha = anyhow::anyhow!(
            "shared model metadata conflict for model_id alias: already registered with SHA-256 a"
        );
        assert!(is_shared_model_metadata_conflict(&same_id_diff_sha));

        let config_conflict = anyhow::anyhow!(
            "shared model metadata conflict for model_id alias: existing metadata for SHA-256 a differs from requested metadata"
        );
        assert!(is_shared_model_metadata_conflict(&config_conflict));

        let reserved = anyhow::anyhow!(
            "model_id movenet_lightning is reserved for downloadable seeing model movenet_lightning (SHA-256 a); refusing conflicting shared metadata"
        );
        assert!(is_shared_model_metadata_conflict(&reserved));

        let io_err = anyhow::anyhow!("Not a directory (os error 20)")
            .context("create shared model metadata dir /tmp/motions/metadata");
        assert!(!is_shared_model_metadata_conflict(&io_err));
    }

    #[test]
    fn record_downloaded_model_metadata_surfaces_same_id_different_sha_conflict() {
        let base = std::env::temp_dir().join(format!(
            "motions_download_meta_helper_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let shared = crate::sessions::shared_models_dir(&base);
        let sha_a = "a".repeat(64);
        let sha_b = "b".repeat(64);
        let mut entry = ModelEntry {
            model_id: "metadata_conflict_alias".to_string(),
            name: "Conflict Alias".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: None,
            sha256: Some(sha_a),
            input_size: vec![1, 192, 192, 3],
            output_format: OneStageFormat::SimpleKeypoints,
            joint_map: None,
            source_keypoint_count: None,
            notes: "test alias".to_string(),
        };
        record_downloaded_model_metadata(&shared, &entry).expect("first metadata record");
        entry.sha256 = Some(sha_b);
        let err = record_downloaded_model_metadata(&shared, &entry).unwrap_err();
        assert!(err.contains("shared model metadata conflict"), "{err}");
        assert!(err.contains("SHA-256"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn report_device_or_fallback_prefers_non_empty_report_device() {
        assert_eq!(
            report_device_or_fallback(&serde_json::json!({"device": "mps"}), "cpu"),
            "mps"
        );
        assert_eq!(
            report_device_or_fallback(&serde_json::json!({}), "cuda"),
            "cuda"
        );
        assert_eq!(
            report_device_or_fallback(&serde_json::json!({"device": "  "}), "cpu"),
            "cpu"
        );
    }

    async fn wait_for_job(state: &AppState, job_id: &str) -> JobRecord {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let job = state.jobs.read().await.get(job_id).cloned();
                if let Some(job) = job
                    && job.status.is_terminal()
                {
                    return job;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("job did not finish in time")
    }

    async fn wait_for_no_active_jobs(state: &AppState) {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if state.active_job_count() == 0 {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("active job scope did not release in time")
    }

    #[test]
    fn commit_extracted_dot_table_verifies_provenance_and_writes_session_before_cache_warning() {
        let base = std::env::temp_dir().join(format!(
            "motions_commit_dot_helper_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let source = base.join("source.mp4");
        let model = base.join("pose.onnx");
        fs::write(&source, b"source bytes").unwrap();
        fs::write(&model, b"model bytes").unwrap();
        let source_sha = sha256_file(&source).unwrap();
        let model_sha = sha256_file(&model).unwrap();
        let inputs = ExtractionFingerprintInputs {
            cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
            source_video_sha256: source_sha.clone(),
            pose_model_id: "pose".to_string(),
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
            tracker: motions_core::TrackerConfig::default(),
        };

        // Invalid cache destination is a regular file, which fails create_dir_all without
        // relying on permission bits or root privileges.
        let bad_catalog = base.join("catalog_bad");
        fs::create_dir_all(&bad_catalog).unwrap();
        fs::write(bad_catalog.join("dot_cache"), b"not a directory").unwrap();
        let session_out = base.join("dots").join("vid_ok.json");
        let mut table = dot_test_table("vid_ok", "person", "pose", &model_sha);
        let outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &session_out,
                catalog_root: &bad_catalog,
            },
            &mut table,
            &inputs,
            true,
            &JobCancelHandle::default(),
        )
        .expect("valid extraction must survive cache publication failure");
        assert!(!outcome.cancelled);
        assert_eq!(outcome.frames, 1);
        let warning = outcome.cache_publish_warning.expect("cache failure warning");
        assert!(warning.contains("dot cache"), "{warning}");
        let written = read_dot_table(&session_out).expect("session dot table written first");
        assert_eq!(
            written.header.source_video_sha256,
            Some(source_sha.clone())
        );
        assert!(lookup_cached_dot_table(&bad_catalog, &inputs).is_none());

        let clean_catalog = base.join("catalog_clean");
        fs::create_dir_all(&clean_catalog).unwrap();

        // Changed source bytes are refused before provenance stamp, session write, or publish.
        fs::write(&source, b"changed source bytes").unwrap();
        let changed_session = base.join("dots").join("vid_changed.json");
        let mut changed = dot_test_table("vid_changed", "person", "pose", &model_sha);
        let err = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &changed_session,
                catalog_root: &clean_catalog,
            },
            &mut changed,
            &inputs,
            true,
            &JobCancelHandle::default(),
        )
        .expect_err("changed source bytes must fail");
        assert!(
            format!("{err:#}").contains("changed during extraction"),
            "{err:#}"
        );
        assert!(!changed_session.exists());
        assert_eq!(changed.header.source_video_sha256, None);
        assert!(lookup_cached_dot_table(&clean_catalog, &inputs).is_none());

        // Restore source, swap model bytes: refused with the same parity and no side effects.
        fs::write(&source, b"source bytes").unwrap();
        fs::write(&model, b"swapped model bytes").unwrap();
        let swapped_session = base.join("dots").join("vid_swapped.json");
        let mut swapped = dot_test_table("vid_swapped", "person", "pose", &model_sha);
        let err = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &swapped_session,
                catalog_root: &clean_catalog,
            },
            &mut swapped,
            &inputs,
            true,
            &JobCancelHandle::default(),
        )
        .expect_err("swapped model bytes must fail");
        assert!(
            format!("{err:#}").contains("pose model file changed"),
            "{err:#}"
        );
        assert!(!swapped_session.exists());
        assert_eq!(swapped.header.source_video_sha256, None);
        assert!(lookup_cached_dot_table(&clean_catalog, &inputs).is_none());

        // A cancelled job must not write session tables or publish cached data.
        fs::write(&model, b"model bytes").unwrap();
        let cancel = JobCancelHandle::default();
        cancel.trigger();
        let cancelled_session = base.join("dots").join("vid_cancelled.json");
        let mut cancelled = dot_test_table("vid_cancelled", "person", "pose", &model_sha);
        let outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &cancelled_session,
                catalog_root: &clean_catalog,
            },
            &mut cancelled,
            &inputs,
            true,
            &cancel,
        )
        .expect("cancelled commit returns a cancelled outcome");
        assert!(outcome.cancelled);
        assert!(!cancelled_session.exists());
        assert!(lookup_cached_dot_table(&clean_catalog, &inputs).is_none());

        let _ = fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn extract_skip_rules_allow_missing_source_but_recompute_requires_it() {
        let base = std::env::temp_dir().join(format!(
            "motions_missing_source_skip_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let data_dir = base.join("data");
        let ui_dir = base.join("ui");
        fs::create_dir_all(&repo).unwrap();
        let state = AppState::new(repo, data_dir.clone(), ui_dir, data_dir.join("bundle")).unwrap();

        let source_path = base.join("missing-source.mp4");
        let model_path = data_dir.join("models").join("test_pose.onnx");
        fs::write(&model_path, b"not-a-real-onnx-model-bytes").unwrap();
        let model_sha = sha256_file(&model_path).unwrap();
        let model_id = "test_pose".to_string();
        let mut model = test_model(&model_id);
        model.local_path = Some(model_path.display().to_string());
        let mut video = test_video("v1", "p1", Split::Train, false);
        video.local_path = source_path.display().to_string();
        video.dot_table_path = None;
        {
            let mut idx = state.index.write().await;
            idx.models.push(model);
            idx.active_pose_model_id = Some(model_id.clone());
            idx.videos.push(video.clone());
            idx.save_atomic(&state.index_path).unwrap();
        }

        // Default recompute with a missing source returns a clear not-found error.
        let resp = start_extract_job(
            State(state.clone()),
            Json(ExtractJobRequest {
                video_ids: vec!["v1".to_string()],
                ..ExtractJobRequest::default()
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let err = value["error"].as_str().unwrap_or_default();
        assert!(err.contains("Source video not found"), "{value}");

        // Build a valid, provenanced existing table for a source that is now gone.
        let source_sha = motions_inference::sha256_bytes(b"removed source bytes");
        let tracker_cfg = state.index.read().await.settings.tracker;
        let inputs = ExtractionFingerprintInputs {
            cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
            source_video_sha256: source_sha,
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
        let existing_path = base.join("existing-dots.json");
        let mut existing = dot_test_table("v1", "p1", &model_id, &model_sha);
        stamp_table_provenance(&mut existing, &inputs).unwrap();
        write_dot_table(&existing_path, &existing).unwrap();
        {
            let mut idx = state.index.write().await;
            idx.videos[0].dot_table_path = Some(existing_path.display().to_string());
            idx.save_atomic(&state.index_path).unwrap();
        }
        assert!(!source_path.exists());

        for (skip_existing, reextract_mismatched) in [(true, false), (false, true)] {
            let resp = start_extract_job(
                State(state.clone()),
                Json(ExtractJobRequest {
                    video_ids: vec!["v1".to_string()],
                    skip_existing,
                    reextract_mismatched,
                    ..ExtractJobRequest::default()
                }),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::ACCEPTED);
            let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            let job_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["job_id"]
                .as_str()
                .unwrap()
                .to_string();
            let job = wait_for_job(&state, &job_id).await;
            assert_eq!(job.status, JobStatus::Succeeded, "{job:?}");
            assert_eq!(job.stats.as_ref().unwrap()["skipped"], 1);
            assert_eq!(job.stats.as_ref().unwrap()["extracted"], 0);
            wait_for_no_active_jobs(&state).await;
        }

        // Legacy unprovenanced matching-pose skip under reextract_mismatched still works
        // without source bytes; a pose mismatch requires re-extraction and reports missing source.
        let legacy_path = base.join("legacy-dots.json");
        let legacy = dot_test_table("v1", "p1", &model_id, &model_sha);
        write_dot_table(&legacy_path, &legacy).unwrap();
        {
            let mut idx = state.index.write().await;
            idx.videos[0].dot_table_path = Some(legacy_path.display().to_string());
            idx.save_atomic(&state.index_path).unwrap();
        }
        let resp = start_extract_job(
            State(state.clone()),
            Json(ExtractJobRequest {
                video_ids: vec!["v1".to_string()],
                reextract_mismatched: true,
                ..ExtractJobRequest::default()
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let job_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        let job = wait_for_job(&state, &job_id).await;
        assert_eq!(job.status, JobStatus::Succeeded, "{job:?}");
        assert_eq!(job.stats.as_ref().unwrap()["skipped"], 1);
        wait_for_no_active_jobs(&state).await;

        let mismatched_path = base.join("mismatched-dots.json");
        let mismatched = dot_test_table("v1", "p1", &model_id, &"c".repeat(64));
        write_dot_table(&mismatched_path, &mismatched).unwrap();
        {
            let mut idx = state.index.write().await;
            idx.videos[0].dot_table_path = Some(mismatched_path.display().to_string());
            idx.save_atomic(&state.index_path).unwrap();
        }
        let resp = start_extract_job(
            State(state.clone()),
            Json(ExtractJobRequest {
                video_ids: vec!["v1".to_string()],
                reextract_mismatched: true,
                ..ExtractJobRequest::default()
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            value["error"]
                .as_str()
                .unwrap_or_default()
                .contains("Source video not found"),
            "{value}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn extract_jobs_reuse_cached_tables_without_onnx_and_keep_session_identity_local() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = std::env::temp_dir().join(format!(
            "motions_dot_cache_jobs_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let data_dir = base.join("data");
        let ui_dir = base.join("ui");
        fs::create_dir_all(&repo).unwrap();
        let state = AppState::new(repo, data_dir.clone(), ui_dir, data_dir.join("bundle")).unwrap();

        // Source and model files are deliberately not real media/ONNX. A cache hit must
        // succeed without ffmpeg or ONNX backend loading.
        let source_path = base.join("same-bytes.mp4");
        fs::write(&source_path, b"identical source bytes shared by train and testing").unwrap();
        let model_path = data_dir.join("models").join("test_pose.onnx");
        fs::write(&model_path, b"not-a-real-onnx-model-bytes").unwrap();

        let model_sha = sha256_file(&model_path).unwrap();
        let source_sha = sha256_file(&source_path).unwrap();
        let tracker_cfg = state.index.read().await.settings.tracker;
        let model_id = "test_pose".to_string();
        let mut model = test_model(&model_id);
        model.local_path = Some(model_path.display().to_string());
        let mut train_video = test_video("train_target", "person_train_target", Split::Train, false);
        train_video.local_path = source_path.display().to_string();
        train_video.dot_table_path = None;
        let testing_video = TestingVideoEntry {
            video_id: "test_target".to_string(),
            filename: "test-target.mp4".to_string(),
            local_path: source_path.display().to_string(),
            exercise_id: "squat".to_string(),
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 33,
            dot_table_path: None,
            uploaded_at_ms: 1,
            source_sha256: None,
            storage_origin: StorageOrigin::ExternalReference,
        };
        {
            let mut idx = state.index.write().await;
            idx.models.push(model);
            idx.active_pose_model_id = Some(model_id.clone());
            idx.videos.push(train_video);
            idx.testing_videos.push(testing_video);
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
        let skeleton = SkeletonId::Coco17;
        let cached_frames = vec![motions_core::DotTableFrame {
            frame_index: 0,
            timestamp_ms: 0,
            person_bbox: None,
            keypoints: vec![motions_core::Keypoint::new(12.0, 34.0, 0.9); skeleton.num_joints()],
        }];
        let mut cached_table = motions_core::DotTable {
            header: motions_core::DotTableHeader {
                video_id: "cache_origin_video".to_string(),
                person_id: "cache_origin_person".to_string(),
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
                coordinate_space: motions_core::CoordinateSpace::Pixels,
                pose_model_id: model_id.clone(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: model_sha,
                detector_model_id: None,
                detector_model_sha256: None,
                source_joint_map: None,
                source_landmarks_sha256: None,
                source_video_sha256: None,
                extraction_config_fingerprint: None,
            },
            frames: cached_frames.clone(),
        };
        stamp_table_provenance(&mut cached_table, &inputs).unwrap();
        publish_cached_dot_table(&state.catalog_root, &inputs, &cached_table).unwrap();

        let train_resp = start_extract_job(
            State(state.clone()),
            Json(ExtractJobRequest {
                video_ids: vec!["train_target".to_string()],
                pose_model_path: None,
                pose_model_id: Some(model_id.clone()),
                skip_existing: false,
                reextract_mismatched: false,
            }),
        )
        .await;
        assert_eq!(train_resp.status(), StatusCode::ACCEPTED);
        let train_body = axum::body::to_bytes(train_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let train_job_id = serde_json::from_slice::<serde_json::Value>(&train_body).unwrap()
            ["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        let train_job = wait_for_job(&state, &train_job_id).await;
        assert_eq!(train_job.status, JobStatus::Succeeded, "{train_job:?}");
        assert_eq!(train_job.stats.as_ref().unwrap()["extracted"], 1);
        assert_eq!(train_job.stats.as_ref().unwrap()["cache_hits"], 1);
        let train_table = read_dot_table(FsPath::new(
            &data_dir.join("dots").join("train_target.json").display().to_string(),
        ))
        .expect("training session dots written from cache");
        assert_eq!(train_table.header.video_id, "train_target");
        assert_eq!(train_table.header.person_id, "person_train_target");
        assert_eq!(train_table.frames, cached_frames);
        assert_eq!(train_table.header.source_video_sha256, Some(source_sha.clone()));

        let test_resp = start_testing_extract_job(
            State(state.clone()),
            Path("test_target".to_string()),
        )
        .await;
        assert_eq!(test_resp.status(), StatusCode::ACCEPTED);
        let test_body = axum::body::to_bytes(test_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let test_job_id = serde_json::from_slice::<serde_json::Value>(&test_body).unwrap()
            ["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        let test_job = wait_for_job(&state, &test_job_id).await;
        assert_eq!(test_job.status, JobStatus::Succeeded, "{test_job:?}");
        assert_eq!(test_job.stats.as_ref().unwrap()["cache_hit"], true);
        assert_eq!(test_job.stats.as_ref().unwrap()["testing_only"], true);
        let test_table = read_dot_table(FsPath::new(
            &data_dir
                .join("testing_dots")
                .join("test_target.json")
                .display()
                .to_string(),
        ))
        .expect("testing dots written from cache");
        assert_eq!(test_table.header.video_id, "test_target");
        assert_eq!(test_table.header.person_id, "testing_sandbox");
        assert_ne!(test_table.header.person_id, train_table.header.person_id);
        assert_eq!(test_table.frames, cached_frames);
        test_table.validate().expect("testing table remains valid");

        // The shared cache entry keeps its origin identity; neither session mutates it.
        let cached_after = lookup_cached_dot_table(&state.catalog_root, &inputs)
            .expect("cache entry remains valid after hits");
        assert_eq!(cached_after.header.video_id, "cache_origin_video");
        assert_eq!(cached_after.header.person_id, "cache_origin_person");

        let _ = fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn extract_job_double_checks_cache_after_waiting_for_fingerprint_lock_without_onnx() {
        let base = std::env::temp_dir().join(format!(
            "motions_dot_lock_job_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let data_dir = base.join("data");
        let ui_dir = base.join("ui");
        fs::create_dir_all(&repo).unwrap();
        let state = AppState::new(repo, data_dir.clone(), ui_dir, data_dir.join("bundle")).unwrap();

        // Deliberately invalid ONNX/media bytes: a post-lock cache hit must not invoke ONNX.
        let source_path = base.join("same-source.mp4");
        fs::write(&source_path, b"lock double-check source bytes").unwrap();
        let model_path = data_dir.join("models").join("test_pose.onnx");
        fs::write(&model_path, b"not-a-real-onnx-model-bytes").unwrap();
        let model_sha = sha256_file(&model_path).unwrap();
        let source_sha = sha256_file(&source_path).unwrap();
        let tracker_cfg = state.index.read().await.settings.tracker;
        let model_id = "test_pose_lock".to_string();
        let mut model = test_model(&model_id);
        model.local_path = Some(model_path.display().to_string());
        let mut video = test_video("lock_target", "person_lock", Split::Train, false);
        video.local_path = source_path.display().to_string();
        video.dot_table_path = None;
        {
            let mut idx = state.index.write().await;
            idx.models.push(model);
            idx.active_pose_model_id = Some(model_id.clone());
            idx.videos.push(video);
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
        let fp = crate::dot_cache::compute_extraction_fingerprint(&inputs);

        // Simulate another process holding the first-time extraction lock.
        let holder = crate::dot_cache::acquire_dot_cache_lock(
            &state.catalog_root,
            &inputs,
            "other_process_extract",
            std::time::Duration::from_secs(5),
            &|| false,
        )
        .expect("hold fingerprint lock");

        let resp = start_extract_job(
            State(state.clone()),
            Json(ExtractJobRequest {
                video_ids: vec!["lock_target".to_string()],
                pose_model_path: None,
                pose_model_id: Some(model_id.clone()),
                skip_existing: false,
                reextract_mismatched: false,
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let job_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        // Let the job finish its initial unlocked lookup and block on the held fingerprint lock.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let started = state
                    .jobs
                    .read()
                    .await
                    .get(&job_id)
                    .is_some_and(|job| {
                        job.logs
                            .iter()
                            .any(|line| line.contains("Starting Rust dot extraction"))
                    });
                if started {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("job started");
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        assert!(
            state
                .jobs
                .read()
                .await
                .get(&job_id)
                .is_some_and(|job| !job.status.is_terminal()),
            "job must wait on the held extraction lock"
        );

        // First extractor publishes while still holding its guard; waiting job must reuse it.
        let mut cached_table = dot_test_table("origin_vid", "origin_person", &model_id, &model_sha);
        stamp_table_provenance(&mut cached_table, &inputs).unwrap();
        publish_cached_dot_table(&state.catalog_root, &inputs, &cached_table).unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            state
                .jobs
                .read()
                .await
                .get(&job_id)
                .is_some_and(|job| !job.status.is_terminal()),
            "publication must not let waiting job bypass the still-held lock"
        );

        drop(holder);
        let job = wait_for_job(&state, &job_id).await;
        assert_eq!(job.status, JobStatus::Succeeded, "{job:?}");
        assert_eq!(job.stats.as_ref().unwrap()["extracted"], 1);
        assert_eq!(job.stats.as_ref().unwrap()["cache_hits"], 1);
        assert!(
            job.logs
                .iter()
                .any(|line| line.contains("Reused cached dot table")),
            "post-lock cache hit must be reported as reused: {:?}",
            job.logs
        );
        let session_out = data_dir.join("dots").join("lock_target.json");
        let written = read_dot_table(&session_out).expect("session table written from post-lock hit");
        assert_eq!(written.header.video_id, "lock_target");
        assert_eq!(written.header.person_id, "person_lock");
        assert_eq!(written.header.source_video_sha256, Some(source_sha));
        assert_eq!(written.header.extraction_config_fingerprint, Some(fp));
        wait_for_no_active_jobs(&state).await;

        let _ = fs::remove_dir_all(&base);
    }
    fn test_extraction_inputs() -> ExtractionFingerprintInputs {
        ExtractionFingerprintInputs {
            cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
            source_video_sha256: "a".repeat(64),
            pose_model_id: "pose".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "b".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            skeleton_id: SkeletonId::Coco17,
            decoder: ExtractionDecoderConfig {
                output_format: OneStageFormat::MoveNet17,
                input_width: 192,
                input_height: 192,
            },
            joint_map: None,
            tracker: motions_core::TrackerConfig::default(),
        }
    }

    #[tokio::test]
    async fn dot_extraction_lock_timeout_is_nonfatal_and_distinct_from_io() {
        let base = std::env::temp_dir().join(format!(
            "motions_dot_lock_timeout_policy_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let inputs = test_extraction_inputs();
        let holder = acquire_dot_cache_lock(
            &base,
            &inputs,
            "holder",
            std::time::Duration::from_secs(5),
            &|| false,
        )
        .expect("hold fingerprint lock");

        // Exercise the real timeout path with a short timeout instead of waiting 30 minutes.
        let attempt = acquire_dot_extraction_lock_with_timeout(
            base.clone(),
            inputs.clone(),
            "timeout_policy_test",
            JobCancelHandle::default(),
            std::time::Duration::from_millis(80),
        )
        .await;
        match attempt {
            DotExtractionLockAttempt::Unavailable(warning) => {
                assert!(warning.contains("timed out waiting for shared dot cache lock"), "{warning}");
                assert!(warning.contains("continuing without a fingerprint lock"), "{warning}");
                assert!(warning.contains("race-safe"), "{warning}");
                assert!(!warning.contains("I/O error"), "{warning}");
            }
            _ => panic!("timeout must be nonfatal Unavailable, not abort the batch"),
        }
        drop(holder);

        match classify_dot_cache_lock_error(
            DotCacheLockError::Io(anyhow::anyhow!("permission denied")),
            false,
        ) {
            DotExtractionLockAttempt::Unavailable(warning) => {
                assert!(warning.contains("I/O error"), "{warning}");
                assert!(warning.contains("permission denied"), "{warning}");
                assert!(!warning.contains("timed out"), "{warning}");
            }
            _ => panic!("io lock failure must be nonfatal Unavailable"),
        }
        assert!(matches!(
            classify_dot_cache_lock_error(
                DotCacheLockError::TimedOut("timed out".to_string()),
                true
            ),
            DotExtractionLockAttempt::Cancelled
        ));
        assert!(matches!(
            classify_dot_cache_lock_error(
                DotCacheLockError::Cancelled("cancelled".to_string()),
                false
            ),
            DotExtractionLockAttempt::Cancelled
        ));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn commit_extracted_dot_table_holds_shared_maintenance_guard_for_publication() {
        let base = std::env::temp_dir().join(format!(
            "motions_commit_guard_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let source = base.join("source.mp4");
        let model = base.join("pose.onnx");
        fs::write(&source, b"source bytes").unwrap();
        fs::write(&model, b"model bytes").unwrap();
        let inputs = ExtractionFingerprintInputs {
            source_video_sha256: sha256_file(&source).unwrap(),
            pose_model_sha256: sha256_file(&model).unwrap(),
            ..test_extraction_inputs()
        };

        let clean_catalog = base.join("clean_catalog");
        fs::create_dir_all(&clean_catalog).unwrap();
        let session_out = base.join("dots").join("vid_guard.json");
        let mut table = dot_test_table("vid_guard", "person", "pose", &inputs.pose_model_sha256);
        let outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &session_out,
                catalog_root: &clean_catalog,
            },
            &mut table,
            &inputs,
            true,
            &JobCancelHandle::default(),
        )
        .expect("new extraction commit");
        assert!(outcome.maintenance_guard.is_some(), "publication must hold shared maintenance guard");
        assert_eq!(outcome.cache_publish_warning, None);
        assert!(session_out.exists());
        assert!(lookup_cached_dot_table(&clean_catalog, &inputs).is_some());
        drop(outcome);

        // Cache-hit commits (publish_shared_cache=false) never hold a guard or publish.
        let hit_catalog = base.join("hit_catalog");
        fs::create_dir_all(&hit_catalog).unwrap();
        let hit_out = base.join("dots").join("vid_hit.json");
        let mut hit_table = dot_test_table("vid_hit", "person", "pose", &inputs.pose_model_sha256);
        let hit_outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &hit_out,
                catalog_root: &hit_catalog,
            },
            &mut hit_table,
            &inputs,
            false,
            &JobCancelHandle::default(),
        )
        .expect("cache-hit commit");
        assert!(hit_outcome.maintenance_guard.is_none());
        assert!(hit_out.exists());
        assert!(lookup_cached_dot_table(&hit_catalog, &inputs).is_none());

        // If maintenance holds the exclusive lock, publication is skipped with a warning
        // while the session dot table is still preserved.
        let locked_catalog = base.join("locked_catalog");
        fs::create_dir_all(&locked_catalog).unwrap();
        let exclusive = crate::maintenance::try_acquire_catalog_maintenance_lock(
            &locked_catalog,
            "test_hold",
            std::time::Duration::from_secs(1),
            &|| false,
        )
        .unwrap();
        let locked_out = base.join("dots").join("vid_locked.json");
        let mut locked_table =
            dot_test_table("vid_locked", "person", "pose", &inputs.pose_model_sha256);
        let locked_outcome = commit_extracted_dot_table(
            ExtractionCommitPaths {
                source: &source,
                model: &model,
                session_dots_out: &locked_out,
                catalog_root: &locked_catalog,
            },
            &mut locked_table,
            &inputs,
            true,
            &JobCancelHandle::default(),
        )
        .expect("commit must survive unavailable maintenance shared lock");
        assert!(locked_outcome.maintenance_guard.is_none());
        let warning = locked_outcome
            .cache_publish_warning
            .expect("skipped publication warning");
        assert!(warning.contains("shared lock was unavailable"), "{warning}");
        assert!(locked_out.exists(), "session dot table must still be written");
        assert!(lookup_cached_dot_table(&locked_catalog, &inputs).is_none());
        drop(exclusive);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ensure_catalog_refuses_when_exclusive_maintenance_lock_held_without_mutating() {
        let base = std::env::temp_dir().join(format!(
            "motions_ensure_catalog_busy_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let data_dir = base.join("data");
        let ui_dir = base.join("ui");
        fs::create_dir_all(&repo).unwrap();
        let state =
            AppState::new(repo, data_dir.clone(), ui_dir, data_dir.join("bundle")).unwrap();
        let catalog_path = state.catalog_root.join("sessions.json");
        let catalog_before = fs::read_to_string(&catalog_path).unwrap();

        let exclusive = crate::maintenance::try_acquire_catalog_maintenance_lock(
            &state.catalog_root,
            "test_ensure_catalog_exclusive",
            crate::maintenance::MAINTENANCE_LOCK_TIMEOUT,
            &|| false,
        )
        .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let resp = ensure_catalog(&state)
            .expect_err("exclusive maintenance lock must block ensure_catalog load");
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let body = rt
            .block_on(axum::body::to_bytes(resp.into_body(), 1024 * 1024))
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["reason_code"], serde_json::json!("catalog_maintenance_busy"));
        assert_eq!(fs::read_to_string(&catalog_path).unwrap(), catalog_before);

        fs::remove_file(&catalog_path).unwrap();
        let missing_resp = ensure_catalog(&state)
            .expect_err("exclusive maintenance lock must block catalog auto-ensure");
        assert_eq!(missing_resp.status(), StatusCode::CONFLICT);
        let missing_body = rt
            .block_on(axum::body::to_bytes(missing_resp.into_body(), 1024 * 1024))
            .unwrap();
        let missing_body: serde_json::Value = serde_json::from_slice(&missing_body).unwrap();
        assert_eq!(
            missing_body["reason_code"],
            serde_json::json!("catalog_maintenance_busy")
        );
        assert!(
            !catalog_path.exists(),
            "blocked ensure_catalog must not recreate sessions.json"
        );
        drop(exclusive);
        let _ = fs::remove_dir_all(&base);
    }
}
