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
    AngleRuleEvaluator, BridgeBuffer, CoordinateSpace, DotTableFrame, ExerciseId, SkeletonId,
    Split, assign_person_splits, build_window,
};
use motions_inference::{
    OneStageFormat, OneStageOnnxPoseBackend, extract_dot_table, inspect_onnx_input_size,
    probe_video, read_dot_table, verify_bundle, verify_sha256_file, write_dot_table,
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
    ActivityEvent, AppState, CancelJobResult, JobRecord, JobStatus, LabelSource, LabelStatus,
    LiveEvent, LiveSession, ModelEntry, ProjectIndex, RepLabel, RunPromotionStatus, SplitHealth,
    TestingVideoEntry, TrainingRunEntry, TrainingRunMetrics, VideoEntry, WorkbenchSettings,
    decide_run_promotion, detect_git_commit, downloadable_seeing_models, job_kind_to_step_id,
    next_run_id, now_ms, sync_dir_files,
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
        .route("/api/guide", get(get_guide_index))
        .route("/api/guide/{topic}", get(get_guide_topic))
        .route("/api/pipeline/status", get(get_pipeline_status))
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
        .route("/api/rubrics", get(rubrics::list_rubrics))
        .route("/api/rubrics/{exercise_id}", get(rubrics::get_rubric))
        .route(
            "/api/rubrics/{exercise_id}/faults/{fault_id}",
            patch(rubrics::set_rubric_fault),
        )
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
        .route("/api/labels/{id}/resolve", post(labeling::resolve_label))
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
        if query.refresh {
            crate::python_env::invalidate_python_env_cache();
        }
        crate::python_env::inspect_python_env(&repo_root, &data_dir)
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
    });
    Json(status)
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
                let msg = if let Some(ref gpu) = status.gpu_name {
                    format!("Python training environment ready (GPU: {gpu})")
                } else {
                    "Python training environment ready".to_string()
                };
                if let Ok(stats) = serde_json::to_value(&status) {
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
    let py_status = tokio::task::spawn_blocking(move || {
        crate::python_env::inspect_python_env(&py_repo, &py_data)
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
        issue: Some("Python environment probe failed".to_string()),
    });
    let training_scripts_ready = state.repo_root.join("training").join("train_and_eval.py").is_file()
        && state.repo_root.join("training").join("export_bundle.py").is_file();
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
        "environment": env_json,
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
/// JSON-RPC handler, 51 tools, prompts, and onboarding instructions as stdio `motions mcp`.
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
pub fn compute_pipeline_status_detailed(
    idx: &ProjectIndex,
    benchmark_exists: bool,
    bundle_loaded: bool,
    videos_with_reps_cards: usize,
    videos_reps_processed: usize,
    total_rep_cards: usize,
    calibration_available: bool,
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
    let labels_done = if train_count > 0 && test_count > 0 {
        accepted_train >= 1 && accepted_test >= 1
    } else {
        accepted_label_count >= 1
    };
    let trained_done = benchmark_exists;
    let bundle_done = bundle_loaded;

    let mut entries: Vec<(PipelineStep, String, String, serde_json::Value, String)> =
        Vec::with_capacity(8);
    let mut push = |id: &str,
                    title: &str,
                    done: bool,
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

    let all_dots_processed = videos_with_dots > 0 && videos_reps_processed >= videos_with_dots;
    let reps_done = all_dots_processed && total_rep_cards > 0;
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
    let labels_blocked = if labels_done {
        None
    } else if !dots_done {
        Some("Extract dot tables so rep boundaries can be reviewed before labeling.".to_string())
    } else if !reps_done {
        Some("Propose rep task cards before labeling so agents can pull tasks from the queue.".to_string())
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
        labels_blocked,
        format!(
            "{accepted_label_count} accepted/gold label(s) (train={accepted_train}, test={accepted_test}, gold={gold_label_count}, proposed={proposed_label_count}, disputed={disputed_label_count}) out of {label_count} total."
        ),
        &label_command,
        label_mcp_tool,
        label_mcp_args,
        &label_explanation,
    );

    push(
        "trained",
        "Train and benchmark the judging model",
        trained_done,
        (!trained_done && !labels_done)
            .then(|| "Reach at least 1 accepted or gold label in both train and test splits before running training.".to_string()),
        if trained_done {
            format!("Benchmark report found at {}.", idx.benchmark_report_path)
        } else {
            format!(
                "Benchmark report not found at {}.",
                idx.benchmark_report_path
            )
        },
        "motions train --wait",
        "train_start",
        serde_json::json!({ "wait": false }),
        "Run the angle-rule, supervised and JEPA/MAE training benchmark on person-level splits and export the ONNX bundle (locks the test split).",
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
        "bundle_load",
        serde_json::json!({}),
        "Load the verified ONNX judging bundle into memory so the Testing view can evaluate movement.",
    );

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
    }
}

async fn get_pipeline_status(State(state): State<AppState>) -> Response {
    let (idx, dot_videos) = {
        let idx = state.index.read().await;
        let vids: Vec<(String, bool)> = idx
            .videos
            .iter()
            .filter(|v| v.dot_table_path.as_deref().is_some_and(|p| !p.trim().is_empty()))
            .map(|v| (v.video_id.clone(), v.reps_proposed))
            .collect();
        (idx.clone(), vids)
    };
    let benchmark_exists = FsPath::new(&idx.benchmark_report_path).is_file();
    let bundle_loaded = state
        .bundle_info
        .lock()
        .expect("bundle_info mutex")
        .is_some();
    let data_dir = state.data_dir.clone();
    let (videos_with_cards, videos_processed, total_cards, reps_by_video, calibration_available) =
        tokio::task::spawn_blocking(move || {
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
            for c in &cards {
                if let Some(vid) = c.get("video_id").and_then(|v| v.as_str()) {
                    *by_video.entry(vid.to_string()).or_insert(0) += 1;
                }
            }
            let cal_avail = data_dir.join("calibration_report.json").is_file();
            (with_cards, processed, total_cards, by_video, cal_avail)
        })
        .await
        .unwrap_or((0, 0, 0, HashMap::new(), false));
    let mut status = compute_pipeline_status_detailed(
        &idx,
        benchmark_exists,
        bundle_loaded,
        videos_with_cards,
        videos_processed,
        total_cards,
        calibration_available,
    );
    status.by_exercise = build_by_exercise_matrix(&idx, &reps_by_video);
    Json(status).into_response()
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
    let offset = q.offset.unwrap_or(0);

    let idx = state.index.read().await;
    let filtered: Vec<VideoEntry> = idx
        .videos
        .iter()
        .filter(|v| split_filter.is_none_or(|s| v.split == s))
        .filter(|v| ex_filter.is_none_or(|ex| v.exercise_id == ex))
        .filter(|v| person_filter.is_none_or(|p| v.person_id == p))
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
        reps_proposed: false,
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
        reps_proposed: false,
    };

    let mut idx = state.index.write().await;
    idx.videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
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
    let filename = src_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("clip.mp4")
        .replace(['/', '\\'], "_");
    let testing_dir = state.data_dir.join("testing_videos");
    if let Err(e) = fs::create_dir_all(&testing_dir) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    let dst = testing_dir.join(format!("{}_{}", now_ms(), filename));
    if let Err(e) = fs::copy(&src_path, &dst) {
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to copy testing video into sandbox: {e}"),
        );
    }

    let mut idx = state.index.write().await;
    let entry = TestingVideoEntry {
        video_id: next_testing_video_id(&idx.testing_videos),
        filename,
        local_path: dst.display().to_string(),
        exercise_id,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        uploaded_at_ms: now_ms(),
    };
    idx.testing_videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        let _ = fs::remove_file(&dst);
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    (StatusCode::CREATED, Json(entry)).into_response()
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

    let (entry, default_engine, bridge_cfg) = {
        let idx = state.index.read().await;
        let found = idx.testing_videos.iter().find(|v| v.video_id == id).cloned();
        (
            found,
            idx.settings.default_judging_engine.clone(),
            idx.settings.bridge.clone(),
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
    if engine != "onnx" && engine != "baseline" {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("invalid engine '{engine}' (expected 'onnx' or 'baseline')"),
        );
    }

    let exercise_id_str = req
        .exercise_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(entry.exercise_id.as_str())
        .to_string();
    let exercise = parse_exercise(&exercise_id_str);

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

    let judging = std::sync::Arc::clone(&state.judging);
    let video_id = entry.video_id.clone();
    let eval_res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, (StatusCode, String)> {
        let table = read_dot_table(&dot_path)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("failed reading dot table: {e}")))?;
        let total_frames = table.frames.len();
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

        if engine == "onnx" {
            let mut guard = judging.lock().expect("judging mutex");
            let Some(backend) = guard.as_mut() else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "No trained ONNX judging bundle is loaded. Complete Training or switch engine to 'baseline' first.".to_string(),
                ));
            };
            backend.reset_counters();
            for frame in table.frames {
                buffer.push(frame);
                if let Some(window) = buffer.build_latest(None) {
                    let out = backend
                        .evaluate_window(exercise, &window)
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
                    last_evaluation = serde_json::to_value(&out).ok();
                }
            }
        } else {
            let mut eval = AngleRuleEvaluator::new(exercise);
            for frame in table.frames {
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

        Ok(serde_json::json!({
            "video_id": video_id,
            "exercise_id": exercise_id_str,
            "engine": engine,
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
        }))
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
    let mut saved_path: Option<PathBuf> = None;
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
                let testing_dir = state.data_dir.join("testing_videos");
                if let Err(e) = fs::create_dir_all(&testing_dir) {
                    return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
                }
                let dst = testing_dir.join(format!("{}_{}", now_ms(), filename));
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
    let meta = match probe_video(&dst) {
        Ok(m) => m,
        Err(e) => {
            let _ = fs::remove_file(&dst);
            return json_err(StatusCode::BAD_REQUEST, format!("invalid video file: {e}"));
        }
    };

    let entry = TestingVideoEntry {
        video_id: format!("testvid_{}", now_ms()),
        filename,
        local_path: dst.display().to_string(),
        exercise_id,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        duration_ms: meta.duration_ms,
        dot_table_path: None,
        uploaded_at_ms: now_ms(),
    };

    let mut idx = state.index.write().await;
    idx.testing_videos.push(entry.clone());
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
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
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        entry
    };

    let _ = fs::remove_file(&removed.local_path);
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

        let load_path = model_path_str.clone();
        let load_mid = model_id.clone();
        let backend_res = tokio::task::spawn_blocking(move || {
            OneStageOnnxPoseBackend::load(
                FsPath::new(&load_path),
                &load_mid,
                "1.0.0",
                skeleton_id,
                input_w,
                input_h,
                output_format,
            )
        })
        .await;
        let backend = match backend_res {
            Ok(Ok(b)) => std::sync::Arc::new(std::sync::Mutex::new(b)),
            Ok(Err(e)) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };

        if cancel.is_cancelled() {
            return;
        }

        let vid_id = video.video_id.clone();
        let vid_name = video.filename.clone();
        let dots_dir = state_bg.data_dir.join("testing_dots");
        let _ = fs::create_dir_all(&dots_dir);
        let dots_out = dots_dir.join(format!("{vid_id}.json"));
        let dots_out_for_task = dots_out.clone();
        let b_clone = std::sync::Arc::clone(&backend);
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<usize> {
            let mut guard = b_clone.lock().expect("pose backend mutex");
            let (table, _, _) = extract_dot_table(
                FsPath::new(&video.local_path),
                &video.video_id,
                "testing_sandbox",
                &mut *guard,
                tracker_cfg,
                None,
            )?;
            write_dot_table(&dots_out_for_task, &table)?;
            Ok(table.frames.len())
        })
        .await;

        match res {
            Ok(Ok(count)) => {
                let dot_str = dots_out.display().to_string();
                let mut idx = state_bg.index.write().await;
                if let Some(v) = idx.testing_videos.iter_mut().find(|v| v.video_id == vid_id) {
                    v.dot_table_path = Some(dot_str);
                }
                let _ = idx.save_atomic(&state_bg.index_path);
                state_bg
                    .set_job_stats(
                        &job_id_bg,
                        serde_json::json!({ "video_id": vid_id, "frames": count, "testing_only": true }),
                    )
                    .await;
                state_bg
                    .push_job_log(
                        &job_id_bg,
                        JobStatus::Succeeded,
                        1.0,
                        format!("Extracted {count} frames for testing clip {vid_name}"),
                    )
                    .await;
            }
            Ok(Err(e)) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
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
    if let Some(s) = req.split {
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
    let updated = video.clone();
    if let Err(e) = idx.save_atomic(&state.index_path) {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(updated).into_response()
}

async fn delete_video(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (dot_path_opt, labels_removed) = {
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
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        (removed.dot_table_path, removed_labels)
    };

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
    #[serde(default)]
    notes: String,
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
    let actor = headers
        .get("x-motions-actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let is_agent = actor.as_deref().is_some_and(|a| a.starts_with("agent:"));
    let mut idx = state.index.write().await;
    let video_meta = idx
        .videos
        .iter()
        .find(|v| v.video_id == req.video_id)
        .map(|v| (v.person_id.clone(), v.exercise_id.clone()));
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
    let label = RepLabel {
        label_id: format!("lbl_{}", now_ms()),
        video_id: req.video_id,
        person_id,
        exercise_id,
        start_ms: req.start_ms,
        end_ms: req.end_ms,
        quality: req.quality,
        fault_joints: req.fault_joints,
        notes: req.notes,
        created_at_ms: now_ms(),
        rep_id: None,
        status: LabelStatus::Accepted,
        source: if is_agent { LabelSource::Agent } else { LabelSource::Human },
        rubric_version: None,
        card_sha256: None,
        fault_verdicts: Vec::new(),
        submissions: Vec::new(),
        gold_reference: None,
        resolved_by: is_agent.then_some(actor).flatten(),
    };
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
        input_size: resolved_input_size,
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
    let model_dir = state.data_dir.join("models");
    let part_path = model_dir.join(format!("{}.onnx.part", spec.model_id));
    let final_path = model_dir.join(format!("{}.onnx", spec.model_id));

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        // Skip network re-download if the verified file is already present on disk.
        let already_verified = {
            let fp = final_path.clone();
            let sha = spec_bg.sha256.clone();
            tokio::task::spawn_blocking(move || fp.is_file() && verify_sha256_file(&fp, &sha).is_ok())
                .await
                .unwrap_or(false)
        };
        if already_verified {
            let entry = ModelEntry {
                model_id: spec_bg.model_id.clone(),
                name: spec_bg.name.clone(),
                architecture: spec_bg.architecture.clone(),
                skeleton_id: spec_bg.skeleton_id,
                licence: spec_bg.licence.clone(),
                commercial_ok: spec_bg.commercial_ok,
                status: "registered".to_string(),
                local_path: Some(final_path.display().to_string()),
                sha256: Some(spec_bg.sha256.clone()),
                input_size: spec_bg.input_size.clone(),
                output_format: spec_bg.output_format,
                notes: spec_bg.description.clone(),
            };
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
        let part_path_bg = part_path.clone();

        let dl_cancel = cancel.clone();
        let dl_task = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            if dl_cancel.is_cancelled() {
                anyhow::bail!("cancelled");
            }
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
                if dl_cancel.is_cancelled() {
                    drop(file);
                    let _ = fs::remove_file(&part_path_bg);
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
            Ok(Ok(actual_sha)) if !cancel.is_cancelled() => {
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
            Ok(Ok(_)) => {
                let _ = fs::remove_file(&part_path);
            }
            Ok(Err(e)) => {
                let _ = fs::remove_file(&part_path);
                if !cancel.is_cancelled() {
                    state_bg.fail_job(&job_id_bg, e.to_string()).await;
                }
            }
            Err(e) => {
                let _ = fs::remove_file(&part_path);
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
    skip_existing: bool,
}

async fn start_extract_job(
    State(state): State<AppState>,
    Json(req): Json<ExtractJobRequest>,
) -> Response {
    let (all_targets, missing_ids, tracker_cfg, active_model): (
        Vec<VideoEntry>,
        Vec<String>,
        motions_core::TrackerConfig,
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
        (list, missing, idx.settings.tracker, reg)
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

    let skipped_existing: usize;
    let targets: Vec<VideoEntry> = if req.skip_existing {
        let mut kept = Vec::new();
        let mut skipped = 0usize;
        for v in all_targets {
            if v.dot_table_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty() && FsPath::new(p).is_file())
            {
                skipped += 1;
            } else {
                kept.push(v);
            }
        }
        skipped_existing = skipped;
        kept
    } else {
        skipped_existing = 0;
        all_targets
    };

    let override_path = req
        .pose_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let model_path_opt = override_path
        .clone()
        .or_else(|| active_model.as_ref().and_then(|m| m.local_path.clone()));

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

    let using_different_override = override_path.as_deref().is_some_and(|ov| {
        active_model
            .as_ref()
            .and_then(|m| m.local_path.as_deref())
            != Some(ov)
    });

    let model_id = if using_different_override {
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
    let skeleton_id = if using_different_override {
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
    let input_size_vec = override_detected_size
        .or_else(|| active_model.as_ref().map(|m| m.input_size.clone()))
        .unwrap_or_else(|| vec![1, 3, 256, 256]);
    let (input_h, input_w) = if input_size_vec.len() == 4 && input_size_vec[3] == 3 {
        (input_size_vec[1], input_size_vec[2])
    } else {
        (
            input_size_vec.get(2).copied().unwrap_or(256),
            input_size_vec.get(3).copied().unwrap_or(256),
        )
    };
    let output_format = if using_different_override {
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

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        if targets.is_empty() {
            state_bg
                .set_job_stats(
                    &job_id_bg,
                    serde_json::json!({ "extracted": 0, "skipped": skipped_existing }),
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

        let load_path = model_path_str.clone();
        let load_mid = model_id.clone();
        let backend_res = tokio::task::spawn_blocking(move || {
            OneStageOnnxPoseBackend::load(
                std::path::Path::new(&load_path),
                &load_mid,
                "1.0.0",
                skeleton_id,
                input_w,
                input_h,
                output_format,
            )
        })
        .await;
        let backend = match backend_res {
            Ok(Ok(b)) => std::sync::Arc::new(std::sync::Mutex::new(b)),
            Ok(Err(e)) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
            Err(e) => {
                state_bg.fail_job(&job_id_bg, e.to_string()).await;
                return;
            }
        };

        let total = targets.len();
        let mut extracted_count = 0usize;
        for (i, video) in targets.into_iter().enumerate() {
            if cancel.is_cancelled() {
                state_bg
                    .set_job_stats(
                        &job_id_bg,
                        serde_json::json!({
                            "extracted": extracted_count,
                            "skipped": skipped_existing,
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
            let b_clone = std::sync::Arc::clone(&backend);
            let res = tokio::task::spawn_blocking(move || -> anyhow::Result<usize> {
                let mut guard = b_clone.lock().expect("pose backend mutex");
                let (table, _, _) = extract_dot_table(
                    std::path::Path::new(&video.local_path),
                    &video.video_id,
                    &video.person_id,
                    &mut *guard,
                    tracker_cfg,
                    None,
                )?;
                write_dot_table(&dots_out, &table)?;
                Ok(table.frames.len())
            })
            .await;

            match res {
                Ok(Ok(count)) => {
                    extracted_count += 1;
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
                    state_bg
                        .set_job_stats(
                            &job_id_bg,
                            serde_json::json!({
                                "extracted": extracted_count,
                                "skipped": skipped_existing,
                                "failed_video_id": vid_id,
                            }),
                        )
                        .await;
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
            .set_job_stats(
                &job_id_bg,
                serde_json::json!({
                    "extracted": extracted_count,
                    "skipped": skipped_existing,
                }),
            )
            .await;
        state_bg
            .push_job_log(
                &job_id_bg,
                JobStatus::Succeeded,
                1.0,
                format!(
                    "All dot tables extracted and verified (extracted {extracted_count}, skipped {skipped_existing})."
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
        for (i, video) in targets.into_iter().enumerate() {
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
                    {
                        let mut idx = state_bg.index.write().await;
                        if let Some(v) = idx.videos.iter_mut().find(|v| v.video_id == vid_id)
                            && !v.reps_proposed
                        {
                            v.reps_proposed = true;
                            let _ = idx.save_atomic(&state_bg.index_path);
                        }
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
    let cards = match res {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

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

#[derive(Debug, Deserialize, Default)]
struct TrainJobRequest {
    epochs: Option<u32>,
    #[serde(default)]
    force_promote: bool,
}

struct ParsedBenchmarkSummary {
    selected_model: String,
    metrics: TrainingRunMetrics,
    unique_people: usize,
    labels_used: usize,
}

fn parse_benchmark_summary(report_path: &FsPath) -> anyhow::Result<ParsedBenchmarkSummary> {
    let raw = fs::read_to_string(report_path)?;
    let report: serde_json::Value = serde_json::from_str(&raw)?;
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

    Ok(ParsedBenchmarkSummary {
        selected_model,
        metrics: TrainingRunMetrics {
            phase_accuracy,
            rep_count_mae,
            quality_f1,
            fault_f1,
            combined_score,
        },
        unique_people,
        labels_used,
    })
}

async fn start_train_job(
    State(state): State<AppState>,
    Json(req): Json<TrainJobRequest>,
) -> Response {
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
    let (run_id, videos_total, train_videos, test_videos) = {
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
        (rid, total, tr, te)
    };

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let run_id_bg = run_id.clone();

    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        let python = resolve_training_python(&state_bg.repo_root, &state_bg.data_dir);
        let train_script = state_bg.repo_root.join("training").join("train_and_eval.py");
        let export_script = state_bg.repo_root.join("training").join("export_bundle.py");
        let live_artifacts_dir = state_bg.repo_root.join("training").join("artifacts");
        let run_dir = runs_root.join(&run_id_bg);
        let run_artifacts_dir = run_dir.join("artifacts");
        let run_bundle_dir = run_dir.join("bundle");

        let py_status = crate::python_env::inspect_python_env(&state_bg.repo_root, &state_bg.data_dir);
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
        if let Err(e) = fs::create_dir_all(&run_artifacts_dir)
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
            .arg(&train_script)
            .arg("--index-path")
            .arg(&state_bg.index_path)
            .arg("--out-dir")
            .arg(&run_artifacts_dir)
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
                let _ = fs::remove_dir_all(&run_dir);
                state_bg
                    .fail_job(&job_id_bg, format!("train_and_eval.py exited with {s}"))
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
        let export_child = match Command::new(&python)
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
            .current_dir(&state_bg.repo_root)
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

        let git_commit = detect_git_commit(&state_bg.repo_root);
        let live_bundle_exists = resolved_bundle_dir.join("manifest.json").is_file();
        let (decision, prev_champion_id, prev_champion_score) = {
            let idx = state_bg.index.read().await;
            let champ = idx
                .active_run_id
                .as_deref()
                .and_then(|aid| idx.runs.iter().find(|r| r.run_id == aid));
            let dec = decide_run_promotion(
                parsed.metrics.combined_score,
                champ,
                live_bundle_exists,
                force_promote,
            );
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
        };

        {
            let mut idx = state_bg.index.write().await;
            if decision.promote {
                for r in idx.runs.iter_mut() {
                    if r.status == RunPromotionStatus::Promoted {
                        r.status = RunPromotionStatus::Superseded;
                    }
                }
                idx.active_run_id = Some(run_id_bg.clone());
            }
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
        }

        state_bg
            .set_job_stats(
                &job_id_bg,
                serde_json::json!({
                    "run_id": run_id_bg,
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
                }),
            )
            .await;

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
                        let kind = state
                            .jobs
                            .read()
                            .await
                            .get(&evt.job_id)
                            .map(|j| j.kind.clone());
                        let step_id = kind.as_deref().and_then(job_kind_to_step_id);
                        let msg = serde_json::json!({
                            "type": "job",
                            "event": evt,
                            "kind": kind,
                            "step_id": step_id,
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
    let path = state.index.read().await.benchmark_report_path.clone();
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
}

async fn list_runs(
    State(state): State<AppState>,
    query: Result<Query<ListRunsQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let (active_run_id, mut runs) = {
        let idx = state.index.read().await;
        (idx.active_run_id.clone(), idx.runs.clone())
    };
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
    }))
    .into_response()
}

async fn get_run(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (run, active_run_id) = {
        let idx = state.index.read().await;
        (
            idx.runs.iter().find(|r| r.run_id == id).cloned(),
            idx.active_run_id.clone(),
        )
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
    let live_artifacts_dir = state.repo_root.join("training").join("artifacts");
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
            reps_proposed: false,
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
}
