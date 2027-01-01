//! `motions-workbench` — local-only HTTP/WebSocket server for training,
//! live testing, and fast clinician rep-clip scoring.

pub mod autolabel;
pub mod autostart;
pub mod calibration;
pub mod client;
pub mod dot_cache;
pub mod embedded;
pub mod evidence;
pub mod guide;
pub mod labeling;
pub mod lineage;
pub mod lines;
pub mod mcp;
pub mod mcp_install;
pub mod maintenance;
pub mod media_store;
pub mod methods;
pub mod path_install;
pub mod profiles;
pub mod python_env;
pub mod routes;
pub mod rubrics;
pub mod service;
pub mod sessions;
pub mod state;
pub mod updater;

pub use autolabel::{
    AutolabelRequest, LlmProvider, PROMPT_VERSION, build_label_prompt, extract_submit_request,
    redact_secret, strip_markdown_fences,
};
pub use calibration::{
    CalibrationMetric, CalibrationReport, GoldLabelInput, MetricStats, compute_calibration,
};
pub use client::{Client as MotionsClient, ExitClass, exit_code, set_dotted_key};
pub use evidence::{
    BuildVideoOptions, EvidenceBuilder, RepCardMetrics, RepTaskCard, VideoBuildSummary,
    build_cards_for_video,
};
pub use labeling::{
    ApplyOutcome, ApplyParams, LabelFilterQuery, NextTaskQuery, ResolveLabelRequest,
    SubmitFaultAnswer, SubmitLabelRequest, apply_submission_to_labels, compute_contradictions,
    lease_next_task, resolve_consensus, validate_submission,
};
pub use lineage::{
    CompatibilityReport, InferenceCostEstimate, LineageGuardError, ParentRunInfo, RunStrategy,
};
pub use lines::{
    CreateLineRequest, ExperimentLineOutcome, ExperimentLineRecord, ExperimentLineStatus,
    ExperimentLinesStore, LineDataMode, LineDecisionEntry, LineDriftSummary, LineGuardError,
    LineWorkingBrief, UpdateLineRequest,
};
pub use profiles::{
    BodyRegion, ExerciseProfile, LegacyRubricMigrationReport, ProfileSource, SaveProfileOutcome,
    TagFieldSpec, bump_minor_version, list_profiles_layered, load_profile_layered,
    migrate_legacy_data_rubrics, normalize_and_validate_tags, save_profile_atomic, starter_profile,
    starter_segmentation, validate_tags_against_profile,
};
pub use routes::{
    PipelineStatus, build_router, compute_pipeline_status, compute_test_lock_fingerprint,
    settings_schema,
};
pub use rubrics::{
    CodeFaultEvaluation, CodeFaultRule, ComparisonOp, FeatureDeviation, ReferenceComparisonSummary,
    ReferenceDeviationRule, Rubric, RubricFault, compare_pose_profiles, evaluate_code_faults,
    evaluate_code_faults_full, evaluate_code_faults_with_signals, load_rubric,
    load_rubrics_from_dir,
};
pub use sessions::{
    CreateSessionRequest, SessionCatalog, SessionGuardError, StorageMaintenanceMode,
    TrainingSessionRecord, TrainingSessionStatus, TrainingSessionSummary, UpdateSessionRequest,
};
pub use state::{
    AppState, FaultDecider, FaultVerdict, GoldFaultVerdict, GoldReference, LabelSource, LabelStatus,
    LabelSubmission, ProjectIndex, PromotionDecision, RepLabel, RunAcceleratorInfo,
    RunPromotionStatus, TaskLease, TrainingRunEntry, TrainingRunMetrics, Verdict, VideoEntry,
    WorkbenchSettings,
    decide_run_promotion,
};

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

/// Configuration for running the local `motions` HTTP/WebSocket/MCP server.
#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub host: IpAddr,
    pub port: u16,
    pub repo_root: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub ui_dir: Option<PathBuf>,
    pub bundle_dir: Option<PathBuf>,
    pub no_auto_path: bool,
    pub port_fallback: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 8765,
            repo_root: None,
            data_dir: None,
            ui_dir: None,
            bundle_dir: None,
            no_auto_path: false,
            port_fallback: false,
        }
    }
}

/// Returns `true` when `dir` looks like a `motions` source checkout.
pub fn is_dev_checkout(dir: &std::path::Path) -> bool {
    dir.join("Cargo.toml").is_file()
        && dir.join("ui").join("index.html").is_file()
        && dir.join("rubrics").is_dir()
}

/// Runs the local `motions` workbench HTTP/WebSocket/MCP server until terminated.
///
/// Outside a source checkout, defaults to the shared per-user data directory
/// (`org.motions.workbench`), materializes embedded starter rubrics and training
/// scripts into `repo_root` when missing, and serves the embedded offline UI
/// whenever `ui_dir/index.html` is not present on disk.
pub async fn run_server(opts: ServeOptions) -> anyhow::Result<()> {
    if !opts.no_auto_path {
        let motions_bin = path_install::find_motions_binary_near_current_exe();
        if let Some(res) = path_install::ensure_on_path_auto(motions_bin.as_deref())
            && res.changed
        {
            if res.restart_shell_required {
                println!(
                    "motions CLI added to PATH at {} (open a new terminal to use `motions` everywhere)",
                    res.managed_target
                );
            } else {
                println!("motions CLI linked at {}", res.managed_target);
            }
        }
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let in_checkout = is_dev_checkout(&cwd);

    // Unified default workspace: CLI, MCP, and Desktop App always share
    // `org.motions.workbench` unless overridden via `--data-dir` / `MOTIONS_DATA_DIR`.
    // In a dev checkout, `repo_root` / `ui_dir` still point to the checkout for
    // live `ui/` editing and `training/.venv` discovery.
    let data_dir = opts
        .data_dir
        .unwrap_or_else(autostart::default_user_data_dir);
    let repo_root = opts.repo_root.unwrap_or_else(|| {
        if in_checkout {
            cwd.clone()
        } else {
            data_dir.clone()
        }
    });
    let ui_dir = opts.ui_dir.unwrap_or_else(|| repo_root.join("ui"));
    let bundle_dir = opts
        .bundle_dir
        .unwrap_or_else(|| data_dir.join("bundle"));

    if !is_dev_checkout(&repo_root)
        || !(repo_root.join("rubrics").is_dir()
            && repo_root.join("training").join("train_and_eval.py").is_file())
    {
        embedded::materialize_runtime_files(&repo_root)?;
    }

    // Migrate any legacy `<data_dir>/rubrics/*.json` seeded by older builds out of the Layer 2
    // project-override slot so stale files (e.g. missing `target_joints`) never shadow starter rubrics.
    let migration = profiles::migrate_legacy_data_rubrics(&data_dir, &repo_root);
    if !migration.migrated_to_exercises.is_empty() || !migration.archived_only.is_empty() {
        println!(
            "motions: migrated {} legacy rubric(s) from {} into layered profiles (archived {}); originals backed up in {}",
            migration.migrated_to_exercises.len(),
            data_dir.join("rubrics").display(),
            migration.archived_only.len(),
            data_dir.join("migrated_rubrics").display()
        );
    }
    for w in &migration.warnings {
        eprintln!("warning: legacy rubric migration: {w}");
    }

    let ui_source = if ui_dir.join("index.html").is_file() {
        "disk UI"
    } else {
        "embedded UI"
    };
    let record_data_dir = data_dir.clone();
    // AppState::new auto-ensures the ADR-038 session catalog (`session_0001`) and the
    // Main experiment line (`line_0001`) for this connected data dir.
    let mut state = AppState::new(repo_root, data_dir, ui_dir, bundle_dir)?;
    let connected_session_id = state.session_id.clone();
    let shutdown_notify = state.shutdown_notify.clone();

    let addr = SocketAddr::new(opts.host, opts.port);
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) if opts.port_fallback && err.kind() == std::io::ErrorKind::AddrInUse => {
            let fallback_addr = SocketAddr::new(opts.host, 0);
            let l = tokio::net::TcpListener::bind(fallback_addr).await?;
            let fb_port = l.local_addr().map(|a| a.port()).unwrap_or(0);
            eprintln!(
                "motions: notice: port {} is already in use; falling back to port {fb_port}",
                opts.port
            );
            l
        }
        Err(err) => return Err(err.into()),
    };
    let bound = listener.local_addr().unwrap_or(addr);
    state.is_loopback_bind = bound.ip().is_loopback();
    state.set_listen_addr(bound);
    let app = build_router(state);

    let pid = std::process::id();
    let record_host = match bound.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => "127.0.0.1".to_string(),
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) if v6.is_unspecified() => "[::1]".to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    };
    let bin_path = std::env::current_exe()
        .ok()
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let record = autostart::ServerRecord {
        url: format!("http://{record_host}:{}", bound.port()),
        host: bound.ip().to_string(),
        port: bound.port(),
        pid,
        version: env!("CARGO_PKG_VERSION").to_string(),
        bin_path,
        data_dir: record_data_dir.display().to_string(),
        started_at_ms: state::now_ms(),
    };
    let _ = autostart::write_server_record(&record_data_dir, &record);

    // Keep already-registered loopback HTTP MCP configs in sync if the port changed.
    // Guarded strictly to the real user data dir + env opt-out so isolated tests never
    // touch a developer's real agent configs.
    let is_default_data_dir = record_data_dir == autostart::default_user_data_dir();
    let sync_disabled = std::env::var("MOTIONS_NO_AUTO_MCP_SYNC").as_deref() == Ok("1");
    if bound.ip().is_loopback() && is_default_data_dir && !sync_disabled {
        let env = mcp_install::PlatformEnv::current();
        let synced = mcp_install::sync_installed_http_clients(&env, &record.url);
        for res in synced {
            if res.changed {
                eprintln!(
                    "motions: synced {} HTTP MCP endpoint to {}/mcp",
                    res.name, record.url
                );
            }
        }
    }

    struct ServerRecordGuard {
        data_dir: PathBuf,
        pid: u32,
    }
    impl Drop for ServerRecordGuard {
        fn drop(&mut self) {
            autostart::remove_server_record_if_pid(&self.data_dir, self.pid);
        }
    }
    let _record_guard = ServerRecordGuard {
        data_dir: record_data_dir,
        pid,
    };

    if bound.ip().is_loopback() {
        println!(
            "motions workbench listening at http://{bound} (local-only, {ui_source}, session {connected_session_id}, MCP HTTP at http://{bound}/mcp)"
        );
    } else {
        println!(
            "motions workbench listening at http://{bound} (LAN mode — trusted local network only, {ui_source}, session {connected_session_id}, MCP HTTP at http://{bound}/mcp)"
        );
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = shutdown_notify.notified() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
        })
        .await?;
    Ok(())
}
