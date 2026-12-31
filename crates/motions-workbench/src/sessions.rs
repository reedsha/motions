//! Training-session catalog and lifecycle helpers (ADR-038 v2 Slice 1A).
//!
//! One process is bound to one training session at a time. A catalog root
//! holds `sessions.json`, a shared `models/` directory, and one subdirectory
//! per additional session under `sessions/`.
//!
//! The legacy connected directory migrates in place as `session_0001`: no
//! files are moved, renamed, or deleted. New sessions created through
//! `create_empty_session` start genuinely empty (fresh index, no videos,
//! labels, models, or runs) and never modify another session's files.
//! Switching away is checked with `check_safe_switch_away`: a session with
//! active jobs must not have its engine killed or restarted.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use crate::state::{ProjectIndex, now_ms};

/// File name of the session catalog inside a catalog root (ADR-038).
pub const SESSIONS_CATALOG_FILE: &str = "sessions.json";
/// Subdirectory of a catalog root holding per-session data directories.
pub const SESSIONS_SUBDIR: &str = "sessions";
/// Session id assigned to the in-place migrated legacy directory.
pub const DEFAULT_SESSION_ID: &str = "session_0001";
/// Default title for a session registered from a connected directory.
pub const DEFAULT_SESSION_TITLE: &str = "Main Training session";
/// Name of the shared models directory inside a catalog root.
pub const SHARED_MODELS_DIR_NAME: &str = "models";

/// Lifecycle status of a training session (ADR-038).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainingSessionStatus {
    /// The session is the normal, usable session.
    #[default]
    Active,
    /// The session is kept for reference but is not the working session.
    Archived,
}

impl TrainingSessionStatus {
    /// Stable lowercase name: `"active"` or `"archived"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Archived => "archived",
        }
    }
}

impl std::fmt::Display for TrainingSessionStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// One training session recorded in the catalog (ADR-038).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingSessionRecord {
    pub session_id: String,
    pub title: String,
    pub data_dir: String,
    pub status: TrainingSessionStatus,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default)]
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_models_dir: Option<String>,
}

/// The `sessions.json` catalog stored at a catalog root (ADR-038).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCatalog {
    pub version: u32,
    pub sessions: Vec<TrainingSessionRecord>,
    pub default_session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_opened_session_id: Option<String>,
}

impl Default for SessionCatalog {
    fn default() -> Self {
        Self {
            version: 1,
            sessions: Vec::new(),
            default_session_id: DEFAULT_SESSION_ID.to_string(),
            last_opened_session_id: None,
        }
    }
}

/// A session record enriched with live/derived summary facts (ADR-038).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingSessionSummary {
    pub session_id: String,
    pub title: String,
    pub data_dir: String,
    pub status: TrainingSessionStatus,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_models_dir: Option<String>,
    pub is_connected: bool,
    pub last_url: Option<String>,
    pub engine_healthy: bool,
    pub current_step: Option<String>,
    pub completed_runs: usize,
    pub active_run_id: Option<String>,
    pub videos_total: usize,
    pub labels_total: usize,
    pub test_split_locked: bool,
    pub active_jobs: usize,
    pub is_empty: bool,
}

/// Request to create a genuinely empty training session (ADR-038).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CreateSessionRequest {
    pub title: String,
    #[serde(default)]
    pub notes: String,
}

/// Request to rename, archive/unarchive, or annotate a session (ADR-038).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct UpdateSessionRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub status: Option<TrainingSessionStatus>,
    #[serde(default)]
    pub notes: Option<String>,
}

/// One suggested follow-up tool in a guardrail error (ADR-038 shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSuggestedTool {
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_json::Value>,
}

impl SessionSuggestedTool {
    /// Build a suggested-tool entry.
    pub fn new(tool: impl Into<String>, args: Option<serde_json::Value>) -> Self {
        Self {
            tool: tool.into(),
            args,
        }
    }
}

/// Structured guardrail error for session operations (ADR-038 shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionGuardError {
    pub error: String,
    pub reason_code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_tools: Vec<SessionSuggestedTool>,
}

impl SessionGuardError {
    /// Build an error from a stable reason code and a human message.
    pub fn new(reason_code: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            error: error.into(),
            reason_code: reason_code.into(),
            details: None,
            suggested_tools: Vec::new(),
        }
    }

    /// Attach a JSON details object.
    pub fn with_details(mut self, details: serde_json::Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Attach suggested follow-up tools.
    pub fn with_suggested_tools(mut self, suggested_tools: Vec<SessionSuggestedTool>) -> Self {
        self.suggested_tools = suggested_tools;
        self
    }

    /// JSON with exactly `error`, `reason_code`, `details`, `suggested_tools`.
    pub fn tool_json(&self) -> serde_json::Value {
        serde_json::json!({
            "error": self.error,
            "reason_code": self.reason_code,
            "details": self.details,
            "suggested_tools": self.suggested_tools
        })
    }

    /// Alias for `tool_json`.
    pub fn to_json(&self) -> serde_json::Value {
        self.tool_json()
    }
}

impl std::fmt::Display for SessionGuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for SessionGuardError {}

fn session_guard(
    reason_code: &str,
    error: impl Into<String>,
    details: Option<serde_json::Value>,
    tools: Vec<SessionSuggestedTool>,
) -> SessionGuardError {
    SessionGuardError {
        error: error.into(),
        reason_code: reason_code.to_string(),
        details,
        suggested_tools: tools,
    }
}

fn suggested_tool(tool: &str, args: Option<serde_json::Value>) -> SessionSuggestedTool {
    SessionSuggestedTool {
        tool: tool.to_string(),
        args,
    }
}

fn find_record_for_data_dir<'a>(
    catalog: &'a SessionCatalog,
    data_dir: &Path,
) -> Option<&'a TrainingSessionRecord> {
    catalog.sessions.iter().find(|record| {
        if Path::new(&record.data_dir) == data_dir {
            return true;
        }
        let record_canonical = fs::canonicalize(Path::new(&record.data_dir));
        let dir_canonical = fs::canonicalize(data_dir);
        match (record_canonical, dir_canonical) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    })
}

/// Catalog root for a connected dir: strips a trailing `sessions/session_<digits>`.
/// Any other path is returned unchanged; this never panics (ADR-038).
pub fn resolve_catalog_root(data_dir: &Path) -> PathBuf {
    let Some(file_name) = data_dir.file_name().and_then(OsStr::to_str) else {
        return data_dir.to_path_buf();
    };
    let Some(parent) = data_dir.parent() else {
        return data_dir.to_path_buf();
    };
    let Some(parent_name) = parent.file_name().and_then(OsStr::to_str) else {
        return data_dir.to_path_buf();
    };
    if parent_name != "sessions" || !is_valid_session_id(file_name) {
        return data_dir.to_path_buf();
    }
    let Some(suffix) = file_name.strip_prefix("session_") else {
        return data_dir.to_path_buf();
    };
    if suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_digit()) {
        return data_dir.to_path_buf();
    }
    match suffix.parse::<u64>() {
        Ok(value) if value > 0 => {}
        _ => return data_dir.to_path_buf(),
    }
    match parent.parent() {
        Some(grandparent) => grandparent.to_path_buf(),
        None => data_dir.to_path_buf(),
    }
}

/// Shared models directory for a catalog root (ADR-038).
pub fn shared_models_dir(catalog_root: &Path) -> PathBuf {
    catalog_root.join(SHARED_MODELS_DIR_NAME)
}

/// Path of the catalog file inside a catalog root (ADR-038).
pub fn catalog_path(catalog_root: &Path) -> PathBuf {
    catalog_root.join(SESSIONS_CATALOG_FILE)
}

/// True iff `raw` is a safe session id slug: lowercase, digits, `_`, `-` (ADR-038).
pub fn is_valid_session_id(raw: &str) -> bool {
    !raw.is_empty()
        && raw
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Next free `session_NNNN` id above the numeric maximum in the catalog (ADR-038).
pub fn next_session_id(catalog: &SessionCatalog) -> String {
    let mut max: u32 = 0;
    for session in &catalog.sessions {
        if let Some(suffix) = session.session_id.strip_prefix("session_")
            && !suffix.is_empty()
            && suffix.chars().all(|c| c.is_ascii_digit())
            && let Ok(value) = suffix.parse::<u32>()
            && value > max
        {
            max = value;
        }
    }
    format!("session_{:04}", max.saturating_add(1))
}

/// Load `sessions.json` from a catalog root; `Ok(None)` when the file is absent.
/// A stored version of 0 is normalized to 1 (ADR-038).
pub fn load_catalog(catalog_root: &Path) -> Result<Option<SessionCatalog>> {
    let path = catalog_path(catalog_root);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path)
        .with_context(|| format!("read session catalog {}", path.display()))?;
    let mut catalog: SessionCatalog = serde_json::from_str(&text)
        .with_context(|| format!("parse session catalog {}", path.display()))?;
    if catalog.version == 0 {
        catalog.version = 1;
    }
    Ok(Some(catalog))
}

/// Atomically save `sessions.json` via a `sessions.json.tmp.<pid>` rename (ADR-038).
pub fn save_catalog_atomic(catalog_root: &Path, catalog: &SessionCatalog) -> Result<()> {
    fs::create_dir_all(catalog_root).with_context(|| {
        format!(
            "create session catalog directory {}",
            catalog_root.display()
        )
    })?;
    let target = catalog_path(catalog_root);
    let tmp_path = catalog_root.join(format!(
        "{SESSIONS_CATALOG_FILE}.tmp.{}",
        std::process::id()
    ));
    let text = serde_json::to_string_pretty(catalog)
        .with_context(|| format!("serialize session catalog {}", target.display()))?;
    fs::write(&tmp_path, &text)
        .with_context(|| format!("write temporary session catalog {}", tmp_path.display()))?;
    match fs::rename(&tmp_path, &target) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            if !target.exists() {
                let _ = fs::remove_file(&tmp_path);
                let message = format!(
                    "rename temporary session catalog {} to {}: {first_err}",
                    tmp_path.display(),
                    target.display()
                );
                return Err(first_err).context(message);
            }
            if let Err(remove_err) = fs::remove_file(&target) {
                let _ = fs::remove_file(&tmp_path);
                let message = format!(
                    "remove existing session catalog {} before rename: {remove_err} \
                     (previous rename error: {first_err})",
                    target.display()
                );
                return Err(remove_err).context(message);
            }
            match fs::rename(&tmp_path, &target) {
                Ok(()) => Ok(()),
                Err(second_err) => {
                    let _ = fs::remove_file(&tmp_path);
                    let message = format!(
                        "rename temporary session catalog {} to {} after removing existing \
                         catalog: {second_err} (previous rename error: {first_err})",
                        tmp_path.display(),
                        target.display()
                    );
                    Err(second_err).context(message)
                }
            }
        }
    }
}

/// Register a connected data dir in the catalog without moving any file (ADR-038).
/// A fresh root migrates in place as `session_0001`; later calls return the
/// existing id and refresh `last_opened_session_id`.
pub fn ensure_catalog_for_connected_dir(
    data_dir: &Path,
    default_title: Option<&str>,
) -> Result<(PathBuf, SessionCatalog, String)> {
    let catalog_root = resolve_catalog_root(data_dir);
    fs::create_dir_all(&catalog_root).with_context(|| {
        format!(
            "create session catalog directory {}",
            catalog_root.display()
        )
    })?;
    let title = default_title
        .map(|t| t.to_string())
        .unwrap_or_else(|| DEFAULT_SESSION_TITLE.to_string());
    let now = now_ms();
    let shared_dir_string = shared_models_dir(&catalog_root).display().to_string();
    match load_catalog(&catalog_root)? {
        None => {
            let record = TrainingSessionRecord {
                session_id: DEFAULT_SESSION_ID.to_string(),
                title: title.clone(),
                data_dir: data_dir.display().to_string(),
                status: TrainingSessionStatus::Active,
                created_at_ms: now,
                updated_at_ms: now,
                notes: String::new(),
                shared_models_dir: Some(shared_dir_string.clone()),
            };
            let catalog = SessionCatalog {
                version: 1,
                sessions: vec![record],
                default_session_id: DEFAULT_SESSION_ID.to_string(),
                last_opened_session_id: Some(DEFAULT_SESSION_ID.to_string()),
            };
            save_catalog_atomic(&catalog_root, &catalog)?;
            Ok((catalog_root, catalog, DEFAULT_SESSION_ID.to_string()))
        }
        Some(mut catalog) => {
            if catalog.sessions.is_empty() {
                let record = TrainingSessionRecord {
                    session_id: DEFAULT_SESSION_ID.to_string(),
                    title: title.clone(),
                    data_dir: data_dir.display().to_string(),
                    status: TrainingSessionStatus::Active,
                    created_at_ms: now,
                    updated_at_ms: now,
                    notes: String::new(),
                    shared_models_dir: Some(shared_dir_string.clone()),
                };
                catalog.sessions.push(record);
                catalog.default_session_id = DEFAULT_SESSION_ID.to_string();
                catalog.last_opened_session_id = Some(DEFAULT_SESSION_ID.to_string());
                save_catalog_atomic(&catalog_root, &catalog)?;
                return Ok((catalog_root, catalog, DEFAULT_SESSION_ID.to_string()));
            }
            let existing_id = find_record_for_data_dir(&catalog, data_dir)
                .map(|record| record.session_id.clone());
            if let Some(id) = existing_id {
                let mut changed = false;
                if catalog.last_opened_session_id.as_deref() != Some(id.as_str()) {
                    catalog.last_opened_session_id = Some(id.clone());
                    changed = true;
                }
                if catalog.default_session_id.is_empty() {
                    catalog.default_session_id = id.clone();
                    changed = true;
                }
                if changed {
                    save_catalog_atomic(&catalog_root, &catalog)?;
                }
                return Ok((catalog_root, catalog, id));
            }
            let id = next_session_id(&catalog);
            let record = TrainingSessionRecord {
                session_id: id.clone(),
                title: title.clone(),
                data_dir: data_dir.display().to_string(),
                status: TrainingSessionStatus::Active,
                created_at_ms: now,
                updated_at_ms: now,
                notes: String::new(),
                shared_models_dir: Some(shared_dir_string.clone()),
            };
            catalog.sessions.push(record);
            if catalog.default_session_id.is_empty() {
                catalog.default_session_id = id.clone();
            }
            catalog.last_opened_session_id = Some(id.clone());
            save_catalog_atomic(&catalog_root, &catalog)?;
            Ok((catalog_root, catalog, id))
        }
    }
}

/// Create a genuinely empty session under `<catalog_root>/sessions/<id>/` (ADR-038).
/// Never touches any existing session's directory or index. Creating does not
/// change `last_opened_session_id`.
pub fn create_empty_session(
    catalog_root: &Path,
    req: CreateSessionRequest,
) -> std::result::Result<(TrainingSessionRecord, SessionCatalog), SessionGuardError> {
    let title = req.title.trim().to_string();
    let title_len = title.chars().count();
    if title.is_empty() || title_len > 120 {
        return Err(session_guard(
            "invalid_session_title",
            "Training session title must be non-empty and at most 120 characters",
            Some(serde_json::json!({"title_len": title_len})),
            vec![suggested_tool(
                "training_sessions_create",
                Some(serde_json::json!({"title": "<non-empty, max 120 chars>"})),
            )],
        ));
    }
    let mut catalog = match load_catalog(catalog_root) {
        Ok(Some(c)) => c,
        Ok(None) => SessionCatalog::default(),
        Err(e) => {
            return Err(session_guard(
                "catalog_unreadable",
                format!("failed to read session catalog: {e:#}"),
                Some(serde_json::json!({"catalog_root": catalog_root.display().to_string()})),
                vec![suggested_tool("training_sessions_create", None)],
            ));
        }
    };
    let was_empty = catalog.sessions.is_empty();
    let id = if was_empty {
        DEFAULT_SESSION_ID.to_string()
    } else {
        next_session_id(&catalog)
    };
    let session_dir = catalog_root.join(SESSIONS_SUBDIR).join(&id);
    fs::create_dir_all(&session_dir).map_err(|e| {
        session_guard(
            "session_create_failed",
            format!("failed to create session directory: {e}"),
            Some(serde_json::json!({
                "session_id": id.clone(),
                "data_dir": session_dir.display().to_string()
            })),
            vec![suggested_tool("training_sessions_create", None)],
        )
    })?;
    let shared_dir = shared_models_dir(catalog_root);
    fs::create_dir_all(&shared_dir).map_err(|e| {
        session_guard(
            "session_create_failed",
            format!("failed to create shared models directory: {e}"),
            Some(serde_json::json!({
                "session_id": id.clone(),
                "data_dir": session_dir.display().to_string(),
                "shared_models_dir": shared_dir.display().to_string()
            })),
            vec![suggested_tool("training_sessions_create", None)],
        )
    })?;
    let bundle_dir = session_dir.join("bundle");
    let benchmark_path = session_dir.join("benchmark_report.json");
    let mut index = ProjectIndex::default_with_paths(&bundle_dir, &benchmark_path);
    index.videos.clear();
    index.testing_videos.clear();
    index.labels.clear();
    index.models.clear();
    index.active_pose_model_id = None;
    index.runs.clear();
    index.active_run_id = None;
    index.test_split_locked = false;
    index.test_eval_counts.clear();
    index.step_updated_at_ms.clear();
    let index_path = session_dir.join("project_index.json");
    index.save_atomic(&index_path).map_err(|e| {
        session_guard(
            "session_create_failed",
            format!("failed to save project index for new session: {e:#}"),
            Some(serde_json::json!({
                "session_id": id.clone(),
                "data_dir": session_dir.display().to_string(),
                "project_index_path": index_path.display().to_string()
            })),
            vec![suggested_tool("training_sessions_create", None)],
        )
    })?;
    let now = now_ms();
    let record = TrainingSessionRecord {
        session_id: id.clone(),
        title,
        data_dir: session_dir.display().to_string(),
        status: TrainingSessionStatus::Active,
        created_at_ms: now,
        updated_at_ms: now,
        notes: req.notes,
        shared_models_dir: Some(shared_dir.display().to_string()),
    };
    catalog.sessions.push(record.clone());
    if catalog.default_session_id.is_empty() || was_empty {
        catalog.default_session_id = id.clone();
    }
    save_catalog_atomic(catalog_root, &catalog).map_err(|e| {
        session_guard(
            "session_create_failed",
            format!("failed to save session catalog after creating session: {e:#}"),
            Some(serde_json::json!({
                "session_id": id.clone(),
                "catalog_root": catalog_root.display().to_string(),
                "data_dir": session_dir.display().to_string()
            })),
            vec![suggested_tool("training_sessions_create", None)],
        )
    })?;
    Ok((record, catalog))
}

/// Rename, archive/unarchive, or annotate one session in the catalog (ADR-038).
/// Only `sessions.json` is written; no session directory is touched.
pub fn update_session(
    catalog_root: &Path,
    session_id: &str,
    req: UpdateSessionRequest,
) -> std::result::Result<(TrainingSessionRecord, SessionCatalog), SessionGuardError> {
    if !is_valid_session_id(session_id) {
        return Err(session_guard(
            "invalid_session_id",
            format!("Invalid training session id: {session_id}"),
            Some(serde_json::json!({"session_id": session_id})),
            vec![suggested_tool("training_sessions_list", None)],
        ));
    }
    let mut catalog = match load_catalog(catalog_root) {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err(session_guard(
                "session_not_found",
                format!("Training session {session_id} was not found in the catalog"),
                Some(serde_json::json!({"session_id": session_id})),
                vec![suggested_tool("training_sessions_list", None)],
            ));
        }
        Err(e) => {
            return Err(session_guard(
                "catalog_unreadable",
                format!("failed to read session catalog: {e:#}"),
                Some(serde_json::json!({"catalog_root": catalog_root.display().to_string()})),
                vec![suggested_tool(
                    "training_sessions_update",
                    Some(serde_json::json!({"session_id": session_id})),
                )],
            ));
        }
    };
    let updated_record = {
        let rec = match catalog
            .sessions
            .iter_mut()
            .find(|r| r.session_id == session_id)
        {
            Some(r) => r,
            None => {
                return Err(session_guard(
                    "session_not_found",
                    format!("Training session {session_id} was not found in the catalog"),
                    Some(serde_json::json!({"session_id": session_id})),
                    vec![suggested_tool("training_sessions_list", None)],
                ));
            }
        };
        if let Some(title) = req.title {
            let trimmed = title.trim().to_string();
            let title_len = trimmed.chars().count();
            if trimmed.is_empty() || title_len > 120 {
                return Err(session_guard(
                    "invalid_session_title",
                    "Training session title must be non-empty and at most 120 characters",
                    Some(serde_json::json!({
                        "title_len": title_len,
                        "session_id": session_id
                    })),
                    vec![suggested_tool(
                        "training_sessions_update",
                        Some(serde_json::json!({
                            "session_id": session_id,
                            "title": "<non-empty, max 120 chars>"
                        })),
                    )],
                ));
            }
            rec.title = trimmed;
        }
        if let Some(status) = req.status {
            rec.status = status;
        }
        if let Some(notes) = req.notes {
            rec.notes = notes;
        }
        rec.updated_at_ms = now_ms();
        rec.clone()
    };
    save_catalog_atomic(catalog_root, &catalog).map_err(|e| {
        session_guard(
            "session_update_failed",
            format!("failed to save session catalog: {e:#}"),
            Some(serde_json::json!({"session_id": session_id})),
            vec![suggested_tool(
                "training_sessions_update",
                Some(serde_json::json!({"session_id": session_id})),
            )],
        )
    })?;
    Ok((updated_record, catalog))
}

/// Mark a session as the most recently opened one in the catalog (ADR-038).
pub fn mark_last_opened(catalog_root: &Path, session_id: &str) -> Result<()> {
    let mut catalog = match load_catalog(catalog_root)? {
        Some(c) => c,
        None => {
            anyhow::bail!(
                "session catalog not found at {}",
                catalog_path(catalog_root).display()
            )
        }
    };
    if !catalog.sessions.iter().any(|r| r.session_id == session_id) {
        anyhow::bail!("Training session {session_id} was not found in the catalog");
    }
    catalog.last_opened_session_id = Some(session_id.to_string());
    save_catalog_atomic(catalog_root, &catalog)
}

/// Summarize a session from its record and on-disk index (ADR-038).
/// Live facts are trusted only for the connected session; other sessions are
/// never network-probed. This function never panics.
pub fn summarize_session(
    record: &TrainingSessionRecord,
    connected_session_id: &str,
    live_active_jobs: usize,
    live_current_step: Option<&str>,
    live_healthy: Option<bool>,
) -> TrainingSessionSummary {
    let data_dir = PathBuf::from(&record.data_dir);
    let is_connected = record.session_id == connected_session_id;
    let last_url = crate::autostart::read_server_record(&data_dir).map(|r| r.url);
    let index_path = data_dir.join("project_index.json");
    let index_opt: Option<ProjectIndex> = fs::read_to_string(&index_path)
        .ok()
        .and_then(|text| serde_json::from_str::<ProjectIndex>(&text).ok());
    let videos_total = index_opt
        .as_ref()
        .map(|i| i.videos.len() + i.testing_videos.len())
        .unwrap_or(0);
    let labels_total = index_opt.as_ref().map(|i| i.labels.len()).unwrap_or(0);
    let completed_runs = index_opt.as_ref().map(|i| i.runs.len()).unwrap_or(0);
    let active_run_id = index_opt.as_ref().and_then(|i| i.active_run_id.clone());
    let test_split_locked = index_opt
        .as_ref()
        .map(|i| i.test_split_locked)
        .unwrap_or(false);
    let is_empty = match &index_opt {
        Some(i) => {
            i.videos.is_empty()
                && i.testing_videos.is_empty()
                && i.labels.is_empty()
                && i.models.is_empty()
                && i.runs.is_empty()
                && i.active_run_id.is_none()
                && !i.test_split_locked
                && i.active_pose_model_id.is_none()
        }
        None => true,
    };
    TrainingSessionSummary {
        session_id: record.session_id.clone(),
        title: record.title.clone(),
        data_dir: record.data_dir.clone(),
        status: record.status,
        created_at_ms: record.created_at_ms,
        updated_at_ms: record.updated_at_ms,
        notes: record.notes.clone(),
        shared_models_dir: record.shared_models_dir.clone(),
        is_connected,
        last_url,
        engine_healthy: if is_connected {
            live_healthy.unwrap_or(false)
        } else {
            false
        },
        current_step: if is_connected {
            live_current_step.map(|step| step.to_string())
        } else {
            None
        },
        completed_runs,
        active_run_id,
        videos_total,
        labels_total,
        test_split_locked,
        active_jobs: if is_connected { live_active_jobs } else { 0 },
        is_empty,
    }
}

/// Safe-switch guard (ADR-038): refuse to switch away from a busy session.
/// Switching must NOT kill or restart its running engine.
pub fn check_safe_switch_away(
    active_jobs: usize,
    session_id: &str,
) -> std::result::Result<(), SessionGuardError> {
    if active_jobs > 0 {
        Err(session_guard(
            "session_has_active_jobs",
            format!(
                "Training session {session_id} still has {active_jobs} active job(s); \
                 switching must NOT kill or restart its running engine — wait for jobs \
                 to finish or leave the engine running"
            ),
            Some(serde_json::json!({
                "session_id": session_id,
                "active_jobs": active_jobs,
                "safe_to_restart": false
            })),
            vec![
                suggested_tool("jobs_list", Some(serde_json::json!({"status": "running"}))),
                suggested_tool("jobs_wait", None),
            ],
        ))
    } else {
        Ok(())
    }
}

/// Assemble the fixed 11-key training-session context object (ADR-038).
/// The `catalog` value is a single-record view built from `record`/`summary`;
/// callers needing the full catalog can add it themselves afterwards.
#[allow(clippy::too_many_arguments)]
pub fn build_session_context(
    record: &TrainingSessionRecord,
    summary: &TrainingSessionSummary,
    steps: serde_json::Value,
    data_counts: serde_json::Value,
    split_lock: serde_json::Value,
    test_budget: serde_json::Value,
    experiment_lines: serde_json::Value,
    runs: serde_json::Value,
    jobs: serde_json::Value,
    champion: serde_json::Value,
    suggested_tools: serde_json::Value,
) -> serde_json::Value {
    let training_session = serde_json::json!({
        "session_id": record.session_id,
        "title": record.title,
        "data_dir": record.data_dir,
        "status": record.status.as_str(),
        "created_at_ms": record.created_at_ms,
        "updated_at_ms": record.updated_at_ms,
        "notes": record.notes,
        "shared_models_dir": record.shared_models_dir,
        "is_connected": summary.is_connected,
        "last_url": summary.last_url,
        "engine_healthy": summary.engine_healthy,
        "current_step": summary.current_step,
        "completed_runs": summary.completed_runs,
        "active_run_id": summary.active_run_id,
        "videos_total": summary.videos_total,
        "labels_total": summary.labels_total,
        "test_split_locked": summary.test_split_locked,
        "active_jobs": summary.active_jobs,
        "is_empty": summary.is_empty
    });
    let catalog = serde_json::json!({
        "version": 1,
        "default_session_id": record.session_id,
        "sessions": [
            serde_json::json!({
                "session_id": record.session_id,
                "title": record.title,
                "data_dir": record.data_dir,
                "status": record.status.as_str(),
                "is_connected": summary.is_connected,
                "is_empty": summary.is_empty
            })
        ]
    });
    serde_json::json!({
        "training_session": training_session,
        "catalog": catalog,
        "steps": steps,
        "data_counts": data_counts,
        "split_lock": split_lock,
        "test_budget": test_budget,
        "experiment_lines": experiment_lines,
        "runs": runs,
        "jobs": jobs,
        "champion": champion,
        "suggested_tools": suggested_tools
    })
}

/// Instructions for opening a session in a new process (ADR-038).
pub fn session_open_instructions(
    record: &TrainingSessionRecord,
    summary: &TrainingSessionSummary,
) -> serde_json::Value {
    serde_json::json!({
        "session_id": record.session_id,
        "title": record.title,
        "data_dir": record.data_dir,
        "last_url": summary.last_url,
        "is_connected": summary.is_connected,
        "cli_open_cmd": format!("motions sessions open {}", record.session_id),
        "serve_cmd": format!(
            "motions serve --data-dir \"{}\" --port-fallback",
            record.data_dir
        ),
        "active_jobs": summary.active_jobs,
        "safe_to_restart": summary.active_jobs == 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("motions_sessions_{label}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_record(id: &str) -> TrainingSessionRecord {
        TrainingSessionRecord {
            session_id: id.to_string(),
            title: "T".to_string(),
            data_dir: "/tmp/motions_sessions_make_record".to_string(),
            status: TrainingSessionStatus::Active,
            created_at_ms: 1,
            updated_at_ms: 1,
            notes: String::new(),
            shared_models_dir: None,
        }
    }

    #[test]
    fn resolve_catalog_root_root_vs_session_subdir() {
        let root = unique_temp_dir("resolve_root");
        assert_eq!(resolve_catalog_root(&root), root);
        assert_eq!(
            resolve_catalog_root(&root.join("sessions").join("session_0002")),
            root
        );
        assert_eq!(
            resolve_catalog_root(&root.join("sessions").join("session_0001")),
            root
        );
        assert_eq!(
            resolve_catalog_root(Path::new("/tmp/example/sessions/session_0002")),
            PathBuf::from("/tmp/example")
        );
        let bad = root.join("sessions").join("session_foo");
        assert_eq!(resolve_catalog_root(&bad), bad);
        let backup = root.join("sessions").join("session_0001_backup");
        assert_eq!(resolve_catalog_root(&backup), backup);
        let empty_suffix = root.join("sessions").join("session_");
        assert_eq!(resolve_catalog_root(&empty_suffix), empty_suffix);
        let other = root.join("other").join("session_0002");
        assert_eq!(resolve_catalog_root(&other), other);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn in_place_session_0001_migration_preserves_files() {
        let dir = unique_temp_dir("inplace");
        let index = ProjectIndex::default_with_paths(
            &dir.join("bundle"),
            &dir.join("benchmark_report.json"),
        );
        index.save_atomic(&dir.join("project_index.json")).unwrap();
        let index_bytes_before = fs::read(dir.join("project_index.json")).unwrap();
        fs::create_dir_all(dir.join("bundle")).unwrap();
        fs::write(dir.join("bundle").join("keep.txt"), "champion").unwrap();
        fs::create_dir_all(dir.join("runs").join("run_0001")).unwrap();
        fs::write(dir.join("runs").join("run_0001").join("x.txt"), "run").unwrap();

        let (root, catalog, id) = ensure_catalog_for_connected_dir(&dir, Some("My Study")).unwrap();
        assert_eq!(root, dir);
        assert_eq!(id, "session_0001");
        assert_eq!(catalog.sessions.len(), 1);
        assert_eq!(catalog.default_session_id, "session_0001");
        assert_eq!(
            catalog.last_opened_session_id.as_deref(),
            Some("session_0001")
        );
        assert_eq!(catalog.sessions[0].title, "My Study");
        assert_eq!(catalog.sessions[0].data_dir, dir.display().to_string());
        assert_eq!(catalog.sessions[0].status, TrainingSessionStatus::Active);
        let index_bytes_after = fs::read(dir.join("project_index.json")).unwrap();
        assert_eq!(index_bytes_before, index_bytes_after);
        assert!(dir.join("bundle").join("keep.txt").exists());
        assert_eq!(
            fs::read_to_string(dir.join("bundle").join("keep.txt")).unwrap(),
            "champion"
        );
        assert!(!dir.join("sessions").exists());
        assert!(dir.join(SESSIONS_CATALOG_FILE).exists());

        let (root2, catalog2, id2) =
            ensure_catalog_for_connected_dir(&dir, Some("My Study")).unwrap();
        assert_eq!(root2, dir);
        assert_eq!(id2, "session_0001");
        assert_eq!(catalog2.sessions.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_empty_session_is_genuinely_empty_and_preserves_existing() {
        let dir = unique_temp_dir("create_empty");
        let (_root, _catalog0, id0) = ensure_catalog_for_connected_dir(&dir, None).unwrap();
        assert_eq!(id0, "session_0001");
        let index = ProjectIndex::default_with_paths(
            &dir.join("bundle"),
            &dir.join("benchmark_report.json"),
        );
        index.save_atomic(&dir.join("project_index.json")).unwrap();
        let bytes_before = fs::read(dir.join("project_index.json")).unwrap();

        let (rec2, catalog) = create_empty_session(
            &dir,
            CreateSessionRequest {
                title: "  Pilates Study  ".to_string(),
                notes: "fresh".to_string(),
            },
        )
        .unwrap();
        assert_eq!(rec2.session_id, "session_0002");
        assert_eq!(rec2.title, "Pilates Study");
        assert_eq!(
            rec2.shared_models_dir,
            Some(dir.join(SHARED_MODELS_DIR_NAME).display().to_string())
        );
        assert_eq!(
            rec2.data_dir,
            dir.join("sessions")
                .join("session_0002")
                .display()
                .to_string()
        );
        assert_eq!(rec2.notes, "fresh");
        assert_eq!(catalog.sessions.len(), 2);
        assert_eq!(catalog.default_session_id, "session_0001");
        assert_eq!(
            catalog.last_opened_session_id.as_deref(),
            Some("session_0001")
        );

        let new_index_path = dir
            .join("sessions")
            .join("session_0002")
            .join("project_index.json");
        let text = fs::read_to_string(&new_index_path).unwrap();
        let new_index: ProjectIndex = serde_json::from_str(&text).unwrap();
        assert!(new_index.videos.is_empty());
        assert!(new_index.testing_videos.is_empty());
        assert!(new_index.labels.is_empty());
        assert!(new_index.models.is_empty());
        assert!(new_index.active_pose_model_id.is_none());
        assert!(new_index.runs.is_empty());
        assert!(new_index.active_run_id.is_none());
        assert!(!new_index.test_split_locked);
        assert!(new_index.test_eval_counts.is_empty());

        let bytes_after = fs::read(dir.join("project_index.json")).unwrap();
        assert_eq!(bytes_before, bytes_after);
        assert!(dir.join(SHARED_MODELS_DIR_NAME).is_dir());

        let (rec3, catalog3) = create_empty_session(
            &dir,
            CreateSessionRequest {
                title: "Third".to_string(),
                notes: String::new(),
            },
        )
        .unwrap();
        assert_eq!(rec3.session_id, "session_0003");
        assert_eq!(catalog3.sessions.len(), 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_session_rename_archive_and_validation() {
        let dir = unique_temp_dir("update_session");
        ensure_catalog_for_connected_dir(&dir, None).unwrap();
        let (rec2, _catalog) = create_empty_session(
            &dir,
            CreateSessionRequest {
                title: "Original".to_string(),
                notes: String::new(),
            },
        )
        .unwrap();
        assert_eq!(rec2.session_id, "session_0002");
        let created_at = rec2.created_at_ms;

        let (updated, _c) = update_session(
            &dir,
            "session_0002",
            UpdateSessionRequest {
                title: Some("  Renamed  ".to_string()),
                status: None,
                notes: None,
            },
        )
        .unwrap();
        assert_eq!(updated.title, "Renamed");
        assert!(updated.updated_at_ms > 0);
        assert!(updated.updated_at_ms >= created_at);

        let (archived, _c) = update_session(
            &dir,
            "session_0002",
            UpdateSessionRequest {
                title: None,
                status: Some(TrainingSessionStatus::Archived),
                notes: None,
            },
        )
        .unwrap();
        assert_eq!(archived.status, TrainingSessionStatus::Archived);
        assert_eq!(archived.status.as_str(), "archived");
        assert_eq!(format!("{}", archived.status), "archived");

        let err = update_session(
            &dir,
            "session_0002",
            UpdateSessionRequest {
                title: Some("   ".to_string()),
                status: None,
                notes: None,
            },
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "invalid_session_title");

        let long_title = "x".repeat(121);
        let err2 = update_session(
            &dir,
            "session_0002",
            UpdateSessionRequest {
                title: Some(long_title),
                status: None,
                notes: None,
            },
        )
        .unwrap_err();
        assert_eq!(err2.reason_code, "invalid_session_title");

        let err3 =
            update_session(&dir, "session_9999", UpdateSessionRequest::default()).unwrap_err();
        assert_eq!(err3.reason_code, "session_not_found");
        let err_json = err3.tool_json();
        assert_eq!(err_json["reason_code"], json!("session_not_found"));
        assert_eq!(err_json.as_object().unwrap().len(), 4);
        assert!(err_json.as_object().unwrap().contains_key("error"));
        assert!(err_json.as_object().unwrap().contains_key("reason_code"));
        assert!(err_json.as_object().unwrap().contains_key("details"));
        assert!(
            err_json
                .as_object()
                .unwrap()
                .contains_key("suggested_tools")
        );

        let (noted, _c) = update_session(
            &dir,
            "session_0002",
            UpdateSessionRequest {
                title: None,
                status: None,
                notes: Some("hello".to_string()),
            },
        )
        .unwrap();
        assert_eq!(noted.notes, "hello");

        let err4 = update_session(&dir, "../evil", UpdateSessionRequest::default()).unwrap_err();
        assert_eq!(err4.reason_code, "invalid_session_id");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_safe_switch_away_blocks_when_active_jobs() {
        let err = check_safe_switch_away(2, "session_0001").unwrap_err();
        assert_eq!(err.reason_code, "session_has_active_jobs");
        let err_json = err.tool_json();
        assert_eq!(err_json["details"]["active_jobs"], json!(2));
        assert_eq!(err_json["details"]["safe_to_restart"], json!(false));
        assert!(err.error.contains("must NOT kill"));
        assert!(check_safe_switch_away(0, "session_0001").is_ok());
    }

    #[test]
    fn build_session_context_has_contract_keys() {
        let dir = unique_temp_dir("context_keys");
        ensure_catalog_for_connected_dir(&dir, None).unwrap();
        let (rec2, _catalog) = create_empty_session(
            &dir,
            CreateSessionRequest {
                title: "Context Study".to_string(),
                notes: String::new(),
            },
        )
        .unwrap();
        let summary = summarize_session(&rec2, &rec2.session_id, 0, Some("trained"), Some(true));
        let ctx = build_session_context(
            &rec2,
            &summary,
            json!({"current_step": "trained"}),
            json!({"videos": 0}),
            json!(null),
            json!({"used": 0, "limit": 10}),
            json!([]),
            json!([]),
            json!({"active": 0}),
            json!(null),
            json!([]),
        );
        let obj = ctx.as_object().unwrap();
        assert_eq!(obj.len(), 11);
        for key in [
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
        ] {
            assert!(obj.contains_key(key), "missing key {key}");
        }
        assert_eq!(ctx["training_session"]["session_id"], json!("session_0002"));
        assert_eq!(ctx["training_session"]["is_empty"], json!(true));
        assert_eq!(ctx["experiment_lines"], json!([]));
        assert_eq!(ctx["steps"]["current_step"], json!("trained"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_valid_session_id_and_next_session_id() {
        assert!(is_valid_session_id("session_0001"));
        assert!(is_valid_session_id("a-b_c9"));
        assert!(!is_valid_session_id("Session_1"));
        assert!(!is_valid_session_id("a/b"));
        assert!(!is_valid_session_id(""));
        assert!(!is_valid_session_id("../x"));
        assert!(!is_valid_session_id("a..b"));

        let mut catalog = SessionCatalog::default();
        catalog.sessions.push(make_record("session_0001"));
        catalog.sessions.push(make_record("session_0003"));
        assert_eq!(next_session_id(&catalog), "session_0004");
        assert_eq!(next_session_id(&SessionCatalog::default()), "session_0001");
    }
}
