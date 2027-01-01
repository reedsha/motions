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
use motions_inference::verify_sha256_file;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::state::{ModelEntry, ProjectIndex, downloadable_seeing_models, now_ms};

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
/// Content-addressed ONNX blobs inside the shared models directory.
pub const SHARED_MODEL_BLOBS_DIR_NAME: &str = "blobs";
/// Discovery metadata records for locally registered shared model aliases.
pub const SHARED_MODEL_METADATA_DIR_NAME: &str = "metadata";
static SHARED_MODEL_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Catalog-wide storage maintenance action mode (ADR-047 follow-up).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageMaintenanceMode {
    /// Report what would change without mutating anything.
    DryRun,
    /// Perform the maintenance action.
    Apply,
}

impl StorageMaintenanceMode {
    /// Stable snake_case name: `"dry_run"` or `"apply"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DryRun => "dry_run",
            Self::Apply => "apply",
        }
    }
}

impl std::fmt::Display for StorageMaintenanceMode {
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
///
/// The storage-action fields (`purge`, `purge_confirm`, `maintenance`) are
/// parsed here so every door shares one request shape, but `update_session`
/// rejects them with `invalid_session_update_fields`; the HTTP handler
/// intercepts and orchestrates them before calling `update_session`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct UpdateSessionRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub status: Option<TrainingSessionStatus>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purge: Option<StorageMaintenanceMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purge_confirm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maintenance: Option<StorageMaintenanceMode>,
}

impl UpdateSessionRequest {
    /// True when any catalog-maintenance / purge action field is present.
    pub fn has_storage_action_fields(&self) -> bool {
        self.purge.is_some() || self.purge_confirm.is_some() || self.maintenance.is_some()
    }

    /// Names of the present storage-action fields (for structured errors).
    pub fn storage_action_field_names(&self) -> Vec<&'static str> {
        let mut fields = Vec::new();
        if self.purge.is_some() {
            fields.push("purge");
        }
        if self.purge_confirm.is_some() {
            fields.push("purge_confirm");
        }
        if self.maintenance.is_some() {
            fields.push("maintenance");
        }
        fields
    }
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

/// Content-addressed blob directory inside the shared models registry.
pub fn shared_model_blobs_dir(shared_models_dir: &Path) -> PathBuf {
    shared_models_dir.join(SHARED_MODEL_BLOBS_DIR_NAME)
}

/// Metadata directory for locally registered shared model aliases.
pub fn shared_model_metadata_dir(shared_models_dir: &Path) -> PathBuf {
    shared_models_dir.join(SHARED_MODEL_METADATA_DIR_NAME)
}

fn normalize_sha256_hex(raw: &str) -> Result<String> {
    let sha = raw.trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("invalid SHA-256 digest: {raw}");
    }
    Ok(sha)
}

/// Deterministic content-addressed ONNX blob path (`blobs/<sha256>.onnx`).
pub fn shared_model_blob_path(shared_models_dir: &Path, sha256: &str) -> PathBuf {
    shared_model_blobs_dir(shared_models_dir).join(format!(
        "{}.onnx",
        sha256.trim().to_ascii_lowercase()
    ))
}

/// True when `local_path` points at a content-addressed blob in the shared
/// seeing-model registry (as opposed to a session-owned local model file).
pub fn is_shared_registry_model_path(shared_models_dir: &Path, local_path: &str) -> bool {
    let trimmed = local_path.trim();
    if trimmed.is_empty() {
        return false;
    }
    let candidate = Path::new(trimmed);
    let blobs_dir = shared_model_blobs_dir(shared_models_dir);
    if candidate.starts_with(&blobs_dir) {
        return true;
    }
    match (fs::canonicalize(candidate), fs::canonicalize(&blobs_dir)) {
        (Ok(c), Ok(b)) => c.starts_with(&b),
        _ => false,
    }
}

/// Replaces `dst` with `src` using atomic replace-existing rename semantics.
/// On Windows `fs::rename` refuses to overwrite an existing target, so use
/// `MoveFileExW(REPLACE_EXISTING)`; on Unix `rename` already replaces atomically.
pub(crate) fn atomic_replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn MoveFileExW(
                lp_existing_file_name: *const u16,
                lp_new_file_name: *const u16,
                dw_flags: u32,
            ) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
        let wide = |path: &Path| -> Vec<u16> {
            path.as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        };
        let src_wide = wide(src);
        let dst_wide = wide(dst);
        let ok = unsafe {
            MoveFileExW(
                src_wide.as_ptr(),
                dst_wide.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
}

fn downloadable_spec_for(model_id: &str) -> Option<crate::state::DownloadableModel> {
    downloadable_seeing_models()
        .into_iter()
        .find(|spec| spec.model_id == model_id)
}

/// Validates shared model metadata with the same core rules as HTTP registration.
fn validate_shared_model_metadata_entry(entry: &ModelEntry) -> Result<()> {
    if entry.model_id.trim().is_empty() {
        anyhow::bail!("shared model metadata requires a non-empty model_id");
    }
    if entry.input_size.len() != 4 || entry.input_size.contains(&0) {
        anyhow::bail!(
            "shared model {} has invalid input_size {:?} (expected 4 positive integers)",
            entry.model_id,
            entry.input_size
        );
    }
    if let Some(k) = entry.source_keypoint_count
        && k == 0
    {
        anyhow::bail!(
            "shared model {} has invalid source_keypoint_count 0",
            entry.model_id
        );
    }
    if let Some(joint_map) = &entry.joint_map {
        let joint_names = entry.skeleton_id.joint_names();
        let bad_keys: Vec<&str> = joint_map
            .keys()
            .map(String::as_str)
            .filter(|k| !joint_names.contains(k))
            .collect();
        if !bad_keys.is_empty() {
            anyhow::bail!(
                "shared model {} joint_map contains unknown joint name(s) for skeleton {:?}: {}",
                entry.model_id,
                entry.skeleton_id,
                bad_keys.join(", ")
            );
        }
        let anchors = [
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
        ];
        let missing: Vec<&str> = anchors
            .iter()
            .copied()
            .filter(|a| !joint_map.contains_key(*a))
            .collect();
        if !missing.is_empty() {
            anyhow::bail!(
                "shared model {} joint_map is missing required core bridge anchor joint(s): {}",
                entry.model_id,
                missing.join(", ")
            );
        }
        if let Some(k) = entry.source_keypoint_count {
            let bad_indices: Vec<String> = joint_map
                .iter()
                .filter(|(_, idx)| **idx >= k)
                .map(|(joint, idx)| format!("{joint}={idx}"))
                .collect();
            if !bad_indices.is_empty() {
                anyhow::bail!(
                    "shared model {} joint_map source index out of range for source_keypoint_count {}: {}",
                    entry.model_id,
                    k,
                    bad_indices.join(", ")
                );
            }
        }
    }
    Ok(())
}

fn metadata_file_paths(metadata_dir: &Path) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(metadata_dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = read_dir
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension() == Some(OsStr::new("json")))
        .collect();
    paths.sort();
    paths
}

/// Valid normalized metadata records for one `model_id`.
fn scan_metadata_for_model(
    metadata_dir: &Path,
    model_id: &str,
) -> Vec<(PathBuf, String, ModelEntry)> {
    let mut found = Vec::new();
    for path in metadata_file_paths(metadata_dir) {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut entry) = serde_json::from_str::<ModelEntry>(&raw) else {
            continue;
        };
        if entry.model_id != model_id {
            continue;
        }
        let Some(sha_raw) = entry.sha256.as_deref() else {
            continue;
        };
        let Ok(sha) = normalize_sha256_hex(sha_raw) else {
            continue;
        };
        entry.local_path = None;
        entry.status = "registered".to_string();
        entry.sha256 = Some(sha.clone());
        if validate_shared_model_metadata_entry(&entry).is_err() {
            continue;
        }
        found.push((path, sha, entry));
    }
    found
}

/// Creates a collision-resistant temporary file in `dir` using an exclusive create.
pub fn create_unique_temp_file(dir: &Path, prefix: &str) -> Result<(PathBuf, fs::File)> {
    fs::create_dir_all(dir)
        .with_context(|| format!("create temp directory {}", dir.display()))?;
    let safe_prefix: String = prefix
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let safe_prefix = if safe_prefix.is_empty() {
        "model".to_string()
    } else {
        safe_prefix
    };
    for attempt in 0..100u32 {
        let seq = SHARED_MODEL_TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = dir.join(format!(
            ".{safe_prefix}.{}.{}.{}.{}.tmp",
            std::process::id(),
            now_ms(),
            seq,
            attempt
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("create unique temp file in {}", dir.display())
                });
            }
        }
    }
    anyhow::bail!(
        "could not allocate a unique temp file in {} after 100 attempts",
        dir.display()
    )
}

/// Atomically publishes a verified temporary file as `blobs/<sha256>.onnx`.
/// Concurrent publishers race safely: an already-published verified blob wins,
/// and corrupt leftovers are replaced only after verification fails.
pub fn publish_verified_blob(
    shared_models_dir: &Path,
    sha256: &str,
    temp_path: &Path,
) -> Result<PathBuf> {
    let sha = normalize_sha256_hex(sha256)?;
    let blobs_dir = shared_model_blobs_dir(shared_models_dir);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("create shared model blobs dir {}", blobs_dir.display()))?;
    let target = shared_model_blob_path(shared_models_dir, &sha);
    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
        let _ = fs::remove_file(temp_path);
        return Ok(target);
    }
    if let Err(e) = verify_sha256_file(temp_path, &sha) {
        let _ = fs::remove_file(temp_path);
        return Err(anyhow::anyhow!(
            "refusing to publish unverified model blob {}: {e}",
            temp_path.display()
        ));
    }
    for attempt in 0..4 {
        match atomic_replace_file(temp_path, &target) {
            Ok(()) => return Ok(target),
            Err(first_err) => {
                if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
                    let _ = fs::remove_file(temp_path);
                    return Ok(target);
                }
                if attempt < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
                        let _ = fs::remove_file(temp_path);
                        return Ok(target);
                    }
                    continue;
                }
                let _ = fs::remove_file(temp_path);
                return Err(first_err).with_context(|| {
                    format!(
                        "publish verified model blob {} -> {}",
                        temp_path.display(),
                        target.display()
                    )
                });
            }
        }
    }
    let _ = fs::remove_file(temp_path);
    anyhow::bail!(
        "failed to publish verified model blob at {} after concurrent updates",
        target.display()
    )
}

/// Copies a local ONNX file once into the content-addressed shared registry.
/// Identical bytes are deduplicated even when registered under different model_ids;
/// the original source file is preserved untouched.
pub fn ingest_shared_model_blob(
    shared_models_dir: &Path,
    source: &Path,
    sha256: &str,
) -> Result<PathBuf> {
    let sha = normalize_sha256_hex(sha256)?;
    let target = shared_model_blob_path(shared_models_dir, &sha);
    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
        return Ok(target);
    }
    let blobs_dir = shared_model_blobs_dir(shared_models_dir);
    let (temp_path, temp_file) = create_unique_temp_file(&blobs_dir, "ingest")?;
    drop(temp_file);
    if let Err(e) = fs::copy(source, &temp_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(e).with_context(|| {
            format!(
                "copy model {} into shared registry temp {}",
                source.display(),
                temp_path.display()
            )
        });
    }
    if let Err(e) = fs::OpenOptions::new()
        .write(true)
        .open(&temp_path)
        .and_then(|file| file.sync_all())
    {
        let _ = fs::remove_file(&temp_path);
        return Err(e).with_context(|| {
            format!(
                "sync shared registry temp {} before verification",
                temp_path.display()
            )
        });
    }
    if let Err(e) = verify_sha256_file(&temp_path, &sha) {
        let _ = fs::remove_file(&temp_path);
        anyhow::bail!(
            "source model {} changed while being ingested (expected SHA-256 {}): {e}",
            source.display(),
            sha
        );
    }
    publish_verified_blob(shared_models_dir, &sha, &temp_path)
}

/// Returns an already-verified shared blob, or non-destructively publishes a
/// verified legacy `<data_dir>/models/<model_id>.onnx` file into the registry.
pub fn resolve_existing_download_blob(
    shared_models_dir: &Path,
    legacy_model_path: &Path,
    sha256: &str,
) -> Option<PathBuf> {
    let sha = normalize_sha256_hex(sha256).ok()?;
    let blob_path = shared_model_blob_path(shared_models_dir, &sha);
    if blob_path.is_file() && verify_sha256_file(&blob_path, &sha).is_ok() {
        return Some(blob_path);
    }
    if legacy_model_path.is_file() && verify_sha256_file(legacy_model_path, &sha).is_ok() {
        return ingest_shared_model_blob(shared_models_dir, legacy_model_path, &sha).ok();
    }
    None
}

/// Two shared metadata records are equivalent when their normalized SHA-256 and
/// all persisted provenance/config fields match. `local_path` and `status` are
/// already normalized by callers, and `sha256` is compared separately.
fn metadata_records_equivalent(
    a_sha: &str,
    a: &ModelEntry,
    b_sha: &str,
    b: &ModelEntry,
) -> bool {
    if a_sha != b_sha {
        return false;
    }
    let mut a_cmp = a.clone();
    a_cmp.sha256 = None;
    let mut b_cmp = b.clone();
    b_cmp.sha256 = None;
    a_cmp == b_cmp
}

/// Atomically publishes one immutable metadata record file via a unique temp
/// file and rename (rename never replaces a live target file).
fn publish_shared_metadata_record(
    metadata_dir: &Path,
    record: &ModelEntry,
    sha: &str,
) -> Result<PathBuf> {
    let bytes = serde_json::to_vec_pretty(record).context("serialize shared model metadata")?;
    let id_hash = format!("{:x}", Sha256::digest(record.model_id.as_bytes()));
    let seq = SHARED_MODEL_TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    // Unique versioned filename per publish: rename never replaces a live file.
    let target = metadata_dir.join(format!(
        "{id_hash}__{sha}__{}.{}.{seq}.json",
        std::process::id(),
        now_ms()
    ));
    let (tmp_path, mut tmp_file) = create_unique_temp_file(metadata_dir, "meta")?;
    if let Err(e) = tmp_file.write_all(&bytes) {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!("write shared model metadata temp {}", tmp_path.display())
        });
    }
    if let Err(e) = tmp_file.sync_all() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!("sync shared model metadata temp {}", tmp_path.display())
        });
    }
    drop(tmp_file);
    if let Err(e) = fs::rename(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!("publish shared model metadata {}", target.display())
        });
    }
    Ok(target)
}

/// Persists alias/config metadata for a locally registered or downloaded model.
/// Bytes remain content-addressed in `blobs/`; `local_path` is not shared metadata.
/// Metadata is keyed by `(model_id, sha256)`: same-id/different-sha (or differing
/// provenance fields for the same bytes) is rejected instead of overwriting, and
/// each publish atomically creates a unique immutable record file. Conflicting
/// records are never withdrawn or deleted: published evidence stays on disk for
/// deterministic audit/recovery, and discovery refuses the entire conflict set.
pub fn record_shared_model_metadata(shared_models_dir: &Path, entry: &ModelEntry) -> Result<()> {
    let Some(sha_raw) = entry.sha256.as_deref() else {
        return Ok(());
    };
    let sha = normalize_sha256_hex(sha_raw)?;
    let mut record = entry.clone();
    record.local_path = None;
    record.status = "registered".to_string();
    record.sha256 = Some(sha.clone());
    validate_shared_model_metadata_entry(&record)?;

    // Downloadable seeing-model ids/metadata are owned by the curated catalog.
    // Their official spec is authoritative and must never be clobbered by an alias
    // or rewritten with a different licence assertion.
    if let Some(spec) = downloadable_spec_for(&record.model_id) {
        let spec_sha = normalize_sha256_hex(&spec.sha256)?;
        let expected = ModelEntry {
            model_id: spec.model_id.clone(),
            name: spec.name.clone(),
            architecture: spec.architecture.clone(),
            skeleton_id: spec.skeleton_id,
            licence: spec.licence.clone(),
            commercial_ok: spec.commercial_ok,
            status: "registered".to_string(),
            local_path: None,
            sha256: Some(spec_sha.clone()),
            input_size: spec.input_size.clone(),
            output_format: spec.output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: spec.description.clone(),
        };
        // `notes` is free-form local metadata (HTTP registration stores the standard
        // local-registration note), so it may differ from the catalog description.
        // Every technical/provenance field and the SHA-256 must still match exactly.
        let mut comparable = record.clone();
        comparable.notes = expected.notes.clone();
        if sha != spec_sha || comparable != expected {
            anyhow::bail!(
                "model_id {} is reserved for downloadable seeing model {} (SHA-256 {}); \
                 refusing conflicting shared metadata",
                record.model_id,
                record.model_id,
                spec_sha
            );
        }
        // Official catalog metadata is implicit in discovery; nothing to store.
        return Ok(());
    }

    let metadata_dir = shared_model_metadata_dir(shared_models_dir);
    fs::create_dir_all(&metadata_dir).with_context(|| {
        format!("create shared model metadata dir {}", metadata_dir.display())
    })?;

    let existing_for_id = scan_metadata_for_model(&metadata_dir, &record.model_id);
    for (_, existing_sha, existing) in &existing_for_id {
        if existing_sha != &sha {
            anyhow::bail!(
                "shared model metadata conflict for model_id {}: already registered with \
                 SHA-256 {existing_sha} (requested {sha})",
                record.model_id
            );
        }
        if !metadata_records_equivalent(existing_sha, existing, &sha, &record) {
            anyhow::bail!(
                "shared model metadata conflict for model_id {}: existing metadata for \
                 SHA-256 {sha} differs from requested metadata",
                record.model_id
            );
        }
    }
    if !existing_for_id.is_empty() {
        return Ok(());
    }

    let target = publish_shared_metadata_record(&metadata_dir, &record, &sha)?;
    // If a concurrent publisher wrote a conflicting record for the same id, report
    // the conflict but never delete either record: discovery rejects the whole
    // conflict set and keeps the evidence available for audit/recovery.
    for (path, existing_sha, existing) in
        scan_metadata_for_model(&metadata_dir, &record.model_id)
    {
        if path == target {
            continue;
        }
        if !metadata_records_equivalent(&existing_sha, &existing, &sha, &record) {
            anyhow::bail!(
                "shared model metadata conflict for model_id {}: concurrent registration \
                 for SHA-256 {sha}",
                record.model_id
            );
        }
    }
    Ok(())
}

fn blob_verified_cached(
    cache: &mut BTreeMap<String, bool>,
    shared_models_dir: &Path,
    sha256: &str,
) -> Option<String> {
    let sha = normalize_sha256_hex(sha256).ok()?;
    let verified = *cache.entry(sha.clone()).or_insert_with(|| {
        let blob = shared_model_blob_path(shared_models_dir, &sha);
        blob.is_file() && verify_sha256_file(&blob, &sha).is_ok()
    });
    verified.then_some(sha)
}

/// Discovers verified shared model binaries as session-available entries.
/// Callers must merge these without setting `active_pose_model_id` or marking
/// the `seeing_model` pipeline step updated.
pub fn discover_shared_models(shared_models_dir: &Path) -> Vec<ModelEntry> {
    let mut metadata_by_id: BTreeMap<String, Vec<(String, ModelEntry)>> = BTreeMap::new();
    let mut verified_cache: BTreeMap<String, bool> = BTreeMap::new();

    let metadata_dir = shared_model_metadata_dir(shared_models_dir);
    for path in metadata_file_paths(&metadata_dir) {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut entry) = serde_json::from_str::<ModelEntry>(&raw) else {
            continue;
        };
        let Some(sha_raw) = entry.sha256.as_deref() else {
            continue;
        };
        let Ok(sha) = normalize_sha256_hex(sha_raw) else {
            continue;
        };
        entry.local_path = None;
        entry.status = "registered".to_string();
        entry.sha256 = Some(sha.clone());
        if validate_shared_model_metadata_entry(&entry).is_err() {
            continue;
        }
        // Curated downloadable specs are authoritative; ignore any metadata that
        // tries to shadow or reinterpret one (even a legacy record).
        if downloadable_spec_for(&entry.model_id).is_some() {
            continue;
        }
        metadata_by_id
            .entry(entry.model_id.clone())
            .or_default()
            .push((sha, entry));
    }

    let mut by_id: BTreeMap<String, ModelEntry> = BTreeMap::new();
    for (model_id, records) in metadata_by_id {
        let Some((first_sha, first_entry)) = records.first() else {
            continue;
        };
        // Any disagreement between records for one model_id (different SHA or
        // differing licence/config/provenance for the same SHA) is an ambiguous or
        // corrupt shared registry state: refuse to expose any of them rather than
        // choosing a winner by file path. Identical duplicate publications are safe.
        if !records.iter().all(|(sha, entry)| {
            metadata_records_equivalent(first_sha, first_entry, sha, entry)
        }) {
            continue;
        }
        let Some(verified_sha) =
            blob_verified_cached(&mut verified_cache, shared_models_dir, first_sha)
        else {
            continue;
        };
        let blob = shared_model_blob_path(shared_models_dir, &verified_sha);
        let mut entry = first_entry.clone();
        entry.local_path = Some(blob.display().to_string());
        entry.sha256 = Some(verified_sha);
        entry.status = "registered".to_string();
        by_id.insert(model_id, entry);
    }

    for spec in downloadable_seeing_models() {
        if by_id.contains_key(&spec.model_id) {
            continue;
        }
        let Some(sha) = blob_verified_cached(&mut verified_cache, shared_models_dir, &spec.sha256)
        else {
            continue;
        };
        let blob = shared_model_blob_path(shared_models_dir, &sha);
        by_id.insert(
            spec.model_id.clone(),
            ModelEntry {
                model_id: spec.model_id.clone(),
                name: spec.name.clone(),
                architecture: spec.architecture.clone(),
                skeleton_id: spec.skeleton_id,
                licence: spec.licence.clone(),
                commercial_ok: spec.commercial_ok,
                status: "registered".to_string(),
                local_path: Some(blob.display().to_string()),
                sha256: Some(sha),
                input_size: spec.input_size.clone(),
                output_format: spec.output_format,
                joint_map: None,
                source_keypoint_count: None,
                notes: spec.description.clone(),
            },
        );
    }

    by_id.into_values().collect()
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
    let benchmark_path = crate::state::session_benchmark_report_path(&session_dir);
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
    if req.has_storage_action_fields() {
        let fields = req.storage_action_field_names();
        return Err(session_guard(
            "invalid_session_update_fields",
            format!(
                "update_session only accepts title/status/notes; storage action field(s) {} must be handled by the storage-action handler",
                fields.join(", ")
            ),
            Some(serde_json::json!({
                "session_id": session_id,
                "fields": fields,
                "hint": "Use purge=purge|maintenance=dry_run|apply via the storage-action path."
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

/// Removes one session record from `sessions.json`, returning the previous record.
///
/// `last_opened_session_id` is repaired when it pointed at the removed session,
/// and `default_session_id` is only changed when it pointed at the removed
/// session (choosing an existing active record first, then any remaining record).
/// The catalog is written atomically; directories and media are never touched.
pub fn remove_session_record(
    catalog_root: &Path,
    session_id: &str,
) -> std::result::Result<TrainingSessionRecord, SessionGuardError> {
    remove_session_record_with_saver(catalog_root, session_id, save_catalog_atomic)
}

/// Injectable-saver variant of [`remove_session_record`] (used by maintenance
/// rollback tests and the purge orchestration path).
pub(crate) fn remove_session_record_with_saver<F>(
    catalog_root: &Path,
    session_id: &str,
    saver: F,
) -> std::result::Result<TrainingSessionRecord, SessionGuardError>
where
    F: FnOnce(&Path, &SessionCatalog) -> Result<()>,
{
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
                vec![suggested_tool("training_sessions_list", None)],
            ));
        }
    };
    let Some(pos) = catalog
        .sessions
        .iter()
        .position(|record| record.session_id == session_id)
    else {
        return Err(session_guard(
            "session_not_found",
            format!("Training session {session_id} was not found in the catalog"),
            Some(serde_json::json!({"session_id": session_id})),
            vec![suggested_tool("training_sessions_list", None)],
        ));
    };
    let previous = catalog.sessions.remove(pos);

    // Update default_session_id conservatively only when it pointed at the removed record.
    if catalog.default_session_id == session_id {
        let next_default = catalog
            .sessions
            .iter()
            .find(|record| record.status == TrainingSessionStatus::Active)
            .or_else(|| catalog.sessions.first())
            .map(|record| record.session_id.clone())
            .unwrap_or_else(|| DEFAULT_SESSION_ID.to_string());
        catalog.default_session_id = next_default;
    }
    // Repair last_opened_session_id if it referred to the removed session.
    if catalog.last_opened_session_id.as_deref() == Some(session_id) {
        let next_opened = catalog
            .sessions
            .iter()
            .find(|record| record.session_id == catalog.default_session_id)
            .or_else(|| catalog.sessions.first())
            .map(|record| record.session_id.clone());
        catalog.last_opened_session_id = next_opened;
    }

    saver(catalog_root, &catalog).map_err(|e| {
        session_guard(
            "session_update_failed",
            format!("failed to save session catalog after removing session {session_id}: {e:#}"),
            Some(serde_json::json!({
                "session_id": session_id,
                "catalog_root": catalog_root.display().to_string()
            })),
            vec![suggested_tool("training_sessions_list", None)],
        )
    })?;
    Ok(previous)
}

/// Result of pure validation of a session purge target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedPurgeTarget {
    pub record: TrainingSessionRecord,
    pub catalog_root_canonical: PathBuf,
    pub canonical_data_dir: PathBuf,
    pub data_dir_outside_catalog: bool,
    pub target_dir_exists: bool,
}

fn purge_guard(
    reason_code: &str,
    message: impl Into<String>,
    details: serde_json::Value,
    tool: &str,
) -> SessionGuardError {
    session_guard(
        reason_code,
        message,
        Some(details),
        vec![suggested_tool(tool, None)],
    )
}

fn lexical_absolute(path: &Path) -> Option<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Component::CurDir => {}
            Component::ParentDir => return None,
            Component::Normal(part) => normalized.push(part),
        }
    }
    Some(normalized)
}

pub(crate) fn canonicalize_path_allow_missing(path: &Path) -> std::io::Result<PathBuf> {
    let absolute = lexical_absolute(path).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unsafe path with '..' component: {}", path.display()),
        )
    })?;
    let mut cursor = absolute.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match fs::symlink_metadata(cursor) {
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = cursor.file_name() else {
                    return Err(e);
                };
                tail.push(name.to_os_string());
                cursor = cursor.parent().ok_or(e)?;
            }
            Err(e) => return Err(e),
        }
    }
    let mut resolved = fs::canonicalize(cursor)?;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

/// Pure (read-only) validation of a guarded session purge target.
///
/// Refuses invalid/unknown ids, the connected session, the root/default
/// session, non-archived sessions, symlinked session dirs, and paths that are
/// `/`, equal to / an ancestor of the catalog root, or not exactly
/// `<catalog_root>/sessions/<session_id>` when nominally inside the catalog.
/// External data dirs are allowed and flagged with `data_dir_outside_catalog`.
/// A missing target directory is allowed (record-only removal, no deletion).
pub fn validate_session_purge_target(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
) -> std::result::Result<ValidatedPurgeTarget, SessionGuardError> {
    if !is_valid_session_id(session_id) {
        return Err(purge_guard(
            "invalid_session_id",
            format!("Invalid training session id: {session_id}"),
            serde_json::json!({"session_id": session_id}),
            "training_sessions_list",
        ));
    }
    let catalog = match load_catalog(catalog_root) {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err(purge_guard(
                "session_not_found",
                format!("Training session {session_id} was not found in the catalog"),
                serde_json::json!({"session_id": session_id}),
                "training_sessions_list",
            ));
        }
        Err(e) => {
            return Err(purge_guard(
                "catalog_unreadable",
                format!("failed to read session catalog: {e:#}"),
                serde_json::json!({
                    "session_id": session_id,
                    "catalog_root": catalog_root.display().to_string()
                }),
                "training_sessions_list",
            ));
        }
    };
    let Some(record) = catalog
        .sessions
        .iter()
        .find(|record| record.session_id == session_id)
        .cloned()
    else {
        return Err(purge_guard(
            "session_not_found",
            format!("Training session {session_id} was not found in the catalog"),
            serde_json::json!({"session_id": session_id}),
            "training_sessions_list",
        ));
    };
    if session_id == connected_session_id {
        return Err(purge_guard(
            "cannot_purge_connected_session",
            format!("Cannot purge connected training session {session_id}"),
            serde_json::json!({
                "session_id": session_id,
                "connected_session_id": connected_session_id
            }),
            "training_sessions_list",
        ));
    }
    if record.session_id == catalog.default_session_id {
        return Err(purge_guard(
            "cannot_purge_root_session",
            format!("Cannot purge the catalog default/root session {session_id}"),
            serde_json::json!({
                "session_id": session_id,
                "default_session_id": catalog.default_session_id,
                "reason": "default_session_id"
            }),
            "training_sessions_list",
        ));
    }
    let catalog_root_canonical = fs::canonicalize(catalog_root).map_err(|e| {
        purge_guard(
            "catalog_unreadable",
            format!(
                "failed to resolve catalog root {}: {e}",
                catalog_root.display()
            ),
            serde_json::json!({
                "session_id": session_id,
                "catalog_root": catalog_root.display().to_string()
            }),
            "training_sessions_list",
        )
    })?;
    if record.data_dir.trim().is_empty() {
        return Err(purge_guard(
            "invalid_session_data_dir",
            format!("Training session {session_id} has an empty data_dir"),
            serde_json::json!({"session_id": session_id}),
            "training_sessions_list",
        ));
    }
    let target_path = PathBuf::from(record.data_dir.trim());
    let lexical_target = lexical_absolute(&target_path).ok_or_else(|| {
        purge_guard(
            "invalid_session_data_dir",
            format!(
                "Training session {session_id} data_dir contains an unsafe parent component: {}",
                record.data_dir
            ),
            serde_json::json!({
                "session_id": session_id,
                "data_dir": record.data_dir
            }),
            "training_sessions_list",
        )
    })?;

    let target_dir_exists = match fs::symlink_metadata(&target_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(purge_guard(
                "symlink_session_dir",
                format!(
                    "Refusing to purge session {session_id}: its data_dir is a symlink ({})",
                    target_path.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir
                }),
                "training_sessions_list",
            ));
        }
        Ok(meta) if meta.is_dir() => true,
        Ok(_) => {
            return Err(purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: data_dir is not a directory ({})",
                    target_path.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir
                }),
                "training_sessions_list",
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            return Err(purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: cannot inspect data_dir {}: {e}",
                    target_path.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir
                }),
                "training_sessions_list",
            ));
        }
    };
    let canonical_data_dir = if target_dir_exists {
        fs::canonicalize(&target_path).map_err(|e| {
            purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: cannot canonicalize data_dir {}: {e}",
                    target_path.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir
                }),
                "training_sessions_list",
            )
        })?
    } else {
        canonicalize_path_allow_missing(&target_path).map_err(|e| {
            purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: cannot resolve data_dir {}: {e}",
                    target_path.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir
                }),
                "training_sessions_list",
            )
        })?
    };

    if canonical_data_dir == Path::new("/") {
        return Err(purge_guard(
            "invalid_session_data_dir",
            format!("Refusing to purge session {session_id}: data_dir resolves to filesystem root '/'"),
            serde_json::json!({
                "session_id": session_id,
                "data_dir": record.data_dir
            }),
            "training_sessions_list",
        ));
    }
    if canonical_data_dir == catalog_root_canonical {
        return Err(purge_guard(
            "cannot_purge_root_session",
            format!("Cannot purge root session {session_id}: its data_dir is the catalog root"),
            serde_json::json!({
                "session_id": session_id,
                "data_dir": canonical_data_dir.display().to_string(),
                "catalog_root": catalog_root_canonical.display().to_string(),
                "reason": "data_dir_is_catalog_root"
            }),
            "training_sessions_list",
        ));
    }
    if catalog_root_canonical.starts_with(&canonical_data_dir) {
        return Err(purge_guard(
            "invalid_session_data_dir",
            format!(
                "Refusing to purge session {session_id}: data_dir {} is an ancestor of the catalog root",
                canonical_data_dir.display()
            ),
            serde_json::json!({
                "session_id": session_id,
                "data_dir": canonical_data_dir.display().to_string(),
                "catalog_root": catalog_root_canonical.display().to_string(),
                "reason": "ancestor_of_catalog_root"
            }),
            "training_sessions_list",
        ));
    }
    let data_dir_outside_catalog = if canonical_data_dir.starts_with(&catalog_root_canonical) {
        let expected = catalog_root_canonical
            .join(SESSIONS_SUBDIR)
            .join(session_id);
        if canonical_data_dir != expected {
            return Err(purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: in-catalog data_dir {} is not the session directory {}",
                    canonical_data_dir.display(),
                    expected.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": canonical_data_dir.display().to_string(),
                    "expected_data_dir": expected.display().to_string()
                }),
                "training_sessions_list",
            ));
        }
        false
    } else {
        let lexical_root = lexical_absolute(catalog_root).unwrap_or_else(|| catalog_root.to_path_buf());
        if lexical_target.starts_with(&lexical_root) {
            return Err(purge_guard(
                "invalid_session_data_dir",
                format!(
                    "Refusing to purge session {session_id}: data_dir {} resolves outside the catalog but was registered inside it",
                    canonical_data_dir.display()
                ),
                serde_json::json!({
                    "session_id": session_id,
                    "data_dir": record.data_dir,
                    "canonical_data_dir": canonical_data_dir.display().to_string()
                }),
                "training_sessions_list",
            ));
        }
        true
    };
    if record.status != TrainingSessionStatus::Archived {
        return Err(purge_guard(
            "session_not_archived",
            format!(
                "Refusing to purge session {session_id}: archive the session first (current status: {})",
                record.status.as_str()
            ),
            serde_json::json!({
                "session_id": session_id,
                "status": record.status.as_str()
            }),
            "training_sessions_update",
        ));
    }
    Ok(ValidatedPurgeTarget {
        record,
        catalog_root_canonical,
        canonical_data_dir,
        data_dir_outside_catalog,
        target_dir_exists,
    })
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
    let shared_models_root = record
        .shared_models_dir
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| shared_models_dir(&resolve_catalog_root(&data_dir)));
    let is_empty = match &index_opt {
        Some(i) => {
            let has_session_owned_models = i.models.iter().any(|m| {
                !m.local_path.as_deref().is_some_and(|p| {
                    is_shared_registry_model_path(&shared_models_root, p)
                })
            });
            i.videos.is_empty()
                && i.testing_videos.is_empty()
                && i.labels.is_empty()
                && !has_session_owned_models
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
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
    fn shared_registry_ingests_once_deduplicates_and_preserves_source_and_aliases() {
        let dir = unique_temp_dir("registry_ingest");
        let shared = shared_models_dir(&dir);
        let bytes = b"identical synthetic ONNX weights";
        let sha = format!("{:x}", Sha256::digest(bytes));
        let source_a = dir.join("source_a.onnx");
        let source_b = dir.join("source_b.onnx");
        fs::write(&source_a, bytes).unwrap();
        fs::write(&source_b, bytes).unwrap();

        let blob_a = ingest_shared_model_blob(&shared, &source_a, &sha).unwrap();
        let blob_b = ingest_shared_model_blob(&shared, &source_b, &sha).unwrap();
        assert_eq!(blob_a, blob_b);
        assert_eq!(
            blob_a,
            shared_models_dir(&dir)
                .join(SHARED_MODEL_BLOBS_DIR_NAME)
                .join(format!("{sha}.onnx"))
        );
        assert_eq!(fs::read(&blob_a).unwrap(), bytes);
        assert!(source_a.is_file(), "source file must be preserved");
        assert!(source_b.is_file(), "second source file must be preserved");
        let blob_count = fs::read_dir(shared_model_blobs_dir(&shared))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension() == Some(OsStr::new("onnx")))
            .count();
        assert_eq!(blob_count, 1, "identical bytes must occupy one blob");

        let base = ModelEntry {
            model_id: "alias_a".to_string(),
            name: "Alias A".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: crate::state::downloadable_seeing_models()[0].skeleton_id,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(blob_a.display().to_string()),
            sha256: Some(sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: crate::state::downloadable_seeing_models()[0].output_format,
            joint_map: Some(BTreeMap::from([
                ("left_shoulder".to_string(), 0usize),
                ("right_shoulder".to_string(), 1usize),
                ("left_hip".to_string(), 2usize),
                ("right_hip".to_string(), 3usize),
            ])),
            source_keypoint_count: Some(4),
            notes: "alias a".to_string(),
        };
        let mut alias_b = base.clone();
        alias_b.model_id = "alias_b".to_string();
        alias_b.name = "Alias B".to_string();
        alias_b.joint_map = None;
        alias_b.notes = "alias b".to_string();
        record_shared_model_metadata(&shared, &base).unwrap();
        record_shared_model_metadata(&shared, &alias_b).unwrap();

        let discovered = discover_shared_models(&shared);
        assert_eq!(discovered.len(), 2, "{discovered:?}");
        let found_a = discovered
            .iter()
            .find(|m| m.model_id == "alias_a")
            .expect("alias_a discovered");
        let found_b = discovered
            .iter()
            .find(|m| m.model_id == "alias_b")
            .expect("alias_b discovered");
        assert_eq!(found_a.local_path.as_deref(), Some(blob_a.to_str().unwrap()));
        assert_eq!(found_b.local_path.as_deref(), Some(blob_a.to_str().unwrap()));
        assert_eq!(found_a.joint_map, base.joint_map);
        assert_eq!(found_a.output_format, base.output_format);
        assert_eq!(found_b.joint_map, None);
        assert_eq!(found_b.name, "Alias B");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_registry_publishes_verified_blob_atomically_under_concurrent_writers() {
        let dir = unique_temp_dir("registry_publish");
        let shared = shared_models_dir(&dir);
        let bytes = b"concurrent ONNX publication payload";
        let sha = format!("{:x}", Sha256::digest(bytes));
        let blobs_dir = shared_model_blobs_dir(&shared);
        fs::create_dir_all(&blobs_dir).unwrap();
        let target = shared_model_blob_path(&shared, &sha);
        // Corrupt leftover must be replaced only by a verified blob.
        fs::write(&target, b"corrupt stale bytes").unwrap();

        let shared_a = shared.clone();
        let temp_a = dir.join("first.tmp");
        fs::write(&temp_a, bytes).unwrap();
        let published = publish_verified_blob(&shared_a, &sha, &temp_a).unwrap();
        assert_eq!(published, target);
        assert_eq!(fs::read(&target).unwrap(), bytes);
        fs::remove_file(&target).unwrap();

        let mut handles = Vec::new();
        for i in 0..4 {
            let shared_i = shared.clone();
            let tmp_dir = dir.clone();
            let sha_i = sha.clone();
            handles.push(std::thread::spawn(move || {
                let (tmp, mut file) = create_unique_temp_file(&tmp_dir, &format!("race_{i}")).unwrap();
                use std::io::Write as _;
                file.write_all(bytes).unwrap();
                drop(file);
                publish_verified_blob(&shared_i, &sha_i, &tmp)
            }));
        }
        for handle in handles {
            assert_eq!(handle.join().unwrap().unwrap(), target);
        }
        assert_eq!(fs::read(&target).unwrap(), bytes);
        let entries: Vec<_> = fs::read_dir(&blobs_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        assert_eq!(entries, vec![target], "no duplicate blobs or temp leftovers");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_existing_download_blob_publishes_legacy_copy_non_destructively() {
        let dir = unique_temp_dir("registry_legacy_download");
        let shared = shared_models_dir(&dir);
        let legacy = dir.join("data").join("models").join("movenet_lightning.onnx");
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        let bytes = b"legacy verified model weights";
        fs::write(&legacy, bytes).unwrap();
        let sha = format!("{:x}", Sha256::digest(bytes));

        let blob = resolve_existing_download_blob(&shared, &legacy, &sha)
            .expect("verified legacy file publishes into shared registry");
        assert_eq!(blob, shared_model_blob_path(&shared, &sha));
        assert_eq!(fs::read(&blob).unwrap(), bytes);
        assert!(legacy.is_file(), "legacy file must stay untouched");
        assert_eq!(
            resolve_existing_download_blob(&shared, &legacy, &sha).as_deref(),
            Some(blob.as_path())
        );
        let blob_count = fs::read_dir(shared_model_blobs_dir(&shared))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension() == Some(OsStr::new("onnx")))
            .count();
        assert_eq!(blob_count, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_metadata_rejects_same_id_different_sha_and_invalid_entries() {
        let dir = unique_temp_dir("registry_metadata_conflict");
        let shared = shared_models_dir(&dir);
        let bytes_a = b"alias weights A";
        let bytes_b = b"alias weights B";
        let sha_a = format!("{:x}", Sha256::digest(bytes_a));
        let sha_b = format!("{:x}", Sha256::digest(bytes_b));
        let blob_a = shared_model_blob_path(&shared, &sha_a);
        fs::create_dir_all(blob_a.parent().unwrap()).unwrap();
        fs::write(&blob_a, bytes_a).unwrap();

        let skeleton = downloadable_seeing_models()[0].skeleton_id;
        let base = ModelEntry {
            model_id: "alias_conflict".to_string(),
            name: "Alias Conflict".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: skeleton,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(blob_a.display().to_string()),
            sha256: Some(sha_a.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: downloadable_seeing_models()[0].output_format,
            joint_map: Some(BTreeMap::from([
                ("left_shoulder".to_string(), 0usize),
                ("right_shoulder".to_string(), 1usize),
                ("left_hip".to_string(), 2usize),
                ("right_hip".to_string(), 3usize),
            ])),
            source_keypoint_count: Some(4),
            notes: "first writer".to_string(),
        };
        record_shared_model_metadata(&shared, &base).unwrap();

        // Different SHA for the same model_id is rejected, not overwritten.
        let mut different_sha = base.clone();
        different_sha.sha256 = Some(sha_b.clone());
        let err = record_shared_model_metadata(&shared, &different_sha)
            .expect_err("same model_id with different SHA must be rejected");
        assert!(
            err.to_string().contains("conflict"),
            "unexpected error: {err:#}"
        );

        // Same id/SHA but altered provenance metadata is also rejected.
        let mut changed_licence = base.clone();
        changed_licence.licence = "Proprietary".to_string();
        changed_licence.commercial_ok = false;
        let err = record_shared_model_metadata(&shared, &changed_licence)
            .expect_err("same model_id/SHA with changed licence metadata must be rejected");
        assert!(
            err.to_string().contains("conflict"),
            "unexpected error: {err:#}"
        );

        // Invalid joint_map is rejected before touching shared metadata.
        let mut invalid = base.clone();
        invalid.model_id = "invalid_alias".to_string();
        invalid.joint_map = Some(BTreeMap::from([("nose".to_string(), 0usize)]));
        let err = record_shared_model_metadata(&shared, &invalid)
            .expect_err("invalid joint_map must be rejected");
        assert!(
            err.to_string().contains("joint_map"),
            "unexpected error: {err:#}"
        );

        // Raw invalid metadata files are ignored during discovery (not trusted blindly).
        let meta_dir = shared_model_metadata_dir(&shared);
        let bad_path = meta_dir.join("raw-invalid.json");
        let mut raw_invalid = base.clone();
        raw_invalid.model_id = "raw_invalid_alias".to_string();
        raw_invalid.joint_map = Some(BTreeMap::from([("nose".to_string(), 0usize)]));
        fs::write(&bad_path, serde_json::to_vec_pretty(&raw_invalid).unwrap()).unwrap();

        // Downloadable ids are reserved: conflicting metadata is rejected and no
        // shadow record is written for one matching the catalog.
        let spec = downloadable_seeing_models()[0].clone();
        let spec_sha = normalize_sha256_hex(&spec.sha256).unwrap();
        let spec_blob = shared_model_blob_path(&shared, &spec_sha);
        fs::create_dir_all(spec_blob.parent().unwrap()).unwrap();
        fs::write(&spec_blob, b"official catalog weights placeholder").unwrap();
        let mut reserved = ModelEntry {
            model_id: spec.model_id.clone(),
            name: spec.name.clone(),
            architecture: spec.architecture.clone(),
            skeleton_id: spec.skeleton_id,
            licence: spec.licence.clone(),
            commercial_ok: spec.commercial_ok,
            status: "registered".to_string(),
            local_path: None,
            sha256: Some(spec_sha.clone()),
            input_size: spec.input_size.clone(),
            output_format: spec.output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: spec.description.clone(),
        };
        record_shared_model_metadata(&shared, &reserved).unwrap();
        reserved.licence = "Proprietary".to_string();
        let err = record_shared_model_metadata(&shared, &reserved)
            .expect_err("reserved downloadable model_id with altered licence must be rejected");
        assert!(
            err.to_string().contains("reserved"),
            "unexpected error: {err:#}"
        );

        let discovered = discover_shared_models(&shared);
        let found = discovered
            .iter()
            .find(|m| m.model_id == "alias_conflict")
            .expect("original alias remains discoverable");
        assert_eq!(found.sha256.as_deref(), Some(sha_a.as_str()));
        assert_eq!(found.licence, "Apache-2.0");
        assert!(
            !discovered.iter().any(|m| m.model_id == "invalid_alias"),
            "invalid alias must not be discovered"
        );
        assert!(
            !discovered.iter().any(|m| m.model_id == "raw_invalid_alias"),
            "raw invalid metadata must not be trusted"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_metadata_accepts_local_registration_notes_for_official_downloadable_blob() {
        let dir = unique_temp_dir("registry_official_local");
        let shared = shared_models_dir(&dir);
        let spec = downloadable_seeing_models()[0].clone();
        let spec_sha = normalize_sha256_hex(&spec.sha256).unwrap();

        // A local alias with the same bytes (synthetic stand-in for the shared blob)
        // must remain discoverable and untouched.
        let alias_bytes = b"alias weights for official local registration test";
        let alias_sha = format!("{:x}", Sha256::digest(alias_bytes));
        let alias_blob = shared_model_blob_path(&shared, &alias_sha);
        fs::create_dir_all(alias_blob.parent().unwrap()).unwrap();
        fs::write(&alias_blob, alias_bytes).unwrap();
        let alias = ModelEntry {
            model_id: "official_blob_alias".to_string(),
            name: "Official Blob Alias".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: spec.skeleton_id,
            licence: spec.licence.clone(),
            commercial_ok: spec.commercial_ok,
            status: "registered".to_string(),
            local_path: Some(alias_blob.display().to_string()),
            sha256: Some(alias_sha.clone()),
            input_size: spec.input_size.clone(),
            output_format: spec.output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: "alias notes".to_string(),
        };
        record_shared_model_metadata(&shared, &alias).unwrap();

        // Exact notes string written by routes::register_model.
        let local_notes = "Locally registered ONNX pose model (SHA-256 verified).";
        let official_local = ModelEntry {
            model_id: spec.model_id.clone(),
            name: spec.name.clone(),
            architecture: spec.architecture.clone(),
            skeleton_id: spec.skeleton_id,
            licence: spec.licence.clone(),
            commercial_ok: spec.commercial_ok,
            status: "registered".to_string(),
            local_path: Some(shared_model_blob_path(&shared, &spec_sha).display().to_string()),
            sha256: Some(spec_sha.clone()),
            input_size: spec.input_size.clone(),
            output_format: spec.output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: local_notes.to_string(),
        };
        assert_ne!(local_notes, spec.description);
        record_shared_model_metadata(&shared, &official_local)
            .expect("local registration notes must be accepted for the official blob");

        let meta_dir = shared_model_metadata_dir(&shared);
        assert!(
            scan_metadata_for_model(&meta_dir, &spec.model_id).is_empty(),
            "official catalog entry must not get a shadow metadata record"
        );
        let discovered = discover_shared_models(&shared);
        let found_alias = discovered
            .iter()
            .find(|m| m.model_id == "official_blob_alias")
            .expect("unrelated alias must remain discoverable");
        assert_eq!(found_alias.sha256.as_deref(), Some(alias_sha.as_str()));

        // Meaningful technical/provenance conflicts must still be rejected.
        let mut wrong_sha = official_local.clone();
        wrong_sha.sha256 = Some(alias_sha);
        let mut wrong_skeleton = official_local.clone();
        wrong_skeleton.skeleton_id = motions_core::SkeletonId::Halpe26;
        let mut wrong_licence = official_local.clone();
        wrong_licence.licence = "Proprietary".to_string();
        wrong_licence.commercial_ok = false;
        let mut wrong_input = official_local.clone();
        wrong_input.input_size = vec![1, 3, 256, 256];
        let mut wrong_output = official_local.clone();
        wrong_output.output_format = motions_inference::OneStageFormat::SimpleKeypoints;
        let mut wrong_joint_map = official_local.clone();
        wrong_joint_map.joint_map = Some(BTreeMap::from([
            ("left_shoulder".to_string(), 5usize),
            ("right_shoulder".to_string(), 6usize),
            ("left_hip".to_string(), 11usize),
            ("right_hip".to_string(), 12usize),
        ]));
        wrong_joint_map.source_keypoint_count = Some(17);

        for (label, conflict) in [
            ("sha", wrong_sha),
            ("skeleton", wrong_skeleton),
            ("licence", wrong_licence),
            ("input", wrong_input),
            ("output", wrong_output),
            ("joint_map", wrong_joint_map),
        ] {
            let err = record_shared_model_metadata(&shared, &conflict)
                .expect_err(&format!("official metadata {label} conflict must be rejected"));
            assert!(
                err.to_string().contains("reserved"),
                "unexpected {label} error: {err:#}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_metadata_publishes_unique_files_safely_across_threads() {
        let dir = unique_temp_dir("registry_metadata_concurrent");
        let shared = shared_models_dir(&dir);
        let bytes = b"concurrent metadata alias weights";
        let sha = format!("{:x}", Sha256::digest(bytes));
        let blob = shared_model_blob_path(&shared, &sha);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, bytes).unwrap();
        let entry = ModelEntry {
            model_id: "alias_concurrent".to_string(),
            name: "Alias Concurrent".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: downloadable_seeing_models()[0].skeleton_id,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(blob.display().to_string()),
            sha256: Some(sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: downloadable_seeing_models()[0].output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: "concurrent".to_string(),
        };
        let mut handles = Vec::new();
        for _ in 0..6 {
            let shared_i = shared.clone();
            let entry_i = entry.clone();
            handles.push(std::thread::spawn(move || {
                record_shared_model_metadata(&shared_i, &entry_i)
            }));
        }
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        let meta_dir = shared_model_metadata_dir(&shared);
        let files: Vec<_> = fs::read_dir(&meta_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .collect();
        assert!(
            files
                .iter()
                .all(|name| !name.to_string_lossy().ends_with(".tmp")),
            "no temp metadata leftovers: {files:?}"
        );
        let discovered = discover_shared_models(&shared);
        assert_eq!(
            discovered
                .iter()
                .filter(|m| m.model_id == "alias_concurrent")
                .count(),
            1,
            "duplicate publications still discover as one alias"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_registry_conflicting_metadata_race_rejects_set_and_preserves_evidence() {
        let dir = unique_temp_dir("registry_metadata_race_conflict");
        let shared = shared_models_dir(&dir);
        let meta_dir = shared_model_metadata_dir(&shared);
        fs::create_dir_all(&meta_dir).unwrap();
        let bytes_a = b"race alias weights A";
        let bytes_b = b"race alias weights B";
        let sha_a = format!("{:x}", Sha256::digest(bytes_a));
        let sha_b = format!("{:x}", Sha256::digest(bytes_b));
        let bytes_good = b"race good alias weights";
        let sha_good = format!("{:x}", Sha256::digest(bytes_good));
        for (sha, bytes) in [(&sha_a, bytes_a.as_slice()), (&sha_b, bytes_b.as_slice()), (&sha_good, bytes_good.as_slice())] {
            let blob = shared_model_blob_path(&shared, sha);
            fs::create_dir_all(blob.parent().unwrap()).unwrap();
            fs::write(blob, bytes).unwrap();
        }

        let base = ModelEntry {
            model_id: "alias_race".to_string(),
            name: "Alias Race".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: downloadable_seeing_models()[0].skeleton_id,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: None,
            sha256: Some(sha_a.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: downloadable_seeing_models()[0].output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: "race".to_string(),
        };
        let mut good = base.clone();
        good.model_id = "alias_race_good".to_string();
        good.name = "Alias Race Good".to_string();
        good.sha256 = Some(sha_good.clone());
        record_shared_model_metadata(&shared, &good).unwrap();

        let conflict_b = ModelEntry { sha256: Some(sha_b.clone()), ..base.clone() };
        // Both publishers rename their records before either post-publish scan runs.
        let path_a = publish_shared_metadata_record(&meta_dir, &base, &sha_a).unwrap();
        let path_b = publish_shared_metadata_record(&meta_dir, &conflict_b, &sha_b).unwrap();
        assert_ne!(path_a, path_b);
        assert!(path_a.is_file(), "publisher A metadata must remain");
        assert!(path_b.is_file(), "publisher B metadata must remain");

        // A later registration attempt reports the conflict without deleting evidence.
        let err = record_shared_model_metadata(&shared, &base)
            .expect_err("conflicting shared metadata state must be reported");
        assert!(err.to_string().contains("conflict"), "unexpected error: {err:#}");
        assert!(path_a.is_file(), "conflict error must not delete publisher A record");
        assert!(path_b.is_file(), "conflict error must not delete publisher B record");

        let discovered = discover_shared_models(&shared);
        let found_good = discovered
            .iter()
            .find(|m| m.model_id == "alias_race_good")
            .expect("unambiguous good alias remains discoverable");
        assert_eq!(found_good.sha256.as_deref(), Some(sha_good.as_str()));
        assert!(
            !discovered.iter().any(|m| m.model_id == "alias_race"),
            "entire conflicting alias set must be rejected: {discovered:?}"
        );
        assert!(path_a.is_file());
        assert!(path_b.is_file());
        assert!(shared_model_blob_path(&shared, &sha_a).is_file());
        assert!(shared_model_blob_path(&shared, &sha_b).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_metadata_same_id_same_sha_config_conflict_is_rejected_as_a_set() {
        let dir = unique_temp_dir("registry_metadata_config_conflict");
        let shared = shared_models_dir(&dir);
        let meta_dir = shared_model_metadata_dir(&shared);
        fs::create_dir_all(&meta_dir).unwrap();
        let bytes = b"config conflict alias weights";
        let sha = format!("{:x}", Sha256::digest(bytes));
        let blob = shared_model_blob_path(&shared, &sha);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, bytes).unwrap();

        let base = ModelEntry {
            model_id: "alias_config_race".to_string(),
            name: "Alias Config Race".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: downloadable_seeing_models()[0].skeleton_id,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: None,
            sha256: Some(sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: downloadable_seeing_models()[0].output_format,
            joint_map: None,
            source_keypoint_count: None,
            notes: "config A".to_string(),
        };
        let mut conflict = base.clone();
        conflict.licence = "Proprietary".to_string();
        conflict.commercial_ok = false;
        conflict.notes = "config B".to_string();

        let path_a = publish_shared_metadata_record(&meta_dir, &base, &sha).unwrap();
        let path_b = publish_shared_metadata_record(&meta_dir, &conflict, &sha).unwrap();
        assert_ne!(path_a, path_b);
        assert!(path_a.is_file());
        assert!(path_b.is_file());

        let err = record_shared_model_metadata(&shared, &base)
            .expect_err("same-id/same-sha config conflict must be reported");
        assert!(err.to_string().contains("conflict"), "unexpected error: {err:#}");
        assert!(path_a.is_file());
        assert!(path_b.is_file());

        let discovered = discover_shared_models(&shared);
        assert!(
            !discovered.iter().any(|m| m.model_id == "alias_config_race"),
            "same-id/same-sha differing config must reject the whole set: {discovered:?}"
        );
        assert!(path_a.is_file());
        assert!(path_b.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_session_rejects_storage_action_fields_and_mode_serde() {
        let dir = unique_temp_dir("update_session_actions");
        ensure_catalog_for_connected_dir(&dir, None).unwrap();
        let before = fs::read_to_string(catalog_path(&dir)).unwrap();

        for req in [
            UpdateSessionRequest {
                purge: Some(StorageMaintenanceMode::DryRun),
                ..Default::default()
            },
            UpdateSessionRequest {
                purge_confirm: Some("session_0001".to_string()),
                ..Default::default()
            },
            UpdateSessionRequest {
                maintenance: Some(StorageMaintenanceMode::Apply),
                ..Default::default()
            },
            UpdateSessionRequest {
                title: Some("Mixed".to_string()),
                maintenance: Some(StorageMaintenanceMode::DryRun),
                ..Default::default()
            },
        ] {
            let err = update_session(&dir, "session_0001", req).unwrap_err();
            assert_eq!(err.reason_code, "invalid_session_update_fields");
            let details = err.details.expect("details");
            assert!(details["fields"].as_array().is_some_and(|a| !a.is_empty()));
        }
        assert_eq!(fs::read_to_string(catalog_path(&dir)).unwrap(), before);

        let mode_json = serde_json::to_string(&StorageMaintenanceMode::DryRun).unwrap();
        assert_eq!(mode_json, "\"dry_run\"");
        let apply_json = serde_json::to_string(&StorageMaintenanceMode::Apply).unwrap();
        assert_eq!(apply_json, "\"apply\"");
        let parsed: UpdateSessionRequest = serde_json::from_str(
            r#"{"purge":"dry_run","purge_confirm":"session_0002","maintenance":"apply"}"#,
        )
        .unwrap();
        assert_eq!(parsed.purge, Some(StorageMaintenanceMode::DryRun));
        assert_eq!(parsed.purge_confirm.as_deref(), Some("session_0002"));
        assert_eq!(parsed.maintenance, Some(StorageMaintenanceMode::Apply));
        assert!(parsed.has_storage_action_fields());
        assert_eq!(
            parsed.storage_action_field_names(),
            vec!["purge", "purge_confirm", "maintenance"]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn remove_session_record_updates_last_opened_and_default_consistently() {
        let dir = unique_temp_dir("remove_record");
        fs::create_dir_all(dir.join("sessions").join("session_0002")).unwrap();
        fs::create_dir_all(dir.join("sessions").join("session_0003")).unwrap();
        let make = |id: &str, data_dir: &Path, status| TrainingSessionRecord {
            session_id: id.to_string(),
            title: id.to_string(),
            data_dir: data_dir.display().to_string(),
            status,
            created_at_ms: 1,
            updated_at_ms: 1,
            notes: String::new(),
            shared_models_dir: None,
        };
        let catalog = SessionCatalog {
            version: 1,
            sessions: vec![
                make("session_0001", &dir, TrainingSessionStatus::Active),
                make(
                    "session_0002",
                    &dir.join("sessions").join("session_0002"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0003",
                    &dir.join("sessions").join("session_0003"),
                    TrainingSessionStatus::Archived,
                ),
            ],
            default_session_id: "session_0001".to_string(),
            last_opened_session_id: Some("session_0002".to_string()),
        };
        save_catalog_atomic(&dir, &catalog).unwrap();

        let removed = remove_session_record(&dir, "session_0002").unwrap();
        assert_eq!(removed.session_id, "session_0002");
        let after = load_catalog(&dir).unwrap().unwrap();
        assert_eq!(after.sessions.len(), 2);
        assert_eq!(after.default_session_id, "session_0001");
        assert_eq!(
            after.last_opened_session_id.as_deref(),
            Some("session_0001")
        );
        assert!(!after.sessions.iter().any(|r| r.session_id == "session_0002"));

        // Removing the default + last-opened record updates both conservatively.
        let mut second = after;
        second.default_session_id = "session_0003".to_string();
        second.last_opened_session_id = Some("session_0003".to_string());
        save_catalog_atomic(&dir, &second).unwrap();
        remove_session_record(&dir, "session_0003").unwrap();
        let final_catalog = load_catalog(&dir).unwrap().unwrap();
        assert_eq!(final_catalog.sessions.len(), 1);
        assert_eq!(final_catalog.default_session_id, "session_0001");
        assert_eq!(
            final_catalog.last_opened_session_id.as_deref(),
            Some("session_0001")
        );

        assert_eq!(
            remove_session_record(&dir, "../bad").unwrap_err().reason_code,
            "invalid_session_id"
        );
        assert_eq!(
            remove_session_record(&dir, "session_9999")
                .unwrap_err()
                .reason_code,
            "session_not_found"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_session_purge_target_matrix_and_path_safety() {
        let dir = unique_temp_dir("purge_validate");
        let sessions = dir.join("sessions");
        for id in ["session_0002", "session_0003", "session_0007"] {
            fs::create_dir_all(sessions.join(id)).unwrap();
        }
        let outside = unique_temp_dir("purge_validate_external");
        let symlink_target = unique_temp_dir("purge_validate_symlink_target");
        fs::create_dir_all(dir.join("other").join("wrong")).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&symlink_target, sessions.join("session_0005")).unwrap();
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(sessions.join("session_0005")).unwrap();
        }

        let make = |id: &str, data_dir: PathBuf, status| TrainingSessionRecord {
            session_id: id.to_string(),
            title: id.to_string(),
            data_dir: data_dir.display().to_string(),
            status,
            created_at_ms: 1,
            updated_at_ms: 1,
            notes: String::new(),
            shared_models_dir: None,
        };
        let catalog = SessionCatalog {
            version: 1,
            sessions: vec![
                make("session_0001", dir.clone(), TrainingSessionStatus::Active),
                make(
                    "session_0002",
                    sessions.join("session_0002"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0003",
                    sessions.join("session_0003"),
                    TrainingSessionStatus::Active,
                ),
                make(
                    "session_0004",
                    outside.clone(),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0005",
                    sessions.join("session_0005"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0006",
                    dir.join("other").join("wrong"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0007",
                    sessions.join("session_0002"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0008",
                    PathBuf::from("/"),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0009",
                    dir.parent().unwrap().to_path_buf(),
                    TrainingSessionStatus::Archived,
                ),
                make(
                    "session_0010",
                    sessions.join("session_0010"),
                    TrainingSessionStatus::Archived,
                ),
            ],
            default_session_id: "session_0001".to_string(),
            last_opened_session_id: Some("session_0001".to_string()),
        };
        save_catalog_atomic(&dir, &catalog).unwrap();

        let ok = validate_session_purge_target(&dir, "session_0002", "session_0001").unwrap();
        assert!(!ok.data_dir_outside_catalog);
        assert!(ok.target_dir_exists);

        let active = validate_session_purge_target(&dir, "session_0003", "session_0001").unwrap_err();
        assert_eq!(active.reason_code, "session_not_archived");

        let external = validate_session_purge_target(&dir, "session_0004", "session_0001").unwrap();
        assert!(external.data_dir_outside_catalog);
        assert!(external.target_dir_exists);

        #[cfg(unix)]
        {
            let symlink =
                validate_session_purge_target(&dir, "session_0005", "session_0001").unwrap_err();
            assert_eq!(symlink.reason_code, "symlink_session_dir");
        }

        let wrong = validate_session_purge_target(&dir, "session_0006", "session_0001").unwrap_err();
        assert_eq!(wrong.reason_code, "invalid_session_data_dir");

        let wrong_named = validate_session_purge_target(&dir, "session_0007", "session_0001").unwrap_err();
        assert_eq!(wrong_named.reason_code, "invalid_session_data_dir");

        let root_fs = validate_session_purge_target(&dir, "session_0008", "session_0001").unwrap_err();
        assert_eq!(root_fs.reason_code, "invalid_session_data_dir");

        let ancestor = validate_session_purge_target(&dir, "session_0009", "session_0001").unwrap_err();
        assert_eq!(ancestor.reason_code, "invalid_session_data_dir");

        let missing = validate_session_purge_target(&dir, "session_0010", "session_0001").unwrap();
        assert!(!missing.target_dir_exists);

        let root = validate_session_purge_target(&dir, "session_0001", "session_0002").unwrap_err();
        assert_eq!(root.reason_code, "cannot_purge_root_session");

        let connected =
            validate_session_purge_target(&dir, "session_0002", "session_0002").unwrap_err();
        assert_eq!(connected.reason_code, "cannot_purge_connected_session");

        let invalid = validate_session_purge_target(&dir, "../bad", "session_0001").unwrap_err();
        assert_eq!(invalid.reason_code, "invalid_session_id");
        let not_found = validate_session_purge_target(&dir, "session_9999", "session_0001").unwrap_err();
        assert_eq!(not_found.reason_code, "session_not_found");

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
        let _ = fs::remove_dir_all(&symlink_target);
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
