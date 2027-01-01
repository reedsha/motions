//! Catalog-wide storage maintenance: advisory locking, strict mark-and-sweep
//! GC for the shared media/dot-cache stores, and guarded session purge.
//!
//! This module is intentionally pure backend logic: route/MCP/CLI/UI layers
//! orchestrate requests and serialize the reports returned here.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::sessions::{
    SessionGuardError, TrainingSessionRecord, ValidatedPurgeTarget, is_valid_session_id,
    load_catalog, remove_session_record, validate_session_purge_target,
};
use crate::state::{ProjectIndex, StorageOrigin};

/// Lock file name inside a catalog root.
pub(crate) const MAINTENANCE_LOCK_FILE_NAME: &str = ".maintenance.lock";
/// Trash directory name inside a catalog root.
pub(crate) const MAINTENANCE_TRASH_DIR_NAME: &str = ".maintenance_trash";
/// Default bounded wait for the catalog maintenance lock (separate from Python venv lock).
pub(crate) const MAINTENANCE_LOCK_TIMEOUT: Duration = Duration::from_secs(2);

static LOCK_OWNER_SEQUENCE: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// OS advisory maintenance lock
// ---------------------------------------------------------------------------

/// Cross-process maintenance lock mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CatalogMaintenanceLockMode {
    Shared,
    Exclusive,
}

/// Failure while acquiring the catalog maintenance lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CatalogMaintenanceLockError {
    Cancelled(String),
    TimedOut(String),
    Io(String),
}

impl std::fmt::Display for CatalogMaintenanceLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled(message) | Self::TimedOut(message) | Self::Io(message) => {
                write!(f, "{message}")
            }
        }
    }
}

impl std::error::Error for CatalogMaintenanceLockError {}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MaintenanceLockMetadata {
    pid: u32,
    mode: String,
    operation: String,
    acquired_at_ms: u64,
    owner_id: String,
}

/// RAII cross-process catalog maintenance lock.
///
/// Uses OS advisory file locks released automatically on process exit. The
/// lock file metadata is advisory: exclusive owners overwrite it, while shared
/// owners never truncate or overwrite metadata already owned by someone else.
pub(crate) struct CatalogMaintenanceGuard {
    file: Option<File>,
    exclusive: bool,
}

impl Drop for CatalogMaintenanceGuard {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            if self.exclusive {
                let _ = file.set_len(0);
                let _ = file.sync_data();
            }
            let _ = file.unlock();
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn system_time_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn maintenance_lock_path(catalog_root: &Path) -> PathBuf {
    catalog_root.join(MAINTENANCE_LOCK_FILE_NAME)
}

fn maintenance_lock_metadata_at(path: &Path) -> Option<MaintenanceLockMetadata> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn write_exclusive_lock_metadata(file: &mut File, metadata: &MaintenanceLockMetadata) -> std::io::Result<()> {
    let bytes = serde_json::to_vec_pretty(metadata).map_err(std::io::Error::other)?;
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&bytes)?;
    file.sync_all()
}

/// Writes metadata only when the file is truly empty; never truncates or
/// replaces another shared owner's metadata.
fn write_shared_lock_metadata_if_empty(
    file: &mut File,
    metadata: &MaintenanceLockMetadata,
) -> Result<bool, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek maintenance lock metadata: {e}"))?;
    let mut existing = String::new();
    file.read_to_string(&mut existing)
        .map_err(|e| format!("read maintenance lock metadata: {e}"))?;
    if !existing.is_empty() {
        return Ok(false);
    }
    let bytes = serde_json::to_vec_pretty(metadata)
        .map_err(|e| format!("serialize maintenance lock metadata: {e}"))?;
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek maintenance lock metadata: {e}"))?;
    file.write_all(&bytes)
        .map_err(|e| format!("write maintenance lock metadata: {e}"))?;
    file.sync_data()
        .map_err(|e| format!("sync maintenance lock metadata: {e}"))?;
    Ok(true)
}

fn lock_owner_description(lock_path: &Path) -> String {
    match maintenance_lock_metadata_at(lock_path) {
        Some(meta) => format!(
            "held by pid {} ({}, operation '{}', since {} ms, owner {})",
            meta.pid, meta.mode, meta.operation, meta.acquired_at_ms, meta.owner_id
        ),
        None => "held by another process or session".to_string(),
    }
}

/// Acquires the catalog maintenance lock in the requested mode with bounded
/// wait and cooperative cancellation. The OS releases the underlying advisory
/// lock automatically if the owning process dies.
pub(crate) fn acquire_catalog_maintenance_lock(
    catalog_root: &Path,
    mode: CatalogMaintenanceLockMode,
    operation: &str,
    timeout: Duration,
    cancel_check: &dyn Fn() -> bool,
) -> Result<CatalogMaintenanceGuard, CatalogMaintenanceLockError> {
    fs::create_dir_all(catalog_root).map_err(|e| {
        CatalogMaintenanceLockError::Io(format!(
            "failed to create catalog root {} for maintenance lock: {e}",
            catalog_root.display()
        ))
    })?;
    let lock_path = maintenance_lock_path(catalog_root);
    if let Ok(meta) = fs::symlink_metadata(&lock_path)
        && meta.file_type().is_symlink()
    {
        return Err(CatalogMaintenanceLockError::Io(format!(
            "refusing maintenance lock path that is a symlink: {}",
            lock_path.display()
        )));
    }
    let mode_label = match mode {
        CatalogMaintenanceLockMode::Shared => "shared",
        CatalogMaintenanceLockMode::Exclusive => "exclusive",
    };
    let deadline = Instant::now() + timeout;
    loop {
        if cancel_check() {
            return Err(CatalogMaintenanceLockError::Cancelled(format!(
                "Cancelled while waiting for catalog maintenance {mode_label} lock ({operation}) at {}",
                lock_path.display()
            )));
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                CatalogMaintenanceLockError::Io(format!(
                    "failed to open catalog maintenance lock {}: {e}",
                    lock_path.display()
                ))
            })?;
        let attempt = match mode {
            CatalogMaintenanceLockMode::Shared => file.try_lock_shared(),
            CatalogMaintenanceLockMode::Exclusive => file.try_lock(),
        };
        match attempt {
            Ok(()) => {
                let seq = LOCK_OWNER_SEQUENCE.fetch_add(1, Ordering::SeqCst);
                let metadata = MaintenanceLockMetadata {
                    pid: std::process::id(),
                    mode: mode_label.to_string(),
                    operation: operation.to_string(),
                    acquired_at_ms: now_epoch_ms(),
                    owner_id: format!("{}-{}-{}", std::process::id(), now_epoch_ms(), seq),
                };
                let metadata_result = match mode {
                    CatalogMaintenanceLockMode::Exclusive => {
                        write_exclusive_lock_metadata(&mut file, &metadata)
                            .map(|()| true)
                            .map_err(|e| format!("write maintenance lock metadata: {e}"))
                    }
                    CatalogMaintenanceLockMode::Shared => {
                        write_shared_lock_metadata_if_empty(&mut file, &metadata)
                    }
                };
                if let Err(message) = metadata_result {
                    let _ = file.unlock();
                    return Err(CatalogMaintenanceLockError::Io(format!(
                        "failed to record catalog maintenance lock metadata at {}: {message}",
                        lock_path.display()
                    )));
                }
                return Ok(CatalogMaintenanceGuard {
                    file: Some(file),
                    exclusive: mode == CatalogMaintenanceLockMode::Exclusive,
                });
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                drop(file);
                if Instant::now() >= deadline {
                    let owner = lock_owner_description(&lock_path);
                    return Err(CatalogMaintenanceLockError::TimedOut(format!(
                        "Timed out after {} ms waiting for catalog maintenance {mode_label} lock ({operation}) at {}: {owner}. Wait for the active storage operation to finish, then retry.",
                        timeout.as_millis(),
                        lock_path.display()
                    )));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(CatalogMaintenanceLockError::Io(format!(
                    "failed to acquire catalog maintenance {mode_label} lock ({operation}) at {}: {e}",
                    lock_path.display()
                )));
            }
        }
    }
}

/// Convenience wrapper: exclusive catalog maintenance lock.
pub(crate) fn try_acquire_catalog_maintenance_lock(
    catalog_root: &Path,
    operation: &str,
    timeout: Duration,
    cancel_check: &dyn Fn() -> bool,
) -> Result<CatalogMaintenanceGuard, CatalogMaintenanceLockError> {
    acquire_catalog_maintenance_lock(
        catalog_root,
        CatalogMaintenanceLockMode::Exclusive,
        operation,
        timeout,
        cancel_check,
    )
}

/// Convenience wrapper: shared catalog maintenance lock for store writers.
pub(crate) fn acquire_catalog_maintenance_shared_lock(
    catalog_root: &Path,
    operation: &str,
    timeout: Duration,
    cancel_check: &dyn Fn() -> bool,
) -> Result<CatalogMaintenanceGuard, CatalogMaintenanceLockError> {
    acquire_catalog_maintenance_lock(
        catalog_root,
        CatalogMaintenanceLockMode::Shared,
        operation,
        timeout,
        cancel_check,
    )
}

/// Convenience wrapper: exclusive catalog maintenance lock.
pub(crate) fn acquire_catalog_maintenance_exclusive_lock(
    catalog_root: &Path,
    operation: &str,
    timeout: Duration,
    cancel_check: &dyn Fn() -> bool,
) -> Result<CatalogMaintenanceGuard, CatalogMaintenanceLockError> {
    acquire_catalog_maintenance_lock(
        catalog_root,
        CatalogMaintenanceLockMode::Exclusive,
        operation,
        timeout,
        cancel_check,
    )
}

// ---------------------------------------------------------------------------
// Strict catalog marks
// ---------------------------------------------------------------------------

/// Structured report blocker (missing/unparseable catalog or session index,
/// store path safety problem, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MaintenanceBlocker {
    pub kind: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl MaintenanceBlocker {
    fn new(kind: &str, message: impl Into<String>) -> Self {
        Self {
            kind: kind.to_string(),
            message: message.into(),
            session_id: None,
            path: None,
        }
    }

    fn with_session(mut self, session_id: &str) -> Self {
        self.session_id = Some(session_id.to_string());
        self
    }

    fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }
}

/// Catalog-wide marks collected strictly from all registered session indexes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct CatalogMarks {
    pub media_sha256: BTreeSet<String>,
    pub dot_fingerprints: BTreeSet<String>,
    pub blockers: Vec<MaintenanceBlocker>,
    pub orphan_session_dirs: Vec<String>,
    pub session_signatures: BTreeSet<(String, String)>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct DotHeaderProbe {
    #[serde(default)]
    header: Option<DotHeaderProbeHeader>,
}

#[derive(Debug, Deserialize)]
struct DotHeaderProbeHeader {
    #[serde(default)]
    extraction_config_fingerprint: Option<String>,
}

fn is_lowercase_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn add_media_mark(raw: Option<&str>, marks: &mut CatalogMarks) {
    let Some(raw) = raw else { return };
    if let Ok(normalized) = crate::media_store::normalize_sha256_hex(raw) {
        marks.media_sha256.insert(normalized);
    }
}

fn mark_dot_table_from_path(
    raw: Option<&str>,
    data_dir_canonical: &Path,
    session_id: &str,
    marks: &mut CatalogMarks,
) {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return;
    };
    let raw_path = Path::new(raw);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        data_dir_canonical.join(raw_path)
    };
    let Ok(canonical) = fs::canonicalize(&candidate) else {
        return;
    };
    if canonical == data_dir_canonical || !canonical.starts_with(data_dir_canonical) {
        marks.warnings.push(format!(
            "skipped dot_table_path outside session data_dir: session={session_id} path={raw}"
        ));
        return;
    }
    let Ok(meta) = fs::symlink_metadata(&canonical) else {
        return;
    };
    if !meta.is_file() {
        return;
    }
    let Ok(bytes) = fs::read(&canonical) else {
        marks.warnings.push(format!(
            "unreadable dot table header probe: session={session_id} path={}",
            canonical.display()
        ));
        return;
    };
    let Ok(probe) = serde_json::from_slice::<DotHeaderProbe>(&bytes) else {
        marks.warnings.push(format!(
            "unparseable dot table header probe: session={session_id} path={}",
            canonical.display()
        ));
        return;
    };
    let Some(fingerprint) = probe
        .header
        .and_then(|header| header.extraction_config_fingerprint)
    else {
        return;
    };
    if is_lowercase_hex64(&fingerprint) {
        marks.dot_fingerprints.insert(fingerprint);
    } else {
        marks.warnings.push(format!(
            "ignored invalid extraction_config_fingerprint in dot table: session={session_id} path={}",
            canonical.display()
        ));
    }
}

fn extract_index_marks(index: &ProjectIndex, data_dir_canonical: &Path, session_id: &str, marks: &mut CatalogMarks) {
    for video in &index.videos {
        add_media_mark(video.source_sha256.as_deref(), marks);
        mark_dot_table_from_path(
            video.dot_table_path.as_deref(),
            data_dir_canonical,
            session_id,
            marks,
        );
    }
    for video in &index.testing_videos {
        add_media_mark(video.source_sha256.as_deref(), marks);
        mark_dot_table_from_path(
            video.dot_table_path.as_deref(),
            data_dir_canonical,
            session_id,
            marks,
        );
    }
}

fn read_project_index_strict(path: &Path, session_id: &str) -> Result<ProjectIndex, MaintenanceBlocker> {
    if !path.exists() {
        return Err(MaintenanceBlocker::new(
            "missing_project_index",
            format!("session {session_id} is missing project_index.json"),
        )
        .with_session(session_id)
        .with_path(path.display().to_string()));
    }
    if !path.is_file() {
        return Err(MaintenanceBlocker::new(
            "unreadable_project_index",
            format!("project_index.json is not a regular file for session {session_id}"),
        )
        .with_session(session_id)
        .with_path(path.display().to_string()));
    }
    let text = fs::read_to_string(path).map_err(|e| {
        MaintenanceBlocker::new(
            "unreadable_project_index",
            format!("failed to read project_index.json for session {session_id}: {e}"),
        )
        .with_session(session_id)
        .with_path(path.display().to_string())
    })?;
    serde_json::from_str::<ProjectIndex>(&text).map_err(|e| {
        MaintenanceBlocker::new(
            "unparseable_project_index",
            format!("failed to parse project_index.json for session {session_id}: {e}"),
        )
        .with_session(session_id)
        .with_path(path.display().to_string())
    })
}

fn collect_orphan_session_dirs(catalog_root: &Path, catalog_ids: &BTreeSet<String>) -> Vec<String> {
    let sessions_dir = catalog_root.join(crate::sessions::SESSIONS_SUBDIR);
    let Ok(meta) = fs::symlink_metadata(&sessions_dir) else {
        return Vec::new();
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Vec::new();
    }
    let Ok(reader) = fs::read_dir(&sessions_dir) else {
        return Vec::new();
    };
    let mut orphans = Vec::new();
    for entry in reader.flatten() {
        let path = entry.path();
        let Ok(entry_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !entry_meta.is_dir() || entry_meta.file_type().is_symlink() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_valid_session_id(name) && !catalog_ids.contains(name) {
            orphans.push(path.display().to_string());
        }
    }
    orphans.sort();
    orphans
}

/// Collects strict catalog-wide media/dot marks from every registered session
/// record (including external `data_dir`s).
///
/// The public helper keeps its historical advisory behavior: the connected
/// session uses the supplied in-memory index snapshot. Callers that must be
/// authoritative under the exclusive maintenance lock pass `None` to the
/// internal variant so the connected session is read strictly from its
/// on-disk `project_index.json` from the freshly loaded catalog record, just
/// like every non-connected session.
pub(crate) fn collect_catalog_marks(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index: &ProjectIndex,
) -> CatalogMarks {
    collect_catalog_marks_internal(
        catalog_root,
        connected_session_id,
        Some(connected_index),
    )
}

fn collect_catalog_marks_internal(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index_snapshot: Option<&ProjectIndex>,
) -> CatalogMarks {
    let mut marks = CatalogMarks::default();
    let catalog = match load_catalog(catalog_root) {
        Ok(Some(catalog)) => catalog,
        Ok(None) => {
            marks.blockers.push(MaintenanceBlocker::new(
                "catalog_missing",
                format!(
                    "session catalog is missing at {}",
                    crate::sessions::catalog_path(catalog_root).display()
                ),
            ));
            return marks;
        }
        Err(e) => {
            marks.blockers.push(
                MaintenanceBlocker::new(
                    "catalog_unreadable",
                    format!("failed to read/parse session catalog: {e:#}"),
                )
                .with_path(crate::sessions::catalog_path(catalog_root).display().to_string()),
            );
            return marks;
        }
    };

    let catalog_ids: BTreeSet<String> = catalog
        .sessions
        .iter()
        .map(|record| record.session_id.clone())
        .collect();

    for record in &catalog.sessions {
        marks
            .session_signatures
            .insert((record.session_id.clone(), record.data_dir.clone()));
        let data_dir_raw = PathBuf::from(&record.data_dir);
        match fs::metadata(&data_dir_raw) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                marks.blockers.push(
                    MaintenanceBlocker::new(
                        "session_dir_not_directory",
                        format!(
                            "registered session {} data_dir is not a directory: {}",
                            record.session_id,
                            data_dir_raw.display()
                        ),
                    )
                    .with_session(&record.session_id)
                    .with_path(data_dir_raw.display().to_string()),
                );
                continue;
            }
            Err(e) => {
                marks.blockers.push(
                    MaintenanceBlocker::new(
                        "missing_session_dir",
                        format!(
                            "registered session {} data_dir is not readable: {}: {e}",
                            record.session_id,
                            data_dir_raw.display()
                        ),
                    )
                    .with_session(&record.session_id)
                    .with_path(data_dir_raw.display().to_string()),
                );
                continue;
            }
        }
        let data_dir_canonical = match fs::canonicalize(&data_dir_raw) {
            Ok(path) => path,
            Err(e) => {
                marks.blockers.push(
                    MaintenanceBlocker::new(
                        "unreadable_session_dir",
                        format!(
                            "failed to canonicalize data_dir for session {}: {}: {e}",
                            record.session_id,
                            data_dir_raw.display()
                        ),
                    )
                    .with_session(&record.session_id)
                    .with_path(data_dir_raw.display().to_string()),
                );
                continue;
            }
        };
        let disk_index;
        let index_ref: &ProjectIndex = if record.session_id == connected_session_id {
            match connected_index_snapshot {
                Some(index) => index,
                None => {
                    let index_path = data_dir_canonical.join("project_index.json");
                    match read_project_index_strict(&index_path, &record.session_id) {
                        Ok(index) => {
                            disk_index = index;
                            &disk_index
                        }
                        Err(blocker) => {
                            marks.blockers.push(blocker);
                            continue;
                        }
                    }
                }
            }
        } else {
            let index_path = data_dir_canonical.join("project_index.json");
            match read_project_index_strict(&index_path, &record.session_id) {
                Ok(index) => {
                    disk_index = index;
                    &disk_index
                }
                Err(blocker) => {
                    marks.blockers.push(blocker);
                    continue;
                }
            }
        };
        extract_index_marks(
            index_ref,
            &data_dir_canonical,
            &record.session_id,
            &mut marks,
        );
    }
    marks.orphan_session_dirs = collect_orphan_session_dirs(catalog_root, &catalog_ids);
    marks
}

// ---------------------------------------------------------------------------
// Candidate discovery, dry-run, and apply GC
// ---------------------------------------------------------------------------

/// One sweepable file in a shared content store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MaintenanceCandidate {
    pub store: String,
    pub name: String,
    pub path: String,
    pub identity: String,
    pub size_bytes: u64,
    pub modified_at_ms: u64,
    pub nlink: u64,
}

/// A candidate that was skipped or a non-candidate entry that was ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MaintenanceSkippedEntry {
    pub path: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Per-file quarantine rename outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MaintenanceRenameResult {
    pub original_path: String,
    pub quarantine_path: String,
    pub ok: bool,
    pub rolled_back: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// JSON report for catalog-wide maintenance dry-run/apply.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogMaintenanceReport {
    pub dry_run: bool,
    pub applied: bool,
    pub catalog_root: String,
    pub blockers: Vec<MaintenanceBlocker>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason_code: Option<String>,
    pub media_marks: Vec<String>,
    pub dot_marks: Vec<String>,
    pub candidates: Vec<MaintenanceCandidate>,
    pub skipped: Vec<MaintenanceSkippedEntry>,
    pub ignored_entries: Vec<MaintenanceSkippedEntry>,
    pub swept: Vec<String>,
    pub renames: Vec<MaintenanceRenameResult>,
    pub errors: Vec<String>,
    pub orphan_session_dirs: Vec<String>,
    pub leftover_gc_trash_dirs: Vec<String>,
    pub recovered_trash_dirs: Vec<String>,
    pub purge_trash_dirs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarantine_dir: Option<String>,
    pub model_store_excluded: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct CandidateFile {
    store: String,
    name: String,
    path: PathBuf,
    identity: String,
    size_bytes: u64,
    modified_at_ms: u64,
    nlink: u64,
}

impl CandidateFile {
    fn to_report(&self) -> MaintenanceCandidate {
        MaintenanceCandidate {
            store: self.store.clone(),
            name: self.name.clone(),
            path: self.path.display().to_string(),
            identity: self.identity.clone(),
            size_bytes: self.size_bytes,
            modified_at_ms: self.modified_at_ms,
            nlink: self.nlink,
        }
    }
}

struct CandidateScan {
    candidates: Vec<CandidateFile>,
    skipped: Vec<MaintenanceSkippedEntry>,
    ignored_entries: Vec<MaintenanceSkippedEntry>,
    blockers: Vec<MaintenanceBlocker>,
}

fn metadata_nlink(meta: &fs::Metadata) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.nlink()
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        1
    }
}

fn inspect_store_dir(dir: &Path, store: &str, blockers: &mut Vec<MaintenanceBlocker>) -> bool {
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            blockers.push(
                MaintenanceBlocker::new(
                    "store_unreadable",
                    format!("failed to inspect {store} directory {}: {e}", dir.display()),
                )
                .with_path(dir.display().to_string()),
            );
            false
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            blockers.push(
                MaintenanceBlocker::new(
                    "store_dir_symlink",
                    format!("refusing symlinked {store} directory {}", dir.display()),
                )
                .with_path(dir.display().to_string()),
            );
            false
        }
        Ok(meta) if !meta.is_dir() => {
            blockers.push(
                MaintenanceBlocker::new(
                    "store_dir_not_directory",
                    format!("{store} path is not a directory: {}", dir.display()),
                )
                .with_path(dir.display().to_string()),
            );
            false
        }
        Ok(_) => true,
    }
}

fn scan_candidates(
    catalog_root: &Path,
    media_marks: &BTreeSet<String>,
    dot_marks: &BTreeSet<String>,
    advisory_started_at: SystemTime,
) -> CandidateScan {
    let mut scan = CandidateScan {
        candidates: Vec::new(),
        skipped: Vec::new(),
        ignored_entries: Vec::new(),
        blockers: Vec::new(),
    };

    let consider_entry =
        |store: &str,
         path: PathBuf,
         name: String,
         identity: String,
         meta: fs::Metadata,
         scan: &mut CandidateScan| {
            let modified = meta.modified().ok();
            let nlink = metadata_nlink(&meta);
            let modified_at_ms = modified.map(system_time_ms).unwrap_or(0);
            if nlink > 1 {
                scan.skipped.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "hardlink_nlink_gt_1".to_string(),
                    detail: Some(format!("nlink={nlink}")),
                });
                return;
            }
            match modified {
                Some(time) if time >= advisory_started_at => {
                    scan.skipped.push(MaintenanceSkippedEntry {
                        path: path.display().to_string(),
                        reason: "modified_at_or_after_advisory_start".to_string(),
                        detail: Some(format!("modified_at_ms={modified_at_ms}")),
                    });
                    return;
                }
                None => {
                    scan.skipped.push(MaintenanceSkippedEntry {
                        path: path.display().to_string(),
                        reason: "mtime_unavailable".to_string(),
                        detail: None,
                    });
                    return;
                }
                Some(_) => {}
            }
            scan.candidates.push(CandidateFile {
                store: store.to_string(),
                name,
                path,
                identity,
                size_bytes: meta.len(),
                modified_at_ms,
                nlink,
            });
        };

    // Media blobs: only lowercase 64-hex regular files directly in media_blobs/.
    let media_dir = crate::media_store::media_blobs_dir(catalog_root);
    if inspect_store_dir(&media_dir, "media_blobs", &mut scan.blockers)
        && let Ok(reader) = fs::read_dir(&media_dir)
    {
        for entry in reader.flatten() {
            let path = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "unsafe_non_utf8_name".to_string(),
                    detail: None,
                });
                continue;
            };
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) => {
                    scan.ignored_entries.push(MaintenanceSkippedEntry {
                        path: path.display().to_string(),
                        reason: "metadata_error".to_string(),
                        detail: Some(e.to_string()),
                    });
                    continue;
                }
            };
            if meta.file_type().is_symlink() {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "symlink_refused".to_string(),
                    detail: None,
                });
                continue;
            }
            if meta.is_dir() {
                continue;
            }
            if !meta.is_file() {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "not_regular_file".to_string(),
                    detail: None,
                });
                continue;
            }
            if !is_lowercase_hex64(&name) {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "unsafe_mark_name".to_string(),
                    detail: None,
                });
                continue;
            }
            if media_marks.contains(&name) {
                continue;
            }
            let identity = name.clone();
            consider_entry(
                "media_blobs",
                path,
                name,
                identity,
                meta,
                &mut scan,
            );
        }
    } else if !media_dir.exists() {
        // missing store directory is simply empty
    } else if let Err(e) = fs::read_dir(&media_dir) {
        scan.blockers.push(
            MaintenanceBlocker::new(
                "store_unreadable",
                format!("failed to read media_blobs directory {}: {e}", media_dir.display()),
            )
            .with_path(media_dir.display().to_string()),
        );
    }

    // Dot cache: only lowercase 64-hex `.json` regular files directly in dot_cache/.
    let dot_dir = crate::dot_cache::dot_cache_dir(catalog_root);
    if inspect_store_dir(&dot_dir, "dot_cache", &mut scan.blockers)
        && let Ok(reader) = fs::read_dir(&dot_dir)
    {
        for entry in reader.flatten() {
            let path = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "unsafe_non_utf8_name".to_string(),
                    detail: None,
                });
                continue;
            };
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) => {
                    scan.ignored_entries.push(MaintenanceSkippedEntry {
                        path: path.display().to_string(),
                        reason: "metadata_error".to_string(),
                        detail: Some(e.to_string()),
                    });
                    continue;
                }
            };
            if meta.file_type().is_symlink() {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "symlink_refused".to_string(),
                    detail: None,
                });
                continue;
            }
            if meta.is_dir() {
                continue;
            }
            if !meta.is_file() {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "not_regular_file".to_string(),
                    detail: None,
                });
                continue;
            }
            let Some(stem) = name.strip_suffix(".json") else {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "unsafe_mark_name".to_string(),
                    detail: None,
                });
                continue;
            };
            if !is_lowercase_hex64(stem) {
                scan.ignored_entries.push(MaintenanceSkippedEntry {
                    path: path.display().to_string(),
                    reason: "unsafe_mark_name".to_string(),
                    detail: None,
                });
                continue;
            }
            if dot_marks.contains(stem) {
                continue;
            }
            let identity = stem.to_string();
            consider_entry("dot_cache", path, name, identity, meta, &mut scan);
        }
    } else if !dot_dir.exists() {
        // missing store directory is simply empty
    } else if let Err(e) = fs::read_dir(&dot_dir) {
        scan.blockers.push(
            MaintenanceBlocker::new(
                "store_unreadable",
                format!("failed to read dot_cache directory {}: {e}", dot_dir.display()),
            )
            .with_path(dot_dir.display().to_string()),
        );
    }

    scan.candidates.sort_by(|a, b| {
        a.store
            .cmp(&b.store)
            .then_with(|| a.path.cmp(&b.path))
    });
    scan.skipped.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.reason.cmp(&b.reason)));
    scan.ignored_entries
        .sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.reason.cmp(&b.reason)));
    scan
}

fn list_trash_dirs(catalog_root: &Path, prefix: &str) -> Vec<String> {
    let trash_root = catalog_root.join(MAINTENANCE_TRASH_DIR_NAME);
    let Ok(meta) = fs::symlink_metadata(&trash_root) else {
        return Vec::new();
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Vec::new();
    }
    let Ok(reader) = fs::read_dir(&trash_root) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    for entry in reader.flatten() {
        let path = entry.path();
        let Ok(entry_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !entry_meta.is_dir() || entry_meta.file_type().is_symlink() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) {
            dirs.push(path.display().to_string());
        }
    }
    dirs.sort();
    dirs
}

fn recover_gc_trash_dirs(
    catalog_root: &Path,
    errors: &mut Vec<String>,
) -> Result<Vec<String>, String> {
    let trash_root = catalog_root.join(MAINTENANCE_TRASH_DIR_NAME);
    match fs::symlink_metadata(&trash_root) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(format!(
                "failed to inspect maintenance trash root {}: {e}",
                trash_root.display()
            ));
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "refusing maintenance trash root that is a symlink: {}",
                trash_root.display()
            ));
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(format!(
                "maintenance trash path is not a directory: {}",
                trash_root.display()
            ));
        }
        Ok(_) => {}
    }
    let reader = fs::read_dir(&trash_root).map_err(|e| {
        format!(
            "failed to read maintenance trash root {}: {e}",
            trash_root.display()
        )
    })?;
    let mut recovered = Vec::new();
    for entry in reader.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_dir() || meta.file_type().is_symlink() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("gc-") {
            // purge-* and unknown entries are never auto-deleted.
            continue;
        }
        match fs::remove_dir_all(&path) {
            Ok(()) => recovered.push(path.display().to_string()),
            Err(e) => errors.push(format!(
                "failed to recover leftover GC trash directory {}: {e}",
                path.display()
            )),
        }
    }
    recovered.sort();
    Ok(recovered)
}

fn base_catalog_report(
    dry_run: bool,
    catalog_root: &Path,
    marks: &CatalogMarks,
) -> CatalogMaintenanceReport {
    CatalogMaintenanceReport {
        dry_run,
        applied: false,
        catalog_root: catalog_root.display().to_string(),
        blockers: marks.blockers.clone(),
        reason_code: None,
        media_marks: marks.media_sha256.iter().cloned().collect(),
        dot_marks: marks.dot_fingerprints.iter().cloned().collect(),
        candidates: Vec::new(),
        skipped: Vec::new(),
        ignored_entries: Vec::new(),
        swept: Vec::new(),
        renames: Vec::new(),
        errors: Vec::new(),
        orphan_session_dirs: marks.orphan_session_dirs.clone(),
        leftover_gc_trash_dirs: Vec::new(),
        recovered_trash_dirs: Vec::new(),
        purge_trash_dirs: Vec::new(),
        quarantine_dir: None,
        model_store_excluded: true,
        warnings: marks.warnings.clone(),
    }
}

fn merge_scan_into_report(report: &mut CatalogMaintenanceReport, scan: &CandidateScan) {
    report.candidates = scan.candidates.iter().map(CandidateFile::to_report).collect();
    report.skipped = scan.skipped.clone();
    report.ignored_entries = scan.ignored_entries.clone();
    report.blockers.extend(scan.blockers.clone());
}

fn quarantine_gc_candidates(
    catalog_root: &Path,
    candidates: &[CandidateFile],
    report: &mut CatalogMaintenanceReport,
) -> bool {
    if candidates.is_empty() {
        report.applied = true;
        return true;
    }
    let trash_root = catalog_root.join(MAINTENANCE_TRASH_DIR_NAME);
    match fs::symlink_metadata(&trash_root) {
        Ok(meta) if meta.file_type().is_symlink() => {
            report.errors.push(format!(
                "refusing maintenance trash root that is a symlink: {}",
                trash_root.display()
            ));
            return false;
        }
        Ok(meta) if !meta.is_dir() => {
            report.errors.push(format!(
                "maintenance trash path is not a directory: {}",
                trash_root.display()
            ));
            return false;
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Err(e) = fs::create_dir_all(&trash_root) {
                report.errors.push(format!(
                    "failed to create maintenance trash root {}: {e}",
                    trash_root.display()
                ));
                return false;
            }
        }
        Err(e) => {
            report.errors.push(format!(
                "failed to inspect maintenance trash root {}: {e}",
                trash_root.display()
            ));
            return false;
        }
    }
    let base_name = format!("gc-{}-{}", now_epoch_ms(), std::process::id());
    let mut quarantine_dir = None;
    for attempt in 0..100u32 {
        let name = if attempt == 0 {
            base_name.clone()
        } else {
            format!("{base_name}-{attempt}")
        };
        let path = trash_root.join(name);
        match fs::create_dir(&path) {
            Ok(()) => {
                quarantine_dir = Some(path);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                report.errors.push(format!(
                    "failed to create GC quarantine directory {}: {e}",
                    path.display()
                ));
                return false;
            }
        }
    }
    let Some(quarantine_dir) = quarantine_dir else {
        report
            .errors
            .push("failed to allocate a unique GC quarantine directory".to_string());
        return false;
    };

    let mut results: Vec<MaintenanceRenameResult> = Vec::new();
    let mut moved: Vec<(usize, PathBuf, PathBuf)> = Vec::new();
    let mut failure: Option<String> = None;
    for candidate in candidates {
        let destination = quarantine_dir.join(&candidate.name);
        match fs::rename(&candidate.path, &destination) {
            Ok(()) => {
                let index = results.len();
                results.push(MaintenanceRenameResult {
                    original_path: candidate.path.display().to_string(),
                    quarantine_path: destination.display().to_string(),
                    ok: true,
                    rolled_back: false,
                    error: None,
                });
                moved.push((index, candidate.path.clone(), destination));
            }
            Err(e) => {
                let message = format!(
                    "rename {} -> {}: {e}",
                    candidate.path.display(),
                    destination.display()
                );
                results.push(MaintenanceRenameResult {
                    original_path: candidate.path.display().to_string(),
                    quarantine_path: destination.display().to_string(),
                    ok: false,
                    rolled_back: false,
                    error: Some(message.clone()),
                });
                failure = Some(message);
                break;
            }
        }
    }
    if let Some(message) = failure {
        report
            .errors
            .push(format!("GC quarantine failed; rolling back: {message}"));
        for (result_index, original, destination) in moved.into_iter().rev() {
            match fs::rename(&destination, &original) {
                Ok(()) => {
                    if let Some(result) = results.get_mut(result_index) {
                        result.rolled_back = true;
                    }
                }
                Err(e) => {
                    let rollback_error = format!(
                        "rollback failed: {} -> {}: {e}",
                        destination.display(),
                        original.display()
                    );
                    if let Some(result) = results.get_mut(result_index) {
                        result.error = Some(match result.error.take() {
                            Some(existing) => format!("{existing}; {rollback_error}"),
                            None => rollback_error.clone(),
                        });
                    }
                    report.errors.push(rollback_error);
                }
            }
        }
        let _ = fs::remove_dir(&quarantine_dir);
        if quarantine_dir.exists() {
            report.quarantine_dir = Some(quarantine_dir.display().to_string());
        }
        report.renames = results;
        report.applied = false;
        report.swept.clear();
        return false;
    }

    report.renames = results;
    report.swept = candidates
        .iter()
        .map(|candidate| candidate.path.display().to_string())
        .collect();
    report.quarantine_dir = Some(quarantine_dir.display().to_string());
    match fs::remove_dir_all(&quarantine_dir) {
        Ok(()) => {
            report.quarantine_dir = None;
        }
        Err(e) => {
            report.errors.push(format!(
                "failed to delete GC quarantine directory {} after sweep: {e}",
                quarantine_dir.display()
            ));
        }
    }
    report.applied = true;
    true
}

/// Dry-run catalog-wide GC. Read-only: deletes nothing, creates no lock or
/// trash directory, and reports blockers plus would-be candidates.
pub(crate) fn run_catalog_maintenance_dry_run(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index: &ProjectIndex,
) -> CatalogMaintenanceReport {
    let advisory_started_at = SystemTime::now();
    let marks = collect_catalog_marks(catalog_root, connected_session_id, connected_index);
    let scan = scan_candidates(
        catalog_root,
        &marks.media_sha256,
        &marks.dot_fingerprints,
        advisory_started_at,
    );
    let mut report = base_catalog_report(true, catalog_root, &marks);
    merge_scan_into_report(&mut report, &scan);
    report.leftover_gc_trash_dirs = list_trash_dirs(catalog_root, "gc-");
    report.purge_trash_dirs = list_trash_dirs(catalog_root, "purge-");
    report
}

/// Applies catalog-wide GC with a two-pass mark collection: an advisory pass
/// outside the exclusive lock, then a re-read + union of fresh marks inside the
/// lock. Aborts with reason `catalog_changed_retry` if the session set changed.
pub(crate) fn run_catalog_maintenance_apply(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index: &ProjectIndex,
    cancel_check: &dyn Fn() -> bool,
) -> CatalogMaintenanceReport {
    run_catalog_maintenance_apply_inner(
        catalog_root,
        connected_session_id,
        connected_index,
        cancel_check,
        &|| {},
    )
}

/// Test-only wrapper that runs a hook after the advisory pass and immediately
/// before exclusive lock acquisition (simulating a cooperating writer saving
/// its index right before releasing its shared maintenance guard).
#[cfg(test)]
fn run_catalog_maintenance_apply_with_between_pass_hook(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index: &ProjectIndex,
    cancel_check: &dyn Fn() -> bool,
    between_pass_hook: &dyn Fn(),
) -> CatalogMaintenanceReport {
    run_catalog_maintenance_apply_inner(
        catalog_root,
        connected_session_id,
        connected_index,
        cancel_check,
        between_pass_hook,
    )
}

fn run_catalog_maintenance_apply_inner(
    catalog_root: &Path,
    connected_session_id: &str,
    connected_index: &ProjectIndex,
    cancel_check: &dyn Fn() -> bool,
    between_pass_hook: &dyn Fn(),
) -> CatalogMaintenanceReport {
    let advisory_started_at = SystemTime::now();
    let advisory_marks = collect_catalog_marks(catalog_root, connected_session_id, connected_index);
    let advisory_scan = scan_candidates(
        catalog_root,
        &advisory_marks.media_sha256,
        &advisory_marks.dot_fingerprints,
        advisory_started_at,
    );
    let mut report = base_catalog_report(false, catalog_root, &advisory_marks);
    merge_scan_into_report(&mut report, &advisory_scan);
    report.leftover_gc_trash_dirs = list_trash_dirs(catalog_root, "gc-");
    report.purge_trash_dirs = list_trash_dirs(catalog_root, "purge-");
    if !report.blockers.is_empty() {
        report.applied = false;
        return report;
    }
    between_pass_hook();
    let _maintenance_guard = match try_acquire_catalog_maintenance_lock(
        catalog_root,
        "catalog_maintenance_apply",
        MAINTENANCE_LOCK_TIMEOUT,
        cancel_check,
    ) {
        Ok(guard) => guard,
        Err(err) => {
            report.reason_code = Some(match err {
                CatalogMaintenanceLockError::TimedOut(_)
                | CatalogMaintenanceLockError::Cancelled(_) => {
                    "catalog_maintenance_busy".to_string()
                }
                CatalogMaintenanceLockError::Io(_) => "maintenance_lock_failed".to_string(),
            });
            report.errors.push(err.to_string());
            report.applied = false;
            return report;
        }
    };

    match recover_gc_trash_dirs(catalog_root, &mut report.errors) {
        Ok(recovered) => {
            report.recovered_trash_dirs = recovered;
            report.leftover_gc_trash_dirs = list_trash_dirs(catalog_root, "gc-");
        }
        Err(error) => {
            report.errors.push(error);
            report.applied = false;
            return report;
        }
    }

    // Inside the exclusive lock, always re-read the connected session's index
    // strictly from disk (fresh catalog record) instead of trusting the
    // pre-lock in-memory snapshot.
    let fresh_marks = collect_catalog_marks_internal(catalog_root, connected_session_id, None);
    if !fresh_marks.blockers.is_empty() {
        report.blockers.extend(fresh_marks.blockers.clone());
        report.applied = false;
        return report;
    }
    if advisory_marks.session_signatures != fresh_marks.session_signatures {
        report.reason_code = Some("catalog_changed_retry".to_string());
        report.blockers.push(MaintenanceBlocker::new(
            "catalog_changed",
            "session catalog changed between advisory mark pass and exclusive sweep; retry maintenance",
        ));
        report.applied = false;
        return report;
    }

    let mut media_union = advisory_marks.media_sha256.clone();
    media_union.extend(fresh_marks.media_sha256.iter().cloned());
    let mut dot_union = advisory_marks.dot_fingerprints.clone();
    dot_union.extend(fresh_marks.dot_fingerprints.iter().cloned());
    report.media_marks = media_union.iter().cloned().collect();
    report.dot_marks = dot_union.iter().cloned().collect();
    report.orphan_session_dirs = fresh_marks.orphan_session_dirs.clone();
    report.warnings = fresh_marks.warnings.clone();

    let fresh_scan = scan_candidates(catalog_root, &media_union, &dot_union, advisory_started_at);
    report.candidates = fresh_scan
        .candidates
        .iter()
        .map(CandidateFile::to_report)
        .collect();
    report.skipped = fresh_scan.skipped.clone();
    report.ignored_entries = fresh_scan.ignored_entries.clone();
    if !fresh_scan.blockers.is_empty() {
        report.blockers.extend(fresh_scan.blockers.clone());
        report.applied = false;
        return report;
    }

    quarantine_gc_candidates(catalog_root, &fresh_scan.candidates, &mut report);
    report
}

// ---------------------------------------------------------------------------
// Guarded session purge
// ---------------------------------------------------------------------------

/// JSON report for session purge dry-run/apply.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SessionPurgeReport {
    pub dry_run: bool,
    pub purged: bool,
    pub applied: bool,
    pub session_id: String,
    pub title: String,
    pub data_dir: String,
    pub canonical_data_dir: String,
    pub data_dir_outside_catalog: bool,
    pub target_dir_exists: bool,
    pub record_only: bool,
    pub test_split_locked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_lock_fingerprint: Option<String>,
    pub blockers: Vec<MaintenanceBlocker>,
    pub errors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarantine_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_path: Option<String>,
    pub catalog_record_removed: bool,
    pub purge_trash_dirs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_record: Option<TrainingSessionRecord>,
}

struct PurgeIndexAnalysis {
    test_split_locked: bool,
    test_lock_fingerprint: Option<String>,
    contained_external_media: Vec<String>,
}

fn purge_unreadable_index_error(
    session_id: &str,
    data_dir: &Path,
    message: impl Into<String>,
) -> SessionGuardError {
    let message = message.into();
    SessionGuardError::new(
        "purge_unreadable_index",
        format!("Refusing to purge session {session_id}: {message}"),
    )
    .with_details(serde_json::json!({
        "session_id": session_id,
        "data_dir": data_dir.display().to_string(),
        "index_path": data_dir.join("project_index.json").display().to_string()
    }))
}

fn session_engine_running_error(
    target: &ValidatedPurgeTarget,
    server: &crate::autostart::ServerRecord,
) -> SessionGuardError {
    let session_id = &target.record.session_id;
    SessionGuardError::new(
        "session_engine_running",
        format!(
            "Cannot purge session {session_id}: its engine process (pid {}) is still running. Stop that session engine, then retry.",
            server.pid
        ),
    )
    .with_details(serde_json::json!({
        "session_id": session_id,
        "target_engine_pid": server.pid,
        "target_engine_url": server.url,
        "data_dir": target.canonical_data_dir.display().to_string(),
    }))
    .with_suggested_tools(vec![
        crate::sessions::SessionSuggestedTool::new("training_sessions_list", None),
        crate::sessions::SessionSuggestedTool::new("jobs_list", None),
    ])
}

fn contained_external_media_error(
    session_id: &str,
    data_dir: &Path,
    paths: &[String],
) -> SessionGuardError {
    SessionGuardError::new(
        "contained_external_media",
        format!(
            "Refusing to purge session {session_id}: {} external reference file(s) resolve inside the session data_dir and would be destroyed",
            paths.len()
        ),
    )
    .with_details(serde_json::json!({
        "session_id": session_id,
        "data_dir": data_dir.display().to_string(),
        "paths": paths,
        "contained_external_media": paths
    }))
    .with_suggested_tools(vec![crate::sessions::SessionSuggestedTool::new(
        "training_sessions_list",
        None,
    )])
}

fn analyze_purge_index(
    target: &ValidatedPurgeTarget,
) -> Result<PurgeIndexAnalysis, SessionGuardError> {
    if !target.target_dir_exists {
        return Ok(PurgeIndexAnalysis {
            test_split_locked: false,
            test_lock_fingerprint: None,
            contained_external_media: Vec::new(),
        });
    }
    let index_path = target.canonical_data_dir.join("project_index.json");
    if !index_path.exists() {
        return Err(purge_unreadable_index_error(
            &target.record.session_id,
            &target.canonical_data_dir,
            "project_index.json is missing; cannot verify external references safely",
        ));
    }
    if !index_path.is_file() {
        return Err(purge_unreadable_index_error(
            &target.record.session_id,
            &target.canonical_data_dir,
            "project_index.json is not a regular file",
        ));
    }
    let text = fs::read_to_string(&index_path).map_err(|e| {
        purge_unreadable_index_error(
            &target.record.session_id,
            &target.canonical_data_dir,
            format!("failed to read project_index.json: {e}"),
        )
    })?;
    let index: ProjectIndex = serde_json::from_str(&text).map_err(|e| {
        purge_unreadable_index_error(
            &target.record.session_id,
            &target.canonical_data_dir,
            format!("failed to parse project_index.json: {e}"),
        )
    })?;
    let fingerprint = crate::routes::compute_test_lock_fingerprint(&index);
    let mut contained = Vec::new();
    let target_canonical = &target.canonical_data_dir;
    for local_path in index
        .videos
        .iter()
        .filter(|video| video.storage_origin == StorageOrigin::ExternalReference)
        .map(|video| video.local_path.as_str())
        .chain(
            index
                .testing_videos
                .iter()
                .filter(|video| video.storage_origin == StorageOrigin::ExternalReference)
                .map(|video| video.local_path.as_str()),
        )
    {
        let raw = local_path.trim();
        if raw.is_empty() {
            continue;
        }
        let path = Path::new(raw);
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            target_canonical.join(path)
        };
        if let Ok(resolved) = crate::sessions::canonicalize_path_allow_missing(&absolute)
            && resolved.starts_with(target_canonical)
        {
            contained.push(resolved.display().to_string());
        }
    }
    contained.sort();
    contained.dedup();
    Ok(PurgeIndexAnalysis {
        test_split_locked: index.test_split_locked,
        test_lock_fingerprint: Some(fingerprint),
        contained_external_media: contained,
    })
}

fn purge_report_base(
    target: &ValidatedPurgeTarget,
    analysis: &PurgeIndexAnalysis,
    purge_trash_dirs: Vec<String>,
    dry_run: bool,
) -> SessionPurgeReport {
    SessionPurgeReport {
        dry_run,
        purged: false,
        applied: false,
        session_id: target.record.session_id.clone(),
        title: target.record.title.clone(),
        data_dir: target.record.data_dir.clone(),
        canonical_data_dir: target.canonical_data_dir.display().to_string(),
        data_dir_outside_catalog: target.data_dir_outside_catalog,
        target_dir_exists: target.target_dir_exists,
        record_only: !target.target_dir_exists,
        test_split_locked: analysis.test_split_locked,
        test_lock_fingerprint: analysis.test_lock_fingerprint.clone(),
        blockers: Vec::new(),
        errors: Vec::new(),
        reason_code: None,
        quarantine_path: None,
        residue_path: None,
        catalog_record_removed: false,
        purge_trash_dirs,
        previous_record: None,
    }
}

fn unreadable_index_dry_run_report(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
    error: &SessionGuardError,
) -> Result<SessionPurgeReport, SessionGuardError> {
    let target = validate_session_purge_target(catalog_root, session_id, connected_session_id)?;
    let index_path = target
        .canonical_data_dir
        .join("project_index.json")
        .display()
        .to_string();
    let analysis = PurgeIndexAnalysis {
        test_split_locked: false,
        test_lock_fingerprint: None,
        contained_external_media: Vec::new(),
    };
    let mut report = purge_report_base(
        &target,
        &analysis,
        list_trash_dirs(catalog_root, "purge-"),
        true,
    );
    report.blockers.push(
        MaintenanceBlocker::new("purge_unreadable_index", error.error.clone())
            .with_session(session_id)
            .with_path(index_path),
    );
    report.reason_code = Some("purge_unreadable_index".to_string());
    Ok(report)
}

/// Dry-run of a guarded session purge. Pure read-only: no lock file, trash,
/// catalog mutation, or directory deletion is performed. Static safety
/// refusals and contained external media return `SessionGuardError`; an
/// unreadable session index is exposed as a report blocker for dry-run and
/// refused by [`execute_purge`].
pub(crate) fn purge_dry_run(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
) -> Result<SessionPurgeReport, SessionGuardError> {
    let target = validate_session_purge_target(catalog_root, session_id, connected_session_id)?;
    let analysis = match analyze_purge_index(&target) {
        Ok(analysis) => analysis,
        Err(err) if err.reason_code == "purge_unreadable_index" => {
            return unreadable_index_dry_run_report(
                catalog_root,
                session_id,
                connected_session_id,
                &err,
            );
        }
        Err(err) => return Err(err),
    };
    if !analysis.contained_external_media.is_empty() {
        return Err(contained_external_media_error(
            session_id,
            &target.canonical_data_dir,
            &analysis.contained_external_media,
        ));
    }
    Ok(purge_report_base(
        &target,
        &analysis,
        list_trash_dirs(catalog_root, "purge-"),
        true,
    ))
}

fn unique_sibling_quarantine_path(target_dir: &Path, session_id: &str) -> Option<PathBuf> {
    let parent = target_dir.parent()?;
    let timestamp = now_epoch_ms();
    for attempt in 0..100u32 {
        let name = if attempt == 0 {
            format!(".motions_trash_{session_id}_{timestamp}")
        } else {
            format!(".motions_trash_{session_id}_{timestamp}_{attempt}")
        };
        let candidate = parent.join(name);
        if fs::symlink_metadata(&candidate).is_err() {
            return Some(candidate);
        }
    }
    None
}

fn quarantine_session_dir(
    catalog_root: &Path,
    target: &ValidatedPurgeTarget,
    session_id: &str,
) -> Result<PathBuf, Vec<String>> {
    let mut errors = Vec::new();
    let trash_root = catalog_root.join(MAINTENANCE_TRASH_DIR_NAME);
    let primary_ready = match fs::symlink_metadata(&trash_root) {
        Ok(meta) if meta.file_type().is_symlink() => {
            errors.push(format!(
                "maintenance trash root is a symlink: {}",
                trash_root.display()
            ));
            false
        }
        Ok(meta) if !meta.is_dir() => {
            errors.push(format!(
                "maintenance trash path is not a directory: {}",
                trash_root.display()
            ));
            false
        }
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            match fs::create_dir_all(&trash_root) {
                Ok(()) => true,
                Err(e) => {
                    errors.push(format!(
                        "failed to create maintenance trash root {}: {e}",
                        trash_root.display()
                    ));
                    false
                }
            }
        }
        Err(e) => {
            errors.push(format!(
                "failed to inspect maintenance trash root {}: {e}",
                trash_root.display()
            ));
            false
        }
    };
    if primary_ready {
        let base_name = format!(
            "purge-{}-{}-{}",
            session_id,
            now_epoch_ms(),
            std::process::id()
        );
        for attempt in 0..100u32 {
            let name = if attempt == 0 {
                base_name.clone()
            } else {
                format!("{base_name}-{attempt}")
            };
            let quarantine_path = trash_root.join(name);
            if fs::symlink_metadata(&quarantine_path).is_ok() {
                continue;
            }
            match fs::rename(&target.canonical_data_dir, &quarantine_path) {
                Ok(()) => return Ok(quarantine_path),
                Err(primary_error) => {
                    errors.push(format!(
                        "primary quarantine rename failed ({} -> {}): {primary_error}",
                        target.canonical_data_dir.display(),
                        quarantine_path.display()
                    ));
                    break;
                }
            }
        }
    }
    // Cross-device / primary failure fallback: atomic rename to a unique sibling.
    if let Some(sibling) = unique_sibling_quarantine_path(&target.canonical_data_dir, session_id) {
        match fs::rename(&target.canonical_data_dir, &sibling) {
            Ok(()) => return Ok(sibling),
            Err(sibling_error) => {
                errors.push(format!(
                    "sibling quarantine rename failed ({} -> {}): {sibling_error}",
                    target.canonical_data_dir.display(),
                    sibling.display()
                ));
            }
        }
    } else {
        errors.push(format!(
            "could not allocate a sibling quarantine path next to {}",
            target.canonical_data_dir.display()
        ));
    }
    Err(errors)
}

fn execute_purge_inner<F>(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
    purge_confirm: &str,
    cancel_check: &dyn Fn() -> bool,
    remove_record: &F,
) -> Result<SessionPurgeReport, SessionGuardError>
where
    F: Fn(&Path, &str) -> Result<TrainingSessionRecord, SessionGuardError>,
{
    execute_purge_with_hook_inner(
        catalog_root,
        session_id,
        connected_session_id,
        purge_confirm,
        cancel_check,
        remove_record,
        &|| {},
    )
}

fn execute_purge_with_hook_inner<F>(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
    purge_confirm: &str,
    cancel_check: &dyn Fn() -> bool,
    remove_record: &F,
    after_exclusive_lock_hook: &dyn Fn(),
) -> Result<SessionPurgeReport, SessionGuardError>
where
    F: Fn(&Path, &str) -> Result<TrainingSessionRecord, SessionGuardError>,
{
    if purge_confirm != session_id {
        return Err(SessionGuardError::new(
            "purge_confirmation_mismatch",
            format!("Apply purge requires purge_confirm to exactly match session id {session_id}"),
        )
        .with_details(serde_json::json!({
            "session_id": session_id,
            "purge_confirm": purge_confirm
        }))
        .with_suggested_tools(vec![crate::sessions::SessionSuggestedTool::new(
            "training_sessions_update",
            Some(serde_json::json!({"session_id": session_id, "purge": "apply", "purge_confirm": session_id})),
        )]));
    }

    // Pre-flight validation before creating a lock file; revalidated inside lock.
    let pre_target = validate_session_purge_target(catalog_root, session_id, connected_session_id)?;
    let pre_analysis = analyze_purge_index(&pre_target)?;
    if !pre_analysis.contained_external_media.is_empty() {
        return Err(contained_external_media_error(
            session_id,
            &pre_target.canonical_data_dir,
            &pre_analysis.contained_external_media,
        ));
    }

    let _maintenance_guard = acquire_catalog_maintenance_exclusive_lock(
        catalog_root,
        "session_purge",
        MAINTENANCE_LOCK_TIMEOUT,
        cancel_check,
    )
    .map_err(|err| {
        SessionGuardError::new(
            "catalog_maintenance_busy",
            format!("Cannot purge session {session_id}: {err}"),
        )
        .with_details(serde_json::json!({
            "session_id": session_id,
            "error": err.to_string()
        }))
        .with_suggested_tools(vec![
            crate::sessions::SessionSuggestedTool::new(
                "training_sessions_list",
                None,
            ),
            crate::sessions::SessionSuggestedTool::new("jobs_list", None),
        ])
    })?;

    after_exclusive_lock_hook();

    // Re-read catalog and revalidate under the exclusive lock.
    let target = validate_session_purge_target(catalog_root, session_id, connected_session_id)?;
    if let Some(server) =
        crate::autostart::read_server_record(Path::new(&target.record.data_dir))
        && crate::routes::session_pid_alive(server.pid)
    {
        return Err(session_engine_running_error(&target, &server));
    }
    let analysis = analyze_purge_index(&target)?;
    if !analysis.contained_external_media.is_empty() {
        return Err(contained_external_media_error(
            session_id,
            &target.canonical_data_dir,
            &analysis.contained_external_media,
        ));
    }
    let mut report = purge_report_base(
        &target,
        &analysis,
        list_trash_dirs(catalog_root, "purge-"),
        false,
    );

    let mut quarantine_path: Option<PathBuf> = None;
    if target.target_dir_exists {
        match quarantine_session_dir(catalog_root, &target, session_id) {
            Ok(path) => {
                report.quarantine_path = Some(path.display().to_string());
                quarantine_path = Some(path);
            }
            Err(errors) => {
                report.errors.extend(errors);
                report.reason_code = Some("purge_quarantine_failed".to_string());
                report.applied = false;
                report.purged = false;
                return Ok(report);
            }
        }
    }

    match remove_record(catalog_root, session_id) {
        Ok(previous) => {
            report.previous_record = Some(previous);
            report.catalog_record_removed = true;
        }
        Err(err) => {
            report.errors.push(format!(
                "failed to remove catalog record for {session_id}: {}",
                err.error
            ));
            report.reason_code = Some(err.reason_code.clone());
            if let Some(quarantine) = quarantine_path.as_ref() {
                match fs::rename(quarantine, &target.canonical_data_dir) {
                    Ok(()) => {
                        report.quarantine_path = None;
                    }
                    Err(rollback_error) => {
                        report.residue_path = Some(quarantine.display().to_string());
                        report.errors.push(format!(
                            "purge rollback failed: could not restore {} -> {}: {rollback_error}",
                            quarantine.display(),
                            target.canonical_data_dir.display()
                        ));
                    }
                }
            }
            report.applied = false;
            report.purged = false;
            return Ok(report);
        }
    }

    // Catalog record is gone: only now delete quarantined session data.
    if let Some(quarantine) = quarantine_path {
        match fs::remove_dir_all(&quarantine) {
            Ok(()) => {}
            Err(e) => {
                report.residue_path = Some(quarantine.display().to_string());
                report.errors.push(format!(
                    "purged catalog record, but failed to delete quarantined session data {}: {e}",
                    quarantine.display()
                ));
            }
        }
    }
    report.purged = true;
    report.applied = true;
    Ok(report)
}

/// Executes a guarded session purge under the exclusive maintenance lock.
///
/// Caller checks connected active jobs and connected/target engine liveness
/// before calling. Quarantines the session directory atomically, removes the
/// catalog record, rolls the directory back if catalog saving fails, and only
/// deletes quarantined data after the catalog save succeeds.
pub(crate) fn execute_purge(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
    purge_confirm: &str,
    cancel_check: &dyn Fn() -> bool,
) -> Result<SessionPurgeReport, SessionGuardError> {
    execute_purge_inner(
        catalog_root,
        session_id,
        connected_session_id,
        purge_confirm,
        cancel_check,
        &remove_session_record,
    )
}

/// Test-only wrapper that runs a hook immediately after acquiring the
/// exclusive maintenance lock and before the fresh liveness read.
#[cfg(test)]
fn execute_purge_with_pre_lock_hook(
    catalog_root: &Path,
    session_id: &str,
    connected_session_id: &str,
    purge_confirm: &str,
    cancel_check: &dyn Fn() -> bool,
    after_exclusive_lock_hook: &dyn Fn(),
) -> Result<SessionPurgeReport, SessionGuardError> {
    execute_purge_with_hook_inner(
        catalog_root,
        session_id,
        connected_session_id,
        purge_confirm,
        cancel_check,
        &remove_session_record,
        after_exclusive_lock_hook,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sessions::{
        SessionCatalog, TrainingSessionRecord, TrainingSessionStatus, save_catalog_atomic,
    };
    use crate::state::{StorageOrigin, TestingVideoEntry, VideoEntry};
    use motions_core::Split;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn temp_root(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "motions_maintenance_{label}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_record(id: &str, data_dir: &Path, status: TrainingSessionStatus) -> TrainingSessionRecord {
        TrainingSessionRecord {
            session_id: id.to_string(),
            title: id.to_string(),
            data_dir: data_dir.display().to_string(),
            status,
            created_at_ms: 1,
            updated_at_ms: 1,
            notes: String::new(),
            shared_models_dir: None,
        }
    }

    fn base_index(dir: &Path) -> ProjectIndex {
        ProjectIndex::default_with_paths(
            &dir.join("bundle"),
            &dir.join("benchmark_report.json"),
        )
    }

    fn write_index(dir: &Path, index: &ProjectIndex) {
        fs::create_dir_all(dir).unwrap();
        index.save_atomic(&dir.join("project_index.json")).unwrap();
    }

    fn save_catalog(root: &Path, records: Vec<TrainingSessionRecord>) {
        let catalog = SessionCatalog {
            version: 1,
            sessions: records,
            default_session_id: "session_0001".to_string(),
            last_opened_session_id: Some("session_0001".to_string()),
        };
        save_catalog_atomic(root, &catalog).unwrap();
    }

    fn write_dot_table(path: &Path, fingerprint: Option<&str>) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(
            path,
            json!({"header": {"extraction_config_fingerprint": fingerprint}}).to_string(),
        )
        .unwrap();
    }

    fn set_old_mtime(path: &Path) {
        let file = OpenOptions::new().read(true).open(path).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(120))
            .unwrap();
    }

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn video(
        id: &str,
        local_path: &Path,
        source_sha256: Option<String>,
        storage_origin: StorageOrigin,
        dot_table_path: Option<&Path>,
    ) -> VideoEntry {
        VideoEntry {
            video_id: id.to_string(),
            filename: format!("{id}.mp4"),
            local_path: local_path.display().to_string(),
            person_id: "person_1".to_string(),
            exercise_id: "squat".to_string(),
            split: Split::Train,
            is_reference: false,
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 1000,
            dot_table_path: dot_table_path.map(|p| p.display().to_string()),
            imported_at_ms: 1,
            dataset: None,
            licence: None,
            commercial_ok: None,
            camera_view: None,
            reps_proposed: false,
            tags: Vec::new(),
            source_sha256,
            storage_origin,
        }
    }

    fn testing_video(
        id: &str,
        local_path: &Path,
        source_sha256: Option<String>,
        dot_table_path: Option<&Path>,
    ) -> TestingVideoEntry {
        TestingVideoEntry {
            video_id: id.to_string(),
            filename: format!("{id}.mp4"),
            local_path: local_path.display().to_string(),
            exercise_id: "squat".to_string(),
            width: 640,
            height: 480,
            fps: 30.0,
            duration_ms: 1000,
            dot_table_path: dot_table_path.map(|p| p.display().to_string()),
            uploaded_at_ms: 1,
            source_sha256,
            storage_origin: StorageOrigin::ManagedBlobLink,
        }
    }

    fn relative_tree(root: &Path) -> BTreeSet<String> {
        fn walk(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
            let Ok(reader) = fs::read_dir(dir) else {
                return;
            };
            for entry in reader.flatten() {
                let path = entry.path();
                let rel = path.strip_prefix(root).unwrap_or(&path).display().to_string();
                out.insert(rel);
                if path.is_dir() {
                    walk(root, &path, out);
                }
            }
        }
        let mut out = BTreeSet::new();
        walk(root, root, &mut out);
        out
    }

    #[test]
    fn collect_marks_from_managed_external_and_dots_with_orphan_report() {
        let root = temp_root("marks");
        let external_dir = temp_root("marks_external");
        let fp_managed = hex64('a');
        let fp_testing = hex64('b');
        let fp_extsession = hex64('d');
        let outside_dot = root.parent().unwrap().join(format!(
            "motions_maintenance_outside_{}_{}.json",
            std::process::id(),
            now_epoch_ms()
        ));
        write_dot_table(&outside_dot, Some(&hex64('e')));

        let sha_managed = hex64('1');
        let sha_external = hex64('2');
        let sha_testing = hex64('3');
        let sha_extsession = hex64('4');

        let managed_dot = root.join("dots").join("v1.json");
        write_dot_table(&managed_dot, Some(&fp_managed));
        let testing_dot = root.join("testing_dots").join("t1.json");
        write_dot_table(&testing_dot, Some(&fp_testing));
        let ext_dot = external_dir.join("dots").join("v.json");
        write_dot_table(&ext_dot, Some(&fp_extsession));

        let mut root_index = base_index(&root);
        root_index.videos.push(video(
            "vid_managed",
            &root.join("videos").join("vid_managed.mp4"),
            Some(sha_managed.clone()),
            StorageOrigin::ManagedBlobLink,
            Some(&managed_dot),
        ));
        root_index.videos.push(video(
            "vid_external",
            &external_dir.join("user_clip.mp4"),
            Some(sha_external.clone()),
            StorageOrigin::ExternalReference,
            Some(&outside_dot),
        ));
        root_index.testing_videos.push(testing_video(
            "testvid_1",
            &root.join("testing_videos").join("testvid_1.mp4"),
            Some(sha_testing.clone()),
            Some(&testing_dot),
        ));
        write_index(&root, &root_index);

        let mut ext_index = base_index(&external_dir);
        ext_index.videos.push(video(
            "vid_extsession",
            &external_dir.join("videos").join("vid_extsession.mp4"),
            Some(sha_extsession.clone()),
            StorageOrigin::ManagedBlobLink,
            Some(&ext_dot),
        ));
        write_index(&external_dir, &ext_index);

        save_catalog(
            &root,
            vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record(
                    "session_0002",
                    &external_dir,
                    TrainingSessionStatus::Archived,
                ),
            ],
        );
        let orphan_dir = root.join("sessions").join("session_0099");
        fs::create_dir_all(&orphan_dir).unwrap();

        let marks = collect_catalog_marks(&root, "session_0001", &root_index);
        assert!(marks.blockers.is_empty(), "blockers: {:?}", marks.blockers);
        assert!(marks.media_sha256.contains(&sha_managed));
        assert!(marks.media_sha256.contains(&sha_external));
        assert!(marks.media_sha256.contains(&sha_testing));
        assert!(marks.media_sha256.contains(&sha_extsession));
        assert!(marks.dot_fingerprints.contains(&fp_managed));
        assert!(marks.dot_fingerprints.contains(&fp_testing));
        assert!(marks.dot_fingerprints.contains(&fp_extsession));
        assert!(!marks.dot_fingerprints.contains(&hex64('e')));
        assert!(marks
            .orphan_session_dirs
            .iter()
            .any(|p| p.contains("session_0099")));
        assert!(orphan_dir.is_dir());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&external_dir);
        let _ = fs::remove_file(outside_dot);
    }

    #[test]
    fn dry_run_is_zero_mutation_and_apply_sweeps_only_orphans() {
        let root = temp_root("gc_apply");
        let sha_ref = hex64('a');
        let sha_orphan = hex64('b');
        let fp_ref = hex64('c');
        let fp_orphan = hex64('d');
        let dot_table = root.join("dots").join("v1.json");
        write_dot_table(&dot_table, Some(&fp_ref));

        let mut index = base_index(&root);
        index.videos.push(video(
            "vid_ref",
            &root.join("videos").join("vid_ref.mp4"),
            Some(sha_ref.clone()),
            StorageOrigin::ManagedBlobLink,
            Some(&dot_table),
        ));
        write_index(&root, &index);
        save_catalog(
            &root,
            vec![make_record("session_0001", &root, TrainingSessionStatus::Active)],
        );

        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let ref_blob = blobs.join(&sha_ref);
        fs::write(&ref_blob, b"referenced").unwrap();
        set_old_mtime(&ref_blob);
        let orphan_blob = blobs.join(&sha_orphan);
        fs::write(&orphan_blob, b"orphan").unwrap();
        set_old_mtime(&orphan_blob);

        let dot_cache = crate::dot_cache::dot_cache_dir(&root);
        fs::create_dir_all(&dot_cache).unwrap();
        let ref_dot = dot_cache.join(format!("{fp_ref}.json"));
        fs::write(&ref_dot, b"{}").unwrap();
        set_old_mtime(&ref_dot);
        let orphan_dot = dot_cache.join(format!("{fp_orphan}.json"));
        fs::write(&orphan_dot, b"{}").unwrap();
        set_old_mtime(&orphan_dot);
        let locks_dir = dot_cache.join(".locks");
        fs::create_dir_all(&locks_dir).unwrap();
        fs::write(locks_dir.join("keep.lock"), b"").unwrap();

        let trash_root = root.join(MAINTENANCE_TRASH_DIR_NAME);
        let gc_old = trash_root.join("gc-old");
        fs::create_dir_all(&gc_old).unwrap();
        fs::write(gc_old.join("leftover"), b"gc").unwrap();
        let purge_keep = trash_root.join("purge-keep");
        fs::create_dir_all(&purge_keep).unwrap();
        fs::write(purge_keep.join("keep"), b"purge").unwrap();

        let orphan_session = root.join("sessions").join("session_0099");
        fs::create_dir_all(&orphan_session).unwrap();

        let before_dry = relative_tree(&root);
        let dry = run_catalog_maintenance_dry_run(&root, "session_0001", &index);
        assert!(dry.dry_run);
        assert!(!dry.applied);
        assert!(dry.blockers.is_empty(), "blockers: {:?}", dry.blockers);
        assert!(dry
            .candidates
            .iter()
            .any(|c| c.path == orphan_blob.display().to_string()));
        assert!(dry
            .candidates
            .iter()
            .any(|c| c.path == orphan_dot.display().to_string()));
        assert!(!dry
            .candidates
            .iter()
            .any(|c| c.path == ref_blob.display().to_string()));
        assert!(!dry
            .candidates
            .iter()
            .any(|c| c.path == ref_dot.display().to_string()));
        assert!(dry
            .leftover_gc_trash_dirs
            .iter()
            .any(|p| p.contains("gc-old")));
        assert!(dry
            .purge_trash_dirs
            .iter()
            .any(|p| p.contains("purge-keep")));
        assert_eq!(relative_tree(&root), before_dry, "dry-run must not mutate any path");
        assert!(!root.join(MAINTENANCE_LOCK_FILE_NAME).exists());
        assert!(orphan_blob.exists() && orphan_dot.exists());
        assert!(gc_old.exists() && purge_keep.exists());
        assert!(orphan_session.is_dir());

        let applied = run_catalog_maintenance_apply(&root, "session_0001", &index, &|| false);
        assert!(!applied.dry_run);
        assert!(applied.applied, "errors: {:?}", applied.errors);
        assert!(applied.blockers.is_empty(), "blockers: {:?}", applied.blockers);
        assert!(applied
            .swept
            .iter()
            .any(|p| p == &orphan_blob.display().to_string()));
        assert!(applied
            .swept
            .iter()
            .any(|p| p == &orphan_dot.display().to_string()));
        assert!(!orphan_blob.exists());
        assert!(!orphan_dot.exists());
        assert!(ref_blob.exists());
        assert!(ref_dot.exists());
        assert!(locks_dir.join("keep.lock").exists());
        assert!(!gc_old.exists(), "leftover gc-* trash must be recovered");
        assert!(purge_keep.join("keep").exists(), "purge-* trash must never be auto-deleted");
        assert!(applied
            .recovered_trash_dirs
            .iter()
            .any(|p| p.contains("gc-old")));
        assert!(orphan_session.is_dir());
        assert!(!root
            .join(MAINTENANCE_TRASH_DIR_NAME)
            .join("gc-new")
            .exists());
        assert!(!trash_root
            .read_dir()
            .unwrap()
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().starts_with("gc-")));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_skips_hardlinked_candidates() {
        let root = temp_root("nlink");
        let index = base_index(&root);
        write_index(&root, &index);
        save_catalog(
            &root,
            vec![make_record("session_0001", &root, TrainingSessionStatus::Active)],
        );
        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let orphan = blobs.join(hex64('e'));
        fs::write(&orphan, b"shared inode").unwrap();
        set_old_mtime(&orphan);
        let keep_link = root.join("keep_hardlink");
        fs::hard_link(&orphan, &keep_link).unwrap();

        let report = run_catalog_maintenance_apply(&root, "session_0001", &index, &|| false);
        assert!(report.applied);
        assert!(orphan.exists());
        assert!(keep_link.exists());
        assert!(!report.swept.iter().any(|p| p == &orphan.display().to_string()));
        assert!(report
            .skipped
            .iter()
            .any(|s| s.path == orphan.display().to_string()
                && s.reason == "hardlink_nlink_gt_1"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_fresh_disk_marks_protect_blob_saved_after_advisory_snapshot() {
        let root = temp_root("fresh_disk_connected");
        let stale_index = base_index(&root);
        write_index(&root, &stale_index);
        save_catalog(
            &root,
            vec![make_record("session_0001", &root, TrainingSessionStatus::Active)],
        );

        let sha_new = hex64('5');
        let fp_new = hex64('6');
        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let blob = blobs.join(&sha_new);
        fs::write(&blob, b"newly referenced").unwrap();
        set_old_mtime(&blob);

        let dot_table = root.join("dots").join("new_reference.json");
        write_dot_table(&dot_table, Some(&fp_new));
        let dot_cache = crate::dot_cache::dot_cache_dir(&root);
        fs::create_dir_all(&dot_cache).unwrap();
        let cache_entry = dot_cache.join(format!("{fp_new}.json"));
        fs::write(&cache_entry, b"{}").unwrap();
        set_old_mtime(&cache_entry);

        let mut fresh_index = base_index(&root);
        fresh_index.videos.push(video(
            "vid_fresh",
            &root.join("videos").join("vid_fresh.mp4"),
            Some(sha_new.clone()),
            StorageOrigin::ManagedBlobLink,
            Some(&dot_table),
        ));
        let hook = || {
            // Simulates a cooperating writer saving index + pointers right
            // before releasing its shared maintenance guard, after the
            // advisory pass captured the stale in-memory snapshot.
            write_index(&root, &fresh_index);
        };
        let report = run_catalog_maintenance_apply_with_between_pass_hook(
            &root,
            "session_0001",
            &stale_index,
            &|| false,
            &hook,
        );
        assert!(report.blockers.is_empty(), "blockers: {:?}", report.blockers);
        assert!(report.applied, "errors: {:?}", report.errors);
        assert!(report.swept.is_empty(), "swept: {:?}", report.swept);
        assert!(blob.exists(), "fresh disk-referenced media blob must survive");
        assert!(
            cache_entry.exists(),
            "fresh disk-referenced dot cache entry must survive"
        );
        assert!(report.media_marks.contains(&sha_new));
        assert!(report.dot_marks.contains(&fp_new));
        assert!(!report
            .candidates
            .iter()
            .any(|c| c.path == blob.display().to_string()));
        assert!(!report
            .candidates
            .iter()
            .any(|c| c.path == cache_entry.display().to_string()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_index_blocks_apply_and_dry_run_reports_blocker() {
        let root = temp_root("corrupt_index");
        let index = base_index(&root);
        write_index(&root, &index);
        let bad_dir = root.join("sessions").join("session_0002");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join("project_index.json"), "{not valid json").unwrap();
        save_catalog(
            &root,
            vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record("session_0002", &bad_dir, TrainingSessionStatus::Archived),
            ],
        );
        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let orphan = blobs.join(hex64('f'));
        fs::write(&orphan, b"orphan").unwrap();
        set_old_mtime(&orphan);

        let dry = run_catalog_maintenance_dry_run(&root, "session_0001", &index);
        assert!(dry.dry_run);
        assert!(!dry.applied);
        assert!(dry
            .blockers
            .iter()
            .any(|b| b.kind == "unparseable_project_index"));
        assert!(orphan.exists());

        let report = run_catalog_maintenance_apply(&root, "session_0001", &index, &|| false);
        assert!(!report.applied);
        assert!(report
            .blockers
            .iter()
            .any(|b| b.kind == "unparseable_project_index"));
        assert!(orphan.exists());
        assert!(report.swept.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_dot_path_and_store_entries_are_refused() {
        let root = temp_root("symlink");
        let external = temp_root("symlink_external");
        let fp_secret = hex64('7');
        let external_dot = external.join("secret.json");
        write_dot_table(&external_dot, Some(&fp_secret));
        let external_media = external.join("media_target");
        fs::write(&external_media, b"external media").unwrap();

        let link_dot = root.join("dots").join("link.json");
        fs::create_dir_all(link_dot.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&external_dot, &link_dot).unwrap();
        let mut index = base_index(&root);
        index.videos.push(video(
            "vid_link",
            &external_media,
            None,
            StorageOrigin::ExternalReference,
            Some(&link_dot),
        ));
        write_index(&root, &index);
        save_catalog(
            &root,
            vec![make_record("session_0001", &root, TrainingSessionStatus::Active)],
        );

        let dot_cache = crate::dot_cache::dot_cache_dir(&root);
        fs::create_dir_all(&dot_cache).unwrap();
        let cache_entry = dot_cache.join(format!("{fp_secret}.json"));
        fs::write(&cache_entry, b"{}").unwrap();
        set_old_mtime(&cache_entry);

        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let symlink_name = hex64('8');
        let symlink_blob = blobs.join(&symlink_name);
        std::os::unix::fs::symlink(&external_media, &symlink_blob).unwrap();

        let report = run_catalog_maintenance_apply(&root, "session_0001", &index, &|| false);
        assert!(report.applied, "errors: {:?}", report.errors);
        assert!(!report.dot_marks.contains(&fp_secret));
        assert!(!cache_entry.exists(), "unmarked dot cache entry should be swept");
        assert!(external_dot.exists());
        assert!(link_dot.symlink_metadata().unwrap().file_type().is_symlink());
        assert!(symlink_blob.symlink_metadata().unwrap().file_type().is_symlink());
        assert!(external_media.exists());
        assert!(report
            .ignored_entries
            .iter()
            .any(|entry| entry.path == symlink_blob.display().to_string()
                && entry.reason == "symlink_refused"));

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&external);
    }

    #[test]
    fn maintenance_lock_shared_exclusive_metadata_and_cancellation() {
        let root = temp_root("lock");
        let short = Duration::from_millis(60);
        let shared_a = acquire_catalog_maintenance_shared_lock(&root, "op_a", short, &|| false)
            .expect("shared lock a");
        let shared_b = acquire_catalog_maintenance_shared_lock(&root, "op_b", short, &|| false)
            .expect("shared lock b");
        let blocked = try_acquire_catalog_maintenance_lock(&root, "exclusive", short, &|| false);
        assert!(matches!(blocked, Err(CatalogMaintenanceLockError::TimedOut(_))));
        drop(shared_b);
        drop(shared_a);

        let exclusive = try_acquire_catalog_maintenance_lock(&root, "exclusive_op", short, &|| false)
            .expect("exclusive lock");
        let blocked_shared =
            acquire_catalog_maintenance_shared_lock(&root, "shared_wait", short, &|| false);
        assert!(matches!(
            blocked_shared,
            Err(CatalogMaintenanceLockError::TimedOut(_))
        ));
        let metadata_raw = fs::read_to_string(root.join(MAINTENANCE_LOCK_FILE_NAME)).unwrap();
        let metadata: serde_json::Value = serde_json::from_str(&metadata_raw).unwrap();
        assert_eq!(metadata["mode"], json!("exclusive"));
        assert_eq!(metadata["operation"], json!("exclusive_op"));
        assert_eq!(metadata["pid"], json!(std::process::id()));
        drop(exclusive);
        assert_eq!(
            fs::metadata(root.join(MAINTENANCE_LOCK_FILE_NAME))
                .unwrap()
                .len(),
            0
        );

        let existing = r#"{"pid":999,"mode":"shared","operation":"other_owner","acquired_at_ms":1,"owner_id":"other"}"#;
        fs::write(root.join(MAINTENANCE_LOCK_FILE_NAME), existing).unwrap();
        let shared_c = acquire_catalog_maintenance_shared_lock(&root, "shared_op", short, &|| false)
            .expect("shared lock over existing metadata");
        assert_eq!(
            fs::read_to_string(root.join(MAINTENANCE_LOCK_FILE_NAME)).unwrap(),
            existing,
            "shared acquisition must not overwrite another owner's metadata"
        );
        drop(shared_c);

        let cancelled = try_acquire_catalog_maintenance_lock(&root, "cancel", short, &|| true);
        assert!(matches!(cancelled, Err(CatalogMaintenanceLockError::Cancelled(_))));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn purge_dry_run_and_apply_preserve_shared_media_and_external_files() {
        let root = temp_root("purge_apply");
        let external_user = temp_root("purge_external_user");
        let external_original = external_user.join("original.mp4");
        fs::write(&external_original, b"user original").unwrap();
        let target_dir = root.join("sessions").join("session_0002");
        let other_dir = root.join("sessions").join("session_0003");
        fs::create_dir_all(target_dir.join("videos")).unwrap();
        fs::create_dir_all(&other_dir).unwrap();
        fs::write(target_dir.join("videos").join("owned.mp4"), b"target bytes").unwrap();

        let mut target_index = base_index(&target_dir);
        target_index.test_split_locked = true;
        let mut test_video = video(
            "vid_test",
            &external_original,
            None,
            StorageOrigin::ExternalReference,
            None,
        );
        test_video.split = Split::Test;
        target_index.videos.push(test_video);
        write_index(&target_dir, &target_index);
        let other_index = base_index(&other_dir);
        write_index(&other_dir, &other_index);
        let root_index = base_index(&root);
        write_index(&root, &root_index);
        let catalog = SessionCatalog {
            version: 1,
            sessions: vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record("session_0002", &target_dir, TrainingSessionStatus::Archived),
                make_record("session_0003", &other_dir, TrainingSessionStatus::Active),
            ],
            default_session_id: "session_0001".to_string(),
            last_opened_session_id: Some("session_0002".to_string()),
        };
        save_catalog_atomic(&root, &catalog).unwrap();

        let shared_blob = crate::media_store::media_blobs_dir(&root).join(hex64('a'));
        fs::create_dir_all(shared_blob.parent().unwrap()).unwrap();
        fs::write(&shared_blob, b"shared blob").unwrap();
        let shared_dot = crate::dot_cache::dot_cache_dir(&root).join(format!("{}.json", hex64('b')));
        fs::create_dir_all(shared_dot.parent().unwrap()).unwrap();
        fs::write(&shared_dot, b"{}").unwrap();
        let catalog_before = fs::read_to_string(root.join("sessions.json")).unwrap();

        let dry = purge_dry_run(&root, "session_0002", "session_0001").unwrap();
        assert!(dry.dry_run);
        assert!(!dry.purged);
        assert!(!dry.applied);
        assert!(dry.blockers.is_empty());
        assert!(!dry.record_only);
        assert!(dry.test_split_locked);
        assert!(dry.test_lock_fingerprint.as_deref().is_some_and(|f| !f.is_empty()));
        let dry_json = serde_json::to_value(&dry).unwrap();
        assert_eq!(dry_json["dry_run"], json!(true));
        assert_eq!(dry_json["purged"], json!(false));
        assert!(dry_json["blockers"].is_array());
        assert!(target_dir.is_dir());
        assert_eq!(fs::read_to_string(root.join("sessions.json")).unwrap(), catalog_before);
        assert!(!root.join(MAINTENANCE_LOCK_FILE_NAME).exists());

        let applied = execute_purge(&root, "session_0002", "session_0001", "session_0002", &|| false)
            .unwrap();
        assert!(!applied.dry_run);
        assert!(applied.purged);
        assert!(applied.applied);
        assert!(applied.catalog_record_removed);
        assert!(applied.errors.is_empty(), "errors: {:?}", applied.errors);
        assert!(!target_dir.exists());
        assert!(!applied
            .purge_trash_dirs
            .iter()
            .any(|p| p.contains("session_0002")));
        let after = load_catalog(&root).unwrap().unwrap();
        assert!(!after.sessions.iter().any(|r| r.session_id == "session_0002"));
        assert_eq!(after.last_opened_session_id.as_deref(), Some("session_0001"));
        assert!(shared_blob.exists(), "shared global blobs must never be touched by purge");
        assert!(shared_dot.exists(), "shared dot cache must never be touched by purge");
        assert!(external_original.exists());
        assert!(other_dir.is_dir());
        assert!(root_index_path(&root).is_file());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&external_user);
    }

    fn root_index_path(root: &Path) -> PathBuf {
        root.join("project_index.json")
    }

    #[test]
    fn purge_refuses_contained_external_media_and_bad_index_and_handles_missing_dir() {
        let root = temp_root("purge_refusals");
        let target_dir = root.join("sessions").join("session_0002");
        fs::create_dir_all(&target_dir).unwrap();
        let contained_original = target_dir.join("original.mp4");
        fs::write(&contained_original, b"user original inside target").unwrap();
        let mut index = base_index(&target_dir);
        index.videos.push(video(
            "vid_contained",
            &contained_original,
            None,
            StorageOrigin::ExternalReference,
            None,
        ));
        write_index(&target_dir, &index);

        let corrupt_dir = root.join("sessions").join("session_0003");
        fs::create_dir_all(&corrupt_dir).unwrap();
        fs::write(corrupt_dir.join("project_index.json"), "not json").unwrap();

        let missing_dir = root.join("sessions").join("session_0004");
        let other_dir = root.join("sessions").join("session_0005");
        fs::create_dir_all(&other_dir).unwrap();
        write_index(&other_dir, &base_index(&other_dir));
        write_index(&root, &base_index(&root));
        let catalog = SessionCatalog {
            version: 1,
            sessions: vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record("session_0002", &target_dir, TrainingSessionStatus::Archived),
                make_record("session_0003", &corrupt_dir, TrainingSessionStatus::Archived),
                make_record("session_0004", &missing_dir, TrainingSessionStatus::Archived),
                make_record("session_0005", &other_dir, TrainingSessionStatus::Active),
            ],
            default_session_id: "session_0001".to_string(),
            last_opened_session_id: Some("session_0001".to_string()),
        };
        save_catalog_atomic(&root, &catalog).unwrap();
        let before = fs::read_to_string(root.join("sessions.json")).unwrap();

        let contained_dry = purge_dry_run(&root, "session_0002", "session_0001").unwrap_err();
        assert_eq!(contained_dry.reason_code, "contained_external_media");
        let paths = contained_dry.details.as_ref().unwrap()["paths"]
            .as_array()
            .unwrap();
        assert!(paths
            .iter()
            .any(|p| p.as_str().unwrap().contains("original.mp4")));
        let contained_apply =
            execute_purge(&root, "session_0002", "session_0001", "session_0002", &|| false)
                .unwrap_err();
        assert_eq!(contained_apply.reason_code, "contained_external_media");
        assert!(target_dir.is_dir());
        assert!(contained_original.exists());
        assert_eq!(fs::read_to_string(root.join("sessions.json")).unwrap(), before);

        // Confirm mismatch refused before mutation.
        let mismatch =
            execute_purge(&root, "session_0003", "session_0001", "wrong", &|| false).unwrap_err();
        assert_eq!(mismatch.reason_code, "purge_confirmation_mismatch");

        let corrupt_dry = purge_dry_run(&root, "session_0003", "session_0001").unwrap();
        assert!(corrupt_dry.dry_run);
        assert!(!corrupt_dry.purged);
        assert!(corrupt_dry
            .blockers
            .iter()
            .any(|b| b.kind == "purge_unreadable_index"));
        let corrupt_apply =
            execute_purge(&root, "session_0003", "session_0001", "session_0003", &|| false)
                .unwrap_err();
        assert_eq!(corrupt_apply.reason_code, "purge_unreadable_index");
        assert!(corrupt_dir.is_dir());

        // Missing directory permits record-only removal with no deletion.
        let missing = execute_purge(&root, "session_0004", "session_0001", "session_0004", &|| false)
            .unwrap();
        assert!(missing.purged);
        assert!(missing.record_only);
        assert!(missing.catalog_record_removed);
        assert!(!missing_dir.exists());
        let after = load_catalog(&root).unwrap().unwrap();
        assert!(!after.sessions.iter().any(|r| r.session_id == "session_0004"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn purge_rollback_on_catalog_save_failure_restores_directory_and_catalog() {
        let root = temp_root("purge_rollback");
        let target_dir = root.join("sessions").join("session_0002");
        fs::create_dir_all(target_dir.join("videos")).unwrap();
        fs::write(target_dir.join("videos").join("keep.mp4"), b"keep").unwrap();
        write_index(&target_dir, &base_index(&target_dir));
        write_index(&root, &base_index(&root));
        save_catalog(
            &root,
            vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record("session_0002", &target_dir, TrainingSessionStatus::Archived),
            ],
        );
        let catalog_before = fs::read_to_string(root.join("sessions.json")).unwrap();

        let failing_remover = |catalog_root: &Path, id: &str| {
            crate::sessions::remove_session_record_with_saver(
                catalog_root,
                id,
                |_, _| Err(anyhow::anyhow!("simulated catalog save failure")),
            )
        };
        let report = execute_purge_inner(
            &root,
            "session_0002",
            "session_0001",
            "session_0002",
            &|| false,
            &failing_remover,
        )
        .unwrap();
        assert!(!report.purged);
        assert!(!report.applied);
        assert!(!report.catalog_record_removed);
        assert!(!report.errors.is_empty());
        assert_eq!(report.reason_code.as_deref(), Some("session_update_failed"));
        assert!(target_dir.is_dir(), "directory must be restored after catalog save failure");
        assert!(target_dir.join("videos").join("keep.mp4").is_file());
        assert_eq!(fs::read_to_string(root.join("sessions.json")).unwrap(), catalog_before);
        let trash_root = root.join(MAINTENANCE_TRASH_DIR_NAME);
        if trash_root.is_dir() {
            assert!(!trash_root
                .read_dir()
                .unwrap()
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with("purge-")));
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn purge_rechecks_live_engine_under_exclusive_lock_and_refuses_without_mutation() {
        let root = temp_root("purge_engine_running");
        let target_dir = root.join("sessions").join("session_0002");
        fs::create_dir_all(&target_dir).unwrap();
        fs::write(target_dir.join("keep.txt"), b"keep").unwrap();
        write_index(&target_dir, &base_index(&target_dir));
        write_index(&root, &base_index(&root));
        save_catalog(
            &root,
            vec![
                make_record("session_0001", &root, TrainingSessionStatus::Active),
                make_record("session_0002", &target_dir, TrainingSessionStatus::Archived),
            ],
        );

        let dead_pid = {
            let mut child = std::process::Command::new("sh")
                .arg("-c")
                .arg("exit 0")
                .spawn()
                .unwrap();
            let pid = child.id();
            child.wait().unwrap();
            pid
        };
        let server_record = |data_dir: &Path, pid: u32| crate::autostart::ServerRecord {
            url: "http://127.0.0.1:9".to_string(),
            host: "127.0.0.1".to_string(),
            port: 9,
            pid,
            version: "test".to_string(),
            bin_path: "/bin/false".to_string(),
            data_dir: data_dir.display().to_string(),
            started_at_ms: 1,
        };
        crate::autostart::write_server_record(
            &target_dir,
            &server_record(&target_dir, dead_pid),
        )
        .unwrap();
        let catalog_before = fs::read_to_string(root.join("sessions.json")).unwrap();

        let mut live_child = std::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 5")
            .spawn()
            .unwrap();
        let live_pid = live_child.id();
        let hook_dir = target_dir.clone();
        let hook = move || {
            crate::autostart::write_server_record(
                &hook_dir,
                &server_record(&hook_dir, live_pid),
            )
            .unwrap();
        };
        let result = execute_purge_with_pre_lock_hook(
            &root,
            "session_0002",
            "session_0001",
            "session_0002",
            &|| false,
            &hook,
        );
        let _ = live_child.kill();
        let _ = live_child.wait();
        let err = result.expect_err("live target engine must refuse purge");
        assert_eq!(err.reason_code, "session_engine_running");
        assert!(target_dir.is_dir());
        assert!(target_dir.join("keep.txt").is_file());
        assert_eq!(
            fs::read_to_string(root.join("sessions.json")).unwrap(),
            catalog_before
        );
        let trash_root = root.join(MAINTENANCE_TRASH_DIR_NAME);
        if trash_root.is_dir() {
            assert!(!trash_root
                .read_dir()
                .unwrap()
                .flatten()
                .any(|entry| entry.file_name().to_string_lossy().starts_with("purge-")));
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn gc_quarantine_failure_restores_candidates() {
        let root = temp_root("gc_quarantine_fail");
        let index = base_index(&root);
        write_index(&root, &index);
        save_catalog(
            &root,
            vec![make_record("session_0001", &root, TrainingSessionStatus::Active)],
        );
        let blobs = crate::media_store::media_blobs_dir(&root);
        fs::create_dir_all(&blobs).unwrap();
        let orphan = blobs.join(hex64('9'));
        fs::write(&orphan, b"orphan").unwrap();
        set_old_mtime(&orphan);
        // Trash parent as a regular file forces quarantine creation to fail.
        fs::write(root.join(MAINTENANCE_TRASH_DIR_NAME), b"not a dir").unwrap();

        let report = run_catalog_maintenance_apply(&root, "session_0001", &index, &|| false);
        assert!(!report.applied);
        assert!(!report.errors.is_empty());
        assert!(orphan.exists());
        assert!(report.swept.is_empty());
        let _ = fs::remove_dir_all(&root);
    }
}
