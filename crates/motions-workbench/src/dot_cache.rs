//! Cross-session, content-addressed cache for extracted dot tables.
//!
//! Cache entries live at `<catalog_root>/dot_cache/<extraction_config_fingerprint>.json`.
//! The fingerprint is deterministic over the full source-video SHA-256, pose/detector
//! model provenance, skeleton/decoder/joint-map inputs, tracker configuration, and an
//! explicit cache format version. Session-local identity (`video_id`, `person_id`) is
//! intentionally excluded so identical source bytes can be reused across sessions and
//! between Training and Testing without sharing any split/label/run state.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use motions_core::{DotTable, SkeletonId, TrackerConfig};
use motions_inference::{OneStageFormat, sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};

use crate::sessions::create_unique_temp_file;

/// Directory name under the shared session-catalog root.
pub const DOT_CACHE_DIR_NAME: &str = "dot_cache";

/// Directory holding stable per-fingerprint OS advisory lock files.
pub const DOT_CACHE_LOCK_DIR_NAME: &str = ".locks";

/// Generous upper bound for waiting on another process's first-time extraction of
/// the same fingerprint. OS locks are released immediately on process death; this
/// bound only prevents an indefinitely stalled live process from blocking forever.
pub(crate) const DOT_CACHE_LOCK_WAIT_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Poll interval while waiting for a contended per-fingerprint lock.
const DOT_CACHE_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Explicit extraction/cache format version mixed into every fingerprint.
///
/// Bump this whenever extraction semantics change (decoder preprocessing, tracker
/// behavior, keypoint remapping, or cache/provenance schema) so old entries are never
/// served for new extraction logic.
pub const DOT_EXTRACTION_CACHE_VERSION: u32 = 1;

/// Decoder/preprocessing configuration for the seeing model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionDecoderConfig {
    pub output_format: OneStageFormat,
    pub input_width: usize,
    pub input_height: usize,
}

/// Complete deterministic extraction input set used to key the cache.
///
/// Serialization order is fixed by this struct declaration, and `joint_map` uses a
/// `BTreeMap`, so fingerprints never depend on `Debug` formatting or hash ordering.
/// Session-local identities (`video_id`, `person_id`) and filesystem paths are omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionFingerprintInputs {
    pub cache_format_version: u32,
    pub source_video_sha256: String,
    pub pose_model_id: String,
    pub pose_model_version: String,
    pub pose_model_sha256: String,
    pub detector_model_id: Option<String>,
    pub detector_model_sha256: Option<String>,
    pub skeleton_id: SkeletonId,
    pub decoder: ExtractionDecoderConfig,
    pub joint_map: Option<BTreeMap<String, usize>>,
    pub tracker: TrackerConfig,
}

/// Computes the stable lowercase SHA-256 extraction config fingerprint.
pub fn compute_extraction_fingerprint(inputs: &ExtractionFingerprintInputs) -> String {
    let canonical = serde_json::to_vec(inputs).expect("extraction fingerprint inputs serialize");
    sha256_bytes(&canonical)
}

fn validate_fingerprint_hex(fingerprint: &str) -> Result<()> {
    if fingerprint.len() != 64
        || !fingerprint
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        bail!("invalid dot-cache fingerprint (expected 64 lowercase hex characters)");
    }
    Ok(())
}

/// Shared cache directory under the catalog root.
pub fn dot_cache_dir(catalog_root: &Path) -> PathBuf {
    catalog_root.join(DOT_CACHE_DIR_NAME)
}

/// Content-addressed cache path for a fingerprint.
pub fn dot_cache_path(catalog_root: &Path, fingerprint: &str) -> PathBuf {
    dot_cache_dir(catalog_root).join(format!("{fingerprint}.json"))
}

/// Stable directory for per-fingerprint extraction lock files.
pub fn dot_cache_lock_dir(catalog_root: &Path) -> PathBuf {
    dot_cache_dir(catalog_root).join(DOT_CACHE_LOCK_DIR_NAME)
}

/// Stable lock-file path for a fingerprint. Lock files are never deleted while a live
/// process might hold them; the OS advisory lock itself is the source of truth.
pub fn dot_cache_lock_path(catalog_root: &Path, fingerprint: &str) -> PathBuf {
    dot_cache_lock_dir(catalog_root).join(format!("{fingerprint}.lock"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DotCacheLockMetadata {
    pid: u32,
    operation: String,
    acquired_at_ms: u64,
}

/// Failure reasons while acquiring a per-fingerprint extraction lock.
#[derive(Debug)]
pub(crate) enum DotCacheLockError {
    /// Waiting stopped because the caller cancelled.
    Cancelled(String),
    /// Another live process held the lock past the bounded wait budget.
    TimedOut(String),
    /// Lock storage could not be created/opened or metadata could not be written.
    Io(anyhow::Error),
}

impl std::fmt::Display for DotCacheLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled(message) | Self::TimedOut(message) => f.write_str(message),
            Self::Io(err) => write!(f, "{err:#}"),
        }
    }
}

impl std::error::Error for DotCacheLockError {}

/// RAII cross-process exclusive lock for one extraction fingerprint.
///
/// The OS advisory lock is held for the guard's full lifetime (across cache
/// double-check, ffmpeg/ONNX compute, session commit, and cache publication) and
/// is released automatically on drop or process death. Lock files remain on disk;
/// only unlocked stale metadata is overwritten after a new acquisition.
pub(crate) struct DotCacheLockGuard {
    file: Option<fs::File>,
}

impl Drop for DotCacheLockGuard {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            // Clear metadata while still holding the exclusive OS lock.
            let _ = file.set_len(0);
            let _ = file.sync_data();
            let _ = file.unlock();
        }
    }
}

fn dot_cache_lock_metadata_at(path: &Path) -> Option<DotCacheLockMetadata> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn write_dot_cache_lock_metadata(
    file: &mut fs::File,
    metadata: &DotCacheLockMetadata,
) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(metadata)?;
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Acquires the exclusive OS advisory lock for one extraction fingerprint.
///
/// Waiting polls `File::try_lock` with cancellation checks and a bounded timeout.
/// A crashed holder's lock is released by the OS; stale metadata from a dead PID
/// never blocks acquisition because this same open file handle rewrites it after
/// lock success. Lock files are never unlinked.
pub(crate) fn acquire_dot_cache_lock(
    catalog_root: &Path,
    inputs: &ExtractionFingerprintInputs,
    operation: &str,
    timeout: Duration,
    cancel_check: &dyn Fn() -> bool,
) -> std::result::Result<DotCacheLockGuard, DotCacheLockError> {
    let fingerprint = compute_extraction_fingerprint(inputs);
    validate_fingerprint_hex(&fingerprint).map_err(DotCacheLockError::Io)?;
    let lock_dir = dot_cache_lock_dir(catalog_root);
    fs::create_dir_all(&lock_dir)
        .with_context(|| format!("create dot extraction lock dir {}", lock_dir.display()))
        .map_err(DotCacheLockError::Io)?;
    let lock_path = dot_cache_lock_path(catalog_root, &fingerprint);
    let deadline = Instant::now() + timeout;
    loop {
        if cancel_check() {
            return Err(DotCacheLockError::Cancelled(format!(
                "Cancelled while waiting for shared dot extraction lock ({operation}) for fingerprint {fingerprint} at {}",
                lock_path.display()
            )));
        }
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("open dot extraction lock {}", lock_path.display()))
            .map_err(DotCacheLockError::Io)?;
        match file.try_lock() {
            Ok(()) => {
                let metadata = DotCacheLockMetadata {
                    pid: std::process::id(),
                    operation: operation.to_string(),
                    acquired_at_ms: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0),
                };
                if let Err(e) = write_dot_cache_lock_metadata(&mut file, &metadata) {
                    let _ = file.unlock();
                    return Err(DotCacheLockError::Io(e.context(format!(
                        "record dot extraction lock metadata at {}",
                        lock_path.display()
                    ))));
                }
                return Ok(DotCacheLockGuard { file: Some(file) });
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                drop(file);
                if Instant::now() >= deadline {
                    let owner = match dot_cache_lock_metadata_at(&lock_path) {
                        Some(meta) if crate::routes::session_pid_alive(meta.pid) => format!(
                            "held by pid {} (operation '{}', since {} ms)",
                            meta.pid, meta.operation, meta.acquired_at_ms
                        ),
                        Some(meta) => format!(
                            "stale metadata from pid {} (operation '{}') while the OS lock is still busy",
                            meta.pid, meta.operation
                        ),
                        None => "held by another process or session".to_string(),
                    };
                    return Err(DotCacheLockError::TimedOut(format!(
                        "Timed out after {} ms waiting for shared dot extraction lock ({operation}) for fingerprint {fingerprint} at {}: {owner}. Another extraction of the same source video and extraction config may still be running; wait for it to finish or cancel it, then retry.",
                        timeout.as_millis(),
                        lock_path.display()
                    )));
                }
                std::thread::sleep(DOT_CACHE_LOCK_POLL_INTERVAL);
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(DotCacheLockError::Io(anyhow::Error::new(e).context(
                    format!(
                        "acquire shared dot extraction lock ({operation}) at {}",
                        lock_path.display()
                    ),
                )));
            }
        }
    }
}

/// Validates the table structurally and against every component of `inputs`.
pub fn validate_table_provenance(
    table: &DotTable,
    inputs: &ExtractionFingerprintInputs,
) -> Result<String> {
    table
        .validate()
        .context("dot table failed structural validation")?;
    let expected_fingerprint = compute_extraction_fingerprint(inputs);
    validate_fingerprint_hex(&expected_fingerprint)?;

    let h = &table.header;
    let stored_source = h
        .source_video_sha256
        .as_deref()
        .context("dot table is missing source_video_sha256 provenance")?;
    if !stored_source.eq_ignore_ascii_case(&inputs.source_video_sha256) {
        bail!("dot table source_video_sha256 does not match expected source bytes");
    }
    let stored_fingerprint = h
        .extraction_config_fingerprint
        .as_deref()
        .context("dot table is missing extraction_config_fingerprint provenance")?;
    if !stored_fingerprint.eq_ignore_ascii_case(&expected_fingerprint) {
        bail!("dot table extraction_config_fingerprint does not match extraction inputs");
    }
    if h.pose_model_id != inputs.pose_model_id || h.pose_model_version != inputs.pose_model_version
    {
        bail!("dot table pose model id/version does not match extraction inputs");
    }
    if !h
        .pose_model_sha256
        .eq_ignore_ascii_case(&inputs.pose_model_sha256)
    {
        bail!("dot table pose_model_sha256 does not match extraction inputs");
    }
    match (
        h.detector_model_id.as_deref(),
        h.detector_model_sha256.as_deref(),
        inputs.detector_model_id.as_deref(),
        inputs.detector_model_sha256.as_deref(),
    ) {
        (None, None, None, None) => {}
        (Some(h_id), Some(h_sha), Some(i_id), Some(i_sha))
            if h_id == i_id && h_sha.eq_ignore_ascii_case(i_sha) => {}
        _ => bail!("dot table detector provenance does not match extraction inputs"),
    }
    if h.skeleton_id != inputs.skeleton_id {
        bail!("dot table skeleton_id does not match extraction inputs");
    }
    if h.source_joint_map != inputs.joint_map {
        bail!("dot table source_joint_map does not match extraction inputs");
    }
    Ok(expected_fingerprint)
}

/// Stamps source/config provenance fields onto an extracted table and validates it.
pub fn stamp_table_provenance(
    table: &mut DotTable,
    inputs: &ExtractionFingerprintInputs,
) -> Result<String> {
    let fingerprint = compute_extraction_fingerprint(inputs);
    table.header.source_video_sha256 = Some(inputs.source_video_sha256.clone());
    table.header.extraction_config_fingerprint = Some(fingerprint.clone());
    validate_table_provenance(table, inputs)?;
    Ok(fingerprint)
}

/// Looks up a validated cache entry. Filename alone is never trusted: the stored
/// table must pass structural validation and match all expected provenance inputs.
pub fn lookup_cached_dot_table(
    catalog_root: &Path,
    inputs: &ExtractionFingerprintInputs,
) -> Option<DotTable> {
    let fingerprint = compute_extraction_fingerprint(inputs);
    if validate_fingerprint_hex(&fingerprint).is_err() {
        return None;
    }
    let path = dot_cache_path(catalog_root, &fingerprint);
    let raw = fs::read_to_string(&path).ok()?;
    let table: DotTable = serde_json::from_str(&raw).ok()?;
    validate_table_provenance(&table, inputs).ok()?;
    Some(table)
}

/// Verifies that the source video on disk still hashes to the expected SHA-256.
///
/// Extraction decodes from a path, so the source could be replaced between the initial
/// hash and decoding. Call this after extraction and before stamping provenance, writing
/// the session table, publishing the shared cache entry, or mutating the project index.
/// This detects replacement; it does not provide snapshot semantics for a concurrently
/// modified file.
pub fn verify_expected_source_unchanged(
    source_path: &Path,
    inputs: &ExtractionFingerprintInputs,
) -> Result<()> {
    if !source_path.is_file() {
        bail!(
            "source video not found during provenance verification: {} (expected sha256 {})",
            source_path.display(),
            inputs.source_video_sha256
        );
    }
    let actual = sha256_file(source_path).with_context(|| {
        format!(
            "cannot re-hash source video for provenance verification: {}",
            source_path.display()
        )
    })?;
    if !actual.eq_ignore_ascii_case(inputs.source_video_sha256.trim()) {
        bail!(
            "source video changed during extraction: {} (expected sha256 {}, found {}); extracted frames were discarded without publishing a cache entry or writing a session dot table",
            source_path.display(),
            inputs.source_video_sha256,
            actual
        );
    }
    Ok(())
}

/// Verifies that the pose model file on disk still hashes to the expected SHA-256.
///
/// Mirrors [`verify_expected_source_unchanged`] for model-swap protection: extraction
/// stamps the expected model provenance onto the table, so the model bytes must still
/// match before those frames are published or written.
pub fn verify_expected_model_unchanged(
    model_path: &Path,
    inputs: &ExtractionFingerprintInputs,
) -> Result<()> {
    if !model_path.is_file() {
        bail!(
            "pose model file not found during provenance verification: {} (expected sha256 {})",
            model_path.display(),
            inputs.pose_model_sha256
        );
    }
    let actual = sha256_file(model_path).with_context(|| {
        format!(
            "cannot re-hash pose model for provenance verification: {}",
            model_path.display()
        )
    })?;
    if !actual.eq_ignore_ascii_case(inputs.pose_model_sha256.trim()) {
        bail!(
            "pose model file changed during extraction: {} (expected sha256 {}, found {}); extracted frames were discarded without publishing a cache entry or writing a session dot table",
            model_path.display(),
            inputs.pose_model_sha256,
            actual
        );
    }
    Ok(())
}

/// Atomically publishes a validated table to the shared cache using a unique temp file.
///
/// Concurrent first extractions of identical bytes may both compute, but publication is
/// race-safe: a complete temp file is renamed into place, and on platforms where rename
/// cannot replace an existing entry we either accept an already-valid published entry or
/// replace a corrupt one.
pub fn publish_cached_dot_table(
    catalog_root: &Path,
    inputs: &ExtractionFingerprintInputs,
    table: &DotTable,
) -> Result<PathBuf> {
    let fingerprint = validate_table_provenance(table, inputs)?;
    let dir = dot_cache_dir(catalog_root);
    fs::create_dir_all(&dir)
        .with_context(|| format!("create dot cache dir {}", dir.display()))?;
    let target = dot_cache_path(catalog_root, &fingerprint);

    let (tmp_path, mut tmp_file) =
        create_unique_temp_file(&dir, &format!("dot-{}", &fingerprint[..16]))?;
    let payload = serde_json::to_vec_pretty(table).context("serialize cached dot table")?;
    if let Err(e) = tmp_file
        .write_all(&payload)
        .and_then(|_| tmp_file.sync_all())
    {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "write temporary dot cache entry {}",
                tmp_path.display()
            )
        });
    }
    drop(tmp_file);

    for _ in 0..4 {
        match fs::rename(&tmp_path, &target) {
            Ok(()) => return Ok(target),
            Err(first_err) => {
                if let Ok(raw) = fs::read_to_string(&target)
                    && let Ok(existing) = serde_json::from_str::<DotTable>(&raw)
                    && validate_table_provenance(&existing, inputs).is_ok()
                {
                    let _ = fs::remove_file(&tmp_path);
                    return Ok(target);
                }
                if target.exists() {
                    match fs::remove_file(&target) {
                        Ok(()) => continue,
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                        Err(e) => {
                            let _ = fs::remove_file(&tmp_path);
                            return Err(e).with_context(|| {
                                format!(
                                    "replace invalid dot cache entry {}",
                                    target.display()
                                )
                            });
                        }
                    }
                }
                let _ = fs::remove_file(&tmp_path);
                return Err(first_err).with_context(|| {
                    format!(
                        "publish dot cache entry {} -> {}",
                        tmp_path.display(),
                        target.display()
                    )
                });
            }
        }
    }
    let _ = fs::remove_file(&tmp_path);
    bail!(
        "failed to publish dot cache entry at {} after concurrent updates",
        target.display()
    )
}

/// Best-effort wrapper around [`publish_cached_dot_table`] for post-session-write cache
/// population. Callers must validate/stamp provenance first; a returned warning means the
/// session table is still valid and only shared-cache publication failed (for example a
/// non-writable or invalid cache destination).
pub fn publish_cached_dot_table_best_effort(
    catalog_root: &Path,
    inputs: &ExtractionFingerprintInputs,
    table: &DotTable,
) -> Option<String> {
    match publish_cached_dot_table(catalog_root, inputs, table) {
        Ok(_) => None,
        Err(e) => Some(format!("{e:#}")),
    }
}

/// Copies a cached table into a session with session-local identity fields adjusted.
/// Split/labels/run metadata never live in dot tables and are never copied here.
pub fn clone_table_for_session(
    cached: &DotTable,
    video_id: &str,
    person_id: &str,
) -> Result<DotTable> {
    let mut table = cached.clone();
    table.header.video_id = video_id.to_string();
    table.header.person_id = person_id.to_string();
    table
        .validate()
        .context("cached dot table invalid after session identity copy")?;
    Ok(table)
}

/// How an existing session dot table is being evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingDotMode {
    /// `skip_existing`: reuse existing session output when it matches current inputs.
    SkipExisting,
    /// `reextract_mismatched`: skip matching pose SHA, reextract mismatches.
    ReextractMismatched,
}

/// Whether an existing dot table can be skipped or must be re-extracted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingDotDecision {
    Skip,
    Reextract(ExistingDotReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingDotReason {
    MissingOrInvalid,
    PoseModelMismatch,
    SourceOrConfigChanged,
    LegacyMissingProvenance,
    InvalidProvenance,
}

/// Returns true when a valid legacy (unprovenanced) table matches the target pose model
/// SHA and may be skipped under `reextract_mismatched` without hashing the source file.
///
/// This preserves the pre-provenance behavior for existing fixtures/tables whose source
/// files may no longer be present at the recorded path. Newly extracted tables always
/// carry both provenance fields, so they cannot hit this legacy fast path.
pub fn is_legacy_pose_sha_skip(table: &DotTable, expected_pose_sha256: &str) -> bool {
    table.validate().is_ok()
        && table.header.source_video_sha256.is_none()
        && table.header.extraction_config_fingerprint.is_none()
        && table
            .header
            .pose_model_sha256
            .eq_ignore_ascii_case(expected_pose_sha256)
}

/// Decides reuse from an existing table without hashing the current source video bytes.
///
/// When the table carries source provenance, its stored source SHA-256 is substituted into
/// `inputs` so model/config provenance can still be validated while the source file may be
/// missing or moved. Legacy/partial-provenance tables keep the documented rules from
/// [`decide_existing_dot_table`] (a matching legacy pose SHA still skips under
/// `reextract_mismatched`; legacy tables re-extract once under `skip_existing`).
pub fn decide_existing_dot_table_without_source(
    existing: Option<&DotTable>,
    inputs: &ExtractionFingerprintInputs,
    mode: ExistingDotMode,
) -> ExistingDotDecision {
    let Some(table) = existing else {
        return ExistingDotDecision::Reextract(ExistingDotReason::MissingOrInvalid);
    };
    let mut decision_inputs = inputs.clone();
    if let Some(stored_source) = table.header.source_video_sha256.as_ref() {
        decision_inputs.source_video_sha256 = stored_source.clone();
    }
    decide_existing_dot_table(Some(table), &decision_inputs, mode)
}

/// Decides whether an existing validated session dot table can be reused.
///
/// Legacy dot tables predate `source_video_sha256`/`extraction_config_fingerprint`:
/// - Under `reextract_mismatched`, a matching pose SHA is known safe for that mode's
///   semantics and is skipped, preserving pre-provenance behavior and avoiding repeated
///   recomputation of legacy tables.
/// - Under `skip_existing`, a legacy table is re-extracted once so new provenance can be
///   attached; subsequent runs have provenance and reuse normally. This avoids stale
///   reuse when the source bytes or tracker/model config changed while preventing
///   repeated recomputation after migration.
/// - Partial provenance is always treated as invalid and re-extracted.
pub fn decide_existing_dot_table(
    existing: Option<&DotTable>,
    inputs: &ExtractionFingerprintInputs,
    mode: ExistingDotMode,
) -> ExistingDotDecision {
    let Some(table) = existing else {
        return ExistingDotDecision::Reextract(ExistingDotReason::MissingOrInvalid);
    };
    if table.validate().is_err() {
        return ExistingDotDecision::Reextract(ExistingDotReason::MissingOrInvalid);
    }
    let h = &table.header;
    let has_source = h.source_video_sha256.is_some();
    let has_fingerprint = h.extraction_config_fingerprint.is_some();

    match mode {
        ExistingDotMode::ReextractMismatched => {
            if !h
                .pose_model_sha256
                .eq_ignore_ascii_case(&inputs.pose_model_sha256)
            {
                return ExistingDotDecision::Reextract(ExistingDotReason::PoseModelMismatch);
            }
            match (has_source, has_fingerprint) {
                (false, false) => ExistingDotDecision::Skip,
                (true, true) => {
                    if validate_table_provenance(table, inputs).is_ok() {
                        ExistingDotDecision::Skip
                    } else {
                        ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
                    }
                }
                _ => ExistingDotDecision::Reextract(ExistingDotReason::InvalidProvenance),
            }
        }
        ExistingDotMode::SkipExisting => match (has_source, has_fingerprint) {
            (true, true) => {
                if validate_table_provenance(table, inputs).is_ok() {
                    ExistingDotDecision::Skip
                } else {
                    ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
                }
            }
            (false, false) => {
                ExistingDotDecision::Reextract(ExistingDotReason::LegacyMissingProvenance)
            }
            _ => ExistingDotDecision::Reextract(ExistingDotReason::InvalidProvenance),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use motions_core::{
        CoordinateSpace, DotTableFrame, DotTableHeader, Keypoint,
    };

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "motions_dot_cache_{label}_{}_{}_{}",
                std::process::id(),
                nanos,
                seq
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn sample_table(video_id: &str, person_id: &str, pose_sha: &str) -> DotTable {
        let skeleton = SkeletonId::Coco17;
        let header = DotTableHeader {
            video_id: video_id.to_string(),
            person_id: person_id.to_string(),
            source_fps: 30.0,
            width: 640,
            height: 480,
            duration_ms: 33,
            skeleton_id: skeleton,
            joint_names: skeleton.joint_names().iter().map(|s| s.to_string()).collect(),
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: "pose_model".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: pose_sha.to_string(),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        };
        DotTable {
            header,
            frames: vec![DotTableFrame {
                frame_index: 0,
                timestamp_ms: 0,
                person_bbox: None,
                keypoints: vec![Keypoint::new(10.0, 20.0, 0.9); skeleton.num_joints()],
            }],
        }
    }

    fn sample_inputs(source_sha: &str) -> ExtractionFingerprintInputs {
        ExtractionFingerprintInputs {
            cache_format_version: DOT_EXTRACTION_CACHE_VERSION,
            source_video_sha256: source_sha.to_string(),
            pose_model_id: "pose_model".to_string(),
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
            tracker: TrackerConfig::default(),
        }
    }

    fn stamped_table(inputs: &ExtractionFingerprintInputs, video: &str, person: &str) -> DotTable {
        let mut table = sample_table(video, person, &inputs.pose_model_sha256);
        stamp_table_provenance(&mut table, inputs).unwrap();
        table
    }

    #[test]
    fn identical_bytes_reused_across_video_ids_sessions_and_nested_roots() {
        let root = TestDir::new("reuse");
        let nested = root.path.join("sessions").join("session_0002");
        fs::create_dir_all(&nested).unwrap();
        assert_eq!(
            crate::sessions::resolve_catalog_root(&root.path),
            crate::sessions::resolve_catalog_root(&nested)
        );

        let source_sha = sha256_bytes(b"identical video bytes");
        let inputs = sample_inputs(&source_sha);
        let fp = compute_extraction_fingerprint(&inputs);
        let table_a = stamped_table(&inputs, "vid_a", "person_a");
        let published = publish_cached_dot_table(
            &crate::sessions::resolve_catalog_root(&nested),
            &inputs,
            &table_a,
        )
        .unwrap();
        assert_eq!(published, dot_cache_path(&root.path, &fp));
        assert!(published.is_file());

        let cached =
            lookup_cached_dot_table(&crate::sessions::resolve_catalog_root(&root.path), &inputs)
                .expect("cache hit from root-connected session");
        let session_b = clone_table_for_session(&cached, "vid_b", "person_b").unwrap();
        assert_eq!(session_b.header.video_id, "vid_b");
        assert_eq!(session_b.header.person_id, "person_b");
        assert_eq!(
            session_b.header.source_video_sha256,
            Some(source_sha.clone())
        );
        assert_eq!(session_b.header.extraction_config_fingerprint, Some(fp));
        assert_eq!(session_b.frames, cached.frames);
        session_b.validate().unwrap();
        // Original cached identity is untouched.
        assert_eq!(cached.header.video_id, "vid_a");
        assert_eq!(cached.header.person_id, "person_a");
    }

    #[test]
    fn changed_source_bytes_produce_new_key_and_force_reextract() {
        let sha_a = sha256_bytes(b"source bytes A");
        let sha_b = sha256_bytes(b"source bytes B");
        let inputs_a = sample_inputs(&sha_a);
        let inputs_b = sample_inputs(&sha_b);
        let fp_a = compute_extraction_fingerprint(&inputs_a);
        let fp_b = compute_extraction_fingerprint(&inputs_b);
        assert_ne!(sha_a, sha_b);
        assert_ne!(fp_a, fp_b);

        let root = TestDir::new("source_change");
        let table_a = stamped_table(&inputs_a, "vid_a", "person_a");
        publish_cached_dot_table(&root.path, &inputs_a, &table_a).unwrap();
        assert!(lookup_cached_dot_table(&root.path, &inputs_a).is_some());
        assert!(lookup_cached_dot_table(&root.path, &inputs_b).is_none());

        assert_eq!(
            decide_existing_dot_table(Some(&table_a), &inputs_b, ExistingDotMode::SkipExisting),
            ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
        );
    }

    #[test]
    fn model_decoder_tracker_joint_map_and_skeleton_changes_alter_fingerprint_and_mismatch() {
        let root = TestDir::new("config_change");
        let source_sha = sha256_bytes(b"config source");
        let base = sample_inputs(&source_sha);
        let base_fp = compute_extraction_fingerprint(&base);
        let base_table = stamped_table(&base, "vid", "person");
        publish_cached_dot_table(&root.path, &base, &base_table).unwrap();

        let mut tracker_changed = base.clone();
        tracker_changed.tracker.min_detection_score += 0.05;
        let mut pose_changed = base.clone();
        pose_changed.pose_model_sha256 = "c".repeat(64);
        let mut skeleton_changed = base.clone();
        skeleton_changed.skeleton_id = SkeletonId::Halpe26;
        let mut decoder_changed = base.clone();
        decoder_changed.decoder.output_format = OneStageFormat::SimpleKeypoints;
        let mut decoder_dims_changed = base.clone();
        decoder_dims_changed.decoder.input_width = 256;
        let mut joint_map_changed = base.clone();
        joint_map_changed.joint_map = Some(BTreeMap::from([
            ("left_shoulder".to_string(), 5usize),
            ("right_shoulder".to_string(), 6usize),
        ]));
        let mut detector_changed = base.clone();
        detector_changed.detector_model_id = Some("detector".to_string());
        detector_changed.detector_model_sha256 = Some("d".repeat(64));
        let mut version_changed = base.clone();
        version_changed.cache_format_version = DOT_EXTRACTION_CACHE_VERSION + 1;

        for variant in [
            &tracker_changed,
            &pose_changed,
            &skeleton_changed,
            &decoder_changed,
            &decoder_dims_changed,
            &joint_map_changed,
            &detector_changed,
            &version_changed,
        ] {
            let fp = compute_extraction_fingerprint(variant);
            assert_ne!(fp, base_fp);
            assert!(lookup_cached_dot_table(&root.path, variant).is_none());
            assert_eq!(
                decide_existing_dot_table(
                    Some(&base_table),
                    variant,
                    ExistingDotMode::SkipExisting
                ),
                ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
            );
        }

        // A stale table copied to another key's filename is rejected by provenance validation.
        let tracker_fp = compute_extraction_fingerprint(&tracker_changed);
        fs::create_dir_all(dot_cache_dir(&root.path)).unwrap();
        fs::write(
            dot_cache_path(&root.path, &tracker_fp),
            serde_json::to_vec(&base_table).unwrap(),
        )
        .unwrap();
        assert!(lookup_cached_dot_table(&root.path, &tracker_changed).is_none());
        assert!(publish_cached_dot_table(&root.path, &tracker_changed, &base_table).is_err());
        assert_eq!(
            decide_existing_dot_table(
                Some(&base_table),
                &tracker_changed,
                ExistingDotMode::ReextractMismatched
            ),
            ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
        );
    }

    #[test]
    fn corrupt_or_unprovenanced_cache_entries_are_rejected_then_replaced() {
        let root = TestDir::new("corrupt");
        let inputs = sample_inputs(&sha256_bytes(b"cache bytes"));
        let fp = compute_extraction_fingerprint(&inputs);
        fs::create_dir_all(dot_cache_dir(&root.path)).unwrap();
        let path = dot_cache_path(&root.path, &fp);

        // Invalid JSON is never served.
        fs::write(&path, b"{ definitely not json").unwrap();
        assert!(lookup_cached_dot_table(&root.path, &inputs).is_none());

        // Valid JSON table without provenance is also rejected.
        let legacy = sample_table("vid", "person", &inputs.pose_model_sha256);
        fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert!(lookup_cached_dot_table(&root.path, &inputs).is_none());

        // Valid table with mismatched source provenance is rejected.
        let wrong_inputs = sample_inputs(&sha256_bytes(b"different bytes"));
        let wrong_table = stamped_table(&wrong_inputs, "vid", "person");
        fs::write(&path, serde_json::to_vec(&wrong_table).unwrap()).unwrap();
        assert!(lookup_cached_dot_table(&root.path, &inputs).is_none());

        // Publishing a valid entry atomically replaces the corrupt/stale file.
        let good = stamped_table(&inputs, "vid", "person");
        publish_cached_dot_table(&root.path, &inputs, &good).unwrap();
        let hit = lookup_cached_dot_table(&root.path, &inputs).expect("valid cache hit");
        assert_eq!(hit.frames, good.frames);
        assert_eq!(hit.header.source_video_sha256, good.header.source_video_sha256);
    }

    #[test]
    fn legacy_header_compatibility_and_skip_policy() {
        let inputs = sample_inputs(&sha256_bytes(b"legacy bytes"));
        let legacy = sample_table("vid_legacy", "person_legacy", &inputs.pose_model_sha256);
        let raw = serde_json::to_string(&legacy).unwrap();
        assert!(!raw.contains("source_video_sha256"));
        assert!(!raw.contains("extraction_config_fingerprint"));
        let parsed: DotTable = serde_json::from_str(&raw).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.header.source_video_sha256, None);
        assert_eq!(parsed.header.extraction_config_fingerprint, None);

        // Matching pose SHA is preserved as a skip in reextract_mismatched mode.
        assert_eq!(
            decide_existing_dot_table(Some(&parsed), &inputs, ExistingDotMode::ReextractMismatched),
            ExistingDotDecision::Skip
        );
        // Different pose SHA still triggers reextraction.
        let mut other_pose = inputs.clone();
        other_pose.pose_model_sha256 = "e".repeat(64);
        assert_eq!(
            decide_existing_dot_table(
                Some(&parsed),
                &other_pose,
                ExistingDotMode::ReextractMismatched
            ),
            ExistingDotDecision::Reextract(ExistingDotReason::PoseModelMismatch)
        );
        // skip_existing migrates legacy tables once, then reuses once provenanced.
        assert_eq!(
            decide_existing_dot_table(Some(&parsed), &inputs, ExistingDotMode::SkipExisting),
            ExistingDotDecision::Reextract(ExistingDotReason::LegacyMissingProvenance)
        );
        let migrated = stamped_table(&inputs, "vid_legacy", "person_legacy");
        assert_eq!(
            decide_existing_dot_table(Some(&migrated), &inputs, ExistingDotMode::SkipExisting),
            ExistingDotDecision::Skip
        );

        // Partial provenance is invalid, and malformed new fields fail schema validation.
        let mut partial = parsed.clone();
        partial.header.source_video_sha256 = Some(inputs.source_video_sha256.clone());
        assert!(partial.validate().is_err());
        assert_eq!(
            decide_existing_dot_table(Some(&partial), &inputs, ExistingDotMode::SkipExisting),
            ExistingDotDecision::Reextract(ExistingDotReason::MissingOrInvalid)
        );
        let mut malformed = parsed;
        malformed.header.source_video_sha256 = Some("not-a-sha".to_string());
        malformed.header.extraction_config_fingerprint =
            Some(inputs.source_video_sha256.clone());
        assert!(malformed.validate().is_err());
    }

    #[test]
    fn verify_expected_source_unchanged_rejects_changed_and_missing_source() {
        let root = TestDir::new("source_verify");
        let source = root.path.join("clip.mp4");
        let original = b"original source bytes";
        fs::write(&source, original).unwrap();
        let inputs = sample_inputs(&sha256_bytes(original));
        verify_expected_source_unchanged(&source, &inputs).unwrap();

        fs::write(&source, b"replacement bytes written mid-extraction").unwrap();
        let err = verify_expected_source_unchanged(&source, &inputs)
            .expect_err("changed source bytes must be refused");
        let msg = format!("{err:#}");
        assert!(msg.contains("changed during extraction"), "{msg}");
        assert!(msg.contains(&inputs.source_video_sha256), "{msg}");

        fs::remove_file(&source).unwrap();
        let err =
            verify_expected_source_unchanged(&source, &inputs).expect_err("missing source must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("not found"), "{msg}");
    }

    #[test]
    fn verify_expected_model_unchanged_has_swap_parity_with_source_verification() {
        let root = TestDir::new("model_verify");
        let model = root.path.join("pose.onnx");
        let original = b"original model bytes";
        fs::write(&model, original).unwrap();
        let mut inputs = sample_inputs(&sha256_bytes(b"source bytes"));
        inputs.pose_model_sha256 = sha256_bytes(original);
        verify_expected_model_unchanged(&model, &inputs).unwrap();

        fs::write(&model, b"swapped model bytes").unwrap();
        let err = verify_expected_model_unchanged(&model, &inputs)
            .expect_err("swapped model bytes must be refused");
        let msg = format!("{err:#}");
        assert!(msg.contains("changed during extraction"), "{msg}");
        assert!(msg.contains(&inputs.pose_model_sha256), "{msg}");

        fs::remove_file(&model).unwrap();
        let err =
            verify_expected_model_unchanged(&model, &inputs).expect_err("missing model must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("not found"), "{msg}");
    }

    #[test]
    fn without_source_decision_uses_stored_provenance_and_preserves_legacy_rules() {
        let stored_source = sha256_bytes(b"stored source bytes");
        let inputs = sample_inputs(&stored_source);
        let provenanced = stamped_table(&inputs, "vid", "person");

        // Placeholder current-source SHA is deliberately different: decisions must not need it.
        let mut current = inputs.clone();
        current.source_video_sha256 = sha256_bytes(b"current bytes not hashed");

        for mode in [
            ExistingDotMode::SkipExisting,
            ExistingDotMode::ReextractMismatched,
        ] {
            assert_eq!(
                decide_existing_dot_table_without_source(Some(&provenanced), &current, mode),
                ExistingDotDecision::Skip
            );
        }

        let mut config_changed = current.clone();
        config_changed.tracker.min_detection_score += 0.05;
        assert_eq!(
            decide_existing_dot_table_without_source(
                Some(&provenanced),
                &config_changed,
                ExistingDotMode::SkipExisting
            ),
            ExistingDotDecision::Reextract(ExistingDotReason::SourceOrConfigChanged)
        );

        // Legacy tables keep the documented skip_existing migration and reextract_mismatched
        // matching-pose shortcut without consulting the placeholder source bytes.
        let legacy = sample_table("vid", "person", &inputs.pose_model_sha256);
        assert_eq!(
            decide_existing_dot_table_without_source(
                Some(&legacy),
                &current,
                ExistingDotMode::ReextractMismatched
            ),
            ExistingDotDecision::Skip
        );
        assert_eq!(
            decide_existing_dot_table_without_source(
                Some(&legacy),
                &current,
                ExistingDotMode::SkipExisting
            ),
            ExistingDotDecision::Reextract(ExistingDotReason::LegacyMissingProvenance)
        );
    }

    #[test]
    fn best_effort_cache_publication_failure_returns_warning_and_preserves_table() {
        let root = TestDir::new("best_effort_invalid_dest");
        let inputs = sample_inputs(&sha256_bytes(b"best effort source bytes"));
        let table = stamped_table(&inputs, "vid", "person");
        let before = serde_json::to_vec(&table).unwrap();

        // A regular file where the cache directory belongs fails create_dir_all without
        // relying on permission bits or root privileges.
        fs::write(dot_cache_dir(&root.path), b"not a directory").unwrap();
        assert!(publish_cached_dot_table(&root.path, &inputs, &table).is_err());
        let warning = publish_cached_dot_table_best_effort(&root.path, &inputs, &table)
            .expect("invalid cache destination must surface a warning");
        assert!(warning.contains("dot cache"), "{warning}");
        assert_eq!(serde_json::to_vec(&table).unwrap(), before);
        assert!(lookup_cached_dot_table(&root.path, &inputs).is_none());
    }

    #[test]
    fn cached_training_table_keeps_testing_sandbox_identity_local() {
        let root = TestDir::new("testing_identity");
        let inputs = sample_inputs(&sha256_bytes(b"training/testing shared bytes"));
        let original_fp = compute_extraction_fingerprint(&inputs);
        let training_table = stamped_table(&inputs, "vid_train", "person_train");
        publish_cached_dot_table(&root.path, &inputs, &training_table).unwrap();

        let cached = lookup_cached_dot_table(&root.path, &inputs).expect("shared cache hit");
        let testing_table =
            clone_table_for_session(&cached, "testvid_42", "testing_sandbox").unwrap();
        assert_eq!(testing_table.header.video_id, "testvid_42");
        assert_eq!(testing_table.header.person_id, "testing_sandbox");
        assert_ne!(testing_table.header.person_id, "person_train");
        assert_eq!(testing_table.header.pose_model_sha256, inputs.pose_model_sha256);
        assert_eq!(
            testing_table.header.extraction_config_fingerprint,
            Some(original_fp)
        );
        assert_eq!(testing_table.frames, training_table.frames);
        testing_table.validate().unwrap();
    }

    #[test]
    fn dot_cache_lock_serializes_same_fingerprint_and_second_sees_published_result() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::{Arc, mpsc};

        let root = TestDir::new("lock_serialize");
        let inputs = sample_inputs(&sha256_bytes(b"shared first-time extraction bytes"));
        let fp = compute_extraction_fingerprint(&inputs);
        let lock_path = dot_cache_lock_path(&root.path, &fp);
        assert_eq!(
            lock_path,
            dot_cache_dir(&root.path)
                .join(DOT_CACHE_LOCK_DIR_NAME)
                .join(format!("{fp}.lock"))
        );

        let guard_a = acquire_dot_cache_lock(
            &root.path,
            &inputs,
            "first_extract",
            Duration::from_secs(5),
            &|| false,
        )
        .expect("first lock handle");
        assert!(lock_path.is_file());
        let meta = dot_cache_lock_metadata_at(&lock_path).expect("lock metadata");
        assert_eq!(meta.pid, std::process::id());
        assert_eq!(meta.operation, "first_extract");

        let second_acquired = Arc::new(AtomicBool::new(false));
        let second_compute_count = Arc::new(AtomicUsize::new(0));
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let root_b = root.path.clone();
        let inputs_b = inputs.clone();
        let acquired_b = Arc::clone(&second_acquired);
        let computes_b = Arc::clone(&second_compute_count);
        let handle_b = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            let guard_b = acquire_dot_cache_lock(
                &root_b,
                &inputs_b,
                "second_extract",
                Duration::from_secs(5),
                &|| false,
            )
            .expect("second lock handle after first release");
            acquired_b.store(true, Ordering::SeqCst);
            // The second extractor must find the result published by the first and
            // therefore not run ffmpeg/ONNX computation.
            let hit = lookup_cached_dot_table(&root_b, &inputs_b);
            if let Some(table) = &hit {
                computes_b.store(table.frames.len(), Ordering::SeqCst);
            }
            drop(guard_b);
            done_tx.send(hit.is_some()).unwrap();
        });
        started_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("second thread started");
        // Give the second handle time to reach try_lock while the first still holds it.
        std::thread::sleep(Duration::from_millis(120));
        assert!(
            !second_acquired.load(Ordering::SeqCst),
            "second independent lock handle must wait while first holds the fingerprint"
        );
        assert_eq!(second_compute_count.load(Ordering::SeqCst), 0);

        // First extractor publishes its validated result while still holding the guard.
        let table = stamped_table(&inputs, "vid_first", "person_first");
        publish_cached_dot_table(&root.path, &inputs, &table).unwrap();
        assert!(lookup_cached_dot_table(&root.path, &inputs).is_some());
        assert!(
            !second_acquired.load(Ordering::SeqCst),
            "publication must not release the held lock early"
        );
        assert_eq!(second_compute_count.load(Ordering::SeqCst), 0);

        drop(guard_a);
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("second extractor completion"),
            "second extractor must see the published cache result"
        );
        handle_b.join().unwrap();
        assert!(second_acquired.load(Ordering::SeqCst));
        assert_eq!(second_compute_count.load(Ordering::SeqCst), 1);
        assert!(lock_path.is_file(), "stable lock file must not be deleted");
        assert!(
            dot_cache_lock_metadata_at(&lock_path).is_none(),
            "unlocked metadata must be cleared on guard drop"
        );
    }

    #[test]
    fn dot_cache_lock_does_not_contend_across_fingerprints_and_times_out_actionably() {
        let root = TestDir::new("lock_fingerprints");
        let inputs_a = sample_inputs(&sha256_bytes(b"fingerprint A source bytes"));
        let inputs_b = sample_inputs(&sha256_bytes(b"fingerprint B source bytes"));
        let fp_a = compute_extraction_fingerprint(&inputs_a);
        let fp_b = compute_extraction_fingerprint(&inputs_b);
        assert_ne!(fp_a, fp_b);
        assert_ne!(
            dot_cache_lock_path(&root.path, &fp_a),
            dot_cache_lock_path(&root.path, &fp_b)
        );

        let guard_a = acquire_dot_cache_lock(
            &root.path,
            &inputs_a,
            "extract_a",
            Duration::from_secs(5),
            &|| false,
        )
        .expect("hold fingerprint A lock");

        let started = Instant::now();
        let err = acquire_dot_cache_lock(
            &root.path,
            &inputs_a,
            "extract_waiting",
            Duration::from_millis(100),
            &|| false,
        )
        .err()
        .expect("same fingerprint must contend");
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(80),
            "contended wait must be bounded, elapsed={elapsed:?}"
        );
        assert!(matches!(err, DotCacheLockError::TimedOut(_)));
        let msg = err.to_string();
        assert!(msg.contains("Timed out"), "{msg}");
        assert!(msg.contains("extract_a"), "{msg}");
        assert!(msg.contains(&std::process::id().to_string()), "{msg}");
        assert!(msg.contains(&fp_a), "{msg}");
        assert!(msg.contains("retry"), "{msg}");

        // A different fingerprint has an independent lock scope and must acquire at once.
        let guard_b = acquire_dot_cache_lock(
            &root.path,
            &inputs_b,
            "extract_b",
            Duration::from_millis(100),
            &|| false,
        )
        .expect("different fingerprint must not be blocked by fingerprint A");
        assert!(dot_cache_lock_path(&root.path, &fp_b).is_file());
        drop(guard_b);
        drop(guard_a);
    }

    #[test]
    fn dot_cache_lock_wait_honors_cancellation_and_recovers_stale_unlocked_metadata() {
        let root = TestDir::new("lock_cancel_stale");
        let inputs = sample_inputs(&sha256_bytes(b"cancel/stale source bytes"));
        let fp = compute_extraction_fingerprint(&inputs);
        let lock_path = dot_cache_lock_path(&root.path, &fp);

        let guard = acquire_dot_cache_lock(
            &root.path,
            &inputs,
            "extract_holder",
            Duration::from_secs(5),
            &|| false,
        )
        .unwrap();
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let cancel_after_first = || checks.fetch_add(1, Ordering::SeqCst) >= 1;
        let err = acquire_dot_cache_lock(
            &root.path,
            &inputs,
            "extract_cancelled",
            Duration::from_secs(30),
            &cancel_after_first,
        )
        .err()
        .expect("waiter must honor cancellation");
        assert!(matches!(err, DotCacheLockError::Cancelled(_)));
        assert!(err.to_string().contains("Cancelled"), "{err}");
        drop(guard);

        // Stale metadata from a crashed process never blocks an unlocked lock file.
        let stale = DotCacheLockMetadata {
            pid: 0,
            operation: "crashed_extract".to_string(),
            acquired_at_ms: 1,
        };
        fs::write(&lock_path, serde_json::to_vec(&stale).unwrap()).unwrap();
        let fresh = acquire_dot_cache_lock(
            &root.path,
            &inputs,
            "extract_after_crash",
            Duration::from_millis(200),
            &|| false,
        )
        .expect("stale unlocked metadata must not block");
        let replaced = dot_cache_lock_metadata_at(&lock_path).expect("fresh lock metadata");
        assert_eq!(replaced.pid, std::process::id());
        assert_eq!(replaced.operation, "extract_after_crash");
        drop(fresh);
        assert!(lock_path.is_file(), "lock file remains stable after release");
        assert!(dot_cache_lock_metadata_at(&lock_path).is_none());
    }
}
