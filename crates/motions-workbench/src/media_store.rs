//! Bounded, content-addressed raw media storage shared across a session catalog.
//!
//! Global media blobs live under `<catalog_root>/media_blobs/<sha256>` and are
//! published from unique temporary files after SHA-256 verification. Each session
//! owns a separate hardlink (or copy fallback) under its `videos/` or
//! `testing_videos/` directory so deleting one session entry never removes the
//! shared blob or another session's link.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use motions_inference::{sha256_bytes, sha256_file, verify_sha256_file};

use crate::state::StorageOrigin;

/// Directory name of the catalog-wide content-addressed raw media store.
pub const MEDIA_BLOBS_DIR_NAME: &str = "media_blobs";

static MEDIA_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result of ingesting media bytes into the content-addressed store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestedMedia {
    pub sha256: String,
    pub blob_path: PathBuf,
}

/// How a session-local media file was materialized from the verified global blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionLinkKind {
    Hardlink,
    Copy,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Normalizes and validates a full lowercase 64-hex SHA-256 digest.
pub fn normalize_sha256_hex(raw: &str) -> Result<String> {
    let sha = raw.trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA-256 digest: {raw}");
    }
    Ok(sha)
}

/// Catalog-wide raw media blob directory.
pub fn media_blobs_dir(catalog_root: &Path) -> PathBuf {
    catalog_root.join(MEDIA_BLOBS_DIR_NAME)
}

/// Deterministic content-addressed global blob path `<catalog_root>/media_blobs/<sha256>`.
pub fn media_blob_path(catalog_root: &Path, sha256: &str) -> Result<PathBuf> {
    let sha = normalize_sha256_hex(sha256)?;
    Ok(media_blobs_dir(catalog_root).join(sha))
}

/// Extracts a normalized SHA-256 from a valid content-addressed blob filename.
pub fn media_blob_sha256_from_name(name: &str) -> Option<String> {
    normalize_sha256_hex(name).ok()
}

/// Creates a collision-resistant temporary file in `dir` using an exclusive create.
///
/// The filename includes the process id, timestamp, monotonic counter, and retry
/// attempt so concurrent writers and separate processes never share a temp path.
pub fn create_unique_media_temp_file(dir: &Path, prefix: &str) -> Result<(PathBuf, fs::File)> {
    fs::create_dir_all(dir)
        .with_context(|| format!("create media temp directory {}", dir.display()))?;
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
        "media".to_string()
    } else {
        safe_prefix
    };
    for attempt in 0..100u32 {
        let seq = MEDIA_TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = dir.join(format!(
            ".{safe_prefix}.{}.{}.{}.{}.tmp",
            std::process::id(),
            now_ms(),
            seq,
            attempt
        ));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("create unique media temp file in {}", dir.display()));
            }
        }
    }
    bail!(
        "could not allocate a unique media temp file in {} after 100 attempts",
        dir.display()
    )
}

/// Atomically publishes a verified temporary file as `<catalog_root>/media_blobs/<sha256>`.
///
/// Concurrent publishers race safely because every candidate is verified against
/// the same SHA-256 and the final rename is atomic. An already-published verified
/// blob wins; corrupt leftovers are replaced only after verification fails.
pub fn publish_verified_blob(catalog_root: &Path, sha256: &str, temp_path: &Path) -> Result<PathBuf> {
    let sha = normalize_sha256_hex(sha256)?;
    let blobs_dir = media_blobs_dir(catalog_root);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("create media blobs dir {}", blobs_dir.display()))?;
    let target = blobs_dir.join(&sha);
    let remove_temp = |temp: &Path| {
        if temp != target.as_path() {
            let _ = fs::remove_file(temp);
        }
    };
    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
        remove_temp(temp_path);
        return Ok(target);
    }
    if let Err(e) = verify_sha256_file(temp_path, &sha) {
        remove_temp(temp_path);
        bail!(
            "refusing to publish unverified media blob {}: {e}",
            temp_path.display()
        );
    }
    for attempt in 0..4 {
        match crate::sessions::atomic_replace_file(temp_path, &target) {
            Ok(()) => return Ok(target),
            Err(first_err) => {
                if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
                    remove_temp(temp_path);
                    return Ok(target);
                }
                if attempt < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
                        remove_temp(temp_path);
                        return Ok(target);
                    }
                    continue;
                }
                remove_temp(temp_path);
                return Err(first_err).with_context(|| {
                    format!(
                        "publish verified media blob {} -> {}",
                        temp_path.display(),
                        target.display()
                    )
                });
            }
        }
    }
    remove_temp(temp_path);
    bail!(
        "failed to publish verified media blob at {} after concurrent updates",
        target.display()
    )
}

fn sync_file(path: &Path) -> Result<()> {
    OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|file| file.sync_all())
        .with_context(|| format!("sync media temp {}", path.display()))
}

/// Ingests raw bytes, computing SHA-256 once, deduplicating globally, and
/// publishing only after a verified temp write.
pub fn ingest_blob_bytes(catalog_root: &Path, bytes: &[u8]) -> Result<IngestedMedia> {
    let sha = sha256_bytes(bytes);
    let blobs_dir = media_blobs_dir(catalog_root);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("create media blobs dir {}", blobs_dir.display()))?;
    let target = blobs_dir.join(&sha);
    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
        return Ok(IngestedMedia {
            sha256: sha,
            blob_path: target,
        });
    }
    let (temp_path, mut temp_file) = create_unique_media_temp_file(&blobs_dir, "ingest")?;
    if let Err(e) = temp_file.write_all(bytes).and_then(|_| temp_file.sync_all()) {
        drop(temp_file);
        let _ = fs::remove_file(&temp_path);
        return Err(e).with_context(|| {
            format!(
                "write media bytes to temp {}",
                temp_path.display()
            )
        });
    }
    drop(temp_file);
    let published = match publish_verified_blob(catalog_root, &sha, &temp_path) {
        Ok(path) => path,
        Err(e) => {
            let _ = fs::remove_file(&temp_path);
            return Err(e);
        }
    };
    Ok(IngestedMedia {
        sha256: sha,
        blob_path: published,
    })
}

/// Copies a local source file into the content-addressed store with a known
/// full-source SHA-256. The source is never moved or removed.
pub fn ingest_blob_from_source_with_sha(
    catalog_root: &Path,
    source: &Path,
    sha256: &str,
) -> Result<PathBuf> {
    let sha = normalize_sha256_hex(sha256)?;
    let blobs_dir = media_blobs_dir(catalog_root);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("create media blobs dir {}", blobs_dir.display()))?;
    let target = blobs_dir.join(&sha);
    if target.is_file() && verify_sha256_file(&target, &sha).is_ok() {
        return Ok(target);
    }
    let (temp_path, temp_file) = create_unique_media_temp_file(&blobs_dir, "ingest")?;
    drop(temp_file);
    if let Err(e) = fs::copy(source, &temp_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(e).with_context(|| {
            format!(
                "copy media source {} to temp {}",
                source.display(),
                temp_path.display()
            )
        });
    }
    if let Err(e) = sync_file(&temp_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(e);
    }
    if let Err(e) = verify_sha256_file(&temp_path, &sha) {
        let _ = fs::remove_file(&temp_path);
        bail!(
            "source media {} changed while being ingested (expected SHA-256 {}): {e}",
            source.display(),
            sha
        );
    }
    match publish_verified_blob(catalog_root, &sha, &temp_path) {
        Ok(path) => Ok(path),
        Err(e) => {
            let _ = fs::remove_file(&temp_path);
            Err(e)
        }
    }
}

/// Hashes a local source file once and ingests it into the content-addressed store.
pub fn ingest_blob_from_source(catalog_root: &Path, source: &Path) -> Result<IngestedMedia> {
    if !source.is_file() {
        bail!("media source file not found: {}", source.display());
    }
    let sha = sha256_file(source)
        .with_context(|| format!("hash source media {}", source.display()))?;
    let blob_path = ingest_blob_from_source_with_sha(catalog_root, source, &sha)?;
    Ok(IngestedMedia {
        sha256: sha,
        blob_path,
    })
}

/// Produces a path-safe filename that keeps only a bounded safe extension.
pub fn safe_media_filename(input: &str) -> String {
    let normalized = input.replace('\\', "/");
    let leaf = normalized.rsplit('/').next().unwrap_or("").trim();
    let leaf = if leaf.is_empty() || leaf == "." || leaf == ".." {
        "video"
    } else {
        leaf
    };
    let (raw_stem, raw_ext) = match leaf.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && is_safe_extension(ext) => (stem, Some(ext)),
        _ => (leaf, None),
    };
    let stem = sanitize_component(raw_stem, 80);
    let stem = if stem.is_empty() {
        "video".to_string()
    } else {
        stem
    };
    match raw_ext.map(|ext| ext.to_ascii_lowercase()) {
        Some(ext) if !ext.is_empty() => format!("{stem}.{ext}"),
        _ => stem,
    }
}

fn is_safe_extension(ext: &str) -> bool {
    !ext.is_empty() && ext.len() <= 16 && ext.chars().all(|c| c.is_ascii_alphanumeric())
}

fn sanitize_component(input: &str, max_len: usize) -> String {
    let sanitized: String = input
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(max_len)
        .collect();
    sanitized.trim_matches('.').to_string()
}

/// Builds the session-owned local filename `<video_id>_<safe filename>`.
pub fn session_link_path(session_video_dir: &Path, video_id: &str, filename: &str) -> PathBuf {
    let safe_id = sanitize_component(video_id, 64);
    let safe_id = if safe_id.is_empty() {
        "video".to_string()
    } else {
        safe_id
    };
    let safe_name = safe_media_filename(filename);
    session_video_dir.join(format!("{safe_id}_{safe_name}"))
}

fn install_session_media_link_with<F>(
    blob_path: &Path,
    target: &Path,
    hard_link: F,
) -> Result<SessionLinkKind>
where
    F: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    let parent = target
        .parent()
        .context("session media target has no parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create session media dir {}", parent.display()))?;
    if target.exists() {
        bail!(
            "session media target already exists: {}",
            target.display()
        );
    }
    match hard_link(blob_path, target) {
        Ok(()) => Ok(SessionLinkKind::Hardlink),
        Err(link_err) => {
            if target.exists() {
                bail!(
                    "session media target already exists: {} ({link_err})",
                    target.display()
                );
            }
            let (temp_path, temp_file) = create_unique_media_temp_file(parent, "media_link")?;
            drop(temp_file);
            if let Err(e) = fs::copy(blob_path, &temp_path) {
                let _ = fs::remove_file(&temp_path);
                return Err(e).with_context(|| {
                    format!(
                        "copy verified media blob {} to session temp {}",
                        blob_path.display(),
                        temp_path.display()
                    )
                });
            }
            if let Err(e) = sync_file(&temp_path) {
                let _ = fs::remove_file(&temp_path);
                return Err(e);
            }
            if let Some(sha) = blob_path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(media_blob_sha256_from_name)
                && let Err(e) = verify_sha256_file(&temp_path, &sha)
            {
                let _ = fs::remove_file(&temp_path);
                return Err(e).with_context(|| {
                    format!("verify copied session media temp {}", temp_path.display())
                });
            }
            if let Err(e) = crate::sessions::atomic_replace_file(&temp_path, target) {
                let _ = fs::remove_file(&temp_path);
                return Err(e).with_context(|| {
                    format!(
                        "publish session media copy {} -> {}",
                        temp_path.display(),
                        target.display()
                    )
                });
            }
            Ok(SessionLinkKind::Copy)
        }
    }
}

/// Creates a session-owned hardlink to a verified global blob, falling back to a
/// verified temp-copy + atomic rename when hard links are unavailable.
///
/// Callers must pass a blob that was already ingested and verified in the global
/// store; never pass a mutable external source file directly.
pub fn install_session_media_link(blob_path: &Path, target: &Path) -> Result<SessionLinkKind> {
    install_session_media_link_with(blob_path, target, |src, dst| fs::hard_link(src, dst))
}

fn path_is_canonically_within(path: &Path, root: &Path) -> bool {
    let (Ok(canon_path), Ok(canon_root)) = (fs::canonicalize(path), fs::canonicalize(root)) else {
        return false;
    };
    canon_path != canon_root && canon_path.starts_with(&canon_root)
}

/// Removes only a session-owned managed link/copy, or a legacy owned upload that
/// lacks origin metadata and is canonically contained in the session media dir.
///
/// External references and shared global media blobs are never removed.
pub fn cleanup_session_media(
    path: &Path,
    session_root: &Path,
    storage_origin: StorageOrigin,
    source_sha256: Option<&str>,
) -> bool {
    let removable = match storage_origin {
        StorageOrigin::ManagedBlobLink => true,
        StorageOrigin::ExternalReference => source_sha256.is_none(),
    };
    if !removable || !path.is_file() {
        return false;
    }
    if !path_is_canonically_within(path, session_root) {
        return false;
    }
    fs::remove_file(path).is_ok()
}

/// Lists content-addressed blobs in `media_blobs/` whose SHA-256 is not in the
/// supplied referenced set. Helpers only; no GC deletion is performed here.
pub fn unreferenced_media_blobs(
    catalog_root: &Path,
    referenced_sha256: &BTreeSet<String>,
) -> Result<Vec<PathBuf>> {
    let referenced: BTreeSet<String> = referenced_sha256
        .iter()
        .filter_map(|sha| normalize_sha256_hex(sha).ok())
        .collect();
    let blobs_dir = media_blobs_dir(catalog_root);
    if !blobs_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut unreferenced = Vec::new();
    for entry in fs::read_dir(&blobs_dir)
        .with_context(|| format!("read media blobs dir {}", blobs_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some(sha) = media_blob_sha256_from_name(name) else {
            continue;
        };
        if !referenced.contains(&sha) {
            unreferenced.push(path);
        }
    }
    unreferenced.sort();
    Ok(unreferenced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "motions_media_store_{name}_{}_{}",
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

    #[test]
    fn safe_filenames_strip_traversal_and_bound_extensions() {
        assert_eq!(safe_media_filename("../../evil.mp4"), "evil.mp4");
        assert_eq!(safe_media_filename("..\\..\\evil.MP4"), "evil.mp4");
        assert_eq!(safe_media_filename("clip.bad/extension"), "extension");
        assert_eq!(safe_media_filename("clip.mp4/../../escape.exe"), "escape.exe");
        assert_eq!(safe_media_filename("clip.abcdefghijklmnopq"), "clip.abcdefghijklmnopq");
        assert_eq!(safe_media_filename(".hidden"), "hidden");
        assert_eq!(safe_media_filename("..."), "video");
        let link = session_link_path(Path::new("/tmp/x"), "vid_1", "../../evil.mp4");
        assert_eq!(link, Path::new("/tmp/x/vid_1_evil.mp4"));
    }

    #[test]
    fn ingest_bytes_dedupes_and_verifies_corrupt_existing_blob() {
        let root = temp_root("bytes_dedupe");
        let bytes = b"identical media payload";
        let first = ingest_blob_bytes(&root, bytes).unwrap();
        let second = ingest_blob_bytes(&root, bytes).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.sha256, sha256_bytes(bytes));
        assert_eq!(
            first.blob_path,
            media_blobs_dir(&root).join(&first.sha256)
        );
        assert_eq!(fs::read(&first.blob_path).unwrap(), bytes);
        let files: Vec<_> = fs::read_dir(media_blobs_dir(&root))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "only one global blob should exist: {files:?}");

        // A corrupt existing blob is replaced by a verified publication.
        fs::write(&first.blob_path, b"corrupt").unwrap();
        let repaired = ingest_blob_bytes(&root, bytes).unwrap();
        assert_eq!(repaired.blob_path, first.blob_path);
        assert_eq!(fs::read(&first.blob_path).unwrap(), bytes);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ingest_source_hashes_once_and_rejects_changed_or_unverified_temp() {
        let root = temp_root("source_hash");
        let source = root.join("source.mp4");
        fs::write(&source, b"source bytes").unwrap();
        let expected = sha256_file(&source).unwrap();
        let ingested = ingest_blob_from_source(&root, &source).unwrap();
        assert_eq!(ingested.sha256, expected);
        assert_eq!(fs::read(&ingested.blob_path).unwrap(), b"source bytes");
        assert!(source.is_file(), "source must remain untouched");

        let wrong_sha = "0".repeat(64);
        let err = ingest_blob_from_source_with_sha(&root, &source, &wrong_sha)
            .expect_err("mismatched source SHA must fail");
        assert!(
            err.to_string().contains("changed while being ingested")
                || err.to_string().contains("unverified"),
            "err={err:#}"
        );
        // No temp or partial blob should remain.
        let files: Vec<_> = fs::read_dir(media_blobs_dir(&root))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec![expected]);

        // Publishing a corrupt temp directly refuses and removes it.
        let (bad_tmp, mut file) = create_unique_media_temp_file(&media_blobs_dir(&root), "bad").unwrap();
        file.write_all(b"corrupt").unwrap();
        drop(file);
        assert!(publish_verified_blob(&root, &wrong_sha, &bad_tmp).is_err());
        assert!(!bad_tmp.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn two_sessions_share_one_blob_with_distinct_hardlinks_and_independent_cleanup() {
        let root = temp_root("sessions_share");
        let catalog = root.join("catalog");
        let session_a = catalog.join("sessions/session_0001");
        let session_b = catalog.join("sessions/session_0002");
        let bytes = b"same content across training and testing";
        let ingested = ingest_blob_bytes(&catalog, bytes).unwrap();
        let link_a = session_link_path(&session_a.join("videos"), "vid_a", "clip.mp4");
        let link_b = session_link_path(&session_b.join("testing_videos"), "testvid_b", "other.mp4");
        assert_eq!(
            install_session_media_link(&ingested.blob_path, &link_a).unwrap(),
            SessionLinkKind::Hardlink
        );
        assert_eq!(
            install_session_media_link(&ingested.blob_path, &link_b).unwrap(),
            SessionLinkKind::Hardlink
        );
        assert_ne!(link_a, link_b);
        assert_ne!(link_a, ingested.blob_path);
        assert_ne!(link_b, ingested.blob_path);
        assert_eq!(fs::read(&link_a).unwrap(), bytes);
        assert_eq!(fs::read(&link_b).unwrap(), bytes);
        let blob_meta = fs::metadata(&ingested.blob_path).unwrap();
        let a_meta = fs::metadata(&link_a).unwrap();
        let b_meta = fs::metadata(&link_b).unwrap();
        assert_eq!(a_meta.ino(), blob_meta.ino());
        assert_eq!(b_meta.ino(), blob_meta.ino());
        assert!(blob_meta.nlink() >= 3);

        let files: Vec<_> = fs::read_dir(media_blobs_dir(&catalog))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "no duplicate global blob expected: {files:?}");

        assert!(cleanup_session_media(
            &link_a,
            &session_a.join("videos"),
            StorageOrigin::ManagedBlobLink,
            Some(&ingested.sha256),
        ));
        assert!(!link_a.exists());
        assert!(link_b.exists());
        assert!(ingested.blob_path.exists());
        assert_eq!(fs::read(&link_b).unwrap(), bytes);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn hardlink_failure_falls_back_to_atomic_copy() {
        let root = temp_root("copy_fallback");
        let catalog = root.join("catalog");
        let ingested = ingest_blob_bytes(&catalog, b"copy fallback bytes").unwrap();
        let target = session_link_path(&root.join("session/videos"), "vid_copy", "clip.mp4");
        let kind = install_session_media_link_with(&ingested.blob_path, &target, |_, _| {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated hardlink failure",
            ))
        })
        .unwrap();
        assert_eq!(kind, SessionLinkKind::Copy);
        assert_eq!(fs::read(&target).unwrap(), b"copy fallback bytes");
        assert_ne!(
            fs::metadata(&target).unwrap().ino(),
            fs::metadata(&ingested.blob_path).unwrap().ino()
        );
        assert!(cleanup_session_media(
            &target,
            &root.join("session/videos"),
            StorageOrigin::ManagedBlobLink,
            Some(&ingested.sha256),
        ));
        assert!(!target.exists());
        assert!(ingested.blob_path.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cleanup_protects_external_sources_and_arbitrary_paths() {
        let root = temp_root("cleanup_policy");
        let videos = root.join("session/videos");
        let testing = root.join("session/testing_videos");
        fs::create_dir_all(&videos).unwrap();
        fs::create_dir_all(&testing).unwrap();

        let external = root.join("user_external.mp4");
        fs::write(&external, b"external").unwrap();
        assert!(!cleanup_session_media(
            &external,
            &videos,
            StorageOrigin::ExternalReference,
            Some("a".repeat(64).as_str()),
        ));
        assert!(!cleanup_session_media(
            &external,
            &videos,
            StorageOrigin::ExternalReference,
            None,
        ));
        assert!(external.is_file());

        let legacy_outside = root.join("legacy_outside.mp4");
        fs::write(&legacy_outside, b"legacy outside").unwrap();
        assert!(!cleanup_session_media(
            &legacy_outside,
            &videos,
            StorageOrigin::ExternalReference,
            None,
        ));
        assert!(legacy_outside.is_file());

        let legacy_inside = videos.join("legacy_upload.mp4");
        fs::write(&legacy_inside, b"legacy inside").unwrap();
        assert!(cleanup_session_media(
            &legacy_inside,
            &videos,
            StorageOrigin::ExternalReference,
            None,
        ));
        assert!(!legacy_inside.exists());

        let managed_outside = root.join("managed_outside.mp4");
        fs::write(&managed_outside, b"managed outside").unwrap();
        assert!(!cleanup_session_media(
            &managed_outside,
            &videos,
            StorageOrigin::ManagedBlobLink,
            Some("b".repeat(64).as_str()),
        ));
        assert!(managed_outside.is_file());

        let managed_testing = testing.join("testvid_1_clip.mp4");
        fs::write(&managed_testing, b"managed testing").unwrap();
        assert!(cleanup_session_media(
            &managed_testing,
            &testing,
            StorageOrigin::ManagedBlobLink,
            None,
        ));
        assert!(!managed_testing.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_publication_uses_unique_temps_and_one_verified_blob() {
        let root = temp_root("publication_race");
        let catalog = root.join("catalog");
        let blobs = media_blobs_dir(&catalog);
        fs::create_dir_all(&blobs).unwrap();
        let bytes = b"race-safe media bytes";
        let sha = sha256_bytes(bytes);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let catalog = catalog.clone();
            let blobs = blobs.clone();
            let sha = sha.clone();
            handles.push(std::thread::spawn(move || {
                let (tmp, mut file) = create_unique_media_temp_file(&blobs, "race").unwrap();
                assert!(
                    tmp.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .contains(&format!(".{}.", std::process::id())),
                    "temp name should include pid for cross-process uniqueness: {}",
                    tmp.display()
                );
                file.write_all(bytes).unwrap();
                file.sync_all().unwrap();
                drop(file);
                publish_verified_blob(&catalog, &sha, &tmp).unwrap()
            }));
        }
        let paths: BTreeSet<PathBuf> = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        assert_eq!(paths.len(), 1);
        let blob = paths.into_iter().next().unwrap();
        assert_eq!(blob, blobs.join(&sha));
        assert_eq!(fs::read(&blob).unwrap(), bytes);
        let files: Vec<_> = fs::read_dir(&blobs)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec![sha], "no temp leftovers expected: {files:?}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unreferenced_blob_helper_ignores_temps_and_reports_only_unreferenced_sha() {
        let root = temp_root("gc_helper");
        let catalog = root.join("catalog");
        let a = ingest_blob_bytes(&catalog, b"referenced bytes").unwrap();
        let b = ingest_blob_bytes(&catalog, b"unreferenced bytes").unwrap();
        let (tmp, _) = create_unique_media_temp_file(&media_blobs_dir(&catalog), "hidden").unwrap();
        let mut referenced = BTreeSet::new();
        referenced.insert(a.sha256.to_ascii_uppercase());
        let unreferenced = unreferenced_media_blobs(&catalog, &referenced).unwrap();
        assert_eq!(unreferenced, vec![b.blob_path]);
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_dir_all(&root);
    }
}
