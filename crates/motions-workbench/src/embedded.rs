//! Embedded offline UI assets, starter rubrics, and training scripts.
//!
//! When running from a source checkout where `ui/index.html` exists on disk,
//! the server serves `ui/` directly so frontend edits show up immediately on
//! browser refresh. Outside a checkout (the standalone `motions` binary), these
//! compile-time assets power the full browser UI and refresh writable `training/`
//! scripts under the user data directory (starter rubrics come from embedded
//! starter profiles or `<repo_root>/rubrics/` in a checkout, never seeded into
//! `<data_dir>/rubrics/`).

use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};

include!(concat!(env!("OUT_DIR"), "/embedded_assets.rs"));

/// Returns the HTTP `Content-Type` header for an embedded static asset path.
pub fn content_type_for_path(rel_path: &str) -> &'static str {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if lower.ends_with(".js") || lower.ends_with(".mjs") {
        "text/javascript; charset=utf-8"
    } else if lower.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if lower.ends_with(".json") {
        "application/json; charset=utf-8"
    } else if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".svg") {
        "image/svg+xml"
    } else if lower.ends_with(".woff2") {
        "font/woff2"
    } else if lower.ends_with(".ico") {
        "image/x-icon"
    } else {
        "application/octet-stream"
    }
}

/// Looks up an embedded UI file by request path (leading `/` optional).
///
/// Rejects path traversal attempts (`..` or `\`).
pub fn lookup_ui_asset(raw_path: &str) -> Option<(&'static [u8], &'static str)> {
    let trimmed = raw_path.trim_start_matches('/');
    if trimmed.contains("..") || trimmed.contains('\\') {
        return None;
    }
    let key = if trimmed.is_empty() {
        "index.html"
    } else {
        trimmed
    };
    EMBEDDED_UI_FILES
        .iter()
        .find(|(rel, _)| *rel == key)
        .map(|(rel, bytes)| (*bytes, content_type_for_path(rel)))
}

/// Materializes embedded training scripts under `target_root`.
///
/// - Starter rubrics are **not** written to `<target_root>/rubrics/`: in non-dev installs
///   `target_root` is `data_dir`, where `<data_dir>/rubrics/` is the Layer 2 project-override
///   directory in `profiles::load_profile_layered`, so write-once seeded files used to shadow
///   fixed starter rubrics forever. Starter rubrics resolve from `<repo_root>/rubrics/` in a
///   dev checkout or the compiled-in starter profiles (`profiles::starter_profile`).
///   Previously seeded files are archived by `profiles::migrate_legacy_data_rubrics`.
/// - `training/*.py` and `requirements.txt` are refreshed whenever missing or
///   different from the embedded version, without touching `.venv/` or `artifacts/`.
pub fn materialize_runtime_files(target_root: &Path) -> Result<()> {
    let training_dir = target_root.join("training");
    fs::create_dir_all(&training_dir)
        .with_context(|| format!("failed to create training dir {}", training_dir.display()))?;

    for (name, bytes) in EMBEDDED_TRAINING_FILES {
        let dst = training_dir.join(name);
        let unchanged = fs::read(&dst).ok().as_deref() == Some(*bytes);
        if !unchanged {
            write_atomic_replace(&dst, bytes)
                .with_context(|| format!("failed to write training script {}", dst.display()))?;
        }
    }

    if !EMBEDDED_WHEEL_FILES.is_empty() {
        let wheels_dir = training_dir.join("wheels");
        fs::create_dir_all(&wheels_dir)
            .with_context(|| format!("failed to create wheels dir {}", wheels_dir.display()))?;
        for (name, bytes) in EMBEDDED_WHEEL_FILES {
            let dst = wheels_dir.join(name);
            let unchanged = fs::read(&dst).ok().as_deref() == Some(*bytes);
            if !unchanged {
                write_atomic_replace(&dst, bytes)
                    .with_context(|| format!("failed to write wheel {}", dst.display()))?;
            }
        }
    }

    Ok(())
}

/// Writes `bytes` to a unique sibling temp file, syncs it, and atomically replaces `dst`.
/// Never deletes a valid target first, so concurrent Shared readers always see either the
/// old complete file or the new complete file, never a torn script.
fn write_atomic_replace(dst: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dst
        .parent()
        .context("runtime file destination has no parent directory")?;
    let prefix = dst
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("runtime");
    let (tmp_path, mut tmp_file) = crate::sessions::create_unique_temp_file(parent, prefix)?;
    let write_result = (|| -> Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_result {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(tmp_file);
    if let Err(e) = crate::sessions::atomic_replace_file(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "failed to atomically replace runtime file {} from {}",
                dst.display(),
                tmp_path.display()
            )
        });
    }
    Ok(())
}

/// Finds the newest bundled `motions_py-*.whl` under `<repo_root>/training/wheels`
/// or `<data_dir>/training/wheels`.
pub fn find_bundled_motions_py_wheel(repo_root: &Path, data_dir: &Path) -> Option<std::path::PathBuf> {
    let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    let mut dirs = vec![repo_root.join("training").join("wheels")];
    if data_dir != repo_root {
        dirs.push(data_dir.join("training").join("wheels"));
    }
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if path.is_file() && name.starts_with("motions_py-") && name.ends_with(".whl") {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                if best.as_ref().is_none_or(|(b_time, _)| mtime > *b_time) {
                    best = Some((mtime, path));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeds_core_ui_rubrics_and_training_files() {
        assert!(lookup_ui_asset("/").is_some());
        let (index_bytes, index_ct) = lookup_ui_asset("index.html").expect("index.html");
        assert!(index_ct.starts_with("text/html"));
        assert!(std::str::from_utf8(index_bytes).unwrap().contains("motions"));

        assert_eq!(lookup_ui_asset("/app.js").unwrap().1, "text/javascript; charset=utf-8");
        assert_eq!(lookup_ui_asset("/styles.css").unwrap().1, "text/css; charset=utf-8");
        assert_eq!(lookup_ui_asset("/assets/logo.png").unwrap().1, "image/png");
        assert!(lookup_ui_asset("../Cargo.toml").is_none());
        assert!(lookup_ui_asset("assets\\logo.png").is_none());
        assert!(lookup_ui_asset("/does-not-exist.xyz").is_none());

        for name in ["squat.json", "glute_bridge.json", "bird_dog.json"] {
            assert!(
                EMBEDDED_RUBRIC_FILES.iter().any(|(n, _)| *n == name),
                "missing embedded rubric {name}"
            );
        }
        for name in [
            "bridge.py",
            "dataset.py",
            "export_bundle.py",
            "models.py",
            "train_and_eval.py",
            "requirements.txt",
        ] {
            assert!(
                EMBEDDED_TRAINING_FILES.iter().any(|(n, _)| *n == name),
                "missing embedded training file {name}"
            );
        }
    }

    #[test]
    fn materialize_never_seeds_layer2_rubrics_and_refreshes_training_scripts() {
        let base = std::env::temp_dir().join(format!(
            "motions_embedded_mat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        materialize_runtime_files(&base).expect("first materialize");
        let squat_path = base.join("rubrics/squat.json");
        let train_path = base.join("training/train_and_eval.py");
        assert!(
            !squat_path.exists(),
            "materialize must NOT seed rubrics/*.json into data_dir (Layer 2 override collision)"
        );
        assert!(train_path.is_file());

        // Pre-existing user file in rubrics/ is never touched, while stale training scripts refresh.
        fs::create_dir_all(base.join("rubrics")).unwrap();
        let custom_rubric = r#"{"exercise_id":"squat","custom":true}"#;
        fs::write(&squat_path, custom_rubric).unwrap();
        fs::write(&train_path, "# stale").unwrap();

        // Also ensure unrelated folders like .venv and artifacts are left alone.
        let venv_marker = base.join("training/.venv/keep.txt");
        fs::create_dir_all(venv_marker.parent().unwrap()).unwrap();
        fs::write(&venv_marker, "ok").unwrap();

        materialize_runtime_files(&base).expect("second materialize");
        assert_eq!(fs::read_to_string(&squat_path).unwrap(), custom_rubric);
        assert_ne!(fs::read_to_string(&train_path).unwrap(), "# stale");
        assert_eq!(fs::read_to_string(&venv_marker).unwrap(), "ok");
        for (name, bytes) in EMBEDDED_TRAINING_FILES {
            assert_eq!(
                fs::read(base.join("training").join(name)).unwrap(),
                *bytes,
                "materialized training file {name} must be byte-identical"
            );
        }
        for (name, bytes) in EMBEDDED_WHEEL_FILES {
            assert_eq!(
                fs::read(base.join("training").join("wheels").join(name)).unwrap(),
                *bytes,
                "materialized wheel {name} must be byte-identical"
            );
        }
        assert_no_temp_leftovers(&base.join("training"));

        let _ = fs::remove_dir_all(&base);
    }

    fn assert_no_temp_leftovers(dir: &Path) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_dir() {
                if !name.starts_with('.') && name != "artifacts" {
                    assert_no_temp_leftovers(&path);
                }
                continue;
            }
            assert!(
                !name.ends_with(".tmp"),
                "temp file left behind in {}: {name}",
                dir.display()
            );
        }
    }

    #[test]
    fn atomic_runtime_writes_never_expose_torn_files_to_concurrent_readers() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let base = std::env::temp_dir().join(format!(
            "motions_embedded_atomic_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        let training_dir = base.join("training");
        fs::create_dir_all(&training_dir).unwrap();
        let target = training_dir.join("probe.py");
        let payload_a = vec![b'A'; 512 * 1024];
        let payload_b = vec![b'B'; 512 * 1024];
        write_atomic_replace(&target, &payload_a).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let target = target.clone();
            let stop = Arc::clone(&stop);
            let a = payload_a.clone();
            let b = payload_b.clone();
            readers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let bytes = fs::read(&target).expect("read runtime file");
                    assert!(
                        bytes == a || bytes == b,
                        "reader observed torn/partial runtime file (len={})",
                        bytes.len()
                    );
                }
            }));
        }
        for i in 0..120 {
            let payload = if i % 2 == 0 { &payload_b } else { &payload_a };
            write_atomic_replace(&target, payload).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for handle in readers {
            handle.join().expect("reader thread");
        }
        assert_eq!(fs::read(&target).unwrap(), payload_a);
        assert_no_temp_leftovers(&training_dir);

        let _ = fs::remove_dir_all(&base);
    }
}
