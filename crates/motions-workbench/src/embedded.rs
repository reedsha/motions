//! Embedded offline UI assets, starter rubrics, and training scripts.
//!
//! When running from a source checkout where `ui/index.html` exists on disk,
//! the server serves `ui/` directly so frontend edits show up immediately on
//! browser refresh. Outside a checkout (the standalone `motions` binary), these
//! compile-time assets power the full browser UI and seed writable `rubrics/`
//! and `training/` folders under the user data directory.

use std::fs;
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

/// Materializes embedded starter rubrics and training scripts under `target_root`.
///
/// - `rubrics/*.json` are written **only when missing**, preserving any user or
///   calibration edits (such as `auto_label_enabled` toggles).
/// - `training/*.py` and `requirements.txt` are refreshed whenever missing or
///   different from the embedded version, without touching `.venv/` or `artifacts/`.
pub fn materialize_runtime_files(target_root: &Path) -> Result<()> {
    let rubrics_dir = target_root.join("rubrics");
    let training_dir = target_root.join("training");
    fs::create_dir_all(&rubrics_dir)
        .with_context(|| format!("failed to create rubrics dir {}", rubrics_dir.display()))?;
    fs::create_dir_all(&training_dir)
        .with_context(|| format!("failed to create training dir {}", training_dir.display()))?;

    for (name, bytes) in EMBEDDED_RUBRIC_FILES {
        let dst = rubrics_dir.join(name);
        if !dst.exists() {
            fs::write(&dst, bytes)
                .with_context(|| format!("failed to write rubric {}", dst.display()))?;
        }
    }

    for (name, bytes) in EMBEDDED_TRAINING_FILES {
        let dst = training_dir.join(name);
        let unchanged = fs::read(&dst).ok().as_deref() == Some(*bytes);
        if !unchanged {
            fs::write(&dst, bytes)
                .with_context(|| format!("failed to write training script {}", dst.display()))?;
        }
    }

    Ok(())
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
    fn materialize_preserves_rubric_edits_and_refreshes_training_scripts() {
        let base = std::env::temp_dir().join(format!(
            "motions_embedded_mat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        materialize_runtime_files(&base).expect("first materialize");
        let squat_path = base.join("rubrics/squat.json");
        let train_path = base.join("training/train_and_eval.py");
        assert!(squat_path.is_file());
        assert!(train_path.is_file());

        // Simulate user/calibration edit on a rubric and stale training script.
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

        let _ = fs::remove_dir_all(&base);
    }
}
