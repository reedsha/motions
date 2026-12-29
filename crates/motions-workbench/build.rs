//! Build-time embedder for offline `ui/`, starter `rubrics/`, and `training/*.py`.
//!
//! Generates `$OUT_DIR/embedded_assets.rs` using only `std` so the single
//! `motions` binary can serve the full web UI and materialize runtime rubrics
//! and training scripts with zero external files on disk.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};

fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_recursive(base: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>, dirs: &mut Vec<PathBuf>) {
    dirs.push(dir.to_path_buf());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    items.sort();
    for path in items {
        if path.is_dir() {
            collect_recursive(base, &path, out, dirs);
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(base)
        {
            out.push((normalize_rel_path(rel), path));
        }
    }
}

fn collect_rubrics(rubrics_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(rubrics_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("json")
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            out.push((name.to_string(), path));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn collect_training_files(training_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(training_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_py = path.extension().and_then(|e| e.to_str()) == Some("py");
        let is_req = name == "requirements.txt";
        if is_py || is_req {
            out.push((name.to_string(), path));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn collect_wheel_files(wheel_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(wheel_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("whl")
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            out.push((name.to_string(), path));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn write_table(out: &mut String, name: &str, items: &[(String, PathBuf)]) {
    let _ = writeln!(out, "pub const {name}: &[(&str, &[u8])] = &[");
    for (rel, abs) in items {
        let abs_str = abs.to_string_lossy();
        let _ = writeln!(out, "    ({rel:?}, include_bytes!({abs_str:?})),");
    }
    let _ = writeln!(out, "];\n");
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.join("../.."));

    let ui_dir = workspace_root.join("ui");
    let rubrics_dir = workspace_root.join("rubrics");
    let training_dir = workspace_root.join("training");

    let mut ui_files = Vec::new();
    let mut ui_dirs = Vec::new();
    if ui_dir.is_dir() {
        collect_recursive(&ui_dir, &ui_dir, &mut ui_files, &mut ui_dirs);
    }
    ui_files.sort_by(|a, b| a.0.cmp(&b.0));

    let rubric_files = collect_rubrics(&rubrics_dir);
    let training_files = collect_training_files(&training_dir);

    println!("cargo:rerun-if-env-changed=MOTIONS_PY_WHEEL_DIR");
    let wheel_dir = env::var_os("MOTIONS_PY_WHEEL_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| training_dir.join("wheels"));
    let wheel_files = collect_wheel_files(&wheel_dir);

    for d in [ui_dir.as_path(), rubrics_dir.as_path(), training_dir.as_path()] {
        println!("cargo:rerun-if-changed={}", d.display());
    }
    if wheel_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", wheel_dir.display());
    }
    for d in &ui_dirs {
        println!("cargo:rerun-if-changed={}", d.display());
    }
    for (_, p) in ui_files
        .iter()
        .chain(rubric_files.iter())
        .chain(training_files.iter())
        .chain(wheel_files.iter())
    {
        println!("cargo:rerun-if-changed={}", p.display());
    }

    let mut generated = String::new();
    generated.push_str("// @generated by crates/motions-workbench/build.rs\n\n");
    write_table(&mut generated, "EMBEDDED_UI_FILES", &ui_files);
    write_table(&mut generated, "EMBEDDED_RUBRIC_FILES", &rubric_files);
    write_table(&mut generated, "EMBEDDED_TRAINING_FILES", &training_files);
    write_table(&mut generated, "EMBEDDED_WHEEL_FILES", &wheel_files);

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("embedded_assets.rs"), generated)
        .expect("write embedded_assets.rs");
}
