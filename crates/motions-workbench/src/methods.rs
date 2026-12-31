//! Custom training methods under `methods_contract: 1` (`ADR-035`, Slice 2).
//!
//! Methods live in `<data_dir>/methods/<name>/` with three server-controlled files:
//! `method.json`, `train.py`, and `export.py`. Python scripts are syntax-checked with
//! `python -m py_compile` (which compiles bytecode without executing user code or
//! importing third-party packages) before any live directory swap.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rubrics::is_safe_rubric_id;

pub const METHOD_CONTRACT: u32 = 1;
pub const MAX_SCRIPT_BYTES: usize = 262_144;
const PY_COMPILE_TIMEOUT: Duration = Duration::from_secs(10);
const PACKAGE_CHECK_TIMEOUT: Duration = Duration::from_secs(10);
static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MethodMetadata {
    pub method_contract: u32,
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub packages: Vec<String>,
    pub method_sha256: String,
    #[serde(default)]
    pub saved_by: String,
    #[serde(default)]
    pub saved_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MethodSummary {
    pub name: String,
    pub method_contract: u32,
    pub method_sha256: String,
    pub description: String,
    pub packages: Vec<String>,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MethodDetail {
    pub metadata: MethodMetadata,
    pub train_py: String,
    pub export_py: String,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn next_seq() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos + STAGING_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

pub fn is_valid_package_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

fn validate_method_name(name: &str) -> Result<(), String> {
    if !is_safe_rubric_id(name) {
        return Err(format!(
            "method name '{name}' is unsafe (expected non-empty ASCII letters, digits, '-' or '_')"
        ));
    }
    if name == "builtin" {
        return Err("method name 'builtin' is reserved for the built-in trainer".to_string());
    }
    Ok(())
}

/// Validates method name, script sizes, and declared Python package names.
pub fn validate_method_request(
    name: &str,
    train_py: &str,
    export_py: &str,
    packages: &[String],
) -> Result<(), String> {
    validate_method_name(name)?;
    for (label, script) in [("train.py", train_py), ("export.py", export_py)] {
        let len = script.len();
        if !(1..=MAX_SCRIPT_BYTES).contains(&len) {
            return Err(format!(
                "{label} must be 1..={MAX_SCRIPT_BYTES} UTF-8 bytes (got {len})"
            ));
        }
    }
    for pkg in packages {
        if !is_valid_package_name(pkg) {
            return Err(format!(
                "invalid package name '{pkg}' (expected 1..=64 ASCII letters, digits, '_', '.', '-')"
            ));
        }
    }
    Ok(())
}

/// Deterministic SHA-256 over the canonical method payload.
///
/// Fixed order: `export.py`, `method.json`, `train.py`; each entry is
/// `name + \0 + len + \0 + bytes`, prefixed by `method_contract:1\n`.
pub fn compute_method_sha256(
    export_py: &[u8],
    method_json_canonical: &[u8],
    train_py: &[u8],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"method_contract:1\n");
    for (name, bytes) in [
        ("export.py", export_py),
        ("method.json", method_json_canonical),
        ("train.py", train_py),
    ] {
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(bytes.len().to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(bytes);
    }
    format!("{:x}", hasher.finalize())
}

/// `method.json` bytes used for hashing: `method_sha256` is blanked so the hash
/// is not circular and can be recomputed from any saved method.
fn canonical_method_json(metadata: &MethodMetadata) -> Result<Vec<u8>, String> {
    let mut canonical = metadata.clone();
    canonical.method_sha256.clear();
    serde_json::to_vec(&canonical).map_err(|e| format!("serialize canonical method.json: {e}"))
}

fn ensure_no_symlink(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(format!("refusing symlink at {}", path.display()))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("symlink_metadata {} failed: {e}", path.display())),
    }
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("write {}: {e}", path.display()))
}

fn remove_tree_no_follow(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => fs::remove_file(path),
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Runs a Python command with a hard wall-clock timeout and captured output.
fn run_python_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output, String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to start python: {e}"))?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stdout_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stderr_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = stdout_thread.join().unwrap_or_default();
                let stderr = stderr_thread.join().unwrap_or_default();
                return Ok(Output {
                    status,
                    stdout,
                    stderr,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "python command timed out after {}s",
                        timeout.as_secs()
                    ));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("python wait failed: {e}"));
            }
        }
    }
}

fn py_compile(python_bin: &Path, staging: &Path) -> Result<(), String> {
    let mut cmd = Command::new(python_bin);
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.current_dir(staging)
        .args(["-m", "py_compile", "train.py", "export.py"]);
    let output = run_python_with_timeout(&mut cmd, PY_COMPILE_TIMEOUT)?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Err(if stderr.is_empty() {
        format!("python -m py_compile failed ({})", output.status)
    } else {
        stderr
    })
}

/// Checks package availability in one short Python process using
/// `importlib.util.find_spec` (never imports user scripts or the packages themselves).
pub fn check_method_packages(python_bin: &Path, packages: &[String]) -> Result<(), Vec<String>> {
    if packages.is_empty() {
        return Ok(());
    }
    let invalid: Vec<String> = packages
        .iter()
        .filter(|p| !is_valid_package_name(p))
        .cloned()
        .collect();
    if !invalid.is_empty() {
        return Err(invalid);
    }
    let script = r#"
import importlib.util, json, sys
missing = []
for pkg in json.loads(sys.argv[1]):
    try:
        if importlib.util.find_spec(pkg) is None:
            missing.append(pkg)
    except (ImportError, ValueError, ModuleNotFoundError):
        missing.append(pkg)
print(json.dumps(missing))
"#;
    let payload = serde_json::to_string(packages).map_err(|_| packages.to_vec())?;
    let mut cmd = Command::new(python_bin);
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.args(["-c", script, &payload]);
    let output = match run_python_with_timeout(&mut cmd, PACKAGE_CHECK_TIMEOUT) {
        Ok(out) if out.status.success() => out,
        _ => return Err(packages.to_vec()),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let missing: Vec<String> = stdout
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with('['))
        .and_then(|line| serde_json::from_str(line).ok())
        .unwrap_or_else(|| packages.to_vec());
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

/// Validates, syntax-checks, and atomically installs a custom method.
#[allow(clippy::too_many_arguments)]
pub fn save_method_atomic(
    data_dir: &Path,
    python_bin: &Path,
    name: &str,
    train_py: &str,
    export_py: &str,
    description: &str,
    packages: &[String],
    saved_by: &str,
) -> Result<MethodMetadata, String> {
    validate_method_request(name, train_py, export_py, packages)?;

    let methods_dir = data_dir.join("methods");
    ensure_no_symlink(&methods_dir)?;
    fs::create_dir_all(&methods_dir)
        .map_err(|e| format!("create methods dir {}: {e}", methods_dir.display()))?;

    let pid = std::process::id();
    let mut staging = None;
    for _ in 0..32 {
        let candidate = methods_dir.join(format!(".staging_{pid}_{}", next_seq()));
        match fs::create_dir(&candidate) {
            Ok(()) => {
                staging = Some(candidate);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "create staging dir {}: {e}",
                    candidate.display()
                ))
            }
        }
    }
    let staging = staging.ok_or_else(|| "could not allocate a fresh staging dir".to_string())?;
    let cleanup_staging = || {
        let _ = remove_tree_no_follow(&staging);
    };

    if let Err(e) = write_new_file(&staging.join("train.py"), train_py.as_bytes()) {
        cleanup_staging();
        return Err(e);
    }
    if let Err(e) = write_new_file(&staging.join("export.py"), export_py.as_bytes()) {
        cleanup_staging();
        return Err(e);
    }

    if let Err(e) = py_compile(python_bin, &staging) {
        cleanup_staging();
        return Err(format!("python syntax check failed: {e}"));
    }
    let _ = remove_tree_no_follow(&staging.join("__pycache__"));

    let mut metadata = MethodMetadata {
        method_contract: METHOD_CONTRACT,
        name: name.to_string(),
        description: description.to_string(),
        packages: packages.to_vec(),
        method_sha256: String::new(),
        saved_by: saved_by.to_string(),
        saved_at_ms: now_ms(),
    };
    let canonical = match canonical_method_json(&metadata) {
        Ok(bytes) => bytes,
        Err(e) => {
            cleanup_staging();
            return Err(e);
        }
    };
    metadata.method_sha256 = compute_method_sha256(
        export_py.as_bytes(),
        &canonical,
        train_py.as_bytes(),
    );
    let method_json = match serde_json::to_vec(&metadata) {
        Ok(bytes) => bytes,
        Err(e) => {
            cleanup_staging();
            return Err(format!("serialize method.json: {e}"));
        }
    };
    if let Err(e) = write_new_file(&staging.join("method.json"), &method_json) {
        cleanup_staging();
        return Err(e);
    }

    for file in ["method.json", "train.py", "export.py"] {
        let path = staging.join(file);
        if let Err(e) = ensure_no_symlink(&path) {
            cleanup_staging();
            return Err(e);
        }
    }

    let target = methods_dir.join(name);
    ensure_no_symlink(&target)?;
    let old = methods_dir.join(format!(".old_{pid}_{}", next_seq()));
    let had_previous = target.symlink_metadata().is_ok();
    if had_previous {
        ensure_no_symlink(&old)?;
        if let Err(e) = fs::rename(&target, &old) {
            cleanup_staging();
            return Err(format!(
                "move previous method {} -> {}: {e}",
                target.display(),
                old.display()
            ));
        }
    }
    if let Err(e) = fs::rename(&staging, &target) {
        if had_previous {
            let _ = fs::rename(&old, &target);
        }
        cleanup_staging();
        return Err(format!(
            "swap method into {}: {e}",
            target.display()
        ));
    }
    if had_previous {
        let _ = remove_tree_no_follow(&old);
    }
    Ok(metadata)
}

fn list_method_entries(data_dir: &Path) -> Vec<PathBuf> {
    let methods_dir = data_dir.join("methods");
    let Ok(entries) = fs::read_dir(&methods_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || !is_safe_rubric_id(&name) || name == "builtin" {
            continue;
        }
        if entry
            .file_type()
            .map(|t| t.is_dir() && !t.is_symlink())
            .unwrap_or(false)
        {
            out.push(path);
        }
    }
    out.sort();
    out
}

pub fn list_methods(data_dir: &Path) -> Vec<MethodSummary> {
    let mut out = Vec::new();
    for dir in list_method_entries(data_dir) {
        let meta_path = dir.join("method.json");
        if ensure_no_symlink(&dir).is_err()
            || ensure_no_symlink(&meta_path).is_err()
            || !meta_path.is_file()
        {
            continue;
        }
        let Ok(bytes) = fs::read(&meta_path) else {
            continue;
        };
        let Ok(metadata) = serde_json::from_slice::<MethodMetadata>(&bytes) else {
            continue;
        };
        let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if metadata.method_contract != METHOD_CONTRACT || metadata.name != dir_name {
            continue;
        }
        let updated_at_ms = fs::metadata(&meta_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(metadata.saved_at_ms);
        out.push(MethodSummary {
            name: metadata.name,
            method_contract: metadata.method_contract,
            method_sha256: metadata.method_sha256,
            description: metadata.description,
            packages: metadata.packages,
            updated_at_ms,
        });
    }
    out
}

pub fn load_method(data_dir: &Path, name: &str) -> Result<Option<MethodDetail>, String> {
    validate_method_name(name)?;
    let dir = data_dir.join("methods").join(name);
    ensure_no_symlink(&dir)?;
    match fs::symlink_metadata(&dir) {
        Ok(meta) if !meta.is_dir() => {
            return Err(format!("method path {} is not a directory", dir.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("stat {}: {e}", dir.display())),
        Ok(_) => {}
    }

    let mut contents = Vec::new();
    for file in ["method.json", "train.py", "export.py"] {
        let path = dir.join(file);
        ensure_no_symlink(&path)?;
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        contents.push(bytes);
    }
    let [method_json, train_py, export_py]: [Vec<u8>; 3] = contents
        .try_into()
        .map_err(|_| format!("incomplete method directory '{}'", dir.display()))?;
    let metadata: MethodMetadata = serde_json::from_slice(&method_json)
        .map_err(|e| format!("parse {}: {e}", dir.join("method.json").display()))?;
    if metadata.method_contract != METHOD_CONTRACT {
        return Err(format!(
            "method '{name}' has unsupported method_contract {} (expected {METHOD_CONTRACT})",
            metadata.method_contract
        ));
    }
    if metadata.name != name {
        return Err(format!(
            "method.json name '{}' does not match directory '{name}'",
            metadata.name
        ));
    }
    let canonical = canonical_method_json(&metadata)?;
    let actual = compute_method_sha256(&export_py, &canonical, &train_py);
    if actual != metadata.method_sha256 {
        return Err(format!(
            "method_sha256 mismatch for '{name}' (expected {}, got {actual})",
            metadata.method_sha256
        ));
    }
    Ok(Some(MethodDetail {
        metadata,
        train_py: String::from_utf8(train_py)
            .map_err(|e| format!("train.py is not valid UTF-8: {e}"))?,
        export_py: String::from_utf8(export_py)
            .map_err(|e| format!("export.py is not valid UTF-8: {e}"))?,
    }))
}

/// Copies the current method into `dest_dir` so a running training job cannot be
/// affected by later edits to `<data_dir>/methods/<name>/`.
pub fn snapshot_method_to(
    data_dir: &Path,
    name: &str,
    dest_dir: &Path,
) -> Result<MethodMetadata, String> {
    let detail = load_method(data_dir, name)?
        .ok_or_else(|| format!("method '{name}' not found"))?;
    ensure_no_symlink(dest_dir)?;
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("create snapshot dir {}: {e}", dest_dir.display()))?;
    let method_json =
        serde_json::to_vec(&detail.metadata).map_err(|e| format!("serialize method.json: {e}"))?;
    for (file, bytes) in [
        ("method.json", method_json.as_slice()),
        ("train.py", detail.train_py.as_bytes()),
        ("export.py", detail.export_py.as_bytes()),
    ] {
        let path = dest_dir.join(file);
        let _ = fs::remove_file(&path);
        fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(detail.metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "motions_methods_{label}_{}_{}",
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

    fn python_bin() -> PathBuf {
        PathBuf::from(std::env::var("PYTHON").unwrap_or_else(|_| "python3".to_string()))
    }

    const TRAIN: &str = "print('train ok')\n";
    const EXPORT: &str = "print('export ok')\n";

    fn staging_leftovers(data_dir: &Path) -> Vec<String> {
        let dir = data_dir.join("methods");
        let Ok(entries) = fs::read_dir(&dir) else {
            return Vec::new();
        };
        entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".staging_") || n.starts_with(".old_"))
            .collect()
    }

    #[test]
    fn valid_save_compiles_and_hash_is_deterministic() {
        let data = temp_dir("valid");
        let packages = vec!["json".to_string(), "numpy".to_string()];
        let meta = save_method_atomic(
            &data,
            &python_bin(),
            "my_method",
            TRAIN,
            EXPORT,
            "A test method",
            &packages,
            "agent:test",
        )
        .expect("save valid method");
        assert_eq!(meta.method_contract, 1);
        assert_eq!(meta.name, "my_method");
        assert_eq!(meta.description, "A test method");
        assert_eq!(meta.packages, packages);
        assert_eq!(meta.saved_by, "agent:test");
        assert!(meta.saved_at_ms > 0);
        assert_eq!(meta.method_sha256.len(), 64);

        let canonical = canonical_method_json(&meta).unwrap();
        assert_eq!(
            meta.method_sha256,
            compute_method_sha256(EXPORT.as_bytes(), &canonical, TRAIN.as_bytes())
        );
        assert_ne!(
            compute_method_sha256(EXPORT.as_bytes(), &canonical, b"print('other')\n"),
            meta.method_sha256
        );
        assert!(staging_leftovers(&data).is_empty());

        let list = list_methods(&data);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "my_method");
        assert_eq!(list[0].method_sha256, meta.method_sha256);
        assert_eq!(list[0].packages, packages);
        assert!(list[0].updated_at_ms > 0);

        let detail = load_method(&data, "my_method").unwrap().unwrap();
        assert_eq!(detail.metadata, meta);
        assert_eq!(detail.train_py, TRAIN);
        assert_eq!(detail.export_py, EXPORT);
        assert!(load_method(&data, "absent").unwrap().is_none());

        // Overwrite with a new version and ensure the old dir is cleaned up.
        let meta2 = save_method_atomic(
            &data,
            &python_bin(),
            "my_method",
            TRAIN,
            "print('export v2')\n",
            "v2",
            &[],
            "agent:test",
        )
        .expect("overwrite method");
        assert_ne!(meta2.method_sha256, meta.method_sha256);
        assert_eq!(list_methods(&data).len(), 1);
        assert!(staging_leftovers(&data).is_empty());
    }

    #[test]
    fn invalid_syntax_is_rejected_before_touching_live_dir() {
        let data = temp_dir("syntax");
        let err = save_method_atomic(
            &data,
            &python_bin(),
            "bad_method",
            "def broken(:\n    pass\n",
            EXPORT,
            "Bad syntax",
            &[],
            "agent:test",
        )
        .unwrap_err();
        assert!(
            err.contains("SyntaxError") || err.contains("syntax"),
            "expected compiler stderr, got: {err}"
        );
        assert!(!data.join("methods").join("bad_method").exists());
        assert!(list_methods(&data).is_empty());
        assert!(staging_leftovers(&data).is_empty());
    }

    #[test]
    fn builtin_name_is_rejected() {
        let data = temp_dir("builtin");
        assert!(validate_method_request("builtin", TRAIN, EXPORT, &[]).is_err());
        assert!(save_method_atomic(
            &data,
            &python_bin(),
            "builtin",
            TRAIN,
            EXPORT,
            "reserved",
            &[],
            "human",
        )
        .is_err());
        assert!(!data.join("methods").exists() || list_methods(&data).is_empty());
    }

    #[test]
    fn invalid_package_name_is_rejected() {
        for bad in ["", "../evil", "a b", "os;system", "a".repeat(65).as_str()] {
            let packages = vec![bad.to_string()];
            let err = validate_method_request("ok_method", TRAIN, EXPORT, &packages).unwrap_err();
            assert!(err.contains("invalid package name"), "{err}");
        }
        assert!(validate_method_request(
            "ok_method",
            TRAIN,
            EXPORT,
            &["A-z_0.9".to_string()]
        )
        .is_ok());
    }

    #[test]
    fn find_spec_check_detects_present_and_missing_packages() {
        let packages = vec![
            "json".to_string(),
            "nonexistent_pkg_xyz_123".to_string(),
        ];
        let err = check_method_packages(&python_bin(), &packages).unwrap_err();
        assert_eq!(err, vec!["nonexistent_pkg_xyz_123".to_string()]);
        assert!(check_method_packages(&python_bin(), &["json".to_string()]).is_ok());
        assert!(check_method_packages(&python_bin(), &[]).is_ok());
    }

    #[test]
    fn snapshot_is_immutable_after_live_method_changes() {
        let data = temp_dir("snapshot");
        let dest = data.join("run").join("method_snapshot");
        let meta_v1 = save_method_atomic(
            &data,
            &python_bin(),
            "snap_method",
            TRAIN,
            EXPORT,
            "v1",
            &[],
            "agent:test",
        )
        .unwrap();
        let snap_meta = snapshot_method_to(&data, "snap_method", &dest).unwrap();
        assert_eq!(snap_meta, meta_v1);

        let _meta_v2 = save_method_atomic(
            &data,
            &python_bin(),
            "snap_method",
            "print('train v2')\n",
            "print('export v2')\n",
            "v2",
            &[],
            "agent:test",
        )
        .unwrap();

        assert_eq!(fs::read_to_string(dest.join("train.py")).unwrap(), TRAIN);
        assert_eq!(fs::read_to_string(dest.join("export.py")).unwrap(), EXPORT);
        let snap_v1: MethodMetadata =
            serde_json::from_slice(&fs::read(dest.join("method.json")).unwrap()).unwrap();
        assert_eq!(snap_v1.method_sha256, meta_v1.method_sha256);

        // Verify the snapshot itself passes integrity checks as if it were live.
        let canonical = canonical_method_json(&snap_v1).unwrap();
        assert_eq!(
            snap_v1.method_sha256,
            compute_method_sha256(EXPORT.as_bytes(), &canonical, TRAIN.as_bytes())
        );
    }
}
