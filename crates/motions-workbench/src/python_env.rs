//! Python training environment inspection, caching, and automated setup.
//!
//! Verifies that the resolved Python interpreter actually imports every required
//! training package (`torch`, `numpy`, `onnx`, `onnxscript`, `onnxruntime`, and
//! `motions_py`), detects local GPUs, and can create/populate `training/.venv`
//! using the bundled `abi3-py311` `motions_py` wheel (or GitHub Release fallback
//! / dev-checkout `maturin develop`).

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::embedded;
use crate::is_dev_checkout;
use crate::updater;

/// Python packages required for local 3-way training and ONNX bundle export.
pub const REQUIRED_TRAINING_PACKAGES: &[&str] = &[
    "torch",
    "numpy",
    "onnx",
    "onnxscript",
    "onnxruntime",
    "motions_py",
];

const PROBE_CACHE_TTL: Duration = Duration::from_secs(30);

/// Detailed readiness report for the local Python training environment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PythonEnvStatus {
    pub ready: bool,
    pub python_exists: bool,
    pub python_path: Option<String>,
    pub venv_dir: String,
    pub python_version: Option<String>,
    pub missing_packages: Vec<String>,
    pub gpu_available: bool,
    pub gpu_name: Option<String>,
    pub nvidia_gpu_detected: bool,
    pub system_python: Option<String>,
    pub bundled_wheel: Option<String>,
    pub issue: Option<String>,
}

/// Options accepted by [`run_setup_python`] and `POST /api/environment/setup-python`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupPythonOptions {
    #[serde(default)]
    pub python_bin: Option<String>,
    /// `"auto"` | `"cpu"` | `"cuda"`
    #[serde(default = "default_cuda_mode")]
    pub cuda: String,
    #[serde(default)]
    pub recreate: bool,
}

fn default_cuda_mode() -> String {
    "auto".to_string()
}

impl Default for SetupPythonOptions {
    fn default() -> Self {
        Self {
            python_bin: None,
            cuda: default_cuda_mode(),
            recreate: false,
        }
    }
}

#[derive(Debug, Clone)]
struct ProbeResult {
    python_version: Option<String>,
    missing_packages: Vec<String>,
    gpu_available: bool,
    gpu_name: Option<String>,
    issue: Option<String>,
}

#[derive(Debug, Clone)]
struct CachedProbe {
    checked_at: Instant,
    mtime: Option<SystemTime>,
    result: ProbeResult,
}

fn probe_cache() -> &'static Mutex<HashMap<PathBuf, CachedProbe>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedProbe>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Clears cached Python probe results (call after creating/updating `.venv`).
pub fn invalidate_python_env_cache() {
    if let Ok(mut guard) = probe_cache().lock() {
        guard.clear();
    }
}

fn venv_python_path(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

/// Resolves the target venv directory (`<repo_root>/training/.venv` in a dev checkout,
/// otherwise `<data_dir>/training/.venv`).
pub fn target_venv_dir(repo_root: &Path, data_dir: &Path) -> PathBuf {
    if is_dev_checkout(repo_root) {
        repo_root.join("training").join(".venv")
    } else {
        data_dir.join("training").join(".venv")
    }
}

/// Resolves the Python interpreter path used for local training.
///
/// Order: `MOTIONS_PYTHON` env override → `<repo_root>/training/.venv` →
/// `<data_dir>/training/.venv`, supporting both Unix and Windows layouts.
pub fn resolve_training_python(repo_root: &Path, data_dir: &Path) -> PathBuf {
    if let Ok(raw) = std::env::var("MOTIONS_PYTHON") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let in_repo = venv_python_path(&repo_root.join("training").join(".venv"));
    if in_repo.is_file() {
        return in_repo;
    }
    let in_data = venv_python_path(&data_dir.join("training").join(".venv"));
    if in_data.is_file() {
        return in_data;
    }
    venv_python_path(&target_venv_dir(repo_root, data_dir))
}

fn probe_python_packages(python_path: &Path) -> ProbeResult {
    let script = r#"
import importlib.util, json, sys
pkgs = ["torch", "numpy", "onnx", "onnxscript", "onnxruntime", "motions_py"]
missing = []
for name in pkgs:
    try:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    except Exception:
        missing.append(name)
gpu_available = False
gpu_name = None
if "torch" not in missing:
    try:
        import torch
        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpu_available = True
            gpu_name = "Apple Silicon (MPS)"
    except Exception:
        if "torch" not in missing:
            missing.append("torch")
if "motions_py" not in missing:
    try:
        import motions_py
        _ = motions_py.bridge_version()
    except Exception:
        missing.append("motions_py")
ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
print(json.dumps({"version": ver, "missing": missing, "gpu_available": gpu_available, "gpu_name": gpu_name}))
"#;

    let mut cmd = Command::new(python_path);
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.args(["-c", script])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return ProbeResult {
                python_version: None,
                missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
                gpu_available: false,
                gpu_name: None,
                issue: Some(format!("Failed to run {}: {e}", python_path.display())),
            };
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return ProbeResult {
            python_version: None,
            missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
            gpu_available: false,
            gpu_name: None,
            issue: Some(format!(
                "Python probe failed ({}): {}",
                output.status,
                stderr.trim().chars().take(160).collect::<String>()
            )),
        };
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let last_line = stdout.lines().rev().find(|l| l.trim().starts_with('{')).unwrap_or("");
    let Ok(val) = serde_json::from_str::<serde_json::Value>(last_line) else {
        return ProbeResult {
            python_version: None,
            missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
            gpu_available: false,
            gpu_name: None,
            issue: Some("Could not parse Python environment probe output.".to_string()),
        };
    };

    let missing: Vec<String> = val
        .get("missing")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let issue = if missing.is_empty() {
        None
    } else {
        Some(format!("Missing Python packages: {}", missing.join(", ")))
    };

    ProbeResult {
        python_version: val.get("version").and_then(|v| v.as_str()).map(str::to_string),
        missing_packages: missing,
        gpu_available: val.get("gpu_available").and_then(|v| v.as_bool()).unwrap_or(false),
        gpu_name: val.get("gpu_name").and_then(|v| v.as_str()).map(str::to_string),
        issue,
    }
}

/// Detects an NVIDIA GPU name via `nvidia-smi` (best-effort, fast).
pub fn detect_nvidia_gpu() -> Option<String> {
    let mut cmd = Command::new("nvidia-smi");
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.args(["--query-gpu=name", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?
        .to_string();
    Some(line)
}

fn check_python_version_min_311(bin: &Path, prefix_args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(bin);
    motions_inference::configure_hidden_command(&mut cmd);
    for a in prefix_args {
        cmd.arg(a);
    }
    cmd.args([
        "-c",
        "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}') if sys.version_info >= (3,11) else sys.exit(1)",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!ver.is_empty()).then_some(ver)
}

/// Finds a system Python 3.11+ interpreter suitable for creating `training/.venv`.
pub fn detect_system_python() -> Option<(PathBuf, Vec<String>, String)> {
    let candidates: Vec<(&str, Vec<&str>)> = if cfg!(windows) {
        vec![
            ("py", vec!["-3.13"]),
            ("py", vec!["-3.12"]),
            ("py", vec!["-3.11"]),
            ("py", vec!["-3"]),
            ("python", vec![]),
            ("python3", vec![]),
        ]
    } else {
        vec![
            ("python3.13", vec![]),
            ("python3.12", vec![]),
            ("python3.11", vec![]),
            ("python3", vec![]),
            ("python", vec![]),
        ]
    };
    for (bin, args) in candidates {
        let path = PathBuf::from(bin);
        if let Some(ver) = check_python_version_min_311(&path, &args) {
            return Some((path, args.into_iter().map(str::to_string).collect(), ver));
        }
    }
    None
}

fn system_python_install_hint() -> &'static str {
    if cfg!(windows) {
        "Install Python 3.11+ (e.g. `winget install Python.Python.3.12`) and try again."
    } else if cfg!(target_os = "macos") {
        "Install Python 3.11+ (e.g. `brew install python@3.12`) and try again."
    } else {
        "Install Python 3.11+ with venv (e.g. `sudo apt install python3 python3-venv`) and try again."
    }
}

/// Inspects the local Python training environment (cached for 30s per interpreter path & mtime).
pub fn inspect_python_env(repo_root: &Path, data_dir: &Path) -> PythonEnvStatus {
    let py_path = resolve_training_python(repo_root, data_dir);
    let venv_dir = target_venv_dir(repo_root, data_dir);
    let bundled_wheel = embedded::find_bundled_motions_py_wheel(repo_root, data_dir)
        .map(|p| p.display().to_string());
    let nvidia_name = detect_nvidia_gpu();
    let system_python = detect_system_python().map(|(p, args, ver)| {
        if args.is_empty() {
            format!("{} ({ver})", p.display())
        } else {
            format!("{} {} ({ver})", p.display(), args.join(" "))
        }
    });

    if !py_path.is_file() {
        return PythonEnvStatus {
            ready: false,
            python_exists: false,
            python_path: None,
            venv_dir: venv_dir.display().to_string(),
            python_version: None,
            missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
            gpu_available: false,
            gpu_name: nvidia_name.clone(),
            nvidia_gpu_detected: nvidia_name.is_some(),
            system_python,
            bundled_wheel,
            issue: Some("Python training venv not created yet (click Set Up Python Env or run `motions setup python`).".to_string()),
        };
    }

    let mtime = fs::metadata(&py_path).and_then(|m| m.modified()).ok();
    let cached = probe_cache().lock().ok().and_then(|map| {
        map.get(&py_path).and_then(|entry| {
            if entry.checked_at.elapsed() < PROBE_CACHE_TTL && entry.mtime == mtime {
                Some(entry.result.clone())
            } else {
                None
            }
        })
    });

    let result = cached.unwrap_or_else(|| {
        let fresh = probe_python_packages(&py_path);
        if let Ok(mut map) = probe_cache().lock() {
            map.insert(
                py_path.clone(),
                CachedProbe {
                    checked_at: Instant::now(),
                    mtime,
                    result: fresh.clone(),
                },
            );
        }
        fresh
    });

    let ready = result.missing_packages.is_empty() && result.issue.is_none();
    PythonEnvStatus {
        ready,
        python_exists: true,
        python_path: Some(py_path.display().to_string()),
        venv_dir: venv_dir.display().to_string(),
        python_version: result.python_version,
        missing_packages: result.missing_packages,
        gpu_available: result.gpu_available,
        gpu_name: result.gpu_name.or_else(|| nvidia_name.clone()),
        nvidia_gpu_detected: nvidia_name.is_some(),
        system_python,
        bundled_wheel,
        issue: result.issue,
    }
}

fn run_command_streaming<F, C>(
    mut cmd: Command,
    step_label: &str,
    base_progress: f32,
    on_progress: &mut F,
    cancel_check: &C,
) -> Result<()>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to start {step_label}"))?;

    let stderr_handle = child.stderr.take().map(|err| {
        std::thread::spawn(move || {
            let mut lines = Vec::new();
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                lines.push(line);
                if lines.len() > 25 {
                    lines.remove(0);
                }
            }
            lines
        })
    });

    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if cancel_check() {
                let _ = child.kill();
                let _ = child.wait();
                bail!("Python setup cancelled");
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let short: String = trimmed.chars().take(120).collect();
                on_progress(base_progress, &format!("{step_label}: {short}"));
            }
        }
    }

    let status = child
        .wait()
        .with_context(|| format!("failed waiting for {step_label}"))?;
    let tail = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default()
        .join(" | ");
    if !status.success() {
        let short_tail: String = tail.chars().take(240).collect();
        bail!("{step_label} failed ({status}): {short_tail}");
    }
    Ok(())
}

fn match_wheel_asset_name<'a>(
    assets: &'a [updater::ReleaseAsset],
    os: &str,
    arch: &str,
) -> Option<&'a updater::ReleaseAsset> {
    let arch_tokens: &[&str] = match arch {
        "x86_64" => &["x86_64", "amd64"],
        "aarch64" => &["aarch64", "arm64"],
        other => &[other],
    };
    let os_tokens: &[&str] = match os {
        "windows" => &["win_amd64", "win"],
        "macos" => &["macosx"],
        "linux" => &["manylinux", "linux"],
        other => &[other],
    };
    assets.iter().find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower.starts_with("motions_py-")
            && lower.ends_with(".whl")
            && os_tokens.iter().any(|t| lower.contains(t))
            && arch_tokens.iter().any(|t| lower.contains(t))
    })
}

fn try_download_motions_py_wheel<F, C>(
    data_dir: &Path,
    on_progress: &mut F,
    cancel_check: &C,
) -> Result<Option<PathBuf>>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let base = updater::update_base_url_override();
    let release = updater::fetch_release(base.as_deref(), None)?;
    let Some(wheel_asset) =
        match_wheel_asset_name(&release.assets, std::env::consts::OS, std::env::consts::ARCH)
    else {
        return Ok(None);
    };
    let Some(sums_asset) = release.assets.iter().find(|a| a.name == "SHA256SUMS.txt") else {
        bail!(
            "release {} is missing SHA256SUMS.txt; refusing unverified motions_py wheel download",
            release.tag_name
        );
    };
    let checksum_text = updater::fetch_checksum_text(&sums_asset.browser_download_url)?;
    let map = updater::parse_sha256sums(&checksum_text);
    let Some(expected_sha) = map.get(&wheel_asset.name).cloned() else {
        bail!(
            "SHA256SUMS.txt has no checksum entry for '{}'; refusing unverified wheel",
            wheel_asset.name
        );
    };
    let dest = data_dir
        .join("training")
        .join("wheels")
        .join(&wheel_asset.name);
    on_progress(0.78, &format!("Downloading verified {}", wheel_asset.name));
    updater::download_and_verify_asset(
        &wheel_asset.browser_download_url,
        &dest,
        &expected_sha,
        |frac, msg| on_progress(0.78 + frac * 0.1, msg),
        cancel_check,
    )?;
    Ok(Some(dest))
}

/// Creates/updates the local `training/.venv`, installs PyTorch (CUDA/MPS/CPU),
/// training requirements, and `motions_py`, then verifies all imports succeed.
pub fn run_setup_python<F, C>(
    repo_root: &Path,
    data_dir: &Path,
    opts: &SetupPythonOptions,
    mut on_progress: F,
    cancel_check: C,
) -> Result<PythonEnvStatus>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    if cancel_check() {
        bail!("Python setup cancelled");
    }

    if !is_dev_checkout(repo_root) {
        embedded::materialize_runtime_files(repo_root)?;
    }

    let venv_dir = target_venv_dir(repo_root, data_dir);
    let venv_py = venv_python_path(&venv_dir);

    let (base_bin, base_args, base_ver) = if let Some(raw) = opts
        .python_bin
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(raw);
        let ver = check_python_version_min_311(&p, &[]).ok_or_else(|| {
            anyhow::anyhow!(
                "Specified Python '{}' is missing or older than 3.11. {}",
                raw,
                system_python_install_hint()
            )
        })?;
        (p, Vec::new(), ver)
    } else {
        detect_system_python().ok_or_else(|| {
            anyhow::anyhow!("Python 3.11+ was not found. {}", system_python_install_hint())
        })?
    };

    if opts.recreate && venv_dir.exists() {
        on_progress(0.05, "Removing existing training venv...");
        fs::remove_dir_all(&venv_dir)
            .with_context(|| format!("failed removing {}", venv_dir.display()))?;
    }

    if !venv_py.is_file() {
        if let Some(parent) = venv_dir.parent() {
            fs::create_dir_all(parent)?;
        }
        on_progress(
            0.08,
            &format!(
                "Creating training venv with Python {base_ver} at {}...",
                venv_dir.display()
            ),
        );
        let mut cmd = Command::new(&base_bin);
        for a in &base_args {
            cmd.arg(a);
        }
        cmd.args(["-m", "venv"]).arg(&venv_dir);
        run_command_streaming(cmd, "Create venv", 0.1, &mut on_progress, &cancel_check)?;
    }

    if cancel_check() {
        bail!("Python setup cancelled");
    }

    // Best-effort pip upgrade.
    let mut pip_up = Command::new(&venv_py);
    pip_up.args(["-m", "pip", "install", "--upgrade", "pip"]);
    let _ = run_command_streaming(pip_up, "Upgrade pip", 0.18, &mut on_progress, &cancel_check);

    // Install PyTorch (CUDA on NVIDIA Linux/Windows when requested or auto, else CPU/MPS).
    let cuda_mode = opts.cuda.trim().to_ascii_lowercase();
    let has_nvidia = detect_nvidia_gpu().is_some();
    let try_cuda = cuda_mode == "cuda"
        || (cuda_mode == "auto"
            && cfg!(any(target_os = "windows", target_os = "linux"))
            && has_nvidia);

    if try_cuda {
        on_progress(0.25, "Installing PyTorch with CUDA support...");
        let mut cmd = Command::new(&venv_py);
        cmd.args([
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
            "torch",
        ]);
        if let Err(err) =
            run_command_streaming(cmd, "Install PyTorch (CUDA)", 0.35, &mut on_progress, &cancel_check)
        {
            if cuda_mode == "cuda" {
                return Err(err);
            }
            on_progress(
                0.42,
                "CUDA PyTorch install failed; falling back to CPU PyTorch...",
            );
            let mut cpu_cmd = Command::new(&venv_py);
            cpu_cmd.args([
                "-m",
                "pip",
                "install",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "torch",
            ]);
            run_command_streaming(
                cpu_cmd,
                "Install PyTorch (CPU)",
                0.45,
                &mut on_progress,
                &cancel_check,
            )?;
        }
    } else if cfg!(target_os = "macos") && cuda_mode == "auto" {
        on_progress(0.25, "Installing PyTorch (with Apple Silicon MPS support)...");
        let mut cmd = Command::new(&venv_py);
        cmd.args(["-m", "pip", "install", "torch"]);
        run_command_streaming(cmd, "Install PyTorch", 0.38, &mut on_progress, &cancel_check)?;
    } else {
        on_progress(0.25, "Installing PyTorch (CPU)...");
        let mut cmd = Command::new(&venv_py);
        cmd.args([
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch",
        ]);
        run_command_streaming(
            cmd,
            "Install PyTorch (CPU)",
            0.38,
            &mut on_progress,
            &cancel_check,
        )?;
    }

    if cancel_check() {
        bail!("Python setup cancelled");
    }

    // Install core training dependencies (lean: skip maturin/pytest when a prebuilt wheel exists).
    let bundled_wheel = embedded::find_bundled_motions_py_wheel(repo_root, data_dir);
    let core_pkgs = [
        "numpy>=2.0",
        "onnx>=1.16",
        "onnxscript>=0.2",
        "onnxruntime>=1.19",
    ];
    on_progress(0.58, "Installing numpy, onnx, onnxscript, onnxruntime...");
    let mut deps_cmd = Command::new(&venv_py);
    deps_cmd.args(["-m", "pip", "install"]).args(core_pkgs);
    run_command_streaming(deps_cmd, "Install deps", 0.65, &mut on_progress, &cancel_check)?;

    if cancel_check() {
        bail!("Python setup cancelled");
    }

    // Install `motions_py`: bundled wheel -> dev checkout maturin -> GitHub Release wheel.
    let motions_py_manifest = repo_root.join("crates").join("motions-py").join("Cargo.toml");
    if let Some(wheel) = bundled_wheel {
        on_progress(
            0.78,
            &format!("Installing bundled {}...", wheel.display()),
        );
        let mut cmd = Command::new(&venv_py);
        cmd.args(["-m", "pip", "install", "--force-reinstall"]).arg(&wheel);
        run_command_streaming(
            cmd,
            "Install motions_py wheel",
            0.85,
            &mut on_progress,
            &cancel_check,
        )?;
    } else if motions_py_manifest.is_file() {
        on_progress(0.75, "Building motions_py from local source with maturin...");
        let mut mat_inst = Command::new(&venv_py);
        mat_inst.args(["-m", "pip", "install", "maturin>=1.7,<2.0"]);
        run_command_streaming(
            mat_inst,
            "Install maturin",
            0.78,
            &mut on_progress,
            &cancel_check,
        )?;
        let maturin_bin = if cfg!(windows) {
            venv_dir.join("Scripts").join("maturin.exe")
        } else {
            venv_dir.join("bin").join("maturin")
        };
        let mut build_cmd = Command::new(&maturin_bin);
        build_cmd
            .args(["develop", "--release", "--manifest-path"])
            .arg(&motions_py_manifest)
            .env("VIRTUAL_ENV", &venv_dir);
        run_command_streaming(
            build_cmd,
            "Build motions_py",
            0.86,
            &mut on_progress,
            &cancel_check,
        )?;
    } else if let Some(downloaded) =
        try_download_motions_py_wheel(data_dir, &mut on_progress, &cancel_check)?
    {
        let mut cmd = Command::new(&venv_py);
        cmd.args(["-m", "pip", "install", "--force-reinstall"])
            .arg(&downloaded);
        run_command_streaming(
            cmd,
            "Install motions_py wheel",
            0.9,
            &mut on_progress,
            &cancel_check,
        )?;
    } else {
        bail!(
            "No bundled or released motions_py wheel found for {}-{}. Download a release containing motions_py-*.whl or build crates/motions-py with maturin.",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }

    invalidate_python_env_cache();
    let status = inspect_python_env(repo_root, data_dir);
    if !status.ready {
        bail!(
            "Python setup finished but environment check still failed: {}",
            status
                .issue
                .unwrap_or_else(|| "unknown verification error".to_string())
        );
    }
    on_progress(1.0, "Python training environment ready");
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_wheel_asset_selects_platform_specific_abi3_wheel() {
        let assets = vec![
            updater::ReleaseAsset {
                name: "motions_py-0.1.0-cp311-abi3-manylinux_2_34_x86_64.whl".into(),
                browser_download_url: "https://example.invalid/linux.whl".into(),
                size: 100,
            },
            updater::ReleaseAsset {
                name: "motions_py-0.1.0-cp311-abi3-win_amd64.whl".into(),
                browser_download_url: "https://example.invalid/win.whl".into(),
                size: 100,
            },
            updater::ReleaseAsset {
                name: "motions_py-0.1.0-cp311-abi3-macosx_11_0_arm64.whl".into(),
                browser_download_url: "https://example.invalid/mac.whl".into(),
                size: 100,
            },
        ];
        assert_eq!(
            match_wheel_asset_name(&assets, "linux", "x86_64").map(|a| a.name.as_str()),
            Some("motions_py-0.1.0-cp311-abi3-manylinux_2_34_x86_64.whl")
        );
        assert_eq!(
            match_wheel_asset_name(&assets, "windows", "x86_64").map(|a| a.name.as_str()),
            Some("motions_py-0.1.0-cp311-abi3-win_amd64.whl")
        );
        assert_eq!(
            match_wheel_asset_name(&assets, "macos", "aarch64").map(|a| a.name.as_str()),
            Some("motions_py-0.1.0-cp311-abi3-macosx_11_0_arm64.whl")
        );
        assert!(match_wheel_asset_name(&assets, "macos", "x86_64").is_none());
    }
}
