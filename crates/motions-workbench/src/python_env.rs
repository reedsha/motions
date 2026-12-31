//! Python training environment inspection, caching, and automated setup.
//!
//! Verifies that the resolved Python interpreter actually imports every required
//! training package (`torch`, `numpy`, `onnx`, `onnxscript`, `onnxruntime`, and
//! `motions_py`), detects local GPUs, and can create/populate `training/.venv`
//! using the bundled `abi3-py311` `motions_py` wheel (or GitHub Release fallback
//! / dev-checkout `maturin develop`).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;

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

/// Known CUDA wheel channels (plus `"auto"` for option validation).
pub const KNOWN_CUDA_CHANNELS: &[&str] = &["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"];

/// Known CUDA wheel channels ordered newest-CUDA first (used by `auto` selection).
const CUDA_CHANNELS_NEWEST_FIRST: &[&str] = &["cu132", "cu130", "cu129", "cu128", "cu126", "cu124"];

/// Single server-side accelerator status rendered by every door (ADR-036).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AcceleratorStatus {
    /// `"none"` | `"detected_not_usable"` | `"usable"`.
    pub state: String,
    /// `Some("cuda")` | `Some("mps")` | `None`.
    pub kind: Option<String>,
    /// GPU/chip name (e.g. `"NVIDIA GeForce RTX 4070"`, `"Apple M2 Pro"`).
    pub name: Option<String>,
    /// Server-built human label so every door renders the same string.
    pub label: String,
    /// Plain-English explanation of state/cause.
    pub detail: String,
    /// Machine-readable remedy (`"none"` or a `setup_python` / `recheck` object).
    pub fix: serde_json::Value,
    /// Full `torch.__version__` (e.g. `"2.16.0+cpu"`).
    pub torch_version: Option<String>,
    /// `torch.version.cuda` (e.g. `"12.4"`), `None` for CPU builds.
    pub torch_cuda_build: Option<String>,
    /// Resolved/installed CUDA channel (e.g. `"cu128"`), `None` for CPU builds.
    pub cuda_channel: Option<String>,
    /// `"pass"` | `"fail"` | `"not_run"`.
    pub selftest: String,
    pub selftest_error: Option<String>,
    /// Recorded warning from an `auto` setup CPU fallback.
    pub setup_warning: Option<String>,
}

impl Default for AcceleratorStatus {
    fn default() -> Self {
        Self {
            state: "none".to_string(),
            kind: None,
            name: None,
            label: "CPU only".to_string(),
            detail: "CPU only — no supported training accelerator detected (training will run on CPU)"
                .to_string(),
            fix: json!("none"),
            torch_version: None,
            torch_cuda_build: None,
            cuda_channel: None,
            selftest: "not_run".to_string(),
            selftest_error: None,
            setup_warning: None,
        }
    }
}

/// Hardware accelerator detected independently of PyTorch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HardwareAccelerator {
    /// `Some("cuda")` for NVIDIA, `Some("mps")` for Apple silicon, `None` otherwise.
    pub kind: Option<String>,
    pub name: Option<String>,
    pub driver_version: Option<String>,
    /// Highest CUDA version the NVIDIA driver supports (e.g. `"13.0"`).
    pub driver_cuda_version: Option<String>,
    /// macOS version (e.g. `"14.5"`).
    pub macos_version: Option<String>,
    pub apple_silicon: bool,
    pub intel_mac: bool,
    /// Informational non-training display adapters detected on the host (e.g. Linux sysfs PCI
    /// VGA/3D controllers). Never used to mark an accelerator usable.
    pub display_adapters: Vec<String>,
}

/// Compact summary of the PyTorch capability portion of the probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TorchProbeSummary {
    pub torch_version: Option<String>,
    pub torch_cuda_build: Option<String>,
    pub cuda_available: bool,
    pub mps_built: bool,
    pub mps_available: bool,
    pub ready: bool,
}

/// Structured error returned when a CUDA build would downgrade the installed PyTorch.
#[derive(Debug, Clone)]
pub struct DowngradeRequiredError {
    pub installed_version: String,
    pub candidate_version: String,
    pub channel: String,
}

impl fmt::Display for DowngradeRequiredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "downgrade_requires_confirmation: installing CUDA PyTorch {} from channel {} would downgrade the installed PyTorch {}; re-run setup with allow_downgrade=true (--allow-downgrade) to install the older GPU build anyway, or keep CPU with cuda=cpu (--cuda cpu)",
            self.candidate_version, self.channel, self.installed_version
        )
    }
}

impl std::error::Error for DowngradeRequiredError {}

/// Pre-flight training device decision (ADR-036 item 6 / Default 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainDeviceDecision {
    pub ok: bool,
    /// `"cuda"` | `"mps"` | `"cpu"` to pass as `--device`.
    pub device_arg: String,
    /// Some when `auto` runs on CPU while an accelerator is detected but not usable.
    pub gpu_warning: Option<String>,
    /// `"accelerator_not_usable"` or `"invalid_device"` when `!ok`.
    pub reason_code: Option<String>,
    pub error_message: Option<String>,
    pub suggested_fix: serde_json::Value,
}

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
    #[serde(default)]
    pub accelerator: AcceleratorStatus,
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
    /// `"auto"` | `"cu124"` | `"cu126"` | `"cu128"` | `"cu129"` | `"cu130"` | `"cu132"`
    #[serde(default = "default_cuda_channel")]
    pub cuda_channel: String,
    /// Confirm installing an older GPU PyTorch build than the installed version.
    #[serde(default)]
    pub allow_downgrade: bool,
}

fn default_cuda_mode() -> String {
    "auto".to_string()
}

fn default_cuda_channel() -> String {
    "auto".to_string()
}

impl Default for SetupPythonOptions {
    fn default() -> Self {
        Self {
            python_bin: None,
            cuda: default_cuda_mode(),
            recreate: false,
            cuda_channel: default_cuda_channel(),
            allow_downgrade: false,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct ProbeResult {
    python_version: Option<String>,
    py_major_minor: Option<String>,
    missing_packages: Vec<String>,
    gpu_available: bool,
    gpu_name: Option<String>,
    issue: Option<String>,
    torch_version: Option<String>,
    torch_cuda_build: Option<String>,
    cuda_available: bool,
    cuda_device_count: u64,
    cuda_device_name: Option<String>,
    mps_built: bool,
    mps_available: bool,
}

impl ProbeResult {
    fn failed(issue: String) -> Self {
        Self {
            python_version: None,
            py_major_minor: None,
            missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
            gpu_available: false,
            gpu_name: None,
            issue: Some(issue),
            torch_version: None,
            torch_cuda_build: None,
            cuda_available: false,
            cuda_device_count: 0,
            cuda_device_name: None,
            mps_built: false,
            mps_available: false,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedProbe {
    checked_at: Instant,
    mtime: Option<SystemTime>,
    result: ProbeResult,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct SelftestCacheEntry {
    candidate: String,
    selftest: String,
    selftest_error: Option<String>,
    torch_version: Option<String>,
    torch_cuda_build: Option<String>,
    mps_built: bool,
    mps_available: bool,
    cuda_available: bool,
}

#[derive(Debug, Clone)]
struct CachedSelftest {
    #[allow(dead_code)]
    checked_at: Instant,
    result: SelftestCacheEntry,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct SetupRecord {
    setup_warning: Option<String>,
    resolved_channel: Option<String>,
}

fn probe_cache() -> &'static Mutex<HashMap<PathBuf, CachedProbe>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedProbe>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn selftest_cache() -> &'static Mutex<HashMap<PathBuf, CachedSelftest>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedSelftest>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn setup_record() -> &'static Mutex<SetupRecord> {
    static RECORD: OnceLock<Mutex<SetupRecord>> = OnceLock::new();
    RECORD.get_or_init(|| Mutex::new(SetupRecord::default()))
}

fn read_setup_record() -> SetupRecord {
    setup_record().lock().map(|g| g.clone()).unwrap_or_default()
}

fn write_setup_record(record: SetupRecord) {
    if let Ok(mut guard) = setup_record().lock() {
        *guard = record;
    }
}

/// Clears cached Python probe results (call after creating/updating `.venv`).
pub fn invalidate_python_env_cache() {
    if let Ok(mut guard) = probe_cache().lock() {
        guard.clear();
    }
    if let Ok(mut guard) = selftest_cache().lock() {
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
torch_version = None
torch_cuda_build = None
cuda_available = False
cuda_device_count = 0
cuda_device_name = None
mps_built = False
mps_available = False
if "torch" not in missing:
    try:
        import torch
        torch_version = str(torch.__version__)
        torch_cuda_build = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_count = int(torch.cuda.device_count())
            if cuda_device_count > 0:
                cuda_device_name = str(torch.cuda.get_device_name(0))
        mps = getattr(torch.backends, "mps", None)
        if mps is not None:
            try:
                mps_built = bool(mps.is_built())
            except Exception:
                mps_built = False
            try:
                mps_available = bool(mps.is_available())
            except Exception:
                mps_available = False
        if cuda_available:
            gpu_available = True
            gpu_name = cuda_device_name
        elif mps_available:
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
pm = f"{sys.version_info.major}.{sys.version_info.minor}"
print(json.dumps({
    "version": ver,
    "py_major_minor": pm,
    "missing": missing,
    "gpu_available": gpu_available,
    "gpu_name": gpu_name,
    "torch_version": torch_version,
    "torch_cuda_build": torch_cuda_build,
    "cuda_available": cuda_available,
    "cuda_device_count": cuda_device_count,
    "cuda_device_name": cuda_device_name,
    "mps_built": mps_built,
    "mps_available": mps_available,
}))
"#;

    let mut cmd = Command::new(python_path);
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.args(["-c", script])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => return ProbeResult::failed(format!("Failed to run {}: {e}", python_path.display())),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return ProbeResult::failed(format!(
            "Python probe failed ({}): {}",
            output.status,
            stderr.trim().chars().take(160).collect::<String>()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_probe_stdout(&stdout)
}

/// Pure parser for the JSON status line printed by the Python environment probe script.
fn parse_probe_stdout(stdout: &str) -> ProbeResult {
    let last_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim().starts_with('{'))
        .unwrap_or("");
    let Ok(val) = serde_json::from_str::<serde_json::Value>(last_line) else {
        return ProbeResult::failed("Could not parse Python environment probe output.".to_string());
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
        py_major_minor: val.get("py_major_minor").and_then(|v| v.as_str()).map(str::to_string),
        missing_packages: missing,
        gpu_available: val.get("gpu_available").and_then(|v| v.as_bool()).unwrap_or(false),
        gpu_name: val.get("gpu_name").and_then(|v| v.as_str()).map(str::to_string),
        issue,
        torch_version: val.get("torch_version").and_then(|v| v.as_str()).map(str::to_string),
        torch_cuda_build: val.get("torch_cuda_build").and_then(|v| v.as_str()).map(str::to_string),
        cuda_available: val.get("cuda_available").and_then(|v| v.as_bool()).unwrap_or(false),
        cuda_device_count: val.get("cuda_device_count").and_then(|v| v.as_u64()).unwrap_or(0),
        cuda_device_name: val.get("cuda_device_name").and_then(|v| v.as_str()).map(str::to_string),
        mps_built: val.get("mps_built").and_then(|v| v.as_bool()).unwrap_or(false),
        mps_available: val.get("mps_available").and_then(|v| v.as_bool()).unwrap_or(false),
    }
}

fn run_capture(bin: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(bin);
    motions_inference::configure_hidden_command(&mut cmd);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).to_string())
}

/// Pure parser for hardware-detection command outputs (unit-testable offline).
pub fn parse_hardware_outputs(
    os: &str,
    nvidia_csv: Option<&str>,
    nvidia_smi_plain: Option<&str>,
    sysctl_arm64: Option<&str>,
    sysctl_brand: Option<&str>,
    sw_vers_product: Option<&str>,
) -> HardwareAccelerator {
    let os_l = os.trim().to_ascii_lowercase();
    if os_l == "macos" || os_l == "darwin" {
        let mut hw = HardwareAccelerator {
            macos_version: sw_vers_product
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            ..HardwareAccelerator::default()
        };
        let arm = sysctl_arm64.map(str::trim).unwrap_or("");
        let brand = sysctl_brand
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if arm == "1" {
            hw.apple_silicon = true;
            hw.kind = Some("mps".to_string());
            hw.name = brand;
        } else if arm == "0" {
            hw.intel_mac = true;
        } else if let Some(brand) = brand {
            if brand.to_ascii_lowercase().starts_with("apple") {
                hw.apple_silicon = true;
                hw.kind = Some("mps".to_string());
                hw.name = Some(brand);
            } else {
                hw.intel_mac = true;
            }
        }
        return hw;
    }

    let mut hw = HardwareAccelerator::default();
    if let Some(csv) = nvidia_csv
        && let Some(line) = csv
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.to_ascii_lowercase().contains("failed"))
    {
        let mut parts = line.split(',').map(str::trim);
        if let Some(name) = parts.next().filter(|s| !s.is_empty()) {
            hw.kind = Some("cuda".to_string());
            hw.name = Some(name.to_string());
        }
        if let Some(driver) = parts.next().filter(|s| !s.is_empty()) {
            hw.driver_version = Some(driver.to_string());
        }
    }
    if hw.kind.is_some()
        && let Some(plain) = nvidia_smi_plain
    {
        hw.driver_cuda_version = extract_nvidia_smi_cuda_version(plain);
    }
    hw
}

fn extract_nvidia_smi_cuda_version(plain: &str) -> Option<String> {
    for line in plain.lines() {
        if let Some(idx) = line.find("CUDA Version:") {
            let rest = &line[idx + "CUDA Version:".len()..];
            let token = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if parse_driver_cuda_version(token).is_some() {
                return Some(token.to_string());
            }
        }
    }
    None
}

/// Parses a driver CUDA version string like `"12.8"` or `"13.0"`.
pub fn parse_driver_cuda_version(driver_cuda_str: &str) -> Option<(u32, u32)> {
    let cleaned = driver_cuda_str
        .trim()
        .trim_start_matches("CUDA Version:")
        .trim();
    let token = cleaned.split_whitespace().next()?;
    let mut parts = token.split('.');
    let major = parts
        .next()?
        .trim_matches(|c: char| !c.is_ascii_digit())
        .parse::<u32>()
        .ok()?;
    let minor = parts
        .next()?
        .trim_matches(|c: char| !c.is_ascii_digit())
        .parse::<u32>()
        .ok()?;
    Some((major, minor))
}

fn parse_pci_hex(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

/// Pure formatter for a Linux `/sys/bus/pci/devices/*` entry.
///
/// Returns `Some` only for PCI display controllers (base class `0x03`: VGA, 3D, or other
/// display), formatting vendor/device IDs for informational reporting. Returns `None` for
/// non-display classes (host bridges `0x06`, USB `0x0c`, network `0x02`, …) and invalid hex.
pub fn format_pci_display_adapter(
    class_hex: &str,
    vendor_hex: &str,
    device_hex: &str,
) -> Option<String> {
    let class = parse_pci_hex(class_hex)?;
    if (class >> 16) != 0x03 {
        return None;
    }
    let vendor = parse_pci_hex(vendor_hex)?;
    let device = parse_pci_hex(device_hex)?;
    let vendor_name = match vendor {
        0x1002 | 0x1022 => "AMD/ATI".to_string(),
        0x8086 => "Intel".to_string(),
        0x10de => "NVIDIA".to_string(),
        other => format!("Vendor 0x{other:04x}"),
    };
    Some(format!(
        "{vendor_name} display adapter (PCI {vendor:04x}:{device:04x})"
    ))
}

/// Best-effort, instant Linux display-adapter detection from sysfs (no subprocess).
fn detect_linux_display_adapters() -> Vec<String> {
    let mut adapters = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
        return adapters;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let (Ok(class), Ok(vendor), Ok(device)) = (
            std::fs::read_to_string(dir.join("class")),
            std::fs::read_to_string(dir.join("vendor")),
            std::fs::read_to_string(dir.join("device")),
        ) else {
            continue;
        };
        if let Some(label) = format_pci_display_adapter(&class, &vendor, &device)
            && !adapters.contains(&label)
        {
            adapters.push(label);
        }
    }
    adapters.sort();
    adapters
}

/// Detects local accelerator hardware (NVIDIA via `nvidia-smi`, Apple via `sysctl`/`sw_vers`).
pub fn detect_hardware() -> HardwareAccelerator {
    let os = std::env::consts::OS;
    if os == "macos" {
        let arm64 = run_capture("sysctl", &["-n", "hw.optional.arm64"]);
        let brand = run_capture("sysctl", &["-n", "machdep.cpu.brand_string"]);
        let sw_vers = run_capture("sw_vers", &["-productVersion"]);
        return parse_hardware_outputs(
            os,
            None,
            None,
            arm64.as_deref(),
            brand.as_deref(),
            sw_vers.as_deref(),
        );
    }
    let csv = run_capture(
        "nvidia-smi",
        &["--query-gpu=name,driver_version", "--format=csv,noheader"],
    );
    let plain = if csv.is_some() {
        run_capture("nvidia-smi", &[])
    } else {
        None
    };
    let mut hw =
        parse_hardware_outputs(os, csv.as_deref(), plain.as_deref(), None, None, None);
    if os == "linux" {
        // Informational only; build_accelerator_status uses these solely in the CPU-only branch.
        hw.display_adapters = detect_linux_display_adapters();
    }
    hw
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

fn probe_cached(py_path: &Path, mtime: Option<SystemTime>, force: bool) -> ProbeResult {
    if !force {
        let cached = probe_cache().lock().ok().and_then(|map| {
            map.get(py_path).and_then(|entry| {
                if entry.checked_at.elapsed() < PROBE_CACHE_TTL && entry.mtime == mtime {
                    Some(entry.result.clone())
                } else {
                    None
                }
            })
        });
        if let Some(result) = cached {
            return result;
        }
    }
    let fresh = probe_python_packages(py_path);
    if let Ok(mut map) = probe_cache().lock() {
        map.insert(
            py_path.to_path_buf(),
            CachedProbe {
                checked_at: Instant::now(),
                mtime,
                result: fresh.clone(),
            },
        );
    }
    fresh
}

fn store_selftest_cache(py_path: &Path, entry: &SelftestCacheEntry) {
    if let Ok(mut map) = selftest_cache().lock() {
        map.insert(
            py_path.to_path_buf(),
            CachedSelftest {
                checked_at: Instant::now(),
                result: entry.clone(),
            },
        );
    }
}

fn selftest_candidate(hw: &HardwareAccelerator, probe: &ProbeResult) -> String {
    if hw.kind.as_deref() == Some("cuda") || probe.cuda_available {
        "cuda".to_string()
    } else if hw.kind.as_deref() == Some("mps") || probe.mps_available {
        "mps".to_string()
    } else {
        "cpu".to_string()
    }
}

fn evaluate_python_env(repo_root: &Path, data_dir: &Path, force: bool) -> PythonEnvStatus {
    let py_path = resolve_training_python(repo_root, data_dir);
    let venv_dir = target_venv_dir(repo_root, data_dir);
    let bundled_wheel = embedded::find_bundled_motions_py_wheel(repo_root, data_dir)
        .map(|p| p.display().to_string());
    let hw = detect_hardware();
    let record = read_setup_record();
    let system_python = detect_system_python().map(|(p, args, ver)| {
        if args.is_empty() {
            format!("{} ({ver})", p.display())
        } else {
            format!("{} {} ({ver})", p.display(), args.join(" "))
        }
    });

    if !py_path.is_file() {
        let acc = build_accelerator_status(
            &hw,
            &TorchProbeSummary::default(),
            "not_run",
            None,
            record.setup_warning,
            record.resolved_channel,
        );
        return PythonEnvStatus {
            ready: false,
            python_exists: false,
            python_path: None,
            venv_dir: venv_dir.display().to_string(),
            python_version: None,
            missing_packages: REQUIRED_TRAINING_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
            gpu_available: acc.state == "usable",
            gpu_name: acc.name.clone(),
            nvidia_gpu_detected: hw.kind.as_deref() == Some("cuda"),
            system_python,
            bundled_wheel,
            issue: Some("Python training venv not created yet (click Set Up Python Env or run `motions setup python`).".to_string()),
            accelerator: acc,
        };
    }

    let mtime = fs::metadata(&py_path).and_then(|m| m.modified()).ok();
    let probe = probe_cached(&py_path, mtime, force);
    let ready = probe.missing_packages.is_empty() && probe.issue.is_none();
    let summary = TorchProbeSummary {
        torch_version: probe.torch_version.clone(),
        torch_cuda_build: probe.torch_cuda_build.clone(),
        cuda_available: probe.cuda_available,
        mps_built: probe.mps_built,
        mps_available: probe.mps_available,
        ready,
    };
    let candidate = selftest_candidate(&hw, &probe);
    let (selftest, selftest_error) = if probe.torch_version.is_none() {
        ("not_run".to_string(), None)
    } else {
        let cached = if force {
            None
        } else {
            selftest_cache().lock().ok().and_then(|map| map.get(&py_path).cloned()).filter(|entry| {
                entry.result.candidate == candidate
                    && entry.result.torch_version == probe.torch_version
                    && entry.result.torch_cuda_build == probe.torch_cuda_build
            })
        };
        let entry = match cached {
            Some(entry) => entry.result,
            None => {
                let fresh = run_selftest(&py_path, repo_root, &candidate);
                store_selftest_cache(&py_path, &fresh);
                fresh
            }
        };
        (entry.selftest, entry.selftest_error)
    };
    let acc = build_accelerator_status(
        &hw,
        &summary,
        &selftest,
        selftest_error,
        record.setup_warning,
        record.resolved_channel,
    );
    PythonEnvStatus {
        ready,
        python_exists: true,
        python_path: Some(py_path.display().to_string()),
        venv_dir: venv_dir.display().to_string(),
        python_version: probe.python_version,
        missing_packages: probe.missing_packages,
        gpu_available: acc.state == "usable",
        gpu_name: acc.name.clone(),
        nvidia_gpu_detected: hw.kind.as_deref() == Some("cuda"),
        system_python,
        bundled_wheel,
        issue: probe.issue,
        accelerator: acc,
    }
}

/// Inspects the local Python training environment (cached for 30s per interpreter path & mtime;
/// health reads reuse the cached self-test result).
pub fn inspect_python_env(repo_root: &Path, data_dir: &Path) -> PythonEnvStatus {
    evaluate_python_env(repo_root, data_dir, false)
}

/// Forces a fresh accelerator re-check (hardware detection + package probe + self-test on the
/// candidate device), updates the caches, and returns the full environment status.
pub fn check_accelerator_python_env(repo_root: &Path, data_dir: &Path) -> PythonEnvStatus {
    evaluate_python_env(repo_root, data_dir, true)
}

/// Forces a fresh accelerator re-check and returns the accelerator status ("Try again").
pub fn check_accelerator(repo_root: &Path, data_dir: &Path) -> AcceleratorStatus {
    check_accelerator_python_env(repo_root, data_dir).accelerator
}

const FALLBACK_SELFTEST_SCRIPT: &str = r#"
import json, sys
cand = sys.argv[1] if len(sys.argv) > 1 else "cpu"
res = {
    "ok": False, "selftest": "fail", "selftest_error": None, "device": cand,
    "torch_version": None, "torch_cuda_build": None, "mps_built": False,
    "mps_available": False, "cuda_available": False, "cuda_device_count": 0,
    "cuda_device_name": None, "device_name": None,
}
try:
    import torch
    res["torch_version"] = str(torch.__version__)
    res["torch_cuda_build"] = torch.version.cuda
    res["cuda_available"] = bool(torch.cuda.is_available())
    if res["cuda_available"]:
        res["cuda_device_count"] = int(torch.cuda.device_count())
        if res["cuda_device_count"] > 0:
            res["cuda_device_name"] = str(torch.cuda.get_device_name(0))
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        try:
            res["mps_built"] = bool(mps.is_built())
        except Exception:
            res["mps_built"] = False
        try:
            res["mps_available"] = bool(mps.is_available())
        except Exception:
            res["mps_available"] = False
    if cand == "cuda":
        if not res["cuda_available"]:
            raise RuntimeError("CUDA is not available to PyTorch")
        dev = "cuda"
        res["device_name"] = res["cuda_device_name"] or "CUDA device"
    elif cand == "mps":
        if not res["mps_available"]:
            raise RuntimeError("Metal (MPS) is not available")
        dev = "mps"
        res["device_name"] = "Apple Silicon (MPS)"
    else:
        dev = "cpu"
        res["device_name"] = "cpu"
    torch.manual_seed(0)
    a = torch.randn(128, 128, device=dev, dtype=torch.float32, requires_grad=True)
    b = torch.randn(128, 128, device=dev, dtype=torch.float32, requires_grad=True)
    y = (a @ b).sum()
    y.backward()
    if a.grad is None or b.grad is None:
        raise RuntimeError("backward produced no gradients")
    res["ok"] = True
    res["selftest"] = "pass"
except Exception as e:
    res["ok"] = False
    res["selftest"] = "fail"
    res["selftest_error"] = f"{type(e).__name__}: {e}"
print(json.dumps(res, sort_keys=True))
"#;

fn fail_selftest_entry(candidate: &str, message: String) -> SelftestCacheEntry {
    SelftestCacheEntry {
        candidate: candidate.to_string(),
        selftest: "fail".to_string(),
        selftest_error: Some(message),
        ..SelftestCacheEntry::default()
    }
}

/// Parses the last JSON line emitted by the Python self-test (tolerating warning lines before it).
fn parse_selftest_output(candidate: &str, stdout: &str) -> SelftestCacheEntry {
    let last_line = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| l.starts_with('{'))
        .unwrap_or("");
    let Ok(val) = serde_json::from_str::<serde_json::Value>(last_line) else {
        let err = if stdout.trim().is_empty() {
            "Self-test produced no output".to_string()
        } else {
            let tail: String = stdout.trim().chars().rev().take(160).collect::<String>().chars().rev().collect();
            format!("Could not parse self-test output: {tail}")
        };
        return fail_selftest_entry(candidate, err);
    };
    let reported = val.get("selftest").and_then(|v| v.as_str()).unwrap_or("fail");
    let ok_flag = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(reported == "pass");
    let passed = reported == "pass" && ok_flag;
    let mut error = val
        .get("selftest_error")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if !passed && error.is_none() {
        error = Some("Self-test reported failure without an error message".to_string());
    }
    SelftestCacheEntry {
        candidate: candidate.to_string(),
        selftest: if passed { "pass".to_string() } else { "fail".to_string() },
        selftest_error: if passed { None } else { error },
        torch_version: val.get("torch_version").and_then(|v| v.as_str()).map(str::to_string),
        torch_cuda_build: val.get("torch_cuda_build").and_then(|v| v.as_str()).map(str::to_string),
        mps_built: val.get("mps_built").and_then(|v| v.as_bool()).unwrap_or(false),
        mps_available: val.get("mps_available").and_then(|v| v.as_bool()).unwrap_or(false),
        cuda_available: val.get("cuda_available").and_then(|v| v.as_bool()).unwrap_or(false),
    }
}

fn run_selftest(python_path: &Path, repo_root: &Path, candidate: &str) -> SelftestCacheEntry {
    let training_dir = repo_root.join("training");
    let script_path = training_dir.join("train_and_eval.py");
    if !script_path.is_file() && !is_dev_checkout(repo_root) {
        let _ = embedded::materialize_runtime_files(repo_root);
    }
    let use_script = script_path.is_file();
    let mut cmd = Command::new(python_path);
    motions_inference::configure_hidden_command(&mut cmd);
    if use_script {
        cmd.arg(&script_path)
            .args(["--selftest", "--selftest-device", candidate]);
    } else {
        cmd.args(["-c", FALLBACK_SELFTEST_SCRIPT, candidate]);
    }
    let work_dir = if training_dir.is_dir() {
        training_dir
    } else {
        repo_root.to_path_buf()
    };
    cmd.current_dir(work_dir)
        .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return fail_selftest_entry(candidate, format!("Failed to start Python self-test: {e}"))
        }
    };
    let stdout_handle = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = out.read_to_string(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut err| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = err.read_to_string(&mut buf);
            buf
        })
    });
    let timeout = if candidate == "cpu" {
        Duration::from_secs(30)
    } else {
        Duration::from_secs(90)
    };
    let started = Instant::now();
    let mut timed_out = false;
    let mut wait_err: Option<String> = None;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                wait_err = Some(e.to_string());
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let stdout = stdout_handle.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();
    if timed_out {
        return fail_selftest_entry(
            candidate,
            format!("Self-test timed out after {}s", timeout.as_secs()),
        );
    }
    if let Some(err) = wait_err {
        let mut entry = parse_selftest_output(candidate, &stdout);
        entry.selftest = "fail".to_string();
        entry.selftest_error = Some(format!("Failed waiting for self-test: {err}"));
        return entry;
    }
    let mut entry = parse_selftest_output(candidate, &stdout);
    if let Some(st) = status
        && !st.success()
    {
        entry.selftest = "fail".to_string();
        if entry.selftest_error.is_none() {
            let tail = stderr
                .lines()
                .rev()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("no stderr output");
            let short: String = tail.chars().take(300).collect();
            entry.selftest_error = Some(format!("Self-test exited with {st}: {short}"));
        }
    }
    entry
}

/// Minimum NVIDIA driver CUDA version required by each known wheel channel.
pub fn min_cuda_for_channel(channel: &str) -> Option<(u32, u32)> {
    match channel.trim() {
        "cu124" => Some((12, 4)),
        "cu126" => Some((12, 6)),
        "cu128" => Some((12, 8)),
        "cu129" => Some((12, 9)),
        "cu130" => Some((13, 0)),
        "cu132" => Some((13, 2)),
        _ => None,
    }
}

/// Offline fallback table of newest PyTorch per CUDA channel (ADR-036 verified facts).
fn known_channel_versions(channel: &str) -> Vec<String> {
    match channel.trim() {
        "cu124" => vec!["2.6.0".to_string()],
        "cu126" => vec!["2.14.1".to_string()],
        "cu128" => vec!["2.11.0".to_string()],
        "cu129" => vec!["2.13.0".to_string()],
        "cu130" => vec!["2.14.1".to_string()],
        "cu132" => vec!["2.16.0".to_string()],
        _ => Vec::new(),
    }
}

/// Strips the `+local` suffix (e.g. `+cpu` / `+cu124`) from a torch version string.
pub fn base_torch_version(v: &str) -> &str {
    v.trim().split('+').next().unwrap_or("").trim()
}

fn torch_version_parts(v: &str) -> Vec<u64> {
    base_torch_version(v)
        .split(['.', '-'])
        .map(|p| p.trim().parse::<u64>().unwrap_or(0))
        .collect()
}

/// Compares PyTorch versions numerically by `(major, minor, patch)`, ignoring local suffixes.
pub fn compare_torch_versions(a: &str, b: &str) -> Ordering {
    let pa = torch_version_parts(a);
    let pb = torch_version_parts(b);
    let len = pa.len().max(pb.len());
    for i in 0..len {
        let va = pa.get(i).copied().unwrap_or(0);
        let vb = pb.get(i).copied().unwrap_or(0);
        match va.cmp(&vb) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

fn decode_url_pct(s: &str) -> String {
    s.replace("%2B", "+").replace("%2b", "+")
}

fn platform_compatible(platform: &str, os: &str, arch: &str) -> bool {
    let p = platform.to_ascii_lowercase();
    match os {
        "windows" => match arch {
            "x86_64" | "amd64" => p.contains("win_amd64"),
            "aarch64" | "arm64" => p.contains("win_arm64"),
            _ => false,
        },
        "linux" => {
            let os_ok = p.contains("manylinux") || p.contains("linux");
            let arch_ok = match arch {
                "x86_64" | "amd64" => p.contains("x86_64"),
                "aarch64" | "arm64" => p.contains("aarch64") || p.contains("arm64"),
                _ => false,
            };
            os_ok && arch_ok
        }
        "macos" | "darwin" => {
            if !p.contains("macosx") {
                return false;
            }
            match arch {
                "aarch64" | "arm64" => p.contains("arm64") || p.contains("universal2"),
                "x86_64" | "amd64" => p.contains("x86_64") || p.contains("universal2"),
                _ => false,
            }
        }
        _ => false,
    }
}

fn parse_torch_wheel_filename(
    filename: &str,
    channel: &str,
    py_tag: &str,
    os: &str,
    arch: &str,
) -> Option<String> {
    let lower = filename.to_ascii_lowercase();
    if !lower.starts_with("torch-") || !lower.ends_with(".whl") {
        return None;
    }
    let body = &filename["torch-".len()..filename.len() - ".whl".len()];
    let mut parts = body.splitn(4, '-');
    let version_raw = parts.next()?;
    let python_tag = parts.next()?;
    let _abi_tag = parts.next()?;
    let platform = parts.next()?;
    if !python_tag.eq_ignore_ascii_case(py_tag) {
        return None;
    }
    let (base, local) = match version_raw.split_once('+') {
        Some((b, l)) => (b, Some(l)),
        None => (version_raw, None),
    };
    if let Some(l) = local
        && !l.eq_ignore_ascii_case(channel)
    {
        return None;
    }
    if base.is_empty() || !platform_compatible(platform, os, arch) {
        return None;
    }
    Some(base.to_string())
}

/// Parses PyTorch simple-index HTML and returns compatible base torch versions, newest first.
pub fn parse_wheel_index_versions(
    html: &str,
    channel: &str,
    py_major_minor: &str,
    os: &str,
    arch: &str,
) -> Vec<String> {
    let py_tag = format!(
        "cp{}",
        py_major_minor.chars().filter(|c| c.is_ascii_digit()).collect::<String>()
    );
    let channel_l = channel.trim().to_ascii_lowercase();
    let os_l = os.trim().to_ascii_lowercase();
    let arch_l = arch.trim().to_ascii_lowercase();
    let mut versions: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    while let Some(found) = html[cursor..].find("href=\"") {
        let start = cursor + found + "href=\"".len();
        let Some(end_rel) = html[start..].find('"') else {
            break;
        };
        let end = start + end_rel;
        let href = &html[start..end];
        cursor = end;
        let path_part = href
            .split('#')
            .next()
            .unwrap_or(href)
            .split('?')
            .next()
            .unwrap_or(href);
        let filename = path_part.rsplit('/').next().unwrap_or(path_part);
        let decoded = decode_url_pct(filename);
        if let Some(base) =
            parse_torch_wheel_filename(&decoded, &channel_l, &py_tag, &os_l, &arch_l)
            && !versions.iter().any(|v| v == &base)
        {
            versions.push(base);
        }
    }
    versions.sort_by(|a, b| compare_torch_versions(b, a));
    versions
}

/// Resolved CUDA channel + PyTorch version chosen by [`select_cuda_channel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelSelection {
    /// e.g. `"cu132"`.
    pub channel: String,
    /// Base PyTorch version (no `+local`), e.g. `"2.16.0"`.
    pub torch_version: String,
    /// Candidate is older than the installed PyTorch base version.
    pub downgrade_required: bool,
    pub driver_cuda_version: Option<String>,
}

fn driver_version_string(driver: Option<(u32, u32)>) -> Option<String> {
    driver.map(|(major, minor)| format!("{major}.{minor}"))
}

/// Resolves the candidate versions for one CUDA channel.
///
/// A missing entry or an empty version list means the online index fetch failed or the caller
/// is offline, so the built-in fallback table applies. An empty list must NOT be treated as
/// "this channel has zero wheels" (which would wrongly exclude every channel when offline).
fn versions_for_channel(
    available_by_channel: &HashMap<String, Vec<String>>,
    channel: &str,
) -> Vec<String> {
    match available_by_channel.get(channel) {
        Some(v) if !v.is_empty() => v.clone(),
        _ => known_channel_versions(channel),
    }
}

fn newest_version(versions: &[String]) -> Option<String> {
    versions
        .iter()
        .max_by(|a, b| compare_torch_versions(a, b))
        .cloned()
}

fn cuda_candidate_channels(opts_channel: &str, driver_cuda: Option<(u32, u32)>) -> Vec<String> {
    if opts_channel != "auto" {
        if let (Some(driver), Some(min)) = (driver_cuda, min_cuda_for_channel(opts_channel))
            && driver < min
        {
            return Vec::new();
        }
        if CUDA_CHANNELS_NEWEST_FIRST.contains(&opts_channel) {
            return vec![opts_channel.to_string()];
        }
        return Vec::new();
    }
    match driver_cuda {
        Some(driver) => CUDA_CHANNELS_NEWEST_FIRST
            .iter()
            .copied()
            .filter(|c| min_cuda_for_channel(c).map(|m| driver >= m).unwrap_or(false))
            .map(str::to_string)
            .collect(),
        None => vec!["cu124".to_string()],
    }
}

/// Pure CUDA channel + version selector (ADR-036 Default 1 / Default 3).
#[allow(clippy::too_many_arguments)]
pub fn select_cuda_channel(
    opts_cuda_channel: &str,
    driver_cuda: Option<(u32, u32)>,
    py_major_minor: &str,
    os: &str,
    arch: &str,
    installed_torch_version: Option<&str>,
    available_by_channel: &HashMap<String, Vec<String>>,
) -> Result<ChannelSelection, String> {
    let channel_opt = opts_cuda_channel.trim().to_ascii_lowercase();
    let installed_base = installed_torch_version
        .map(base_torch_version)
        .filter(|s| !s.is_empty());
    if channel_opt != "auto" {
        if !CUDA_CHANNELS_NEWEST_FIRST.contains(&channel_opt.as_str()) {
            return Err(format!(
                "Unknown cuda_channel '{}'. Expected one of: {}",
                opts_cuda_channel.trim(),
                KNOWN_CUDA_CHANNELS.join(", ")
            ));
        }
        if let (Some(driver), Some(min)) = (driver_cuda, min_cuda_for_channel(&channel_opt))
            && driver < min
        {
            return Err(format!(
                "NVIDIA driver supports CUDA up to {}.{}, which is older than {channel_opt}'s CUDA requirement ({}.{}). Update the NVIDIA driver or choose an older cuda_channel.",
                driver.0, driver.1, min.0, min.1
            ));
        }
        let versions = versions_for_channel(available_by_channel, &channel_opt);
        if versions.is_empty() {
            return Err(format!(
                "No PyTorch wheel versions are available for channel {channel_opt} (Python {py_major_minor}, {os}/{arch})."
            ));
        }
        let candidate = match installed_base {
            Some(inst)
                if versions
                    .iter()
                    .any(|v| compare_torch_versions(v, inst) == Ordering::Equal) =>
            {
                inst.to_string()
            }
            _ => newest_version(&versions).ok_or_else(|| {
                format!("No PyTorch wheel versions are available for channel {channel_opt}.")
            })?,
        };
        let downgrade_required = installed_base
            .map(|inst| compare_torch_versions(&candidate, inst) == Ordering::Less)
            .unwrap_or(false);
        return Ok(ChannelSelection {
            channel: channel_opt,
            torch_version: candidate,
            downgrade_required,
            driver_cuda_version: driver_version_string(driver_cuda),
        });
    }

    let channels: Vec<&str> = match driver_cuda {
        Some(driver) => CUDA_CHANNELS_NEWEST_FIRST
            .iter()
            .copied()
            .filter(|c| min_cuda_for_channel(c).map(|m| driver >= m).unwrap_or(false))
            .collect(),
        None => vec!["cu124"],
    };
    let mut available: Vec<(&str, Vec<String>)> = Vec::new();
    for ch in channels {
        let versions = versions_for_channel(available_by_channel, ch);
        if !versions.is_empty() {
            available.push((ch, versions));
        }
    }
    if available.is_empty() {
        let driver_note = if driver_cuda.is_none() {
            " (NVIDIA driver CUDA version is unknown — nvidia-smi header could not be read)"
        } else {
            ""
        };
        return Err(format!(
            "No supported CUDA PyTorch channel has an available wheel for Python {py_major_minor} on {os}/{arch}{driver_note}."
        ));
    }
    if let Some(inst) = installed_base {
        for (channel, versions) in &available {
            if versions
                .iter()
                .any(|v| compare_torch_versions(v, inst) == Ordering::Equal)
            {
                return Ok(ChannelSelection {
                    channel: (*channel).to_string(),
                    torch_version: inst.to_string(),
                    downgrade_required: false,
                    driver_cuda_version: driver_version_string(driver_cuda),
                });
            }
        }
    }
    let (channel, versions) = &available[0];
    let candidate = newest_version(versions)
        .ok_or_else(|| "No PyTorch wheel version is available.".to_string())?;
    let downgrade_required = installed_base
        .map(|inst| compare_torch_versions(&candidate, inst) == Ordering::Less)
        .unwrap_or(false);
    Ok(ChannelSelection {
        channel: (*channel).to_string(),
        torch_version: candidate,
        downgrade_required,
        driver_cuda_version: driver_version_string(driver_cuda),
    })
}

/// Fetches compatible PyTorch wheel versions for one CUDA channel from the online index.
///
/// Returns `None` when the fetch fails or yields no compatible wheels. Failed channels are
/// omitted from the caller's map; [`select_cuda_channel`] owns all offline-fallback decisions
/// through [`versions_for_channel`].
fn fetch_cuda_channel_versions(
    channel: &str,
    py_major_minor: &str,
    os: &str,
    arch: &str,
) -> Option<Vec<String>> {
    let url = format!("https://download.pytorch.org/whl/{channel}/torch/");
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(10)))
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_per_call(Some(Duration::from_secs(10)))
        .build();
    let agent = ureq::Agent::new_with_config(cfg);
    let html = match agent.get(&url).call() {
        Ok(mut resp) if resp.status().is_success() => resp.body_mut().read_to_string().ok()?,
        _ => return None,
    };
    let parsed = parse_wheel_index_versions(&html, channel, py_major_minor, os, arch);
    (!parsed.is_empty()).then_some(parsed)
}

fn resolve_cuda_selection(
    opts_channel: &str,
    driver_cuda: Option<(u32, u32)>,
    py_major_minor: &str,
    os: &str,
    arch: &str,
    installed_torch_version: Option<&str>,
) -> Result<ChannelSelection, String> {
    let mut available_by_channel: HashMap<String, Vec<String>> = HashMap::new();
    for ch in cuda_candidate_channels(opts_channel, driver_cuda) {
        if let Some(versions) = fetch_cuda_channel_versions(&ch, py_major_minor, os, arch) {
            available_by_channel.insert(ch, versions);
        }
    }
    select_cuda_channel(
        opts_channel,
        driver_cuda,
        py_major_minor,
        os,
        arch,
        installed_torch_version,
        &available_by_channel,
    )
}

fn setup_python_fix(cuda: &str, allow_downgrade: bool) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("action".to_string(), json!("setup_python"));
    obj.insert("cuda".to_string(), json!(cuda));
    obj.insert("cuda_channel".to_string(), json!("auto"));
    obj.insert("recreate".to_string(), json!(false));
    if allow_downgrade {
        obj.insert("allow_downgrade".to_string(), json!(true));
    }
    serde_json::Value::Object(obj)
}

fn channel_from_cuda_build(build: &str) -> Option<String> {
    let (major, minor) = parse_driver_cuda_version(build)?;
    Some(format!("cu{major}{minor}"))
}

fn channel_from_torch_suffix(version: &str) -> Option<String> {
    let suffix = version.split_once('+')?.1.trim().to_ascii_lowercase();
    if suffix.starts_with("cu") && suffix.len() > 2 {
        Some(suffix)
    } else {
        None
    }
}

/// Offline estimate of whether the newest CUDA build the driver supports would downgrade torch.
fn cuda_downgrade_candidate(
    hw: &HardwareAccelerator,
    p: &TorchProbeSummary,
) -> Option<(String, String)> {
    if hw.kind.as_deref() != Some("cuda") || p.torch_cuda_build.is_some() {
        return None;
    }
    let installed = base_torch_version(p.torch_version.as_deref()?);
    if installed.is_empty() {
        return None;
    }
    let driver = hw
        .driver_cuda_version
        .as_deref()
        .and_then(parse_driver_cuda_version);
    let channels: Vec<&str> = match driver {
        Some(d) => CUDA_CHANNELS_NEWEST_FIRST
            .iter()
            .copied()
            .filter(|c| min_cuda_for_channel(c).map(|m| d >= m).unwrap_or(false))
            .collect(),
        None => vec!["cu124"],
    };
    for ch in &channels {
        let versions = known_channel_versions(ch);
        if versions
            .iter()
            .any(|v| compare_torch_versions(v, installed) == Ordering::Equal)
        {
            return None;
        }
    }
    let first = *channels.first()?;
    let newest = known_channel_versions(first)
        .into_iter()
        .max_by(|a, b| compare_torch_versions(a, b))?;
    if compare_torch_versions(&newest, installed) == Ordering::Less {
        Some((first.to_string(), newest))
    } else {
        None
    }
}

fn append_setup_warning(detail: String, setup_warning: Option<&str>) -> String {
    match setup_warning.map(str::trim).filter(|s| !s.is_empty()) {
        Some(w) if !detail.contains(w) => format!("{detail} Setup warning: {w}"),
        _ => detail,
    }
}

fn short_reason_from_detail(detail: &str) -> String {
    let d = detail.trim();
    let first = d.split(" — ").next().unwrap_or(d).trim();
    let lower = first.to_ascii_lowercase();
    if lower.contains("self-test failed") || lower.contains("self-test did not pass") {
        return "self-test failed".to_string();
    }
    if lower.contains("is too old for metal") {
        return first.split(" (requires").next().unwrap_or(first).trim().to_string();
    }
    if lower.starts_with("pytorch is not installed") {
        return "PyTorch is not installed".to_string();
    }
    if lower.starts_with("pytorch is cpu-only") {
        return "PyTorch is CPU-only".to_string();
    }
    if lower.contains("cuda is not available") {
        return "CUDA is not available to PyTorch".to_string();
    }
    if lower.contains("no metal (mps) support") {
        return "no Metal (MPS) support".to_string();
    }
    if lower.contains("metal (mps) is not available") {
        return "Metal (MPS) is not available".to_string();
    }
    let trimmed = first.trim_end_matches('.').trim();
    if trimmed.chars().count() > 80 {
        let mut s: String = trimmed.chars().take(77).collect();
        s.push_str("...");
        s
    } else {
        trimmed.to_string()
    }
}

/// Builds the consistent human label for an accelerator status from `kind` + `name` + `state`.
pub fn accelerator_label(a: &AcceleratorStatus) -> String {
    match a.state.as_str() {
        "usable" => {
            let name = a.name.as_deref().unwrap_or(match a.kind.as_deref() {
                Some("mps") => "Apple Silicon",
                Some("cuda") => "NVIDIA GPU",
                _ => "Accelerator",
            });
            let ready = match a.kind.as_deref() {
                Some("mps") => "Metal ready",
                _ => "CUDA ready",
            };
            format!("{name} · {ready}")
        }
        "detected_not_usable" => {
            let name = a.name.as_deref().unwrap_or(match a.kind.as_deref() {
                Some("mps") => "Apple Silicon",
                Some("cuda") => "NVIDIA GPU",
                _ => "Accelerator",
            });
            let short = short_reason_from_detail(&a.detail);
            format!("{name} · detected, not usable — {short}")
        }
        _ => "CPU only".to_string(),
    }
}

/// Pure accelerator-status builder from hardware + probe + self-test results.
pub fn build_accelerator_status(
    hw: &HardwareAccelerator,
    p: &TorchProbeSummary,
    selftest: &str,
    selftest_error: Option<String>,
    setup_warning: Option<String>,
    resolved_channel: Option<String>,
) -> AcceleratorStatus {
    let selftest = if selftest.trim().is_empty() {
        "not_run".to_string()
    } else {
        selftest.trim().to_string()
    };
    let resolved_channel = resolved_channel.filter(|s| !s.trim().is_empty());
    let probe_channel = p
        .torch_cuda_build
        .as_deref()
        .and_then(channel_from_cuda_build)
        .or_else(|| p.torch_version.as_deref().and_then(channel_from_torch_suffix));
    let cuda_channel = if probe_channel.is_some() {
        probe_channel.or(resolved_channel.clone())
    } else if p.torch_version.is_none() {
        resolved_channel.clone()
    } else {
        None
    };

    let (state, kind, name, detail, fix) = match hw.kind.as_deref() {
        Some("cuda") => {
            let name = hw
                .name
                .clone()
                .or_else(|| Some("NVIDIA GPU".to_string()));
            let usable = p.ready
                && p.torch_version.is_some()
                && p.torch_cuda_build.is_some()
                && p.cuda_available
                && selftest == "pass";
            if usable {
                let detail = format!(
                    "{} is usable for training with CUDA {}.",
                    name.as_deref().unwrap_or("NVIDIA GPU"),
                    p.torch_cuda_build.as_deref().unwrap_or("")
                );
                ("usable".to_string(), Some("cuda".to_string()), name, detail, json!("none"))
            } else if !p.ready || p.torch_version.is_none() {
                let detail =
                    "PyTorch is not installed or training packages are missing — run Set Up Python Env with CUDA"
                        .to_string();
                let downgrade = cuda_downgrade_candidate(hw, p).is_some();
                (
                    "detected_not_usable".to_string(),
                    Some("cuda".to_string()),
                    name,
                    detail,
                    setup_python_fix("cuda", downgrade),
                )
            } else if p.torch_cuda_build.is_none() {
                let downgrade = cuda_downgrade_candidate(hw, p);
                let mut detail =
                    "PyTorch is CPU-only — run Set Up Python Env with CUDA".to_string();
                if let Some((ch, cand)) = &downgrade {
                    detail.push_str(&format!(
                        " Installing a CUDA build ({ch} {cand}) would downgrade PyTorch from {}; set allow_downgrade=true to confirm.",
                        p.torch_version.as_deref().unwrap_or("the installed version")
                    ));
                }
                (
                    "detected_not_usable".to_string(),
                    Some("cuda".to_string()),
                    name,
                    detail,
                    setup_python_fix("cuda", downgrade.is_some()),
                )
            } else if !p.cuda_available {
                let detail = format!(
                    "PyTorch has CUDA build ({}) but CUDA is not available to PyTorch — check NVIDIA driver or CUDA wheel channel mismatch",
                    p.torch_cuda_build.as_deref().unwrap_or("unknown")
                );
                (
                    "detected_not_usable".to_string(),
                    Some("cuda".to_string()),
                    name,
                    detail,
                    setup_python_fix("cuda", false),
                )
            } else {
                let err = selftest_error.as_deref().unwrap_or("unknown error");
                let detail = format!("GPU self-test did not pass ({selftest}): {err}");
                (
                    "detected_not_usable".to_string(),
                    Some("cuda".to_string()),
                    name,
                    detail,
                    setup_python_fix("cuda", false),
                )
            }
        }
        Some("mps") if !hw.intel_mac => {
            let name = hw
                .name
                .clone()
                .or_else(|| Some("Apple Silicon".to_string()));
            let macos_major = hw
                .macos_version
                .as_deref()
                .and_then(|v| v.trim().split('.').next())
                .and_then(|s| s.parse::<u32>().ok());
            if matches!(macos_major, Some(major) if major < 14) {
                let ver = hw.macos_version.as_deref().unwrap_or("13");
                let detail = format!(
                    "macOS {ver} is too old for Metal (requires macOS 14.0 or newer) — update macOS to use the Apple GPU for training"
                );
                (
                    "detected_not_usable".to_string(),
                    Some("mps".to_string()),
                    name,
                    detail,
                    json!("none"),
                )
            } else {
                let usable = p.ready
                    && p.torch_version.is_some()
                    && p.mps_built
                    && p.mps_available
                    && selftest == "pass";
                if usable {
                    let detail = format!(
                        "{} is usable for training with Apple Metal (MPS).",
                        name.as_deref().unwrap_or("Apple Silicon")
                    );
                    ("usable".to_string(), Some("mps".to_string()), name, detail, json!("none"))
                } else if !p.ready || p.torch_version.is_none() {
                    let detail =
                        "PyTorch is not installed or training packages are missing — run Set Up Python Env"
                            .to_string();
                    (
                        "detected_not_usable".to_string(),
                        Some("mps".to_string()),
                        name,
                        detail,
                        setup_python_fix("auto", false),
                    )
                } else if !p.mps_built {
                    let detail =
                        "Installed PyTorch has no Metal (MPS) support (is_built=false) — reinstall PyTorch from PyPI"
                            .to_string();
                    (
                        "detected_not_usable".to_string(),
                        Some("mps".to_string()),
                        name,
                        detail,
                        setup_python_fix("auto", false),
                    )
                } else if !p.mps_available {
                    let detail =
                        "PyTorch reports Metal (MPS) is not available on this Mac".to_string();
                    (
                        "detected_not_usable".to_string(),
                        Some("mps".to_string()),
                        name,
                        detail,
                        setup_python_fix("auto", false),
                    )
                } else {
                    let err = selftest_error.as_deref().unwrap_or("unknown error");
                    let detail = format!(
                        "Metal self-test failed: {err} (PYTORCH_ENABLE_MPS_FALLBACK=1 is enabled during training for missing Metal ops)"
                    );
                    (
                        "detected_not_usable".to_string(),
                        Some("mps".to_string()),
                        name,
                        detail,
                        setup_python_fix("auto", false),
                    )
                }
            }
        }
        _ => {
            let adapters: Vec<&str> = hw
                .display_adapters
                .iter()
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let detail = if hw.intel_mac {
                "Intel Mac — no official modern PyTorch Metal wheels; treated as CPU-only (training will run on CPU)"
                    .to_string()
            } else if !adapters.is_empty() {
                format!(
                    "CPU only — display adapter detected ({}) for information only: no training accelerator is available for it (training will run on CPU)",
                    adapters.join(", ")
                )
            } else {
                "CPU only — no supported training accelerator detected (training will run on CPU)"
                    .to_string()
            };
            let detail = if selftest == "fail" {
                format!(
                    "{detail} CPU self-test failed: {}",
                    selftest_error.as_deref().unwrap_or("unknown error")
                )
            } else {
                detail
            };
            ("none".to_string(), None, None, detail, json!("none"))
        }
    };

    let mut status = AcceleratorStatus {
        state,
        kind,
        name,
        label: String::new(),
        detail: append_setup_warning(detail, setup_warning.as_deref()),
        fix,
        torch_version: p.torch_version.clone(),
        torch_cuda_build: p.torch_cuda_build.clone(),
        cuda_channel,
        selftest,
        selftest_error,
        setup_warning,
    };
    status.label = accelerator_label(&status);
    status
}

/// Pre-flight training device decision from the single accelerator status (ADR-036 item 6).
pub fn plan_train_device(requested_device: &str, acc: &AcceleratorStatus) -> TrainDeviceDecision {
    let raw = requested_device.trim().to_ascii_lowercase();
    let req = if raw.is_empty() { "auto".to_string() } else { raw };
    match req.as_str() {
        "cpu" => TrainDeviceDecision {
            ok: true,
            device_arg: "cpu".to_string(),
            gpu_warning: None,
            reason_code: None,
            error_message: None,
            suggested_fix: acc.fix.clone(),
        },
        "cuda" | "mps" => {
            let kind = req.as_str();
            let usable = acc.state == "usable"
                && acc.selftest == "pass"
                && acc.kind.as_deref() == Some(kind);
            if usable {
                TrainDeviceDecision {
                    ok: true,
                    device_arg: kind.to_string(),
                    gpu_warning: None,
                    reason_code: None,
                    error_message: None,
                    suggested_fix: acc.fix.clone(),
                }
            } else {
                TrainDeviceDecision {
                    ok: false,
                    device_arg: kind.to_string(),
                    gpu_warning: None,
                    reason_code: Some("accelerator_not_usable".to_string()),
                    error_message: Some(format!(
                        "Requested --device {kind}, but accelerator is not usable: {} (accelerator state: {}, self-test: {}). Use 'auto' or 'cpu' to train on CPU, or run the suggested fix / re-check first.",
                        acc.detail, acc.state, acc.selftest
                    )),
                    suggested_fix: acc.fix.clone(),
                }
            }
        }
        "auto" => {
            if acc.state == "usable"
                && acc.selftest == "pass"
                && matches!(acc.kind.as_deref(), Some("cuda") | Some("mps"))
            {
                TrainDeviceDecision {
                    ok: true,
                    device_arg: acc.kind.clone().unwrap_or_else(|| "cpu".to_string()),
                    gpu_warning: None,
                    reason_code: None,
                    error_message: None,
                    suggested_fix: acc.fix.clone(),
                }
            } else {
                let gpu_warning = if acc.kind.is_some() {
                    Some(format!(
                        "Accelerator {} detected but not usable ({}); training will continue on CPU. Run setup to fix it, or use Try again (POST /api/environment/accelerator/check) to re-check.",
                        acc.name.as_deref().unwrap_or("GPU"),
                        acc.detail
                    ))
                } else {
                    None
                };
                TrainDeviceDecision {
                    ok: true,
                    device_arg: "cpu".to_string(),
                    gpu_warning,
                    reason_code: None,
                    error_message: None,
                    suggested_fix: acc.fix.clone(),
                }
            }
        }
        other => TrainDeviceDecision {
            ok: false,
            device_arg: "cpu".to_string(),
            gpu_warning: None,
            reason_code: Some("invalid_device".to_string()),
            error_message: Some(format!(
                "Invalid device '{other}': expected one of auto, cpu, cuda, mps"
            )),
            suggested_fix: json!("none"),
        },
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

fn uninstall_torch_best_effort<F, C>(
    venv_py: &Path,
    progress: f32,
    on_progress: &mut F,
    cancel_check: &C,
) -> Result<()>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let mut cmd = Command::new(venv_py);
    cmd.args(["-m", "pip", "uninstall", "-y", "torch"]);
    if let Err(err) = run_command_streaming(
        cmd,
        "Uninstall previous PyTorch",
        progress,
        on_progress,
        cancel_check,
    ) {
        if cancel_check() {
            bail!("Python setup cancelled");
        }
        on_progress(progress, &format!("PyTorch uninstall warning: {err}"));
    }
    Ok(())
}

fn install_torch_from_index<F, C>(
    venv_py: &Path,
    index_url: &str,
    spec: &str,
    step_label: &str,
    progress: f32,
    on_progress: &mut F,
    cancel_check: &C,
) -> Result<()>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let mut cmd = Command::new(venv_py);
    cmd.args(["-m", "pip", "install", "--index-url", index_url, spec]);
    run_command_streaming(cmd, step_label, progress, on_progress, cancel_check)
}

fn install_cpu_torch_fallback<F, C>(
    venv_py: &Path,
    on_progress: &mut F,
    cancel_check: &C,
) -> Result<()>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    uninstall_torch_best_effort(venv_py, 0.43, on_progress, cancel_check)?;
    install_torch_from_index(
        venv_py,
        "https://download.pytorch.org/whl/cpu",
        "torch",
        "Install PyTorch (CPU)",
        0.45,
        on_progress,
        cancel_check,
    )
}

fn installed_torch_matches_selection(pre: &ProbeResult, sel: &ChannelSelection) -> bool {
    let Some(inst_ver) = pre.torch_version.as_deref() else {
        return false;
    };
    let Some(inst_cuda) = pre.torch_cuda_build.as_deref() else {
        return false;
    };
    if compare_torch_versions(base_torch_version(inst_ver), &sel.torch_version) != Ordering::Equal
    {
        return false;
    }
    channel_from_cuda_build(inst_cuda).as_deref() == Some(sel.channel.as_str())
}

/// Creates/updates the local `training/.venv`, installs PyTorch (CUDA/MPS/CPU),
/// training requirements, and `motions_py`, runs the accelerator self-test, and
/// verifies all imports succeed.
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

    let cuda_mode = opts.cuda.trim().to_ascii_lowercase();
    if !matches!(cuda_mode.as_str(), "auto" | "cpu" | "cuda") {
        bail!(
            "Unknown cuda option '{}': expected one of auto, cpu, or cuda",
            opts.cuda
        );
    }
    let opts_channel = opts.cuda_channel.trim().to_ascii_lowercase();
    if !KNOWN_CUDA_CHANNELS.contains(&opts_channel.as_str()) {
        bail!(
            "Unknown cuda_channel '{}': expected one of {}",
            opts.cuda_channel,
            KNOWN_CUDA_CHANNELS.join(", ")
        );
    }

    if !is_dev_checkout(repo_root) {
        embedded::materialize_runtime_files(repo_root)?;
    }

    let hw = detect_hardware();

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

    // Inspect the currently installed PyTorch before touching it (needed for channel
    // selection, downgrade confirmation, and detecting stale CUDA/CPU builds).
    let pre_probe = if venv_py.is_file() {
        probe_python_packages(&venv_py)
    } else {
        ProbeResult::failed("Python venv was not created".to_string())
    };
    let apple_metal_repair_allowed = cfg!(target_os = "macos")
        && hw.apple_silicon
        && (cuda_mode == "auto" || cuda_mode == "cpu");

    // Install PyTorch (CUDA on NVIDIA Linux/Windows when requested or auto, else CPU/MPS).
    let try_cuda = cuda_mode == "cuda"
        || (cuda_mode == "auto"
            && cfg!(any(target_os = "windows", target_os = "linux"))
            && hw.kind.as_deref() == Some("cuda"));

    if try_cuda {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let py_major_minor = pre_probe
            .py_major_minor
            .clone()
            .or_else(|| {
                let parts: Vec<&str> = base_ver.split('.').take(2).collect();
                (parts.len() == 2 && !parts[0].is_empty()).then(|| parts.join("."))
            })
            .unwrap_or_else(|| "3.12".to_string());
        let driver_cuda =
            parse_driver_cuda_version(hw.driver_cuda_version.as_deref().unwrap_or(""));
        let selection = resolve_cuda_selection(
            &opts_channel,
            driver_cuda,
            &py_major_minor,
            os,
            arch,
            pre_probe.torch_version.as_deref(),
        );
        match selection {
            Ok(sel) => {
                if sel.downgrade_required && !opts.allow_downgrade {
                    return Err(anyhow::Error::new(DowngradeRequiredError {
                        installed_version: pre_probe
                            .torch_version
                            .clone()
                            .unwrap_or_else(|| base_torch_version(&sel.torch_version).to_string()),
                        candidate_version: sel.torch_version.clone(),
                        channel: sel.channel.clone(),
                    }));
                }
                let already_matches = installed_torch_matches_selection(&pre_probe, &sel);
                let install_outcome: Result<()> = (|| {
                    if already_matches {
                        on_progress(
                            0.30,
                            &format!(
                                "PyTorch {} with CUDA ({}) already installed",
                                sel.torch_version, sel.channel
                            ),
                        );
                        Ok(())
                    } else {
                        on_progress(
                            0.25,
                            &format!(
                                "Installing PyTorch {} with CUDA ({})...",
                                sel.torch_version, sel.channel
                            ),
                        );
                        {
                            let mut rec = read_setup_record();
                            rec.resolved_channel = None;
                            write_setup_record(rec);
                        }
                        uninstall_torch_best_effort(
                            &venv_py,
                            0.28,
                            &mut on_progress,
                            &cancel_check,
                        )?;
                        let index_url =
                            format!("https://download.pytorch.org/whl/{}", sel.channel);
                        let spec = format!("torch=={}", sel.torch_version);
                        install_torch_from_index(
                            &venv_py,
                            &index_url,
                            &spec,
                            "Install PyTorch (CUDA)",
                            0.35,
                            &mut on_progress,
                            &cancel_check,
                        )
                    }
                })();
                match install_outcome {
                    Ok(()) => {
                        write_setup_record(SetupRecord {
                            setup_warning: None,
                            resolved_channel: Some(sel.channel.clone()),
                        });
                    }
                    Err(err) => {
                        if cuda_mode == "cuda" {
                            return Err(err);
                        }
                        let warning = format!(
                            "CUDA PyTorch install failed on channel {}; fell back to CPU PyTorch — training will run on CPU. Cause: {err}",
                            sel.channel
                        );
                        on_progress(0.42, &warning);
                        install_cpu_torch_fallback(
                            &venv_py,
                            &mut on_progress,
                            &cancel_check,
                        )?;
                        write_setup_record(SetupRecord {
                            setup_warning: Some(warning),
                            resolved_channel: None,
                        });
                    }
                }
            }
            Err(err) => {
                if cuda_mode == "cuda" {
                    return Err(anyhow::anyhow!("CUDA channel selection failed: {err}"));
                }
                let warning = format!(
                    "CUDA PyTorch channel selection failed; fell back to CPU PyTorch — training will run on CPU. Cause: {err}"
                );
                on_progress(0.42, &warning);
                install_cpu_torch_fallback(&venv_py, &mut on_progress, &cancel_check)?;
                write_setup_record(SetupRecord {
                    setup_warning: Some(warning),
                    resolved_channel: None,
                });
            }
        }
    } else if cfg!(target_os = "macos") && (cuda_mode == "auto" || cuda_mode == "cpu") {
        on_progress(0.25, "Installing PyTorch (with Apple Silicon MPS support)...");
        let mut cmd = Command::new(&venv_py);
        cmd.args(["-m", "pip", "install"]);
        if cuda_mode == "auto" {
            cmd.arg("--upgrade");
        }
        cmd.arg("torch");
        run_command_streaming(cmd, "Install PyTorch", 0.38, &mut on_progress, &cancel_check)?;
        write_setup_record(SetupRecord::default());
    } else {
        let replace_needed = cuda_mode == "cpu" || pre_probe.torch_cuda_build.is_some();
        if replace_needed {
            uninstall_torch_best_effort(&venv_py, 0.22, &mut on_progress, &cancel_check)?;
        }
        on_progress(0.25, "Installing PyTorch (CPU)...");
        install_torch_from_index(
            &venv_py,
            "https://download.pytorch.org/whl/cpu",
            "torch",
            "Install PyTorch (CPU)",
            0.38,
            &mut on_progress,
            &cancel_check,
        )?;
        write_setup_record(SetupRecord::default());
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
    let mut status = check_accelerator_python_env(repo_root, data_dir);
    if status.ready
        && apple_metal_repair_allowed
        && status.accelerator.state != "usable"
        && !status.accelerator.detail.contains("too old for Metal")
    {
        on_progress(0.96, "Repairing Apple Metal (MPS) PyTorch install...");
        let mut repair = Command::new(&venv_py);
        repair.args(["-m", "pip", "install", "--force-reinstall", "torch"]);
        run_command_streaming(
            repair,
            "Reinstall PyTorch",
            0.97,
            &mut on_progress,
            &cancel_check,
        )?;
        invalidate_python_env_cache();
        status = check_accelerator_python_env(repo_root, data_dir);
    }
    if !status.ready {
        bail!(
            "Python setup finished but environment check still failed: {}",
            status
                .issue
                .unwrap_or_else(|| "unknown verification error".to_string())
        );
    }
    if cuda_mode == "cuda" && status.accelerator.state != "usable" {
        bail!(
            "Python environment installed, but the CUDA accelerator is not usable: {}{}",
            status.accelerator.detail,
            status
                .accelerator
                .selftest_error
                .as_deref()
                .map(|e| format!(" (self-test error: {e})"))
                .unwrap_or_default()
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

    fn smi_plain(driver: &str, cuda: &str) -> String {
        format!(
            "Sun Dec 31 12:00:00 2026\n+-----------------------------------------------------------------------------+\n| NVIDIA-SMI {driver}              Driver Version: {driver}      CUDA Version: {cuda}     |\n|-------------------------------+----------------------+----------------------+\n"
        )
    }

    #[test]
    fn parse_hardware_nvidia_rtx_4090_driver_555_cuda_12_5() {
        let plain = smi_plain("555.42.02", "12.5");
        let hw = parse_hardware_outputs(
            "linux",
            Some("NVIDIA GeForce RTX 4090, 555.42.02\n"),
            Some(&plain),
            None,
            None,
            None,
        );
        assert_eq!(hw.kind.as_deref(), Some("cuda"));
        assert_eq!(hw.name.as_deref(), Some("NVIDIA GeForce RTX 4090"));
        assert_eq!(hw.driver_version.as_deref(), Some("555.42.02"));
        assert_eq!(hw.driver_cuda_version.as_deref(), Some("12.5"));
        assert!(!hw.apple_silicon);
        assert!(!hw.intel_mac);
        assert_eq!(parse_driver_cuda_version("12.5"), Some((12, 5)));
    }

    #[test]
    fn parse_hardware_nvidia_rtx_5090_driver_570_cuda_12_8() {
        let plain = smi_plain("570.86.10", "12.8");
        let hw = parse_hardware_outputs(
            "linux",
            Some("NVIDIA GeForce RTX 5090, 570.86.10\n"),
            Some(&plain),
            None,
            None,
            None,
        );
        assert_eq!(hw.kind.as_deref(), Some("cuda"));
        assert_eq!(hw.name.as_deref(), Some("NVIDIA GeForce RTX 5090"));
        assert_eq!(hw.driver_version.as_deref(), Some("570.86.10"));
        assert_eq!(hw.driver_cuda_version.as_deref(), Some("12.8"));
    }

    #[test]
    fn parse_hardware_nvidia_driver_cuda_13_2() {
        let plain = smi_plain("580.10.01", "13.2");
        let hw = parse_hardware_outputs(
            "windows",
            Some("NVIDIA GeForce RTX 4070, 580.10.01\n"),
            Some(&plain),
            None,
            None,
            None,
        );
        assert_eq!(hw.kind.as_deref(), Some("cuda"));
        assert_eq!(hw.driver_cuda_version.as_deref(), Some("13.2"));
        assert_eq!(parse_driver_cuda_version("13.2"), Some((13, 2)));
    }

    #[test]
    fn parse_hardware_linux_without_nvidia_is_cpu_only() {
        let hw = parse_hardware_outputs("linux", None, None, None, None, None);
        assert_eq!(hw, HardwareAccelerator::default());
        assert_eq!(hw.kind, None);
        assert_eq!(hw.name, None);
    }

    #[test]
    fn parse_hardware_apple_silicon_m2_pro_macos_14_5() {
        let hw = parse_hardware_outputs(
            "macos",
            None,
            None,
            Some("1\n"),
            Some("Apple M2 Pro\n"),
            Some("14.5\n"),
        );
        assert_eq!(hw.kind.as_deref(), Some("mps"));
        assert_eq!(hw.name.as_deref(), Some("Apple M2 Pro"));
        assert!(hw.apple_silicon);
        assert!(!hw.intel_mac);
        assert_eq!(hw.macos_version.as_deref(), Some("14.5"));
    }

    #[test]
    fn parse_hardware_apple_silicon_macos_13_6() {
        let hw = parse_hardware_outputs(
            "macos",
            None,
            None,
            Some("1"),
            Some("Apple M1\n"),
            Some("13.6"),
        );
        assert_eq!(hw.kind.as_deref(), Some("mps"));
        assert_eq!(hw.name.as_deref(), Some("Apple M1"));
        assert!(hw.apple_silicon);
        assert_eq!(hw.macos_version.as_deref(), Some("13.6"));
    }

    #[test]
    fn parse_hardware_intel_mac_is_cpu_only() {
        let hw = parse_hardware_outputs(
            "macos",
            None,
            None,
            Some("0\n"),
            Some("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz\n"),
            Some("14.5\n"),
        );
        assert!(hw.intel_mac);
        assert!(!hw.apple_silicon);
        assert_eq!(hw.kind, None);
        assert_eq!(hw.name, None);
        assert_eq!(hw.macos_version.as_deref(), Some("14.5"));
    }

    #[test]
    fn parse_wheel_index_filters_python_platform_and_channel() {
        let html = r#"
<!DOCTYPE html><html><body>
<a href="https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=aaa">torch-2.6.0+cu124-cp312-cp312-manylinux_2_28_x86_64.whl</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl#sha256=bbb">torch-2.6.0+cu124-cp312-cp312-win_amd64.whl</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=ccc">torch-2.6.0+cu124-cp310-cp310-manylinux_2_28_x86_64.whl</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=ddd">torch-2.5.1+cu124-cp312-cp312-manylinux_2_28_x86_64.whl</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.6.0+cu124-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=eee">duplicate unencoded plus</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.6.0.tar.gz#sha256=fff">torch-2.6.0.tar.gz</a>
<a href="https://download.pytorch.org/whl/cu124/torch-2.7.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=ggg">wrong channel</a>
</body></html>
"#;
        let linux = parse_wheel_index_versions(html, "cu124", "3.12", "linux", "x86_64");
        assert_eq!(linux, vec!["2.6.0".to_string(), "2.5.1".to_string()]);
        let windows = parse_wheel_index_versions(html, "cu124", "3.12", "windows", "x86_64");
        assert_eq!(windows, vec!["2.6.0".to_string()]);
        let py311 = parse_wheel_index_versions(html, "cu124", "3.11", "linux", "x86_64");
        assert!(py311.is_empty());
    }

    #[test]
    fn parse_wheel_index_macos_arm64_and_x86_64() {
        let html = r#"
<a href="/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-macosx_11_0_arm64.whl">arm</a>
<a href="/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-macosx_10_9_x86_64.whl">x86</a>
<a href="/whl/cu124/torch-2.5.1%2Bcu124-cp312-cp312-macosx_10_9_universal2.whl">universal</a>
"#;
        let arm = parse_wheel_index_versions(html, "cu124", "3.12", "macos", "aarch64");
        assert_eq!(arm, vec!["2.6.0".to_string(), "2.5.1".to_string()]);
        let x86 = parse_wheel_index_versions(html, "cu124", "3.12", "macos", "x86_64");
        assert_eq!(x86, vec!["2.6.0".to_string(), "2.5.1".to_string()]);
    }

    #[test]
    fn compare_torch_versions_is_numeric_and_ignores_local_suffix() {
        assert_eq!(
            compare_torch_versions("2.16.0+cpu", "2.6.0+cu124"),
            Ordering::Greater
        );
        assert_eq!(compare_torch_versions("2.9.1", "2.14.1"), Ordering::Less);
        assert_eq!(
            compare_torch_versions("2.16.0+cpu", "2.16.0"),
            Ordering::Equal
        );
        assert_eq!(base_torch_version("2.16.0+cpu"), "2.16.0");
        assert_eq!(base_torch_version("2.6.0+cu124"), "2.6.0");
    }

    fn avail_map(pairs: &[(&str, &[&str])]) -> HashMap<String, Vec<String>> {
        pairs
            .iter()
            .map(|(ch, vers)| {
                (
                    (*ch).to_string(),
                    vers.iter().map(|v| (*v).to_string()).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn select_cuda_channel_driver_12_4_downgrades_installed_2_16() {
        let map = avail_map(&[("cu124", &["2.6.0"])]);
        let sel = select_cuda_channel(
            "auto",
            Some((12, 4)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.16.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu124");
        assert_eq!(sel.torch_version, "2.6.0");
        assert!(sel.downgrade_required);
        assert_eq!(sel.driver_cuda_version.as_deref(), Some("12.4"));
    }

    #[test]
    fn select_cuda_channel_prefers_installed_version_match() {
        let map = avail_map(&[
            ("cu132", &["2.16.0"]),
            ("cu130", &["2.14.1"]),
            ("cu129", &["2.13.0"]),
            ("cu128", &["2.11.0"]),
        ]);
        let sel = select_cuda_channel(
            "auto",
            Some((12, 8)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.11.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu128");
        assert_eq!(sel.torch_version, "2.11.0");
        assert!(!sel.downgrade_required);

        // Even with a newer driver, an exact version match on a slightly older channel wins.
        let sel2 = select_cuda_channel(
            "auto",
            Some((13, 2)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.14.1+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel2.channel, "cu130");
        assert_eq!(sel2.torch_version, "2.14.1");
        assert!(!sel2.downgrade_required);
    }

    #[test]
    fn select_cuda_channel_driver_12_8_installed_2_16_requires_downgrade() {
        let map = avail_map(&[("cu128", &["2.11.0"])]);
        let sel = select_cuda_channel(
            "auto",
            Some((12, 8)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.16.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu128");
        assert_eq!(sel.torch_version, "2.11.0");
        assert!(sel.downgrade_required);
    }

    #[test]
    fn select_cuda_channel_driver_13_2_installed_2_16_no_downgrade() {
        let map = avail_map(&[("cu132", &["2.16.0"])]);
        let sel = select_cuda_channel(
            "auto",
            Some((13, 2)),
            "3.13",
            "linux",
            "x86_64",
            Some("2.16.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu132");
        assert_eq!(sel.torch_version, "2.16.0");
        assert!(!sel.downgrade_required);
    }

    #[test]
    fn select_cuda_channel_uses_offline_fallback_when_map_missing() {
        let map = HashMap::new();
        let sel = select_cuda_channel(
            "auto",
            Some((12, 8)),
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu128");
        assert_eq!(sel.torch_version, "2.11.0");
        assert!(!sel.downgrade_required);
    }

    #[test]
    fn select_cuda_channel_explicit_channel_checks_driver_and_name() {
        let map = avail_map(&[("cu124", &["2.6.0"])]);
        let sel = select_cuda_channel(
            "cu124",
            Some((12, 4)),
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu124");
        assert_eq!(sel.torch_version, "2.6.0");

        let err = select_cuda_channel(
            "cu132",
            Some((12, 4)),
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap_err();
        assert!(err.contains("older than cu132"), "{err}");
        assert!(err.contains("12.4"), "{err}");

        let err = select_cuda_channel(
            "cu999",
            Some((13, 2)),
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap_err();
        assert!(err.contains("Unknown cuda_channel"), "{err}");
        assert!(err.contains("cu999"), "{err}");
    }

    #[test]
    fn select_cuda_channel_none_driver_is_conservative_cu124() {
        let map = HashMap::new();
        let sel = select_cuda_channel(
            "auto",
            None,
            "3.12",
            "linux",
            "x86_64",
            Some("2.16.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu124");
        assert_eq!(sel.torch_version, "2.6.0");
        assert!(sel.downgrade_required);
        assert_eq!(sel.driver_cuda_version, None);

        // Explicit channel with unknown driver is allowed; selection still falls back offline.
        let explicit = select_cuda_channel(
            "cu128",
            None,
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap();
        assert_eq!(explicit.channel, "cu128");
        assert_eq!(explicit.torch_version, "2.11.0");
    }

    #[test]
    fn selftest_output_parser_tolerates_warning_lines() {
        let stdout = "UserWarning: something harmless\nWARNING: torchvision not found\n{\"ok\": true, \"selftest\": \"pass\", \"selftest_error\": null, \"device\": \"cpu\", \"torch_version\": \"2.16.0+cpu\", \"torch_cuda_build\": null, \"mps_built\": false, \"mps_available\": false, \"cuda_available\": false, \"cuda_device_count\": 0, \"cuda_device_name\": null, \"device_name\": \"cpu\"}\n";
        let entry = parse_selftest_output("cpu", stdout);
        assert_eq!(entry.selftest, "pass");
        assert_eq!(entry.selftest_error, None);
        assert_eq!(entry.torch_version.as_deref(), Some("2.16.0+cpu"));
        assert_eq!(entry.candidate, "cpu");
    }

    #[test]
    fn selftest_output_parser_reads_failure_reason() {
        let stdout = "warning line before json\n{\"ok\": false, \"selftest\": \"fail\", \"selftest_error\": \"RuntimeError: CUDA error: no kernel image is available\", \"device\": \"cuda\", \"torch_version\": \"2.16.0+cu132\", \"torch_cuda_build\": \"13.2\", \"mps_built\": false, \"mps_available\": false, \"cuda_available\": true, \"cuda_device_count\": 1, \"cuda_device_name\": \"RTX 4070\", \"device_name\": \"cuda\"}\n";
        let entry = parse_selftest_output("cuda", stdout);
        assert_eq!(entry.selftest, "fail");
        assert!(entry
            .selftest_error
            .as_deref()
            .unwrap_or("")
            .contains("no kernel image"));
        assert!(entry.cuda_available);
        assert_eq!(entry.torch_cuda_build.as_deref(), Some("13.2"));

        let garbage = parse_selftest_output("cpu", "Traceback (most recent call last):\nImportError: nope");
        assert_eq!(garbage.selftest, "fail");
        assert!(garbage.selftest_error.is_some());
    }

    fn nvidia_hw(name: &str, driver_cuda: &str) -> HardwareAccelerator {
        HardwareAccelerator {
            kind: Some("cuda".to_string()),
            name: Some(name.to_string()),
            driver_version: Some("555.42.02".to_string()),
            driver_cuda_version: Some(driver_cuda.to_string()),
            ..HardwareAccelerator::default()
        }
    }

    fn mps_hw(name: &str, macos_version: &str) -> HardwareAccelerator {
        HardwareAccelerator {
            kind: Some("mps".to_string()),
            name: Some(name.to_string()),
            macos_version: Some(macos_version.to_string()),
            apple_silicon: true,
            ..HardwareAccelerator::default()
        }
    }

    fn cuda_probe(version: &str, build: Option<&str>, cuda_available: bool) -> TorchProbeSummary {
        TorchProbeSummary {
            torch_version: Some(version.to_string()),
            torch_cuda_build: build.map(str::to_string),
            cuda_available,
            mps_built: false,
            mps_available: false,
            ready: true,
        }
    }

    fn mps_probe(version: &str, mps_built: bool, mps_available: bool) -> TorchProbeSummary {
        TorchProbeSummary {
            torch_version: Some(version.to_string()),
            torch_cuda_build: None,
            cuda_available: false,
            mps_built,
            mps_available,
            ready: true,
        }
    }

    fn cpu_probe(version: &str) -> TorchProbeSummary {
        TorchProbeSummary {
            torch_version: Some(version.to_string()),
            torch_cuda_build: None,
            cuda_available: false,
            mps_built: false,
            mps_available: false,
            ready: true,
        }
    }

    #[test]
    fn build_status_usable_cuda() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "12.8");
        let probe = cuda_probe("2.11.0+cu128", Some("12.8"), true);
        let acc = build_accelerator_status(&hw, &probe, "pass", None, None, None);
        assert_eq!(acc.state, "usable");
        assert_eq!(acc.kind.as_deref(), Some("cuda"));
        assert_eq!(acc.name.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert_eq!(acc.label, "NVIDIA GeForce RTX 4070 · CUDA ready");
        assert_eq!(acc.fix, json!("none"));
        assert_eq!(acc.cuda_channel.as_deref(), Some("cu128"));
        assert_eq!(acc.torch_version.as_deref(), Some("2.11.0+cu128"));
        assert_eq!(acc.torch_cuda_build.as_deref(), Some("12.8"));
        assert_eq!(acc.selftest, "pass");
        assert_eq!(accelerator_label(&acc), acc.label);
        assert_eq!(plan_train_device("auto", &acc).device_arg, "cuda");
        assert!(plan_train_device("cuda", &acc).ok);
        assert!(!plan_train_device("mps", &acc).ok);
    }

    #[test]
    fn build_status_cuda_detected_but_cpu_only_torch() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "13.2");
        let probe = cuda_probe("2.16.0+cpu", None, false);
        let acc = build_accelerator_status(&hw, &probe, "pass", None, None, None);
        assert_eq!(acc.state, "detected_not_usable");
        assert_eq!(acc.kind.as_deref(), Some("cuda"));
        assert_eq!(acc.name.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert!(acc.detail.contains("PyTorch is CPU-only"), "{}", acc.detail);
        assert!(acc.detail.contains("Set Up Python Env with CUDA"), "{}", acc.detail);
        assert_eq!(acc.fix["action"], "setup_python");
        assert_eq!(acc.fix["cuda"], "cuda");
        assert_eq!(acc.fix["cuda_channel"], "auto");
        assert_eq!(acc.fix["recreate"], false);
        assert!(acc.fix.get("allow_downgrade").is_none());
        assert_eq!(
            acc.label,
            "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"
        );
        assert_eq!(acc.cuda_channel, None);
        assert_eq!(acc.selftest, "pass");
        assert_eq!(accelerator_label(&acc), acc.label);

        let decision = plan_train_device("cuda", &acc);
        assert!(!decision.ok);
        assert_eq!(decision.reason_code.as_deref(), Some("accelerator_not_usable"));
        assert_eq!(decision.device_arg, "cuda");
        assert_eq!(decision.suggested_fix, acc.fix);
        let msg = decision.error_message.unwrap_or_default();
        assert!(msg.contains("Requested --device cuda"), "{msg}");
        assert!(msg.contains("not usable"), "{msg}");

        let auto = plan_train_device("auto", &acc);
        assert!(auto.ok);
        assert_eq!(auto.device_arg, "cpu");
        let warning = auto.gpu_warning.unwrap_or_default();
        assert!(warning.contains("NVIDIA GeForce RTX 4070"), "{warning}");
        assert!(warning.contains("training will continue on CPU"), "{warning}");

        let cpu = plan_train_device("cpu", &acc);
        assert!(cpu.ok);
        assert_eq!(cpu.device_arg, "cpu");
        assert_eq!(cpu.gpu_warning, None);
    }

    #[test]
    fn build_status_cuda_downgrade_fix_requests_confirmation() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "12.4");
        let probe = cuda_probe("2.16.0+cpu", None, false);
        let acc = build_accelerator_status(&hw, &probe, "pass", None, None, None);
        assert_eq!(acc.state, "detected_not_usable");
        assert_eq!(acc.fix["action"], "setup_python");
        assert_eq!(acc.fix["cuda"], "cuda");
        assert_eq!(acc.fix["allow_downgrade"], true);
        assert!(acc.detail.contains("allow_downgrade=true"), "{}", acc.detail);
        assert_eq!(
            acc.label,
            "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"
        );
    }

    #[test]
    fn build_status_cuda_selftest_fail_and_cuda_unavailable() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "13.2");
        let probe = cuda_probe("2.16.0+cu132", Some("13.2"), true);
        let acc = build_accelerator_status(
            &hw,
            &probe,
            "fail",
            Some("RuntimeError: no kernel image is available".to_string()),
            None,
            None,
        );
        assert_eq!(acc.state, "detected_not_usable");
        assert_eq!(acc.selftest, "fail");
        assert!(acc.detail.contains("GPU self-test did not pass"), "{}", acc.detail);
        assert!(acc.detail.contains("no kernel image"), "{}", acc.detail);
        assert_eq!(acc.fix["action"], "setup_python");
        assert_eq!(acc.fix["cuda"], "cuda");
        assert!(acc.label.ends_with("self-test failed"), "{}", acc.label);

        let probe_unavail = cuda_probe("2.16.0+cu132", Some("13.2"), false);
        let acc2 = build_accelerator_status(&hw, &probe_unavail, "pass", None, None, None);
        assert_eq!(acc2.state, "detected_not_usable");
        assert!(acc2.detail.contains("CUDA is not available to PyTorch"), "{}", acc2.detail);
        assert!(acc2.detail.contains("13.2"), "{}", acc2.detail);
    }

    #[test]
    fn build_status_cuda_torch_missing_and_setup_warning() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "12.8");
        let probe = TorchProbeSummary::default();
        let acc = build_accelerator_status(&hw, &probe, "not_run", None, None, None);
        assert_eq!(acc.state, "detected_not_usable");
        assert!(acc.detail.contains("PyTorch is not installed"), "{}", acc.detail);
        assert_eq!(acc.fix["cuda"], "cuda");

        let probe_cpu = cuda_probe("2.16.0+cpu", None, false);
        let warning = "CUDA PyTorch install failed on channel cu132; fell back to CPU PyTorch — training will run on CPU. Cause: boom".to_string();
        let acc_warn = build_accelerator_status(
            &hw,
            &probe_cpu,
            "pass",
            None,
            Some(warning.clone()),
            None,
        );
        assert_eq!(acc_warn.setup_warning.as_deref(), Some(warning.as_str()));
        assert!(acc_warn.detail.contains("CUDA PyTorch install failed"), "{}", acc_warn.detail);
    }

    #[test]
    fn build_status_usable_mps() {
        let hw = mps_hw("Apple M2 Pro", "14.5");
        let probe = mps_probe("2.16.0", true, true);
        let acc = build_accelerator_status(&hw, &probe, "pass", None, None, None);
        assert_eq!(acc.state, "usable");
        assert_eq!(acc.kind.as_deref(), Some("mps"));
        assert_eq!(acc.name.as_deref(), Some("Apple M2 Pro"));
        assert_eq!(acc.label, "Apple M2 Pro · Metal ready");
        assert_eq!(acc.fix, json!("none"));
        assert_eq!(acc.selftest, "pass");
        assert_eq!(accelerator_label(&acc), acc.label);

        let decision = plan_train_device("auto", &acc);
        assert!(decision.ok);
        assert_eq!(decision.device_arg, "mps");
        assert_eq!(decision.gpu_warning, None);
        assert!(plan_train_device("mps", &acc).ok);
        assert!(!plan_train_device("cuda", &acc).ok);
    }

    #[test]
    fn build_status_macos_13_too_old_for_metal() {
        let hw = mps_hw("Apple M2 Pro", "13.6");
        let probe = mps_probe("2.16.0", true, false);
        let acc = build_accelerator_status(
            &hw,
            &probe,
            "fail",
            Some("RuntimeError: Metal not available".to_string()),
            None,
            None,
        );
        assert_eq!(acc.state, "detected_not_usable");
        assert!(acc.detail.contains("macOS 13.6 is too old for Metal"), "{}", acc.detail);
        assert!(acc.detail.contains("requires macOS 14.0"), "{}", acc.detail);
        assert_eq!(acc.fix, json!("none"));
        assert!(!plan_train_device("mps", &acc).ok);
        assert_eq!(plan_train_device("auto", &acc).device_arg, "cpu");
    }

    #[test]
    fn build_status_mps_not_built_unavailable_and_selftest_fail() {
        let hw = mps_hw("Apple M2 Pro", "14.5");
        let not_built = build_accelerator_status(
            &hw,
            &mps_probe("2.16.0", false, false),
            "pass",
            None,
            None,
            None,
        );
        assert_eq!(not_built.state, "detected_not_usable");
        assert!(not_built.detail.contains("no Metal (MPS) support"), "{}", not_built.detail);
        assert_eq!(not_built.fix["action"], "setup_python");
        assert_eq!(not_built.fix["cuda"], "auto");

        let unavailable = build_accelerator_status(
            &hw,
            &mps_probe("2.16.0", true, false),
            "pass",
            None,
            None,
            None,
        );
        assert_eq!(unavailable.state, "detected_not_usable");
        assert!(unavailable.detail.contains("not available on this Mac"), "{}", unavailable.detail);

        let selftest_fail = build_accelerator_status(
            &hw,
            &mps_probe("2.16.0", true, true),
            "fail",
            Some("RuntimeError: MPS backend error".to_string()),
            None,
            None,
        );
        assert_eq!(selftest_fail.state, "detected_not_usable");
        assert!(selftest_fail.detail.contains("Metal self-test failed"), "{}", selftest_fail.detail);
        assert!(selftest_fail.detail.contains("RuntimeError: MPS backend error"), "{}", selftest_fail.detail);
        assert!(selftest_fail.detail.contains("PYTORCH_ENABLE_MPS_FALLBACK=1"), "{}", selftest_fail.detail);
        assert_eq!(selftest_fail.fix["cuda"], "auto");
    }

    #[test]
    fn build_status_pure_cpu_and_intel_mac() {
        let hw = HardwareAccelerator::default();
        let acc = build_accelerator_status(&hw, &cpu_probe("2.16.0+cpu"), "pass", None, None, None);
        assert_eq!(acc.state, "none");
        assert_eq!(acc.kind, None);
        assert_eq!(acc.name, None);
        assert_eq!(acc.label, "CPU only");
        assert_eq!(acc.fix, json!("none"));
        assert_eq!(acc.selftest, "pass");
        assert!(acc.detail.contains("CPU only"), "{}", acc.detail);
        assert_eq!(accelerator_label(&acc), acc.label);
        let decision = plan_train_device("auto", &acc);
        assert!(decision.ok);
        assert_eq!(decision.device_arg, "cpu");
        assert_eq!(decision.gpu_warning, None);
        assert!(!plan_train_device("cuda", &acc).ok);

        let cpu_fail = build_accelerator_status(
            &hw,
            &cpu_probe("2.16.0+cpu"),
            "fail",
            Some("RuntimeError: cpu boom".to_string()),
            None,
            None,
        );
        assert_eq!(cpu_fail.state, "none");
        assert!(cpu_fail.detail.contains("CPU self-test failed"), "{}", cpu_fail.detail);

        let intel = HardwareAccelerator {
            macos_version: Some("14.5".to_string()),
            intel_mac: true,
            ..HardwareAccelerator::default()
        };
        let intel_acc =
            build_accelerator_status(&intel, &cpu_probe("2.16.0+cpu"), "pass", None, None, None);
        assert_eq!(intel_acc.state, "none");
        assert_eq!(intel_acc.kind, None);
        assert_eq!(intel_acc.label, "CPU only");
        assert_eq!(intel_acc.fix, json!("none"));
        assert!(intel_acc.detail.contains("Intel Mac"), "{}", intel_acc.detail);
    }

    #[test]
    fn plan_train_device_validates_and_handles_edge_cases() {
        let hw = nvidia_hw("NVIDIA GeForce RTX 4070", "13.2");
        let acc = build_accelerator_status(
            &hw,
            &cuda_probe("2.16.0+cpu", None, false),
            "pass",
            None,
            None,
            None,
        );
        let invalid = plan_train_device("tpu", &acc);
        assert!(!invalid.ok);
        assert_eq!(invalid.reason_code.as_deref(), Some("invalid_device"));
        assert_eq!(invalid.suggested_fix, json!("none"));
        assert!(invalid.error_message.unwrap_or_default().contains("tpu"));

        // Trim/lowercase and empty defaults to auto.
        let empty = plan_train_device("  ", &acc);
        assert!(empty.ok);
        assert_eq!(empty.device_arg, "cpu");
        assert!(empty.gpu_warning.is_some());
        let auto_upper = plan_train_device("  AUTO ", &acc);
        assert_eq!(auto_upper.device_arg, "cpu");
        let explicit_upper = plan_train_device("  CUDA ", &acc);
        assert!(!explicit_upper.ok);
        assert_eq!(explicit_upper.reason_code.as_deref(), Some("accelerator_not_usable"));
    }

    #[test]
    fn downgrade_required_error_message_is_actionable() {
        let err = DowngradeRequiredError {
            installed_version: "2.16.0+cpu".to_string(),
            candidate_version: "2.6.0".to_string(),
            channel: "cu124".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("downgrade_requires_confirmation"), "{msg}");
        assert!(msg.contains("2.16.0+cpu"), "{msg}");
        assert!(msg.contains("2.6.0"), "{msg}");
        assert!(msg.contains("cu124"), "{msg}");
        assert!(msg.contains("allow_downgrade=true"), "{msg}");
        assert!(msg.contains("--allow-downgrade"), "{msg}");
        assert!(msg.contains("--cuda cpu"), "{msg}");
    }

    #[test]
    fn parse_probe_stdout_reads_full_torch_and_gpu_fields() {
        let stdout = "UserWarning: something harmless\nWARNING: extra line\n{\"version\":\"3.12.4\",\"py_major_minor\":\"3.12\",\"missing\":[],\"gpu_available\":true,\"gpu_name\":\"NVIDIA GeForce RTX 4070\",\"torch_version\":\"2.16.0+cu128\",\"torch_cuda_build\":\"12.8\",\"cuda_available\":true,\"cuda_device_count\":1,\"cuda_device_name\":\"NVIDIA GeForce RTX 4070\",\"mps_built\":false,\"mps_available\":false}\n";
        let probe = parse_probe_stdout(stdout);
        assert_eq!(probe.issue, None);
        assert!(probe.missing_packages.is_empty());
        assert_eq!(probe.python_version.as_deref(), Some("3.12.4"));
        assert_eq!(probe.py_major_minor.as_deref(), Some("3.12"));
        assert!(probe.gpu_available);
        assert_eq!(probe.gpu_name.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert_eq!(probe.torch_version.as_deref(), Some("2.16.0+cu128"));
        assert_eq!(probe.torch_cuda_build.as_deref(), Some("12.8"));
        assert!(probe.cuda_available);
        assert_eq!(probe.cuda_device_count, 1);
        assert_eq!(probe.cuda_device_name.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert!(!probe.mps_built);
        assert!(!probe.mps_available);
    }

    #[test]
    fn parse_probe_stdout_reports_missing_packages() {
        let stdout = "some warning\n{\"version\":\"3.12.4\",\"py_major_minor\":\"3.12\",\"missing\":[\"torch\",\"onnx\"],\"gpu_available\":false,\"gpu_name\":null,\"torch_version\":null,\"torch_cuda_build\":null,\"cuda_available\":false,\"cuda_device_count\":0,\"cuda_device_name\":null,\"mps_built\":false,\"mps_available\":false}\n";
        let probe = parse_probe_stdout(stdout);
        assert_eq!(probe.missing_packages, vec!["torch".to_string(), "onnx".to_string()]);
        let issue = probe.issue.expect("missing packages must produce an issue");
        assert!(issue.contains("Missing Python packages"), "{issue}");
        assert!(issue.contains("torch") && issue.contains("onnx"), "{issue}");
    }

    #[test]
    fn parse_probe_stdout_without_json_line_fails_gracefully() {
        let probe = parse_probe_stdout("Traceback (most recent call last):\nImportError: nope\n");
        assert_eq!(
            probe.issue.as_deref(),
            Some("Could not parse Python environment probe output.")
        );
        assert_eq!(probe.python_version, None);
        assert!(!probe.gpu_available);
        assert!(!probe.cuda_available);
    }

    #[test]
    fn format_pci_display_adapter_filters_non_display_classes() {
        assert_eq!(format_pci_display_adapter("0x060000", "0x8086", "0x1234"), None);
        assert_eq!(format_pci_display_adapter("0x0c0330", "0x1022", "0x149c"), None);
        assert_eq!(format_pci_display_adapter("0x020000", "0x8086", "0x15bc"), None);
        assert_eq!(format_pci_display_adapter("not-hex", "0x1002", "0x73ff"), None);

        let amd = format_pci_display_adapter("0x030000", "0x1002", "0x73ff")
            .expect("VGA controller is a display adapter");
        assert!(amd.contains("AMD"), "{amd}");
        assert!(amd.contains("PCI 1002:73ff"), "{amd}");
        let intel = format_pci_display_adapter("0x030200", "0x8086", "0x46a6")
            .expect("3D controller is a display adapter");
        assert!(intel.contains("Intel"), "{intel}");
        assert!(intel.contains("PCI 8086:46a6"), "{intel}");
        let nvidia = format_pci_display_adapter("0x030000", "0x10de", "0x2684")
            .expect("NVIDIA display adapter");
        assert!(nvidia.contains("NVIDIA"), "{nvidia}");
        assert!(nvidia.contains("PCI 10de:2684"), "{nvidia}");
    }

    #[test]
    fn build_status_cpu_only_reports_display_adapter_for_information() {
        let hw = HardwareAccelerator {
            display_adapters: vec!["AMD/ATI display adapter (PCI 1002:73ff)".to_string()],
            ..HardwareAccelerator::default()
        };
        let acc = build_accelerator_status(&hw, &cpu_probe("2.16.0+cpu"), "pass", None, None, None);
        assert_eq!(acc.state, "none");
        assert_eq!(acc.kind, None);
        assert_eq!(acc.label, "CPU only");
        assert_eq!(acc.fix, json!("none"));
        assert!(acc.detail.contains("no training accelerator"), "{}", acc.detail);
        assert!(acc.detail.contains("AMD/ATI"), "{}", acc.detail);
        assert!(acc.detail.contains("PCI 1002:73ff"), "{}", acc.detail);
        assert!(acc.detail.contains("CPU only"), "{}", acc.detail);

        // Without display adapters the detail stays clean and generic.
        let plain = build_accelerator_status(
            &HardwareAccelerator::default(),
            &cpu_probe("2.16.0+cpu"),
            "pass",
            None,
            None,
            None,
        );
        assert_eq!(plain.state, "none");
        assert_eq!(
            plain.detail,
            "CPU only — no supported training accelerator detected (training will run on CPU)"
        );
    }

    #[test]
    fn select_cuda_channel_offline_empty_map_prefers_installed_version_match() {
        let map = HashMap::new();
        let sel = select_cuda_channel(
            "auto",
            Some((13, 2)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.14.1+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu130");
        assert_eq!(sel.torch_version, "2.14.1");
        assert!(!sel.downgrade_required);

        let downgrade = select_cuda_channel(
            "auto",
            Some((12, 4)),
            "3.12",
            "linux",
            "x86_64",
            Some("2.16.0+cpu"),
            &map,
        )
        .unwrap();
        assert_eq!(downgrade.channel, "cu124");
        assert_eq!(downgrade.torch_version, "2.6.0");
        assert!(downgrade.downgrade_required);
    }

    #[test]
    fn select_cuda_channel_empty_vec_entry_uses_offline_fallback() {
        let map = avail_map(&[("cu132", &[])]);
        let sel = select_cuda_channel(
            "auto",
            Some((13, 2)),
            "3.12",
            "linux",
            "x86_64",
            None,
            &map,
        )
        .unwrap();
        assert_eq!(sel.channel, "cu132");
        assert_eq!(sel.torch_version, "2.16.0");
        assert!(!sel.downgrade_required);
    }
}
