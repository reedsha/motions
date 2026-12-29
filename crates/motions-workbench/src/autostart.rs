//! Automatic local startup of `motions-workbench` for `motions mcp`.
//!
//! Only triggers for loopback HTTP URLs (`127.0.0.1`, `localhost`, `[::1]`) and
//! never writes to `stdout` (MCP stdio is strictly protocol-only).

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Shared Tauri / desktop application identifier for `motions-lab` user data directories.
pub const APP_IDENTIFIER: &str = "org.motions.lab";

/// Discovery file written by a running local `motions` engine inside `data_dir`.
pub const SERVER_RECORD_FILE: &str = "server.json";

/// Default wait budget after spawning `motions-workbench`.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(15);

/// Live discovery record written to `<data_dir>/server.json` while the engine runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServerRecord {
    pub url: String,
    pub host: String,
    pub port: u16,
    pub pid: u32,
    pub version: String,
    pub bin_path: String,
    pub data_dir: String,
    pub started_at_ms: u64,
}

/// Returns `<data_dir>/server.json`.
pub fn server_record_path(data_dir: &Path) -> PathBuf {
    data_dir.join(SERVER_RECORD_FILE)
}

/// Atomically writes `<data_dir>/server.json` so CLI/MCP/GUI always find the active engine.
pub fn write_server_record(data_dir: &Path, record: &ServerRecord) -> std::io::Result<()> {
    fs::create_dir_all(data_dir)?;
    let target = server_record_path(data_dir);
    let tmp = data_dir.join(format!("{SERVER_RECORD_FILE}.tmp.{}", record.pid));
    let json = serde_json::to_string_pretty(record)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(&tmp, json)?;
    if let Err(err) = fs::rename(&tmp, &target) {
        // Windows rename does not always replace an existing destination file.
        if target.exists() {
            let _ = fs::remove_file(&target);
            fs::rename(&tmp, &target)?;
        } else {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    }
    Ok(())
}

/// Reads `<data_dir>/server.json` if present and valid.
pub fn read_server_record(data_dir: &Path) -> Option<ServerRecord> {
    let raw = fs::read_to_string(server_record_path(data_dir)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Removes `<data_dir>/server.json` only if it belongs to `pid` (prevents restart races).
pub fn remove_server_record_if_pid(data_dir: &Path, pid: u32) {
    if let Some(rec) = read_server_record(data_dir)
        && rec.pid == pid
    {
        let _ = fs::remove_file(server_record_path(data_dir));
    }
}

/// Configuration controlling automatic local startup of `motions-workbench`.
#[derive(Debug, Clone)]
pub struct AutostartConfig {
    pub enabled: bool,
    pub workbench_bin: Option<PathBuf>,
    pub repo_root: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub wait_timeout: Duration,
}

impl Default for AutostartConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            workbench_bin: None,
            repo_root: None,
            data_dir: None,
            wait_timeout: DEFAULT_START_TIMEOUT,
        }
    }
}

/// Resolved filesystem paths passed to `motions-workbench`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPaths {
    pub repo_root: PathBuf,
    pub ui_dir: PathBuf,
    pub data_dir: PathBuf,
    pub bundle_dir: PathBuf,
}

/// Prevents two concurrent calls in the same process from racing to spawn twice.
static START_LOCK: Mutex<()> = Mutex::new(());

/// Parses a loopback `http://` URL into `(bind_host, port)`.
///
/// Returns `None` for non-HTTP schemes or non-loopback hosts so auto-start
/// never spawns a local process for a remote server URL.
pub fn parse_loopback_host_port(server_url: &str) -> Option<(String, u16)> {
    let trimmed = server_url.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("http://")?;
    let authority = rest.split('/').next()?;
    let authority = authority.split('?').next()?;
    let authority = authority.split('#').next()?;
    if authority.is_empty() || authority.contains('@') {
        return None;
    }

    if let Some(after_bracket) = authority.strip_prefix('[') {
        let (host, tail) = after_bracket.split_once(']')?;
        if host != "::1" {
            return None;
        }
        let port = if tail.is_empty() {
            80
        } else {
            let port_str = tail.strip_prefix(':')?;
            let p: u16 = port_str.parse().ok()?;
            if p == 0 {
                return None;
            }
            p
        };
        return Some(("::1".to_string(), port));
    }

    let (host, port) = match authority.rsplit_once(':') {
        Some((h, port_str)) => {
            let p: u16 = port_str.parse().ok()?;
            if p == 0 {
                return None;
            }
            (h, p)
        }
        None => (authority, 80),
    };

    match host.to_ascii_lowercase().as_str() {
        "127.0.0.1" => Some(("127.0.0.1".to_string(), port)),
        "localhost" => Some(("127.0.0.1".to_string(), port)),
        _ => None,
    }
}

/// Probes `GET <server_url>/api/health` with a short timeout and returns the JSON body when healthy.
pub fn fetch_health(server_url: &str) -> Option<Value> {
    let url = format!("{}/api/health", server_url.trim().trim_end_matches('/'));
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_millis(300)))
        .timeout_connect(Some(Duration::from_millis(300)))
        .timeout_per_call(Some(Duration::from_millis(800)))
        .build();
    let agent = ureq::Agent::new_with_config(cfg);
    let mut resp = agent.get(&url).call().ok()?;
    if resp.status().as_u16() != 200 {
        return None;
    }
    let text = resp.body_mut().read_to_string().ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    (val.get("ok").and_then(Value::as_bool) == Some(true)).then_some(val)
}

/// Returns `true` when `GET <server_url>/api/health` answers 200 with `{"ok": true}`.
pub fn is_workbench_healthy(server_url: &str) -> bool {
    fetch_health(server_url).is_some()
}

/// Discovers a live local engine via `<data_dir>/server.json` (cleaning up stale files).
pub fn discover_running_server(data_dir: Option<&Path>) -> Option<(ServerRecord, Value)> {
    let dir = data_dir
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os("MOTIONS_DATA_DIR")
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty())
        })
        .unwrap_or_else(default_user_data_dir);
    let rec = read_server_record(&dir)?;
    if let Some(health) = fetch_health(&rec.url) {
        return Some((rec, health));
    }
    // Stale record from a crashed/killed server — clean up safely.
    remove_server_record_if_pid(&dir, rec.pid);
    None
}

/// Binds `127.0.0.1:<preferred>`, falling back to an ephemeral free loopback port if busy.
pub fn pick_loopback_port(preferred: u16) -> Result<u16, String> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        return Ok(listener.local_addr().map_err(|e| e.to_string())?.port());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("failed to bind a free loopback port: {e}"))?;
    Ok(listener.local_addr().map_err(|e| e.to_string())?.port())
}

/// Reuses a discovered healthy server (or `preferred_port`), or starts a fresh one on a free port.
///
/// Returns `(server_url, started_new_server)`.
pub fn ensure_default_server_running(
    preferred_port: u16,
    cfg: &AutostartConfig,
) -> Result<(String, bool), String> {
    if let Some((rec, _)) = discover_running_server(cfg.data_dir.as_deref()) {
        return Ok((rec.url, false));
    }
    let default_url = format!("http://127.0.0.1:{preferred_port}");
    if is_workbench_healthy(&default_url) {
        return Ok((default_url, false));
    }
    if !cfg.enabled {
        return Err("local motions server is not running and auto-start is disabled".to_string());
    }
    let port = pick_loopback_port(preferred_port)?;
    let url = format!("http://127.0.0.1:{port}");
    let started = ensure_workbench_running(&url, cfg)?;
    Ok((url, started))
}

/// Finds an installed `motions-lab` (or legacy `motions Workbench`) desktop application binary/bundle.
pub fn find_desktop_app_for_env(
    os: crate::mcp_install::TargetOs,
    home_dir: &Path,
    local_appdata_dir: Option<&Path>,
    path_var: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    use crate::mcp_install::TargetOs;
    match os {
        TargetOs::MacOs => {
            let candidates = [
                PathBuf::from("/Applications/motions-lab.app"),
                home_dir.join("Applications").join("motions-lab.app"),
                PathBuf::from("/Applications/motions Workbench.app"),
                home_dir.join("Applications").join("motions Workbench.app"),
            ];
            candidates.into_iter().find(|p| p.is_dir())
        }
        TargetOs::Windows => {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Some(la) = local_appdata_dir {
                for dir in ["motions-lab", "Programs\\motions-lab", "motions Workbench", "Programs\\motions Workbench"] {
                    candidates.push(la.join(dir).join("motions-desktop.exe"));
                    candidates.push(la.join(dir).join("motions-lab.exe"));
                }
            }
            candidates.push(PathBuf::from(r"C:\Program Files\motions-lab\motions-desktop.exe"));
            candidates.push(PathBuf::from(r"C:\Program Files\motions-lab\motions-lab.exe"));
            candidates.push(PathBuf::from(r"C:\Program Files\motions Workbench\motions-desktop.exe"));
            candidates.into_iter().find(|p| p.is_file())
        }
        TargetOs::Linux => {
            let candidates = [
                PathBuf::from("/usr/bin/motions-desktop"),
                PathBuf::from("/usr/bin/motions-lab"),
                PathBuf::from("/usr/local/bin/motions-desktop"),
                PathBuf::from("/usr/local/bin/motions-lab"),
                home_dir.join(".local").join("bin").join("motions-desktop"),
                home_dir.join(".local").join("bin").join("motions-lab"),
            ];
            if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
                return Some(found);
            }
            if let Some(pv) = path_var {
                for name in ["motions-desktop", "motions-lab"] {
                    for dir in std::env::split_paths(pv) {
                        let c = dir.join(name);
                        if c.is_file() {
                            return Some(c);
                        }
                    }
                }
            }
            None
        }
    }
}

/// Detects an installed `motions-lab` desktop application on the current machine.
pub fn find_desktop_app() -> Option<PathBuf> {
    let env = crate::mcp_install::PlatformEnv::current();
    let local_appdata = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let path_var = std::env::var_os("PATH");
    find_desktop_app_for_env(env.os, &env.home_dir, local_appdata.as_deref(), path_var.as_deref())
}

/// Launches (or focuses) the installed `motions-lab` desktop app.
pub fn launch_desktop_app(app_path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg("-a")
            .arg(app_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        Command::new(app_path)
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display {
            return false;
        }
        Command::new(app_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
}

fn workbench_exe_name() -> &'static str {
    if cfg!(windows) {
        "motions-workbench.exe"
    } else {
        "motions-workbench"
    }
}

fn cli_exe_name() -> &'static str {
    if cfg!(windows) {
        "motions.exe"
    } else {
        "motions"
    }
}

/// Returns `true` if `path` refers to the unified `motions` CLI executable
/// (which hosts `motions serve`) rather than legacy `motions-workbench`.
pub fn is_motions_cli_executable(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower == "motions" || lower == "motions.exe" {
        return true;
    }
    lower.starts_with("motions-")
        && !lower.starts_with("motions-workbench")
        && !lower.starts_with("motions-infer")
        && !lower.starts_with("motions-desktop")
        && !lower.starts_with("motions-lab")
        && (!cfg!(windows) || lower.ends_with(".exe"))
}

/// Locates the server executable (`motions` CLI hosting `motions serve`, or legacy `motions-workbench`).
///
/// Order: explicit override → current `motions` executable → sibling `motions` / `motions-<triple>`
/// (including `motions-origin.txt` and canonical target dir) → legacy sibling `motions-workbench`
/// → `PATH` (`motions` first, then `motions-workbench`).
/// If `explicit` is supplied, it must exist (no silent fallback).
pub fn find_workbench_binary(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }

    if let Ok(current_exe) = std::env::current_exe() {
        let canonical = fs::canonicalize(&current_exe).unwrap_or_else(|_| current_exe.clone());
        if crate::path_install::is_valid_motions_cli_binary(&canonical) {
            return Some(canonical);
        }
        if crate::path_install::is_valid_motions_cli_binary(&current_exe) {
            return Some(current_exe);
        }
    }

    let check_dir_for = |dir: &Path, plain_name: &str, prefix: &str, reject_prefixes: &[&str]| -> Option<PathBuf> {
        let sibling = dir.join(plain_name);
        if sibling.is_file() {
            return Some(sibling);
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let candidate = entry.path();
                if let Some(name) = candidate.file_name().and_then(|n| n.to_str())
                    && name.starts_with(prefix)
                    && !reject_prefixes.iter().any(|p| name.starts_with(p))
                    && (!cfg!(windows) || name.ends_with(".exe"))
                    && candidate.is_file()
                {
                    return Some(candidate);
                }
            }
        }
        None
    };

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(dir) = current_exe.parent() {
            search_dirs.push(dir.to_path_buf());
            let origin_file = dir.join(crate::path_install::ORIGIN_FILE_NAME);
            if let Ok(raw) = fs::read_to_string(&origin_file) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    search_dirs.push(PathBuf::from(trimmed));
                }
            }
        }
        if let Ok(canon) = fs::canonicalize(&current_exe)
            && let Some(dir) = canon.parent()
            && !search_dirs.iter().any(|d| d == dir)
        {
            search_dirs.push(dir.to_path_buf());
        }
    }

    for dir in &search_dirs {
        if let Some(found) = check_dir_for(
            dir,
            cli_exe_name(),
            "motions-",
            &["motions-workbench", "motions-infer", "motions-desktop", "motions-lab"],
        ) {
            return Some(found);
        }
    }
    for dir in &search_dirs {
        if let Some(found) = check_dir_for(dir, workbench_exe_name(), "motions-workbench-", &[]) {
            return Some(found);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for exe_name in [cli_exe_name(), workbench_exe_name()] {
            for dir in std::env::split_paths(&path_var) {
                let candidate = dir.join(exe_name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

/// Resolves the shared per-user data directory matching the `motions-lab` desktop app
/// (`org.motions.lab`) across Linux, macOS, and Windows.
///
/// If an existing legacy `.../org.motions.workbench/project_index.json` or
/// `.../motions/project_index.json` exists and the new `org.motions.lab` directory
/// does not have a project index yet, the legacy directory is preserved so existing
/// local data is never orphaned.
pub fn default_user_data_dir() -> PathBuf {
    let root = preferred_user_data_root();
    let preferred = root.join(APP_IDENTIFIER);
    if preferred.join("project_index.json").is_file() {
        return preferred;
    }
    for legacy_name in ["org.motions.workbench", "motions"] {
        let legacy = root.join(legacy_name);
        if legacy.join("project_index.json").is_file() {
            return legacy;
        }
    }
    preferred
}

fn preferred_user_data_root() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support");
        }
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        let p = PathBuf::from(xdg);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".local").join("share");
    }
    PathBuf::from(".")
}

/// Resolves `--repo-root`, `--ui-dir`, `--data-dir`, and `--bundle-dir`.
pub fn resolve_launch_paths(workbench_bin: &Path, cfg: &AutostartConfig) -> LaunchPaths {
    let bin_dir = workbench_bin.parent().map(Path::to_path_buf);

    let explicit_or_bundled_root = if let Some(explicit) = &cfg.repo_root {
        Some(explicit.clone())
    } else if let Some(dir) = &bin_dir
        && dir.join("ui").join("index.html").is_file()
    {
        Some(dir.clone())
    } else if let Some(dir) = &bin_dir
        && dir.join("resources").join("ui").join("index.html").is_file()
    {
        Some(dir.join("resources"))
    } else if let Some(mac_res) = bin_dir
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("Resources"))
        && mac_res.join("ui").join("index.html").is_file()
    {
        Some(mac_res)
    } else if let Some(linux_res) = bin_dir
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("lib").join("motions-lab"))
        && linux_res.join("ui").join("index.html").is_file()
    {
        Some(linux_res)
    } else if let Some(linux_res) = bin_dir
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("lib").join("motions Workbench"))
        && linux_res.join("ui").join("index.html").is_file()
    {
        Some(linux_res)
    } else if let Ok(cwd) = std::env::current_dir()
        && crate::is_dev_checkout(&cwd)
    {
        Some(cwd)
    } else {
        None
    };

    // Unified default workspace: always share `org.motions.workbench` across
    // CLI, MCP, and Desktop App (unless overridden via explicit `--data-dir` / `MOTIONS_DATA_DIR`),
    // while keeping `repo_root` / `ui_dir` pointed at a dev checkout when running inside one.
    let data_dir = cfg.data_dir.clone().unwrap_or_else(default_user_data_dir);
    let bundle_dir = data_dir.join("bundle");
    let repo_root = explicit_or_bundled_root.unwrap_or_else(|| data_dir.clone());
    let ui_dir = repo_root.join("ui");

    LaunchPaths {
        repo_root,
        ui_dir,
        data_dir,
        bundle_dir,
    }
}

fn read_log_tail(path: &Path, max_bytes: usize) -> String {
    let Ok(mut file) = fs::File::open(path) else {
        return String::new();
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return String::new();
    };
    let start = len.saturating_sub(max_bytes as u64);
    let _ = file.seek(SeekFrom::Start(start));
    let mut buf = Vec::new();
    let _ = file.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).trim().to_string()
}

/// Ensures a local `motions-workbench` server is running for `server_url`.
///
/// Returns `Ok(true)` if this call spawned a new server, `Ok(false)` if auto-start
/// is disabled, the URL is non-loopback, or a healthy server is already listening.
pub fn ensure_workbench_running(server_url: &str, cfg: &AutostartConfig) -> Result<bool, String> {
    if !cfg.enabled {
        return Ok(false);
    }
    let Some((bind_host, port)) = parse_loopback_host_port(server_url) else {
        return Ok(false);
    };
    if is_workbench_healthy(server_url) {
        return Ok(false);
    }

    let _guard = START_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Re-check after acquiring the lock in case another caller just finished starting it.
    if is_workbench_healthy(server_url) {
        return Ok(false);
    }

    let bin = find_workbench_binary(cfg.workbench_bin.as_deref()).ok_or_else(|| {
        match &cfg.workbench_bin {
            Some(p) => format!(
                "configured workbench binary not found at {}",
                p.display()
            ),
            None => "could not find motions-workbench next to motions or on PATH (pass --workbench-bin / MOTIONS_WORKBENCH_BIN, or start the desktop app)".to_string(),
        }
    })?;

    let paths = resolve_launch_paths(&bin, cfg);

    let _ = fs::create_dir_all(&paths.data_dir);
    let _ = fs::create_dir_all(&paths.bundle_dir);
    let log_path = paths.data_dir.join("workbench.log");
    let stdout_stdio = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let stderr_stdio = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(&bin);
    if is_motions_cli_executable(&bin) {
        cmd.arg("serve");
    }
    cmd.arg("--host")
        .arg(&bind_host)
        .arg("--port")
        .arg(port.to_string())
        .arg("--repo-root")
        .arg(&paths.repo_root)
        .arg("--data-dir")
        .arg(&paths.data_dir)
        .arg("--ui-dir")
        .arg(&paths.ui_dir)
        .arg("--bundle-dir")
        .arg(&paths.bundle_dir)
        .arg("--no-auto-path")
        .stdin(Stdio::null())
        .stdout(stdout_stdio)
        .stderr(stderr_stdio);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", bin.display()))?;

    let deadline = Instant::now() + cfg.wait_timeout;
    loop {
        if is_workbench_healthy(server_url) {
            eprintln!(
                "motions mcp: auto-started motions-workbench at {server_url} (pid={}, log={})",
                child.id(),
                log_path.display()
            );
            return Ok(true);
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                // Another process may have bound the port right as we spawned.
                if is_workbench_healthy(server_url) {
                    return Ok(false);
                }
                let tail = read_log_tail(&log_path, 1024);
                return Err(format!(
                    "motions-workbench exited early ({status}) before answering /api/health. Log ({}): {tail}",
                    log_path.display()
                ));
            }
            Ok(None) => {}
            Err(e) => {
                return Err(format!("failed checking motions-workbench process: {e}"));
            }
        }
        if Instant::now() >= deadline {
            let tail = read_log_tail(&log_path, 1024);
            return Err(format!(
                "timed out after {}s waiting for motions-workbench at {server_url}. Log ({}): {tail}",
                cfg.wait_timeout.as_secs(),
                log_path.display()
            ));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_loopback_urls_and_rejects_remote() {
        assert_eq!(
            parse_loopback_host_port("http://127.0.0.1:8765"),
            Some(("127.0.0.1".to_string(), 8765))
        );
        assert_eq!(
            parse_loopback_host_port("http://localhost:9001/"),
            Some(("127.0.0.1".to_string(), 9001))
        );
        assert_eq!(
            parse_loopback_host_port("http://[::1]:8765"),
            Some(("::1".to_string(), 8765))
        );
        assert_eq!(parse_loopback_host_port("https://127.0.0.1:8765"), None);
        assert_eq!(parse_loopback_host_port("http://192.168.1.50:8765"), None);
        assert_eq!(parse_loopback_host_port("http://example.com:8765"), None);
        assert_eq!(parse_loopback_host_port("http://user:pass@127.0.0.1:8765"), None);
        assert_eq!(parse_loopback_host_port("http://127.0.0.1:0"), None);
    }

    #[test]
    fn resolve_launch_paths_detects_dev_checkout_and_bundled_layout() {
        let base = std::env::temp_dir().join(format!(
            "motions_autostart_paths_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let dev = base.join("dev");
        fs::create_dir_all(dev.join("ui")).unwrap();
        fs::write(dev.join("ui/index.html"), "<!doctype html>").unwrap();
        fs::create_dir_all(dev.join("rubrics")).unwrap();
        fs::write(dev.join("Cargo.toml"), "[workspace]\n").unwrap();
        let dev_bin = dev.join("motions-workbench");
        let cfg = AutostartConfig::default();
        let resolved = resolve_launch_paths(&dev_bin, &cfg);
        assert_eq!(resolved.repo_root, dev);
        assert_eq!(resolved.ui_dir, dev.join("ui"));
        assert_eq!(resolved.data_dir, default_user_data_dir());
        assert_eq!(resolved.bundle_dir, default_user_data_dir().join("bundle"));

        // Non-checkout macOS bundle layout with explicit data_dir override.
        let app = base.join("motions.app").join("Contents");
        fs::create_dir_all(app.join("MacOS")).unwrap();
        fs::create_dir_all(app.join("Resources").join("ui")).unwrap();
        fs::write(app.join("Resources").join("ui/index.html"), "<!doctype html>").unwrap();
        let custom_data = base.join("user_data");
        let cfg2 = AutostartConfig {
            data_dir: Some(custom_data.clone()),
            ..AutostartConfig::default()
        };
        let resolved2 = resolve_launch_paths(&app.join("MacOS").join("motions-workbench"), &cfg2);
        assert_eq!(resolved2.repo_root, app.join("Resources"));
        assert_eq!(resolved2.ui_dir, app.join("Resources").join("ui"));
        assert_eq!(resolved2.data_dir, custom_data);
        assert_eq!(resolved2.bundle_dir, custom_data.join("bundle"));

        // Standalone single-binary layout: no ui/ folder next to binary.
        let solo_dir = base.join("solo_bin");
        fs::create_dir_all(&solo_dir).unwrap();
        let solo_bin = solo_dir.join("motions");
        let solo_data = base.join("solo_data");
        let cfg3 = AutostartConfig {
            data_dir: Some(solo_data.clone()),
            ..AutostartConfig::default()
        };
        let resolved3 = resolve_launch_paths(&solo_bin, &cfg3);
        assert_eq!(resolved3.repo_root, solo_data);
        assert_eq!(resolved3.data_dir, solo_data);
        assert_eq!(resolved3.bundle_dir, solo_data.join("bundle"));
        assert!(is_motions_cli_executable(&solo_bin));
        let sidecar = if cfg!(windows) {
            Path::new("/tmp/motions-x86_64-pc-windows-msvc.exe")
        } else {
            Path::new("/tmp/motions-x86_64-unknown-linux-gnu")
        };
        assert!(is_motions_cli_executable(sidecar));
        assert!(!is_motions_cli_executable(Path::new("/tmp/motions-workbench")));
        assert!(!is_motions_cli_executable(Path::new("/tmp/motions-infer")));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn disabled_or_remote_autostart_is_noop() {
        let off = AutostartConfig {
            enabled: false,
            ..AutostartConfig::default()
        };
        assert_eq!(ensure_workbench_running("http://127.0.0.1:9", &off), Ok(false));
        assert_eq!(
            ensure_workbench_running("http://example.com:8765", &AutostartConfig::default()),
            Ok(false)
        );
    }

    #[test]
    fn server_record_write_read_and_pid_guarded_remove() {
        let base = std::env::temp_dir().join(format!(
            "motions_server_record_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let rec = ServerRecord {
            url: "http://127.0.0.1:19999".to_string(),
            host: "127.0.0.1".to_string(),
            port: 19999,
            pid: 4242,
            version: "0.0.1-prototype".to_string(),
            bin_path: "/tmp/motions".to_string(),
            data_dir: base.display().to_string(),
            started_at_ms: 123456,
        };
        write_server_record(&base, &rec).expect("write record");
        assert_eq!(read_server_record(&base), Some(rec.clone()));

        // Mismatched PID must NOT delete another server's record.
        remove_server_record_if_pid(&base, 9999);
        assert!(server_record_path(&base).is_file());

        // Matching PID removes cleanly.
        remove_server_record_if_pid(&base, 4242);
        assert!(!server_record_path(&base).exists());

        // Stale record (unreachable URL) is cleaned up by discover_running_server.
        let stale = ServerRecord {
            url: "http://127.0.0.1:9".to_string(),
            ..rec
        };
        write_server_record(&base, &stale).expect("write stale");
        assert!(discover_running_server(Some(&base)).is_none());
        assert!(!server_record_path(&base).exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn find_desktop_app_detects_platform_paths() {
        use crate::mcp_install::TargetOs;
        let base = std::env::temp_dir().join(format!(
            "motions_desktop_detect_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let home = base.join("home");
        let local_appdata = base.join("localappdata");
        let bin_dir = base.join("bin");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&local_appdata).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let mac_app = home.join("Applications/motions-lab.app");
        fs::create_dir_all(&mac_app).unwrap();
        assert_eq!(
            find_desktop_app_for_env(TargetOs::MacOs, &home, None, None),
            Some(mac_app)
        );

        let win_exe = local_appdata.join("motions-lab/motions-desktop.exe");
        fs::create_dir_all(win_exe.parent().unwrap()).unwrap();
        fs::write(&win_exe, b"exe").unwrap();
        assert_eq!(
            find_desktop_app_for_env(TargetOs::Windows, &home, Some(&local_appdata), None),
            Some(win_exe)
        );

        let linux_bin = bin_dir.join("motions-desktop");
        fs::write(&linux_bin, b"elf").unwrap();
        assert_eq!(
            find_desktop_app_for_env(
                TargetOs::Linux,
                &home,
                None,
                Some(bin_dir.as_os_str())
            ),
            Some(linux_bin)
        );

        let _ = fs::remove_dir_all(&base);
    }
}
