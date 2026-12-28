//! Automatic local startup of `motions-workbench` for `motions mcp`.
//!
//! Only triggers for loopback HTTP URLs (`127.0.0.1`, `localhost`, `[::1]`) and
//! never writes to `stdout` (MCP stdio is strictly protocol-only).

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;

/// Shared Tauri / desktop application identifier used for user data directories.
pub const APP_IDENTIFIER: &str = "org.motions.workbench";

/// Default wait budget after spawning `motions-workbench`.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(15);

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

/// Returns `true` when `GET <server_url>/api/health` answers 200 with `{"ok": true}`.
pub fn is_workbench_healthy(server_url: &str) -> bool {
    let url = format!("{}/api/health", server_url.trim().trim_end_matches('/'));
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_millis(300)))
        .timeout_connect(Some(Duration::from_millis(300)))
        .timeout_per_call(Some(Duration::from_millis(800)))
        .build();
    let agent = ureq::Agent::new_with_config(cfg);
    let Ok(mut resp) = agent.get(&url).call() else {
        return false;
    };
    if resp.status().as_u16() != 200 {
        return false;
    }
    let Ok(text) = resp.body_mut().read_to_string() else {
        return false;
    };
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v.get("ok").and_then(Value::as_bool))
        == Some(true)
}

fn workbench_exe_name() -> &'static str {
    if cfg!(windows) {
        "motions-workbench.exe"
    } else {
        "motions-workbench"
    }
}

/// Locates the `motions-workbench` binary.
///
/// Order: explicit override → sibling of current `motions` executable (and its canonical target)
/// → `motions-origin.txt` sibling folder (for copied Windows/AppImage installs) → `PATH`.
/// If `explicit` is supplied, it must exist (no silent fallback).
pub fn find_workbench_binary(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }

    let exe_name = workbench_exe_name();
    let check_dir = |dir: &Path| -> Option<PathBuf> {
        let sibling = dir.join(exe_name);
        if sibling.is_file() {
            return Some(sibling);
        }
        // Check macOS/Tauri sidecar naming convention in the same folder.
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let candidate = entry.path();
                if let Some(name) = candidate.file_name().and_then(|n| n.to_str())
                    && name.starts_with("motions-workbench-")
                    && (!cfg!(windows) || name.ends_with(".exe"))
                    && candidate.is_file()
                {
                    return Some(candidate);
                }
            }
        }
        None
    };

    if let Ok(current_exe) = std::env::current_exe() {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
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
        for dir in search_dirs {
            if let Some(found) = check_dir(&dir) {
                return Some(found);
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Resolves the shared per-user data directory matching the Tauri desktop app
/// (`org.motions.workbench`) across Linux, macOS, and Windows.
///
/// If an existing legacy `.../motions/project_index.json` exists and the new
/// `org.motions.workbench` directory does not have a project index yet, the
/// legacy directory is preserved so existing local data is never orphaned.
pub fn default_user_data_dir() -> PathBuf {
    let preferred = preferred_user_data_root().join(APP_IDENTIFIER);
    let legacy = preferred_user_data_root().join("motions");
    if !preferred.join("project_index.json").is_file()
        && legacy.join("project_index.json").is_file()
    {
        return legacy;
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

    let repo_root = if let Some(explicit) = &cfg.repo_root {
        explicit.clone()
    } else if let Some(dir) = &bin_dir
        && dir.join("ui").is_dir()
    {
        dir.clone()
    } else if let Some(dir) = &bin_dir
        && dir.join("resources").join("ui").is_dir()
    {
        dir.join("resources")
    } else if let Some(mac_res) = bin_dir
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("Resources"))
        && mac_res.join("ui").is_dir()
    {
        mac_res
    } else if let Some(linux_res) = bin_dir
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("lib").join("motions Workbench"))
        && linux_res.join("ui").is_dir()
    {
        linux_res
    } else if let Ok(cwd) = std::env::current_dir()
        && cwd.join("ui").is_dir()
    {
        cwd
    } else {
        bin_dir.unwrap_or_else(|| PathBuf::from("."))
    };

    let ui_dir = repo_root.join("ui");
    let is_dev_checkout =
        repo_root.join("Cargo.toml").is_file() || repo_root.join("workbench_data").is_dir();

    let (data_dir, bundle_dir) = if let Some(explicit_data) = &cfg.data_dir {
        (explicit_data.clone(), explicit_data.join("bundle"))
    } else if is_dev_checkout {
        (repo_root.join("workbench_data"), repo_root.join("bundle"))
    } else {
        let user_dir = default_user_data_dir();
        (user_dir.clone(), user_dir.join("bundle"))
    };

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
    if !paths.ui_dir.is_dir() {
        return Err(format!(
            "cannot auto-start motions-workbench: ui directory not found at {} (pass --repo-root / MOTIONS_REPO_ROOT)",
            paths.ui_dir.display()
        ));
    }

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
        fs::write(dev.join("Cargo.toml"), "[workspace]\n").unwrap();
        let dev_bin = dev.join("motions-workbench");
        let cfg = AutostartConfig::default();
        let resolved = resolve_launch_paths(&dev_bin, &cfg);
        assert_eq!(resolved.repo_root, dev);
        assert_eq!(resolved.ui_dir, dev.join("ui"));
        assert_eq!(resolved.data_dir, dev.join("workbench_data"));
        assert_eq!(resolved.bundle_dir, dev.join("bundle"));

        // Non-checkout macOS bundle layout with explicit data_dir override.
        let app = base.join("motions.app").join("Contents");
        fs::create_dir_all(app.join("MacOS")).unwrap();
        fs::create_dir_all(app.join("Resources").join("ui")).unwrap();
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
}
