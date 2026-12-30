//! Tauri v2 desktop launcher for `motions-lab`.
//!
//! Automatically starts (or reuses) the local `motions-workbench` server
//! (UI + Streamable HTTP `/mcp`) on loopback, points the desktop window at it,
//! and leaves it running when background jobs, MCP sessions, or login auto-start
//! are active. Does not bundle or modify `PATH` for the standalone `motions` CLI.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::cmp::Ordering;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;
use tauri::{Manager, RunEvent};

const DEFAULT_PORT: u16 = 8765;
const START_TIMEOUT: Duration = Duration::from_secs(15);

struct ManagedServer {
    child: Child,
    url: String,
}

#[derive(Default)]
struct ServerState(Mutex<Option<ManagedServer>>);

fn fetch_health(server_url: &str) -> Option<Value> {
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

fn is_workbench_healthy(server_url: &str) -> bool {
    fetch_health(server_url).is_some()
}

struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Vec<String>,
}

fn parse_semver(raw: &str) -> Option<SemVer> {
    let stripped = raw.trim().trim_start_matches(['v', 'V']);
    let without_build = stripped.split('+').next()?.trim();
    if without_build.is_empty() {
        return None;
    }
    let (core, pre) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let prerelease = match pre {
        Some(p) if !p.trim().is_empty() => p.split('.').map(ToOwned::to_owned).collect(),
        _ => Vec::new(),
    };
    Some(SemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

fn compare_versions(a: &str, b: &str) -> Ordering {
    let (Some(va), Some(vb)) = (parse_semver(a), parse_semver(b)) else {
        return a.trim().cmp(b.trim());
    };
    match (va.major, va.minor, va.patch).cmp(&(vb.major, vb.minor, vb.patch)) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match (va.prerelease.is_empty(), vb.prerelease.is_empty()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            for (ia, ib) in va.prerelease.iter().zip(vb.prerelease.iter()) {
                if ia == ib {
                    continue;
                }
                match (ia.parse::<u64>(), ib.parse::<u64>()) {
                    (Ok(na), Ok(nb)) => return na.cmp(&nb),
                    (Ok(_), Err(_)) => return Ordering::Less,
                    (Err(_), Ok(_)) => return Ordering::Greater,
                    (Err(_), Err(_)) => return ia.cmp(ib),
                }
            }
            va.prerelease.len().cmp(&vb.prerelease.len())
        }
    }
}

fn is_newer_version(current: &str, candidate: &str) -> bool {
    compare_versions(candidate, current) == Ordering::Greater
}

fn should_restart_server_for_upgrade(health: &Value, app_version: &str) -> bool {
    let active_jobs = health
        .pointer("/counts/active_jobs")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if active_jobs > 0 {
        return false;
    }
    let server_ver = health.get("version").and_then(Value::as_str).unwrap_or("");
    if !server_ver.is_empty() && is_newer_version(server_ver, app_version) {
        return true;
    }
    let bin_path = health
        .get("bin_path")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !bin_path.is_empty()
        && (bin_path.ends_with(" (deleted)") || !Path::new(bin_path).is_file())
    {
        return true;
    }
    false
}

fn try_restart_stale_server(url: &str, health: &Value, app_version: &str) -> Option<String> {
    if !should_restart_server_for_upgrade(health, app_version) {
        return Some(url.to_string());
    }
    let old_pid = health.get("pid").and_then(Value::as_u64);
    let _ = request_graceful_shutdown(url);
    let deadline = Instant::now() + Duration::from_millis(3500);
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
        match fetch_health(url) {
            None => return None,
            Some(new_h) => {
                let new_pid = new_h.get("pid").and_then(Value::as_u64);
                if new_pid != old_pid && !should_restart_server_for_upgrade(&new_h, app_version) {
                    return Some(url.to_string());
                }
            }
        }
    }
    Some(url.to_string())
}

fn discover_running_server(data_dir: &Path) -> Option<(String, Value)> {
    let path = data_dir.join("server.json");
    let raw = fs::read_to_string(&path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let url = val.get("url").and_then(Value::as_str)?.trim().to_string();
    if !url.is_empty()
        && let Some(health) = fetch_health(&url)
    {
        return Some((url, health));
    }
    // Stale server record from a crashed process — remove safely.
    let _ = fs::remove_file(&path);
    None
}

fn request_graceful_shutdown(server_url: &str) -> bool {
    let url = format!("{}/api/shutdown", server_url.trim().trim_end_matches('/'));
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_millis(300)))
        .timeout_connect(Some(Duration::from_millis(300)))
        .timeout_per_call(Some(Duration::from_millis(800)))
        .build();
    let agent = ureq::Agent::new_with_config(cfg);
    agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(b"{\"force\":false}")
        .is_ok_and(|r| r.status().as_u16() == 200)
}

fn pick_loopback_port(preferred: u16) -> Result<u16, String> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        return Ok(listener.local_addr().map_err(|e| e.to_string())?.port());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("failed to bind a free loopback port: {e}"))?;
    Ok(listener.local_addr().map_err(|e| e.to_string())?.port())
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

fn spawn_and_wait(
    workbench_bin: &Path,
    port: u16,
    data_dir: &Path,
) -> Result<(String, Child), String> {
    let server_url = format!("http://127.0.0.1:{port}");
    fs::create_dir_all(data_dir)
        .map_err(|e| format!("failed to create app data dir {}: {e}", data_dir.display()))?;
    let bundle_dir = data_dir.join("bundle");
    fs::create_dir_all(&bundle_dir)
        .map_err(|e| format!("failed to create bundle dir {}: {e}", bundle_dir.display()))?;
    let log_path = data_dir.join("workbench.log");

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

    let mut cmd = Command::new(workbench_bin);
    cmd.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--repo-root")
        .arg(data_dir)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--bundle-dir")
        .arg(&bundle_dir)
        .env("MOTIONS_DESKTOP_APP_VERSION", env!("CARGO_PKG_VERSION"))
        .stdin(Stdio::null())
        .stdout(stdout_stdio)
        .stderr(stderr_stdio);

    if let Ok(exe) = std::env::current_exe() {
        cmd.env("MOTIONS_DESKTOP_APP_BIN", exe);
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to start {}: {e}", workbench_bin.display()))?;

    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        if is_workbench_healthy(&server_url) {
            return Ok((server_url, child));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let tail = read_log_tail(&log_path, 1024);
                return Err(format!(
                    "motions-workbench exited early ({status}). Log ({}): {tail}",
                    log_path.display()
                ));
            }
            Ok(None) => {}
            Err(e) => return Err(format!("failed checking server process: {e}")),
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let tail = read_log_tail(&log_path, 1024);
            return Err(format!(
                "timed out waiting for motions-workbench at {server_url}. Log ({}): {tail}",
                log_path.display()
            ));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn background_service_installed() -> bool {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            let agents = PathBuf::from(home).join("Library").join("LaunchAgents");
            return agents.join("org.motions.lab.plist").is_file()
                || agents.join("org.motions.workbench.plist").is_file();
        }
        false
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            let startup = PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Startup");
            return startup.join("motions-lab.vbs").is_file()
                || startup.join("motions-workbench.vbs").is_file();
        }
        false
    }
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    {
        let cfg_root = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
        cfg_root.is_some_and(|root| {
            let units = root.join("systemd").join("user");
            units.join("motions-lab.service").is_file()
                || units.join("motions-workbench.service").is_file()
        })
    }
}

fn resolve_shared_data_dir(tauri_data_dir: PathBuf) -> PathBuf {
    if !tauri_data_dir.join("project_index.json").is_file()
        && let Some(parent) = tauri_data_dir.parent()
    {
        for legacy_name in ["org.motions.workbench", "motions"] {
            let legacy = parent.join(legacy_name);
            if legacy.join("project_index.json").is_file() {
                return legacy;
            }
        }
    }
    tauri_data_dir
}

fn find_workbench_bin() -> Option<PathBuf> {
    let current_exe = std::env::current_exe().ok()?;
    let exe_dir = current_exe.parent()?;
    let plain_name = if cfg!(windows) {
        "motions-workbench.exe"
    } else {
        "motions-workbench"
    };
    let plain = exe_dir.join(plain_name);
    if plain.is_file() {
        return Some(plain);
    }
    if let Ok(entries) = fs::read_dir(exe_dir) {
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
}

fn main() {
    let app = tauri::Builder::default()
        .manage(ServerState::default())
        .setup(|app| {
            let raw_data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let data_dir = resolve_shared_data_dir(raw_data_dir);
            let default_url = format!("http://127.0.0.1:{DEFAULT_PORT}");
            let app_version = env!("CARGO_PKG_VERSION");
            let reused_url = if let Some((discovered, health)) = discover_running_server(&data_dir) {
                try_restart_stale_server(&discovered, &health, app_version)
            } else if let Some(health) = fetch_health(&default_url) {
                try_restart_stale_server(&default_url, &health, app_version)
            } else {
                None
            };
            let server_url = if let Some(url) = reused_url {
                url
            } else {
                let _ = fs::remove_file(data_dir.join("server.json"));
                let port = pick_loopback_port(DEFAULT_PORT)
                    .map_err(|e| std::io::Error::other(e))?;
                let workbench_bin = find_workbench_bin()
                    .ok_or_else(|| std::io::Error::other("bundled motions-workbench binary not found next to desktop executable"))?;
                let (url, child) =
                    spawn_and_wait(&workbench_bin, port, &data_dir)
                        .map_err(|e| std::io::Error::other(e))?;
                *app.state::<ServerState>().0.lock().unwrap() = Some(ManagedServer {
                    child,
                    url: url.clone(),
                });
                url
            };

            if let Some(window) = app.get_webview_window("main") {
                let parsed = server_url
                    .parse()
                    .map_err(|e| std::io::Error::other(format!("invalid server URL: {e}")))?;
                window
                    .navigate(parsed)
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building motions-lab");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit)
            && !background_service_installed()
            && let Some(mut managed) = app_handle
                .state::<ServerState>()
                .0
                .lock()
                .ok()
                .and_then(|mut g| g.take())
        {
            // Never kill the shared engine while CLI/MCP/training work is active.
            if let Some(health) = fetch_health(&managed.url) {
                let active_jobs = health
                    .pointer("/counts/active_jobs")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let active_mcp = health
                    .pointer("/counts/active_mcp_sessions")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if active_jobs > 0 || active_mcp > 0 {
                    return;
                }
            }
            if request_graceful_shutdown(&managed.url) {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if matches!(managed.child.try_wait(), Ok(Some(_))) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            let _ = managed.child.kill();
            let _ = managed.child.wait();
        }
    });
}
