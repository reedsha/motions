//! Tauri v2 desktop launcher for `motions-lab`.
//!
//! Automatically starts (or reuses) the local `motions serve` engine on
//! loopback, points the desktop window at it, and leaves it running when
//! background jobs, MCP sessions, or login auto-start are active.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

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

fn discover_running_server_url(data_dir: &Path) -> Option<String> {
    let path = data_dir.join("server.json");
    let raw = fs::read_to_string(&path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let url = val.get("url").and_then(Value::as_str)?.trim().to_string();
    if !url.is_empty() && is_workbench_healthy(&url) {
        return Some(url);
    }
    // Stale server record from a crashed process — remove safely if PID matches.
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
    motions_bin: &Path,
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

    let mut cmd = Command::new(motions_bin);
    cmd.arg("serve")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--repo-root")
        .arg(data_dir)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--bundle-dir")
        .arg(&bundle_dir)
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
        .map_err(|e| format!("failed to start {}: {e}", motions_bin.display()))?;

    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        if is_workbench_healthy(&server_url) {
            return Ok((server_url, child));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let tail = read_log_tail(&log_path, 1024);
                return Err(format!(
                    "motions serve exited early ({status}). Log ({}): {tail}",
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
                "timed out waiting for motions serve at {server_url}. Log ({}): {tail}",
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

fn find_motions_bin() -> Option<PathBuf> {
    let current_exe = std::env::current_exe().ok()?;
    let exe_dir = current_exe.parent()?;
    let plain_name = if cfg!(windows) {
        "motions.exe"
    } else {
        "motions"
    };
    let plain = exe_dir.join(plain_name);
    if plain.is_file() {
        return Some(plain);
    }
    if let Ok(entries) = fs::read_dir(exe_dir) {
        for entry in entries.flatten() {
            let candidate = entry.path();
            if let Some(name) = candidate.file_name().and_then(|n| n.to_str())
                && name.starts_with("motions-")
                && !name.starts_with("motions-workbench")
                && !name.starts_with("motions-infer")
                && (!cfg!(windows) || name.ends_with(".exe"))
                && candidate.is_file()
            {
                return Some(candidate);
            }
        }
    }
    None
}

fn auto_register_cli_on_path() {
    let disabled = std::env::var("MOTIONS_NO_AUTO_PATH")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if disabled {
        return;
    }
    let Some(motions_bin) = find_motions_bin() else {
        return;
    };
    let mut cmd = Command::new(motions_bin);
    cmd.args(["path", "install", "--auto"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd.spawn();
}

fn main() {
    let app = tauri::Builder::default()
        .manage(ServerState::default())
        .setup(|app| {
            auto_register_cli_on_path();
            let raw_data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let data_dir = resolve_shared_data_dir(raw_data_dir);
            let default_url = format!("http://127.0.0.1:{DEFAULT_PORT}");
            let server_url = if let Some(discovered) = discover_running_server_url(&data_dir) {
                discovered
            } else if is_workbench_healthy(&default_url) {
                default_url
            } else {
                let port = pick_loopback_port(DEFAULT_PORT)
                    .map_err(|e| std::io::Error::other(e))?;
                let motions_bin = find_motions_bin()
                    .ok_or_else(|| std::io::Error::other("bundled motions binary not found next to desktop executable"))?;
                let (url, child) =
                    spawn_and_wait(&motions_bin, port, &data_dir)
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
