//! Tauri v2 desktop launcher for `motions Workbench`.
//!
//! Automatically starts (or reuses) the local `motions-workbench` server on
//! loopback, points the desktop window at it, and stops the spawned child
//! cleanly when the user quits the app.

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

#[derive(Default)]
struct ServerProcess(Mutex<Option<Child>>);

fn is_workbench_healthy(server_url: &str) -> bool {
    let url = format!("{server_url}/api/health");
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

fn pick_loopback_port(preferred: u16) -> Result<u16, String> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        return Ok(listener.local_addr().map_err(|e| e.to_string())?.port());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("failed to bind a free loopback port: {e}"))?;
    Ok(listener.local_addr().map_err(|e| e.to_string())?.port())
}

fn workbench_exe_name() -> &'static str {
    if cfg!(windows) {
        "motions-workbench.exe"
    } else {
        "motions-workbench"
    }
}

fn find_workbench_bin() -> Result<PathBuf, String> {
    let current_exe = std::env::current_exe()
        .map_err(|e| format!("cannot locate desktop executable: {e}"))?;
    let exe_dir = current_exe
        .parent()
        .ok_or_else(|| "desktop executable has no parent directory".to_string())?;

    let plain = exe_dir.join(workbench_exe_name());
    if plain.is_file() {
        return Ok(plain);
    }
    if let Ok(entries) = fs::read_dir(exe_dir) {
        for entry in entries.flatten() {
            let candidate = entry.path();
            if let Some(name) = candidate.file_name().and_then(|n| n.to_str())
                && name.starts_with("motions-workbench-")
                && (!cfg!(windows) || name.ends_with(".exe"))
                && candidate.is_file()
            {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "bundled motions-workbench binary not found in {}",
        exe_dir.display()
    ))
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
    resource_dir: &Path,
    data_dir: &Path,
) -> Result<(String, Child), String> {
    let server_url = format!("http://127.0.0.1:{port}");
    fs::create_dir_all(data_dir)
        .map_err(|e| format!("failed to create app data dir {}: {e}", data_dir.display()))?;
    let bundle_dir = data_dir.join("bundle");
    fs::create_dir_all(&bundle_dir)
        .map_err(|e| format!("failed to create bundle dir {}: {e}", bundle_dir.display()))?;
    let ui_dir = resource_dir.join("ui");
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
        .arg(resource_dir)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--ui-dir")
        .arg(&ui_dir)
        .arg("--bundle-dir")
        .arg(&bundle_dir)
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
            return PathBuf::from(home)
                .join("Library")
                .join("LaunchAgents")
                .join("org.motions.workbench.plist")
                .is_file();
        }
        false
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Startup")
                .join("motions-workbench.vbs")
                .is_file();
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
            root.join("systemd")
                .join("user")
                .join("motions-workbench.service")
                .is_file()
        })
    }
}

fn resolve_shared_data_dir(tauri_data_dir: PathBuf) -> PathBuf {
    if !tauri_data_dir.join("project_index.json").is_file()
        && let Some(parent) = tauri_data_dir.parent()
    {
        let legacy = parent.join("motions");
        if legacy.join("project_index.json").is_file() {
            return legacy;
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
        .manage(ServerProcess::default())
        .setup(|app| {
            auto_register_cli_on_path();
            let default_url = format!("http://127.0.0.1:{DEFAULT_PORT}");
            let server_url = if is_workbench_healthy(&default_url) {
                default_url
            } else {
                let port = pick_loopback_port(DEFAULT_PORT)
                    .map_err(|e| std::io::Error::other(e))?;
                let workbench_bin =
                    find_workbench_bin().map_err(|e| std::io::Error::other(e))?;
                let resource_dir = app
                    .path()
                    .resource_dir()
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let raw_data_dir = app
                    .path()
                    .app_data_dir()
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let data_dir = resolve_shared_data_dir(raw_data_dir);
                let (url, child) =
                    spawn_and_wait(&workbench_bin, port, &resource_dir, &data_dir)
                        .map_err(|e| std::io::Error::other(e))?;
                *app.state::<ServerProcess>().0.lock().unwrap() = Some(child);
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
        .expect("error while building motions Workbench");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit)
            && !background_service_installed()
            && let Some(mut child) = app_handle
                .state::<ServerProcess>()
                .0
                .lock()
                .ok()
                .and_then(|mut g| g.take())
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    });
}
