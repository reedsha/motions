//! Tauri v2 desktop launcher for `motions-lab`.
//!
//! Automatically starts (or reuses) the local `motions-workbench` server
//! (UI + Streamable HTTP `/mcp`) on loopback, points the desktop window at it,
//! and leaves it running when background jobs, MCP sessions, or login auto-start
//! are active. Does not bundle or modify `PATH` for the standalone `motions` CLI.
//!
//! Launch resilience (`ADR-037` follow-up, `v0.1.2`):
//! - `tauri.conf.json` sets `"create": false` on `main` so Tauri does NOT auto-build
//!   webviews inside its internal `Ready` setup (which panics on WebView2 errors).
//! - WebView2 profile creation errors and panics are caught and retried once with a
//!   fresh WebView2 user-data directory (bypassing stale `EBWebView` profile locks).
//! - If embedded WebView2 still cannot start, the UI is opened in the system default
//!   browser and the engine is left running (never stranded silently).
//! - Server discovery / restart / spawn waits run on a background thread so the UI
//!   thread never blocks into Windows "Not Responding". Slow-starting servers are
//!   never killed on splash timeout.
//! - All launcher errors and panics are appended to `<data_dir>/desktop_launcher.log`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::cmp::Ordering;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tauri::Manager;
use tauri::RunEvent;
use tauri::utils::config::{WebviewUrl, WindowConfig};

const DEFAULT_PORT: u16 = 8765;
const START_TIMEOUT: Duration = Duration::from_secs(120);
static HANDOFF_TO_BROWSER: AtomicBool = AtomicBool::new(false);

struct ManagedServer {
    child: Child,
    url: String,
    data_dir: PathBuf,
}

#[derive(Default)]
struct ServerState(Mutex<Option<ManagedServer>>);

/// The session and directory selected for this launcher process (ADR-038 Slice 1A).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionLaunchTarget {
    session_id: Option<String>,
    data_dir: PathBuf,
    title: Option<String>,
}

#[derive(Default)]
struct LauncherArgs {
    data_dir_override: Option<PathBuf>,
    requested_session_id: Option<String>,
}

/// Parse only the launcher options; unknown arguments are ignored so normal
/// double-click launches and platform-supplied arguments keep working.
fn parse_launcher_args() -> LauncherArgs {
    let mut parsed = LauncherArgs::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data-dir" => {
                if let Some(value) = args.next() {
                    parsed.data_dir_override = Some(PathBuf::from(value));
                }
            }
            "--session" => {
                parsed.requested_session_id = args.next();
            }
            _ => {
                if let Some(value) = arg.strip_prefix("--data-dir=") {
                    parsed.data_dir_override = Some(PathBuf::from(value));
                } else if let Some(value) = arg.strip_prefix("--session=") {
                    parsed.requested_session_id = Some(value.to_string());
                }
            }
        }
    }
    parsed
}

fn find_session_record<'a>(catalog: &'a Value, session_id: &str) -> Option<&'a Value> {
    catalog
        .get("sessions")?
        .as_array()?
        .iter()
        .find(|record| record.get("session_id").and_then(Value::as_str) == Some(session_id))
}

/// Resolve a launch target without ever trusting a missing or malformed catalog.
/// An explicit data-dir override wins; otherwise an explicitly requested session
/// wins, followed by the last opened active session and then the default session.
fn resolve_initial_session_data_dir(
    base_data_dir: &Path,
    cli_data_dir_override: Option<&Path>,
    requested_session_id: Option<&str>,
) -> SessionLaunchTarget {
    if let Some(path) = cli_data_dir_override {
        return SessionLaunchTarget {
            session_id: None,
            data_dir: path.to_path_buf(),
            title: None,
        };
    }

    let fallback = || SessionLaunchTarget {
        session_id: None,
        data_dir: base_data_dir.to_path_buf(),
        title: None,
    };
    let Ok(raw) = fs::read_to_string(base_data_dir.join("sessions.json")) else {
        return fallback();
    };
    let Ok(catalog) = serde_json::from_str::<Value>(&raw) else {
        return fallback();
    };

    let requested = requested_session_id.and_then(|id| find_session_record(&catalog, id));
    let last_opened = catalog
        .get("last_opened_session_id")
        .and_then(Value::as_str)
        .and_then(|id| find_session_record(&catalog, id))
        .filter(|record| record.get("status").and_then(Value::as_str) != Some("archived"));
    let default = catalog
        .get("default_session_id")
        .and_then(Value::as_str)
        .and_then(|id| find_session_record(&catalog, id));
    let Some(record) = requested.or(last_opened).or(default) else {
        return fallback();
    };
    let Some(raw_data_dir) = record.get("data_dir").and_then(Value::as_str) else {
        return fallback();
    };
    if raw_data_dir.is_empty() {
        return fallback();
    }

    let path = PathBuf::from(raw_data_dir);
    let data_dir = if path.is_absolute() {
        path
    } else {
        base_data_dir.join(path)
    };
    SessionLaunchTarget {
        session_id: record
            .get("session_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        data_dir,
        title: record
            .get("title")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    }
}

/// A session with active work must never be restarted or switched away from.
fn can_restart_or_switch_safely(active_jobs: u64) -> bool {
    active_jobs == 0
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn append_launcher_log(log_path: &Path, msg: &str) {
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let clean = msg.replace(['\r', '\n'], " ");
        let _ = writeln!(f, "[{}] {}", now_ms(), clean);
        let _ = f.flush();
    }
}

fn default_log_data_dir() -> PathBuf {
    let root = if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("Library").join("Application Support"))
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))
            })
            .unwrap_or_else(|| PathBuf::from("."))
    };
    resolve_shared_data_dir(root.join("org.motions.lab"))
}

fn install_panic_log_hook(log_path: PathBuf) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("PANIC: {info}");
        append_launcher_log(&log_path, &msg);
        prev(info);
    }));
}

fn show_native_message(title: &str, body: &str) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBoxW(
                h_wnd: *mut std::ffi::c_void,
                lp_text: *const u16,
                lp_caption: *const u16,
                u_type: u32,
            ) -> i32;
        }
        const MB_OK: u32 = 0x0000_0000;
        const MB_ICONINFORMATION: u32 = 0x0000_0040;
        const MB_SETFOREGROUND: u32 = 0x0001_0000;
        let text: Vec<u16> = body.encode_utf16().chain(std::iter::once(0)).collect();
        let cap: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                text.as_ptr(),
                cap.as_ptr(),
                MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND,
            );
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("{title}: {body}");
    }
}

fn open_in_default_browser(url: &str) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        return Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .is_ok();
    }
    #[cfg(target_os = "macos")]
    {
        return Command::new("open").arg(url).spawn().is_ok();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        return Command::new("xdg-open").arg(url).spawn().is_ok();
    }
    #[allow(unreachable_code)]
    false
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

fn js_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

fn splash_html(status: &str, detail: &str) -> String {
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>motions-lab</title>\
<style>body{{margin:0;background:#121110;color:#efe8df;font-family:system-ui,-apple-system,Segoe UI,sans-serif;\
display:flex;align-items:center;justify-content:center;height:100vh;overflow:hidden}}\
.card{{max-width:820px;width:86%;text-align:center;padding:28px;border:1px solid #33271d;border-radius:12px;background:#1b1714}}\
.brand{{font-size:26px;font-weight:650;letter-spacing:.3px;margin-bottom:14px;color:#f3e9dc}}\
.dot{{width:14px;height:14px;border-radius:50%;background:#c96f2e;display:inline-block;margin-right:10px;vertical-align:middle;animation:pulse 1.4s ease-in-out infinite}}\
@keyframes pulse{{0%,100%{{opacity:.35}}50%{{opacity:1}}}}\
.status{{font-size:15px;color:#e8d5be;line-height:1.5;margin-bottom:10px}}\
pre{{text-align:left;white-space:pre-wrap;word-break:break-word;font-size:12px;color:#b7a999;max-height:320px;overflow:auto;\
background:#13100e;border-radius:8px;padding:12px;margin:14px 0 0 0;display:none}}\
pre.visible{{display:block}}</style></head><body><div class=\"card\"><div class=\"brand\">motions-lab</div>\
<div class=\"status\"><span class=\"dot\"></span><span id=\"splash-status\">{}</span></div>\
<pre id=\"splash-detail\">{}</pre></div></body></html>",
        html_escape(status),
        html_escape(detail)
    )
}

fn splash_write_js(html: &str) -> String {
    format!(
        "document.open();document.write({});document.close();",
        js_str(html)
    )
}

fn splash_update_js(status: &str, detail: &str, show_detail: bool) -> String {
    format!(
        "var s=document.getElementById('splash-status');if(s)s.textContent={};\
var p=document.getElementById('splash-detail');if(p){{p.textContent={};p.style.display='{}';}}",
        js_str(status),
        js_str(detail),
        if show_detail { "block" } else { "none" }
    )
}

fn is_loopback_server_url(server_url: &str) -> bool {
    let Ok(parsed) = tauri::Url::parse(server_url) else {
        return false;
    };
    parsed.scheme() == "http"
        && matches!(
            parsed.host_str(),
            Some("127.0.0.1") | Some("::1") | Some("[::1]")
        )
}

fn fetch_health(server_url: &str) -> Option<Value> {
    if !is_loopback_server_url(server_url) {
        return None;
    }
    let url = format!("{}/api/health", server_url.trim().trim_end_matches('/'));
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_millis(1000)))
        .timeout_connect(Some(Duration::from_millis(1500)))
        // First /api/health can run a cold Python/Torch environment probe; give it room.
        // Callers that block on this run on a background thread, never the UI thread.
        .timeout_per_call(Some(Duration::from_secs(20)))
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
    // Unknown job state is not permission to interrupt a session.
    let Some(active_jobs) = health
        .pointer("/counts/active_jobs")
        .and_then(Value::as_u64)
    else {
        return false;
    };
    let Some(active_mcp) = health
        .pointer("/counts/active_mcp_sessions")
        .and_then(Value::as_u64)
    else {
        return false;
    };
    // Never interrupt an active training/extraction job or MCP session.
    if !can_restart_or_switch_safely(active_jobs) || active_mcp > 0 {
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
    if !bin_path.is_empty() && (bin_path.ends_with(" (deleted)") || !Path::new(bin_path).is_file())
    {
        return true;
    }
    false
}

fn try_restart_stale_server(
    url: &str,
    health: &Value,
    app_version: &str,
    data_dir: &Path,
) -> Result<Option<String>, String> {
    if !should_restart_server_for_upgrade(health, app_version) {
        return Ok(Some(url.to_string()));
    }
    let old_pid = health.get("pid").and_then(Value::as_u64);
    let record_path = data_dir.join("server.json");
    let had_record = record_path.is_file();
    if !request_graceful_shutdown(url) {
        // A declined shutdown is never a reason to kill or replace the engine.
        return match fetch_health_for_data_dir(url, data_dir) {
            Some(_) => Ok(Some(url.to_string())),
            None => Err("server shutdown was declined but its health could not be verified; leaving it running".to_string()),
        };
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(200));
        match fetch_health_for_data_dir(url, data_dir) {
            Some(new_h) => {
                let new_pid = new_h.get("pid").and_then(Value::as_u64);
                if new_pid.is_some()
                    && new_pid != old_pid
                    && !should_restart_server_for_upgrade(&new_h, app_version)
                {
                    return Ok(Some(url.to_string()));
                }
            }
            None => {
                // The workbench removes its record on clean process exit. Only that
                // explicit evidence permits a spawn; refused connections alone do not.
                if had_record && !record_path.exists() {
                    return Ok(None);
                }
            }
        }
    }
    // Never return an unverified URL, even at the deadline.
    match fetch_health_for_data_dir(url, data_dir) {
        Some(_) => Ok(Some(url.to_string())),
        None => {
            Err("server health could not be verified after restart; leaving it running".to_string())
        }
    }
}

fn same_data_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn health_data_dir(health: &Value) -> Option<&str> {
    health
        .pointer("/environment/data_dir")
        .or_else(|| health.get("data_dir"))
        .and_then(Value::as_str)
}

/// A discovered engine must prove which data directory it serves.
fn health_matches_data_dir(health: &Value, data_dir: &Path) -> bool {
    health_data_dir(health).is_some_and(|dir| same_data_dir(Path::new(dir), data_dir))
}

/// A generic port probe must identify the session; no identity is not enough.
fn fetch_health_for_data_dir(server_url: &str, data_dir: &Path) -> Option<Value> {
    let health = fetch_health(server_url)?;
    health_matches_data_dir(&health, data_dir).then_some(health)
}

/// Read a session's server record without doing network I/O on the UI thread.
fn recorded_server_url(data_dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(data_dir.join("server.json")).ok()?;
    let record: Value = serde_json::from_str(&raw).ok()?;
    let record_matches = record
        .get("data_dir")
        .and_then(Value::as_str)
        .map(|dir| same_data_dir(Path::new(dir), data_dir))
        .unwrap_or(true);
    if !record_matches {
        return None;
    }
    record
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty() && is_loopback_server_url(url))
        .map(ToOwned::to_owned)
}

fn discover_running_server(data_dir: &Path) -> Result<Option<(String, Value)>, String> {
    let path = data_dir.join("server.json");
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("could not read {}: {e}", path.display())),
    };
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("could not parse {}: {e}", path.display()))?;
    let url = val
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("server record {} has no URL", path.display()))?;
    if !is_loopback_server_url(&url) {
        return Err(format!(
            "server record {} has a non-loopback URL",
            path.display()
        ));
    }
    let record_matches = val
        .get("data_dir")
        .and_then(Value::as_str)
        .map(|dir| same_data_dir(Path::new(dir), data_dir))
        .unwrap_or(true);
    if !record_matches {
        return Err(format!(
            "server record {} belongs to a different data directory; leaving it untouched",
            path.display()
        ));
    }

    match fetch_health(&url) {
        Some(health) if health_matches_data_dir(&health, data_dir) => Ok(Some((url, health))),
        Some(_) => Err(format!(
            "server at {url} belongs to a different session; leaving its record untouched"
        )),
        None => Err(format!(
            "existing server at {url} could not be verified; leaving its record untouched"
        )),
    }
}

fn log_active_job_protection(log_path: &Path, data_dir: &Path, health: &Value) {
    let active_jobs = health
        .pointer("/counts/active_jobs")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if active_jobs > 0 {
        append_launcher_log(
            log_path,
            &format!(
                "Training session at {} has {active_jobs} active job(s); reopening/reusing its engine without restart or shutdown",
                data_dir.display()
            ),
        );
    }
}

fn request_graceful_shutdown(server_url: &str) -> bool {
    if !is_loopback_server_url(server_url) {
        return false;
    }
    let url = format!("{}/api/shutdown", server_url.trim().trim_end_matches('/'));
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_millis(1000)))
        .timeout_connect(Some(Duration::from_millis(1000)))
        .timeout_per_call(Some(Duration::from_secs(5)))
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

fn recorded_server_url_for_child(data_dir: &Path, child_id: u32) -> Option<String> {
    let raw = fs::read_to_string(data_dir.join("server.json")).ok()?;
    let record: Value = serde_json::from_str(&raw).ok()?;
    if record.get("pid").and_then(Value::as_u64) != Some(u64::from(child_id)) {
        return None;
    }
    record
        .get("url")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn spawn_and_wait(
    workbench_bin: &Path,
    port: u16,
    data_dir: &Path,
    on_progress: &dyn Fn(&str),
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
        // Each training session owns a data dir and may need its own engine/port.
        .arg("--port-fallback")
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

    let started = Instant::now();
    let deadline = started + START_TIMEOUT;
    let mut last_progress = Instant::now();
    loop {
        // Only the child's own server record proves which process we manage.
        // This also handles --port-fallback without attaching to another engine.
        if let Some(url) = recorded_server_url_for_child(data_dir, child.id())
            && fetch_health_for_data_dir(&url, data_dir).is_some()
        {
            return Ok((url, child));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let tail = read_log_tail(&log_path, 6000);
                return Err(format!(
                    "motions-workbench exited early ({status}). Log ({}):\n{}",
                    log_path.display(),
                    tail
                ));
            }
            Ok(None) => {}
            Err(e) => return Err(format!("failed checking server process: {e}")),
        }
        if Instant::now() >= deadline {
            // Never kill a server that is still starting (e.g. slow antivirus scan); report and leave it running.
            let tail = read_log_tail(&log_path, 6000);
            return Err(format!(
                "motions-workbench has not answered /api/health yet after {}s at {} (left running so it can finish starting; open {} in a browser once ready). Log ({}):\n{}",
                START_TIMEOUT.as_secs(),
                server_url,
                server_url,
                log_path.display(),
                tail
            ));
        }
        if last_progress.elapsed() >= Duration::from_secs(4) {
            let secs = started.elapsed().as_secs();
            on_progress(&format!(
                "Starting local engine at {server_url}... ({secs}s elapsed — first start after an update can take 30–60s while security software scans binaries; engine is kept running)"
            ));
            last_progress = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(200));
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

fn panic_payload_text(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Builds one window instance, converting both `Err` and `panic!` into `Err(String)`
/// so Tauri's internal `Ready` panic path is never triggered.
fn try_build_window_once(
    app: &tauri::App,
    base_cfg: &WindowConfig,
    label: &str,
    url_str: &str,
    data_directory: Option<PathBuf>,
    log_path: &Path,
) -> Result<String, String> {
    let parsed: tauri::Url = match url_str.parse() {
        Ok(u) => u,
        Err(e) => return Err(format!("invalid window URL '{url_str}': {e}")),
    };
    let mut cfg = base_cfg.clone();
    cfg.label = label.to_string();
    cfg.url = WebviewUrl::External(parsed);

    let label_for_res = label.to_string();
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let builder = tauri::webview::WebviewWindowBuilder::from_config(app.handle(), &cfg)
            .map_err(|e| format!("from_config failed: {e}"))?;
        let builder = match &data_directory {
            Some(dir) => builder.data_directory(dir.clone()),
            None => builder,
        };
        builder
            .build()
            .map(|_| ())
            .map_err(|e| format!("webview window build failed: {e}"))
    }));

    match built {
        Ok(Ok(())) => {
            append_launcher_log(
                log_path,
                &format!("webview window '{label_for_res}' built at {url_str}"),
            );
            Ok(label_for_res)
        }
        Ok(Err(e)) => {
            append_launcher_log(
                log_path,
                &format!("webview build attempt '{label_for_res}' error: {e}"),
            );
            Err(e)
        }
        Err(payload) => {
            let msg = panic_payload_text(payload);
            append_launcher_log(
                log_path,
                &format!("webview build attempt '{label_for_res}' panicked: {msg}"),
            );
            Err(format!("webview build panicked: {msg}"))
        }
    }
}

/// Attempts default WebView2 profile, then a fresh unique WebView2 user-data directory
/// (bypassing stale `EBWebView` profile locks from older/crashed runs), and finally
/// hands off to the system default browser so the user is never stranded.
fn build_window_with_recovery(
    app: &tauri::App,
    base_cfg: &WindowConfig,
    initial_url: &str,
    log_path: &Path,
    data_dir: &Path,
    browser_fallback_url: &str,
) -> Option<String> {
    if let Ok(label) = try_build_window_once(app, base_cfg, "main", initial_url, None, log_path) {
        return Some(label);
    }

    append_launcher_log(
        log_path,
        "primary WebView2 profile failed to start; retrying with a fresh WebView2 user-data directory",
    );
    let recovery_root = app
        .path()
        .app_cache_dir()
        .ok()
        .unwrap_or_else(|| data_dir.join("webview-cache"));
    let recovery_dir = recovery_root.join(format!("EBWebView-recovery-{}", now_ms()));
    let _ = fs::create_dir_all(&recovery_dir);
    let fallback_label = "main_recovery";
    if let Ok(label) = try_build_window_once(
        app,
        base_cfg,
        fallback_label,
        initial_url,
        Some(recovery_dir.clone()),
        log_path,
    ) {
        append_launcher_log(
            log_path,
            &format!(
                "recovered WebView2 using clean data directory {}",
                recovery_dir.display()
            ),
        );
        return Some(label);
    }

    append_launcher_log(
        log_path,
        &format!("embedded WebView2 unavailable; handing UI to browser at {browser_fallback_url}"),
    );
    HANDOFF_TO_BROWSER.store(true, AtomicOrdering::SeqCst);
    let opened = open_in_default_browser(browser_fallback_url);
    let body = if opened {
        format!(
            "The embedded desktop view (WebView2) could not start, so motions-lab opened in your default browser:\n\n{}\n\nThe local engine and MCP are not affected. Details were saved to:\n{}",
            browser_fallback_url,
            log_path.display()
        )
    } else {
        format!(
            "The embedded desktop view (WebView2) could not start. Open this address manually in your browser:\n\n{}\n\nThe local engine and MCP are not affected. Details were saved to:\n{}",
            browser_fallback_url,
            log_path.display()
        )
    };
    append_launcher_log(log_path, &body);
    show_native_message("motions-lab — opened in browser", &body);
    None
}

fn main() {
    let launcher_args = parse_launcher_args();
    let env_data_dir = std::env::var_os("MOTIONS_DATA_DIR")
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty());
    let base_data_dir = launcher_args
        .data_dir_override
        .clone()
        .or_else(|| env_data_dir.clone())
        .unwrap_or_else(default_log_data_dir);
    let boot_log = base_data_dir.join("desktop_launcher.log");
    install_panic_log_hook(boot_log.clone());
    append_launcher_log(
        &boot_log,
        &format!(
            "motions-lab {} launcher starting",
            env!("CARGO_PKG_VERSION")
        ),
    );

    let app_result = tauri::Builder::default()
        .manage(ServerState::default())
        .setup(move |app| {
            let raw_data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| base_data_dir.clone());
            let catalog_base = if launcher_args.data_dir_override.is_some() || env_data_dir.is_some() {
                base_data_dir.clone()
            } else {
                resolve_shared_data_dir(raw_data_dir)
            };
            let SessionLaunchTarget {
                session_id,
                data_dir,
                title,
            } = resolve_initial_session_data_dir(
                &catalog_base,
                launcher_args.data_dir_override.as_deref(),
                launcher_args.requested_session_id.as_deref(),
            );
            let log_path = data_dir.join("desktop_launcher.log");
            let session_label = match (session_id.as_deref(), title.as_deref()) {
                (Some(id), Some(title)) => format!("{id} ({title})"),
                (Some(id), None) => id.to_string(),
                (None, Some(title)) => title.to_string(),
                (None, None) => "default".to_string(),
            };
            append_launcher_log(
                &log_path,
                &format!(
                    "resolved Training session launch target {session_label}; data_dir={}",
                    data_dir.display()
                ),
            );
            append_launcher_log(&log_path, "setup entered (manual window build enabled)");

            let default_url = format!("http://127.0.0.1:{DEFAULT_PORT}");
            let preferred_port = pick_loopback_port(DEFAULT_PORT).unwrap_or(DEFAULT_PORT);
            // Read only the record here; network discovery stays off the UI thread.
            // If no record exists, use the port selected for this session's engine.
            let early_fallback_url = recorded_server_url(&data_dir)
                .unwrap_or_else(|| format!("http://127.0.0.1:{preferred_port}"));

            let main_cfg: WindowConfig = match app
                .config()
                .app
                .windows
                .iter()
                .find(|w| w.label == "main")
                .cloned()
            {
                Some(c) => c,
                None => {
                    append_launcher_log(&log_path, "missing main window config in tauri.conf.json");
                    HANDOFF_TO_BROWSER.store(true, AtomicOrdering::SeqCst);
                    let _ = open_in_default_browser(&early_fallback_url);
                    app.handle().exit(0);
                    return Ok(());
                }
            };

            let splash = splash_html("Connecting to local engine...", "");
            let initial_url = "about:blank";
            let label = match build_window_with_recovery(
                app,
                &main_cfg,
                initial_url,
                &log_path,
                &data_dir,
                &early_fallback_url,
            ) {
                Some(l) => l,
                None => {
                    // Browser handoff already completed and notified user.
                    app.handle().exit(0);
                    return Ok(());
                }
            };

            if let Some(w) = app.get_webview_window(&label) {
                if let Err(e) = w.eval(splash_write_js(&splash)) {
                    append_launcher_log(&log_path, &format!("splash eval failed: {e}"));
                }
            }

            // Run all blocking server discovery / restart / spawn work OFF the UI thread.
            let app_handle = app.handle().clone();
            std::thread::spawn(move || {
                let resolve_result: Result<String, String> = (|| {
                    let discovered = discover_running_server(&data_dir)?;
                    let reused_url = if let Some((discovered, health)) = discovered {
                        log_active_job_protection(&log_path, &data_dir, &health);
                        try_restart_stale_server(
                            &discovered,
                            &health,
                            env!("CARGO_PKG_VERSION"),
                            &data_dir,
                        )?
                    } else {
                        if let Some(health) = fetch_health_for_data_dir(&default_url, &data_dir) {
                            log_active_job_protection(&log_path, &data_dir, &health);
                            try_restart_stale_server(
                                &default_url,
                                &health,
                                env!("CARGO_PKG_VERSION"),
                                &data_dir,
                            )?
                        } else {
                            None
                        }
                    };

                    if let Some(url) = reused_url {
                        append_launcher_log(
                            &log_path,
                            &format!("reusing healthy engine at {url}"),
                        );
                        return Ok(url);
                    }

                    // No healthy server to reuse -> start this session's bundled engine.
                    // The port was selected before the window was built; --port-fallback
                    // covers a race with another session engine starting at the same time.
                    let port = preferred_port;
                    let workbench_bin = match find_workbench_bin() {
                        Some(b) => b,
                        None => {
                            return Err(
                                "bundled motions-workbench binary was not found next to the desktop executable. Your engine may already be running — open http://127.0.0.1:8765 in your browser or reinstall motions-lab."
                                    .to_string(),
                            );
                        }
                    };
                    let log_path_c = log_path.clone();
                    let label_c = label.clone();
                    let app_h_progress = app_handle.clone();
                    spawn_and_wait(&workbench_bin, port, &data_dir, &|msg: &str| {
                        append_launcher_log(&log_path_c, msg);
                        let js = splash_update_js(msg, "", false);
                        let label_inner = label_c.clone();
                        let app_h_inner = app_h_progress.clone();
                        let _ = app_h_progress.run_on_main_thread(move || {
                            if let Some(w) = app_h_inner.get_webview_window(&label_inner) {
                                let _ = w.eval(js);
                            }
                        });
                    })
                    .map(|(url, child)| {
                        *app_handle.state::<ServerState>().0.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(ManagedServer {
                                child,
                                url: url.clone(),
                                data_dir: data_dir.clone(),
                            });
                        url
                    })
                })();

                let main_handle = app_handle.clone();
                let _ = app_handle.run_on_main_thread(move || match resolve_result {
                    Ok(url) => {
                        if let Some(w) = main_handle.get_webview_window(&label) {
                            match url.parse::<tauri::Url>() {
                                Ok(parsed) => {
                                    if let Err(e) = w.navigate(parsed) {
                                        append_launcher_log(&log_path, &format!("navigate error: {e}"));
                                    }
                                }
                                Err(e) => append_launcher_log(&log_path, &format!("invalid server URL {url}: {e}")),
                            }
                        }
                    }
                    Err(err) => {
                        append_launcher_log(&log_path, &format!("engine start failed: {err}"));
                        if let Some(w) = main_handle.get_webview_window(&label) {
                            let html = splash_html("Local engine did not finish starting", &err);
                            // Show detailed pre-formatted text block as well.
                            let mut detail_html = html;
                            if let Some(idx) = detail_html.rfind("</div></div></body>") {
                                let note = format!(
                                    "<div style=\"margin-top:14px;color:#e8d5be;font-size:13px;text-align:left\">\
                                    Your training data, labels, and running jobs are not deleted by this screen. \
                                    See desktop_launcher.log and workbench.log in {}.<br>\
                                    You can also start motions-workbench.exe from PowerShell to see its live console output, \
                                    then open the URL it prints in your browser.</div>",
                                    html_escape(&data_dir.display().to_string())
                                );
                                detail_html.insert_str(idx, &note);
                            }
                            let _ = w.eval(splash_write_js(&detail_html));
                        }
                    }
                });
            });

            Ok(())
        })
        .build(tauri::generate_context!());

    let app = match app_result {
        Ok(a) => a,
        Err(e) => {
            let msg = format!("Failed to initialize motions-lab application shell: {e}");
            append_launcher_log(&boot_log, &msg);
            show_native_message("motions-lab failed to start", &msg);
            std::process::exit(1);
        }
    };

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            if HANDOFF_TO_BROWSER.load(AtomicOrdering::SeqCst) || background_service_installed() {
                // Browser handoff or auto-start keeps the shared engine alive.
                if HANDOFF_TO_BROWSER.load(AtomicOrdering::SeqCst) {
                    if let Some(managed) = app_handle
                        .state::<ServerState>()
                        .0
                        .lock()
                        .ok()
                        .and_then(|mut g| g.take())
                    {
                        // Detach child handle without killing so browser keeps a live backend.
                        drop(managed.child);
                    }
                }
                return;
            }
            if let Some(mut managed) = app_handle
                .state::<ServerState>()
                .0
                .lock()
                .ok()
                .and_then(|mut g| g.take())
            {
                let log_path = managed.data_dir.join("desktop_launcher.log");
                // Never kill an engine when its state cannot be proven safe.
                let Some(health) = fetch_health_for_data_dir(&managed.url, &managed.data_dir) else {
                    append_launcher_log(
                        &log_path,
                        "switch/exit blocked: engine health or session identity is unavailable; leaving it running",
                    );
                    return;
                };
                if health.get("pid").and_then(Value::as_u64) != Some(u64::from(managed.child.id())) {
                    append_launcher_log(
                        &log_path,
                        "switch/exit blocked: engine PID does not match the managed child; leaving it running",
                    );
                    return;
                }
                let Some(active_jobs) = health
                    .pointer("/counts/active_jobs")
                    .and_then(Value::as_u64)
                else {
                    append_launcher_log(
                        &log_path,
                        "switch/exit blocked: active-job count is unknown; leaving the engine running",
                    );
                    return;
                };
                let Some(active_mcp) = health
                    .pointer("/counts/active_mcp_sessions")
                    .and_then(Value::as_u64)
                else {
                    append_launcher_log(
                        &log_path,
                        "switch/exit blocked: MCP session count is unknown; leaving the engine running",
                    );
                    return;
                };
                if !can_restart_or_switch_safely(active_jobs) || active_mcp > 0 {
                    append_launcher_log(
                        &log_path,
                        &format!(
                            "switch/exit blocked: {active_jobs} active job(s) and {active_mcp} MCP session(s); engine was not killed or restarted"
                        ),
                    );
                    return;
                }
                if !request_graceful_shutdown(&managed.url) {
                    append_launcher_log(
                        &log_path,
                        "switch/exit blocked: graceful shutdown was declined; leaving the engine running",
                    );
                    return;
                }
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    match managed.child.try_wait() {
                        Ok(Some(_)) => return,
                        Ok(None) => {}
                        Err(e) => {
                            append_launcher_log(
                                &log_path,
                                &format!("could not check engine process after shutdown: {e}"),
                            );
                            return;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                // Do not force-kill a server that is still alive after a graceful request.
                append_launcher_log(
                    &log_path,
                    "graceful shutdown did not finish; leaving the engine running",
                );
            }
        }
    });
}

#[cfg(test)]
mod adr038_session_tests {
    use super::*;
    use serde_json::json;

    fn test_base(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "motions_adr038_{name}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    fn session_record(id: &str, data_dir: &Path, status: &str) -> serde_json::Value {
        json!({
            "session_id": id,
            "title": format!("{id} title"),
            "data_dir": data_dir.display().to_string(),
            "status": status,
            "created_at_ms": 0,
            "updated_at_ms": 0
        })
    }

    fn write_catalog(base: &Path, catalog: serde_json::Value) {
        fs::write(
            base.join("sessions.json"),
            serde_json::to_string(&catalog).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn missing_catalog_falls_back_to_base() {
        let base = test_base("missing");
        let target = resolve_initial_session_data_dir(&base, None, None);
        assert_eq!(target.data_dir, base);
        assert!(target.session_id.is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn last_opened_selects_its_data_dir() {
        let base = test_base("last_opened");
        let second = base.join("sessions/session_0002");
        write_catalog(
            &base,
            json!({
                "version": 1,
                "sessions": [
                    session_record("session_0001", &base, "active"),
                    session_record("session_0002", &second, "active")
                ],
                "default_session_id": "session_0001",
                "last_opened_session_id": "session_0002"
            }),
        );
        let target = resolve_initial_session_data_dir(&base, None, None);
        assert_eq!(target.data_dir, second);
        assert_eq!(target.session_id.as_deref(), Some("session_0002"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn explicit_session_overrides_last_opened() {
        let base = test_base("explicit");
        let second = base.join("sessions/session_0002");
        let third = base.join("sessions/session_0003");
        write_catalog(
            &base,
            json!({
                "version": 1,
                "sessions": [
                    session_record("session_0001", &base, "active"),
                    session_record("session_0002", &second, "active"),
                    session_record("session_0003", &third, "active")
                ],
                "default_session_id": "session_0001",
                "last_opened_session_id": "session_0002"
            }),
        );
        let target = resolve_initial_session_data_dir(&base, None, Some("session_0003"));
        assert_eq!(target.data_dir, third);
        assert_eq!(target.session_id.as_deref(), Some("session_0003"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn archived_last_opened_falls_back_to_default_or_base() {
        let base = test_base("archived");
        let archived = base.join("sessions/session_0002");
        write_catalog(
            &base,
            json!({
                "version": 1,
                "sessions": [
                    session_record("session_0001", &base, "active"),
                    session_record("session_0002", &archived, "archived")
                ],
                "default_session_id": "session_0001",
                "last_opened_session_id": "session_0002"
            }),
        );
        let target = resolve_initial_session_data_dir(&base, None, None);
        assert_eq!(target.data_dir, base);

        write_catalog(
            &base,
            json!({
                "version": 1,
                "sessions": [session_record("session_0002", &archived, "archived")],
                "default_session_id": "missing",
                "last_opened_session_id": "session_0002"
            }),
        );
        let target = resolve_initial_session_data_dir(&base, None, None);
        assert_eq!(target.data_dir, base);
        let explicit = resolve_initial_session_data_dir(&base, None, Some("session_0002"));
        assert_eq!(explicit.data_dir, archived);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn corrupt_catalog_falls_back_gracefully() {
        let base = test_base("corrupt");
        fs::write(base.join("sessions.json"), "{not valid JSON").unwrap();
        let target = resolve_initial_session_data_dir(&base, None, None);
        assert_eq!(target.data_dir, base);
        assert!(target.session_id.is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn active_jobs_block_restart_or_switch() {
        assert!(!can_restart_or_switch_safely(1));
        assert!(can_restart_or_switch_safely(0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn semver_upgrade_and_job_protection_rules() {
        assert!(is_newer_version("0.1.0-beta", "0.1.1"));
        assert!(!is_newer_version("0.1.1", "0.1.1"));
        let running_job = json!({"version": "0.1.0-beta", "counts": {"active_jobs": 1}, "pid": 42});
        assert!(!should_restart_server_for_upgrade(&running_job, "0.1.1"));
        let unknown_jobs = json!({"version": "0.1.0-beta", "counts": {"active_mcp_sessions": 0}});
        assert!(!should_restart_server_for_upgrade(&unknown_jobs, "0.1.1"));
        let unknown_mcp = json!({"version": "0.1.0-beta", "counts": {"active_jobs": 0}});
        assert!(!should_restart_server_for_upgrade(&unknown_mcp, "0.1.1"));
        let idle_old = json!({"version": "0.1.0-beta", "counts": {"active_jobs": 0, "active_mcp_sessions": 0}, "pid": 42, "bin_path": "/nonexistent/place/motions-workbench.exe"});
        assert!(should_restart_server_for_upgrade(&idle_old, "0.1.1"));
        let idle_same_missing_bin = json!({"version": "0.1.3", "counts": {"active_jobs": 0, "active_mcp_sessions": 0}, "pid": 42});
        assert!(!should_restart_server_for_upgrade(
            &idle_same_missing_bin,
            "0.1.3"
        ));
    }

    #[test]
    fn splash_escapes_html_and_js_safely() {
        let evil = "<script>alert(1)</script> & \"quotes\"\nline2";
        let html = splash_html(evil, evil);
        assert!(!html.contains("<script>alert"));
        assert!(html.contains("&lt;script&gt;"));
        let js = splash_write_js(&html);
        assert!(js.starts_with("document.open();document.write("));
        let up = splash_update_js(evil, evil, true);
        assert!(
            up.contains(".textContent="),
            "uses textContent (never innerHTML) so raw tags never parse"
        );
        assert!(
            up.contains(&js_str(evil)),
            "value is JSON-string-escaped into JS literal"
        );
        assert!(up.contains("\\\"quotes\\\""));
    }

    #[test]
    fn shared_data_dir_prefers_existing_legacy_index() {
        let base =
            std::env::temp_dir().join(format!("motions_desktop_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("org.motions.workbench")).unwrap();
        fs::write(base.join("org.motions.workbench/project_index.json"), "{}").unwrap();
        let resolved = resolve_shared_data_dir(base.join("org.motions.lab"));
        assert_eq!(resolved, base.join("org.motions.workbench"));
        let _ = fs::remove_dir_all(&base);
    }
}
