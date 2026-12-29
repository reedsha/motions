//! Cross-platform MCP client auto-detection, registration, and uninstallation.
//!
//! Safely registers the `motions` MCP server with popular AI agents on Linux,
//! macOS, and Windows (Antigravity, Claude Desktop, Claude Code, Cursor,
//! Windsurf, OpenCode, VS Code, and Codex CLI) while preserving all existing
//! settings and creating a backup before the first edit.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Target operating system layout for config path resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetOs {
    Linux,
    MacOs,
    Windows,
}

impl TargetOs {
    pub fn current() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::MacOs
        }
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            Self::Linux
        }
    }
}

/// Transport written into an AI agent's MCP configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpTransport {
    /// Local command (`motions mcp ...`) — auto-starts `motions-workbench` on first tool call.
    #[default]
    Stdio,
    /// Streamable HTTP endpoint (`http://127.0.0.1:8765/mcp`) served by `motions-workbench`.
    Http,
}

impl McpTransport {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stdio => "stdio",
            Self::Http => "http",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stdio" => Some(Self::Stdio),
            "http" | "streamable_http" | "streamable-http" => Some(Self::Http),
            _ => None,
        }
    }
}

/// Injectable platform paths (allows deterministic unit testing of Linux, macOS, and Windows).
#[derive(Debug, Clone)]
pub struct PlatformEnv {
    pub os: TargetOs,
    pub home_dir: PathBuf,
    pub xdg_config_home: Option<PathBuf>,
    pub appdata_dir: Option<PathBuf>,
}

impl PlatformEnv {
    pub fn current() -> Self {
        let os = TargetOs::current();
        let home_dir = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        let appdata_dir = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        Self {
            os,
            home_dir,
            xdg_config_home,
            appdata_dir,
        }
    }

    fn xdg_config(&self) -> PathBuf {
        self.xdg_config_home
            .clone()
            .unwrap_or_else(|| self.home_dir.join(".config"))
    }

    fn appdata(&self) -> PathBuf {
        self.appdata_dir
            .clone()
            .unwrap_or_else(|| self.home_dir.join("AppData").join("Roaming"))
    }
}

/// Supported AI coding/desktop agents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentClientId {
    Antigravity,
    ClaudeDesktop,
    ClaudeCode,
    Cursor,
    Windsurf,
    Opencode,
    Vscode,
    Codex,
}

impl AgentClientId {
    pub const ALL: [Self; 8] = [
        Self::Antigravity,
        Self::ClaudeDesktop,
        Self::ClaudeCode,
        Self::Cursor,
        Self::Windsurf,
        Self::Opencode,
        Self::Vscode,
        Self::Codex,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::ClaudeDesktop => "claude-desktop",
            Self::ClaudeCode => "claude-code",
            Self::Cursor => "cursor",
            Self::Windsurf => "windsurf",
            Self::Opencode => "opencode",
            Self::Vscode => "vscode",
            Self::Codex => "codex",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::ClaudeDesktop => "Claude Desktop",
            Self::ClaudeCode => "Claude Code",
            Self::Cursor => "Cursor",
            Self::Windsurf => "Windsurf",
            Self::Opencode => "OpenCode",
            Self::Vscode => "VS Code",
            Self::Codex => "Codex CLI",
        }
    }

    pub fn actor_name(self) -> &'static str {
        match self {
            Self::Antigravity => "agent:antigravity",
            Self::ClaudeDesktop => "agent:claude-desktop",
            Self::ClaudeCode => "agent:claude-code",
            Self::Cursor => "agent:cursor",
            Self::Windsurf => "agent:windsurf",
            Self::Opencode => "agent:opencode",
            Self::Vscode => "agent:vscode",
            Self::Codex => "agent:codex",
        }
    }

    pub fn supports_http(self) -> bool {
        !matches!(self, Self::ClaudeDesktop)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "antigravity" | "agy" => Some(Self::Antigravity),
            "claude-desktop" | "claude_desktop" | "claudedesktop" => Some(Self::ClaudeDesktop),
            "claude-code" | "claude_code" | "claudecode" | "claude" => Some(Self::ClaudeCode),
            "cursor" => Some(Self::Cursor),
            "windsurf" => Some(Self::Windsurf),
            "opencode" | "open-code" => Some(Self::Opencode),
            "vscode" | "vs-code" | "code" => Some(Self::Vscode),
            "codex" | "codex-cli" => Some(Self::Codex),
            _ => None,
        }
    }

    pub fn config_path(self, env: &PlatformEnv) -> PathBuf {
        match self {
            Self::Antigravity => env
                .home_dir
                .join(".gemini")
                .join("config")
                .join("mcp_config.json"),
            Self::ClaudeDesktop => match env.os {
                TargetOs::MacOs => env
                    .home_dir
                    .join("Library")
                    .join("Application Support")
                    .join("Claude")
                    .join("claude_desktop_config.json"),
                TargetOs::Windows => env
                    .appdata()
                    .join("Claude")
                    .join("claude_desktop_config.json"),
                TargetOs::Linux => env
                    .xdg_config()
                    .join("Claude")
                    .join("claude_desktop_config.json"),
            },
            Self::ClaudeCode => env.home_dir.join(".claude.json"),
            Self::Cursor => env.home_dir.join(".cursor").join("mcp.json"),
            Self::Windsurf => env
                .home_dir
                .join(".codeium")
                .join("windsurf")
                .join("mcp_config.json"),
            Self::Opencode => match env.os {
                TargetOs::Windows => {
                    let dot_cfg = env
                        .home_dir
                        .join(".config")
                        .join("opencode")
                        .join("opencode.json");
                    if dot_cfg.exists() || dot_cfg.parent().is_some_and(Path::is_dir) {
                        dot_cfg
                    } else {
                        env.appdata().join("opencode").join("opencode.json")
                    }
                }
                TargetOs::Linux | TargetOs::MacOs => {
                    env.xdg_config().join("opencode").join("opencode.json")
                }
            },
            Self::Vscode => match env.os {
                TargetOs::MacOs => env
                    .home_dir
                    .join("Library")
                    .join("Application Support")
                    .join("Code")
                    .join("User")
                    .join("mcp.json"),
                TargetOs::Windows => env.appdata().join("Code").join("User").join("mcp.json"),
                TargetOs::Linux => env.xdg_config().join("Code").join("User").join("mcp.json"),
            },
            Self::Codex => env.home_dir.join(".codex").join("config.toml"),
        }
    }

    pub fn is_detected(self, env: &PlatformEnv) -> bool {
        let cfg = self.config_path(env);
        if cfg.exists() {
            return true;
        }
        match self {
            Self::Antigravity => {
                env.home_dir.join(".gemini").join("config").is_dir()
                    || env.home_dir.join(".gemini").join("antigravity").is_dir()
            }
            Self::ClaudeDesktop => cfg.parent().is_some_and(Path::is_dir),
            Self::ClaudeCode => env.home_dir.join(".claude").is_dir(),
            Self::Cursor => env.home_dir.join(".cursor").is_dir(),
            Self::Windsurf => env.home_dir.join(".codeium").join("windsurf").is_dir(),
            Self::Opencode => {
                cfg.parent().is_some_and(Path::is_dir) || env.home_dir.join(".opencode").is_dir()
            }
            Self::Vscode => cfg.parent().is_some_and(Path::is_dir),
            Self::Codex => env.home_dir.join(".codex").is_dir(),
        }
    }
}

/// Resolved endpoints/binaries written into agent configs.
#[derive(Debug, Clone)]
pub struct InstallTarget {
    pub motions_bin: String,
    pub server_url: String,
    pub transport: McpTransport,
    /// Whether a real standalone `motions` CLI binary is installed on this machine.
    pub cli_available: bool,
}

impl InstallTarget {
    pub fn mcp_http_url(&self) -> String {
        format!("{}/mcp", self.server_url.trim().trim_end_matches('/'))
    }

    pub fn stdio_args(&self, client: AgentClientId) -> Vec<String> {
        if crate::autostart::parse_loopback_host_port(&self.server_url).is_some() {
            // Omit hardcoded loopback --server so stdio `motions mcp` auto-discovers server.json.
            vec![
                "mcp".to_string(),
                "--actor".to_string(),
                client.actor_name().to_string(),
            ]
        } else {
            vec![
                "mcp".to_string(),
                "--server".to_string(),
                self.server_url.trim().trim_end_matches('/').to_string(),
                "--actor".to_string(),
                client.actor_name().to_string(),
            ]
        }
    }
}

/// Locates the best `motions` binary path to embed into MCP configs.
pub fn resolve_motions_binary() -> String {
    let exe_name = if cfg!(windows) {
        "motions.exe"
    } else {
        "motions"
    };
    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(name) = current_exe.file_name().and_then(|n| n.to_str())
            && (name == exe_name
                || (name.starts_with("motions-")
                    && !name.starts_with("motions-workbench")
                    && !name.starts_with("motions-infer")
                    && !name.starts_with("motions-desktop")
                    && !name.starts_with("motions-lab")))
        {
            return current_exe.display().to_string();
        }
        if let Some(dir) = current_exe.parent() {
            let sibling = dir.join(exe_name);
            if sibling.is_file() {
                return sibling.display().to_string();
            }
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let candidate = entry.path();
                    if let Some(name) = candidate.file_name().and_then(|n| n.to_str())
                        && name.starts_with("motions-")
                        && !name.starts_with("motions-workbench")
                        && !name.starts_with("motions-infer")
                        && !name.starts_with("motions-desktop")
                        && !name.starts_with("motions-lab")
                        && (!cfg!(windows) || name.ends_with(".exe"))
                        && candidate.is_file()
                    {
                        return candidate.display().to_string();
                    }
                }
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return candidate.display().to_string();
            }
        }
    }
    exe_name.to_string()
}

/// Live status of one AI agent's MCP registration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentClientStatus {
    pub id: String,
    pub name: String,
    pub config_path: String,
    pub detected: bool,
    pub installed: bool,
    /// `true` when not installed, or when installed config points to a reachable/existing target.
    pub healthy: bool,
    pub configured_transport: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configured_target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub issue: Option<String>,
    pub supports_http: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of installing or uninstalling `motions` for one AI agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentActionResult {
    pub id: String,
    pub name: String,
    pub config_path: String,
    pub action: String,
    pub changed: bool,
    pub dry_run: bool,
    pub effective_transport: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backup_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn read_json_object_or_empty(path: &Path) -> Result<Map<String, Value>> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Map::new());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .with_context(|| format!("invalid JSON in {}", path.display()))?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => bail!("expected top-level JSON object in {}", path.display()),
    }
}

#[derive(Debug, Clone)]
struct InspectedEntry {
    transport: String,
    target: Option<String>,
}

fn inspect_json_entry(
    client: AgentClientId,
    root: &Map<String, Value>,
) -> Option<InspectedEntry> {
    let entry = match client {
        AgentClientId::Vscode => root
            .get("servers")
            .and_then(Value::as_object)
            .and_then(|m| m.get("motions")),
        AgentClientId::Opencode => root
            .get("mcp")
            .and_then(Value::as_object)
            .and_then(|m| m.get("servers"))
            .and_then(Value::as_object)
            .and_then(|m| m.get("motions")),
        AgentClientId::Codex => None,
        _ => root
            .get("mcpServers")
            .and_then(Value::as_object)
            .and_then(|m| m.get("motions")),
    }?;
    let obj = entry.as_object()?;
    if let Some(url) = obj
        .get("url")
        .or_else(|| obj.get("serverUrl"))
        .and_then(Value::as_str)
    {
        return Some(InspectedEntry {
            transport: "http".to_string(),
            target: Some(url.trim().to_string()),
        });
    }
    let cmd = obj.get("command").and_then(|v| {
        v.as_str().map(str::to_string).or_else(|| {
            v.as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .map(str::to_string)
        })
    });
    Some(InspectedEntry {
        transport: "stdio".to_string(),
        target: cmd.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
    })
}

fn build_json_entry(
    client: AgentClientId,
    target: &InstallTarget,
) -> (Value, McpTransport, Option<String>) {
    let effective = if target.transport == McpTransport::Http && !client.supports_http() {
        McpTransport::Stdio
    } else {
        target.transport
    };
    let note = if target.transport == McpTransport::Http && effective == McpTransport::Stdio {
        Some(format!(
            "{} uses stdio MCP locally; configured stdio (auto-starts workbench automatically).",
            client.display_name()
        ))
    } else {
        None
    };

    let args = target.stdio_args(client);
    let http_url = target.mcp_http_url();

    let entry = match (client, effective) {
        (AgentClientId::Opencode, McpTransport::Stdio) => {
            let mut full_cmd = Vec::with_capacity(args.len() + 1);
            full_cmd.push(target.motions_bin.clone());
            full_cmd.extend(args);
            json!({
                "type": "local",
                "command": full_cmd,
            })
        }
        (AgentClientId::Opencode, McpTransport::Http) => json!({
            "type": "remote",
            "url": http_url,
        }),
        (AgentClientId::Vscode | AgentClientId::ClaudeCode, McpTransport::Stdio) => json!({
            "type": "stdio",
            "command": target.motions_bin,
            "args": args,
        }),
        (AgentClientId::Vscode | AgentClientId::ClaudeCode, McpTransport::Http) => json!({
            "type": "http",
            "url": http_url,
        }),
        (AgentClientId::Windsurf, McpTransport::Http) => json!({
            "serverUrl": http_url,
        }),
        (_, McpTransport::Http) => json!({
            "url": http_url,
        }),
        (_, McpTransport::Stdio) => json!({
            "command": target.motions_bin,
            "args": args,
        }),
    };
    (entry, effective, note)
}

fn ensure_backup(path: &Path) -> Result<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let meta = fs::metadata(path)?;
    if meta.len() == 0 {
        return Ok(None);
    }
    let mut bak_name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    bak_name.push(".motions.bak");
    let bak_path = path.with_file_name(bak_name);
    if !bak_path.exists() {
        fs::copy(path, &bak_path).with_context(|| {
            format!(
                "failed to create backup {} for {}",
                bak_path.display(),
                path.display()
            )
        })?;
        return Ok(Some(bak_path.display().to_string()));
    }
    Ok(None)
}

fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let mut tmp_name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".motions.{}.tmp", std::process::id()));
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, content)
        .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
    // On Windows fs::rename fails if destination exists; handle cross-platform cleanly.
    if cfg!(windows) && path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to replace {}", path.display()))?;
    Ok(())
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn is_codex_motions_header(line: &str) -> bool {
    let t = line.trim();
    t == "[mcp_servers.motions]" || t.starts_with("[mcp_servers.motions.")
}

fn is_toml_table_header(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('[') && t.ends_with(']')
}

fn parse_toml_basic_string(raw: &str) -> Option<String> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(inner.replace("\\\\", "\\").replace("\\\"", "\""));
    }
    if let Some(inner) = t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return Some(inner.to_string());
    }
    None
}

fn inspect_codex_toml(raw: &str) -> Option<InspectedEntry> {
    let mut in_motions = false;
    let mut saw_url: Option<String> = None;
    let mut saw_cmd: Option<String> = None;
    let mut found = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if is_toml_table_header(trimmed) {
            if is_codex_motions_header(trimmed) {
                in_motions = true;
                found = true;
            } else {
                in_motions = false;
            }
            continue;
        }
        if in_motions && let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            if key == "url" {
                saw_url = parse_toml_basic_string(v);
            } else if key == "command" {
                saw_cmd = parse_toml_basic_string(v);
            }
        }
    }
    if !found {
        None
    } else if let Some(url) = saw_url {
        Some(InspectedEntry {
            transport: "http".to_string(),
            target: Some(url),
        })
    } else {
        Some(InspectedEntry {
            transport: "stdio".to_string(),
            target: saw_cmd,
        })
    }
}

fn strip_codex_motions_section(raw: &str) -> (String, bool) {
    let mut kept: Vec<&str> = Vec::new();
    let mut skipping = false;
    let mut removed = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if is_toml_table_header(trimmed) {
            if is_codex_motions_header(trimmed) {
                skipping = true;
                removed = true;
                continue;
            }
            skipping = false;
        }
        if !skipping {
            kept.push(line);
        }
    }
    while kept.last().is_some_and(|l| l.trim().is_empty()) {
        kept.pop();
    }
    let out = if kept.is_empty() {
        String::new()
    } else {
        format!("{}\n", kept.join("\n"))
    };
    (out, removed)
}

fn render_codex_motions_block(target: &InstallTarget) -> String {
    match target.transport {
        McpTransport::Stdio => {
            let args: Vec<String> = target
                .stdio_args(AgentClientId::Codex)
                .iter()
                .map(|a| toml_quote(a))
                .collect();
            format!(
                "[mcp_servers.motions]\ncommand = {}\nargs = [{}]\n",
                toml_quote(&target.motions_bin),
                args.join(", ")
            )
        }
        McpTransport::Http => {
            format!(
                "[mcp_servers.motions]\nurl = {}\n",
                toml_quote(&target.mcp_http_url())
            )
        }
    }
}

fn command_exists_on_path(cmd: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let with_exe = if cfg!(windows) && !cmd.to_ascii_lowercase().ends_with(".exe") {
        Some(format!("{cmd}.exe"))
    } else {
        None
    };
    for dir in std::env::split_paths(&path_var) {
        if dir.join(cmd).is_file() {
            return true;
        }
        if let Some(ref exe) = with_exe
            && dir.join(exe).is_file()
        {
            return true;
        }
    }
    false
}

fn normalize_loopback_mcp_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/').to_ascii_lowercase();
    trimmed
        .replacen("http://localhost:", "http://127.0.0.1:", 1)
        .replacen("http://localhost/", "http://127.0.0.1/", 1)
}

fn validate_configured_entry(
    entry: &InspectedEntry,
    active_server_url: Option<&str>,
) -> (bool, Option<String>) {
    match entry.transport.as_str() {
        "stdio" => {
            let Some(cmd) = entry.target.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                return (
                    false,
                    Some("Configured stdio MCP entry is missing a command path.".to_string()),
                );
            };
            let is_explicit_path = cmd.contains('/') || cmd.contains('\\');
            if is_explicit_path {
                if Path::new(cmd).is_file() {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!("Configured binary not found on disk: {cmd}")),
                    )
                }
            } else if command_exists_on_path(cmd) {
                (true, None)
            } else {
                (
                    false,
                    Some(format!("Configured command '{cmd}' was not found on PATH")),
                )
            }
        }
        "http" => {
            let Some(url) = entry.target.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                return (
                    false,
                    Some("Configured HTTP MCP entry is missing a URL.".to_string()),
                );
            };
            if let Some(active) = active_server_url
                && crate::autostart::parse_loopback_host_port(url).is_some()
            {
                let expected = format!("{}/mcp", active.trim().trim_end_matches('/'));
                if normalize_loopback_mcp_url(url) != normalize_loopback_mcp_url(&expected) {
                    return (
                        false,
                        Some(format!(
                            "Configured HTTP URL ({url}) does not match running server ({expected})"
                        )),
                    );
                }
            }
            (true, None)
        }
        _ => (true, None),
    }
}

/// Inspects detection, connection, and health status for every supported AI agent.
pub fn list_client_statuses(env: &PlatformEnv) -> Vec<AgentClientStatus> {
    list_client_statuses_for_server(env, None)
}

/// Variant of [`list_client_statuses`] that also validates loopback HTTP MCP URLs
/// against `active_server_url`.
pub fn list_client_statuses_for_server(
    env: &PlatformEnv,
    active_server_url: Option<&str>,
) -> Vec<AgentClientStatus> {
    AgentClientId::ALL
        .iter()
        .map(|&client| {
            let path = client.config_path(env);
            let detected = client.is_detected(env);
            let (inspected, error) = if !path.is_file() {
                (None, None)
            } else if client == AgentClientId::Codex {
                match fs::read_to_string(&path) {
                    Ok(raw) => (inspect_codex_toml(&raw), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            } else {
                match read_json_object_or_empty(&path) {
                    Ok(root) => (inspect_json_entry(client, &root), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            };
            let installed = inspected.is_some();
            let (healthy, issue) = match &inspected {
                Some(entry) => validate_configured_entry(entry, active_server_url),
                None => (true, None),
            };
            AgentClientStatus {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path.display().to_string(),
                detected,
                installed,
                healthy,
                configured_transport: inspected.as_ref().map(|e| e.transport.clone()),
                configured_target: inspected.and_then(|e| e.target),
                issue,
                supports_http: client.supports_http(),
                error,
            }
        })
        .collect()
}

/// Updates already-registered **loopback HTTP** MCP entries across AI agents when
/// the server starts on a different loopback port (never touches stdio or remote URLs).
pub fn sync_installed_http_clients(
    env: &PlatformEnv,
    active_server_url: &str,
) -> Vec<AgentActionResult> {
    let expected = format!("{}/mcp", active_server_url.trim().trim_end_matches('/'));
    let expected_norm = normalize_loopback_mcp_url(&expected);
    let statuses = list_client_statuses_for_server(env, Some(active_server_url));
    let target = InstallTarget {
        motions_bin: resolve_motions_binary(),
        server_url: active_server_url.trim().trim_end_matches('/').to_string(),
        transport: McpTransport::Http,
        cli_available: false,
    };
    let mut results = Vec::new();
    for st in statuses {
        if !st.installed || st.configured_transport.as_deref() != Some("http") {
            continue;
        }
        let Some(url) = st.configured_target.as_deref() else {
            continue;
        };
        if crate::autostart::parse_loopback_host_port(url).is_none() {
            continue;
        }
        if normalize_loopback_mcp_url(url) == expected_norm {
            continue;
        }
        if let Some(client_id) = AgentClientId::parse(&st.id) {
            results.push(install_for_client(env, client_id, &target, false));
        }
    }
    results
}

/// Installs/updates `motions` MCP config for one AI agent.
pub fn install_for_client(
    env: &PlatformEnv,
    client: AgentClientId,
    target: &InstallTarget,
    dry_run: bool,
) -> AgentActionResult {
    let path = client.config_path(env);
    let path_str = path.display().to_string();

    if target.transport == McpTransport::Stdio && !target.cli_available {
        return AgentActionResult {
            id: client.as_str().to_string(),
            name: client.display_name().to_string(),
            config_path: path_str,
            action: "install".to_string(),
            changed: false,
            dry_run,
            effective_transport: None,
            backup_path: None,
            note: None,
            error: Some(
                "Stdio MCP requires the standalone `motions` CLI. Download the CLI from GitHub Releases or use Streamable HTTP (/mcp)."
                    .to_string(),
            ),
        };
    }

    if target.transport == McpTransport::Http && !client.supports_http() && !target.cli_available {
        return AgentActionResult {
            id: client.as_str().to_string(),
            name: client.display_name().to_string(),
            config_path: path_str,
            action: "install".to_string(),
            changed: false,
            dry_run,
            effective_transport: None,
            backup_path: None,
            note: None,
            error: Some(format!(
                "{} only supports stdio MCP locally, which requires downloading the standalone `motions` CLI.",
                client.display_name()
            )),
        };
    }

    if client == AgentClientId::Codex {
        let existing = if path.is_file() {
            match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => {
                    return AgentActionResult {
                        id: client.as_str().to_string(),
                        name: client.display_name().to_string(),
                        config_path: path_str,
                        action: "install".to_string(),
                        changed: false,
                        dry_run,
                        effective_transport: None,
                        backup_path: None,
                        note: None,
                        error: Some(e.to_string()),
                    };
                }
            }
        } else {
            String::new()
        };
        let (base, _) = strip_codex_motions_section(&existing);
        let block = render_codex_motions_block(target);
        let next = if base.is_empty() {
            block
        } else {
            format!("{base}\n{block}")
        };
        let changed = existing != next;
        let backup_path = if !dry_run && changed {
            match ensure_backup(&path) {
                Ok(b) => b,
                Err(e) => {
                    return AgentActionResult {
                        id: client.as_str().to_string(),
                        name: client.display_name().to_string(),
                        config_path: path_str,
                        action: "install".to_string(),
                        changed: false,
                        dry_run,
                        effective_transport: Some(target.transport.as_str().to_string()),
                        backup_path: None,
                        note: None,
                        error: Some(e.to_string()),
                    };
                }
            }
        } else {
            None
        };
        if !dry_run && changed
            && let Err(e) = atomic_write_string(&path, &next)
        {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "install".to_string(),
                changed: false,
                dry_run,
                effective_transport: Some(target.transport.as_str().to_string()),
                backup_path,
                note: None,
                error: Some(e.to_string()),
            };
        }
        return AgentActionResult {
            id: client.as_str().to_string(),
            name: client.display_name().to_string(),
            config_path: path_str,
            action: "install".to_string(),
            changed,
            dry_run,
            effective_transport: Some(target.transport.as_str().to_string()),
            backup_path,
            note: None,
            error: None,
        };
    }

    let mut root = match read_json_object_or_empty(&path) {
        Ok(m) => m,
        Err(e) => {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "install".to_string(),
                changed: false,
                dry_run,
                effective_transport: None,
                backup_path: None,
                note: None,
                error: Some(e.to_string()),
            };
        }
    };

    let (entry, effective, note) = build_json_entry(client, target);
    let previous = root.clone();

    match client {
        AgentClientId::Vscode => {
            let servers = root
                .entry("servers".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if !servers.is_object() {
                *servers = Value::Object(Map::new());
            }
            servers
                .as_object_mut()
                .expect("object")
                .insert("motions".to_string(), entry);
        }
        AgentClientId::Opencode => {
            let mcp_obj = root
                .entry("mcp".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if !mcp_obj.is_object() {
                *mcp_obj = Value::Object(Map::new());
            }
            let servers = mcp_obj
                .as_object_mut()
                .expect("object")
                .entry("servers".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if !servers.is_object() {
                *servers = Value::Object(Map::new());
            }
            servers
                .as_object_mut()
                .expect("object")
                .insert("motions".to_string(), entry);
        }
        _ => {
            let servers = root
                .entry("mcpServers".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if !servers.is_object() {
                *servers = Value::Object(Map::new());
            }
            servers
                .as_object_mut()
                .expect("object")
                .insert("motions".to_string(), entry);
        }
    }

    let changed = previous != root || !path.is_file();
    let backup_path = if !dry_run && changed {
        match ensure_backup(&path) {
            Ok(b) => b,
            Err(e) => {
                return AgentActionResult {
                    id: client.as_str().to_string(),
                    name: client.display_name().to_string(),
                    config_path: path_str,
                    action: "install".to_string(),
                    changed: false,
                    dry_run,
                    effective_transport: Some(effective.as_str().to_string()),
                    backup_path: None,
                    note,
                    error: Some(e.to_string()),
                };
            }
        }
    } else {
        None
    };

    if !dry_run && changed {
        let serialized = match serde_json::to_string_pretty(&Value::Object(root)) {
            Ok(s) => format!("{s}\n"),
            Err(e) => {
                return AgentActionResult {
                    id: client.as_str().to_string(),
                    name: client.display_name().to_string(),
                    config_path: path_str,
                    action: "install".to_string(),
                    changed: false,
                    dry_run,
                    effective_transport: Some(effective.as_str().to_string()),
                    backup_path,
                    note,
                    error: Some(e.to_string()),
                };
            }
        };
        if let Err(e) = atomic_write_string(&path, &serialized) {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "install".to_string(),
                changed: false,
                dry_run,
                effective_transport: Some(effective.as_str().to_string()),
                backup_path,
                note,
                error: Some(e.to_string()),
            };
        }
    }

    AgentActionResult {
        id: client.as_str().to_string(),
        name: client.display_name().to_string(),
        config_path: path_str,
        action: "install".to_string(),
        changed,
        dry_run,
        effective_transport: Some(effective.as_str().to_string()),
        backup_path,
        note,
        error: None,
    }
}

/// Removes `motions` MCP config for one AI agent without touching other entries.
pub fn uninstall_for_client(
    env: &PlatformEnv,
    client: AgentClientId,
    dry_run: bool,
) -> AgentActionResult {
    let path = client.config_path(env);
    let path_str = path.display().to_string();
    if !path.is_file() {
        return AgentActionResult {
            id: client.as_str().to_string(),
            name: client.display_name().to_string(),
            config_path: path_str,
            action: "uninstall".to_string(),
            changed: false,
            dry_run,
            effective_transport: None,
            backup_path: None,
            note: Some("Config file does not exist.".to_string()),
            error: None,
        };
    }

    if client == AgentClientId::Codex {
        let existing = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                return AgentActionResult {
                    id: client.as_str().to_string(),
                    name: client.display_name().to_string(),
                    config_path: path_str,
                    action: "uninstall".to_string(),
                    changed: false,
                    dry_run,
                    effective_transport: None,
                    backup_path: None,
                    note: None,
                    error: Some(e.to_string()),
                };
            }
        };
        let (next, removed) = strip_codex_motions_section(&existing);
        if !dry_run && removed
            && let Err(e) = atomic_write_string(&path, &next)
        {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "uninstall".to_string(),
                changed: false,
                dry_run,
                effective_transport: None,
                backup_path: None,
                note: None,
                error: Some(e.to_string()),
            };
        }
        return AgentActionResult {
            id: client.as_str().to_string(),
            name: client.display_name().to_string(),
            config_path: path_str,
            action: "uninstall".to_string(),
            changed: removed,
            dry_run,
            effective_transport: None,
            backup_path: None,
            note: (!removed).then(|| "motions was not registered.".to_string()),
            error: None,
        };
    }

    let mut root = match read_json_object_or_empty(&path) {
        Ok(m) => m,
        Err(e) => {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "uninstall".to_string(),
                changed: false,
                dry_run,
                effective_transport: None,
                backup_path: None,
                note: None,
                error: Some(e.to_string()),
            };
        }
    };

    let removed = match client {
        AgentClientId::Vscode => root
            .get_mut("servers")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.remove("motions"))
            .is_some(),
        AgentClientId::Opencode => root
            .get_mut("mcp")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.get_mut("servers"))
            .and_then(Value::as_object_mut)
            .and_then(|m| m.remove("motions"))
            .is_some(),
        _ => root
            .get_mut("mcpServers")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.remove("motions"))
            .is_some(),
    };

    if !dry_run && removed {
        let serialized = match serde_json::to_string_pretty(&Value::Object(root)) {
            Ok(s) => format!("{s}\n"),
            Err(e) => {
                return AgentActionResult {
                    id: client.as_str().to_string(),
                    name: client.display_name().to_string(),
                    config_path: path_str,
                    action: "uninstall".to_string(),
                    changed: false,
                    dry_run,
                    effective_transport: None,
                    backup_path: None,
                    note: None,
                    error: Some(e.to_string()),
                };
            }
        };
        if let Err(e) = atomic_write_string(&path, &serialized) {
            return AgentActionResult {
                id: client.as_str().to_string(),
                name: client.display_name().to_string(),
                config_path: path_str,
                action: "uninstall".to_string(),
                changed: false,
                dry_run,
                effective_transport: None,
                backup_path: None,
                note: None,
                error: Some(e.to_string()),
            };
        }
    }

    AgentActionResult {
        id: client.as_str().to_string(),
        name: client.display_name().to_string(),
        config_path: path_str,
        action: "uninstall".to_string(),
        changed: removed,
        dry_run,
        effective_transport: None,
        backup_path: None,
        note: (!removed).then(|| "motions was not registered.".to_string()),
        error: None,
    }
}

/// Resolves which agents to target given optional explicit IDs or `all` flag.
pub fn select_target_clients(
    env: &PlatformEnv,
    explicit: &[String],
    all: bool,
    for_uninstall: bool,
) -> Result<Vec<AgentClientId>> {
    if !explicit.is_empty() {
        let mut out = Vec::new();
        for raw in explicit {
            for part in raw.split(',') {
                let trimmed = part.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some(id) = AgentClientId::parse(trimmed) else {
                    let valid: Vec<&str> =
                        AgentClientId::ALL.iter().map(|c| c.as_str()).collect();
                    bail!(
                        "unknown AI agent '{trimmed}' (valid: {})",
                        valid.join(", ")
                    );
                };
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        return Ok(out);
    }
    if all {
        return Ok(AgentClientId::ALL.to_vec());
    }
    let statuses = list_client_statuses(env);
    let selected: Vec<AgentClientId> = AgentClientId::ALL
        .iter()
        .zip(statuses.iter())
        .filter(|(_, st)| if for_uninstall { st.installed } else { st.detected })
        .map(|(&id, _)| id)
        .collect();
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_env(tag: &str, os: TargetOs) -> (PathBuf, PlatformEnv) {
        let base = std::env::temp_dir().join(format!(
            "motions_mcp_install_{}_{}_{}",
            tag,
            os as u8,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let env = PlatformEnv {
            os,
            home_dir: base.join("home"),
            xdg_config_home: Some(base.join("xdg")),
            appdata_dir: Some(base.join("appdata")),
        };
        (base, env)
    }

    #[test]
    fn resolves_platform_config_paths_for_linux_macos_windows() {
        let (b1, linux) = temp_env("paths_linux", TargetOs::Linux);
        assert!(
            AgentClientId::ClaudeDesktop
                .config_path(&linux)
                .ends_with("Claude/claude_desktop_config.json")
        );
        assert!(
            AgentClientId::Opencode
                .config_path(&linux)
                .ends_with("opencode/opencode.json")
        );
        assert!(
            AgentClientId::Vscode
                .config_path(&linux)
                .ends_with("Code/User/mcp.json")
        );
        let _ = fs::remove_dir_all(b1);

        let (b2, mac) = temp_env("paths_mac", TargetOs::MacOs);
        assert!(
            AgentClientId::ClaudeDesktop
                .config_path(&mac)
                .ends_with("Library/Application Support/Claude/claude_desktop_config.json")
        );
        assert!(
            AgentClientId::Vscode
                .config_path(&mac)
                .ends_with("Library/Application Support/Code/User/mcp.json")
        );
        let _ = fs::remove_dir_all(b2);

        let (b3, win) = temp_env("paths_win", TargetOs::Windows);
        assert_eq!(
            AgentClientId::ClaudeDesktop.config_path(&win),
            win.appdata()
                .join("Claude")
                .join("claude_desktop_config.json")
        );
        assert_eq!(
            AgentClientId::Vscode.config_path(&win),
            win.appdata().join("Code").join("User").join("mcp.json")
        );
        let _ = fs::remove_dir_all(b3);
    }

    #[test]
    fn installs_preserves_existing_servers_and_uninstalls_across_all_8_clients() {
        let (base, env) = temp_env("all_clients", TargetOs::Linux);
        // Simulate empty 0-byte Antigravity config + existing OpenCode/VSCode/Codex entries.
        let agy_path = AgentClientId::Antigravity.config_path(&env);
        fs::create_dir_all(agy_path.parent().unwrap()).unwrap();
        fs::write(&agy_path, "").unwrap();

        let oc_path = AgentClientId::Opencode.config_path(&env);
        fs::create_dir_all(oc_path.parent().unwrap()).unwrap();
        fs::write(
            &oc_path,
            r#"{"$schema":"https://opencode.ai/config.json","providers":{"keep":true}}"#,
        )
        .unwrap();

        let vscode_path = AgentClientId::Vscode.config_path(&env);
        fs::create_dir_all(vscode_path.parent().unwrap()).unwrap();
        fs::write(
            &vscode_path,
            r#"{"servers":{"other":{"type":"stdio","command":"other"}}}"#,
        )
        .unwrap();

        let codex_path = AgentClientId::Codex.config_path(&env);
        fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        fs::write(
            &codex_path,
            "model = \"gpt-5\"\n\n[mcp_servers.other]\ncommand = \"other\"\nargs = []\n",
        )
        .unwrap();

        let target = InstallTarget {
            motions_bin: "/opt/motions/motions".to_string(),
            server_url: "http://127.0.0.1:8765".to_string(),
            transport: McpTransport::Stdio,
            cli_available: true,
        };

        for client in AgentClientId::ALL {
            let res = install_for_client(&env, client, &target, false);
            assert!(res.error.is_none(), "install failed for {client:?}: {res:?}");
            assert!(res.changed);
        }

        // Verify all 8 report installed with stdio transport.
        let statuses = list_client_statuses(&env);
        assert_eq!(statuses.len(), 8);
        for st in &statuses {
            assert!(st.installed, "expected installed for {}", st.id);
            assert_eq!(st.configured_transport.as_deref(), Some("stdio"));
        }

        // Verify existing OpenCode keys + exact nested mcp.servers.motions command array format.
        let oc_json: Value = serde_json::from_str(&fs::read_to_string(&oc_path).unwrap()).unwrap();
        assert_eq!(oc_json["providers"]["keep"], json!(true));
        assert_eq!(oc_json["mcp"]["servers"]["motions"]["type"], json!("local"));
        assert_eq!(
            oc_json["mcp"]["servers"]["motions"]["command"][0],
            json!("/opt/motions/motions")
        );

        // Verify VS Code preserved `other` server.
        let vs_json: Value =
            serde_json::from_str(&fs::read_to_string(&vscode_path).unwrap()).unwrap();
        assert!(vs_json["servers"]["other"].is_object());
        assert_eq!(vs_json["servers"]["motions"]["type"], json!("stdio"));

        // Verify Codex preserved `model` and `[mcp_servers.other]`, and created backup.
        let codex_text = fs::read_to_string(&codex_path).unwrap();
        assert!(codex_text.contains("model = \"gpt-5\""));
        assert!(codex_text.contains("[mcp_servers.other]"));
        assert!(codex_text.contains("[mcp_servers.motions]"));
        assert!(codex_path.with_file_name("config.toml.motions.bak").is_file());

        // Switch Antigravity & Codex to HTTP transport and confirm status updates.
        let http_target = InstallTarget {
            transport: McpTransport::Http,
            ..target.clone()
        };
        let agy_http = install_for_client(&env, AgentClientId::Antigravity, &http_target, false);
        assert!(agy_http.error.is_none());
        assert_eq!(agy_http.effective_transport.as_deref(), Some("http"));
        let cd_http = install_for_client(&env, AgentClientId::ClaudeDesktop, &http_target, false);
        assert_eq!(cd_http.effective_transport.as_deref(), Some("stdio"));
        assert!(cd_http.note.is_some());

        // Uninstall all 8 cleanly and verify unrelated entries survive.
        for client in AgentClientId::ALL {
            let res = uninstall_for_client(&env, client, false);
            assert!(res.error.is_none(), "uninstall failed for {client:?}: {res:?}");
            assert!(res.changed);
        }
        let after = list_client_statuses(&env);
        assert!(after.iter().all(|s| !s.installed));
        let codex_after = fs::read_to_string(&codex_path).unwrap();
        assert!(codex_after.contains("[mcp_servers.other]"));
        assert!(!codex_after.contains("[mcp_servers.motions]"));
        let oc_after: Value = serde_json::from_str(&fs::read_to_string(&oc_path).unwrap()).unwrap();
        assert_eq!(oc_after["providers"]["keep"], json!(true));
        assert!(oc_after["mcp"]["servers"].get("motions").is_none());

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn http_only_mode_without_cli_installs_http_clients_and_blocks_stdio_only_clients() {
        let (base, env) = temp_env("http_only_no_cli", TargetOs::Linux);
        let http_target = InstallTarget {
            motions_bin: "motions".to_string(),
            server_url: "http://127.0.0.1:8765".to_string(),
            transport: McpTransport::Http,
            cli_available: false,
        };

        for client in AgentClientId::ALL {
            let res = install_for_client(&env, client, &http_target, false);
            if client == AgentClientId::ClaudeDesktop {
                assert!(!res.changed);
                assert!(res.effective_transport.is_none());
                assert!(
                    res.error
                        .as_deref()
                        .is_some_and(|e| e.contains("standalone `motions` CLI")),
                    "unexpected Claude Desktop error: {res:?}"
                );
                assert!(!client.config_path(&env).exists());
            } else {
                assert!(res.error.is_none(), "expected HTTP install for {client:?}: {res:?}");
                assert_eq!(res.effective_transport.as_deref(), Some("http"));
            }
        }

        let stdio_target = InstallTarget {
            transport: McpTransport::Stdio,
            ..http_target
        };
        let agy_stdio = install_for_client(&env, AgentClientId::Antigravity, &stdio_target, false);
        assert!(!agy_stdio.changed);
        assert!(agy_stdio.error.is_some());

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn flags_missing_stdio_binary_as_unhealthy_and_repairs_to_http() {
        let (base, env) = temp_env("broken_stdio", TargetOs::Linux);
        let agy_path = AgentClientId::Antigravity.config_path(&env);
        fs::create_dir_all(agy_path.parent().unwrap()).unwrap();
        let missing_bin = base.join("motions Workbench").join("motions.exe");
        fs::write(
            &agy_path,
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "motions": {
                        "command": missing_bin.display().to_string(),
                        "args": ["mcp"]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let statuses = list_client_statuses_for_server(&env, Some("http://127.0.0.1:8765"));
        let agy = statuses.iter().find(|s| s.id == "antigravity").unwrap();
        assert!(agy.installed);
        assert!(!agy.healthy);
        assert!(agy.issue.as_deref().is_some_and(|i| i.contains("not found on disk")));

        let target = InstallTarget {
            motions_bin: "motions".to_string(),
            server_url: "http://127.0.0.1:8765".to_string(),
            transport: McpTransport::Http,
            cli_available: false,
        };
        let res = install_for_client(&env, AgentClientId::Antigravity, &target, false);
        assert!(res.error.is_none());
        assert!(res.changed);

        let after = list_client_statuses_for_server(&env, Some("http://127.0.0.1:8765"));
        let agy_after = after.iter().find(|s| s.id == "antigravity").unwrap();
        assert!(agy_after.installed);
        assert!(agy_after.healthy);
        assert!(agy_after.issue.is_none());
        assert_eq!(agy_after.configured_transport.as_deref(), Some("http"));

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn stdio_args_omits_server_for_loopback_and_keeps_for_remote() {
        let local = InstallTarget {
            motions_bin: "motions".to_string(),
            server_url: "http://127.0.0.1:8765".to_string(),
            transport: McpTransport::Stdio,
            cli_available: true,
        };
        let local_args = local.stdio_args(AgentClientId::Antigravity);
        assert!(!local_args.iter().any(|a| a == "--server"));
        assert_eq!(local_args, vec!["mcp", "--actor", "agent:antigravity"]);

        let remote = InstallTarget {
            server_url: "http://192.168.1.50:9000".to_string(),
            ..local
        };
        let remote_args = remote.stdio_args(AgentClientId::Antigravity);
        assert_eq!(
            remote_args,
            vec!["mcp", "--server", "http://192.168.1.50:9000", "--actor", "agent:antigravity"]
        );
    }

    #[test]
    fn sync_installed_http_clients_updates_only_loopback_http_entries() {
        let (base, env) = temp_env("sync_http", TargetOs::Linux);
        let agy_path = AgentClientId::Antigravity.config_path(&env);
        let cursor_path = AgentClientId::Cursor.config_path(&env);
        fs::create_dir_all(agy_path.parent().unwrap()).unwrap();
        fs::create_dir_all(cursor_path.parent().unwrap()).unwrap();

        fs::write(
            &agy_path,
            r#"{"mcpServers":{"motions":{"url":"http://127.0.0.1:8765/mcp"}}}"#,
        )
        .unwrap();
        fs::write(
            &cursor_path,
            r#"{"mcpServers":{"motions":{"url":"http://192.168.1.20:8765/mcp"}}}"#,
        )
        .unwrap();

        let synced = sync_installed_http_clients(&env, "http://127.0.0.1:9123");
        assert_eq!(synced.len(), 1);
        assert_eq!(synced[0].id, "antigravity");
        assert!(synced[0].changed);

        let agy_after: Value = serde_json::from_str(&fs::read_to_string(&agy_path).unwrap()).unwrap();
        assert_eq!(agy_after["mcpServers"]["motions"]["url"], json!("http://127.0.0.1:9123/mcp"));
        let cursor_after: Value =
            serde_json::from_str(&fs::read_to_string(&cursor_path).unwrap()).unwrap();
        assert_eq!(
            cursor_after["mcpServers"]["motions"]["url"],
            json!("http://192.168.1.20:8765/mcp")
        );

        let _ = fs::remove_dir_all(base);
    }
}
