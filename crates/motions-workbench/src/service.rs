//! Cross-platform per-user login auto-start service for `motions-workbench`.
//!
//! Keeps the local `motions-workbench` server (and its Streamable HTTP `/mcp`
//! endpoint) running automatically in the background on Linux (`systemd --user`),
//! macOS (`launchd` LaunchAgent), and Windows (Startup hidden `.vbs` launcher)
//! without requiring administrator privileges.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::autostart::{
    APP_IDENTIFIER, AutostartConfig, LaunchPaths, find_workbench_binary, is_workbench_healthy,
    resolve_launch_paths,
};
use crate::mcp_install::{PlatformEnv, TargetOs};

/// Status of the per-user background auto-start service.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceStatus {
    pub os: String,
    pub mechanism: String,
    pub service_file: String,
    pub installed: bool,
    pub server_url: String,
    pub running: bool,
    pub workbench_bin: Option<String>,
    pub data_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Result of installing or uninstalling the login auto-start service.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceActionResult {
    pub action: String,
    pub os: String,
    pub mechanism: String,
    pub service_file: String,
    pub installed: bool,
    pub dry_run: bool,
    pub server_url: String,
    pub running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation_note: Option<String>,
}

/// Options controlling service installation.
#[derive(Debug, Clone)]
pub struct ServiceOptions {
    pub port: u16,
    pub workbench_bin: Option<PathBuf>,
    pub repo_root: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub dry_run: bool,
    /// When `false` (used in unit tests), writes files without invoking `systemctl`/`launchctl`.
    pub apply_os_commands: bool,
}

impl Default for ServiceOptions {
    fn default() -> Self {
        Self {
            port: 8765,
            workbench_bin: None,
            repo_root: None,
            data_dir: None,
            dry_run: false,
            apply_os_commands: true,
        }
    }
}

pub fn service_mechanism(os: TargetOs) -> &'static str {
    match os {
        TargetOs::Linux => "systemd-user",
        TargetOs::MacOs => "launchd-agent",
        TargetOs::Windows => "windows-startup-vbs",
    }
}

pub fn service_file_path(env: &PlatformEnv) -> PathBuf {
    match env.os {
        TargetOs::Linux => {
            let xdg = env
                .xdg_config_home
                .clone()
                .unwrap_or_else(|| env.home_dir.join(".config"));
            xdg.join("systemd")
                .join("user")
                .join("motions-lab.service")
        }
        TargetOs::MacOs => env
            .home_dir
            .join("Library")
            .join("LaunchAgents")
            .join(format!("{APP_IDENTIFIER}.plist")),
        TargetOs::Windows => {
            let appdata = env
                .appdata_dir
                .clone()
                .unwrap_or_else(|| env.home_dir.join("AppData").join("Roaming"));
            appdata
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Startup")
                .join("motions-lab.vbs")
        }
    }
}

fn systemd_quote(s: &str) -> String {
    let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn vbs_string_literal_arg(s: &str) -> String {
    // Returns a complete VBScript string literal containing a double-quoted CLI argument.
    let inner = s.replace('"', "\"\"");
    format!("\"\"\"{inner}\"\"\"")
}

/// Renders the OS-native service definition file for `motions serve` (or legacy `motions-workbench`).
pub fn render_service_file(
    os: TargetOs,
    workbench_bin: &Path,
    paths: &LaunchPaths,
    port: u16,
) -> String {
    let bin_str = workbench_bin.display().to_string();
    let repo_str = paths.repo_root.display().to_string();
    let data_str = paths.data_dir.display().to_string();
    let ui_str = paths.ui_dir.display().to_string();
    let bundle_str = paths.bundle_dir.display().to_string();
    let log_str = paths.data_dir.join("workbench.log").display().to_string();
    let is_cli = crate::autostart::is_motions_cli_executable(workbench_bin);
    let serve_prefix = if is_cli { "serve " } else { "" };
    let no_auto_path_flag = if is_cli { " --no-auto-path" } else { "" };

    match os {
        TargetOs::Linux => format!(
            "[Unit]\n\
             Description=motions-lab Local Engine & MCP Server\n\
             After=default.target\n\
             \n\
             [Service]\n\
             Type=simple\n\
             ExecStart={} {serve_prefix}--host 127.0.0.1 --port {port} --port-fallback --repo-root {} --data-dir {} --ui-dir {} --bundle-dir {}{no_auto_path_flag}\n\
             Restart=on-failure\n\
             RestartSec=3\n\
             \n\
             [Install]\n\
             WantedBy=default.target\n",
            systemd_quote(&bin_str),
            systemd_quote(&repo_str),
            systemd_quote(&data_str),
            systemd_quote(&ui_str),
            systemd_quote(&bundle_str),
        ),
        TargetOs::MacOs => {
            let serve_xml = if is_cli {
                "                 <string>serve</string>\n"
            } else {
                ""
            };
            let no_auto_path_xml = if is_cli {
                "                 <string>--no-auto-path</string>\n"
            } else {
                ""
            };
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                 <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
                 <plist version=\"1.0\">\n\
                 <dict>\n\
                   <key>Label</key>\n\
                   <string>{APP_IDENTIFIER}</string>\n\
                   <key>ProgramArguments</key>\n\
                   <array>\n\
                     <string>{}</string>\n\
                 {serve_xml}\
                     <string>--host</string>\n\
                     <string>127.0.0.1</string>\n\
                     <string>--port</string>\n\
                     <string>{port}</string>\n\
                     <string>--port-fallback</string>\n\
                     <string>--repo-root</string>\n\
                     <string>{}</string>\n\
                     <string>--data-dir</string>\n\
                     <string>{}</string>\n\
                     <string>--ui-dir</string>\n\
                     <string>{}</string>\n\
                     <string>--bundle-dir</string>\n\
                     <string>{}</string>\n\
                 {no_auto_path_xml}\
                   </array>\n\
                   <key>RunAtLoad</key>\n\
                   <true/>\n\
                   <key>KeepAlive</key>\n\
                   <true/>\n\
                   <key>StandardOutPath</key>\n\
                   <string>{}</string>\n\
                   <key>StandardErrorPath</key>\n\
                   <string>{}</string>\n\
                 </dict>\n\
                 </plist>\n",
                xml_escape(&bin_str),
                xml_escape(&repo_str),
                xml_escape(&data_str),
                xml_escape(&ui_str),
                xml_escape(&bundle_str),
                xml_escape(&log_str),
                xml_escape(&log_str),
            )
        }
        TargetOs::Windows => format!(
            "' Auto-starts motions local server hidden at Windows login (zero console window)\r\n\
             Set shell = CreateObject(\"WScript.Shell\")\r\n\
             cmd = {} & \" {serve_prefix}--host 127.0.0.1 --port {port} --port-fallback --repo-root \" & {} & \" --data-dir \" & {} & \" --ui-dir \" & {} & \" --bundle-dir \" & {} & \"{no_auto_path_flag}\"\r\n\
             shell.Run cmd, 0, False\r\n",
            vbs_string_literal_arg(&bin_str),
            vbs_string_literal_arg(&repo_str),
            vbs_string_literal_arg(&data_str),
            vbs_string_literal_arg(&ui_str),
            vbs_string_literal_arg(&bundle_str),
        ),
    }
}

/// Checks whether the login auto-start service is installed and whether the server is live.
pub fn service_status(env: &PlatformEnv, opts: &ServiceOptions) -> ServiceStatus {
    let file = service_file_path(env);
    let installed = file.is_file();
    let bin = find_workbench_binary(opts.workbench_bin.as_deref());
    let data_dir_path = bin.as_deref().map(|b| {
        let cfg = AutostartConfig {
            workbench_bin: Some(b.to_path_buf()),
            repo_root: opts.repo_root.clone(),
            data_dir: opts.data_dir.clone(),
            ..AutostartConfig::default()
        };
        resolve_launch_paths(b, &cfg).data_dir
    });
    let (server_url, running) = if let Some((rec, _)) =
        crate::autostart::discover_running_server(data_dir_path.as_deref().or(opts.data_dir.as_deref()))
    {
        (rec.url, true)
    } else {
        let url = format!("http://127.0.0.1:{}", opts.port);
        let ok = is_workbench_healthy(&url);
        (url, ok)
    };
    let data_dir = data_dir_path.map(|p| p.display().to_string());
    let note = if installed && running {
        Some("Background auto-start is enabled and server is reachable.".to_string())
    } else if installed {
        Some("Auto-start service file is installed; the local server and HTTP /mcp endpoint will start on login.".to_string())
    } else {
        Some("Login auto-start is off. Keep motions-lab open while AI agents use HTTP /mcp, or enable this to keep it running in the background.".to_string())
    };
    ServiceStatus {
        os: format!("{:?}", env.os).to_ascii_lowercase(),
        mechanism: service_mechanism(env.os).to_string(),
        service_file: file.display().to_string(),
        installed,
        server_url,
        running,
        workbench_bin: bin.map(|p| p.display().to_string()),
        data_dir,
        note,
    }
}

/// Installs and activates the OS login auto-start service for `motions-workbench`.
pub fn install_service(env: &PlatformEnv, opts: &ServiceOptions) -> Result<ServiceActionResult> {
    let bin = find_workbench_binary(opts.workbench_bin.as_deref()).ok_or_else(|| {
        anyhow::anyhow!(
            "could not find `motions` (or legacy `motions-workbench`) on PATH (pass --workbench-bin)"
        )
    })?;
    let cfg = AutostartConfig {
        workbench_bin: Some(bin.clone()),
        repo_root: opts.repo_root.clone(),
        data_dir: opts.data_dir.clone(),
        ..AutostartConfig::default()
    };
    let paths = resolve_launch_paths(&bin, &cfg);
    let content = render_service_file(env.os, &bin, &paths, opts.port);
    let file = service_file_path(env);
    let server_url = format!("http://127.0.0.1:{}", opts.port);

    if opts.dry_run {
        return Ok(ServiceActionResult {
            action: "install".to_string(),
            os: format!("{:?}", env.os).to_ascii_lowercase(),
            mechanism: service_mechanism(env.os).to_string(),
            service_file: file.display().to_string(),
            installed: file.is_file(),
            dry_run: true,
            server_url: server_url.clone(),
            running: is_workbench_healthy(&server_url),
            file_preview: Some(content),
            activation_note: Some("Dry run — no files written.".to_string()),
        });
    }

    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let _ = fs::create_dir_all(&paths.data_dir);
    let _ = fs::create_dir_all(&paths.bundle_dir);
    fs::write(&file, &content)
        .with_context(|| format!("failed to write service file {}", file.display()))?;

    let activation_note = if opts.apply_os_commands {
        activate_os_service(env.os, &file)
    } else {
        Some("Service file written (OS service activation skipped).".to_string())
    };

    Ok(ServiceActionResult {
        action: "install".to_string(),
        os: format!("{:?}", env.os).to_ascii_lowercase(),
        mechanism: service_mechanism(env.os).to_string(),
        service_file: file.display().to_string(),
        installed: true,
        dry_run: false,
        server_url: server_url.clone(),
        running: is_workbench_healthy(&server_url),
        file_preview: None,
        activation_note,
    })
}

/// Disables and removes the OS login auto-start service.
pub fn uninstall_service(env: &PlatformEnv, opts: &ServiceOptions) -> Result<ServiceActionResult> {
    let file = service_file_path(env);
    let server_url = format!("http://127.0.0.1:{}", opts.port);

    if opts.dry_run {
        return Ok(ServiceActionResult {
            action: "uninstall".to_string(),
            os: format!("{:?}", env.os).to_ascii_lowercase(),
            mechanism: service_mechanism(env.os).to_string(),
            service_file: file.display().to_string(),
            installed: file.is_file(),
            dry_run: true,
            server_url: server_url.clone(),
            running: is_workbench_healthy(&server_url),
            file_preview: None,
            activation_note: Some("Dry run — no files removed.".to_string()),
        });
    }

    let activation_note = if opts.apply_os_commands {
        deactivate_os_service(env.os, &file)
    } else {
        None
    };

    if file.is_file() {
        fs::remove_file(&file)
            .with_context(|| format!("failed to remove {}", file.display()))?;
    }

    Ok(ServiceActionResult {
        action: "uninstall".to_string(),
        os: format!("{:?}", env.os).to_ascii_lowercase(),
        mechanism: service_mechanism(env.os).to_string(),
        service_file: file.display().to_string(),
        installed: false,
        dry_run: false,
        server_url: server_url.clone(),
        running: is_workbench_healthy(&server_url),
        file_preview: None,
        activation_note: activation_note.or_else(|| Some("Auto-start service removed.".to_string())),
    })
}

fn activate_os_service(os: TargetOs, service_file: &Path) -> Option<String> {
    match os {
        TargetOs::Linux => {
            let reload = Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .output();
            match reload {
                Ok(out) if out.status.success() => {
                    let enable = Command::new("systemctl")
                        .args(["--user", "enable", "--now", "motions-lab.service"])
                        .output();
                    match enable {
                        Ok(o) if o.status.success() => {
                            Some("Enabled and started systemd user service.".to_string())
                        }
                        Ok(o) => Some(format!(
                            "Unit file saved, but `systemctl --user enable --now` returned {}: {}",
                            o.status,
                            String::from_utf8_lossy(&o.stderr).trim()
                        )),
                        Err(e) => Some(format!("Unit file saved, systemctl unavailable: {e}")),
                    }
                }
                Ok(out) => Some(format!(
                    "Unit file saved, but systemd user bus is unavailable ({}); it will activate in a systemd login session.",
                    String::from_utf8_lossy(&out.stderr).trim()
                )),
                Err(_) => Some(
                    "Unit file saved (`systemctl` not found in this shell).".to_string(),
                ),
            }
        }
        TargetOs::MacOs => {
            let _ = Command::new("launchctl")
                .arg("unload")
                .arg(service_file)
                .output();
            match Command::new("launchctl")
                .args(["load", "-w"])
                .arg(service_file)
                .output()
            {
                Ok(o) if o.status.success() => {
                    Some("Loaded macOS LaunchAgent (`launchctl load -w`).".to_string())
                }
                Ok(o) => Some(format!(
                    "LaunchAgent plist saved, but `launchctl load` returned {}: {}",
                    o.status,
                    String::from_utf8_lossy(&o.stderr).trim()
                )),
                Err(e) => Some(format!("LaunchAgent plist saved (`launchctl` error: {e}).")),
            }
        }
        TargetOs::Windows => Some(
            "Startup launcher saved to Windows Startup folder (runs hidden on login).".to_string(),
        ),
    }
}

fn deactivate_os_service(os: TargetOs, service_file: &Path) -> Option<String> {
    match os {
        TargetOs::Linux => {
            let _ = Command::new("systemctl")
                .args(["--user", "disable", "--now", "motions-lab.service"])
                .output();
            let _ = Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .output();
            Some("Disabled systemd user service and removed unit file.".to_string())
        }
        TargetOs::MacOs => {
            let _ = Command::new("launchctl")
                .args(["unload", "-w"])
                .arg(service_file)
                .output();
            Some("Unloaded macOS LaunchAgent and removed plist.".to_string())
        }
        TargetOs::Windows => Some("Removed Windows Startup launcher.".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_env(tag: &str, os: TargetOs) -> (PathBuf, PlatformEnv) {
        let base = std::env::temp_dir().join(format!(
            "motions_service_{}_{}_{}",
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
    fn renders_and_installs_service_files_for_all_three_operating_systems() {
        for os in [TargetOs::Linux, TargetOs::MacOs, TargetOs::Windows] {
            let (base, env) = fake_env("render", os);
            let fake_bin = base.join("motions-workbench");
            fs::write(&fake_bin, "").unwrap();
            let repo = base.join("repo");
            fs::create_dir_all(repo.join("ui")).unwrap();

            let opts = ServiceOptions {
                port: 8765,
                workbench_bin: Some(fake_bin.clone()),
                repo_root: Some(repo.clone()),
                data_dir: Some(base.join("data")),
                dry_run: false,
                apply_os_commands: false,
            };

            let res = install_service(&env, &opts).expect("install service");
            assert!(res.installed);
            let file = PathBuf::from(&res.service_file);
            assert!(file.is_file());
            let body = fs::read_to_string(&file).unwrap();
            assert!(body.contains("8765"));
            match os {
                TargetOs::Linux => {
                    assert!(body.contains("[Service]"));
                    assert!(body.contains("ExecStart="));
                }
                TargetOs::MacOs => {
                    assert!(body.contains("<plist version=\"1.0\">"));
                    assert!(body.contains(APP_IDENTIFIER));
                }
                TargetOs::Windows => {
                    assert!(body.contains("WScript.Shell"));
                    assert!(body.contains("shell.Run cmd, 0, False"));
                }
            }

            let un = uninstall_service(&env, &opts).expect("uninstall service");
            assert!(!un.installed);
            assert!(!file.exists());

            // Unified `motions` CLI renders `serve` + `--no-auto-path` across all 3 OSes.
            let cli_bin = base.join(if os == TargetOs::Windows { "motions.exe" } else { "motions" });
            fs::write(&cli_bin, "").unwrap();
            let cli_rendered = render_service_file(
                os,
                &cli_bin,
                &LaunchPaths {
                    repo_root: repo.clone(),
                    ui_dir: repo.join("ui"),
                    data_dir: base.join("data"),
                    bundle_dir: base.join("data").join("bundle"),
                },
                9000,
            );
            assert!(cli_rendered.contains("serve"), "expected serve in {os:?}:\n{cli_rendered}");
            assert!(cli_rendered.contains("--no-auto-path"), "expected --no-auto-path in {os:?}:\n{cli_rendered}");
            assert!(!body.contains("--no-auto-path"), "legacy motions-workbench should not include --no-auto-path");

            let _ = fs::remove_dir_all(base);
        }
    }
}
