//! Cross-platform automatic `PATH` registration for the `motions` CLI.
//!
//! Ensures the `motions` command works from any terminal without administrator
//! privileges by linking (Unix) or copying (Windows / ephemeral AppImage mounts)
//! the CLI binary into a standard per-user bin directory and adding that
//! directory to the user's shell profile or Windows User `PATH`.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::mcp_install::{PlatformEnv, TargetOs};

const MARKER_BEGIN: &str = "# >>> motions CLI >>>";
const MARKER_END: &str = "# <<< motions CLI <<<";
pub const ORIGIN_FILE_NAME: &str = "motions-origin.txt";

/// Injectable environment snapshot (enables deterministic Linux/macOS/Windows unit tests).
#[derive(Debug, Clone)]
pub struct PathEnv {
    pub platform: PlatformEnv,
    pub local_appdata_dir: Option<PathBuf>,
    pub path_var: Option<OsString>,
    pub shell: Option<String>,
    pub appimage_env: Option<String>,
    pub no_auto_path: bool,
}

impl PathEnv {
    pub fn current() -> Self {
        let platform = PlatformEnv::current();
        let local_appdata_dir = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        let path_var = std::env::var_os("PATH");
        let shell = std::env::var("SHELL").ok().filter(|s| !s.trim().is_empty());
        let appimage_env = std::env::var("APPIMAGE")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let no_auto_path = std::env::var("MOTIONS_NO_AUTO_PATH")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        Self {
            platform,
            local_appdata_dir,
            path_var,
            shell,
            appimage_env,
            no_auto_path,
        }
    }
}

/// Live status of the `motions` CLI on `PATH`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathStatus {
    pub os: TargetOs,
    pub managed_bin_dir: String,
    pub managed_target: String,
    pub managed_installed: bool,
    pub managed_is_symlink: bool,
    pub managed_points_to: Option<String>,
    pub in_current_path: bool,
    pub on_path: bool,
    pub cli_available: bool,
    pub resolved_on_path: Option<String>,
    pub profile_configured: bool,
    pub profile_paths: Vec<String>,
    pub auto_path_disabled: bool,
}

/// Result of installing or uninstalling `motions` from `PATH`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathActionResult {
    pub action: String,
    pub os: TargetOs,
    pub changed: bool,
    pub dry_run: bool,
    pub auto_mode: bool,
    pub method: String,
    pub source_bin: Option<String>,
    pub managed_bin_dir: String,
    pub managed_target: String,
    pub on_path: bool,
    pub in_current_path: bool,
    pub updated_profiles: Vec<String>,
    pub restart_shell_required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Options controlling `PATH` installation.
#[derive(Debug, Clone, Default)]
pub struct PathOptions {
    pub source_bin: Option<PathBuf>,
    pub auto_mode: bool,
    pub force: bool,
    pub dry_run: bool,
    /// When `false` (used in unit tests), skips calling external OS tools such as PowerShell.
    pub apply_os_commands: bool,
}

impl PathOptions {
    pub fn interactive() -> Self {
        Self {
            apply_os_commands: true,
            ..Self::default()
        }
    }

    pub fn auto(source_bin: Option<PathBuf>) -> Self {
        Self {
            source_bin,
            auto_mode: true,
            force: false,
            dry_run: false,
            apply_os_commands: true,
        }
    }
}

pub fn cli_exe_name(os: TargetOs) -> &'static str {
    if os == TargetOs::Windows {
        "motions.exe"
    } else {
        "motions"
    }
}

/// Returns the per-user directory managed for `motions` CLI.
pub fn managed_bin_dir(env: &PathEnv) -> PathBuf {
    match env.platform.os {
        TargetOs::Windows => env
            .local_appdata_dir
            .clone()
            .unwrap_or_else(|| env.platform.home_dir.join("AppData").join("Local"))
            .join("motions")
            .join("bin"),
        TargetOs::Linux | TargetOs::MacOs => env.platform.home_dir.join(".local").join("bin"),
    }
}

/// Returns the full path of the managed `motions` binary (`~/.local/bin/motions` or `%LOCALAPPDATA%\motions\bin\motions.exe`).
pub fn managed_bin_path(env: &PathEnv) -> PathBuf {
    managed_bin_dir(env).join(cli_exe_name(env.platform.os))
}

/// Returns `true` if `path` looks like a real `motions` CLI executable and not a test/workbench/infer binary.
pub fn is_valid_motions_cli_binary(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    if path
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        == Some("deps")
    {
        return false;
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower == "motions" || lower == "motions.exe" {
        return true;
    }
    let is_windows_exe = cfg!(windows);
    lower.starts_with("motions-")
        && !lower.starts_with("motions-workbench")
        && !lower.starts_with("motions-infer")
        && !lower.starts_with("motions-desktop")
        && !lower.starts_with("motions-lab")
        && (!is_windows_exe || lower.ends_with(".exe"))
}

/// Locates the `motions` CLI binary at or beside the current executable.
pub fn find_motions_binary_near_current_exe() -> Option<PathBuf> {
    let current = std::env::current_exe().ok()?;
    let canonical = fs::canonicalize(&current).unwrap_or_else(|_| current.clone());
    if is_valid_motions_cli_binary(&canonical) {
        return Some(canonical);
    }
    if is_valid_motions_cli_binary(&current) {
        return Some(current);
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = current.parent() {
        search_dirs.push(dir.to_path_buf());
    }
    if let Some(dir) = canonical.parent()
        && !search_dirs.iter().any(|d| d == dir)
    {
        search_dirs.push(dir.to_path_buf());
    }

    let plain_name = if cfg!(windows) {
        "motions.exe"
    } else {
        "motions"
    };
    for dir in search_dirs {
        let plain = dir.join(plain_name);
        if is_valid_motions_cli_binary(&plain) {
            return Some(fs::canonicalize(&plain).unwrap_or(plain));
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let candidate = entry.path();
                if is_valid_motions_cli_binary(&candidate) {
                    return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
                }
            }
        }
    }
    None
}

/// Locates an installed standalone `motions` CLI binary anywhere on the machine
/// (beside the current executable, on `PATH`, or in the managed per-user bin dir).
pub fn find_installed_motions_cli_binary(env: &PathEnv) -> Option<PathBuf> {
    if let Some(near) = find_motions_binary_near_current_exe() {
        return Some(near);
    }
    if let Some(on_path) = find_motions_on_path(env)
        && is_valid_motions_cli_binary(&on_path)
    {
        return Some(on_path);
    }
    let managed = managed_bin_path(env);
    if is_valid_motions_cli_binary(&managed) {
        return Some(managed);
    }
    None
}

fn split_path_entries(env: &PathEnv) -> Vec<PathBuf> {
    let Some(raw) = env.path_var.as_deref() else {
        return Vec::new();
    };
    let s = raw.to_string_lossy();
    let sep = if env.platform.os == TargetOs::Windows {
        ';'
    } else {
        ':'
    };
    s.split(sep)
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(PathBuf::from)
        .collect()
}

fn normalize_dir_for_cmp(os: TargetOs, path: &Path) -> String {
    let mut s = path.to_string_lossy().replace('\\', "/");
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    if os == TargetOs::Windows {
        s.make_ascii_lowercase();
    }
    s
}

/// Returns `true` when `dir` is already present in `env.path_var`.
pub fn is_dir_in_path(env: &PathEnv, dir: &Path) -> bool {
    let needle = normalize_dir_for_cmp(env.platform.os, dir);
    let canon_needle = fs::canonicalize(dir)
        .ok()
        .map(|p| normalize_dir_for_cmp(env.platform.os, &p));

    split_path_entries(env).into_iter().any(|entry| {
        let norm = normalize_dir_for_cmp(env.platform.os, &entry);
        if norm == needle {
            return true;
        }
        if let Some(ref cn) = canon_needle
            && let Ok(ce) = fs::canonicalize(&entry)
            && normalize_dir_for_cmp(env.platform.os, &ce) == *cn
        {
            return true;
        }
        false
    })
}

/// Returns the first non-dangling `motions` executable found in `env.path_var`.
pub fn find_motions_on_path(env: &PathEnv) -> Option<PathBuf> {
    let exe_name = cli_exe_name(env.platform.os);
    for dir in split_path_entries(env) {
        let candidate = dir.join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn is_fish_profile(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()) == Some("config.fish")
}

fn profile_snippet(is_fish: bool) -> String {
    if is_fish {
        format!("{MARKER_BEGIN}\nfish_add_path -g \"$HOME/.local/bin\"\n{MARKER_END}\n")
    } else {
        format!(
            "{MARKER_BEGIN}\ncase \":$PATH:\" in\n  *\":$HOME/.local/bin:\"*) ;;\n  *) export PATH=\"$HOME/.local/bin:$PATH\" ;;\nesac\n{MARKER_END}\n"
        )
    }
}

fn all_known_unix_profiles(env: &PathEnv) -> Vec<PathBuf> {
    let home = &env.platform.home_dir;
    let xdg = env
        .platform
        .xdg_config_home
        .clone()
        .unwrap_or_else(|| home.join(".config"));
    vec![
        home.join(".zshrc"),
        home.join(".bashrc"),
        home.join(".bash_profile"),
        home.join(".profile"),
        xdg.join("fish").join("config.fish"),
    ]
}

fn target_unix_profiles(env: &PathEnv) -> Vec<PathBuf> {
    let home = &env.platform.home_dir;
    let xdg = env
        .platform
        .xdg_config_home
        .clone()
        .unwrap_or_else(|| home.join(".config"));
    let shell_name = env
        .shell
        .as_deref()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut targets: Vec<PathBuf> = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.iter().any(|existing| existing == &p) {
            list.push(p);
        }
    };

    let zshrc = home.join(".zshrc");
    let bashrc = home.join(".bashrc");
    let bash_profile = home.join(".bash_profile");
    let profile = home.join(".profile");
    let fish_cfg = xdg.join("fish").join("config.fish");

    if shell_name == "zsh" || env.platform.os == TargetOs::MacOs || zshrc.exists() {
        push_unique(&mut targets, zshrc);
    }
    if shell_name == "bash" || env.platform.os == TargetOs::Linux || bashrc.exists() {
        push_unique(&mut targets, bashrc);
    }
    if env.platform.os == TargetOs::MacOs && bash_profile.exists() {
        push_unique(&mut targets, bash_profile);
    }
    if profile.exists() || targets.is_empty() {
        push_unique(&mut targets, profile);
    }
    if shell_name == "fish" || fish_cfg.exists() {
        push_unique(&mut targets, fish_cfg);
    }
    targets
}

fn has_marker_block(content: &str) -> bool {
    content.contains(MARKER_BEGIN) && content.contains(MARKER_END)
}

fn strip_marker_block(content: &str) -> (String, bool) {
    let Some(start) = content.find(MARKER_BEGIN) else {
        return (content.to_string(), false);
    };
    let after_start = &content[start..];
    let Some(rel_end) = after_start.find(MARKER_END) else {
        return (content.to_string(), false);
    };
    let mut end = start + rel_end + MARKER_END.len();
    if content[end..].starts_with("\r\n") {
        end += 2;
    } else if content[end..].starts_with('\n') {
        end += 1;
    }
    let mut prefix = content[..start].to_string();
    let suffix = &content[end..];
    if prefix.ends_with("\n\n") && (suffix.is_empty() || suffix.starts_with('\n')) {
        prefix.pop();
    } else if prefix.ends_with('\n') && suffix.is_empty() {
        // Keep clean trailing newline if prefix already had prior content.
    }
    let mut out = format!("{prefix}{suffix}");
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    (out, true)
}

fn upsert_profile_block(path: &Path, snippet: &str, dry_run: bool) -> Result<bool> {
    let existing = if path.is_file() {
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?
    } else {
        String::new()
    };
    if existing.contains(snippet.trim_end()) {
        return Ok(false);
    }
    let base = if has_marker_block(&existing) {
        strip_marker_block(&existing).0
    } else {
        existing
    };
    let mut updated = base;
    if !updated.is_empty() && !updated.ends_with('\n') {
        updated.push('\n');
    }
    if !updated.is_empty() && !updated.ends_with("\n\n") {
        updated.push('\n');
    }
    updated.push_str(snippet);
    if dry_run {
        return Ok(true);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    fs::write(path, updated).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(true)
}

fn is_ephemeral_source(env: &PathEnv, source: &Path) -> bool {
    let s = source.to_string_lossy();
    if s.starts_with("/tmp/.mount_") {
        return true;
    }
    if env.appimage_env.is_some() && s.starts_with("/tmp/") {
        return true;
    }
    false
}

fn set_executable_if_unix(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn remove_path_if_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_dir() {
                bail!("refusing to remove directory at {}", path.display());
            }
            fs::remove_file(path)
                .with_context(|| format!("failed to remove {}", path.display()))?;
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err).with_context(|| format!("failed to inspect {}", path.display())),
    }
}

fn same_canonical_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn install_binary_into_managed_dir(
    env: &PathEnv,
    source_bin: &Path,
    bin_dir: &Path,
    target_bin: &Path,
    dry_run: bool,
) -> Result<(bool, String)> {
    if same_canonical_path(source_bin, target_bin) {
        return Ok((false, "already_in_managed_dir".to_string()));
    }

    // Check if an existing symlink already points directly to source_bin.
    if let Ok(meta) = fs::symlink_metadata(target_bin)
        && meta.file_type().is_symlink()
        && let Ok(dest) = fs::read_link(target_bin)
        && (dest == source_bin || same_canonical_path(&dest, source_bin))
    {
        return Ok((false, "symlink".to_string()));
    }

    if !dry_run {
        fs::create_dir_all(bin_dir)
            .with_context(|| format!("failed to create {}", bin_dir.display()))?;
        let _ = remove_path_if_exists(target_bin)?;
    }

    match env.platform.os {
        TargetOs::Windows => {
            if !dry_run {
                fs::copy(source_bin, target_bin).with_context(|| {
                    format!(
                        "failed to copy {} to {}",
                        source_bin.display(),
                        target_bin.display()
                    )
                })?;
                if let Some(parent) = source_bin.parent()
                    && !same_canonical_path(parent, bin_dir)
                {
                    let origin_path = bin_dir.join(ORIGIN_FILE_NAME);
                    let _ = fs::write(&origin_path, parent.display().to_string());
                    // Copy non-zero companion runtime DLLs (e.g. ONNX Runtime) so the
                    // installed Windows CLI remains self-contained.
                    if let Ok(entries) = fs::read_dir(parent) {
                        for entry in entries.flatten() {
                            let p = entry.path();
                            if p.is_file()
                                && p.extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
                                && entry.metadata().is_ok_and(|m| m.len() > 0)
                                && let Some(name) = p.file_name()
                            {
                                let _ = fs::copy(&p, bin_dir.join(name));
                            }
                        }
                    }
                    let data_bin_dir = crate::autostart::default_user_data_dir().join("bin");
                    for media_tool in ["ffmpeg.exe", "ffprobe.exe"] {
                        let src = parent.join(media_tool);
                        if src.is_file() {
                            let _ = fs::create_dir_all(&data_bin_dir);
                            let _ = fs::copy(&src, data_bin_dir.join(media_tool));
                        }
                    }
                }
            }
            Ok((true, "copy".to_string()))
        }
        TargetOs::Linux | TargetOs::MacOs => {
            if is_ephemeral_source(env, source_bin) {
                if !dry_run {
                    fs::copy(source_bin, target_bin).with_context(|| {
                        format!(
                            "failed to copy {} to {}",
                            source_bin.display(),
                            target_bin.display()
                        )
                    })?;
                    set_executable_if_unix(target_bin);
                    if let Some(parent) = source_bin.parent()
                        && !same_canonical_path(parent, bin_dir)
                    {
                        let origin_path = bin_dir.join(ORIGIN_FILE_NAME);
                        let _ = fs::write(&origin_path, parent.display().to_string());
                    }
                }
                return Ok((true, "copy".to_string()));
            }
            if dry_run {
                return Ok((true, "symlink".to_string()));
            }
            #[cfg(unix)]
            {
                match std::os::unix::fs::symlink(source_bin, target_bin) {
                    Ok(()) => Ok((true, "symlink".to_string())),
                    Err(_) => {
                        fs::copy(source_bin, target_bin).with_context(|| {
                            format!(
                                "failed to copy {} to {}",
                                source_bin.display(),
                                target_bin.display()
                            )
                        })?;
                        set_executable_if_unix(target_bin);
                        Ok((true, "copy".to_string()))
                    }
                }
            }
            #[cfg(not(unix))]
            {
                fs::copy(source_bin, target_bin).with_context(|| {
                    format!(
                        "failed to copy {} to {}",
                        source_bin.display(),
                        target_bin.display()
                    )
                })?;
                Ok((true, "copy".to_string()))
            }
        }
    }
}

#[cfg_attr(not(windows), allow(unused_variables))]
fn update_windows_user_path(bin_dir: &Path, add: bool, apply_os_commands: bool) -> Result<bool> {
    #[cfg(not(windows))]
    {
        Ok(!apply_os_commands)
    }
    #[cfg(windows)]
    {
        if !apply_os_commands {
            return Ok(true);
        }
        use std::os::windows::process::CommandExt;
        use std::process::Command;

        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let dir_escaped = bin_dir.display().to_string().replace('\'', "''");
        let script = if add {
            format!(
                "$dir = '{dir_escaped}'; \
                 $curr = [Environment]::GetEnvironmentVariable('Path', 'User'); \
                 if ([string]::IsNullOrEmpty($curr)) {{ $parts = @() }} else {{ $parts = $curr -split ';' | Where-Object {{ $_ -ne '' }} }}; \
                 $norm = $dir.TrimEnd('\\').ToLowerInvariant(); \
                 $exists = $false; \
                 foreach ($p in $parts) {{ if ($p.TrimEnd('\\').ToLowerInvariant() -eq $norm) {{ $exists = $true }} }}; \
                 if (-not $exists) {{ \
                   $newPath = (($parts + $dir) -join ';'); \
                   [Environment]::SetEnvironmentVariable('Path', $newPath, 'User'); \
                   Write-Output 'CHANGED' \
                 }} else {{ Write-Output 'UNCHANGED' }}"
            )
        } else {
            format!(
                "$dir = '{dir_escaped}'; \
                 $curr = [Environment]::GetEnvironmentVariable('Path', 'User'); \
                 if ([string]::IsNullOrEmpty($curr)) {{ Write-Output 'UNCHANGED'; exit 0 }}; \
                 $parts = $curr -split ';' | Where-Object {{ $_ -ne '' }}; \
                 $norm = $dir.TrimEnd('\\').ToLowerInvariant(); \
                 $kept = @($parts | Where-Object {{ $_.TrimEnd('\\').ToLowerInvariant() -ne $norm }}); \
                 if ($kept.Count -ne $parts.Count) {{ \
                   [Environment]::SetEnvironmentVariable('Path', ($kept -join ';'), 'User'); \
                   Write-Output 'CHANGED' \
                 }} else {{ Write-Output 'UNCHANGED' }}"
            )
        };
        let output = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &script,
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .context("failed to run powershell.exe to update User PATH")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("failed to update Windows User PATH: {}", stderr.trim());
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(stdout.contains("CHANGED"))
    }
}

/// Inspects whether `motions` CLI is installed and available on `PATH`.
pub fn path_status(env: &PathEnv, explicit_source: Option<&Path>) -> PathStatus {
    let bin_dir = managed_bin_dir(env);
    let target = managed_bin_path(env);
    let meta = fs::symlink_metadata(&target).ok();
    let managed_is_symlink = meta.as_ref().is_some_and(|m| m.file_type().is_symlink());
    let managed_installed = target.is_file();
    let managed_points_to = if managed_is_symlink {
        fs::read_link(&target).ok().map(|p| p.display().to_string())
    } else {
        None
    };
    let in_current_path = is_dir_in_path(env, &bin_dir);
    let resolved_on_path = find_motions_on_path(env).map(|p| p.display().to_string());
    let on_path = resolved_on_path.is_some();
    let cli_available =
        on_path || managed_installed || explicit_source.is_some_and(is_valid_motions_cli_binary);

    let mut profile_paths = Vec::new();
    let mut profile_configured = false;
    if env.platform.os != TargetOs::Windows {
        for p in all_known_unix_profiles(env) {
            if p.is_file()
                && let Ok(text) = fs::read_to_string(&p)
                && has_marker_block(&text)
            {
                profile_configured = true;
                profile_paths.push(p.display().to_string());
            }
        }
    }

    PathStatus {
        os: env.platform.os,
        managed_bin_dir: bin_dir.display().to_string(),
        managed_target: target.display().to_string(),
        managed_installed,
        managed_is_symlink,
        managed_points_to,
        in_current_path,
        on_path,
        cli_available,
        resolved_on_path,
        profile_configured,
        profile_paths,
        auto_path_disabled: env.no_auto_path,
    }
}

/// Installs `motions` into the managed per-user bin directory and ensures it is on `PATH`.
pub fn install_to_path(env: &PathEnv, opts: &PathOptions) -> Result<PathActionResult> {
    let bin_dir = managed_bin_dir(env);
    let target_bin = managed_bin_path(env);
    let in_current_path = is_dir_in_path(env, &bin_dir);

    if opts.auto_mode && env.no_auto_path {
        let on_path = find_motions_on_path(env).is_some();
        return Ok(PathActionResult {
            action: "install".to_string(),
            os: env.platform.os,
            changed: false,
            dry_run: opts.dry_run,
            auto_mode: true,
            method: "disabled_by_env".to_string(),
            source_bin: None,
            managed_bin_dir: bin_dir.display().to_string(),
            managed_target: target_bin.display().to_string(),
            on_path,
            in_current_path,
            updated_profiles: Vec::new(),
            restart_shell_required: false,
            note: Some("Auto PATH setup skipped because MOTIONS_NO_AUTO_PATH is set.".to_string()),
        });
    }

    if opts.auto_mode
        && !opts.force
        && let Some(found) = find_motions_on_path(env)
    {
        return Ok(PathActionResult {
            action: "install".to_string(),
            os: env.platform.os,
            changed: false,
            dry_run: opts.dry_run,
            auto_mode: true,
            method: "already_on_path".to_string(),
            source_bin: Some(found.display().to_string()),
            managed_bin_dir: bin_dir.display().to_string(),
            managed_target: target_bin.display().to_string(),
            on_path: true,
            in_current_path,
            updated_profiles: Vec::new(),
            restart_shell_required: false,
            note: None,
        });
    }

    let source_bin = match opts.source_bin.clone() {
        Some(path) => {
            if !path.is_file() {
                bail!("motions binary not found at {}", path.display());
            }
            fs::canonicalize(&path).unwrap_or(path)
        }
        None => match find_motions_binary_near_current_exe() {
            Some(path) => path,
            None => {
                if opts.auto_mode {
                    let on_path = find_motions_on_path(env).is_some();
                    return Ok(PathActionResult {
                        action: "install".to_string(),
                        os: env.platform.os,
                        changed: false,
                        dry_run: opts.dry_run,
                        auto_mode: true,
                        method: "no_cli_binary_found".to_string(),
                        source_bin: None,
                        managed_bin_dir: bin_dir.display().to_string(),
                        managed_target: target_bin.display().to_string(),
                        on_path,
                        in_current_path,
                        updated_profiles: Vec::new(),
                        restart_shell_required: false,
                        note: None,
                    });
                }
                bail!("could not locate the motions CLI binary; pass --bin <path>");
            }
        },
    };

    let (bin_changed, method) =
        install_binary_into_managed_dir(env, &source_bin, &bin_dir, &target_bin, opts.dry_run)?;

    let mut updated_profiles = Vec::new();
    let mut profile_changed = false;
    if !in_current_path || opts.force {
        match env.platform.os {
            TargetOs::Windows => {
                let changed = if opts.dry_run {
                    !in_current_path
                } else {
                    update_windows_user_path(&bin_dir, true, opts.apply_os_commands)?
                };
                if changed {
                    profile_changed = true;
                    updated_profiles.push("HKCU\\Environment\\Path".to_string());
                }
            }
            TargetOs::Linux | TargetOs::MacOs => {
                for profile in target_unix_profiles(env) {
                    let snippet = profile_snippet(is_fish_profile(&profile));
                    if upsert_profile_block(&profile, &snippet, opts.dry_run)? {
                        profile_changed = true;
                        updated_profiles.push(profile.display().to_string());
                    }
                }
            }
        }
    }

    let changed = bin_changed || profile_changed;
    let on_path = in_current_path || find_motions_on_path(env).is_some();
    let restart_shell_required = !in_current_path;
    let note = if opts.dry_run {
        Some("Dry run: no files or PATH entries were modified.".to_string())
    } else if restart_shell_required && profile_changed {
        Some("Added motions to PATH. Open a new terminal window to use `motions` everywhere.".to_string())
    } else if on_path {
        Some("motions CLI is ready on your PATH.".to_string())
    } else {
        None
    };

    Ok(PathActionResult {
        action: "install".to_string(),
        os: env.platform.os,
        changed,
        dry_run: opts.dry_run,
        auto_mode: opts.auto_mode,
        method,
        source_bin: Some(source_bin.display().to_string()),
        managed_bin_dir: bin_dir.display().to_string(),
        managed_target: target_bin.display().to_string(),
        on_path,
        in_current_path,
        updated_profiles,
        restart_shell_required,
        note,
    })
}

/// Removes the managed `motions` CLI symlink/copy and any marker block added to shell profiles or User `PATH`.
pub fn uninstall_from_path(
    env: &PathEnv,
    dry_run: bool,
    apply_os_commands: bool,
) -> Result<PathActionResult> {
    let bin_dir = managed_bin_dir(env);
    let target_bin = managed_bin_path(env);
    let origin_file = bin_dir.join(ORIGIN_FILE_NAME);

    let bin_removed = if dry_run {
        fs::symlink_metadata(&target_bin).is_ok()
    } else {
        remove_path_if_exists(&target_bin)?
    };
    if !dry_run {
        let _ = remove_path_if_exists(&origin_file)?;
    }

    let mut updated_profiles = Vec::new();
    let mut profile_changed = false;
    match env.platform.os {
        TargetOs::Windows => {
            let changed = if dry_run {
                is_dir_in_path(env, &bin_dir)
            } else {
                update_windows_user_path(&bin_dir, false, apply_os_commands)?
            };
            if changed {
                profile_changed = true;
                updated_profiles.push("HKCU\\Environment\\Path".to_string());
            }
        }
        TargetOs::Linux | TargetOs::MacOs => {
            for profile in all_known_unix_profiles(env) {
                if !profile.is_file() {
                    continue;
                }
                let text = fs::read_to_string(&profile)
                    .with_context(|| format!("failed to read {}", profile.display()))?;
                let (cleaned, changed) = strip_marker_block(&text);
                if changed {
                    if !dry_run {
                        fs::write(&profile, cleaned)
                            .with_context(|| format!("failed to write {}", profile.display()))?;
                    }
                    profile_changed = true;
                    updated_profiles.push(profile.display().to_string());
                }
            }
        }
    }

    let changed = bin_removed || profile_changed;
    let in_current_path = is_dir_in_path(env, &bin_dir);
    let on_path = find_motions_on_path(env).is_some();
    let note = if dry_run {
        Some("Dry run: no files or PATH entries were removed.".to_string())
    } else if changed {
        Some("Removed motions CLI managed install and PATH entry.".to_string())
    } else {
        Some("No managed motions CLI install or PATH entry was found.".to_string())
    };

    Ok(PathActionResult {
        action: "uninstall".to_string(),
        os: env.platform.os,
        changed,
        dry_run,
        auto_mode: false,
        method: "uninstall".to_string(),
        source_bin: None,
        managed_bin_dir: bin_dir.display().to_string(),
        managed_target: target_bin.display().to_string(),
        on_path,
        in_current_path,
        updated_profiles,
        restart_shell_required: false,
        note,
    })
}

/// Best-effort silent auto-install used on startup of `motions`, `motions-workbench`, and the desktop app.
///
/// Never prints to `stdout` and swallows errors so normal command execution is never blocked.
pub fn ensure_on_path_auto(explicit_source: Option<&Path>) -> Option<PathActionResult> {
    let env = PathEnv::current();
    install_to_path(&env, &PathOptions::auto(explicit_source.map(Path::to_path_buf))).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "motions-path-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_fake_cli(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, b"#!/bin/sh\nexit 0\n").unwrap();
        set_executable_if_unix(&path);
        path
    }

    fn unix_env(home: &Path, os: TargetOs, path_var: &str, shell: &str) -> PathEnv {
        PathEnv {
            platform: PlatformEnv {
                os,
                home_dir: home.to_path_buf(),
                xdg_config_home: Some(home.join(".config")),
                appdata_dir: None,
            },
            local_appdata_dir: None,
            path_var: Some(OsString::from(path_var)),
            shell: Some(shell.to_string()),
            appimage_env: None,
            no_auto_path: false,
        }
    }

    #[test]
    fn linux_symlink_install_idempotent_profile_update_and_uninstall() {
        let root = temp_dir("linux");
        let home = root.join("home");
        let bin_src_dir = root.join("src");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&bin_src_dir).unwrap();
        let src_cli = make_fake_cli(&bin_src_dir, "motions");
        let bashrc = home.join(".bashrc");
        fs::write(&bashrc, "export FOO=bar\n").unwrap();

        let env = unix_env(&home, TargetOs::Linux, "/usr/bin:/bin", "/bin/bash");
        let opts = PathOptions {
            source_bin: Some(src_cli.clone()),
            auto_mode: true,
            force: false,
            dry_run: false,
            apply_os_commands: false,
        };

        let res = install_to_path(&env, &opts).unwrap();
        assert!(res.changed);
        let expected_method = if cfg!(unix) { "symlink" } else { "copy" };
        assert_eq!(res.method, expected_method);
        assert!(res.restart_shell_required);
        let managed = managed_bin_path(&env);
        assert!(managed.is_file());
        #[cfg(unix)]
        assert!(fs::symlink_metadata(&managed).unwrap().file_type().is_symlink());
        let rc_text = fs::read_to_string(&bashrc).unwrap();
        assert!(rc_text.contains("export FOO=bar"));
        assert!(rc_text.contains(MARKER_BEGIN));
        assert!(rc_text.contains(MARKER_END));

        // Second run is idempotent (on Unix symlinks skip re-copy; profile block is not duplicated).
        let res2 = install_to_path(&env, &opts).unwrap();
        if cfg!(unix) {
            assert!(!res2.changed);
        }
        let rc_text2 = fs::read_to_string(&bashrc).unwrap();
        assert_eq!(rc_text2.matches(MARKER_BEGIN).count(), 1);

        // Uninstall restores profile cleanly and removes symlink.
        let unres = uninstall_from_path(&env, false, false).unwrap();
        assert!(unres.changed);
        assert!(!managed.exists());
        let rc_after = fs::read_to_string(&bashrc).unwrap();
        assert!(!rc_after.contains(MARKER_BEGIN));
        assert_eq!(rc_after, "export FOO=bar\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn macos_and_fish_profiles_are_updated_and_cleaned() {
        let root = temp_dir("macos-fish");
        let home = root.join("home");
        let src_dir = root.join("src");
        let fish_dir = home.join(".config").join("fish");
        fs::create_dir_all(&fish_dir).unwrap();
        fs::create_dir_all(&src_dir).unwrap();
        let src_cli = make_fake_cli(&src_dir, "motions");
        let zshrc = home.join(".zshrc");
        let fish_cfg = fish_dir.join("config.fish");
        fs::write(&zshrc, "# zsh\n").unwrap();
        fs::write(&fish_cfg, "# fish\n").unwrap();

        let env = unix_env(&home, TargetOs::MacOs, "/usr/bin:/bin", "/bin/zsh");
        let res = install_to_path(
            &env,
            &PathOptions {
                source_bin: Some(src_cli),
                auto_mode: false,
                force: true,
                dry_run: false,
                apply_os_commands: false,
            },
        )
        .unwrap();
        assert!(res.changed);
        assert!(fs::read_to_string(&zshrc).unwrap().contains("export PATH=\"$HOME/.local/bin:$PATH\""));
        assert!(fs::read_to_string(&fish_cfg).unwrap().contains("fish_add_path -g \"$HOME/.local/bin\""));

        let unres = uninstall_from_path(&env, false, false).unwrap();
        assert!(unres.changed);
        assert_eq!(fs::read_to_string(&zshrc).unwrap(), "# zsh\n");
        assert_eq!(fs::read_to_string(&fish_cfg).unwrap(), "# fish\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_mode_skips_when_already_on_path_or_disabled_by_env() {
        let root = temp_dir("noop");
        let home = root.join("home");
        let existing_dir = root.join("existing_bin");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&existing_dir).unwrap();
        let current_os = TargetOs::current();
        let _existing_cli = make_fake_cli(&existing_dir, cli_exe_name(current_os));

        let env_on_path = unix_env(
            &home,
            current_os,
            &existing_dir.display().to_string(),
            "/bin/bash",
        );
        let res = install_to_path(&env_on_path, &PathOptions::auto(None)).unwrap();
        assert!(!res.changed);
        assert_eq!(res.method, "already_on_path");
        assert!(res.on_path);

        let mut env_disabled = unix_env(&home, TargetOs::Linux, "/usr/bin", "/bin/bash");
        env_disabled.no_auto_path = true;
        let res_disabled = install_to_path(&env_disabled, &PathOptions::auto(None)).unwrap();
        assert!(!res_disabled.changed);
        assert_eq!(res_disabled.method, "disabled_by_env");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_deps_and_non_cli_binaries() {
        let root = temp_dir("validate");
        let deps_dir = root.join("deps");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&deps_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let dep_bin = make_fake_cli(&deps_dir, "motions");
        let wb_bin = make_fake_cli(&bin_dir, "motions-workbench");
        let infer_bin = make_fake_cli(&bin_dir, "motions-infer");
        let cli_bin = make_fake_cli(&bin_dir, "motions");
        let sidecar_name = if cfg!(windows) {
            "motions-x86_64-pc-windows-msvc.exe"
        } else {
            "motions-x86_64-unknown-linux-gnu"
        };
        let sidecar_bin = make_fake_cli(&bin_dir, sidecar_name);

        assert!(!is_valid_motions_cli_binary(&dep_bin));
        assert!(!is_valid_motions_cli_binary(&wb_bin));
        assert!(!is_valid_motions_cli_binary(&infer_bin));
        assert!(is_valid_motions_cli_binary(&cli_bin));
        assert!(is_valid_motions_cli_binary(&sidecar_bin));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn repairs_dangling_symlink_and_handles_ephemeral_appimage_copy() {
        let root = temp_dir("repair");
        let home = root.join("home");
        let local_bin = home.join(".local").join("bin");
        let src_dir = root.join("src");
        fs::create_dir_all(&local_bin).unwrap();
        fs::create_dir_all(&src_dir).unwrap();

        #[cfg(unix)]
        {
            let target = local_bin.join("motions");
            std::os::unix::fs::symlink(root.join("missing-old-binary"), &target).unwrap();
            assert!(find_motions_on_path(&unix_env(
                &home,
                TargetOs::Linux,
                &local_bin.display().to_string(),
                "/bin/bash",
            ))
            .is_none());

            let src_cli = make_fake_cli(&src_dir, "motions");
            let env = unix_env(
                &home,
                TargetOs::Linux,
                &local_bin.display().to_string(),
                "/bin/bash",
            );
            let res = install_to_path(
                &env,
                &PathOptions {
                    source_bin: Some(src_cli),
                    auto_mode: true,
                    force: false,
                    dry_run: false,
                    apply_os_commands: false,
                },
            )
            .unwrap();
            assert!(res.changed);
            assert!(target.is_file());
        }

        let mut env_app = unix_env(&home, TargetOs::Linux, "/usr/bin", "/bin/bash");
        env_app.appimage_env = Some("/tmp/motions.AppImage".to_string());
        assert!(is_ephemeral_source(&env_app, Path::new("/tmp/.mount_motions/usr/bin/motions")));
        assert!(is_ephemeral_source(&env_app, Path::new("/tmp/motions")));
        assert!(!is_ephemeral_source(&env_app, Path::new("/opt/motions/bin/motions")));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn windows_copy_install_writes_origin_file_and_respects_dry_run() {
        let root = temp_dir("windows");
        let home = root.join("home");
        let local_appdata = root.join("localappdata");
        let src_dir = root.join("install_dir");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&local_appdata).unwrap();
        fs::create_dir_all(&src_dir).unwrap();
        let src_cli = make_fake_cli(&src_dir, "motions.exe");
        fs::write(src_dir.join("onnxruntime.dll"), b"real-dll").unwrap();
        fs::write(src_dir.join("DirectML.dll"), b"").unwrap();

        let env = PathEnv {
            platform: PlatformEnv {
                os: TargetOs::Windows,
                home_dir: home,
                xdg_config_home: None,
                appdata_dir: None,
            },
            local_appdata_dir: Some(local_appdata.clone()),
            path_var: Some(OsString::from("C:\\Windows\\System32")),
            shell: None,
            appimage_env: None,
            no_auto_path: false,
        };

        let dry = install_to_path(
            &env,
            &PathOptions {
                source_bin: Some(src_cli.clone()),
                auto_mode: false,
                force: false,
                dry_run: true,
                apply_os_commands: false,
            },
        )
        .unwrap();
        assert!(dry.changed);
        assert!(dry.dry_run);
        assert!(!managed_bin_path(&env).exists());

        let real = install_to_path(
            &env,
            &PathOptions {
                source_bin: Some(src_cli),
                auto_mode: false,
                force: false,
                dry_run: false,
                apply_os_commands: false,
            },
        )
        .unwrap();
        assert!(real.changed);
        assert_eq!(real.method, "copy");
        assert!(managed_bin_path(&env).is_file());
        assert!(managed_bin_dir(&env).join("onnxruntime.dll").is_file());
        assert!(!managed_bin_dir(&env).join("DirectML.dll").exists());
        let origin = fs::read_to_string(managed_bin_dir(&env).join(ORIGIN_FILE_NAME)).unwrap();
        assert_eq!(origin, fs::canonicalize(&src_dir).unwrap().display().to_string());
        assert_eq!(real.updated_profiles, vec!["HKCU\\Environment\\Path".to_string()]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_desktop_binaries_as_motions_cli() {
        let root = std::env::temp_dir().join(format!("motions_cli_filter_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        for name in [
            "motions-desktop",
            "motions-lab",
            "motions-desktop.exe",
            "motions-lab.exe",
            "motions-workbench",
            "motions-infer",
        ] {
            let p = root.join(name);
            fs::write(&p, b"bin").unwrap();
            assert!(!is_valid_motions_cli_binary(&p), "{name} must not match CLI");
        }

        let valid = root.join("motions");
        fs::write(&valid, b"bin").unwrap();
        assert!(is_valid_motions_cli_binary(&valid));

        let _ = fs::remove_dir_all(&root);
    }
}
