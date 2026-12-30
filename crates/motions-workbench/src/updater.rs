//! Pure-Rust, SHA-256-verified release checker & updater for `motions-lab`
//! (desktop app) and the standalone `motions` CLI.
//!
//! Uses only existing workspace crates (`ureq`, `sha2`, `serde`, `serde_json`,
//! `anyhow`) and fails closed whenever `SHA256SUMS.txt` or a matching checksum
//! is missing or does not match the downloaded bytes.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::path_install;

pub const DEFAULT_GITHUB_REPO: &str = "reedsha/motions";
pub const UPDATE_CACHE_TTL_MS: u64 = 6 * 60 * 60 * 1000;
const CACHE_FILENAME: &str = "update_cache.json";

fn default_true() -> bool {
    true
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns `true` when automatic startup update checks are disabled via env.
pub fn auto_check_disabled_by_env() -> bool {
    std::env::var("MOTIONS_NO_UPDATE_CHECK")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn github_repo() -> String {
    std::env::var("MOTIONS_REPO")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_GITHUB_REPO.to_string())
}

pub(crate) fn update_base_url_override() -> Option<String> {
    std::env::var("MOTIONS_UPDATE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn desktop_app_version_env() -> Option<String> {
    std::env::var("MOTIONS_DESKTOP_APP_VERSION")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn is_desktop_runtime_env() -> bool {
    std::env::var_os("MOTIONS_DESKTOP_APP_BIN").is_some_and(|v| !v.is_empty())
        || desktop_app_version_env().is_some()
        || std::env::var_os("APPIMAGE").is_some_and(|v| !v.is_empty())
}

fn current_appimage_path() -> Option<PathBuf> {
    std::env::var_os("APPIMAGE")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Parsed SemVer version (with optional prerelease identifiers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub prerelease: Vec<String>,
}

/// Parses a version string such as `v0.0.2-prototype` or `0.1.0+build.1`.
pub fn parse_semver(raw: &str) -> Option<SemVer> {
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
        Some(p) if !p.trim().is_empty() => p.split('.').map(|s| s.to_string()).collect(),
        _ => Vec::new(),
    };
    Some(SemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

/// Compares two version strings following SemVer precedence
/// (`0.0.2-prototype < 0.0.2 < 0.0.3-prototype < 0.0.3 < 0.1.0`).
pub fn compare_versions(a: &str, b: &str) -> Ordering {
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

/// Returns `true` when `candidate` is strictly newer than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    compare_versions(candidate, current) == Ordering::Greater
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub tag_name: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub assets: Vec<ReleaseAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCache {
    #[serde(default = "default_true")]
    pub auto_check: bool,
    #[serde(default)]
    pub dismissed_version: Option<String>,
    #[serde(default)]
    pub checked_at_ms: u64,
    #[serde(default)]
    pub release: Option<ReleaseInfo>,
}

impl Default for UpdateCache {
    fn default() -> Self {
        Self {
            auto_check: true,
            dismissed_version: None,
            checked_at_ms: 0,
            release: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchedAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub install_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateStatus {
    pub current_version: String,
    pub desktop_version: Option<String>,
    pub latest_version: Option<String>,
    pub latest_tag: Option<String>,
    pub update_available: bool,
    pub auto_check: bool,
    pub dismissed_version: Option<String>,
    pub checked_at_ms: Option<u64>,
    pub from_cache: bool,
    pub release_url: Option<String>,
    pub release_notes: Option<String>,
    pub published_at: Option<String>,
    pub platform: String,
    pub is_desktop_runtime: bool,
    pub is_appimage: bool,
    pub cli_available: bool,
    pub cli_install_path: Option<String>,
    pub cli_in_dev_checkout: bool,
    pub recommended_target: String,
    pub desktop_asset: Option<MatchedAsset>,
    pub cli_asset: Option<MatchedAsset>,
    pub checksums_available: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ApplyUpdateOptions {
    pub target: String, // "auto" | "cli" | "desktop"
    pub version: Option<String>,
    pub dry_run: bool,
    pub launch_installer: bool,
    pub target_cli_path: Option<PathBuf>,
}

impl Default for ApplyUpdateOptions {
    fn default() -> Self {
        Self {
            target: "auto".to_string(),
            version: None,
            dry_run: false,
            launch_installer: true,
            target_cli_path: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplyUpdateResult {
    pub ok: bool,
    pub dry_run: bool,
    pub target: String,
    pub version: String,
    pub tag: String,
    pub asset_name: String,
    pub downloaded_path: String,
    pub installed_path: Option<String>,
    pub sha256: String,
    pub verified_sha256: bool,
    pub action_taken: String,
    pub restart_required: bool,
    #[serde(default)]
    pub server_shutdown_required: bool,
    pub next_step: String,
}

/// Detected Windows desktop installer format used to choose matching upgrade assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsDesktopInstallerKind {
    Nsis,
    Msi,
}

/// Infers whether a Windows desktop binary was installed via NSIS (`uninstall.exe`
/// beside the binary) or WiX MSI (under `Program Files` without `uninstall.exe`).
pub fn detect_windows_install_kind_for_bin(bin_path: Option<&Path>) -> WindowsDesktopInstallerKind {
    let Some(path) = bin_path else {
        return WindowsDesktopInstallerKind::Nsis;
    };
    if path
        .parent()
        .is_some_and(|dir| dir.join("uninstall.exe").is_file())
    {
        return WindowsDesktopInstallerKind::Nsis;
    }
    let normalized = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    if normalized.contains("/program files/") || normalized.contains("/program files (x86)/") {
        WindowsDesktopInstallerKind::Msi
    } else {
        WindowsDesktopInstallerKind::Nsis
    }
}

fn detect_windows_install_kind() -> WindowsDesktopInstallerKind {
    if let Some(desktop_bin) = std::env::var_os("MOTIONS_DESKTOP_APP_BIN")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
    {
        return detect_windows_install_kind_for_bin(Some(&desktop_bin));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(name) = exe.file_name().and_then(|n| n.to_str())
    {
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("motions-desktop") || lower.starts_with("motions-workbench") {
            return detect_windows_install_kind_for_bin(Some(&exe));
        }
    }
    let detected = crate::autostart::find_desktop_app();
    detect_windows_install_kind_for_bin(detected.as_deref())
}

#[derive(Debug, Clone)]
pub struct PlatformAssets {
    pub cli: Option<MatchedAsset>,
    pub desktop: Option<MatchedAsset>,
    pub checksums: Option<ReleaseAsset>,
}

/// Matches release assets for the given `(os, arch, is_appimage)` tuple.
pub fn match_assets_for_platform(
    os: &str,
    arch: &str,
    is_appimage: bool,
    assets: &[ReleaseAsset],
) -> PlatformAssets {
    match_assets_for_platform_with_prefs(os, arch, is_appimage, false, assets)
}

/// Matches release assets with an optional Windows preference for `.msi` over NSIS `-setup.exe`.
pub fn match_assets_for_platform_with_prefs(
    os: &str,
    arch: &str,
    is_appimage: bool,
    prefer_msi: bool,
    assets: &[ReleaseAsset],
) -> PlatformAssets {
    let checksums = assets
        .iter()
        .find(|a| a.name == "SHA256SUMS.txt")
        .cloned();

    let expected_cli_name = match (os, arch) {
        ("linux", a) => format!("motions-cli-linux-{a}.tar.gz"),
        ("macos", "aarch64") | ("macos", "arm64") => "motions-cli-macos-arm64.tar.gz".to_string(),
        ("windows", "x86_64") | ("windows", "amd64") => "motions-cli-windows-x86_64.zip".to_string(),
        (o, a) => format!("motions-cli-{o}-{a}.tar.gz"),
    };
    let cli = assets
        .iter()
        .find(|a| a.name == expected_cli_name)
        .map(|a| MatchedAsset {
            name: a.name.clone(),
            url: a.browser_download_url.clone(),
            size: a.size,
            install_mode: "self_replace".to_string(),
        });

    let desktop = match os {
        "linux" => {
            if is_appimage {
                assets
                    .iter()
                    .find(|a| a.name.ends_with(".AppImage"))
                    .map(|a| MatchedAsset {
                        name: a.name.clone(),
                        url: a.browser_download_url.clone(),
                        size: a.size,
                        install_mode: "appimage_replace".to_string(),
                    })
            } else {
                assets
                    .iter()
                    .find(|a| a.name.ends_with(".deb"))
                    .map(|a| MatchedAsset {
                        name: a.name.clone(),
                        url: a.browser_download_url.clone(),
                        size: a.size,
                        install_mode: "manual_deb".to_string(),
                    })
                    .or_else(|| {
                        assets
                            .iter()
                            .find(|a| a.name.ends_with(".AppImage"))
                            .map(|a| MatchedAsset {
                                name: a.name.clone(),
                                url: a.browser_download_url.clone(),
                                size: a.size,
                                install_mode: "downloaded_appimage".to_string(),
                            })
                    })
            }
        }
        "macos" => assets
            .iter()
            .find(|a| a.name.ends_with(".dmg"))
            .map(|a| MatchedAsset {
                name: a.name.clone(),
                url: a.browser_download_url.clone(),
                size: a.size,
                install_mode: "open_dmg".to_string(),
            }),
        "windows" => {
            let matched = if prefer_msi {
                assets
                    .iter()
                    .find(|a| a.name.ends_with(".msi"))
                    .or_else(|| assets.iter().find(|a| a.name.ends_with("-setup.exe")))
            } else {
                assets
                    .iter()
                    .find(|a| a.name.ends_with("-setup.exe"))
                    .or_else(|| assets.iter().find(|a| a.name.ends_with(".msi")))
            };
            matched.map(|a| MatchedAsset {
                name: a.name.clone(),
                url: a.browser_download_url.clone(),
                size: a.size,
                install_mode: "launch_installer".to_string(),
            })
        }
        _ => None,
    };

    PlatformAssets {
        cli,
        desktop,
        checksums,
    }
}

/// Parses a `SHA256SUMS.txt` file into a map keyed by both exact filename and basename.
pub fn parse_sha256sums(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(hash_raw) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            continue;
        };
        let hash = hash_raw.to_ascii_lowercase();
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let clean_name = name_raw.trim_start_matches('*').trim();
        map.insert(clean_name.to_string(), hash.clone());
        if let Some(base) = Path::new(clean_name).file_name().and_then(|s| s.to_str()) {
            map.insert(base.to_string(), hash);
        }
    }
    map
}

fn cache_path(data_dir: &Path) -> PathBuf {
    data_dir.join(CACHE_FILENAME)
}

pub fn load_update_cache(data_dir: &Path) -> UpdateCache {
    let path = cache_path(data_dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return UpdateCache::default();
    };
    serde_json::from_str::<UpdateCache>(&raw).unwrap_or_default()
}

pub fn save_update_cache(data_dir: &Path, cache: &UpdateCache) -> Result<()> {
    fs::create_dir_all(data_dir)
        .with_context(|| format!("failed to create data dir {}", data_dir.display()))?;
    let path = cache_path(data_dir);
    let tmp = data_dir.join(format!("{CACHE_FILENAME}.tmp"));
    let json = serde_json::to_string_pretty(cache)?;
    fs::write(&tmp, format!("{json}\n"))
        .with_context(|| format!("failed to write {}", tmp.display()))?;
    fs::rename(&tmp, &path)
        .with_context(|| format!("failed to rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

fn looks_like_cargo_target_bin(path: &Path) -> bool {
    let s = path.to_string_lossy().replace('\\', "/");
    s.contains("/target/debug/") || s.contains("/target/release/")
}

fn build_status(cache: &UpdateCache, from_cache: bool, error: Option<String>) -> UpdateStatus {
    let current_version = env!("CARGO_PKG_VERSION").to_string();
    let desktop_version = desktop_app_version_env();
    let is_desktop_runtime = is_desktop_runtime_env();
    let is_appimage = current_appimage_path().is_some();
    let env = path_install::PathEnv::current();
    let cli_path = path_install::find_installed_motions_cli_binary(&env);
    let cli_in_dev_checkout = cli_path.as_deref().is_some_and(looks_like_cargo_target_bin);
    let cli_available = cli_path.is_some();

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let platform = format!("{os}-{arch}");
    let prefer_msi =
        cfg!(windows) && detect_windows_install_kind() == WindowsDesktopInstallerKind::Msi;

    let (latest_tag, latest_version, release_url, release_notes, published_at, matched) =
        if let Some(rel) = cache.release.as_ref() {
            let clean_ver = rel.tag_name.trim_start_matches(['v', 'V']).to_string();
            let assets =
                match_assets_for_platform_with_prefs(os, arch, is_appimage, prefer_msi, &rel.assets);
            (
                Some(rel.tag_name.clone()),
                Some(clean_ver),
                Some(rel.html_url.clone()).filter(|s| !s.is_empty()),
                Some(rel.body.clone()).filter(|s| !s.trim().is_empty()),
                rel.published_at.clone(),
                assets,
            )
        } else {
            (
                None,
                None,
                None,
                None,
                None,
                PlatformAssets {
                    cli: None,
                    desktop: None,
                    checksums: None,
                },
            )
        };

    let base_ver = desktop_version.as_deref().unwrap_or(&current_version);
    let update_available = latest_version
        .as_deref()
        .is_some_and(|latest| is_newer_version(base_ver, latest));
    let recommended_target = if is_desktop_runtime {
        "desktop"
    } else {
        "cli"
    }
    .to_string();

    UpdateStatus {
        current_version,
        desktop_version,
        latest_version,
        latest_tag,
        update_available,
        auto_check: cache.auto_check,
        dismissed_version: cache.dismissed_version.clone(),
        checked_at_ms: (cache.checked_at_ms > 0).then_some(cache.checked_at_ms),
        from_cache,
        release_url,
        release_notes,
        published_at,
        platform,
        is_desktop_runtime,
        is_appimage,
        cli_available,
        cli_install_path: cli_path.map(|p| p.display().to_string()),
        cli_in_dev_checkout,
        recommended_target,
        desktop_asset: matched.desktop,
        cli_asset: matched.cli,
        checksums_available: matched.checksums.is_some(),
        error,
    }
}

/// Reads cached update status without touching the network.
/// Returns `(status, is_stale)`.
pub fn get_cached_status(data_dir: &Path) -> (UpdateStatus, bool) {
    let cache = load_update_cache(data_dir);
    let now = now_ms();
    let is_stale = cache.release.is_none()
        || cache.checked_at_ms == 0
        || now.saturating_sub(cache.checked_at_ms) >= UPDATE_CACHE_TTL_MS;
    (build_status(&cache, true, None), is_stale)
}

/// Persists update notifier preferences and returns the updated status.
pub fn update_prefs(
    data_dir: &Path,
    auto_check: Option<bool>,
    dismissed_version: Option<Option<String>>,
) -> Result<UpdateStatus> {
    let mut cache = load_update_cache(data_dir);
    if let Some(enabled) = auto_check {
        cache.auto_check = enabled;
    }
    if let Some(dv) = dismissed_version {
        cache.dismissed_version = dv
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    save_update_cache(data_dir, &cache)?;
    Ok(build_status(&cache, true, None))
}

fn http_agent(timeout_secs: u64) -> ureq::Agent {
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(timeout_secs.min(10))))
        .timeout_connect(Some(Duration::from_secs(timeout_secs.min(10))))
        .timeout_per_call(Some(Duration::from_secs(timeout_secs)))
        .build();
    ureq::Agent::new_with_config(cfg)
}

fn parse_release_json(text: &str) -> Result<ReleaseInfo> {
    serde_json::from_str::<ReleaseInfo>(text).context("failed to parse release JSON")
}

/// Fetches release metadata from GitHub Releases API (or `base_url_override`).
pub fn fetch_release(base_url_override: Option<&str>, version_override: Option<&str>) -> Result<ReleaseInfo> {
    let agent = http_agent(10);
    let ua = format!("motions-lab/{}", env!("CARGO_PKG_VERSION"));
    let tag_opt = version_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.starts_with('v') || s.starts_with('V') {
                s.to_string()
            } else {
                format!("v{s}")
            }
        });

    let (primary_url, fallback_list_url) = if let Some(raw_base) = base_url_override {
        let base = raw_base.trim().trim_end_matches('/');
        if base.ends_with(".json") || base.ends_with("/latest") {
            (base.to_string(), None)
        } else if let Some(tag) = tag_opt {
            (format!("{base}/releases/tags/{tag}"), None)
        } else {
            (
                format!("{base}/releases/latest"),
                Some(format!("{base}/releases?per_page=5")),
            )
        }
    } else {
        let repo = github_repo();
        if let Some(tag) = tag_opt {
            (
                format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"),
                None,
            )
        } else {
            (
                format!("https://api.github.com/repos/{repo}/releases/latest"),
                Some(format!("https://api.github.com/repos/{repo}/releases?per_page=5")),
            )
        }
    };

    let mut resp = agent
        .get(&primary_url)
        .header("User-Agent", &ua)
        .header("Accept", "application/vnd.github+json")
        .call()
        .with_context(|| format!("failed contacting {primary_url}"))?;
    let status = resp.status().as_u16();
    if status == 404
        && let Some(list_url) = fallback_list_url
    {
        let mut list_resp = agent
            .get(&list_url)
            .header("User-Agent", &ua)
            .header("Accept", "application/vnd.github+json")
            .call()
            .with_context(|| format!("failed contacting {list_url}"))?;
        let list_status = list_resp.status().as_u16();
        let list_text = list_resp.body_mut().read_to_string().unwrap_or_default();
        if !(200..300).contains(&list_status) {
            bail!("release check returned HTTP {list_status}");
        }
        let vals: Vec<serde_json::Value> =
            serde_json::from_str(&list_text).context("failed to parse releases list JSON")?;
        for v in vals {
            if v.get("draft").and_then(serde_json::Value::as_bool) == Some(true) {
                continue;
            }
            if let Ok(rel) = serde_json::from_value::<ReleaseInfo>(v) {
                return Ok(rel);
            }
        }
        bail!("no published releases found");
    }

    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        bail!("release check returned HTTP {status}");
    }
    parse_release_json(&text)
}

/// Checks for updates using cache unless `force == true` or cache is stale.
pub fn check_for_updates(data_dir: &Path, force: bool) -> UpdateStatus {
    let base = update_base_url_override();
    check_for_updates_with_url(data_dir, force, base.as_deref())
}

/// Variant accepting an explicit mock/base URL (race-free for tests).
pub fn check_for_updates_with_url(
    data_dir: &Path,
    force: bool,
    base_url_override: Option<&str>,
) -> UpdateStatus {
    let mut cache = load_update_cache(data_dir);
    let now = now_ms();
    let is_stale = cache.release.is_none()
        || cache.checked_at_ms == 0
        || now.saturating_sub(cache.checked_at_ms) >= UPDATE_CACHE_TTL_MS;

    if !force && (!cache.auto_check || auto_check_disabled_by_env() || !is_stale) {
        return build_status(&cache, true, None);
    }

    match fetch_release(base_url_override, None) {
        Ok(rel) => {
            cache.release = Some(rel);
            cache.checked_at_ms = now;
            let _ = save_update_cache(data_dir, &cache);
            build_status(&cache, false, None)
        }
        Err(err) => build_status(&cache, true, Some(err.to_string())),
    }
}

fn compute_sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub(crate) fn fetch_checksum_text(url: &str) -> Result<String> {
    let agent = http_agent(15);
    let ua = format!("motions-lab/{}", env!("CARGO_PKG_VERSION"));
    let mut resp = agent
        .get(url)
        .header("User-Agent", &ua)
        .call()
        .with_context(|| format!("failed downloading checksums from {url}"))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        bail!("checksum download returned HTTP {status}");
    }
    Ok(text)
}

/// Downloads `url` to `dest_path` atomically while verifying SHA-256 incrementally.
pub fn download_and_verify_asset<F, C>(
    url: &str,
    dest_path: &Path,
    expected_sha256: &str,
    mut on_progress: F,
    cancel_check: C,
) -> Result<String>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid expected SHA-256 checksum '{expected}'");
    }

    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if dest_path.is_file()
        && let Ok(existing_sha) = compute_sha256_file(dest_path)
        && existing_sha == expected
    {
        on_progress(1.0, "Using cached verified download");
        return Ok(existing_sha);
    }

    let part_path = dest_path.with_extension(format!(
        "{}.part",
        dest_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin")
    ));
    let agent = http_agent(300);
    let ua = format!("motions-lab/{}", env!("CARGO_PKG_VERSION"));
    let resp = agent
        .get(url)
        .header("User-Agent", &ua)
        .call()
        .with_context(|| format!("failed downloading update asset from {url}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("update download returned HTTP {status}");
    }
    let total_len = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let mut file = File::create(&part_path)
        .with_context(|| format!("failed creating {}", part_path.display()))?;
    let mut reader = resp.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut written: u64 = 0;

    loop {
        if cancel_check() {
            let _ = fs::remove_file(&part_path);
            bail!("update cancelled");
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        written += n as u64;
        if total_len > 0 {
            let frac = (written as f32 / total_len as f32).clamp(0.0, 0.95);
            on_progress(
                frac,
                &format!(
                    "Downloading {:.1} / {:.1} MB",
                    written as f64 / (1024.0 * 1024.0),
                    total_len as f64 / (1024.0 * 1024.0)
                ),
            );
        }
    }
    file.sync_all().ok();
    drop(file);

    let actual = hex_lower(&hasher.finalize());
    if actual != expected {
        let _ = fs::remove_file(&part_path);
        bail!("SHA-256 checksum mismatch (expected {expected}, got {actual}); download rejected");
    }

    fs::rename(&part_path, dest_path)
        .with_context(|| format!("failed moving verified download to {}", dest_path.display()))?;
    on_progress(0.95, "SHA-256 verified");
    Ok(actual)
}

/// Downloads, SHA-verifies, and installs/opens the selected update target.
pub fn apply_update<F, C>(
    data_dir: &Path,
    opts: &ApplyUpdateOptions,
    on_progress: F,
    cancel_check: C,
) -> Result<ApplyUpdateResult>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let base = update_base_url_override();
    apply_update_with_url(data_dir, opts, base.as_deref(), on_progress, cancel_check)
}

/// Variant accepting an explicit mock/base URL (race-free for tests).
pub fn apply_update_with_url<F, C>(
    data_dir: &Path,
    opts: &ApplyUpdateOptions,
    base_url_override: Option<&str>,
    mut on_progress: F,
    cancel_check: C,
) -> Result<ApplyUpdateResult>
where
    F: FnMut(f32, &str),
    C: Fn() -> bool,
{
    let target = match opts.target.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => {
            if is_desktop_runtime_env() {
                "desktop".to_string()
            } else {
                "cli".to_string()
            }
        }
        "cli" => "cli".to_string(),
        "desktop" => "desktop".to_string(),
        other => bail!("invalid update target '{other}' (expected auto, cli, or desktop)"),
    };

    on_progress(0.05, "Checking release metadata");
    let release = fetch_release(base_url_override, opts.version.as_deref())?;
    let clean_ver = release.tag_name.trim_start_matches(['v', 'V']).to_string();
    let is_appimage = current_appimage_path().is_some();
    let prefer_msi =
        cfg!(windows) && detect_windows_install_kind() == WindowsDesktopInstallerKind::Msi;
    let assets = match_assets_for_platform_with_prefs(
        std::env::consts::OS,
        std::env::consts::ARCH,
        is_appimage,
        prefer_msi,
        &release.assets,
    );

    let checksums_asset = assets
        .checksums
        .ok_or_else(|| anyhow::anyhow!("release {} is missing SHA256SUMS.txt; refusing unverified update", release.tag_name))?;
    let selected_asset = if target == "desktop" {
        assets.desktop.ok_or_else(|| {
            anyhow::anyhow!(
                "no desktop installer asset found for {}-{} in {}",
                std::env::consts::OS,
                std::env::consts::ARCH,
                release.tag_name
            )
        })?
    } else {
        assets.cli.ok_or_else(|| {
            anyhow::anyhow!(
                "no CLI archive asset found for {}-{} in {}",
                std::env::consts::OS,
                std::env::consts::ARCH,
                release.tag_name
            )
        })?
    };

    let checksum_text = fetch_checksum_text(&checksums_asset.browser_download_url)?;
    let checksum_map = parse_sha256sums(&checksum_text);
    let expected_sha = checksum_map
        .get(&selected_asset.name)
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "SHA256SUMS.txt has no checksum entry for '{}'; refusing unverified update",
                selected_asset.name
            )
        })?;

    let update_dir = data_dir.join("updates").join(&release.tag_name);
    let download_path = update_dir.join(&selected_asset.name);

    if opts.dry_run {
        return Ok(ApplyUpdateResult {
            ok: true,
            dry_run: true,
            target,
            version: clean_ver,
            tag: release.tag_name,
            asset_name: selected_asset.name,
            downloaded_path: download_path.display().to_string(),
            installed_path: None,
            sha256: expected_sha,
            verified_sha256: false,
            action_taken: "dry_run".to_string(),
            restart_required: false,
            server_shutdown_required: false,
            next_step: "Re-run without --dry-run to download, verify SHA-256, and install.".to_string(),
        });
    }

    // Refuse overwriting Cargo target binaries before downloading when no explicit target path is given.
    let cli_dest = if target == "cli" {
        let dest = opts
            .target_cli_path
            .clone()
            .or_else(|| {
                let env = path_install::PathEnv::current();
                path_install::find_installed_motions_cli_binary(&env)
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "could not locate an installed standalone motions CLI binary (install via scripts/install.sh or pass --target-path)"
                )
            })?;
        if opts.target_cli_path.is_none() && looks_like_cargo_target_bin(&dest) {
            bail!(
                "refusing to overwrite development build at {}. Update via `git pull && cargo build --release -p motions-cli` or install the standalone binary with scripts/install.sh.",
                dest.display()
            );
        }
        Some(dest)
    } else {
        None
    };

    let verified_sha = download_and_verify_asset(
        &selected_asset.url,
        &download_path,
        &expected_sha,
        |frac, msg| on_progress(0.1 + frac * 0.75, msg),
        cancel_check,
    )?;

    if target == "cli" {
        let dest = cli_dest.expect("cli_dest checked above");
        on_progress(0.9, "Extracting and replacing motions CLI");
        let extract_dir = update_dir.join("extract_cli");
        let _ = fs::remove_dir_all(&extract_dir);
        fs::create_dir_all(&extract_dir)?;
        extract_cli_archive(&download_path, &extract_dir)?;
        let installed_path = replace_cli_binary(&extract_dir, &dest)?;
        let _ = fs::remove_dir_all(&extract_dir);
        on_progress(1.0, "Updated motions CLI");
        return Ok(ApplyUpdateResult {
            ok: true,
            dry_run: false,
            target,
            version: clean_ver,
            tag: release.tag_name,
            asset_name: selected_asset.name,
            downloaded_path: download_path.display().to_string(),
            installed_path: Some(installed_path.display().to_string()),
            sha256: verified_sha,
            verified_sha256: true,
            action_taken: "replaced_cli".to_string(),
            restart_required: true,
            server_shutdown_required: false,
            next_step: "CLI updated and verified. Restart the running motions server (`motions server restart`) or open a new terminal.".to_string(),
        });
    }

    // Desktop update paths.
    if let Some(appimage_path) = current_appimage_path()
        && selected_asset.name.ends_with(".AppImage")
    {
        if !is_desktop_runtime_env() {
            request_idle_local_server_shutdown(data_dir);
        }
        on_progress(0.9, "Replacing AppImage");
        let tmp = appimage_path.with_extension("AppImage.update.tmp");
        fs::copy(&download_path, &tmp)?;
        set_executable(&tmp)?;
        fs::rename(&tmp, &appimage_path)?;
        on_progress(1.0, "Updated AppImage");
        return Ok(ApplyUpdateResult {
            ok: true,
            dry_run: false,
            target,
            version: clean_ver,
            tag: release.tag_name,
            asset_name: selected_asset.name,
            downloaded_path: download_path.display().to_string(),
            installed_path: Some(appimage_path.display().to_string()),
            sha256: verified_sha,
            verified_sha256: true,
            action_taken: "replaced_appimage".to_string(),
            restart_required: true,
            server_shutdown_required: false,
            next_step: "Close and reopen motions-lab to launch the updated AppImage. Your data in ~/.local/share/org.motions.lab is preserved.".to_string(),
        });
    }

    let mut server_shutdown_required = false;
    let (action_taken, next_step) = if cfg!(target_os = "macos") && selected_asset.name.ends_with(".dmg") {
        if opts.launch_installer {
            if !is_desktop_runtime_env() {
                request_idle_local_server_shutdown(data_dir);
            }
            let _ = Command::new("open")
                .arg(&download_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            (
                "opened_dmg".to_string(),
                "Quit motions-lab, drag the new app into Applications (choose Replace), and reopen it. Your data in ~/Library/Application Support/org.motions.lab is preserved.".to_string(),
            )
        } else {
            (
                "downloaded_installer".to_string(),
                format!("Quit motions-lab, open \"{}\" and drag motions-lab into Applications (Replace). Your data in ~/Library/Application Support/org.motions.lab is preserved.", download_path.display()),
            )
        }
    } else if cfg!(windows) && (selected_asset.name.ends_with(".exe") || selected_asset.name.ends_with(".msi")) {
        if opts.launch_installer {
            let wait_for_pid = if is_desktop_runtime_env() {
                server_shutdown_required = true;
                Some(std::process::id())
            } else {
                request_idle_local_server_shutdown(data_dir);
                None
            };
            launch_windows_installer(&download_path, wait_for_pid);
            (
                "launched_installer".to_string(),
                "motions-lab will close briefly, update in place, and reopen automatically. Your data in %APPDATA%\\org.motions.lab is preserved.".to_string(),
            )
        } else {
            (
                "downloaded_installer".to_string(),
                format!("Run \"{}\" to update in place. Your data in %APPDATA%\\org.motions.lab is preserved.", download_path.display()),
            )
        }
    } else if selected_asset.name.ends_with(".deb") {
        if opts.launch_installer
            && let Some(parent) = download_path.parent()
        {
            open_folder_if_gui(parent);
        }
        (
            "downloaded_installer".to_string(),
            format!("Install with: sudo apt install \"{}\" (your data in ~/.local/share/org.motions.lab is preserved).", download_path.display()),
        )
    } else {
        if opts.launch_installer
            && let Some(parent) = download_path.parent()
        {
            open_folder_if_gui(parent);
        }
        (
            "downloaded_installer".to_string(),
            format!("Verified update saved at \"{}\".", download_path.display()),
        )
    };

    on_progress(1.0, "Update ready");
    Ok(ApplyUpdateResult {
        ok: true,
        dry_run: false,
        target,
        version: clean_ver,
        tag: release.tag_name,
        asset_name: selected_asset.name,
        downloaded_path: download_path.display().to_string(),
        installed_path: None,
        sha256: verified_sha,
        verified_sha256: true,
        action_taken,
        restart_required: true,
        server_shutdown_required,
        next_step,
    })
}

fn extract_cli_archive(archive_path: &Path, extract_dir: &Path) -> Result<()> {
    let name = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(archive_path)
            .arg("-C")
            .arg(extract_dir)
            .status()
            .context("failed running `tar` to extract CLI archive")?;
        if !status.success() {
            bail!("tar extraction failed ({status})");
        }
        return Ok(());
    }
    if name.ends_with(".zip") {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let script = format!(
                "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory('{}', '{}')",
                archive_path.display().to_string().replace('\'', "''"),
                extract_dir.display().to_string().replace('\'', "''")
            );
            let status = Command::new("powershell")
                .args(["-NoProfile", "-Command", &script])
                .creation_flags(CREATE_NO_WINDOW)
                .status()
                .context("failed running PowerShell ZipFile::ExtractToDirectory")?;
            if !status.success() {
                bail!("ZipFile::ExtractToDirectory failed ({status})");
            }
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            let status = Command::new("unzip")
                .arg("-o")
                .arg(archive_path)
                .arg("-d")
                .arg(extract_dir)
                .status()
                .context("failed running `unzip` to extract CLI archive")?;
            if !status.success() {
                bail!("unzip extraction failed ({status})");
            }
            return Ok(());
        }
    }
    bail!("unsupported CLI archive format: {}", archive_path.display())
}

fn replace_cli_binary(extract_dir: &Path, dest: &Path) -> Result<PathBuf> {
    let bin_name = if cfg!(windows) { "motions.exe" } else { "motions" };
    let new_bin = extract_dir.join(bin_name);
    if !new_bin.is_file() {
        bail!("archive did not contain expected '{bin_name}' executable");
    }
    let dest_dir = dest
        .parent()
        .ok_or_else(|| anyhow::anyhow!("invalid CLI destination {}", dest.display()))?;
    fs::create_dir_all(dest_dir)?;

    #[cfg(windows)]
    {
        let old_bin = dest.with_extension("exe.old");
        let _ = fs::remove_file(&old_bin);
        if dest.is_file() {
            fs::rename(dest, &old_bin)
                .with_context(|| format!("failed moving existing {} aside", dest.display()))?;
        }
        fs::copy(&new_bin, dest)
            .with_context(|| format!("failed copying updated binary to {}", dest.display()))?;
        if let Ok(entries) = fs::read_dir(extract_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("dll"))
                    && p.metadata().is_ok_and(|m| m.len() > 0)
                    && let Some(fname) = p.file_name()
                {
                    let dst = dest_dir.join(fname);
                    if fs::copy(&p, &dst).is_err() {
                        let old_dll = dest_dir.join(format!("{}.old", fname.to_string_lossy()));
                        let _ = fs::remove_file(&old_dll);
                        if dst.exists() {
                            let _ = fs::rename(&dst, &old_dll);
                        }
                        let _ = fs::copy(&p, &dst);
                    }
                }
            }
        }
        install_bundled_media_tools(extract_dir);
        Ok(dest.to_path_buf())
    }

    #[cfg(not(windows))]
    {
        let tmp = dest_dir.join(".motions.update.tmp");
        fs::copy(&new_bin, &tmp)
            .with_context(|| format!("failed copying update temp file to {}", tmp.display()))?;
        set_executable(&tmp)?;
        fs::rename(&tmp, dest)
            .with_context(|| format!("failed atomically replacing {}", dest.display()))?;
        install_bundled_media_tools(extract_dir);
        Ok(dest.to_path_buf())
    }
}

/// Copies any bundled `ffmpeg(.exe)` / `ffprobe(.exe)` from an extracted CLI archive
/// into the shared `<data_dir>/bin` directory so they never shadow system `PATH` tools.
fn install_bundled_media_tools(extract_dir: &Path) {
    let bin_dir = crate::autostart::default_user_data_dir().join("bin");
    let names: &[&str] = if cfg!(windows) {
        &["ffmpeg.exe", "ffprobe.exe"]
    } else {
        &["ffmpeg", "ffprobe"]
    };
    for name in names {
        let src = extract_dir.join(name);
        if !src.is_file() {
            continue;
        }
        let _ = fs::create_dir_all(&bin_dir);
        let dst = bin_dir.join(name);
        let tmp = bin_dir.join(format!(".{name}.update.tmp"));
        if fs::copy(&src, &tmp).is_ok() {
            let _ = set_executable(&tmp);
            #[cfg(windows)]
            if dst.exists() && fs::remove_file(&dst).is_err() {
                let old_tool = bin_dir.join(format!("{name}.old"));
                let _ = fs::remove_file(&old_tool);
                let _ = fs::rename(&dst, &old_tool);
            }
            let _ = fs::rename(&tmp, &dst);
        }
    }
}

fn set_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)?;
    }
    let _ = path;
    Ok(())
}

/// Builds a PowerShell trampoline script that waits for an optional server PID
/// to exit and then launches the Windows NSIS or MSI installer in passive upgrade mode.
pub fn build_windows_installer_trampoline_script(
    installer_path: &Path,
    wait_for_pid: Option<u32>,
) -> String {
    let escaped_path = installer_path.display().to_string().replace('\'', "''");
    let wait_block = if let Some(pid) = wait_for_pid {
        format!(
            "for ($i = 0; $i -lt 30; $i++) {{ if (-not (Get-Process -Id {pid} -ErrorAction SilentlyContinue)) {{ break }}; Start-Sleep -Milliseconds 200 }}; Start-Sleep -Milliseconds 400; "
        )
    } else {
        "Start-Sleep -Milliseconds 300; ".to_string()
    };
    let is_msi = installer_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("msi"));
    if is_msi {
        format!(
            "{wait_block}Start-Process -FilePath 'msiexec.exe' -ArgumentList @('/i', '{escaped_path}', '/passive', 'AUTOLAUNCHAPP=1')"
        )
    } else {
        format!(
            "{wait_block}Start-Process -FilePath '{escaped_path}' -ArgumentList @('/P', '/UPDATE', '/R')"
        )
    }
}

/// Gracefully stops an idle local `motions` engine in another process before launching
/// a desktop updater/DMG so bundled binaries are not held open.
fn request_idle_local_server_shutdown(data_dir: &Path) {
    let Some((rec, health)) = crate::autostart::discover_running_server(Some(data_dir)) else {
        return;
    };
    if rec.pid == std::process::id() {
        return;
    }
    let active_jobs = health
        .pointer("/counts/active_jobs")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if active_jobs > 0 {
        return;
    }
    let shutdown_url = format!("{}/api/shutdown", rec.url.trim().trim_end_matches('/'));
    let agent = http_agent(2);
    let _ = agent
        .post(&shutdown_url)
        .header("Content-Type", "application/json")
        .send(b"{\"force\":false}");
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        if !crate::autostart::is_workbench_healthy(&rec.url) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(windows)]
fn launch_windows_installer(path: &Path, wait_for_pid: Option<u32>) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = build_windows_installer_trampoline_script(path, wait_for_pid);
    let _ = Command::new("powershell")
        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

#[cfg(not(windows))]
fn launch_windows_installer(_path: &Path, _wait_for_pid: Option<u32>) {}

fn open_folder_if_gui(dir: &Path) {
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if has_display {
            let _ = Command::new("xdg-open")
                .arg(dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
    }
    let _ = dir;
}

/// Silently removes leftover `motions.exe.old`, `*.dll.old`, and bundled media `.old`
/// files created during Windows self-update.
pub fn cleanup_stale_windows_old_binary() {
    #[cfg(windows)]
    {
        if let Ok(exe) = std::env::current_exe() {
            let old = exe.with_extension("exe.old");
            if old.is_file() {
                let _ = fs::remove_file(old);
            }
            if let Some(dir) = exe.parent()
                && let Ok(entries) = fs::read_dir(dir)
            {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".dll.old"))
                        && p.is_file()
                    {
                        let _ = fs::remove_file(p);
                    }
                }
            }
        }
        let bin_dir = crate::autostart::default_user_data_dir().join("bin");
        for name in ["ffmpeg.exe.old", "ffprobe.exe.old"] {
            let old_tool = bin_dir.join(name);
            if old_tool.is_file() {
                let _ = fs::remove_file(old_tool);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::get;

    #[test]
    fn semver_comparison_handles_prototypes_and_releases() {
        assert!(is_newer_version("0.0.2-prototype", "0.0.2"));
        assert!(is_newer_version("0.0.2", "0.0.3-prototype"));
        assert!(is_newer_version("0.0.2-prototype", "v0.0.3-prototype"));
        assert!(is_newer_version("0.0.2-prototype", "0.1.0"));
        assert!(!is_newer_version("0.0.2-prototype", "0.0.2-prototype"));
        assert!(!is_newer_version("0.1.0", "0.0.9"));
        assert_eq!(compare_versions("v0.0.2-alpha.2", "v0.0.2-alpha.10"), Ordering::Less);
    }

    #[test]
    fn parse_sha256sums_and_platform_asset_matching() {
        let sha_a = "a".repeat(64);
        let sha_b = "b".repeat(64);
        let sums = format!("{sha_a}  motions-cli-linux-x86_64.tar.gz\n{sha_b} *dist/motions-lab_0.0.3_amd64.deb\n");
        let parsed = parse_sha256sums(&sums);
        assert_eq!(parsed.get("motions-cli-linux-x86_64.tar.gz"), Some(&sha_a));
        assert_eq!(parsed.get("motions-lab_0.0.3_amd64.deb"), Some(&sha_b));

        let assets = vec![
            ReleaseAsset { name: "SHA256SUMS.txt".into(), browser_download_url: "http://x/s".into(), size: 10 },
            ReleaseAsset { name: "motions-cli-linux-x86_64.tar.gz".into(), browser_download_url: "http://x/c".into(), size: 100 },
            ReleaseAsset { name: "motions-lab_0.0.3_amd64.deb".into(), browser_download_url: "http://x/d".into(), size: 200 },
            ReleaseAsset { name: "motions-lab_0.0.3_amd64.AppImage".into(), browser_download_url: "http://x/a".into(), size: 300 },
            ReleaseAsset { name: "motions-lab_0.0.3_aarch64.dmg".into(), browser_download_url: "http://x/m".into(), size: 400 },
            ReleaseAsset { name: "motions-lab_0.0.3_x64-setup.exe".into(), browser_download_url: "http://x/w".into(), size: 500 },
        ];

        let linux_deb = match_assets_for_platform("linux", "x86_64", false, &assets);
        assert_eq!(linux_deb.cli.unwrap().name, "motions-cli-linux-x86_64.tar.gz");
        assert_eq!(linux_deb.desktop.unwrap().install_mode, "manual_deb");

        let linux_ai = match_assets_for_platform("linux", "x86_64", true, &assets);
        assert_eq!(linux_ai.desktop.unwrap().install_mode, "appimage_replace");

        let mac = match_assets_for_platform("macos", "aarch64", false, &assets);
        assert_eq!(mac.desktop.unwrap().install_mode, "open_dmg");

        let win = match_assets_for_platform("windows", "x86_64", false, &assets);
        assert_eq!(win.desktop.unwrap().install_mode, "launch_installer");
    }

    #[test]
    fn refuses_overwriting_dev_target_binary_without_explicit_path() {
        assert!(looks_like_cargo_target_bin(Path::new("/repo/target/debug/motions")));
        assert!(looks_like_cargo_target_bin(Path::new("C:\\repo\\target\\release\\motions.exe")));
        assert!(!looks_like_cargo_target_bin(Path::new("/home/u/.local/bin/motions")));
    }

    #[test]
    fn detect_windows_install_kind_distinguishes_nsis_and_msi() {
        let base = std::env::temp_dir().join(format!(
            "motions_install_kind_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let nsis_dir = base.join("LocalAppData").join("motions-lab");
        fs::create_dir_all(&nsis_dir).unwrap();
        let nsis_bin = nsis_dir.join("motions-desktop.exe");
        fs::write(&nsis_bin, b"").unwrap();
        fs::write(nsis_dir.join("uninstall.exe"), b"").unwrap();
        assert_eq!(
            detect_windows_install_kind_for_bin(Some(&nsis_bin)),
            WindowsDesktopInstallerKind::Nsis
        );

        let pf_bin = Path::new(r"C:\Program Files\motions-lab\motions-desktop.exe");
        assert_eq!(
            detect_windows_install_kind_for_bin(Some(pf_bin)),
            WindowsDesktopInstallerKind::Msi
        );
        let pf86_bin = Path::new(r"C:\Program Files (x86)\motions-lab\motions-desktop.exe");
        assert_eq!(
            detect_windows_install_kind_for_bin(Some(pf86_bin)),
            WindowsDesktopInstallerKind::Msi
        );
        let pf_with_uninst = base.join("Program Files").join("motions-lab");
        fs::create_dir_all(&pf_with_uninst).unwrap();
        let pf_nsis_bin = pf_with_uninst.join("motions-desktop.exe");
        fs::write(&pf_nsis_bin, b"").unwrap();
        fs::write(pf_with_uninst.join("uninstall.exe"), b"").unwrap();
        assert_eq!(
            detect_windows_install_kind_for_bin(Some(&pf_nsis_bin)),
            WindowsDesktopInstallerKind::Nsis
        );
        assert_eq!(
            detect_windows_install_kind_for_bin(None),
            WindowsDesktopInstallerKind::Nsis
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn match_assets_for_platform_prefers_msi_when_requested() {
        let assets = vec![
            ReleaseAsset { name: "SHA256SUMS.txt".into(), browser_download_url: "http://x/s".into(), size: 10 },
            ReleaseAsset { name: "motions-lab_0.0.6_x64-setup.exe".into(), browser_download_url: "http://x/e".into(), size: 500 },
            ReleaseAsset { name: "motions-lab_0.0.6_x64_en-US.msi".into(), browser_download_url: "http://x/m".into(), size: 600 },
        ];
        let nsis = match_assets_for_platform_with_prefs("windows", "x86_64", false, false, &assets);
        assert_eq!(nsis.desktop.unwrap().name, "motions-lab_0.0.6_x64-setup.exe");

        let msi = match_assets_for_platform_with_prefs("windows", "x86_64", false, true, &assets);
        assert_eq!(msi.desktop.unwrap().name, "motions-lab_0.0.6_x64_en-US.msi");

        // Falls back cleanly if only one installer format exists.
        let msi_only = vec![assets[2].clone()];
        assert_eq!(
            match_assets_for_platform_with_prefs("windows", "x86_64", false, false, &msi_only)
                .desktop
                .unwrap()
                .name,
            "motions-lab_0.0.6_x64_en-US.msi"
        );
        let exe_only = vec![assets[1].clone()];
        assert_eq!(
            match_assets_for_platform_with_prefs("windows", "x86_64", false, true, &exe_only)
                .desktop
                .unwrap()
                .name,
            "motions-lab_0.0.6_x64-setup.exe"
        );
    }

    #[test]
    fn windows_installer_trampoline_uses_passive_update_flags() {
        let exe_path = Path::new(r"C:\Users\O'Brien\AppData\Roaming\org.motions.lab\updates\v0.0.6\motions-lab_0.0.6_x64-setup.exe");
        let exe_script = build_windows_installer_trampoline_script(exe_path, Some(4321));
        assert!(exe_script.contains("Get-Process -Id 4321"), "{exe_script}");
        assert!(exe_script.contains("O''Brien"), "{exe_script}");
        assert!(exe_script.contains("'/P', '/UPDATE', '/R'"), "{exe_script}");
        assert!(!exe_script.contains("msiexec.exe"), "{exe_script}");

        let msi_path = Path::new(r"C:\Users\O'Brien\updates\motions-lab_0.0.6_x64_en-US.msi");
        let msi_script = build_windows_installer_trampoline_script(msi_path, None);
        assert!(!msi_script.contains("Get-Process"), "{msi_script}");
        assert!(msi_script.contains("Start-Process -FilePath 'msiexec.exe'"), "{msi_script}");
        assert!(msi_script.contains("'/i'"), "{msi_script}");
        assert!(msi_script.contains("O''Brien"), "{msi_script}");
        assert!(msi_script.contains("'/passive', 'AUTOLAUNCHAPP=1'"), "{msi_script}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn check_and_apply_cli_update_verifies_sha256_rejects_tampering_and_replaces_binary() {
        let work = std::env::temp_dir().join(format!(
            "motions_updater_it_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&work);
        let pkg_dir = work.join("pkg");
        let data_dir = work.join("data");
        fs::create_dir_all(&pkg_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let bin_name = if cfg!(windows) { "motions.exe" } else { "motions" };
        let fake_new_bin = pkg_dir.join(bin_name);
        fs::write(&fake_new_bin, b"#!/bin/sh\necho motions-new-v9.9.9\n").unwrap();
        set_executable(&fake_new_bin).unwrap();

        let archive_name = if cfg!(target_os = "macos") {
            "motions-cli-macos-arm64.tar.gz"
        } else if cfg!(windows) {
            "motions-cli-windows-x86_64.zip"
        } else {
            "motions-cli-linux-x86_64.tar.gz"
        };
        let archive_path = work.join(archive_name);
        #[cfg(windows)]
        {
            let _ = fs::remove_file(&archive_path);
            let script = format!(
                "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::CreateFromDirectory('{}', '{}')",
                pkg_dir.display().to_string().replace('\'', "''"),
                archive_path.display().to_string().replace('\'', "''")
            );
            let zip_status = Command::new("powershell")
                .args(["-NoProfile", "-Command", &script])
                .status()
                .expect("powershell ZipFile::CreateFromDirectory must exist");
            assert!(zip_status.success());
        }
        #[cfg(not(windows))]
        {
            let tar_status = Command::new("tar")
                .arg("-czf")
                .arg(&archive_path)
                .arg("-C")
                .arg(&pkg_dir)
                .arg(bin_name)
                .status()
                .expect("tar must exist");
            assert!(tar_status.success());
        }

        let archive_bytes = fs::read(&archive_path).unwrap();
        let good_sha = compute_sha256_file(&archive_path).unwrap();
        let bad_sha = "0".repeat(64);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");

        let rel_json = serde_json::json!({
            "tag_name": "v9.9.9",
            "name": "motions-lab v9.9.9",
            "html_url": format!("{base_url}/tag/v9.9.9"),
            "body": "Test release notes",
            "published_at": "2026-12-29T00:00:00Z",
            "prerelease": false,
            "assets": [
                {
                    "name": archive_name,
                    "browser_download_url": format!("{base_url}/dl/{archive_name}"),
                    "size": archive_bytes.len()
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": format!("{base_url}/dl/SHA256SUMS.txt"),
                    "size": 100
                }
            ]
        });
        let bad_rel_json = serde_json::json!({
            "tag_name": "v9.9.9",
            "name": "bad",
            "html_url": format!("{base_url}/tag/v9.9.9"),
            "body": "Tampered",
            "assets": [
                {
                    "name": archive_name,
                    "browser_download_url": format!("{base_url}/dl/{archive_name}"),
                    "size": archive_bytes.len()
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": format!("{base_url}/dl/BADSUMS.txt"),
                    "size": 100
                }
            ]
        });
        let good_sums = format!("{good_sha}  {archive_name}\n");
        let bad_sums = format!("{bad_sha}  {archive_name}\n");

        let app = Router::new()
            .route(
                "/releases/latest",
                get({
                    let r = rel_json.clone();
                    move || async move { axum::Json(r) }
                }),
            )
            .route(
                "/releases/tags/v9.9.9",
                get({
                    let r = rel_json.clone();
                    move || async move { axum::Json(r) }
                }),
            )
            .route(
                "/bad/releases/latest",
                get({
                    let r = bad_rel_json.clone();
                    move || async move { axum::Json(r) }
                }),
            )
            .route(
                &format!("/dl/{archive_name}"),
                get({
                    let b = archive_bytes.clone();
                    move || async move { (StatusCode::OK, b) }
                }),
            )
            .route(
                "/dl/SHA256SUMS.txt",
                get({
                    let s = good_sums.clone();
                    move || async move { (StatusCode::OK, s) }
                }),
            )
            .route(
                "/dl/BADSUMS.txt",
                get({
                    let s = bad_sums.clone();
                    move || async move { (StatusCode::OK, s) }
                }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let target_bin = work.join("installed").join(bin_name);
        fs::create_dir_all(target_bin.parent().unwrap()).unwrap();
        fs::write(&target_bin, b"old-binary").unwrap();

        let status = tokio::task::spawn_blocking({
            let d = data_dir.clone();
            let u = base_url.clone();
            move || check_for_updates_with_url(&d, true, Some(&u))
        })
        .await
        .unwrap();
        assert!(status.update_available, "{status:?}");
        assert_eq!(status.latest_tag.as_deref(), Some("v9.9.9"));

        // Tampered checksum MUST fail closed and leave target untouched.
        let bad_err = tokio::task::spawn_blocking({
            let d = work.join("bad_data");
            let u = format!("{base_url}/bad");
            let tb = target_bin.clone();
            move || {
                apply_update_with_url(
                    &d,
                    &ApplyUpdateOptions {
                        target: "cli".into(),
                        target_cli_path: Some(tb),
                        ..ApplyUpdateOptions::default()
                    },
                    Some(&u),
                    |_, _| {},
                    || false,
                )
            }
        })
        .await
        .unwrap()
        .unwrap_err()
        .to_string();
        assert!(bad_err.contains("SHA-256"), "{bad_err}");
        assert_eq!(fs::read(&target_bin).unwrap(), b"old-binary");

        // Valid checksum replaces target binary atomically.
        let res = tokio::task::spawn_blocking({
            let d = data_dir.clone();
            let u = base_url.clone();
            let tb = target_bin.clone();
            move || {
                apply_update_with_url(
                    &d,
                    &ApplyUpdateOptions {
                        target: "cli".into(),
                        target_cli_path: Some(tb),
                        ..ApplyUpdateOptions::default()
                    },
                    Some(&u),
                    |_, _| {},
                    || false,
                )
            }
        })
        .await
        .unwrap()
        .unwrap();
        assert!(res.verified_sha256 && res.action_taken == "replaced_cli");
        assert!(fs::read_to_string(&target_bin).unwrap().contains("motions-new-v9.9.9"));

        server.abort();
        let _ = fs::remove_dir_all(&work);
    }
}
