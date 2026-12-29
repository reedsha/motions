//! Local `ffmpeg` / `ffprobe` video decoding preserving accurate timestamps,
//! plus pure-Rust image resize/letterbox/crop helpers (no OpenCV dependency).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use motions_core::BoundingBox;
use serde::Deserialize;

/// Suppresses console window popups when spawning helper binaries on Windows.
pub fn configure_hidden_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn tool_exe_name(base_name: &str) -> String {
    if cfg!(windows) {
        format!("{base_name}.exe")
    } else {
        base_name.to_string()
    }
}

fn find_in_dir_exact_or_prefixed(dir: &Path, base_name: &str) -> Option<PathBuf> {
    let exact = dir.join(tool_exe_name(base_name));
    if exact.is_file() {
        return Some(exact);
    }
    let prefix = format!("{base_name}-");
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path();
        if candidate.is_file()
            && let Some(name) = candidate.file_name().and_then(|n| n.to_str())
            && name.starts_with(&prefix)
            && (!cfg!(windows) || name.to_ascii_lowercase().ends_with(".exe"))
        {
            return Some(candidate);
        }
    }
    None
}

fn candidate_data_bin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(raw) = std::env::var_os("MOTIONS_DATA_DIR")
        && !raw.is_empty()
    {
        dirs.push(PathBuf::from(raw).join("bin"));
    }
    let app_root: Option<PathBuf> = {
        #[cfg(target_os = "macos")]
        {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join("Library").join("Application Support"))
        }
        #[cfg(windows)]
        {
            std::env::var_os("APPDATA")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        {
            std::env::var_os("XDG_DATA_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME")
                        .filter(|v| !v.is_empty())
                        .map(|h| PathBuf::from(h).join(".local").join("share"))
                })
        }
    };
    if let Some(root) = app_root {
        for name in ["org.motions.lab", "org.motions.workbench", "motions"] {
            dirs.push(root.join(name).join("bin"));
        }
    }
    dirs
}

/// Pure, race-free helper for locating `ffmpeg` / `ffprobe` across explicit override,
/// sibling/sidecar dirs, user `<data_dir>/bin`, and `PATH`.
pub fn find_media_tool_in(
    base_name: &str,
    env_override: Option<&Path>,
    exe_dirs: &[PathBuf],
    data_bin_dirs: &[PathBuf],
    path_var: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(p) = env_override
        && !p.as_os_str().is_empty()
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    for dir in exe_dirs {
        if let Some(found) = find_in_dir_exact_or_prefixed(dir, base_name) {
            return Some(found);
        }
        let origin_file = dir.join("motions-origin.txt");
        if let Ok(origin_raw) = fs::read_to_string(&origin_file) {
            let origin_dir = PathBuf::from(origin_raw.trim());
            if !origin_raw.trim().is_empty()
                && let Some(found) = find_in_dir_exact_or_prefixed(&origin_dir, base_name)
            {
                return Some(found);
            }
        }
    }
    for dir in data_bin_dirs {
        let exact = dir.join(tool_exe_name(base_name));
        if exact.is_file() {
            return Some(exact);
        }
    }
    if let Some(pv) = path_var {
        let exe_name = tool_exe_name(base_name);
        for dir in std::env::split_paths(pv) {
            let candidate = dir.join(&exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_media_tool(env_var: &str, base_name: &str) -> Option<PathBuf> {
    let env_override = std::env::var_os(env_var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut exe_dirs = Vec::new();
    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(parent) = current_exe.parent() {
            exe_dirs.push(parent.to_path_buf());
        }
        if let Ok(canon) = fs::canonicalize(&current_exe)
            && let Some(parent) = canon.parent()
            && !exe_dirs.iter().any(|d| d == parent)
        {
            exe_dirs.push(parent.to_path_buf());
        }
    }
    let data_bin_dirs = candidate_data_bin_dirs();
    let path_var = std::env::var_os("PATH");
    find_media_tool_in(
        base_name,
        env_override.as_deref(),
        &exe_dirs,
        &data_bin_dirs,
        path_var.as_deref(),
    )
}

/// Locates `ffmpeg` (explicit `MOTIONS_FFMPEG`, bundled sibling/sidecar, `<data_dir>/bin`, or `PATH`).
pub fn find_ffmpeg_binary() -> Option<PathBuf> {
    find_media_tool("MOTIONS_FFMPEG", "ffmpeg")
}

/// Locates `ffprobe` (explicit `MOTIONS_FFPROBE`, bundled sibling/sidecar, `<data_dir>/bin`, or `PATH`).
pub fn find_ffprobe_binary() -> Option<PathBuf> {
    find_media_tool("MOTIONS_FFPROBE", "ffprobe")
}

/// Video stream metadata returned by `ffprobe`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration_ms: u64,
    pub frame_count_est: Option<u64>,
}

/// One decoded RGB24 frame with media clock timestamp.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedFrame {
    pub frame_index: u64,
    pub timestamp_ms: u64,
    pub width: u32,
    pub height: u32,
    pub rgb24: Vec<u8>,
}

/// Mapping from letterboxed model input back to original image pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxTransform {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub src_w: f32,
    pub src_h: f32,
    pub dst_w: f32,
    pub dst_h: f32,
}

impl LetterboxTransform {
    /// Converts a point in letterboxed pixel space back to source pixel coordinates.
    pub fn unletterbox_point(&self, x: f32, y: f32) -> [f32; 2] {
        let sx = ((x - self.pad_x) / self.scale.max(1e-6)).clamp(0.0, self.src_w);
        let sy = ((y - self.pad_y) / self.scale.max(1e-6)).clamp(0.0, self.src_h);
        [sx, sy]
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
    nb_frames: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

/// Probes video dimensions, FPS, duration, and estimated frame count using `ffprobe`.
pub fn probe_video(path: &Path) -> Result<VideoMetadata> {
    if !path.exists() {
        bail!("video file does not exist: {}", path.display());
    }
    let ffprobe_bin = find_ffprobe_binary().unwrap_or_else(|| PathBuf::from("ffprobe"));
    let mut cmd = Command::new(ffprobe_bin);
    configure_hidden_command(&mut cmd);
    let output = cmd
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("failed to run ffprobe (is ffmpeg installed?)")?;

    if !output.status.success() {
        bail!(
            "ffprobe failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).context("parse ffprobe json output")?;
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .context("no video stream found in file")?;

    let width = stream.width.context("missing video width")?;
    let height = stream.height.context("missing video height")?;
    if width == 0 || height == 0 {
        bail!("invalid video dimensions {width}x{height}");
    }

    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_fraction)
        .filter(|&v| v.is_finite() && v > 0.0)
        .or_else(|| {
            stream
                .r_frame_rate
                .as_deref()
                .and_then(parse_fraction)
                .filter(|&v| v.is_finite() && v > 0.0)
        })
        .unwrap_or(30.0);

    let duration_s = stream
        .duration
        .as_deref()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            parsed
                .format
                .and_then(|f| f.duration)
                .and_then(|s| s.parse::<f64>().ok())
        })
        .filter(|&d| d.is_finite() && d >= 0.0)
        .unwrap_or(0.0);

    let frame_count_est = stream
        .nb_frames
        .as_deref()
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            if duration_s > 0.0 {
                Some((duration_s * fps as f64).round() as u64)
            } else {
                None
            }
        });

    Ok(VideoMetadata {
        width,
        height,
        fps,
        duration_ms: (duration_s * 1000.0).round() as u64,
        frame_count_est,
    })
}

/// Probes per-frame presentation timestamps (in milliseconds) using `ffprobe`.
/// Falls back to an empty vector if packet timestamps are unavailable.
pub fn probe_frame_timestamps_ms(path: &Path, max_frames: Option<usize>) -> Vec<u64> {
    let ffprobe_bin = find_ffprobe_binary().unwrap_or_else(|| PathBuf::from("ffprobe"));
    let mut cmd = Command::new(ffprobe_bin);
    configure_hidden_command(&mut cmd);
    let Ok(output) = cmd
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
    else {
        return Vec::new();
    };

    if !output.status.success() {
        return Vec::new();
    }

    let mut ts: Vec<u64> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim().trim_end_matches(',');
            let secs = trimmed.parse::<f64>().ok()?;
            if secs.is_finite() && secs >= 0.0 {
                Some((secs * 1000.0).round() as u64)
            } else {
                None
            }
        })
        .collect();

    // Presentation order can differ from packet decode order (B-frames).
    ts.sort_unstable();
    if let Some(limit) = max_frames {
        ts.truncate(limit);
    }
    ts
}

/// Decodes video frames into RGB24 buffers via `ffmpeg`, preserving accurate timestamps.
pub fn read_video_frames(
    path: &Path,
    max_frames: Option<usize>,
) -> Result<(VideoMetadata, Vec<DecodedFrame>)> {
    let meta = probe_video(path)?;
    let timestamps = probe_frame_timestamps_ms(path, max_frames);

    let frame_bytes = (meta.width as usize)
        .checked_mul(meta.height as usize)
        .and_then(|n| n.checked_mul(3))
        .context("frame byte size overflow")?;

    let ffmpeg_bin = find_ffmpeg_binary().unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let mut cmd = Command::new(ffmpeg_bin);
    configure_hidden_command(&mut cmd);
    let mut child = cmd
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg")?;

    let mut stdout = child.stdout.take().context("missing ffmpeg stdout")?;
    let mut frames = Vec::new();
    let mut prev_ts = 0u64;

    loop {
        if let Some(limit) = max_frames
            && frames.len() >= limit
        {
            let _ = child.kill();
            break;
        }

        let mut buf = vec![0u8; frame_bytes];
        match read_exact_or_eof(&mut stdout, &mut buf)? {
            true => {
                let idx = frames.len() as u64;
                let raw_ts = timestamps
                    .get(idx as usize)
                    .copied()
                    .unwrap_or_else(|| ((idx as f64) * 1000.0 / meta.fps.max(1.0) as f64).round() as u64);
                let ts_ms = raw_ts.max(prev_ts);
                prev_ts = ts_ms;

                frames.push(DecodedFrame {
                    frame_index: idx,
                    timestamp_ms: ts_ms,
                    width: meta.width,
                    height: meta.height,
                    rgb24: buf,
                });
            }
            false => break,
        }
    }

    let _ = child.wait();
    Ok((meta, frames))
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = reader.read(&mut buf[filled..]).context("read ffmpeg frame bytes")?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            bail!("truncated rgb24 frame from ffmpeg ({filled}/{} bytes)", buf.len());
        }
        filled += n;
    }
    Ok(true)
}

fn parse_fraction(s: &str) -> Option<f32> {
    let mut parts = s.trim().split('/');
    let num = parts.next()?.parse::<f64>().ok()?;
    let den = parts.next().unwrap_or("1").parse::<f64>().ok()?;
    if den.abs() < 1e-9 {
        return None;
    }
    let val = (num / den) as f32;
    val.is_finite().then_some(val)
}

/// Bilinear RGB24 resize from `src_w x src_h` to `dst_w x dst_h`.
pub fn resize_rgb_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;

        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - x0 as f32;

            let idx00 = (y0 * src_w + x0) * 3;
            let idx01 = (y0 * src_w + x1) * 3;
            let idx10 = (y1 * src_w + x0) * 3;
            let idx11 = (y1 * src_w + x1) * 3;
            let dst_idx = (dy * dst_w + dx) * 3;

            for c in 0..3 {
                let top = src[idx00 + c] as f32 * (1.0 - wx) + src[idx01 + c] as f32 * wx;
                let bot = src[idx10 + c] as f32 * (1.0 - wx) + src[idx11 + c] as f32 * wx;
                out[dst_idx + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Resizes an image preserving aspect ratio with constant gray padding (`114`).
pub fn letterbox_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<u8>, LetterboxTransform) {
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);
    let pad_x = (dst_w - new_w) / 2;
    let pad_y = (dst_h - new_h) / 2;

    let resized = resize_rgb_bilinear(src, src_w, src_h, new_w, new_h);
    let mut canvas = vec![114u8; dst_w * dst_h * 3];

    for y in 0..new_h {
        let src_off = y * new_w * 3;
        let dst_off = ((y + pad_y) * dst_w + pad_x) * 3;
        canvas[dst_off..dst_off + new_w * 3].copy_from_slice(&resized[src_off..src_off + new_w * 3]);
    }

    (
        canvas,
        LetterboxTransform {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            src_w: src_w as f32,
            src_h: src_h as f32,
            dst_w: dst_w as f32,
            dst_h: dst_h as f32,
        },
    )
}

/// Crops a bounding box (clamped to image bounds) and bilinearly resizes it to `dst_w x dst_h`.
pub fn crop_and_resize_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    crop: BoundingBox,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let x1 = (crop.x1.floor().max(0.0) as usize).min(src_w.saturating_sub(1));
    let y1 = (crop.y1.floor().max(0.0) as usize).min(src_h.saturating_sub(1));
    let x2 = (crop.x2.ceil().max((x1 + 1) as f32) as usize).min(src_w);
    let y2 = (crop.y2.ceil().max((y1 + 1) as f32) as usize).min(src_h);
    let cw = (x2 - x1).max(1);
    let ch = (y2 - y1).max(1);

    let mut cropped = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        let src_off = ((y1 + y) * src_w + x1) * 3;
        let dst_off = y * cw * 3;
        cropped[dst_off..dst_off + cw * 3].copy_from_slice(&src[src_off..src_off + cw * 3]);
    }
    resize_rgb_bilinear(&cropped, cw, ch, dst_w, dst_h)
}

/// Converts packed RGB24 `[H, W, 3]` bytes to normalized NCHW `f32 [1, 3, H, W]` in `[0.0, 1.0]`.
pub fn rgb_to_nchw_f32(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        let base = i * 3;
        out[i] = rgb[base] as f32 / 255.0;
        out[plane + i] = rgb[base + 1] as f32 / 255.0;
        out[2 * plane + i] = rgb[base + 2] as f32 / 255.0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_media_tool_respects_precedence_and_sidecar_names() {
        let base = std::env::temp_dir().join(format!(
            "motions_media_tool_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let exe_dir = base.join("exe");
        let origin_dir = base.join("origin");
        let data_bin = base.join("data_bin");
        let path_dir = base.join("path_dir");
        for d in [&exe_dir, &origin_dir, &data_bin, &path_dir] {
            fs::create_dir_all(d).unwrap();
        }

        let explicit = base.join("explicit-ffmpeg");
        let sidecar = exe_dir.join(if cfg!(windows) {
            "ffmpeg-x86_64-pc-windows-msvc.exe"
        } else {
            "ffmpeg-x86_64-unknown-linux-gnu"
        });
        let origin_tool = origin_dir.join(tool_exe_name("ffmpeg"));
        let data_tool = data_bin.join(tool_exe_name("ffmpeg"));
        let path_tool = path_dir.join(tool_exe_name("ffmpeg"));
        for f in [&explicit, &sidecar, &origin_tool, &data_tool, &path_tool] {
            fs::write(f, b"stub").unwrap();
        }
        fs::write(exe_dir.join("motions-origin.txt"), origin_dir.display().to_string()).unwrap();

        let path_os = path_dir.as_os_str();
        let exe_slice = std::slice::from_ref(&exe_dir);
        let data_slice = std::slice::from_ref(&data_bin);
        // 1. Explicit env override wins.
        assert_eq!(
            find_media_tool_in("ffmpeg", Some(&explicit), exe_slice, data_slice, Some(path_os)),
            Some(explicit.clone())
        );
        // 2. Sibling/sidecar next to exe wins over data_bin and PATH.
        assert_eq!(
            find_media_tool_in("ffmpeg", None, exe_slice, data_slice, Some(path_os)),
            Some(sidecar.clone())
        );
        // 3. motions-origin.txt directory wins when sidecar is removed from exe_dir.
        fs::remove_file(&sidecar).unwrap();
        assert_eq!(
            find_media_tool_in("ffmpeg", None, exe_slice, data_slice, Some(path_os)),
            Some(origin_tool.clone())
        );
        // 4. <data_dir>/bin wins over PATH.
        fs::remove_file(&origin_tool).unwrap();
        assert_eq!(
            find_media_tool_in("ffmpeg", None, exe_slice, data_slice, Some(path_os)),
            Some(data_tool.clone())
        );
        // 5. Falls back to PATH.
        fs::remove_file(&data_tool).unwrap();
        assert_eq!(
            find_media_tool_in("ffmpeg", None, exe_slice, data_slice, Some(path_os)),
            Some(path_tool)
        );
        // 6. None when absent everywhere.
        assert_eq!(
            find_media_tool_in("ffprobe", None, exe_slice, data_slice, Some(path_os)),
            None
        );

        let _ = fs::remove_dir_all(&base);
    }
}
