//! Evidence engine: builds a fixed-layout "task card" per detected repetition.
//!
//! Code measures (rep boundaries, keyframes, angles, metrics from `motions-core`);
//! the LLM judges later. Each card lives at
//! `<data_dir>/label_tasks/<video_id>_r<index>/` and contains `grid.png`,
//! `chart.png`, `metrics.json`, `task.json`, best-effort `clip.mp4`, and optional
//! `reference.png` copied from the reference video's first rep grid.
//!
//! All images and JSON files are deterministic: no wall-clock timestamps, stable
//! iteration order (`BTreeMap`), and pure-Rust PNG encoding via `image`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use ab_glyph::{FontArc, PxScale};
use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, imageops};
use imageproc::drawing::{
    draw_filled_circle_mut, draw_filled_rect_mut, draw_hollow_circle_mut, draw_line_segment_mut,
    draw_text_mut, text_size,
};
use imageproc::rect::Rect;
use motions_core::{
    BoundingBox, CoordinateSpace, DisplayAngles, DotTable, DotTableFrame, ExerciseId, KeyframePhase,
    RepFinderConfig, RepMetrics, RepSegment, SkeletonId, Split, compute_display_angles,
    compute_rep_metrics, find_reps, pick_keyframes,
};
use motions_inference::{probe_video, read_dot_table};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rubrics::{evaluate_code_faults, load_rubric};
use crate::state::VideoEntry;

/// File names a client may download from a task card directory.
pub const ALLOWED_CARD_FILES: [&str; 6] = [
    "grid.png",
    "chart.png",
    "reference.png",
    "clip.mp4",
    "metrics.json",
    "task.json",
];

/// Tile width in pixels (`~360px` wide per prompt).
pub const TILE_W: u32 = 360;
/// Tile image area height in pixels (square image area keeps aspect 1:1).
pub const TILE_IMG_H: u32 = 360;
/// Caption bar height below each tile image.
pub const CAPTION_H: u32 = 74;
/// Grid column count.
pub const GRID_COLS: usize = 3;
/// Chart canvas dimensions.
pub const CHART_W: u32 = 1000;
pub const CHART_H: u32 = 360;

const TILE_H: u32 = TILE_IMG_H + CAPTION_H;
const GRID_GAP: u32 = 8;
const GRID_PAD: u32 = 8;
const GRID_HEADER_H: u32 = 46;
const CROP_PAD_RATIO: f32 = 0.15;

/// Serde types stored inside each card.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TiledKeyframe {
    /// 1-based tile number shown on `grid.png` and `chart.png` (LLM cites as `evidence_frame`).
    pub tile: usize,
    pub frame_index: u64,
    pub timestamp_ms: u64,
    pub phase: KeyframePhase,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepCardMetrics {
    pub rep: RepSegment,
    pub metrics: RepMetrics,
    pub keyframes: Vec<TiledKeyframe>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardFiles {
    pub grid: String,
    pub chart: String,
    pub metrics: String,
    pub clip: Option<String>,
    pub reference: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotSureFlags {
    pub low_confidence_fraction: f32,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepTaskCard {
    pub task_version: u32,
    pub rep_id: String,
    pub video_id: String,
    pub exercise_id: String,
    pub person_id: String,
    pub split: Split,
    pub camera_view: Option<String>,
    pub dataset: Option<String>,
    pub licence: Option<String>,
    pub rep: RepSegment,
    pub files: CardFiles,
    pub not_sure: NotSureFlags,
    pub rubric: Option<serde_json::Value>,
    pub warnings: Vec<String>,
    pub card_sha256: String,
}

#[derive(Debug, Clone)]
pub struct BuildVideoOptions {
    pub keyframes: usize,
    pub overwrite: bool,
    pub finder: RepFinderConfig,
}

impl Default for BuildVideoOptions {
    fn default() -> Self {
        Self {
            keyframes: motions_core::DEFAULT_KEYFRAMES,
            overwrite: false,
            finder: RepFinderConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoBuildSummary {
    pub video_id: String,
    pub reps_found: usize,
    pub cards_built: usize,
    pub cards_skipped: usize,
    pub warnings: Vec<String>,
}

/// Stateful builder holding a per-exercise reference-grid cache so a reference
/// video's first rep grid is rendered once and reused across cards in one job.
pub struct EvidenceBuilder {
    pub data_dir: PathBuf,
    pub opts: BuildVideoOptions,
    pub repo_root: Option<PathBuf>,
    ref_cache: BTreeMap<String, std::result::Result<Option<Vec<u8>>, String>>,
}

impl EvidenceBuilder {
    pub fn new(data_dir: PathBuf, opts: BuildVideoOptions) -> Self {
        Self {
            data_dir,
            opts,
            repo_root: None,
            ref_cache: BTreeMap::new(),
        }
    }

    /// Sets the repository root used to locate `<repo_root>/rubrics/<exercise>.json`.
    pub fn with_repo_root(mut self, repo_root: PathBuf) -> Self {
        self.repo_root = Some(repo_root);
        self
    }

    pub fn rubrics_dir(&self) -> PathBuf {
        if let Some(root) = &self.repo_root {
            return root.join("rubrics");
        }
        let cwd_rubrics = PathBuf::from("rubrics");
        if cwd_rubrics.is_dir() {
            return cwd_rubrics;
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("rubrics")
    }

    pub fn label_tasks_dir(&self) -> PathBuf {
        self.data_dir.join("label_tasks")
    }

    pub fn build_for_video(
        &mut self,
        video: &VideoEntry,
        all_videos: &[VideoEntry],
    ) -> Result<VideoBuildSummary> {
        let exercise = parse_card_exercise(&video.exercise_id).ok_or_else(|| {
            anyhow::anyhow!(
                "Video '{}' has unsupported exercise_id '{}'. Supported exercises: squat, glute_bridge, bird_dog.",
                video.video_id,
                video.exercise_id
            )
        })?;
        if !is_safe_component(&video.video_id) {
            bail!("video_id '{}' contains unsafe path characters", video.video_id);
        }
        let dot_path_str = video.dot_table_path.as_deref().filter(|p| !p.trim().is_empty());
        let Some(dot_path_str) = dot_path_str else {
            bail!(
                "Video '{}' has no dot table extracted yet. Run dot extraction before proposing reps.",
                video.video_id
            );
        };
        let dot_path = PathBuf::from(dot_path_str);
        if !dot_path.is_file() {
            bail!(
                "Dot table file for video '{}' does not exist on disk: {}. Re-run dot extraction.",
                video.video_id,
                dot_path.display()
            );
        }
        let video_path = PathBuf::from(&video.local_path);
        if !video_path.is_file() {
            bail!(
                "Video file for '{}' does not exist on disk: {}",
                video.video_id,
                video_path.display()
            );
        }

        let table = read_dot_table(&dot_path)
            .with_context(|| format!("load dot table for video '{}'", video.video_id))?;
        let segments = find_reps(&table, exercise, &self.opts.finder);
        let mut summary = VideoBuildSummary {
            video_id: video.video_id.clone(),
            reps_found: segments.len(),
            ..VideoBuildSummary::default()
        };

        for seg in &segments {
            let rep_id = format!("{}_r{}", video.video_id, seg.index);
            let dir = self.label_tasks_dir().join(&rep_id);
            let task_path = dir.join("task.json");
            if task_path.is_file() && !self.opts.overwrite {
                summary.cards_skipped += 1;
                continue;
            }

            let built = self.build_one_card(video, exercise, &table, seg, &dir, all_videos)?;
            summary.warnings.extend(built.warnings.iter().map(|w| {
                format!("{}: {}", rep_id, w)
            }));
            summary.cards_built += 1;
        }

        // When overwriting, remove stale higher-index card folders from previous runs.
        if self.opts.overwrite {
            self.remove_stale_card_dirs(&video.video_id, segments.len())?;
        }

        Ok(summary)
    }

    fn remove_stale_card_dirs(&self, video_id: &str, keep_count: usize) -> Result<()> {
        let root = self.label_tasks_dir();
        if !root.is_dir() {
            return Ok(());
        }
        let prefix = format!("{video_id}_r");
        for entry in fs::read_dir(&root).with_context(|| format!("read {}", root.display()))? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(suffix) = name.strip_prefix(&prefix)
                && !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit())
                && let Ok(idx) = suffix.parse::<usize>()
                && idx >= keep_count
                && entry.path().is_dir()
            {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        Ok(())
    }

    fn build_one_card(
        &mut self,
        video: &VideoEntry,
        exercise: ExerciseId,
        table: &DotTable,
        seg: &RepSegment,
        dir: &Path,
        all_videos: &[VideoEntry],
    ) -> Result<RepTaskCard> {
        fs::create_dir_all(dir).with_context(|| format!("create card dir {}", dir.display()))?;
        let rep_id = dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("{}_r{}", video.video_id, seg.index));

        let skeleton = table.header.skeleton_id;
        let mut warnings: Vec<String> = Vec::new();

        let raw_keyframes = pick_keyframes(
            seg,
            &table.frames,
            skeleton,
            &self.opts.finder,
            self.opts.keyframes,
        );
        let tiled_keyframes: Vec<TiledKeyframe> = raw_keyframes
            .iter()
            .enumerate()
            .map(|(i, kf)| TiledKeyframe {
                tile: i + 1,
                frame_index: kf.frame_index,
                timestamp_ms: kf.timestamp_ms,
                phase: kf.phase,
            })
            .collect();

        // 1. grid.png
        let grid_png = render_rep_grid(
            &video.local_path,
            video.width,
            video.height,
            table,
            exercise,
            video.camera_view.as_deref(),
            seg,
            &tiled_keyframes,
            self.opts.finder.min_keypoint_score,
            &mut warnings,
        )?;

        // 2. chart.png
        let chart_png = render_rep_chart(table, exercise, seg, &tiled_keyframes, &self.opts.finder)?;

        // 3. metrics.json (computed before task.json; task.json hashes these exact bytes)
        let rep_metrics = compute_rep_metrics(seg, &table.frames, skeleton, &self.opts.finder);
        let not_sure = compute_not_sure(table, seg, &rep_metrics, &self.opts.finder);

        // Attach rubric checklist + pre-computed code faults when a rubric exists.
        // Rubric content is not part of card_sha256 (which hashes images + metrics.json),
        // so card_sha256 remains purely a function of the visual/numeric card evidence.
        let rubric_json = match build_task_rubric_json(&self.rubrics_dir(), &video.exercise_id, seg, &rep_metrics) {
            Ok(v) => v,
            Err(err_msg) => {
                warnings.push(format!("Rubric for '{}' omitted: {}", video.exercise_id, err_msg));
                None
            }
        };
        let card_metrics = RepCardMetrics {
            rep: seg.clone(),
            metrics: rep_metrics,
            keyframes: tiled_keyframes.clone(),
        };
        let mut metrics_json = serde_json::to_vec_pretty(&card_metrics).context("serialize metrics.json")?;
        metrics_json.push(b'\n');

        // 4. clip.mp4 (best effort)
        let clip_tmp = dir.join("clip.part.mp4");
        let clip_final = dir.join("clip.mp4");
        let _ = fs::remove_file(&clip_tmp);
        let clip_path_in_json = match extract_rep_clip(
            Path::new(&video.local_path),
            &clip_tmp,
            seg.start_ms,
            seg.end_ms,
            table.header.width.max(video.width),
            table.header.height.max(video.height),
        ) {
            Ok(()) => match fs::rename(&clip_tmp, &clip_final) {
                Ok(()) => Some("clip.mp4".to_string()),
                Err(e) => {
                    warnings.push(format!("Clip was encoded but could not be moved into place: {e}"));
                    None
                }
            },
            Err(e) => {
                let _ = fs::remove_file(&clip_tmp);
                warnings.push(format!("Clip video not generated (best-effort): {}", brief_err(&e)));
                None
            }
        };

        // 5. reference.png (build reference grid first, cached per exercise)
        let ref_result = self.reference_grid_for(&video.exercise_id, exercise, all_videos);
        let reference_name_in_json = match ref_result {
            Ok(Some(ref_bytes)) => {
                fs::write(dir.join("reference.png"), ref_bytes)
                    .context("write reference.png")?;
                Some("reference.png".to_string())
            }
            Ok(None) => {
                // No reference video configured for this exercise -> reference is simply null.
                let _ = fs::remove_file(dir.join("reference.png"));
                None
            }
            Err(warn) => {
                warnings.push(warn);
                let _ = fs::remove_file(dir.join("reference.png"));
                None
            }
        };

        // Write deterministic byte payloads.
        fs::write(dir.join("grid.png"), &grid_png).context("write grid.png")?;
        fs::write(dir.join("chart.png"), &chart_png).context("write chart.png")?;
        fs::write(dir.join("metrics.json"), &metrics_json).context("write metrics.json")?;

        let mut hasher = Sha256::new();
        hasher.update(&grid_png);
        hasher.update(&chart_png);
        hasher.update(&metrics_json);
        let card_sha256 = format!("{:x}", hasher.finalize());

        let card = RepTaskCard {
            task_version: 1,
            rep_id,
            video_id: video.video_id.clone(),
            exercise_id: video.exercise_id.clone(),
            person_id: video.person_id.clone(),
            split: video.split,
            camera_view: video.camera_view.clone(),
            dataset: video.dataset.clone(),
            licence: video.licence.clone(),
            rep: seg.clone(),
            files: CardFiles {
                grid: "grid.png".to_string(),
                chart: "chart.png".to_string(),
                metrics: "metrics.json".to_string(),
                clip: clip_path_in_json,
                reference: reference_name_in_json,
            },
            not_sure,
            rubric: rubric_json,
            warnings,
            card_sha256,
        };

        // Write task.json LAST via atomic rename: its presence marks a complete card.
        let tmp_task = dir.join("task.json.tmp");
        let mut task_bytes = serde_json::to_vec_pretty(&card).context("serialize task.json")?;
        task_bytes.push(b'\n');
        fs::write(&tmp_task, &task_bytes).context("write task.json.tmp")?;
        fs::rename(&tmp_task, dir.join("task.json")).context("rename task.json")?;

        Ok(card)
    }

    fn reference_grid_for(
        &mut self,
        exercise_key: &str,
        exercise: ExerciseId,
        all_videos: &[VideoEntry],
    ) -> std::result::Result<Option<Vec<u8>>, String> {
        if let Some(cached) = self.ref_cache.get(exercise_key) {
            return cached.clone();
        }

        let result = self.compute_reference_grid(exercise_key, exercise, all_videos);
        self.ref_cache.insert(exercise_key.to_string(), result.clone());
        result
    }

    fn compute_reference_grid(
        &self,
        exercise_key: &str,
        exercise: ExerciseId,
        all_videos: &[VideoEntry],
    ) -> std::result::Result<Option<Vec<u8>>, String> {
        let mut refs: Vec<&VideoEntry> = all_videos
            .iter()
            .filter(|v| {
                v.is_reference
                    && v.exercise_id == exercise_key
                    && v.dot_table_path.as_deref().is_some_and(|p| Path::new(p).is_file())
            })
            .collect();
        refs.sort_by(|a, b| a.video_id.cmp(&b.video_id));
        let Some(ref_video) = refs.first() else {
            return Ok(None);
        };
        let Some(dot_path) = ref_video.dot_table_path.as_deref() else {
            return Err("Reference video has no dot table path.".to_string());
        };
        let ref_table = read_dot_table(Path::new(dot_path))
            .map_err(|e| format!("Could not read reference video dot table: {}", brief_err(&e)))?;
        let reps = find_reps(&ref_table, exercise, &self.opts.finder);
        let Some(first_rep) = reps.first() else {
            return Err(format!(
                "Reference video '{}' had no detectable first rep; reference.png omitted.",
                ref_video.video_id
            ));
        };
        let ref_kfs = pick_keyframes(
            first_rep,
            &ref_table.frames,
            ref_table.header.skeleton_id,
            &self.opts.finder,
            self.opts.keyframes,
        );
        let tiled: Vec<TiledKeyframe> = ref_kfs
            .iter()
            .enumerate()
            .map(|(i, kf)| TiledKeyframe {
                tile: i + 1,
                frame_index: kf.frame_index,
                timestamp_ms: kf.timestamp_ms,
                phase: kf.phase,
            })
            .collect();
        let mut ref_warnings = Vec::new();
        let png = render_rep_grid(
            &ref_video.local_path,
            ref_video.width,
            ref_video.height,
            &ref_table,
            exercise,
            ref_video.camera_view.as_deref(),
            first_rep,
            &tiled,
            self.opts.finder.min_keypoint_score,
            &mut ref_warnings,
        )
        .map_err(|e| format!("Could not render reference grid: {}", brief_err(&e)))?;
        Ok(Some(png))
    }
}

/// One-shot convenience wrapper around [`EvidenceBuilder`] for a single video.
pub fn build_cards_for_video(
    data_dir: &Path,
    video: &VideoEntry,
    all_videos: &[VideoEntry],
    opts: &BuildVideoOptions,
) -> Result<VideoBuildSummary> {
    let mut builder = EvidenceBuilder::new(data_dir.to_path_buf(), opts.clone());
    builder.build_for_video(video, all_videos)
}

/// Builds the `rubric` payload embedded into `task.json`: compact header, full `faults`
/// checklist, and pre-computed deterministic `code_faults` results.
pub fn build_task_rubric_json(
    rubrics_dir: &Path,
    exercise_id: &str,
    seg: &RepSegment,
    metrics: &RepMetrics,
) -> std::result::Result<Option<serde_json::Value>, String> {
    let rubric = load_rubric(rubrics_dir, exercise_id).map_err(|e| format!("{e:#}"))?;
    let Some(r) = rubric else {
        return Ok(None);
    };
    let code_faults = evaluate_code_faults(&r, seg, metrics);
    let llm_faults_to_answer = r.active_llm_fault_ids();
    Ok(Some(serde_json::json!({
        "exercise_id": r.exercise_id,
        "rubric_version": r.rubric_version,
        "title": r.title,
        "summary": r.summary,
        "faults": r.faults,
        "code_faults": code_faults,
        "llm_faults_to_answer": llm_faults_to_answer,
    })))
}

pub fn parse_card_exercise(exercise_id: &str) -> Option<ExerciseId> {
    match exercise_id.trim() {
        "squat" => Some(ExerciseId::Squat),
        "glute_bridge" => Some(ExerciseId::GluteBridge),
        "bird_dog" => Some(ExerciseId::BirdDog),
        _ => None,
    }
}

pub fn is_allowed_card_file(name: &str) -> bool {
    ALLOWED_CARD_FILES.contains(&name)
}

fn is_safe_component(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && !s.contains("..")
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CardFileError {
    BadRequest(String),
    NotFound(String),
}

/// Resolves a card file path safely, enforcing the allowlist and rejecting path traversal.
pub fn resolve_card_file(
    data_dir: &Path,
    rep_id: &str,
    name: &str,
) -> std::result::Result<PathBuf, CardFileError> {
    if !is_allowed_card_file(name) {
        return Err(CardFileError::BadRequest(format!(
            "File '{name}' is not allowed. Allowed names: {}",
            ALLOWED_CARD_FILES.join(", ")
        )));
    }
    if !is_safe_component(rep_id) || !rep_id.contains("_r") {
        return Err(CardFileError::BadRequest(
            "Invalid rep_id: must be a card folder name like '<video_id>_r0' without path characters."
                .to_string(),
        ));
    }

    let root = data_dir.join("label_tasks");
    let candidate = root.join(rep_id).join(name);
    if !candidate.is_file() {
        return Err(CardFileError::NotFound(format!(
            "Card file not found for rep '{rep_id}': {name}"
        )));
    }

    // Canonicalization guard against symlinks escaping label_tasks.
    let canonical_root = fs::canonicalize(&root)
        .map_err(|_| CardFileError::NotFound("label_tasks directory does not exist".to_string()))?;
    let canonical_candidate = fs::canonicalize(&candidate).map_err(|_| {
        CardFileError::NotFound(format!("Card file not accessible for rep '{rep_id}'"))
    })?;
    if !canonical_candidate.starts_with(&canonical_root) {
        return Err(CardFileError::BadRequest(
            "Resolved card file path escapes label_tasks directory".to_string(),
        ));
    }
    Ok(canonical_candidate)
}

/// Returns true when at least one completed rep card folder exists for `video_id`.
pub fn video_has_rep_cards(data_dir: &Path, video_id: &str) -> bool {
    let root = data_dir.join("label_tasks");
    let Ok(entries) = fs::read_dir(&root) else {
        return false;
    };
    let prefix = format!("{video_id}_r");
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(suffix) = name.strip_prefix(&prefix)
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
            && entry.path().join("task.json").is_file()
        {
            return true;
        }
    }
    false
}

/// Lists `task.json` objects for all cards (optionally filtered by `video_id`), sorted by video and rep index.
pub fn list_task_cards(data_dir: &Path, video_id: Option<&str>) -> Result<Vec<serde_json::Value>> {
    let root = data_dir.join("label_tasks");
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut cards = Vec::new();
    for entry in fs::read_dir(&root).with_context(|| format!("read {}", root.display()))? {
        let entry = entry?;
        if !entry.path().is_dir() {
            continue;
        }
        let task_path = entry.path().join("task.json");
        if !task_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&task_path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if let Some(want) = video_id
            && val.get("video_id").and_then(|v| v.as_str()) != Some(want)
        {
            continue;
        }
        cards.push(val);
    }
    cards.sort_by(|a, b| {
        let av = a.get("video_id").and_then(|v| v.as_str()).unwrap_or("");
        let bv = b.get("video_id").and_then(|v| v.as_str()).unwrap_or("");
        let ai = a.pointer("/rep/index").and_then(|v| v.as_u64()).unwrap_or(0);
        let bi = b.pointer("/rep/index").and_then(|v| v.as_u64()).unwrap_or(0);
        (av, ai).cmp(&(bv, bi))
    });
    Ok(cards)
}

fn brief_err(err: &anyhow::Error) -> String {
    let s = format!("{err:#}").replace(['\n', '\r'], " ");
    s.chars().take(240).collect()
}

// ---------------------------------------------------------------------------
// Pure geometry / layout helpers (unit-tested)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridLayout {
    pub cols: usize,
    pub rows: usize,
    pub tile_w: u32,
    pub tile_h: u32,
    pub header_h: u32,
    pub gap: u32,
    pub pad: u32,
    pub total_w: u32,
    pub total_h: u32,
}

pub fn compute_grid_layout(n_keyframes: usize) -> GridLayout {
    let cols = GRID_COLS;
    let rows = n_keyframes.max(1).div_ceil(cols);
    let cols_u32 = cols as u32;
    let rows_u32 = rows as u32;
    let total_w = GRID_PAD * 2 + cols_u32 * TILE_W + (cols_u32 - 1) * GRID_GAP;
    let total_h = GRID_HEADER_H
        + GRID_PAD * 2
        + rows_u32 * TILE_H
        + (rows_u32.saturating_sub(1)) * GRID_GAP;
    GridLayout {
        cols,
        rows,
        tile_w: TILE_W,
        tile_h: TILE_H,
        header_h: GRID_HEADER_H,
        gap: GRID_GAP,
        pad: GRID_PAD,
        total_w,
        total_h,
    }
}

/// Top-left pixel `(x, y)` of tile image `tile_idx_0based` on the grid canvas.
pub fn tile_origin(layout: &GridLayout, tile_idx_0based: usize) -> (u32, u32) {
    let col = (tile_idx_0based % layout.cols) as u32;
    let row = (tile_idx_0based / layout.cols) as u32;
    let x = layout.pad + col * (layout.tile_w + layout.gap);
    let y = layout.header_h + layout.pad + row * (layout.tile_h + layout.gap);
    (x, y)
}

/// Computes one common crop rectangle for all tiles of a rep:
/// union of per-frame person boxes, padded by `pad_ratio` per side, adjusted to
/// `aspect_w_over_h`, and clamped inside `[0, video_w] x [0, video_h]`.
pub fn compute_rep_crop_rect(
    boxes: &[BoundingBox],
    video_w: u32,
    video_h: u32,
    pad_ratio: f32,
    aspect_w_over_h: f32,
) -> CropRect {
    let vw = video_w.max(1) as f32;
    let vh = video_h.max(1) as f32;
    let valid: Vec<BoundingBox> = boxes
        .iter()
        .copied()
        .filter(|b| b.is_finite() && b.width() >= 1.0 && b.height() >= 1.0)
        .collect();

    if valid.is_empty() {
        // Full-frame crop with target aspect fitted inside.
        let aspect = if aspect_w_over_h.is_finite() && aspect_w_over_h > 0.0 {
            aspect_w_over_h
        } else {
            1.0
        };
        let mut cw = vw;
        let mut ch = vh;
        if cw / ch > aspect {
            cw = ch * aspect;
        } else {
            ch = cw / aspect;
        }
        let w = (cw.round() as u32).clamp(1, video_w.max(1));
        let h = (ch.round() as u32).clamp(1, video_h.max(1));
        return CropRect {
            x: ((vw - w as f32) * 0.5).round().max(0.0) as u32,
            y: ((vh - h as f32) * 0.5).round().max(0.0) as u32,
            w,
            h,
        };
    }

    let ux1 = valid.iter().map(|b| b.x1).fold(f32::INFINITY, f32::min);
    let uy1 = valid.iter().map(|b| b.y1).fold(f32::INFINITY, f32::min);
    let ux2 = valid.iter().map(|b| b.x2).fold(f32::NEG_INFINITY, f32::max);
    let uy2 = valid.iter().map(|b| b.y2).fold(f32::NEG_INFINITY, f32::max);

    let pad = pad_ratio.max(0.0);
    let mut cw = (ux2 - ux1).max(8.0) * (1.0 + 2.0 * pad);
    let mut ch = (uy2 - uy1).max(8.0) * (1.0 + 2.0 * pad);
    let aspect = if aspect_w_over_h.is_finite() && aspect_w_over_h > 0.0 {
        aspect_w_over_h
    } else {
        1.0
    };
    if cw / ch > aspect {
        ch = cw / aspect;
    } else {
        cw = ch * aspect;
    }

    // Clamp each dimension independently to the frame bounds so expanding for
    // aspect never shrinks the crop below the padded person union.
    cw = cw.min(vw);
    ch = ch.min(vh);

    let cx = (ux1 + ux2) * 0.5;
    let cy = (uy1 + uy2) * 0.5;
    let x0 = (cx - cw * 0.5).clamp(0.0, (vw - cw).max(0.0));
    let y0 = (cy - ch * 0.5).clamp(0.0, (vh - ch).max(0.0));

    let w = (cw.round() as u32).clamp(1, video_w.max(1));
    let h = (ch.round() as u32).clamp(1, video_h.max(1));
    let x = (x0.round() as u32).min(video_w.max(1) - w);
    let y = (y0.round() as u32).min(video_h.max(1) - h);
    CropRect { x, y, w, h }
}

// ---------------------------------------------------------------------------
// Fonts & text drawing helpers
// ---------------------------------------------------------------------------

fn regular_font() -> &'static FontArc {
    static FONT: OnceLock<FontArc> = OnceLock::new();
    FONT.get_or_init(|| {
        FontArc::try_from_slice(include_bytes!("../assets/fonts/DejaVuSans.ttf"))
            .expect("embedded DejaVuSans.ttf is valid")
    })
}

fn bold_font() -> &'static FontArc {
    static FONT: OnceLock<FontArc> = OnceLock::new();
    FONT.get_or_init(|| {
        FontArc::try_from_slice(include_bytes!("../assets/fonts/DejaVuSans-Bold.ttf"))
            .expect("embedded DejaVuSans-Bold.ttf is valid")
    })
}

#[allow(clippy::too_many_arguments)]
fn draw_text_fitted(
    canvas: &mut RgbImage,
    font: &FontArc,
    scale: f32,
    color: Rgb<u8>,
    x: u32,
    y: u32,
    max_w: u32,
    text: &str,
) {
    let mut s = scale;
    while s > 9.0 && text_size(PxScale::from(s), font, text).0 > max_w {
        s -= 0.5;
    }
    draw_text_mut(canvas, color, x as i32, y as i32, PxScale::from(s), font, text);
}

fn draw_text_right_aligned(
    canvas: &mut RgbImage,
    font: &FontArc,
    scale: f32,
    color: Rgb<u8>,
    right_x: u32,
    y: u32,
    text: &str,
) {
    let w = text_size(PxScale::from(scale), font, text).0;
    let x = right_x.saturating_sub(w);
    draw_text_mut(canvas, color, x as i32, y as i32, PxScale::from(scale), font, text);
}

fn encode_png(img: &RgbImage) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut cursor, ImageFormat::Png)
        .context("encode PNG bytes")?;
    Ok(cursor.into_inner())
}

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------

fn kp_pixel(kp: &motions_core::Keypoint, space: CoordinateSpace, w: u32, h: u32) -> [f32; 2] {
    match space {
        CoordinateSpace::Pixels => [kp.x, kp.y],
        CoordinateSpace::Normalized01 => [kp.x * w as f32, kp.y * h as f32],
    }
}

fn frame_person_pixel_bbox(
    frame: &DotTableFrame,
    space: CoordinateSpace,
    w: u32,
    h: u32,
    min_score: f32,
) -> Option<BoundingBox> {
    let mut pts: Vec<[f32; 2]> = Vec::new();
    for kp in &frame.keypoints {
        if kp.is_finite() && kp.score >= min_score {
            let p = kp_pixel(kp, space, w, h);
            if p[0].is_finite() && p[1].is_finite() {
                pts.push(p);
            }
        }
    }
    let mut bbox = if !pts.is_empty() {
        let x1 = pts.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let y1 = pts.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let x2 = pts.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let y2 = pts.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        Some(BoundingBox::new(x1, y1, x2, y2, 1.0))
    } else {
        frame.person_bbox.map(|b| match space {
            CoordinateSpace::Pixels => b,
            CoordinateSpace::Normalized01 => {
                BoundingBox::new(b.x1 * w as f32, b.y1 * h as f32, b.x2 * w as f32, b.y2 * h as f32, b.score)
            }
        })
    };
    if let (Some(b), Some(raw)) = (bbox.as_mut(), frame.person_bbox) {
        let rb = match space {
            CoordinateSpace::Pixels => raw,
            CoordinateSpace::Normalized01 => {
                BoundingBox::new(raw.x1 * w as f32, raw.y1 * h as f32, raw.x2 * w as f32, raw.y2 * h as f32, raw.score)
            }
        };
        if rb.is_finite() && rb.width() >= 1.0 && rb.height() >= 1.0 {
            b.x1 = b.x1.min(rb.x1);
            b.y1 = b.y1.min(rb.y1);
            b.x2 = b.x2.max(rb.x2);
            b.y2 = b.y2.max(rb.y2);
        }
    }
    bbox.filter(|b| b.width() >= 1.0 && b.height() >= 1.0)
}

// ---------------------------------------------------------------------------
// Frame extraction via ffmpeg + `image` PNG decoding
// ---------------------------------------------------------------------------

fn format_seconds(ms: u64) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

fn extract_frame_at_ms(video_path: &Path, ts_ms: u64, duration_ms: u64) -> Result<RgbImage> {
    let clamped = if duration_ms > 0 {
        ts_ms.min(duration_ms.saturating_sub(1))
    } else {
        ts_ms
    };
    let sec = format_seconds(clamped);

    let ffmpeg_bin =
        motions_inference::find_ffmpeg_binary().unwrap_or_else(|| PathBuf::from("ffmpeg"));

    // 1. Fast input seek with exact timestamp decode up to `sec`.
    let mut cmd1 = Command::new(&ffmpeg_bin);
    motions_inference::configure_hidden_command(&mut cmd1);
    let out = cmd1
        .args(["-v", "error", "-ss", &sec, "-i"])
        .arg(video_path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    if let Ok(out) = &out
        && out.status.success()
        && !out.stdout.is_empty()
        && let Ok(img) = image::load_from_memory_with_format(&out.stdout, ImageFormat::Png)
    {
        return Ok(img.into_rgb8());
    }

    // 2. Fallback: decode from start up to first frame with t >= sec (handles exact EOF seeks).
    let filter = format!("select=gte(t\\,{sec})");
    let mut cmd2 = Command::new(&ffmpeg_bin);
    motions_inference::configure_hidden_command(&mut cmd2);
    let out2 = cmd2
        .args(["-v", "error", "-i"])
        .arg(video_path)
        .args(["-vf", &filter, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("spawn ffmpeg for frame extraction")?;

    if out2.status.success()
        && !out2.stdout.is_empty()
        && let Ok(img) = image::load_from_memory_with_format(&out2.stdout, ImageFormat::Png)
    {
        return Ok(img.into_rgb8());
    }

    let stderr = String::from_utf8_lossy(&out2.stderr);
    bail!(
        "ffmpeg could not decode frame at {}s: {}",
        sec,
        stderr.trim().chars().take(160).collect::<String>()
    );
}

fn extract_rep_clip(
    video_path: &Path,
    out_mp4: &Path,
    start_ms: u64,
    end_ms: u64,
    orig_w: u32,
    orig_h: u32,
) -> Result<()> {
    let duration_ms = end_ms.saturating_sub(start_ms).max(120);
    let start_s = format_seconds(start_ms);
    let dur_s = format_seconds(duration_ms);

    let oh0 = orig_h.clamp(2, 640);
    let out_h = if oh0.is_multiple_of(2) { oh0 } else { oh0 - 1 };
    let raw_w = ((orig_w.max(2) as f64 * out_h as f64) / orig_h.max(2) as f64).round() as u32;
    let rw = raw_w.max(2);
    let out_w = if rw.is_multiple_of(2) { rw } else { rw - 1 }.max(2);
    let vf = format!("scale={out_w}:{out_h}");

    let ffmpeg_bin =
        motions_inference::find_ffmpeg_binary().unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let mut cmd = Command::new(&ffmpeg_bin);
    motions_inference::configure_hidden_command(&mut cmd);
    let out = cmd
        .args(["-y", "-v", "error", "-ss", &start_s, "-i"])
        .arg(video_path)
        .args(["-t", &dur_s, "-vf", &vf])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-an",
            "-movflags",
            "+faststart",
        ])
        .arg(out_mp4)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("spawn ffmpeg for rep clip")?;

    if out.status.success() && out_mp4.is_file() {
        return Ok(());
    }

    // Fallback to mpeg4 so LGPL-only static ffmpeg builds without libx264 still succeed.
    let mut fallback = Command::new(&ffmpeg_bin);
    motions_inference::configure_hidden_command(&mut fallback);
    let out2 = fallback
        .args(["-y", "-v", "error", "-ss", &start_s, "-i"])
        .arg(video_path)
        .args(["-t", &dur_s, "-vf", &vf])
        .args([
            "-c:v",
            "mpeg4",
            "-q:v",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-an",
            "-movflags",
            "+faststart",
        ])
        .arg(out_mp4)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("spawn ffmpeg (mpeg4 fallback) for rep clip")?;

    if !out2.status.success() || !out_mp4.is_file() {
        let stderr = String::from_utf8_lossy(&out2.stderr);
        bail!(
            "ffmpeg exited with {}: {}",
            out2.status,
            stderr.trim().chars().take(160).collect::<String>()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// grid.png rendering
// ---------------------------------------------------------------------------

fn draw_thick_line(canvas: &mut RgbImage, a: (f32, f32), b: (f32, f32), thickness: i32, color: Rgb<u8>) {
    let r = (thickness.max(1) - 1) / 2;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r + 1 {
                draw_line_segment_mut(
                    canvas,
                    (a.0 + dx as f32, a.1 + dy as f32),
                    (b.0 + dx as f32, b.1 + dy as f32),
                    color,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_rep_grid(
    video_path_str: &str,
    entry_w: u32,
    entry_h: u32,
    table: &DotTable,
    exercise: ExerciseId,
    camera_view: Option<&str>,
    seg: &RepSegment,
    keyframes: &[TiledKeyframe],
    min_score: f32,
    warnings: &mut Vec<String>,
) -> Result<Vec<u8>> {
    let video_path = Path::new(video_path_str);
    let space = table.header.coordinate_space;
    let tw_header = table.header.width.max(entry_w).max(1);
    let th_header = table.header.height.max(entry_h).max(1);

    // Probe actual video frame size so pixel keypoints map accurately even if header differs.
    let (vid_w, vid_h, vid_dur_ms) = match probe_video(video_path) {
        Ok(m) => (m.width.max(1), m.height.max(1), m.duration_ms),
        Err(e) => {
            warnings.push(format!("ffprobe failed, using dot table dimensions: {}", brief_err(&e)));
            (tw_header, th_header, table.header.duration_ms)
        }
    };

    let layout = compute_grid_layout(keyframes.len());
    let mut canvas = RgbImage::from_pixel(layout.total_w, layout.total_h, Rgb([18, 20, 24]));

    // Header bar.
    draw_filled_rect_mut(
        &mut canvas,
        Rect::at(0, 0).of_size(layout.total_w, layout.header_h),
        Rgb([30, 34, 42]),
    );
    draw_filled_rect_mut(
        &mut canvas,
        Rect::at(0, layout.header_h as i32 - 2).of_size(layout.total_w, 2),
        Rgb([214, 132, 24]),
    );
    let view_str = camera_view.unwrap_or("unknown");
    let header_text = format!(
        "video: {}  |  rep #{index}  |  exercise: {ex}  |  view: {view_str}",
        table.header.video_id,
        index = seg.index,
        ex = exercise_str(exercise),
    );
    draw_text_fitted(
        &mut canvas,
        bold_font(),
        16.0,
        Rgb([245, 246, 248]),
        14,
        13,
        layout.total_w - 28,
        &header_text,
    );

    // Common crop box for all tiles of this rep (union over frames in rep span).
    let span_boxes: Vec<BoundingBox> = table
        .frames
        .iter()
        .filter(|f| f.timestamp_ms >= seg.start_ms && f.timestamp_ms <= seg.end_ms)
        .filter_map(|f| frame_person_pixel_bbox(f, space, vid_w, vid_h, min_score))
        .collect();
    let aspect = TILE_W as f32 / TILE_IMG_H as f32;
    let crop = compute_rep_crop_rect(&span_boxes, vid_w, vid_h, CROP_PAD_RATIO, aspect);

    for (idx, kf) in keyframes.iter().enumerate() {
        let (tx, ty) = tile_origin(&layout, idx);
        let cap_y = ty + TILE_IMG_H;

        // Caption bar background.
        draw_filled_rect_mut(
            &mut canvas,
            Rect::at(tx as i32, cap_y as i32).of_size(layout.tile_w, CAPTION_H),
            Rgb([26, 30, 38]),
        );

        // Extract frame at keyframe timestamp (with 1-frame-near fallback on decode failure).
        let extracted = extract_frame_at_ms(video_path, kf.timestamp_ms, vid_dur_ms).or_else(|_| {
            extract_frame_at_ms(video_path, kf.timestamp_ms.saturating_sub(40), vid_dur_ms)
        });

        let mut tile_img = match extracted {
            Ok(full) => {
                let fw = full.width();
                let fh = full.height();
                let cw = crop.w.min(fw.saturating_sub(crop.x.min(fw.saturating_sub(1)))).max(1);
                let ch = crop.h.min(fh.saturating_sub(crop.y.min(fh.saturating_sub(1)))).max(1);
                let cx = crop.x.min(fw.saturating_sub(cw));
                let cy = crop.y.min(fh.saturating_sub(ch));
                let cropped = imageops::crop_imm(&full, cx, cy, cw, ch).to_image();
                imageops::resize(&cropped, layout.tile_w, TILE_IMG_H, imageops::FilterType::Triangle)
            }
            Err(e) => {
                warnings.push(format!(
                    "Frame {} at {} ms could not be extracted: {}",
                    kf.frame_index,
                    kf.timestamp_ms,
                    brief_err(&e)
                ));
                RgbImage::from_pixel(layout.tile_w, TILE_IMG_H, Rgb([52, 56, 64]))
            }
        };

        // Find matching dot-table frame for skeleton overlay: exact frame_index first, else nearest timestamp.
        if let Some(df) = find_matching_dot_frame(&table.frames, kf.frame_index, kf.timestamp_ms) {
            draw_skeleton_on_tile(
                &mut tile_img,
                df,
                table.header.skeleton_id,
                &TileTransform {
                    space,
                    vid_w,
                    vid_h,
                    crop,
                    tile_w: layout.tile_w,
                    tile_h: TILE_IMG_H,
                },
                min_score,
            );
        } else {
            warnings.push(format!(
                "No dot-table frame matched keyframe {} ({} ms) for skeleton overlay.",
                kf.frame_index, kf.timestamp_ms
            ));
        }

        imageops::overlay(&mut canvas, &tile_img, i64::from(tx), i64::from(ty));

        // Tile number badge (amber pill with dark bold number).
        draw_filled_rect_mut(
            &mut canvas,
            Rect::at(tx as i32 + 7, cap_y as i32 + 6).of_size(34, 22),
            Rgb([236, 158, 32]),
        );
        let tile_str = kf.tile.to_string();
        let tw = text_size(PxScale::from(14.0), bold_font(), &tile_str).0;
        let badge_text_x = tx + 7 + (34u32.saturating_sub(tw)) / 2;
        draw_text_mut(
            &mut canvas,
            Rgb([20, 20, 24]),
            badge_text_x as i32,
            cap_y as i32 + 9,
            PxScale::from(14.0),
            bold_font(),
            &tile_str,
        );

        // Phase name + timestamp on line 1.
        let phase_label = kf.phase.as_str();
        draw_text_fitted(
            &mut canvas,
            bold_font(),
            14.0,
            Rgb([246, 247, 250]),
            tx + 48,
            cap_y + 9,
            170,
            phase_label,
        );
        let t_label = format!("{:.2}s", kf.timestamp_ms as f64 / 1000.0);
        draw_text_right_aligned(
            &mut canvas,
            bold_font(),
            14.0,
            Rgb([120, 224, 255]),
            tx + layout.tile_w - 8,
            cap_y + 9,
            &t_label,
        );

        // 2 lines of key angles for the exercise.
        let angles = find_matching_dot_frame(&table.frames, kf.frame_index, kf.timestamp_ms)
            .map(|df| {
                compute_display_angles(
                    &df.keypoints,
                    table.header.skeleton_id,
                    min_score,
                )
            })
            .unwrap_or_default();
        let (line2, line3) = caption_angle_lines(exercise, &angles);
        draw_text_fitted(
            &mut canvas,
            regular_font(),
            13.0,
            Rgb([218, 224, 232]),
            tx + 8,
            cap_y + 32,
            layout.tile_w - 16,
            &line2,
        );
        draw_text_fitted(
            &mut canvas,
            regular_font(),
            13.0,
            Rgb([218, 224, 232]),
            tx + 8,
            cap_y + 52,
            layout.tile_w - 16,
            &line3,
        );

        // Subtle 1px tile frame around the full tile (image + caption).
        draw_rect_outline(&mut canvas, tx, ty, layout.tile_w, layout.tile_h, Rgb([60, 66, 78]));
    }

    encode_png(&canvas)
}

fn draw_rect_outline(canvas: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: Rgb<u8>) {
    if w == 0 || h == 0 {
        return;
    }
    let x2 = (x + w - 1) as f32;
    let y2 = (y + h - 1) as f32;
    let (xf, yf) = (x as f32, y as f32);
    draw_line_segment_mut(canvas, (xf, yf), (x2, yf), color);
    draw_line_segment_mut(canvas, (xf, y2), (x2, y2), color);
    draw_line_segment_mut(canvas, (xf, yf), (xf, y2), color);
    draw_line_segment_mut(canvas, (x2, yf), (x2, y2), color);
}

struct TileTransform {
    space: CoordinateSpace,
    vid_w: u32,
    vid_h: u32,
    crop: CropRect,
    tile_w: u32,
    tile_h: u32,
}

impl TileTransform {
    fn map_kp(&self, kp: &motions_core::Keypoint) -> (f32, f32) {
        let px = match self.space {
            CoordinateSpace::Pixels => kp.x,
            CoordinateSpace::Normalized01 => kp.x * self.vid_w as f32,
        };
        let py = match self.space {
            CoordinateSpace::Pixels => kp.y,
            CoordinateSpace::Normalized01 => kp.y * self.vid_h as f32,
        };
        let sx = self.tile_w as f32 / self.crop.w.max(1) as f32;
        let sy = self.tile_h as f32 / self.crop.h.max(1) as f32;
        ((px - self.crop.x as f32) * sx, (py - self.crop.y as f32) * sy)
    }
}

fn draw_skeleton_on_tile(
    tile: &mut RgbImage,
    df: &DotTableFrame,
    skeleton: SkeletonId,
    tr: &TileTransform,
    min_score: f32,
) {
    let is_ok = |kp: &motions_core::Keypoint| kp.is_finite() && kp.score >= min_score;

    for &(a, b) in skeleton.bones() {
        if let (Some(ka), Some(kb)) = (df.keypoints.get(a), df.keypoints.get(b)) {
            if !ka.is_finite() || !kb.is_finite() {
                continue;
            }
            let pa = tr.map_kp(ka);
            let pb = tr.map_kp(kb);
            if !pa.0.is_finite() || !pa.1.is_finite() || !pb.0.is_finite() || !pb.1.is_finite() {
                continue;
            }
            let both_ok = is_ok(ka) && is_ok(kb);
            let any_ok = is_ok(ka) || is_ok(kb);
            if both_ok {
                draw_thick_line(tile, pa, pb, 5, Rgb([20, 20, 20]));
                draw_thick_line(tile, pa, pb, 3, Rgb([255, 208, 48]));
            } else if any_ok {
                draw_thick_line(tile, pa, pb, 2, Rgb([135, 140, 148]));
            }
        }
    }

    for kp in df.keypoints.iter().take(skeleton.num_joints()) {
        if !kp.is_finite() {
            continue;
        }
        let p = tr.map_kp(kp);
        if !p.0.is_finite() || !p.1.is_finite() {
            continue;
        }
        let c = (p.0.round() as i32, p.1.round() as i32);
        if is_ok(kp) {
            draw_filled_circle_mut(tile, c, 5, Rgb([20, 20, 20]));
            draw_filled_circle_mut(tile, c, 4, Rgb([30, 230, 200]));
        } else {
            // Low-confidence joints drawn hollow/grey.
            draw_hollow_circle_mut(tile, c, 5, Rgb([165, 165, 165]));
            draw_hollow_circle_mut(tile, c, 4, Rgb([165, 165, 165]));
        }
    }
}

fn find_matching_dot_frame(
    frames: &[DotTableFrame],
    frame_index: u64,
    ts_ms: u64,
) -> Option<&DotTableFrame> {
    if frames.is_empty() {
        return None;
    }
    if let Some(exact) = frames.iter().find(|f| f.frame_index == frame_index) {
        return Some(exact);
    }
    frames.iter().min_by_key(|f| f.timestamp_ms.abs_diff(ts_ms))
}

fn fmt_deg(v: Option<f32>) -> String {
    match v.filter(|v| v.is_finite()) {
        Some(x) => format!("{x:.0}°"),
        None => "--".to_string(),
    }
}

fn fmt_deg_pair(a: Option<f32>, b: Option<f32>) -> String {
    match (a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite())) {
        (Some(x), Some(y)) => format!("{x:.0}/{y:.0}°"),
        (Some(x), None) => format!("{x:.0}/--°"),
        (None, Some(y)) => format!("--/{y:.0}°"),
        (None, None) => "--".to_string(),
    }
}

fn caption_angle_lines(exercise: ExerciseId, a: &DisplayAngles) -> (String, String) {
    match exercise {
        ExerciseId::Squat => (
            format!(
                "Knee L {}  R {}",
                fmt_deg(a.left_knee_deg),
                fmt_deg(a.right_knee_deg)
            ),
            format!(
                "Hip {}  Tilt {}",
                fmt_deg_pair(a.left_hip_deg, a.right_hip_deg),
                fmt_deg(a.torso_tilt_deg)
            ),
        ),
        ExerciseId::GluteBridge => (
            format!(
                "Hip L {}  R {}",
                fmt_deg(a.left_hip_deg),
                fmt_deg(a.right_hip_deg)
            ),
            format!(
                "Knee {}  Tilt {}",
                fmt_deg_pair(a.left_knee_deg, a.right_knee_deg),
                fmt_deg(a.torso_tilt_deg)
            ),
        ),
        ExerciseId::BirdDog => (
            format!(
                "Shoulder L {}  R {}",
                fmt_deg(a.left_shoulder_deg),
                fmt_deg(a.right_shoulder_deg)
            ),
            format!(
                "Hip {}  Tilt {}",
                fmt_deg_pair(a.left_hip_deg, a.right_hip_deg),
                fmt_deg(a.torso_tilt_deg)
            ),
        ),
    }
}

fn exercise_str(e: ExerciseId) -> &'static str {
    match e {
        ExerciseId::Squat => "squat",
        ExerciseId::GluteBridge => "glute_bridge",
        ExerciseId::BirdDog => "bird_dog",
    }
}

// ---------------------------------------------------------------------------
// chart.png rendering
// ---------------------------------------------------------------------------

fn primary_label(exercise: ExerciseId) -> &'static str {
    match exercise {
        ExerciseId::Squat => "Mean knee (primary)",
        ExerciseId::GluteBridge => "Mean hip (primary)",
        ExerciseId::BirdDog => "Extension (primary)",
    }
}

fn mean_avail(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some((x + y) * 0.5),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn max_avail(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn moving_avg_option(vals: &[Option<f32>], window: usize) -> Vec<Option<f32>> {
    let half = window / 2;
    (0..vals.len())
        .map(|i| {
            let lo = i.saturating_sub(half);
            let hi = (i + half).min(vals.len().saturating_sub(1));
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for &v in &vals[lo..=hi] {
                if let Some(x) = v.filter(|x| x.is_finite()) {
                    sum += x;
                    cnt += 1;
                }
            }
            if cnt > 0 { Some(sum / cnt as f32) } else { None }
        })
        .collect()
}

fn render_rep_chart(
    table: &DotTable,
    exercise: ExerciseId,
    seg: &RepSegment,
    keyframes: &[TiledKeyframe],
    cfg: &RepFinderConfig,
) -> Result<Vec<u8>> {
    let mut canvas = RgbImage::from_pixel(CHART_W, CHART_H, Rgb([252, 252, 254]));

    // Header band.
    draw_filled_rect_mut(&mut canvas, Rect::at(0, 0).of_size(CHART_W, 32), Rgb([236, 238, 243]));
    let title = format!(
        "{} - rep #{} (primary + secondary angles)",
        exercise_str(exercise),
        seg.index
    );
    draw_text_fitted(&mut canvas, bold_font(), 14.5, Rgb([28, 30, 36]), 12, 8, 430, &title);

    let c_primary = Rgb([205, 35, 45]);
    let c_sec1 = Rgb([35, 95, 215]);
    let c_sec2 = Rgb([20, 150, 110]);

    let sec1_name = match exercise {
        ExerciseId::Squat => "Mean hip",
        ExerciseId::GluteBridge => "Mean knee",
        ExerciseId::BirdDog => "Max shoulder",
    };
    let sec2_name = "Torso tilt";

    // Legend at top-right.
    let legend_items = [
        (c_primary, primary_label(exercise)),
        (c_sec1, sec1_name),
        (c_sec2, sec2_name),
    ];
    let lscale = PxScale::from(11.5);
    let mut legend_total_w = 0u32;
    for (_, label) in &legend_items {
        legend_total_w += 22 + text_size(lscale, regular_font(), label).0 + 16;
    }
    let mut lx = CHART_W.saturating_sub(legend_total_w + 10);
    for (color, label) in &legend_items {
        draw_thick_line(&mut canvas, (lx as f32, 16.0), (lx as f32 + 18.0, 16.0), 3, *color);
        draw_text_mut(
            &mut canvas,
            Rgb([30, 32, 38]),
            lx as i32 + 22,
            9,
            lscale,
            regular_font(),
            label,
        );
        lx += 22 + text_size(lscale, regular_font(), label).0 + 16;
    }

    // Time window: rep span +/- 0.5 s.
    let t_min_ms = seg.start_ms.saturating_sub(500);
    let t_max_ms = seg.end_ms.saturating_add(500).max(t_min_ms + 100);
    let mut indices: Vec<usize> = (0..table.frames.len())
        .filter(|&i| {
            let ts = table.frames[i].timestamp_ms;
            ts >= t_min_ms && ts <= t_max_ms
        })
        .collect();
    indices.sort_by_key(|&i| table.frames[i].timestamp_ms);

    let mut prim_raw = Vec::with_capacity(indices.len());
    let mut sec1_raw = Vec::with_capacity(indices.len());
    let mut sec2_raw = Vec::with_capacity(indices.len());
    for &i in &indices {
        let a = compute_display_angles(
            &table.frames[i].keypoints,
            table.header.skeleton_id,
            cfg.min_keypoint_score,
        );
        let p = match seg.primary_signal.as_str() {
            motions_core::reps::SIGNAL_MEAN_KNEE => mean_avail(a.left_knee_deg, a.right_knee_deg),
            motions_core::reps::SIGNAL_MEAN_HIP => mean_avail(a.left_hip_deg, a.right_hip_deg),
            motions_core::reps::SIGNAL_BIRD_DOG_EXTENSION => {
                mean_avail(max_avail(a.left_shoulder_deg, a.right_shoulder_deg), max_avail(a.left_hip_deg, a.right_hip_deg))
            }
            _ => mean_avail(a.left_knee_deg, a.right_knee_deg),
        };
        let s1 = match exercise {
            ExerciseId::Squat => mean_avail(a.left_hip_deg, a.right_hip_deg),
            ExerciseId::GluteBridge => mean_avail(a.left_knee_deg, a.right_knee_deg),
            ExerciseId::BirdDog => max_avail(a.left_shoulder_deg, a.right_shoulder_deg),
        };
        prim_raw.push(p);
        sec1_raw.push(s1);
        sec2_raw.push(a.torso_tilt_deg);
    }
    let prim = moving_avg_option(&prim_raw, cfg.smoothing_window.max(3));
    let sec1 = moving_avg_option(&sec1_raw, cfg.smoothing_window.max(3));
    let sec2 = moving_avg_option(&sec2_raw, cfg.smoothing_window.max(3));

    let (plot_x1, plot_x2, plot_y1, plot_y2): (u32, u32, u32, u32) = (60, CHART_W - 20, 42, CHART_H - 44);

    // Y range from curve data.
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for series in [&prim, &sec1, &sec2] {
        for v in series.iter().flatten() {
            vmin = vmin.min(*v);
            vmax = vmax.max(*v);
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        vmin = 0.0;
        vmax = 180.0;
    }
    let vpad = ((vmax - vmin).max(10.0) * 0.18).max(4.0);
    // Angles in degrees are non-negative; keep y-axis >= 0 for readability.
    let y_lo = (vmin - vpad).max(0.0).floor();
    let y_hi = (vmax + vpad).ceil().min(190.0).max(y_lo + 10.0);

    let t0 = t_min_ms as f64 / 1000.0;
    let t1 = t_max_ms as f64 / 1000.0;
    let map_x = |ts_ms: u64| -> f32 {
        let t = ts_ms as f64 / 1000.0;
        let frac = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) as f32;
        plot_x1 as f32 + frac * (plot_x2 - plot_x1) as f32
    };
    let map_y = |v: f32| -> f32 {
        let frac = ((v - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0);
        plot_y2 as f32 - frac * (plot_y2 - plot_y1) as f32
    };

    // Nice degree ticks on Y.
    let span_y = y_hi - y_lo;
    let y_step = [5.0f32, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
        .into_iter()
        .find(|&s| span_y / s <= 7.0)
        .unwrap_or(90.0);
    let mut tick = (y_lo / y_step).ceil() * y_step;
    while tick <= y_hi + 1e-4 {
        let y = map_y(tick);
        if y >= plot_y1 as f32 - 0.5 && y <= plot_y2 as f32 + 0.5 {
            draw_line_segment_mut(&mut canvas, (plot_x1 as f32, y), (plot_x2 as f32, y), Rgb([226, 229, 235]));
            let clean_tick = if tick.abs() < 1e-3 { 0.0 } else { tick };
            let lbl = format!("{clean_tick:.0}°");
            draw_text_right_aligned(&mut canvas, regular_font(), 12.0, Rgb([45, 48, 56]), plot_x1 - 8, (y - 7.0) as u32, &lbl);
        }
        tick += y_step;
    }

    // Nice time ticks on X (in seconds).
    let span_x = t1 - t0;
    let x_step = [0.1f64, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .find(|&s| span_x / s <= 7.5)
        .unwrap_or(10.0);
    let mut xt = (t0 / x_step).ceil() * x_step;
    while xt <= t1 + 1e-9 {
        let ms = (xt * 1000.0).round().max(0.0) as u64;
        let x = map_x(ms);
        draw_line_segment_mut(&mut canvas, (x, plot_y1 as f32), (x, plot_y2 as f32), Rgb([236, 238, 242]));
        let lbl = if x_step < 0.5 {
            format!("{xt:.2}s")
        } else {
            format!("{xt:.1}s")
        };
        let w = text_size(PxScale::from(11.5), regular_font(), &lbl).0;
        let lx = (x.round() as u32).saturating_sub(w / 2);
        draw_text_mut(&mut canvas, Rgb([45, 48, 56]), lx as i32, plot_y2 as i32 + 7, PxScale::from(11.5), regular_font(), &lbl);
        xt += x_step;
    }

    // Dashed vertical keyframe markers behind curves.
    for kf in keyframes {
        let x = map_x(kf.timestamp_ms);
        let mut y = plot_y1 as f32;
        while y < plot_y2 as f32 {
            let y_end = (y + 6.0).min(plot_y2 as f32);
            draw_line_segment_mut(&mut canvas, (x, y), (x, y_end), Rgb([170, 155, 210]));
            y += 11.0;
        }
    }

    // Curves (connect consecutive present points).
    let draw_series = |canvas: &mut RgbImage, series: &[Option<f32>], color: Rgb<u8>, thick: i32| {
        for i in 1..indices.len() {
            if let (Some(a), Some(b)) = (series[i - 1], series[i])
                && a.is_finite()
                && b.is_finite()
            {
                let p0 = (map_x(table.frames[indices[i - 1]].timestamp_ms), map_y(a));
                let p1 = (map_x(table.frames[indices[i]].timestamp_ms), map_y(b));
                draw_thick_line(canvas, p0, p1, thick, color);
            }
        }
    };
    // Secondary curves first, primary curve bold on top.
    draw_series(&mut canvas, &sec1, c_sec1, 2);
    draw_series(&mut canvas, &sec2, c_sec2, 2);
    draw_series(&mut canvas, &prim, c_primary, 3);

    // Plot border axes.
    draw_rect_outline(&mut canvas, plot_x1, plot_y1, plot_x2 - plot_x1 + 1, plot_y2 - plot_y1 + 1, Rgb([45, 48, 56]));

    // Keyframe tile-number badges in 3 staggered lanes at top of plot.
    for kf in keyframes {
        let x = map_x(kf.timestamp_ms);
        let lane = (kf.tile % 3) as u32;
        let by = plot_y1 + 3 + lane * 15;
        let label = kf.tile.to_string();
        let tw = text_size(PxScale::from(10.5), bold_font(), &label).0;
        let bw = tw + 8;
        let bx = ((x - bw as f32 * 0.5) as i32).clamp(plot_x1 as i32 + 1, plot_x2 as i32 - bw as i32 - 1);
        draw_filled_rect_mut(&mut canvas, Rect::at(bx, by as i32).of_size(bw, 14), Rgb([255, 244, 204]));
        draw_text_mut(&mut canvas, Rgb([35, 28, 10]), bx + 4, by as i32 + 1, PxScale::from(10.5), bold_font(), &label);
    }

    encode_png(&canvas)
}

// ---------------------------------------------------------------------------
// not_sure flags
// ---------------------------------------------------------------------------

fn compute_not_sure(
    table: &DotTable,
    seg: &RepSegment,
    metrics: &RepMetrics,
    cfg: &RepFinderConfig,
) -> NotSureFlags {
    let mut reasons = Vec::new();
    let lcf = metrics.low_confidence_fraction.clamp(0.0, 1.0);
    if lcf >= 0.25 {
        reasons.push(format!(
            "Low keypoint confidence in {:.0}% of frames of this rep (a core joint is missing or below {:.2}).",
            lcf * 100.0,
            cfg.min_keypoint_score
        ));
    } else if lcf > 0.0 {
        reasons.push(format!(
            "Some frames ({:.1}%) in this rep have a low-confidence core joint.",
            lcf * 100.0
        ));
    }

    let rep_frames: Vec<&DotTableFrame> = table
        .frames
        .iter()
        .filter(|f| f.timestamp_ms >= seg.start_ms && f.timestamp_ms <= seg.end_ms)
        .collect();
    if !rep_frames.is_empty() {
        let space = table.header.coordinate_space;
        let w = table.header.width.max(1) as f32;
        let h = table.header.height.max(1) as f32;
        let core = table.header.skeleton_id.core_body_indices();
        let mut edge_frames = 0usize;
        let mut small_frames = 0usize;
        for f in &rep_frames {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut seen = 0usize;
            let mut edge = false;
            for &j in core {
                if let Some(kp) = f.keypoints.get(j)
                    && kp.is_finite()
                    && kp.score >= cfg.min_keypoint_score
                {
                    let p = kp_pixel(kp, space, table.header.width.max(1), table.header.height.max(1));
                    if p[0] <= 0.02 * w || p[0] >= 0.98 * w || p[1] <= 0.02 * h || p[1] >= 0.98 * h {
                        edge = true;
                    }
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                    seen += 1;
                }
            }
            if edge {
                edge_frames += 1;
            }
            if seen >= 4 {
                let ext = (max_x - min_x).max(max_y - min_y);
                if ext < 0.18 * w.min(h) {
                    small_frames += 1;
                }
            }
        }
        let n = rep_frames.len();
        if edge_frames * 4 >= n {
            reasons.push(
                "Core joints are touching or near the screen edge in many frames (possible limb cutoff)."
                    .to_string(),
            );
        }
        if small_frames * 4 >= n {
            reasons.push(
                "Person appears small relative to the frame in many frames of this rep.".to_string(),
            );
        }
    }

    NotSureFlags {
        low_confidence_fraction: lcf,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_box_pads_and_stays_in_bounds_and_aspect() {
        let b = [BoundingBox::new(100.0, 50.0, 200.0, 250.0, 0.99)];
        let c = compute_rep_crop_rect(&b, 640, 480, 0.15, 1.0);
        assert!(c.x as f32 <= 100.0 && c.y as f32 <= 50.0);
        assert!((c.x + c.w) as f32 >= 200.0 && (c.y + c.h) as f32 >= 250.0);
        assert!(c.x + c.w <= 640 && c.y + c.h <= 480);
        let ar = c.w as f32 / c.h as f32;
        assert!((ar - 1.0).abs() < 0.01, "aspect={ar}");

        // Box touching top-left border clamps inside the frame.
        let edge = [BoundingBox::new(-15.0, -10.0, 80.0, 90.0, 0.9)];
        let ce = compute_rep_crop_rect(&edge, 320, 240, 0.15, 1.0);
        assert_eq!(ce.x, 0);
        assert_eq!(ce.y, 0);
        assert!(ce.x + ce.w <= 320 && ce.y + ce.h <= 240);

        // Union of moving boxes covers all keyframe positions and keeps crop size constant.
        let moving = [
            BoundingBox::new(10.0, 20.0, 80.0, 160.0, 0.9),
            BoundingBox::new(200.0, 40.0, 270.0, 180.0, 0.9),
        ];
        let cm = compute_rep_crop_rect(&moving, 320, 240, 0.15, 1.0);
        assert!(cm.x <= 10 && (cm.x + cm.w) as f32 >= 270.0);
        assert_eq!(cm, compute_rep_crop_rect(&moving, 320, 240, 0.15, 1.0));

        // Empty boxes -> safe full-frame fallback inside bounds.
        let ce0 = compute_rep_crop_rect(&[], 320, 240, 0.15, 1.0);
        assert!(ce0.w > 0 && ce0.h > 0 && ce0.x + ce0.w <= 320 && ce0.y + ce0.h <= 240);
    }

    #[test]
    fn grid_layout_math_is_consistent() {
        let l9 = compute_grid_layout(9);
        assert_eq!(l9.cols, 3);
        assert_eq!(l9.rows, 3);
        assert_eq!(l9.tile_w, 360);
        assert_eq!(l9.total_w, 8 * 2 + 3 * 360 + 2 * 8);
        assert_eq!(compute_grid_layout(5).rows, 2);
        assert_eq!(compute_grid_layout(12).rows, 4);
        assert_eq!(compute_grid_layout(1).rows, 1);

        let mut seen = std::collections::BTreeSet::new();
        for i in 0..9 {
            let (x, y) = tile_origin(&l9, i);
            assert!(x + l9.tile_w <= l9.total_w);
            assert!(y + l9.tile_h <= l9.total_h);
            assert!(y >= l9.header_h);
            assert!(seen.insert((x, y)));
        }
        let (x0, y0) = tile_origin(&l9, 0);
        let (x1, y1) = tile_origin(&l9, 1);
        let (x3, y3) = tile_origin(&l9, 3);
        assert!(x1 > x0 && y1 == y0);
        assert!(y3 > y0 && x3 == x0);
    }

    #[test]
    fn clip_failure_is_err_not_panic() {
        let tmp = std::env::temp_dir().join(format!("motions_clip_fail_test_{}.mp4", std::process::id()));
        let _ = fs::remove_file(&tmp);
        let r = extract_rep_clip(
            Path::new("/nonexistent_definitely_missing_video.mp4"),
            &tmp,
            0,
            1000,
            320,
            240,
        );
        assert!(r.is_err(), "missing video must produce Err, never panic");
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn file_name_allowlist_and_traversal_guards() {
        for ok in ALLOWED_CARD_FILES {
            assert!(is_allowed_card_file(ok), "{ok} should be allowed");
        }
        for bad in [
            "",
            "..",
            "../task.json",
            "task.json/../task.json",
            "clip.mp4.exe",
            "task.JSON",
            "grid.png.bak",
            "foo.txt",
            ".env",
            "agent_log.jsonl",
        ] {
            assert!(!is_allowed_card_file(bad), "{bad} must be rejected");
            let err = resolve_card_file(Path::new("/tmp/nonexistent_data_dir"), "vid_1_r0", bad)
                .expect_err("must fail");
            assert!(matches!(err, CardFileError::BadRequest(_)), "{bad} -> {err:?}");
        }

        for bad_rep in ["..", ".", "../vid_r0", "a/b", "a\\b", "a\0b", "vid..r0", "%2e%2e", ""] {
            let err = resolve_card_file(Path::new("/tmp/nonexistent_data_dir"), bad_rep, "task.json")
                .expect_err("must fail");
            assert!(matches!(err, CardFileError::BadRequest(_)), "{bad_rep} -> {err:?}");
        }
    }
}
