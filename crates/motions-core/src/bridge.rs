//! Deterministic bridge layer: clock-time resampling, pelvis-centered
//! gravity-preserving normalization, robust multi-bone median scaling,
//! visibility masking, and `"not sure"` quality gates.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::BRIDGE_VERSION;
use crate::skeleton::{JointRole, SkeletonId};
use crate::types::{
    BoundingBox, BridgeWindow, CoordinateSpace, DotTableFrame, Keypoint, NotSureReason,
    WindowConfig,
};

/// Configuration controlling resampling, normalization, and deterministic `"not sure"` checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeConfig {
    pub window: WindowConfig,
    /// Keypoints with score strictly below this threshold are treated as missing.
    pub min_keypoint_score: f32,
    /// Maximum timestamp gap allowed between bracketing frames for interpolation.
    pub max_interp_gap_ms: u64,
    /// Minimum fraction of `window.duration_ms` spanned by the available frames.
    pub min_history_coverage: f32,
    /// Minimum fraction of target steps that must be populated by interpolation.
    pub min_valid_steps_fraction: f32,
    /// Minimum mean visible fraction of core body joints across valid steps.
    pub min_core_visibility_fraction: f32,
    /// Normalized border margin (`0.02` = 2%) for edge-clipping detection.
    pub edge_margin_ratio: f32,
    /// Fraction of valid steps allowed to touch/cross frame edges before flagging `clipped_edge`.
    pub max_clipped_step_fraction: f32,
    /// Minimum median person extent relative to `min(frame_width, frame_height)`.
    pub min_person_size_ratio: f32,
    /// Minimum raw median torso-equivalent scale in pixels.
    pub min_scale_px: f32,
    /// Safety floor applied to `scale_px` so foreshortening never divides by ~0.
    pub scale_floor_px: f32,
    /// Maximum allowed absolute camera roll angle in radians (`~15°`).
    pub max_camera_tilt_rad: f32,
    /// Maximum normalized per-step movement of any core joint before flagging `large_jump`.
    pub max_step_jump_norm: f32,
    /// Minimum jump/swap events in a window required to trigger `large_jump`.
    pub min_jump_events: usize,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            min_keypoint_score: 0.30,
            max_interp_gap_ms: 500,
            min_history_coverage: 0.60,
            min_valid_steps_fraction: 0.60,
            min_core_visibility_fraction: 0.65,
            edge_margin_ratio: 0.02,
            max_clipped_step_fraction: 0.25,
            min_person_size_ratio: 0.18,
            min_scale_px: 32.0,
            scale_floor_px: 24.0,
            max_camera_tilt_rad: 0.261_799_4, // 15 degrees
            max_step_jump_norm: 1.20,
            min_jump_events: 1,
        }
    }
}

#[derive(Debug, Clone)]
struct PixelFrame {
    timestamp_ms: u64,
    frame_index: u64,
    bbox: Option<BoundingBox>,
    keypoints: Vec<Keypoint>,
}

#[derive(Debug, Clone)]
struct ResampledStep {
    valid: bool,
    bbox: Option<BoundingBox>,
    coords_px: Vec<[f32; 2]>,
    visible: Vec<bool>,
}

/// Builds a normalized [`BridgeWindow`] ending at `end_timestamp_ms`.
///
/// The input slice is never mutated; frames are sorted internally by
/// `(timestamp_ms, frame_index)` and resampled by clock timestamp using linear
/// interpolation.
#[allow(clippy::too_many_arguments)]
pub fn build_window(
    frames: &[DotTableFrame],
    frame_width: u32,
    frame_height: u32,
    skeleton: SkeletonId,
    coordinate_space: CoordinateSpace,
    end_timestamp_ms: u64,
    camera_roll_rad: Option<f32>,
    config: &BridgeConfig,
) -> BridgeWindow {
    let num_steps = config.window.num_steps.max(1);
    let num_joints = skeleton.num_joints();
    let fw = (frame_width.max(1)) as f32;
    let fh = (frame_height.max(1)) as f32;
    let (sx, sy) = match coordinate_space {
        CoordinateSpace::Pixels => (1.0, 1.0),
        CoordinateSpace::Normalized01 => (fw, fh),
    };

    let mut working: Vec<PixelFrame> = frames
        .iter()
        .map(|f| {
            let mut kps = Vec::with_capacity(num_joints);
            for j in 0..num_joints {
                if let Some(kp) = f.keypoints.get(j)
                    && kp.is_finite()
                {
                    kps.push(Keypoint::new(kp.x * sx, kp.y * sy, kp.score));
                } else {
                    kps.push(Keypoint::new(0.0, 0.0, 0.0));
                }
            }
            let bbox = f.person_bbox.filter(|b| b.is_finite()).map(|b| {
                BoundingBox::new(b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy, b.score)
            });
            PixelFrame {
                timestamp_ms: f.timestamp_ms,
                frame_index: f.frame_index,
                bbox,
                keypoints: kps,
            }
        })
        .collect();

    working.sort_by_key(|f| (f.timestamp_ms, f.frame_index));

    let duration_f = config.window.duration_ms as f64;
    let end_f = end_timestamp_ms as f64;
    let start_f = end_f - duration_f;

    let mut steps = Vec::with_capacity(num_steps);
    for i in 0..num_steps {
        let target_ms = if num_steps == 1 {
            end_f
        } else {
            start_f + duration_f * (i as f64) / ((num_steps - 1) as f64)
        };
        steps.push(resample_at(&working, target_ms, num_joints, config));
    }

    let scale_floor = if config.scale_floor_px.is_finite() && config.scale_floor_px > 0.0 {
        config.scale_floor_px
    } else {
        1.0
    };

    let mut scale_samples: Vec<f32> = Vec::new();
    for step in &steps {
        if !step.valid {
            continue;
        }
        for &(a, b, ratio) in skeleton.scale_bones() {
            if step.visible[a] && step.visible[b] && ratio > 1e-3 {
                let d = dist2d(step.coords_px[a], step.coords_px[b]);
                if d.is_finite() && d > 1e-3 {
                    let est = d / ratio;
                    if est.is_finite() && est > 1e-3 {
                        scale_samples.push(est);
                    }
                }
            }
        }
        // Central torso length (mid-shoulders -> true pelvis) with ratio 1.0.
        if let (Some(sh), Some(hp)) = (
            shoulder_mid(step, skeleton),
            true_pelvis(step, skeleton),
        ) {
            let d = dist2d(sh, hp);
            if d.is_finite() && d > 1e-3 {
                scale_samples.push(d);
            }
        }
    }

    let raw_scale_px = median(&mut scale_samples).unwrap_or(0.0);
    let scale_px = raw_scale_px.max(scale_floor);

    let mut coords = vec![vec![[0.0, 0.0]; num_joints]; num_steps];
    let mut visibility = vec![vec![0.0; num_joints]; num_steps];
    let mut torso_angle_rad = vec![0.0; num_steps];
    let mut torso_angle_valid = vec![false; num_steps];

    let core = skeleton.core_body_indices();
    let margin_x = fw * config.edge_margin_ratio.max(0.0);
    let margin_y = fh * config.edge_margin_ratio.max(0.0);

    let mut valid_steps = 0usize;
    let mut core_vis_sum = 0.0f32;
    let mut clipped_steps = 0usize;
    let mut extent_samples: Vec<f32> = Vec::new();

    for (i, step) in steps.iter().enumerate() {
        if !step.valid {
            continue;
        }
        valid_steps += 1;

        let visible_core_count = core.iter().filter(|&&j| step.visible[j]).count();
        core_vis_sum += visible_core_count as f32 / core.len().max(1) as f32;

        let mut step_clipped = false;
        if let Some(bbox) = step.bbox
            && (bbox.x1 < 0.0 || bbox.y1 < 0.0 || bbox.x2 > fw || bbox.y2 > fh)
        {
            step_clipped = true;
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut core_seen = 0usize;

        for &j in core {
            if step.visible[j] {
                let [x, y] = step.coords_px[j];
                if x <= margin_x || x >= fw - margin_x || y <= margin_y || y >= fh - margin_y {
                    step_clipped = true;
                }
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                core_seen += 1;
            }
        }
        if step_clipped {
            clipped_steps += 1;
        }

        if let Some(bbox) = step.bbox {
            let ext = bbox.width().max(bbox.height());
            if ext.is_finite() && ext > 0.0 {
                extent_samples.push(ext);
            }
        } else if core_seen >= 2 {
            let ext = (max_x - min_x).max(max_y - min_y);
            if ext.is_finite() && ext > 0.0 {
                extent_samples.push(ext);
            }
        }

        if let Some(pelvis) = pelvis_anchor(step, skeleton) {
            for j in 0..num_joints {
                if step.visible[j] {
                    let nx = (step.coords_px[j][0] - pelvis[0]) / scale_px;
                    let ny = (step.coords_px[j][1] - pelvis[1]) / scale_px;
                    if nx.is_finite() && ny.is_finite() {
                        coords[i][j] = [nx, ny];
                        visibility[i][j] = 1.0;
                    }
                }
            }
        }

        if let (Some(sh), Some(hp)) = (
            shoulder_mid(step, skeleton),
            true_pelvis(step, skeleton),
        ) {
            let dx = sh[0] - hp[0];
            let dy = sh[1] - hp[1];
            let torso_len = (dx * dx + dy * dy).sqrt();
            if torso_len.is_finite() && torso_len >= 0.15 * scale_px {
                // +x is right, +y is down: upright torso points toward -y, giving angle 0.
                let angle = dx.atan2(-dy);
                if angle.is_finite() {
                    torso_angle_rad[i] = angle;
                    torso_angle_valid[i] = true;
                }
            }
        }
    }

    let mut not_sure_reasons = Vec::new();

    // 1. LowConfidence
    let mean_core_vis = if valid_steps > 0 {
        core_vis_sum / valid_steps as f32
    } else {
        0.0
    };
    if valid_steps == 0 || mean_core_vis < config.min_core_visibility_fraction {
        not_sure_reasons.push(NotSureReason::LowConfidence);
    }

    // 2. ClippedEdge
    if valid_steps > 0
        && (clipped_steps as f32 / valid_steps as f32) >= config.max_clipped_step_fraction
    {
        not_sure_reasons.push(NotSureReason::ClippedEdge);
    }

    // 3. PersonTooSmall
    if valid_steps > 0 {
        let min_dim = fw.min(fh);
        let median_extent = median(&mut extent_samples).unwrap_or(0.0);
        if raw_scale_px < config.min_scale_px
            || median_extent < config.min_person_size_ratio * min_dim
        {
            not_sure_reasons.push(NotSureReason::PersonTooSmall);
        }
    }

    // 4. CameraTilted
    if let Some(roll) = camera_roll_rad
        && (!roll.is_finite() || roll.abs() > config.max_camera_tilt_rad)
    {
        not_sure_reasons.push(NotSureReason::CameraTilted);
    }

    // 5. LargeJump (includes left/right limb-swap spike detection)
    let mut jump_events = 0usize;
    for i in 1..num_steps {
        if !steps[i - 1].valid || !steps[i].valid {
            continue;
        }
        let mut flagged = false;
        for &j in core {
            if visibility[i - 1][j] > 0.5 && visibility[i][j] > 0.5 {
                let d = dist2d(coords[i - 1][j], coords[i][j]);
                if d > config.max_step_jump_norm {
                    flagged = true;
                    break;
                }
            }
        }
        if !flagged {
            for &(l, r) in skeleton.left_right_pairs() {
                if visibility[i - 1][l] > 0.5
                    && visibility[i - 1][r] > 0.5
                    && visibility[i][l] > 0.5
                    && visibility[i][r] > 0.5
                {
                    let stay =
                        dist2d(coords[i][l], coords[i - 1][l]) + dist2d(coords[i][r], coords[i - 1][r]);
                    let swapped =
                        dist2d(coords[i][l], coords[i - 1][r]) + dist2d(coords[i][r], coords[i - 1][l]);
                    if stay > 0.6 && swapped < 0.5 * stay {
                        flagged = true;
                        break;
                    }
                }
            }
        }
        if flagged {
            jump_events += 1;
        }
    }
    if jump_events >= config.min_jump_events.max(1) {
        not_sure_reasons.push(NotSureReason::LargeJump);
    }

    // 6. InsufficientHistory
    let valid_fraction = valid_steps as f32 / num_steps as f32;
    let coverage_ratio = if let (Some(first), Some(last)) = (working.first(), working.last()) {
        if config.window.duration_ms == 0 {
            0.0
        } else {
            let start_clamped = start_f.max(0.0);
            let overlap_start = (first.timestamp_ms as f64).max(start_clamped);
            let overlap_end = (last.timestamp_ms as f64).min(end_f);
            let overlap_ms = (overlap_end - overlap_start).max(0.0);
            (overlap_ms / duration_f).clamp(0.0, 1.0) as f32
        }
    } else {
        0.0
    };
    if valid_fraction < config.min_valid_steps_fraction
        || coverage_ratio < config.min_history_coverage
    {
        not_sure_reasons.push(NotSureReason::InsufficientHistory);
    }

    BridgeWindow {
        bridge_version: BRIDGE_VERSION.to_string(),
        skeleton_id: skeleton,
        end_timestamp_ms,
        window_config: config.window,
        coords,
        visibility,
        torso_angle_rad,
        torso_angle_valid,
        scale_px,
        raw_scale_px,
        not_sure_reasons,
    }
}

fn resample_at(
    frames: &[PixelFrame],
    target_ms: f64,
    num_joints: usize,
    config: &BridgeConfig,
) -> ResampledStep {
    let empty = || ResampledStep {
        valid: false,
        bbox: None,
        coords_px: vec![[0.0, 0.0]; num_joints],
        visible: vec![false; num_joints],
    };

    if frames.is_empty() {
        return empty();
    }
    let first_ts = frames[0].timestamp_ms as f64;
    let last_ts = frames[frames.len() - 1].timestamp_ms as f64;
    if target_ms < first_ts - 1e-6 || target_ms > last_ts + 1e-6 {
        return empty();
    }

    let idx = frames.partition_point(|f| (f.timestamp_ms as f64) < target_ms);
    let (f0, f1) = if idx == 0 {
        (&frames[0], &frames[0])
    } else if idx >= frames.len() {
        let last = &frames[frames.len() - 1];
        (last, last)
    } else {
        let hi = &frames[idx];
        if (hi.timestamp_ms as f64 - target_ms).abs() <= 1e-6 {
            (hi, hi)
        } else {
            (&frames[idx - 1], hi)
        }
    };

    let gap_ms = f1.timestamp_ms.saturating_sub(f0.timestamp_ms);
    if gap_ms > config.max_interp_gap_ms {
        return empty();
    }

    let alpha = if gap_ms == 0 {
        0.0f32
    } else {
        ((target_ms - f0.timestamp_ms as f64) / gap_ms as f64).clamp(0.0, 1.0) as f32
    };
    let inv = 1.0 - alpha;

    let mut coords_px = vec![[0.0, 0.0]; num_joints];
    let mut visible = vec![false; num_joints];
    for j in 0..num_joints {
        let k0 = f0.keypoints[j];
        let k1 = f1.keypoints[j];
        if k0.is_finite()
            && k1.is_finite()
            && k0.score >= config.min_keypoint_score
            && k1.score >= config.min_keypoint_score
        {
            let x = k0.x * inv + k1.x * alpha;
            let y = k0.y * inv + k1.y * alpha;
            if x.is_finite() && y.is_finite() {
                coords_px[j] = [x, y];
                visible[j] = true;
            }
        }
    }

    let bbox = match (f0.bbox, f1.bbox) {
        (Some(b0), Some(b1)) => Some(BoundingBox::new(
            b0.x1 * inv + b1.x1 * alpha,
            b0.y1 * inv + b1.y1 * alpha,
            b0.x2 * inv + b1.x2 * alpha,
            b0.y2 * inv + b1.y2 * alpha,
            b0.score * inv + b1.score * alpha,
        )),
        _ => None,
    };

    ResampledStep {
        valid: true,
        bbox,
        coords_px,
        visible,
    }
}

fn true_pelvis(step: &ResampledStep, skeleton: SkeletonId) -> Option<[f32; 2]> {
    if let Some(idx) = skeleton.joint_index(JointRole::Pelvis)
        && step.visible[idx]
    {
        return Some(step.coords_px[idx]);
    }
    let lh = skeleton.joint_index(JointRole::LeftHip)?;
    let rh = skeleton.joint_index(JointRole::RightHip)?;
    if step.visible[lh] && step.visible[rh] {
        Some([
            (step.coords_px[lh][0] + step.coords_px[rh][0]) * 0.5,
            (step.coords_px[lh][1] + step.coords_px[rh][1]) * 0.5,
        ])
    } else {
        None
    }
}

fn pelvis_anchor(step: &ResampledStep, skeleton: SkeletonId) -> Option<[f32; 2]> {
    if let Some(p) = true_pelvis(step, skeleton) {
        return Some(p);
    }
    // Single visible hip fallback.
    let lh = skeleton.joint_index(JointRole::LeftHip)?;
    let rh = skeleton.joint_index(JointRole::RightHip)?;
    if step.visible[lh] {
        return Some(step.coords_px[lh]);
    }
    if step.visible[rh] {
        return Some(step.coords_px[rh]);
    }
    // Shoulders midpoint fallback.
    if let Some(sh) = shoulder_mid(step, skeleton) {
        return Some(sh);
    }
    // Knees midpoint fallback.
    if let (Some(lk), Some(rk)) = (
        skeleton.joint_index(JointRole::LeftKnee),
        skeleton.joint_index(JointRole::RightKnee),
    ) && step.visible[lk]
        && step.visible[rk]
    {
        return Some([
            (step.coords_px[lk][0] + step.coords_px[rk][0]) * 0.5,
            (step.coords_px[lk][1] + step.coords_px[rk][1]) * 0.5,
        ]);
    }
    // Mean of all visible core joints.
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut n = 0usize;
    for &j in skeleton.core_body_indices() {
        if step.visible[j] {
            sx += step.coords_px[j][0];
            sy += step.coords_px[j][1];
            n += 1;
        }
    }
    if n > 0 {
        Some([sx / n as f32, sy / n as f32])
    } else {
        None
    }
}

fn shoulder_mid(step: &ResampledStep, skeleton: SkeletonId) -> Option<[f32; 2]> {
    let ls = skeleton.joint_index(JointRole::LeftShoulder)?;
    let rs = skeleton.joint_index(JointRole::RightShoulder)?;
    if step.visible[ls] && step.visible[rs] {
        return Some([
            (step.coords_px[ls][0] + step.coords_px[rs][0]) * 0.5,
            (step.coords_px[ls][1] + step.coords_px[rs][1]) * 0.5,
        ]);
    }
    if let Some(neck) = skeleton.joint_index(JointRole::Neck)
        && step.visible[neck]
    {
        return Some(step.coords_px[neck]);
    }
    None
}

fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some((values[mid - 1] + values[mid]) * 0.5)
    }
}

/// Stateful ring buffer collecting streaming frames and producing the latest [`BridgeWindow`].
#[derive(Debug, Clone)]
pub struct BridgeBuffer {
    frame_width: u32,
    frame_height: u32,
    skeleton: SkeletonId,
    coordinate_space: CoordinateSpace,
    config: BridgeConfig,
    frames: VecDeque<DotTableFrame>,
    max_retention_ms: u64,
}

impl BridgeBuffer {
    pub fn new(
        frame_width: u32,
        frame_height: u32,
        skeleton: SkeletonId,
        coordinate_space: CoordinateSpace,
        config: BridgeConfig,
    ) -> Self {
        let max_retention_ms = config
            .window
            .duration_ms
            .saturating_add(config.max_interp_gap_ms.saturating_mul(2));
        Self {
            frame_width,
            frame_height,
            skeleton,
            coordinate_space,
            config,
            frames: VecDeque::new(),
            max_retention_ms,
        }
    }

    pub fn push(&mut self, frame: DotTableFrame) {
        let latest_ts = frame.timestamp_ms;
        self.frames.push_back(frame);
        let cutoff = latest_ts.saturating_sub(self.max_retention_ms);
        while let Some(front) = self.frames.front() {
            if front.timestamp_ms < cutoff {
                self.frames.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Builds a window ending at the latest pushed timestamp, or `None` if empty.
    pub fn build_latest(&self, camera_roll_rad: Option<f32>) -> Option<BridgeWindow> {
        let end_ts = self.frames.iter().map(|f| f.timestamp_ms).max()?;
        let slice: Vec<DotTableFrame> = self.frames.iter().cloned().collect();
        Some(build_window(
            &slice,
            self.frame_width,
            self.frame_height,
            self.skeleton,
            self.coordinate_space,
            end_ts,
            camera_roll_rad,
            &self.config,
        ))
    }
}
