//! Seeing-model mini-clip shootout metrics: speed, detector-skip ratio,
//! confidence, bone-length stability (CV), jump rate, and left/right limb-swap rate.

use std::path::PathBuf;

use anyhow::Result;
use motions_core::{DotTable, SkeletonId, TrackerConfig};
use serde::{Deserialize, Serialize};

use crate::pose::{PoseBackend, extract_dot_table};

/// Aggregate stability and speed metrics for one candidate pose backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShootoutMetrics {
    pub backend_id: String,
    pub skeleton_id: SkeletonId,
    pub num_frames: usize,
    pub mean_inference_ms: f32,
    pub fps: f32,
    pub detector_skip_ratio: f32,
    pub mean_core_confidence: f32,
    pub bone_length_cv: f32,
    pub jump_rate: f32,
    pub limb_swap_rate: f32,
    pub mean_keypoint_error_px: Option<f32>,
}

/// Evaluates temporal bone stability, flicker jumps, and limb swaps on a [`DotTable`].
pub fn evaluate_dot_table_stability(
    table: &DotTable,
    ground_truth: Option<&DotTable>,
    inference_ms_total: f32,
    skipped_detector_frames: usize,
) -> ShootoutMetrics {
    let skeleton = table.header.skeleton_id;
    let core = skeleton.core_body_indices();
    let num_frames = table.frames.len();
    let min_score = 0.30f32;

    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;
    let mut bone_series: Vec<Vec<f32>> = vec![Vec::new(); skeleton.scale_bones().len()];
    let mut jump_events = 0usize;
    let mut swap_events = 0usize;
    let mut transitions = 0usize;

    for (t, frame) in table.frames.iter().enumerate() {
        for &j in core {
            if let Some(kp) = frame.keypoints.get(j) {
                conf_sum += kp.score;
                conf_count += 1;
            }
        }
        for (bi, &(a, b, _)) in skeleton.scale_bones().iter().enumerate() {
            if let (Some(ka), Some(kb)) = (frame.keypoints.get(a), frame.keypoints.get(b))
                && ka.score >= min_score
                && kb.score >= min_score
            {
                let d = dist2d(ka.x, ka.y, kb.x, kb.y);
                if d.is_finite() && d > 1.0 {
                    bone_series[bi].push(d);
                }
            }
        }

        if t > 0 {
            let prev = &table.frames[t - 1];
            transitions += 1;
            let mut jumped = false;
            for &j in core {
                if let (Some(k0), Some(k1)) = (prev.keypoints.get(j), frame.keypoints.get(j))
                    && k0.score >= min_score
                    && k1.score >= min_score
                {
                    let d = dist2d(k0.x, k0.y, k1.x, k1.y);
                    if d > table.header.width.min(table.header.height) as f32 * 0.25 {
                        jumped = true;
                        break;
                    }
                }
            }
            if jumped {
                jump_events += 1;
            }

            let mut swapped = false;
            for &(l, r) in skeleton.left_right_pairs() {
                if let (Some(l0), Some(r0), Some(l1), Some(r1)) = (
                    prev.keypoints.get(l),
                    prev.keypoints.get(r),
                    frame.keypoints.get(l),
                    frame.keypoints.get(r),
                ) && l0.score >= min_score
                    && r0.score >= min_score
                    && l1.score >= min_score
                    && r1.score >= min_score
                {
                    let stay = dist2d(l1.x, l1.y, l0.x, l0.y) + dist2d(r1.x, r1.y, r0.x, r0.y);
                    let flip = dist2d(l1.x, l1.y, r0.x, r0.y) + dist2d(r1.x, r1.y, l0.x, l0.y);
                    if stay > 40.0 && flip < 0.5 * stay {
                        swapped = true;
                        break;
                    }
                }
            }
            if swapped {
                swap_events += 1;
            }
        }
    }

    let mut cv_sum = 0.0f32;
    let mut cv_count = 0usize;
    for series in &bone_series {
        if series.len() >= 2 {
            let mean = series.iter().sum::<f32>() / series.len() as f32;
            if mean > 1e-3 {
                let var = series.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>()
                    / series.len() as f32;
                cv_sum += var.sqrt() / mean;
                cv_count += 1;
            }
        }
    }

    let mean_keypoint_error_px = ground_truth.and_then(|gt| {
        let mut err_sum = 0.0f32;
        let mut err_n = 0usize;
        for (f_pred, f_gt) in table.frames.iter().zip(gt.frames.iter()) {
            for &j in core {
                if let (Some(p), Some(g)) = (f_pred.keypoints.get(j), f_gt.keypoints.get(j))
                    && g.score >= min_score
                {
                    err_sum += dist2d(p.x, p.y, g.x, g.y);
                    err_n += 1;
                }
            }
        }
        (err_n > 0).then_some(err_sum / err_n as f32)
    });

    let mean_inference_ms = if num_frames > 0 {
        inference_ms_total / num_frames as f32
    } else {
        0.0
    };
    let fps = if mean_inference_ms > 1e-4 {
        1000.0 / mean_inference_ms
    } else {
        0.0
    };

    ShootoutMetrics {
        backend_id: table.header.pose_model_id.clone(),
        skeleton_id: skeleton,
        num_frames,
        mean_inference_ms,
        fps,
        detector_skip_ratio: if num_frames > 0 {
            skipped_detector_frames as f32 / num_frames as f32
        } else {
            0.0
        },
        mean_core_confidence: if conf_count > 0 {
            conf_sum / conf_count as f32
        } else {
            0.0
        },
        bone_length_cv: if cv_count > 0 {
            cv_sum / cv_count as f32
        } else {
            0.0
        },
        jump_rate: if transitions > 0 {
            jump_events as f32 / transitions as f32
        } else {
            0.0
        },
        limb_swap_rate: if transitions > 0 {
            swap_events as f32 / transitions as f32
        } else {
            0.0
        },
        mean_keypoint_error_px,
    }
}

/// Runs one or more pose backends over a list of mini-clips and aggregates metrics.
pub fn run_shootout(
    clips: &[PathBuf],
    backends: &mut [Box<dyn PoseBackend>],
    max_frames_per_clip: Option<usize>,
) -> Result<Vec<ShootoutMetrics>> {
    let mut results = Vec::with_capacity(backends.len());
    for backend in backends.iter_mut() {
        let mut total_frames = 0usize;
        let mut total_ms = 0.0f32;
        let mut total_skipped = 0usize;
        let mut conf_weighted = 0.0f32;
        let mut cv_weighted = 0.0f32;
        let mut jump_weighted = 0.0f32;
        let mut swap_weighted = 0.0f32;

        for (idx, clip) in clips.iter().enumerate() {
            let video_id = format!("shootout_{idx}");
            let (table, clip_ms, skipped) = extract_dot_table(
                clip,
                &video_id,
                "shootout_subject",
                backend.as_mut(),
                TrackerConfig::default(),
                max_frames_per_clip,
            )?;
            let m = evaluate_dot_table_stability(&table, None, clip_ms, skipped);
            let w = m.num_frames as f32;
            total_frames += m.num_frames;
            total_ms += clip_ms;
            total_skipped += skipped;
            conf_weighted += m.mean_core_confidence * w;
            cv_weighted += m.bone_length_cv * w;
            jump_weighted += m.jump_rate * w;
            swap_weighted += m.limb_swap_rate * w;
        }

        let denom = total_frames.max(1) as f32;
        let mean_ms = total_ms / denom;
        results.push(ShootoutMetrics {
            backend_id: backend.info().model_id.clone(),
            skeleton_id: backend.info().skeleton_id,
            num_frames: total_frames,
            mean_inference_ms: mean_ms,
            fps: if mean_ms > 1e-4 { 1000.0 / mean_ms } else { 0.0 },
            detector_skip_ratio: total_skipped as f32 / denom,
            mean_core_confidence: conf_weighted / denom,
            bone_length_cv: cv_weighted / denom,
            jump_rate: jump_weighted / denom,
            limb_swap_rate: swap_weighted / denom,
            mean_keypoint_error_px: None,
        });
    }
    Ok(results)
}

fn dist2d(x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let dx = x1 - x2;
    let dy = y1 - y2;
    (dx * dx + dy * dy).sqrt()
}
