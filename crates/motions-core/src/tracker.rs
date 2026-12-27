//! Single-patient bounding-box tracker so the skeleton stays locked on the patient
//! and ignores bystanders or background reflections.

use serde::{Deserialize, Serialize};

use crate::types::{BoundingBox, Keypoint};

/// Configuration for [`PersonTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrackerConfig {
    /// Minimum detector score required to consider a candidate.
    pub min_detection_score: f32,
    /// Minimum combined match score to associate a candidate with the active track.
    pub min_match_score: f32,
    /// Weight given to box IoU when matching the active track.
    pub iou_weight: f32,
    /// Weight given to normalized center proximity when matching the active track.
    pub center_weight: f32,
    /// Number of consecutive missed frames before dropping the track and re-initializing.
    pub max_missed_frames: u32,
    /// Padding ratio applied around the tracked box/skeleton when emitting the next crop box.
    pub crop_pad_ratio: f32,
    /// Number of consecutive tracked frames between periodic full-frame detector refreshes.
    pub re_detect_interval: u32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            min_detection_score: 0.35,
            min_match_score: 0.25,
            iou_weight: 0.65,
            center_weight: 0.35,
            max_missed_frames: 15,
            crop_pad_ratio: 0.20,
            re_detect_interval: 20,
        }
    }
}

/// One detected person candidate in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectionCandidate {
    pub bbox: BoundingBox,
    pub keypoints: Option<Vec<Keypoint>>,
}

/// Output of one tracker update step.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackUpdate {
    pub selected_index: Option<usize>,
    pub bbox: Option<BoundingBox>,
    pub next_crop_box: Option<BoundingBox>,
    pub should_run_detector: bool,
    pub missed_frames: u32,
}

/// Deterministic single-patient tracker.
#[derive(Debug, Clone)]
pub struct PersonTracker {
    config: TrackerConfig,
    active_bbox: Option<BoundingBox>,
    missed_frames: u32,
    frames_since_detect: u32,
}

impl PersonTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            active_bbox: None,
            missed_frames: 0,
            frames_since_detect: 0,
        }
    }

    /// Manually locks the tracker onto an initial patient bounding box.
    pub fn lock_box(&mut self, bbox: BoundingBox) {
        self.active_bbox = Some(bbox);
        self.missed_frames = 0;
        self.frames_since_detect = 0;
    }

    /// Clears the active track state.
    pub fn reset(&mut self) {
        self.active_bbox = None;
        self.missed_frames = 0;
        self.frames_since_detect = 0;
    }

    /// Updates the track using the current frame's person candidates.
    pub fn update(
        &mut self,
        candidates: &[DetectionCandidate],
        frame_width: u32,
        frame_height: u32,
    ) -> TrackUpdate {
        let fw = frame_width as f32;
        let fh = frame_height as f32;
        let diag = (fw * fw + fh * fh).sqrt().max(1.0);

        let selected = match self.active_bbox {
            None => self.select_initial(candidates, fw, fh),
            Some(prev) => self.select_match(prev, candidates, diag),
        };

        if let Some(idx) = selected {
            let cand = &candidates[idx];
            self.active_bbox = Some(cand.bbox);
            self.missed_frames = 0;
            self.frames_since_detect = self.frames_since_detect.saturating_add(1);

            let should_run_detector = self.frames_since_detect >= self.config.re_detect_interval;
            if should_run_detector {
                self.frames_since_detect = 0;
            }

            let crop_source = bbox_from_keypoints(cand.keypoints.as_deref(), cand.bbox.score)
                .unwrap_or(cand.bbox);
            let next_crop_box = crop_source.pad_clamped(self.config.crop_pad_ratio, fw, fh);

            TrackUpdate {
                selected_index: Some(idx),
                bbox: Some(cand.bbox),
                next_crop_box: Some(next_crop_box),
                should_run_detector,
                missed_frames: 0,
            }
        } else {
            self.missed_frames = self.missed_frames.saturating_add(1);
            self.frames_since_detect = 0;

            let next_crop_box = if self.missed_frames >= self.config.max_missed_frames {
                self.active_bbox = None;
                None
            } else {
                self.active_bbox
                    .map(|b| b.pad_clamped(self.config.crop_pad_ratio, fw, fh))
            };

            TrackUpdate {
                selected_index: None,
                bbox: None,
                next_crop_box,
                should_run_detector: true,
                missed_frames: self.missed_frames,
            }
        }
    }

    fn select_initial(
        &self,
        candidates: &[DetectionCandidate],
        frame_w: f32,
        frame_h: f32,
    ) -> Option<usize> {
        let frame_area = (frame_w * frame_h).max(1.0);
        let frame_cx = frame_w * 0.5;
        let frame_cy = frame_h * 0.5;
        let max_dist = (frame_cx * frame_cx + frame_cy * frame_cy).sqrt().max(1.0);

        let mut best: Option<(usize, f32)> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if !cand.bbox.is_finite()
                || cand.bbox.score < self.config.min_detection_score
                || cand.bbox.area() <= 1e-3
            {
                continue;
            }
            let area_norm = (cand.bbox.area() / frame_area).clamp(0.0, 1.0);
            let [cx, cy] = cand.bbox.center();
            let dist = ((cx - frame_cx).powi(2) + (cy - frame_cy).powi(2)).sqrt();
            let centrality = (1.0 - dist / max_dist).clamp(0.0, 1.0);
            let score = 0.40 * cand.bbox.score.clamp(0.0, 1.0) + 0.40 * area_norm + 0.20 * centrality;

            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((idx, score));
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn select_match(
        &self,
        prev: BoundingBox,
        candidates: &[DetectionCandidate],
        diag: f32,
    ) -> Option<usize> {
        let [pcx, pcy] = prev.center();
        let prev_area = prev.area().max(1.0);
        let weight_sum = (self.config.iou_weight + self.config.center_weight).max(1e-6);

        let mut best: Option<(usize, f32)> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if !cand.bbox.is_finite()
                || cand.bbox.score < self.config.min_detection_score
                || cand.bbox.area() <= 1e-3
            {
                continue;
            }
            let iou = prev.iou(&cand.bbox);
            let [cx, cy] = cand.bbox.center();
            let dist = ((cx - pcx).powi(2) + (cy - pcy).powi(2)).sqrt();
            let center_prox = (1.0 - dist / (diag * 0.5)).clamp(0.0, 1.0);
            let cand_area = cand.bbox.area().max(1.0);
            let area_sim = (prev_area.min(cand_area) / prev_area.max(cand_area)).clamp(0.0, 1.0);

            let base_score =
                (self.config.iou_weight * iou + self.config.center_weight * center_prox)
                    / weight_sum;
            let score = base_score * (0.75 + 0.25 * area_sim);

            if score >= self.config.min_match_score
                && best.is_none_or(|(_, best_score)| score > best_score)
            {
                best = Some((idx, score));
            }
        }
        best.map(|(idx, _)| idx)
    }
}

fn bbox_from_keypoints(keypoints: Option<&[Keypoint]>, score: f32) -> Option<BoundingBox> {
    let kps = keypoints?;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut count = 0usize;

    for kp in kps {
        if kp.is_finite() && kp.score >= 0.30 {
            min_x = min_x.min(kp.x);
            min_y = min_y.min(kp.y);
            max_x = max_x.max(kp.x);
            max_y = max_y.max(kp.y);
            count += 1;
        }
    }

    if count >= 4 && max_x > min_x && max_y > min_y {
        Some(BoundingBox::new(min_x, min_y, max_x, max_y, score))
    } else {
        None
    }
}
