//! Pluggable 1-stage and 2-stage pose estimation backends over ONNX Runtime (`ort`).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use motions_core::{
    BoundingBox, CoordinateSpace, DetectionCandidate, DotTable, DotTableFrame, DotTableHeader,
    Keypoint, PersonTracker, SkeletonId, TrackerConfig,
};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use serde::{Deserialize, Serialize};

use crate::checksum::sha256_file;
use crate::video::{
    DecodedFrame, crop_and_resize_rgb, letterbox_rgb, read_video_frames, rgb_to_nchw_f32,
};

/// Provenance metadata recorded into every emitted dot table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseModelInfo {
    pub model_id: String,
    pub model_version: String,
    pub skeleton_id: SkeletonId,
    pub pose_sha256: String,
    pub detector_model_id: Option<String>,
    pub detector_sha256: Option<String>,
}

/// Output of one frame's pose inference step.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseFrameResult {
    pub detections: Vec<DetectionCandidate>,
    pub ran_detector: bool,
    pub inference_ms: f32,
}

/// Unified interface implemented by 1-stage and 2-stage ONNX pose backends.
pub trait PoseBackend: Send {
    fn info(&self) -> &PoseModelInfo;
    fn infer_frame(
        &mut self,
        frame: &DecodedFrame,
        hint_crop: Option<BoundingBox>,
    ) -> Result<PoseFrameResult>;
}

/// Output tensor decoding format for 1-stage ONNX pose models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OneStageFormat {
    /// RTMO-style `[1, N, 5]` boxes + `[1, N, K, 3]` keypoints (falls back to `[1, K, 3]`).
    RtmoCoco17,
    /// MoveNet-style `[1, 1, 17, 3]` normalized `[y, x, score]`.
    #[serde(alias = "movenet17")]
    MoveNet17,
    /// Direct `[1, K, 3]` normalized `[x, y, score]`.
    SimpleKeypoints,
}

/// Inspects a 1-stage ONNX pose model's first input tensor and returns its static
/// 4D shape (`[1, H, W, 3]` for NHWC or `[1, 3, H, W]` for NCHW), if statically known.
pub fn inspect_onnx_input_size(model_path: &Path) -> Result<Option<Vec<usize>>> {
    let session = crate::ort_err(
        crate::ort_err(
            crate::ort_err(Session::builder(crate::ort_env()))?
                .with_intra_threads(1),
        )?
        .commit_from_file(model_path),
    )
    .with_context(|| format!("inspect ONNX model: {}", model_path.display()))?;

    let Some(ValueType::Tensor { shape, .. }) = session.inputs().first().map(|i| i.dtype()) else {
        return Ok(None);
    };
    if shape.len() != 4 {
        return Ok(None);
    }
    let d1 = shape[1];
    let d2 = shape[2];
    let d3 = shape[3];
    // NHWC: [N, H, W, 3]
    if d3 == 3 && d1 > 0 && d2 > 0 {
        return Ok(Some(vec![1, d1 as usize, d2 as usize, 3]));
    }
    // NCHW: [N, 3, H, W]
    if d1 == 3 && d2 > 0 && d3 > 0 {
        return Ok(Some(vec![1, 3, d2 as usize, d3 as usize]));
    }
    Ok(None)
}

/// One-stage ONNX Runtime pose backend (e.g., RTMO or MoveNet).
pub struct OneStageOnnxPoseBackend {
    info: PoseModelInfo,
    session: Session,
    input_w: usize,
    input_h: usize,
    format: OneStageFormat,
}

impl OneStageOnnxPoseBackend {
    pub fn load(
        model_path: &Path,
        model_id: &str,
        model_version: &str,
        skeleton_id: SkeletonId,
        input_w: usize,
        input_h: usize,
        format: OneStageFormat,
    ) -> Result<Self> {
        let sha = sha256_file(model_path)?;
        let session = crate::ort_err(
            crate::ort_err(
                crate::ort_err(Session::builder(crate::ort_env()))?
                    .with_intra_threads(4),
            )?
            .commit_from_file(model_path),
        )
        .with_context(|| format!("load pose ONNX model: {}", model_path.display()))?;

        Ok(Self {
            info: PoseModelInfo {
                model_id: model_id.to_string(),
                model_version: model_version.to_string(),
                skeleton_id,
                pose_sha256: sha,
                detector_model_id: None,
                detector_sha256: None,
            },
            session,
            input_w: input_w.max(16),
            input_h: input_h.max(16),
            format,
        })
    }
}

impl PoseBackend for OneStageOnnxPoseBackend {
    fn info(&self) -> &PoseModelInfo {
        &self.info
    }

    fn infer_frame(
        &mut self,
        frame: &DecodedFrame,
        _hint_crop: Option<BoundingBox>,
    ) -> Result<PoseFrameResult> {
        let start = Instant::now();
        let (letterboxed, transform) = letterbox_rgb(
            &frame.rgb24,
            frame.width as usize,
            frame.height as usize,
            self.input_w,
            self.input_h,
        );
        let (is_nhwc, elem_ty) = match self.session.inputs().first().map(|i| i.dtype()) {
            Some(ValueType::Tensor { ty, shape, .. }) => {
                let is_nhwc = shape.get(3) == Some(&3)
                    || (self.format == OneStageFormat::MoveNet17
                        && shape.len() == 4
                        && shape[3] == 3);
                (is_nhwc, *ty)
            }
            _ => (false, TensorElementType::Float32),
        };
        let outputs = if is_nhwc {
            match elem_ty {
                TensorElementType::Int32 => {
                    let data_i32: Vec<i32> = letterboxed.iter().map(|&b| i32::from(b)).collect();
                    let input =
                        Tensor::from_array(([1usize, self.input_h, self.input_w, 3], data_i32))
                            .context("build pose NHWC int32 input tensor")?;
                    self.session
                        .run(ort::inputs![input])
                        .context("run 1-stage pose inference")?
                }
                TensorElementType::Uint8 => {
                    let input =
                        Tensor::from_array(([1usize, self.input_h, self.input_w, 3], letterboxed))
                            .context("build pose NHWC uint8 input tensor")?;
                    self.session
                        .run(ort::inputs![input])
                        .context("run 1-stage pose inference")?
                }
                _ => {
                    let data_f32: Vec<f32> = letterboxed.iter().map(|&b| f32::from(b)).collect();
                    let input =
                        Tensor::from_array(([1usize, self.input_h, self.input_w, 3], data_f32))
                            .context("build pose NHWC float32 input tensor")?;
                    self.session
                        .run(ort::inputs![input])
                        .context("run 1-stage pose inference")?
                }
            }
        } else {
            let nchw = rgb_to_nchw_f32(&letterboxed, self.input_w, self.input_h);
            let input = Tensor::from_array(([1usize, 3, self.input_h, self.input_w], nchw))
                .context("build pose input tensor")?;
            self.session
                .run(ort::inputs![input])
                .context("run 1-stage pose inference")?
        };

        let k_expected = self.info.skeleton_id.num_joints();
        let mut detections = Vec::new();

        if outputs.len() >= 2 && self.format == OneStageFormat::RtmoCoco17 {
            let (det_shape, det_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .context("extract RTMO dets tensor")?;
            let (kp_shape, kp_data) = outputs[1]
                .try_extract_tensor::<f32>()
                .context("extract RTMO keypoints tensor")?;
            let n_det = det_shape.get(1).copied().unwrap_or(0).max(0) as usize;
            let k_decoded = kp_shape
                .get(2)
                .copied()
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .unwrap_or(k_expected)
                .max(k_expected);
            for i in 0..n_det {
                let d_base = i * 5;
                if d_base + 4 >= det_data.len() {
                    break;
                }
                let score = det_data[d_base + 4];
                if score < 0.25 {
                    continue;
                }
                let p1 = transform.unletterbox_point(det_data[d_base], det_data[d_base + 1]);
                let p2 = transform.unletterbox_point(det_data[d_base + 2], det_data[d_base + 3]);
                let mut kps = Vec::with_capacity(k_decoded);
                let kp_base = i * k_decoded * 3;
                for k in 0..k_decoded {
                    let o = kp_base + k * 3;
                    if o + 2 < kp_data.len() {
                        let pt = transform.unletterbox_point(kp_data[o], kp_data[o + 1]);
                        kps.push(Keypoint::new(pt[0], pt[1], kp_data[o + 2]));
                    } else {
                        kps.push(Keypoint::new(0.0, 0.0, 0.0));
                    }
                }
                detections.push(DetectionCandidate {
                    bbox: BoundingBox::new(p1[0], p1[1], p2[0], p2[1], score),
                    keypoints: Some(kps),
                });
            }
        } else {
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .context("extract 1-stage keypoints tensor")?;
            let k_from_shape = match shape.len() {
                4 => shape.get(2).copied(),
                3 => shape.get(1).copied(),
                2 => shape.first().copied(),
                _ => None,
            };
            let k_decoded = k_from_shape
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .unwrap_or(k_expected)
                .max(k_expected);
            let mut kps = Vec::with_capacity(k_decoded);
            let is_yxs = self.format == OneStageFormat::MoveNet17
                || (shape.len() == 4 && shape[2] == 17 && shape[3] == 3);
            for k in 0..k_decoded {
                let o = k * 3;
                if o + 2 < data.len() {
                    let (nx, ny, s) = if is_yxs {
                        (data[o + 1], data[o], data[o + 2])
                    } else {
                        (data[o], data[o + 1], data[o + 2])
                    };
                    let lx = nx.clamp(0.0, 1.0) * self.input_w as f32;
                    let ly = ny.clamp(0.0, 1.0) * self.input_h as f32;
                    let pt = transform.unletterbox_point(lx, ly);
                    kps.push(Keypoint::new(pt[0], pt[1], s.clamp(0.0, 1.0)));
                } else {
                    kps.push(Keypoint::new(0.0, 0.0, 0.0));
                }
            }
            let bbox = bbox_from_kps(&kps, frame.width as f32, frame.height as f32);
            detections.push(DetectionCandidate {
                bbox,
                keypoints: Some(kps),
            });
        }

        Ok(PoseFrameResult {
            detections,
            ran_detector: false,
            inference_ms: start.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

/// Two-stage top-down ONNX Runtime pose backend (person detector + crop pose model).
///
/// Reuses `hint_crop` on intermediate frames to skip the detector for speed.
pub struct TwoStageOnnxPoseBackend {
    info: PoseModelInfo,
    detector_session: Session,
    pose_session: Session,
    det_w: usize,
    det_h: usize,
    pose_w: usize,
    pose_h: usize,
}

impl TwoStageOnnxPoseBackend {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        detector_path: &Path,
        detector_id: &str,
        pose_path: &Path,
        pose_id: &str,
        pose_version: &str,
        skeleton_id: SkeletonId,
        det_w: usize,
        det_h: usize,
        pose_w: usize,
        pose_h: usize,
    ) -> Result<Self> {
        let det_sha = sha256_file(detector_path)?;
        let pose_sha = sha256_file(pose_path)?;

        let detector_session = crate::ort_err(
            crate::ort_err(
                crate::ort_err(Session::builder(crate::ort_env()))?
                    .with_intra_threads(4),
            )?
            .commit_from_file(detector_path),
        )
        .with_context(|| format!("load detector ONNX: {}", detector_path.display()))?;
        let pose_session = crate::ort_err(
            crate::ort_err(
                crate::ort_err(Session::builder(crate::ort_env()))?
                    .with_intra_threads(4),
            )?
            .commit_from_file(pose_path),
        )
        .with_context(|| format!("load top-down pose ONNX: {}", pose_path.display()))?;

        Ok(Self {
            info: PoseModelInfo {
                model_id: pose_id.to_string(),
                model_version: pose_version.to_string(),
                skeleton_id,
                pose_sha256: pose_sha,
                detector_model_id: Some(detector_id.to_string()),
                detector_sha256: Some(det_sha),
            },
            detector_session,
            pose_session,
            det_w: det_w.max(16),
            det_h: det_h.max(16),
            pose_w: pose_w.max(16),
            pose_h: pose_h.max(16),
        })
    }
}

impl PoseBackend for TwoStageOnnxPoseBackend {
    fn info(&self) -> &PoseModelInfo {
        &self.info
    }

    fn infer_frame(
        &mut self,
        frame: &DecodedFrame,
        hint_crop: Option<BoundingBox>,
    ) -> Result<PoseFrameResult> {
        let start = Instant::now();
        let fw = frame.width as f32;
        let fh = frame.height as f32;

        let (crop, ran_detector) = if let Some(hint) = hint_crop {
            (hint, false)
        } else {
            let (lb, transform) =
                letterbox_rgb(&frame.rgb24, frame.width as usize, frame.height as usize, self.det_w, self.det_h);
            let nchw = rgb_to_nchw_f32(&lb, self.det_w, self.det_h);
            let input = Tensor::from_array(([1usize, 3, self.det_h, self.det_w], nchw))?;
            let outputs = self.detector_session.run(ort::inputs![input])?;
            let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            let detected = if data.len() >= 5 {
                let p1 = transform.unletterbox_point(data[0], data[1]);
                let p2 = transform.unletterbox_point(data[2], data[3]);
                BoundingBox::new(p1[0], p1[1], p2[0], p2[1], data[4].clamp(0.0, 1.0))
            } else {
                BoundingBox::new(0.0, 0.0, fw, fh, 0.5)
            };
            (detected, true)
        };

        let cropped = crop_and_resize_rgb(
            &frame.rgb24,
            frame.width as usize,
            frame.height as usize,
            crop,
            self.pose_w,
            self.pose_h,
        );
        let nchw = rgb_to_nchw_f32(&cropped, self.pose_w, self.pose_h);
        let input = Tensor::from_array(([1usize, 3, self.pose_h, self.pose_w], nchw))?;
        let outputs = self.pose_session.run(ort::inputs![input])?;

        let k_expected = self.info.skeleton_id.num_joints();
        let cw = crop.width().max(1.0);
        let ch = crop.height().max(1.0);
        let mut kps = Vec::with_capacity(k_expected);

        if outputs.len() >= 2 {
            // SimCC output: simcc_x [1, K, W*2], simcc_y [1, K, H*2]
            let (sx_shape, sx_data) = outputs[0].try_extract_tensor::<f32>()?;
            let (sy_shape, sy_data) = outputs[1].try_extract_tensor::<f32>()?;
            let wx = sx_shape.get(2).copied().unwrap_or(1).max(1) as usize;
            let wy = sy_shape.get(2).copied().unwrap_or(1).max(1) as usize;
            for k in 0..k_expected {
                let (ix, vx) = argmax(&sx_data[k * wx..((k + 1) * wx).min(sx_data.len())]);
                let (iy, vy) = argmax(&sy_data[k * wy..((k + 1) * wy).min(sy_data.len())]);
                let px = crop.x1 + (ix as f32 / wx as f32) * cw;
                let py = crop.y1 + (iy as f32 / wy as f32) * ch;
                let score = ((vx + vy) * 0.5).clamp(0.0, 1.0);
                kps.push(Keypoint::new(px, py, score));
            }
        } else {
            let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            for k in 0..k_expected {
                let o = k * 3;
                if o + 2 < data.len() {
                    let px = crop.x1 + data[o].clamp(0.0, 1.0) * cw;
                    let py = crop.y1 + data[o + 1].clamp(0.0, 1.0) * ch;
                    kps.push(Keypoint::new(px, py, data[o + 2].clamp(0.0, 1.0)));
                } else {
                    kps.push(Keypoint::new(0.0, 0.0, 0.0));
                }
            }
        }

        Ok(PoseFrameResult {
            detections: vec![DetectionCandidate {
                bbox: crop,
                keypoints: Some(kps),
            }],
            ran_detector,
            inference_ms: start.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

/// Remaps source-model keypoints into the target skeleton's canonical joint order
/// using `joint_map` (`canonical joint name -> source keypoint index`).
/// Unmapped canonical joints are emitted as zero-confidence keypoints.
pub fn remap_keypoints_with_joint_map(
    source_kps: &[Keypoint],
    target_skeleton: SkeletonId,
    joint_map: &BTreeMap<String, usize>,
) -> Vec<Keypoint> {
    target_skeleton
        .joint_names()
        .iter()
        .map(|name| {
            joint_map
                .get(*name)
                .and_then(|&idx| source_kps.get(idx))
                .copied()
                .unwrap_or_else(|| Keypoint::new(0.0, 0.0, 0.0))
        })
        .collect()
}

/// Runs `ffmpeg` decoding, single-patient tracking (skipping the detector between
/// refreshes), and emits a validated checksummed [`DotTable`].
pub fn extract_dot_table(
    video_path: &Path,
    video_id: &str,
    person_id: &str,
    backend: &mut dyn PoseBackend,
    tracker_cfg: TrackerConfig,
    max_frames: Option<usize>,
) -> Result<(DotTable, f32, usize)> {
    extract_dot_table_with_joint_map(
        video_path,
        video_id,
        person_id,
        backend,
        tracker_cfg,
        max_frames,
        None,
    )
}

/// Same as [`extract_dot_table`] but optionally remaps each detection's keypoints
/// from a custom source skeleton into the canonical target skeleton before tracking.
#[allow(clippy::too_many_arguments)]
pub fn extract_dot_table_with_joint_map(
    video_path: &Path,
    video_id: &str,
    person_id: &str,
    backend: &mut dyn PoseBackend,
    tracker_cfg: TrackerConfig,
    max_frames: Option<usize>,
    joint_map: Option<&BTreeMap<String, usize>>,
) -> Result<(DotTable, f32, usize)> {
    let (meta, decoded_frames) = read_video_frames(video_path, max_frames)?;
    if decoded_frames.is_empty() {
        bail!("no video frames decoded from {}", video_path.display());
    }

    let info = backend.info().clone();
    let mut tracker = PersonTracker::new(tracker_cfg);
    let mut hint_crop: Option<BoundingBox> = None;
    let mut rows = Vec::with_capacity(decoded_frames.len());
    let mut total_ms = 0.0f32;
    let mut skipped_detector_frames = 0usize;

    for frame in &decoded_frames {
        let mut res = backend.infer_frame(frame, hint_crop)?;
        total_ms += res.inference_ms;
        if !res.ran_detector && info.detector_model_id.is_some() {
            skipped_detector_frames += 1;
        }

        if let Some(map) = joint_map {
            for detection in &mut res.detections {
                if let Some(keypoints) = &detection.keypoints {
                    detection.keypoints = Some(remap_keypoints_with_joint_map(
                        keypoints,
                        info.skeleton_id,
                        map,
                    ));
                }
            }
        }

        let update = tracker.update(&res.detections, frame.width, frame.height);
        hint_crop = if update.should_run_detector {
            None
        } else {
            update.next_crop_box
        };

        let keypoints = update
            .selected_index
            .and_then(|idx| res.detections.get(idx))
            .and_then(|d| d.keypoints.clone())
            .unwrap_or_else(|| vec![Keypoint::new(0.0, 0.0, 0.0); info.skeleton_id.num_joints()]);

        rows.push(DotTableFrame {
            frame_index: frame.frame_index,
            timestamp_ms: frame.timestamp_ms,
            person_bbox: update.bbox,
            keypoints,
        });
    }

    let header = DotTableHeader {
        video_id: video_id.to_string(),
        person_id: person_id.to_string(),
        source_fps: meta.fps,
        width: meta.width,
        height: meta.height,
        duration_ms: meta
            .duration_ms
            .max(rows.last().map_or(0, |r| r.timestamp_ms)),
        skeleton_id: info.skeleton_id,
        joint_names: info
            .skeleton_id
            .joint_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        coordinate_space: CoordinateSpace::Pixels,
        pose_model_id: info.model_id,
        pose_model_version: info.model_version,
        pose_model_sha256: info.pose_sha256,
        detector_model_id: info.detector_model_id,
        detector_model_sha256: info.detector_sha256,
        source_joint_map: joint_map.cloned(),
        source_landmarks_sha256: None,
        source_video_sha256: None,
        extraction_config_fingerprint: None,
    };

    let table = DotTable {
        header,
        frames: rows,
    };
    table.validate().context("extracted dot table failed validation")?;
    Ok((table, total_ms, skipped_detector_frames))
}

fn bbox_from_kps(kps: &[Keypoint], fw: f32, fh: f32) -> BoundingBox {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut score_sum = 0.0f32;
    let mut count = 0usize;
    for kp in kps {
        if kp.is_finite() && kp.score >= 0.25 {
            min_x = min_x.min(kp.x);
            min_y = min_y.min(kp.y);
            max_x = max_x.max(kp.x);
            max_y = max_y.max(kp.y);
            score_sum += kp.score;
            count += 1;
        }
    }
    if count >= 2 && max_x > min_x && max_y > min_y {
        BoundingBox::new(
            min_x.clamp(0.0, fw),
            min_y.clamp(0.0, fh),
            max_x.clamp(0.0, fw),
            max_y.clamp(0.0, fh),
            (score_sum / count as f32).clamp(0.0, 1.0),
        )
    } else {
        BoundingBox::new(0.0, 0.0, fw, fh, 0.0)
    }
}

fn argmax(slice: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, if best_v.is_finite() { best_v } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_33_source_keypoints_to_coco17() {
        let source: Vec<Keypoint> = (0..33)
            .map(|i| Keypoint::new(i as f32, i as f32 * 2.0, 0.9))
            .collect();
        let mut joint_map = BTreeMap::new();
        // Map a subset of canonical COCO-17 joints into source indices (some > 17).
        joint_map.insert("nose".to_string(), 0usize);
        joint_map.insert("left_shoulder".to_string(), 20usize);
        joint_map.insert("right_shoulder".to_string(), 21usize);
        joint_map.insert("left_hip".to_string(), 25usize);
        joint_map.insert("right_hip".to_string(), 26usize);
        joint_map.insert("left_ankle".to_string(), 32usize);

        let mapped = remap_keypoints_with_joint_map(&source, SkeletonId::Coco17, &joint_map);
        assert_eq!(mapped.len(), 17);
        assert_eq!(mapped[0], source[0]);
        assert_eq!(mapped[5], source[20]);
        assert_eq!(mapped[6], source[21]);
        assert_eq!(mapped[11], source[25]);
        assert_eq!(mapped[12], source[26]);
        assert_eq!(mapped[15], source[32]);
        for (idx, kp) in mapped.iter().enumerate() {
            if !matches!(idx, 0 | 5 | 6 | 11 | 12 | 15) {
                assert_eq!(*kp, Keypoint::new(0.0, 0.0, 0.0));
                assert_eq!(kp.score, 0.0);
            }
        }
    }
}
