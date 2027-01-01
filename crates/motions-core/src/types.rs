//! Core data contracts for dot tables, bridge output windows, and export manifests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::skeleton::SkeletonId;

/// Coordinate system used by stored keypoints and bounding boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    /// Image pixel coordinates: `[0, width] x [0, height]`, `+x` right, `+y` down.
    Pixels,
    /// Normalized image coordinates: `[0.0, 1.0] x [0.0, 1.0]`, `+x` right, `+y` down.
    Normalized01,
}

/// A single 2D pose keypoint with confidence score.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub score: f32,
}

impl Keypoint {
    pub fn new(x: f32, y: f32, score: f32) -> Self {
        Self { x, y, score }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.score.is_finite()
    }
}

/// Axis-aligned bounding box with confidence score.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
}

impl BoundingBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> Self {
        Self {
            x1,
            y1,
            x2,
            y2,
            score,
        }
    }

    pub fn is_finite(self) -> bool {
        self.x1.is_finite()
            && self.y1.is_finite()
            && self.x2.is_finite()
            && self.y2.is_finite()
            && self.score.is_finite()
    }

    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> [f32; 2] {
        [(self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5]
    }

    /// Computes Intersection over Union (IoU) in `[0.0, 1.0]`.
    pub fn iou(&self, other: &BoundingBox) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);

        let iw = (ix2 - ix1).max(0.0);
        let ih = (iy2 - iy1).max(0.0);
        let inter = iw * ih;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 1e-6 {
            0.0
        } else {
            (inter / union).clamp(0.0, 1.0)
        }
    }

    /// Expands the box by `pad_ratio` on each side relative to width/height and clamps to frame bounds.
    pub fn pad_clamped(&self, pad_ratio: f32, frame_w: f32, frame_h: f32) -> BoundingBox {
        let pad_r = pad_ratio.max(0.0);
        let pad_x = self.width() * pad_r;
        let pad_y = self.height() * pad_r;
        let max_w = frame_w.max(0.0);
        let max_h = frame_h.max(0.0);
        let x1 = (self.x1 - pad_x).clamp(0.0, max_w);
        let y1 = (self.y1 - pad_y).clamp(0.0, max_h);
        let x2 = (self.x2 + pad_x).clamp(x1, max_w);
        let y2 = (self.y2 + pad_y).clamp(y1, max_h);
        BoundingBox {
            x1,
            y1,
            x2,
            y2,
            score: self.score,
        }
    }
}

/// Canonical 12 body-joint fault names ordered identically to
/// `SkeletonId::core_body_indices()`.
pub const JOINT_FAULT_NAMES: [&str; 12] = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

/// Header metadata recorded once in every saved dot table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotTableHeader {
    pub video_id: String,
    pub person_id: String,
    pub source_fps: f32,
    pub width: u32,
    pub height: u32,
    pub duration_ms: u64,
    pub skeleton_id: SkeletonId,
    pub joint_names: Vec<String>,
    pub coordinate_space: CoordinateSpace,
    pub pose_model_id: String,
    pub pose_model_version: String,
    pub pose_model_sha256: String,
    pub detector_model_id: Option<String>,
    pub detector_model_sha256: Option<String>,
    /// Optional source-keypoint-index mapping applied when producing this dot table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_joint_map: Option<BTreeMap<String, usize>>,
    /// Optional SHA-256 of raw external landmarks sidecar (research-only imports).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_landmarks_sha256: Option<String>,
    /// Optional full SHA-256 of the source video bytes used to extract this table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_video_sha256: Option<String>,
    /// Optional deterministic fingerprint of all extraction inputs (source bytes,
    /// model hashes, skeleton/decoder/joint map, tracker config, cache format version).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extraction_config_fingerprint: Option<String>,
}

/// Per-frame extracted skeleton row in a dot table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotTableFrame {
    pub frame_index: u64,
    pub timestamp_ms: u64,
    pub person_bbox: Option<BoundingBox>,
    pub keypoints: Vec<Keypoint>,
}

/// Complete per-video dot table saved to disk with provenance checksums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotTable {
    pub header: DotTableHeader,
    pub frames: Vec<DotTableFrame>,
}

impl DotTable {
    /// Validates structural integrity, checksum formatting, skeleton match, and timestamp ordering.
    pub fn validate(&self) -> Result<(), DataContractError> {
        let h = &self.header;
        if h.video_id.trim().is_empty() {
            return Err(DataContractError::EmptyField("video_id"));
        }
        if h.person_id.trim().is_empty() {
            return Err(DataContractError::EmptyField("person_id"));
        }
        if !h.source_fps.is_finite() || h.source_fps <= 0.0 {
            return Err(DataContractError::InvalidField {
                field: "source_fps",
                reason: "must be finite and > 0".to_string(),
            });
        }
        if h.width == 0 || h.height == 0 {
            return Err(DataContractError::InvalidField {
                field: "width/height",
                reason: "must both be > 0".to_string(),
            });
        }
        if h.pose_model_id.trim().is_empty() {
            return Err(DataContractError::EmptyField("pose_model_id"));
        }
        if h.pose_model_version.trim().is_empty() {
            return Err(DataContractError::EmptyField("pose_model_version"));
        }
        validate_sha256("pose_model_sha256", &h.pose_model_sha256)?;
        match (&h.source_video_sha256, &h.extraction_config_fingerprint) {
            (Some(source_sha), Some(fingerprint)) => {
                validate_sha256("source_video_sha256", source_sha)?;
                validate_sha256("extraction_config_fingerprint", fingerprint)?;
            }
            (None, None) => {}
            _ => {
                return Err(DataContractError::InvalidField {
                    field: "source_video_sha256/extraction_config_fingerprint",
                    reason: "both must be provided together or both omitted".to_string(),
                });
            }
        }

        match (&h.detector_model_id, &h.detector_model_sha256) {
            (Some(id), Some(sha)) => {
                if id.trim().is_empty() {
                    return Err(DataContractError::EmptyField("detector_model_id"));
                }
                validate_sha256("detector_model_sha256", sha)?;
            }
            (None, None) => {}
            _ => {
                return Err(DataContractError::InvalidField {
                    field: "detector_model_id/detector_model_sha256",
                    reason: "both must be provided together or both omitted".to_string(),
                });
            }
        }

        let expected_names: Vec<&str> = h.skeleton_id.joint_names().to_vec();
        let actual_names: Vec<&str> = h.joint_names.iter().map(String::as_str).collect();
        if actual_names != expected_names {
            return Err(DataContractError::JointNamesMismatch {
                skeleton: h.skeleton_id,
                expected: expected_names.len(),
                actual: actual_names.len(),
            });
        }

        let expected_k = h.skeleton_id.num_joints();
        let mut prev_ts: Option<u64> = None;
        for frame in &self.frames {
            if let Some(prev) = prev_ts
                && frame.timestamp_ms < prev
            {
                return Err(DataContractError::NonMonotonicTimestamp {
                    frame_index: frame.frame_index,
                    timestamp_ms: frame.timestamp_ms,
                    previous_ms: prev,
                });
            }
            prev_ts = Some(frame.timestamp_ms);

            if frame.keypoints.len() != expected_k {
                return Err(DataContractError::KeypointCountMismatch {
                    frame_index: frame.frame_index,
                    expected: expected_k,
                    actual: frame.keypoints.len(),
                });
            }

            if let Some(bbox) = frame.person_bbox
                && !bbox.is_finite()
            {
                return Err(DataContractError::NonFiniteValue {
                    context: format!("frame {} person_bbox", frame.frame_index),
                });
            }

            for (j, kp) in frame.keypoints.iter().enumerate() {
                if !kp.is_finite() {
                    return Err(DataContractError::NonFiniteValue {
                        context: format!("frame {} keypoint {}", frame.frame_index, j),
                    });
                }
            }
        }

        Ok(())
    }
}

/// Configurable clock-time judging window parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowConfig {
    /// Total duration of the window in milliseconds.
    pub duration_ms: u64,
    /// Number of uniformly resampled time steps `T` in the window.
    pub num_steps: usize,
    /// Nominal sampling frequency (`(num_steps / (duration_ms / 1000))`).
    pub sample_rate_hz: f32,
    /// Stride between consecutive window evaluations during live inference.
    pub step_stride_ms: u64,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            duration_ms: 5000,
            num_steps: 60,
            sample_rate_hz: 12.0,
            step_stride_ms: 100,
        }
    }
}

impl WindowConfig {
    pub fn validate(&self) -> Result<(), DataContractError> {
        if self.duration_ms == 0 {
            return Err(DataContractError::InvalidField {
                field: "window_config.duration_ms",
                reason: "must be > 0".to_string(),
            });
        }
        if self.num_steps == 0 {
            return Err(DataContractError::InvalidField {
                field: "window_config.num_steps",
                reason: "must be > 0".to_string(),
            });
        }
        if !self.sample_rate_hz.is_finite() || self.sample_rate_hz <= 0.0 {
            return Err(DataContractError::InvalidField {
                field: "window_config.sample_rate_hz",
                reason: "must be finite and > 0".to_string(),
            });
        }
        if self.step_stride_ms == 0 {
            return Err(DataContractError::InvalidField {
                field: "window_config.step_stride_ms",
                reason: "must be > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Deterministic reasons why the bridge marks a window as `"not sure"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotSureReason {
    LowConfidence,
    ClippedEdge,
    PersonTooSmall,
    CameraTilted,
    LargeJump,
    InsufficientHistory,
}

/// Normalized, clock-time resampled skeleton window emitted by the bridge.
///
/// Coordinate convention: `+x` right, `+y` down (gravity/horizon preserved —
/// spine is never rotated upright).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeWindow {
    pub bridge_version: String,
    pub skeleton_id: SkeletonId,
    pub end_timestamp_ms: u64,
    pub window_config: WindowConfig,
    /// Pelvis-centered, multi-bone-scaled coordinates `[T][K][2]`.
    pub coords: Vec<Vec<[f32; 2]>>,
    /// Per-joint visibility mask `[T][K]` (`1.0` = visible, `0.0` = missing/low-confidence).
    pub visibility: Vec<Vec<f32>>,
    /// Explicit torso angle relative to vertical in radians (`0.0` = upright, `±π/2` = lying flat).
    pub torso_angle_rad: Vec<f32>,
    /// Whether `torso_angle_rad[t]` was computed from valid shoulder/hip anchors.
    pub torso_angle_valid: Vec<bool>,
    /// Scale actually applied during normalization (guaranteed `>= scale_floor_px`).
    pub scale_px: f32,
    /// Raw median multi-bone body size estimate before applying the safety floor.
    pub raw_scale_px: f32,
    /// Deterministic quality-gate flags; when non-empty, judging must report `"not sure"`.
    pub not_sure_reasons: Vec<NotSureReason>,
}

impl BridgeWindow {
    /// Returns `true` when any deterministic `"not sure"` gate triggered.
    pub fn is_not_sure(&self) -> bool {
        !self.not_sure_reasons.is_empty()
    }
}

/// Artifact metadata for one ONNX model inside a shipping bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelArtifact {
    pub path: String,
    pub version: String,
    pub sha256: String,
    pub input_size: Vec<usize>,
    pub output_dim: Option<usize>,
    pub licence_note: String,
}

impl ModelArtifact {
    fn validate(&self, label: &'static str) -> Result<(), DataContractError> {
        if self.path.trim().is_empty() {
            return Err(DataContractError::EmptyField(label));
        }
        if self.version.trim().is_empty() {
            return Err(DataContractError::InvalidField {
                field: label,
                reason: "version must not be empty".to_string(),
            });
        }
        validate_sha256(label, &self.sha256)?;
        if self.input_size.is_empty() || self.input_size.contains(&0) {
            return Err(DataContractError::InvalidField {
                field: label,
                reason: "input_size must be non-empty and contain positive dimensions".to_string(),
            });
        }
        if self.licence_note.trim().is_empty() {
            return Err(DataContractError::InvalidField {
                field: label,
                reason: "licence_note must not be empty".to_string(),
            });
        }
        Ok(())
    }
}

/// Models referenced by a shipping bundle manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestModels {
    /// Optional person detector (only required for 2-stage top-down pose models).
    pub detector: Option<ModelArtifact>,
    pub pose: ModelArtifact,
    pub judging: ModelArtifact,
}

/// Display labels for the four movement phases, overridable per exercise profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseLabelSet {
    pub rest: String,
    pub initiating: String,
    pub peak: String,
    pub returning: String,
}

impl Default for PhaseLabelSet {
    fn default() -> Self {
        Self {
            rest: "Rest".to_string(),
            initiating: "Moving in".to_string(),
            peak: "Peak".to_string(),
            returning: "Returning".to_string(),
        }
    }
}

/// Metadata for a supported exercise inside a shipping bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExerciseSpec {
    pub id: String,
    pub name: String,
    pub expected_camera_view: String,
    pub reference_path: Option<String>,
    pub fault_head_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_labels: Option<PhaseLabelSet>,
}

/// Label provenance and filtering summary produced by `training/train_and_eval.py`
/// and copied into `manifest.json` by `training/export_bundle.py`.
///
/// Uses only `serde` and std types so `motions-core` stays free of `serde_json`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LabelSummary {
    #[serde(default)]
    pub total_in_index: usize,
    #[serde(default)]
    pub used_for_training: usize,
    #[serde(default)]
    pub skipped_proposed: usize,
    #[serde(default)]
    pub skipped_disputed: usize,
    #[serde(default)]
    pub counts_by_status: BTreeMap<String, usize>,
    #[serde(default)]
    pub counts_by_source: BTreeMap<String, usize>,
    #[serde(default)]
    pub models_used: Vec<String>,
    #[serde(default)]
    pub rubric_versions: Vec<String>,
    #[serde(default)]
    pub test_split_used_gold_only: bool,
}

/// How the fault output tensor of a judging model should be interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultOutputKind {
    /// Legacy 12 canonical body-joint fault logits (`joint_feedback`).
    #[default]
    Joints,
    /// Custom rubric fault IDs (`named_faults`).
    RubricFaults,
}

fn default_output_spec_version() -> u32 {
    1
}

fn default_phase_output_name() -> String {
    "phase_logits".to_string()
}

fn default_phase_labels_vec() -> Vec<String> {
    ["rest", "initiating", "peak", "returning"]
        .into_iter()
        .map(str::to_string)
        .collect()
}

fn default_quality_output_name() -> String {
    "quality_logit".to_string()
}

fn default_embedding_output_name() -> String {
    "embedding".to_string()
}

fn default_fault_output_name() -> String {
    "joint_fault_logits".to_string()
}

fn default_joint_fault_labels() -> Vec<String> {
    JOINT_FAULT_NAMES
        .iter()
        .map(|name| (*name).to_string())
        .collect()
}

/// Self-describing ONNX judging output contract for a shipping bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSpec {
    #[serde(default = "default_output_spec_version")]
    pub output_spec_version: u32,
    #[serde(default = "default_phase_output_name")]
    pub phase_output: String,
    #[serde(default = "default_phase_labels_vec")]
    pub phase_labels: Vec<String>,
    #[serde(default = "default_quality_output_name")]
    pub quality_output: String,
    #[serde(default = "default_embedding_output_name")]
    pub embedding_output: String,
    #[serde(default = "default_fault_output_name")]
    pub fault_output_name: String,
    #[serde(default)]
    pub fault_kind: FaultOutputKind,
    #[serde(default = "default_joint_fault_labels")]
    pub fault_labels: Vec<String>,
}

impl Default for OutputSpec {
    fn default() -> Self {
        Self {
            output_spec_version: default_output_spec_version(),
            phase_output: default_phase_output_name(),
            phase_labels: default_phase_labels_vec(),
            quality_output: default_quality_output_name(),
            embedding_output: default_embedding_output_name(),
            fault_output_name: default_fault_output_name(),
            fault_kind: FaultOutputKind::default(),
            fault_labels: default_joint_fault_labels(),
        }
    }
}

/// Shipping bundle manifest shared between Rust inference and the product app.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub bundle_version: String,
    pub bridge_version: String,
    pub skeleton_id: SkeletonId,
    pub joint_names: Vec<String>,
    pub window_config: WindowConfig,
    pub models: ManifestModels,
    pub exercises: Vec<ExerciseSpec>,
    /// Optional label-v2 provenance summary (absent in pre-v2 manifests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_summary: Option<LabelSummary>,
    /// Optional self-describing ONNX output contract (Slice 2 custom methods).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_spec: Option<OutputSpec>,
    /// Optional custom training method name that produced this bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_method: Option<String>,
    /// Optional SHA-256 of the custom method script snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_sha256: Option<String>,
    /// Optional flag recording adaptive locked-test reuse acknowledgement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_adaptive_reuse: Option<bool>,
}

impl Manifest {
    /// Validates manifest fields, checksums, skeleton match, and window config.
    pub fn validate(&self) -> Result<(), DataContractError> {
        if self.bundle_version.trim().is_empty() {
            return Err(DataContractError::EmptyField("bundle_version"));
        }
        if self.bridge_version.trim().is_empty() {
            return Err(DataContractError::EmptyField("bridge_version"));
        }
        let expected_names: Vec<&str> = self.skeleton_id.joint_names().to_vec();
        let actual_names: Vec<&str> = self.joint_names.iter().map(String::as_str).collect();
        if actual_names != expected_names {
            return Err(DataContractError::JointNamesMismatch {
                skeleton: self.skeleton_id,
                expected: expected_names.len(),
                actual: actual_names.len(),
            });
        }
        self.window_config.validate()?;
        if let Some(det) = &self.models.detector {
            det.validate("models.detector")?;
        }
        self.models.pose.validate("models.pose")?;
        self.models.judging.validate("models.judging")?;
        if let Some(spec) = &self.output_spec {
            spec.validate()?;
        }
        Ok(())
    }
}

impl OutputSpec {
    /// Validates the output contract fields (`output_spec_version == 1`).
    pub fn validate(&self) -> Result<(), DataContractError> {
        if self.output_spec_version != 1 {
            return Err(DataContractError::InvalidField {
                field: "output_spec.output_spec_version",
                reason: format!(
                    "unsupported output_spec_version {} (expected 1)",
                    self.output_spec_version
                ),
            });
        }
        for (field, value) in [
            ("output_spec.phase_output", self.phase_output.as_str()),
            ("output_spec.quality_output", self.quality_output.as_str()),
            ("output_spec.embedding_output", self.embedding_output.as_str()),
            (
                "output_spec.fault_output_name",
                self.fault_output_name.as_str(),
            ),
        ] {
            if value.trim().is_empty() {
                return Err(DataContractError::EmptyField(field));
            }
        }
        if self.phase_labels.len() != 4 {
            return Err(DataContractError::InvalidField {
                field: "output_spec.phase_labels",
                reason: format!(
                    "must contain exactly 4 phase labels, got {}",
                    self.phase_labels.len()
                ),
            });
        }
        if self.phase_labels.iter().any(|label| label.trim().is_empty()) {
            return Err(DataContractError::InvalidField {
                field: "output_spec.phase_labels",
                reason: "phase labels must not be empty".to_string(),
            });
        }
        if self.fault_labels.is_empty() {
            return Err(DataContractError::InvalidField {
                field: "output_spec.fault_labels",
                reason: "must not be empty".to_string(),
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        for label in &self.fault_labels {
            if !seen.insert(label.as_str()) {
                return Err(DataContractError::InvalidField {
                    field: "output_spec.fault_labels",
                    reason: format!("duplicate fault label `{label}`"),
                });
            }
        }
        Ok(())
    }
}

/// Errors produced when validating data contracts.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DataContractError {
    #[error("required field `{0}` must not be empty")]
    EmptyField(&'static str),

    #[error("invalid field `{field}`: {reason}")]
    InvalidField { field: &'static str, reason: String },

    #[error("field `{field}` must be a 64-character lowercase hex SHA-256 checksum")]
    InvalidSha256 { field: &'static str },

    #[error("joint_names mismatch for skeleton `{skeleton:?}`: expected {expected} joints, got {actual}")]
    JointNamesMismatch {
        skeleton: SkeletonId,
        expected: usize,
        actual: usize,
    },

    #[error("frame {frame_index} has {actual} keypoints, expected {expected}")]
    KeypointCountMismatch {
        frame_index: u64,
        expected: usize,
        actual: usize,
    },

    #[error("frame {frame_index} timestamp {timestamp_ms} ms is earlier than previous {previous_ms} ms")]
    NonMonotonicTimestamp {
        frame_index: u64,
        timestamp_ms: u64,
        previous_ms: u64,
    },

    #[error("non-finite floating point value in {context}")]
    NonFiniteValue { context: String },
}

fn validate_sha256(field: &'static str, value: &str) -> Result<(), DataContractError> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if valid {
        Ok(())
    } else {
        Err(DataContractError::InvalidSha256 { field })
    }
}
