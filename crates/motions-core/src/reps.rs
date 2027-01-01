//! Offline rep finding, keyframe selection, and per-rep movement metrics.
//!
//! "Code measures, the LLM judges": this module is pure, deterministic Rust that
//! turns a [`DotTable`] into rep boundaries ([`RepSegment`]), evenly spaced
//! keyframes with phase labels ([`Keyframe`]), and measurable per-rep statistics
//! ([`RepMetrics`]). It uses the same joint angles (`compute_display_angles`) and
//! hysteresis thresholds style as `baseline.rs`, with no OS, I/O, or ML dependencies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::angles::{DisplayAngles, compute_display_angles, joint_angle_deg};
use crate::baseline::ExerciseId;
use crate::skeleton::{JointRole, SkeletonId};
use crate::types::{DotTable, DotTableFrame};

/// Default number of keyframes per rep card.
pub const DEFAULT_KEYFRAMES: usize = 9;
/// Minimum allowed number of keyframes per rep.
pub const MIN_KEYFRAMES: usize = 5;
/// Maximum allowed number of keyframes per rep.
pub const MAX_KEYFRAMES: usize = 12;

/// Primary signal label for mean knee angle (squat dips).
pub const SIGNAL_MEAN_KNEE: &str = "mean_knee_deg";
/// Primary signal label for mean hip angle (glute bridge rises).
pub const SIGNAL_MEAN_HIP: &str = "mean_hip_deg";
/// Primary signal label for bird-dog extension (matches `baseline.rs` formula).
pub const SIGNAL_BIRD_DOG_EXTENSION: &str = "bird_dog_extension_deg";

/// Canonical angle stems for the 8 COCO17 3-point flexion chains.
pub const ANGLE_STEMS: [&str; 8] = [
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
];

/// Fixed 16-feature pose profile shared by reference-deviation scoring and tests:
/// the 8 canonical 3-point angles (degrees, keyed by [`ANGLE_STEMS`]) followed by
/// 8 torso-scale-normalized pairwise distance ratios (unitless).
///
/// Ratios divide pairwise joint distance by the torso mid-shoulder→mid-hip length,
/// never raw body height, so person height and camera distance stay neutral.
pub const REFERENCE_FEATURES: [&str; 16] = [
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "diag_left_shoulder_right_hip",
    "diag_right_shoulder_left_hip",
    "arm_left_wrist_shoulder",
    "arm_right_wrist_shoulder",
    "leg_left_ankle_hip",
    "leg_right_ankle_hip",
    "width_hips",
    "width_shoulders",
];

/// Named joint pairs for the 8 torso-normalized distance ratio features, in the
/// same order as the second half of [`REFERENCE_FEATURES`].
const REFERENCE_DISTANCE_PAIRS: [(&str, JointRole, JointRole); 8] = [
    (
        "diag_left_shoulder_right_hip",
        JointRole::LeftShoulder,
        JointRole::RightHip,
    ),
    (
        "diag_right_shoulder_left_hip",
        JointRole::RightShoulder,
        JointRole::LeftHip,
    ),
    (
        "arm_left_wrist_shoulder",
        JointRole::LeftWrist,
        JointRole::LeftShoulder,
    ),
    (
        "arm_right_wrist_shoulder",
        JointRole::RightWrist,
        JointRole::RightShoulder,
    ),
    (
        "leg_left_ankle_hip",
        JointRole::LeftAnkle,
        JointRole::LeftHip,
    ),
    (
        "leg_right_ankle_hip",
        JointRole::RightAnkle,
        JointRole::RightHip,
    ),
    ("width_hips", JointRole::LeftHip, JointRole::RightHip),
    (
        "width_shoulders",
        JointRole::LeftShoulder,
        JointRole::RightShoulder,
    ),
];

/// Returns `true` for the 8 canonical angle features in [`REFERENCE_FEATURES`]
/// (degrees, workbench denominator floor `15.0`) and `false` for the 8
/// torso-normalized distance ratio features (floor `0.15`) and unknown names.
pub fn is_angle_reference_feature(feature: &str) -> bool {
    ANGLE_STEMS.contains(&feature)
}

/// Normalization basis for a [`SignalSpec::Distance`] signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceNorm {
    Torso,
    Pixels,
}

/// Built-in signal preset names matching the three starter exercises.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinSignalName {
    MeanKnee,
    MeanHip,
    BirdDogExtension,
}

/// Signal evaluated over a dot table for segmentation, cards, and metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SignalSpec {
    Angle { joints: [String; 3] },
    MeanAnglePair { left: [String; 3], right: [String; 3] },
    Distance {
        from: String,
        to: String,
        normalize: DistanceNorm,
    },
    TorsoTilt,
    Builtin { name: BuiltinSignalName },
}

impl SignalSpec {
    /// Stable human/machine-readable signal name.
    pub fn name(&self) -> String {
        match self {
            Self::Angle { joints } => {
                format!("angle_{}_{}_{}", joints[0], joints[1], joints[2])
            }
            Self::MeanAnglePair { left, right } => format!(
                "mean_angle_pair_{}_{}_{}_{}_{}_{}",
                left[0], left[1], left[2], right[0], right[1], right[2]
            ),
            Self::Distance {
                from,
                to,
                normalize,
            } => {
                let norm = match normalize {
                    DistanceNorm::Torso => "torso",
                    DistanceNorm::Pixels => "pixels",
                };
                format!("distance_{from}_{to}_{norm}")
            }
            Self::TorsoTilt => "torso_tilt".to_string(),
            Self::Builtin { name } => match name {
                BuiltinSignalName::MeanKnee => SIGNAL_MEAN_KNEE.to_string(),
                BuiltinSignalName::MeanHip => SIGNAL_MEAN_HIP.to_string(),
                BuiltinSignalName::BirdDogExtension => SIGNAL_BIRD_DOG_EXTENSION.to_string(),
            },
        }
    }

    /// Unit of the evaluated signal (`deg`, `ratio`, or `px`).
    pub fn unit(&self) -> &'static str {
        match self {
            Self::Angle { .. }
            | Self::MeanAnglePair { .. }
            | Self::TorsoTilt
            | Self::Builtin { .. } => "deg",
            Self::Distance { normalize, .. } => match normalize {
                DistanceNorm::Torso => "ratio",
                DistanceNorm::Pixels => "px",
            },
        }
    }
}

/// Polarity of a cyclic signal (dip = decrease toward effort, rise = increase).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PolarityDirection {
    Dip,
    Rise,
}

impl PolarityDirection {
    fn effort_sign(self) -> f32 {
        match self {
            Self::Dip => -1.0,
            Self::Rise => 1.0,
        }
    }
}

/// Active-side polarity for a hold signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HoldPolarity {
    Above,
    Below,
}

fn default_min_amplitude_deg() -> f32 {
    20.0
}

fn default_min_rep_duration_ms() -> u64 {
    600
}

fn default_hysteresis_deg() -> f32 {
    10.0
}

fn default_smoothing_window() -> usize {
    5
}

fn default_hold_min_duration_ms() -> u64 {
    2000
}

fn default_hold_min_gap_ms() -> u64 {
    300
}

/// How a dot-table series is segmented into movement segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SegmentationSpec {
    Cycle {
        signal: SignalSpec,
        polarity: PolarityDirection,
        #[serde(default = "default_min_amplitude_deg")]
        min_amplitude_deg: f32,
        #[serde(default = "default_min_rep_duration_ms")]
        min_rep_duration_ms: u64,
        #[serde(default = "default_hysteresis_deg")]
        hysteresis_deg: f32,
        #[serde(default = "default_smoothing_window")]
        smoothing_window: usize,
    },
    Hold {
        signal: SignalSpec,
        polarity: HoldPolarity,
        threshold: f32,
        #[serde(default = "default_hold_min_duration_ms")]
        min_duration_ms: u64,
        #[serde(default = "default_hold_min_gap_ms")]
        min_gap_ms: u64,
        #[serde(default = "default_smoothing_window")]
        smoothing_window: usize,
    },
    Intervals {},
}

/// Kind of emitted segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKind {
    #[default]
    Cycle,
    Hold,
    Interval,
}

/// Explicit millisecond time range supplied for `Intervals` segmentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeRange {
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Basic statistics of a finite signal value sequence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SignalStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    /// Population standard deviation.
    pub std: f32,
    /// `max - min`.
    pub range: f32,
}

/// Evaluated signal curve ready for API responses and plotting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedSignalSeries {
    pub name: String,
    pub unit: String,
    pub timestamps_ms: Vec<u64>,
    pub values: Vec<Option<f32>>,
    pub stats: Option<SignalStats>,
    pub min_ms: Option<u64>,
    pub max_ms: Option<u64>,
    pub valid_fraction: f32,
}

/// Configuration for [`find_reps`], keyframe smoothing, and rep metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RepFinderConfig {
    /// Keypoints below this confidence score are excluded from angle math.
    pub min_keypoint_score: f32,
    /// Centered moving-median window size in frames (`1` disables smoothing).
    pub smoothing_window: usize,
    /// Reps shorter than this duration (milliseconds) are discarded.
    pub min_rep_duration_ms: u64,
    /// Reps whose primary-angle swing is smaller than this (degrees) are discarded.
    pub min_amplitude_deg: f32,
    /// Hysteresis band (degrees) required to leave rest, confirm a peak, and return.
    pub hysteresis_deg: f32,
}

impl Default for RepFinderConfig {
    fn default() -> Self {
        Self {
            min_keypoint_score: 0.30,
            smoothing_window: 5,
            min_rep_duration_ms: 600,
            min_amplitude_deg: 20.0,
            hysteresis_deg: 10.0,
        }
    }
}

/// A single detected repetition in a video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepSegment {
    /// Zero-based index of this rep within `find_reps` output.
    pub index: usize,
    pub start_ms: u64,
    /// Timestamp of the deepest point (dips) or highest point (rises).
    pub peak_ms: u64,
    pub end_ms: u64,
    pub start_frame: u64,
    pub peak_frame: u64,
    pub end_frame: u64,
    /// Human/machine-readable name of the primary angle curve used.
    pub primary_signal: String,
    pub primary_min_deg: f32,
    pub primary_max_deg: f32,
}

/// Phase label for a selected keyframe.
///
/// `descent_mid` / `descent` always mean the half travelling from start toward
/// peak; `ascent_mid` / `ascent` mean the half returning from peak to end. For
/// rises such as glute bridge this matches the fixed task-card legend vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframePhase {
    Start,
    DescentMid,
    Peak,
    AscentMid,
    End,
    Descent,
    Ascent,
}

impl KeyframePhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::DescentMid => "descent_mid",
            Self::Peak => "peak",
            Self::AscentMid => "ascent_mid",
            Self::End => "end",
            Self::Descent => "descent",
            Self::Ascent => "ascent",
        }
    }
}

/// One selected keyframe referencing a frame in the dot table / video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub frame_index: u64,
    pub timestamp_ms: u64,
    pub phase: KeyframePhase,
}

/// Min / max / range summary of one angle over a rep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AngleRange {
    pub min: f32,
    pub max: f32,
    pub range: f32,
}

/// Absolute left-minus-right angle difference (`|L - R|`) at the rep peak, in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeakLeftRightDiff {
    pub knee_deg: Option<f32>,
    pub hip_deg: Option<f32>,
    pub shoulder_deg: Option<f32>,
    pub elbow_deg: Option<f32>,
}

/// Smoothness measurements of the smoothed primary signal inside a rep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RepSmoothness {
    /// Number of direction reversals of the smoothed primary signal inside the rep
    /// (`1` for a clean single V/Λ cycle, higher when the movement wobbles).
    pub direction_reversals: u32,
    /// Dimensionless mean absolute jerk: `mean(|d³angle/dt³|) * duration_s³ / amplitude_deg`.
    pub normalized_mean_abs_jerk: f32,
}

/// Per-rep measurable metrics (`code measures`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepMetrics {
    pub duration_ms: u64,
    /// Time from rep start to peak (lowering time for dips, lift time for rises).
    pub descent_ms: u64,
    /// Time from peak to rep end (return time).
    pub ascent_ms: u64,
    /// Keyed by `DisplayAngles` serde field names; only angles present in the rep appear.
    pub per_angle: BTreeMap<String, AngleRange>,
    pub left_right_diff_deg: PeakLeftRightDiff,
    pub smoothness: RepSmoothness,
    /// Fraction of rep frames where any core body joint is missing or below `min_keypoint_score`.
    pub low_confidence_fraction: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimaryKind {
    KneeMean,
    HipMean,
    BirdDogExtension,
}

impl PrimaryKind {
    fn for_exercise(exercise: ExerciseId) -> Self {
        match exercise {
            ExerciseId::Squat => Self::KneeMean,
            ExerciseId::GluteBridge => Self::HipMean,
            ExerciseId::BirdDog => Self::BirdDogExtension,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            SIGNAL_MEAN_KNEE => Some(Self::KneeMean),
            SIGNAL_MEAN_HIP => Some(Self::HipMean),
            SIGNAL_BIRD_DOG_EXTENSION => Some(Self::BirdDogExtension),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::KneeMean => SIGNAL_MEAN_KNEE,
            Self::HipMean => SIGNAL_MEAN_HIP,
            Self::BirdDogExtension => SIGNAL_BIRD_DOG_EXTENSION,
        }
    }

    /// `+1` when larger angle = higher effort (rises), `-1` when smaller = effort (dips).
    fn polarity(self) -> f32 {
        match self {
            Self::KneeMean => -1.0,
            Self::HipMean | Self::BirdDogExtension => 1.0,
        }
    }

    fn raw_value(self, a: &DisplayAngles) -> Option<f32> {
        match self {
            Self::KneeMean => average_available(a.left_knee_deg, a.right_knee_deg),
            Self::HipMean => average_available(a.left_hip_deg, a.right_hip_deg),
            Self::BirdDogExtension => {
                // Matches `baseline.rs` `eval_bird_dog`: average of max shoulder and max hip.
                let max_sh = max_available(a.left_shoulder_deg, a.right_shoulder_deg);
                let max_hip = max_available(a.left_hip_deg, a.right_hip_deg);
                average_available(max_sh, max_hip)
            }
        }
    }
}

/// Finds all valid repetitions in a dot table using smoothed primary angles and hysteresis.
pub fn find_reps(table: &DotTable, exercise: ExerciseId, cfg: &RepFinderConfig) -> Vec<RepSegment> {
    let kind = PrimaryKind::for_exercise(exercise);
    let Some(curve) = build_primary_curve(&table.frames, table.header.skeleton_id, kind, cfg) else {
        return Vec::new();
    };
    detect_cycle_segments(
        table,
        &curve,
        kind.name(),
        kind.polarity(),
        cfg.min_amplitude_deg,
        cfg.min_rep_duration_ms,
        cfg.hysteresis_deg,
    )
}

#[allow(clippy::too_many_arguments)]
fn detect_cycle_segments(
    table: &DotTable,
    curve: &PrimaryCurve,
    signal_name: &str,
    polarity: f32,
    min_amplitude_deg: f32,
    min_rep_duration_ms: u64,
    hysteresis_deg: f32,
) -> Vec<RepSegment> {
    let n = curve.values.len();
    if n < 3 {
        return Vec::new();
    }

    let ts: Vec<u64> = curve
        .frame_pos
        .iter()
        .map(|&i| table.frames[i].timestamp_ms)
        .collect();
    let effort: Vec<f32> = curve.values.iter().map(|v| polarity * v).collect();
    let h = if hysteresis_deg.is_finite() {
        hysteresis_deg.max(0.5)
    } else {
        10.0
    };

    enum SegState {
        Rest { min_val: f32, quiet_k: usize },
        Rising { start_k: usize, base_effort: f32, peak_k: usize, peak_val: f32 },
        Falling {
            start_k: usize,
            base_effort: f32,
            peak_k: usize,
            peak_val: f32,
            valley_k: usize,
            valley_val: f32,
        },
    }

    let quiet_band = 0.5 * h;
    let mut segments = Vec::new();
    let mut state = SegState::Rest {
        min_val: effort[0],
        quiet_k: 0,
    };

    for (k, &ek) in effort.iter().enumerate().take(n).skip(1) {
        let prev = std::mem::replace(
            &mut state,
            SegState::Rest {
                min_val: ek,
                quiet_k: k,
            },
        );
        state = match prev {
            SegState::Rest { min_val, quiet_k } => {
                let mv = if ek < min_val { ek } else { min_val };
                let qk = if ek <= mv + quiet_band { k } else { quiet_k };
                if ek - mv >= h {
                    SegState::Rising {
                        start_k: qk,
                        base_effort: mv,
                        peak_k: k,
                        peak_val: ek,
                    }
                } else {
                    SegState::Rest { min_val: mv, quiet_k: qk }
                }
            }
            SegState::Rising {
                start_k,
                base_effort,
                peak_k,
                peak_val,
            } => {
                let (pk, pv) = if ek > peak_val { (k, ek) } else { (peak_k, peak_val) };
                if ek <= pv - h {
                    SegState::Falling {
                        start_k,
                        base_effort,
                        peak_k: pk,
                        peak_val: pv,
                        valley_k: k,
                        valley_val: ek,
                    }
                } else {
                    SegState::Rising {
                        start_k,
                        base_effort,
                        peak_k: pk,
                        peak_val: pv,
                    }
                }
            }
            SegState::Falling {
                start_k,
                base_effort,
                peak_k,
                peak_val,
                valley_k,
                valley_val,
            } => {
                let (vk, vv) = if ek < valley_val {
                    (k, ek)
                } else {
                    (valley_k, valley_val)
                };
                if ek <= base_effort + h {
                    push_cycle_candidate(
                        signal_name,
                        start_k,
                        peak_k,
                        k,
                        &ts,
                        &curve.values,
                        &curve.frame_pos,
                        &table.frames,
                        min_amplitude_deg,
                        min_rep_duration_ms,
                        &mut segments,
                    );
                    SegState::Rest {
                        min_val: ek,
                        quiet_k: k,
                    }
                } else if ek >= vv + h && vk > peak_k {
                    push_cycle_candidate(
                        signal_name,
                        start_k,
                        peak_k,
                        vk,
                        &ts,
                        &curve.values,
                        &curve.frame_pos,
                        &table.frames,
                        min_amplitude_deg,
                        min_rep_duration_ms,
                        &mut segments,
                    );
                    SegState::Rising {
                        start_k: vk,
                        base_effort: vv,
                        peak_k: k,
                        peak_val: ek,
                    }
                } else {
                    SegState::Falling {
                        start_k,
                        base_effort,
                        peak_k,
                        peak_val,
                        valley_k: vk,
                        valley_val: vv,
                    }
                }
            }
        };
    }

    segments
}

#[allow(clippy::too_many_arguments)]
fn push_cycle_candidate(
    signal_name: &str,
    start_k: usize,
    peak_k: usize,
    end_k: usize,
    ts: &[u64],
    values: &[f32],
    frame_pos: &[usize],
    frames: &[DotTableFrame],
    min_amplitude_deg: f32,
    min_rep_duration_ms: u64,
    out: &mut Vec<RepSegment>,
) {
    if !(start_k < peak_k && peak_k < end_k && end_k < values.len()) {
        return;
    }
    let mut pmin = f32::INFINITY;
    let mut pmax = f32::NEG_INFINITY;
    for &v in &values[start_k..=end_k] {
        if v < pmin {
            pmin = v;
        }
        if v > pmax {
            pmax = v;
        }
    }
    let amp = pmax - pmin;
    let dur_ms = ts[end_k].saturating_sub(ts[start_k]);
    let min_amp = if min_amplitude_deg.is_finite() {
        min_amplitude_deg.max(0.0)
    } else {
        20.0
    };
    if dur_ms < min_rep_duration_ms || !amp.is_finite() || amp < min_amp {
        return;
    }

    out.push(RepSegment {
        index: out.len(),
        start_ms: ts[start_k],
        peak_ms: ts[peak_k],
        end_ms: ts[end_k],
        start_frame: frames[frame_pos[start_k]].frame_index,
        peak_frame: frames[frame_pos[peak_k]].frame_index,
        end_frame: frames[frame_pos[end_k]].frame_index,
        primary_signal: signal_name.to_string(),
        primary_min_deg: pmin,
        primary_max_deg: pmax,
    });
}

/// Minimum torso length in pixels used for `Distance { normalize: Torso }`.
const TORSO_SCALE_FLOOR_PX: f32 = 1.0;

fn frame_order(frames: &[DotTableFrame]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| (frames[i].timestamp_ms, frames[i].frame_index));
    order
}

fn find_joint_index(joint_names: &[String], name: &str) -> Option<usize> {
    joint_names.iter().position(|n| n == name)
}

fn keypoint_xy(frame: &DotTableFrame, idx: usize, min_score: f32) -> Option<[f32; 2]> {
    let kp = frame.keypoints.get(idx)?;
    (kp.is_finite() && kp.score >= min_score).then_some([kp.x, kp.y])
}

fn role_xy(
    frame: &DotTableFrame,
    skeleton: SkeletonId,
    role: JointRole,
    min_score: f32,
) -> Option<[f32; 2]> {
    let idx = skeleton.joint_index(role)?;
    keypoint_xy(frame, idx, min_score)
}

fn frame_torso_anchors(
    frame: &DotTableFrame,
    skeleton: SkeletonId,
    min_score: f32,
) -> Option<([f32; 2], [f32; 2])> {
    let shoulders = match (
        role_xy(frame, skeleton, JointRole::LeftShoulder, min_score),
        role_xy(frame, skeleton, JointRole::RightShoulder, min_score),
    ) {
        (Some(l), Some(r)) => Some([(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5]),
        _ => role_xy(frame, skeleton, JointRole::Neck, min_score),
    };
    let hips = role_xy(frame, skeleton, JointRole::Pelvis, min_score).or_else(|| {
        match (
            role_xy(frame, skeleton, JointRole::LeftHip, min_score),
            role_xy(frame, skeleton, JointRole::RightHip, min_score),
        ) {
            (Some(l), Some(r)) => Some([(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5]),
            _ => None,
        }
    });
    Some((shoulders?, hips?))
}

/// Torso scale for reference-deviation ratios: mid-shoulder → mid-hip length in pixels.
/// Uses only these four canonical joints (never raw body height or frame dimensions).
fn segment_torso_scale(frame: &DotTableFrame, skeleton: SkeletonId, min_score: f32) -> Option<f32> {
    let (ls, rs) = (
        role_xy(frame, skeleton, JointRole::LeftShoulder, min_score)?,
        role_xy(frame, skeleton, JointRole::RightShoulder, min_score)?,
    );
    let (lh, rh) = (
        role_xy(frame, skeleton, JointRole::LeftHip, min_score)?,
        role_xy(frame, skeleton, JointRole::RightHip, min_score)?,
    );
    let mid_shoulder = [(ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5];
    let mid_hip = [(lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5];
    let len = (mid_shoulder[0] - mid_hip[0]).hypot(mid_shoulder[1] - mid_hip[1]);
    (len.is_finite() && len > TORSO_SCALE_FLOOR_PX).then_some(len)
}

fn reference_angle_values(a: &DisplayAngles) -> [Option<f32>; 8] {
    [
        a.left_knee_deg,
        a.right_knee_deg,
        a.left_hip_deg,
        a.right_hip_deg,
        a.left_shoulder_deg,
        a.right_shoulder_deg,
        a.left_elbow_deg,
        a.right_elbow_deg,
    ]
}

fn angle_from_joint_names(
    frame: &DotTableFrame,
    joint_names: &[String],
    joints: &[String; 3],
    min_score: f32,
) -> Option<f32> {
    let i0 = find_joint_index(joint_names, &joints[0])?;
    let i1 = find_joint_index(joint_names, &joints[1])?;
    let i2 = find_joint_index(joint_names, &joints[2])?;
    let a = keypoint_xy(frame, i0, min_score)?;
    let v = keypoint_xy(frame, i1, min_score)?;
    let c = keypoint_xy(frame, i2, min_score)?;
    joint_angle_deg(a, v, c)
}

fn evaluate_signal_frame(
    frame: &DotTableFrame,
    skeleton: SkeletonId,
    joint_names: &[String],
    spec: &SignalSpec,
    min_score: f32,
) -> Option<f32> {
    match spec {
        SignalSpec::Angle { joints } => {
            angle_from_joint_names(frame, joint_names, joints, min_score)
        }
        SignalSpec::MeanAnglePair { left, right } => {
            let l = angle_from_joint_names(frame, joint_names, left, min_score);
            let r = angle_from_joint_names(frame, joint_names, right, min_score);
            average_available(l, r)
        }
        SignalSpec::Distance {
            from,
            to,
            normalize,
        } => {
            let i_from = find_joint_index(joint_names, from)?;
            let i_to = find_joint_index(joint_names, to)?;
            let a = keypoint_xy(frame, i_from, min_score)?;
            let b = keypoint_xy(frame, i_to, min_score)?;
            let dist = (a[0] - b[0]).hypot(a[1] - b[1]);
            if !dist.is_finite() {
                return None;
            }
            match normalize {
                DistanceNorm::Pixels => Some(dist),
                DistanceNorm::Torso => {
                    let (sh, hp) = frame_torso_anchors(frame, skeleton, min_score)?;
                    let torso_len = (sh[0] - hp[0]).hypot(sh[1] - hp[1]);
                    if !torso_len.is_finite() || torso_len < TORSO_SCALE_FLOOR_PX {
                        return Some(1.0);
                    }
                    let ratio = dist / torso_len;
                    ratio.is_finite().then_some(ratio)
                }
            }
        }
        SignalSpec::TorsoTilt => {
            let (sh, hp) = frame_torso_anchors(frame, skeleton, min_score)?;
            let dx = sh[0] - hp[0];
            let dy = sh[1] - hp[1];
            let len = dx.hypot(dy);
            if !len.is_finite() || len < 1e-4 {
                return None;
            }
            let deg = dx.atan2(-dy).to_degrees();
            deg.is_finite().then_some(deg)
        }
        SignalSpec::Builtin { name } => {
            let a = compute_display_angles(&frame.keypoints, skeleton, min_score);
            let kind = match name {
                BuiltinSignalName::MeanKnee => PrimaryKind::KneeMean,
                BuiltinSignalName::MeanHip => PrimaryKind::HipMean,
                BuiltinSignalName::BirdDogExtension => PrimaryKind::BirdDogExtension,
            };
            kind.raw_value(&a).filter(|v| v.is_finite())
        }
    }
}

fn evaluate_sorted_raw_parts(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    joint_names: &[String],
    spec: &SignalSpec,
    min_score: f32,
) -> (Vec<usize>, Vec<Option<f32>>) {
    let order = frame_order(frames);
    let values = order
        .iter()
        .map(|&pos| evaluate_signal_frame(&frames[pos], skeleton, joint_names, spec, min_score))
        .collect();
    (order, values)
}

fn evaluate_sorted_raw(
    table: &DotTable,
    spec: &SignalSpec,
    min_score: f32,
) -> (Vec<usize>, Vec<Option<f32>>) {
    evaluate_sorted_raw_parts(
        &table.frames,
        table.header.skeleton_id,
        &table.header.joint_names,
        spec,
        min_score,
    )
}

fn smoothed_signal_parts(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    joint_names: &[String],
    spec: &SignalSpec,
    min_score: f32,
    smoothing_window: usize,
) -> Option<PrimaryCurve> {
    if frames.is_empty() {
        return None;
    }
    let (frame_pos, raw) =
        evaluate_sorted_raw_parts(frames, skeleton, joint_names, spec, min_score);
    let ts: Vec<u64> = frame_pos
        .iter()
        .map(|&i| frames[i].timestamp_ms)
        .collect();
    let filled = fill_missing(&raw, &ts)?;
    let values = moving_median(&filled, smoothing_window.max(1));
    Some(PrimaryCurve { frame_pos, values })
}

fn smoothed_signal(
    table: &DotTable,
    spec: &SignalSpec,
    min_score: f32,
    smoothing_window: usize,
) -> Option<PrimaryCurve> {
    smoothed_signal_parts(
        &table.frames,
        table.header.skeleton_id,
        &table.header.joint_names,
        spec,
        min_score,
        smoothing_window,
    )
}

fn downsample_series(
    ts: &[u64],
    values: &[Option<f32>],
    max_points: usize,
) -> (Vec<u64>, Vec<Option<f32>>) {
    let n = ts.len();
    if max_points == 0 || n <= max_points {
        return (ts.to_vec(), values.to_vec());
    }
    let m = max_points;
    let mut out_ts = Vec::with_capacity(m);
    let mut out_values = Vec::with_capacity(m);
    for b in 0..m {
        let lo = b * n / m;
        let hi = (b + 1) * n / m;
        if lo >= hi {
            continue;
        }
        let count = (hi - lo) as u128;
        let sum_ts: u128 = ts[lo..hi].iter().map(|&t| t as u128).sum();
        out_ts.push((sum_ts / count) as u64);

        let mut sum = 0.0f64;
        let mut valid = 0usize;
        for v in &values[lo..hi] {
            if let Some(v) = v
                && v.is_finite()
            {
                sum += *v as f64;
                valid += 1;
            }
        }
        if valid == 0 {
            out_values.push(None);
        } else {
            out_values.push(Some((sum / valid as f64) as f32));
        }
    }
    (out_ts, out_values)
}

fn compute_stats_from_values(values: impl Iterator<Item = f32>) -> Option<SignalStats> {
    let vals: Vec<f32> = values.filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in &vals {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum += v as f64;
    }
    let n = vals.len() as f64;
    let mean = sum / n;
    let mut var_sum = 0.0f64;
    for &v in &vals {
        let d = v as f64 - mean;
        var_sum += d * d;
    }
    let std = (var_sum / n).sqrt();
    Some(SignalStats {
        min,
        max,
        mean: mean as f32,
        std: std as f32,
        range: max - min,
    })
}

fn stats_from_option_values(values: &[Option<f32>]) -> Option<SignalStats> {
    compute_stats_from_values(values.iter().filter_map(|v| *v))
}

/// Evaluates one signal across the dot table, optionally downsampling by contiguous bucket averaging.
pub fn evaluate_signal_series(
    table: &DotTable,
    spec: &SignalSpec,
    min_keypoint_score: f32,
    max_points: usize,
) -> EvaluatedSignalSeries {
    let (frame_pos, raw) = evaluate_sorted_raw(table, spec, min_keypoint_score);
    let ts_all: Vec<u64> = frame_pos
        .iter()
        .map(|&pos| table.frames[pos].timestamp_ms)
        .collect();
    let (timestamps_ms, values) = downsample_series(&ts_all, &raw, max_points);
    let valid_count = values.iter().filter(|v| v.is_some()).count();
    let valid_fraction = if values.is_empty() {
        0.0
    } else {
        valid_count as f32 / values.len() as f32
    };
    let stats = stats_from_option_values(&values);
    let (min_ms, max_ms) = match &stats {
        Some(st) => {
            let min_ms = values
                .iter()
                .enumerate()
                .find_map(|(i, v)| (*v == Some(st.min)).then_some(timestamps_ms[i]));
            let max_ms = values
                .iter()
                .enumerate()
                .find_map(|(i, v)| (*v == Some(st.max)).then_some(timestamps_ms[i]));
            (min_ms, max_ms)
        }
        None => (None, None),
    };
    EvaluatedSignalSeries {
        name: spec.name(),
        unit: spec.unit().to_string(),
        timestamps_ms,
        values,
        stats,
        min_ms,
        max_ms,
        valid_fraction,
    }
}

/// Computes statistics of the smoothed signal restricted to `[start_ms, end_ms]`.
pub fn compute_signal_stats_in_range(
    table: &DotTable,
    spec: &SignalSpec,
    start_ms: u64,
    end_ms: u64,
    smoothing_window: usize,
    min_keypoint_score: f32,
) -> Option<SignalStats> {
    if end_ms < start_ms {
        return None;
    }
    let curve = smoothed_signal(table, spec, min_keypoint_score, smoothing_window)?;
    let mut vals = Vec::new();
    for (k, value) in curve.values.iter().enumerate() {
        let ts = table.frames[curve.frame_pos[k]].timestamp_ms;
        if ts >= start_ms && ts <= end_ms {
            vals.push(*value);
        }
    }
    compute_stats_from_values(vals.into_iter())
}

/// Computes the fixed [`REFERENCE_FEATURES`] pose profile over frames with
/// `timestamp_ms in start_ms..=end_ms`: segment means of the 8 canonical angles
/// (in degrees) and 8 torso-normalized distance ratios.
///
/// A feature is included only when all of its source joints have valid frames with
/// `score >= min_keypoint_score` (and torso scale `> 1.0` px for ratios); the mean
/// is taken over those valid frames only. Ratios are normalized by torso
/// mid-shoulder→mid-hip length, never raw body height, so profile comparison is
/// neutral to person height and camera distance.
pub fn compute_segment_pose_profile(
    table: &DotTable,
    start_ms: u64,
    end_ms: u64,
    min_keypoint_score: f32,
) -> BTreeMap<String, f32> {
    let mut sums: BTreeMap<String, f64> = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    if end_ms < start_ms {
        return BTreeMap::new();
    }

    let skeleton = table.header.skeleton_id;
    let mut positions: Vec<usize> = (0..table.frames.len())
        .filter(|&pos| {
            let ts = table.frames[pos].timestamp_ms;
            ts >= start_ms && ts <= end_ms
        })
        .collect();
    positions.sort_by_key(|&pos| {
        (
            table.frames[pos].timestamp_ms,
            table.frames[pos].frame_index,
        )
    });

    let mut record = |feature: &str, value: f32| {
        if value.is_finite() {
            *sums.entry(feature.to_string()).or_insert(0.0) += value as f64;
            *counts.entry(feature.to_string()).or_insert(0) += 1;
        }
    };

    for pos in positions {
        let frame = &table.frames[pos];
        let angles = compute_display_angles(&frame.keypoints, skeleton, min_keypoint_score);
        for (stem, value) in ANGLE_STEMS.iter().zip(reference_angle_values(&angles)) {
            if let Some(v) = value {
                record(stem, v);
            }
        }
        if let Some(torso_scale) = segment_torso_scale(frame, skeleton, min_keypoint_score) {
            for &(name, a, b) in &REFERENCE_DISTANCE_PAIRS {
                let (Some(pa), Some(pb)) = (
                    role_xy(frame, skeleton, a, min_keypoint_score),
                    role_xy(frame, skeleton, b, min_keypoint_score),
                ) else {
                    continue;
                };
                record(name, (pa[0] - pb[0]).hypot(pa[1] - pb[1]) / torso_scale);
            }
        }
    }

    sums.into_iter()
        .filter_map(|(feature, sum)| {
            let n = *counts.get(&feature)?;
            (n > 0).then_some((feature, (sum / n as f64) as f32))
        })
        .collect()
}

fn detect_hold_segments(
    table: &DotTable,
    curve: &PrimaryCurve,
    signal_name: &str,
    polarity: HoldPolarity,
    threshold: f32,
    min_duration_ms: u64,
    min_gap_ms: u64,
) -> Vec<RepSegment> {
    let n = curve.values.len();
    if n == 0 {
        return Vec::new();
    }
    let ts: Vec<u64> = curve
        .frame_pos
        .iter()
        .map(|&i| table.frames[i].timestamp_ms)
        .collect();

    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut current_start: Option<usize> = None;
    for (k, &v) in curve.values.iter().enumerate() {
        let active = match polarity {
            HoldPolarity::Above => v >= threshold,
            HoldPolarity::Below => v <= threshold,
        };
        if active {
            if current_start.is_none() {
                current_start = Some(k);
            }
        } else if let Some(start) = current_start.take() {
            runs.push((start, k - 1));
        }
    }
    if let Some(start) = current_start {
        runs.push((start, n - 1));
    }

    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in runs {
        if let Some(last) = merged.last_mut()
            && ts[start].saturating_sub(ts[last.1]) <= min_gap_ms
        {
            last.1 = end;
        } else {
            merged.push((start, end));
        }
    }

    let mut out = Vec::new();
    for (start_k, end_k) in merged {
        let start_ms = ts[start_k];
        let end_ms = ts[end_k];
        if end_ms.saturating_sub(start_ms) < min_duration_ms {
            continue;
        }
        let peak_ms = start_ms + (end_ms - start_ms) / 2;
        let mut peak_k = start_k;
        for k in (start_k + 1)..=end_k {
            if ts[k].abs_diff(peak_ms) < ts[peak_k].abs_diff(peak_ms) {
                peak_k = k;
            }
        }
        let mut pmin = f32::INFINITY;
        let mut pmax = f32::NEG_INFINITY;
        for &v in &curve.values[start_k..=end_k] {
            if v < pmin {
                pmin = v;
            }
            if v > pmax {
                pmax = v;
            }
        }
        out.push(RepSegment {
            index: out.len(),
            start_ms,
            peak_ms,
            end_ms,
            start_frame: table.frames[curve.frame_pos[start_k]].frame_index,
            peak_frame: table.frames[curve.frame_pos[peak_k]].frame_index,
            end_frame: table.frames[curve.frame_pos[end_k]].frame_index,
            primary_signal: signal_name.to_string(),
            primary_min_deg: pmin,
            primary_max_deg: pmax,
        });
    }
    out
}

fn nearest_frame_index(frames: &[DotTableFrame], ts_ms: u64) -> u64 {
    frames
        .iter()
        .min_by_key(|f| (f.timestamp_ms.abs_diff(ts_ms), f.frame_index))
        .map(|f| f.frame_index)
        .unwrap_or(0)
}

fn merge_intervals(
    intervals: &[TimeRange],
    duration_ms: u64,
) -> Result<(Vec<TimeRange>, usize), String> {
    let mut clamped = Vec::with_capacity(intervals.len());
    for (i, r) in intervals.iter().enumerate() {
        if r.end_ms <= r.start_ms {
            return Err(format!(
                "interval {i}: end_ms ({}) must be greater than start_ms ({})",
                r.end_ms, r.start_ms
            ));
        }
        let start = r.start_ms.min(duration_ms);
        let end = r.end_ms.min(duration_ms);
        if end > start {
            clamped.push(TimeRange {
                start_ms: start,
                end_ms: end,
            });
        }
    }
    clamped.sort_by_key(|r| (r.start_ms, r.end_ms));
    let mut merged: Vec<TimeRange> = Vec::with_capacity(clamped.len());
    for r in clamped {
        if let Some(last) = merged.last_mut()
            && r.start_ms < last.end_ms
        {
            last.end_ms = last.end_ms.max(r.end_ms);
        } else {
            merged.push(r);
        }
    }
    let merged_count = intervals.len().saturating_sub(merged.len());
    Ok((merged, merged_count))
}

/// Segments a dot table according to a [`SegmentationSpec`].
///
/// Returns the emitted segments, their [`SegmentKind`], and `merged_count`
/// (the number of input ranges collapsed or dropped while building `Intervals`;
/// `0` for cycle/hold modes).
pub fn find_segments_for_spec(
    table: &DotTable,
    spec: &SegmentationSpec,
    explicit_intervals: Option<&[TimeRange]>,
    min_keypoint_score: f32,
) -> Result<(Vec<RepSegment>, SegmentKind, usize), String> {
    match spec {
        SegmentationSpec::Cycle {
            signal,
            polarity,
            min_amplitude_deg,
            min_rep_duration_ms,
            hysteresis_deg,
            smoothing_window,
        } => {
            let Some(curve) =
                smoothed_signal(table, signal, min_keypoint_score, *smoothing_window)
            else {
                return Ok((Vec::new(), SegmentKind::Cycle, 0));
            };
            let segments = detect_cycle_segments(
                table,
                &curve,
                &signal.name(),
                polarity.effort_sign(),
                *min_amplitude_deg,
                *min_rep_duration_ms,
                *hysteresis_deg,
            );
            Ok((segments, SegmentKind::Cycle, 0))
        }
        SegmentationSpec::Hold {
            signal,
            polarity,
            threshold,
            min_duration_ms,
            min_gap_ms,
            smoothing_window,
        } => {
            let Some(curve) =
                smoothed_signal(table, signal, min_keypoint_score, *smoothing_window)
            else {
                return Ok((Vec::new(), SegmentKind::Hold, 0));
            };
            let segments = detect_hold_segments(
                table,
                &curve,
                &signal.name(),
                *polarity,
                *threshold,
                *min_duration_ms,
                *min_gap_ms,
            );
            Ok((segments, SegmentKind::Hold, 0))
        }
        SegmentationSpec::Intervals {} => {
            let intervals = explicit_intervals
                .ok_or_else(|| "intervals segmentation requires explicit intervals".to_string())?;
            let duration_ms = if table.header.duration_ms > 0 {
                table.header.duration_ms
            } else {
                table
                    .frames
                    .iter()
                    .map(|f| f.timestamp_ms)
                    .max()
                    .unwrap_or(0)
            };
            let (merged, merged_count) = merge_intervals(intervals, duration_ms)?;
            let segments = merged
                .into_iter()
                .enumerate()
                .map(|(index, r)| {
                    let peak_ms = r.start_ms + (r.end_ms - r.start_ms) / 2;
                    RepSegment {
                        index,
                        start_ms: r.start_ms,
                        peak_ms,
                        end_ms: r.end_ms,
                        start_frame: nearest_frame_index(&table.frames, r.start_ms),
                        peak_frame: nearest_frame_index(&table.frames, peak_ms),
                        end_frame: nearest_frame_index(&table.frames, r.end_ms),
                        primary_signal: "interval".to_string(),
                        primary_min_deg: 0.0,
                        primary_max_deg: 0.0,
                    }
                })
                .collect();
            Ok((segments, SegmentKind::Interval, merged_count))
        }
    }
}

/// Picks `n` keyframes (clamped to `5..=12`, default callers pass [`DEFAULT_KEYFRAMES`]):
/// start, amplitude-halfway to peak, peak, amplitude-halfway back, end, then pads
/// with evenly spaced extra frames. Output is sorted by `(timestamp_ms, frame_index)`.
pub fn pick_keyframes(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    cfg: &RepFinderConfig,
    n: usize,
) -> Vec<Keyframe> {
    if frames.is_empty() {
        return Vec::new();
    }
    let n_target = n.clamp(MIN_KEYFRAMES, MAX_KEYFRAMES);
    let kind = PrimaryKind::from_name(&segment.primary_signal).unwrap_or(PrimaryKind::KneeMean);
    let smoothed_by_pos = smoothed_lookup(frames, skeleton, kind, cfg);

    let ts_of = |pos: usize| frames[pos].timestamp_ms;
    let mut pool: Vec<usize> = (0..frames.len())
        .filter(|&i| ts_of(i) >= segment.start_ms && ts_of(i) <= segment.end_ms)
        .collect();
    if pool.is_empty() {
        pool = (0..frames.len()).collect();
    }
    pool.sort_by_key(|&i| (ts_of(i), frames[i].frame_index));

    let p_start = pool_pos_for(&pool, frames, segment.start_frame, segment.start_ms);
    let p_end = pool_pos_for(&pool, frames, segment.end_frame, segment.end_ms).max(p_start);
    let a_peak = pool_pos_for(&pool, frames, segment.peak_frame, segment.peak_ms).clamp(p_start, p_end);

    let sv = |k: usize| -> f32 {
        let pos = pool[k];
        smoothed_by_pos[pos].unwrap_or(k as f32)
    };

    // Halfway by signal amplitude (not time) between start and peak.
    let descent_lo = p_start;
    let descent_hi = if p_start < a_peak { a_peak } else { p_start + 1 };
    let descent_hi = descent_hi.min(pool.len());
    let a_descent_mid = if descent_lo < descent_hi {
        let target = (sv(p_start) + sv(a_peak)) * 0.5;
        argmin_abs_diff(sv, target, descent_lo, descent_hi)
    } else {
        p_start
    };

    // Halfway by signal amplitude between peak and end.
    let ascent_lo = (a_peak + 1).min(pool.len());
    let ascent_hi = pool.len();
    let a_ascent_mid = if ascent_lo < ascent_hi {
        let target = (sv(a_peak) + sv(p_end)) * 0.5;
        argmin_abs_diff(sv, target, ascent_lo, ascent_hi)
    } else {
        p_end
    };

    let mut chosen: BTreeSet<usize> = [p_start, a_descent_mid, a_peak, a_ascent_mid, p_end]
        .into_iter()
        .collect();

    // Pad with evenly spaced extra frames (split the largest remaining time gaps).
    while chosen.len() < n_target && chosen.len() < pool.len() {
        let sorted: Vec<usize> = chosen.iter().copied().collect();
        let mut best_pair: Option<(u64, usize, usize, usize)> = None; // (tgap, ngap, a, b)
        for w in sorted.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a + 1 {
                continue;
            }
            let tgap = ts_of(pool[b]).saturating_sub(ts_of(pool[a]));
            let better = match best_pair {
                None => true,
                Some((bt, bn, _, _)) => (tgap, b - a) > (bt, bn),
            };
            if better {
                best_pair = Some((tgap, b - a, a, b));
            }
        }
        let Some((_, _, a, b)) = best_pair else {
            break;
        };
        let target_t = (ts_of(pool[a]) as f64 + ts_of(pool[b]) as f64) * 0.5;
        let mut best_m: Option<(f64, usize)> = None;
        for (m, &pos) in pool.iter().enumerate().take(b).skip(a + 1) {
            if chosen.contains(&m) {
                continue;
            }
            let dist = (ts_of(pos) as f64 - target_t).abs();
            let better = match best_m {
                None => true,
                Some((bd, bm)) => dist < bd || (dist == bd && m < bm),
            };
            if better {
                best_m = Some((dist, m));
            }
        }
        match best_m {
            Some((_, m)) => {
                chosen.insert(m);
            }
            None => break,
        }
    }

    let mut out: Vec<Keyframe> = chosen
        .iter()
        .map(|&k| {
            let phase = if k == p_start {
                KeyframePhase::Start
            } else if k == p_end {
                KeyframePhase::End
            } else if k == a_peak {
                KeyframePhase::Peak
            } else if k == a_descent_mid {
                KeyframePhase::DescentMid
            } else if k == a_ascent_mid {
                KeyframePhase::AscentMid
            } else if k < a_peak {
                KeyframePhase::Descent
            } else {
                KeyframePhase::Ascent
            };
            Keyframe {
                frame_index: frames[pool[k]].frame_index,
                timestamp_ms: frames[pool[k]].timestamp_ms,
                phase,
            }
        })
        .collect();

    // Degenerate micro-rep fallback: if the rep has fewer distinct frames than n_target,
    // repeat evenly spaced frames so the caller still receives exactly n_target entries.
    if out.len() < n_target && !pool.is_empty() {
        let missing = n_target - out.len();
        for j in 0..missing {
            let k = (j * pool.len()) / missing;
            let pos = pool[k];
            out.push(Keyframe {
                frame_index: frames[pos].frame_index,
                timestamp_ms: frames[pos].timestamp_ms,
                phase: if k < a_peak {
                    KeyframePhase::Descent
                } else {
                    KeyframePhase::Ascent
                },
            });
        }
        out.sort_by_key(|kf| (kf.timestamp_ms, kf.frame_index));
    }

    out
}

fn argmin_abs_diff(
    sv: impl Fn(usize) -> f32,
    target: f32,
    lo: usize,
    hi: usize,
) -> usize {
    let mut best_k = lo;
    let mut best_d = (sv(lo) - target).abs();
    for k in (lo + 1)..hi {
        let d = (sv(k) - target).abs();
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    best_k
}

fn pool_pos_for(
    pool: &[usize],
    frames: &[DotTableFrame],
    frame_index: u64,
    ts_ms: u64,
) -> usize {
    for (k, &pos) in pool.iter().enumerate() {
        if frames[pos].frame_index == frame_index {
            return k;
        }
    }
    let mut best_k = 0usize;
    let mut best_dt = ts_ms.abs_diff(frames[pool[0]].timestamp_ms);
    for (k, &pos) in pool.iter().enumerate().skip(1) {
        let dt = ts_ms.abs_diff(frames[pos].timestamp_ms);
        if dt < best_dt {
            best_dt = dt;
            best_k = k;
        }
    }
    best_k
}

/// Computes deterministic per-rep metrics using an explicit [`SignalSpec`] for smoothness.
pub fn compute_rep_metrics_for_signal(
    table: &DotTable,
    segment: &RepSegment,
    signal: &SignalSpec,
    min_keypoint_score: f32,
) -> RepMetrics {
    compute_rep_metrics_impl(
        segment,
        &table.frames,
        table.header.skeleton_id,
        &table.header.joint_names,
        signal,
        min_keypoint_score,
        RepFinderConfig::default().smoothing_window,
    )
}

/// Computes deterministic per-rep metrics from dot-table frames.
pub fn compute_rep_metrics(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    cfg: &RepFinderConfig,
) -> RepMetrics {
    let signal = match segment.primary_signal.as_str() {
        SIGNAL_MEAN_HIP => SignalSpec::Builtin {
            name: BuiltinSignalName::MeanHip,
        },
        SIGNAL_BIRD_DOG_EXTENSION => SignalSpec::Builtin {
            name: BuiltinSignalName::BirdDogExtension,
        },
        _ => SignalSpec::Builtin {
            name: BuiltinSignalName::MeanKnee,
        },
    };
    compute_rep_metrics_impl(
        segment,
        frames,
        skeleton,
        &[],
        &signal,
        cfg.min_keypoint_score,
        cfg.smoothing_window,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_rep_metrics_impl(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    joint_names: &[String],
    signal: &SignalSpec,
    min_keypoint_score: f32,
    smoothing_window: usize,
) -> RepMetrics {
    let mut rep_positions: Vec<usize> = (0..frames.len())
        .filter(|&i| {
            frames[i].timestamp_ms >= segment.start_ms && frames[i].timestamp_ms <= segment.end_ms
        })
        .collect();
    rep_positions.sort_by_key(|&i| (frames[i].timestamp_ms, frames[i].frame_index));

    let duration_ms = segment.end_ms.saturating_sub(segment.start_ms);
    let descent_ms = segment
        .peak_ms
        .saturating_sub(segment.start_ms)
        .min(duration_ms);
    let ascent_ms = segment
        .end_ms
        .saturating_sub(segment.peak_ms)
        .min(duration_ms);

    let mut mins: BTreeMap<&'static str, f32> = BTreeMap::new();
    let mut maxs: BTreeMap<&'static str, f32> = BTreeMap::new();
    for &pos in &rep_positions {
        let a = compute_display_angles(&frames[pos].keypoints, skeleton, min_keypoint_score);
        for (name, val) in angle_fields(&a) {
            if let Some(v) = val.filter(|v| v.is_finite()) {
                mins.entry(name)
                    .and_modify(|m| {
                        if v < *m {
                            *m = v;
                        }
                    })
                    .or_insert(v);
                maxs.entry(name)
                    .and_modify(|m| {
                        if v > *m {
                            *m = v;
                        }
                    })
                    .or_insert(v);
            }
        }
    }
    let mut per_angle = BTreeMap::new();
    for (name, &min) in &mins {
        if let Some(&max) = maxs.get(name) {
            per_angle.insert(
                (*name).to_string(),
                AngleRange {
                    min,
                    max,
                    range: (max - min).max(0.0),
                },
            );
        }
    }

    let left_right_diff_deg = peak_left_right_diff(segment, frames, skeleton, min_keypoint_score);

    // Smoothness on the smoothed primary signal inside the rep.
    let mut smoothed_by_pos = vec![None; frames.len()];
    if let Some(curve) = smoothed_signal_parts(
        frames,
        skeleton,
        joint_names,
        signal,
        min_keypoint_score,
        smoothing_window,
    ) {
        for (k, &pos) in curve.frame_pos.iter().enumerate() {
            smoothed_by_pos[pos] = Some(curve.values[k]);
        }
    }
    let s: Vec<f32> = rep_positions
        .iter()
        .map(|&pos| smoothed_by_pos[pos].unwrap_or(0.0))
        .collect();
    let t: Vec<f64> = rep_positions
        .iter()
        .map(|&pos| frames[pos].timestamp_ms as f64 / 1000.0)
        .collect();
    let smoothness = compute_smoothness(&s, &t, duration_ms);

    // Low-confidence fraction: any core joint below min score or missing.
    let core = skeleton.core_body_indices();
    let mut low_count = 0usize;
    for &pos in &rep_positions {
        let kps = &frames[pos].keypoints;
        let any_low = core.iter().any(|&j| match kps.get(j) {
            Some(kp) => !kp.is_finite() || kp.score < min_keypoint_score,
            None => true,
        });
        if any_low {
            low_count += 1;
        }
    }
    let low_confidence_fraction = if rep_positions.is_empty() {
        0.0
    } else {
        low_count as f32 / rep_positions.len() as f32
    };

    RepMetrics {
        duration_ms,
        descent_ms,
        ascent_ms,
        per_angle,
        left_right_diff_deg,
        smoothness,
        low_confidence_fraction,
    }
}

fn angle_fields(a: &DisplayAngles) -> [(&'static str, Option<f32>); 9] {
    [
        ("left_knee_deg", a.left_knee_deg),
        ("right_knee_deg", a.right_knee_deg),
        ("left_hip_deg", a.left_hip_deg),
        ("right_hip_deg", a.right_hip_deg),
        ("left_shoulder_deg", a.left_shoulder_deg),
        ("right_shoulder_deg", a.right_shoulder_deg),
        ("left_elbow_deg", a.left_elbow_deg),
        ("right_elbow_deg", a.right_elbow_deg),
        ("torso_tilt_deg", a.torso_tilt_deg),
    ]
}

fn peak_left_right_diff(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    min_score: f32,
) -> PeakLeftRightDiff {
    let none_diff = PeakLeftRightDiff {
        knee_deg: None,
        hip_deg: None,
        shoulder_deg: None,
        elbow_deg: None,
    };
    if frames.is_empty() {
        return none_diff;
    }
    let mut best_pos = 0usize;
    let mut best_score = (true, u64::MAX, u64::MAX);
    for (pos, f) in frames.iter().enumerate() {
        let exact = f.frame_index == segment.peak_frame;
        let dt = f.timestamp_ms.abs_diff(segment.peak_ms);
        let score = (!exact, dt, pos as u64);
        if score < best_score {
            best_score = score;
            best_pos = pos;
        }
    }
    let a = compute_display_angles(&frames[best_pos].keypoints, skeleton, min_score);
    let diff = |l: Option<f32>, r: Option<f32>| match (l, r) {
        (Some(x), Some(y)) => Some((x - y).abs()),
        _ => None,
    };
    PeakLeftRightDiff {
        knee_deg: diff(a.left_knee_deg, a.right_knee_deg),
        hip_deg: diff(a.left_hip_deg, a.right_hip_deg),
        shoulder_deg: diff(a.left_shoulder_deg, a.right_shoulder_deg),
        elbow_deg: diff(a.left_elbow_deg, a.right_elbow_deg),
    }
}

fn compute_smoothness(s: &[f32], t: &[f64], duration_ms: u64) -> RepSmoothness {
    const REVERSAL_EPS_DEG: f32 = 1e-2;
    let mut reversals: u32 = 0;
    let mut prev_sign: i32 = 0;
    for w in s.windows(2) {
        let d = w[1] - w[0];
        if !d.is_finite() || d.abs() <= REVERSAL_EPS_DEG {
            continue;
        }
        let sgn = if d > 0.0 { 1 } else { -1 };
        if prev_sign != 0 && sgn != prev_sign {
            reversals = reversals.saturating_add(1);
        }
        prev_sign = sgn;
    }

    let mut norm_jerk = 0.0f32;
    let duration_s = duration_ms as f64 / 1000.0;
    if s.len() >= 4 && duration_s > 1e-3 {
        // Non-uniform first differences -> velocities at midpoints.
        let mut v = Vec::with_capacity(s.len() - 1);
        let mut tv = Vec::with_capacity(s.len() - 1);
        for j in 0..s.len() - 1 {
            let dt = (t[j + 1] - t[j]).max(1e-4);
            v.push((s[j + 1] as f64 - s[j] as f64) / dt);
            tv.push((t[j] + t[j + 1]) * 0.5);
        }
        let mut a = Vec::with_capacity(v.len().saturating_sub(1));
        let mut ta = Vec::with_capacity(v.len().saturating_sub(1));
        for j in 0..v.len().saturating_sub(1) {
            let dt = (tv[j + 1] - tv[j]).max(1e-4);
            a.push((v[j + 1] - v[j]) / dt);
            ta.push((tv[j] + tv[j + 1]) * 0.5);
        }
        let mut jerk_sum = 0.0f64;
        let mut jerk_count = 0usize;
        for j in 0..a.len().saturating_sub(1) {
            let dt = (ta[j + 1] - ta[j]).max(1e-4);
            let jrk = (a[j + 1] - a[j]) / dt;
            if jrk.is_finite() {
                jerk_sum += jrk.abs();
                jerk_count += 1;
            }
        }
        if jerk_count > 0 {
            let mean_abs_jerk = jerk_sum / jerk_count as f64;
            let s_min = s.iter().copied().fold(f32::INFINITY, f32::min);
            let s_max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let amp = ((s_max - s_min) as f64).max(1.0);
            let candidate = mean_abs_jerk * duration_s.powi(3) / amp;
            if candidate.is_finite() {
                norm_jerk = candidate as f32;
            }
        }
    }

    RepSmoothness {
        direction_reversals: reversals,
        normalized_mean_abs_jerk: norm_jerk,
    }
}

struct PrimaryCurve {
    frame_pos: Vec<usize>,
    values: Vec<f32>,
}

fn smoothed_lookup(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    kind: PrimaryKind,
    cfg: &RepFinderConfig,
) -> Vec<Option<f32>> {
    let mut out = vec![None; frames.len()];
    if let Some(curve) = build_primary_curve(frames, skeleton, kind, cfg) {
        for (k, &pos) in curve.frame_pos.iter().enumerate() {
            out[pos] = Some(curve.values[k]);
        }
    }
    out
}

fn build_primary_curve(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    kind: PrimaryKind,
    cfg: &RepFinderConfig,
) -> Option<PrimaryCurve> {
    if frames.is_empty() {
        return None;
    }
    let mut frame_pos: Vec<usize> = (0..frames.len()).collect();
    frame_pos.sort_by_key(|&i| (frames[i].timestamp_ms, frames[i].frame_index));
    let ts: Vec<u64> = frame_pos.iter().map(|&i| frames[i].timestamp_ms).collect();

    let raw: Vec<Option<f32>> = frame_pos
        .iter()
        .map(|&i| {
            let a = compute_display_angles(&frames[i].keypoints, skeleton, cfg.min_keypoint_score);
            kind.raw_value(&a).filter(|v| v.is_finite())
        })
        .collect();

    let filled = fill_missing(&raw, &ts)?;
    let values = moving_median(&filled, cfg.smoothing_window.max(1));
    Some(PrimaryCurve { frame_pos, values })
}

fn fill_missing(raw: &[Option<f32>], ts: &[u64]) -> Option<Vec<f32>> {
    let valid: Vec<(usize, f32)> = raw
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|val| (i, val)))
        .collect();
    if valid.is_empty() {
        return None;
    }
    let (first_k, first_v) = valid[0];
    let (last_k, last_v) = valid[valid.len() - 1];
    let mut out = vec![0.0f32; raw.len()];
    for i in 0..raw.len() {
        if let Some(v) = raw[i] {
            out[i] = v;
            continue;
        }
        if i < first_k {
            out[i] = first_v;
            continue;
        }
        if i > last_k {
            out[i] = last_v;
            continue;
        }
        // Find bracketing valid points around i.
        let mut lo = 0usize;
        let mut hi = valid.len() - 1;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if valid[mid].0 <= i {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let (k0, v0) = valid[lo];
        let (k1, v1) = valid[(lo + 1).min(valid.len() - 1)];
        let t0 = ts[k0] as f64;
        let t1 = ts[k1] as f64;
        let ti = ts[i] as f64;
        let alpha = if (t1 - t0).abs() < 1e-9 {
            0.0
        } else {
            ((ti - t0) / (t1 - t0)).clamp(0.0, 1.0)
        };
        out[i] = (v0 as f64 * (1.0 - alpha) + v1 as f64 * alpha) as f32;
    }
    Some(out)
}

fn moving_median(values: &[f32], window: usize) -> Vec<f32> {
    let n = values.len();
    let half_l = window / 2;
    let half_r = window.saturating_sub(1) / 2;
    let mut out = Vec::with_capacity(n);
    let mut buf: Vec<f32> = Vec::with_capacity(window.min(n).max(1));
    for i in 0..n {
        let lo = i.saturating_sub(half_l);
        let hi = (i + half_r).min(n - 1);
        buf.clear();
        buf.extend_from_slice(&values[lo..=hi]);
        buf.sort_by(f32::total_cmp);
        let mid = buf.len() / 2;
        let med = if buf.len() % 2 == 1 {
            buf[mid]
        } else {
            (buf[mid - 1] + buf[mid]) * 0.5
        };
        out.push(med);
    }
    out
}

fn average_available(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some((x + y) * 0.5),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn max_available(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::types::{BoundingBox, CoordinateSpace, DotTableHeader, Keypoint};

    use super::*;

    pub fn dot_table_from_frames(frames: Vec<DotTableFrame>, skeleton: SkeletonId, fps: f32) -> DotTable {
        DotTable {
            header: DotTableHeader {
                video_id: "test_video".to_string(),
                person_id: "person_test".to_string(),
                source_fps: fps,
                width: 640,
                height: 720,
                duration_ms: frames.last().map(|f| f.timestamp_ms).unwrap_or(0),
                skeleton_id: skeleton,
                joint_names: skeleton.joint_names().iter().map(|s| s.to_string()).collect(),
                coordinate_space: CoordinateSpace::Pixels,
                pose_model_id: "fixture_pose".to_string(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: "0".repeat(64),
                detector_model_id: None,
                detector_model_sha256: None,
                source_joint_map: None,
                source_landmarks_sha256: None,
                source_video_sha256: None,
                extraction_config_fingerprint: None,
            },
            frames,
        }
    }

    /// Side-view leg with exact interior knee angle `theta_deg` at the knee.
    /// Ankle fixed at `(ax, ay)`; hip shifts back by `shift` px; knee bends toward `+x`.
    pub fn leg_points(ax: f32, ay: f32, theta_deg: f32, shift: f32, lt: f32, ls: f32) -> ([f32; 2], [f32; 2]) {
        let th = theta_deg.to_radians();
        let d2 = lt * lt + ls * ls - 2.0 * lt * ls * th.cos();
        let d = d2.sqrt();
        let sh = shift.clamp(-0.85 * d, 0.85 * d);
        let hy = ay - (d * d - sh * sh).max(1.0).sqrt();
        let hx = ax - sh;
        // Circle-circle intersection: |K - H| = lt, |K - A| = ls.
        let dx = ax - hx;
        let dy = ay - hy;
        let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
        let a = (lt * lt - ls * ls + dist * dist) / (2.0 * dist);
        let h = (lt * lt - a * a).max(0.0).sqrt();
        let mx = hx + a * dx / dist;
        let my = hy + a * dy / dist;
        // Perpendicular pointing toward +x (forward for a squat knee).
        let px = dy / dist;
        let py = -dx / dist;
        ( [hx, hy], [mx + h * px, my + h * py] )
    }

    pub fn squat_frame(
        idx: u64,
        ts_ms: u64,
        theta_l: f32,
        theta_r: f32,
        skeleton: SkeletonId,
    ) -> DotTableFrame {
        let ay = 600.0;
        let (hl, kl) = leg_points(300.0, ay, theta_l, 20.0, 120.0, 115.0);
        let (hr, kr) = leg_points(350.0, ay, theta_r, 24.0, 120.0, 115.0);
        let theta_mean = (theta_l + theta_r) * 0.5;
        let tilt = (8.0 + 0.35 * (170.0 - theta_mean)).to_radians();
        let torso = 130.0;
        let (tdx, tdy) = (torso * tilt.sin(), -torso * tilt.cos());
        let sl = [hl[0] + tdx, hl[1] + tdy];
        let sr = [hr[0] + tdx, hr[1] + tdy];
        let mx = (sl[0] + sr[0]) * 0.5;
        let my = (sl[1] + sr[1]) * 0.5;
        let nose = [mx + 20.0 * tilt.sin(), my - 32.0 * tilt.cos()];

        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.98); skeleton.num_joints()];
        let mut put = |x: f32, y: f32, j: usize| kps[j] = Keypoint::new(x, y, 0.98);
        put(nose[0], nose[1], 0);
        put(nose[0] + 6.0, nose[1] - 5.0, 1);
        put(nose[0] - 6.0, nose[1] - 5.0, 2);
        put(nose[0] + 11.0, nose[1] + 2.0, 3);
        put(nose[0] - 11.0, nose[1] + 2.0, 4);
        put(sl[0], sl[1], 5);
        put(sr[0], sr[1], 6);
        put(sl[0] + 26.0, sl[1] + 52.0, 7);
        put(sr[0] + 24.0, sr[1] + 52.0, 8);
        put(sl[0] + 56.0, sl[1] + 88.0, 9);
        put(sr[0] + 54.0, sr[1] + 88.0, 10);
        put(hl[0], hl[1], 11);
        put(hr[0], hr[1], 12);
        put(kl[0], kl[1], 13);
        put(kr[0], kr[1], 14);
        put(300.0, ay, 15);
        put(350.0, ay, 16);

        if skeleton == SkeletonId::Halpe26 {
            put(nose[0] - 4.0, nose[1] - 24.0, 17);
            put(mx, my - 4.0, 18);
            put((hl[0] + hr[0]) * 0.5, (hl[1] + hr[1]) * 0.5, 19);
            for j in 20..26 {
                put(300.0 + (j as f32 - 22.0) * 6.0, ay + 12.0, j);
            }
        }

        let (mut x1, mut y1, mut x2, mut y2) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for kp in &kps {
            x1 = x1.min(kp.x);
            y1 = y1.min(kp.y);
            x2 = x2.max(kp.x);
            y2 = y2.max(kp.y);
        }
        DotTableFrame {
            frame_index: idx,
            timestamp_ms: ts_ms,
            person_bbox: Some(BoundingBox::new(x1 - 15.0, y1 - 15.0, x2 + 15.0, y2 + 15.0, 0.98)),
            keypoints: kps,
        }
    }

    pub fn squat_dips_table(
        n_frames: usize,
        period_ms: u64,
        peak_ms_offset: u64,
        theta_top: f32,
        theta_bottom: f32,
    ) -> DotTable {
        let skeleton = SkeletonId::Coco17;
        let mut frames = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            let ts = (i as u64 * 1000) / 30;
            let shifted = ts + period_ms - (peak_ms_offset % period_ms);
            let phase = ((shifted % period_ms) as f32 / period_ms as f32) * std::f32::consts::TAU;
            // Cosine is 1 at phase 0 -> deepest at shifted == 0 (ts == peak_ms_offset).
            let half_amp = (theta_top - theta_bottom) * 0.5;
            let mid = (theta_top + theta_bottom) * 0.5;
            let theta_mean = mid - half_amp * phase.cos();
            let depth = (theta_top - theta_mean) / (theta_top - theta_bottom);
            let theta_l = theta_mean - 3.0 * depth;
            let theta_r = theta_mean + 2.0 * depth;
            frames.push(squat_frame(i as u64, ts, theta_l, theta_r, skeleton));
        }
        dot_table_from_frames(frames, skeleton, 30.0)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::types::{BoundingBox, Keypoint};

    #[test]
    fn static_pose_yields_zero_reps() {
        let mut frames = Vec::new();
        for i in 0..150u64 {
            frames.push(squat_frame(i, i * 33, 172.0, 172.0, SkeletonId::Coco17));
        }
        let table = dot_table_from_frames(frames, SkeletonId::Coco17, 30.0);
        assert!(table.validate().is_ok());
        let reps = find_reps(&table, ExerciseId::Squat, &RepFinderConfig::default());
        assert!(reps.is_empty(), "static pose must have 0 reps, got {reps:?}");
    }

    #[test]
    fn short_noise_dips_rejected() {
        let mut frames = Vec::new();
        for i in 0..180u64 {
            let ts = (i * 1000) / 30;
            let ms_in_sec = ts % 1000;
            // 90 ms brief 50 deg dips in the first 3 seconds -> shorter than min_rep_duration_ms.
            let theta = if ts < 3000 && (500..590).contains(&ms_in_sec) {
                120.0
            } else if (4000..5000).contains(&ts) {
                // Slow shallow 10 deg dip -> smaller than min_amplitude_deg and hysteresis.
                168.0 - 10.0 * (((ts - 4000) as f32 / 1000.0) * std::f32::consts::PI).sin()
            } else {
                172.0
            };
            frames.push(squat_frame(i, ts, theta, theta, SkeletonId::Coco17));
        }
        let table = dot_table_from_frames(frames, SkeletonId::Coco17, 30.0);
        let reps = find_reps(&table, ExerciseId::Squat, &RepFinderConfig::default());
        assert!(reps.is_empty(), "noise dips should be rejected, got {reps:?}");
    }

    #[test]
    fn three_cosine_dips_detected_with_keyframes_and_metrics() {
        let table = squat_dips_table(270, 3000, 1500, 172.0, 92.0);
        assert!(table.validate().is_ok());
        let cfg = RepFinderConfig::default();
        let reps = find_reps(&table, ExerciseId::Squat, &cfg);
        assert_eq!(reps.len(), 3, "expected 3 squat reps, got {reps:#?}");
        for (idx, r) in reps.iter().enumerate() {
            assert_eq!(r.index, idx);
            assert_eq!(r.primary_signal, SIGNAL_MEAN_KNEE);
            assert!(r.start_ms < r.peak_ms && r.peak_ms < r.end_ms);
            assert!((r.peak_ms as i64 - (1500 + idx as i64 * 3000)).abs() <= 150, "peak_ms={}", r.peak_ms);
            assert!(r.primary_max_deg - r.primary_min_deg >= 50.0);

            let kf9 = pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 9);
            assert_eq!(kf9.len(), 9);
            for w in kf9.windows(2) {
                assert!(w[0].timestamp_ms <= w[1].timestamp_ms);
            }
            for ph in [
                KeyframePhase::Start,
                KeyframePhase::DescentMid,
                KeyframePhase::Peak,
                KeyframePhase::AscentMid,
                KeyframePhase::End,
            ] {
                assert_eq!(kf9.iter().filter(|k| k.phase == ph).count(), 1, "missing phase {ph:?} in {kf9:?}");
            }
            assert_eq!(kf9.first().unwrap().phase, KeyframePhase::Start);
            assert_eq!(kf9.last().unwrap().phase, KeyframePhase::End);

            let kf5 = pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 5);
            let phases5: Vec<KeyframePhase> = kf5.iter().map(|k| k.phase).collect();
            assert_eq!(
                phases5,
                vec![
                    KeyframePhase::Start,
                    KeyframePhase::DescentMid,
                    KeyframePhase::Peak,
                    KeyframePhase::AscentMid,
                    KeyframePhase::End
                ]
            );
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 12).len(), 12);
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 2).len(), 5);
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 99).len(), 12);

            let m = compute_rep_metrics(r, &table.frames, table.header.skeleton_id, &cfg);
            assert_eq!(m.duration_ms, r.end_ms - r.start_ms);
            assert_eq!(m.descent_ms + m.ascent_ms, m.duration_ms);
            let knee_range = m.per_angle.get("left_knee_deg").expect("left knee stats");
            assert!(knee_range.range > 50.0);
            assert!(m.per_angle.contains_key("torso_tilt_deg"));
            let lr_knee = m.left_right_diff_deg.knee_deg.expect("knee L/R diff");
            assert!(lr_knee > 2.0 && lr_knee < 12.0, "lr knee diff = {lr_knee}");
            assert_eq!(m.low_confidence_fraction, 0.0);
            assert!(m.smoothness.normalized_mean_abs_jerk.is_finite() && m.smoothness.normalized_mean_abs_jerk > 0.0);
            assert_eq!(m.smoothness.direction_reversals, 1, "clean cosine rep should reverse once: {m:?}");
        }

        // Inject low confidence on core joints in ~half the frames of rep 0.
        let mut noisy = table.clone();
        let r0 = &reps[0];
        for f in &mut noisy.frames {
            if f.timestamp_ms >= r0.start_ms && f.timestamp_ms <= r0.end_ms && f.frame_index % 2 == 0 {
                f.keypoints[13].score = 0.05;
            }
        }
        let m_noisy = compute_rep_metrics(r0, &noisy.frames, noisy.header.skeleton_id, &cfg);
        assert!((0.3..0.7).contains(&m_noisy.low_confidence_fraction), "low_conf={}", m_noisy.low_confidence_fraction);
    }

    #[test]
    fn glute_bridge_rises_detected() {
        // Lying side-view: shoulder near mat, knee raised, hip lifts from mat up toward S-K line.
        let skeleton = SkeletonId::Coco17;
        let make_bridge_frame = |idx: u64, ts_ms: u64, lift: f32| -> DotTableFrame {
            let mut kps = vec![Keypoint::new(0.0, 0.0, 0.97); skeleton.num_joints()];
            let lt: f32 = 120.0;
            let ky: f32 = 350.0;
            let hx_bot_y = 445.0;
            let make_side = |kx: f32, sx: f32, sy: f32| -> ([f32; 2], [f32; 2], [f32; 2]) {
                let h_bot = [
                    kx - (lt * lt - (hx_bot_y - ky) * (hx_bot_y - ky)).sqrt(),
                    hx_bot_y,
                ];
                // Top hip along line S->K at distance lt from K, with tiny offset so angle ~173 deg.
                let ux = (kx - sx).hypot(350.0 - sy);
                let dirx = (kx - sx) / ux;
                let diry = (ky - sy) / ux;
                let perp = (-diry * 5.0, dirx * 5.0);
                let h_top = [kx - dirx * lt + perp.0, ky - diry * lt + perp.1];
                let hx = h_bot[0] + (h_top[0] - h_bot[0]) * lift;
                let hy = h_bot[1] + (h_top[1] - h_bot[1]) * lift - 8.0 * (std::f32::consts::PI * lift).sin();
                ([hx, hy], [kx, ky], [sx, sy])
            };
            let (hl, kl, sl) = make_side(444.0, 200.0, 446.0);
            let (hr, kr, sr) = make_side(456.0, 206.0, 454.0);
            kps[0] = Keypoint::new(sl[0] - 26.0, sl[1] - 6.0, 0.97);
            kps[5] = Keypoint::new(sl[0], sl[1], 0.98);
            kps[6] = Keypoint::new(sr[0], sr[1], 0.98);
            kps[7] = Keypoint::new((sl[0] + hl[0]) * 0.5 - 10.0, sl[1] + 20.0, 0.95);
            kps[8] = Keypoint::new((sr[0] + hr[0]) * 0.5 - 10.0, sr[1] + 22.0, 0.95);
            kps[9] = Keypoint::new(hl[0] - 15.0, hl[1] + 10.0, 0.95);
            kps[10] = Keypoint::new(hr[0] - 15.0, hr[1] + 12.0, 0.95);
            kps[11] = Keypoint::new(hl[0], hl[1], 0.98);
            kps[12] = Keypoint::new(hr[0], hr[1], 0.98);
            kps[13] = Keypoint::new(kl[0], kl[1], 0.98);
            kps[14] = Keypoint::new(kr[0], kr[1], 0.98);
            kps[15] = Keypoint::new(510.0, 446.0, 0.97);
            kps[16] = Keypoint::new(516.0, 454.0, 0.97);
            DotTableFrame {
                frame_index: idx,
                timestamp_ms: ts_ms,
                person_bbox: Some(BoundingBox::new(170.0, 300.0, 530.0, 470.0, 0.97)),
                keypoints: kps,
            }
        };

        let mut frames = Vec::new();
        for i in 0..270u64 {
            let ts = (i * 1000) / 30;
            let phase = (ts as f32 / 3000.0) * std::f32::consts::TAU;
            let lift = 0.5 * (1.0 - phase.cos());
            frames.push(make_bridge_frame(i, ts, lift));
        }
        let table = dot_table_from_frames(frames, skeleton, 30.0);
        assert!(table.validate().is_ok());
        let cfg = RepFinderConfig::default();
        let reps = find_reps(&table, ExerciseId::GluteBridge, &cfg);
        assert_eq!(reps.len(), 3, "expected 3 glute bridge reps, got {reps:#?}");
        for r in &reps {
            assert_eq!(r.primary_signal, SIGNAL_MEAN_HIP);
            assert!(r.primary_max_deg - r.primary_min_deg > 25.0, "range too small: {r:?}");
            assert!(r.primary_max_deg > 155.0 && r.primary_min_deg < 140.0, "{r:?}");
        }
    }

    #[test]
    fn bird_dog_extension_signal_matches_baseline_formula() {
        let a = DisplayAngles {
            left_shoulder_deg: Some(120.0),
            right_shoulder_deg: Some(150.0),
            left_hip_deg: Some(110.0),
            right_hip_deg: Some(130.0),
            ..DisplayAngles::default()
        };
        let ext = PrimaryKind::BirdDogExtension.raw_value(&a).unwrap();
        assert!((ext - 140.0).abs() < 1e-5, "ext={ext} (avg of max_sh=150 and max_hip=130)");
    }

    #[test]
    fn builtin_cycle_specs_match_find_reps_identically() {
        let table = squat_dips_table(270, 3000, 1500, 172.0, 92.0);
        let cfg = RepFinderConfig::default();
        let cases = [
            (ExerciseId::Squat, BuiltinSignalName::MeanKnee, PolarityDirection::Dip),
            (ExerciseId::GluteBridge, BuiltinSignalName::MeanHip, PolarityDirection::Rise),
            (ExerciseId::BirdDog, BuiltinSignalName::BirdDogExtension, PolarityDirection::Rise),
        ];
        for (exercise, name, polarity) in cases {
            let expected = find_reps(&table, exercise, &cfg);
            let spec = SegmentationSpec::Cycle {
                signal: SignalSpec::Builtin { name },
                polarity,
                min_amplitude_deg: cfg.min_amplitude_deg,
                min_rep_duration_ms: cfg.min_rep_duration_ms,
                hysteresis_deg: cfg.hysteresis_deg,
                smoothing_window: cfg.smoothing_window,
            };
            let (actual, kind, merged) =
                find_segments_for_spec(&table, &spec, None, cfg.min_keypoint_score)
                    .expect("cycle segmentation");
            assert_eq!(kind, SegmentKind::Cycle);
            assert_eq!(merged, 0);
            assert_eq!(actual, expected, "parity mismatch for {exercise:?}");
            if exercise == ExerciseId::Squat {
                assert_eq!(actual.len(), 3, "expected 3 squat reps");
            }
        }
    }

    #[test]
    fn hold_segmentation_detects_and_merges_spans() {
        let skeleton = SkeletonId::Coco17;
        let mut frames = Vec::new();
        for i in 0..=100u64 {
            let ts = i * 100;
            let theta = if (1000..=4000).contains(&ts) || (5000..=8000).contains(&ts) {
                90.0
            } else {
                172.0
            };
            frames.push(squat_frame(i, ts, theta, theta, skeleton));
        }
        let table = dot_table_from_frames(frames, skeleton, 10.0);
        let spec = SegmentationSpec::Hold {
            signal: SignalSpec::Builtin {
                name: BuiltinSignalName::MeanKnee,
            },
            polarity: HoldPolarity::Below,
            threshold: 120.0,
            min_duration_ms: 2000,
            min_gap_ms: 300,
            smoothing_window: 1,
        };
        let (segs, kind, merged) = find_segments_for_spec(&table, &spec, None, 0.3).unwrap();
        assert_eq!(kind, SegmentKind::Hold);
        assert_eq!(merged, 0);
        assert_eq!(segs.len(), 2, "expected 2 holds, got {segs:?}");
        for (seg, (start, end, peak)) in segs.iter().zip([(1000, 4000, 2500), (5000, 8000, 6500)]) {
            assert_eq!(seg.start_ms, start);
            assert_eq!(seg.end_ms, end);
            assert_eq!(seg.peak_ms, peak);
            assert_eq!(seg.peak_frame, peak / 100);
            assert_eq!(seg.primary_signal, SIGNAL_MEAN_KNEE);
            assert!(seg.primary_max_deg <= 95.0);
        }

        // A 1000 ms inactive gap is merged when min_gap_ms allows it.
        let merged_spec = SegmentationSpec::Hold {
            signal: SignalSpec::Builtin {
                name: BuiltinSignalName::MeanKnee,
            },
            polarity: HoldPolarity::Below,
            threshold: 120.0,
            min_duration_ms: 2000,
            min_gap_ms: 1000,
            smoothing_window: 1,
        };
        let (merged_segs, _, _) = find_segments_for_spec(&table, &merged_spec, None, 0.3).unwrap();
        assert_eq!(merged_segs.len(), 1, "gap should merge: {merged_segs:?}");
        assert_eq!(merged_segs[0].start_ms, 1000);
        assert_eq!(merged_segs[0].end_ms, 8000);
        assert!(merged_segs[0].primary_max_deg > 150.0);

        // Too-short active spans are dropped.
        let strict_spec = SegmentationSpec::Hold {
            signal: SignalSpec::Builtin {
                name: BuiltinSignalName::MeanKnee,
            },
            polarity: HoldPolarity::Below,
            threshold: 120.0,
            min_duration_ms: 3500,
            min_gap_ms: 300,
            smoothing_window: 1,
        };
        let (none, _, _) = find_segments_for_spec(&table, &strict_spec, None, 0.3).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn intervals_validate_clamp_sort_and_merge() {
        let skeleton = SkeletonId::Coco17;
        let mut frames = Vec::new();
        for i in 0..=45u64 {
            frames.push(squat_frame(i, i * 100, 170.0, 170.0, skeleton));
        }
        let table = dot_table_from_frames(frames, skeleton, 10.0);
        assert_eq!(table.header.duration_ms, 4500);
        let ranges = [
            TimeRange { start_ms: 1000, end_ms: 2000 },
            TimeRange { start_ms: 0, end_ms: 500 },
            TimeRange { start_ms: 1500, end_ms: 2500 },
            TimeRange { start_ms: 3000, end_ms: 999_999 },
        ];
        let spec = SegmentationSpec::Intervals {};
        let (segs, kind, merged) =
            find_segments_for_spec(&table, &spec, Some(&ranges), 0.3).unwrap();
        assert_eq!(kind, SegmentKind::Interval);
        assert_eq!(merged, 1);
        assert_eq!(segs.len(), 3, "{segs:?}");
        assert_eq!((segs[0].start_ms, segs[0].end_ms), (0, 500));
        assert_eq!((segs[1].start_ms, segs[1].end_ms), (1000, 2500));
        assert_eq!(segs[1].peak_ms, 1750);
        assert_eq!((segs[2].start_ms, segs[2].end_ms), (3000, 4500));
        assert_eq!(segs[2].peak_ms, 3750);
        assert_eq!(segs[2].start_frame, 30);
        assert_eq!(segs[2].end_frame, 45);
        for (i, seg) in segs.iter().enumerate() {
            assert_eq!(seg.index, i);
            assert!(seg.primary_min_deg.is_finite());
            assert!(seg.primary_max_deg.is_finite());
        }

        let invalid = [TimeRange { start_ms: 1000, end_ms: 1000 }];
        assert!(find_segments_for_spec(&table, &spec, Some(&invalid), 0.3).is_err());
        assert!(find_segments_for_spec(&table, &spec, None, 0.3).is_err());
    }

    #[test]
    fn signal_specs_evaluation_downsampling_and_stats() {
        let table = squat_dips_table(90, 3000, 500, 172.0, 92.0);
        let left = SignalSpec::Angle {
            joints: ["left_hip", "left_knee", "left_ankle"].map(str::to_string),
        };
        let right = SignalSpec::Angle {
            joints: ["right_hip", "right_knee", "right_ankle"].map(str::to_string),
        };
        let pair = SignalSpec::MeanAnglePair {
            left: ["left_hip", "left_knee", "left_ankle"].map(str::to_string),
            right: ["right_hip", "right_knee", "right_ankle"].map(str::to_string),
        };
        let knee = SignalSpec::Builtin {
            name: BuiltinSignalName::MeanKnee,
        };

        let s_left = evaluate_signal_series(&table, &left, 0.3, 0);
        assert_eq!(s_left.unit, "deg");
        assert_eq!(s_left.values.len(), 90);
        assert_eq!(s_left.timestamps_ms.len(), 90);
        assert_eq!(s_left.valid_fraction, 1.0);
        let stats = s_left.stats.expect("stats");
        assert!(stats.range > 50.0);
        assert!(stats.std > 0.0);
        assert!((stats.range - (stats.max - stats.min)).abs() < 1e-4);
        let min_idx = s_left
            .values
            .iter()
            .position(|v| *v == Some(stats.min))
            .expect("min index");
        assert_eq!(s_left.min_ms, Some(s_left.timestamps_ms[min_idx]));

        let s_pair = evaluate_signal_series(&table, &pair, 0.3, 0);
        let s_knee = evaluate_signal_series(&table, &knee, 0.3, 0);
        assert_eq!(s_pair.values.len(), s_knee.values.len());
        for (a, b) in s_pair.values.iter().zip(&s_knee.values) {
            match (a, b) {
                (Some(x), Some(y)) => assert!((x - y).abs() < 1e-4, "{x} vs {y}"),
                (None, None) => {}
                other => panic!("MeanAnglePair parity mismatch: {other:?}"),
            }
        }

        let ds = evaluate_signal_series(&table, &knee, 0.3, 10);
        assert_eq!(ds.timestamps_ms.len(), 10);
        assert_eq!(ds.values.len(), 10);
        assert_eq!(ds.valid_fraction, 1.0);
        assert!(ds.stats.expect("ds stats").range > 50.0);

        let in_range = compute_signal_stats_in_range(&table, &knee, 0, 9000, 5, 0.3)
            .expect("range stats");
        assert!(in_range.range > 50.0);
        assert!((in_range.max - in_range.min - in_range.range).abs() < 1e-4);
        assert!(compute_signal_stats_in_range(&table, &knee, 100_000, 200_000, 5, 0.3).is_none());
        let _ = (&right, s_left.stats);

        // Deterministic synthetic geometry for Distance and TorsoTilt.
        let skeleton = SkeletonId::Coco17;
        let make_frame = |idx: u64, ts_ms: u64, shoulder_dx: f32| {
            let mut kps = vec![Keypoint::new(0.0, 0.0, 0.0); skeleton.num_joints()];
            let mut put = |x: f32, y: f32, j: usize| kps[j] = Keypoint::new(x, y, 0.99);
            put(100.0 + shoulder_dx, 100.0, 5);
            put(200.0 + shoulder_dx, 100.0, 6);
            put(100.0, 200.0, 11);
            put(200.0, 200.0, 12);
            put(100.0, 300.0, 13);
            put(200.0, 300.0, 14);
            put(100.0, 400.0, 15);
            put(200.0, 400.0, 16);
            DotTableFrame {
                frame_index: idx,
                timestamp_ms: ts_ms,
                person_bbox: Some(BoundingBox::new(0.0, 0.0, 400.0, 500.0, 0.99)),
                keypoints: kps,
            }
        };
        let table = dot_table_from_frames(
            vec![make_frame(0, 0, 0.0), make_frame(1, 100, 100.0)],
            skeleton,
            10.0,
        );

        let dist_px = SignalSpec::Distance {
            from: "left_shoulder".to_string(),
            to: "left_hip".to_string(),
            normalize: DistanceNorm::Pixels,
        };
        let px = evaluate_signal_series(&table, &dist_px, 0.3, 0);
        assert_eq!(px.unit, "px");
        assert_eq!(px.values[0], Some(100.0));

        let dist_torso = SignalSpec::Distance {
            from: "left_shoulder".to_string(),
            to: "left_hip".to_string(),
            normalize: DistanceNorm::Torso,
        };
        let ratio = evaluate_signal_series(&table, &dist_torso, 0.3, 0);
        assert_eq!(ratio.unit, "ratio");
        assert_eq!(ratio.values[0], Some(1.0));

        let dist_knee = SignalSpec::Distance {
            from: "left_shoulder".to_string(),
            to: "left_knee".to_string(),
            normalize: DistanceNorm::Torso,
        };
        assert_eq!(
            evaluate_signal_series(&table, &dist_knee, 0.3, 0).values[0],
            Some(2.0)
        );

        let tilt = SignalSpec::TorsoTilt;
        let tilt_series = evaluate_signal_series(&table, &tilt, 0.3, 0);
        assert_eq!(tilt_series.unit, "deg");
        assert!((tilt_series.values[0].unwrap() - 0.0).abs() < 1e-4);
        assert!((tilt_series.values[1].unwrap() - 45.0).abs() < 1e-3);
        assert!((tilt_series.stats.unwrap().range - 45.0).abs() < 1e-3);
    }

    /// Deterministic COCO17 pose with exact base coordinates so reference ratios
    /// can be checked analytically; `scale` and `(ox, oy)` test scale/offset neutrality.
    fn reference_pose_frame(
        idx: u64,
        ts_ms: u64,
        scale: f32,
        ox: f32,
        oy: f32,
        bbox_pad: f32,
    ) -> DotTableFrame {
        let skeleton = SkeletonId::Coco17;
        let base: [(usize, [f32; 2]); 12] = [
            (5, [0.0, 0.0]),      // left_shoulder
            (6, [100.0, 0.0]),    // right_shoulder
            (7, [0.0, 30.0]),     // left_elbow
            (8, [100.0, 30.0]),   // right_elbow
            (9, [0.0, 60.0]),     // left_wrist
            (10, [140.0, 20.0]),  // right_wrist
            (11, [0.0, 100.0]),   // left_hip
            (12, [100.0, 100.0]), // right_hip
            (13, [0.0, 200.0]),   // left_knee
            (14, [100.0, 200.0]), // right_knee
            (15, [20.0, 300.0]),  // left_ankle
            (16, [120.0, 250.0]), // right_ankle
        ];
        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.0); skeleton.num_joints()];
        for &(j, p) in &base {
            kps[j] = Keypoint::new(ox + scale * p[0], oy + scale * p[1], 0.99);
        }
        DotTableFrame {
            frame_index: idx,
            timestamp_ms: ts_ms,
            person_bbox: Some(BoundingBox::new(
                ox - bbox_pad,
                oy - bbox_pad,
                ox + scale * 140.0 + bbox_pad,
                oy + scale * 300.0 + bbox_pad,
                0.99,
            )),
            keypoints: kps,
        }
    }

    #[test]
    fn reference_features_constants_and_feature_type_helper() {
        assert_eq!(REFERENCE_FEATURES.len(), 16);
        assert_eq!(&REFERENCE_FEATURES[..8], &ANGLE_STEMS);
        for &pair in &REFERENCE_DISTANCE_PAIRS {
            assert!(REFERENCE_FEATURES[8..].contains(&pair.0), "{}", pair.0);
        }
        for &feature in &ANGLE_STEMS {
            assert!(is_angle_reference_feature(feature), "{feature}");
        }
        for &feature in &REFERENCE_FEATURES[8..] {
            assert!(!is_angle_reference_feature(feature), "{feature}");
        }
        assert!(!is_angle_reference_feature("unknown_feature"));
    }

    #[test]
    fn segment_pose_profile_has_angles_and_torso_normalized_ratios() {
        let frame = reference_pose_frame(0, 100, 2.5, 13.0, -7.0, 15.0);
        let table = dot_table_from_frames(vec![frame.clone()], SkeletonId::Coco17, 10.0);
        let profile = compute_segment_pose_profile(&table, 0, 200, 0.3);
        assert_eq!(profile.len(), REFERENCE_FEATURES.len(), "{profile:#?}");
        for feature in REFERENCE_FEATURES {
            assert!(profile.contains_key(feature), "missing {feature}");
        }

        let angles = compute_display_angles(&frame.keypoints, SkeletonId::Coco17, 0.3);
        for (stem, expected) in ANGLE_STEMS.iter().zip(reference_angle_values(&angles)) {
            let expected = expected.expect("angle");
            assert!((profile[*stem] - expected).abs() < 1e-4, "{stem}");
            assert!((0.0..=180.0).contains(&profile[*stem]));
        }

        // Expected ratios are pairwise distances divided by torso mid-shoulder→mid-hip
        // (base scale 100 px), independent of the 2.5x scale + (13, -7) translation.
        let expected_ratios: [(&str, f32); 8] = [
            (
                "diag_left_shoulder_right_hip",
                100.0_f32.hypot(100.0) / 100.0,
            ),
            (
                "diag_right_shoulder_left_hip",
                100.0_f32.hypot(100.0) / 100.0,
            ),
            ("arm_left_wrist_shoulder", 60.0 / 100.0),
            ("arm_right_wrist_shoulder", 40.0_f32.hypot(20.0) / 100.0),
            ("leg_left_ankle_hip", 20.0_f32.hypot(200.0) / 100.0),
            ("leg_right_ankle_hip", 20.0_f32.hypot(150.0) / 100.0),
            ("width_hips", 1.0),
            ("width_shoulders", 1.0),
        ];
        for (name, expected) in expected_ratios {
            assert!(
                (profile[name] - expected).abs() < 1e-4,
                "{name}: {} vs {expected}",
                profile[name]
            );
        }
    }

    #[test]
    fn segment_pose_profile_invariant_to_uniform_2x_scaling() {
        let table = squat_dips_table(90, 3000, 500, 172.0, 92.0);
        let mut scaled = table.clone();
        scaled.header.width *= 2;
        scaled.header.height *= 2;
        for f in &mut scaled.frames {
            for kp in &mut f.keypoints {
                kp.x = kp.x * 2.0 + 41.0;
                kp.y = kp.y * 2.0 - 19.0;
            }
            if let Some(b) = &mut f.person_bbox {
                b.x1 = b.x1 * 2.0 + 41.0;
                b.y1 = b.y1 * 2.0 - 19.0;
                b.x2 = b.x2 * 2.0 + 41.0;
                b.y2 = b.y2 * 2.0 - 19.0;
            }
        }
        assert!(scaled.validate().is_ok());

        let base = compute_segment_pose_profile(&table, 0, 1000, 0.3);
        let twice = compute_segment_pose_profile(&scaled, 0, 1000, 0.3);
        assert_eq!(base.len(), REFERENCE_FEATURES.len(), "{base:#?}");
        assert_eq!(
            base.keys().collect::<Vec<_>>(),
            twice.keys().collect::<Vec<_>>()
        );
        for (feature, &v) in &base {
            let tol = if is_angle_reference_feature(feature) {
                1e-2
            } else {
                1e-3
            };
            assert!(
                (v - twice[feature]).abs() < tol,
                "{feature}: {v} vs {}",
                twice[feature]
            );
        }
    }

    #[test]
    fn segment_pose_profile_omits_missing_low_confidence_and_collapsed_scale() {
        let mut frames = vec![
            reference_pose_frame(0, 0, 1.0, 0.0, 0.0, 10.0),
            reference_pose_frame(1, 100, 1.0, 0.0, 0.0, 10.0),
        ];
        // Low-confidence left ankle in the first frame: drop left_ankle_hip + left_knee.
        frames[0].keypoints[15].score = 0.05;
        // Missing right wrist (empty keypoint) in the second frame: drop arm_right_wrist_shoulder.
        frames[1].keypoints[10] = Keypoint::new(0.0, 0.0, 0.0);
        let table = dot_table_from_frames(frames.clone(), SkeletonId::Coco17, 10.0);

        let first = compute_segment_pose_profile(&table, 0, 0, 0.3);
        assert!(!first.contains_key("left_ankle_hip"));
        assert!(!first.contains_key("left_knee"));
        assert!(first.contains_key("right_knee"));
        assert!(first.contains_key("arm_right_wrist_shoulder"));
        assert!(
            first
                .keys()
                .all(|k| REFERENCE_FEATURES.contains(&k.as_str()))
        );

        let both = compute_segment_pose_profile(&table, 0, 100, 0.3);
        assert!(!both.contains_key("left_ankle_hip"));
        assert!(both.contains_key("left_knee"));
        // Valid-frame-only mean: right wrist is valid only in frame 0, so the
        // 2-frame range keeps the exact same value as the 1-frame range.
        assert_eq!(
            both["arm_right_wrist_shoulder"],
            first["arm_right_wrist_shoulder"]
        );
        assert!(both.contains_key("diag_left_shoulder_right_hip"));
        assert!(both.contains_key("right_elbow"));

        // Inclusive range: only the second frame contributes.
        let second = compute_segment_pose_profile(&table, 100, 100, 0.3);
        assert!(second.contains_key("arm_left_wrist_shoulder"));
        assert!(second.contains_key("left_knee"));
        assert!(!second.contains_key("arm_right_wrist_shoulder"));
        assert!(compute_segment_pose_profile(&table, 200, 300, 0.3).is_empty());
        assert!(compute_segment_pose_profile(&table, 100, 0, 0.3).is_empty());

        // Collapsed torso scale (<= 1.0 px) suppresses all ratios while angles remain.
        let collapsed = dot_table_from_frames(
            vec![reference_pose_frame(0, 0, 0.01, 0.0, 0.0, 1.0)],
            SkeletonId::Coco17,
            10.0,
        );
        let profile = compute_segment_pose_profile(&collapsed, 0, 0, 0.3);
        assert_eq!(profile.len(), 8, "{profile:#?}");
        assert!(profile.keys().all(|k| is_angle_reference_feature(k)));
    }
}
