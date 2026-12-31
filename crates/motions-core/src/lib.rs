//! `motions-core` — pure-Rust bridge math, skeletons, tracking, deterministic
//! `"not sure"` quality gates, angle-rule baseline, and person-level split checks.
//!
//! This crate intentionally avoids heavy OS, async, HTTP, or ML dependencies so the
//! exact same bridge logic runs in:
//! - the local workbench (`motions-workbench`),
//! - the live inference runner (`motions-inference`),
//! - offline Python training (`motions-py` via PyO3), and
//! - future mobile/desktop product apps.

pub mod angles;
pub mod baseline;
pub mod bridge;
pub mod reps;
pub mod skeleton;
pub mod splits;
pub mod tracker;
pub mod types;

/// Semantic version of the bridge math contract recorded in `manifest.json`
/// and every emitted [`BridgeWindow`].
pub const BRIDGE_VERSION: &str = "0.1.0";

pub use angles::{DisplayAngles, compute_display_angles, compute_window_step_angles, joint_angle_deg};
pub use baseline::{
    AngleRuleEvaluator, EvaluationOutput, ExerciseId, JointFeedback, MovementPhase,
    evaluate_sequence,
};
pub use bridge::{BridgeBuffer, BridgeConfig, build_window};
pub use reps::{
    ANGLE_STEMS, AngleRange, BuiltinSignalName, DEFAULT_KEYFRAMES, DistanceNorm,
    EvaluatedSignalSeries, HoldPolarity, Keyframe, KeyframePhase, MAX_KEYFRAMES, MIN_KEYFRAMES,
    PeakLeftRightDiff, PolarityDirection, REFERENCE_FEATURES, RepFinderConfig, RepMetrics,
    RepSegment, RepSmoothness, SegmentKind, SegmentationSpec, SignalSpec, SignalStats, TimeRange,
    compute_rep_metrics, compute_rep_metrics_for_signal, compute_segment_pose_profile,
    compute_signal_stats_in_range, evaluate_signal_series, find_reps, find_segments_for_spec,
    is_angle_reference_feature, pick_keyframes,
};
pub use skeleton::{COCO_17_JOINTS, HALPE_26_JOINTS, JointRole, SkeletonId};
pub use splits::{
    RecordingRecord, Split, SplitSummary, SplitValidationError, assign_person_splits,
    validate_person_splits,
};
pub use tracker::{DetectionCandidate, PersonTracker, TrackUpdate, TrackerConfig};
pub use types::{
    BoundingBox, BridgeWindow, CoordinateSpace, DataContractError, DotTable, DotTableFrame,
    DotTableHeader, ExerciseSpec, FaultOutputKind, JOINT_FAULT_NAMES, Keypoint, LabelSummary,
    Manifest, ManifestModels, ModelArtifact, NotSureReason, OutputSpec, PhaseLabelSet,
    WindowConfig,
};
