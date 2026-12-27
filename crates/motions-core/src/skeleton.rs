//! Versioned skeleton definitions shared across pose inference, bridge math, and training.

use serde::{Deserialize, Serialize};

/// Canonical 17-joint COCO body keypoint order.
pub const COCO_17_JOINTS: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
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

/// Canonical 26-joint Halpe body keypoint order (COCO-17 plus head, neck, hip, and feet).
pub const HALPE_26_JOINTS: [&str; 26] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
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
    "head",
    "neck",
    "hip",
    "left_big_toe",
    "right_big_toe",
    "left_small_toe",
    "right_small_toe",
    "left_heel",
    "right_heel",
];

/// Core body joint indices (shoulders, elbows, wrists, hips, knees, ankles).
/// Identical in both `coco_17` and `halpe_26`.
const CORE_BODY_INDICES: [usize; 12] = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

/// Left/right symmetric limb joint pairs used for swap detection.
const LEFT_RIGHT_PAIRS: [(usize, usize); 6] = [
    (5, 6),   // shoulders
    (7, 8),   // elbows
    (9, 10),  // wrists
    (11, 12), // hips
    (13, 14), // knees
    (15, 16), // ankles
];

/// Anatomical bone segments `(joint_a, joint_b, nominal_ratio_to_torso)` used for
/// robust multi-bone median body-size estimation.
const SCALE_BONES: [(usize, usize, f32); 8] = [
    (11, 13, 0.85), // left thigh
    (12, 14, 0.85), // right thigh
    (13, 15, 0.80), // left shin
    (14, 16, 0.80), // right shin
    (5, 7, 0.60),   // left upper arm
    (6, 8, 0.60),   // right upper arm
    (5, 11, 1.00),  // left torso side
    (6, 12, 1.00),  // right torso side
];

/// Skeleton edge list for `coco_17` visualization.
const COCO_17_BONES: [(usize, usize); 16] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
];

/// Skeleton edge list for `halpe_26` visualization.
const HALPE_26_BONES: [(usize, usize); 25] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 17),
    (0, 18),
    (18, 5),
    (18, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (18, 19),
    (19, 11),
    (19, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (15, 20),
    (15, 22),
    (15, 24),
    (16, 21),
    (16, 23),
    (16, 25),
];

/// Supported body skeleton definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkeletonId {
    Halpe26,
    Coco17,
}

/// Semantic joint role independent of concrete skeleton layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JointRole {
    Nose,
    LeftShoulder,
    RightShoulder,
    LeftElbow,
    RightElbow,
    LeftWrist,
    RightWrist,
    LeftHip,
    RightHip,
    LeftKnee,
    RightKnee,
    LeftAnkle,
    RightAnkle,
    Head,
    Neck,
    Pelvis,
}

impl SkeletonId {
    /// Returns the canonical joint names in index order.
    pub fn joint_names(self) -> &'static [&'static str] {
        match self {
            Self::Halpe26 => &HALPE_26_JOINTS,
            Self::Coco17 => &COCO_17_JOINTS,
        }
    }

    /// Returns the number of keypoints in this skeleton.
    pub fn num_joints(self) -> usize {
        self.joint_names().len()
    }

    /// Maps a semantic [`JointRole`] to its index in this skeleton, if present.
    pub fn joint_index(self, role: JointRole) -> Option<usize> {
        match role {
            JointRole::Nose => Some(0),
            JointRole::LeftShoulder => Some(5),
            JointRole::RightShoulder => Some(6),
            JointRole::LeftElbow => Some(7),
            JointRole::RightElbow => Some(8),
            JointRole::LeftWrist => Some(9),
            JointRole::RightWrist => Some(10),
            JointRole::LeftHip => Some(11),
            JointRole::RightHip => Some(12),
            JointRole::LeftKnee => Some(13),
            JointRole::RightKnee => Some(14),
            JointRole::LeftAnkle => Some(15),
            JointRole::RightAnkle => Some(16),
            JointRole::Head => match self {
                Self::Halpe26 => Some(17),
                Self::Coco17 => None,
            },
            JointRole::Neck => match self {
                Self::Halpe26 => Some(18),
                Self::Coco17 => None,
            },
            JointRole::Pelvis => match self {
                Self::Halpe26 => Some(19),
                Self::Coco17 => None,
            },
        }
    }

    /// Returns indices of core body joints used for visibility, edge-clipping, and jump checks.
    pub fn core_body_indices(self) -> &'static [usize] {
        &CORE_BODY_INDICES
    }

    /// Returns bone edge pairs `(a, b)` for drawing overlays.
    pub fn bones(self) -> &'static [(usize, usize)] {
        match self {
            Self::Halpe26 => &HALPE_26_BONES,
            Self::Coco17 => &COCO_17_BONES,
        }
    }

    /// Returns `(joint_a, joint_b, nominal_ratio_to_torso)` pairs used for median body scaling.
    pub fn scale_bones(self) -> &'static [(usize, usize, f32)] {
        &SCALE_BONES
    }

    /// Returns symmetric `(left, right)` joint index pairs for limb-swap checks.
    pub fn left_right_pairs(self) -> &'static [(usize, usize)] {
        &LEFT_RIGHT_PAIRS
    }
}
