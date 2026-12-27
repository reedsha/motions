//! Display joint-angle calculations used by the overlay UI and the angle-rule baseline.

use serde::{Deserialize, Serialize};

use crate::skeleton::{JointRole, SkeletonId};
use crate::types::{BridgeWindow, Keypoint};

/// Human-readable body joint angles in degrees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DisplayAngles {
    pub left_knee_deg: Option<f32>,
    pub right_knee_deg: Option<f32>,
    pub left_hip_deg: Option<f32>,
    pub right_hip_deg: Option<f32>,
    pub left_shoulder_deg: Option<f32>,
    pub right_shoulder_deg: Option<f32>,
    pub left_elbow_deg: Option<f32>,
    pub right_elbow_deg: Option<f32>,
    /// Absolute torso tilt relative to vertical (`0°` = upright, `90°` = horizontal).
    pub torso_tilt_deg: Option<f32>,
}

/// Computes the interior angle at `vertex` formed by rays `vertex -> a` and `vertex -> c`,
/// returned in degrees `[0.0, 180.0]`. Returns `None` for non-finite or degenerate inputs.
pub fn joint_angle_deg(a: [f32; 2], vertex: [f32; 2], c: [f32; 2]) -> Option<f32> {
    let v1x = a[0] - vertex[0];
    let v1y = a[1] - vertex[1];
    let v2x = c[0] - vertex[0];
    let v2y = c[1] - vertex[1];

    let n1 = (v1x * v1x + v1y * v1y).sqrt();
    let n2 = (v2x * v2x + v2y * v2y).sqrt();
    if !n1.is_finite() || !n2.is_finite() || n1 < 1e-4 || n2 < 1e-4 {
        return None;
    }

    let cos_theta = ((v1x * v2x + v1y * v2y) / (n1 * n2)).clamp(-1.0, 1.0);
    let deg = cos_theta.acos().to_degrees();
    deg.is_finite().then_some(deg)
}

/// Computes [`DisplayAngles`] from raw image keypoints using a minimum confidence threshold.
pub fn compute_display_angles(
    keypoints: &[Keypoint],
    skeleton: SkeletonId,
    min_score: f32,
) -> DisplayAngles {
    let get = |role: JointRole| -> Option<[f32; 2]> {
        let idx = skeleton.joint_index(role)?;
        let kp = keypoints.get(idx)?;
        (kp.is_finite() && kp.score >= min_score).then_some([kp.x, kp.y])
    };

    let torso_tilt_deg = {
        let sh = match (get(JointRole::LeftShoulder), get(JointRole::RightShoulder)) {
            (Some(l), Some(r)) => Some([(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5]),
            _ => get(JointRole::Neck),
        };
        let hp = get(JointRole::Pelvis).or_else(|| {
            match (get(JointRole::LeftHip), get(JointRole::RightHip)) {
                (Some(l), Some(r)) => Some([(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5]),
                _ => None,
            }
        });
        match (sh, hp) {
            (Some(s), Some(h)) => {
                let dx = s[0] - h[0];
                let dy = s[1] - h[1];
                let len = (dx * dx + dy * dy).sqrt();
                (len.is_finite() && len >= 1e-4).then(|| dx.atan2(-dy).abs().to_degrees())
            }
            _ => None,
        }
    };

    compute_from_getter(get, torso_tilt_deg)
}

/// Computes [`DisplayAngles`] for one time step inside a normalized [`BridgeWindow`].
pub fn compute_window_step_angles(window: &BridgeWindow, step: usize) -> Option<DisplayAngles> {
    let coords = window.coords.get(step)?;
    let vis = window.visibility.get(step)?;
    let skeleton = window.skeleton_id;

    let get = |role: JointRole| -> Option<[f32; 2]> {
        let idx = skeleton.joint_index(role)?;
        let v = *vis.get(idx)?;
        let c = *coords.get(idx)?;
        (v > 0.5 && c[0].is_finite() && c[1].is_finite()).then_some(c)
    };

    let torso_tilt_deg = window
        .torso_angle_valid
        .get(step)
        .copied()
        .unwrap_or(false)
        .then(|| {
            window
                .torso_angle_rad
                .get(step)
                .map(|r| r.abs().to_degrees())
        })
        .flatten();

    Some(compute_from_getter(get, torso_tilt_deg))
}

fn compute_from_getter(
    get: impl Fn(JointRole) -> Option<[f32; 2]>,
    torso_tilt_deg: Option<f32>,
) -> DisplayAngles {
    let angle = |a: JointRole, v: JointRole, c: JointRole| -> Option<f32> {
        joint_angle_deg(get(a)?, get(v)?, get(c)?)
    };

    DisplayAngles {
        left_knee_deg: angle(JointRole::LeftHip, JointRole::LeftKnee, JointRole::LeftAnkle),
        right_knee_deg: angle(
            JointRole::RightHip,
            JointRole::RightKnee,
            JointRole::RightAnkle,
        ),
        left_hip_deg: angle(
            JointRole::LeftShoulder,
            JointRole::LeftHip,
            JointRole::LeftKnee,
        ),
        right_hip_deg: angle(
            JointRole::RightShoulder,
            JointRole::RightHip,
            JointRole::RightKnee,
        ),
        left_shoulder_deg: angle(
            JointRole::LeftHip,
            JointRole::LeftShoulder,
            JointRole::LeftElbow,
        ),
        right_shoulder_deg: angle(
            JointRole::RightHip,
            JointRole::RightShoulder,
            JointRole::RightElbow,
        ),
        left_elbow_deg: angle(
            JointRole::LeftShoulder,
            JointRole::LeftElbow,
            JointRole::LeftWrist,
        ),
        right_elbow_deg: angle(
            JointRole::RightShoulder,
            JointRole::RightElbow,
            JointRole::RightWrist,
        ),
        torso_tilt_deg,
    }
}
