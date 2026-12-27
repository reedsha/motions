//! Baseline 1: deterministic angle-rule evaluator with hysteresis phase/rep
//! state machines for the three starter exercises (`squat`, `glute_bridge`, `bird_dog`).

use serde::{Deserialize, Serialize};

use crate::angles::{DisplayAngles, compute_window_step_angles};
use crate::types::{BridgeWindow, NotSureReason};

/// Starter exercises locked in `ADR-009`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExerciseId {
    Squat,
    GluteBridge,
    BirdDog,
}

/// Generic movement phase shared across exercises.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementPhase {
    Rest,
    Initiating,
    Peak,
    Returning,
    Unknown,
}

impl MovementPhase {
    /// Returns a plain-English phase label tailored to the exercise.
    pub fn label(self, exercise: ExerciseId) -> &'static str {
        match (exercise, self) {
            (_, Self::Unknown) => "Not sure",
            (ExerciseId::Squat, Self::Rest) => "Standing",
            (ExerciseId::Squat, Self::Initiating) => "Lowering",
            (ExerciseId::Squat, Self::Peak) => "Bottom",
            (ExerciseId::Squat, Self::Returning) => "Standing up",
            (ExerciseId::GluteBridge, Self::Rest) => "Resting",
            (ExerciseId::GluteBridge, Self::Initiating) => "Lifting hips",
            (ExerciseId::GluteBridge, Self::Peak) => "Top hold",
            (ExerciseId::GluteBridge, Self::Returning) => "Lowering hips",
            (ExerciseId::BirdDog, Self::Rest) => "Tabletop",
            (ExerciseId::BirdDog, Self::Initiating) => "Extending",
            (ExerciseId::BirdDog, Self::Peak) => "Extended hold",
            (ExerciseId::BirdDog, Self::Returning) => "Returning",
        }
    }
}

/// Per-joint form feedback emitted when the evaluator detects an issue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointFeedback {
    pub joint_name: String,
    pub severity: f32,
    pub message: String,
}

/// Output of one judging step from the angle-rule baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationOutput {
    pub exercise: ExerciseId,
    pub phase: MovementPhase,
    pub phase_label: String,
    pub rep_count: u32,
    pub quality_score: Option<f32>,
    pub is_not_sure: bool,
    pub not_sure_reasons: Vec<NotSureReason>,
    pub joint_feedback: Vec<JointFeedback>,
    pub angles: DisplayAngles,
}

/// Stateful hysteresis evaluator for one exercise session.
#[derive(Debug, Clone)]
pub struct AngleRuleEvaluator {
    exercise: ExerciseId,
    phase: MovementPhase,
    rep_count: u32,
    reached_peak: bool,
}

impl AngleRuleEvaluator {
    pub fn new(exercise: ExerciseId) -> Self {
        Self {
            exercise,
            phase: MovementPhase::Rest,
            rep_count: 0,
            reached_peak: false,
        }
    }

    pub fn reset(&mut self) {
        self.phase = MovementPhase::Rest;
        self.rep_count = 0;
        self.reached_peak = false;
    }

    pub fn rep_count(&self) -> u32 {
        self.rep_count
    }

    /// Evaluates the latest time step of a [`BridgeWindow`].
    ///
    /// Rule #8 invariant: whenever `window.not_sure_reasons` is non-empty,
    /// `is_not_sure` is `true`, `quality_score` is `None`, `phase` is `Unknown`,
    /// `joint_feedback` is empty, and `rep_count` is never incremented.
    pub fn evaluate_window(&mut self, window: &BridgeWindow) -> EvaluationOutput {
        let last_step = window.coords.len().saturating_sub(1);
        let angles = compute_window_step_angles(window, last_step).unwrap_or_default();

        if window.is_not_sure() {
            return EvaluationOutput {
                exercise: self.exercise,
                phase: MovementPhase::Unknown,
                phase_label: MovementPhase::Unknown.label(self.exercise).to_string(),
                rep_count: self.rep_count,
                quality_score: None,
                is_not_sure: true,
                not_sure_reasons: window.not_sure_reasons.clone(),
                joint_feedback: Vec::new(),
                angles,
            };
        }

        let (score, feedback) = match self.exercise {
            ExerciseId::Squat => self.eval_squat(angles),
            ExerciseId::GluteBridge => self.eval_glute_bridge(angles),
            ExerciseId::BirdDog => self.eval_bird_dog(angles),
        };

        EvaluationOutput {
            exercise: self.exercise,
            phase: self.phase,
            phase_label: self.phase.label(self.exercise).to_string(),
            rep_count: self.rep_count,
            quality_score: Some(score.clamp(0.0, 1.0)),
            is_not_sure: false,
            not_sure_reasons: Vec::new(),
            joint_feedback: feedback,
            angles,
        }
    }

    fn eval_squat(&mut self, angles: DisplayAngles) -> (f32, Vec<JointFeedback>) {
        let mut feedback = Vec::new();
        let mut score = 1.0f32;

        let knee = average_available(angles.left_knee_deg, angles.right_knee_deg);
        if let Some(k) = knee {
            match self.phase {
                MovementPhase::Rest | MovementPhase::Unknown => {
                    if k < 145.0 {
                        self.phase = MovementPhase::Initiating;
                        self.reached_peak = false;
                    } else {
                        self.phase = MovementPhase::Rest;
                    }
                }
                MovementPhase::Initiating => {
                    if k <= 105.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    } else if k >= 150.0 {
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    }
                }
                MovementPhase::Peak => {
                    if k > 112.0 {
                        self.phase = MovementPhase::Returning;
                    }
                }
                MovementPhase::Returning => {
                    if k >= 150.0 {
                        if self.reached_peak {
                            self.rep_count = self.rep_count.saturating_add(1);
                        }
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    } else if k <= 105.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    }
                }
            }

            if self.phase == MovementPhase::Peak && k > 100.0 {
                score -= 0.15;
                feedback.push(JointFeedback {
                    joint_name: "knee".to_string(),
                    severity: 0.35,
                    message: "Shallow squat depth; aim for a slightly lower bottom position."
                        .to_string(),
                });
            }
        }

        if let (Some(lk), Some(rk)) = (angles.left_knee_deg, angles.right_knee_deg) {
            let diff = (lk - rk).abs();
            if diff > 15.0 {
                let off_joint = if lk > rk { "left_knee" } else { "right_knee" };
                let sev = ((diff - 15.0) / 30.0).clamp(0.2, 1.0);
                score -= 0.25 * sev;
                feedback.push(JointFeedback {
                    joint_name: off_joint.to_string(),
                    severity: sev,
                    message: format!("Knee bend is uneven by {:.0}°.", diff),
                });
            }
        }

        if let Some(tilt) = angles.torso_tilt_deg
            && tilt > 45.0
        {
            let sev = ((tilt - 45.0) / 30.0).clamp(0.2, 1.0);
            score -= 0.30 * sev;
            feedback.push(JointFeedback {
                joint_name: "torso".to_string(),
                severity: sev,
                message: format!("Chest leans forward too far ({:.0}° from vertical).", tilt),
            });
        }

        (score, feedback)
    }

    fn eval_glute_bridge(&mut self, angles: DisplayAngles) -> (f32, Vec<JointFeedback>) {
        let mut feedback = Vec::new();
        let mut score = 1.0f32;

        if let Some(tilt) = angles.torso_tilt_deg
            && tilt < 55.0
        {
            let sev = ((55.0 - tilt) / 35.0).clamp(0.25, 1.0);
            score -= 0.35 * sev;
            feedback.push(JointFeedback {
                joint_name: "torso".to_string(),
                severity: sev,
                message: "Expected lying-down posture for glute bridge.".to_string(),
            });
        }

        let hip = average_available(angles.left_hip_deg, angles.right_hip_deg);
        if let Some(h) = hip {
            match self.phase {
                MovementPhase::Rest | MovementPhase::Unknown => {
                    if h > 140.0 {
                        self.phase = MovementPhase::Initiating;
                        self.reached_peak = false;
                    } else {
                        self.phase = MovementPhase::Rest;
                    }
                }
                MovementPhase::Initiating => {
                    if h >= 160.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    } else if h <= 135.0 {
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    }
                }
                MovementPhase::Peak => {
                    if h < 153.0 {
                        self.phase = MovementPhase::Returning;
                    }
                }
                MovementPhase::Returning => {
                    if h <= 135.0 {
                        if self.reached_peak {
                            self.rep_count = self.rep_count.saturating_add(1);
                        }
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    } else if h >= 160.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    }
                }
            }
        }

        if let (Some(lh), Some(rh)) = (angles.left_hip_deg, angles.right_hip_deg) {
            let diff = (lh - rh).abs();
            if diff > 12.0 {
                let off_joint = if lh < rh { "left_hip" } else { "right_hip" };
                let sev = ((diff - 12.0) / 25.0).clamp(0.2, 1.0);
                score -= 0.25 * sev;
                feedback.push(JointFeedback {
                    joint_name: off_joint.to_string(),
                    severity: sev,
                    message: format!("Hip lift is uneven by {:.0}°.", diff),
                });
            }
        }

        if let Some(k) = average_available(angles.left_knee_deg, angles.right_knee_deg)
            && !(70.0..=115.0).contains(&k)
        {
            score -= 0.15;
            feedback.push(JointFeedback {
                joint_name: "knee".to_string(),
                severity: 0.35,
                message: format!("Keep knees near a right angle (currently {:.0}°).", k),
            });
        }

        (score, feedback)
    }

    fn eval_bird_dog(&mut self, angles: DisplayAngles) -> (f32, Vec<JointFeedback>) {
        let mut feedback = Vec::new();
        let mut score = 1.0f32;

        if let Some(tilt) = angles.torso_tilt_deg
            && (tilt < 60.0 || (tilt - 90.0).abs() > 20.0)
        {
            let sev = (((tilt - 90.0).abs() - 20.0).max(60.0 - tilt) / 30.0).clamp(0.25, 1.0);
            score -= 0.35 * sev;
            feedback.push(JointFeedback {
                joint_name: "torso".to_string(),
                severity: sev,
                message: "Keep your back flat and horizontal in tabletop position.".to_string(),
            });
        }

        let max_shoulder = max_available(angles.left_shoulder_deg, angles.right_shoulder_deg);
        let max_hip = max_available(angles.left_hip_deg, angles.right_hip_deg);
        let extension = average_available(max_shoulder, max_hip);

        if let Some(ext) = extension {
            match self.phase {
                MovementPhase::Rest | MovementPhase::Unknown => {
                    if ext > 120.0 {
                        self.phase = MovementPhase::Initiating;
                        self.reached_peak = false;
                    } else {
                        self.phase = MovementPhase::Rest;
                    }
                }
                MovementPhase::Initiating => {
                    if ext >= 145.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    } else if ext <= 115.0 {
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    }
                }
                MovementPhase::Peak => {
                    if ext < 138.0 {
                        self.phase = MovementPhase::Returning;
                    }
                }
                MovementPhase::Returning => {
                    if ext <= 115.0 {
                        if self.reached_peak {
                            self.rep_count = self.rep_count.saturating_add(1);
                        }
                        self.phase = MovementPhase::Rest;
                        self.reached_peak = false;
                    } else if ext >= 145.0 {
                        self.phase = MovementPhase::Peak;
                        self.reached_peak = true;
                    }
                }
            }
        }

        (score, feedback)
    }
}

/// Evaluates an ordered sequence of [`BridgeWindow`]s with a fresh [`AngleRuleEvaluator`].
pub fn evaluate_sequence(exercise: ExerciseId, windows: &[BridgeWindow]) -> Vec<EvaluationOutput> {
    let mut evaluator = AngleRuleEvaluator::new(exercise);
    windows.iter().map(|w| evaluator.evaluate_window(w)).collect()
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
