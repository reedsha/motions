//! ONNX Runtime judging model runner (`movement_encoder.onnx`) with hybrid
//! reference-embedding matching (`ADR-010`) and strict Rule #8 `"not sure"` gating.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use motions_core::{
    BridgeWindow, ExerciseId, JointFeedback, MovementPhase, NotSureReason, SkeletonId,
};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::checksum::verify_sha256_file;

/// Core 12 body joints ordered identically to `SkeletonId::core_body_indices()`.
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

/// Reference embeddings stored in `references.json` for one exercise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExerciseReference {
    pub centroid: Vec<f32>,
    #[serde(default)]
    pub phase_centroids: BTreeMap<String, Vec<f32>>,
}

/// Collection of per-exercise reference embeddings (`ADR-010`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReferenceLibrary {
    pub embedding_dim: usize,
    pub exercises: BTreeMap<String, ExerciseReference>,
}

impl ReferenceLibrary {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read references file: {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("parse references JSON: {}", path.display()))
    }

    pub fn similarity(&self, exercise: ExerciseId, embedding: &[f32]) -> Option<f32> {
        let key = exercise_key(exercise);
        let ref_ex = self.exercises.get(key)?;
        cosine_similarity(embedding, &ref_ex.centroid)
    }
}

/// Deterministic hysteresis counter turning predicted phases into a rep count.
#[derive(Debug, Clone)]
pub struct RepPhaseCounter {
    last_phase: MovementPhase,
    reached_peak: bool,
    rep_count: u32,
}

impl Default for RepPhaseCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl RepPhaseCounter {
    pub fn new() -> Self {
        Self {
            last_phase: MovementPhase::Rest,
            reached_peak: false,
            rep_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.last_phase = MovementPhase::Rest;
        self.reached_peak = false;
        self.rep_count = 0;
    }

    pub fn rep_count(&self) -> u32 {
        self.rep_count
    }

    pub fn update(&mut self, phase: MovementPhase) -> u32 {
        match phase {
            MovementPhase::Peak => {
                self.reached_peak = true;
                self.last_phase = phase;
            }
            MovementPhase::Rest => {
                if self.reached_peak && self.last_phase != MovementPhase::Rest {
                    self.rep_count = self.rep_count.saturating_add(1);
                }
                self.reached_peak = false;
                self.last_phase = phase;
            }
            MovementPhase::Initiating | MovementPhase::Returning => {
                self.last_phase = phase;
            }
            MovementPhase::Unknown => {}
        }
        self.rep_count
    }
}

/// Judging result emitted by [`OnnxJudgingBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgingOutput {
    pub exercise: ExerciseId,
    pub phase: MovementPhase,
    pub phase_label: String,
    pub rep_count: u32,
    pub quality_score: Option<f32>,
    pub reference_similarity: Option<f32>,
    pub is_not_sure: bool,
    pub not_sure_reasons: Vec<NotSureReason>,
    pub joint_feedback: Vec<JointFeedback>,
    pub embedding: Option<Vec<f32>>,
    pub inference_ms: f32,
}

/// Raw tensors returned from a single ONNX encoder pass (useful for parity checks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawJudgingTensors {
    pub embedding: Vec<f32>,
    pub phase_logits: Vec<f32>,
    pub quality_logit: f32,
    pub joint_fault_logits: Vec<f32>,
}

/// Live ONNX Runtime judging backend for `movement_encoder.onnx`.
pub struct OnnxJudgingBackend {
    session: Session,
    skeleton_id: SkeletonId,
    num_steps: usize,
    references: Option<ReferenceLibrary>,
    counters: BTreeMap<ExerciseId, RepPhaseCounter>,
    fault_threshold: f32,
}

impl OnnxJudgingBackend {
    pub fn load(
        model_path: &Path,
        expected_sha256: Option<&str>,
        skeleton_id: SkeletonId,
        num_steps: usize,
        references_path: Option<&Path>,
    ) -> Result<Self> {
        if let Some(sha) = expected_sha256 {
            verify_sha256_file(model_path, sha)?;
        }

        let session = crate::ort_err(
            crate::ort_err(
                crate::ort_err(Session::builder(crate::ort_env()))?
                    .with_intra_threads(4),
            )?
            .commit_from_file(model_path),
        )
        .with_context(|| format!("load judging ONNX model: {}", model_path.display()))?;

        let references = match references_path {
            Some(p) if p.exists() => Some(ReferenceLibrary::load(p)?),
            _ => None,
        };

        Ok(Self {
            session,
            skeleton_id,
            num_steps,
            references,
            counters: BTreeMap::new(),
            fault_threshold: 0.55,
        })
    }

    pub fn skeleton_id(&self) -> SkeletonId {
        self.skeleton_id
    }

    pub fn num_steps(&self) -> usize {
        self.num_steps
    }

    pub fn reset_counters(&mut self) {
        self.counters.clear();
    }

    /// Runs the raw ONNX forward pass on a [`BridgeWindow`] without applying `"not sure"` suppression.
    pub fn run_raw(&mut self, window: &BridgeWindow) -> Result<(RawJudgingTensors, f32)> {
        let start = Instant::now();
        let t = window.coords.len();
        let k = self.skeleton_id.num_joints();

        let mut coords_flat = Vec::with_capacity(t * k * 2);
        let mut vis_flat = Vec::with_capacity(t * k);
        let mut torso_flat = Vec::with_capacity(t);

        for step in 0..t {
            for j in 0..k {
                let c = window.coords[step].get(j).copied().unwrap_or([0.0, 0.0]);
                coords_flat.push(c[0]);
                coords_flat.push(c[1]);
                vis_flat.push(window.visibility[step].get(j).copied().unwrap_or(0.0));
            }
            torso_flat.push(window.torso_angle_rad.get(step).copied().unwrap_or(0.0));
        }

        let coords_tensor = Tensor::from_array(([1usize, t, k, 2], coords_flat))?;
        let vis_tensor = Tensor::from_array(([1usize, t, k], vis_flat))?;
        let torso_tensor = Tensor::from_array(([1usize, t], torso_flat))?;

        let outputs = self.session.run(ort::inputs![
            "coords" => coords_tensor,
            "visibility" => vis_tensor,
            "torso_angle" => torso_tensor,
        ])?;

        let (_es, e_data) = outputs["embedding"].try_extract_tensor::<f32>()?;
        let (_ps, p_data) = outputs["phase_logits"].try_extract_tensor::<f32>()?;
        let (_qs, q_data) = outputs["quality_logit"].try_extract_tensor::<f32>()?;
        let (_fs, f_data) = outputs["joint_fault_logits"].try_extract_tensor::<f32>()?;

        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok((
            RawJudgingTensors {
                embedding: e_data.to_vec(),
                phase_logits: p_data.to_vec(),
                quality_logit: q_data.first().copied().unwrap_or(0.0),
                joint_fault_logits: f_data.to_vec(),
            },
            elapsed_ms,
        ))
    }

    /// Evaluates a [`BridgeWindow`] with strict Rule #8 `"not sure"` gating.
    pub fn evaluate_window(
        &mut self,
        exercise: ExerciseId,
        window: &BridgeWindow,
    ) -> Result<JudgingOutput> {
        let rep_count = self.counters.entry(exercise).or_default().rep_count();
        if window.is_not_sure() {
            return Ok(JudgingOutput {
                exercise,
                phase: MovementPhase::Unknown,
                phase_label: MovementPhase::Unknown.label(exercise).to_string(),
                rep_count,
                quality_score: None,
                reference_similarity: None,
                is_not_sure: true,
                not_sure_reasons: window.not_sure_reasons.clone(),
                joint_feedback: Vec::new(),
                embedding: None,
                inference_ms: 0.0,
            });
        }

        let (raw, inference_ms) = self.run_raw(window)?;
        let phase = decode_phase(&raw.phase_logits);
        let new_rep_count = self.counters.entry(exercise).or_default().update(phase);

        let quality_score = sigmoid(raw.quality_logit).clamp(0.0, 1.0);
        let reference_similarity = self
            .references
            .as_ref()
            .and_then(|lib| lib.similarity(exercise, &raw.embedding));

        let mut joint_feedback = Vec::new();
        for (idx, &logit) in raw.joint_fault_logits.iter().take(JOINT_FAULT_NAMES.len()).enumerate() {
            let prob = sigmoid(logit);
            if prob >= self.fault_threshold {
                let joint = JOINT_FAULT_NAMES[idx];
                joint_feedback.push(JointFeedback {
                    joint_name: joint.to_string(),
                    severity: prob,
                    message: format!("Possible form deviation around {}.", joint.replace('_', " ")),
                });
            }
        }
        joint_feedback.sort_by(|a, b| b.severity.total_cmp(&a.severity));

        Ok(JudgingOutput {
            exercise,
            phase,
            phase_label: phase.label(exercise).to_string(),
            rep_count: new_rep_count,
            quality_score: Some(quality_score),
            reference_similarity,
            is_not_sure: false,
            not_sure_reasons: Vec::new(),
            joint_feedback,
            embedding: Some(raw.embedding),
            inference_ms,
        })
    }
}

fn decode_phase(logits: &[f32]) -> MovementPhase {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().take(4).enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    match best_idx {
        0 => MovementPhase::Rest,
        1 => MovementPhase::Initiating,
        2 => MovementPhase::Peak,
        3 => MovementPhase::Returning,
        _ => MovementPhase::Unknown,
    }
}

fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    (denom > 1e-6).then_some((dot / denom).clamp(-1.0, 1.0))
}

fn exercise_key(ex: ExerciseId) -> &'static str {
    match ex {
        ExerciseId::Squat => "squat",
        ExerciseId::GluteBridge => "glute_bridge",
        ExerciseId::BirdDog => "bird_dog",
    }
}
