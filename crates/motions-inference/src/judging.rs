//! ONNX Runtime judging model runner (`movement_encoder.onnx`) with hybrid
//! reference-embedding matching (`ADR-010`) and strict Rule #8 `"not sure"` gating.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use motions_core::{
    BridgeWindow, ExerciseId, FaultOutputKind, JointFeedback, MovementPhase, NotSureReason,
    OutputSpec, PhaseLabelSet, SkeletonId,
};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use serde::{Deserialize, Serialize};

use crate::checksum::verify_sha256_file;

/// Core 12 body joints ordered identically to `SkeletonId::core_body_indices()`.
pub use motions_core::types::JOINT_FAULT_NAMES;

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

    pub fn similarity(&self, exercise_id: &str, embedding: &[f32]) -> Option<f32> {
        let ref_ex = self.exercises.get(exercise_id)?;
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

/// A named rubric fault prediction emitted when `fault_kind == RubricFaults`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedFaultScore {
    pub fault_id: String,
    pub probability: f32,
    pub flagged: bool,
}

/// Judging result emitted by [`OnnxJudgingBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgingOutput {
    #[serde(rename = "exercise")]
    pub exercise: String,
    pub phase: MovementPhase,
    pub phase_label: String,
    pub rep_count: u32,
    pub quality_score: Option<f32>,
    pub reference_similarity: Option<f32>,
    pub is_not_sure: bool,
    pub not_sure_reasons: Vec<NotSureReason>,
    pub joint_feedback: Vec<JointFeedback>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub named_faults: Vec<NamedFaultScore>,
    pub embedding: Option<Vec<f32>>,
    pub inference_ms: f32,
}

/// Raw tensors returned from a single ONNX encoder pass (useful for parity checks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawJudgingTensors {
    pub embedding: Vec<f32>,
    pub phase_logits: Vec<f32>,
    pub quality_logit: f32,
    pub fault_logits: Vec<f32>,
}

/// Live ONNX Runtime judging backend for `movement_encoder.onnx`.
pub struct OnnxJudgingBackend {
    session: Session,
    skeleton_id: SkeletonId,
    num_steps: usize,
    references: Option<ReferenceLibrary>,
    counters: BTreeMap<String, RepPhaseCounter>,
    phase_labels: BTreeMap<String, PhaseLabelSet>,
    output_spec: OutputSpec,
    fault_threshold: f32,
}

impl OnnxJudgingBackend {
    /// Loads a judging model with default (empty) custom phase labels.
    pub fn load(
        model_path: &Path,
        expected_sha256: Option<&str>,
        skeleton_id: SkeletonId,
        num_steps: usize,
        references_path: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_phase_labels(
            model_path,
            expected_sha256,
            skeleton_id,
            num_steps,
            references_path,
            BTreeMap::new(),
        )
    }

    /// Loads a judging model with optional per-exercise phase display labels
    /// (e.g. extracted from `manifest.exercises`) and the default output spec.
    pub fn load_with_phase_labels(
        model_path: &Path,
        expected_sha256: Option<&str>,
        skeleton_id: SkeletonId,
        num_steps: usize,
        references_path: Option<&Path>,
        phase_labels: BTreeMap<String, PhaseLabelSet>,
    ) -> Result<Self> {
        Self::load_with_spec(
            model_path,
            expected_sha256,
            skeleton_id,
            num_steps,
            references_path,
            phase_labels,
            OutputSpec::default(),
        )
    }

    /// Loads a judging model with an explicit self-describing [`OutputSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_spec(
        model_path: &Path,
        expected_sha256: Option<&str>,
        skeleton_id: SkeletonId,
        num_steps: usize,
        references_path: Option<&Path>,
        phase_labels: BTreeMap<String, PhaseLabelSet>,
        output_spec: OutputSpec,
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

        validate_input_metadata(&session)?;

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
            phase_labels,
            output_spec,
            fault_threshold: 0.55,
        })
    }

    /// Loads a judging backend directly from a bundle manifest, including
    /// `references.json`, per-exercise `phase_labels`, and `output_spec`.
    pub fn load_for_manifest(
        manifest_path: &Path,
        bundle_dir: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<Self> {
        let raw = fs::read_to_string(manifest_path)
            .with_context(|| format!("read bundle manifest: {}", manifest_path.display()))?;
        let manifest: motions_core::Manifest =
            serde_json::from_str(&raw).context("parse bundle manifest.json")?;
        manifest.validate().context("invalid bundle manifest")?;

        let phase_labels = manifest
            .exercises
            .iter()
            .filter_map(|ex| {
                ex.phase_labels
                    .clone()
                    .map(|labels| (ex.id.clone(), labels))
            })
            .collect();
        let refs_path = bundle_dir.join("references.json");

        Self::load_with_spec(
            &bundle_dir.join(&manifest.models.judging.path),
            expected_sha256,
            manifest.skeleton_id,
            manifest.window_config.num_steps,
            refs_path.exists().then_some(refs_path.as_path()),
            phase_labels,
            manifest.output_spec.clone().unwrap_or_default(),
        )
    }

    /// Returns the configured output spec.
    pub fn output_spec(&self) -> &OutputSpec {
        &self.output_spec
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

    /// Runs the ONNX forward pass and returns every configured output tensor
    /// keyed by its exact ONNX tensor name (used for `parity_probe.json`).
    pub fn run_raw_named(&mut self, window: &BridgeWindow) -> Result<BTreeMap<String, Vec<f32>>> {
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

        let mut named = BTreeMap::new();
        for name in [
            self.output_spec.embedding_output.clone(),
            self.output_spec.phase_output.clone(),
            self.output_spec.quality_output.clone(),
            self.output_spec.fault_output_name.clone(),
        ] {
            let Some(value) = outputs.get(&name) else {
                bail!("judging ONNX model is missing configured output tensor '{name}'");
            };
            let (_shape, data) = value
                .try_extract_tensor::<f32>()
                .with_context(|| format!("extract judging output tensor '{name}'"))?;
            named.insert(name, data.to_vec());
        }
        Ok(named)
    }

    /// Runs the raw ONNX forward pass on a [`BridgeWindow`] without applying `"not sure"` suppression.
    pub fn run_raw(&mut self, window: &BridgeWindow) -> Result<(RawJudgingTensors, f32)> {
        let start = Instant::now();
        let named = self.run_raw_named(window)?;
        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        let embedding = named
            .get(&self.output_spec.embedding_output)
            .cloned()
            .unwrap_or_default();
        let phase_logits = named
            .get(&self.output_spec.phase_output)
            .cloned()
            .unwrap_or_default();
        let quality_logit = named
            .get(&self.output_spec.quality_output)
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
        let fault_logits = named
            .get(&self.output_spec.fault_output_name)
            .cloned()
            .unwrap_or_default();
        Ok((
            RawJudgingTensors {
                embedding,
                phase_logits,
                quality_logit,
                fault_logits,
            },
            elapsed_ms,
        ))
    }

    /// Evaluates a [`BridgeWindow`] with strict Rule #8 `"not sure"` gating.
    pub fn evaluate_window(
        &mut self,
        exercise_id: &str,
        window: &BridgeWindow,
    ) -> Result<JudgingOutput> {
        let exercise = exercise_id.to_string();
        let rep_count = self.counters.entry(exercise.clone()).or_default().rep_count();
        if window.is_not_sure() {
            return Ok(JudgingOutput {
                exercise,
                phase: MovementPhase::Unknown,
                phase_label: phase_label_for(&self.phase_labels, exercise_id, MovementPhase::Unknown),
                rep_count,
                quality_score: None,
                reference_similarity: None,
                is_not_sure: true,
                not_sure_reasons: window.not_sure_reasons.clone(),
                joint_feedback: Vec::new(),
                named_faults: Vec::new(),
                embedding: None,
                inference_ms: 0.0,
            });
        }

        let (raw, inference_ms) = self.run_raw(window)?;
        let phase = decode_phase(&raw.phase_logits);
        let new_rep_count = self.counters.entry(exercise.clone()).or_default().update(phase);

        let quality_score = sigmoid(raw.quality_logit).clamp(0.0, 1.0);
        let reference_similarity = self
            .references
            .as_ref()
            .and_then(|lib| lib.similarity(exercise_id, &raw.embedding));

        let mut joint_feedback = Vec::new();
        let mut named_faults = Vec::new();
        match self.output_spec.fault_kind {
            FaultOutputKind::Joints => {
                for (idx, &logit) in raw.fault_logits.iter().enumerate() {
                    let Some(label) = self.output_spec.fault_labels.get(idx) else {
                        break;
                    };
                    let prob = sigmoid(logit);
                    if prob >= self.fault_threshold {
                        joint_feedback.push(JointFeedback {
                            joint_name: label.clone(),
                            severity: prob,
                            message: format!(
                                "Possible form deviation around {}.",
                                label.replace('_', " ")
                            ),
                        });
                    }
                }
                joint_feedback.sort_by(|a, b| b.severity.total_cmp(&a.severity));
            }
            FaultOutputKind::RubricFaults => {
                for (idx, &logit) in raw.fault_logits.iter().enumerate() {
                    let Some(fault_id) = self.output_spec.fault_labels.get(idx) else {
                        break;
                    };
                    let probability = sigmoid(logit);
                    named_faults.push(NamedFaultScore {
                        fault_id: fault_id.clone(),
                        probability,
                        flagged: probability >= self.fault_threshold,
                    });
                }
            }
        }

        Ok(JudgingOutput {
            exercise,
            phase,
            phase_label: phase_label_for(&self.phase_labels, exercise_id, phase),
            rep_count: new_rep_count,
            quality_score: Some(quality_score),
            reference_similarity,
            is_not_sure: false,
            not_sure_reasons: Vec::new(),
            joint_feedback,
            named_faults,
            embedding: Some(raw.embedding),
            inference_ms,
        })
    }
}

fn validate_input_metadata(session: &Session) -> Result<()> {
    for name in ["coords", "visibility", "torso_angle"] {
        let Some(input) = session.inputs().iter().find(|input| input.name() == name) else {
            bail!("judging ONNX model is missing required input tensor '{name}'");
        };
        let is_f32 = matches!(
            input.dtype(),
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                ..
            }
        );
        if !is_f32 {
            bail!("judging ONNX input tensor '{name}' must have element type f32");
        }
    }
    Ok(())
}

/// Resolves the display labels for `exercise_id`: explicit profile/manifest
/// override first, then exact starter-3 baseline labels, then generic defaults.
fn phase_labels_for(
    phase_labels: &BTreeMap<String, PhaseLabelSet>,
    exercise_id: &str,
) -> PhaseLabelSet {
    if let Some(labels) = phase_labels.get(exercise_id) {
        return labels.clone();
    }
    if let Some(starter) = parse_starter_exercise(exercise_id) {
        return PhaseLabelSet {
            rest: MovementPhase::Rest.label(starter).to_string(),
            initiating: MovementPhase::Initiating.label(starter).to_string(),
            peak: MovementPhase::Peak.label(starter).to_string(),
            returning: MovementPhase::Returning.label(starter).to_string(),
        };
    }
    PhaseLabelSet::default()
}

fn phase_label_for(
    phase_labels: &BTreeMap<String, PhaseLabelSet>,
    exercise_id: &str,
    phase: MovementPhase,
) -> String {
    if phase == MovementPhase::Unknown {
        return MovementPhase::Unknown.label(ExerciseId::Squat).to_string();
    }
    let labels = phase_labels_for(phase_labels, exercise_id);
    match phase {
        MovementPhase::Rest => labels.rest,
        MovementPhase::Initiating => labels.initiating,
        MovementPhase::Peak => labels.peak,
        MovementPhase::Returning => labels.returning,
        MovementPhase::Unknown => "Not sure".to_string(),
    }
}

fn parse_starter_exercise(exercise_id: &str) -> Option<ExerciseId> {
    match exercise_id.trim() {
        "squat" => Some(ExerciseId::Squat),
        "glute_bridge" => Some(ExerciseId::GluteBridge),
        "bird_dog" => Some(ExerciseId::BirdDog),
        _ => None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_labels_custom_default_and_starter_fallback() {
        let mut labels = BTreeMap::new();
        labels.insert(
            "front_lunge".to_string(),
            PhaseLabelSet {
                rest: "Ready stance".to_string(),
                initiating: "Stepping forward".to_string(),
                peak: "Lunge bottom".to_string(),
                returning: "Stepping back".to_string(),
            },
        );

        assert_eq!(
            phase_label_for(&labels, "front_lunge", MovementPhase::Peak),
            "Lunge bottom"
        );
        assert_eq!(
            phase_label_for(&labels, "front_lunge", MovementPhase::Rest),
            "Ready stance"
        );
        assert_eq!(
            phase_label_for(&labels, "plank_hold", MovementPhase::Initiating),
            PhaseLabelSet::default().initiating
        );
        assert_eq!(
            phase_label_for(&labels, "squat", MovementPhase::Rest),
            MovementPhase::Rest.label(ExerciseId::Squat)
        );
        assert_eq!(
            phase_label_for(&labels, "squat", MovementPhase::Peak),
            MovementPhase::Peak.label(ExerciseId::Squat)
        );
        assert_eq!(
            phase_label_for(&labels, "front_lunge", MovementPhase::Unknown),
            "Not sure"
        );
    }

    #[test]
    fn judging_output_keeps_exercise_json_key_as_string() {
        let mut lib = ReferenceLibrary {
            embedding_dim: 2,
            ..ReferenceLibrary::default()
        };
        lib.exercises.insert(
            "front_lunge".to_string(),
            ExerciseReference {
                centroid: vec![1.0, 0.0],
                phase_centroids: BTreeMap::new(),
            },
        );
        assert_eq!(lib.similarity("front_lunge", &[1.0, 0.0]), Some(1.0));
        assert_eq!(lib.similarity("squat", &[1.0, 0.0]), None);

        let out = JudgingOutput {
            exercise: "front_lunge".to_string(),
            phase: MovementPhase::Peak,
            phase_label: "Lunge bottom".to_string(),
            rep_count: 1,
            quality_score: None,
            reference_similarity: None,
            is_not_sure: false,
            not_sure_reasons: Vec::new(),
            joint_feedback: Vec::new(),
            named_faults: Vec::new(),
            embedding: None,
            inference_ms: 0.0,
        };
        let json = serde_json::to_value(&out).expect("serialize JudgingOutput");
        assert_eq!(json["exercise"], "front_lunge");
        assert!(json.get("named_faults").is_none());
    }
}
