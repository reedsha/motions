//! Shared persistent state, registered seeing models, and background job queue.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use motions_core::{
    AngleRuleEvaluator, BridgeBuffer, BridgeConfig, BridgeWindow, CoordinateSpace,
    DotTableFrame, EvaluationOutput, ExerciseId, RecordingRecord, SkeletonId, Split, SplitSummary,
    TrackerConfig, validate_person_splits,
};
use motions_inference::{OneStageFormat, OnnxJudgingBackend, sha256_file};
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, RwLock, broadcast};

/// Where the bytes referenced by a video entry live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageOrigin {
    /// The entry points at a user-owned external file; never move or delete it.
    #[default]
    ExternalReference,
    /// The entry points at this session's hardlink/copy of a catalog media blob.
    ManagedBlobLink,
}

/// Metadata for an imported local video (never uploaded anywhere).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoEntry {
    pub video_id: String,
    pub filename: String,
    pub local_path: String,
    pub person_id: String,
    pub exercise_id: String,
    pub split: Split,
    pub is_reference: bool,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration_ms: u64,
    pub dot_table_path: Option<String>,
    pub imported_at_ms: u64,
    #[serde(default)]
    pub dataset: Option<String>,
    #[serde(default)]
    pub licence: Option<String>,
    #[serde(default)]
    pub commercial_ok: Option<bool>,
    #[serde(default)]
    pub camera_view: Option<String>,
    /// True once rep-proposal has run on the current dot table (even if 0 reps were found).
    #[serde(default)]
    pub reps_proposed: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    #[serde(default)]
    pub storage_origin: StorageOrigin,
}

impl VideoEntry {
    /// Records media identity and ownership metadata for this entry.
    pub fn set_media_storage(&mut self, source_sha256: Option<String>, storage_origin: StorageOrigin) {
        self.source_sha256 = source_sha256;
        self.storage_origin = storage_origin;
    }
}

/// Metadata for a quick local video uploaded on the Testing page (isolated from training data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestingVideoEntry {
    pub video_id: String,
    pub filename: String,
    pub local_path: String,
    pub exercise_id: String,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration_ms: u64,
    pub dot_table_path: Option<String>,
    pub uploaded_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    #[serde(default)]
    pub storage_origin: StorageOrigin,
}

/// Who decides a rubric fault: deterministic Rust code or a vision LLM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FaultDecider {
    Code,
    Llm,
}

impl FaultDecider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Llm => "llm",
        }
    }
}

/// Per-fault answer: fault present (`yes`), absent (`no`), or cannot tell (`cant_tell`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Yes,
    No,
    CantTell,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yes => "yes",
            Self::No => "no",
            Self::CantTell => "cant_tell",
        }
    }
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lifecycle status of a label. Legacy labels without a status migrate to `Accepted`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LabelStatus {
    Proposed,
    #[default]
    Accepted,
    Disputed,
    Gold,
}

impl LabelStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Accepted => "accepted",
            Self::Disputed => "disputed",
            Self::Gold => "gold",
        }
    }

    pub fn from_query_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "proposed" => Some(Self::Proposed),
            "accepted" => Some(Self::Accepted),
            "disputed" => Some(Self::Disputed),
            "gold" => Some(Self::Gold),
            _ => None,
        }
    }
}

/// Provenance category of a label's current value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelSource {
    #[default]
    Human,
    Agent,
    DatasetExpert,
}

impl LabelSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
            Self::DatasetExpert => "dataset_expert",
        }
    }
}

fn default_fault_decider() -> FaultDecider {
    FaultDecider::Llm
}

fn default_fault_confidence() -> f32 {
    1.0
}

/// One resolved per-fault verdict (from code, consensus of LLM votes, or a human override).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaultVerdict {
    pub fault_id: String,
    /// Defaults to `llm` when omitted; `POST /api/labels` normalizes this from the rubric.
    #[serde(default = "default_fault_decider")]
    pub decided_by: FaultDecider,
    pub verdict: Verdict,
    /// Defaults to `1.0` when omitted (manual/human verdicts are treated as certain).
    #[serde(default = "default_fault_confidence")]
    pub confidence: f32,
    #[serde(default)]
    pub evidence_frame: Option<usize>,
    #[serde(default)]
    pub reason: String,
}

/// One individual agent/human submission kept for full label provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelSubmission {
    pub submission_id: String,
    pub actor: String,
    pub model: String,
    pub prompt_version: String,
    pub rubric_version: String,
    pub card_sha256: String,
    pub boundaries_ok: bool,
    pub overall: String,
    pub faults: Vec<FaultVerdict>,
    pub raw_response: Option<serde_json::Value>,
    #[serde(default)]
    pub contradictions: Vec<String>,
    pub submitted_at_ms: u64,
    #[serde(default)]
    pub notes: String,
}

/// Clinician-scored or agent-consensus rep clip label saved locally (format v2, backward compatible with v1).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RepLabel {
    pub label_id: String,
    pub video_id: String,
    pub person_id: String,
    pub exercise_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub quality: String, // "good" | "needs_work"
    pub fault_joints: Vec<String>,
    pub notes: String,
    pub created_at_ms: u64,
    #[serde(default)]
    pub rep_id: Option<String>,
    #[serde(default)]
    pub status: LabelStatus,
    #[serde(default)]
    pub source: LabelSource,
    #[serde(default)]
    pub rubric_version: Option<String>,
    #[serde(default)]
    pub card_sha256: Option<String>,
    #[serde(default)]
    pub fault_verdicts: Vec<FaultVerdict>,
    #[serde(default)]
    pub submissions: Vec<LabelSubmission>,
    /// Expert gold ground truth stored alongside agent `submissions` so calibration
    /// can compare consensus agent answers against expert annotations on the same rep.
    #[serde(default)]
    pub gold_reference: Option<GoldReference>,
    /// Exact actor who resolved a disputed label via `/api/labels/{id}/resolve` (e.g. `agent:mcp`, `clinician:1`, `ui`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_by: Option<String>,
    /// Last mutation timestamp in ms (updated on consensus submit, resolve, or gold import).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

/// One expert-annotated per-fault verdict inside a [`GoldReference`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldFaultVerdict {
    pub fault_id: String,
    pub verdict: Verdict,
    #[serde(default)]
    pub reason: Option<String>,
}

/// Expert ground-truth annotation for a rep (preserved even when agent votes arrive).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldReference {
    pub overall: String, // "good" | "needs_work"
    #[serde(default)]
    pub fault_verdicts: Vec<GoldFaultVerdict>,
    pub imported_at_ms: u64,
    #[serde(default)]
    pub notes: Option<String>,
}

/// Active time-limited claim on a labeling task card held by one `(actor, model)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskLease {
    pub rep_id: String,
    pub actor: String,
    pub model: String,
    pub leased_at_ms: u64,
    pub expires_at_ms: u64,
}

/// Verified, downloadable Apache-2.0 seeing model metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadableModel {
    pub model_id: String,
    pub name: String,
    pub architecture: String,
    pub skeleton_id: SkeletonId,
    pub output_format: OneStageFormat,
    pub licence: String,
    pub commercial_ok: bool,
    pub size_bytes: u64,
    pub url: String,
    pub sha256: String,
    pub input_size: Vec<usize>,
    pub description: String,
}

/// Returns the curated list of Apache-2.0 seeing models that can be downloaded locally.
pub fn downloadable_seeing_models() -> Vec<DownloadableModel> {
    vec![
        DownloadableModel {
            model_id: "movenet_lightning".to_string(),
            name: "MoveNet SinglePose Lightning (v4)".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            output_format: OneStageFormat::MoveNet17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            size_bytes: 9_413_268,
            url: "https://huggingface.co/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx"
                .to_string(),
            sha256: "1ad4f8d6c2f776a9967db3993c9ca740bc350104f9d37c151dc183fc29a464ad".to_string(),
            input_size: vec![1, 192, 192, 3],
            description: "Fastest, lightest seeing model (~9.4 MB). Best for quick testing and lower-power devices."
                .to_string(),
        },
        DownloadableModel {
            model_id: "movenet_thunder".to_string(),
            name: "MoveNet SinglePose Thunder (v4)".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            output_format: OneStageFormat::MoveNet17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            size_bytes: 25_067_197,
            url: "https://huggingface.co/Xenova/movenet-singlepose-thunder/resolve/main/onnx/model.onnx"
                .to_string(),
            sha256: "3dca9f6e5f8a64dc9935a5be06fd8bf81bf01e696c9c05c6f2a650e0a401b763".to_string(),
            input_size: vec![1, 256, 256, 3],
            description: "Higher-accuracy seeing model (~25.1 MB). Recommended for slower physiotherapy and Pilates reps."
                .to_string(),
        },
    ]
}

fn default_one_stage_format() -> OneStageFormat {
    OneStageFormat::SimpleKeypoints
}

/// Pose-model catalog entry with explicit licence status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub model_id: String,
    pub name: String,
    pub architecture: String, // "1-stage" | "2-stage"
    pub skeleton_id: SkeletonId,
    pub licence: String,
    pub commercial_ok: bool,
    pub status: String, // "catalog" | "registered"
    pub local_path: Option<String>,
    pub sha256: Option<String>,
    pub input_size: Vec<usize>,
    #[serde(default = "default_one_stage_format")]
    pub output_format: OneStageFormat,
    /// Optional source-keypoint-index map (`canonical joint name -> source index`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_map: Option<BTreeMap<String, usize>>,
    /// Optional number of source keypoints emitted by the pose model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_keypoint_count: Option<usize>,
    pub notes: String,
}

/// Metadata for the currently loaded ONNX judging bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadedBundleInfo {
    pub bundle_version: String,
    pub skeleton_id: SkeletonId,
    pub judging_model_path: String,
    pub pose_model_id: String,
    pub bundle_dir: String,
}

/// Locked-test evaluation metrics captured for one training run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingRunMetrics {
    pub phase_accuracy: f64,
    pub rep_count_mae: f64,
    pub quality_f1: f64,
    pub fault_f1: f64,
    /// `phase_accuracy + quality_f1 + fault_f1` — matches `train_and_eval.py` winner selection.
    pub combined_score: f64,
    /// Optional validation-split combined score stored alongside locked-test metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_combined_score: Option<f32>,
}

/// Promotion lifecycle state for one saved training run snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunPromotionStatus {
    /// Currently promoted to the live shipping `bundle/`.
    Promoted,
    /// Previously promoted, later replaced by another run.
    Superseded,
    /// Saved as archive because its locked-test score was lower than the current champion.
    KeptAsArchive,
}

impl RunPromotionStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Promoted => "promoted",
            Self::Superseded => "superseded",
            Self::KeptAsArchive => "kept_as_archive",
        }
    }
}

/// Accelerator kind/name provenance recorded for one training run (ADR-036 item 7).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunAcceleratorInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Persistent summary of one completed training + export snapshot under `<data_dir>/runs/<run_id>/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingRunEntry {
    pub run_id: String,
    pub created_at_ms: u64,
    pub epochs: u32,
    pub selected_model: String,
    pub metrics: TrainingRunMetrics,
    pub videos_total: usize,
    pub train_videos: usize,
    pub test_videos: usize,
    pub unique_people: usize,
    pub labels_used: usize,
    pub pose_model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    /// Directory containing this run's `artifacts/` and `bundle/` snapshot.
    pub run_dir: String,
    /// Self-contained exported bundle snapshot inside `run_dir/bundle`.
    pub bundle_dir: String,
    pub status: RunPromotionStatus,
    #[serde(default)]
    pub promotion_note: String,
    /// Training method name (`"builtin"` or a saved custom method).
    #[serde(default = "default_builtin_method")]
    pub method: String,
    /// SHA-256 of the frozen custom method snapshot, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_sha256: Option<String>,
    /// Method configuration JSON written to `method_config.json` for this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_config: Option<serde_json::Value>,
    /// True when the locked-test budget was deliberately overridden for this run.
    #[serde(default)]
    pub test_adaptive_reuse: bool,
    /// True when any contributing dot table came from research-only external landmarks.
    #[serde(default)]
    pub external_dots_only: bool,
    /// Latest cached validation-split metrics from `runs_evaluate(split="val")`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_val_metrics: Option<TrainingRunMetrics>,
    /// Per-tag locked-test metrics selected from the benchmark report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_per_tag: Option<serde_json::Value>,
    /// Device actually used for training (`"cuda"`, `"mps"`, `"cpu"`), read from benchmark report.
    #[serde(default)]
    pub device: Option<String>,
    /// Accelerator kind/name reported by server pre-flight for this run.
    #[serde(default)]
    pub accelerator: Option<RunAcceleratorInfo>,
    /// ADR-038 v2: session that owns this run. Additive/backward compatible:
    /// pre-ADR-038 `project_index.json` files omit this and load with the
    /// connected session backfilled in `AppState::new` (not forced to disk).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// ADR-038 v2: experiment line this run belongs to; defaults to the Main line.
    #[serde(default = "default_main_line_id")]
    pub line_id: String,
    /// ADR-038 v2: parent (base) run IDs this run was derived from.
    #[serde(default)]
    pub parent_run_ids: Vec<String>,
    /// ADR-038 v2: run strategy (`"from_scratch"` | `"fine_tune"` | `"continued_training"`).
    #[serde(default = "default_run_strategy")]
    pub strategy: String,
    /// ADR-038 v2: strategy configuration snapshot used for this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_config: Option<serde_json::Value>,
    /// ADR-038 v2: epochs inherited from parents when fine-tuning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited_epochs: Option<u32>,
    /// ADR-038 v2: ancestry summary across parent runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestry_summary: Option<serde_json::Value>,
    /// ADR-038 v2: estimated inference (deployment) cost for this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_cost: Option<serde_json::Value>,
}

impl Default for TrainingRunEntry {
    fn default() -> Self {
        Self {
            run_id: String::new(),
            created_at_ms: 0,
            epochs: 0,
            selected_model: String::new(),
            metrics: TrainingRunMetrics {
                phase_accuracy: 0.0,
                rep_count_mae: 0.0,
                quality_f1: 0.0,
                fault_f1: 0.0,
                combined_score: 0.0,
                val_combined_score: None,
            },
            videos_total: 0,
            train_videos: 0,
            test_videos: 0,
            unique_people: 0,
            labels_used: 0,
            pose_model_id: String::new(),
            git_commit: None,
            run_dir: String::new(),
            bundle_dir: String::new(),
            status: RunPromotionStatus::KeptAsArchive,
            promotion_note: String::new(),
            method: default_builtin_method(),
            method_sha256: None,
            method_config: None,
            test_adaptive_reuse: false,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: None,
            device: None,
            accelerator: None,
            session_id: None,
            line_id: default_main_line_id(),
            parent_run_ids: Vec::new(),
            strategy: default_run_strategy(),
            strategy_config: None,
            inherited_epochs: None,
            ancestry_summary: None,
            inference_cost: None,
        }
    }
}

/// Default experiment line for legacy run entries (ADR-038 v2).
pub fn default_main_line_id() -> String {
    "line_0001".to_string()
}

/// Default run strategy for legacy run entries (ADR-038 v2).
pub fn default_run_strategy() -> String {
    "from_scratch".to_string()
}

/// Default training method name for legacy run entries.
pub fn default_builtin_method() -> String {
    "builtin".to_string()
}

/// Outcome of comparing a newly trained challenger run against the current champion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotionDecision {
    pub promote: bool,
    pub note: String,
}

/// Decides whether a new training run should replace the live shipping `bundle/`.
///
/// Promotes when:
/// - `force_promote` is true, OR
/// - there is no existing live champion (or the live bundle is missing on disk), OR
/// - the challenger's locked-test `combined_score` beats or ties the champion's score.
pub fn decide_run_promotion(
    new_score: f64,
    champion: Option<&TrainingRunEntry>,
    live_bundle_exists: bool,
    force_promote: bool,
) -> PromotionDecision {
    match champion {
        None => PromotionDecision {
            promote: true,
            note: format!(
                "Promoted initial champion (locked-test score {new_score:.3})."
            ),
        },
        Some(_champ) if !live_bundle_exists => PromotionDecision {
            promote: true,
            note: format!(
                "Promoted to restore missing live bundle (locked-test score {new_score:.3})."
            ),
        },
        Some(champ) if force_promote => {
            let delta = new_score - champ.metrics.combined_score;
            PromotionDecision {
                promote: true,
                note: format!(
                    "Force-promoted over {} ({new_score:.3} vs {:.3}, delta {delta:+.3}).",
                    champ.run_id, champ.metrics.combined_score
                ),
            }
        }
        Some(champ) if new_score + 1e-9 >= champ.metrics.combined_score => {
            let delta = new_score - champ.metrics.combined_score;
            PromotionDecision {
                promote: true,
                note: format!(
                    "Promoted: beat/tied champion {} ({new_score:.3} vs {:.3}, delta {delta:+.3}).",
                    champ.run_id, champ.metrics.combined_score
                ),
            }
        }
        Some(champ) => {
            let delta = new_score - champ.metrics.combined_score;
            PromotionDecision {
                promote: false,
                note: format!(
                    "Kept as archive: score {new_score:.3} < champion {} ({:.3}, delta {delta:+.3}). Live bundle unchanged; promote manually if desired.",
                    champ.run_id, champ.metrics.combined_score
                ),
            }
        }
    }
}

/// Extracts the 1-based numeric suffix from a sequential `run_XXXX` ID.
pub fn parse_run_number(run_id: &str) -> Option<u32> {
    run_id.strip_prefix("run_")?.parse::<u32>().ok()
}

/// Allocates the next sequential `run_XXXX` ID not yet present in `existing` or `runs_dir`.
pub fn next_run_id(existing: &[TrainingRunEntry], runs_dir: &Path) -> String {
    let mut n = existing
        .iter()
        .filter_map(|r| parse_run_number(&r.run_id))
        .max()
        .unwrap_or(0)
        + 1;
    loop {
        let candidate = format!("run_{n:04}");
        let taken_in_index = existing.iter().any(|r| r.run_id == candidate);
        let taken_on_disk = runs_dir.join(&candidate).exists();
        if !taken_in_index && !taken_on_disk {
            return candidate;
        }
        n += 1;
    }
}

/// Session-owned live training artifacts directory (`<data_dir>/training/artifacts`).
pub fn session_training_artifacts_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("training").join("artifacts")
}

/// Session-owned live benchmark report path (`<data_dir>/training/artifacts/benchmark_report.json`).
pub fn session_benchmark_report_path(data_dir: &Path) -> PathBuf {
    session_training_artifacts_dir(data_dir).join("benchmark_report.json")
}

/// Fallback benchmark report from this session's latest promoted run snapshot.
fn latest_promoted_run_benchmark_report(index: &ProjectIndex, data_dir: &Path) -> Option<PathBuf> {
    let data_abs = fs::canonicalize(data_dir).ok()?;
    let active_run_id = index.active_run_id.as_deref();
    let chosen = index
        .runs
        .iter()
        .rev()
        .find(|r| {
            active_run_id == Some(r.run_id.as_str())
                && r.status == RunPromotionStatus::Promoted
        })
        .or_else(|| {
            index
                .runs
                .iter()
                .rev()
                .find(|r| r.status == RunPromotionStatus::Promoted)
        })?;
    let raw_run_dir = PathBuf::from(chosen.run_dir.trim());
    if raw_run_dir.as_os_str().is_empty() {
        return None;
    }
    let run_dir = if raw_run_dir.is_relative() {
        data_dir.join(raw_run_dir)
    } else {
        raw_run_dir
    };
    let report = run_dir.join("artifacts").join("benchmark_report.json");
    if !report.is_file() {
        return None;
    }
    let report_abs = fs::canonicalize(&report).ok()?;
    report_abs.starts_with(&data_abs).then_some(report)
}

/// Atomic copy via unique temp file + replace-existing rename, syncing contents first.
fn atomic_copy_file(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst
        .parent()
        .context("benchmark report destination has no parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create benchmark artifacts directory {}", parent.display()))?;
    let (tmp_path, tmp_file) =
        crate::sessions::create_unique_temp_file(parent, "benchmark_report")?;
    drop(tmp_file);
    if let Err(e) = fs::copy(src, &tmp_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "copy legacy benchmark report {} to {}",
                src.display(),
                tmp_path.display()
            )
        });
    }
    if let Err(e) = fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)
        .and_then(|file| file.sync_all())
    {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!("sync benchmark report temp {}", tmp_path.display())
        });
    }
    if let Err(e) = crate::sessions::atomic_replace_file(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "publish benchmark report {} -> {}",
                tmp_path.display(),
                dst.display()
            )
        });
    }
    Ok(())
}

/// Exact-byte comparison used to avoid rewriting unchanged snapshot files.
fn files_have_identical_bytes(a: &Path, b: &Path) -> bool {
    let (Ok(meta_a), Ok(meta_b)) = (fs::metadata(a), fs::metadata(b)) else {
        return false;
    };
    if meta_a.len() != meta_b.len() {
        return false;
    }
    match (sha256_file(a), sha256_file(b)) {
        (Ok(sha_a), Ok(sha_b)) => sha_a == sha_b,
        _ => false,
    }
}

/// Atomically installs `src` at `target` via a temporary path in the target
/// directory. Prefers a hard link to `src` to deduplicate frozen run snapshots,
/// falling back to a byte copy when hard linking is unsupported (for example
/// across filesystems).
///
/// This is safe only because `src` belongs to a frozen/verified run snapshot.
/// Writers must never mutate a synced destination in place, because it may share
/// an inode with the snapshot source; they must replace files atomically instead.
fn install_synced_file(src: &Path, tmp: &Path, target: &Path) -> Result<()> {
    if let Err(link_err) = fs::hard_link(src, tmp) {
        if tmp.exists() {
            let _ = fs::remove_file(tmp);
        }
        fs::copy(src, tmp).map_err(|copy_err| {
            anyhow::anyhow!(
                "link failed ({link_err}); copy {} -> {} also failed: {copy_err}",
                src.display(),
                tmp.display()
            )
        })?;
    }
    if let Err(e) = crate::sessions::atomic_replace_file(tmp, target) {
        let _ = fs::remove_file(tmp);
        return Err(e).with_context(|| {
            format!("rename {} -> {}", tmp.display(), target.display())
        });
    }
    Ok(())
}

/// Replaces the files in `dst` with a copy of every top-level file in `src`, using
/// temp-file renames per file so `dst` never contains half-written binaries.
/// Unchanged files are left untouched; new/replaced files are hard-linked to the
/// frozen snapshot when supported, falling back to copying.
///
/// Writers must never mutate a synced destination in place (they must replace it
/// atomically), because unchanged/new files may share an inode with `src`.
pub fn sync_dir_files(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_dir() {
        anyhow::bail!("source snapshot directory not found: {}", src.display());
    }
    fs::create_dir_all(dst)?;

    let mut src_names = std::collections::BTreeSet::new();
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().map(|s| s.to_os_string()) else {
            continue;
        };
        src_names.insert(name.clone());
        let target = dst.join(&name);
        if target.is_file() && files_have_identical_bytes(&path, &target) {
            continue;
        }
        let (tmp, tmp_file) =
            crate::sessions::create_unique_temp_file(dst, &format!(
                "sync_{}",
                name.to_string_lossy()
            ))?;
        drop(tmp_file);
        // Hard linking requires the temporary name not to exist.
        let _ = fs::remove_file(&tmp);
        install_synced_file(&path, &tmp, &target)?;
    }

    // Remove stale managed files left behind by a previous run (e.g. a different pose model).
    for entry in fs::read_dir(dst)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().map(|s| s.to_os_string()) else {
            continue;
        };
        if !src_names.contains(&name) {
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

/// Best-effort read-only short Git commit hash for `repo_root` (returns `None` outside Git).
pub fn detect_git_commit(repo_root: &Path) -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .current_dir(repo_root)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let hash = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if hash.is_empty() { None } else { Some(hash) }
}

/// Persistent workbench configuration editable on the dedicated Settings page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchSettings {
    pub bridge: BridgeConfig,
    pub tracker: TrackerConfig,
    pub default_train_epochs: u32,
    pub split_train_ratio: f32,
    pub split_val_ratio: f32,
    pub split_seed: u64,
    pub default_judging_engine: String, // "baseline" | "onnx"
    pub bundle_dir: String,
    /// Number of independent agent votes required before consensus accepts/disputes a label (1..=5).
    #[serde(default = "default_consensus_min_votes")]
    pub consensus_min_votes: u32,
    /// Time-to-live in seconds for a leased label task card (30..=3600).
    #[serde(default = "default_label_lease_secs")]
    pub label_lease_secs: u64,
    /// Require consensus votes to span >= consensus_min_votes distinct model strings.
    #[serde(default)]
    pub distinct_models_for_consensus: bool,
    /// Maximum locked-test evaluations allowed per frozen test set fingerprint (1..=1000).
    #[serde(default = "default_max_test_evals")]
    pub max_test_evals_per_lock: u32,
    /// Allow executing custom Python training methods on a loopback-only server bind.
    #[serde(default)]
    pub allow_custom_training_methods: bool,
}

pub fn default_consensus_min_votes() -> u32 {
    2
}

pub fn default_label_lease_secs() -> u64 {
    300
}

pub fn default_max_test_evals() -> u32 {
    10
}

impl Default for WorkbenchSettings {
    fn default() -> Self {
        Self {
            bridge: BridgeConfig::default(),
            tracker: TrackerConfig::default(),
            default_train_epochs: 12,
            split_train_ratio: 0.70,
            split_val_ratio: 0.15,
            split_seed: 42,
            default_judging_engine: "onnx".to_string(),
            bundle_dir: "bundle".to_string(),
            consensus_min_votes: default_consensus_min_votes(),
            label_lease_secs: default_label_lease_secs(),
            distinct_models_for_consensus: false,
            max_test_evals_per_lock: default_max_test_evals(),
            allow_custom_training_methods: false,
        }
    }
}

impl WorkbenchSettings {
    pub fn validate(&self) -> Result<()> {
        self.bridge
            .window
            .validate()
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        if !(500..=30_000).contains(&self.bridge.window.duration_ms) {
            anyhow::bail!("window duration_ms must be between 500 and 30000");
        }
        if !(5..=300).contains(&self.bridge.window.num_steps) {
            anyhow::bail!("window num_steps must be between 5 and 300");
        }
        if !(0.0..=1.0).contains(&self.bridge.min_keypoint_score) {
            anyhow::bail!("min_keypoint_score must be between 0.0 and 1.0");
        }
        if !(0.05..=1.0).contains(&self.bridge.min_core_visibility_fraction) {
            anyhow::bail!("min_core_visibility_fraction must be between 0.05 and 1.0");
        }
        if !(0.0..=0.25).contains(&self.bridge.edge_margin_ratio) {
            anyhow::bail!("edge_margin_ratio must be between 0.0 and 0.25");
        }
        if !(0.02..=1.57).contains(&self.bridge.max_camera_tilt_rad) {
            anyhow::bail!("max_camera_tilt_rad must be between 0.02 and 1.57");
        }
        if !self.bridge.scale_floor_px.is_finite() || self.bridge.scale_floor_px <= 0.0 {
            anyhow::bail!("scale_floor_px must be > 0");
        }
        if !self.bridge.min_scale_px.is_finite()
            || self.bridge.min_scale_px < self.bridge.scale_floor_px
        {
            anyhow::bail!("min_scale_px must be >= scale_floor_px");
        }
        if self.tracker.re_detect_interval < 1 {
            anyhow::bail!("tracker re_detect_interval must be >= 1");
        }
        if !(0.05..=1.0).contains(&self.tracker.min_detection_score) {
            anyhow::bail!("tracker min_detection_score must be between 0.05 and 1.0");
        }
        if !(0.0..=1.0).contains(&self.tracker.crop_pad_ratio) {
            anyhow::bail!("tracker crop_pad_ratio must be between 0.0 and 1.0");
        }
        if !(1..=200).contains(&self.default_train_epochs) {
            anyhow::bail!("default_train_epochs must be between 1 and 200");
        }
        if !self.split_train_ratio.is_finite()
            || !self.split_val_ratio.is_finite()
            || self.split_train_ratio < 0.0
            || self.split_val_ratio < 0.0
            || self.split_train_ratio + self.split_val_ratio > 1.0 + 1e-5
        {
            anyhow::bail!("split ratios must be >= 0 and sum to <= 1.0");
        }
        if self.default_judging_engine != "baseline" && self.default_judging_engine != "onnx" {
            anyhow::bail!("default_judging_engine must be 'baseline' or 'onnx'");
        }
        if self.bundle_dir.trim().is_empty() {
            anyhow::bail!("bundle_dir cannot be empty");
        }
        if !(1..=5).contains(&self.consensus_min_votes) {
            anyhow::bail!("consensus_min_votes must be between 1 and 5");
        }
        if !(30..=3600).contains(&self.label_lease_secs) {
            anyhow::bail!("label_lease_secs must be between 30 and 3600");
        }
        if !(1..=1000).contains(&self.max_test_evals_per_lock) {
            anyhow::bail!("max_test_evals_per_lock must be between 1 and 1000");
        }
        Ok(())
    }
}

/// On-disk local project index (`workbench_data/project_index.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectIndex {
    pub videos: Vec<VideoEntry>,
    /// Quick local clips uploaded in Testing; isolated from Training splits, labels, and training jobs.
    #[serde(default)]
    pub testing_videos: Vec<TestingVideoEntry>,
    pub labels: Vec<RepLabel>,
    pub models: Vec<ModelEntry>,
    pub active_pose_model_id: Option<String>,
    pub active_bundle_dir: String,
    pub benchmark_report_path: String,
    #[serde(default)]
    pub settings: WorkbenchSettings,
    /// When true, the test split is frozen (set on first training start or `/api/splits/lock`).
    #[serde(default)]
    pub test_split_locked: bool,
    /// Ordered history of completed training run snapshots (oldest first; API lists newest first).
    #[serde(default)]
    pub runs: Vec<TrainingRunEntry>,
    /// Currently promoted live `run_id`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<String>,
    /// Most recent mutation timestamp (epoch ms) per training pipeline step (`seeing_model`,
    /// `videos`, `dots`, `splits`, `reps`, `labels`) so subsequent runs know which steps changed
    /// since the latest completed training run.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub step_updated_at_ms: BTreeMap<String, u64>,
    /// Locked-test evaluation counts keyed by `test_lock_fingerprint`.
    #[serde(default)]
    pub test_eval_counts: BTreeMap<String, u32>,
}

impl ProjectIndex {
    pub fn default_with_paths(bundle_dir: &Path, benchmark_path: &Path) -> Self {
        let bundle_str = bundle_dir.display().to_string();
        let settings = WorkbenchSettings {
            bundle_dir: bundle_str.clone(),
            ..WorkbenchSettings::default()
        };
        Self {
            videos: Vec::new(),
            testing_videos: Vec::new(),
            labels: Vec::new(),
            models: Vec::new(),
            active_pose_model_id: None,
            active_bundle_dir: bundle_str,
            benchmark_report_path: benchmark_path.display().to_string(),
            settings,
            test_split_locked: false,
            runs: Vec::new(),
            active_run_id: None,
            step_updated_at_ms: BTreeMap::new(),
            test_eval_counts: BTreeMap::new(),
        }
    }

    /// Records a Training-pipeline step mutation timestamp for run-aware progress tracking.
    pub fn mark_step_updated(&mut self, step_id: &str) {
        self.step_updated_at_ms.insert(step_id.to_string(), now_ms());
    }

    pub fn load_or_create(path: &Path, bundle_dir: &Path, benchmark_path: &Path) -> Result<Self> {
        if path.exists() {
            let raw = fs::read_to_string(path)
                .with_context(|| format!("read project index: {}", path.display()))?;
            let index: ProjectIndex = serde_json::from_str(&raw)
                .with_context(|| format!("parse project index: {}", path.display()))?;
            Ok(index)
        } else {
            let index = Self::default_with_paths(bundle_dir, benchmark_path);
            index.save_atomic(path)?;
            Ok(index)
        }
    }

    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        // Shared-registry models are virtual/available entries discovered at
        // startup; never persist them into a session's on-disk index so an
        // otherwise-empty session stays empty after any mutation save.
        let mut persisted = self.clone();
        let data_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let shared_models_root =
            crate::sessions::shared_models_dir(&crate::sessions::resolve_catalog_root(data_dir));
        persisted.models.retain(|m| {
            !m.local_path
                .as_deref()
                .is_some_and(|p| crate::sessions::is_shared_registry_model_path(&shared_models_root, p))
        });
        let tmp = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(&persisted)?;
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn split_health(&self) -> SplitHealth {
        let records: Vec<RecordingRecord> = self
            .videos
            .iter()
            .map(|v| RecordingRecord {
                video_id: v.video_id.clone(),
                person_id: v.person_id.clone(),
                exercise_id: v.exercise_id.clone(),
                split: v.split,
            })
            .collect();
        match validate_person_splits(&records) {
            Ok(summary) => SplitHealth {
                ok: true,
                error: None,
                summary: Some(summary),
            },
            Err(err) => SplitHealth {
                ok: false,
                error: Some(err.to_string()),
                summary: None,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitHealth {
    pub ok: bool,
    pub error: Option<String>,
    pub summary: Option<SplitSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// Cooperative cancellation signal shared between `POST /api/jobs/{id}/cancel` and a worker task.
#[derive(Clone, Default)]
pub struct JobCancelHandle {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl JobCancelHandle {
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn trigger(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Resolves immediately if already cancelled, or awaits cancellation notification.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// Outcome of `AppState::cancel_job`.
pub enum CancelJobResult {
    Cancelled(JobRecord),
    AlreadyFinished(JobStatus),
    NotFound,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEvent {
    pub job_id: String,
    pub status: JobStatus,
    pub progress: f32,
    pub line: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub kind: String,
    pub status: JobStatus,
    pub progress: f32,
    pub logs: Vec<String>,
    pub created_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<serde_json::Value>,
}

/// RAII guard that releases an exclusive job scope and cancel handle when the background task finishes or panics.
pub struct JobScopeGuard {
    scope: String,
    job_id: String,
    cancel: JobCancelHandle,
    active_scopes: Arc<Mutex<BTreeMap<String, String>>>,
    job_cancels: Arc<Mutex<BTreeMap<String, JobCancelHandle>>>,
}

impl JobScopeGuard {
    pub fn cancel_handle(&self) -> JobCancelHandle {
        self.cancel.clone()
    }
}

impl Drop for JobScopeGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.active_scopes.lock()
            && map.get(&self.scope).is_some_and(|id| id == &self.job_id)
        {
            map.remove(&self.scope);
        }
        if let Ok(mut cancels) = self.job_cancels.lock() {
            cancels.remove(&self.job_id);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityEvent {
    pub ts_ms: u64,
    pub actor: String,
    pub method: String,
    pub path: String,
    #[serde(default)]
    pub query: Option<String>,
    pub status: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rep_id: Option<String>,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub is_read: bool,
}

/// Real-time events pushed to `/ws/activity` subscribers (excluding job logs on `job_tx`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LiveEvent {
    Activity { entry: ActivityEvent },
    Leases { leases: Vec<TaskLease> },
}

/// Maps a background job `kind` to the matching `pipeline/status` step ID.
pub fn job_kind_to_step_id(kind: &str) -> Option<&'static str> {
    match kind {
        "download_model" => Some("seeing_model"),
        "extract_dots" => Some("dots"),
        "reps" => Some("reps"),
        "autolabel" => Some("labels"),
        "train_benchmark" => Some("trained"),
        _ => None,
    }
}

/// Shared application state injected into every `axum` handler.
#[derive(Clone)]
pub struct AppState {
    pub repo_root: PathBuf,
    pub data_dir: PathBuf,
    pub ui_dir: PathBuf,
    pub bundle_dir: PathBuf,
    /// ADR-038 v2: catalog root owning the connected data dir (equals `data_dir` for root-connected dirs).
    pub catalog_root: PathBuf,
    /// ADR-038 v2: connected session id (auto-registered by `AppState::new`).
    pub session_id: String,
    /// ADR-038 v2: shared across-sessions models directory (`catalog_root/shared_models`).
    pub shared_models_dir: PathBuf,
    pub index_path: PathBuf,
    pub index: Arc<RwLock<ProjectIndex>>,
    pub jobs: Arc<RwLock<BTreeMap<String, JobRecord>>>,
    pub active_job_scopes: Arc<Mutex<BTreeMap<String, String>>>,
    pub job_cancels: Arc<Mutex<BTreeMap<String, JobCancelHandle>>>,
    pub label_leases: Arc<RwLock<BTreeMap<String, TaskLease>>>,
    pub job_tx: broadcast::Sender<JobEvent>,
    pub live_tx: broadcast::Sender<LiveEvent>,
    pub judging: Arc<Mutex<Option<OnnxJudgingBackend>>>,
    pub bundle_info: Arc<Mutex<Option<LoadedBundleInfo>>>,
    pub listen_addr: Arc<Mutex<Option<SocketAddr>>>,
    pub mcp_sessions: Arc<Mutex<BTreeSet<String>>>,
    pub shutdown_notify: Arc<tokio::sync::Notify>,
    /// True when the server is bound only to a loopback address.
    pub is_loopback_bind: bool,
}

impl AppState {
    pub fn new(repo_root: PathBuf, data_dir: PathBuf, ui_dir: PathBuf, bundle_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&data_dir)?;
        fs::create_dir_all(data_dir.join("videos"))?;
        fs::create_dir_all(data_dir.join("dots"))?;
        fs::create_dir_all(data_dir.join("testing_videos"))?;
        fs::create_dir_all(data_dir.join("testing_dots"))?;
        fs::create_dir_all(data_dir.join("models"))?;
        fs::create_dir_all(data_dir.join("runs"))?;

        let index_path = data_dir.join("project_index.json");
        let benchmark_path = session_benchmark_report_path(&data_dir);

        let mut index = ProjectIndex::load_or_create(&index_path, &bundle_dir, &benchmark_path)?;

        // Session-owned live benchmark artifacts: normalize legacy stored paths without
        // touching user files. The catalog-root session (pre-upgrade in-place
        // session_0001) owns the legacy shared report path and copies it once;
        // nested sessions only copy a report already inside their own data_dir.
        let catalog_root_for_data_dir = crate::sessions::resolve_catalog_root(&data_dir);
        let is_catalog_root_session = catalog_root_for_data_dir == data_dir;
        if index.benchmark_report_path.trim() != benchmark_path.display().to_string() {
            let stored_raw = index.benchmark_report_path.trim().to_string();
            let stored_path = PathBuf::from(&stored_raw);
            if !benchmark_path.is_file() {
                let mut source: Option<PathBuf> = None;
                if stored_path.is_file() {
                    let allowed = if is_catalog_root_session {
                        true
                    } else {
                        let stored_abs = fs::canonicalize(&stored_path).ok();
                        let data_abs = fs::canonicalize(&data_dir).ok();
                        matches!(
                            (stored_abs, data_abs),
                            (Some(stored_abs), Some(data_abs))
                                if stored_abs.starts_with(&data_abs)
                        )
                    };
                    if allowed {
                        source = Some(stored_path.clone());
                    }
                }
                if source.is_none() {
                    source = latest_promoted_run_benchmark_report(&index, &data_dir);
                }
                if let Some(src) = source {
                    let _ = atomic_copy_file(&src, &benchmark_path);
                }
            }
            index.benchmark_report_path = benchmark_path.display().to_string();
        }

        // ADR-038 v2: auto-register this connected dir in the session catalog
        // (fresh roots become `session_0001`) and derive the shared models dir.
        let (catalog_root, _catalog, session_id) =
            crate::sessions::ensure_catalog_for_connected_dir(&data_dir, None)
                .context("ensure session catalog for connected data dir")?;
        let shared_models_dir = crate::sessions::shared_models_dir(&catalog_root);
        fs::create_dir_all(crate::sessions::shared_model_blobs_dir(&shared_models_dir))
            .context("create shared seeing-model registry blobs dir")?;

        // Drop previously persisted shared-registry entries (old index pollution)
        // before merging fresh verified discovery results. Shared entries stay
        // in-memory/virtual and are stripped again on every index save.
        index.models.retain(|m| {
            !m.local_path
                .as_deref()
                .is_some_and(|p| crate::sessions::is_shared_registry_model_path(&shared_models_dir, p))
        });
        // Discover verified shared seeing-model binaries for this session. This only
        // makes models available: active_pose_model_id and the seeing_model step stay
        // untouched so a new session still starts at Step 1.
        for entry in crate::sessions::discover_shared_models(&shared_models_dir) {
            if !index.models.iter().any(|m| m.model_id == entry.model_id) {
                index.models.push(entry);
            }
        }

        // ADR-038 v2: ensure the Main experiment line exists, migrating the
        // pre-line run history (latest run becomes the Main line's pointer).
        let latest_run_id = index.runs.last().map(|r| r.run_id.clone());
        crate::lines::ensure_main_line(&data_dir, &session_id, latest_run_id.as_deref())
            .context("ensure Main experiment line")?;

        // ADR-038 v2: backfill legacy runs in memory with the connected session.
        // No forced disk rewrite: serde defaults handle `line_id`/`strategy`,
        // and the backfilled `session_id` is persisted on the next index save.
        for run in &mut index.runs {
            if run.session_id.is_none() {
                run.session_id = Some(session_id.clone());
            }
        }

        let (job_tx, _) = broadcast::channel(512);
        let (live_tx, _) = broadcast::channel(512);

        let state = Self {
            repo_root,
            data_dir,
            ui_dir,
            bundle_dir,
            catalog_root,
            session_id,
            shared_models_dir,
            index_path,
            index: Arc::new(RwLock::new(index)),
            jobs: Arc::new(RwLock::new(BTreeMap::new())),
            active_job_scopes: Arc::new(Mutex::new(BTreeMap::new())),
            job_cancels: Arc::new(Mutex::new(BTreeMap::new())),
            label_leases: Arc::new(RwLock::new(BTreeMap::new())),
            job_tx,
            live_tx,
            judging: Arc::new(Mutex::new(None)),
            bundle_info: Arc::new(Mutex::new(None)),
            listen_addr: Arc::new(Mutex::new(None)),
            mcp_sessions: Arc::new(Mutex::new(BTreeSet::new())),
            shutdown_notify: Arc::new(tokio::sync::Notify::new()),
            is_loopback_bind: true,
        };

        // Best-effort preload if a verified bundle already exists.
        let _ = state.try_load_bundle();
        Ok(state)
    }

    /// Records the actual bound socket address so in-process callers (such as Streamable HTTP `/mcp`)
    /// can address this server over loopback even on ephemeral ports or `0.0.0.0`.
    pub fn set_listen_addr(&self, addr: SocketAddr) {
        if let Ok(mut guard) = self.listen_addr.lock() {
            *guard = Some(addr);
        }
    }

    /// Returns a loopback base URL (`http://127.0.0.1:<port>` or `http://[::1]:<port>`) when known.
    pub fn loopback_base_url(&self) -> Option<String> {
        let addr = *self.listen_addr.lock().ok()?;
        let addr = addr?;
        let host = match addr.ip() {
            IpAddr::V4(v4) if v4.is_unspecified() => "127.0.0.1".to_string(),
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) if v6.is_unspecified() => "[::1]".to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        Some(format!("http://{host}:{}", addr.port()))
    }

    pub fn try_load_bundle(&self) -> Result<String> {
        self.load_bundle_from(&self.bundle_dir)
    }

    pub fn load_bundle_from(&self, dir: &Path) -> Result<String> {
        let resolved = if dir.is_relative() {
            self.repo_root.join(dir)
        } else {
            dir.to_path_buf()
        };
        let manifest_path = resolved.join("manifest.json");
        if !manifest_path.exists() {
            anyhow::bail!("manifest.json not found in {}", resolved.display());
        }
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest: motions_core::Manifest = serde_json::from_str(&raw)?;
        manifest.validate()?;

        let backend = OnnxJudgingBackend::load_for_manifest(
            &manifest_path,
            &resolved,
            Some(&manifest.models.judging.sha256),
        )?;

        let mut guard = self.judging.lock().expect("judging mutex");
        *guard = Some(backend);
        drop(guard);

        let mut info_guard = self.bundle_info.lock().expect("bundle_info mutex");
        *info_guard = Some(LoadedBundleInfo {
            bundle_version: manifest.bundle_version.clone(),
            skeleton_id: manifest.skeleton_id,
            judging_model_path: manifest.models.judging.path.clone(),
            pose_model_id: manifest.models.pose.path.clone(),
            bundle_dir: resolved.display().to_string(),
        });
        Ok(manifest.bundle_version)
    }

    pub fn resolve_bundle_dir(&self, dir_str: &str) -> PathBuf {
        let p = PathBuf::from(dir_str.trim());
        if p.is_relative() {
            self.repo_root.join(p)
        } else {
            p
        }
    }

    /// Session-owned live training artifacts directory (`<data_dir>/training/artifacts`).
    pub fn training_artifacts_dir(&self) -> PathBuf {
        session_training_artifacts_dir(&self.data_dir)
    }

    /// Session-owned live benchmark report path (`<data_dir>/training/artifacts/benchmark_report.json`).
    pub fn benchmark_report_path(&self) -> PathBuf {
        session_benchmark_report_path(&self.data_dir)
    }

    pub async fn create_job(&self, kind: &str) -> String {
        let mut jobs = self.jobs.write().await;
        let base = format!("job_{}_{}", kind, now_ms());
        let mut id = base.clone();
        let mut n = 1u32;
        while jobs.contains_key(&id) {
            id = format!("{base}_{n}");
            n += 1;
        }
        let rec = JobRecord {
            job_id: id.clone(),
            kind: kind.to_string(),
            status: JobStatus::Queued,
            progress: 0.0,
            logs: Vec::new(),
            created_at_ms: now_ms(),
            finished_at_ms: None,
            error: None,
            stats: None,
        };
        jobs.insert(id.clone(), rec);
        id
    }

    /// Creates a job only if no other active job holds `scope`.
    /// Returns `(job_id, guard)` where dropping `guard` releases the scope (even on panic),
    /// or `Err(active_job_id)` when another job in the same scope is still running.
    pub async fn try_create_exclusive_job(
        &self,
        kind: &str,
        scope: impl Into<String>,
    ) -> std::result::Result<(String, JobScopeGuard), String> {
        let scope = scope.into();
        {
            let map = self.active_job_scopes.lock().expect("active_job_scopes mutex");
            if let Some(existing_id) = map.get(&scope) {
                return Err(existing_id.clone());
            }
        }
        let job_id = self.create_job(kind).await;
        let conflict = {
            let mut map = self.active_job_scopes.lock().expect("active_job_scopes mutex");
            if let Some(existing_id) = map.get(&scope) {
                Some(existing_id.clone())
            } else {
                map.insert(scope.clone(), job_id.clone());
                None
            }
        };
        if let Some(existing_id) = conflict {
            self.jobs.write().await.remove(&job_id);
            return Err(existing_id);
        }
        let cancel = JobCancelHandle::default();
        {
            let mut cancels = self.job_cancels.lock().expect("job_cancels mutex");
            cancels.insert(job_id.clone(), cancel.clone());
        }
        let _ = self.job_tx.send(JobEvent {
            job_id: job_id.clone(),
            status: JobStatus::Queued,
            progress: 0.0,
            line: format!("Job queued ({kind})."),
            timestamp_ms: now_ms(),
        });
        Ok((
            job_id.clone(),
            JobScopeGuard {
                scope,
                job_id,
                cancel,
                active_scopes: Arc::clone(&self.active_job_scopes),
                job_cancels: Arc::clone(&self.job_cancels),
            },
        ))
    }

    pub fn emit_activity(&self, entry: ActivityEvent) {
        let _ = self.live_tx.send(LiveEvent::Activity { entry });
    }

    pub async fn active_leases_snapshot(&self) -> Vec<TaskLease> {
        let now = now_ms();
        let mut leases = self.label_leases.write().await;
        leases.retain(|_, l| l.expires_at_ms > now);
        leases.values().cloned().collect()
    }

    pub async fn emit_leases_snapshot(&self) {
        let leases = self.active_leases_snapshot().await;
        let _ = self.live_tx.send(LiveEvent::Leases { leases });
    }

    pub fn active_job_count(&self) -> usize {
        self.active_job_scopes
            .lock()
            .map(|m| m.len())
            .unwrap_or(0)
    }

    pub async fn cancel_job(&self, job_id: &str) -> CancelJobResult {
        let cancel_handle = {
            let cancels = self.job_cancels.lock().expect("job_cancels mutex");
            cancels.get(job_id).cloned()
        };
        let (result, event) = {
            let mut jobs = self.jobs.write().await;
            let Some(job) = jobs.get_mut(job_id) else {
                return CancelJobResult::NotFound;
            };
            if job.status.is_terminal() {
                return CancelJobResult::AlreadyFinished(job.status.clone());
            }
            job.status = JobStatus::Cancelled;
            job.finished_at_ms = Some(now_ms());
            job.error = Some("Cancelled by request".to_string());
            let line = "Job cancellation requested.".to_string();
            job.logs.push(line.clone());
            let evt = JobEvent {
                job_id: job_id.to_string(),
                status: JobStatus::Cancelled,
                progress: job.progress,
                line,
                timestamp_ms: now_ms(),
            };
            (CancelJobResult::Cancelled(job.clone()), evt)
        };
        if let Some(handle) = cancel_handle {
            handle.trigger();
        }
        let _ = self.job_tx.send(event);
        result
    }

    pub async fn set_job_stats(&self, job_id: &str, stats: serde_json::Value) {
        if let Some(job) = self.jobs.write().await.get_mut(job_id) {
            job.stats = Some(stats);
        }
    }

    pub async fn push_job_log(&self, job_id: &str, status: JobStatus, progress: f32, line: String) {
        let mut effective_status = status.clone();
        if let Some(job) = self.jobs.write().await.get_mut(job_id) {
            if job.status == JobStatus::Cancelled {
                // Never overwrite a Cancelled job back to Running/Succeeded/Failed.
                job.logs.push(line.clone());
                effective_status = JobStatus::Cancelled;
            } else {
                job.status = status.clone();
                job.progress = progress.clamp(0.0, 1.0);
                job.logs.push(line.clone());
                if status.is_terminal() {
                    job.finished_at_ms = Some(now_ms());
                }
            }
        }
        let _ = self.job_tx.send(JobEvent {
            job_id: job_id.to_string(),
            status: effective_status,
            progress: progress.clamp(0.0, 1.0),
            line,
            timestamp_ms: now_ms(),
        });
    }

    pub async fn fail_job(&self, job_id: &str, err: String) {
        let already_cancelled = {
            let mut jobs = self.jobs.write().await;
            match jobs.get_mut(job_id) {
                Some(job) if job.status == JobStatus::Cancelled => true,
                Some(job) => {
                    job.error = Some(err.clone());
                    false
                }
                None => false,
            }
        };
        if already_cancelled {
            return;
        }
        self.push_job_log(job_id, JobStatus::Failed, 1.0, format!("ERROR: {err}"))
            .await;
    }

    pub fn register_local_model_sha(path: &Path) -> Result<String> {
        sha256_file(path)
    }
}

/// Live session state kept per WebSocket connection for `/ws/live`.
pub struct LiveSession {
    pub exercise_id: String,
    pub engine: String,
    pub buffer: BridgeBuffer,
    /// Angle-rules evaluator for the starter 3 exercises (absent for custom exercises).
    pub baseline: Option<AngleRuleEvaluator>,
    /// Recent raw frames retained for rolling-window rubric code-fault evaluation.
    pub recent_frames: Vec<DotTableFrame>,
    pub width: u32,
    pub height: u32,
    pub skeleton_id: SkeletonId,
    pub bridge_config: BridgeConfig,
    max_retention_ms: u64,
}

fn starter_exercise_id(exercise_id: &str) -> Option<ExerciseId> {
    match exercise_id.trim() {
        "squat" => Some(ExerciseId::Squat),
        "glute_bridge" => Some(ExerciseId::GluteBridge),
        "bird_dog" => Some(ExerciseId::BirdDog),
        _ => None,
    }
}

impl LiveSession {
    pub fn new(
        exercise_id: String,
        engine: String,
        width: u32,
        height: u32,
        skeleton: SkeletonId,
        bridge_config: BridgeConfig,
    ) -> Self {
        let baseline = starter_exercise_id(&exercise_id).map(AngleRuleEvaluator::new);
        let max_retention_ms = bridge_config
            .window
            .duration_ms
            .saturating_add(bridge_config.max_interp_gap_ms.saturating_mul(2));
        Self {
            exercise_id,
            engine: engine.trim().to_ascii_lowercase(),
            buffer: BridgeBuffer::new(
                width,
                height,
                skeleton,
                CoordinateSpace::Pixels,
                bridge_config.clone(),
            ),
            baseline,
            recent_frames: Vec::new(),
            width,
            height,
            skeleton_id: skeleton,
            bridge_config,
            max_retention_ms,
        }
    }

    /// Pushes one frame into both the bridge buffer and the rolling raw-frame cache.
    pub fn push_frame(&mut self, frame: DotTableFrame) {
        let latest_ts = frame.timestamp_ms;
        self.buffer.push(frame.clone());
        self.recent_frames.push(frame);
        let cutoff = latest_ts.saturating_sub(self.max_retention_ms);
        if let Some(first_keep) = self
            .recent_frames
            .iter()
            .position(|f| f.timestamp_ms >= cutoff)
        {
            if first_keep > 0 {
                self.recent_frames.drain(0..first_keep);
            }
        } else {
            self.recent_frames.clear();
        }
    }

    pub fn build_window(&self, camera_roll_rad: Option<f32>) -> Option<BridgeWindow> {
        self.buffer.build_latest(camera_roll_rad)
    }

    /// Evaluates the rolling window with Angle Rules when this session is a starter exercise.
    pub fn evaluate(&mut self, window: &BridgeWindow) -> Option<EvaluationOutput> {
        self.baseline.as_mut().map(|eval| eval.evaluate_window(window))
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_entry_without_dataset_fields_still_loads() {
        let legacy = serde_json::json!({
            "video_id": "vid_1",
            "filename": "clip.mp4",
            "local_path": "/tmp/clip.mp4",
            "person_id": "p1",
            "exercise_id": "squat",
            "split": "train",
            "is_reference": false,
            "width": 640,
            "height": 480,
            "fps": 30.0,
            "duration_ms": 2000,
            "dot_table_path": null,
            "imported_at_ms": 12345
        });
        let entry: VideoEntry = serde_json::from_value(legacy).expect("legacy video entry loads");
        assert_eq!(entry.video_id, "vid_1");
        assert_eq!(entry.dataset, None);
        assert_eq!(entry.licence, None);
        assert_eq!(entry.commercial_ok, None);
        assert_eq!(entry.camera_view, None);

        let index = serde_json::json!({
            "videos": [serde_json::to_value(&entry).unwrap()],
            "labels": [],
            "models": [],
            "active_pose_model_id": null,
            "active_bundle_dir": "bundle",
            "benchmark_report_path": "benchmark.json"
        });
        let project: ProjectIndex =
            serde_json::from_value(index).expect("project index without new fields loads");
        assert!(project.settings.validate().is_ok());
        assert!(!project.test_split_locked);
    }

    #[test]
    fn default_settings_pass_validate() {
        assert!(WorkbenchSettings::default().validate().is_ok());
    }

    #[tokio::test]
    async fn exclusive_job_scope_blocks_overlap_and_releases_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "motions_scope_guard_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let state = AppState::new(dir.clone(), dir.join("data"), dir.join("ui"), dir.join("bundle"))
            .expect("create state");
        let (job1, guard1) = state
            .try_create_exclusive_job("train_benchmark", "train_benchmark")
            .await
            .expect("first job acquires scope");
        let err = state
            .try_create_exclusive_job("train_benchmark", "train_benchmark")
            .await
            .err()
            .expect("overlapping job must be rejected");
        assert_eq!(err, job1);
        drop(guard1);
        let (_job2, _guard2) = state
            .try_create_exclusive_job("train_benchmark", "train_benchmark")
            .await
            .expect("scope released after guard drop");
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancel_job_marks_cancelled_triggers_handle_and_blocks_overwrite() {
        let dir = std::env::temp_dir().join(format!(
            "motions_cancel_job_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let state = AppState::new(dir.clone(), dir.join("data"), dir.join("ui"), dir.join("bundle"))
            .expect("create state");
        let (job_id, guard) = state
            .try_create_exclusive_job("extract_dots", "extract_dots")
            .await
            .expect("acquire exclusive job");
        let handle = guard.cancel_handle();
        assert!(!handle.is_cancelled());
        assert_eq!(state.active_job_count(), 1);

        match state.cancel_job(&job_id).await {
            CancelJobResult::Cancelled(rec) => {
                assert_eq!(rec.status, JobStatus::Cancelled);
                assert!(rec.finished_at_ms.is_some());
            }
            _ => panic!("expected Cancelled outcome"),
        }
        assert!(handle.is_cancelled());

        // Late logs or fail_job must not flip Cancelled back to Running/Succeeded/Failed.
        state
            .push_job_log(&job_id, JobStatus::Succeeded, 1.0, "late finish".into())
            .await;
        state.fail_job(&job_id, "late err".into()).await;
        let rec = state.jobs.read().await.get(&job_id).cloned().unwrap();
        assert_eq!(rec.status, JobStatus::Cancelled);

        assert!(matches!(
            state.cancel_job(&job_id).await,
            CancelJobResult::AlreadyFinished(JobStatus::Cancelled)
        ));
        drop(guard);
        assert_eq!(state.active_job_count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_rep_label_and_settings_deserialize_with_v2_defaults() {
        let legacy = serde_json::json!({
            "label_id": "lbl_legacy_1",
            "video_id": "vid_1",
            "person_id": "p1",
            "exercise_id": "squat",
            "start_ms": 100,
            "end_ms": 1600,
            "quality": "needs_work",
            "fault_joints": ["left_knee"],
            "notes": "legacy note",
            "created_at_ms": 12345
        });
        let label: RepLabel = serde_json::from_value(legacy).expect("legacy label loads");
        assert_eq!(label.status, LabelStatus::Accepted);
        assert_eq!(label.source, LabelSource::Human);
        assert_eq!(label.rep_id, None);
        assert_eq!(label.rubric_version, None);
        assert_eq!(label.card_sha256, None);
        assert!(label.fault_verdicts.is_empty());
        assert!(label.submissions.is_empty());
        assert!(label.gold_reference.is_none());
        assert_eq!(label.quality, "needs_work");
        assert_eq!(label.fault_joints, vec!["left_knee"]);

        // Settings saved before v2 lack consensus_min_votes and label_lease_secs.
        let old_settings = serde_json::to_value(WorkbenchSettings {
            consensus_min_votes: 0, // overwritten below via raw JSON removal
            label_lease_secs: 0,
            ..WorkbenchSettings::default()
        })
        .unwrap();
        let mut old_map = old_settings.as_object().unwrap().clone();
        old_map.remove("consensus_min_votes");
        old_map.remove("label_lease_secs");
        let parsed: WorkbenchSettings =
            serde_json::from_value(serde_json::Value::Object(old_map)).expect("old settings load");
        assert_eq!(parsed.consensus_min_votes, 2);
        assert_eq!(parsed.label_lease_secs, 300);
        assert!(parsed.validate().is_ok());

        let mut bad = parsed.clone();
        bad.consensus_min_votes = 0;
        assert!(bad.validate().is_err());
        bad.consensus_min_votes = 6;
        assert!(bad.validate().is_err());
        bad.consensus_min_votes = 2;
        bad.label_lease_secs = 10;
        assert!(bad.validate().is_err());
        bad.label_lease_secs = 3601;
        assert!(bad.validate().is_err());
        bad.label_lease_secs = 30;
        assert!(bad.validate().is_ok());
        bad.label_lease_secs = 3600;
        bad.consensus_min_votes = 5;
        assert!(bad.validate().is_ok());
    }

    #[test]
    fn decide_run_promotion_implements_champion_challenger_rules() {
        let champ = TrainingRunEntry {
            run_id: "run_0001".to_string(),
            created_at_ms: 1000,
            epochs: 12,
            selected_model: "baseline_2_supervised_tcn".to_string(),
            metrics: TrainingRunMetrics {
                phase_accuracy: 0.80,
                rep_count_mae: 0.25,
                quality_f1: 0.70,
                fault_f1: 0.50,
                combined_score: 2.00,
                val_combined_score: None,
            },
            videos_total: 20,
            train_videos: 15,
            test_videos: 5,
            unique_people: 6,
            labels_used: 40,
            pose_model_id: "movenet_lightning".to_string(),
            git_commit: Some("abc1234".to_string()),
            run_dir: "/tmp/runs/run_0001".to_string(),
            bundle_dir: "/tmp/runs/run_0001/bundle".to_string(),
            status: RunPromotionStatus::Promoted,
            promotion_note: String::new(),
            method: default_builtin_method(),
            method_sha256: None,
            method_config: None,
            test_adaptive_reuse: false,
            external_dots_only: false,
            last_val_metrics: None,
            selected_per_tag: None,
            device: None,
            accelerator: None,
            session_id: None,
            line_id: default_main_line_id(),
            parent_run_ids: Vec::new(),
            strategy: default_run_strategy(),
            strategy_config: None,
            inherited_epochs: None,
            ancestry_summary: None,
            inference_cost: None,
        };

        // First run always promotes.
        let d0 = decide_run_promotion(1.50, None, false, false);
        assert!(d0.promote);

        // Beat champion promotes.
        let d_beat = decide_run_promotion(2.15, Some(&champ), true, false);
        assert!(d_beat.promote);

        // Exact tie promotes.
        let d_tie = decide_run_promotion(2.00, Some(&champ), true, false);
        assert!(d_tie.promote);

        // Worse score stays archived unless forced.
        let d_worse = decide_run_promotion(1.85, Some(&champ), true, false);
        assert!(!d_worse.promote);
        assert!(d_worse.note.contains("archive"));

        // Force promote overrides lower score.
        let d_force = decide_run_promotion(1.85, Some(&champ), true, true);
        assert!(d_force.promote);
        assert!(d_force.note.contains("Force-promoted"));

        // Missing live bundle promotes to restore live Testing.
        let d_missing = decide_run_promotion(1.50, Some(&champ), false, false);
        assert!(d_missing.promote);
    }

    #[test]
    fn training_run_entry_device_provenance_serde_backcompat() {
        // Legacy run JSON saved before ADR-036 lacks `device` and `accelerator`.
        let legacy = serde_json::json!({
            "run_id": "run_0001",
            "created_at_ms": 1000,
            "epochs": 12,
            "selected_model": "baseline_2_supervised_tcn",
            "metrics": {
                "phase_accuracy": 0.8,
                "rep_count_mae": 0.2,
                "quality_f1": 0.7,
                "fault_f1": 0.5,
                "combined_score": 2.0
            },
            "videos_total": 2,
            "train_videos": 1,
            "test_videos": 1,
            "unique_people": 2,
            "labels_used": 2,
            "pose_model_id": "movenet_lightning",
            "run_dir": "/tmp/runs/run_0001",
            "bundle_dir": "/tmp/runs/run_0001/bundle",
            "status": "promoted"
        });
        let parsed: TrainingRunEntry =
            serde_json::from_value(legacy).expect("legacy run without device fields loads");
        assert_eq!(parsed.device, None);
        assert_eq!(parsed.accelerator, None);

        // New fields round-trip.
        let mut run = parsed.clone();
        run.device = Some("cuda".to_string());
        run.accelerator = Some(RunAcceleratorInfo {
            kind: Some("cuda".to_string()),
            name: Some("NVIDIA GeForce RTX 4070".to_string()),
        });
        let value = serde_json::to_value(&run).expect("serialize run");
        assert_eq!(value["device"], serde_json::json!("cuda"));
        assert_eq!(value["accelerator"]["kind"], serde_json::json!("cuda"));
        assert_eq!(
            value["accelerator"]["name"],
            serde_json::json!("NVIDIA GeForce RTX 4070")
        );
        let roundtrip: TrainingRunEntry = serde_json::from_value(value).expect("roundtrip run");
        assert_eq!(roundtrip, run);
    }

    #[test]
    fn sync_dir_files_skips_unchanged_and_reuses_hard_links() {
        let dir = std::env::temp_dir().join(format!(
            "motions_run_sync_hardlink_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src_bundle");
        let dst = dir.join("live_bundle");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(src.join("manifest.json"), b"same_manifest").unwrap();
        fs::write(src.join("model.onnx"), b"model_bytes").unwrap();
        // Independent destination copy with identical bytes: must be left untouched.
        fs::write(dst.join("manifest.json"), b"same_manifest").unwrap();
        let before = fs::metadata(dst.join("manifest.json")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));

        sync_dir_files(&src, &dst).expect("sync dir files");
        assert_eq!(fs::read(dst.join("manifest.json")).unwrap(), b"same_manifest");
        assert_eq!(fs::read(dst.join("model.onnx")).unwrap(), b"model_bytes");

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let after = fs::metadata(dst.join("manifest.json")).unwrap();
            assert_eq!(after.ino(), before.ino(), "unchanged dest must not be replaced");
            assert_eq!(after.mtime(), before.mtime(), "unchanged mtime preserved");
            assert_eq!(after.mtime_nsec(), before.mtime_nsec());
            let src_ino = fs::metadata(src.join("model.onnx")).unwrap().ino();
            let dst_ino = fs::metadata(dst.join("model.onnx")).unwrap().ino();
            assert_eq!(dst_ino, src_ino, "new file should reuse source inode");
        }

        // Replaced content is written atomically and linked to the new source inode.
        fs::write(src.join("manifest.json"), b"changed_manifest").unwrap();
        sync_dir_files(&src, &dst).expect("sync changed file");
        assert_eq!(fs::read(dst.join("manifest.json")).unwrap(), b"changed_manifest");
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                fs::metadata(dst.join("manifest.json")).unwrap().ino(),
                fs::metadata(src.join("manifest.json")).unwrap().ino()
            );
        }

        // Stale unmanaged files are still removed and no temp files linger.
        fs::write(dst.join("stale_pose.onnx"), b"stale").unwrap();
        sync_dir_files(&src, &dst).expect("sync removes stale");
        assert!(!dst.join("stale_pose.onnx").exists());
        let leftovers: Vec<String> = fs::read_dir(&dst)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp") || n.contains("sync_tmp"))
            .collect();
        assert!(leftovers.is_empty(), "no temp leftovers: {leftovers:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_synced_file_falls_back_to_copy_when_hard_link_fails() {
        let dir = std::env::temp_dir().join(format!(
            "motions_run_sync_fallback_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src = dir.join("source.bin");
        let target = dir.join("target.bin");
        let tmp = dir.join("occupied.tmp");
        fs::write(&src, b"new bytes").unwrap();
        fs::write(&target, b"old bytes").unwrap();
        // Occupy the temp path so hard_link fails with AlreadyExists, exercising fallback.
        fs::write(&tmp, b"occupied").unwrap();

        install_synced_file(&src, &tmp, &target).expect("fallback install succeeds");
        assert_eq!(fs::read(&target).unwrap(), b"new bytes");
        assert!(!tmp.exists(), "temp path cleaned up");
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_ne!(
                fs::metadata(&src).unwrap().ino(),
                fs::metadata(&target).unwrap().ino(),
                "fallback copy must use a separate inode"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn next_run_id_and_sync_dir_files_work_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "motions_run_sync_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let runs_dir = dir.join("runs");
        fs::create_dir_all(&runs_dir).unwrap();

        assert_eq!(next_run_id(&[], &runs_dir), "run_0001");
        fs::create_dir_all(runs_dir.join("run_0001")).unwrap();
        assert_eq!(next_run_id(&[], &runs_dir), "run_0002");

        let src = dir.join("src_bundle");
        let dst = dir.join("live_bundle");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(dst.join("stale_pose.onnx"), b"old").unwrap();
        fs::write(dst.join("manifest.json"), b"old_manifest").unwrap();
        fs::write(src.join("manifest.json"), b"new_manifest").unwrap();
        fs::write(src.join("movement_encoder.onnx"), b"new_model").unwrap();

        sync_dir_files(&src, &dst).expect("sync dir files");
        assert_eq!(fs::read(dst.join("manifest.json")).unwrap(), b"new_manifest");
        assert_eq!(fs::read(dst.join("movement_encoder.onnx")).unwrap(), b"new_model");
        assert!(!dst.join("stale_pose.onnx").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_run_number_and_legacy_step_timestamps_work() {
        assert_eq!(parse_run_number("run_0001"), Some(1));
        assert_eq!(parse_run_number("run_0012"), Some(12));
        assert_eq!(parse_run_number("custom"), None);
        assert_eq!(parse_run_number(""), None);

        let legacy_idx: ProjectIndex = serde_json::from_value(serde_json::json!({
            "videos": [],
            "labels": [],
            "models": [],
            "active_pose_model_id": null,
            "active_bundle_dir": "bundle",
            "benchmark_report_path": "benchmark.json"
        }))
        .expect("legacy project index deserializes");
        assert!(legacy_idx.step_updated_at_ms.is_empty());

        let legacy_label: RepLabel = serde_json::from_value(serde_json::json!({
            "label_id": "lbl_1",
            "video_id": "v1",
            "person_id": "p1",
            "exercise_id": "squat",
            "start_ms": 0,
            "end_ms": 1000,
            "quality": "good",
            "fault_joints": [],
            "notes": "",
            "created_at_ms": 42
        }))
        .expect("legacy label deserializes");
        assert_eq!(legacy_label.updated_at_ms, None);
    }

    #[tokio::test]
    async fn root_session_migrates_legacy_shared_benchmark_report_but_nested_session_does_not() {
        let base = std::env::temp_dir().join(format!(
            "motions_benchmark_migration_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let legacy_dir = repo.join("training").join("artifacts");
        fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_report = legacy_dir.join("benchmark_report.json");
        fs::write(&legacy_report, r#"{"report":"legacy_root"}"#).unwrap();

        // Pre-upgrade root session: old index path points outside data_dir to the
        // legacy shared repo report. It must be copied once, atomically, and the
        // original file stays untouched.
        let root_data = base.join("root_data");
        fs::create_dir_all(&root_data).unwrap();
        let legacy_index =
            ProjectIndex::default_with_paths(&root_data.join("bundle"), &legacy_report);
        legacy_index
            .save_atomic(&root_data.join("project_index.json"))
            .unwrap();
        let root_state = AppState::new(
            repo.clone(),
            root_data.clone(),
            base.join("ui"),
            root_data.join("bundle"),
        )
        .unwrap();
        let copied = session_benchmark_report_path(&root_data);
        assert!(copied.is_file(), "root session must get its legacy report");
        assert_eq!(
            fs::read_to_string(&copied).unwrap(),
            r#"{"report":"legacy_root"}"#
        );
        assert_eq!(
            root_state.index.read().await.benchmark_report_path,
            copied.display().to_string()
        );
        assert_eq!(
            fs::read_to_string(&legacy_report).unwrap(),
            r#"{"report":"legacy_root"}"#,
            "legacy shared user file must stay untouched"
        );
        let leftovers: Vec<_> = fs::read_dir(copied.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "no temp leftovers: {leftovers:?}");

        // Nested session with the same legacy shared path must not attribute it.
        let nested = root_data.join("sessions").join("session_0007");
        fs::create_dir_all(&nested).unwrap();
        let nested_legacy =
            ProjectIndex::default_with_paths(&nested.join("bundle"), &legacy_report);
        nested_legacy
            .save_atomic(&nested.join("project_index.json"))
            .unwrap();
        let nested_state = AppState::new(
            repo.clone(),
            nested.clone(),
            base.join("ui"),
            nested.join("bundle"),
        )
        .unwrap();
        let nested_report = session_benchmark_report_path(&nested);
        assert!(
            !nested_report.is_file(),
            "nested session must not inherit the legacy shared report"
        );
        assert_eq!(
            nested_state.index.read().await.benchmark_report_path,
            nested_report.display().to_string()
        );

        // Fallback: a session-owned promoted run report is used when no legacy copy
        // is eligible (here a nested session whose stored path is external).
        let run_data = root_data.join("sessions").join("session_0008");
        let run_dir = run_data.join("runs").join("run_0001");
        fs::create_dir_all(run_dir.join("artifacts")).unwrap();
        fs::write(
            run_dir.join("artifacts").join("benchmark_report.json"),
            r#"{"report":"promoted_run"}"#,
        )
        .unwrap();
        let promoted = TrainingRunEntry {
            run_id: "run_0001".to_string(),
            run_dir: run_dir.display().to_string(),
            status: RunPromotionStatus::Promoted,
            ..Default::default()
        };
        let mut run_index =
            ProjectIndex::default_with_paths(&run_data.join("bundle"), &legacy_report);
        run_index.runs.push(promoted);
        run_index.active_run_id = Some("run_0001".to_string());
        run_index
            .save_atomic(&run_data.join("project_index.json"))
            .unwrap();
        let run_state = AppState::new(
            repo,
            run_data.clone(),
            base.join("ui"),
            run_data.join("bundle"),
        )
        .unwrap();
        let run_report = session_benchmark_report_path(&run_data);
        assert!(run_report.is_file(), "promoted run report fallback must copy");
        assert_eq!(
            fs::read_to_string(&run_report).unwrap(),
            r#"{"report":"promoted_run"}"#
        );
        assert_eq!(
            run_state.index.read().await.benchmark_report_path,
            run_report.display().to_string()
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn legacy_video_json_defaults_to_external_reference_and_roundtrips_media_metadata() {
        let old_video = serde_json::json!({
            "video_id": "vid_legacy_media_json",
            "filename": "legacy.mp4",
            "local_path": "/tmp/legacy_external.mp4",
            "person_id": "p_legacy",
            "exercise_id": "squat",
            "split": "train",
            "is_reference": false,
            "width": 320,
            "height": 240,
            "fps": 30.0,
            "duration_ms": 1000,
            "dot_table_path": null,
            "imported_at_ms": 1
        });
        let video: VideoEntry = serde_json::from_value(old_video).unwrap();
        assert_eq!(video.storage_origin, StorageOrigin::ExternalReference);
        assert!(video.source_sha256.is_none());
        let serialized = serde_json::to_value(&video).unwrap();
        assert_eq!(serialized["storage_origin"], serde_json::json!("external_reference"));
        assert!(serialized.get("source_sha256").is_none());

        let old_testing = serde_json::json!({
            "video_id": "testvid_legacy_media_json",
            "filename": "legacy_test.mp4",
            "local_path": "/tmp/legacy_external_test.mp4",
            "exercise_id": "squat",
            "width": 320,
            "height": 240,
            "fps": 30.0,
            "duration_ms": 1000,
            "dot_table_path": null,
            "uploaded_at_ms": 1
        });
        let testing: TestingVideoEntry = serde_json::from_value(old_testing).unwrap();
        assert_eq!(testing.storage_origin, StorageOrigin::ExternalReference);
        assert!(testing.source_sha256.is_none());

        let sha = "a".repeat(64);
        let mut managed = video.clone();
        managed.video_id = "vid_managed_media_json".to_string();
        managed.local_path = "/tmp/session/videos/vid_managed_media_json.mp4".to_string();
        managed.set_media_storage(Some(sha.clone()), StorageOrigin::ManagedBlobLink);
        let managed_json = serde_json::to_value(&managed).unwrap();
        assert_eq!(managed_json["source_sha256"], serde_json::json!(sha));
        assert_eq!(
            managed_json["storage_origin"],
            serde_json::json!("managed_blob_link")
        );
        let parsed: VideoEntry = serde_json::from_value(managed_json).unwrap();
        assert_eq!(parsed.source_sha256.as_deref(), Some(sha.as_str()));
        assert_eq!(parsed.storage_origin, StorageOrigin::ManagedBlobLink);
    }

    #[tokio::test]
    async fn shared_registry_models_stay_virtual_and_do_not_flip_is_empty_after_save() {
        use sha2::Digest as _;
        let base = std::env::temp_dir().join(format!(
            "motions_session_shared_virtual_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let catalog = base.join("catalog");
        let _ = crate::sessions::ensure_catalog_for_connected_dir(&catalog, None).unwrap();
        let (record2, _) = crate::sessions::create_empty_session(
            &catalog,
            crate::sessions::CreateSessionRequest {
                title: "Fresh Shared Virtual".to_string(),
                notes: String::new(),
            },
        )
        .unwrap();
        let data_dir2 = PathBuf::from(&record2.data_dir);

        // Seed one verified shared blob + valid alias metadata.
        let shared = crate::sessions::shared_models_dir(&catalog);
        let bytes = b"virtual shared alias weights";
        let sha = format!("{:x}", sha2::Sha256::digest(bytes));
        let blob = crate::sessions::shared_model_blob_path(&shared, &sha);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, bytes).unwrap();
        let entry = ModelEntry {
            model_id: "virtual_alias".to_string(),
            name: "Virtual Alias".to_string(),
            architecture: "1-stage".to_string(),
            skeleton_id: SkeletonId::Coco17,
            licence: "Apache-2.0".to_string(),
            commercial_ok: true,
            status: "registered".to_string(),
            local_path: Some(blob.display().to_string()),
            sha256: Some(sha.clone()),
            input_size: vec![1, 192, 192, 3],
            output_format: OneStageFormat::SimpleKeypoints,
            joint_map: None,
            source_keypoint_count: None,
            notes: "virtual".to_string(),
        };
        crate::sessions::record_shared_model_metadata(&shared, &entry).unwrap();

        let state = AppState::new(
            repo,
            data_dir2.clone(),
            base.join("ui"),
            data_dir2.join("bundle"),
        )
        .unwrap();
        {
            let idx = state.index.read().await;
            assert!(
                idx.models.iter().any(|m| m.model_id == "virtual_alias"),
                "shared alias is available in memory"
            );
            assert!(idx.active_pose_model_id.is_none());
            // Trigger any mutation save; discovered shared entries must not persist.
            idx.save_atomic(&state.index_path).unwrap();
        }
        let disk_text = fs::read_to_string(data_dir2.join("project_index.json")).unwrap();
        let disk: ProjectIndex = serde_json::from_str(&disk_text).unwrap();
        assert!(
            disk.models.is_empty(),
            "shared registry entries must not be persisted: {disk_text}"
        );
        let summary = crate::sessions::summarize_session(&record2, "session_0001", 0, None, Some(false));
        assert!(summary.is_empty, "session must remain empty after save: {summary:?}");

        // Old/polluted disk index containing a shared-registry model path must still
        // summarize as empty (shared entries are not session-owned data).
        let mut polluted = disk;
        polluted.models.push(entry.clone());
        fs::write(
            data_dir2.join("project_index.json"),
            serde_json::to_vec_pretty(&polluted).unwrap(),
        )
        .unwrap();
        let old_summary =
            crate::sessions::summarize_session(&record2, "session_0001", 0, None, Some(false));
        assert!(
            old_summary.is_empty,
            "polluted shared-registry model must not mark session non-empty: {old_summary:?}"
        );
        let _ = fs::remove_dir_all(&base);
    }
}
