//! `motions-workbench` — local-only HTTP/WebSocket server for training,
//! live testing, and fast clinician rep-clip scoring.

pub mod autolabel;
pub mod calibration;
pub mod evidence;
pub mod labeling;
pub mod routes;
pub mod rubrics;
pub mod state;

pub use autolabel::{
    AutolabelRequest, LlmProvider, PROMPT_VERSION, build_label_prompt, extract_submit_request,
    redact_secret, strip_markdown_fences,
};
pub use calibration::{
    CalibrationMetric, CalibrationReport, GoldLabelInput, MetricStats, compute_calibration,
};
pub use evidence::{
    BuildVideoOptions, EvidenceBuilder, RepCardMetrics, RepTaskCard, VideoBuildSummary,
    build_cards_for_video,
};
pub use labeling::{
    ApplyOutcome, ApplyParams, LabelFilterQuery, NextTaskQuery, ResolveLabelRequest, SubmitFaultAnswer,
    SubmitLabelRequest, apply_submission_to_labels, compute_contradictions, lease_next_task,
    resolve_consensus, validate_submission,
};
pub use routes::{PipelineStatus, build_router, compute_pipeline_status, settings_schema};
pub use rubrics::{
    CodeFaultEvaluation, CodeFaultRule, ComparisonOp, Rubric, RubricFault, evaluate_code_faults,
    load_rubric, load_rubrics_from_dir,
};
pub use state::{
    AppState, FaultDecider, FaultVerdict, GoldFaultVerdict, GoldReference, LabelSource, LabelStatus,
    LabelSubmission, ProjectIndex, PromotionDecision, RepLabel, RunPromotionStatus, TaskLease,
    TrainingRunEntry, TrainingRunMetrics, Verdict, VideoEntry, WorkbenchSettings,
    decide_run_promotion,
};
