//! Label work queue (with leases), strict answer checker, and multi-agent consensus.
//!
//! "Code measures, the LLM judges": code-decided rubric faults are computed here in
//! Rust and agents are forbidden from voting on them. Independent `(actor, model)`
//! reviewers submit per-fault `yes` / `no` / `cant_tell` verdicts for `llm` faults;
//! agreement promotes a label to `accepted`, disagreement or metric contradictions
//! route it to `disputed` where a human override can resolve it.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use motions_core::{
    RepFinderConfig, RepMetrics, RepSegment, SignalStats, Split, compute_segment_pose_profile,
};
use motions_inference::read_dot_table;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::evidence::{self, RepCardMetrics, RepTaskCard};
use crate::rubrics::{
    CodeFaultEvaluation, Rubric, RubricFault, check_code_rule_contradiction,
    evaluate_code_faults_full, load_rubric,
};

pub use crate::state::{FaultVerdict, LabelSource, LabelStatus, LabelSubmission, TaskLease, Verdict};
use crate::state::{AppState, FaultDecider, RepLabel, VideoEntry, now_ms};

static SUB_SEQ: AtomicU64 = AtomicU64::new(1);

fn default_boundaries_ok() -> bool {
    true
}

fn default_prompt_version() -> String {
    "v1".to_string()
}

/// One per-fault answer as supplied by an agent in the submit body (`decided_by` comes from the rubric).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubmitFaultAnswer {
    pub fault_id: String,
    pub verdict: Verdict,
    #[serde(default)]
    pub confidence: f32,
    #[serde(default)]
    pub evidence_frame: Option<usize>,
    #[serde(default)]
    pub reason: String,
}

/// Request body for `POST /api/label-tasks/{rep_id}/submit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubmitLabelRequest {
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub model: String,
    #[serde(default = "default_prompt_version")]
    pub prompt_version: String,
    #[serde(default)]
    pub rubric_version: String,
    #[serde(default)]
    pub card_sha256: Option<String>,
    #[serde(default = "default_boundaries_ok")]
    pub boundaries_ok: bool,
    #[serde(default)]
    pub overall: String,
    #[serde(default)]
    pub faults: Vec<SubmitFaultAnswer>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub raw_response: Option<serde_json::Value>,
}

/// Query parameters for `GET /api/label-tasks/next`.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct NextTaskQuery {
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub exercise_id: Option<String>,
    #[serde(default)]
    pub split: Option<String>,
    /// Comma-separated tags; all listed tags must be present on the video (AND-match).
    #[serde(default)]
    pub tags: Option<String>,
}

/// Optional filters and pagination for `GET /api/labels` (no filters/pagination -> array of all labels, unchanged from v1).
#[derive(Debug, Default, Clone, Deserialize)]
pub struct LabelFilterQuery {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub exercise_id: Option<String>,
    #[serde(default)]
    pub video_id: Option<String>,
    #[serde(default)]
    pub rep_id: Option<String>,
    /// Comma-separated tags; all listed tags must be present on the label (AND-match).
    #[serde(default)]
    pub tags: Option<String>,
    #[serde(default)]
    pub include_submissions: Option<bool>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
    #[serde(default)]
    pub envelope: Option<bool>,
}

/// Parses a comma-separated tag filter into normalized (trimmed, lowercase, deduped) tags.
pub(crate) fn parse_tags_filter(raw: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = raw
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Request body for `POST /api/labels/{label_id}/resolve`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResolveLabelRequest {
    pub overall: String,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub fault_verdicts: Option<Vec<FaultVerdict>>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
}

pub fn is_safe_rep_id(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && !s.contains("..")
        && !s.contains('/')
        && !s.contains('\\')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

// ---------------------------------------------------------------------------
// Strict answer checker
// ---------------------------------------------------------------------------

/// Validates an agent submission against `task.json`, `metrics.json` and the exercise rubric.
/// Returns a list of human-readable validation problems (empty = valid).
pub fn validate_submission(
    req: &SubmitLabelRequest,
    task: &RepTaskCard,
    card_metrics: &RepCardMetrics,
    rubric: Option<&Rubric>,
) -> Vec<String> {
    let mut errors = Vec::new();

    // Rule 2: model non-empty; overall in good | needs_work.
    if req.model.trim().is_empty() {
        errors.push("model must be a non-empty string".to_string());
    }
    if req.overall != "good" && req.overall != "needs_work" {
        errors.push(format!(
            "overall must be 'good' or 'needs_work' (got '{}')",
            req.overall
        ));
    }

    // Rule 3: card_sha256 if supplied must match task.json.
    if let Some(sha) = &req.card_sha256
        && sha.trim() != task.card_sha256
    {
        errors.push(format!(
            "card_sha256 mismatch: task card fingerprint is '{}', submission supplied '{}'",
            task.card_sha256, sha
        ));
    }

    let num_keyframes = card_metrics.keyframes.len();

    // Rules 4, 5, 6: rubric version match, known non-code fault IDs, all active LLM faults answered.
    match rubric {
        None => {
            errors.push(format!(
                "no rubric found for exercise_id '{}'",
                task.exercise_id
            ));
        }
        Some(r) => {
            if !req.rubric_version.trim().is_empty()
                && req.rubric_version.trim() != r.rubric_version
            {
                errors.push(format!(
                    "rubric_version mismatch: rubric for '{}' has version '{}', submission supplied '{}'",
                    task.exercise_id, r.rubric_version, req.rubric_version
                ));
            }
            let fault_map: BTreeMap<&str, &RubricFault> =
                r.faults.iter().map(|f| (f.id.as_str(), f)).collect();
            let mut seen = BTreeSet::new();
            for (i, ans) in req.faults.iter().enumerate() {
                if !seen.insert(ans.fault_id.as_str()) {
                    errors.push(format!(
                        "duplicate fault_id '{}' in submission (faults[{i}])",
                        ans.fault_id
                    ));
                }
                match fault_map.get(ans.fault_id.as_str()) {
                    None => errors.push(format!(
                        "unknown fault_id '{}' for exercise '{}' rubric",
                        ans.fault_id, r.exercise_id
                    )),
                    Some(f) if f.decided_by == FaultDecider::Code => {
                        errors.push(format!(
                            "fault '{}' is decided by code and cannot be voted on by agents",
                            ans.fault_id
                        ));
                    }
                    Some(f) => {
                        if let Some(view) = evidence::view_exclusion_for_fault(
                            f,
                            task.camera_view.as_deref(),
                        ) {
                            errors.push(format!(
                                "fault '{}' is not applicable to camera view '{}'",
                                ans.fault_id, view
                            ));
                        }
                    }
                }
            }
            for f in &r.faults {
                if f.decided_by == FaultDecider::Llm
                    && f.auto_label_enabled
                    && !seen.contains(f.id.as_str())
                    && evidence::view_exclusion_for_fault(f, task.camera_view.as_deref()).is_none()
                {
                    errors.push(format!(
                        "missing required answer for LLM fault '{}' (verdict must be yes, no, or cant_tell)",
                        f.id
                    ));
                }
            }
        }
    }

    // Rule 7: reason length, confidence range, evidence_frame required on 'yes'.
    for ans in &req.faults {
        if ans.reason.trim().chars().count() < 5 {
            errors.push(format!(
                "fault '{}' reason must be non-empty and at least 5 characters",
                ans.fault_id
            ));
        }
        if !ans.confidence.is_finite() || !(0.0..=1.0).contains(&ans.confidence) {
            errors.push(format!(
                "fault '{}' confidence must be between 0.0 and 1.0 (got {})",
                ans.fault_id, ans.confidence
            ));
        }
        if ans.verdict == Verdict::Yes {
            match ans.evidence_frame {
                Some(frame) if frame >= 1 && frame <= num_keyframes => {}
                _ => errors.push(format!(
                    "fault '{}' verdict 'yes' requires evidence_frame in 1..={} (got {:?})",
                    ans.fault_id, num_keyframes, ans.evidence_frame
                )),
            }
        }
    }

    errors
}

// ---------------------------------------------------------------------------
// Code-metric contradiction check
// ---------------------------------------------------------------------------

/// Flags contradictions between a submission's claims and deterministic code measurements.
pub fn compute_contradictions(
    req: &SubmitLabelRequest,
    rubric: &Rubric,
    code_faults: &[CodeFaultEvaluation],
    segment: &RepSegment,
    metrics: &RepMetrics,
) -> Vec<String> {
    let mut out = Vec::new();
    if req.overall == "good" {
        for cf in code_faults {
            if cf.verdict == Verdict::Yes {
                out.push(format!(
                    "overall='good' contradicts code fault '{}' (yes)",
                    cf.fault_id
                ));
            }
        }
    }
    for ans in &req.faults {
        let Some(f) = rubric.fault(&ans.fault_id) else {
            continue;
        };
        if f.decided_by != FaultDecider::Llm {
            continue;
        }
        if let Some(msg) = check_code_rule_contradiction(
            &f.id,
            f.code_rule.as_ref(),
            ans.verdict,
            segment,
            metrics,
        ) {
            out.push(msg);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Consensus engine
// ---------------------------------------------------------------------------

pub(crate) fn fault_joints_from_verdicts(verdicts: &[FaultVerdict]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for v in verdicts {
        if v.verdict == Verdict::Yes && seen.insert(v.fault_id.clone()) {
            out.push(v.fault_id.clone());
        }
    }
    out
}

fn derive_quality(submissions: &[LabelSubmission]) -> String {
    if let Some(first) = submissions.first()
        && submissions.iter().all(|s| s.overall == first.overall)
        && (first.overall == "good" || first.overall == "needs_work")
    {
        return first.overall.clone();
    }
    let good = submissions.iter().filter(|s| s.overall == "good").count();
    let needs_work = submissions.iter().filter(|s| s.overall == "needs_work").count();
    if good > needs_work {
        "good".to_string()
    } else {
        "needs_work".to_string()
    }
}

/// Combines deterministic code fault results with LLM votes into a consensus decision.
///
/// Returns `(status, legacy_quality, combined_fault_verdicts)`:
/// - fewer than `min_votes` submissions -> `Proposed`
/// - any `boundaries_ok == false` or non-empty `contradictions` -> `Disputed`
/// - all `overall` values agree AND for every LLM fault all non-`cant_tell` votes agree
///   (at least one decisive vote, or all `cant_tell`) -> `Accepted`
/// - otherwise -> `Disputed`
pub fn resolve_consensus(
    submissions: &[LabelSubmission],
    code_faults: &[CodeFaultEvaluation],
    min_votes: u32,
) -> (LabelStatus, String, Vec<FaultVerdict>) {
    resolve_consensus_full(submissions, code_faults, min_votes, false, false)
}

/// Full consensus engine with optional P1 gates:
/// - `distinct_models_for_consensus`: promotion to Accepted requires votes from at
///   least `min_votes` distinct non-empty `model` strings.
/// - `missing_required_joints`: segments flagged for missing profile-required joints
///   cannot be auto-promoted to Accepted and remain Disputed until human-resolved.
pub fn resolve_consensus_full(
    submissions: &[LabelSubmission],
    code_faults: &[CodeFaultEvaluation],
    min_votes: u32,
    distinct_models_for_consensus: bool,
    missing_required_joints: bool,
) -> (LabelStatus, String, Vec<FaultVerdict>) {
    let mut combined: Vec<FaultVerdict> = code_faults
        .iter()
        .map(|cf| FaultVerdict {
            fault_id: cf.fault_id.clone(),
            decided_by: FaultDecider::Code,
            verdict: cf.verdict,
            confidence: match cf.verdict {
                Verdict::CantTell => 0.0,
                _ => 1.0,
            },
            evidence_frame: None,
            reason: cf.reason.clone(),
        })
        .collect();

    let mut llm_ids = BTreeSet::new();
    for sub in submissions {
        for fv in &sub.faults {
            if fv.decided_by == FaultDecider::Llm {
                llm_ids.insert(fv.fault_id.clone());
            }
        }
    }

    let mut all_llm_agree = true;
    for fid in &llm_ids {
        let votes: Vec<&FaultVerdict> = submissions
            .iter()
            .flat_map(|s| s.faults.iter())
            .filter(|fv| fv.decided_by == FaultDecider::Llm && &fv.fault_id == fid)
            .collect();
        let mut decisive_set = BTreeSet::new();
        for v in &votes {
            if v.verdict != Verdict::CantTell {
                decisive_set.insert(v.verdict);
            }
        }
        if decisive_set.len() > 1 {
            all_llm_agree = false;
        }
        let combined_verdict = if decisive_set.len() == 1 {
            *decisive_set.iter().next().expect("len checked == 1")
        } else {
            Verdict::CantTell
        };

        let supporting: Vec<&&FaultVerdict> = votes
            .iter()
            .filter(|v| v.verdict == combined_verdict)
            .collect();
        let pool: Vec<&&FaultVerdict> = if !supporting.is_empty() {
            supporting
        } else {
            votes.iter().collect()
        };
        let confidence = if pool.is_empty() {
            0.0
        } else {
            pool.iter().map(|v| v.confidence.clamp(0.0, 1.0)).sum::<f32>() / pool.len() as f32
        };
        let evidence_frame = if combined_verdict == Verdict::CantTell {
            None
        } else {
            pool.iter().find_map(|v| v.evidence_frame)
        };
        let not_applicable_reason = if combined_verdict == Verdict::CantTell {
            votes.iter().find_map(|v| {
                let reason = v.reason.trim();
                if reason.to_ascii_lowercase().starts_with("not_applicable:") {
                    Some(reason.to_string())
                } else {
                    None
                }
            })
        } else {
            None
        };
        let reason = if let Some(na) = not_applicable_reason {
            na
        } else if pool.is_empty() {
            "No LLM votes recorded for this fault.".to_string()
        } else if combined_verdict == Verdict::CantTell {
            format!(
                "Reviewers were unsure (cant_tell); sample note: {}",
                pool[0].reason
            )
        } else if votes.len() > pool.len() {
            format!(
                "Agreed by {} of {} non-abstaining reviewer(s): {}",
                pool.len(),
                votes.len(),
                pool[0].reason
            )
        } else {
            pool[0].reason.clone()
        };

        combined.push(FaultVerdict {
            fault_id: fid.clone(),
            decided_by: FaultDecider::Llm,
            verdict: combined_verdict,
            confidence,
            evidence_frame,
            reason,
        });
    }

    let overall_agree = submissions
        .windows(2)
        .all(|pair| pair[0].overall == pair[1].overall);
    let min_needed = min_votes.max(1) as usize;
    let distinct_model_count: usize = submissions
        .iter()
        .map(|s| s.model.trim())
        .filter(|m| !m.is_empty())
        .collect::<BTreeSet<_>>()
        .len();
    let distinct_models_ok =
        !distinct_models_for_consensus || distinct_model_count >= min_needed;
    let status = if missing_required_joints && !submissions.is_empty() {
        LabelStatus::Disputed
    } else if submissions.len() < min_needed {
        LabelStatus::Proposed
    } else if submissions
        .iter()
        .any(|s| !s.boundaries_ok || !s.contradictions.is_empty())
    {
        LabelStatus::Disputed
    } else if overall_agree && all_llm_agree {
        if !distinct_models_ok {
            LabelStatus::Proposed
        } else {
            LabelStatus::Accepted
        }
    } else {
        LabelStatus::Disputed
    };

    (status, derive_quality(submissions), combined)
}

// ---------------------------------------------------------------------------
// Applying submissions to RepLabel list (idempotency + upsert + consensus)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ApplyOutcome {
    pub label: RepLabel,
    pub submission_id: String,
    pub idempotent: bool,
    pub contradictions: Vec<String>,
}

fn sorted_faults(mut faults: Vec<FaultVerdict>) -> Vec<FaultVerdict> {
    faults.sort_by(|a, b| a.fault_id.cmp(&b.fault_id));
    faults
}

fn unique_label_id(labels: &[RepLabel], base: &str) -> String {
    if !labels.iter().any(|l| l.label_id == base) {
        return base.to_string();
    }
    for n in 1u32.. {
        let cand = format!("{base}_{n}");
        if !labels.iter().any(|l| l.label_id == cand) {
            return cand;
        }
    }
    base.to_string()
}

fn unique_submission_id(existing: &[LabelSubmission], now: u64) -> String {
    loop {
        let seq = SUB_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = format!("sub_{now}_{seq}");
        if !existing.iter().any(|s| s.submission_id == cand) {
            return cand;
        }
    }
}

fn build_sub_faults(
    rubric: &Rubric,
    req: &SubmitLabelRequest,
    camera_view: Option<&str>,
) -> Vec<FaultVerdict> {
    let mut by_id: BTreeMap<&str, &SubmitFaultAnswer> = BTreeMap::new();
    for ans in &req.faults {
        by_id.insert(ans.fault_id.as_str(), ans);
    }
    let mut out = Vec::new();
    for f in &rubric.faults {
        if f.decided_by == FaultDecider::Llm
            && let Some(view) = evidence::view_exclusion_for_fault(f, camera_view)
        {
            out.push(FaultVerdict {
                fault_id: f.id.clone(),
                decided_by: f.decided_by,
                verdict: Verdict::CantTell,
                confidence: 0.0,
                evidence_frame: None,
                reason: evidence::not_applicable_verdict_reason(f, &view),
            });
            continue;
        }
        if let Some(ans) = by_id.get(f.id.as_str()) {
            out.push(FaultVerdict {
                fault_id: f.id.clone(),
                decided_by: f.decided_by,
                verdict: ans.verdict,
                confidence: ans.confidence,
                evidence_frame: ans.evidence_frame,
                reason: ans.reason.trim().to_string(),
            });
        }
    }
    out
}

/// Extra parameters for applying a submission (voter identity, consensus threshold, clock).
#[derive(Debug, Clone, Copy)]
pub struct ApplyParams<'a> {
    pub actor: &'a str,
    pub min_votes: u32,
    pub now_ms: u64,
}

/// Optional Slice 1B context for applying a submission (P1 distinct-model gate and
/// `reference_rule` pose profiles).
#[derive(Debug, Clone, Copy, Default)]
pub struct ApplyContext<'a> {
    /// Require agreeing votes to span `min_votes` distinct model strings (`P1`).
    pub distinct_models: bool,
    /// Reference mean pose profile for evaluating `reference_rule` code faults.
    pub reference_profile: Option<&'a BTreeMap<String, f32>>,
    /// Segment pose profile for evaluating `reference_rule` code faults.
    pub segment_profile: Option<&'a BTreeMap<String, f32>>,
}

/// Applies a validated submission to `labels`, handling idempotency, one-vote-per-`(actor, model)`
/// upsert, consensus computation, and legacy field sync. Pure in-memory (caller persists).
pub fn apply_submission_to_labels(
    labels: &mut Vec<RepLabel>,
    task: &RepTaskCard,
    card_metrics: &RepCardMetrics,
    rubric: &Rubric,
    req: &SubmitLabelRequest,
    params: ApplyParams<'_>,
) -> ApplyOutcome {
    apply_submission_to_labels_with_context(
        labels,
        task,
        card_metrics,
        rubric,
        req,
        params,
        ApplyContext::default(),
    )
}

/// Same as [`apply_submission_to_labels`], with optional P1 distinct-model and
/// reference-profile context.
pub fn apply_submission_to_labels_with_context(
    labels: &mut Vec<RepLabel>,
    task: &RepTaskCard,
    card_metrics: &RepCardMetrics,
    rubric: &Rubric,
    req: &SubmitLabelRequest,
    params: ApplyParams<'_>,
    context: ApplyContext<'_>,
) -> ApplyOutcome {
    let ApplyParams {
        actor,
        min_votes,
        now_ms,
    } = params;
    let ApplyContext {
        distinct_models,
        reference_profile,
        segment_profile,
    } = context;
    let mut signal_stats: BTreeMap<String, SignalStats> = BTreeMap::new();
    signal_stats.insert(
        "primary".to_string(),
        SignalStats {
            min: card_metrics.rep.primary_min_deg,
            max: card_metrics.rep.primary_max_deg,
            mean: (card_metrics.rep.primary_min_deg + card_metrics.rep.primary_max_deg) / 2.0,
            std: 0.0,
            range: card_metrics.rep.primary_max_deg - card_metrics.rep.primary_min_deg,
        },
    );
    let code_faults = evaluate_code_faults_full(
        rubric,
        &card_metrics.rep,
        &card_metrics.metrics,
        &signal_stats,
        reference_profile,
        segment_profile,
    );
    let sub_faults = build_sub_faults(rubric, req, task.camera_view.as_deref());
    let model = req.model.trim().to_string();
    let prompt_version = {
        let t = req.prompt_version.trim();
        if t.is_empty() { "v1" } else { t }.to_string()
    };
    let mut contradictions = compute_contradictions(
        req,
        rubric,
        &code_faults,
        &card_metrics.rep,
        &card_metrics.metrics,
    );
    if task.not_sure.missing_required_joints {
        contradictions.push(
            "missing_required_joints: required profile joints are missing or low-confidence in >50% of frames; cannot auto-accept".to_string(),
        );
    }

    let existing_pos = labels
        .iter()
        .position(|l| l.rep_id.as_deref() == Some(task.rep_id.as_str()));

    if let Some(pos) = existing_pos {
        for s in &labels[pos].submissions {
            if s.actor == actor
                && s.model == model
                && s.card_sha256 == task.card_sha256
                && s.rubric_version == rubric.rubric_version
                && s.prompt_version == prompt_version
                && s.boundaries_ok == req.boundaries_ok
                && s.overall == req.overall
                && sorted_faults(s.faults.clone()) == sorted_faults(sub_faults.clone())
            {
                return ApplyOutcome {
                    label: labels[pos].clone(),
                    submission_id: s.submission_id.clone(),
                    idempotent: true,
                    contradictions: s.contradictions.clone(),
                };
            }
        }
    }

    let prior_subs: Vec<LabelSubmission> = existing_pos
        .map(|p| labels[p].submissions.clone())
        .unwrap_or_default();
    let sub_id = unique_submission_id(&prior_subs, now_ms);
    let new_sub = LabelSubmission {
        submission_id: sub_id.clone(),
        actor: actor.to_string(),
        model,
        prompt_version,
        rubric_version: rubric.rubric_version.clone(),
        card_sha256: task.card_sha256.clone(),
        boundaries_ok: req.boundaries_ok,
        overall: req.overall.clone(),
        faults: sub_faults,
        raw_response: req.raw_response.clone(),
        contradictions: contradictions.clone(),
        submitted_at_ms: now_ms,
        notes: req.notes.trim().to_string(),
    };

    let label = if let Some(pos) = existing_pos {
        let label = &mut labels[pos];
        if let Some(p) = label
            .submissions
            .iter()
            .position(|s| s.actor == actor && s.model == new_sub.model)
        {
            label.submissions[p] = new_sub;
        } else {
            label.submissions.push(new_sub);
        }

        let active_subs: Vec<LabelSubmission> = label
            .submissions
            .iter()
            .filter(|s| {
                s.card_sha256 == task.card_sha256 && s.rubric_version == rubric.rubric_version
            })
            .cloned()
            .collect();
        let (status, quality, fault_verdicts) = resolve_consensus_full(
            &active_subs,
            &code_faults,
            min_votes,
            distinct_models,
            task.not_sure.missing_required_joints,
        );
        if let Some(gold) = &label.gold_reference {
            // Gold ground truth stays authoritative on the label summary while the
            // agent vote is preserved in `label.submissions` for calibration.
            label.status = LabelStatus::Gold;
            label.source = LabelSource::DatasetExpert;
            label.quality = gold.overall.clone();
        } else {
            label.status = status;
            label.quality = quality;
            label.fault_joints = fault_joints_from_verdicts(&fault_verdicts);
            label.fault_verdicts = fault_verdicts;
            label.source = LabelSource::Agent;
            if !req.notes.trim().is_empty() {
                label.notes = req.notes.trim().to_string();
            }
        }
        label.rubric_version = Some(rubric.rubric_version.clone());
        label.card_sha256 = Some(task.card_sha256.clone());
        label.rep_id = Some(task.rep_id.clone());
        label.video_id = task.video_id.clone();
        label.person_id = task.person_id.clone();
        label.exercise_id = task.exercise_id.clone();
        label.start_ms = task.rep.start_ms;
        label.end_ms = task.rep.end_ms;
        label.updated_at_ms = Some(now_ms);
        label.clone()
    } else {
        let base_id = format!("lbl_{}", task.rep_id);
        let label_id = unique_label_id(labels, &base_id);
        let submissions = vec![new_sub];
        let (status, quality, fault_verdicts) = resolve_consensus_full(
            &submissions,
            &code_faults,
            min_votes,
            distinct_models,
            task.not_sure.missing_required_joints,
        );
        let label = RepLabel {
            label_id,
            video_id: task.video_id.clone(),
            person_id: task.person_id.clone(),
            exercise_id: task.exercise_id.clone(),
            start_ms: task.rep.start_ms,
            end_ms: task.rep.end_ms,
            quality,
            fault_joints: fault_joints_from_verdicts(&fault_verdicts),
            notes: req.notes.trim().to_string(),
            created_at_ms: now_ms,
            rep_id: Some(task.rep_id.clone()),
            status,
            source: LabelSource::Agent,
            rubric_version: Some(rubric.rubric_version.clone()),
            card_sha256: Some(task.card_sha256.clone()),
            fault_verdicts,
            submissions,
            gold_reference: None,
            resolved_by: None,
            updated_at_ms: Some(now_ms),
            tags: Vec::new(),
        };
        labels.push(label.clone());
        label
    };

    ApplyOutcome {
        label,
        submission_id: sub_id,
        idempotent: false,
        contradictions,
    }
}

// ---------------------------------------------------------------------------
// Lease queue (pure selection over an in-memory lease map)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeaseParams {
    pub actor: String,
    pub model: String,
    pub exercise_id: Option<String>,
    pub now_ms: u64,
    pub lease_secs: u64,
    pub min_votes: u32,
}

#[derive(Debug, Clone)]
pub struct LeasedTask {
    pub task_json: Value,
    pub lease: TaskLease,
    pub votes_so_far: usize,
    pub votes_needed: usize,
}

fn label_status_for_rep(labels: &[RepLabel], rep_id: &str) -> Option<LabelStatus> {
    labels
        .iter()
        .find(|l| l.rep_id.as_deref() == Some(rep_id))
        .map(|l| l.status)
}

fn label_submissions_for_card<'a>(
    labels: &'a [RepLabel],
    rep_id: &str,
    card_sha256: &str,
) -> Vec<&'a LabelSubmission> {
    labels
        .iter()
        .filter(|l| l.rep_id.as_deref() == Some(rep_id))
        .flat_map(|l| l.submissions.iter())
        .filter(|s| s.card_sha256 == card_sha256)
        .collect()
}

fn lease_expires_at(now_ms: u64, lease_secs: u64) -> u64 {
    now_ms.saturating_add(lease_secs.saturating_mul(1000))
}

/// Claims (or renews) the next available task card for `(actor, model)` in `leases`.
/// Mutates `leases` in place (prunes expired leases and inserts/updates the claimed lease).
pub fn lease_next_task(
    leases: &mut BTreeMap<String, TaskLease>,
    cards: &[Value],
    labels: &[RepLabel],
    params: &LeaseParams,
) -> Option<LeasedTask> {
    let now = params.now_ms;
    leases.retain(|_, l| l.expires_at_ms > now);

    for card in cards {
        let Some(rep_id) = card.get("rep_id").and_then(Value::as_str) else {
            continue;
        };
        let Some(exercise_id) = card.get("exercise_id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(want_ex) = params.exercise_id.as_deref().filter(|s| !s.trim().is_empty())
            && exercise_id != want_ex.trim()
        {
            continue;
        }

        if matches!(
            label_status_for_rep(labels, rep_id),
            Some(LabelStatus::Accepted | LabelStatus::Disputed | LabelStatus::Gold)
        ) {
            continue;
        }

        let card_sha = card
            .get("card_sha256")
            .and_then(Value::as_str)
            .unwrap_or("");
        let card_subs = label_submissions_for_card(labels, rep_id, card_sha);
        if card_subs
            .iter()
            .any(|s| s.actor == params.actor && s.model == params.model)
        {
            // This (actor, model) already cast its vote on this card version.
            continue;
        }

        let votes_so_far = card_subs.len();
        let lease = match leases.get_mut(rep_id) {
            Some(existing) if existing.actor == params.actor && existing.model == params.model => {
                // Same (actor, model) re-asking: renew the lease on their current task.
                existing.expires_at_ms = lease_expires_at(now, params.lease_secs);
                existing.clone()
            }
            Some(existing) if existing.expires_at_ms > now => {
                // Held by another (actor, model) with a non-expired lease.
                continue;
            }
            _ => {
                let fresh = TaskLease {
                    rep_id: rep_id.to_string(),
                    actor: params.actor.clone(),
                    model: params.model.clone(),
                    leased_at_ms: now,
                    expires_at_ms: lease_expires_at(now, params.lease_secs),
                };
                leases.insert(rep_id.to_string(), fresh.clone());
                fresh
            }
        };

        return Some(LeasedTask {
            task_json: card.clone(),
            lease,
            votes_so_far,
            votes_needed: params.min_votes.max(1) as usize,
        });
    }

    None
}

fn files_urls_for(rep_id: &str, task_json: &Value) -> Value {
    let base = format!("/api/label-tasks/{rep_id}/files");
    let mut m = serde_json::Map::new();
    m.insert("grid".to_string(), json!(format!("{base}/grid.png")));
    m.insert("chart".to_string(), json!(format!("{base}/chart.png")));
    m.insert("metrics".to_string(), json!(format!("{base}/metrics.json")));
    m.insert("task".to_string(), json!(format!("{base}/task.json")));
    if task_json
        .pointer("/files/reference")
        .and_then(Value::as_str)
        .is_some()
    {
        m.insert("reference".to_string(), json!(format!("{base}/reference.png")));
    }
    if task_json
        .pointer("/files/clip")
        .and_then(Value::as_str)
        .is_some()
    {
        m.insert("clip".to_string(), json!(format!("{base}/clip.mp4")));
    }
    Value::Object(m)
}

// ---------------------------------------------------------------------------
// HTTP helpers & handlers
// ---------------------------------------------------------------------------

fn validation_error_response(errors: Vec<String>) -> Response {
    let msg = if errors.is_empty() {
        "submission rejected".to_string()
    } else {
        format!("submission rejected ({} validation error(s))", errors.len())
    };
    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "error": msg, "validation_errors": errors })),
    )
        .into_response()
}

fn err_response(status: StatusCode, msg: impl Into<String>) -> Response {
    let msg = msg.into();
    (status, Json(json!({ "error": msg, "validation_errors": [msg] }))).into_response()
}

fn header_actor(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-motions-actor")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(crate) async fn load_card_files(
    data_dir: PathBuf,
    rep_id: String,
) -> std::result::Result<(Value, RepTaskCard, RepCardMetrics), String> {
    tokio::task::spawn_blocking(move || -> std::result::Result<_, String> {
        let dir = data_dir.join("label_tasks").join(&rep_id);
        let task_path = dir.join("task.json");
        let raw_task = fs::read_to_string(&task_path)
            .map_err(|_| format!("task.json not found for rep_id '{rep_id}'"))?;
        let task_val: Value = serde_json::from_str(&raw_task)
            .map_err(|e| format!("task.json for '{rep_id}' is not valid JSON: {e}"))?;
        let task: RepTaskCard = serde_json::from_value(task_val.clone())
            .map_err(|e| format!("task.json for '{rep_id}' has unexpected schema: {e}"))?;
        let raw_metrics = fs::read_to_string(dir.join("metrics.json"))
            .map_err(|_| format!("metrics.json not found for rep_id '{rep_id}'"))?;
        let card_metrics: RepCardMetrics = serde_json::from_str(&raw_metrics)
            .map_err(|e| format!("metrics.json for '{rep_id}' has unexpected schema: {e}"))?;
        Ok((task_val, task, card_metrics))
    })
    .await
    .map_err(|e| format!("card loader task failed: {e}"))?
}

/// Loads the effective rubric for `exercise_id` using layered profile lookup:
/// `<data_dir>/exercises/` (profile overrides) → `<data_dir>/rubrics/` →
/// `<repo_root>/rubrics/` → in-memory starter profiles.
pub fn load_rubric_for_layered(
    data_dir: &Path,
    repo_root: &Path,
    exercise_id: &str,
) -> std::result::Result<Option<Rubric>, String> {
    match crate::profiles::load_profile_layered(data_dir, repo_root, exercise_id) {
        Ok(Some((profile, _source))) => Ok(Some(profile.to_rubric())),
        Ok(None) => {
            // Fall back to resilient plain-rubric scanning for legacy files whose
            // filename differs from their inner exercise_id.
            match load_rubric(&data_dir.join("rubrics"), exercise_id) {
                Ok(Some(rubric)) => Ok(Some(rubric)),
                Ok(None) => load_rubric(&repo_root.join("rubrics"), exercise_id)
                    .map_err(|e| format!("{e:#}")),
                Err(e) => Err(format!("{e:#}")),
            }
        }
        Err(e) => Err(e),
    }
}

pub(crate) async fn load_rubric_for(state: &AppState, exercise_id: &str) -> std::result::Result<Option<Rubric>, String> {
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let ex = exercise_id.to_string();
    tokio::task::spawn_blocking(move || load_rubric_for_layered(&data_dir, &repo_root, &ex))
        .await
        .map_err(|e| format!("rubric loader task failed: {e}"))?
}

async fn load_task_pose_profiles(
    state: &AppState,
    task: &RepTaskCard,
    rep: &RepSegment,
) -> (
    Option<BTreeMap<String, f32>>,
    Option<BTreeMap<String, f32>>,
) {
    let (dot_path, videos, min_score) = {
        let idx = state.index.read().await;
        let dot_path = idx
            .videos
            .iter()
            .find(|v| v.video_id == task.video_id)
            .and_then(|v| v.dot_table_path.clone())
            .filter(|p| !p.trim().is_empty() && Path::new(p).is_file());
        (
            dot_path,
            idx.videos.clone(),
            idx.settings.bridge.min_keypoint_score,
        )
    };
    let Some(dot_path) = dot_path else {
        return (None, None);
    };
    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let ex = task.exercise_id.clone();
    let profile = tokio::task::spawn_blocking(move || {
        crate::profiles::load_profile_layered(&data_dir, &repo_root, &ex)
            .ok()
            .flatten()
            .map(|(p, _)| p)
    })
    .await
    .ok()
    .flatten();
    let exercise_id = task.exercise_id.clone();
    let camera_view = task.camera_view.clone();
    let start_ms = rep.start_ms;
    let end_ms = rep.end_ms;
    tokio::task::spawn_blocking(move || {
        let table = read_dot_table(Path::new(&dot_path)).ok();
        let segment_profile = table.as_ref().map(|t| {
            compute_segment_pose_profile(t, start_ms, end_ms, min_score)
        });
        let reference_profile = evidence::compute_reference_pose_profile(
            &videos,
            &exercise_id,
            camera_view.as_deref(),
            profile.as_ref(),
            min_score,
            &RepFinderConfig::default(),
        )
        .ok()
        .flatten();
        (reference_profile, segment_profile)
    })
    .await
    .unwrap_or((None, None))
}

/// Leases one task card for `(actor, model)`, skipping `exclude` rep IDs in addition to
/// `lease_next_task`'s built-in skips (non-queue statuses, already-voted cards, other leases).
/// Used by the built-in batch auto-labeler to avoid re-visiting failed cards within one run.
pub(crate) async fn lease_one_task_excluding(
    state: &AppState,
    actor: &str,
    model: &str,
    exercise_id: Option<String>,
    tags: &[String],
    exclude: &BTreeSet<String>,
) -> Result<Option<LeasedTask>, String> {
    lease_one_task_with_split(state, actor, model, exercise_id, None, tags, exclude).await
}

async fn lease_one_task_with_split(
    state: &AppState,
    actor: &str,
    model: &str,
    exercise_id: Option<String>,
    split_filter: Option<motions_core::Split>,
    tags: &[String],
    exclude: &BTreeSet<String>,
) -> Result<Option<LeasedTask>, String> {
    let tags_owned = tags.to_vec();
    let (labels, lease_secs, min_votes, allowed_videos, video_tags) = {
        let idx = state.index.read().await;
        let allowed: Option<BTreeSet<String>> = split_filter.map(|sf| {
            idx.videos
                .iter()
                .filter(|v| v.split == sf)
                .map(|v| v.video_id.clone())
                .collect()
        });
        let video_tags: BTreeMap<String, Vec<String>> = idx
            .videos
            .iter()
            .map(|v| (v.video_id.clone(), v.tags.clone()))
            .collect();
        (
            idx.labels.clone(),
            idx.settings.label_lease_secs,
            idx.settings.consensus_min_votes,
            allowed,
            video_tags,
        )
    };

    let data_dir = state.data_dir.clone();
    let cards = tokio::task::spawn_blocking(move || evidence::list_task_cards(&data_dir, None))
        .await
        .map_err(|e| format!("task card scan failed: {e}"))?
        .map_err(|e| format!("failed to scan task cards: {e:#}"))?;

    let filtered: Vec<Value> = cards
        .into_iter()
        .filter(|c| {
            let rep_id = c.get("rep_id").and_then(Value::as_str);
            if !exclude.is_empty() && rep_id.is_some_and(|rid| exclude.contains(rid)) {
                return false;
            }
            if let Some(ref allowed) = allowed_videos {
                let vid = c.get("video_id").and_then(Value::as_str).unwrap_or("");
                if !allowed.contains(vid) {
                    return false;
                }
            }
            if !tags_owned.is_empty() {
                let vid = c.get("video_id").and_then(Value::as_str).unwrap_or("");
                let mut present: BTreeSet<&str> = video_tags
                    .get(vid)
                    .map(|tags| tags.iter().map(String::as_str).collect())
                    .unwrap_or_default();
                if let Some(rid) = rep_id
                    && let Some(label) = labels.iter().find(|l| l.rep_id.as_deref() == Some(rid))
                {
                    for tag in &label.tags {
                        present.insert(tag.as_str());
                    }
                }
                if !tags_owned
                    .iter()
                    .all(|tag| present.contains(tag.as_str()))
                {
                    return false;
                }
            }
            true
        })
        .collect();

    let params = LeaseParams {
        actor: actor.to_string(),
        model: model.to_string(),
        exercise_id: exercise_id.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        now_ms: now_ms(),
        lease_secs,
        min_votes,
    };
    let mut leases = state.label_leases.write().await;
    Ok(lease_next_task(&mut leases, &filtered, &labels, &params))
}

pub async fn next_label_task(
    State(state): State<AppState>,
    headers: HeaderMap,
    query: Result<Query<NextTaskQuery>, QueryRejection>,
) -> Response {
    let Query(q) = match query {
        Ok(q) => q,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let actor = q
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_actor(&headers))
        .unwrap_or_else(|| "agent:unknown".to_string());
    let model = q.model.unwrap_or_default().trim().to_string();
    if model.is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "query parameter 'model' is required and must be non-empty (used to track independent reviewer leases and votes)",
        );
    }
    let exercise_id = q
        .exercise_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let split_filter = match q.split.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "train" => Some(motions_core::Split::Train),
            "val" => Some(motions_core::Split::Val),
            "test" => Some(motions_core::Split::Test),
            other => {
                return err_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid split '{other}' (expected 'train', 'val', or 'test')"),
                );
            }
        },
    };

    let tags_filter = parse_tags_filter(q.tags.as_deref());
    let leased = match lease_one_task_with_split(
        &state,
        &actor,
        &model,
        exercise_id.clone(),
        split_filter,
        &tags_filter,
        &BTreeSet::new(),
    )
    .await
    {
        Ok(l) => l,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    match leased {
        Some(lt) => {
            state.emit_activity(crate::state::ActivityEvent {
                ts_ms: now_ms(),
                actor: lt.lease.actor.clone(),
                method: "GET".to_string(),
                path: "/api/label-tasks/next".to_string(),
                query: None,
                status: 200,
                step_id: Some("labels".to_string()),
                rep_id: Some(lt.lease.rep_id.clone()),
                summary: format!("Reviewing rep {} ({})", lt.lease.rep_id, lt.lease.model),
                is_read: true,
            });
            state.emit_leases_snapshot().await;
            let mut task_json = lt.task_json;
            if let Some(vid) = task_json
                .get("video_id")
                .and_then(Value::as_str)
                .map(str::to_string)
            {
                let idx = state.index.read().await;
                if let Some(v) = idx.videos.iter().find(|v| v.video_id == vid) {
                    task_json["split"] = json!(v.split);
                }
            }
            let files_urls = files_urls_for(&lt.lease.rep_id, &task_json);
            Json(json!({
                "task": task_json,
                "lease": {
                    "rep_id": lt.lease.rep_id,
                    "actor": lt.lease.actor,
                    "model": lt.lease.model,
                    "leased_at_ms": lt.lease.leased_at_ms,
                    "expires_at_ms": lt.lease.expires_at_ms,
                },
                "votes_so_far": lt.votes_so_far,
                "votes_needed": lt.votes_needed,
                "files_urls": files_urls,
            }))
            .into_response()
        }
        None => {
            let (labels, consensus_min_votes, active_leases) = {
                let idx = state.index.read().await;
                let labels = idx.labels.clone();
                let min_votes = idx.settings.consensus_min_votes;
                let now = now_ms();
                let mut leases = state.label_leases.write().await;
                leases.retain(|_, l| l.expires_at_ms > now);
                let leases_clone = leases.clone();
                (labels, min_votes, leases_clone)
            };
            let data_dir = state.data_dir.clone();
            let cards = tokio::task::spawn_blocking(move || {
                evidence::list_task_cards(&data_dir, None).unwrap_or_default()
            })
            .await
            .unwrap_or_default();

            let mut total_cards = 0usize;
            let mut proposed_awaiting_consensus = 0usize;
            let mut active_leases_other = 0usize;

            for card in &cards {
                let Some(rid) = card.get("rep_id").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(want_ex) = exercise_id.as_deref()
                    && card.get("exercise_id").and_then(Value::as_str) != Some(want_ex)
                {
                    continue;
                }
                total_cards += 1;
                let label_status = label_status_for_rep(&labels, rid);
                if matches!(
                    label_status,
                    Some(LabelStatus::Accepted | LabelStatus::Disputed | LabelStatus::Gold)
                ) {
                    continue;
                }
                if matches!(active_leases.get(rid), Some(l) if l.actor != actor || l.model != model) {
                    active_leases_other += 1;
                }
                if label_status == Some(LabelStatus::Proposed) {
                    proposed_awaiting_consensus += 1;
                }
            }

            let reason = if total_cards == 0 {
                "No rep task cards exist yet. Run reps_propose first.".to_string()
            } else if proposed_awaiting_consensus > 0 {
                format!(
                    "No tasks available for ({actor}, {model}). {proposed_awaiting_consensus} card(s) are in 'proposed' status awaiting additional independent votes (consensus_min_votes={consensus_min_votes}). Run label_autolabel with a different model, have another reviewer call label_next_task, or adjust consensus_min_votes."
                )
            } else if active_leases_other > 0 {
                format!(
                    "No tasks immediately available for ({actor}, {model}); {active_leases_other} card(s) are currently leased by other reviewers."
                )
            } else {
                "All matching rep task cards are already accepted, disputed, or gold.".to_string()
            };

            Json(json!({
                "task": Value::Null,
                "remaining": 0,
                "total_cards": total_cards,
                "proposed_awaiting_consensus": proposed_awaiting_consensus,
                "active_leases_other": active_leases_other,
                "consensus_min_votes": consensus_min_votes,
                "reason": reason,
            }))
            .into_response()
        }
    }
}

/// Optional JSON body for `POST /api/label-tasks/{rep_id}/release`.
#[derive(Debug, Default, Deserialize)]
pub struct ReleaseLeaseRequest {
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

/// `POST /api/label-tasks/{rep_id}/release` — releases an active lease owned by `(actor, model)`.
pub async fn release_label_task(
    State(state): State<AppState>,
    AxumPath(rep_id): AxumPath<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if !is_safe_rep_id(&rep_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "invalid rep_id '{rep_id}': must be a task card folder name like '<video_id>_r0'"
            ),
        );
    }
    let req: ReleaseLeaseRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        ReleaseLeaseRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return err_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid release request body: {e}"),
                );
            }
        }
    };
    let actor = req
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_actor(&headers))
        .unwrap_or_else(|| "agent:unknown".to_string());
    let model_opt = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let released = {
        let mut leases = state.label_leases.write().await;
        match leases.get(&rep_id) {
            Some(existing)
                if existing.actor == actor
                    && model_opt.is_none_or(|m| existing.model == m) =>
            {
                leases.remove(&rep_id);
                true
            }
            _ => false,
        }
    };
    if released {
        state.emit_leases_snapshot().await;
    }
    Json(json!({ "released": released, "rep_id": rep_id })).into_response()
}

/// Computes the `label_quality` provenance aggregate matching Python
/// `filter_and_summarize_labels` over the labels used for training (accepted/gold,
/// with gold-only preference for test-split videos when any test gold exists).
pub fn compute_label_quality_json(
    labels: &[RepLabel],
    videos: &[VideoEntry],
) -> serde_json::Value {
    let video_split: BTreeMap<&str, Split> = videos
        .iter()
        .map(|v| (v.video_id.as_str(), v.split))
        .collect();
    let test_gold_only = labels.iter().any(|l| {
        l.status == LabelStatus::Gold
            && video_split.get(l.video_id.as_str()).copied() == Some(Split::Test)
    });
    let kept: Vec<&RepLabel> = labels
        .iter()
        .filter(|l| matches!(l.status, LabelStatus::Accepted | LabelStatus::Gold))
        .filter(|l| {
            !(test_gold_only
                && video_split.get(l.video_id.as_str()).copied() == Some(Split::Test)
                && l.status != LabelStatus::Gold)
        })
        .collect();

    let mut labels_with_submissions = 0usize;
    let mut labels_without_submissions = 0usize;
    let mut direct_create_labels = 0usize;
    let mut single_model_consensus_labels = 0usize;
    let mut multi_model_consensus_labels = 0usize;
    let mut per_fault: BTreeMap<String, [usize; 5]> = BTreeMap::new();
    let mut fault_yes_counts: BTreeMap<String, usize> = BTreeMap::new();

    for label in &kept {
        if !label.submissions.is_empty() {
            labels_with_submissions += 1;
            let model_count = label
                .submissions
                .iter()
                .map(|s| s.model.trim())
                .filter(|m| !m.is_empty())
                .collect::<BTreeSet<_>>()
                .len();
            if model_count == 1 {
                single_model_consensus_labels += 1;
            } else if model_count >= 2 {
                multi_model_consensus_labels += 1;
            }
        } else {
            labels_without_submissions += 1;
            if label
                .rep_id
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                direct_create_labels += 1;
            }
        }

        for fv in &label.fault_verdicts {
            let fid = fv.fault_id.trim();
            if fid.is_empty() {
                continue;
            }
            let counts = per_fault.entry(fid.to_string()).or_insert([0; 5]);
            // Indices: yes, no, cant_tell, not_applicable, total.
            counts[4] += 1;
            match fv.verdict {
                Verdict::Yes => {
                    counts[0] += 1;
                    *fault_yes_counts.entry(fid.to_string()).or_insert(0) += 1;
                }
                Verdict::No => counts[1] += 1,
                Verdict::CantTell => {
                    if fv
                        .reason
                        .trim()
                        .to_ascii_lowercase()
                        .starts_with("not_applicable:")
                    {
                        counts[3] += 1;
                    } else {
                        counts[2] += 1;
                    }
                }
            }
        }
    }

    let per_fault_json: serde_json::Map<String, Value> = per_fault
        .into_iter()
        .map(|(fid, c)| {
            (
                fid,
                json!({
                    "yes": c[0],
                    "no": c[1],
                    "cant_tell": c[2],
                    "not_applicable": c[3],
                    "total": c[4],
                }),
            )
        })
        .collect();

    json!({
        "labels_with_submissions": labels_with_submissions,
        "labels_without_submissions": labels_without_submissions,
        "direct_create_labels": direct_create_labels,
        "single_model_consensus_labels": single_model_consensus_labels,
        "multi_model_consensus_labels": multi_model_consensus_labels,
        "per_fault": Value::Object(per_fault_json),
        "fault_yes_counts": fault_yes_counts,
    })
}

pub async fn label_tasks_summary(State(state): State<AppState>) -> Response {
    let (labels, videos, lease_map, active_leases) = {
        let idx = state.index.read().await;
        let labels = idx.labels.clone();
        let videos = idx.videos.clone();
        let now = now_ms();
        let mut leases = state.label_leases.write().await;
        leases.retain(|_, l| l.expires_at_ms > now);
        let active_ids: BTreeSet<String> = leases.keys().cloned().collect();
        let active_list: Vec<TaskLease> = leases.values().cloned().collect();
        (labels, videos, active_ids, active_list)
    };

    let data_dir = state.data_dir.clone();
    let cards = match tokio::task::spawn_blocking(move || evidence::list_task_cards(&data_dir, None))
        .await
    {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to scan task cards: {e:#}"),
            );
        }
        Err(e) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("task card scan failed: {e}"),
            );
        }
    };

    // Mutually exclusive buckets summing to `total`:
    // accepted / disputed / gold by label status; then active lease -> leased;
    // then partial-vote `proposed` label -> proposed; otherwise -> pending.
    let mut total = 0usize;
    let mut pending = 0usize;
    let mut leased = 0usize;
    let mut proposed = 0usize;
    let mut accepted = 0usize;
    let mut disputed = 0usize;
    let mut gold = 0usize;

    for card in &cards {
        let Some(rep_id) = card.get("rep_id").and_then(Value::as_str) else {
            continue;
        };
        total += 1;
        let label = labels.iter().find(|l| l.rep_id.as_deref() == Some(rep_id));
        match label.map(|l| l.status) {
            Some(LabelStatus::Accepted) => accepted += 1,
            Some(LabelStatus::Disputed) => disputed += 1,
            Some(LabelStatus::Gold) => gold += 1,
            _ => {
                if lease_map.contains(rep_id) {
                    leased += 1;
                } else if matches!(label.map(|l| l.status), Some(LabelStatus::Proposed)) {
                    proposed += 1;
                } else {
                    pending += 1;
                }
            }
        }
    }

    let label_quality = compute_label_quality_json(&labels, &videos);
    let fault_yes_counts = label_quality
        .get("fault_yes_counts")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let direct_create_labels = label_quality
        .get("direct_create_labels")
        .cloned()
        .unwrap_or_else(|| json!(0));
    Json(json!({
        "total": total,
        "pending": pending,
        "leased": leased,
        "proposed": proposed,
        "accepted": accepted,
        "disputed": disputed,
        "gold": gold,
        "active_leases": active_leases,
        "label_quality": label_quality,
        "fault_yes_counts": fault_yes_counts,
        "direct_create_labels": direct_create_labels,
    }))
    .into_response()
}

pub async fn submit_label_task(
    State(state): State<AppState>,
    AxumPath(rep_id): AxumPath<String>,
    headers: HeaderMap,
    payload: Result<Json<SubmitLabelRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(e) => return validation_error_response(vec![format!("invalid JSON submission body: {e}")]),
    };
    let default_actor = header_actor(&headers).unwrap_or_else(|| "agent:unknown".to_string());
    match submit_validated_answer(&state, &rep_id, &req, &default_actor).await {
        Ok(body) => Json(body).into_response(),
        Err((status, body)) => (status, Json(body)).into_response(),
    }
}

/// Shared in-process submit path: validates with [`validate_submission`], applies consensus
/// via [`apply_submission_to_labels`], persists `project_index.json`, and releases leases.
/// Used by both `POST /api/label-tasks/{rep_id}/submit` and the built-in auto-labeler.
pub(crate) async fn submit_validated_answer(
    state: &AppState,
    rep_id: &str,
    req: &SubmitLabelRequest,
    default_actor: &str,
) -> Result<Value, (StatusCode, Value)> {
    fn verr(errors: Vec<String>) -> (StatusCode, Value) {
        let msg = if errors.is_empty() {
            "submission rejected".to_string()
        } else {
            format!("submission rejected ({} validation error(s))", errors.len())
        };
        (
            StatusCode::BAD_REQUEST,
            json!({ "error": msg, "validation_errors": errors }),
        )
    }

    if !is_safe_rep_id(rep_id) {
        return Err(verr(vec![format!(
            "invalid rep_id '{rep_id}': must be a task card folder name like '<video_id>_r0'"
        )]));
    }

    let (task_val, task, card_metrics) = load_card_files(state.data_dir.clone(), rep_id.to_string())
        .await
        .map_err(|msg| verr(vec![msg]))?;

    let rubric = load_rubric_for(state, &task.exercise_id)
        .await
        .map_err(|e| {
            let msg = format!("failed to load rubric for '{}': {e}", task.exercise_id);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({ "error": msg, "validation_errors": [msg] }),
            )
        })?;

    let mut errors = Vec::new();
    if task.rep_id != rep_id || task_val.get("rep_id").and_then(Value::as_str) != Some(rep_id) {
        errors.push(format!(
            "task.json rep_id '{}' does not match requested rep_id '{rep_id}'",
            task.rep_id
        ));
    }
    errors.extend(validate_submission(req, &task, &card_metrics, rubric.as_ref()));
    if !errors.is_empty() {
        return Err(verr(errors));
    }
    let rubric = rubric.expect("validated rubric presence");

    let actor = req
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_actor.to_string());

    let needs_reference_profile = rubric.faults.iter().any(|f| f.reference_rule.is_some());
    let (reference_profile, segment_profile) = if needs_reference_profile {
        load_task_pose_profiles(state, &task, &card_metrics.rep).await
    } else {
        (None, None)
    };

    let outcome = {
        let mut idx = state.index.write().await;
        let min_votes = idx.settings.consensus_min_votes;
        let distinct_models = idx.settings.distinct_models_for_consensus;
        let outcome = apply_submission_to_labels_with_context(
            &mut idx.labels,
            &task,
            &card_metrics,
            &rubric,
            req,
            ApplyParams {
                actor: &actor,
                min_votes,
                now_ms: now_ms(),
            },
            ApplyContext {
                distinct_models,
                reference_profile: reference_profile.as_ref(),
                segment_profile: segment_profile.as_ref(),
            },
        );
        if !outcome.idempotent {
            idx.mark_step_updated("labels");
            if let Err(e) = idx.save_atomic(&state.index_path) {
                let msg = format!("failed to persist labels to project_index.json: {e}");
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({ "error": msg, "validation_errors": [msg] }),
                ));
            }
        }
        outcome
    };

    let model = req.model.trim();
    release_leases_after_submit(state, rep_id, &actor, default_actor, model, outcome.label.status).await;
    let consensus_reason = if task.not_sure.missing_required_joints
        && outcome.label.status == LabelStatus::Disputed
    {
        Some("missing_required_joints")
    } else {
        None
    };
    Ok(json!({
        "idempotent": outcome.idempotent,
        "submission_id": outcome.submission_id,
        "contradictions": outcome.contradictions,
        "status": outcome.label.status.as_str(),
        "consensus_reason": consensus_reason,
        "label": outcome.label,
    }))
}

async fn release_leases_after_submit(
    state: &AppState,
    rep_id: &str,
    actor: &str,
    default_actor: &str,
    model: &str,
    status: LabelStatus,
) {
    let changed = {
        let mut leases = state.label_leases.write().await;
        let before = leases.len();
        if status != LabelStatus::Proposed {
            leases.remove(rep_id);
        } else {
            leases.retain(|rid, l| {
                !(rid == rep_id
                    && (l.actor == actor || (l.actor == default_actor && l.model == model)))
            });
        }
        leases.len() != before
    };
    if changed {
        state.emit_leases_snapshot().await;
    }
}

pub async fn list_labels_filtered(
    State(state): State<AppState>,
    query: Result<Query<LabelFilterQuery>, QueryRejection>,
) -> Response {
    let Query(q) = match query {
        Ok(q) => q,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, format!("invalid query: {e}")),
    };
    let status_filter = match q.status.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => match LabelStatus::from_query_str(raw) {
            Some(s) => Some(s),
            None => {
                return err_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid status filter '{raw}' (expected accepted, disputed, proposed, or gold)"),
                );
            }
        },
        None => None,
    };
    let ex_filter = q
        .exercise_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let video_filter = q
        .video_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let rep_filter = q
        .rep_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let include_submissions = q.include_submissions.unwrap_or(true);
    let offset = q.offset.unwrap_or(0);
    let tags_filter = parse_tags_filter(q.tags.as_deref());
    let use_envelope =
        q.envelope.unwrap_or(false) || q.limit.is_some() || q.offset.is_some();

    let idx = state.index.read().await;
    let filtered: Vec<&RepLabel> = idx
        .labels
        .iter()
        .filter(|l| status_filter.is_none_or(|s| l.status == s))
        .filter(|l| ex_filter.is_none_or(|ex| l.exercise_id == ex))
        .filter(|l| video_filter.is_none_or(|vid| l.video_id == vid))
        .filter(|l| rep_filter.is_none_or(|rid| l.rep_id.as_deref() == Some(rid)))
        .filter(|l| {
            tags_filter
                .iter()
                .all(|tag| l.tags.iter().any(|lt| lt == tag))
        })
        .collect();

    let total = filtered.len();
    let page_slice: Vec<&RepLabel> = match q.limit {
        Some(lim) => filtered.into_iter().skip(offset).take(lim).collect(),
        None => filtered.into_iter().skip(offset).collect(),
    };
    let has_more = offset.saturating_add(page_slice.len()) < total;

    let items: Vec<Value> = page_slice
        .into_iter()
        .map(|l| {
            let mut val = serde_json::to_value(l).unwrap_or(Value::Null);
            if !include_submissions
                && let Some(obj) = val.as_object_mut()
            {
                let sub_count = l.submissions.len();
                obj.remove("submissions");
                obj.insert("submission_count".to_string(), json!(sub_count));
            }
            val
        })
        .collect();

    if use_envelope {
        Json(json!({
            "total": total,
            "offset": offset,
            "limit": q.limit,
            "has_more": has_more,
            "include_submissions": include_submissions,
            "labels": items,
        }))
        .into_response()
    } else {
        Json(items).into_response()
    }
}

pub async fn resolve_label(
    State(state): State<AppState>,
    AxumPath(label_id): AxumPath<String>,
    headers: HeaderMap,
    payload: Result<Json<ResolveLabelRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid resolve body: {e}") })),
            )
                .into_response();
        }
    };
    if req.overall != "good" && req.overall != "needs_work" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "overall must be 'good' or 'needs_work'" })),
        )
            .into_response();
    }
    let status_str = req
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("accepted")
        .to_ascii_lowercase();
    let new_status = match status_str.as_str() {
        "accepted" => LabelStatus::Accepted,
        "gold" => LabelStatus::Gold,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "status must be 'accepted' or 'gold' for resolve" })),
            )
                .into_response();
        }
    };
    if let Some(fvs) = &req.fault_verdicts {
        for fv in fvs {
            if fv.fault_id.trim().is_empty()
                || !fv.confidence.is_finite()
                || !(0.0..=1.0).contains(&fv.confidence)
            {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": format!("invalid fault_verdicts entry: fault_id must be non-empty and confidence in 0..=1 (fault '{}')", fv.fault_id)
                    })),
                )
                    .into_response();
            }
        }
    }

    let actor = req
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_actor(&headers))
        .unwrap_or_else(|| "ui".to_string());
    let resolved_source = if actor.to_ascii_lowercase().starts_with("agent:") {
        LabelSource::Agent
    } else {
        LabelSource::Human
    };

    let label_exercise = {
        let idx = state.index.read().await;
        idx.labels
            .iter()
            .find(|l| l.label_id == label_id)
            .map(|l| l.exercise_id.clone())
    };
    let Some(label_exercise) = label_exercise else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("label not found: {label_id}") })),
        )
            .into_response();
    };

    // Validate non-empty fault_verdicts against the label's rubric (when one exists) before
    // acquiring the index write lock (never hold lock guards across `.await`).
    let mut verdict_update: Option<Vec<FaultVerdict>> = None;
    let mut rubric_version_update: Option<String> = None;
    if let Some(raw_fvs) = req.fault_verdicts.as_ref() {
        if raw_fvs.is_empty() {
            verdict_update = Some(Vec::new());
        } else {
            match load_rubric_for(&state, &label_exercise).await {
                Ok(Some(rubric)) => {
                    let fault_map: BTreeMap<&str, &RubricFault> =
                        rubric.faults.iter().map(|f| (f.id.as_str(), f)).collect();
                    let mut seen = BTreeSet::new();
                    let mut normalized = Vec::with_capacity(raw_fvs.len());
                    for fv in raw_fvs {
                        let fid = fv.fault_id.trim();
                        if !seen.insert(fid.to_string()) {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(json!({ "error": format!("duplicate fault_id '{fid}' in fault_verdicts") })),
                            )
                                .into_response();
                        }
                        let Some(rf) = fault_map.get(fid) else {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(json!({ "error": format!("unknown fault_id '{fid}' for exercise '{label_exercise}' rubric") })),
                            )
                                .into_response();
                        };
                        let mut fv = fv.clone();
                        fv.fault_id = fid.to_string();
                        fv.decided_by = rf.decided_by;
                        normalized.push(fv);
                    }
                    rubric_version_update = Some(rubric.rubric_version.clone());
                    verdict_update = Some(normalized);
                }
                Ok(None) => verdict_update = Some(raw_fvs.clone()),
                Err(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": format!("failed to load rubric for '{label_exercise}': {e}") })),
                    )
                        .into_response();
                }
            }
        }
    }

    let (updated, rep_id_opt) = {
        let mut idx = state.index.write().await;
        let Some(label) = idx.labels.iter_mut().find(|l| l.label_id == label_id) else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("label not found: {label_id}") })),
            )
                .into_response();
        };
        label.quality = req.overall.clone();
        label.status = new_status;
        label.source = resolved_source;
        label.resolved_by = Some(actor);
        if let Some(fvs) = verdict_update {
            label.fault_joints = fault_joints_from_verdicts(&fvs);
            label.fault_verdicts = fvs;
        } else if !label.fault_verdicts.is_empty() {
            label.fault_joints = fault_joints_from_verdicts(&label.fault_verdicts);
        }
        if let Some(rv) = rubric_version_update {
            label.rubric_version = Some(rv);
        }
        if let Some(n) = req.notes {
            label.notes = n;
        }
        label.updated_at_ms = Some(now_ms());
        let out = label.clone();
        let rid = label.rep_id.clone();
        idx.mark_step_updated("labels");
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to save project_index.json: {e}") })),
            )
                .into_response();
        }
        (out, rid)
    };

    if let Some(rid) = rep_id_opt {
        let removed = state.label_leases.write().await.remove(&rid).is_some();
        if removed {
            state.emit_leases_snapshot().await;
        }
    }

    Json(updated).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::TiledKeyframe;
    use crate::rubrics::evaluate_code_faults;
    use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepSmoothness, Split};
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    fn test_rubric() -> Rubric {
        load_rubric(&repo_root().join("rubrics"), "squat")
            .unwrap()
            .unwrap()
    }

    fn test_task(rep_id: &str) -> RepTaskCard {
        RepTaskCard {
            task_version: 1,
            rep_id: rep_id.to_string(),
            video_id: "vid_test".to_string(),
            exercise_id: "squat".to_string(),
            segment_kind: motions_core::SegmentKind::Cycle,
            person_id: "p1".to_string(),
            split: Split::Train,
            camera_view: None,
            dataset: None,
            licence: None,
            rep: RepSegment {
                index: 0,
                start_ms: 100,
                peak_ms: 600,
                end_ms: 1100,
                start_frame: 3,
                peak_frame: 18,
                end_frame: 33,
                primary_signal: "mean_knee_deg".to_string(),
                primary_min_deg: 90.0,
                primary_max_deg: 172.0,
            },
            files: crate::evidence::CardFiles {
                grid: "grid.png".to_string(),
                chart: "chart.png".to_string(),
                metrics: "metrics.json".to_string(),
                clip: Some("clip.mp4".to_string()),
                reference: None,
            },
            not_sure: crate::evidence::NotSureFlags {
                low_confidence_fraction: 0.0,
                reasons: Vec::new(),
                missing_required_joints: false,
            },
            rubric: None,
            warnings: Vec::new(),
            card_sha256: "sha_card_1".to_string(),
            generation_fingerprint: None,
        }
    }

    fn test_card_metrics(primary_min: f32) -> RepCardMetrics {
        let mut task = test_task("vid_test_r0");
        task.rep.primary_min_deg = primary_min;
        let rep = task.rep.clone();
        let keyframes: Vec<TiledKeyframe> = (0..9)
            .map(|i| TiledKeyframe {
                tile: i + 1,
                frame_index: (i * 3) as u64,
                timestamp_ms: 100 + (i as u64) * 100,
                phase: if i == 4 { KeyframePhase::Peak } else { KeyframePhase::Start },
            })
            .collect();
        let mut per_angle = BTreeMap::new();
        per_angle.insert(
            "torso_tilt_deg".to_string(),
            AngleRange { min: 5.0, max: 22.0, range: 17.0 },
        );
        RepCardMetrics {
            rep,
            metrics: RepMetrics {
                duration_ms: 1000,
                descent_ms: 500,
                ascent_ms: 500,
                per_angle,
                left_right_diff_deg: PeakLeftRightDiff {
                    knee_deg: Some(3.0),
                    hip_deg: Some(2.0),
                    shoulder_deg: None,
                    elbow_deg: None,
                },
                smoothness: RepSmoothness {
                    direction_reversals: 1,
                    normalized_mean_abs_jerk: 0.9,
                },
                low_confidence_fraction: 0.0,
            },
            keyframes,
        }
    }

    fn test_task_with_min(rep_id: &str, primary_min: f32) -> RepTaskCard {
        let mut t = test_task(rep_id);
        t.rep.primary_min_deg = primary_min;
        t
    }

    fn valid_req(rubric: &Rubric, overall: &str, model: &str) -> SubmitLabelRequest {
        let faults = rubric
            .active_llm_fault_ids()
            .into_iter()
            .map(|id| SubmitFaultAnswer {
                fault_id: id,
                verdict: Verdict::No,
                confidence: 0.9,
                evidence_frame: None,
                reason: "Clearly absent on the keyframes".to_string(),
            })
            .collect();
        SubmitLabelRequest {
            actor: Some("agent:1".to_string()),
            model: model.to_string(),
            prompt_version: "v1".to_string(),
            rubric_version: rubric.rubric_version.clone(),
            card_sha256: Some("sha_card_1".to_string()),
            boundaries_ok: true,
            overall: overall.to_string(),
            faults,
            notes: String::new(),
            raw_response: None,
        }
    }

    fn submission_from_req(req: &SubmitLabelRequest, rubric: &Rubric, actor: &str, contradictions: Vec<String>) -> LabelSubmission {
        LabelSubmission {
            submission_id: format!("sub_{}_{}", actor, req.model),
            actor: actor.to_string(),
            model: req.model.clone(),
            prompt_version: req.prompt_version.clone(),
            rubric_version: rubric.rubric_version.clone(),
            card_sha256: "sha_card_1".to_string(),
            boundaries_ok: req.boundaries_ok,
            overall: req.overall.clone(),
            faults: build_sub_faults(rubric, req, None),
            raw_response: None,
            contradictions,
            submitted_at_ms: 1,
            notes: String::new(),
        }
    }

    #[test]
    fn valid_submission_passes_checker() {
        let rubric = test_rubric();
        let task = test_task("vid_test_r0");
        let cm = test_card_metrics(90.0);
        let mut req = valid_req(&rubric, "good", "model_a");
        req.faults[0].verdict = Verdict::Yes;
        req.faults[0].evidence_frame = Some(5);
        req.faults[0].confidence = 0.85;
        assert!(validate_submission(&req, &task, &cm, Some(&rubric)).is_empty());

        // card_sha256 optional (omitted -> None passes).
        req.card_sha256 = None;
        assert!(validate_submission(&req, &task, &cm, Some(&rubric)).is_empty());

        // cant_tell allowed and does not require evidence_frame.
        req.faults[0].verdict = Verdict::CantTell;
        req.faults[0].evidence_frame = None;
        assert!(validate_submission(&req, &task, &cm, Some(&rubric)).is_empty());
    }

    #[test]
    fn strict_checker_rejects_bad_submissions() {
        let rubric = test_rubric();
        let task = test_task("vid_test_r0");
        let cm = test_card_metrics(90.0);
        let base = valid_req(&rubric, "good", "model_a");

        // Missing / too-short reason.
        let mut r = base.clone();
        r.faults[0].reason = "abc".to_string();
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("reason")));

        // Missing evidence_frame on yes.
        let mut r = base.clone();
        r.faults[0].verdict = Verdict::Yes;
        r.faults[0].evidence_frame = None;
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("evidence_frame")));

        // Out-of-range evidence_frame (0 and > num_keyframes=9).
        for bad_ef in [0usize, 10] {
            let mut r = base.clone();
            r.faults[0].verdict = Verdict::Yes;
            r.faults[0].evidence_frame = Some(bad_ef);
            assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("evidence_frame")));
        }

        // Unknown fault_id.
        let mut r = base.clone();
        r.faults.push(SubmitFaultAnswer {
            fault_id: "nonexistent_fault".to_string(),
            verdict: Verdict::No,
            confidence: 0.9,
            evidence_frame: None,
            reason: "not a real fault".to_string(),
        });
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("unknown fault_id")));

        // Voting on a code-decided fault is forbidden.
        let mut r = base.clone();
        r.faults.push(SubmitFaultAnswer {
            fault_id: "shallow_depth".to_string(),
            verdict: Verdict::No,
            confidence: 0.9,
            evidence_frame: None,
            reason: "I think depth is fine".to_string(),
        });
        let errs = validate_submission(&r, &task, &cm, Some(&rubric));
        assert!(errs.iter().any(|e| e.contains("decided by code")), "errs={errs:?}");

        // Missing an active LLM fault.
        let mut r = base.clone();
        r.faults.pop();
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("missing required answer")));

        // Confidence out of range.
        let mut r = base.clone();
        r.faults[0].confidence = 1.5;
        assert!(!validate_submission(&r, &task, &cm, Some(&rubric)).is_empty());
        let mut r2 = base.clone();
        r2.faults[0].confidence = -0.1;
        assert!(!validate_submission(&r2, &task, &cm, Some(&rubric)).is_empty());

        // Rubric version mismatch / card hash mismatch / bad model / bad overall.
        let mut r = base.clone();
        r.rubric_version = "9.9.9".to_string();
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("rubric_version")));
        let mut r = base.clone();
        r.card_sha256 = Some("wrong_sha".to_string());
        assert!(validate_submission(&r, &task, &cm, Some(&rubric)).iter().any(|e| e.contains("card_sha256")));
        let mut r = base.clone();
        r.model = "   ".to_string();
        assert!(!validate_submission(&r, &task, &cm, Some(&rubric)).is_empty());
        let mut r = base.clone();
        r.overall = "ok".to_string();
        assert!(!validate_submission(&r, &task, &cm, Some(&rubric)).is_empty());

        // Missing rubric entirely -> rejected.
        assert!(!validate_submission(&base, &task, &cm, None).is_empty());
    }

    #[test]
    fn code_fault_contradiction_forces_disputed_and_records_reason() {
        let rubric = test_rubric();
        let task = test_task_with_min("vid_test_r0", 130.0);
        // primary_min_deg = 130 > 105 -> shallow_depth code fault = yes.
        let cm = test_card_metrics(130.0);
        let code_faults = evaluate_code_faults(&rubric, &task.rep, &cm.metrics);
        assert!(code_faults.iter().any(|c| c.fault_id == "shallow_depth" && c.verdict == Verdict::Yes));

        let req = valid_req(&rubric, "good", "model_a");
        assert!(validate_submission(&req, &task, &cm, Some(&rubric)).is_empty());
        let contradictions = compute_contradictions(&req, &rubric, &code_faults, &task.rep, &cm.metrics);
        assert_eq!(contradictions.len(), 1);
        assert_eq!(contradictions[0], "overall='good' contradicts code fault 'shallow_depth' (yes)");

        // With min_votes = 1 a single contradicting vote forces Disputed.
        let sub = submission_from_req(&req, &rubric, "agent:1", contradictions);
        let (status, quality, fvs) = resolve_consensus(std::slice::from_ref(&sub), &code_faults, 1);
        assert_eq!(status, LabelStatus::Disputed);
        assert_eq!(quality, "good");
        assert!(fvs.iter().any(|f| f.fault_id == "shallow_depth" && f.verdict == Verdict::Yes));

        // With min_votes = 2: one clean vote + one contradicting vote -> Disputed.
        let req_clean = valid_req(&rubric, "needs_work", "model_b");
        let sub_clean = submission_from_req(&req_clean, &rubric, "agent:2", vec![]);
        let (st2, _, _) = resolve_consensus(&[sub, sub_clean], &code_faults, 2);
        assert_eq!(st2, LabelStatus::Disputed);

        // LLM fault with optional code_rule cross-check contradicting LLM verdict.
        let mut rubric_x = rubric.clone();
        rubric_x.faults[3].code_rule = Some(crate::rubrics::CodeFaultRule {
            metric: "primary_min_deg".to_string(),
            op: crate::rubrics::ComparisonOp::Gt,
            threshold: 105.0,
            explanation_template: "Depth rule".to_string(),
        });
        let mut req_x = valid_req(&rubric_x, "needs_work", "model_c");
        req_x.faults.iter_mut().find(|f| f.fault_id == rubric_x.faults[3].id).unwrap().verdict = Verdict::No;
        let code_f_x = evaluate_code_faults(&rubric_x, &task.rep, &cm.metrics);
        let cx = compute_contradictions(&req_x, &rubric_x, &code_f_x, &task.rep, &cm.metrics);
        assert_eq!(cx.len(), 1, "LLM 'no' contradicts cross-check rule (metric fault present): {cx:?}");
    }

    #[test]
    fn consensus_agreeing_and_disagreeing_votes() {
        let rubric = test_rubric();
        let task = test_task("vid_test_r0");
        let cm = test_card_metrics(90.0);
        let code_faults = evaluate_code_faults(&rubric, &task.rep, &cm.metrics);

        // Two agreeing votes (mix of yes+cant_tell agrees on non-cant_tell votes per spec!).
        let mut r1 = valid_req(&rubric, "needs_work", "model_a");
        r1.faults[0].verdict = Verdict::Yes;
        r1.faults[0].evidence_frame = Some(4);
        r1.faults[0].reason = "Knees cave inward at bottom".to_string();
        let mut r2 = valid_req(&rubric, "needs_work", "model_b");
        r2.faults[0].verdict = Verdict::Yes;
        r2.faults[0].evidence_frame = Some(5);
        r2.faults[1].verdict = Verdict::CantTell; // heel_lift cant_tell in r2 vs No in r1 -> non-cant_tell = {No}

        let s1 = submission_from_req(&r1, &rubric, "agent:a", vec![]);
        let s2 = submission_from_req(&r2, &rubric, "agent:b", vec![]);
        let (status, quality, fvs) = resolve_consensus(&[s1.clone(), s2.clone()], &code_faults, 2);
        assert_eq!(status, LabelStatus::Accepted);
        assert_eq!(quality, "needs_work");
        assert_eq!(fault_joints_from_verdicts(&fvs), vec![r1.faults[0].fault_id.clone()]);
        let kv = fvs.iter().find(|f| f.fault_id == r1.faults[0].fault_id).unwrap();
        assert_eq!(kv.verdict, Verdict::Yes);
        assert_eq!(kv.evidence_frame, Some(4));

        // All cant_tell on a fault is agreement and yields cant_tell verdict.
        let mut ra = r1.clone();
        ra.faults[1].verdict = Verdict::CantTell;
        ra.faults[1].evidence_frame = None;
        let mut rb = r2.clone();
        rb.faults[1].verdict = Verdict::CantTell;
        let sa = submission_from_req(&ra, &rubric, "a", vec![]);
        let sb = submission_from_req(&rb, &rubric, "b", vec![]);
        let (st_ct, _, fvs_ct) = resolve_consensus(&[sa, sb], &code_faults, 2);
        assert_eq!(st_ct, LabelStatus::Accepted);
        assert!(fvs_ct.iter().any(|f| f.fault_id == r1.faults[1].fault_id && f.verdict == Verdict::CantTell));

        // Disagree on overall -> Disputed.
        let mut r3 = valid_req(&rubric, "good", "model_c");
        r3.faults[0].verdict = Verdict::Yes;
        r3.faults[0].evidence_frame = Some(4);
        let s3 = submission_from_req(&r3, &rubric, "agent:c", vec![]);
        assert_eq!(resolve_consensus(&[s1.clone(), s3], &code_faults, 2).0, LabelStatus::Disputed);

        // Agree on overall, disagree on one LLM fault (yes vs no) -> Disputed.
        let mut r4 = r1.clone();
        r4.model = "model_d".to_string();
        r4.faults[0].verdict = Verdict::No;
        r4.faults[0].evidence_frame = None;
        let s4 = submission_from_req(&r4, &rubric, "agent:d", vec![]);
        assert_eq!(resolve_consensus(&[s1.clone(), s4], &code_faults, 2).0, LabelStatus::Disputed);

        // Boundaries bad -> Disputed even when overall and faults agree.
        let mut r5 = r1.clone();
        r5.boundaries_ok = false;
        let s5 = submission_from_req(&r5, &rubric, "agent:e", vec![]);
        assert_eq!(resolve_consensus(&[s1.clone(), s5], &code_faults, 2).0, LabelStatus::Disputed);

        // Only 1 of 2 required votes -> Proposed.
        assert_eq!(resolve_consensus(&[s1], &code_faults, 2).0, LabelStatus::Proposed);
    }

    #[test]
    fn idempotent_resubmission_and_actor_model_upsert() {
        let rubric = test_rubric();
        let task = test_task("vid_test_r0");
        let cm = test_card_metrics(90.0);
        let mut labels: Vec<RepLabel> = Vec::new();

        let mut req_a1 = valid_req(&rubric, "good", "model_a");
        req_a1.faults[0].verdict = Verdict::Yes;
        req_a1.faults[0].evidence_frame = Some(3);
        req_a1.notes = "first note".to_string();

        let o1 = apply_submission_to_labels(
            &mut labels,
            &task,
            &cm,
            &rubric,
            &req_a1,
            ApplyParams { actor: "actor_a", min_votes: 2, now_ms: 1000 },
        );
        assert!(!o1.idempotent);
        assert_eq!(o1.label.status, LabelStatus::Proposed);
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].submissions.len(), 1);

        // Exact same submission again (even shuffled fault order) is idempotent.
        let mut req_a1_dup = req_a1.clone();
        req_a1_dup.faults.reverse();
        let o_dup = apply_submission_to_labels(
            &mut labels,
            &task,
            &cm,
            &rubric,
            &req_a1_dup,
            ApplyParams { actor: "actor_a", min_votes: 2, now_ms: 1500 },
        );
        assert!(o_dup.idempotent);
        assert_eq!(labels[0].submissions.len(), 1);
        assert_eq!(labels[0].created_at_ms, 1000);
        assert_eq!(o_dup.submission_id, o1.submission_id);

        // Different answer from SAME (actor, model) updates in place (still 1 vote, not 2).
        let mut req_a1_changed = req_a1.clone();
        req_a1_changed.overall = "needs_work".to_string();
        let o_changed = apply_submission_to_labels(
            &mut labels,
            &task,
            &cm,
            &rubric,
            &req_a1_changed,
            ApplyParams { actor: "actor_a", min_votes: 2, now_ms: 1600 },
        );
        assert!(!o_changed.idempotent);
        assert_eq!(labels[0].submissions.len(), 1);
        assert_eq!(labels[0].status, LabelStatus::Proposed);

        // Second model agrees with updated answer -> Accepted.
        let mut req_b = req_a1_changed.clone();
        req_b.model = "model_b".to_string();
        req_b.actor = Some("actor_b".to_string());
        let o2 = apply_submission_to_labels(
            &mut labels,
            &task,
            &cm,
            &rubric,
            &req_b,
            ApplyParams { actor: "actor_b", min_votes: 2, now_ms: 2000 },
        );
        assert_eq!(o2.label.status, LabelStatus::Accepted);
        assert_eq!(o2.label.quality, "needs_work");
        assert_eq!(o2.label.source, LabelSource::Agent);
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].submissions.len(), 2);
        assert_eq!(labels[0].fault_joints, o2.label.fault_verdicts.iter().filter(|f| f.verdict == Verdict::Yes).map(|f| f.fault_id.clone()).collect::<Vec<_>>());

        // A disabled auto_label LLM fault does not block submission when omitted.
        let mut rubric_disabled = rubric.clone();
        let last_llm = rubric_disabled.active_llm_fault_ids().pop().unwrap();
        rubric_disabled.faults.iter_mut().find(|f| f.id == last_llm).unwrap().auto_label_enabled = false;
        let mut req_short = valid_req(&rubric_disabled, "good", "model_c");
        req_short.faults.retain(|f| f.fault_id != last_llm);
        assert!(validate_submission(&req_short, &task, &cm, Some(&rubric_disabled)).is_empty());
    }

    #[test]
    fn lease_expiry_and_queue_skipping_rules() {
        let cards = vec![
            json!({"rep_id": "vid_1_r0", "exercise_id": "squat", "card_sha256": "sha_card_1"}),
            json!({"rep_id": "vid_1_r1", "exercise_id": "squat", "card_sha256": "sha_card_2"}),
            json!({"rep_id": "vid_2_r0", "exercise_id": "bird_dog", "card_sha256": "sha_card_3"}),
        ];
        let mut leases = BTreeMap::new();
        let mut labels: Vec<RepLabel> = Vec::new();
        let mk_params = |actor: &str, model: &str, now: u64, ex: Option<&str>| LeaseParams {
            actor: actor.to_string(),
            model: model.to_string(),
            exercise_id: ex.map(str::to_string),
            now_ms: now,
            lease_secs: 300, // 300 s = 300_000 ms
            min_votes: 2,
        };

        // Exercise filter works.
        let bd = lease_next_task(&mut leases, &cards, &labels, &mk_params("A", "m1", 0, Some("bird_dog")))
            .expect("bird_dog task available");
        assert_eq!(bd.lease.rep_id, "vid_2_r0");
        assert_eq!(bd.votes_so_far, 0);
        assert_eq!(bd.votes_needed, 2);

        // A/m1 leases vid_1_r0 at t=0.
        let l1 = lease_next_task(&mut leases, &cards, &labels, &mk_params("A", "m1", 0, None))
            .expect("first lease granted");
        assert_eq!(l1.lease.rep_id, "vid_1_r0");
        assert_eq!(l1.lease.expires_at_ms, 300_000);

        // B/m2 cannot take vid_1_r0 or vid_2_r0 (both leased by A/m1) -> gets vid_1_r1.
        let l2 = lease_next_task(&mut leases, &cards, &labels, &mk_params("B", "m2", 1000, None))
            .expect("second task available");
        assert_eq!(l2.lease.rep_id, "vid_1_r1");

        // B/m2 finds nothing else (all 3 leased, B already holds r1? B holds r1 with m2, re-asks -> renews r1).
        let l2_renew = lease_next_task(&mut leases, &cards, &labels, &mk_params("B", "m2", 2000, None));
        // B already leased r1 (non-expired lease from same B/m2 renews r1), so it gets r1.
        assert!(l2_renew.is_some_and(|t| t.lease.rep_id == "vid_1_r1"));

        // A/m3 (different model under same actor A) cannot grab vid_1_r0 (held by A/m1).
        // All cards leased -> A/m3 gets None.
        assert!(lease_next_task(&mut leases, &cards, &labels, &mk_params("A", "m3", 3000, None)).is_none());

        // At t=300_001 all original leases expire -> A/m3 can now claim vid_1_r0.
        let l3 = lease_next_task(&mut leases, &cards, &labels, &mk_params("A", "m3", 300_001, None))
            .expect("expired lease can be claimed by another actor/model");
        assert_eq!(l3.lease.rep_id, "vid_1_r0");

        // Fresh map: simulate A/m1 having submitted 1 vote (Proposed label) and lease released.
        let mut leases2 = BTreeMap::new();
        let task = test_task("vid_1_r0");
        let cm = test_card_metrics(90.0);
        let rubric = test_rubric();
        let cards_one = vec![json!({"rep_id": "vid_1_r0", "exercise_id": "squat", "card_sha256": "sha_card_1"})];
        let req_a = valid_req(&rubric, "good", "m1");
        apply_submission_to_labels(
            &mut labels,
            &task,
            &cm,
            &rubric,
            &req_a,
            ApplyParams { actor: "A", min_votes: 2, now_ms: 10 },
        );
        labels.retain(|l| l.rep_id.as_deref() == Some("vid_1_r0"));

        // A/m1 is skipped because they already voted on this card.
        assert!(lease_next_task(&mut leases2, &cards_one, &labels, &mk_params("A", "m1", 20, None)).is_none());
        // B/m2 is offered the Proposed rep for the 2nd vote, with votes_so_far = 1.
        let second = lease_next_task(&mut leases2, &cards_one, &labels, &mk_params("B", "m2", 21, None))
            .expect("second model can claim proposed rep");
        assert_eq!(second.votes_so_far, 1);

        // Once label is Disputed or Accepted or Gold, nobody gets it from queue.
        for terminal in [LabelStatus::Accepted, LabelStatus::Disputed, LabelStatus::Gold] {
            labels[0].status = terminal;
            assert!(lease_next_task(&mut leases2, &cards_one, &labels, &mk_params("C", "m3", 500_000, None)).is_none());
        }
    }
}

