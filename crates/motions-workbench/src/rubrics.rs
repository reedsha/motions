//! Exercise rubrics as versioned JSON data (`<repo_root>/rubrics/<exercise_id>.json`).
//!
//! Code measures numeric angle/symmetry/tempo rules (`FaultDecider::Code`), while
//! the LLM judges faults that need clinical visual inspection (`FaultDecider::Llm`).
//! An `Llm` fault may also carry an optional `code_rule` used only as a cross-check.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use motions_core::{ANGLE_STEMS, RepMetrics, RepSegment, SignalStats};
use serde::{Deserialize, Serialize};

pub use crate::state::{FaultDecider, Verdict};
use crate::state::AppState;

/// Scalar metric names supported in `CodeFaultRule::metric` in addition to
/// `<angle>_min_deg`, `<angle>_max_deg`, and `<angle>_range_deg`.
pub const SCALAR_METRICS: [&str; 16] = [
    "primary_min_deg",
    "primary_max_deg",
    "primary_range_deg",
    "duration_ms",
    "descent_ms",
    "ascent_ms",
    "torso_tilt_max_deg",
    "torso_tilt_min_deg",
    "torso_tilt_range_deg",
    "knee_lr_diff_deg",
    "hip_lr_diff_deg",
    "shoulder_lr_diff_deg",
    "elbow_lr_diff_deg",
    "direction_reversals",
    "low_confidence_fraction",
    "primary_rom_deg",
];

/// Statistic suffixes accepted for named-signal `code_rule.metric` values
/// (`<signal_name>.<stat>`).
pub const SIGNAL_STATS: [&str; 5] = ["min", "max", "mean", "std", "range"];

/// Returns true when `name` is a valid named-signal key (`^[a-z][a-z0-9_]*$`).
pub fn is_valid_signal_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Splits a `<signal_name>.<stat>` metric into its signal name and statistic suffix.
/// Returns `None` when the metric is not in named-signal form.
pub fn parse_signal_stat_metric(metric: &str) -> Option<(&str, &str)> {
    let (name, stat) = metric.rsplit_once('.')?;
    if is_valid_signal_name(name) && SIGNAL_STATS.contains(&stat) {
        Some((name, stat))
    } else {
        None
    }
}

fn default_auto_label_enabled() -> bool {
    true
}

fn default_top_n() -> usize {
    3
}

/// Deterministic reference-profile deviation rule for a `code` fault.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceDeviationRule {
    pub threshold_pct: f32,
    #[serde(default = "default_top_n")]
    pub top_n: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_rep_id: Option<String>,
}

/// One feature's measured deviation from the reference pose profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureDeviation {
    pub feature: String,
    pub measured: f32,
    pub reference: f32,
    pub diff_pct: f32,
}

/// Summary of comparing a segment pose profile against a reference pose profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceComparisonSummary {
    pub deviation_pct: f32,
    pub comparable_features: usize,
    pub top_deviations: Vec<FeatureDeviation>,
}

/// Comparison operator for a numeric code rule (`gt`, `gte`, `lt`, `lte`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComparisonOp {
    Gt,
    Gte,
    Lt,
    Lte,
}

impl ComparisonOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gt => "gt",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::Lte => "lte",
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Self::Gt => ">",
            Self::Gte => ">=",
            Self::Lt => "<",
            Self::Lte => "<=",
        }
    }

    pub fn apply(self, value: f32, threshold: f32) -> bool {
        match self {
            Self::Gt => value > threshold,
            Self::Gte => value >= threshold,
            Self::Lt => value < threshold,
            Self::Lte => value <= threshold,
        }
    }
}

/// Deterministic numeric rule used for `code` faults and cross-checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeFaultRule {
    pub metric: String,
    pub op: ComparisonOp,
    pub threshold: f32,
    pub explanation_template: String,
}

/// Canonical 12 body-part joint fault targets shared by training and ONNX `joint_fault_logits`.
pub const TARGET_JOINT_NAMES: [&str; 12] = motions_inference::judging::JOINT_FAULT_NAMES;

/// One fault checklist entry inside an exercise rubric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubricFault {
    pub id: String,
    pub title: String,
    pub description: String,
    pub decided_by: FaultDecider,
    #[serde(default)]
    pub required_views: Vec<String>,
    #[serde(default)]
    pub focus_phases: Vec<String>,
    #[serde(default)]
    pub code_rule: Option<CodeFaultRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_rule: Option<ReferenceDeviationRule>,
    #[serde(default)]
    pub good_example: Option<String>,
    #[serde(default)]
    pub bad_example: Option<String>,
    #[serde(default = "default_auto_label_enabled")]
    pub auto_label_enabled: bool,
    /// Joint fault targets this rubric fault maps to during training (`yes` verdict).
    /// - `None` (key omitted): legacy/unset mapping — training falls back to `RUBRIC_FAULT_TO_JOINTS`
    ///   (and reports unmapped custom fault IDs).
    /// - `Some(vec![])` (explicit `[]`): intentional zero-joint target.
    /// - `Some(joints)`: explicit canonical joint targets (subset of `TARGET_JOINT_NAMES`).
    ///
    /// `None` is skipped on serialization so an omitted key is never turned into `[]` on round-trip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_joints: Option<Vec<String>>,
}

/// Versioned form rubric for one exercise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rubric {
    pub exercise_id: String,
    pub rubric_version: String,
    pub title: String,
    pub summary: String,
    pub faults: Vec<RubricFault>,
}

impl Rubric {
    pub fn validate(&self) -> Result<()> {
        if self.exercise_id.trim().is_empty() {
            bail!("rubric exercise_id must not be empty");
        }
        if self.rubric_version.trim().is_empty() {
            bail!("rubric rubric_version must not be empty");
        }
        if self.title.trim().is_empty() {
            bail!("rubric title must not be empty");
        }
        if self.faults.is_empty() {
            bail!("rubric '{}' must define at least one fault", self.exercise_id);
        }

        let mut seen_ids = BTreeSet::new();
        for (idx, fault) in self.faults.iter().enumerate() {
            if fault.id.trim().is_empty() {
                bail!("rubric fault[{idx}] id must not be empty");
            }
            if !seen_ids.insert(fault.id.as_str()) {
                bail!("duplicate fault id '{}' in rubric '{}'", fault.id, self.exercise_id);
            }
            for view in &fault.required_views {
                if !matches!(view.as_str(), "side" | "front" | "other") {
                    bail!(
                        "fault '{}' has invalid required view '{}' (expected side, front, or other)",
                        fault.id,
                        view
                    );
                }
            }
            if let Some(joints) = &fault.target_joints {
                let mut seen_joints = BTreeSet::new();
                for joint in joints {
                    if !TARGET_JOINT_NAMES.contains(&joint.as_str()) {
                        bail!(
                            "fault '{}' target_joints contains invalid joint '{}' (expected one of the 12 core body joints)",
                            fault.id,
                            joint
                        );
                    }
                    if !seen_joints.insert(joint.as_str()) {
                        bail!(
                            "fault '{}' target_joints has duplicate joint '{}'",
                            fault.id,
                            joint
                        );
                    }
                }
            }
            if fault.decided_by == FaultDecider::Code
                && (fault.code_rule.is_some() == fault.reference_rule.is_some())
            {
                bail!(
                    "fault '{}' has decided_by='code' and must define exactly one of code_rule or reference_rule",
                    fault.id
                );
            }
            if fault.decided_by == FaultDecider::Llm && fault.reference_rule.is_some() {
                bail!(
                    "fault '{}' has decided_by='llm' and must not define reference_rule",
                    fault.id
                );
            }
            if let Some(rule) = &fault.code_rule {
                if !is_valid_metric(&rule.metric) {
                    bail!(
                        "fault '{}' code_rule has unknown metric '{}'",
                        fault.id,
                        rule.metric
                    );
                }
                if !rule.threshold.is_finite() {
                    bail!(
                        "fault '{}' code_rule threshold must be finite (got {})",
                        fault.id,
                        rule.threshold
                    );
                }
            }
            if let Some(rule) = &fault.reference_rule {
                if !rule.threshold_pct.is_finite()
                    || rule.threshold_pct <= 0.0
                    || rule.threshold_pct > 500.0
                {
                    bail!(
                        "fault '{}' reference_rule threshold_pct must be finite and in (0, 500] (got {})",
                        fault.id,
                        rule.threshold_pct
                    );
                }
                if !(1..=10).contains(&rule.top_n) {
                    bail!(
                        "fault '{}' reference_rule top_n must be between 1 and 10 (got {})",
                        fault.id,
                        rule.top_n
                    );
                }
            }
        }
        Ok(())
    }

    pub fn fault(&self, fault_id: &str) -> Option<&RubricFault> {
        self.faults.iter().find(|f| f.id == fault_id)
    }

    /// Fault IDs that LLM reviewers are expected to vote on.
    pub fn active_llm_fault_ids(&self) -> Vec<String> {
        self.faults
            .iter()
            .filter(|f| f.decided_by == FaultDecider::Llm && f.auto_label_enabled)
            .map(|f| f.id.clone())
            .collect()
    }
}

/// Returns true when `metric` is a supported measurable field name.
pub fn is_valid_metric(metric: &str) -> bool {
    if SCALAR_METRICS.contains(&metric) {
        return true;
    }
    for stem in ANGLE_STEMS {
        if metric == format!("{stem}_min_deg")
            || metric == format!("{stem}_max_deg")
            || metric == format!("{stem}_range_deg")
        {
            return true;
        }
    }
    parse_signal_stat_metric(metric).is_some()
}

fn finite_opt(v: f32) -> Option<f32> {
    v.is_finite().then_some(v)
}

fn angle_stat_value(metrics: &RepMetrics, stem: &str, stat: &str) -> Option<f32> {
    let key = format!("{stem}_deg");
    let range = metrics.per_angle.get(&key)?;
    match stat {
        "min" => finite_opt(range.min),
        "max" => finite_opt(range.max),
        "range" => finite_opt(range.range),
        _ => None,
    }
}

/// Reads a measurable metric value from `RepSegment` / `RepMetrics`, returning `None` when unavailable.
pub fn metric_value(metric: &str, segment: &RepSegment, metrics: &RepMetrics) -> Option<f32> {
    match metric {
        "primary_min_deg" => return finite_opt(segment.primary_min_deg),
        "primary_max_deg" => return finite_opt(segment.primary_max_deg),
        "primary_range_deg" | "primary_rom_deg" => {
            return finite_opt(segment.primary_max_deg - segment.primary_min_deg);
        }
        "duration_ms" => return finite_opt(metrics.duration_ms as f32),
        "descent_ms" => return finite_opt(metrics.descent_ms as f32),
        "ascent_ms" => return finite_opt(metrics.ascent_ms as f32),
        "torso_tilt_min_deg" => return angle_stat_value(metrics, "torso_tilt", "min"),
        "torso_tilt_max_deg" => return angle_stat_value(metrics, "torso_tilt", "max"),
        "torso_tilt_range_deg" => return angle_stat_value(metrics, "torso_tilt", "range"),
        "knee_lr_diff_deg" => return metrics.left_right_diff_deg.knee_deg.and_then(finite_opt),
        "hip_lr_diff_deg" => return metrics.left_right_diff_deg.hip_deg.and_then(finite_opt),
        "shoulder_lr_diff_deg" => {
            return metrics.left_right_diff_deg.shoulder_deg.and_then(finite_opt);
        }
        "elbow_lr_diff_deg" => return metrics.left_right_diff_deg.elbow_deg.and_then(finite_opt),
        "direction_reversals" => {
            return finite_opt(metrics.smoothness.direction_reversals as f32);
        }
        "low_confidence_fraction" => return finite_opt(metrics.low_confidence_fraction),
        _ => {}
    }

    for stem in ANGLE_STEMS {
        if metric == format!("{stem}_min_deg") {
            return angle_stat_value(metrics, stem, "min");
        }
        if metric == format!("{stem}_max_deg") {
            return angle_stat_value(metrics, stem, "max");
        }
        if metric == format!("{stem}_range_deg") {
            return angle_stat_value(metrics, stem, "range");
        }
    }
    None
}

fn signal_stat_value(stats: &SignalStats, stat: &str) -> Option<f32> {
    match stat {
        "min" => finite_opt(stats.min),
        "max" => finite_opt(stats.max),
        "mean" => finite_opt(stats.mean),
        "std" => finite_opt(stats.std),
        "range" => finite_opt(stats.range),
        _ => None,
    }
}

/// Reads `<signal_name>.<stat>` from `signal_stats` first, otherwise falls back to the
/// existing scalar/angle metric map.
pub fn metric_value_with_signals(
    metric: &str,
    segment: &RepSegment,
    metrics: &RepMetrics,
    signal_stats: &BTreeMap<String, SignalStats>,
) -> Option<f32> {
    if let Some((name, stat)) = parse_signal_stat_metric(metric)
        && let Some(stats) = signal_stats.get(name)
    {
        return signal_stat_value(stats, stat);
    }
    metric_value(metric, segment, metrics)
}

fn primary_signal_stats(segment: &RepSegment) -> SignalStats {
    let min = segment.primary_min_deg;
    let max = segment.primary_max_deg;
    SignalStats {
        min,
        max,
        mean: (min + max) / 2.0,
        std: 0.0,
        range: max - min,
    }
}

fn fmt_num(v: f32) -> String {
    if v.fract().abs() < 1e-3 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// One deterministic code-fault result on a specific rep card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeFaultEvaluation {
    pub fault_id: String,
    pub decided_by: FaultDecider,
    pub verdict: Verdict, // yes | no | cant_tell
    pub metric: String,
    pub measured_value: Option<f32>,
    pub threshold: Option<f32>,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deviations: Vec<FeatureDeviation>,
}

/// Denominator floor (in percentage-point terms) for one pose-profile feature:
/// 15.0 degrees for the 8 canonical angle features, 0.15 for torso-scaled ratios.
fn reference_feature_floor(feature: &str) -> f32 {
    if ANGLE_STEMS.contains(&feature) {
        15.0
    } else {
        0.15
    }
}

/// Compares a segment pose profile against a reference pose profile.
///
/// Requires at least 4 comparable features present (with finite values) in both maps.
/// Uses a per-feature-type denominator floor so near-zero side-view width ratios cannot
/// blow up the unweighted mean deviation.
pub fn compare_pose_profiles(
    segment_profile: &BTreeMap<String, f32>,
    reference_profile: &BTreeMap<String, f32>,
    top_n: usize,
) -> Result<ReferenceComparisonSummary, String> {
    let mut deviations = Vec::new();
    for (feature, &measured) in segment_profile {
        let Some(&reference) = reference_profile.get(feature) else {
            continue;
        };
        if !measured.is_finite() || !reference.is_finite() {
            continue;
        }
        let floor = reference_feature_floor(feature);
        let diff_pct = 100.0 * (measured - reference).abs() / reference.abs().max(floor);
        deviations.push(FeatureDeviation {
            feature: feature.clone(),
            measured,
            reference,
            diff_pct,
        });
    }
    if deviations.len() < 4 {
        return Err("too few comparable features (<4)".to_string());
    }
    let comparable_features = deviations.len();
    let deviation_pct =
        deviations.iter().map(|d| d.diff_pct).sum::<f32>() / comparable_features as f32;
    deviations.sort_by(|a, b| {
        b.diff_pct
            .total_cmp(&a.diff_pct)
            .then_with(|| a.feature.cmp(&b.feature))
    });
    deviations.truncate(top_n);
    Ok(ReferenceComparisonSummary {
        deviation_pct,
        comparable_features,
        top_deviations: deviations,
    })
}

fn evaluate_reference_rule(
    fault: &RubricFault,
    rule: &ReferenceDeviationRule,
    reference_profile: Option<&BTreeMap<String, f32>>,
    segment_profile: Option<&BTreeMap<String, f32>>,
) -> CodeFaultEvaluation {
    let metric = "reference_deviation_pct".to_string();
    let (Some(reference_profile), Some(segment_profile)) = (reference_profile, segment_profile)
    else {
        return CodeFaultEvaluation {
            fault_id: fault.id.clone(),
            decided_by: FaultDecider::Code,
            verdict: Verdict::CantTell,
            metric,
            measured_value: None,
            threshold: Some(rule.threshold_pct),
            reason: format!(
                "Cannot compare reference pose profile for '{}': missing reference or segment profile.",
                fault.id
            ),
            deviations: Vec::new(),
        };
    };
    match compare_pose_profiles(segment_profile, reference_profile, rule.top_n) {
        Err(err) => CodeFaultEvaluation {
            fault_id: fault.id.clone(),
            decided_by: FaultDecider::Code,
            verdict: Verdict::CantTell,
            metric,
            measured_value: None,
            threshold: Some(rule.threshold_pct),
            reason: format!("Cannot compare reference pose profile for '{}': {err}.", fault.id),
            deviations: Vec::new(),
        },
        Ok(summary) => {
            let holds = summary.deviation_pct > rule.threshold_pct;
            let verdict = if holds { Verdict::Yes } else { Verdict::No };
            let top_text = if summary.top_deviations.is_empty() {
                "none".to_string()
            } else {
                summary
                    .top_deviations
                    .iter()
                    .map(|d| {
                        format!(
                            "{} {:.1}% (measured {:.2}, reference {:.2})",
                            d.feature, d.diff_pct, d.measured, d.reference
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let reason = format!(
                "Reference deviation {:.1}% (threshold {:.1}%); top deviations: {}. [reference rule: {} -> {}]",
                summary.deviation_pct,
                rule.threshold_pct,
                top_text,
                if holds { "fault present" } else { "fault not present" },
                if holds { "yes" } else { "no" }
            );
            CodeFaultEvaluation {
                fault_id: fault.id.clone(),
                decided_by: FaultDecider::Code,
                verdict,
                metric,
                measured_value: Some(summary.deviation_pct),
                threshold: Some(rule.threshold_pct),
                reason,
                deviations: summary.top_deviations,
            }
        }
    }
}

fn evaluate_rule(
    fault_id: &str,
    rule: &CodeFaultRule,
    segment: &RepSegment,
    metrics: &RepMetrics,
    signal_stats: &BTreeMap<String, SignalStats>,
) -> CodeFaultEvaluation {
    let measured =
        metric_value_with_signals(&rule.metric, segment, metrics, signal_stats)
            .filter(|v| v.is_finite());
    match measured {
        Some(val) => {
            let holds = rule.op.apply(val, rule.threshold);
            let verdict = if holds { Verdict::Yes } else { Verdict::No };
            let val_s = fmt_num(val);
            let th_s = fmt_num(rule.threshold);
            let mut reason = rule
                .explanation_template
                .replace("{value}", &val_s)
                .replace("{threshold}", &th_s)
                .replace("{metric}", &rule.metric);
            if !rule.explanation_template.contains("{value}") {
                reason.push_str(&format!(" Measured value is {val_s} (threshold {th_s})."));
            }
            reason.push_str(&format!(
                " [code rule: {} {} {} -> {}]",
                rule.metric,
                rule.op.symbol(),
                th_s,
                if holds { "fault present" } else { "fault not present" }
            ));
            CodeFaultEvaluation {
                fault_id: fault_id.to_string(),
                decided_by: FaultDecider::Code,
                verdict,
                metric: rule.metric.clone(),
                measured_value: Some(val),
                threshold: Some(rule.threshold),
                reason,
                deviations: Vec::new(),
            }
        }
        None => CodeFaultEvaluation {
            fault_id: fault_id.to_string(),
            decided_by: FaultDecider::Code,
            verdict: Verdict::CantTell,
            metric: rule.metric.clone(),
            measured_value: None,
            threshold: Some(rule.threshold),
            reason: format!(
                "Cannot measure '{}' from this rep's keypoints (missing or low-confidence joints), so '{}' cannot be decided by code.",
                rule.metric, fault_id
            ),
            deviations: Vec::new(),
        },
    }
}

/// Deterministically evaluates every `decided_by == Code` fault in rubric order,
/// resolving `<signal_name>.<stat>` metrics against `signal_stats` and comparing
/// pose profiles for `reference_rule` faults when both profiles are available.
pub fn evaluate_code_faults_full(
    rubric: &Rubric,
    segment: &RepSegment,
    metrics: &RepMetrics,
    signal_stats: &BTreeMap<String, SignalStats>,
    reference_profile: Option<&BTreeMap<String, f32>>,
    segment_profile: Option<&BTreeMap<String, f32>>,
) -> Vec<CodeFaultEvaluation> {
    let mut out = Vec::new();
    for fault in &rubric.faults {
        if fault.decided_by != FaultDecider::Code {
            continue;
        }
        if let Some(rule) = &fault.code_rule {
            out.push(evaluate_rule(
                &fault.id,
                rule,
                segment,
                metrics,
                signal_stats,
            ));
        } else if let Some(rule) = &fault.reference_rule {
            out.push(evaluate_reference_rule(
                fault,
                rule,
                reference_profile,
                segment_profile,
            ));
        } else {
            out.push(CodeFaultEvaluation {
                fault_id: fault.id.clone(),
                decided_by: FaultDecider::Code,
                verdict: Verdict::CantTell,
                metric: String::new(),
                measured_value: None,
                threshold: None,
                reason: format!(
                    "Code fault '{}' has no code_rule or reference_rule configured.",
                    fault.id
                ),
                deviations: Vec::new(),
            });
        }
    }
    out
}

/// Deterministically evaluates every `decided_by == Code` fault in rubric order,
/// resolving `<signal_name>.<stat>` metrics against `signal_stats`.
pub fn evaluate_code_faults_with_signals(
    rubric: &Rubric,
    segment: &RepSegment,
    metrics: &RepMetrics,
    signal_stats: &BTreeMap<String, SignalStats>,
) -> Vec<CodeFaultEvaluation> {
    evaluate_code_faults_full(rubric, segment, metrics, signal_stats, None, None)
}

/// Deterministically evaluates every `decided_by == Code` fault in rubric order.
///
/// Builds signal stats for `"primary"` from the segment's primary min/max angles so
/// existing callers keep working unchanged.
pub fn evaluate_code_faults(
    rubric: &Rubric,
    segment: &RepSegment,
    metrics: &RepMetrics,
) -> Vec<CodeFaultEvaluation> {
    let mut signal_stats = BTreeMap::new();
    signal_stats.insert("primary".to_string(), primary_signal_stats(segment));
    evaluate_code_faults_with_signals(rubric, segment, metrics, &signal_stats)
}

/// Checks whether an LLM verdict directly contradicts an optional `code_rule` cross-check.
/// Returns a human-readable contradiction explanation, or `None` when there is no
/// contradiction, no `code_rule`, the verdict is `cant_tell`, or the metric is unavailable.
pub fn check_code_rule_contradiction(
    fault_id: &str,
    rule: Option<&CodeFaultRule>,
    answer: Verdict,
    segment: &RepSegment,
    metrics: &RepMetrics,
) -> Option<String> {
    let rule = rule?;
    if answer == Verdict::CantTell {
        return None;
    }
    let val = metric_value(&rule.metric, segment, metrics).filter(|v| v.is_finite())?;
    let rule_fault_present = rule.op.apply(val, rule.threshold);
    let contradicts = (answer == Verdict::Yes && !rule_fault_present)
        || (answer == Verdict::No && rule_fault_present);
    if !contradicts {
        return None;
    }
    Some(format!(
        "fault '{fault_id}' verdict '{}' contradicts code rule ({} {} {} gave measured {})",
        answer.as_str(),
        rule.metric,
        rule.op.symbol(),
        fmt_num(rule.threshold),
        fmt_num(val)
    ))
}

/// Loads and validates all `*.json` rubric files in `dir`, keyed by `exercise_id` in a `BTreeMap`.
/// A non-existent directory yields an empty map; corrupt or invalid files return an error.
pub fn load_rubrics_from_dir(dir: &Path) -> Result<BTreeMap<String, Rubric>> {
    let mut out = BTreeMap::new();
    if !dir.exists() {
        return Ok(out);
    }
    if !dir.is_dir() {
        bail!("rubrics path is not a directory: {}", dir.display());
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read rubrics dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("json") {
            files.push(path);
        }
    }
    files.sort();

    for path in files {
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("read rubric file {}", path.display()))?;
        let rubric: Rubric = serde_json::from_str(&raw)
            .with_context(|| format!("parse rubric JSON {}", path.display()))?;
        rubric
            .validate()
            .with_context(|| format!("validate rubric {}", path.display()))?;
        if out.contains_key(&rubric.exercise_id) {
            bail!(
                "duplicate rubric for exercise_id '{}' in {}",
                rubric.exercise_id,
                dir.display()
            );
        }
        out.insert(rubric.exercise_id.clone(), rubric);
    }
    Ok(out)
}

/// Returns true when `exercise_id` is a safe single-path component (no separators/traversal).
pub fn is_safe_rubric_id(exercise_id: &str) -> bool {
    !exercise_id.is_empty()
        && exercise_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Per-file error entry for rubrics that failed to parse or validate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RubricLoadError {
    pub file: String,
    pub error: String,
}

/// Loads and validates all `*.json` rubric files in `dir`, skipping invalid files instead of
/// failing every rubric because of one broken custom file. Returns the valid map plus per-file errors.
pub fn load_rubrics_resilient(rubrics_dir: &Path) -> (BTreeMap<String, Rubric>, Vec<RubricLoadError>) {
    let mut out = BTreeMap::new();
    let mut errors = Vec::new();
    if !rubrics_dir.is_dir() {
        return (out, errors);
    }
    let entries = match fs::read_dir(rubrics_dir) {
        Ok(e) => e,
        Err(err) => {
            errors.push(RubricLoadError {
                file: rubrics_dir.display().to_string(),
                error: format!("read rubrics dir: {err}"),
            });
            return (out, errors);
        }
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();

    for path in files {
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string());
        let parsed = fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|raw| serde_json::from_str::<Rubric>(&raw).map_err(|e| e.to_string()))
            .and_then(|r| {
                r.validate().map_err(|e| format!("{e:#}"))?;
                Ok(r)
            });
        match parsed {
            Ok(r) => {
                if out.contains_key(&r.exercise_id) {
                    errors.push(RubricLoadError {
                        file: file_name,
                        error: format!("duplicate rubric for exercise_id '{}' (keeping first)", r.exercise_id),
                    });
                } else {
                    out.insert(r.exercise_id.clone(), r);
                }
            }
            Err(error) => errors.push(RubricLoadError { file: file_name, error }),
        }
    }
    (out, errors)
}

/// Loads a single rubric by `exercise_id` from `rubrics_dir` (returns `None` if absent).
///
/// Resilient to unrelated broken files: reads `<exercise_id>.json` directly when present, and
/// otherwise scans files for a matching inner `exercise_id` while ignoring invalid files.
pub fn load_rubric(rubrics_dir: &Path, exercise_id: &str) -> Result<Option<Rubric>> {
    if !is_safe_rubric_id(exercise_id) {
        return Ok(None);
    }
    if !rubrics_dir.is_dir() {
        return Ok(None);
    }
    let direct = rubrics_dir.join(format!("{exercise_id}.json"));
    if direct.is_file() {
        let raw = fs::read_to_string(&direct)
            .with_context(|| format!("read rubric file {}", direct.display()))?;
        let rubric: Rubric = serde_json::from_str(&raw)
            .with_context(|| format!("parse rubric JSON {}", direct.display()))?;
        rubric
            .validate()
            .with_context(|| format!("validate rubric {}", direct.display()))?;
        if rubric.exercise_id != exercise_id {
            bail!(
                "rubric file {} declares exercise_id '{}' (expected '{}')",
                direct.display(),
                rubric.exercise_id,
                exercise_id
            );
        }
        return Ok(Some(rubric));
    }
    let (all, _) = load_rubrics_resilient(rubrics_dir);
    Ok(all.get(exercise_id).cloned())
}

fn humanize_exercise_id(exercise_id: &str) -> String {
    exercise_id
        .split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Lists valid rubrics for `GET /api/rubrics` (keeps the JSON array response shape).
pub async fn list_rubrics(State(state): State<AppState>) -> Response {
    let dir = state.repo_root.join("rubrics");
    let res = tokio::task::spawn_blocking(move || {
        let (map, errors) = load_rubrics_resilient(&dir);
        (map, errors)
    })
    .await;
    match res {
        Ok((map, errors)) => {
            for err in &errors {
                eprintln!("warning: skipping invalid rubric {}: {}", err.file, err.error);
            }
            let list: Vec<Rubric> = map.into_values().collect();
            Json(list).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("rubric loader task failed: {e}") })),
        )
            .into_response(),
    }
}

/// `GET /api/exercises`: dynamic exercise catalog combining rubrics, imported training videos,
/// and saved labels, with per-rubric load errors so clients never need hardcoded exercise lists.
pub async fn list_exercises(State(state): State<AppState>) -> Response {
    let dir = state.repo_root.join("rubrics");
    let (rubrics, errors) = match tokio::task::spawn_blocking(move || load_rubrics_resilient(&dir)).await
    {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": format!("rubric loader task failed: {e}") })),
            )
                .into_response();
        }
    };
    let idx = state.index.read().await;
    let mut clip_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ids: BTreeSet<String> = rubrics.keys().cloned().collect();
    for v in &idx.videos {
        let ex = v.exercise_id.trim();
        if !ex.is_empty() {
            *clip_counts.entry(ex.to_string()).or_insert(0) += 1;
            ids.insert(ex.to_string());
        }
    }
    for l in &idx.labels {
        let ex = l.exercise_id.trim();
        if !ex.is_empty() {
            ids.insert(ex.to_string());
        }
    }
    let items: Vec<serde_json::Value> = ids
        .into_iter()
        .map(|id| {
            let r = rubrics.get(&id);
            let detection_supported = matches!(id.as_str(), "squat" | "glute_bridge" | "bird_dog");
            let title = r
                .map(|r| r.title.clone())
                .unwrap_or_else(|| humanize_exercise_id(&id));
            serde_json::json!({
                "exercise_id": id,
                "title": title,
                "has_rubric": r.is_some(),
                "rubric_version": r.map(|r| r.rubric_version.clone()),
                "detection_supported": detection_supported,
                "clip_count": clip_counts.get(&id).copied().unwrap_or(0),
            })
        })
        .collect();
    Json(serde_json::json!({
        "exercises": items,
        "rubric_errors": errors,
    }))
    .into_response()
}

pub async fn get_rubric(
    State(state): State<AppState>,
    AxumPath(exercise_id): AxumPath<String>,
) -> Response {
    let dir = state.repo_root.join("rubrics");
    let want = exercise_id.clone();
    let res = tokio::task::spawn_blocking(move || load_rubric(&dir, &want)).await;
    match res {
        Ok(Ok(Some(rubric))) => Json(rubric).into_response(),
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("No rubric found for exercise_id '{exercise_id}'") })),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("failed to load rubric '{exercise_id}': {e:#}") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("rubric loader task failed: {e}") })),
        )
            .into_response(),
    }
}

/// Updates `auto_label_enabled` for a single LLM-decided fault in `<rubrics_dir>/<exercise>.json`
/// atomically (validating the full rubric before writing).
pub fn set_fault_auto_label_enabled(
    rubrics_dir: &Path,
    exercise_id: &str,
    fault_id: &str,
    enabled: bool,
) -> std::result::Result<serde_json::Value, (StatusCode, String)> {
    if !rubrics_dir.is_dir() {
        return Err((
            StatusCode::NOT_FOUND,
            format!("Rubrics directory not found: {}", rubrics_dir.display()),
        ));
    }
    let mut target_path: Option<PathBuf> = None;
    let entries = fs::read_dir(rubrics_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("read rubrics dir: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && val.get("exercise_id").and_then(|v| v.as_str()) == Some(exercise_id)
        {
            target_path = Some(p);
            break;
        }
    }
    let Some(path) = target_path else {
        return Err((
            StatusCode::NOT_FOUND,
            format!("No rubric found for exercise_id '{exercise_id}'"),
        ));
    };

    let raw = fs::read_to_string(&path).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("read rubric {}: {e}", path.display()),
        )
    })?;
    let mut doc: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("parse rubric {}: {e}", path.display()),
        )
    })?;

    let mut found = false;
    let mut updated_fault: Option<serde_json::Value> = None;
    let mut previous: Option<bool> = None;
    if let Some(arr) = doc.get_mut("faults").and_then(|v| v.as_array_mut()) {
        for f in arr.iter_mut() {
            if f.get("id").and_then(|v| v.as_str()) != Some(fault_id) {
                continue;
            }
            found = true;
            if f.get("decided_by").and_then(|v| v.as_str()) != Some("llm") {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Fault '{fault_id}' in rubric '{exercise_id}' is code-decided; auto_label_enabled only applies to LLM-decided faults."
                    ),
                ));
            }
            previous = Some(
                f.get("auto_label_enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            f["auto_label_enabled"] = serde_json::json!(enabled);
            updated_fault = Some(f.clone());
            break;
        }
    }
    if !found {
        return Err((
            StatusCode::NOT_FOUND,
            format!("Fault '{fault_id}' not found in rubric '{exercise_id}'"),
        ));
    }

    let parsed: Rubric = serde_json::from_value(doc.clone()).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("updated rubric failed schema parse: {e}"),
        )
    })?;
    parsed.validate().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("updated rubric failed validation: {e}"),
        )
    })?;

    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(&doc).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("serialize rubric: {e}"),
        )
    })?;
    fs::write(&tmp, bytes).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("write {}: {e}", tmp.display()),
        )
    })?;
    fs::rename(&tmp, &path).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("rename {} -> {}: {e}", tmp.display(), path.display()),
        )
    })?;

    Ok(serde_json::json!({
        "exercise_id": parsed.exercise_id,
        "rubric_version": parsed.rubric_version,
        "fault_id": fault_id,
        "previous_auto_label_enabled": previous,
        "auto_label_enabled": enabled,
        "fault": updated_fault,
    }))
}

#[derive(Debug, Deserialize)]
pub struct SetRubricFaultRequest {
    pub auto_label_enabled: bool,
}

pub async fn set_rubric_fault(
    State(state): State<AppState>,
    AxumPath((exercise_id, fault_id)): AxumPath<(String, String)>,
    payload: Result<Json<SetRubricFaultRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("invalid rubric fault update body: {e}") })),
            )
                .into_response();
        }
    };
    let dir = state.repo_root.join("rubrics");
    let enabled = req.auto_label_enabled;
    let res = tokio::task::spawn_blocking(move || {
        set_fault_auto_label_enabled(&dir, &exercise_id, &fault_id, enabled)
    })
    .await;
    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err((status, msg))) => (status, Json(serde_json::json!({ "error": msg }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("rubric update task failed: {e}") })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motions_core::{AngleRange, PeakLeftRightDiff, RepSmoothness};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    fn valid_squat_rubric() -> Rubric {
        load_rubric(&repo_root().join("rubrics"), "squat")
            .expect("load squat")
            .expect("squat exists")
    }

    fn sample_segment() -> RepSegment {
        RepSegment {
            index: 0,
            start_ms: 0,
            peak_ms: 500,
            end_ms: 1000,
            start_frame: 0,
            peak_frame: 15,
            end_frame: 30,
            primary_signal: "mean_knee_deg".to_string(),
            primary_min_deg: 95.0,
            primary_max_deg: 172.0,
        }
    }

    fn sample_metrics() -> RepMetrics {
        let mut per_angle = BTreeMap::new();
        per_angle.insert(
            "torso_tilt_deg".to_string(),
            AngleRange {
                min: 5.0,
                max: 52.0,
                range: 47.0,
            },
        );
        RepMetrics {
            duration_ms: 1000,
            descent_ms: 500,
            ascent_ms: 500,
            per_angle,
            left_right_diff_deg: PeakLeftRightDiff {
                knee_deg: Some(18.0),
                hip_deg: None,
                shoulder_deg: Some(4.0),
                elbow_deg: None,
            },
            smoothness: RepSmoothness {
                direction_reversals: 2,
                normalized_mean_abs_jerk: 1.2,
            },
            low_confidence_fraction: 0.0,
        }
    }

    #[test]
    fn all_three_starter_rubrics_load_and_validate() {
        let dir = repo_root().join("rubrics");
        let all = load_rubrics_from_dir(&dir).expect("load all rubrics");
        assert!(all.contains_key("squat"));
        assert!(all.contains_key("glute_bridge"));
        assert!(all.contains_key("bird_dog"));

        for (id, rubric) in &all {
            rubric.validate().expect("valid starter rubric");
            assert_eq!(rubric.exercise_id.as_str(), id.as_str());
            assert_eq!(rubric.rubric_version, "1.0.0");
            let code_count = rubric
                .faults
                .iter()
                .filter(|f| f.decided_by == FaultDecider::Code)
                .count();
            let llm_count = rubric
                .faults
                .iter()
                .filter(|f| f.decided_by == FaultDecider::Llm)
                .count();
            assert!(code_count >= 2, "{id} needs >=2 code faults, got {code_count}");
            assert!(llm_count >= 2, "{id} needs >=2 llm faults, got {llm_count}");
            assert!(!rubric.active_llm_fault_ids().is_empty());
            for f in &rubric.faults {
                let joints = f
                    .target_joints
                    .as_ref()
                    .unwrap_or_else(|| panic!("starter fault {} has target_joints", f.id));
                assert!(!joints.is_empty(), "starter fault {} has non-empty target_joints", f.id);
                for j in joints {
                    assert!(TARGET_JOINT_NAMES.contains(&j.as_str()));
                }
            }
        }

        // Direct JSON round-trip keeps fault decider strings as "code" and "llm".
        let raw = fs::read_to_string(dir.join("squat.json")).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(val["faults"][0]["decided_by"], serde_json::json!("code"));
        assert_eq!(val["faults"][3]["decided_by"], serde_json::json!("llm"));
        let auto_default: RubricFault = serde_json::from_value(serde_json::json!({
            "id": "some_llm_fault",
            "title": "Some LLM fault",
            "description": "Description long enough.",
            "decided_by": "llm",
            "required_views": ["side"]
        }))
        .expect("auto_label_enabled defaults to true");
        assert!(auto_default.auto_label_enabled);
        assert_eq!(auto_default.target_joints, None);
    }

    #[test]
    fn target_joints_tristate_serde_roundtrip_preserves_omitted_vs_explicit_empty() {
        let omitted_json = serde_json::json!({
            "id": "legacy_heel_lift",
            "title": "Heel lift",
            "description": "Heels rise off the floor.",
            "decided_by": "llm"
        });
        let omitted: RubricFault = serde_json::from_value(omitted_json).unwrap();
        assert_eq!(omitted.target_joints, None);
        let ser_omitted = serde_json::to_value(&omitted).unwrap();
        assert!(ser_omitted.get("target_joints").is_none(), "omitted target_joints must stay omitted: {ser_omitted}");

        let explicit_empty: RubricFault = serde_json::from_value(serde_json::json!({
            "id": "qualitative_only",
            "title": "Qualitative only",
            "description": "Intentionally unmapped.",
            "decided_by": "llm",
            "target_joints": []
        }))
        .unwrap();
        assert_eq!(explicit_empty.target_joints, Some(Vec::new()));
        let ser_empty = serde_json::to_value(&explicit_empty).unwrap();
        assert_eq!(ser_empty["target_joints"], serde_json::json!([]));

        let explicit_list: RubricFault = serde_json::from_value(serde_json::json!({
            "id": "knee_cave",
            "title": "Knee cave",
            "description": "Knees cave inward.",
            "decided_by": "llm",
            "target_joints": ["left_knee"]
        }))
        .unwrap();
        assert_eq!(explicit_list.target_joints.as_deref(), Some(&["left_knee".to_string()][..]));
        let ser_list = serde_json::to_value(&explicit_list).unwrap();
        assert_eq!(ser_list["target_joints"], serde_json::json!(["left_knee"]));
    }

    #[test]
    fn target_joints_rejects_unknown_and_duplicate_joints() {
        let base = valid_squat_rubric();
        let mut r = base.clone();
        r.faults[0].target_joints = Some(vec!["torso_magic".to_string()]);
        assert!(r.validate().is_err());

        r.faults[0].target_joints = None;
        assert!(r.validate().is_ok(), "omitted target_joints is valid");
        r.faults[0].target_joints = Some(Vec::new());
        assert!(r.validate().is_ok(), "explicit empty target_joints is valid");

        let mut r = base;
        r.faults[0].target_joints = Some(vec!["left_knee".to_string(), "left_knee".to_string()]);
        let err = r.validate().expect_err("duplicate target joint rejected");
        assert!(err.to_string().contains("duplicate joint"), "{err}");
    }

    #[test]
    fn resilient_rubric_loading_isolates_bad_files_and_safe_ids() {
        let base_dir = std::env::temp_dir().join(format!("motions_rubrics_resilient_{}", std::process::id()));
        let dir = base_dir.join("rubrics");
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(
            repo_root().join("rubrics/squat.json"),
            dir.join("squat.json"),
        )
        .unwrap();
        fs::write(dir.join("broken.json"), "{ this is not json").unwrap();
        fs::write(
            dir.join("named_differently.json"),
            serde_json::json!({
                "exercise_id": "custom_pose",
                "rubric_version": "1.0.0",
                "title": "Custom Pose",
                "summary": "Custom pose rubric.",
                "faults": [{
                    "id": "custom_fault",
                    "title": "Custom fault",
                    "description": "Custom fault description.",
                    "decided_by": "llm",
                    "target_joints": ["left_wrist"]
                }]
            })
            .to_string(),
        )
        .unwrap();

        // Unrelated broken file does not break single-rubric loads or list.
        assert!(load_rubric(&dir, "squat").unwrap().is_some());
        let custom = load_rubric(&dir, "custom_pose").unwrap().expect("found by inner exercise_id");
        assert_eq!(
            custom.faults[0].target_joints,
            Some(vec!["left_wrist".to_string()])
        );

        let (map, errors) = load_rubrics_resilient(&dir);
        assert_eq!(map.len(), 2);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].file, "broken.json");

        // Path traversal / unsafe IDs never read outside rubrics dir.
        assert!(load_rubric(&dir, "../squat").unwrap().is_none());
        assert!(load_rubric(&dir, "a/b").unwrap().is_none());

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn rubric_validation_rejects_bad_entries() {
        let base = valid_squat_rubric();

        let mut r = base.clone();
        r.exercise_id = "  ".into();
        assert!(r.validate().is_err());

        let mut r = base.clone();
        r.rubric_version = "".into();
        assert!(r.validate().is_err());

        let mut r = base.clone();
        r.title = "".into();
        assert!(r.validate().is_err());

        let mut r = base.clone();
        r.faults.clear();
        assert!(r.validate().is_err());

        let mut r = base.clone();
        r.faults[1].id = r.faults[0].id.clone();
        let err = r.validate().expect_err("duplicate fault ID rejected");
        assert!(err.to_string().contains("duplicate fault id"), "{err}");

        let mut r = base.clone();
        r.faults[0].code_rule = None;
        assert!(r.validate().is_err(), "code fault without code_rule rejected");

        let mut r = base.clone();
        r.faults[0].required_views = vec!["top_down".into()];
        assert!(r.validate().is_err(), "invalid required view rejected");

        let mut r = base.clone();
        r.faults[0].code_rule.as_mut().unwrap().metric = "vibes_score".into();
        assert!(r.validate().is_err(), "unknown metric rejected");

        let mut r = base.clone();
        r.faults[0].code_rule.as_mut().unwrap().threshold = f32::NAN;
        assert!(r.validate().is_err(), "NaN threshold rejected");

        let mut r = base.clone();
        r.faults[0].id = "".into();
        assert!(r.validate().is_err(), "empty fault ID rejected");

        let mut r = base.clone();
        r.faults[3].required_views = vec!["back".into()];
        assert!(r.validate().is_err(), "invalid LLM fault required view rejected");

        // Code fault with optional extra code_rule on an LLM fault is allowed.
        let mut r = base.clone();
        r.faults[3].code_rule = Some(CodeFaultRule {
            metric: "primary_min_deg".to_string(),
            op: ComparisonOp::Gt,
            threshold: 105.0,
            explanation_template: "Cross-check {value}".to_string(),
        });
        assert!(r.validate().is_ok());
    }

    #[test]
    fn reference_deviation_rule_validation_enforces_xor_and_llm_rejection() {
        let base = valid_squat_rubric();
        let reference_rule = ReferenceDeviationRule {
            threshold_pct: 25.0,
            top_n: 3,
            reference_rep_id: None,
        };

        // Code fault with only reference_rule is valid.
        let mut r = base.clone();
        r.faults[0].code_rule = None;
        r.faults[0].reference_rule = Some(reference_rule.clone());
        r.validate().expect("code fault with reference_rule valid");

        // Code fault with both rules is rejected.
        let mut r = base.clone();
        r.faults[0].reference_rule = Some(reference_rule.clone());
        assert!(r.validate().is_err(), "both code_rule and reference_rule rejected");

        // Code fault with neither rule is rejected.
        let mut r = base.clone();
        r.faults[0].code_rule = None;
        assert!(r.validate().is_err(), "code fault with neither rule rejected");

        // LLM fault carrying reference_rule is rejected even with code_rule.
        let mut r = base.clone();
        r.faults[3].reference_rule = Some(reference_rule.clone());
        let err = r.validate().expect_err("llm + reference_rule rejected");
        assert!(err.to_string().contains("reference_rule"), "{err}");

        // Bad thresholds.
        for bad in [0.0_f32, -1.0, 500.1, f32::NAN, f32::INFINITY] {
            let mut r = base.clone();
            r.faults[0].code_rule = None;
            r.faults[0].reference_rule = Some(ReferenceDeviationRule {
                threshold_pct: bad,
                ..reference_rule.clone()
            });
            assert!(r.validate().is_err(), "threshold {bad} rejected");
        }

        // Bad top_n.
        for bad in [0_usize, 11] {
            let mut r = base.clone();
            r.faults[0].code_rule = None;
            r.faults[0].reference_rule = Some(ReferenceDeviationRule {
                top_n: bad,
                ..reference_rule.clone()
            });
            assert!(r.validate().is_err(), "top_n {bad} rejected");
        }

        // Defaults and optional reference_rep_id round-trip.
        let defaulted: ReferenceDeviationRule =
            serde_json::from_value(serde_json::json!({"threshold_pct": 10.0})).unwrap();
        assert_eq!(defaulted.top_n, 3);
        assert_eq!(defaulted.reference_rep_id, None);
    }

    #[test]
    fn compare_pose_profiles_uses_floor_and_reports_top_deviations() {
        let mut reference = BTreeMap::new();
        let mut segment = BTreeMap::new();
        for stem in ANGLE_STEMS {
            reference.insert(stem.to_string(), 90.0);
            segment.insert(stem.to_string(), 100.0);
        }
        // Near-zero side-view shoulder width ratio: without the 0.15 floor this would be enormous.
        reference.insert("shoulder_width".to_string(), 0.01);
        segment.insert("shoulder_width".to_string(), 0.01);

        let summary = compare_pose_profiles(&segment, &reference, 3).unwrap();
        assert_eq!(summary.comparable_features, 9);
        assert_eq!(summary.top_deviations.len(), 3);
        assert!(summary.deviation_pct.is_finite());
        // Angle diff: 100*10/90 ≈ 11.11; width ratio diff is 0.
        let expected_angle = 100.0 * 10.0 / 90.0;
        let expected_mean = (8.0 * expected_angle + 0.0) / 9.0;
        assert!((summary.deviation_pct - expected_mean).abs() < 1e-3, "{}", summary.deviation_pct);
        assert!(summary.top_deviations.iter().all(|d| d.diff_pct <= expected_angle + 1e-4));

        // Huge absolute ratio deviation with tiny reference is capped by the 0.15 floor.
        let mut ref2 = reference.clone();
        let mut seg2 = segment.clone();
        ref2.insert("hip_width".to_string(), 0.0);
        seg2.insert("hip_width".to_string(), 0.15);
        let summary2 = compare_pose_profiles(&seg2, &ref2, 10).unwrap();
        let hip = summary2
            .top_deviations
            .iter()
            .find(|d| d.feature == "hip_width")
            .unwrap();
        assert!((hip.diff_pct - 100.0).abs() < 1e-4, "floored diff {}", hip.diff_pct);

        // Too few comparable features -> error.
        let tiny_seg = BTreeMap::from([
            ("left_knee".to_string(), 90.0),
            ("right_knee".to_string(), 90.0),
            ("left_hip".to_string(), 90.0),
        ]);
        let err = compare_pose_profiles(&tiny_seg, &reference, 3).unwrap_err();
        assert!(err.contains("too few comparable features (<4)"), "{err}");
    }

    #[test]
    fn evaluate_code_faults_full_handles_reference_rules() {
        let rubric = Rubric {
            exercise_id: "custom_ref".to_string(),
            rubric_version: "1.0.0".to_string(),
            title: "Custom Ref".to_string(),
            summary: String::new(),
            faults: vec![RubricFault {
                id: "reference_deviation".to_string(),
                title: "Reference deviation".to_string(),
                description: "Deviates from reference.".to_string(),
                decided_by: FaultDecider::Code,
                required_views: Vec::new(),
                focus_phases: Vec::new(),
                code_rule: None,
                reference_rule: Some(ReferenceDeviationRule {
                    threshold_pct: 20.0,
                    top_n: 2,
                    reference_rep_id: None,
                }),
                good_example: None,
                bad_example: None,
                auto_label_enabled: true,
                target_joints: None,
            }],
        };
        rubric.validate().expect("reference rubric valid");

        let segment = sample_segment();
        let metrics = sample_metrics();
        let signal_stats = BTreeMap::new();

        // Missing profiles -> cant_tell.
        let missing = evaluate_code_faults_full(
            &rubric,
            &segment,
            &metrics,
            &signal_stats,
            None,
            None,
        );
        assert_eq!(missing[0].verdict, Verdict::CantTell);

        let mut reference = BTreeMap::new();
        let mut measured = BTreeMap::new();
        for stem in ANGLE_STEMS {
            reference.insert(stem.to_string(), 90.0);
            measured.insert(stem.to_string(), 90.0);
        }
        reference.insert("shoulder_width".to_string(), 0.25);
        measured.insert("shoulder_width".to_string(), 0.25);
        // All match -> no deviation -> "no".
        let same = evaluate_code_faults_full(
            &rubric,
            &segment,
            &metrics,
            &signal_stats,
            Some(&reference),
            Some(&measured),
        );
        assert_eq!(same[0].verdict, Verdict::No);
        assert_eq!(same[0].measured_value, Some(0.0));

        // Large deviation across multiple features -> "yes" with top deviations recorded.
        measured.insert("left_knee".to_string(), 160.0);
        measured.insert("right_knee".to_string(), 160.0);
        measured.insert("left_hip".to_string(), 160.0);
        measured.insert("right_hip".to_string(), 160.0);
        let deviated = evaluate_code_faults_full(
            &rubric,
            &segment,
            &metrics,
            &signal_stats,
            Some(&reference),
            Some(&measured),
        );
        assert_eq!(deviated[0].verdict, Verdict::Yes);
        assert_eq!(deviated[0].deviations.len(), 2, "top_n = 2");
        assert!(deviated[0].deviations.iter().any(|d| d.feature == "left_knee"));
        assert!(deviated[0].reason.contains('%'));
    }

    #[test]
    fn every_valid_static_metric_returns_finite_and_signal_stats_evaluate() {
        let segment = sample_segment();
        let mut per_angle = BTreeMap::new();
        for stem in ANGLE_STEMS {
            per_angle.insert(
                format!("{stem}_deg"),
                AngleRange {
                    min: 10.0,
                    max: 100.0,
                    range: 90.0,
                },
            );
        }
        per_angle.insert(
            "torso_tilt_deg".to_string(),
            AngleRange {
                min: 5.0,
                max: 40.0,
                range: 35.0,
            },
        );
        let metrics = RepMetrics {
            duration_ms: 1000,
            descent_ms: 500,
            ascent_ms: 500,
            per_angle,
            left_right_diff_deg: PeakLeftRightDiff {
                knee_deg: Some(4.0),
                hip_deg: Some(3.0),
                shoulder_deg: Some(2.0),
                elbow_deg: Some(1.0),
            },
            smoothness: RepSmoothness {
                direction_reversals: 2,
                normalized_mean_abs_jerk: 1.0,
            },
            low_confidence_fraction: 0.0,
        };

        for metric in SCALAR_METRICS {
            assert!(is_valid_metric(metric), "scalar metric {metric} valid");
            let value = metric_value(metric, &segment, &metrics);
            assert!(
                value.is_some_and(|v| v.is_finite()),
                "metric {metric} must evaluate to finite value, got {value:?}"
            );
        }
        for stem in ANGLE_STEMS {
            for suffix in ["min", "max", "range"] {
                let metric = format!("{stem}_{suffix}_deg");
                assert!(is_valid_metric(&metric), "angle metric {metric} valid");
                let value = metric_value(&metric, &segment, &metrics);
                assert!(
                    value.is_some_and(|v| v.is_finite()),
                    "metric {metric} must evaluate to finite value, got {value:?}"
                );
            }
        }

        // Named-signal syntax accepted statically; unknown stat / bad name rejected.
        assert!(is_valid_metric("trunk_sway.mean"));
        assert!(is_valid_metric("primary.max"));
        assert!(!is_valid_metric("trunk_sway.median"));
        assert!(!is_valid_metric("Trunk_Sway.mean"));
        assert!(!is_valid_metric("1trunk.mean"));

        let mut signal_stats = BTreeMap::new();
        signal_stats.insert(
            "trunk_sway".to_string(),
            SignalStats {
                min: 2.0,
                max: 12.0,
                mean: 7.0,
                std: 3.0,
                range: 10.0,
            },
        );
        let rubric = Rubric {
            exercise_id: "custom_hold".to_string(),
            rubric_version: "1.0.0".to_string(),
            title: "Custom Hold".to_string(),
            summary: String::new(),
            faults: vec![
                RubricFault {
                    id: "sway_too_wide".to_string(),
                    title: "Sway too wide".to_string(),
                    description: "Trunk sway range too large.".to_string(),
                    decided_by: FaultDecider::Code,
                    required_views: Vec::new(),
                    focus_phases: Vec::new(),
                    code_rule: Some(CodeFaultRule {
                        metric: "trunk_sway.range".to_string(),
                        op: ComparisonOp::Gt,
                        threshold: 8.0,
                        explanation_template: "Range was {value}.".to_string(),
                    }),
                    reference_rule: None,
                    good_example: None,
                    bad_example: None,
                    auto_label_enabled: true,
                    target_joints: None,
                },
                RubricFault {
                    id: "primary_range_low".to_string(),
                    title: "Primary range low".to_string(),
                    description: "Primary signal range too small.".to_string(),
                    decided_by: FaultDecider::Code,
                    required_views: Vec::new(),
                    focus_phases: Vec::new(),
                    code_rule: Some(CodeFaultRule {
                        metric: "primary.range".to_string(),
                        op: ComparisonOp::Lt,
                        threshold: 50.0,
                        explanation_template: "Primary range was {value}.".to_string(),
                    }),
                    reference_rule: None,
                    good_example: None,
                    bad_example: None,
                    auto_label_enabled: true,
                    target_joints: None,
                },
            ],
        };
        rubric.validate().expect("signal stat metric accepted statically");

        let evals =
            evaluate_code_faults_with_signals(&rubric, &segment, &metrics, &signal_stats);
        let sway = evals
            .iter()
            .find(|e| e.fault_id == "sway_too_wide")
            .unwrap();
        assert_eq!(sway.verdict, Verdict::Yes);
        assert_eq!(sway.measured_value, Some(10.0));

        // 3-arg wrapper populates "primary" from the segment (172 - 95 = 77).
        let primary_evals = evaluate_code_faults(&rubric, &segment, &metrics);
        let primary = primary_evals
            .iter()
            .find(|e| e.fault_id == "primary_range_low")
            .unwrap();
        assert_eq!(primary.verdict, Verdict::No);
        assert_eq!(primary.measured_value, Some(77.0));
    }

    #[test]
    fn comparison_operators_are_exact() {
        assert!(ComparisonOp::Gt.apply(10.0, 9.0));
        assert!(!ComparisonOp::Gt.apply(10.0, 10.0));
        assert!(ComparisonOp::Gte.apply(10.0, 10.0));
        assert!(ComparisonOp::Lt.apply(9.0, 10.0));
        assert!(!ComparisonOp::Lt.apply(10.0, 10.0));
        assert!(ComparisonOp::Lte.apply(10.0, 10.0));
    }

    #[test]
    fn evaluate_code_faults_produces_yes_no_and_cant_tell() {
        let rubric = valid_squat_rubric();
        let seg = sample_segment();
        let metrics = sample_metrics();

        let evals = evaluate_code_faults(&rubric, &seg, &metrics);
        assert_eq!(evals.len(), 3, "squat has 3 code faults");
        assert!(evals.iter().all(|e| e.decided_by == FaultDecider::Code));

        let by_id = |id: &str| evals.iter().find(|e| e.fault_id == id).unwrap();

        // primary_min_deg = 95 <= 105 -> not shallow -> "no".
        let shallow = by_id("shallow_depth");
        assert_eq!(shallow.verdict, Verdict::No);
        assert_eq!(shallow.measured_value, Some(95.0));
        assert!(shallow.reason.contains("95"));

        // torso_tilt_max_deg = 52 > 45 -> excessive lean -> "yes".
        let lean = by_id("excessive_torso_lean");
        assert_eq!(lean.verdict, Verdict::Yes);
        assert_eq!(lean.measured_value, Some(52.0));

        // knee_lr_diff_deg = 18 > 15 -> asymmetry -> "yes".
        let asym = by_id("knee_lr_asymmetry");
        assert_eq!(asym.verdict, Verdict::Yes);

        // Missing metric -> cant_tell.
        let mut missing_metrics = metrics.clone();
        missing_metrics.left_right_diff_deg.knee_deg = None;
        let evals2 = evaluate_code_faults(&rubric, &seg, &missing_metrics);
        let missing = evals2
            .iter()
            .find(|e| e.fault_id == "knee_lr_asymmetry")
            .unwrap();
        assert_eq!(missing.verdict, Verdict::CantTell);
        assert_eq!(missing.measured_value, None);

        // Non-finite segment value -> cant_tell.
        let mut nan_seg = seg.clone();
        nan_seg.primary_min_deg = f32::NAN;
        let evals3 = evaluate_code_faults(&rubric, &nan_seg, &metrics);
        assert_eq!(
            evals3.iter().find(|e| e.fault_id == "shallow_depth").unwrap().verdict,
            Verdict::CantTell
        );
    }

    #[test]
    fn code_rule_cross_check_detects_llm_contradictions() {
        let seg = sample_segment();
        let metrics = sample_metrics();
        // Rule says fault when duration_ms < 800; duration is 1000 -> rule false (fault absent).
        let rule = CodeFaultRule {
            metric: "duration_ms".to_string(),
            op: ComparisonOp::Lt,
            threshold: 800.0,
            explanation_template: "Rushed".to_string(),
        };
        assert!(check_code_rule_contradiction("rushed", Some(&rule), Verdict::No, &seg, &metrics).is_none());
        assert!(
            check_code_rule_contradiction("rushed", Some(&rule), Verdict::Yes, &seg, &metrics)
                .is_some_and(|s| s.contains("rushed"))
        );
        assert!(
            check_code_rule_contradiction("rushed", Some(&rule), Verdict::CantTell, &seg, &metrics)
                .is_none()
        );
        assert!(check_code_rule_contradiction("rushed", None, Verdict::Yes, &seg, &metrics).is_none());

        // Rule says fault when duration_ms > 800 -> rule true; LLM says "no" -> contradiction.
        let rule_gt = CodeFaultRule {
            op: ComparisonOp::Gt,
            ..rule.clone()
        };
        assert!(
            check_code_rule_contradiction("slow", Some(&rule_gt), Verdict::No, &seg, &metrics).is_some()
        );
        assert!(
            check_code_rule_contradiction("slow", Some(&rule_gt), Verdict::Yes, &seg, &metrics).is_none()
        );
    }

    #[test]
    fn load_rubrics_from_dir_handles_missing_and_duplicate_ids() {
        let dir = std::env::temp_dir().join(format!(
            "motions_rubrics_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        assert!(load_rubrics_from_dir(&dir.join("does_not_exist")).unwrap().is_empty());

        let r1 = valid_squat_rubric();
        fs::write(dir.join("a_squat.json"), serde_json::to_vec_pretty(&r1).unwrap()).unwrap();
        fs::write(dir.join("ignore.txt"), b"not json").unwrap();

        let map = load_rubrics_from_dir(&dir).expect("one rubric loads");
        assert_eq!(map.len(), 1);
        assert!(map.contains_key("squat"));

        let mut r2 = valid_squat_rubric();
        r2.rubric_version = "2.0.0".to_string();
        fs::write(dir.join("b_squat.json"), serde_json::to_vec_pretty(&r2).unwrap()).unwrap();
        assert!(
            load_rubrics_from_dir(&dir).is_err(),
            "duplicate exercise_id across files rejected"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_fault_auto_label_enabled_toggles_llm_and_rejects_code_fault() {
        let dir = std::env::temp_dir().join(format!(
            "motions_rubric_toggle_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::copy(repo_root().join("rubrics/squat.json"), dir.join("squat.json")).unwrap();

        let off = set_fault_auto_label_enabled(&dir, "squat", "knee_valgus", false)
            .expect("disable llm fault");
        assert_eq!(off["previous_auto_label_enabled"], serde_json::json!(true));
        assert_eq!(off["auto_label_enabled"], serde_json::json!(false));
        let reloaded = load_rubric(&dir, "squat").unwrap().unwrap();
        assert!(!reloaded.fault("knee_valgus").unwrap().auto_label_enabled);

        let on = set_fault_auto_label_enabled(&dir, "squat", "knee_valgus", true)
            .expect("re-enable llm fault");
        assert_eq!(on["previous_auto_label_enabled"], serde_json::json!(false));
        assert_eq!(on["auto_label_enabled"], serde_json::json!(true));
        let reloaded2 = load_rubric(&dir, "squat").unwrap().unwrap();
        assert!(reloaded2.fault("knee_valgus").unwrap().auto_label_enabled);

        let code_err = set_fault_auto_label_enabled(&dir, "squat", "shallow_depth", false)
            .expect_err("code fault must be rejected");
        assert_eq!(code_err.0, StatusCode::BAD_REQUEST);

        let missing_err = set_fault_auto_label_enabled(&dir, "squat", "no_such_fault", true)
            .expect_err("unknown fault must return 404");
        assert_eq!(missing_err.0, StatusCode::NOT_FOUND);

        let _ = fs::remove_dir_all(&dir);
    }
}
