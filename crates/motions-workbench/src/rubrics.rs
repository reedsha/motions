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
use motions_core::{RepMetrics, RepSegment};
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

const ANGLE_STEMS: [&str; 9] = [
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "torso_tilt",
];

fn default_auto_label_enabled() -> bool {
    true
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
    #[serde(default)]
    pub good_example: Option<String>,
    #[serde(default)]
    pub bad_example: Option<String>,
    #[serde(default = "default_auto_label_enabled")]
    pub auto_label_enabled: bool,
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
            if fault.decided_by == FaultDecider::Code && fault.code_rule.is_none() {
                bail!(
                    "fault '{}' has decided_by='code' and must define a code_rule",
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
    false
}

fn finite_opt(v: f32) -> Option<f32> {
    v.is_finite().then_some(v)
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
        if metric == format!("{stem}_min_deg")
            || metric == format!("{stem}_max_deg")
            || metric == format!("{stem}_range_deg")
        {
            let key = format!("{stem}_deg");
            let range = metrics.per_angle.get(&key)?;
            if metric == format!("{stem}_min_deg") {
                return finite_opt(range.min);
            }
            if metric == format!("{stem}_max_deg") {
                return finite_opt(range.max);
            }
            return finite_opt(range.range);
        }
    }
    None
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
}

fn evaluate_rule(fault_id: &str, rule: &CodeFaultRule, segment: &RepSegment, metrics: &RepMetrics) -> CodeFaultEvaluation {
    let measured = metric_value(&rule.metric, segment, metrics).filter(|v| v.is_finite());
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
        },
    }
}

/// Deterministically evaluates every `decided_by == Code` fault in rubric order.
pub fn evaluate_code_faults(
    rubric: &Rubric,
    segment: &RepSegment,
    metrics: &RepMetrics,
) -> Vec<CodeFaultEvaluation> {
    let mut out = Vec::new();
    for fault in &rubric.faults {
        if fault.decided_by != FaultDecider::Code {
            continue;
        }
        match &fault.code_rule {
            Some(rule) => out.push(evaluate_rule(&fault.id, rule, segment, metrics)),
            None => out.push(CodeFaultEvaluation {
                fault_id: fault.id.clone(),
                decided_by: FaultDecider::Code,
                verdict: Verdict::CantTell,
                metric: String::new(),
                measured_value: None,
                threshold: None,
                reason: format!("Code fault '{}' has no code_rule configured.", fault.id),
            }),
        }
    }
    out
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

/// Loads a single rubric by `exercise_id` from `rubrics_dir` (returns `None` if absent).
pub fn load_rubric(rubrics_dir: &Path, exercise_id: &str) -> Result<Option<Rubric>> {
    let all = load_rubrics_from_dir(rubrics_dir)?;
    Ok(all.get(exercise_id).cloned())
}

// ---------------------------------------------------------------------------
// HTTP handlers
// ---------------------------------------------------------------------------

pub async fn list_rubrics(State(state): State<AppState>) -> Response {
    let dir = state.repo_root.join("rubrics");
    let res = tokio::task::spawn_blocking(move || load_rubrics_from_dir(&dir)).await;
    match res {
        Ok(Ok(map)) => {
            let list: Vec<Rubric> = map.into_values().collect();
            Json(list).into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("failed to load rubrics: {e:#}") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("rubric loader task failed: {e}") })),
        )
            .into_response(),
    }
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
