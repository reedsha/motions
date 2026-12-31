//! Run lineage validation for ADR-038 v2 Slices 2 & 3A/3B/3C.
//!
//! Pure, decoupled validators for multi-strategy run lineage: parent-run
//! cardinality/wrong-session checks, cycle-safe ancestry, inherited training
//! people/epochs, parent compatibility (artifacts, seeing-model SHA, skeleton,
//! bridge version, output spec, architecture family), inference-cost estimates,
//! and the untouched-validation guard. Callers build [`ParentRunInfo`] snapshots
//! from persisted run entries so this module has no dependency on `state.rs`.
//! All rejections use the structured guardrail shape
//! `{error, reason_code, details, suggested_tools}` with zero test-budget use.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// How a new run is derived from existing parent runs (ADR-038 Decision 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStrategy {
    /// Clean initialization; no parents (current behavior, fairest default).
    #[default]
    FromScratch,
    /// Initialize weights from exactly one compatible parent run.
    Continue,
    /// Keep 2+ parent models live and combine calibrated predictions.
    Ensemble,
    /// Average parameters of 2+ compatible parent models (experimental soup).
    WeightAverage,
    /// Train one student from train labels plus 1+ teacher predictions.
    Distill,
}

impl RunStrategy {
    /// Stable snake_case wire name (also the serde representation).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FromScratch => "from_scratch",
            Self::Continue => "continue",
            Self::Ensemble => "ensemble",
            Self::WeightAverage => "weight_average",
            Self::Distill => "distill",
        }
    }

    /// Parses a strategy wire name (case-insensitive, surrounding space trimmed).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "from_scratch" => Some(Self::FromScratch),
            "continue" => Some(Self::Continue),
            "ensemble" => Some(Self::Ensemble),
            "weight_average" => Some(Self::WeightAverage),
            "distill" => Some(Self::Distill),
            _ => None,
        }
    }

    /// Whether this strategy requires usable labeled evidence on people no
    /// ancestor ever trained on (all lineage strategies except `from_scratch`).
    pub fn requires_untouched_val(self) -> bool {
        !matches!(self, Self::FromScratch)
    }

    /// Whether this strategy is executed via the combine door
    /// (`runs_combine`) rather than plain `train_start`.
    pub fn is_combine_strategy(self) -> bool {
        matches!(self, Self::Ensemble | Self::WeightAverage | Self::Distill)
    }

    /// `(min_parents, max_parents)`; `None` max means unbounded above.
    pub fn parent_cardinality(self) -> (usize, Option<usize>) {
        match self {
            Self::FromScratch => (0, Some(0)),
            Self::Continue => (1, Some(1)),
            Self::Ensemble => (2, None),
            Self::WeightAverage => (2, None),
            Self::Distill => (1, None),
        }
    }
}

/// Structured lineage-guard rejection: `{error, reason_code, details, suggested_tools}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageGuardError {
    pub error: String,
    pub reason_code: String,
    pub details: serde_json::Value,
    pub suggested_tools: Vec<serde_json::Value>,
}

impl LineageGuardError {
    /// Renders the guardrail JSON envelope preserved verbatim over HTTP/MCP.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "error": self.error,
            "reason_code": self.reason_code,
            "details": self.details,
            "suggested_tools": self.suggested_tools,
        })
    }
}

fn guard_error(
    reason_code: &str,
    error: String,
    details: serde_json::Value,
    suggested_tools: Vec<serde_json::Value>,
) -> LineageGuardError {
    LineageGuardError {
        error,
        reason_code: reason_code.to_string(),
        details,
        suggested_tools,
    }
}

fn tool_suggestions(names: &[&str]) -> Vec<serde_json::Value> {
    names
        .iter()
        .map(|name| serde_json::json!({ "tool": name }))
        .collect()
}

/// Decoupled snapshot of one persisted run for lineage checks.
///
/// Built by callers from `TrainingRunEntry` plus on-disk artifact probes
/// (checkpoint/ONNX presence, bundle manifest metadata, benchmark report
/// train-people). Keeping this flat struct free of `state.rs` types lets the
/// validator compile and test standalone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParentRunInfo {
    pub run_id: String,
    pub session_id: String,
    pub line_id: String,
    pub run_dir: String,
    pub bundle_dir: String,
    /// Seeing (pose) model identifier, e.g. `movenet_thunder`.
    pub pose_model_id: String,
    /// SHA-256 of the seeing model ONNX, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_version: Option<String>,
    /// Exported ONNX output contract (`output_spec` from the bundle manifest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_spec: Option<serde_json::Value>,
    /// Architecture that produced this run, e.g. `baseline_2_supervised_tcn`.
    pub selected_model: String,
    /// Epochs this run itself trained for.
    pub epochs: u32,
    /// Epochs this run inherited from its own parents at creation time.
    #[serde(default)]
    pub inherited_epochs: u32,
    /// Direct parent run IDs (same Training session), empty for from-scratch runs.
    #[serde(default)]
    pub parent_run_ids: Vec<String>,
    /// People this run actually trained on (including full-train refits).
    #[serde(default)]
    pub train_person_ids: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_combined_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_combined_score: Option<f32>,
    /// Exported judging-model size in bytes (0 when unknown).
    #[serde(default)]
    pub model_bytes: u64,
    /// `best_encoder.pt` checkpoint present under the run artifacts dir.
    #[serde(default)]
    pub has_best_encoder_pt: bool,
    /// Exported `movement_encoder.onnx` present in the run bundle snapshot.
    #[serde(default)]
    pub has_onnx: bool,
    /// True when every contributing dot table used research-only external landmarks.
    #[serde(default)]
    pub external_dots_only: bool,
}

/// Untouched-validation evidence consumed by the lineage val guard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValEvidenceInput {
    /// People with usable labeled val evidence.
    pub val_person_ids: BTreeSet<String>,
    /// Count of usable (accepted/gold) labeled val segments.
    pub val_usable_label_count: usize,
    /// People any parent or ancestor trained on; none may pose as unseen val.
    pub inherited_train_people: BTreeSet<String>,
}

/// Live inference cost estimate for a derived run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceCostEstimate {
    pub model_count: usize,
    pub total_model_bytes: u64,
    /// Relative latency vs. one single model (1.0 unless `ensemble`).
    pub relative_latency_factor: f32,
    pub note: String,
}

/// Full compatibility verdict for a set of requested parents under one strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatibilityReport {
    pub compatible: bool,
    pub strategy: String,
    pub parent_run_ids: Vec<String>,
    /// Sorted intersection of the parents' inclusive ancestry sets.
    pub common_ancestors: Vec<String>,
    /// Sum of `epochs` over the deduplicated ancestor union (each run once).
    pub inherited_epochs_total: u32,
    pub inherited_train_person_ids: Vec<String>,
    pub warnings: Vec<String>,
    pub incompatibilities: Vec<String>,
    pub inference_cost: InferenceCostEstimate,
}

/// Validates requested parent run IDs for `strategy` inside one Training session.
///
/// Checks, in order: exact cardinality (`invalid_parent_cardinality`),
/// duplicates (`duplicate_parent_run`), cross-session tokens such as
/// `session_0002:run_0001` or runs whose `session_id` differs from the
/// connected session (`wrong_session_parent`), and unknown run IDs
/// (`unknown_parent_run`). Returns parent references in requested order.
pub fn parse_and_validate_parents<'a>(
    connected_session_id: &str,
    strategy: RunStrategy,
    requested_parent_ids: &[String],
    all_session_runs: &'a [ParentRunInfo],
) -> Result<Vec<&'a ParentRunInfo>, LineageGuardError> {
    let (min_parents, max_parents) = strategy.parent_cardinality();
    let count_ok = requested_parent_ids.len() >= min_parents
        && max_parents.is_none_or(|max| requested_parent_ids.len() <= max);
    if !count_ok {
        let expectation = match max_parents {
            Some(max) if max == min_parents => format!("exactly {max}"),
            Some(max) => format!("between {min_parents} and {max}"),
            None => format!("at least {min_parents}"),
        };
        return Err(guard_error(
            "invalid_parent_cardinality",
            format!(
                "Strategy '{}' requires {} parent run(s), but {} were requested.",
                strategy.as_str(),
                expectation,
                requested_parent_ids.len()
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "expected_min_parents": min_parents,
                "expected_max_parents": max_parents,
                "requested_count": requested_parent_ids.len(),
                "requested_parent_ids": requested_parent_ids,
            }),
            tool_suggestions(&["runs_list", "pipeline_status"]),
        ));
    }

    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut duplicates: Vec<String> = Vec::new();
    for requested in requested_parent_ids {
        let run_id = split_session_token(requested).1;
        if !seen.insert(run_id) && !duplicates.iter().any(|d| d == run_id) {
            duplicates.push(run_id.to_string());
        }
    }
    if !duplicates.is_empty() {
        return Err(guard_error(
            "duplicate_parent_run",
            format!(
                "Parent run(s) requested more than once for strategy '{}': {}.",
                strategy.as_str(),
                duplicates.join(", ")
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "duplicate_run_ids": duplicates,
                "requested_parent_ids": requested_parent_ids,
            }),
            tool_suggestions(&["runs_list"]),
        ));
    }

    let mut wrong_session: Vec<serde_json::Value> = Vec::new();
    for requested in requested_parent_ids {
        let (token_session, run_id) = split_session_token(requested);
        if let Some(token_session) = token_session
            && token_session != connected_session_id
        {
            wrong_session.push(serde_json::json!({
                "requested": requested,
                "run_id": run_id,
                "session_id": token_session,
            }));
        }
    }
    // Runs present in the slice but owned by another session are also rejected,
    // even when requested with a bare run ID.
    for run in all_session_runs {
        if run.session_id != connected_session_id
            && requested_parent_ids
                .iter()
                .any(|r| split_session_token(r).1 == run.run_id)
            && !wrong_session.iter().any(|w| w["run_id"] == run.run_id)
        {
            wrong_session.push(serde_json::json!({
                "requested": run.run_id,
                "run_id": run.run_id,
                "session_id": run.session_id,
            }));
        }
    }
    if !wrong_session.is_empty() {
        return Err(guard_error(
            "wrong_session_parent",
            format!(
                "Parent run(s) belong to a different Training session than the connected session '{connected_session_id}'; cross-session lineage is not supported."
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "connected_session_id": connected_session_id,
                "wrong_session_parents": wrong_session,
                "requested_parent_ids": requested_parent_ids,
            }),
            tool_suggestions(&[
                "training_sessions_list",
                "experiment_lines_list",
                "runs_list",
            ]),
        ));
    }

    let mut parents: Vec<&ParentRunInfo> = Vec::with_capacity(requested_parent_ids.len());
    let mut unknown: Vec<String> = Vec::new();
    for requested in requested_parent_ids {
        let run_id = split_session_token(requested).1;
        match all_session_runs.iter().find(|r| r.run_id == run_id) {
            Some(run) => parents.push(run),
            None => unknown.push(requested.clone()),
        }
    }
    if !unknown.is_empty() {
        return Err(guard_error(
            "unknown_parent_run",
            format!(
                "Requested parent run(s) not found in Training session '{connected_session_id}': {}.",
                unknown.join(", ")
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "connected_session_id": connected_session_id,
                "unknown_run_ids": unknown,
                "requested_parent_ids": requested_parent_ids,
            }),
            tool_suggestions(&["runs_list"]),
        ));
    }

    Ok(parents)
}

/// Splits an optional `session_id:run_id` token into `(session, run_id)`.
fn split_session_token(requested: &str) -> (Option<&str>, &str) {
    match requested.split_once(':') {
        Some((session, run_id)) if !session.is_empty() && !run_id.is_empty() => {
            (Some(session), run_id)
        }
        _ => (None, requested),
    }
}

/// Inclusive transitive ancestry of `run_id` (itself plus all ancestors).
///
/// Cycle-safe: corrupted parent cycles terminate via the visited set, and
/// parents missing from `all_runs_by_id` are simply not expanded.
pub fn compute_ancestors(
    run_id: &str,
    all_runs_by_id: &BTreeMap<String, &ParentRunInfo>,
) -> BTreeSet<String> {
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<String> = vec![run_id.to_string()];
    while let Some(id) = stack.pop() {
        if visited.contains(&id) {
            continue;
        }
        let Some(info) = all_runs_by_id.get(&id) else {
            continue;
        };
        visited.insert(id.clone());
        for parent_id in &info.parent_run_ids {
            if !visited.contains(parent_id) {
                stack.push(parent_id.clone());
            }
        }
    }
    visited
}

/// Sorted intersection of the parents' inclusive ancestry sets.
pub fn compute_common_ancestors(
    parents: &[&ParentRunInfo],
    all_runs_by_id: &BTreeMap<String, &ParentRunInfo>,
) -> Vec<String> {
    let mut iter = parents.iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    let mut common = compute_ancestors(&first.run_id, all_runs_by_id);
    for parent in iter {
        if common.is_empty() {
            break;
        }
        let ancestry = compute_ancestors(&parent.run_id, all_runs_by_id);
        common.retain(|id| ancestry.contains(id));
    }
    common.into_iter().collect()
}

/// Union of `train_person_ids` across the parents and ALL their ancestors.
///
/// A person any ancestor trained on can never become an "unseen" descendant
/// validation holdout, so leakage checks must use this full union.
pub fn collect_inherited_train_people(
    parents: &[&ParentRunInfo],
    all_runs_by_id: &BTreeMap<String, &ParentRunInfo>,
) -> BTreeSet<String> {
    let mut people: BTreeSet<String> = BTreeSet::new();
    for parent in parents {
        for ancestor_id in compute_ancestors(&parent.run_id, all_runs_by_id) {
            if let Some(ancestor) = all_runs_by_id.get(&ancestor_id) {
                people.extend(ancestor.train_person_ids.iter().cloned());
            }
        }
        // Parents are normally present in the map; include them even if a
        // caller built a partial map, so their own people are never lost.
        people.extend(parent.train_person_ids.iter().cloned());
    }
    people
}

/// Architecture family of a `selected_model` name for weight-averaging checks.
/// Known families (`tcn`/`jepa`/`mae`) match by substring; anything else is
/// its own family (exact name), so unrelated custom models never mix.
fn architecture_family(selected_model: &str) -> String {
    let lowered = selected_model.to_ascii_lowercase();
    for family in ["jepa", "mae", "tcn"] {
        if lowered.contains(family) {
            return family.to_string();
        }
    }
    lowered
}

/// Checks one optional contract field for uniformity across parents and
/// against an expected value, recording incompatibilities/warnings.
fn check_uniform_field(
    field: &str,
    parents: &[&ParentRunInfo],
    value_of: impl Fn(&ParentRunInfo) -> Option<&String>,
    expected: Option<&str>,
    incompatibilities: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    let mut known_values: BTreeSet<&str> = BTreeSet::new();
    for parent in parents {
        match value_of(parent) {
            Some(value) => {
                known_values.insert(value.as_str());
            }
            None => {
                if let Some(expected) = expected {
                    incompatibilities.push(format!(
                        "{field} is unknown for run {} (expected '{expected}').",
                        parent.run_id
                    ));
                } else {
                    warnings.push(format!(
                        "{field} is unknown for run {}; uniformity across parents is unverified.",
                        parent.run_id
                    ));
                }
            }
        }
    }
    match expected {
        Some(expected) => {
            for value in &known_values {
                if *value != expected {
                    incompatibilities.push(format!(
                        "{field} '{value}' does not match expected '{expected}' across parent runs ({}).",
                        parents
                            .iter()
                            .filter(|p| value_of(p).map(String::as_str) == Some(*value))
                            .map(|p| p.run_id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
        }
        None => {
            if known_values.len() > 1 {
                incompatibilities.push(format!(
                    "Parents disagree on {field}: {}.",
                    known_values
                        .iter()
                        .map(|v| format!("'{v}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
    }
}

/// Computes the full compatibility report for `parents` under `strategy`.
///
/// Never fails: every mismatch lands in `incompatibilities` (blocking) with
/// strategy notes in `warnings`; callers gate with
/// [`validate_compatibility_guard`]. `expected_*` values, when provided, are
/// the connected session's current contract (bundle manifest / dot tables).
pub fn check_compatibility(
    strategy: RunStrategy,
    parents: &[&ParentRunInfo],
    all_runs_by_id: &BTreeMap<String, &ParentRunInfo>,
    expected_pose_sha: Option<&str>,
    expected_skeleton: Option<&str>,
    expected_bridge_version: Option<&str>,
) -> CompatibilityReport {
    let mut incompatibilities: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let parent_run_ids: Vec<String> = parents.iter().map(|p| p.run_id.clone()).collect();
    let common_ancestors = compute_common_ancestors(parents, all_runs_by_id);
    let inherited_people = collect_inherited_train_people(parents, all_runs_by_id);

    // Deduplicated ancestor union (parents included) for epoch accounting:
    // shared ancestors count once even with several parents.
    let mut ancestor_union: BTreeSet<String> = BTreeSet::new();
    for parent in parents {
        ancestor_union.extend(compute_ancestors(&parent.run_id, all_runs_by_id));
        ancestor_union.insert(parent.run_id.clone());
    }
    let inherited_epochs_total: u32 = ancestor_union
        .iter()
        .filter_map(|id| all_runs_by_id.get(id).map(|info| info.epochs))
        .sum();

    // Required parent artifacts per strategy.
    for parent in parents {
        match strategy {
            RunStrategy::FromScratch => {}
            RunStrategy::Continue | RunStrategy::WeightAverage => {
                if !parent.has_best_encoder_pt {
                    incompatibilities.push(format!(
                        "Run {} is missing its best_encoder.pt checkpoint, which strategy '{}' requires.",
                        parent.run_id,
                        strategy.as_str()
                    ));
                }
            }
            RunStrategy::Ensemble | RunStrategy::Distill => {
                if !parent.has_best_encoder_pt && !parent.has_onnx {
                    incompatibilities.push(format!(
                        "Run {} has neither best_encoder.pt nor exported movement_encoder.onnx, which strategy '{}' requires.",
                        parent.run_id,
                        strategy.as_str()
                    ));
                }
            }
        }
    }

    // Seeing-model / skeleton / bridge contract uniformity.
    check_uniform_field(
        "pose_model_sha256",
        parents,
        |p| p.pose_model_sha256.as_ref(),
        expected_pose_sha,
        &mut incompatibilities,
        &mut warnings,
    );
    check_uniform_field(
        "skeleton_id",
        parents,
        |p| p.skeleton_id.as_ref(),
        expected_skeleton,
        &mut incompatibilities,
        &mut warnings,
    );
    check_uniform_field(
        "bridge_version",
        parents,
        |p| p.bridge_version.as_ref(),
        expected_bridge_version,
        &mut incompatibilities,
        &mut warnings,
    );

    // Output-spec equality across parents that recorded one.
    let mut distinct_specs: Vec<&serde_json::Value> = Vec::new();
    for parent in parents {
        match &parent.output_spec {
            Some(spec) => {
                if !distinct_specs.contains(&spec) {
                    distinct_specs.push(spec);
                }
            }
            None => {
                if parents.len() > 1 {
                    warnings.push(format!(
                        "output_spec is unknown for run {}; output-contract equality is unverified.",
                        parent.run_id
                    ));
                }
            }
        }
    }
    if distinct_specs.len() > 1 {
        incompatibilities.push(format!(
            "Parents disagree on output_spec ({} distinct output contracts); combining them would mix tensor semantics.",
            distinct_specs.len()
        ));
    }

    // Strategy-specific checks and notes.
    match strategy {
        RunStrategy::FromScratch => {}
        RunStrategy::Continue => {
            warnings.push(
                "Continuation is weight initialization from the parent checkpoint, not an exact optimizer/RNG resume (unless optimizer state was recorded separately)."
                    .to_string(),
            );
        }
        RunStrategy::Ensemble => {
            warnings.push(format!(
                "Ensemble keeps all {} parent models live at inference time (~{}x relative latency/memory); expect higher live inference cost than a single model.",
                parents.len(),
                parents.len()
            ));
        }
        RunStrategy::WeightAverage => {
            let families: BTreeSet<String> = parents
                .iter()
                .map(|p| architecture_family(&p.selected_model))
                .collect();
            if families.len() > 1 {
                incompatibilities.push(format!(
                    "weight_average requires all parents to share one architecture family (found: {}).",
                    families.into_iter().collect::<Vec<_>>().join(", ")
                ));
            }
            if parents.len() >= 2 && common_ancestors.is_empty() {
                warnings.push(
                    "Experimental model soup: parents have no shared ancestor run and may collapse when weights are averaged."
                        .to_string(),
                );
            }
        }
        RunStrategy::Distill => {
            warnings.push(
                "Distillation: teacher predictions must be generated on train-only windows; the distilled student retains 1x inference cost."
                    .to_string(),
            );
        }
    }

    // Research-only external landmarks propagate to any derived bundle.
    let external_parents: Vec<&str> = parents
        .iter()
        .filter(|p| p.external_dots_only)
        .map(|p| p.run_id.as_str())
        .collect();
    if !external_parents.is_empty() {
        warnings.push(format!(
            "Parent run(s) {} used external research-only landmarks (external_dots_only); derived bundles inherit that restriction until landmarks are re-extracted with a registered ONNX seeing model.",
            external_parents.join(", ")
        ));
    }

    let total_model_bytes: u64 = parents.iter().map(|p| p.model_bytes).sum();
    let inference_cost = match strategy {
        RunStrategy::Ensemble => InferenceCostEstimate {
            model_count: parents.len(),
            total_model_bytes,
            relative_latency_factor: if parents.is_empty() {
                1.0
            } else {
                parents.len() as f32
            },
            note: format!(
                "Ensemble runs {} parent models live (~{}x single-model cost); the derived bundle is self-contained.",
                parents.len(),
                parents.len()
            ),
        },
        RunStrategy::Distill => InferenceCostEstimate {
            model_count: 1,
            total_model_bytes,
            relative_latency_factor: 1.0,
            note: "Single distilled student at inference (1x cost); teachers run offline during training on train-only windows."
                .to_string(),
        },
        RunStrategy::Continue => InferenceCostEstimate {
            model_count: 1,
            total_model_bytes,
            relative_latency_factor: 1.0,
            note: "Single continued model at inference (1x cost); continuation is weight initialization, not an exact optimizer/RNG resume."
                .to_string(),
        },
        RunStrategy::WeightAverage => InferenceCostEstimate {
            model_count: 1,
            total_model_bytes,
            relative_latency_factor: 1.0,
            note: "Single averaged model at inference (1x cost).".to_string(),
        },
        RunStrategy::FromScratch => InferenceCostEstimate {
            model_count: 1,
            total_model_bytes,
            relative_latency_factor: 1.0,
            note: "Single model at inference (1x cost).".to_string(),
        },
    };

    CompatibilityReport {
        compatible: incompatibilities.is_empty(),
        strategy: strategy.as_str().to_string(),
        parent_run_ids,
        common_ancestors,
        inherited_epochs_total,
        inherited_train_person_ids: inherited_people.into_iter().collect(),
        warnings,
        incompatibilities,
        inference_cost,
    }
}

/// Gates a [`CompatibilityReport`]: incompatible parents are rejected before
/// any run commit or locked-test evaluation (zero test-budget use).
pub fn validate_compatibility_guard(report: &CompatibilityReport) -> Result<(), LineageGuardError> {
    if report.compatible {
        return Ok(());
    }
    Err(guard_error(
        "incompatible_parent_models",
        format!(
            "{} parent incompatibilit{} block strategy '{}'.",
            report.incompatibilities.len(),
            if report.incompatibilities.len() == 1 {
                "y"
            } else {
                "ies"
            },
            report.strategy
        ),
        serde_json::json!({
            "strategy": report.strategy,
            "parent_run_ids": report.parent_run_ids,
            "incompatibilities": report.incompatibilities,
            "warnings": report.warnings,
            "common_ancestors": report.common_ancestors,
            "inherited_epochs_total": report.inherited_epochs_total,
            "inherited_train_person_ids": report.inherited_train_person_ids,
            "inference_cost": report.inference_cost,
        }),
        tool_suggestions(&["runs_list", "runs_get", "pipeline_status"]),
    ))
}

const VAL_GUARD_TOOLS: &[&str] = &["label_next_task", "label_autolabel", "splits_auto"];

/// Untouched-val guard for lineage strategies (ADR-038 Decision 4).
///
/// `from_scratch` is exempt (existing P3 fallbacks unchanged). Every other
/// strategy needs usable labeled val evidence on people no ancestor trained
/// on: zero usable labels (or no val people) and any val/inherited-train
/// person overlap both fail with `validation_required_for_lineage` naming the
/// offending people, consuming zero locked-test evaluations.
pub fn validate_untouched_val_guard(
    strategy: RunStrategy,
    val_person_ids: &BTreeSet<String>,
    val_usable_label_count: usize,
    inherited_train_people: &BTreeSet<String>,
) -> Result<(), LineageGuardError> {
    if !strategy.requires_untouched_val() {
        return Ok(());
    }

    let overlapping: Vec<String> = val_person_ids
        .intersection(inherited_train_people)
        .cloned()
        .collect();

    if val_usable_label_count == 0 || val_person_ids.is_empty() {
        return Err(guard_error(
            "validation_required_for_lineage",
            format!(
                "Strategy '{}' requires usable untouched labeled validation evidence before lineage training; none is available. No locked-test evaluations were consumed (test budget used: 0). Label validation clips from people no parent trained on, then retry.",
                strategy.as_str()
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "val_person_ids": val_person_ids.iter().collect::<Vec<_>>(),
                "val_usable_label_count": val_usable_label_count,
                "inherited_train_person_ids": inherited_train_people.iter().collect::<Vec<_>>(),
                "overlapping_person_ids": overlapping,
                "test_evaluations_consumed": 0,
                "note": "Continuation/combination candidates must select on untouched val, never locked test; zero test evaluations were consumed.",
            }),
            tool_suggestions(VAL_GUARD_TOOLS),
        ));
    }

    if !overlapping.is_empty() {
        return Err(guard_error(
            "validation_required_for_lineage",
            format!(
                "Validation person(s) {} were already trained on by a parent/ancestor and cannot pose as an untouched holdout for strategy '{}'. No locked-test evaluations were consumed (test budget used: 0).",
                overlapping.join(", "),
                strategy.as_str()
            ),
            serde_json::json!({
                "strategy": strategy.as_str(),
                "val_person_ids": val_person_ids.iter().collect::<Vec<_>>(),
                "val_usable_label_count": val_usable_label_count,
                "inherited_train_person_ids": inherited_train_people.iter().collect::<Vec<_>>(),
                "overlapping_person_ids": overlapping,
                "person_ids": overlapping,
                "test_evaluations_consumed": 0,
                "note": "A person any ancestor trained on can never become an unseen descendant validation holdout; zero test evaluations were consumed.",
            }),
            tool_suggestions(VAL_GUARD_TOOLS),
        ));
    }

    Ok(())
}

/// Convenience wrapper taking a bundled [`ValEvidenceInput`].
pub fn validate_untouched_val_guard_input(
    strategy: RunStrategy,
    input: &ValEvidenceInput,
) -> Result<(), LineageGuardError> {
    validate_untouched_val_guard(
        strategy,
        &input.val_person_ids,
        input.val_usable_label_count,
        &input.inherited_train_people,
    )
}

fn collect_person_ids(value: Option<&serde_json::Value>, out: &mut BTreeSet<String>) {
    if let Some(serde_json::Value::Array(items)) = value {
        for item in items {
            if let Some(person_id) = item.as_str() {
                out.insert(person_id.to_string());
            }
        }
    }
}

/// Best-effort reader of the people one run trained on, from
/// `<run_dir>/artifacts/benchmark_report.json`.
///
/// Unions `selection.refit_person_ids`, `selection.train_person_ids`, and
/// `label_summary.train_person_ids` when present (missing/unreadable file
/// yields an empty set). The union is deliberately conservative: for leakage
/// checks a superset of trained-on people is the safe direction.
pub fn extract_run_train_person_ids(run_dir: &Path) -> BTreeSet<String> {
    let mut people: BTreeSet<String> = BTreeSet::new();
    let report_path = run_dir.join("artifacts").join("benchmark_report.json");
    let Ok(raw) = std::fs::read_to_string(&report_path) else {
        return people;
    };
    let Ok(report) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return people;
    };
    if let Some(selection) = report.get("selection") {
        collect_person_ids(selection.get("refit_person_ids"), &mut people);
        collect_person_ids(selection.get("train_person_ids"), &mut people);
        collect_person_ids(selection.get("fit_person_ids"), &mut people);
    }
    if let Some(label_summary) = report.get("label_summary") {
        collect_person_ids(label_summary.get("train_person_ids"), &mut people);
    }
    people
}

fn manifest_string(manifest: &serde_json::Value, path: &[&str]) -> Option<String> {
    let mut current = manifest;
    for key in path {
        current = current.get(*key)?;
    }
    current.as_str().map(str::to_string)
}

/// Best-effort bundle compatibility metadata from `<bundle_dir>/manifest.json`.
///
/// Returns `(pose_model_sha256, skeleton_id, bridge_version, output_spec,
/// encoder_bytes)`. `encoder_bytes` is the on-disk size of the judging ONNX
/// named by `models.judging.path` (fallback: `movement_encoder.onnx`), or 0
/// when absent. Any missing/unparseable piece yields `None`/0 for that piece.
pub fn read_bundle_compat_meta(
    bundle_dir: &Path,
) -> (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<serde_json::Value>,
    u64,
) {
    let manifest_path = bundle_dir.join("manifest.json");
    let manifest: Option<serde_json::Value> = std::fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());

    let (pose_sha, skeleton_id, bridge_version, output_spec, judging_path) = match &manifest {
        Some(m) => (
            manifest_string(m, &["pose_model_sha256"])
                .or_else(|| manifest_string(m, &["models", "pose", "sha256"])),
            manifest_string(m, &["skeleton_id"]),
            manifest_string(m, &["bridge_version"]),
            m.get("output_spec").filter(|v| !v.is_null()).cloned(),
            manifest_string(m, &["models", "judging", "path"]),
        ),
        None => (None, None, None, None, None),
    };

    let encoder_bytes = judging_path
        .as_deref()
        .map(|name| bundle_dir.join(name))
        .filter(|path| path.is_file())
        .or_else(|| {
            let fallback = bundle_dir.join("movement_encoder.onnx");
            fallback.is_file().then_some(fallback)
        })
        .and_then(|path| std::fs::metadata(&path).ok())
        .map(|m| m.len())
        .unwrap_or(0);

    (
        pose_sha,
        skeleton_id,
        bridge_version,
        output_spec,
        encoder_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

    fn test_parent(run_id: &str, parent_run_ids: &[&str], train_people: &[&str]) -> ParentRunInfo {
        ParentRunInfo {
            run_id: run_id.to_string(),
            session_id: "session_0001".to_string(),
            line_id: "line_0001".to_string(),
            run_dir: format!("data/runs/{run_id}"),
            bundle_dir: format!("data/runs/{run_id}/bundle"),
            pose_model_id: "movenet_thunder".to_string(),
            pose_model_sha256: Some("sha_a".to_string()),
            skeleton_id: Some("coco17".to_string()),
            bridge_version: Some("1".to_string()),
            output_spec: Some(serde_json::json!({"output_spec_version": 1})),
            selected_model: "baseline_2_supervised_tcn".to_string(),
            epochs: 10,
            inherited_epochs: 0,
            parent_run_ids: parent_run_ids.iter().map(|s| s.to_string()).collect(),
            train_person_ids: train_people.iter().map(|s| s.to_string()).collect(),
            val_combined_score: Some(2.0),
            test_combined_score: Some(2.1),
            model_bytes: 1000,
            has_best_encoder_pt: true,
            has_onnx: true,
            external_dots_only: false,
        }
    }

    fn by_id(runs: &[ParentRunInfo]) -> BTreeMap<String, &ParentRunInfo> {
        runs.iter().map(|r| (r.run_id.clone(), r)).collect()
    }

    fn refs(runs: &[ParentRunInfo]) -> Vec<&ParentRunInfo> {
        runs.iter().collect()
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!(
            "motions_lineage_test_{tag}_{}_{n}",
            std::process::id()
        ))
    }

    #[test]
    fn strategy_names_cardinality_and_flags() {
        let all = [
            (
                RunStrategy::FromScratch,
                "from_scratch",
                (0, Some(0)),
                false,
                false,
            ),
            (RunStrategy::Continue, "continue", (1, Some(1)), true, false),
            (RunStrategy::Ensemble, "ensemble", (2, None), true, true),
            (
                RunStrategy::WeightAverage,
                "weight_average",
                (2, None),
                true,
                true,
            ),
            (RunStrategy::Distill, "distill", (1, None), true, true),
        ];
        for (strategy, name, cardinality, needs_val, is_combine) in all {
            assert_eq!(strategy.as_str(), name);
            assert_eq!(strategy.parent_cardinality(), cardinality, "{name}");
            assert_eq!(strategy.requires_untouched_val(), needs_val, "{name}");
            assert_eq!(strategy.is_combine_strategy(), is_combine, "{name}");
            assert_eq!(RunStrategy::parse(name), Some(strategy), "{name}");
            assert_eq!(
                RunStrategy::parse(&name.to_ascii_uppercase()),
                Some(strategy),
                "{name} upper-case"
            );
            assert_eq!(
                serde_json::to_value(strategy).expect("serialize strategy"),
                serde_json::json!(name)
            );
            assert_eq!(
                serde_json::from_value::<RunStrategy>(serde_json::json!(name))
                    .expect("deserialize strategy"),
                strategy
            );
        }
        assert_eq!(RunStrategy::default(), RunStrategy::FromScratch);
        assert_eq!(RunStrategy::parse("bogus"), None);
        assert_eq!(RunStrategy::parse(""), None);
        assert_eq!(
            RunStrategy::parse(" continue "),
            Some(RunStrategy::Continue)
        );
    }

    #[test]
    fn cardinality_rules_for_all_strategies() {
        let runs = vec![
            test_parent("run_0001", &[], &["p1"]),
            test_parent("run_0002", &[], &["p2"]),
            test_parent("run_0003", &[], &["p3"]),
        ];
        let ids = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };

        // from_scratch: exactly zero parents.
        assert!(
            parse_and_validate_parents("session_0001", RunStrategy::FromScratch, &ids(&[]), &runs,)
                .is_ok()
        );
        let err = parse_and_validate_parents(
            "session_0001",
            RunStrategy::FromScratch,
            &ids(&["run_0001"]),
            &runs,
        )
        .expect_err("from_scratch rejects parents");
        assert_eq!(err.reason_code, "invalid_parent_cardinality");

        // continue: exactly one.
        assert!(
            parse_and_validate_parents(
                "session_0001",
                RunStrategy::Continue,
                &ids(&["run_0001"]),
                &runs,
            )
            .is_ok()
        );
        for bad in [&[][..], &["run_0001", "run_0002"][..]] {
            let err =
                parse_and_validate_parents("session_0001", RunStrategy::Continue, &ids(bad), &runs)
                    .expect_err("continue cardinality");
            assert_eq!(err.reason_code, "invalid_parent_cardinality");
        }

        // ensemble / weight_average: at least two.
        for strategy in [RunStrategy::Ensemble, RunStrategy::WeightAverage] {
            assert!(
                parse_and_validate_parents(
                    "session_0001",
                    strategy,
                    &ids(&["run_0001", "run_0002"]),
                    &runs,
                )
                .is_ok()
            );
            assert!(
                parse_and_validate_parents(
                    "session_0001",
                    strategy,
                    &ids(&["run_0001", "run_0002", "run_0003"]),
                    &runs,
                )
                .is_ok()
            );
            let err =
                parse_and_validate_parents("session_0001", strategy, &ids(&["run_0001"]), &runs)
                    .expect_err("combine needs 2+ parents");
            assert_eq!(err.reason_code, "invalid_parent_cardinality");
        }

        // distill: at least one.
        assert!(
            parse_and_validate_parents(
                "session_0001",
                RunStrategy::Distill,
                &ids(&["run_0001"]),
                &runs,
            )
            .is_ok()
        );
        assert!(
            parse_and_validate_parents(
                "session_0001",
                RunStrategy::Distill,
                &ids(&["run_0001", "run_0002"]),
                &runs,
            )
            .is_ok()
        );
        let err =
            parse_and_validate_parents("session_0001", RunStrategy::Distill, &ids(&[]), &runs)
                .expect_err("distill needs 1+ parents");
        assert_eq!(err.reason_code, "invalid_parent_cardinality");
    }

    #[test]
    fn parents_returned_in_requested_order() {
        let runs = vec![
            test_parent("run_0001", &[], &["p1"]),
            test_parent("run_0002", &[], &["p2"]),
        ];
        let requested = vec!["run_0002".to_string(), "run_0001".to_string()];
        let parents =
            parse_and_validate_parents("session_0001", RunStrategy::Ensemble, &requested, &runs)
                .expect("valid parents");
        let ids: Vec<&str> = parents.iter().map(|p| p.run_id.as_str()).collect();
        assert_eq!(ids, vec!["run_0002", "run_0001"]);
    }

    #[test]
    fn duplicate_and_wrong_session_and_unknown_rejected() {
        let mut other_session = test_parent("run_0009", &[], &["p9"]);
        other_session.session_id = "session_0002".to_string();
        let runs = vec![
            test_parent("run_0001", &[], &["p1"]),
            test_parent("run_0002", &[], &["p2"]),
            other_session,
        ];

        let dup = parse_and_validate_parents(
            "session_0001",
            RunStrategy::Ensemble,
            &["run_0001".to_string(), "run_0001".to_string()],
            &runs,
        )
        .expect_err("duplicate parents rejected");
        assert_eq!(dup.reason_code, "duplicate_parent_run");
        assert_eq!(dup.to_json()["reason_code"], "duplicate_parent_run");

        // Cross-session token form.
        let token_err = parse_and_validate_parents(
            "session_0001",
            RunStrategy::Continue,
            &["session_0002:run_0001".to_string()],
            &runs,
        )
        .expect_err("cross-session token rejected");
        assert_eq!(token_err.reason_code, "wrong_session_parent");

        // Bare ID whose record belongs to another session.
        let bare_err = parse_and_validate_parents(
            "session_0001",
            RunStrategy::Continue,
            &["run_0009".to_string()],
            &runs,
        )
        .expect_err("foreign-session run rejected");
        assert_eq!(bare_err.reason_code, "wrong_session_parent");

        // Same-session token form is accepted.
        assert!(
            parse_and_validate_parents(
                "session_0001",
                RunStrategy::Continue,
                &["session_0001:run_0001".to_string()],
                &runs,
            )
            .is_ok()
        );

        let unknown = parse_and_validate_parents(
            "session_0001",
            RunStrategy::Continue,
            &["run_9999".to_string()],
            &runs,
        )
        .expect_err("unknown parent rejected");
        assert_eq!(unknown.reason_code, "unknown_parent_run");
    }

    #[test]
    fn ancestry_is_cycle_safe_and_common_ancestors_intersect() {
        // Diamond: root -> left/right -> join; plus a corrupt A<->B cycle.
        let runs = vec![
            test_parent("run_0001", &[], &["p_root"]),
            test_parent("run_0002", &["run_0001"], &["p_left"]),
            test_parent("run_0003", &["run_0001"], &["p_right"]),
            test_parent("run_0004", &["run_0002", "run_0003"], &["p_join"]),
            test_parent("run_0005", &["run_0006"], &["p_a"]),
            test_parent("run_0006", &["run_0005"], &["p_b"]),
        ];
        let map = by_id(&runs);

        let ancestry = compute_ancestors("run_0004", &map);
        assert_eq!(
            ancestry.iter().cloned().collect::<Vec<_>>(),
            vec!["run_0001", "run_0002", "run_0003", "run_0004"]
        );

        // Cycle terminates and stays within the cycle.
        let cyclic = compute_ancestors("run_0005", &map);
        assert_eq!(
            cyclic.iter().cloned().collect::<Vec<_>>(),
            vec!["run_0005", "run_0006"]
        );

        // Unknown run expands to nothing.
        assert!(compute_ancestors("run_9999", &map).is_empty());

        let left = &runs[1];
        let right = &runs[2];
        let common = compute_common_ancestors(&[left, right], &map);
        assert_eq!(common, vec!["run_0001".to_string()]);

        // No parents -> no common ancestors.
        assert!(compute_common_ancestors(&[], &map).is_empty());
    }

    #[test]
    fn inherited_train_people_union_spans_generations() {
        let runs = vec![
            test_parent("run_0001", &[], &["p_root"]),
            test_parent("run_0002", &["run_0001"], &["p_left"]),
            test_parent("run_0003", &["run_0001"], &["p_right"]),
        ];
        let map = by_id(&runs);

        let people = collect_inherited_train_people(&[&runs[1]], &map);
        assert_eq!(
            people,
            BTreeSet::from(["p_left".to_string(), "p_root".to_string()])
        );

        let both = collect_inherited_train_people(&refs(&runs[1..3]), &map);
        assert_eq!(
            both,
            BTreeSet::from([
                "p_left".to_string(),
                "p_right".to_string(),
                "p_root".to_string(),
            ])
        );

        // Compatibility report carries the same sorted union.
        let report =
            check_compatibility(RunStrategy::Continue, &[&runs[1]], &map, None, None, None);
        assert_eq!(
            report.inherited_train_person_ids,
            vec!["p_left".to_string(), "p_root".to_string()]
        );
        // run_0002 (10 epochs) + run_0001 (10 epochs), each counted once.
        assert_eq!(report.inherited_epochs_total, 20);
    }

    #[test]
    fn compatibility_rejects_mismatched_pose_skeleton_bridge_and_output_spec() {
        let mut good = test_parent("run_0001", &[], &["p1"]);
        let mut bad_sha = test_parent("run_0002", &[], &["p2"]);
        bad_sha.pose_model_sha256 = Some("sha_b".to_string());
        let runs = vec![good.clone(), bad_sha];
        let map = by_id(&runs);

        let report =
            check_compatibility(RunStrategy::Ensemble, &refs(&runs), &map, None, None, None);
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("pose_model_sha256")),
            "{:?}",
            report.incompatibilities
        );

        // Expected-value mismatch against the session contract also blocks.
        let expected_mismatch = check_compatibility(
            RunStrategy::Continue,
            &[&runs[0]],
            &map,
            Some("sha_other"),
            None,
            None,
        );
        assert!(!expected_mismatch.compatible);

        // Uniform contract passes.
        let uniform = check_compatibility(
            RunStrategy::Continue,
            &[&runs[0]],
            &map,
            Some("sha_a"),
            Some("coco17"),
            Some("1"),
        );
        assert!(uniform.compatible, "{:?}", uniform.incompatibilities);

        // Skeleton mismatch.
        let mut bad_skel = test_parent("run_0003", &[], &["p3"]);
        bad_skel.skeleton_id = Some("halpe26".to_string());
        let runs2 = vec![good.clone(), bad_skel];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs2),
            &by_id(&runs2),
            None,
            None,
            None,
        );
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("skeleton_id"))
        );

        // Bridge-version mismatch.
        let mut bad_bridge = test_parent("run_0004", &[], &["p4"]);
        bad_bridge.bridge_version = Some("2".to_string());
        let runs3 = vec![good.clone(), bad_bridge];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs3),
            &by_id(&runs3),
            None,
            None,
            None,
        );
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("bridge_version"))
        );

        // Output-spec mismatch.
        let mut bad_spec = test_parent("run_0005", &[], &["p5"]);
        bad_spec.output_spec = Some(serde_json::json!({"output_spec_version": 2}));
        let runs4 = vec![good.clone(), bad_spec];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs4),
            &by_id(&runs4),
            None,
            None,
            None,
        );
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("output_spec"))
        );

        // Unknown pose SHA with an expectation blocks; without one it warns.
        good.pose_model_sha256 = None;
        let runs5 = vec![good];
        let report = check_compatibility(
            RunStrategy::Continue,
            &refs(&runs5),
            &by_id(&runs5),
            Some("sha_a"),
            None,
            None,
        );
        assert!(!report.compatible);
        let report = check_compatibility(
            RunStrategy::Continue,
            &refs(&runs5),
            &by_id(&runs5),
            None,
            None,
            None,
        );
        assert!(report.compatible);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("pose_model_sha256"))
        );
    }

    #[test]
    fn compatibility_requires_parent_artifacts_per_strategy() {
        let mut bare_checkpoint = test_parent("run_0001", &[], &["p1"]);
        bare_checkpoint.has_best_encoder_pt = false;
        bare_checkpoint.has_onnx = false;
        let runs = vec![bare_checkpoint];
        let map = by_id(&runs);

        // continue / weight_average need the .pt checkpoint.
        let report =
            check_compatibility(RunStrategy::Continue, &refs(&runs), &map, None, None, None);
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("best_encoder.pt"))
        );

        // ensemble / distill accept either artifact, but not neither.
        let report =
            check_compatibility(RunStrategy::Distill, &refs(&runs), &map, None, None, None);
        assert!(!report.compatible);

        let mut onnx_only = test_parent("run_0002", &[], &["p2"]);
        onnx_only.has_best_encoder_pt = false;
        onnx_only.has_onnx = true;
        let runs2 = vec![onnx_only];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs2),
            &by_id(&runs2),
            None,
            None,
            None,
        );
        assert!(report.compatible, "{:?}", report.incompatibilities);
        // ...but ONNX-only still cannot continue/average weights.
        let report = check_compatibility(
            RunStrategy::WeightAverage,
            &refs(&runs2),
            &by_id(&runs2),
            None,
            None,
            None,
        );
        assert!(!report.compatible);

        // from_scratch needs no parent artifacts at all.
        let report = check_compatibility(RunStrategy::FromScratch, &[], &map, None, None, None);
        assert!(report.compatible);
        assert_eq!(report.inference_cost.model_count, 1);
        assert!((report.inference_cost.relative_latency_factor - 1.0).abs() < 1e-6);
    }

    #[test]
    fn weight_average_checks_architecture_and_warns_on_unrelated_parents() {
        let mut tcn_a = test_parent("run_0001", &[], &["p1"]);
        tcn_a.selected_model = "baseline_2_supervised_tcn".to_string();
        let mut tcn_b = test_parent("run_0002", &[], &["p2"]);
        tcn_b.selected_model = "custom_tcn_v2".to_string();
        let mut jepa = test_parent("run_0003", &[], &["p3"]);
        jepa.selected_model = "candidate_3a_jepa_sigreg".to_string();

        // Same family, unrelated roots: warning only, still compatible.
        let runs = vec![tcn_a.clone(), tcn_b.clone()];
        let report = check_compatibility(
            RunStrategy::WeightAverage,
            &refs(&runs),
            &by_id(&runs),
            None,
            None,
            None,
        );
        assert!(report.compatible, "{:?}", report.incompatibilities);
        assert!(report.warnings.iter().any(|w| w ==
            "Experimental model soup: parents have no shared ancestor run and may collapse when weights are averaged."));
        assert!((report.inference_cost.relative_latency_factor - 1.0).abs() < 1e-6);

        // Mixed families block averaging.
        let runs = vec![tcn_a.clone(), jepa];
        let report = check_compatibility(
            RunStrategy::WeightAverage,
            &refs(&runs),
            &by_id(&runs),
            None,
            None,
            None,
        );
        assert!(!report.compatible);
        assert!(
            report
                .incompatibilities
                .iter()
                .any(|m| m.contains("architecture family")),
            "{:?}",
            report.incompatibilities
        );

        // Shared ancestor silences the soup warning.
        let root = test_parent("run_0000", &[], &["p0"]);
        let mut child_a = tcn_a.clone();
        child_a.parent_run_ids = vec!["run_0000".to_string()];
        let mut child_b = tcn_b.clone();
        child_b.parent_run_ids = vec!["run_0000".to_string()];
        let runs = vec![root, child_a, child_b];
        let report = check_compatibility(
            RunStrategy::WeightAverage,
            &refs(&runs[1..]),
            &by_id(&runs),
            None,
            None,
            None,
        );
        assert!(report.compatible, "{:?}", report.incompatibilities);
        assert_eq!(report.common_ancestors, vec!["run_0000".to_string()]);
        assert!(
            !report.warnings.iter().any(|w| w.contains("model soup")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn ensemble_cost_scales_and_other_strategies_stay_single_model() {
        let runs = vec![
            test_parent("run_0001", &[], &["p1"]),
            test_parent("run_0002", &[], &["p2"]),
            test_parent("run_0003", &[], &["p3"]),
        ];
        let map = by_id(&runs);

        let report =
            check_compatibility(RunStrategy::Ensemble, &refs(&runs), &map, None, None, None);
        assert!(report.compatible, "{:?}", report.incompatibilities);
        assert_eq!(report.inference_cost.model_count, 3);
        assert_eq!(report.inference_cost.total_model_bytes, 3000);
        assert!((report.inference_cost.relative_latency_factor - 3.0).abs() < 1e-6);
        assert!(
            report.warnings.iter().any(|w| w.contains("inference cost")),
            "{:?}",
            report.warnings
        );

        for strategy in [
            RunStrategy::Continue,
            RunStrategy::WeightAverage,
            RunStrategy::Distill,
        ] {
            let parents: Vec<&ParentRunInfo> = if strategy == RunStrategy::Continue {
                vec![&runs[0]]
            } else {
                refs(&runs[..2])
            };
            let report = check_compatibility(strategy, &parents, &map, None, None, None);
            assert_eq!(report.inference_cost.model_count, 1, "{strategy:?}");
            assert!(
                (report.inference_cost.relative_latency_factor - 1.0).abs() < 1e-6,
                "{strategy:?}"
            );
        }
    }

    #[test]
    fn strategy_notes_for_continue_distill_and_external_dots() {
        let mut parent = test_parent("run_0001", &[], &["p1"]);
        let runs = vec![parent.clone()];
        let map = by_id(&runs);

        let report =
            check_compatibility(RunStrategy::Continue, &refs(&runs), &map, None, None, None);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("weight initialization")),
            "{:?}",
            report.warnings
        );
        assert!(report.inference_cost.note.contains("weight initialization"));

        let report =
            check_compatibility(RunStrategy::Distill, &refs(&runs), &map, None, None, None);
        assert!(
            report.warnings.iter().any(|w| w.contains("train-only")),
            "{:?}",
            report.warnings
        );
        assert!(report.inference_cost.note.contains("train-only"));

        parent.external_dots_only = true;
        let runs = vec![parent];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs),
            &by_id(&runs),
            None,
            None,
            None,
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("external research-only") && w.contains("run_0001")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn compatibility_guard_envelope() {
        let bad_sha = {
            let mut p = test_parent("run_0002", &[], &["p2"]);
            p.pose_model_sha256 = Some("sha_b".to_string());
            p
        };
        let runs = vec![test_parent("run_0001", &[], &["p1"]), bad_sha];
        let report = check_compatibility(
            RunStrategy::Ensemble,
            &refs(&runs),
            &by_id(&runs),
            None,
            None,
            None,
        );
        let err = validate_compatibility_guard(&report).expect_err("incompatible blocked");
        assert_eq!(err.reason_code, "incompatible_parent_models");
        let json = err.to_json();
        assert_eq!(json["reason_code"], "incompatible_parent_models");
        assert!(json["details"]["incompatibilities"].is_array());
        assert!(json["details"]["warnings"].is_array());
        assert!(json["suggested_tools"].is_array());

        let ok_runs = vec![test_parent("run_0001", &[], &["p1"])];
        let ok_report = check_compatibility(
            RunStrategy::Continue,
            &refs(&ok_runs),
            &by_id(&ok_runs),
            None,
            None,
            None,
        );
        assert!(validate_compatibility_guard(&ok_report).is_ok());
    }

    #[test]
    fn untouched_val_guard_rules() {
        let empty: BTreeSet<String> = BTreeSet::new();
        let val_people: BTreeSet<String> = ["p_val".to_string()].into_iter().collect();
        let inherited: BTreeSet<String> = ["p_train".to_string()].into_iter().collect();
        let leaking: BTreeSet<String> = ["p_train".to_string(), "p_val".to_string()]
            .into_iter()
            .collect();

        // From-scratch is exempt even with zero val evidence.
        assert!(validate_untouched_val_guard(RunStrategy::FromScratch, &empty, 0, &empty,).is_ok());
        assert!(
            validate_untouched_val_guard(RunStrategy::FromScratch, &leaking, 5, &inherited,)
                .is_ok()
        );

        for strategy in [
            RunStrategy::Continue,
            RunStrategy::Ensemble,
            RunStrategy::WeightAverage,
            RunStrategy::Distill,
        ] {
            // Zero usable labels blocks, naming zero test-budget use.
            let err = validate_untouched_val_guard(strategy, &val_people, 0, &inherited)
                .expect_err("zero val labels blocked");
            assert_eq!(
                err.reason_code, "validation_required_for_lineage",
                "{strategy:?}"
            );
            assert!(
                err.error.contains("test budget used: 0"),
                "{strategy:?}: {}",
                err.error
            );
            assert_eq!(err.details["val_usable_label_count"], 0);
            let tools: Vec<&str> = err
                .suggested_tools
                .iter()
                .filter_map(|t| t["tool"].as_str())
                .collect();
            for expected in ["label_next_task", "label_autolabel", "splits_auto"] {
                assert!(
                    tools.contains(&expected),
                    "{strategy:?} missing {expected}: {tools:?}"
                );
            }

            // Empty val people blocks even with a positive count.
            let err = validate_untouched_val_guard(strategy, &empty, 3, &inherited)
                .expect_err("empty val people blocked");
            assert_eq!(err.reason_code, "validation_required_for_lineage");

            // Inherited train person posing as val blocks and is named.
            let err = validate_untouched_val_guard(strategy, &leaking, 3, &inherited)
                .expect_err("leaking val blocked");
            assert_eq!(
                err.reason_code, "validation_required_for_lineage",
                "{strategy:?}"
            );
            assert!(err.error.contains("p_train"), "{strategy:?}: {}", err.error);
            assert_eq!(
                err.details["overlapping_person_ids"],
                serde_json::json!(["p_train"])
            );
            assert_eq!(err.details["person_ids"], serde_json::json!(["p_train"]));

            // Clean untouched val passes.
            assert!(
                validate_untouched_val_guard(strategy, &val_people, 3, &inherited).is_ok(),
                "{strategy:?}"
            );

            // Bundled-input wrapper agrees.
            let input = ValEvidenceInput {
                val_person_ids: val_people.clone(),
                val_usable_label_count: 2,
                inherited_train_people: inherited.clone(),
            };
            assert!(validate_untouched_val_guard_input(strategy, &input).is_ok());
            let bad_input = ValEvidenceInput {
                val_usable_label_count: 0,
                ..input
            };
            assert!(validate_untouched_val_guard_input(strategy, &bad_input).is_err());
        }
    }

    #[test]
    fn extract_run_train_person_ids_unions_report_locations() {
        let run_dir = temp_dir("extract_people");
        let artifacts = run_dir.join("artifacts");
        std::fs::create_dir_all(&artifacts).expect("create artifacts dir");
        std::fs::write(
            artifacts.join("benchmark_report.json"),
            serde_json::json!({
                "selection": {
                    "refit_person_ids": ["p_refit", "p_shared"],
                    "train_person_ids": ["p_train_only"],
                    "fit_person_ids": ["p_fit_only"],
                },
                "label_summary": {
                    "train_person_ids": ["p_label_only", "p_shared"],
                },
            })
            .to_string(),
        )
        .expect("write benchmark report");

        let people = extract_run_train_person_ids(&run_dir);
        assert_eq!(
            people,
            BTreeSet::from([
                "p_fit_only".to_string(),
                "p_label_only".to_string(),
                "p_refit".to_string(),
                "p_shared".to_string(),
                "p_train_only".to_string(),
            ])
        );
        let _ = std::fs::remove_dir_all(&run_dir);

        // Missing report -> empty set (best-effort, never panics).
        assert!(extract_run_train_person_ids(&temp_dir("missing_report")).is_empty());
    }

    #[test]
    fn read_bundle_compat_meta_from_manifest() {
        let bundle_dir = temp_dir("bundle_meta");
        std::fs::create_dir_all(&bundle_dir).expect("create bundle dir");
        std::fs::write(bundle_dir.join("movement_encoder.onnx"), b"12345").expect("write encoder");
        std::fs::write(
            bundle_dir.join("manifest.json"),
            serde_json::json!({
                "bundle_version": "0.1.0",
                "bridge_version": "7",
                "skeleton_id": "coco17",
                "models": {
                    "detector": null,
                    "pose": {"path": "pose.onnx", "sha256": "pose_sha_123"},
                    "judging": {"path": "movement_encoder.onnx", "sha256": "judge_sha"},
                },
                "output_spec": {"output_spec_version": 1, "phase_labels": ["rest"]},
            })
            .to_string(),
        )
        .expect("write manifest");

        let (pose_sha, skeleton_id, bridge_version, output_spec, encoder_bytes) =
            read_bundle_compat_meta(&bundle_dir);
        assert_eq!(pose_sha.as_deref(), Some("pose_sha_123"));
        assert_eq!(skeleton_id.as_deref(), Some("coco17"));
        assert_eq!(bridge_version.as_deref(), Some("7"));
        assert_eq!(
            output_spec,
            Some(serde_json::json!({"output_spec_version": 1, "phase_labels": ["rest"]}))
        );
        assert_eq!(encoder_bytes, 5);
        let _ = std::fs::remove_dir_all(&bundle_dir);

        // Missing bundle -> all None / 0.
        let (pose_sha, skeleton_id, bridge_version, output_spec, encoder_bytes) =
            read_bundle_compat_meta(&temp_dir("missing_bundle"));
        assert!(pose_sha.is_none() && skeleton_id.is_none() && bridge_version.is_none());
        assert!(output_spec.is_none());
        assert_eq!(encoder_bytes, 0);
    }

    #[test]
    fn guard_error_serializes_full_envelope() {
        let err = LineageGuardError {
            error: "boom".to_string(),
            reason_code: "some_reason".to_string(),
            details: serde_json::json!({"x": 1}),
            suggested_tools: vec![serde_json::json!({"tool": "runs_list"})],
        };
        let roundtripped: LineageGuardError =
            serde_json::from_value(err.to_json()).expect("error envelope round-trips");
        assert_eq!(roundtripped, err);
    }
}
