//! Experiment lines (`ADR-038` Decision 2, Slice 1B): forkable lines of
//! investigation inside one Training session.
//!
//! The hierarchy is **Training session → Experiment line → Run**. Lines share
//! the session's Steps 1–6 work; a line only scopes data (`follow_session` or
//! `pinned`), a recipe, a working brief, and an append-only decision log.
//! Records persist in `<data_dir>/experiment_lines.json` with atomic
//! temp-file + rename writes, mirroring `ProjectIndex::save_atomic`.
//!
//! This module is intentionally decoupled from `TrainingRunEntry`: callers
//! pass known run IDs / counts as plain parameters (see [`RunLineRef`]), so
//! the line store compiles and works before run entries gain
//! `session_id`/`line_id` fields.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

/// On-disk file name for the experiment-line store inside the session data dir.
pub const EXPERIMENT_LINES_FILE: &str = "experiment_lines.json";

/// ID of the migration line every pre-line session history belongs to.
pub const MAIN_LINE_ID: &str = "line_0001";

/// Display title of the migration line.
pub const MAIN_LINE_TITLE: &str = "Main";

const MAX_TITLE_CHARS: usize = 120;

/// Lifecycle status of an experiment line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExperimentLineStatus {
    #[default]
    Active,
    Paused,
    Completed,
    Archived,
}

/// Final outcome recorded when a line completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExperimentLineOutcome {
    Promoted,
    Rejected,
    Inconclusive,
    Superseded,
}

/// How a line's data scope relates to the session's shared Steps 1–6 data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineDataMode {
    /// Newly matching session videos/labels contribute; drift is reported.
    #[default]
    FollowSession,
    /// Contributing IDs/hashes are frozen at creation; missing inputs are
    /// reported as incomplete rather than silently reproducible.
    Pinned,
}

/// Editable agent working state for one line. Rust-owned history (runs,
/// metrics, locks) is never stored here and cannot be rewritten by agents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineWorkingBrief {
    pub summary: String,
    pub next_action: String,
    pub updated_by: String,
    pub updated_at_ms: u64,
}

/// One append-only entry in a line's decision log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineDecisionEntry {
    pub decision_id: String,
    pub actor: String,
    pub created_at_ms: u64,
    pub rationale: String,
    #[serde(default)]
    pub evidence_run_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<String>,
}

/// Frozen contributing inputs for a `pinned` line (IDs + hashes only;
/// video bytes are never duplicated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinePinnedSnapshot {
    pub video_ids: Vec<String>,
    pub label_ids: Vec<String>,
    /// Deterministic SHA-256 over canonical sorted JSON of the snapshot.
    pub content_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_lock_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_model_sha256: Option<String>,
    #[serde(default)]
    pub rubric_versions: BTreeMap<String, String>,
}

/// One experiment line inside a Training session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentLineRecord {
    pub line_id: String,
    pub session_id: String,
    pub title: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub status: ExperimentLineStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<ExperimentLineOutcome>,
    /// Parent runs this line was forked from. Immutable after creation.
    #[serde(default)]
    pub base_run_ids: Vec<String>,
    #[serde(default)]
    pub data_mode: LineDataMode,
    #[serde(default)]
    pub data_scope: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_snapshot: Option<LinePinnedSnapshot>,
    #[serde(default)]
    pub recipe: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_run_id: Option<String>,
    pub working_brief: LineWorkingBrief,
    pub created_by: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    /// Append-only decision log (oldest first).
    #[serde(default)]
    pub decisions: Vec<LineDecisionEntry>,
}

fn default_store_version() -> u32 {
    1
}

/// On-disk line store (`<data_dir>/experiment_lines.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentLinesStore {
    #[serde(default = "default_store_version")]
    pub version: u32,
    #[serde(default)]
    pub lines: Vec<ExperimentLineRecord>,
}

/// Request to create a blank or forked experiment line.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CreateLineRequest {
    pub title: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub base_run_ids: Vec<String>,
    #[serde(default)]
    pub data_mode: Option<LineDataMode>,
    #[serde(default)]
    pub data_scope: Option<serde_json::Value>,
    #[serde(default)]
    pub recipe: Option<serde_json::Value>,
    /// Initial working-brief summary text.
    #[serde(default)]
    pub working_brief: Option<String>,
    #[serde(default)]
    pub next_action: Option<String>,
    /// When non-empty, recorded as the initial decision-log entry.
    #[serde(default)]
    pub rationale: Option<String>,
}

/// Request to edit a line. Only `title`, `goal`, `status`, `outcome`,
/// `data_scope`, `recipe`, the working brief, and appended decisions are
/// editable; lineage fields are never touched here.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UpdateLineRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub goal: Option<String>,
    #[serde(default)]
    pub status: Option<ExperimentLineStatus>,
    #[serde(default)]
    pub outcome: Option<ExperimentLineOutcome>,
    #[serde(default)]
    pub data_scope: Option<serde_json::Value>,
    #[serde(default)]
    pub recipe: Option<serde_json::Value>,
    #[serde(default)]
    pub working_brief: Option<String>,
    #[serde(default)]
    pub next_action: Option<String>,
    #[serde(default)]
    pub clear_outcome: bool,
    #[serde(default)]
    pub decision_rationale: Option<String>,
    #[serde(default)]
    pub decision_evidence_run_ids: Option<Vec<String>>,
    #[serde(default)]
    pub decision_strategy: Option<String>,
}

/// Structured refusal envelope for line guardrails
/// (`{error, reason_code, details, suggested_tools}`, `ADR-035` style).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineGuardError {
    pub error: String,
    pub reason_code: String,
    pub details: serde_json::Value,
    pub suggested_tools: Vec<serde_json::Value>,
}

impl LineGuardError {
    /// Serializes to the universal structured-error JSON object.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self)
            .unwrap_or_else(|_| json!({ "error": self.error, "reason_code": self.reason_code }))
    }
}

/// Drift between a line's recorded data baseline and the session's current
/// data. For `pinned` lines, missing historical inputs set `incomplete`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineDriftSummary {
    pub data_mode: LineDataMode,
    pub has_drift: bool,
    pub added_video_ids: Vec<String>,
    pub removed_video_ids: Vec<String>,
    pub added_label_ids: Vec<String>,
    pub removed_label_ids: Vec<String>,
    pub test_lock_changed: bool,
    pub pose_model_changed: bool,
    pub incomplete: bool,
    pub warnings: Vec<String>,
}

/// Lightweight run summary for line bookkeeping, decoupled from
/// `TrainingRunEntry` until run entries carry `session_id`/`line_id`.
/// A `None` `line_id` means the run predates lines and belongs to Main.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunLineRef {
    pub run_id: String,
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_id: Option<String>,
}

impl RunLineRef {
    pub fn new(run_id: impl Into<String>, session_id: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            session_id: session_id.into(),
            line_id: None,
        }
    }
}

/// Counts runs belonging to `line_id` (legacy runs with no line count as Main).
pub fn count_runs_in_line(runs: &[RunLineRef], line_id: &str) -> usize {
    runs.iter()
        .filter(|r| r.line_id.as_deref().unwrap_or(MAIN_LINE_ID) == line_id)
        .count()
}

/// Path of the line store inside a session data directory.
pub fn lines_path(data_dir: &Path) -> PathBuf {
    data_dir.join(EXPERIMENT_LINES_FILE)
}

/// Canonical line IDs look like `line_0001` (zero-padded, at least 4 digits,
/// never the all-zeros ID).
pub fn is_valid_line_id(raw: &str) -> bool {
    let Some(rest) = raw.strip_prefix("line_") else {
        return false;
    };
    if rest.len() < 4 {
        return false;
    }
    rest.bytes().all(|b| b.is_ascii_digit()) && rest.parse::<u64>().map(|n| n > 0).unwrap_or(false)
}

/// Next unused line ID (`line_0001`, `line_0002`, …) based on the max in use.
pub fn next_line_id(store: &ExperimentLinesStore) -> String {
    let mut max = 0u64;
    for line in &store.lines {
        if let Some(rest) = line.line_id.strip_prefix("line_")
            && let Ok(n) = rest.parse::<u64>()
        {
            max = max.max(n);
        }
    }
    format!("line_{:04}", max + 1)
}

/// Loads the line store, or `Ok(None)` when the file does not exist yet.
pub fn load_store(data_dir: &Path) -> anyhow::Result<Option<ExperimentLinesStore>> {
    let path = lines_path(data_dir);
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("read experiment lines: {}", path.display()))?;
    let mut store: ExperimentLinesStore = serde_json::from_str(&raw)
        .with_context(|| format!("parse experiment lines: {}", path.display()))?;
    if store.version == 0 {
        store.version = 1;
    }
    Ok(Some(store))
}

/// Persists the store atomically (temp file + rename), creating `data_dir`.
pub fn save_store_atomic(data_dir: &Path, store: &ExperimentLinesStore) -> anyhow::Result<()> {
    let path = lines_path(data_dir);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(store)?;
    fs::write(&tmp, &bytes)
        .with_context(|| format!("write experiment lines temp: {}", tmp.display()))?;
    fs::rename(&tmp, &path)
        .with_context(|| format!("rename experiment lines into place: {}", path.display()))?;
    Ok(())
}

/// Ensures the migration Main line exists, migrating pre-line history:
/// creates `line_0001` (`Main`) when missing and never resets an existing
/// brief, decisions, or latest run.
pub fn ensure_main_line(
    data_dir: &Path,
    session_id: &str,
    existing_latest_run_id: Option<&str>,
) -> anyhow::Result<ExperimentLinesStore> {
    let mut store = load_store(data_dir)?.unwrap_or_else(|| ExperimentLinesStore {
        version: 1,
        lines: Vec::new(),
    });
    if store.version == 0 {
        store.version = 1;
    }
    if let Some(main) = store.lines.iter_mut().find(|l| l.line_id == MAIN_LINE_ID) {
        // Fill only a missing latest-run pointer; existing operator/agent
        // state (brief, decisions, timestamps) is left untouched.
        if main.latest_run_id.is_none()
            && let Some(run_id) = existing_latest_run_id.filter(|r| !r.trim().is_empty())
        {
            main.latest_run_id = Some(run_id.trim().to_string());
            main.updated_at_ms = now_ms();
        }
    } else {
        let now = now_ms();
        let main = ExperimentLineRecord {
            line_id: MAIN_LINE_ID.to_string(),
            session_id: session_id.to_string(),
            title: MAIN_LINE_TITLE.to_string(),
            goal: String::new(),
            status: ExperimentLineStatus::Active,
            outcome: None,
            base_run_ids: Vec::new(),
            data_mode: LineDataMode::FollowSession,
            data_scope: json!({}),
            pinned_snapshot: None,
            recipe: json!({}),
            latest_run_id: existing_latest_run_id
                .map(|r| r.trim().to_string())
                .filter(|r| !r.is_empty()),
            working_brief: LineWorkingBrief {
                summary: "Main experiment line inherited from the pre-line training history."
                    .to_string(),
                next_action: String::new(),
                updated_by: "system".to_string(),
                updated_at_ms: now,
            },
            created_by: "system".to_string(),
            created_at_ms: now,
            updated_at_ms: now,
            decisions: Vec::new(),
        };
        store.lines.insert(0, main);
    }
    save_store_atomic(data_dir, &store)?;
    Ok(store)
}

/// Builds a pinned snapshot with a deterministic SHA-256 over canonical
/// sorted JSON of the (sorted, de-duplicated) IDs plus metadata.
pub fn build_pinned_snapshot(
    video_ids: &[String],
    label_ids: &[String],
    test_lock_fingerprint: Option<&str>,
    pose_model_sha256: Option<&str>,
    rubric_versions: BTreeMap<String, String>,
) -> LinePinnedSnapshot {
    let video_ids = sorted_unique(video_ids);
    let label_ids = sorted_unique(label_ids);
    let canonical = json!({
        "video_ids": video_ids,
        "label_ids": label_ids,
        "test_lock_fingerprint": test_lock_fingerprint,
        "pose_model_sha256": pose_model_sha256,
        "rubric_versions": rubric_versions,
    });
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    LinePinnedSnapshot {
        video_ids,
        label_ids,
        content_sha256: format!("{:x}", hasher.finalize()),
        test_lock_fingerprint: test_lock_fingerprint.map(str::to_string),
        pose_model_sha256: pose_model_sha256.map(str::to_string),
        rubric_versions,
    }
}

/// Compares a line's recorded baseline against the session's current data.
///
/// - `FollowSession`: newly present IDs are reported as added; removed is
///   always empty and the line is never `incomplete`.
/// - `Pinned`: IDs in the snapshot that are no longer present are reported
///   as removed and mark the drift `incomplete` (never falsely reproducible);
///   test-lock / seeing-model changes are flagged separately.
pub fn compute_drift(
    line: &ExperimentLineRecord,
    current_video_ids: &[String],
    current_label_ids: &[String],
    current_test_lock_fp: Option<&str>,
    current_pose_sha: Option<&str>,
) -> LineDriftSummary {
    let current_videos: BTreeSet<String> = current_video_ids.iter().cloned().collect();
    let current_labels: BTreeSet<String> = current_label_ids.iter().cloned().collect();

    let (baseline_videos, baseline_labels) = match line.data_mode {
        LineDataMode::Pinned => match &line.pinned_snapshot {
            Some(snap) => (
                snap.video_ids.iter().cloned().collect(),
                snap.label_ids.iter().cloned().collect(),
            ),
            None => (BTreeSet::new(), BTreeSet::new()),
        },
        LineDataMode::FollowSession => (BTreeSet::new(), BTreeSet::new()),
    };

    let added_video_ids: Vec<String> = current_videos
        .difference(&baseline_videos)
        .cloned()
        .collect();
    let removed_video_ids: Vec<String> = baseline_videos
        .difference(&current_videos)
        .cloned()
        .collect();
    let added_label_ids: Vec<String> = current_labels
        .difference(&baseline_labels)
        .cloned()
        .collect();
    let removed_label_ids: Vec<String> = baseline_labels
        .difference(&current_labels)
        .cloned()
        .collect();

    let test_lock_changed = matches!((line.data_mode, &line.pinned_snapshot), (LineDataMode::Pinned, Some(snap)) if snap.test_lock_fingerprint.as_deref() != current_test_lock_fp);
    let pose_model_changed = matches!((line.data_mode, &line.pinned_snapshot), (LineDataMode::Pinned, Some(snap)) if snap.pose_model_sha256.as_deref() != current_pose_sha);

    let mut incomplete = false;
    let mut warnings: Vec<String> = Vec::new();
    if line.data_mode == LineDataMode::Pinned {
        match &line.pinned_snapshot {
            None => {
                incomplete = true;
                warnings.push(
                    "pinned line has no recorded snapshot; historical inputs cannot be verified"
                        .to_string(),
                );
            }
            Some(_) => {
                if !removed_video_ids.is_empty() {
                    incomplete = true;
                    warnings.push(format!(
                        "pinned inputs missing from current session: {} video(s): {}",
                        removed_video_ids.len(),
                        removed_video_ids.join(", ")
                    ));
                }
                if !removed_label_ids.is_empty() {
                    incomplete = true;
                    warnings.push(format!(
                        "pinned inputs missing from current session: {} label(s): {}",
                        removed_label_ids.len(),
                        removed_label_ids.join(", ")
                    ));
                }
            }
        }
        if test_lock_changed {
            warnings.push("test lock fingerprint changed since pinning".to_string());
        }
        if pose_model_changed {
            warnings.push("seeing model changed since pinning".to_string());
        }
    }

    let has_drift = incomplete
        || test_lock_changed
        || pose_model_changed
        || !added_video_ids.is_empty()
        || !removed_video_ids.is_empty()
        || !added_label_ids.is_empty()
        || !removed_label_ids.is_empty();

    LineDriftSummary {
        data_mode: line.data_mode,
        has_drift,
        added_video_ids,
        removed_video_ids,
        added_label_ids,
        removed_label_ids,
        test_lock_changed,
        pose_model_changed,
        incomplete,
        warnings,
    }
}

/// Creates a blank or forked experiment line in the connected session.
///
/// Validates the title (non-empty, ≤120 chars) and every parent run:
/// duplicates, cross-Training-session parents (`<other_session>:<run_id>`),
/// and unknown runs are rejected with structured guardrail errors.
pub fn create_line(
    store: &mut ExperimentLinesStore,
    session_id: &str,
    actor: &str,
    req: CreateLineRequest,
    known_same_session_run_ids: &[String],
    pinned_snapshot: Option<LinePinnedSnapshot>,
) -> Result<ExperimentLineRecord, LineGuardError> {
    let CreateLineRequest {
        title,
        goal,
        base_run_ids,
        data_mode,
        data_scope,
        recipe,
        working_brief,
        next_action,
        rationale,
    } = req;

    let title = title.trim().to_string();
    let title_chars = title.chars().count();
    if title.is_empty() || title_chars > MAX_TITLE_CHARS {
        return Err(invalid_title_error(title_chars));
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    for raw in &base_run_ids {
        if !seen.insert(raw.clone()) {
            return Err(line_guard_error(
                format!("Duplicate parent run '{raw}' in base_run_ids."),
                "duplicate_parent_run",
                json!({ "run_id": raw }),
                vec![tool_suggestion(
                    "runs_list",
                    json!({ "session_id": session_id }),
                    "List runs in the connected training session and pick distinct parents",
                )],
            ));
        }
    }

    let known: BTreeSet<&str> = known_same_session_run_ids
        .iter()
        .map(String::as_str)
        .collect();
    let mut validated_base: Vec<String> = Vec::with_capacity(base_run_ids.len());
    for raw in &base_run_ids {
        let effective = match raw.split_once(':') {
            Some((prefix, rest)) => {
                if prefix != session_id {
                    return Err(line_guard_error(
                        format!(
                            "Parent run '{raw}' belongs to training session '{prefix}', not the connected session '{session_id}'. Cross-session parents are not allowed."
                        ),
                        "wrong_session_parent",
                        json!({
                            "run_id": raw,
                            "parent_session_id": prefix,
                            "session_id": session_id,
                        }),
                        vec![tool_suggestion(
                            "runs_list",
                            json!({ "session_id": session_id }),
                            "List runs in the connected training session and fork from one of those",
                        )],
                    ));
                }
                rest
            }
            None => raw.as_str(),
        };
        if !known.contains(effective) {
            return Err(line_guard_error(
                format!(
                    "Parent run '{effective}' does not exist in training session '{session_id}'."
                ),
                "unknown_parent_run",
                json!({ "run_id": effective, "requested_run_id": raw, "session_id": session_id }),
                vec![tool_suggestion(
                    "runs_list",
                    json!({ "session_id": session_id }),
                    "List runs in the connected training session and fork from a known run",
                )],
            ));
        }
        validated_base.push(effective.to_string());
    }

    let now = now_ms();
    let mut decisions: Vec<LineDecisionEntry> = Vec::new();
    if let Some(text) = rationale.filter(|r| !r.trim().is_empty()) {
        decisions.push(LineDecisionEntry {
            decision_id: "decision_0001".to_string(),
            actor: actor.to_string(),
            created_at_ms: now,
            rationale: text.trim().to_string(),
            evidence_run_ids: validated_base.clone(),
            strategy: None,
        });
    }

    let data_mode = data_mode.unwrap_or(if pinned_snapshot.is_some() {
        LineDataMode::Pinned
    } else {
        LineDataMode::FollowSession
    });

    let line = ExperimentLineRecord {
        line_id: next_line_id(store),
        session_id: session_id.to_string(),
        title,
        goal,
        status: ExperimentLineStatus::Active,
        outcome: None,
        latest_run_id: validated_base.last().cloned(),
        base_run_ids: validated_base,
        data_mode,
        data_scope: data_scope.unwrap_or_else(|| json!({})),
        pinned_snapshot,
        recipe: recipe.unwrap_or_else(|| json!({})),
        working_brief: LineWorkingBrief {
            summary: working_brief
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
            next_action: next_action
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
            updated_by: actor.to_string(),
            updated_at_ms: now,
        },
        created_by: actor.to_string(),
        created_at_ms: now,
        updated_at_ms: now,
        decisions,
    };
    store.lines.push(line.clone());
    Ok(line)
}

/// Applies an edit request to existing editable fields only. Never modifies
/// `line_id`, `session_id`, `base_run_ids`, `created_at_ms`, or
/// `latest_run_id` (use [`set_latest_run_id`], driven by run completion).
pub fn update_line(
    store: &mut ExperimentLinesStore,
    line_id: &str,
    actor: &str,
    req: UpdateLineRequest,
) -> Result<ExperimentLineRecord, LineGuardError> {
    let idx = find_line_index(store, line_id).ok_or_else(|| line_not_found(line_id))?;

    if let Some(title) = &req.title {
        let chars = title.trim().chars().count();
        if title.trim().is_empty() || chars > MAX_TITLE_CHARS {
            return Err(invalid_title_error(chars));
        }
    }

    let now = now_ms();
    let line = &mut store.lines[idx];
    if let Some(title) = req.title {
        line.title = title.trim().to_string();
    }
    if let Some(goal) = req.goal {
        line.goal = goal;
    }
    if let Some(status) = req.status {
        line.status = status;
    }
    if req.clear_outcome {
        line.outcome = None;
    } else if let Some(outcome) = req.outcome {
        line.outcome = Some(outcome);
    }
    if let Some(scope) = req.data_scope {
        line.data_scope = scope;
    }
    if let Some(recipe) = req.recipe {
        line.recipe = recipe;
    }
    if req.working_brief.is_some() || req.next_action.is_some() {
        if let Some(brief) = req.working_brief {
            line.working_brief.summary = brief.trim().to_string();
        }
        if let Some(action) = req.next_action {
            line.working_brief.next_action = action.trim().to_string();
        }
        line.working_brief.updated_by = actor.to_string();
        line.working_brief.updated_at_ms = now;
    }
    if let Some(rationale) = req.decision_rationale.filter(|r| !r.trim().is_empty()) {
        let decision_id = next_decision_id(line);
        line.decisions.push(LineDecisionEntry {
            decision_id,
            actor: actor.to_string(),
            created_at_ms: now,
            rationale: rationale.trim().to_string(),
            evidence_run_ids: req.decision_evidence_run_ids.unwrap_or_default(),
            strategy: req.decision_strategy,
        });
    }
    line.updated_at_ms = now;
    Ok(line.clone())
}

/// Appends one entry to a line's decision log and returns it.
pub fn append_decision(
    store: &mut ExperimentLinesStore,
    line_id: &str,
    actor: &str,
    rationale: &str,
    evidence_run_ids: Vec<String>,
    strategy: Option<String>,
) -> Result<LineDecisionEntry, LineGuardError> {
    let idx = find_line_index(store, line_id).ok_or_else(|| line_not_found(line_id))?;
    let rationale = rationale.trim();
    if rationale.is_empty() {
        return Err(line_guard_error(
            "Decision rationale must not be empty.".to_string(),
            "invalid_decision",
            json!({ "line_id": line_id }),
            vec![tool_suggestion(
                "experiment_lines_update",
                json!({ "line_id": line_id }),
                "Record a concise rationale citing the evidence run IDs",
            )],
        ));
    }
    let now = now_ms();
    let line = &mut store.lines[idx];
    let entry = LineDecisionEntry {
        decision_id: next_decision_id(line),
        actor: actor.to_string(),
        created_at_ms: now,
        rationale: rationale.to_string(),
        evidence_run_ids,
        strategy,
    };
    line.decisions.push(entry.clone());
    line.updated_at_ms = now;
    Ok(entry)
}

/// Authoritative latest-run update, called when a run completes in the line.
/// Line edits via [`update_line`] intentionally cannot change this field.
pub fn set_latest_run_id(
    store: &mut ExperimentLinesStore,
    line_id: &str,
    run_id: &str,
) -> Result<(), LineGuardError> {
    let run_id = run_id.trim();
    if run_id.is_empty() {
        return Err(line_guard_error(
            "Run ID must not be empty.".to_string(),
            "invalid_run_id",
            json!({ "line_id": line_id }),
            vec![tool_suggestion(
                "runs_list",
                json!({ "session_id": "", "line_id": line_id }),
                "List runs in the line and pass a known run_id",
            )],
        ));
    }
    let idx = find_line_index(store, line_id).ok_or_else(|| line_not_found(line_id))?;
    let line = &mut store.lines[idx];
    line.latest_run_id = Some(run_id.to_string());
    line.updated_at_ms = now_ms();
    Ok(())
}

/// Deletes an empty line. The Main line can never be deleted, and a line
/// containing runs must be archived instead. Returns the removed record.
pub fn delete_empty_line(
    store: &mut ExperimentLinesStore,
    line_id: &str,
    run_count_in_line: usize,
) -> Result<ExperimentLineRecord, LineGuardError> {
    if line_id == MAIN_LINE_ID {
        return Err(line_guard_error(
            "The Main line cannot be deleted; archive it instead if needed.".to_string(),
            "cannot_delete_main_line",
            json!({ "line_id": line_id }),
            vec![tool_suggestion(
                "experiment_lines_update",
                json!({ "line_id": line_id, "status": "archived" }),
                "Archive the Main line instead of deleting it",
            )],
        ));
    }
    let idx = find_line_index(store, line_id).ok_or_else(|| line_not_found(line_id))?;
    if run_count_in_line > 0 {
        return Err(line_guard_error(
            format!(
                "Experiment line '{line_id}' contains {run_count_in_line} run(s) and cannot be deleted; archive it instead."
            ),
            "line_has_runs",
            json!({ "line_id": line_id, "run_count_in_line": run_count_in_line }),
            vec![tool_suggestion(
                "experiment_lines_update",
                json!({ "line_id": line_id, "status": "archived" }),
                "Archive the line to preserve its run history",
            )],
        ));
    }
    Ok(store.lines.remove(idx))
}

/// Builds the two-level agent context for one line (`ADR-038` Decision 5).
/// Keys are exactly: `training_session`, `experiment_line`, `starting_point`,
/// `working_brief`, `lineage`, `evidence`, `constraints`, `recent_decisions`,
/// `suggested_tools`. `recent_decisions` is capped to the most recent
/// `max_decisions` entries (10 when `max_decisions` is 0).
#[allow(clippy::too_many_arguments)]
pub fn build_line_context(
    training_session: serde_json::Value,
    line: &ExperimentLineRecord,
    lineage: serde_json::Value,
    evidence: serde_json::Value,
    constraints: serde_json::Value,
    suggested_tools: serde_json::Value,
    max_decisions: usize,
) -> serde_json::Value {
    let cap = if max_decisions == 0 {
        10
    } else {
        max_decisions
    };
    let start = line.decisions.len().saturating_sub(cap);
    let recent_decisions: Vec<serde_json::Value> = line.decisions[start..]
        .iter()
        .map(|d| serde_json::to_value(d).unwrap_or(serde_json::Value::Null))
        .collect();

    let mut lineage = lineage;
    if let serde_json::Value::Object(map) = &mut lineage
        && !map.contains_key("latest_run_id")
    {
        map.insert(
            "latest_run_id".to_string(),
            serde_json::to_value(&line.latest_run_id).unwrap_or(serde_json::Value::Null),
        );
    }
    let mut constraints = constraints;
    if let serde_json::Value::Object(map) = &mut constraints
        && !map.contains_key("warnings")
    {
        map.insert("warnings".to_string(), json!([]));
    }

    json!({
        "training_session": training_session,
        "experiment_line": {
            "line_id": line.line_id,
            "title": line.title,
            "goal": line.goal,
            "status": line.status,
            "outcome": line.outcome,
        },
        "starting_point": {
            "base_run_ids": line.base_run_ids,
            "data_mode": line.data_mode,
            "data_scope": line.data_scope,
            "recipe": line.recipe,
        },
        "working_brief": line.working_brief,
        "lineage": lineage,
        "evidence": evidence,
        "constraints": constraints,
        "recent_decisions": recent_decisions,
        "suggested_tools": suggested_tools,
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sorted_unique(ids: &[String]) -> Vec<String> {
    let mut values: Vec<String> = ids.to_vec();
    values.sort();
    values.dedup();
    values
}

fn find_line_index(store: &ExperimentLinesStore, line_id: &str) -> Option<usize> {
    store.lines.iter().position(|l| l.line_id == line_id)
}

fn next_decision_id(line: &ExperimentLineRecord) -> String {
    format!("decision_{:04}", line.decisions.len() + 1)
}

fn tool_suggestion(tool: &str, args: serde_json::Value, reason: &str) -> serde_json::Value {
    json!({ "tool": tool, "args": args, "reason": reason })
}

fn line_guard_error(
    error: String,
    reason_code: &str,
    details: serde_json::Value,
    suggested_tools: Vec<serde_json::Value>,
) -> LineGuardError {
    LineGuardError {
        error,
        reason_code: reason_code.to_string(),
        details,
        suggested_tools,
    }
}

fn line_not_found(line_id: &str) -> LineGuardError {
    line_guard_error(
        format!("Experiment line '{line_id}' does not exist in this training session."),
        "line_not_found",
        json!({ "line_id": line_id }),
        vec![tool_suggestion(
            "experiment_lines_list",
            json!({}),
            "List experiment lines in the connected training session",
        )],
    )
}

fn invalid_title_error(chars: usize) -> LineGuardError {
    line_guard_error(
        format!(
            "Experiment line title must be non-empty and at most {MAX_TITLE_CHARS} characters."
        ),
        "invalid_title",
        json!({ "chars": chars, "max_chars": MAX_TITLE_CHARS }),
        vec![tool_suggestion(
            "experiment_lines_create",
            json!({ "title": "<1-120 characters>" }),
            "Retry with a concise non-empty title",
        )],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn ids(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "motions_lines_test_{}_{}_{}_{}",
            std::process::id(),
            label,
            now_ms(),
            n
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn create_req(title: &str, base_run_ids: &[&str]) -> CreateLineRequest {
        CreateLineRequest {
            title: title.to_string(),
            base_run_ids: ids(base_run_ids),
            ..CreateLineRequest::default()
        }
    }

    fn sample_record() -> ExperimentLineRecord {
        ExperimentLineRecord {
            line_id: "line_0002".to_string(),
            session_id: "session_0001".to_string(),
            title: "Sample".to_string(),
            goal: "goal".to_string(),
            status: ExperimentLineStatus::Active,
            outcome: None,
            base_run_ids: ids(&["run_0001"]),
            data_mode: LineDataMode::FollowSession,
            data_scope: json!({}),
            pinned_snapshot: None,
            recipe: json!({}),
            latest_run_id: Some("run_0001".to_string()),
            working_brief: LineWorkingBrief {
                summary: "brief".to_string(),
                next_action: "next".to_string(),
                updated_by: "agent:test".to_string(),
                updated_at_ms: 1,
            },
            created_by: "agent:test".to_string(),
            created_at_ms: 1,
            updated_at_ms: 1,
            decisions: Vec::new(),
        }
    }

    fn pinned_line() -> ExperimentLineRecord {
        let snapshot = build_pinned_snapshot(
            &ids(&["v1", "v2", "v3"]),
            &ids(&["l1", "l2"]),
            Some("fp1"),
            Some("sha1"),
            BTreeMap::from([("squat".to_string(), "1.0".to_string())]),
        );
        let mut line = sample_record();
        line.data_mode = LineDataMode::Pinned;
        line.pinned_snapshot = Some(snapshot);
        line
    }

    #[test]
    fn ensure_main_line_migrates_and_is_idempotent() {
        let dir = temp_test_dir("main");
        assert!(lines_path(&dir).ends_with(EXPERIMENT_LINES_FILE));
        assert!(load_store(&dir).expect("load missing").is_none());

        let store1 = ensure_main_line(&dir, "session_0001", Some("run_0001")).expect("ensure main");
        assert_eq!(store1.lines.len(), 1);
        let main = &store1.lines[0];
        assert_eq!(main.line_id, MAIN_LINE_ID);
        assert_eq!(main.title, MAIN_LINE_TITLE);
        assert_eq!(main.session_id, "session_0001");
        assert_eq!(main.latest_run_id.as_deref(), Some("run_0001"));

        // Agent state written after migration must survive later ensures.
        let mut store = load_store(&dir).expect("load").expect("store exists");
        let entry = append_decision(
            &mut store,
            MAIN_LINE_ID,
            "agent:test",
            "keep this",
            ids(&["run_0001"]),
            None,
        )
        .expect("append decision");
        assert_eq!(entry.decision_id, "decision_0001");
        save_store_atomic(&dir, &store).expect("save store");

        let store2 = ensure_main_line(&dir, "session_0001", None).expect("ensure again");
        assert_eq!(store2.lines.len(), 1);
        assert_eq!(store2.lines[0].decisions.len(), 1);
        assert_eq!(store2.lines[0].decisions[0].rationale, "keep this");
        assert_eq!(store2.lines[0].latest_run_id.as_deref(), Some("run_0001"));

        // Idempotent: a third call changes nothing (no timestamp churn).
        let store3 = ensure_main_line(&dir, "session_0001", None).expect("ensure thrice");
        assert_eq!(store2, store3);
    }

    #[test]
    fn store_roundtrips_through_disk() {
        let dir = temp_test_dir("roundtrip");
        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![sample_record()],
        };
        store.lines[0].pinned_snapshot = Some(build_pinned_snapshot(
            &ids(&["v1"]),
            &ids(&["l1"]),
            Some("fp1"),
            Some("sha1"),
            BTreeMap::new(),
        ));
        save_store_atomic(&dir, &store).expect("save");
        let loaded = load_store(&dir).expect("load").expect("present");
        assert_eq!(loaded, store);
    }

    #[test]
    fn line_ids_are_validated_and_sequential() {
        assert!(is_valid_line_id("line_0001"));
        assert!(is_valid_line_id("line_12345"));
        assert!(!is_valid_line_id(""));
        assert!(!is_valid_line_id("line_"));
        assert!(!is_valid_line_id("line_0000"));
        assert!(!is_valid_line_id("line_001"));
        assert!(!is_valid_line_id("line_01a0"));
        assert!(!is_valid_line_id("session_0001"));

        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![],
        };
        assert_eq!(next_line_id(&store), "line_0001");
        let mut first = sample_record();
        first.line_id = "line_0001".to_string();
        store.lines.push(first);
        assert_eq!(next_line_id(&store), "line_0002");
        let mut gapped = sample_record();
        gapped.line_id = "line_0007".to_string();
        store.lines.push(gapped);
        assert_eq!(next_line_id(&store), "line_0008");
    }

    #[test]
    fn create_line_forks_from_same_session_run() {
        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![],
        };
        let known = ids(&["run_0001", "run_0002"]);
        let mut req = create_req("Fork A", &["run_0001"]);
        req.rationale = Some("evidence looks good".to_string());
        let line = create_line(&mut store, "session_0001", "agent:test", req, &known, None)
            .expect("create fork");
        assert_eq!(line.line_id, "line_0001");
        assert_eq!(line.base_run_ids, ids(&["run_0001"]));
        assert_eq!(line.latest_run_id.as_deref(), Some("run_0001"));
        assert_eq!(line.data_mode, LineDataMode::FollowSession);
        assert_eq!(line.decisions.len(), 1);
        assert_eq!(line.decisions[0].evidence_run_ids, ids(&["run_0001"]));

        // Same-session prefixed parent IDs normalize to the bare run ID.
        let line2 = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("Fork B", &["session_0001:run_0002"]),
            &known,
            None,
        )
        .expect("create prefixed fork");
        assert_eq!(line2.line_id, "line_0002");
        assert_eq!(line2.base_run_ids, ids(&["run_0002"]));
        assert_eq!(store.lines.len(), 2);
    }

    #[test]
    fn create_line_rejects_bad_parents_and_titles() {
        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![],
        };
        let known = ids(&["run_0001"]);

        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("X", &["session_0002:run_0001"]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "wrong_session_parent");
        assert_eq!(err.to_json()["reason_code"], "wrong_session_parent");
        assert!(!err.suggested_tools.is_empty());

        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("X", &["session_0001:run_9999"]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "unknown_parent_run");

        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("X", &["run_9999"]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "unknown_parent_run");
        assert!(!err.suggested_tools.is_empty());

        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("X", &["run_0001", "run_0001"]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "duplicate_parent_run");

        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("   ", &[]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "invalid_title");

        let long = "x".repeat(121);
        let err = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req(&long, &[]),
            &known,
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "invalid_title");

        assert!(store.lines.is_empty());
    }

    #[test]
    fn update_line_never_touches_lineage_fields() {
        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![],
        };
        let known = ids(&["run_0001", "run_0002"]);
        let line = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("Fork", &["run_0001"]),
            &known,
            None,
        )
        .expect("create line");
        let created_at = line.created_at_ms;

        let upd = UpdateLineRequest {
            title: Some("Renamed".to_string()),
            goal: Some("beat val".to_string()),
            status: Some(ExperimentLineStatus::Paused),
            outcome: Some(ExperimentLineOutcome::Promoted),
            working_brief: Some("summary".to_string()),
            next_action: Some("next".to_string()),
            ..UpdateLineRequest::default()
        };
        let updated =
            update_line(&mut store, &line.line_id, "agent:test", upd).expect("update line");
        assert_eq!(updated.title, "Renamed");
        assert_eq!(updated.goal, "beat val");
        assert_eq!(updated.status, ExperimentLineStatus::Paused);
        assert_eq!(updated.outcome, Some(ExperimentLineOutcome::Promoted));
        assert_eq!(updated.working_brief.summary, "summary");
        assert_eq!(updated.working_brief.next_action, "next");
        assert_eq!(updated.base_run_ids, ids(&["run_0001"]));
        assert_eq!(updated.latest_run_id.as_deref(), Some("run_0001"));
        assert_eq!(updated.created_at_ms, created_at);
        assert_eq!(updated.line_id, line.line_id);
        assert_eq!(updated.session_id, "session_0001");

        set_latest_run_id(&mut store, &line.line_id, "run_0002").expect("set latest");

        let upd = UpdateLineRequest {
            clear_outcome: true,
            working_brief: Some("summary2".to_string()),
            decision_rationale: Some("val improved".to_string()),
            decision_evidence_run_ids: Some(ids(&["run_0002"])),
            decision_strategy: Some("continue".to_string()),
            ..UpdateLineRequest::default()
        };
        let updated =
            update_line(&mut store, &line.line_id, "agent:test", upd).expect("update line 2");
        assert_eq!(updated.outcome, None);
        assert_eq!(updated.latest_run_id.as_deref(), Some("run_0002"));
        assert_eq!(updated.base_run_ids, ids(&["run_0001"]));
        assert_eq!(updated.decisions.len(), 1);
        assert_eq!(updated.decisions[0].rationale, "val improved");
        assert_eq!(updated.decisions[0].strategy.as_deref(), Some("continue"));

        let err = update_line(
            &mut store,
            "line_9999",
            "agent:test",
            UpdateLineRequest::default(),
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "line_not_found");
    }

    #[test]
    fn append_decision_rejects_empty_rationale_and_unknown_line() {
        let mut store = ExperimentLinesStore {
            version: 1,
            lines: vec![sample_record()],
        };
        let err =
            append_decision(&mut store, "line_0002", "agent:test", "  ", vec![], None).unwrap_err();
        assert_eq!(err.reason_code, "invalid_decision");

        let err = append_decision(
            &mut store,
            "line_9999",
            "agent:test",
            "because",
            vec![],
            None,
        )
        .unwrap_err();
        assert_eq!(err.reason_code, "line_not_found");

        let entry = append_decision(
            &mut store,
            "line_0002",
            "agent:test",
            "because val",
            ids(&["run_0001"]),
            Some("continue".to_string()),
        )
        .expect("append decision");
        assert_eq!(entry.decision_id, "decision_0001");
        assert_eq!(store.lines[0].decisions.len(), 1);
    }

    #[test]
    fn delete_empty_line_guards_main_and_non_empty() {
        let dir = temp_test_dir("delete");
        let mut store = ensure_main_line(&dir, "session_0001", None).expect("ensure main");

        let err = delete_empty_line(&mut store, MAIN_LINE_ID, 0).unwrap_err();
        assert_eq!(err.reason_code, "cannot_delete_main_line");
        assert!(!err.suggested_tools.is_empty());

        let known = ids(&["run_0001"]);
        let line = create_line(
            &mut store,
            "session_0001",
            "agent:test",
            create_req("Empty", &["run_0001"]),
            &known,
            None,
        )
        .expect("create line");

        let err = delete_empty_line(&mut store, &line.line_id, 2).unwrap_err();
        assert_eq!(err.reason_code, "line_has_runs");
        assert!(!err.suggested_tools.is_empty());

        let removed = delete_empty_line(&mut store, &line.line_id, 0).expect("delete empty");
        assert_eq!(removed.line_id, line.line_id);
        assert_eq!(store.lines.len(), 1);

        let err = delete_empty_line(&mut store, "line_9999", 0).unwrap_err();
        assert_eq!(err.reason_code, "line_not_found");
    }

    #[test]
    fn pinned_snapshot_hash_is_deterministic_and_sorted() {
        let rubrics = BTreeMap::from([("squat".to_string(), "1.0".to_string())]);
        let a = build_pinned_snapshot(
            &ids(&["v2", "v1", "v1"]),
            &ids(&["l2", "l1"]),
            Some("fp1"),
            Some("sha1"),
            rubrics.clone(),
        );
        let b = build_pinned_snapshot(
            &ids(&["v1", "v2"]),
            &ids(&["l1", "l2"]),
            Some("fp1"),
            Some("sha1"),
            rubrics,
        );
        assert_eq!(a.video_ids, ids(&["v1", "v2"]));
        assert_eq!(a.label_ids, ids(&["l1", "l2"]));
        assert_eq!(a.content_sha256, b.content_sha256);
        assert_eq!(a.content_sha256.len(), 64);

        let c = build_pinned_snapshot(
            &ids(&["v1", "v9"]),
            &ids(&["l1", "l2"]),
            Some("fp1"),
            Some("sha1"),
            BTreeMap::new(),
        );
        assert_ne!(a.content_sha256, c.content_sha256);
    }

    #[test]
    fn pinned_drift_flags_missing_inputs_and_lock_changes() {
        let line = pinned_line();

        let drift = compute_drift(
            &line,
            &ids(&["v1", "v2", "v4"]),
            &ids(&["l1", "l2", "l3"]),
            Some("fp2"),
            Some("sha1"),
        );
        assert_eq!(drift.data_mode, LineDataMode::Pinned);
        assert_eq!(drift.removed_video_ids, ids(&["v3"]));
        assert_eq!(drift.added_video_ids, ids(&["v4"]));
        assert_eq!(drift.added_label_ids, ids(&["l3"]));
        assert!(drift.removed_label_ids.is_empty());
        assert!(drift.incomplete);
        assert!(drift.test_lock_changed);
        assert!(!drift.pose_model_changed);
        assert!(drift.has_drift);
        assert!(!drift.warnings.is_empty());

        let drift = compute_drift(
            &line,
            &ids(&["v1", "v2", "v3"]),
            &ids(&["l1", "l2"]),
            Some("fp1"),
            Some("sha2"),
        );
        assert!(drift.pose_model_changed);
        assert!(!drift.test_lock_changed);
        assert!(!drift.incomplete);

        let drift = compute_drift(
            &line,
            &ids(&["v1", "v2", "v3"]),
            &ids(&["l1", "l2"]),
            Some("fp1"),
            Some("sha1"),
        );
        assert!(!drift.has_drift);
        assert!(!drift.incomplete);
        assert!(drift.warnings.is_empty());
    }

    #[test]
    fn follow_session_drift_tracks_additions_without_incomplete() {
        let mut line = pinned_line();
        line.data_mode = LineDataMode::FollowSession;
        line.pinned_snapshot = None;
        let drift = compute_drift(
            &line,
            &ids(&["v1", "v2"]),
            &ids(&["l1"]),
            Some("fpX"),
            Some("shaY"),
        );
        assert_eq!(drift.data_mode, LineDataMode::FollowSession);
        assert_eq!(drift.added_video_ids, ids(&["v1", "v2"]));
        assert_eq!(drift.added_label_ids, ids(&["l1"]));
        assert!(drift.removed_video_ids.is_empty());
        assert!(!drift.incomplete);
        assert!(!drift.test_lock_changed);
        assert!(!drift.pose_model_changed);
        assert!(drift.has_drift);
    }

    #[test]
    fn pinned_line_without_snapshot_is_incomplete() {
        let mut line = pinned_line();
        line.pinned_snapshot = None;
        let drift = compute_drift(&line, &[], &[], None, None);
        assert!(drift.incomplete);
        assert!(drift.has_drift);
        assert!(!drift.warnings.is_empty());
    }

    #[test]
    fn build_line_context_has_exact_decision5_keys_and_caps_decisions() {
        let mut line = sample_record();
        line.latest_run_id = Some("run_0009".to_string());
        for i in 1..=15u64 {
            line.decisions.push(LineDecisionEntry {
                decision_id: format!("decision_{i:04}"),
                actor: "agent:test".to_string(),
                created_at_ms: i,
                rationale: format!("r{i}"),
                evidence_run_ids: vec![],
                strategy: None,
            });
        }

        let ctx = build_line_context(
            json!({ "session_id": "session_0001", "title": "Study" }),
            &line,
            json!({ "runs": [] }),
            json!({ "best_val": null }),
            json!({ "test_budget": {} }),
            json!([]),
            0,
        );
        let obj = ctx.as_object().expect("context object");
        let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        let expected: BTreeSet<&str> = [
            "training_session",
            "experiment_line",
            "starting_point",
            "working_brief",
            "lineage",
            "evidence",
            "constraints",
            "recent_decisions",
            "suggested_tools",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);

        let recent = obj["recent_decisions"].as_array().expect("recent array");
        assert_eq!(recent.len(), 10);
        assert_eq!(recent.first().expect("first")["rationale"], "r6");
        assert_eq!(recent.last().expect("last")["rationale"], "r15");

        assert_eq!(obj["lineage"]["latest_run_id"], "run_0009");
        assert_eq!(obj["experiment_line"]["line_id"], "line_0002");
        assert_eq!(obj["experiment_line"]["title"], "Sample");
        assert_eq!(obj["experiment_line"]["status"], "active");
        assert_eq!(obj["experiment_line"]["outcome"], serde_json::Value::Null);
        assert_eq!(obj["starting_point"]["base_run_ids"], json!(["run_0001"]));
        assert_eq!(obj["starting_point"]["data_mode"], "follow_session");
        assert_eq!(obj["working_brief"]["summary"], "brief");
        assert_eq!(obj["constraints"]["warnings"], json!([]));

        let capped = build_line_context(
            json!({}),
            &line,
            json!({}),
            json!({}),
            json!({}),
            json!([]),
            3,
        );
        let recent = capped["recent_decisions"].as_array().expect("recent array");
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0]["rationale"], "r13");
        assert_eq!(recent[2]["rationale"], "r15");
    }

    #[test]
    fn legacy_line_json_gets_defaults() {
        let value = json!({
            "line_id": "line_0001",
            "session_id": "session_0001",
            "title": "Main",
            "working_brief": {
                "summary": "s",
                "next_action": "n",
                "updated_by": "a",
                "updated_at_ms": 1
            },
            "created_by": "system",
            "created_at_ms": 1,
            "updated_at_ms": 1
        });
        let line: ExperimentLineRecord = serde_json::from_value(value).expect("parse legacy line");
        assert_eq!(line.status, ExperimentLineStatus::Active);
        assert_eq!(line.data_mode, LineDataMode::FollowSession);
        assert_eq!(line.outcome, None);
        assert!(line.base_run_ids.is_empty());
        assert!(line.decisions.is_empty());
        assert!(line.latest_run_id.is_none());
    }

    #[test]
    fn run_line_ref_counts_legacy_runs_as_main() {
        let runs = vec![
            RunLineRef::new("run_0001", "session_0001"),
            RunLineRef {
                run_id: "run_0002".to_string(),
                session_id: "session_0001".to_string(),
                line_id: Some("line_0002".to_string()),
            },
        ];
        assert_eq!(count_runs_in_line(&runs, MAIN_LINE_ID), 1);
        assert_eq!(count_runs_in_line(&runs, "line_0002"), 1);
        assert_eq!(count_runs_in_line(&runs, "line_9999"), 0);
    }
}
