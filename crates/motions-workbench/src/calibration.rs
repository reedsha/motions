//! Step 6 — Calibration of LLM/agent rep labels against expert gold labels.
//!
//! Gold ground truth is stored on `RepLabel::gold_reference` so agent `submissions`
//! for the same `rep_id` stay intact and can be compared against expert verdicts.
//! Reps are split strictly by `person_id` into deterministic `tune` and `check` halves;
//! reported accuracy / Cohen's kappa on `check` decide per-fault auto-label trust.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::evidence;
use crate::labeling::resolve_consensus;
use crate::rubrics::Rubric;
use crate::state::{
    AppState, FaultDecider, FaultVerdict, LabelSource, LabelStatus, RepLabel, Verdict, VideoEntry,
    now_ms,
};

pub use crate::state::{GoldFaultVerdict, GoldReference};

pub const DEFAULT_KAPPA_THRESHOLD: f32 = 0.60;
pub const DEFAULT_MIN_SAMPLES: usize = 5;
pub const DEFAULT_SEED: u64 = 42;

// ---------------------------------------------------------------------------
// Report types
// ---------------------------------------------------------------------------

/// Agreement statistics for one half (`tune` or `check`) of one metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricStats {
    pub n_evaluated: usize,
    pub accuracy: f32,
    pub cohen_kappa: f32,
    pub cant_tell_rate: f32,
    /// Pairs where both gold and agent produced a verdict before `cant_tell` filtering.
    pub candidate_pairs: usize,
}

/// Per-`(exercise_id, fault_id)` (or `"overall"`) calibration result.
/// Top-level `n_evaluated`, `accuracy`, `cohen_kappa`, `cant_tell_rate`, and
/// `recommended_enabled` report the honest `check` half; `tune` is reported separately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetric {
    pub exercise_id: String,
    /// Rubric fault ID, or `"overall"` for the whole-rep quality label.
    pub fault_id: String,
    pub kind: String, // "overall" | "fault"
    pub decided_by: Option<String>, // "code" | "llm" | None
    pub n_evaluated: usize,
    pub accuracy: f32,
    pub cohen_kappa: f32,
    pub cant_tell_rate: f32,
    pub recommended_enabled: bool,
    pub check: MetricStats,
    pub tune: MetricStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisabledFaultRecord {
    pub exercise_id: String,
    pub fault_id: String,
    pub cohen_kappa: f32,
    pub n_evaluated: usize,
    pub kappa_threshold: f32,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub generated_at_ms: u64,
    pub exercise_id: Option<String>,
    pub kappa_threshold: f32,
    pub min_samples: usize,
    pub seed: u64,
    /// Total labels with gold ground truth (ignoring agent votes and exercise filter).
    pub total_gold_labels: usize,
    /// Gold labels with at least one agent submission included in evaluation.
    pub eligible_reps: usize,
    pub tune_reps: usize,
    pub check_reps: usize,
    pub tune_people: Vec<String>,
    pub check_people: Vec<String>,
    pub warnings: Vec<String>,
    pub metrics: Vec<CalibrationMetric>,
    pub applied: bool,
    pub disabled_faults: Vec<DisabledFaultRecord>,
}

// ---------------------------------------------------------------------------
// Pure calibration engine
// ---------------------------------------------------------------------------

fn fnv1a_hash(input: &str, seed: u64) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for byte in input.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

struct EvalEntry {
    exercise_id: String,
    person_id: String,
    gold_overall: String,
    gold_faults: BTreeMap<String, Verdict>,
    agent_overall: String,
    agent_faults: BTreeMap<String, Verdict>,
}

fn extract_gold(label: &RepLabel) -> Option<(String, BTreeMap<String, Verdict>)> {
    if let Some(g) = &label.gold_reference {
        if g.overall != "good" && g.overall != "needs_work" {
            return None;
        }
        let map = g
            .fault_verdicts
            .iter()
            .map(|fv| (fv.fault_id.clone(), fv.verdict))
            .collect();
        return Some((g.overall.clone(), map));
    }
    if label.status == LabelStatus::Gold
        && (label.quality == "good" || label.quality == "needs_work")
    {
        let map = label
            .fault_verdicts
            .iter()
            .map(|fv| (fv.fault_id.clone(), fv.verdict))
            .collect();
        return Some((label.quality.clone(), map));
    }
    None
}

fn eval_half(entries: &[EvalEntry], exercise_id: &str, fault_id: &str) -> MetricStats {
    let is_overall = fault_id == "overall";
    let (c0, c1) = if is_overall { ("good", "needs_work") } else { ("no", "yes") };
    let mut candidate_pairs = 0usize;
    let mut ignored_cant_tell = 0usize;
    let mut n_eval = 0usize;
    let mut n_correct = 0usize;
    let (mut gold_c0, mut gold_c1, mut agent_c0, mut agent_c1) = (0usize, 0usize, 0usize, 0usize);

    for e in entries.iter().filter(|e| e.exercise_id == exercise_id) {
        let (g_str, a_str) = if is_overall {
            if (e.gold_overall.as_str() != c0 && e.gold_overall.as_str() != c1)
                || (e.agent_overall.as_str() != c0 && e.agent_overall.as_str() != c1)
            {
                continue;
            }
            candidate_pairs += 1;
            (e.gold_overall.as_str(), e.agent_overall.as_str())
        } else {
            let (Some(gv), Some(av)) = (e.gold_faults.get(fault_id), e.agent_faults.get(fault_id))
            else {
                continue;
            };
            candidate_pairs += 1;
            if *gv == Verdict::CantTell || *av == Verdict::CantTell {
                ignored_cant_tell += 1;
                continue;
            }
            (gv.as_str(), av.as_str())
        };

        n_eval += 1;
        if g_str == a_str {
            n_correct += 1;
        }
        if g_str == c0 {
            gold_c0 += 1;
        } else {
            gold_c1 += 1;
        }
        if a_str == c0 {
            agent_c0 += 1;
        } else {
            agent_c1 += 1;
        }
    }

    let (accuracy, cohen_kappa) = if n_eval == 0 {
        (0.0f32, 0.0f32)
    } else {
        let n = n_eval as f64;
        let p_o = n_correct as f64 / n;
        let p_e = (gold_c0 as f64 / n) * (agent_c0 as f64 / n)
            + (gold_c1 as f64 / n) * (agent_c1 as f64 / n);
        let k = if (1.0 - p_e).abs() < 1e-12 {
            if (p_o - 1.0).abs() < 1e-12 { 1.0 } else { 0.0 }
        } else {
            (p_o - p_e) / (1.0 - p_e)
        };
        (p_o as f32, k.clamp(-1.0, 1.0) as f32)
    };

    let cant_tell_rate = if candidate_pairs == 0 {
        0.0
    } else {
        ignored_cant_tell as f32 / candidate_pairs as f32
    };

    MetricStats {
        n_evaluated: n_eval,
        accuracy,
        cohen_kappa,
        cant_tell_rate,
        candidate_pairs,
    }
}

/// Computes a deterministic per-fault calibration report from gold labels + agent submissions.
///
/// `labels` may contain any labels; only those with gold ground truth
/// (`gold_reference`, or `status == Gold` fallback) and at least one agent `submission`
/// are evaluated. People are split deterministically by `person_id` into `tune` (50%)
/// and `check` (50%). When fewer than 2 people exist, all reps go into `check` with a warning.
pub fn compute_calibration(
    labels: &[RepLabel],
    rubrics: &BTreeMap<String, Rubric>,
    kappa_threshold: f32,
    min_samples: usize,
    seed: u64,
) -> CalibrationReport {
    let total_gold_labels = labels
        .iter()
        .filter(|l| l.gold_reference.is_some() || l.status == LabelStatus::Gold)
        .count();

    let mut entries: Vec<EvalEntry> = Vec::new();
    for label in labels {
        if label.submissions.is_empty() {
            continue;
        }
        let Some((gold_overall, gold_faults)) = extract_gold(label) else {
            continue;
        };
        // Reuses the exact Step 4 consensus rule over agent submissions:
        // 1 submission -> that submission's overall & verdicts; 2+ -> consensus.
        let (_, agent_overall, agent_fvs) = resolve_consensus(&label.submissions, &[], 1);
        let agent_faults = agent_fvs
            .into_iter()
            .filter(|fv| fv.decided_by == FaultDecider::Llm)
            .map(|fv| (fv.fault_id, fv.verdict))
            .collect();
        entries.push(EvalEntry {
            exercise_id: label.exercise_id.clone(),
            person_id: label.person_id.clone(),
            gold_overall,
            gold_faults,
            agent_overall,
            agent_faults,
        });
    }

    let unique_people: BTreeSet<String> = entries.iter().map(|e| e.person_id.clone()).collect();
    let (tune_people, check_people, warnings) = if unique_people.len() < 2 {
        let check_people: Vec<String> = unique_people.into_iter().collect();
        let warnings = if check_people.is_empty() {
            vec![
                "No gold-labeled reps with agent submissions were found; calibration metrics are empty."
                    .to_string(),
            ]
        } else {
            vec![format!(
                "Only 1 person ({}) has gold labels with agent submissions; placing all reps in the check half and leaving tune empty (person-level tune/check split needs >=2 people).",
                check_people[0]
            )]
        };
        (Vec::new(), check_people, warnings)
    } else {
        let mut ordered: Vec<String> = unique_people.into_iter().collect();
        ordered.sort_by_key(|p| (fnv1a_hash(p, seed), p.clone()));
        let tune_count = (ordered.len() / 2).clamp(1, ordered.len() - 1);
        let mut tune_people = ordered[..tune_count].to_vec();
        let mut check_people = ordered[tune_count..].to_vec();
        tune_people.sort();
        check_people.sort();
        (tune_people, check_people, Vec::new())
    };

    let tune_set: BTreeSet<&str> = tune_people.iter().map(String::as_str).collect();
    let tune_entries: Vec<EvalEntry> = entries
        .iter()
        .filter(|e| tune_set.contains(e.person_id.as_str()))
        .map(|e| EvalEntry {
            exercise_id: e.exercise_id.clone(),
            person_id: e.person_id.clone(),
            gold_overall: e.gold_overall.clone(),
            gold_faults: e.gold_faults.clone(),
            agent_overall: e.agent_overall.clone(),
            agent_faults: e.agent_faults.clone(),
        })
        .collect();
    let check_entries: Vec<EvalEntry> = entries
        .iter()
        .filter(|e| !tune_set.contains(e.person_id.as_str()))
        .map(|e| EvalEntry {
            exercise_id: e.exercise_id.clone(),
            person_id: e.person_id.clone(),
            gold_overall: e.gold_overall.clone(),
            gold_faults: e.gold_faults.clone(),
            agent_overall: e.agent_overall.clone(),
            agent_faults: e.agent_faults.clone(),
        })
        .collect();

    let mut keys: BTreeSet<(String, String)> = BTreeSet::new();
    for e in &entries {
        keys.insert((e.exercise_id.clone(), "overall".to_string()));
        for fid in e.gold_faults.keys() {
            keys.insert((e.exercise_id.clone(), fid.clone()));
        }
    }

    let mut metrics = Vec::new();
    for (exercise_id, fault_id) in keys {
        let check = eval_half(&check_entries, &exercise_id, &fault_id);
        let tune = eval_half(&tune_entries, &exercise_id, &fault_id);
        let recommended_enabled = check.n_evaluated > 0
            && check.n_evaluated >= min_samples
            && check.cohen_kappa >= kappa_threshold;
        let is_overall = fault_id == "overall";
        let decided_by = if is_overall {
            None
        } else {
            rubrics
                .get(&exercise_id)
                .and_then(|r| r.fault(&fault_id))
                .map(|f| f.decided_by.as_str().to_string())
        };
        metrics.push(CalibrationMetric {
            exercise_id,
            fault_id,
            kind: if is_overall { "overall".to_string() } else { "fault".to_string() },
            decided_by,
            n_evaluated: check.n_evaluated,
            accuracy: check.accuracy,
            cohen_kappa: check.cohen_kappa,
            cant_tell_rate: check.cant_tell_rate,
            recommended_enabled,
            check,
            tune,
        });
    }

    CalibrationReport {
        generated_at_ms: 0,
        exercise_id: None,
        kappa_threshold,
        min_samples,
        seed,
        total_gold_labels,
        eligible_reps: entries.len(),
        tune_reps: tune_entries.len(),
        check_reps: check_entries.len(),
        tune_people,
        check_people,
        warnings,
        metrics,
        applied: false,
        disabled_faults: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Applying auto-disable to rubric JSON files (atomic, non-corrupting)
// ---------------------------------------------------------------------------

fn find_rubric_files(rubrics_dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut map = BTreeMap::new();
    if !rubrics_dir.is_dir() {
        bail!("rubrics directory not found: {}", rubrics_dir.display());
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(rubrics_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    for path in paths {
        let raw = fs::read_to_string(&path)?;
        let rubric: Rubric = serde_json::from_str(&raw)
            .with_context(|| format!("parse rubric {}", path.display()))?;
        map.entry(rubric.exercise_id).or_insert(path);
    }
    Ok(map)
}

fn write_typed_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let tmp = path.with_extension("json.cal.tmp");
    let bytes = serde_json::to_vec_pretty(value)?;
    fs::write(&tmp, bytes).with_context(|| format!("write temp {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Shared deterministic filter for metrics recommended for `auto_label_enabled = false`.
fn failing_calibration_metrics(report: &CalibrationReport) -> Vec<&CalibrationMetric> {
    report
        .metrics
        .iter()
        .filter(|m| {
            m.kind == "fault"
                && m.fault_id != "overall"
                && m.n_evaluated > 0
                && m.n_evaluated >= report.min_samples
                && !m.recommended_enabled
        })
        .collect()
}

/// Sets `auto_label_enabled = false` on LLM faults in `rubrics` whose check-half
/// calibration failed the threshold with `n_evaluated >= min_samples`.
/// Only edits `auto_label_enabled` inside fault objects (other fields are untouched),
/// validates the resulting rubric, and writes atomically.
///
/// Offline directory helper (unit tests / explicit directory tooling). Live server
/// endpoints use `apply_calibration_to_layered_profiles` so overrides land in
/// `<data_dir>/exercises/` and never mutate `repo_root/rubrics/` or create Layer 2 files.
pub fn apply_calibration_to_rubric_dir(
    rubrics_dir: &Path,
    report: &CalibrationReport,
) -> Result<Vec<DisabledFaultRecord>> {
    let failing = failing_calibration_metrics(report);
    if failing.is_empty() {
        return Ok(Vec::new());
    }

    let files = find_rubric_files(rubrics_dir)?;
    let mut disabled = Vec::new();

    for m in failing {
        let Some(path) = files.get(&m.exercise_id) else {
            continue;
        };
        let raw = fs::read_to_string(path)?;
        let mut value: Value = serde_json::from_str(&raw)?;
        let mut changed = false;
        let mut is_llm = false;
        if let Some(arr) = value.get_mut("faults").and_then(Value::as_array_mut) {
            for f in arr.iter_mut() {
                let matches = f.get("id").and_then(Value::as_str) == Some(m.fault_id.as_str());
                if !matches {
                    continue;
                }
                if f.get("decided_by").and_then(Value::as_str) != Some("llm") {
                    continue;
                }
                is_llm = true;
                if f.get("auto_label_enabled").and_then(Value::as_bool) != Some(false) {
                    f["auto_label_enabled"] = json!(false);
                    changed = true;
                }
            }
        }
        if !is_llm {
            // Never disable code-decided or unknown faults.
            continue;
        }

        // Verify the modified document still parses as a valid Rubric.
        let parsed: Rubric = serde_json::from_value(value.clone())?;
        parsed.validate()?;

        if changed {
            write_typed_json_atomic(path, &value)?;
        }
        disabled.push(DisabledFaultRecord {
            exercise_id: m.exercise_id.clone(),
            fault_id: m.fault_id.clone(),
            cohen_kappa: m.cohen_kappa,
            n_evaluated: m.n_evaluated,
            kappa_threshold: report.kappa_threshold,
            reason: if changed {
                format!(
                    "Disabled auto-labeling: check-half Cohen's kappa {:.3} < threshold {:.3} (n_evaluated={}, min_samples={})",
                    m.cohen_kappa, report.kappa_threshold, m.n_evaluated, report.min_samples
                )
            } else {
                "Already auto_label_enabled=false; check-half calibration also failed threshold".to_string()
            },
        });
    }

    Ok(disabled)
}

/// Applies calibration auto-disables through the layered exercise profile store
/// (`<data_dir>/exercises/<exercise_id>.json` via `profiles::save_profile_atomic`),
/// matching `rubrics_set_fault` (`PATCH /api/rubrics/{id}/faults/{fault_id}`).
///
/// Never writes to `repo_root/rubrics/` (which would mutate repo files, fail on read-only
/// install directories, or create Layer 2 `<data_dir>/rubrics/` overrides that shadow
/// starter rubrics). `target_joints` is preserved on every fault.
pub fn apply_calibration_to_layered_profiles(
    data_dir: &Path,
    repo_root: &Path,
    report: &CalibrationReport,
) -> anyhow::Result<Vec<DisabledFaultRecord>> {
    let failing = failing_calibration_metrics(report);
    if failing.is_empty() {
        return Ok(Vec::new());
    }

    let mut by_exercise: BTreeMap<String, Vec<&CalibrationMetric>> = BTreeMap::new();
    for m in failing {
        by_exercise
            .entry(m.exercise_id.clone())
            .or_default()
            .push(m);
    }

    let mut disabled = Vec::new();
    for (exercise_id, metrics_for_ex) in by_exercise {
        let Some((mut profile, _source)) =
            crate::profiles::load_profile_layered(data_dir, repo_root, &exercise_id)
                .map_err(|e| anyhow::anyhow!(e))?
        else {
            continue;
        };

        let mut profile_changed = false;
        for m in metrics_for_ex {
            let Some(fault) = profile.faults.iter_mut().find(|f| f.id == m.fault_id) else {
                continue;
            };
            // Never disable code-decided faults (same rule as apply_calibration_to_rubric_dir).
            if fault.decided_by != FaultDecider::Llm {
                continue;
            }
            let was_enabled = fault.auto_label_enabled;
            if was_enabled {
                fault.auto_label_enabled = false;
                profile_changed = true;
            }
            disabled.push(DisabledFaultRecord {
                exercise_id: m.exercise_id.clone(),
                fault_id: m.fault_id.clone(),
                cohen_kappa: m.cohen_kappa,
                n_evaluated: m.n_evaluated,
                kappa_threshold: report.kappa_threshold,
                reason: if was_enabled {
                    format!(
                        "Disabled auto-labeling: check-half Cohen's kappa {:.3} < threshold {:.3} (n_evaluated={}, min_samples={})",
                        m.cohen_kappa, report.kappa_threshold, m.n_evaluated, report.min_samples
                    )
                } else {
                    "Already auto_label_enabled=false; check-half calibration also failed threshold".to_string()
                },
            });
        }

        if profile_changed {
            crate::profiles::save_profile_atomic(data_dir, repo_root, profile)
                .map_err(|e| anyhow::anyhow!(e))?;
        }
    }

    disabled.sort_by(|a, b| {
        (&a.exercise_id, &a.fault_id).cmp(&(&b.exercise_id, &b.fault_id))
    });
    Ok(disabled)
}

// ---------------------------------------------------------------------------
// HTTP handlers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct GoldFaultInput {
    pub fault_id: String,
    pub verdict: Verdict,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GoldLabelInput {
    #[serde(default)]
    pub rep_id: Option<String>,
    pub video_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub overall: String,
    #[serde(default)]
    pub faults: Vec<GoldFaultInput>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GoldImportBody {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    labels: Option<Vec<GoldLabelInput>>,
}

fn parse_gold_file(raw: &str) -> std::result::Result<Vec<GoldLabelInput>, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("invalid gold JSON: {e}"))?;
    if v.is_array() {
        serde_json::from_value(v).map_err(|e| format!("invalid gold label entries: {e}"))
    } else if v.is_object() {
        let body: GoldImportBody =
            serde_json::from_value(v).map_err(|e| format!("invalid gold JSON body: {e}"))?;
        body.labels
            .ok_or_else(|| "gold file object must contain a 'labels' array".to_string())
    } else {
        Err("gold file must be a JSON array or an object with a 'labels' array".to_string())
    }
}

fn gold_faults_to_verdicts(
    gold: &[GoldFaultVerdict],
    rubric: Option<&Rubric>,
) -> Vec<FaultVerdict> {
    gold.iter()
        .map(|fv| {
            let decided_by = rubric
                .and_then(|r| r.fault(&fv.fault_id))
                .map(|f| f.decided_by)
                .unwrap_or(FaultDecider::Llm);
            FaultVerdict {
                fault_id: fv.fault_id.clone(),
                decided_by,
                verdict: fv.verdict,
                confidence: if fv.verdict == Verdict::CantTell { 0.0 } else { 1.0 },
                evidence_frame: None,
                reason: fv
                    .reason
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "Dataset expert annotation".to_string()),
            }
        })
        .collect()
}

fn unique_gold_label_id(labels: &[RepLabel], base: &str) -> String {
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

fn gold_bad_request(problems: Vec<String>) -> Response {
    let msg = format!(
        "gold label import rejected ({} error{}); nothing was imported",
        problems.len(),
        if problems.len() == 1 { "" } else { "s" }
    );
    (StatusCode::BAD_REQUEST, Json(json!({ "error": msg, "errors": problems }))).into_response()
}

/// `POST /api/labels/gold/import` — imports expert gold labels from inline `labels` or `path`.
pub async fn import_gold_labels(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let body_val: GoldImportBody = if body.iter().all(|b| b.is_ascii_whitespace()) {
        GoldImportBody { path: None, labels: None }
    } else {
        match serde_json::from_slice(&body) {
            Ok(b) => b,
            Err(e) => {
                return gold_bad_request(vec![format!(
                    "invalid JSON body (expected 'path' or 'labels' with fault verdicts yes/no/cant_tell): {e}"
                )]);
            }
        }
    };

    let inputs: Vec<GoldLabelInput> = if let Some(p) = body_val
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let path = PathBuf::from(p);
        match fs::read_to_string(&path) {
            Ok(raw) => match parse_gold_file(&raw) {
                Ok(list) => list,
                Err(e) => return gold_bad_request(vec![format!("{}: {e}", path.display())]),
            },
            Err(e) => {
                return gold_bad_request(vec![format!("cannot read gold file {}: {e}", path.display())]);
            }
        }
    } else if let Some(list) = body_val.labels {
        list
    } else {
        return gold_bad_request(vec![
            "provide either 'path' (file path string) or inline 'labels' array".to_string(),
        ]);
    };

    if inputs.is_empty() {
        return gold_bad_request(vec!["gold label list is empty".to_string()]);
    }

    let videos: BTreeMap<String, VideoEntry> = {
        let idx = state.index.read().await;
        idx.videos
            .iter()
            .map(|v| (v.video_id.clone(), v.clone()))
            .collect()
    };

    // Load rubrics per exercise (from state.repo_root/rubrics).
    let mut rubric_cache: BTreeMap<String, Option<Rubric>> = BTreeMap::new();
    let mut problems: Vec<String> = Vec::new();
    for (i, item) in inputs.iter().enumerate() {
        let video = videos.get(item.video_id.trim());
        match video {
            None => problems.push(format!(
                "labels[{i}] references unknown video_id '{}' (not imported)",
                item.video_id
            )),
            Some(v) => {
                if !rubric_cache.contains_key(&v.exercise_id) {
                    let dir = state.repo_root.join("rubrics");
                    let ex = v.exercise_id.clone();
                    let r = tokio::task::spawn_blocking(move || {
                        crate::rubrics::load_rubric(&dir, &ex)
                    })
                    .await;
                    let r = r.ok().and_then(std::result::Result::ok).flatten();
                    rubric_cache.insert(v.exercise_id.clone(), r);
                }
            }
        }
        if item.video_id.trim().is_empty() {
            problems.push(format!("labels[{i}].video_id must not be empty"));
        }
        if item.end_ms <= item.start_ms {
            problems.push(format!(
                "labels[{i}].end_ms ({}) must be greater than start_ms ({})",
                item.end_ms, item.start_ms
            ));
        }
        if item.overall != "good" && item.overall != "needs_work" {
            problems.push(format!(
                "labels[{i}].overall must be 'good' or 'needs_work' (got '{}')",
                item.overall
            ));
        }
        if let Some(v) = video {
            let rubric_opt = rubric_cache.get(&v.exercise_id).cloned().flatten();
            match &rubric_opt {
                None => problems.push(format!(
                    "labels[{i}] video '{}' has exercise '{}' with no rubric in {}",
                    v.video_id,
                    v.exercise_id,
                    state.repo_root.join("rubrics").display()
                )),
                Some(r) => {
                    let mut seen = BTreeSet::new();
                    for f in &item.faults {
                        if f.fault_id.trim().is_empty() {
                            problems.push(format!("labels[{i}] has an empty fault_id"));
                            continue;
                        }
                        if !seen.insert(f.fault_id.as_str()) {
                            problems.push(format!(
                                "labels[{i}] has duplicate fault_id '{}'",
                                f.fault_id
                            ));
                        }
                        if r.fault(&f.fault_id).is_none() {
                            problems.push(format!(
                                "labels[{i}] unknown fault_id '{}' for exercise '{}' rubric (version {})",
                                f.fault_id, r.exercise_id, r.rubric_version
                            ));
                        }
                    }
                }
            }
        }
    }

    if !problems.is_empty() {
        return gold_bad_request(problems);
    }

    // Build interval -> rep_id lookup from existing task cards so gold entries with
    // only (video_id, start_ms, end_ms) attach to the same label as agent votes.
    let data_dir_for_cards = state.data_dir.clone();
    let cards = tokio::task::spawn_blocking(move || {
        evidence::list_task_cards(&data_dir_for_cards, None).unwrap_or_default()
    })
    .await
    .unwrap_or_default();
    let mut interval_to_rep: BTreeMap<(String, u64, u64), Option<String>> = BTreeMap::new();
    for card in &cards {
        let rep_id = card.get("rep_id").and_then(Value::as_str).map(str::to_string);
        let vid = card.get("video_id").and_then(Value::as_str).unwrap_or("");
        let s = card.pointer("/rep/start_ms").and_then(Value::as_u64).unwrap_or(0);
        let e = card.pointer("/rep/end_ms").and_then(Value::as_u64).unwrap_or(0);
        if vid.is_empty() || rep_id.is_none() {
            continue;
        }
        let key = (vid.to_string(), s, e);
        match interval_to_rep.get(&key) {
            None => {
                interval_to_rep.insert(key, rep_id);
            }
            Some(existing) if existing != &rep_id => {
                interval_to_rep.insert(key, None);
            }
            _ => {}
        }
    }

    let now = now_ms();
    let mut created = 0usize;
    let mut updated = 0usize;
    let mut imported_labels: Vec<RepLabel> = Vec::with_capacity(inputs.len());
    let mut touched_rep_ids: Vec<String> = Vec::new();

    {
        let mut idx = state.index.write().await;
        for item in &inputs {
            let video = &videos[item.video_id.trim()];
            let video_id = video.video_id.clone();
            let rep_id = item
                .rep_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    interval_to_rep
                        .get(&(video_id.clone(), item.start_ms, item.end_ms))
                        .cloned()
                        .flatten()
                });

            let fault_verdicts: Vec<GoldFaultVerdict> = item
                .faults
                .iter()
                .map(|f| GoldFaultVerdict {
                    fault_id: f.fault_id.clone(),
                    verdict: f.verdict,
                    reason: f.reason.clone(),
                })
                .collect();
            let gold_ref = GoldReference {
                overall: item.overall.clone(),
                fault_verdicts: fault_verdicts.clone(),
                imported_at_ms: now,
                notes: item.notes.clone(),
            };
            let rubric = rubric_cache.get(&video.exercise_id).and_then(|r| r.as_ref());
            let top_fvs = gold_faults_to_verdicts(&fault_verdicts, rubric);
            let top_joints: Vec<String> = top_fvs
                .iter()
                .filter(|fv| fv.verdict == Verdict::Yes)
                .map(|fv| fv.fault_id.clone())
                .collect();

            let existing_pos = if let Some(rid) = &rep_id {
                idx.labels
                    .iter()
                    .position(|l| l.rep_id.as_deref() == Some(rid.as_str()))
            } else {
                idx.labels.iter().position(|l| {
                    l.video_id == video_id
                        && l.start_ms == item.start_ms
                        && l.end_ms == item.end_ms
                })
            };

            if let Some(pos) = existing_pos {
                let label = &mut idx.labels[pos];
                // Preserve `label.submissions` and `created_at_ms` untouched.
                if label.rep_id.is_none() {
                    label.rep_id = rep_id.clone();
                }
                label.video_id = video_id.clone();
                label.person_id = video.person_id.clone();
                label.exercise_id = video.exercise_id.clone();
                label.status = LabelStatus::Gold;
                label.source = LabelSource::DatasetExpert;
                label.quality = item.overall.clone();
                label.fault_verdicts = top_fvs;
                label.fault_joints = top_joints;
                if label.rubric_version.is_none() {
                    label.rubric_version = rubric.map(|r| r.rubric_version.clone());
                }
                if let Some(n) = &item.notes {
                    label.notes = n.clone();
                }
                label.gold_reference = Some(gold_ref);
                label.updated_at_ms = Some(now);
                if let Some(rid) = &label.rep_id {
                    touched_rep_ids.push(rid.clone());
                }
                imported_labels.push(label.clone());
                updated += 1;
            } else {
                let base_id = match &rep_id {
                    Some(rid) => format!("lbl_gold_{rid}"),
                    None => format!("lbl_gold_{}_{}", video_id, item.start_ms),
                };
                let label_id = unique_gold_label_id(&idx.labels, &base_id);
                if let Some(rid) = &rep_id {
                    touched_rep_ids.push(rid.clone());
                }
                let label = RepLabel {
                    label_id,
                    video_id: video_id.clone(),
                    person_id: video.person_id.clone(),
                    exercise_id: video.exercise_id.clone(),
                    start_ms: item.start_ms,
                    end_ms: item.end_ms,
                    quality: item.overall.clone(),
                    fault_joints: top_joints,
                    notes: item.notes.clone().unwrap_or_default(),
                    created_at_ms: now,
                    rep_id: rep_id.clone(),
                    status: LabelStatus::Gold,
                    source: LabelSource::DatasetExpert,
                    rubric_version: rubric.map(|r| r.rubric_version.clone()),
                    card_sha256: None,
                    fault_verdicts: top_fvs,
                    submissions: Vec::new(),
                    gold_reference: Some(gold_ref),
                    resolved_by: None,
                    updated_at_ms: Some(now),
                    tags: Vec::new(),
                };
                idx.labels.push(label.clone());
                imported_labels.push(label);
                created += 1;
            }
        }

        idx.mark_step_updated("labels");
        if let Err(e) = idx.save_atomic(&state.index_path) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to save project_index.json: {e}") })),
            )
                .into_response();
        }
    }

    if !touched_rep_ids.is_empty() {
        let mut leases = state.label_leases.write().await;
        for rid in &touched_rep_ids {
            leases.remove(rid);
        }
    }

    (
        StatusCode::OK,
        Json(json!({
            "imported": imported_labels.len(),
            "created": created,
            "updated": updated,
            "labels": imported_labels,
        })),
    )
        .into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct CalibrateRequest {
    #[serde(default)]
    pub exercise_id: Option<String>,
    #[serde(default)]
    pub kappa_threshold: Option<f32>,
    #[serde(default)]
    pub min_samples: Option<usize>,
    #[serde(default)]
    pub apply: bool,
    #[serde(default)]
    pub seed: Option<u64>,
}

/// `POST /api/label-tasks/calibrate` — computes, optionally applies, and saves calibration report.
pub async fn calibrate_labels(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let req: CalibrateRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        CalibrateRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid calibrate request body: {e}") })),
                )
                    .into_response();
            }
        }
    };

    let kappa_threshold = req.kappa_threshold.unwrap_or(DEFAULT_KAPPA_THRESHOLD);
    if !kappa_threshold.is_finite() || !(-1.0..=1.0).contains(&kappa_threshold) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("kappa_threshold must be finite and between -1.0 and 1.0 (got {kappa_threshold})") })),
        )
            .into_response();
    }
    let min_samples = req.min_samples.unwrap_or(DEFAULT_MIN_SAMPLES);
    let seed = req.seed.unwrap_or(DEFAULT_SEED);
    let exercise_filter = req
        .exercise_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let labels: Vec<RepLabel> = {
        let idx = state.index.read().await;
        idx.labels
            .iter()
            .filter(|l| exercise_filter.as_deref().is_none_or(|ex| l.exercise_id == ex))
            .cloned()
            .collect()
    };

    let data_dir = state.data_dir.clone();
    let repo_root = state.repo_root.clone();
    let rubrics = match tokio::task::spawn_blocking(move || {
        let (profiles, _errors) =
            crate::profiles::list_profiles_layered(&data_dir, &repo_root);
        let map: BTreeMap<String, Rubric> = profiles
            .into_iter()
            .map(|(p, _)| (p.exercise_id.clone(), p.to_rubric()))
            .collect();
        Ok::<_, anyhow::Error>(map)
    })
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to load rubrics: {e:#}") })),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("rubric load task failed: {e}") })),
            )
                .into_response();
        }
    };

    let mut report = compute_calibration(&labels, &rubrics, kappa_threshold, min_samples, seed);
    report.generated_at_ms = now_ms();
    report.exercise_id = exercise_filter;

    if req.apply {
        let data_dir = state.data_dir.clone();
        let repo_root = state.repo_root.clone();
        let rep_clone = report.clone();
        let disabled = tokio::task::spawn_blocking(move || {
            apply_calibration_to_layered_profiles(&data_dir, &repo_root, &rep_clone)
        })
        .await;
        match disabled {
            Ok(Ok(list)) => {
                report.disabled_faults = list;
                report.applied = true;
                let mut idx = state.index.write().await;
                idx.mark_step_updated("labels");
                let _ = idx.save_atomic(&state.index_path);
            }
            Ok(Err(e)) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("failed to apply calibration to rubrics: {e:#}") })),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("calibration apply task failed: {e}") })),
                )
                    .into_response();
            }
        }
    }

    let report_path = state.data_dir.join("calibration_report.json");
    let to_save = report.clone();
    let save_res = tokio::task::spawn_blocking(move || {
        write_typed_json_atomic(&report_path, &to_save)
    })
    .await;
    match save_res {
        Ok(Ok(())) => Json(report).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("failed to save calibration report: {e:#}") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("calibration save task failed: {e}") })),
        )
            .into_response(),
    }
}

/// `GET /api/label-tasks/calibration` — returns the latest saved `calibration_report.json`.
pub async fn get_calibration_report(State(state): State<AppState>) -> Response {
    let report_path = state.data_dir.join("calibration_report.json");
    let res = tokio::task::spawn_blocking(move || fs::read_to_string(&report_path)).await;
    match res {
        Ok(Ok(raw)) => match serde_json::from_str::<Value>(&raw) {
            Ok(v) => Json(v).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("saved calibration report is corrupt: {e}") })),
            )
                .into_response(),
        },
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::NotFound => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": "calibration report has not been generated yet; run POST /api/label-tasks/calibrate or `motions label calibrate` first"
            })),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("failed to read calibration report: {e}") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("calibration read task failed: {e}") })),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::LabelSubmission;

    fn squat_rubrics() -> BTreeMap<String, Rubric> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rubrics");
        crate::rubrics::load_rubrics_from_dir(&dir).expect("load rubrics")
    }

    fn mk_sub(model: &str, overall: &str, votes: &[(&str, Verdict)]) -> LabelSubmission {
        LabelSubmission {
            submission_id: format!("sub_{model}"),
            actor: format!("agent:{model}"),
            model: model.to_string(),
            prompt_version: "v1".to_string(),
            rubric_version: "1.0.0".to_string(),
            card_sha256: "sha".to_string(),
            boundaries_ok: true,
            overall: overall.to_string(),
            faults: votes
                .iter()
                .map(|(fid, v)| FaultVerdict {
                    fault_id: fid.to_string(),
                    decided_by: FaultDecider::Llm,
                    verdict: *v,
                    confidence: 0.9,
                    evidence_frame: if *v == Verdict::Yes { Some(4) } else { None },
                    reason: "unit test reason".to_string(),
                })
                .collect(),
            raw_response: None,
            contradictions: Vec::new(),
            submitted_at_ms: 1,
            notes: String::new(),
        }
    }

    fn mk_gold_label(
        rep: usize,
        person: &str,
        gold_overall: &str,
        gold_faults: &[(&str, Verdict)],
        agent_subs: Vec<LabelSubmission>,
    ) -> RepLabel {
        RepLabel {
            label_id: format!("lbl_{rep}"),
            video_id: format!("vid_{person}"),
            person_id: person.to_string(),
            exercise_id: "squat".to_string(),
            start_ms: (rep as u64) * 1000,
            end_ms: (rep as u64) * 1000 + 800,
            quality: gold_overall.to_string(),
            fault_joints: vec![],
            notes: String::new(),
            created_at_ms: 1,
            rep_id: Some(format!("vid_{person}_r{rep}")),
            status: LabelStatus::Gold,
            source: LabelSource::DatasetExpert,
            rubric_version: Some("1.0.0".to_string()),
            card_sha256: None,
            fault_verdicts: Vec::new(),
            submissions: agent_subs,
            gold_reference: Some(GoldReference {
                overall: gold_overall.to_string(),
                fault_verdicts: gold_faults
                    .iter()
                    .map(|(fid, v)| GoldFaultVerdict {
                        fault_id: fid.to_string(),
                        verdict: *v,
                        reason: None,
                    })
                    .collect(),
                imported_at_ms: 1,
                notes: None,
            }),
            resolved_by: None,
            updated_at_ms: None,
            tags: Vec::new(),
        }
    }

    fn metric<'a>(report: &'a CalibrationReport, fid: &str) -> &'a CalibrationMetric {
        report
            .metrics
            .iter()
            .find(|m| m.fault_id == fid)
            .unwrap_or_else(|| panic!("metric {fid} missing in {:#?}", report.metrics))
    }

    #[test]
    fn perfect_agreement_yields_kappa_one_and_recommended() {
        let rubrics = squat_rubrics();
        let labels: Vec<RepLabel> = (0..10)
            .map(|i| {
                // 1 person -> all in check half by fallback rule.
                let (overall, verdict) = if i % 2 == 0 {
                    ("good", Verdict::No)
                } else {
                    ("needs_work", Verdict::Yes)
                };
                let sub = mk_sub("m1", overall, &[("knee_valgus", verdict)]);
                mk_gold_label(i, "p_only", overall, &[("knee_valgus", verdict)], vec![sub])
            })
            .collect();

        let report = compute_calibration(&labels, &rubrics, 0.60, 5, 42);
        assert_eq!(report.check_reps, 10);
        assert_eq!(report.tune_reps, 0);
        assert!(!report.warnings.is_empty(), "warns about <2 people");

        for name in ["overall", "knee_valgus"] {
            let m = metric(&report, name);
            assert_eq!(m.n_evaluated, 10);
            assert!((m.accuracy - 1.0).abs() < 1e-6, "{m:?}");
            assert!((m.cohen_kappa - 1.0).abs() < 1e-6, "{m:?}");
            assert!(m.recommended_enabled, "{m:?}");
        }
        // tune metrics are reported separately and empty here.
        assert_eq!(metric(&report, "knee_valgus").tune.n_evaluated, 0);
    }

    #[test]
    fn inverted_and_chance_agreement_have_low_kappa_and_disable() {
        let rubrics = squat_rubrics();
        // Inverted agreement: kappa = -1.0.
        let inverted: Vec<RepLabel> = (0..8)
            .map(|i| {
                let (gold_o, gold_v, ag_o, ag_v) = if i % 2 == 0 {
                    ("good", Verdict::No, "needs_work", Verdict::Yes)
                } else {
                    ("needs_work", Verdict::Yes, "good", Verdict::No)
                };
                let sub = mk_sub("m1", ag_o, &[("knee_valgus", ag_v)]);
                mk_gold_label(i, "p1", gold_o, &[("knee_valgus", gold_v)], vec![sub])
            })
            .collect();
        let r1 = compute_calibration(&inverted, &rubrics, 0.60, 5, 42);
        for name in ["overall", "knee_valgus"] {
            let m = metric(&r1, name);
            assert!(m.cohen_kappa <= 0.0, "{m:?}");
            assert!(!m.recommended_enabled, "{m:?}");
        }
        assert!((metric(&r1, "knee_valgus").cohen_kappa + 1.0).abs() < 1e-6);

        // Chance-level: balanced gold, uncorrelated deterministic pattern -> kappa ~ 0.
        let chance: Vec<RepLabel> = (0..20)
            .map(|i| {
                // Exact chance-level table over 4 cycles: p_o = 0.5, p_e = 0.5 -> kappa = 0.
                let gold_yes = i % 4 < 2;
                let agent_yes = matches!(i % 4, 0 | 3);
                let g = if gold_yes { Verdict::Yes } else { Verdict::No };
                let a = if agent_yes { Verdict::Yes } else { Verdict::No };
                let sub = mk_sub("m1", "good", &[("knee_valgus", a)]);
                mk_gold_label(i, "p1", "good", &[("knee_valgus", g)], vec![sub])
            })
            .collect();
        let r2 = compute_calibration(&chance, &rubrics, 0.60, 5, 42);
        let mk = metric(&r2, "knee_valgus");
        assert!(mk.cohen_kappa.abs() < 0.25, "chance kappa near 0: {mk:?}");
        assert!(!mk.recommended_enabled);

        // Also degenerate all-yes on both sides -> p_e == 1.0 handled gracefully -> kappa = 1.0.
        let all_yes: Vec<RepLabel> = (0..5)
            .map(|i| {
                let sub = mk_sub("m1", "needs_work", &[("knee_valgus", Verdict::Yes)]);
                mk_gold_label(i, "p1", "needs_work", &[("knee_valgus", Verdict::Yes)], vec![sub])
            })
            .collect();
        let r3 = compute_calibration(&all_yes, &rubrics, 0.60, 5, 42);
        assert!((metric(&r3, "knee_valgus").cohen_kappa - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cant_tell_pairs_are_ignored_but_rate_reported() {
        let rubrics = squat_rubrics();
        // 4 decisive matching pairs, 2 pairs with cant_tell (1 gold, 1 agent) -> 4 evaluated, rate 2/6.
        let mut labels = Vec::new();
        for i in 0..4 {
            let sub = mk_sub("m1", "good", &[("knee_valgus", Verdict::No)]);
            labels.push(mk_gold_label(i, "p1", "good", &[("knee_valgus", Verdict::No)], vec![sub]));
        }
        labels.push(mk_gold_label(
            10,
            "p1",
            "good",
            &[("knee_valgus", Verdict::Yes)],
            vec![mk_sub("m1", "good", &[("knee_valgus", Verdict::CantTell)])],
        ));
        labels.push(mk_gold_label(
            11,
            "p1",
            "good",
            &[("knee_valgus", Verdict::CantTell)],
            vec![mk_sub("m1", "good", &[("knee_valgus", Verdict::No)])],
        ));
        let report = compute_calibration(&labels, &rubrics, 0.60, 3, 42);
        let m = metric(&report, "knee_valgus");
        assert_eq!(m.n_evaluated, 4);
        assert_eq!(m.check.candidate_pairs, 6);
        assert!((m.cant_tell_rate - (2.0 / 6.0)).abs() < 1e-6);
        assert!((m.cohen_kappa - 1.0).abs() < 1e-6);
        assert!(m.recommended_enabled);

        // Multi-submission consensus: 2 agreeing votes -> consensus verdict used.
        let sub_a = mk_sub("m1", "needs_work", &[("knee_valgus", Verdict::Yes)]);
        let sub_b = mk_sub("m2", "needs_work", &[("knee_valgus", Verdict::Yes)]);
        let lbl = mk_gold_label(
            20,
            "p2",
            "needs_work",
            &[("knee_valgus", Verdict::Yes)],
            vec![sub_a, sub_b],
        );
        let r = compute_calibration(&[lbl], &rubrics, 0.60, 1, 42);
        assert_eq!(metric(&r, "knee_valgus").n_evaluated, 1);
        assert!((metric(&r, "knee_valgus").cohen_kappa - 1.0).abs() < 1e-6);
    }

    #[test]
    fn strict_person_level_split_between_tune_and_check() {
        let rubrics = squat_rubrics();
        // 8 people, 3 reps each -> 12 tune reps and 12 check reps, zero shared people.
        let mut labels = Vec::new();
        for p in 0..8 {
            for r in 0..3 {
                let i = p * 3 + r;
                let yes = i % 2 == 0;
                let v = if yes { Verdict::Yes } else { Verdict::No };
                let o = if yes { "needs_work" } else { "good" };
                let sub = mk_sub("m1", o, &[("knee_valgus", v)]);
                labels.push(mk_gold_label(i, &format!("person_{p}"), o, &[("knee_valgus", v)], vec![sub]));
            }
        }
        let report = compute_calibration(&labels, &rubrics, 0.60, 5, 42);
        assert_eq!(report.tune_people.len(), 4);
        assert_eq!(report.check_people.len(), 4);
        assert_eq!(report.tune_reps, 12);
        assert_eq!(report.check_reps, 12);
        for tp in &report.tune_people {
            assert!(!report.check_people.contains(tp), "person leaked across halves: {tp}");
        }
        assert!(report.warnings.is_empty());

        // Determinism under shuffled input order and seed sensitivity.
        let mut shuffled = labels.clone();
        shuffled.reverse();
        let report2 = compute_calibration(&shuffled, &rubrics, 0.60, 5, 42);
        assert_eq!(report.tune_people, report2.tune_people);
        assert_eq!(report.metrics, report2.metrics);

        // In each half, every metric's candidate pairs sum to that half's reps for 'overall'.
        assert_eq!(metric(&report, "overall").tune.n_evaluated, 12);
        assert_eq!(metric(&report, "overall").check.n_evaluated, 12);
    }

    #[test]
    fn apply_writes_auto_label_enabled_false_without_corrupting_other_fields() {
        let work = std::env::temp_dir().join(format!(
            "motions_calib_apply_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dir = work.join("rubrics");
        fs::create_dir_all(&dir).unwrap();
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rubrics/squat.json");
        let dst = dir.join("squat.json");
        fs::copy(&src, &dst).unwrap();

        let original_raw: Value =
            serde_json::from_str(&fs::read_to_string(&dst).unwrap()).unwrap();

        let metric_entry = |fid: &str, kind: &str, decider: Option<&str>, n: usize, kappa: f32, rec: bool| {
            CalibrationMetric {
                exercise_id: "squat".to_string(),
                fault_id: fid.to_string(),
                kind: kind.to_string(),
                decided_by: decider.map(str::to_string),
                n_evaluated: n,
                accuracy: kappa.abs(),
                cohen_kappa: kappa,
                cant_tell_rate: 0.0,
                recommended_enabled: rec,
                check: MetricStats {
                    n_evaluated: n,
                    accuracy: kappa.abs(),
                    cohen_kappa: kappa,
                    cant_tell_rate: 0.0,
                    candidate_pairs: n,
                },
                tune: MetricStats {
                    n_evaluated: 0,
                    accuracy: 0.0,
                    cohen_kappa: 0.0,
                    cant_tell_rate: 0.0,
                    candidate_pairs: 0,
                },
            }
        };

        let report = CalibrationReport {
            generated_at_ms: 1,
            exercise_id: None,
            kappa_threshold: 0.60,
            min_samples: 5,
            seed: 42,
            total_gold_labels: 10,
            eligible_reps: 10,
            tune_reps: 0,
            check_reps: 10,
            tune_people: vec![],
            check_people: vec!["p1".to_string()],
            warnings: vec![],
            metrics: vec![
                metric_entry("knee_valgus", "fault", Some("llm"), 10, 0.1, false),
                metric_entry("heel_lift", "fault", Some("llm"), 10, 0.9, true),
                // Below min_samples -> must NOT be disabled.
                metric_entry("rounded_back", "fault", Some("llm"), 3, 0.0, false),
                // Code fault failing threshold -> must NOT be disabled by LLM apply.
                metric_entry("shallow_depth", "fault", Some("code"), 10, 0.0, false),
                // Overall failing -> must NOT be disabled.
                metric_entry("overall", "overall", None, 10, 0.0, false),
            ],
            applied: false,
            disabled_faults: Vec::new(),
        };

        let disabled = apply_calibration_to_rubric_dir(&dir, &report).expect("apply");
        assert_eq!(disabled.len(), 1);
        assert_eq!(disabled[0].fault_id, "knee_valgus");

        let updated: Value =
            serde_json::from_str(&fs::read_to_string(&dst).unwrap()).unwrap();
        let parsed: Rubric = serde_json::from_value(updated.clone()).unwrap();
        parsed.validate().expect("rubric still valid");
        assert!(!parsed.fault("knee_valgus").unwrap().auto_label_enabled);
        assert!(parsed.fault("heel_lift").unwrap().auto_label_enabled);
        assert!(parsed.fault("rounded_back").unwrap().auto_label_enabled);
        assert!(parsed.fault("shallow_depth").unwrap().auto_label_enabled);

        // Compare field-by-field excluding the single changed flag.
        for (idx, f) in original_raw["faults"].as_array().unwrap().iter().enumerate() {
            let mut orig_f = f.clone();
            let new_f = updated["faults"][idx].clone();
            if f["id"] == json!("knee_valgus") {
                orig_f["auto_label_enabled"] = json!(false);
            }
            assert_eq!(orig_f, new_f, "fault {idx} changed unexpected fields");
        }
        for key in ["exercise_id", "rubric_version", "title", "summary"] {
            assert_eq!(original_raw[key], updated[key], "top-level {key} changed");
        }

        let _ = fs::remove_dir_all(&work);
    }
}
