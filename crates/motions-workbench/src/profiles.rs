//! Versioned exercise profiles (`<data_dir>/exercises/<exercise_id>.json`).
//!
//! A profile bundles everything needed to segment, label, and evaluate one exercise:
//! segmentation recipe, named auxiliary signals, rubric faults, phase labels, and tag
//! field rules. Layered lookup checks project profiles first, then project rubrics,
//! repo rubrics, and finally in-memory starter profiles.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use motions_core::{
    BuiltinSignalName, PhaseLabelSet, PolarityDirection, SegmentationSpec, SignalSpec, SkeletonId,
};
use serde::{Deserialize, Serialize};

use crate::rubrics::{
    Rubric, RubricFault, is_safe_rubric_id, parse_signal_stat_metric,
};

fn default_profile_contract() -> u32 {
    1
}

fn default_skeleton_id() -> SkeletonId {
    SkeletonId::Coco17
}

fn default_true() -> bool {
    true
}

/// Broad body-region hint used for camera placement and UI/agent guidance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyRegion {
    FullBody,
    UpperBody,
    LowerBody,
    Core,
}

/// Whether a profile came from project/user data or from built-in repository defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileSource {
    Project,
    Builtin,
}

impl ProfileSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Builtin => "builtin",
        }
    }
}

/// Declarative rule for one tag key (for example `fatigue_stage:late`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TagFieldSpec {
    pub key: String,
    #[serde(default)]
    pub values: Vec<String>,
    #[serde(default = "default_true")]
    pub allow_custom: bool,
}

/// Complete exercise contract (profile v1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExerciseProfile {
    #[serde(default = "default_profile_contract")]
    pub profile_contract: u32,
    pub exercise_id: String,
    pub rubric_version: String,
    pub title: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default = "default_skeleton_id")]
    pub skeleton_id: SkeletonId,
    #[serde(default)]
    pub camera_views: Vec<String>,
    pub segmentation: SegmentationSpec,
    #[serde(default)]
    pub signals: BTreeMap<String, SignalSpec>,
    #[serde(default)]
    pub required_joints: Vec<String>,
    #[serde(default)]
    pub body_region: Option<BodyRegion>,
    #[serde(default)]
    pub phase_labels: Option<PhaseLabelSet>,
    #[serde(default)]
    pub tag_fields: Vec<TagFieldSpec>,
    pub faults: Vec<RubricFault>,
    #[serde(default)]
    pub baseline: Option<serde_json::Value>,
}

/// Result of atomically saving a profile to `<data_dir>/exercises/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaveProfileOutcome {
    pub profile: ExerciseProfile,
    #[serde(default)]
    pub old_rubric_version: Option<String>,
    pub new_rubric_version: String,
    pub auto_bumped: bool,
}

fn is_tag_token(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-'))
}

/// Normalizes tags (trim -> lowercase -> dedup -> sort) and validates each against
/// `^([a-z0-9][a-z0-9_.-]*)(:([a-z0-9][a-z0-9_.-]*))?$` with length `1..=64`,
/// rejecting the whole write on any invalid tag or more than 64 distinct tags.
pub fn normalize_and_validate_tags(raw_tags: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(raw_tags.len());
    for raw in raw_tags {
        let normalized = raw.trim().to_ascii_lowercase();
        let valid_len = !normalized.is_empty() && normalized.len() <= 64;
        let valid_shape = if valid_len {
            match normalized.split_once(':') {
                Some((key, value)) => is_tag_token(key) && is_tag_token(value),
                None => is_tag_token(&normalized),
            }
        } else {
            false
        };
        if !valid_shape {
            return Err(format!(
                "invalid tag '{}': must match ^([a-z0-9][a-z0-9_.-]*)(:([a-z0-9][a-z0-9_.-]*))?$ and be 1..=64 characters",
                raw
            ));
        }
        out.push(normalized);
    }
    out.sort();
    out.dedup();
    if out.len() > 64 {
        return Err(format!(
            "too many tags: {} distinct tags (max 64)",
            out.len()
        ));
    }
    Ok(out)
}

/// Enforces profile `tag_fields` constraints on already-normalized (or raw) tags.
///
/// Unlisted tag keys are always allowed. For a listed key with non-empty `values`:
/// - an empty `:value` is rejected unless `allow_custom` is true,
/// - a `:value` not in `values` (case-insensitively) is rejected unless `allow_custom` is true.
pub fn validate_tags_against_profile(
    profile: &ExerciseProfile,
    tags: &[String],
) -> Result<(), String> {
    for tag in tags {
        let normalized = tag.trim().to_ascii_lowercase();
        let (key, value) = match normalized.split_once(':') {
            Some((k, v)) => (k, Some(v)),
            None => (normalized.as_str(), None),
        };
        let Some(field) = profile.tag_fields.iter().find(|f| f.key == key) else {
            continue;
        };
        if field.allow_custom || field.values.is_empty() {
            continue;
        }
        match value {
            None | Some("") => {
                return Err(format!(
                    "tag '{}' for key '{}' is missing a ':value' (allowed values: {})",
                    tag,
                    key,
                    field.values.join(", ")
                ));
            }
            Some(v) => {
                let allowed = field
                    .values
                    .iter()
                    .any(|candidate| candidate.trim().to_ascii_lowercase() == v);
                if !allowed {
                    return Err(format!(
                        "tag '{}' has value '{}' not allowed for key '{}' (allowed values: {})",
                        tag,
                        v,
                        key,
                        field.values.join(", ")
                    ));
                }
            }
        }
    }
    Ok(())
}

fn is_valid_signal_key(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn skeleton_label(skeleton: SkeletonId) -> &'static str {
    match skeleton {
        SkeletonId::Coco17 => "coco17",
        SkeletonId::Halpe26 => "halpe26",
    }
}

fn validate_joint_name(
    joint: &str,
    skeleton: SkeletonId,
    context: &str,
) -> Result<(), String> {
    let names = skeleton.joint_names();
    if names.contains(&joint) {
        Ok(())
    } else {
        Err(format!(
            "{context} references unknown joint '{}' for skeleton '{}'",
            joint,
            skeleton_label(skeleton)
        ))
    }
}

fn validate_signal_joints(
    signal: &SignalSpec,
    skeleton: SkeletonId,
    context: &str,
) -> Result<(), String> {
    match signal {
        SignalSpec::Angle { joints } => {
            for joint in joints {
                validate_joint_name(joint, skeleton, context)?;
            }
        }
        SignalSpec::MeanAnglePair { left, right } => {
            for joint in left.iter().chain(right.iter()) {
                validate_joint_name(joint, skeleton, context)?;
            }
        }
        SignalSpec::Distance { from, to, .. } => {
            validate_joint_name(from, skeleton, context)?;
            validate_joint_name(to, skeleton, context)?;
        }
        SignalSpec::TorsoTilt | SignalSpec::Builtin { .. } => {}
    }
    Ok(())
}

fn parse_version_parts(version: &str) -> Result<(u64, u64, u64), String> {
    let parts: Vec<&str> = version.split('.').collect();
    if parts.len() != 3 {
        return Err(format!(
            "rubric_version must be MAJOR.MINOR.PATCH (got '{version}')"
        ));
    }
    let mut nums = [0u64; 3];
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!(
                "rubric_version must be MAJOR.MINOR.PATCH with numeric parts (got '{version}')"
            ));
        }
        nums[idx] = part.parse::<u64>().map_err(|_| {
            format!("rubric_version part '{}' is out of range (got '{version}')", part)
        })?;
    }
    Ok((nums[0], nums[1], nums[2]))
}

/// Increments the minor component of a `MAJOR.MINOR.PATCH` version string.
pub fn bump_minor_version(version: &str) -> Result<String, String> {
    let (major, minor, patch) = parse_version_parts(version)?;
    Ok(format!("{major}.{}.{patch}", minor + 1))
}

impl ExerciseProfile {
    /// Validates every contract rule for profile v1.
    pub fn validate(&self) -> Result<(), String> {
        if self.profile_contract != 1 {
            return Err(format!(
                "unsupported profile_contract: {} (expected 1)",
                self.profile_contract
            ));
        }
        if !is_safe_rubric_id(&self.exercise_id) {
            return Err(format!(
                "exercise_id '{}' is unsafe (expected non-empty ASCII letters, digits, '-' or '_')",
                self.exercise_id
            ));
        }
        parse_version_parts(&self.rubric_version)?;
        if self.title.trim().is_empty() {
            return Err(format!(
                "profile '{}' title must not be empty",
                self.exercise_id
            ));
        }
        for view in &self.camera_views {
            if !matches!(view.as_str(), "side" | "front" | "other") {
                return Err(format!(
                    "camera_views contains invalid view '{}' (expected side, front, or other)",
                    view
                ));
            }
        }
        if let Some(baseline) = &self.baseline
            && !baseline.is_null()
        {
            return Err(
                "custom baseline rules are not supported yet; leave baseline null (Testing uses trained ONNX)"
                    .to_string(),
            );
        }

        match &self.segmentation {
            SegmentationSpec::Cycle {
                signal,
                min_amplitude_deg,
                min_rep_duration_ms,
                hysteresis_deg,
                smoothing_window,
                ..
            } => {
                if !min_amplitude_deg.is_finite() || *min_amplitude_deg <= 0.0 {
                    return Err(format!(
                        "segmentation.min_amplitude_deg must be finite and > 0 (got {min_amplitude_deg})"
                    ));
                }
                if !hysteresis_deg.is_finite() || *hysteresis_deg <= 0.0 {
                    return Err(format!(
                        "segmentation.hysteresis_deg must be finite and > 0 (got {hysteresis_deg})"
                    ));
                }
                if *hysteresis_deg >= *min_amplitude_deg {
                    return Err(format!(
                        "segmentation.hysteresis_deg ({hysteresis_deg}) must be less than min_amplitude_deg ({min_amplitude_deg})"
                    ));
                }
                if *min_rep_duration_ms < 100 {
                    return Err(format!(
                        "segmentation.min_rep_duration_ms must be >= 100 (got {min_rep_duration_ms})"
                    ));
                }
                if *smoothing_window < 1 {
                    return Err(format!(
                        "segmentation.smoothing_window must be >= 1 (got {smoothing_window})"
                    ));
                }
                validate_signal_joints(signal, self.skeleton_id, "segmentation.signal")?;
            }
            SegmentationSpec::Hold {
                signal,
                threshold,
                min_duration_ms,
                min_gap_ms,
                smoothing_window,
                ..
            } => {
                if !threshold.is_finite() {
                    return Err(format!(
                        "segmentation.threshold must be finite (got {threshold})"
                    ));
                }
                if *min_duration_ms < 100 {
                    return Err(format!(
                        "segmentation.min_duration_ms must be >= 100 (got {min_duration_ms})"
                    ));
                }
                if *min_gap_ms >= *min_duration_ms {
                    return Err(format!(
                        "segmentation.min_gap_ms ({min_gap_ms}) must be less than min_duration_ms ({min_duration_ms})"
                    ));
                }
                if *smoothing_window < 1 {
                    return Err(format!(
                        "segmentation.smoothing_window must be >= 1 (got {smoothing_window})"
                    ));
                }
                validate_signal_joints(signal, self.skeleton_id, "segmentation.signal")?;
            }
            SegmentationSpec::Intervals {} => {}
        }

        for (name, signal) in &self.signals {
            if name.len() > 40 || !is_valid_signal_key(name) {
                return Err(format!(
                    "signals key '{}' must match ^[a-z][a-z0-9_]*$ and be 1..=40 characters",
                    name
                ));
            }
            if name == "primary" {
                return Err(
                    "signals key 'primary' is reserved for the segmentation signal".to_string(),
                );
            }
            validate_signal_joints(
                signal,
                self.skeleton_id,
                &format!("signals.{name}"),
            )?;
        }

        for joint in &self.required_joints {
            validate_joint_name(joint, self.skeleton_id, "required_joints")?;
        }

        let mut seen_tag_keys = BTreeSet::new();
        for field in &self.tag_fields {
            if field.key.contains(':') {
                return Err(format!(
                    "tag_fields key '{}' must not contain ':'",
                    field.key
                ));
            }
            if !is_tag_token(&field.key) {
                return Err(format!(
                    "tag_fields key '{}' must match ^[a-z0-9][a-z0-9_.-]*$",
                    field.key
                ));
            }
            if !seen_tag_keys.insert(field.key.as_str()) {
                return Err(format!("duplicate tag_fields key '{}'", field.key));
            }
            for value in &field.values {
                if !is_tag_token(value) {
                    return Err(format!(
                        "tag_fields '{}' value '{}' must match ^[a-z0-9][a-z0-9_.-]*$",
                        field.key, value
                    ));
                }
            }
        }

        if self.faults.is_empty() {
            return Err(format!(
                "profile '{}' must define at least one fault",
                self.exercise_id
            ));
        }
        self.to_rubric()
            .validate()
            .map_err(|e| format!("{e:#}"))?;
        for fault in &self.faults {
            let Some(rule) = &fault.code_rule else {
                continue;
            };
            if let Some((signal_name, _stat)) = parse_signal_stat_metric(&rule.metric)
                && signal_name != "primary"
                && !self.signals.contains_key(signal_name)
            {
                return Err(format!(
                    "fault '{}' code_rule metric '{}' references unknown signal '{}' (expected 'primary' or a key in profile.signals)",
                    fault.id, rule.metric, signal_name
                ));
            }
        }
        Ok(())
    }

    /// Converts the profile into the plain `Rubric` JSON shape used by Phase A tooling
    /// and `rubrics_snapshot/`.
    pub fn to_rubric(&self) -> Rubric {
        Rubric {
            exercise_id: self.exercise_id.clone(),
            rubric_version: self.rubric_version.clone(),
            title: self.title.clone(),
            summary: self.summary.clone(),
            faults: self.faults.clone(),
        }
    }
}

/// Starter segmentation recipe for the three built-in exercises.
pub fn starter_segmentation(exercise_id: &str) -> Option<SegmentationSpec> {
    let (name, polarity) = match exercise_id {
        "squat" => (BuiltinSignalName::MeanKnee, PolarityDirection::Dip),
        "glute_bridge" => (BuiltinSignalName::MeanHip, PolarityDirection::Rise),
        "bird_dog" => (BuiltinSignalName::BirdDogExtension, PolarityDirection::Rise),
        _ => return None,
    };
    Some(SegmentationSpec::Cycle {
        signal: SignalSpec::Builtin { name },
        polarity,
        min_amplitude_deg: 20.0,
        min_rep_duration_ms: 600,
        hysteresis_deg: 10.0,
        smoothing_window: 5,
    })
}

fn embedded_starter_rubric(exercise_id: &str) -> Option<Rubric> {
    let raw = match exercise_id {
        "squat" => include_str!("../../../rubrics/squat.json"),
        "glute_bridge" => include_str!("../../../rubrics/glute_bridge.json"),
        "bird_dog" => include_str!("../../../rubrics/bird_dog.json"),
        _ => return None,
    };
    serde_json::from_str::<Rubric>(raw).ok()
}

/// Synthesizes the in-memory starter profile for `squat`, `glute_bridge`, or `bird_dog`.
pub fn starter_profile(exercise_id: &str, rubric: Option<Rubric>) -> Option<ExerciseProfile> {
    let segmentation = starter_segmentation(exercise_id)?;
    let rubric = match rubric {
        Some(r) => r,
        None => embedded_starter_rubric(exercise_id)?,
    };
    Some(ExerciseProfile {
        profile_contract: 1,
        exercise_id: exercise_id.to_string(),
        rubric_version: rubric.rubric_version,
        title: rubric.title,
        summary: rubric.summary,
        skeleton_id: SkeletonId::Coco17,
        camera_views: Vec::new(),
        segmentation,
        signals: BTreeMap::new(),
        required_joints: Vec::new(),
        body_region: None,
        phase_labels: None,
        tag_fields: Vec::new(),
        faults: rubric.faults,
        baseline: None,
    })
}

fn profile_from_rubric(rubric: Rubric) -> ExerciseProfile {
    let segmentation = starter_segmentation(&rubric.exercise_id)
        .unwrap_or(SegmentationSpec::Intervals {});
    ExerciseProfile {
        profile_contract: 1,
        exercise_id: rubric.exercise_id,
        rubric_version: rubric.rubric_version,
        title: rubric.title,
        summary: rubric.summary,
        skeleton_id: SkeletonId::Coco17,
        camera_views: Vec::new(),
        segmentation,
        signals: BTreeMap::new(),
        required_joints: Vec::new(),
        body_region: None,
        phase_labels: None,
        tag_fields: Vec::new(),
        faults: rubric.faults,
        baseline: None,
    }
}

fn load_plain_rubric_file(path: &Path, exercise_id: &str) -> Result<Rubric, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("read rubric file {}: {e}", path.display()))?;
    let rubric: Rubric = serde_json::from_str(&raw)
        .map_err(|e| format!("parse rubric JSON {}: {e}", path.display()))?;
    rubric
        .validate()
        .map_err(|e| format!("validate rubric {}: {e:#}", path.display()))?;
    if rubric.exercise_id != exercise_id {
        return Err(format!(
            "rubric file {} declares exercise_id '{}' (expected '{}')",
            path.display(),
            rubric.exercise_id,
            exercise_id
        ));
    }
    Ok(rubric)
}

/// Layered profile lookup:
/// 1. `<data_dir>/exercises/<id>.json` (Project)
/// 2. `<data_dir>/rubrics/<id>.json` (Project, plain rubrics wrapped)
/// 3. `<repo_root>/rubrics/<id>.json` (Builtin, plain rubrics wrapped)
/// 4. in-memory starter profile for `squat` / `glute_bridge` / `bird_dog` (Builtin)
pub fn load_profile_layered(
    data_dir: &Path,
    repo_root: &Path,
    exercise_id: &str,
) -> Result<Option<(ExerciseProfile, ProfileSource)>, String> {
    if !is_safe_rubric_id(exercise_id) {
        return Ok(None);
    }

    let profile_path = data_dir
        .join("exercises")
        .join(format!("{exercise_id}.json"));
    if profile_path.is_file() {
        let raw = fs::read_to_string(&profile_path)
            .map_err(|e| format!("read profile {}: {e}", profile_path.display()))?;
        let profile: ExerciseProfile = serde_json::from_str(&raw)
            .map_err(|e| format!("parse profile JSON {}: {e}", profile_path.display()))?;
        if profile.exercise_id != exercise_id {
            return Err(format!(
                "profile file {} declares exercise_id '{}' (expected '{}')",
                profile_path.display(),
                profile.exercise_id,
                exercise_id
            ));
        }
        profile
            .validate()
            .map_err(|e| format!("validate profile {}: {e}", profile_path.display()))?;
        return Ok(Some((profile, ProfileSource::Project)));
    }

    let project_rubric_path = data_dir
        .join("rubrics")
        .join(format!("{exercise_id}.json"));
    if project_rubric_path.is_file() {
        let rubric = load_plain_rubric_file(&project_rubric_path, exercise_id)?;
        let profile = profile_from_rubric(rubric);
        profile
            .validate()
            .map_err(|e| format!("validate profile {}: {e}", project_rubric_path.display()))?;
        return Ok(Some((profile, ProfileSource::Project)));
    }

    let repo_rubric_path = repo_root.join("rubrics").join(format!("{exercise_id}.json"));
    if repo_rubric_path.is_file() {
        let rubric = load_plain_rubric_file(&repo_rubric_path, exercise_id)?;
        let profile = profile_from_rubric(rubric);
        profile
            .validate()
            .map_err(|e| format!("validate profile {}: {e}", repo_rubric_path.display()))?;
        return Ok(Some((profile, ProfileSource::Builtin)));
    }

    if let Some(profile) = starter_profile(exercise_id, None) {
        profile
            .validate()
            .map_err(|e| format!("validate starter profile '{exercise_id}': {e}"))?;
        return Ok(Some((profile, ProfileSource::Builtin)));
    }
    Ok(None)
}

fn collect_candidate_ids(dir: &Path, ids: &mut BTreeSet<String>) {
    if !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    for path in files {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && !stem.is_empty()
        {
            ids.insert(stem.to_string());
        }
        if let Ok(raw) = fs::read_to_string(&path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(id) = val.get("exercise_id").and_then(|v| v.as_str())
            && !id.is_empty()
        {
            ids.insert(id.to_string());
        }
    }
}

/// Result of listing layered profiles: resolved `(profile, source)` pairs plus
/// non-fatal `(file, error)` entries for invalid files skipped along the way.
pub type LayeredProfileList = (Vec<(ExerciseProfile, ProfileSource)>, Vec<(String, String)>);

/// Lists every layered profile while collecting invalid files/entries into `errors`
/// instead of failing the whole listing.
pub fn list_profiles_layered(
    data_dir: &Path,
    repo_root: &Path,
) -> LayeredProfileList {
    let mut ids: BTreeSet<String> = ["squat", "glute_bridge", "bird_dog"]
        .into_iter()
        .map(str::to_string)
        .collect();
    collect_candidate_ids(&data_dir.join("exercises"), &mut ids);
    collect_candidate_ids(&data_dir.join("rubrics"), &mut ids);
    collect_candidate_ids(&repo_root.join("rubrics"), &mut ids);

    let mut out = Vec::new();
    let mut errors = Vec::new();
    for id in ids {
        match load_profile_layered(data_dir, repo_root, &id) {
            Ok(Some(pair)) => out.push(pair),
            Ok(None) => {}
            Err(e) => {
                let mut file = id.clone();
                for path in [
                    data_dir.join("exercises").join(format!("{id}.json")),
                    data_dir.join("rubrics").join(format!("{id}.json")),
                    repo_root.join("rubrics").join(format!("{id}.json")),
                ] {
                    if path.is_file() {
                        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                            file = name.to_string();
                        }
                        break;
                    }
                }
                errors.push((file, e));
            }
        }
    }
    (out, errors)
}

fn to_canonical_json<T: Serialize>(value: &T) -> Result<serde_json::Value, String> {
    serde_json::to_value(value).map_err(|e| format!("canonical serialize failed: {e}"))
}

/// Saves a profile atomically to `<data_dir>/exercises/<id>.json` only.
///
/// Auto-bumps the minor `rubric_version` when `faults` or `segmentation` changed
/// structurally and the incoming version is empty or equal to the old version.
/// Repository `rubrics/` files are never modified.
pub fn save_profile_atomic(
    data_dir: &Path,
    repo_root: &Path,
    mut profile: ExerciseProfile,
) -> Result<SaveProfileOutcome, String> {
    if !is_safe_rubric_id(&profile.exercise_id) {
        return Err(format!(
            "exercise_id '{}' is unsafe (expected non-empty ASCII letters, digits, '-' or '_')",
            profile.exercise_id
        ));
    }

    let existing = load_profile_layered(data_dir, repo_root, &profile.exercise_id)?;
    let old_rubric_version = existing.as_ref().map(|(p, _)| p.rubric_version.clone());
    let mut auto_bumped = false;

    if let Some((old, _)) = &existing {
        let structural_changed =
            to_canonical_json(&old.faults)? != to_canonical_json(&profile.faults)?
                || to_canonical_json(&old.segmentation)?
                    != to_canonical_json(&profile.segmentation)?;
        if profile.rubric_version.trim().is_empty() {
            if structural_changed {
                profile.rubric_version = bump_minor_version(&old.rubric_version)?;
                auto_bumped = true;
            } else {
                profile.rubric_version = old.rubric_version.clone();
            }
        } else if structural_changed && profile.rubric_version == old.rubric_version {
            profile.rubric_version = bump_minor_version(&old.rubric_version)?;
            auto_bumped = true;
        }
    }

    profile.validate()?;

    let exercises_dir = data_dir.join("exercises");
    fs::create_dir_all(&exercises_dir)
        .map_err(|e| format!("create profiles dir {}: {e}", exercises_dir.display()))?;
    let path = exercises_dir.join(format!("{}.json", profile.exercise_id));
    let tmp = exercises_dir.join(format!("{}.json.tmp", profile.exercise_id));
    let bytes = serde_json::to_vec_pretty(&profile)
        .map_err(|e| format!("serialize profile '{}' : {e}", profile.exercise_id))?;
    fs::write(&tmp, bytes)
        .map_err(|e| format!("write temp profile {}: {e}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "rename {} -> {}: {e}",
            tmp.display(),
            path.display()
        ));
    }

    Ok(SaveProfileOutcome {
        old_rubric_version,
        new_rubric_version: profile.rubric_version.clone(),
        profile,
        auto_bumped,
    })
}

/// Writes an already-validated `ExerciseProfile` to `<data_dir>/exercises/<id>.json` atomically
/// without running `save_profile_atomic`'s structural version auto-bump. Used only by internal
/// migrations where `rubric_version` must stay unchanged for in-flight cards and labels.
fn write_profile_direct_atomic(exercises_dir: &Path, profile: &ExerciseProfile) -> Result<(), String> {
    profile.validate()?;
    fs::create_dir_all(exercises_dir)
        .map_err(|e| format!("create profiles dir {}: {e}", exercises_dir.display()))?;
    let path = exercises_dir.join(format!("{}.json", profile.exercise_id));
    let tmp = exercises_dir.join(format!("{}.json.migrate.tmp", profile.exercise_id));
    let bytes = serde_json::to_vec_pretty(profile)
        .map_err(|e| format!("serialize profile '{}': {e}", profile.exercise_id))?;
    fs::write(&tmp, bytes)
        .map_err(|e| format!("write temp profile {}: {e}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), path.display()));
    }
    Ok(())
}

/// Summary of migrating legacy `<data_dir>/rubrics/*.json` files out of the Layer 2
/// override slot into `<data_dir>/exercises/` (or archiving them when Layer 1 already exists).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LegacyRubricMigrationReport {
    pub migrated_to_exercises: Vec<String>,
    pub archived_only: Vec<String>,
    pub warnings: Vec<String>,
}

/// One-time / idempotent migration for legacy plain rubrics materialized into `<data_dir>/rubrics/`
/// by older builds (`materialize_runtime_files` used to write them only when missing, so starter
/// files from before `target_joints` survived upgrades and shadowed fixed built-in rubrics at Layer 2).
///
/// - Never deletes anything: every processed `<data_dir>/rubrics/*.json` is moved into
///   `<data_dir>/migrated_rubrics/` (unique target name if already present).
/// - Existing `<data_dir>/exercises/<id>.json` (Layer 1) is never overwritten; the legacy Layer 2
///   file is only archived.
/// - Starter exercises whose legacy fault IDs match the starter fault IDs are rebuilt on top of the
///   current embedded starter profile (restoring `target_joints` and current rules), carrying over
///   per-fault `auto_label_enabled` and preserving `rubric_version` so existing cards/labels stay valid.
/// - Custom exercises or custom fault sets are preserved via `profile_from_rubric` (`None` `target_joints`
///   stays omitted thanks to `skip_serializing_if`). Invalid unparseable files are archived only with a warning.
pub fn migrate_legacy_data_rubrics(
    data_dir: &Path,
    _repo_root: &Path,
) -> LegacyRubricMigrationReport {
    let mut report = LegacyRubricMigrationReport::default();
    let legacy_dir = data_dir.join("rubrics");
    if !legacy_dir.is_dir() {
        return report;
    }
    let Ok(entries) = fs::read_dir(&legacy_dir) else {
        report
            .warnings
            .push(format!("failed to read {}", legacy_dir.display()));
        return report;
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    let exercises_dir = data_dir.join("exercises");
    let archive_dir = data_dir.join("migrated_rubrics");
    let mut archive_counter = 0usize;

    for path in paths {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rubric.json")
            .to_string();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();

        let parsed: Result<Rubric, String> = fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|raw| serde_json::from_str::<Rubric>(&raw).map_err(|e| e.to_string()))
            .and_then(|r| {
                r.validate()
                    .map(|()| r)
                    .map_err(|e| format!("{e:#}"))
            });

        let archive_legacy = |archive_dir: &Path,
                              archive_counter: &mut usize|
         -> Result<std::path::PathBuf, String> {
            fs::create_dir_all(archive_dir)
                .map_err(|e| format!("create archive dir {}: {e}", archive_dir.display()))?;
            let mut dest = archive_dir.join(&file_name);
            while dest.exists() {
                *archive_counter += 1;
                let stem_clean = file_name.strip_suffix(".json").unwrap_or(&file_name);
                dest = archive_dir.join(format!("{stem_clean}.migrated-{archive_counter}.json"));
            }
            match fs::rename(&path, &dest) {
                Ok(()) => Ok(dest),
                Err(rename_err) => {
                    fs::copy(&path, &dest).map_err(|e| {
                        format!("archive {} -> {} failed ({rename_err}; copy: {e})", path.display(), dest.display())
                    })?;
                    fs::remove_file(&path)
                        .map_err(|e| format!("remove archived legacy {}: {e}", path.display()))?;
                    Ok(dest)
                }
            }
        };

        let rubric = match parsed {
            Ok(r) => r,
            Err(err) => {
                match archive_legacy(&archive_dir, &mut archive_counter) {
                    Ok(_) => report.warnings.push(format!(
                        "archived invalid legacy rubric {file_name} without migrating ({err})"
                    )),
                    Err(e) => report.warnings.push(e),
                }
                continue;
            }
        };

        let target_id = if is_safe_rubric_id(&rubric.exercise_id) {
            rubric.exercise_id.clone()
        } else if is_safe_rubric_id(&stem) {
            stem.clone()
        } else {
            report.warnings.push(format!(
                "archiving legacy rubric {file_name} with unsafe exercise_id '{}' (not migrating)",
                rubric.exercise_id
            ));
            let _ = archive_legacy(&archive_dir, &mut archive_counter);
            continue;
        };

        let target_profile_path = exercises_dir.join(format!("{target_id}.json"));
        if target_profile_path.is_file() {
            // Layer 1 profile already exists and always wins; never overwrite it.
            match archive_legacy(&archive_dir, &mut archive_counter) {
                Ok(_) => report.archived_only.push(target_id),
                Err(e) => report.warnings.push(e),
            }
            continue;
        }

        let legacy_ids: BTreeSet<&str> = rubric.faults.iter().map(|f| f.id.as_str()).collect();
        let starter_opt = starter_profile(&target_id, None);
        let is_matching_starter = starter_opt.as_ref().is_some_and(|sp| {
            let starter_ids: BTreeSet<&str> = sp.faults.iter().map(|f| f.id.as_str()).collect();
            starter_ids == legacy_ids
        });

        let mut profile_to_save = if let Some(mut base) =
            starter_opt.filter(|_| is_matching_starter)
        {
            // Rebuild on current starter (fresh target_joints + rules); preserve calibration toggles
            // and rubric_version for in-flight cards/labels.
            for fault in &mut base.faults {
                if let Some(legacy_f) = rubric.fault(&fault.id) {
                    fault.auto_label_enabled = legacy_f.auto_label_enabled;
                }
            }
            base
        } else {
            profile_from_rubric(rubric.clone())
        };

        profile_to_save.exercise_id = target_id.clone();
        profile_to_save.rubric_version = rubric.rubric_version.clone();

        if let Err(e) = write_profile_direct_atomic(&exercises_dir, &profile_to_save) {
            report.warnings.push(format!(
                "failed to write migrated profile for {target_id} (legacy file left in place): {e}"
            ));
            continue;
        }

        match archive_legacy(&archive_dir, &mut archive_counter) {
            Ok(_) => report.migrated_to_exercises.push(target_id),
            Err(e) => report.warnings.push(e),
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rubrics::{CodeFaultRule, ComparisonOp, FaultDecider};
    use motions_core::HoldPolarity;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "motions_profiles_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_fault(id: &str) -> RubricFault {
        RubricFault {
            id: id.to_string(),
            title: "Sample fault".to_string(),
            description: "A sample fault description.".to_string(),
            decided_by: FaultDecider::Llm,
            required_views: vec!["side".to_string()],
            focus_phases: vec!["peak".to_string()],
            code_rule: None,
            reference_rule: None,
            good_example: None,
            bad_example: None,
            auto_label_enabled: true,
            target_joints: Some(vec!["left_hip".to_string()]),
        }
    }

    fn sample_profile() -> ExerciseProfile {
        ExerciseProfile {
            profile_contract: 1,
            exercise_id: "side_plank".to_string(),
            rubric_version: "1.0.0".to_string(),
            title: "Side Plank Hold".to_string(),
            summary: "Isometric lateral core hold.".to_string(),
            skeleton_id: SkeletonId::Coco17,
            camera_views: vec!["side".to_string()],
            segmentation: SegmentationSpec::Hold {
                signal: SignalSpec::Angle {
                    joints: [
                        "left_shoulder".to_string(),
                        "left_hip".to_string(),
                        "left_ankle".to_string(),
                    ],
                },
                polarity: HoldPolarity::Above,
                threshold: 165.0,
                min_duration_ms: 2000,
                min_gap_ms: 300,
                smoothing_window: 5,
            },
            signals: BTreeMap::new(),
            required_joints: vec!["left_hip".to_string()],
            body_region: Some(BodyRegion::Core),
            phase_labels: Some(PhaseLabelSet {
                rest: "Setup".to_string(),
                initiating: "Entering hold".to_string(),
                peak: "Holding".to_string(),
                returning: "Releasing".to_string(),
            }),
            tag_fields: vec![TagFieldSpec {
                key: "fatigue_stage".to_string(),
                values: vec!["early".to_string(), "mid".to_string(), "late".to_string()],
                allow_custom: false,
            }],
            faults: vec![sample_fault("hip_sag")],
            baseline: None,
        }
    }

    fn sample_rubric(id: &str, version: &str) -> Rubric {
        Rubric {
            exercise_id: id.to_string(),
            rubric_version: version.to_string(),
            title: format!("Rubric {id}"),
            summary: "Test rubric.".to_string(),
            faults: vec![sample_fault("sample_fault")],
        }
    }

    #[test]
    fn validation_accepts_sample_and_rejects_bad_fields() {
        let profile = sample_profile();
        profile.validate().expect("sample profile valid");

        let mut p = profile.clone();
        p.profile_contract = 2;
        assert!(p.validate().unwrap_err().contains("profile_contract"));

        let mut p = profile.clone();
        p.exercise_id = "../escape".to_string();
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.rubric_version = "1.0".to_string();
        assert!(p.validate().unwrap_err().contains("MAJOR.MINOR.PATCH"));

        let mut p = profile.clone();
        p.rubric_version = "1.x.0".to_string();
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.title = "   ".to_string();
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.camera_views = vec!["back".to_string()];
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.segmentation = SegmentationSpec::Cycle {
            signal: SignalSpec::Builtin {
                name: BuiltinSignalName::MeanKnee,
            },
            polarity: PolarityDirection::Dip,
            min_amplitude_deg: 20.0,
            min_rep_duration_ms: 600,
            hysteresis_deg: 20.0,
            smoothing_window: 5,
        };
        assert!(p.validate().unwrap_err().contains("hysteresis_deg"));

        let mut p = profile.clone();
        p.segmentation = SegmentationSpec::Cycle {
            signal: SignalSpec::Angle {
                joints: [
                    "left_hip".to_string(),
                    "not_a_joint".to_string(),
                    "left_ankle".to_string(),
                ],
            },
            polarity: PolarityDirection::Dip,
            min_amplitude_deg: 20.0,
            min_rep_duration_ms: 50,
            hysteresis_deg: 10.0,
            smoothing_window: 0,
        };
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.segmentation = SegmentationSpec::Hold {
            signal: SignalSpec::TorsoTilt,
            polarity: HoldPolarity::Above,
            threshold: f32::NAN,
            min_duration_ms: 2000,
            min_gap_ms: 300,
            smoothing_window: 5,
        };
        assert!(p.validate().unwrap_err().contains("threshold"));

        let mut p = profile.clone();
        p.segmentation = SegmentationSpec::Hold {
            signal: SignalSpec::TorsoTilt,
            polarity: HoldPolarity::Above,
            threshold: 10.0,
            min_duration_ms: 500,
            min_gap_ms: 500,
            smoothing_window: 5,
        };
        assert!(p.validate().unwrap_err().contains("min_gap_ms"));

        let mut p = profile.clone();
        p.segmentation = SegmentationSpec::Intervals {};
        p.validate().expect("intervals always valid segmentation");

        let mut p = profile.clone();
        p.signals.insert(
            "primary".to_string(),
            SignalSpec::TorsoTilt,
        );
        assert!(p.validate().unwrap_err().contains("primary"));

        let mut p = profile.clone();
        p.signals.insert(
            "Bad-Key".to_string(),
            SignalSpec::TorsoTilt,
        );
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.required_joints = vec!["tailbone".to_string()];
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.tag_fields.push(TagFieldSpec {
            key: "fatigue_stage".to_string(),
            values: vec![],
            allow_custom: true,
        });
        assert!(p.validate().unwrap_err().contains("duplicate"));

        let mut p = profile.clone();
        p.tag_fields[0].key = "fatigue:stage".to_string();
        assert!(p.validate().unwrap_err().contains(':'));

        let mut p = profile.clone();
        p.tag_fields[0].values = vec!["Early".to_string()];
        assert!(p.validate().is_err());

        let mut p = profile.clone();
        p.faults.clear();
        assert!(p.validate().is_err());
    }

    #[test]
    fn non_null_baseline_is_rejected_with_clear_message() {
        let mut profile = sample_profile();
        profile.baseline = Some(json!({"rules": []}));
        let err = profile.validate().unwrap_err();
        assert_eq!(
            err,
            "custom baseline rules are not supported yet; leave baseline null (Testing uses trained ONNX)"
        );
        profile.baseline = Some(serde_json::Value::Null);
        profile.validate().expect("explicit null baseline allowed");
    }

    #[test]
    fn signal_metric_references_are_validated_against_signals_map() {
        let mut profile = sample_profile();
        let mut fault = sample_fault("sway");
        fault.decided_by = FaultDecider::Code;
        fault.code_rule = Some(CodeFaultRule {
            metric: "trunk_sway.max".to_string(),
            op: ComparisonOp::Gt,
            threshold: 15.0,
            explanation_template: "Sway max {value}".to_string(),
        });
        profile.faults = vec![fault];

        let err = profile.validate().unwrap_err();
        assert!(err.contains("trunk_sway"), "{err}");

        profile.signals.insert(
            "trunk_sway".to_string(),
            SignalSpec::Angle {
                joints: [
                    "left_shoulder".to_string(),
                    "left_hip".to_string(),
                    "left_ankle".to_string(),
                ],
            },
        );
        profile.validate().expect("signal metric now defined");

        // "primary" always resolves.
        profile.faults[0].code_rule.as_mut().unwrap().metric = "primary.max".to_string();
        profile.validate().expect("primary signal metric allowed");
    }

    #[test]
    fn tag_grammar_normalization_and_limits_are_enforced() {
        let normalized = normalize_and_validate_tags(&[
            "  Fatigue_Stage:LATE ".to_string(),
            "form:good".to_string(),
            "form:good".to_string(),
            "a.b-c_1".to_string(),
        ])
        .expect("valid tags normalize");
        assert_eq!(
            normalized,
            vec![
                "a.b-c_1".to_string(),
                "fatigue_stage:late".to_string(),
                "form:good".to_string(),
            ]
        );

        // Invalid grammar cases, each error naming the bad tag.
        for bad in [
            "",
            "   ",
            "UPPER:",
            ":value",
            "key:",
            "key:value:extra",
            "key:value with space",
            "-leading",
            "bad/value",
            "café",
        ] {
            let err = normalize_and_validate_tags(&[bad.to_string()]).unwrap_err();
            assert!(
                err.contains(&format!("'{bad}'")) || err.contains("invalid tag"),
                "error for '{bad}' should name it: {err}"
            );
        }
        let too_long = "a".repeat(65);
        let err = normalize_and_validate_tags(std::slice::from_ref(&too_long)).unwrap_err();
        assert!(err.contains(&too_long), "{err}");
        assert!(normalize_and_validate_tags(&["a".repeat(64)]).is_ok());

        let many: Vec<String> = (0..65).map(|i| format!("tag{i}")).collect();
        let err = normalize_and_validate_tags(&many).unwrap_err();
        assert!(err.contains("max 64"), "{err}");
    }

    #[test]
    fn validate_tags_against_profile_enforces_tag_fields() {
        let profile = sample_profile();
        validate_tags_against_profile(
            &profile,
            &[
                "fatigue_stage:early".to_string(),
                "fatigue_stage:late".to_string(),
                "custom_key:anything".to_string(),
            ],
        )
        .expect("allowed and unlisted tags pass");

        let missing_value = validate_tags_against_profile(
            &profile,
            &["fatigue_stage".to_string()],
        )
        .unwrap_err();
        assert!(missing_value.contains("fatigue_stage"), "{missing_value}");

        let bad_value = validate_tags_against_profile(
            &profile,
            &["fatigue_stage:extreme".to_string()],
        )
        .unwrap_err();
        assert!(bad_value.contains("extreme"), "{bad_value}");
        assert!(bad_value.contains("fatigue_stage"), "{bad_value}");

        // Case-insensitive value match works even if input was not normalized.
        validate_tags_against_profile(&profile, &["Fatigue_Stage:Mid".to_string()])
            .expect("case-insensitive value accepted");

        let mut custom = profile;
        custom.tag_fields[0].allow_custom = true;
        validate_tags_against_profile(&custom, &["fatigue_stage:extreme".to_string()])
            .expect("allow_custom permits arbitrary values");
        validate_tags_against_profile(&custom, &["fatigue_stage".to_string()])
            .expect("allow_custom permits missing value");
    }

    #[test]
    fn starter_profiles_use_builtin_signals_and_have_no_phase_labels() {
        let squat = starter_profile("squat", None).expect("squat starter");
        squat.validate().expect("starter valid");
        assert_eq!(squat.exercise_id, "squat");
        assert!(squat.phase_labels.is_none());
        match squat.segmentation {
            SegmentationSpec::Cycle {
                signal: SignalSpec::Builtin {
                    name: BuiltinSignalName::MeanKnee,
                },
                polarity: PolarityDirection::Dip,
                ..
            } => {}
            other => panic!("unexpected squat segmentation: {other:?}"),
        }

        let bridge = starter_profile("glute_bridge", None).expect("bridge starter");
        assert!(matches!(
            bridge.segmentation,
            SegmentationSpec::Cycle {
                signal: SignalSpec::Builtin {
                    name: BuiltinSignalName::MeanHip
                },
                polarity: PolarityDirection::Rise,
                ..
            }
        ));

        let bird_dog = starter_profile("bird_dog", None).expect("bird dog starter");
        assert!(matches!(
            bird_dog.segmentation,
            SegmentationSpec::Cycle {
                signal: SignalSpec::Builtin {
                    name: BuiltinSignalName::BirdDogExtension
                },
                polarity: PolarityDirection::Rise,
                ..
            }
        ));
        assert!(starter_profile("side_plank", None).is_none());

        let custom_rubric = sample_rubric("squat", "2.4.1");
        let custom = starter_profile("squat", Some(custom_rubric)).unwrap();
        assert_eq!(custom.rubric_version, "2.4.1");
    }

    #[test]
    fn layered_lookup_prefers_project_exercises_then_project_rubrics_then_repo() {
        let root = temp_dir("layered");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(data_dir.join("rubrics")).unwrap();
        fs::create_dir_all(repo_root.join("rubrics")).unwrap();

        // Starter fallback works from an otherwise empty workspace.
        let (starter, source) = load_profile_layered(&data_dir, &repo_root, "squat")
            .unwrap()
            .expect("starter squat");
        assert_eq!(source, ProfileSource::Builtin);
        assert_eq!(starter.rubric_version, "1.0.0");

        // Repo rubric beats starter.
        fs::write(
            repo_root.join("rubrics/side_plank.json"),
            serde_json::to_vec_pretty(&sample_rubric("side_plank", "1.0.0")).unwrap(),
        )
        .unwrap();
        let (repo_profile, source) = load_profile_layered(&data_dir, &repo_root, "side_plank")
            .unwrap()
            .unwrap();
        assert_eq!(source, ProfileSource::Builtin);
        assert_eq!(repo_profile.rubric_version, "1.0.0");
        assert!(matches!(
            repo_profile.segmentation,
            SegmentationSpec::Intervals {}
        ));

        // Project rubric overlaps repo rubric.
        fs::write(
            data_dir.join("rubrics/side_plank.json"),
            serde_json::to_vec_pretty(&sample_rubric("side_plank", "1.5.0")).unwrap(),
        )
        .unwrap();
        let (project_rubric, source) = load_profile_layered(&data_dir, &repo_root, "side_plank")
            .unwrap()
            .unwrap();
        assert_eq!(source, ProfileSource::Project);
        assert_eq!(project_rubric.rubric_version, "1.5.0");

        // Project profile beats both rubric layers.
        let mut profile = sample_profile();
        profile.rubric_version = "3.0.0".to_string();
        fs::create_dir_all(data_dir.join("exercises")).unwrap();
        fs::write(
            data_dir.join("exercises/side_plank.json"),
            serde_json::to_vec_pretty(&profile).unwrap(),
        )
        .unwrap();
        let (project_profile, source) = load_profile_layered(&data_dir, &repo_root, "side_plank")
            .unwrap()
            .unwrap();
        assert_eq!(source, ProfileSource::Project);
        assert_eq!(project_profile.rubric_version, "3.0.0");
        assert!(project_profile.signals.is_empty());

        // Wrapped starter rubric gets starter segmentation, not Intervals.
        let (squat_repo, _) = load_profile_layered(&data_dir, &repo_root, "squat")
            .unwrap()
            .unwrap();
        assert!(matches!(
            squat_repo.segmentation,
            SegmentationSpec::Cycle {
                signal: SignalSpec::Builtin {
                    name: BuiltinSignalName::MeanKnee
                },
                ..
            }
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_profiles_layered_is_resilient_and_reports_errors() {
        let root = temp_dir("list");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(data_dir.join("rubrics")).unwrap();
        fs::create_dir_all(repo_root.join("rubrics")).unwrap();

        fs::write(
            repo_root.join("rubrics/side_plank.json"),
            serde_json::to_vec_pretty(&sample_rubric("side_plank", "1.0.0")).unwrap(),
        )
        .unwrap();
        fs::write(repo_root.join("rubrics/broken.json"), "{ not json").unwrap();

        let (profiles, errors) = list_profiles_layered(&data_dir, &repo_root);
        assert!(profiles.iter().any(|(p, _)| p.exercise_id == "side_plank"));
        assert!(profiles.iter().any(|(p, _)| p.exercise_id == "squat"));
        assert_eq!(errors.len(), 1, "errors: {errors:?}");
        assert!(errors[0].1.contains("broken") || errors[0].0 == "broken");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_profile_atomic_auto_bumps_faults_and_segmentation_changes() {
        let root = temp_dir("save_bump");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(&repo_root).unwrap();

        let profile = sample_profile();
        let first = save_profile_atomic(&data_dir, &repo_root, profile.clone()).unwrap();
        assert_eq!(first.old_rubric_version, None);
        assert_eq!(first.new_rubric_version, "1.0.0");
        assert!(!first.auto_bumped);
        assert!(data_dir.join("exercises/side_plank.json").is_file());

        // Metadata-only edit keeps the version even when incoming equals old.
        let mut meta_only = profile.clone();
        meta_only.title = "Renamed Side Plank".to_string();
        meta_only.summary = "Updated summary.".to_string();
        meta_only.tag_fields[0].values.push("warmup".to_string());
        let meta_out = save_profile_atomic(&data_dir, &repo_root, meta_only).unwrap();
        assert_eq!(meta_out.old_rubric_version.as_deref(), Some("1.0.0"));
        assert_eq!(meta_out.new_rubric_version, "1.0.0");
        assert!(!meta_out.auto_bumped);

        // Structural fault edit with same incoming version bumps minor.
        let mut fault_edit = meta_out.profile.clone();
        fault_edit.faults.push(sample_fault("elbow_drop"));
        let bumped = save_profile_atomic(&data_dir, &repo_root, fault_edit).unwrap();
        assert_eq!(bumped.old_rubric_version.as_deref(), Some("1.0.0"));
        assert_eq!(bumped.new_rubric_version, "1.1.0");
        assert_eq!(bumped.profile.rubric_version, "1.1.0");
        assert!(bumped.auto_bumped);

        // Structural segmentation edit with empty incoming version also bumps minor.
        let mut seg_edit = bumped.profile.clone();
        seg_edit.rubric_version = String::new();
        seg_edit.segmentation = SegmentationSpec::Hold {
            signal: SignalSpec::TorsoTilt,
            polarity: HoldPolarity::Below,
            threshold: 12.0,
            min_duration_ms: 1500,
            min_gap_ms: 200,
            smoothing_window: 3,
        };
        let bumped2 = save_profile_atomic(&data_dir, &repo_root, seg_edit).unwrap();
        assert_eq!(bumped2.old_rubric_version.as_deref(), Some("1.1.0"));
        assert_eq!(bumped2.new_rubric_version, "1.2.0");
        assert!(bumped2.auto_bumped);

        // Explicit new version wins over auto-bump.
        let mut explicit = bumped2.profile.clone();
        explicit.rubric_version = "4.0.0".to_string();
        explicit.faults.push(sample_fault("shoulder_shrug"));
        let explicit_out = save_profile_atomic(&data_dir, &repo_root, explicit).unwrap();
        assert_eq!(explicit_out.old_rubric_version.as_deref(), Some("1.2.0"));
        assert_eq!(explicit_out.new_rubric_version, "4.0.0");
        assert!(!explicit_out.auto_bumped);

        // Reload confirms persisted file matches.
        let (reloaded, source) = load_profile_layered(&data_dir, &repo_root, "side_plank")
            .unwrap()
            .unwrap();
        assert_eq!(source, ProfileSource::Project);
        assert_eq!(reloaded.rubric_version, "4.0.0");
        assert_eq!(reloaded.title, "Renamed Side Plank");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_profile_atomic_never_mutates_repo_rubrics() {
        let root = temp_dir("save_repo");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(repo_root.join("rubrics")).unwrap();
        let repo_rubric_path = repo_root.join("rubrics/side_plank.json");
        fs::write(
            &repo_rubric_path,
            serde_json::to_vec_pretty(&sample_rubric("side_plank", "1.0.0")).unwrap(),
        )
        .unwrap();
        let before = fs::read(&repo_rubric_path).unwrap();

        let mut profile = sample_profile();
        profile.faults.push(sample_fault("extra_fault"));
        let out = save_profile_atomic(&data_dir, &repo_root, profile).unwrap();
        assert_eq!(out.old_rubric_version.as_deref(), Some("1.0.0"));
        assert_eq!(out.new_rubric_version, "1.1.0");
        assert!(out.auto_bumped);

        let after = fs::read(&repo_rubric_path).unwrap();
        assert_eq!(before, after, "repo rubric file must be untouched");
        assert!(data_dir.join("exercises/side_plank.json").is_file());
        assert!(!data_dir.join("rubrics/side_plank.json").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_profile_atomic_rejects_invalid_profiles() {
        let root = temp_dir("save_invalid");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(&repo_root).unwrap();

        let mut profile = sample_profile();
        profile.baseline = Some(json!({"custom": true}));
        let err = save_profile_atomic(&data_dir, &repo_root, profile).unwrap_err();
        assert!(err.contains("custom baseline rules are not supported yet"));
        assert!(!data_dir.join("exercises/side_plank.json").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn to_rubric_round_trips_plain_rubric_shape() {
        let profile = sample_profile();
        let rubric = profile.to_rubric();
        assert_eq!(rubric.exercise_id, profile.exercise_id);
        assert_eq!(rubric.rubric_version, profile.rubric_version);
        assert_eq!(rubric.title, profile.title);
        assert_eq!(rubric.summary, profile.summary);
        assert_eq!(rubric.faults, profile.faults);
        rubric.validate().expect("converted rubric valid");
    }

    #[test]
    fn migrate_legacy_rubrics_never_overwrites_layer1_and_archives_broken_files() {
        let root = temp_dir("migrate_layer1");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(data_dir.join("rubrics")).unwrap();

        // Existing Layer 1 profile with custom title + explicit target_joints.
        let mut l1 = starter_profile("squat", None).unwrap();
        l1.title = "My Custom Squat Layer 1".to_string();
        save_profile_atomic(&data_dir, &repo_root, l1).unwrap();
        let l1_before = fs::read_to_string(data_dir.join("exercises/squat.json")).unwrap();

        // Legacy Layer 2 seeded copy without target_joints.
        let repo_squat = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rubrics/squat.json");
        let mut legacy: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(repo_squat).unwrap()).unwrap();
        for f in legacy["faults"].as_array_mut().unwrap() {
            f.as_object_mut().unwrap().remove("target_joints");
        }
        fs::write(
            data_dir.join("rubrics/squat.json"),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();
        fs::write(data_dir.join("rubrics/broken.json"), "{ not valid json").unwrap();

        let rep = migrate_legacy_data_rubrics(&data_dir, &repo_root);
        assert!(rep.migrated_to_exercises.is_empty(), "must not overwrite Layer 1: {rep:?}");
        assert_eq!(rep.archived_only, vec!["squat".to_string()]);
        assert_eq!(rep.warnings.len(), 1, "broken.json produces one warning: {:?}", rep.warnings);
        assert_eq!(
            fs::read_to_string(data_dir.join("exercises/squat.json")).unwrap(),
            l1_before
        );
        assert!(data_dir.join("migrated_rubrics/squat.json").is_file());
        assert!(data_dir.join("migrated_rubrics/broken.json").is_file());
        assert!(!data_dir.join("rubrics/squat.json").exists());
        assert!(!data_dir.join("rubrics/broken.json").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn migrate_legacy_custom_rubric_preserves_omitted_target_joints() {
        let root = temp_dir("migrate_custom_omit");
        let data_dir = root.join("data");
        let repo_root = root.join("repo");
        fs::create_dir_all(data_dir.join("rubrics")).unwrap();
        fs::write(
            data_dir.join("rubrics/custom_pose.json"),
            serde_json::json!({
                "exercise_id": "custom_pose",
                "rubric_version": "1.0.3",
                "title": "Custom Pose",
                "summary": "Custom.",
                "faults": [
                    {"id": "custom_a", "title": "A", "description": "Fault A.", "decided_by": "llm"},
                    {"id": "custom_b", "title": "B", "description": "Fault B.", "decided_by": "llm", "target_joints": ["left_hip"]}
                ]
            })
            .to_string(),
        )
        .unwrap();

        let rep = migrate_legacy_data_rubrics(&data_dir, &repo_root);
        assert!(rep.warnings.is_empty(), "{rep:?}");
        assert_eq!(rep.migrated_to_exercises, vec!["custom_pose".to_string()]);

        let (loaded, _) = load_profile_layered(&data_dir, &repo_root, "custom_pose")
            .unwrap()
            .unwrap();
        assert_eq!(loaded.rubric_version, "1.0.3", "rubric_version must be preserved");
        assert_eq!(loaded.faults[0].target_joints, None);
        assert_eq!(
            loaded.faults[1].target_joints,
            Some(vec!["left_hip".to_string()])
        );
        let rubric_val = serde_json::to_value(loaded.to_rubric()).unwrap();
        assert!(rubric_val["faults"][0].get("target_joints").is_none());
        assert_eq!(rubric_val["faults"][1]["target_joints"], json!(["left_hip"]));

        let _ = fs::remove_dir_all(&root);
    }
}
