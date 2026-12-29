//! Code-enforced person-level train/val/test split assignment and leakage validation (`ADR-004`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Dataset partition label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Val,
    Test,
}

/// A single recording assigned to a split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingRecord {
    pub video_id: String,
    pub person_id: String,
    pub exercise_id: String,
    pub split: Split,
}

/// Summary statistics returned by [`validate_person_splits`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSummary {
    pub total_recordings: usize,
    pub unique_people: usize,
    pub recordings_per_split: BTreeMap<Split, usize>,
    pub people_per_split: BTreeMap<Split, usize>,
    pub recordings_per_exercise: BTreeMap<String, usize>,
}

/// Hard validation errors preventing person leakage or malformed manifests.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SplitValidationError {
    #[error("recording has an empty video_id")]
    EmptyVideoId,

    #[error("recording `{video_id}` has an empty person_id")]
    EmptyPersonId { video_id: String },

    #[error("duplicate video_id `{video_id}` in split manifest")]
    DuplicateVideoId { video_id: String },

    #[error("person leakage detected: person_id `{person_id}` appears in multiple splits: {splits:?}")]
    PersonLeakage {
        person_id: String,
        splits: Vec<Split>,
    },

    #[error("invalid split ratios: train_ratio and val_ratio must be finite, >= 0, and sum to <= 1.0")]
    InvalidRatios,
}

/// Validates that no `person_id` appears in more than one split partition and that
/// all `video_id` / `person_id` values are present and unique.
pub fn validate_person_splits(records: &[RecordingRecord]) -> Result<SplitSummary, SplitValidationError> {
    let mut seen_videos: BTreeSet<&str> = BTreeSet::new();
    let mut person_splits: BTreeMap<&str, BTreeSet<Split>> = BTreeMap::new();
    let mut recordings_per_split: BTreeMap<Split, usize> = BTreeMap::new();
    let mut people_by_split: BTreeMap<Split, BTreeSet<&str>> = BTreeMap::new();
    let mut recordings_per_exercise: BTreeMap<String, usize> = BTreeMap::new();

    for rec in records {
        if rec.video_id.trim().is_empty() {
            return Err(SplitValidationError::EmptyVideoId);
        }
        if rec.person_id.trim().is_empty() {
            return Err(SplitValidationError::EmptyPersonId {
                video_id: rec.video_id.clone(),
            });
        }
        if !seen_videos.insert(rec.video_id.as_str()) {
            return Err(SplitValidationError::DuplicateVideoId {
                video_id: rec.video_id.clone(),
            });
        }

        let splits = person_splits.entry(rec.person_id.as_str()).or_default();
        splits.insert(rec.split);

        *recordings_per_split.entry(rec.split).or_insert(0) += 1;
        people_by_split
            .entry(rec.split)
            .or_default()
            .insert(rec.person_id.as_str());
        *recordings_per_exercise
            .entry(rec.exercise_id.clone())
            .or_insert(0) += 1;
    }

    for (person_id, splits) in &person_splits {
        if splits.len() > 1 {
            return Err(SplitValidationError::PersonLeakage {
                person_id: (*person_id).to_string(),
                splits: splits.iter().copied().collect(),
            });
        }
    }

    let people_per_split = people_by_split
        .into_iter()
        .map(|(split, set)| (split, set.len()))
        .collect();

    Ok(SplitSummary {
        total_recordings: records.len(),
        unique_people: person_splits.len(),
        recordings_per_split,
        people_per_split,
        recordings_per_exercise,
    })
}

/// Deterministically assigns `(video_id, person_id, exercise_id)` tuples to
/// `Train`/`Val`/`Test` partitions strictly at the person level.
pub fn assign_person_splits(
    recordings: &[(String, String, String)],
    train_ratio: f32,
    val_ratio: f32,
    seed: u64,
) -> Result<Vec<RecordingRecord>, SplitValidationError> {
    if !train_ratio.is_finite()
        || !val_ratio.is_finite()
        || train_ratio < 0.0
        || val_ratio < 0.0
        || (train_ratio + val_ratio) > 1.0 + 1e-6
    {
        return Err(SplitValidationError::InvalidRatios);
    }

    // Collect each person's sorted unique exercise signature so splits stratify
    // across exercises while remaining strictly person-level (zero leakage).
    let mut person_exercises: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (video_id, person_id, exercise_id) in recordings {
        if video_id.trim().is_empty() {
            return Err(SplitValidationError::EmptyVideoId);
        }
        if person_id.trim().is_empty() {
            return Err(SplitValidationError::EmptyPersonId {
                video_id: video_id.clone(),
            });
        }
        person_exercises
            .entry(person_id.as_str())
            .or_default()
            .insert(exercise_id.as_str());
    }

    let mut groups: BTreeMap<Vec<&str>, Vec<&str>> = BTreeMap::new();
    for (person_id, ex_set) in person_exercises {
        let sig: Vec<&str> = ex_set.into_iter().collect();
        groups.entry(sig).or_default().push(person_id);
    }

    let want_train = train_ratio > 0.0;
    let want_test = (train_ratio + val_ratio) < 1.0 - 1e-6;
    let mut person_to_split: BTreeMap<&str, Split> = BTreeMap::new();
    for (_sig, mut members) in groups {
        members.sort_by_key(|person| (stable_hash(person, seed), *person));
        let n = members.len();
        let mut train_count = ((n as f32) * train_ratio).round() as usize;
        let mut val_count = ((n as f32) * val_ratio)
            .round()
            .min(n.saturating_sub(train_count) as f32) as usize;

        if n >= 2 && want_train && want_test {
            if train_count == 0 {
                train_count = 1;
            }
            if train_count >= n {
                train_count = n - 1;
            }
            val_count = val_count.min(n - train_count - 1);
        }

        for (idx, person) in members.into_iter().enumerate() {
            let split = if idx < train_count {
                Split::Train
            } else if idx < train_count + val_count {
                Split::Val
            } else {
                Split::Test
            };
            person_to_split.insert(person, split);
        }
    }

    let assigned: Vec<RecordingRecord> = recordings
        .iter()
        .map(|(video_id, person_id, exercise_id)| RecordingRecord {
            video_id: video_id.clone(),
            person_id: person_id.clone(),
            exercise_id: exercise_id.clone(),
            split: person_to_split[person_id.as_str()],
        })
        .collect();

    validate_person_splits(&assigned)?;
    Ok(assigned)
}

/// FNV-1a 64-bit hash mixed with `seed` so assignments are deterministic across platforms.
fn stable_hash(input: &str, seed: u64) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for byte in input.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assign_person_splits_stratifies_by_exercise_without_leakage() {
        let mut recs = Vec::new();
        for i in 0..6 {
            recs.push((format!("sq_{i}"), format!("p_sq_{i}"), "squat".to_string()));
            recs.push((format!("gb_{i}"), format!("p_gb_{i}"), "glute_bridge".to_string()));
        }
        let assigned = assign_person_splits(&recs, 0.7, 0.15, 7).expect("stratified splits");
        let summary = validate_person_splits(&assigned).expect("zero leakage");
        assert_eq!(summary.unique_people, 12);

        for ex in ["squat", "glute_bridge"] {
            let has_train = assigned
                .iter()
                .any(|r| r.exercise_id == ex && r.split == Split::Train);
            let has_test = assigned
                .iter()
                .any(|r| r.exercise_id == ex && r.split == Split::Test);
            assert!(has_train, "expected train coverage for {ex}");
            assert!(has_test, "expected test coverage for {ex}");
        }
    }
}
