//! Offline rep finding, keyframe selection, and per-rep movement metrics.
//!
//! "Code measures, the LLM judges": this module is pure, deterministic Rust that
//! turns a [`DotTable`] into rep boundaries ([`RepSegment`]), evenly spaced
//! keyframes with phase labels ([`Keyframe`]), and measurable per-rep statistics
//! ([`RepMetrics`]). It uses the same joint angles (`compute_display_angles`) and
//! hysteresis thresholds style as `baseline.rs`, with no OS, I/O, or ML dependencies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::angles::{DisplayAngles, compute_display_angles};
use crate::baseline::ExerciseId;
use crate::skeleton::SkeletonId;
use crate::types::{DotTable, DotTableFrame};

/// Default number of keyframes per rep card.
pub const DEFAULT_KEYFRAMES: usize = 9;
/// Minimum allowed number of keyframes per rep.
pub const MIN_KEYFRAMES: usize = 5;
/// Maximum allowed number of keyframes per rep.
pub const MAX_KEYFRAMES: usize = 12;

/// Primary signal label for mean knee angle (squat dips).
pub const SIGNAL_MEAN_KNEE: &str = "mean_knee_deg";
/// Primary signal label for mean hip angle (glute bridge rises).
pub const SIGNAL_MEAN_HIP: &str = "mean_hip_deg";
/// Primary signal label for bird-dog extension (matches `baseline.rs` formula).
pub const SIGNAL_BIRD_DOG_EXTENSION: &str = "bird_dog_extension_deg";

/// Configuration for [`find_reps`], keyframe smoothing, and rep metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RepFinderConfig {
    /// Keypoints below this confidence score are excluded from angle math.
    pub min_keypoint_score: f32,
    /// Centered moving-median window size in frames (`1` disables smoothing).
    pub smoothing_window: usize,
    /// Reps shorter than this duration (milliseconds) are discarded.
    pub min_rep_duration_ms: u64,
    /// Reps whose primary-angle swing is smaller than this (degrees) are discarded.
    pub min_amplitude_deg: f32,
    /// Hysteresis band (degrees) required to leave rest, confirm a peak, and return.
    pub hysteresis_deg: f32,
}

impl Default for RepFinderConfig {
    fn default() -> Self {
        Self {
            min_keypoint_score: 0.30,
            smoothing_window: 5,
            min_rep_duration_ms: 600,
            min_amplitude_deg: 20.0,
            hysteresis_deg: 10.0,
        }
    }
}

/// A single detected repetition in a video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepSegment {
    /// Zero-based index of this rep within `find_reps` output.
    pub index: usize,
    pub start_ms: u64,
    /// Timestamp of the deepest point (dips) or highest point (rises).
    pub peak_ms: u64,
    pub end_ms: u64,
    pub start_frame: u64,
    pub peak_frame: u64,
    pub end_frame: u64,
    /// Human/machine-readable name of the primary angle curve used.
    pub primary_signal: String,
    pub primary_min_deg: f32,
    pub primary_max_deg: f32,
}

/// Phase label for a selected keyframe.
///
/// `descent_mid` / `descent` always mean the half travelling from start toward
/// peak; `ascent_mid` / `ascent` mean the half returning from peak to end. For
/// rises such as glute bridge this matches the fixed task-card legend vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframePhase {
    Start,
    DescentMid,
    Peak,
    AscentMid,
    End,
    Descent,
    Ascent,
}

impl KeyframePhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::DescentMid => "descent_mid",
            Self::Peak => "peak",
            Self::AscentMid => "ascent_mid",
            Self::End => "end",
            Self::Descent => "descent",
            Self::Ascent => "ascent",
        }
    }
}

/// One selected keyframe referencing a frame in the dot table / video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub frame_index: u64,
    pub timestamp_ms: u64,
    pub phase: KeyframePhase,
}

/// Min / max / range summary of one angle over a rep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AngleRange {
    pub min: f32,
    pub max: f32,
    pub range: f32,
}

/// Absolute left-minus-right angle difference (`|L - R|`) at the rep peak, in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeakLeftRightDiff {
    pub knee_deg: Option<f32>,
    pub hip_deg: Option<f32>,
    pub shoulder_deg: Option<f32>,
    pub elbow_deg: Option<f32>,
}

/// Smoothness measurements of the smoothed primary signal inside a rep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RepSmoothness {
    /// Number of direction reversals of the smoothed primary signal inside the rep
    /// (`1` for a clean single V/Λ cycle, higher when the movement wobbles).
    pub direction_reversals: u32,
    /// Dimensionless mean absolute jerk: `mean(|d³angle/dt³|) * duration_s³ / amplitude_deg`.
    pub normalized_mean_abs_jerk: f32,
}

/// Per-rep measurable metrics (`code measures`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepMetrics {
    pub duration_ms: u64,
    /// Time from rep start to peak (lowering time for dips, lift time for rises).
    pub descent_ms: u64,
    /// Time from peak to rep end (return time).
    pub ascent_ms: u64,
    /// Keyed by `DisplayAngles` serde field names; only angles present in the rep appear.
    pub per_angle: BTreeMap<String, AngleRange>,
    pub left_right_diff_deg: PeakLeftRightDiff,
    pub smoothness: RepSmoothness,
    /// Fraction of rep frames where any core body joint is missing or below `min_keypoint_score`.
    pub low_confidence_fraction: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimaryKind {
    KneeMean,
    HipMean,
    BirdDogExtension,
}

impl PrimaryKind {
    fn for_exercise(exercise: ExerciseId) -> Self {
        match exercise {
            ExerciseId::Squat => Self::KneeMean,
            ExerciseId::GluteBridge => Self::HipMean,
            ExerciseId::BirdDog => Self::BirdDogExtension,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            SIGNAL_MEAN_KNEE => Some(Self::KneeMean),
            SIGNAL_MEAN_HIP => Some(Self::HipMean),
            SIGNAL_BIRD_DOG_EXTENSION => Some(Self::BirdDogExtension),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::KneeMean => SIGNAL_MEAN_KNEE,
            Self::HipMean => SIGNAL_MEAN_HIP,
            Self::BirdDogExtension => SIGNAL_BIRD_DOG_EXTENSION,
        }
    }

    /// `+1` when larger angle = higher effort (rises), `-1` when smaller = effort (dips).
    fn polarity(self) -> f32 {
        match self {
            Self::KneeMean => -1.0,
            Self::HipMean | Self::BirdDogExtension => 1.0,
        }
    }

    fn raw_value(self, a: &DisplayAngles) -> Option<f32> {
        match self {
            Self::KneeMean => average_available(a.left_knee_deg, a.right_knee_deg),
            Self::HipMean => average_available(a.left_hip_deg, a.right_hip_deg),
            Self::BirdDogExtension => {
                // Matches `baseline.rs` `eval_bird_dog`: average of max shoulder and max hip.
                let max_sh = max_available(a.left_shoulder_deg, a.right_shoulder_deg);
                let max_hip = max_available(a.left_hip_deg, a.right_hip_deg);
                average_available(max_sh, max_hip)
            }
        }
    }
}

/// Finds all valid repetitions in a dot table using smoothed primary angles and hysteresis.
pub fn find_reps(table: &DotTable, exercise: ExerciseId, cfg: &RepFinderConfig) -> Vec<RepSegment> {
    let kind = PrimaryKind::for_exercise(exercise);
    let Some(curve) = build_primary_curve(&table.frames, table.header.skeleton_id, kind, cfg) else {
        return Vec::new();
    };
    let n = curve.values.len();
    if n < 3 {
        return Vec::new();
    }

    let ts: Vec<u64> = curve
        .frame_pos
        .iter()
        .map(|&i| table.frames[i].timestamp_ms)
        .collect();
    let effort: Vec<f32> = curve.values.iter().map(|v| kind.polarity() * v).collect();
    let h = if cfg.hysteresis_deg.is_finite() {
        cfg.hysteresis_deg.max(0.5)
    } else {
        10.0
    };

    enum SegState {
        Rest { min_val: f32, quiet_k: usize },
        Rising { start_k: usize, base_effort: f32, peak_k: usize, peak_val: f32 },
        Falling {
            start_k: usize,
            base_effort: f32,
            peak_k: usize,
            peak_val: f32,
            valley_k: usize,
            valley_val: f32,
        },
    }

    let quiet_band = 0.5 * h;
    let mut segments = Vec::new();
    let mut state = SegState::Rest {
        min_val: effort[0],
        quiet_k: 0,
    };

    for (k, &ek) in effort.iter().enumerate().take(n).skip(1) {
        let prev = std::mem::replace(
            &mut state,
            SegState::Rest {
                min_val: ek,
                quiet_k: k,
            },
        );
        state = match prev {
            SegState::Rest { min_val, quiet_k } => {
                let mv = if ek < min_val { ek } else { min_val };
                let qk = if ek <= mv + quiet_band { k } else { quiet_k };
                if ek - mv >= h {
                    SegState::Rising {
                        start_k: qk,
                        base_effort: mv,
                        peak_k: k,
                        peak_val: ek,
                    }
                } else {
                    SegState::Rest { min_val: mv, quiet_k: qk }
                }
            }
            SegState::Rising {
                start_k,
                base_effort,
                peak_k,
                peak_val,
            } => {
                let (pk, pv) = if ek > peak_val { (k, ek) } else { (peak_k, peak_val) };
                if ek <= pv - h {
                    SegState::Falling {
                        start_k,
                        base_effort,
                        peak_k: pk,
                        peak_val: pv,
                        valley_k: k,
                        valley_val: ek,
                    }
                } else {
                    SegState::Rising {
                        start_k,
                        base_effort,
                        peak_k: pk,
                        peak_val: pv,
                    }
                }
            }
            SegState::Falling {
                start_k,
                base_effort,
                peak_k,
                peak_val,
                valley_k,
                valley_val,
            } => {
                let (vk, vv) = if ek < valley_val {
                    (k, ek)
                } else {
                    (valley_k, valley_val)
                };
                if ek <= base_effort + h {
                    push_candidate(
                        kind, start_k, peak_k, k, &ts, &curve.values, &curve.frame_pos, &table.frames,
                        cfg, &mut segments,
                    );
                    SegState::Rest {
                        min_val: ek,
                        quiet_k: k,
                    }
                } else if ek >= vv + h && vk > peak_k {
                    push_candidate(
                        kind, start_k, peak_k, vk, &ts, &curve.values, &curve.frame_pos,
                        &table.frames, cfg, &mut segments,
                    );
                    SegState::Rising {
                        start_k: vk,
                        base_effort: vv,
                        peak_k: k,
                        peak_val: ek,
                    }
                } else {
                    SegState::Falling {
                        start_k,
                        base_effort,
                        peak_k,
                        peak_val,
                        valley_k: vk,
                        valley_val: vv,
                    }
                }
            }
        };
    }

    segments
}

#[allow(clippy::too_many_arguments)]
fn push_candidate(
    kind: PrimaryKind,
    start_k: usize,
    peak_k: usize,
    end_k: usize,
    ts: &[u64],
    values: &[f32],
    frame_pos: &[usize],
    frames: &[DotTableFrame],
    cfg: &RepFinderConfig,
    out: &mut Vec<RepSegment>,
) {
    if !(start_k < peak_k && peak_k < end_k && end_k < values.len()) {
        return;
    }
    let mut pmin = f32::INFINITY;
    let mut pmax = f32::NEG_INFINITY;
    for &v in &values[start_k..=end_k] {
        if v < pmin {
            pmin = v;
        }
        if v > pmax {
            pmax = v;
        }
    }
    let amp = pmax - pmin;
    let dur_ms = ts[end_k].saturating_sub(ts[start_k]);
    let min_amp = if cfg.min_amplitude_deg.is_finite() {
        cfg.min_amplitude_deg.max(0.0)
    } else {
        20.0
    };
    if dur_ms < cfg.min_rep_duration_ms || !amp.is_finite() || amp < min_amp {
        return;
    }

    out.push(RepSegment {
        index: out.len(),
        start_ms: ts[start_k],
        peak_ms: ts[peak_k],
        end_ms: ts[end_k],
        start_frame: frames[frame_pos[start_k]].frame_index,
        peak_frame: frames[frame_pos[peak_k]].frame_index,
        end_frame: frames[frame_pos[end_k]].frame_index,
        primary_signal: kind.name().to_string(),
        primary_min_deg: pmin,
        primary_max_deg: pmax,
    });
}

/// Picks `n` keyframes (clamped to `5..=12`, default callers pass [`DEFAULT_KEYFRAMES`]):
/// start, amplitude-halfway to peak, peak, amplitude-halfway back, end, then pads
/// with evenly spaced extra frames. Output is sorted by `(timestamp_ms, frame_index)`.
pub fn pick_keyframes(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    cfg: &RepFinderConfig,
    n: usize,
) -> Vec<Keyframe> {
    if frames.is_empty() {
        return Vec::new();
    }
    let n_target = n.clamp(MIN_KEYFRAMES, MAX_KEYFRAMES);
    let kind = PrimaryKind::from_name(&segment.primary_signal).unwrap_or(PrimaryKind::KneeMean);
    let smoothed_by_pos = smoothed_lookup(frames, skeleton, kind, cfg);

    let ts_of = |pos: usize| frames[pos].timestamp_ms;
    let mut pool: Vec<usize> = (0..frames.len())
        .filter(|&i| ts_of(i) >= segment.start_ms && ts_of(i) <= segment.end_ms)
        .collect();
    if pool.is_empty() {
        pool = (0..frames.len()).collect();
    }
    pool.sort_by_key(|&i| (ts_of(i), frames[i].frame_index));

    let p_start = pool_pos_for(&pool, frames, segment.start_frame, segment.start_ms);
    let p_end = pool_pos_for(&pool, frames, segment.end_frame, segment.end_ms).max(p_start);
    let a_peak = pool_pos_for(&pool, frames, segment.peak_frame, segment.peak_ms).clamp(p_start, p_end);

    let sv = |k: usize| -> f32 {
        let pos = pool[k];
        smoothed_by_pos[pos].unwrap_or(k as f32)
    };

    // Halfway by signal amplitude (not time) between start and peak.
    let descent_lo = p_start;
    let descent_hi = if p_start < a_peak { a_peak } else { p_start + 1 };
    let descent_hi = descent_hi.min(pool.len());
    let a_descent_mid = if descent_lo < descent_hi {
        let target = (sv(p_start) + sv(a_peak)) * 0.5;
        argmin_abs_diff(sv, target, descent_lo, descent_hi)
    } else {
        p_start
    };

    // Halfway by signal amplitude between peak and end.
    let ascent_lo = (a_peak + 1).min(pool.len());
    let ascent_hi = pool.len();
    let a_ascent_mid = if ascent_lo < ascent_hi {
        let target = (sv(a_peak) + sv(p_end)) * 0.5;
        argmin_abs_diff(sv, target, ascent_lo, ascent_hi)
    } else {
        p_end
    };

    let mut chosen: BTreeSet<usize> = [p_start, a_descent_mid, a_peak, a_ascent_mid, p_end]
        .into_iter()
        .collect();

    // Pad with evenly spaced extra frames (split the largest remaining time gaps).
    while chosen.len() < n_target && chosen.len() < pool.len() {
        let sorted: Vec<usize> = chosen.iter().copied().collect();
        let mut best_pair: Option<(u64, usize, usize, usize)> = None; // (tgap, ngap, a, b)
        for w in sorted.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a + 1 {
                continue;
            }
            let tgap = ts_of(pool[b]).saturating_sub(ts_of(pool[a]));
            let better = match best_pair {
                None => true,
                Some((bt, bn, _, _)) => (tgap, b - a) > (bt, bn),
            };
            if better {
                best_pair = Some((tgap, b - a, a, b));
            }
        }
        let Some((_, _, a, b)) = best_pair else {
            break;
        };
        let target_t = (ts_of(pool[a]) as f64 + ts_of(pool[b]) as f64) * 0.5;
        let mut best_m: Option<(f64, usize)> = None;
        for (m, &pos) in pool.iter().enumerate().take(b).skip(a + 1) {
            if chosen.contains(&m) {
                continue;
            }
            let dist = (ts_of(pos) as f64 - target_t).abs();
            let better = match best_m {
                None => true,
                Some((bd, bm)) => dist < bd || (dist == bd && m < bm),
            };
            if better {
                best_m = Some((dist, m));
            }
        }
        match best_m {
            Some((_, m)) => {
                chosen.insert(m);
            }
            None => break,
        }
    }

    let mut out: Vec<Keyframe> = chosen
        .iter()
        .map(|&k| {
            let phase = if k == p_start {
                KeyframePhase::Start
            } else if k == p_end {
                KeyframePhase::End
            } else if k == a_peak {
                KeyframePhase::Peak
            } else if k == a_descent_mid {
                KeyframePhase::DescentMid
            } else if k == a_ascent_mid {
                KeyframePhase::AscentMid
            } else if k < a_peak {
                KeyframePhase::Descent
            } else {
                KeyframePhase::Ascent
            };
            Keyframe {
                frame_index: frames[pool[k]].frame_index,
                timestamp_ms: frames[pool[k]].timestamp_ms,
                phase,
            }
        })
        .collect();

    // Degenerate micro-rep fallback: if the rep has fewer distinct frames than n_target,
    // repeat evenly spaced frames so the caller still receives exactly n_target entries.
    if out.len() < n_target && !pool.is_empty() {
        let missing = n_target - out.len();
        for j in 0..missing {
            let k = (j * pool.len()) / missing;
            let pos = pool[k];
            out.push(Keyframe {
                frame_index: frames[pos].frame_index,
                timestamp_ms: frames[pos].timestamp_ms,
                phase: if k < a_peak {
                    KeyframePhase::Descent
                } else {
                    KeyframePhase::Ascent
                },
            });
        }
        out.sort_by_key(|kf| (kf.timestamp_ms, kf.frame_index));
    }

    out
}

fn argmin_abs_diff(
    sv: impl Fn(usize) -> f32,
    target: f32,
    lo: usize,
    hi: usize,
) -> usize {
    let mut best_k = lo;
    let mut best_d = (sv(lo) - target).abs();
    for k in (lo + 1)..hi {
        let d = (sv(k) - target).abs();
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    best_k
}

fn pool_pos_for(
    pool: &[usize],
    frames: &[DotTableFrame],
    frame_index: u64,
    ts_ms: u64,
) -> usize {
    for (k, &pos) in pool.iter().enumerate() {
        if frames[pos].frame_index == frame_index {
            return k;
        }
    }
    let mut best_k = 0usize;
    let mut best_dt = ts_ms.abs_diff(frames[pool[0]].timestamp_ms);
    for (k, &pos) in pool.iter().enumerate().skip(1) {
        let dt = ts_ms.abs_diff(frames[pos].timestamp_ms);
        if dt < best_dt {
            best_dt = dt;
            best_k = k;
        }
    }
    best_k
}

/// Computes deterministic per-rep metrics from dot-table frames.
pub fn compute_rep_metrics(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    cfg: &RepFinderConfig,
) -> RepMetrics {
    let mut rep_positions: Vec<usize> = (0..frames.len())
        .filter(|&i| {
            frames[i].timestamp_ms >= segment.start_ms && frames[i].timestamp_ms <= segment.end_ms
        })
        .collect();
    rep_positions.sort_by_key(|&i| (frames[i].timestamp_ms, frames[i].frame_index));

    let duration_ms = segment.end_ms.saturating_sub(segment.start_ms);
    let descent_ms = segment.peak_ms.saturating_sub(segment.start_ms).min(duration_ms);
    let ascent_ms = segment.end_ms.saturating_sub(segment.peak_ms).min(duration_ms);

    let mut mins: BTreeMap<&'static str, f32> = BTreeMap::new();
    let mut maxs: BTreeMap<&'static str, f32> = BTreeMap::new();
    for &pos in &rep_positions {
        let a = compute_display_angles(&frames[pos].keypoints, skeleton, cfg.min_keypoint_score);
        for (name, val) in angle_fields(&a) {
            if let Some(v) = val.filter(|v| v.is_finite()) {
                mins.entry(name)
                    .and_modify(|m| {
                        if v < *m {
                            *m = v;
                        }
                    })
                    .or_insert(v);
                maxs.entry(name)
                    .and_modify(|m| {
                        if v > *m {
                            *m = v;
                        }
                    })
                    .or_insert(v);
            }
        }
    }
    let mut per_angle = BTreeMap::new();
    for (name, &min) in &mins {
        if let Some(&max) = maxs.get(name) {
            per_angle.insert(
                (*name).to_string(),
                AngleRange {
                    min,
                    max,
                    range: (max - min).max(0.0),
                },
            );
        }
    }

    let left_right_diff_deg = peak_left_right_diff(segment, frames, skeleton, cfg.min_keypoint_score);

    // Smoothness on the smoothed primary signal inside the rep.
    let kind = PrimaryKind::from_name(&segment.primary_signal).unwrap_or(PrimaryKind::KneeMean);
    let smoothed_by_pos = smoothed_lookup(frames, skeleton, kind, cfg);
    let s: Vec<f32> = rep_positions
        .iter()
        .map(|&pos| smoothed_by_pos[pos].unwrap_or(0.0))
        .collect();
    let t: Vec<f64> = rep_positions
        .iter()
        .map(|&pos| frames[pos].timestamp_ms as f64 / 1000.0)
        .collect();
    let smoothness = compute_smoothness(&s, &t, duration_ms);

    // Low-confidence fraction: any core joint below min score or missing.
    let core = skeleton.core_body_indices();
    let mut low_count = 0usize;
    for &pos in &rep_positions {
        let kps = &frames[pos].keypoints;
        let any_low = core.iter().any(|&j| match kps.get(j) {
            Some(kp) => !kp.is_finite() || kp.score < cfg.min_keypoint_score,
            None => true,
        });
        if any_low {
            low_count += 1;
        }
    }
    let low_confidence_fraction = if rep_positions.is_empty() {
        0.0
    } else {
        low_count as f32 / rep_positions.len() as f32
    };

    RepMetrics {
        duration_ms,
        descent_ms,
        ascent_ms,
        per_angle,
        left_right_diff_deg,
        smoothness,
        low_confidence_fraction,
    }
}

fn angle_fields(a: &DisplayAngles) -> [(&'static str, Option<f32>); 9] {
    [
        ("left_knee_deg", a.left_knee_deg),
        ("right_knee_deg", a.right_knee_deg),
        ("left_hip_deg", a.left_hip_deg),
        ("right_hip_deg", a.right_hip_deg),
        ("left_shoulder_deg", a.left_shoulder_deg),
        ("right_shoulder_deg", a.right_shoulder_deg),
        ("left_elbow_deg", a.left_elbow_deg),
        ("right_elbow_deg", a.right_elbow_deg),
        ("torso_tilt_deg", a.torso_tilt_deg),
    ]
}

fn peak_left_right_diff(
    segment: &RepSegment,
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    min_score: f32,
) -> PeakLeftRightDiff {
    let none_diff = PeakLeftRightDiff {
        knee_deg: None,
        hip_deg: None,
        shoulder_deg: None,
        elbow_deg: None,
    };
    if frames.is_empty() {
        return none_diff;
    }
    let mut best_pos = 0usize;
    let mut best_score = (true, u64::MAX, u64::MAX);
    for (pos, f) in frames.iter().enumerate() {
        let exact = f.frame_index == segment.peak_frame;
        let dt = f.timestamp_ms.abs_diff(segment.peak_ms);
        let score = (!exact, dt, pos as u64);
        if score < best_score {
            best_score = score;
            best_pos = pos;
        }
    }
    let a = compute_display_angles(&frames[best_pos].keypoints, skeleton, min_score);
    let diff = |l: Option<f32>, r: Option<f32>| match (l, r) {
        (Some(x), Some(y)) => Some((x - y).abs()),
        _ => None,
    };
    PeakLeftRightDiff {
        knee_deg: diff(a.left_knee_deg, a.right_knee_deg),
        hip_deg: diff(a.left_hip_deg, a.right_hip_deg),
        shoulder_deg: diff(a.left_shoulder_deg, a.right_shoulder_deg),
        elbow_deg: diff(a.left_elbow_deg, a.right_elbow_deg),
    }
}

fn compute_smoothness(s: &[f32], t: &[f64], duration_ms: u64) -> RepSmoothness {
    const REVERSAL_EPS_DEG: f32 = 1e-2;
    let mut reversals: u32 = 0;
    let mut prev_sign: i32 = 0;
    for w in s.windows(2) {
        let d = w[1] - w[0];
        if !d.is_finite() || d.abs() <= REVERSAL_EPS_DEG {
            continue;
        }
        let sgn = if d > 0.0 { 1 } else { -1 };
        if prev_sign != 0 && sgn != prev_sign {
            reversals = reversals.saturating_add(1);
        }
        prev_sign = sgn;
    }

    let mut norm_jerk = 0.0f32;
    let duration_s = duration_ms as f64 / 1000.0;
    if s.len() >= 4 && duration_s > 1e-3 {
        // Non-uniform first differences -> velocities at midpoints.
        let mut v = Vec::with_capacity(s.len() - 1);
        let mut tv = Vec::with_capacity(s.len() - 1);
        for j in 0..s.len() - 1 {
            let dt = (t[j + 1] - t[j]).max(1e-4);
            v.push((s[j + 1] as f64 - s[j] as f64) / dt);
            tv.push((t[j] + t[j + 1]) * 0.5);
        }
        let mut a = Vec::with_capacity(v.len().saturating_sub(1));
        let mut ta = Vec::with_capacity(v.len().saturating_sub(1));
        for j in 0..v.len().saturating_sub(1) {
            let dt = (tv[j + 1] - tv[j]).max(1e-4);
            a.push((v[j + 1] - v[j]) / dt);
            ta.push((tv[j] + tv[j + 1]) * 0.5);
        }
        let mut jerk_sum = 0.0f64;
        let mut jerk_count = 0usize;
        for j in 0..a.len().saturating_sub(1) {
            let dt = (ta[j + 1] - ta[j]).max(1e-4);
            let jrk = (a[j + 1] - a[j]) / dt;
            if jrk.is_finite() {
                jerk_sum += jrk.abs();
                jerk_count += 1;
            }
        }
        if jerk_count > 0 {
            let mean_abs_jerk = jerk_sum / jerk_count as f64;
            let s_min = s.iter().copied().fold(f32::INFINITY, f32::min);
            let s_max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let amp = ((s_max - s_min) as f64).max(1.0);
            let candidate = mean_abs_jerk * duration_s.powi(3) / amp;
            if candidate.is_finite() {
                norm_jerk = candidate as f32;
            }
        }
    }

    RepSmoothness {
        direction_reversals: reversals,
        normalized_mean_abs_jerk: norm_jerk,
    }
}

struct PrimaryCurve {
    frame_pos: Vec<usize>,
    values: Vec<f32>,
}

fn smoothed_lookup(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    kind: PrimaryKind,
    cfg: &RepFinderConfig,
) -> Vec<Option<f32>> {
    let mut out = vec![None; frames.len()];
    if let Some(curve) = build_primary_curve(frames, skeleton, kind, cfg) {
        for (k, &pos) in curve.frame_pos.iter().enumerate() {
            out[pos] = Some(curve.values[k]);
        }
    }
    out
}

fn build_primary_curve(
    frames: &[DotTableFrame],
    skeleton: SkeletonId,
    kind: PrimaryKind,
    cfg: &RepFinderConfig,
) -> Option<PrimaryCurve> {
    if frames.is_empty() {
        return None;
    }
    let mut frame_pos: Vec<usize> = (0..frames.len()).collect();
    frame_pos.sort_by_key(|&i| (frames[i].timestamp_ms, frames[i].frame_index));
    let ts: Vec<u64> = frame_pos.iter().map(|&i| frames[i].timestamp_ms).collect();

    let raw: Vec<Option<f32>> = frame_pos
        .iter()
        .map(|&i| {
            let a = compute_display_angles(&frames[i].keypoints, skeleton, cfg.min_keypoint_score);
            kind.raw_value(&a).filter(|v| v.is_finite())
        })
        .collect();

    let filled = fill_missing(&raw, &ts)?;
    let values = moving_median(&filled, cfg.smoothing_window.max(1));
    Some(PrimaryCurve { frame_pos, values })
}

fn fill_missing(raw: &[Option<f32>], ts: &[u64]) -> Option<Vec<f32>> {
    let valid: Vec<(usize, f32)> = raw
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|val| (i, val)))
        .collect();
    if valid.is_empty() {
        return None;
    }
    let (first_k, first_v) = valid[0];
    let (last_k, last_v) = valid[valid.len() - 1];
    let mut out = vec![0.0f32; raw.len()];
    for i in 0..raw.len() {
        if let Some(v) = raw[i] {
            out[i] = v;
            continue;
        }
        if i < first_k {
            out[i] = first_v;
            continue;
        }
        if i > last_k {
            out[i] = last_v;
            continue;
        }
        // Find bracketing valid points around i.
        let mut lo = 0usize;
        let mut hi = valid.len() - 1;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if valid[mid].0 <= i {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let (k0, v0) = valid[lo];
        let (k1, v1) = valid[(lo + 1).min(valid.len() - 1)];
        let t0 = ts[k0] as f64;
        let t1 = ts[k1] as f64;
        let ti = ts[i] as f64;
        let alpha = if (t1 - t0).abs() < 1e-9 {
            0.0
        } else {
            ((ti - t0) / (t1 - t0)).clamp(0.0, 1.0)
        };
        out[i] = (v0 as f64 * (1.0 - alpha) + v1 as f64 * alpha) as f32;
    }
    Some(out)
}

fn moving_median(values: &[f32], window: usize) -> Vec<f32> {
    let n = values.len();
    let half_l = window / 2;
    let half_r = window.saturating_sub(1) / 2;
    let mut out = Vec::with_capacity(n);
    let mut buf: Vec<f32> = Vec::with_capacity(window.min(n).max(1));
    for i in 0..n {
        let lo = i.saturating_sub(half_l);
        let hi = (i + half_r).min(n - 1);
        buf.clear();
        buf.extend_from_slice(&values[lo..=hi]);
        buf.sort_by(f32::total_cmp);
        let mid = buf.len() / 2;
        let med = if buf.len() % 2 == 1 {
            buf[mid]
        } else {
            (buf[mid - 1] + buf[mid]) * 0.5
        };
        out.push(med);
    }
    out
}

fn average_available(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some((x + y) * 0.5),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn max_available(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::types::{BoundingBox, CoordinateSpace, DotTableHeader, Keypoint};

    use super::*;

    pub fn dot_table_from_frames(frames: Vec<DotTableFrame>, skeleton: SkeletonId, fps: f32) -> DotTable {
        DotTable {
            header: DotTableHeader {
                video_id: "test_video".to_string(),
                person_id: "person_test".to_string(),
                source_fps: fps,
                width: 640,
                height: 720,
                duration_ms: frames.last().map(|f| f.timestamp_ms).unwrap_or(0),
                skeleton_id: skeleton,
                joint_names: skeleton.joint_names().iter().map(|s| s.to_string()).collect(),
                coordinate_space: CoordinateSpace::Pixels,
                pose_model_id: "fixture_pose".to_string(),
                pose_model_version: "1.0.0".to_string(),
                pose_model_sha256: "0".repeat(64),
                detector_model_id: None,
                detector_model_sha256: None,
            },
            frames,
        }
    }

    /// Side-view leg with exact interior knee angle `theta_deg` at the knee.
    /// Ankle fixed at `(ax, ay)`; hip shifts back by `shift` px; knee bends toward `+x`.
    pub fn leg_points(ax: f32, ay: f32, theta_deg: f32, shift: f32, lt: f32, ls: f32) -> ([f32; 2], [f32; 2]) {
        let th = theta_deg.to_radians();
        let d2 = lt * lt + ls * ls - 2.0 * lt * ls * th.cos();
        let d = d2.sqrt();
        let sh = shift.clamp(-0.85 * d, 0.85 * d);
        let hy = ay - (d * d - sh * sh).max(1.0).sqrt();
        let hx = ax - sh;
        // Circle-circle intersection: |K - H| = lt, |K - A| = ls.
        let dx = ax - hx;
        let dy = ay - hy;
        let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
        let a = (lt * lt - ls * ls + dist * dist) / (2.0 * dist);
        let h = (lt * lt - a * a).max(0.0).sqrt();
        let mx = hx + a * dx / dist;
        let my = hy + a * dy / dist;
        // Perpendicular pointing toward +x (forward for a squat knee).
        let px = dy / dist;
        let py = -dx / dist;
        ( [hx, hy], [mx + h * px, my + h * py] )
    }

    pub fn squat_frame(
        idx: u64,
        ts_ms: u64,
        theta_l: f32,
        theta_r: f32,
        skeleton: SkeletonId,
    ) -> DotTableFrame {
        let ay = 600.0;
        let (hl, kl) = leg_points(300.0, ay, theta_l, 20.0, 120.0, 115.0);
        let (hr, kr) = leg_points(350.0, ay, theta_r, 24.0, 120.0, 115.0);
        let theta_mean = (theta_l + theta_r) * 0.5;
        let tilt = (8.0 + 0.35 * (170.0 - theta_mean)).to_radians();
        let torso = 130.0;
        let (tdx, tdy) = (torso * tilt.sin(), -torso * tilt.cos());
        let sl = [hl[0] + tdx, hl[1] + tdy];
        let sr = [hr[0] + tdx, hr[1] + tdy];
        let mx = (sl[0] + sr[0]) * 0.5;
        let my = (sl[1] + sr[1]) * 0.5;
        let nose = [mx + 20.0 * tilt.sin(), my - 32.0 * tilt.cos()];

        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.98); skeleton.num_joints()];
        let mut put = |x: f32, y: f32, j: usize| kps[j] = Keypoint::new(x, y, 0.98);
        put(nose[0], nose[1], 0);
        put(nose[0] + 6.0, nose[1] - 5.0, 1);
        put(nose[0] - 6.0, nose[1] - 5.0, 2);
        put(nose[0] + 11.0, nose[1] + 2.0, 3);
        put(nose[0] - 11.0, nose[1] + 2.0, 4);
        put(sl[0], sl[1], 5);
        put(sr[0], sr[1], 6);
        put(sl[0] + 26.0, sl[1] + 52.0, 7);
        put(sr[0] + 24.0, sr[1] + 52.0, 8);
        put(sl[0] + 56.0, sl[1] + 88.0, 9);
        put(sr[0] + 54.0, sr[1] + 88.0, 10);
        put(hl[0], hl[1], 11);
        put(hr[0], hr[1], 12);
        put(kl[0], kl[1], 13);
        put(kr[0], kr[1], 14);
        put(300.0, ay, 15);
        put(350.0, ay, 16);

        if skeleton == SkeletonId::Halpe26 {
            put(nose[0] - 4.0, nose[1] - 24.0, 17);
            put(mx, my - 4.0, 18);
            put((hl[0] + hr[0]) * 0.5, (hl[1] + hr[1]) * 0.5, 19);
            for j in 20..26 {
                put(300.0 + (j as f32 - 22.0) * 6.0, ay + 12.0, j);
            }
        }

        let (mut x1, mut y1, mut x2, mut y2) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for kp in &kps {
            x1 = x1.min(kp.x);
            y1 = y1.min(kp.y);
            x2 = x2.max(kp.x);
            y2 = y2.max(kp.y);
        }
        DotTableFrame {
            frame_index: idx,
            timestamp_ms: ts_ms,
            person_bbox: Some(BoundingBox::new(x1 - 15.0, y1 - 15.0, x2 + 15.0, y2 + 15.0, 0.98)),
            keypoints: kps,
        }
    }

    pub fn squat_dips_table(
        n_frames: usize,
        period_ms: u64,
        peak_ms_offset: u64,
        theta_top: f32,
        theta_bottom: f32,
    ) -> DotTable {
        let skeleton = SkeletonId::Coco17;
        let mut frames = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            let ts = (i as u64 * 1000) / 30;
            let shifted = ts + period_ms - (peak_ms_offset % period_ms);
            let phase = ((shifted % period_ms) as f32 / period_ms as f32) * std::f32::consts::TAU;
            // Cosine is 1 at phase 0 -> deepest at shifted == 0 (ts == peak_ms_offset).
            let half_amp = (theta_top - theta_bottom) * 0.5;
            let mid = (theta_top + theta_bottom) * 0.5;
            let theta_mean = mid - half_amp * phase.cos();
            let depth = (theta_top - theta_mean) / (theta_top - theta_bottom);
            let theta_l = theta_mean - 3.0 * depth;
            let theta_r = theta_mean + 2.0 * depth;
            frames.push(squat_frame(i as u64, ts, theta_l, theta_r, skeleton));
        }
        dot_table_from_frames(frames, skeleton, 30.0)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::types::{BoundingBox, Keypoint};

    #[test]
    fn static_pose_yields_zero_reps() {
        let mut frames = Vec::new();
        for i in 0..150u64 {
            frames.push(squat_frame(i, i * 33, 172.0, 172.0, SkeletonId::Coco17));
        }
        let table = dot_table_from_frames(frames, SkeletonId::Coco17, 30.0);
        assert!(table.validate().is_ok());
        let reps = find_reps(&table, ExerciseId::Squat, &RepFinderConfig::default());
        assert!(reps.is_empty(), "static pose must have 0 reps, got {reps:?}");
    }

    #[test]
    fn short_noise_dips_rejected() {
        let mut frames = Vec::new();
        for i in 0..180u64 {
            let ts = (i * 1000) / 30;
            let ms_in_sec = ts % 1000;
            // 90 ms brief 50 deg dips in the first 3 seconds -> shorter than min_rep_duration_ms.
            let theta = if ts < 3000 && (500..590).contains(&ms_in_sec) {
                120.0
            } else if (4000..5000).contains(&ts) {
                // Slow shallow 10 deg dip -> smaller than min_amplitude_deg and hysteresis.
                168.0 - 10.0 * (((ts - 4000) as f32 / 1000.0) * std::f32::consts::PI).sin()
            } else {
                172.0
            };
            frames.push(squat_frame(i, ts, theta, theta, SkeletonId::Coco17));
        }
        let table = dot_table_from_frames(frames, SkeletonId::Coco17, 30.0);
        let reps = find_reps(&table, ExerciseId::Squat, &RepFinderConfig::default());
        assert!(reps.is_empty(), "noise dips should be rejected, got {reps:?}");
    }

    #[test]
    fn three_cosine_dips_detected_with_keyframes_and_metrics() {
        let table = squat_dips_table(270, 3000, 1500, 172.0, 92.0);
        assert!(table.validate().is_ok());
        let cfg = RepFinderConfig::default();
        let reps = find_reps(&table, ExerciseId::Squat, &cfg);
        assert_eq!(reps.len(), 3, "expected 3 squat reps, got {reps:#?}");
        for (idx, r) in reps.iter().enumerate() {
            assert_eq!(r.index, idx);
            assert_eq!(r.primary_signal, SIGNAL_MEAN_KNEE);
            assert!(r.start_ms < r.peak_ms && r.peak_ms < r.end_ms);
            assert!((r.peak_ms as i64 - (1500 + idx as i64 * 3000)).abs() <= 150, "peak_ms={}", r.peak_ms);
            assert!(r.primary_max_deg - r.primary_min_deg >= 50.0);

            let kf9 = pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 9);
            assert_eq!(kf9.len(), 9);
            for w in kf9.windows(2) {
                assert!(w[0].timestamp_ms <= w[1].timestamp_ms);
            }
            for ph in [
                KeyframePhase::Start,
                KeyframePhase::DescentMid,
                KeyframePhase::Peak,
                KeyframePhase::AscentMid,
                KeyframePhase::End,
            ] {
                assert_eq!(kf9.iter().filter(|k| k.phase == ph).count(), 1, "missing phase {ph:?} in {kf9:?}");
            }
            assert_eq!(kf9.first().unwrap().phase, KeyframePhase::Start);
            assert_eq!(kf9.last().unwrap().phase, KeyframePhase::End);

            let kf5 = pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 5);
            let phases5: Vec<KeyframePhase> = kf5.iter().map(|k| k.phase).collect();
            assert_eq!(
                phases5,
                vec![
                    KeyframePhase::Start,
                    KeyframePhase::DescentMid,
                    KeyframePhase::Peak,
                    KeyframePhase::AscentMid,
                    KeyframePhase::End
                ]
            );
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 12).len(), 12);
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 2).len(), 5);
            assert_eq!(pick_keyframes(r, &table.frames, table.header.skeleton_id, &cfg, 99).len(), 12);

            let m = compute_rep_metrics(r, &table.frames, table.header.skeleton_id, &cfg);
            assert_eq!(m.duration_ms, r.end_ms - r.start_ms);
            assert_eq!(m.descent_ms + m.ascent_ms, m.duration_ms);
            let knee_range = m.per_angle.get("left_knee_deg").expect("left knee stats");
            assert!(knee_range.range > 50.0);
            assert!(m.per_angle.contains_key("torso_tilt_deg"));
            let lr_knee = m.left_right_diff_deg.knee_deg.expect("knee L/R diff");
            assert!(lr_knee > 2.0 && lr_knee < 12.0, "lr knee diff = {lr_knee}");
            assert_eq!(m.low_confidence_fraction, 0.0);
            assert!(m.smoothness.normalized_mean_abs_jerk.is_finite() && m.smoothness.normalized_mean_abs_jerk > 0.0);
            assert_eq!(m.smoothness.direction_reversals, 1, "clean cosine rep should reverse once: {m:?}");
        }

        // Inject low confidence on core joints in ~half the frames of rep 0.
        let mut noisy = table.clone();
        let r0 = &reps[0];
        for f in &mut noisy.frames {
            if f.timestamp_ms >= r0.start_ms && f.timestamp_ms <= r0.end_ms && f.frame_index % 2 == 0 {
                f.keypoints[13].score = 0.05;
            }
        }
        let m_noisy = compute_rep_metrics(r0, &noisy.frames, noisy.header.skeleton_id, &cfg);
        assert!((0.3..0.7).contains(&m_noisy.low_confidence_fraction), "low_conf={}", m_noisy.low_confidence_fraction);
    }

    #[test]
    fn glute_bridge_rises_detected() {
        // Lying side-view: shoulder near mat, knee raised, hip lifts from mat up toward S-K line.
        let skeleton = SkeletonId::Coco17;
        let make_bridge_frame = |idx: u64, ts_ms: u64, lift: f32| -> DotTableFrame {
            let mut kps = vec![Keypoint::new(0.0, 0.0, 0.97); skeleton.num_joints()];
            let lt: f32 = 120.0;
            let ky: f32 = 350.0;
            let hx_bot_y = 445.0;
            let make_side = |kx: f32, sx: f32, sy: f32| -> ([f32; 2], [f32; 2], [f32; 2]) {
                let h_bot = [
                    kx - (lt * lt - (hx_bot_y - ky) * (hx_bot_y - ky)).sqrt(),
                    hx_bot_y,
                ];
                // Top hip along line S->K at distance lt from K, with tiny offset so angle ~173 deg.
                let ux = (kx - sx).hypot(350.0 - sy);
                let dirx = (kx - sx) / ux;
                let diry = (ky - sy) / ux;
                let perp = (-diry * 5.0, dirx * 5.0);
                let h_top = [kx - dirx * lt + perp.0, ky - diry * lt + perp.1];
                let hx = h_bot[0] + (h_top[0] - h_bot[0]) * lift;
                let hy = h_bot[1] + (h_top[1] - h_bot[1]) * lift - 8.0 * (std::f32::consts::PI * lift).sin();
                ([hx, hy], [kx, ky], [sx, sy])
            };
            let (hl, kl, sl) = make_side(444.0, 200.0, 446.0);
            let (hr, kr, sr) = make_side(456.0, 206.0, 454.0);
            kps[0] = Keypoint::new(sl[0] - 26.0, sl[1] - 6.0, 0.97);
            kps[5] = Keypoint::new(sl[0], sl[1], 0.98);
            kps[6] = Keypoint::new(sr[0], sr[1], 0.98);
            kps[7] = Keypoint::new((sl[0] + hl[0]) * 0.5 - 10.0, sl[1] + 20.0, 0.95);
            kps[8] = Keypoint::new((sr[0] + hr[0]) * 0.5 - 10.0, sr[1] + 22.0, 0.95);
            kps[9] = Keypoint::new(hl[0] - 15.0, hl[1] + 10.0, 0.95);
            kps[10] = Keypoint::new(hr[0] - 15.0, hr[1] + 12.0, 0.95);
            kps[11] = Keypoint::new(hl[0], hl[1], 0.98);
            kps[12] = Keypoint::new(hr[0], hr[1], 0.98);
            kps[13] = Keypoint::new(kl[0], kl[1], 0.98);
            kps[14] = Keypoint::new(kr[0], kr[1], 0.98);
            kps[15] = Keypoint::new(510.0, 446.0, 0.97);
            kps[16] = Keypoint::new(516.0, 454.0, 0.97);
            DotTableFrame {
                frame_index: idx,
                timestamp_ms: ts_ms,
                person_bbox: Some(BoundingBox::new(170.0, 300.0, 530.0, 470.0, 0.97)),
                keypoints: kps,
            }
        };

        let mut frames = Vec::new();
        for i in 0..270u64 {
            let ts = (i * 1000) / 30;
            let phase = (ts as f32 / 3000.0) * std::f32::consts::TAU;
            let lift = 0.5 * (1.0 - phase.cos());
            frames.push(make_bridge_frame(i, ts, lift));
        }
        let table = dot_table_from_frames(frames, skeleton, 30.0);
        assert!(table.validate().is_ok());
        let cfg = RepFinderConfig::default();
        let reps = find_reps(&table, ExerciseId::GluteBridge, &cfg);
        assert_eq!(reps.len(), 3, "expected 3 glute bridge reps, got {reps:#?}");
        for r in &reps {
            assert_eq!(r.primary_signal, SIGNAL_MEAN_HIP);
            assert!(r.primary_max_deg - r.primary_min_deg > 25.0, "range too small: {r:?}");
            assert!(r.primary_max_deg > 155.0 && r.primary_min_deg < 140.0, "{r:?}");
        }
    }

    #[test]
    fn bird_dog_extension_signal_matches_baseline_formula() {
        let a = DisplayAngles {
            left_shoulder_deg: Some(120.0),
            right_shoulder_deg: Some(150.0),
            left_hip_deg: Some(110.0),
            right_hip_deg: Some(130.0),
            ..DisplayAngles::default()
        };
        let ext = PrimaryKind::BirdDogExtension.raw_value(&a).unwrap();
        assert!((ext - 140.0).abs() < 1e-5, "ext={ext} (avg of max_sh=150 and max_hip=130)");
    }
}
