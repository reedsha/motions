//! Integration tests verifying exact parity against every shared golden JSON file in `fixtures/`.

use std::fs;
use std::path::PathBuf;

use motions_core::{
    BridgeConfig, BridgeWindow, CoordinateSpace, DotTable, DotTableFrame, ExerciseId, Keyframe,
    NotSureReason, RecordingRecord, RepFinderConfig, RepMetrics, RepSegment, SkeletonId,
    SplitValidationError, build_window, compute_rep_metrics, find_reps, pick_keyframes,
    validate_person_splits,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct BridgeFixture {
    name: String,
    frame_width: u32,
    frame_height: u32,
    skeleton_id: SkeletonId,
    coordinate_space: CoordinateSpace,
    end_timestamp_ms: u64,
    camera_roll_rad: Option<f32>,
    config: BridgeConfig,
    frames: Vec<DotTableFrame>,
    expected: BridgeWindow,
}

#[derive(Debug, Deserialize)]
struct SplitsFixtureCase {
    name: String,
    records: Vec<RecordingRecord>,
    expect_ok: bool,
    expected_error_kind: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SplitsFixture {
    cases: Vec<SplitsFixtureCase>,
}

#[derive(Debug, Deserialize)]
struct RepsKeyframeCase {
    n: usize,
    expected: Vec<Vec<Keyframe>>,
}

#[derive(Debug, Deserialize)]
struct RepsGoldenFixture {
    exercise: ExerciseId,
    config: RepFinderConfig,
    table: DotTable,
    expected_reps: Vec<RepSegment>,
    keyframe_cases: Vec<RepsKeyframeCase>,
    expected_metrics: Vec<RepMetrics>,
}

fn assert_opt_float(actual: Option<f32>, expected: Option<f32>, tol: f32, ctx: &str) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => assert_approx(a, e, tol, ctx),
        _ => panic!("{ctx}: option mismatch actual={actual:?} expected={expected:?}"),
    }
}

fn assert_segments_equal(actual: &[RepSegment], expected: &[RepSegment]) {
    assert_eq!(actual.len(), expected.len(), "rep count mismatch: {actual:#?}");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.index, e.index, "rep[{i}] index");
        assert_eq!(a.start_ms, e.start_ms, "rep[{i}] start_ms");
        assert_eq!(a.peak_ms, e.peak_ms, "rep[{i}] peak_ms");
        assert_eq!(a.end_ms, e.end_ms, "rep[{i}] end_ms");
        assert_eq!(a.start_frame, e.start_frame, "rep[{i}] start_frame");
        assert_eq!(a.peak_frame, e.peak_frame, "rep[{i}] peak_frame");
        assert_eq!(a.end_frame, e.end_frame, "rep[{i}] end_frame");
        assert_eq!(a.primary_signal, e.primary_signal, "rep[{i}] primary_signal");
        assert_approx(a.primary_min_deg, e.primary_min_deg, 1e-3, "primary_min_deg");
        assert_approx(a.primary_max_deg, e.primary_max_deg, 1e-3, "primary_max_deg");
    }
}

fn assert_metrics_equal(actual: &RepMetrics, expected: &RepMetrics) {
    assert_eq!(actual.duration_ms, expected.duration_ms, "duration_ms");
    assert_eq!(actual.descent_ms, expected.descent_ms, "descent_ms");
    assert_eq!(actual.ascent_ms, expected.ascent_ms, "ascent_ms");
    assert_eq!(
        actual.per_angle.keys().collect::<Vec<_>>(),
        expected.per_angle.keys().collect::<Vec<_>>(),
        "per_angle keys"
    );
    for (k, e) in &expected.per_angle {
        let a = &actual.per_angle[k];
        assert_approx(a.min, e.min, 1e-3, &format!("per_angle.{k}.min"));
        assert_approx(a.max, e.max, 1e-3, &format!("per_angle.{k}.max"));
        assert_approx(a.range, e.range, 1e-3, &format!("per_angle.{k}.range"));
    }
    assert_opt_float(
        actual.left_right_diff_deg.knee_deg,
        expected.left_right_diff_deg.knee_deg,
        1e-3,
        "lr knee",
    );
    assert_opt_float(
        actual.left_right_diff_deg.hip_deg,
        expected.left_right_diff_deg.hip_deg,
        1e-3,
        "lr hip",
    );
    assert_opt_float(
        actual.left_right_diff_deg.shoulder_deg,
        expected.left_right_diff_deg.shoulder_deg,
        1e-3,
        "lr shoulder",
    );
    assert_opt_float(
        actual.left_right_diff_deg.elbow_deg,
        expected.left_right_diff_deg.elbow_deg,
        1e-3,
        "lr elbow",
    );
    assert_eq!(
        actual.smoothness.direction_reversals, expected.smoothness.direction_reversals,
        "direction_reversals"
    );
    assert_approx(
        actual.smoothness.normalized_mean_abs_jerk,
        expected.smoothness.normalized_mean_abs_jerk,
        1e-3,
        "normalized_mean_abs_jerk",
    );
    assert_approx(
        actual.low_confidence_fraction,
        expected.low_confidence_fraction,
        1e-3,
        "low_confidence_fraction",
    );
}

#[test]
fn golden_reps_squat_fixture() {
    let raw = fs::read_to_string(fixtures_dir().join("reps_golden.json")).expect("read reps fixture");
    let fx: RepsGoldenFixture = serde_json::from_str(&raw).expect("parse reps fixture");
    let actual_reps = find_reps(&fx.table, fx.exercise, &fx.config);
    assert_segments_equal(&actual_reps, &fx.expected_reps);

    for case in &fx.keyframe_cases {
        for (i, seg) in actual_reps.iter().enumerate() {
            let kfs = pick_keyframes(
                seg,
                &fx.table.frames,
                fx.table.header.skeleton_id,
                &fx.config,
                case.n,
            );
            assert_eq!(kfs.len(), case.n);
            assert_eq!(kfs, case.expected[i], "keyframe mismatch n={} rep={i}", case.n);
        }
    }

    for (i, seg) in actual_reps.iter().enumerate() {
        let m = compute_rep_metrics(seg, &fx.table.frames, fx.table.header.skeleton_id, &fx.config);
        assert_metrics_equal(&m, &fx.expected_metrics[i]);
    }
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn assert_approx(actual: f32, expected: f32, tol: f32, ctx: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{ctx}: non-finite value actual={actual} expected={expected}"
    );
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual} expected={expected} (tol={tol})"
    );
}

fn assert_windows_equal(name: &str, actual: &BridgeWindow, expected: &BridgeWindow) {
    assert_eq!(actual.bridge_version, expected.bridge_version, "{name}: bridge_version");
    assert_eq!(actual.skeleton_id, expected.skeleton_id, "{name}: skeleton_id");
    assert_eq!(actual.end_timestamp_ms, expected.end_timestamp_ms, "{name}: end_timestamp_ms");
    assert_eq!(actual.window_config, expected.window_config, "{name}: window_config");
    assert_eq!(actual.not_sure_reasons, expected.not_sure_reasons, "{name}: not_sure_reasons");
    assert_eq!(actual.torso_angle_valid, expected.torso_angle_valid, "{name}: torso_angle_valid");
    assert_approx(actual.scale_px, expected.scale_px, 1e-4, &format!("{name}: scale_px"));
    assert_approx(actual.raw_scale_px, expected.raw_scale_px, 1e-4, &format!("{name}: raw_scale_px"));

    assert_eq!(actual.coords.len(), expected.coords.len(), "{name}: T");
    for t in 0..expected.coords.len() {
        assert_eq!(actual.visibility[t], expected.visibility[t], "{name}: vis t={t}");
        assert_approx(
            actual.torso_angle_rad[t],
            expected.torso_angle_rad[t],
            1e-4,
            &format!("{name}: torso_angle_rad t={t}"),
        );
        for j in 0..expected.coords[t].len() {
            assert_approx(
                actual.coords[t][j][0],
                expected.coords[t][j][0],
                1e-4,
                &format!("{name}: coords[{t}][{j}][0]"),
            );
            assert_approx(
                actual.coords[t][j][1],
                expected.coords[t][j][1],
                1e-4,
                &format!("{name}: coords[{t}][{j}][1]"),
            );
        }
    }
}

fn load_bridge_fixture(filename: &str) -> (BridgeFixture, BridgeWindow) {
    let path = fixtures_dir().join(filename);
    let raw = fs::read_to_string(&path).expect("read fixture json");
    let fx: BridgeFixture = serde_json::from_str(&raw).expect("parse fixture json");
    let actual = build_window(
        &fx.frames,
        fx.frame_width,
        fx.frame_height,
        fx.skeleton_id,
        fx.coordinate_space,
        fx.end_timestamp_ms,
        fx.camera_roll_rad,
        &fx.config,
    );
    assert_windows_equal(&fx.name, &actual, &fx.expected);
    (fx, actual)
}

#[test]
fn golden_01_normal_squat_halpe26() {
    let (_, w) = load_bridge_fixture("bridge_01_normal_squat_halpe26.json");
    assert!(!w.is_not_sure());
    assert!((w.scale_px - 120.0).abs() < 8.0);
    for t in 0..w.coords.len() {
        assert_approx(w.coords[t][19][0], 0.0, 1e-4, "pelvis x");
        assert_approx(w.coords[t][19][1], 0.0, 1e-4, "pelvis y");
        assert!(w.torso_angle_valid[t]);
        assert!(w.torso_angle_rad[t].abs() < 0.05);
    }
}

#[test]
fn golden_02_lying_glute_bridge_coco17() {
    let (_, w) = load_bridge_fixture("bridge_02_lying_glute_bridge_coco17.json");
    assert!(!w.is_not_sure());
    let mean_abs = w.torso_angle_rad.iter().map(|a| a.abs()).sum::<f32>() / w.torso_angle_rad.len() as f32;
    assert!((mean_abs - std::f32::consts::FRAC_PI_2).abs() < 0.25);
}

#[test]
fn golden_03_variable_fps_resampling() {
    let (_, w) = load_bridge_fixture("bridge_03_variable_fps_resampling.json");
    assert!(!w.is_not_sure());
    // Left wrist x should increase strictly linearly across all 60 clock-time steps
    let step_dx = w.coords[1][9][0] - w.coords[0][9][0];
    assert!(step_dx > 0.0);
    for t in 1..w.coords.len() {
        let dx = w.coords[t][9][0] - w.coords[t - 1][9][0];
        assert_approx(dx, step_dx, 2e-3, &format!("uniform wrist dx at t={t}"));
    }
}

#[test]
fn golden_04_missing_hips_foreshortened_torso() {
    let (_, w) = load_bridge_fixture("bridge_04_missing_hips_foreshortened_torso.json");
    assert!(w.scale_px.is_finite() && w.scale_px >= 90.0);
    for t in 0..w.coords.len() {
        assert_eq!(w.visibility[t][11], 0.0);
        assert_eq!(w.visibility[t][12], 0.0);
        assert!(!w.torso_angle_valid[t]);
    }
}

#[test]
fn golden_05_clipped_edges_and_small_person() {
    let (_, w) = load_bridge_fixture("bridge_05_clipped_edges_and_small_person.json");
    assert!(w.is_not_sure());
    assert!(w.not_sure_reasons.contains(&NotSureReason::ClippedEdge));
    assert!(w.not_sure_reasons.contains(&NotSureReason::PersonTooSmall));
}

#[test]
fn golden_06_limb_swap_spike_and_tilted_camera() {
    let (_, w) = load_bridge_fixture("bridge_06_limb_swap_spike_and_tilted_camera.json");
    assert!(w.is_not_sure());
    assert!(w.not_sure_reasons.contains(&NotSureReason::CameraTilted));
    assert!(w.not_sure_reasons.contains(&NotSureReason::LargeJump));
}

#[test]
fn golden_07_insufficient_history_and_low_confidence() {
    let (_, w) = load_bridge_fixture("bridge_07_insufficient_history_and_low_confidence.json");
    assert!(w.is_not_sure());
    assert!(w.not_sure_reasons.contains(&NotSureReason::LowConfidence));
    assert!(w.not_sure_reasons.contains(&NotSureReason::InsufficientHistory));
}

#[test]
fn golden_splits() {
    let raw = fs::read_to_string(fixtures_dir().join("splits_golden.json")).expect("read splits fixture");
    let fx: SplitsFixture = serde_json::from_str(&raw).expect("parse splits fixture");
    for case in fx.cases {
        let res = validate_person_splits(&case.records);
        if case.expect_ok {
            assert!(res.is_ok(), "{}: expected ok, got {:?}", case.name, res);
        } else {
            let err = res.expect_err(&format!("{}: expected error", case.name));
            let kind = match err {
                SplitValidationError::PersonLeakage { .. } => "person_leakage",
                SplitValidationError::EmptyPersonId { .. } => "empty_person_id",
                SplitValidationError::EmptyVideoId => "empty_video_id",
                SplitValidationError::DuplicateVideoId { .. } => "duplicate_video_id",
                SplitValidationError::InvalidRatios => "invalid_ratios",
            };
            assert_eq!(Some(kind.to_string()), case.expected_error_kind, "{}", case.name);
        }
    }
}
