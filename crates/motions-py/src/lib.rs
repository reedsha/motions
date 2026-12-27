//! Thin PyO3 bindings exposing compiled `motions-core` bridge math to Python
//! so offline training runs the exact same math as the Rust app (`Rule #3`).

use motions_core::{
    BRIDGE_VERSION, BridgeConfig, BridgeWindow, CoordinateSpace, DotTable, DotTableFrame, ExerciseId,
    RecordingRecord, RepFinderConfig, RepSegment, SkeletonId, assign_person_splits, build_window,
    compute_rep_metrics, evaluate_sequence, find_reps, pick_keyframes, validate_person_splits,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct BuildWindowRequest {
    frames: Vec<DotTableFrame>,
    frame_width: u32,
    frame_height: u32,
    skeleton_id: SkeletonId,
    coordinate_space: CoordinateSpace,
    end_timestamp_ms: u64,
    camera_roll_rad: Option<f32>,
    #[serde(default)]
    config: Option<BridgeConfig>,
}

fn parse_skeleton(id: &str) -> PyResult<SkeletonId> {
    match id {
        "halpe_26" | "halpe26" => Ok(SkeletonId::Halpe26),
        "coco_17" | "coco17" => Ok(SkeletonId::Coco17),
        other => Err(PyValueError::new_err(format!("unknown skeleton_id: {other}"))),
    }
}

fn parse_exercise(id: &str) -> PyResult<ExerciseId> {
    match id {
        "squat" => Ok(ExerciseId::Squat),
        "glute_bridge" => Ok(ExerciseId::GluteBridge),
        "bird_dog" => Ok(ExerciseId::BirdDog),
        other => Err(PyValueError::new_err(format!("unknown exercise_id: {other}"))),
    }
}

#[pyfunction]
fn bridge_version() -> &'static str {
    BRIDGE_VERSION
}

#[pyfunction]
fn skeleton_joint_names(skeleton_id: &str) -> PyResult<Vec<String>> {
    let sk = parse_skeleton(skeleton_id)?;
    Ok(sk.joint_names().iter().map(|s| (*s).to_string()).collect())
}

#[pyfunction]
fn build_window_json(request_json: &str) -> PyResult<String> {
    let req: BuildWindowRequest = serde_json::from_str(request_json)
        .map_err(|e| PyValueError::new_err(format!("invalid build_window request JSON: {e}")))?;
    let cfg = req.config.unwrap_or_default();
    let window = build_window(
        &req.frames,
        req.frame_width,
        req.frame_height,
        req.skeleton_id,
        req.coordinate_space,
        req.end_timestamp_ms,
        req.camera_roll_rad,
        &cfg,
    );
    serde_json::to_string(&window)
        .map_err(|e| PyValueError::new_err(format!("serialize BridgeWindow failed: {e}")))
}

#[pyfunction]
fn validate_person_splits_json(records_json: &str) -> PyResult<String> {
    let records: Vec<RecordingRecord> = serde_json::from_str(records_json)
        .map_err(|e| PyValueError::new_err(format!("invalid records JSON: {e}")))?;
    let summary = validate_person_splits(&records)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&summary)
        .map_err(|e| PyValueError::new_err(format!("serialize SplitSummary failed: {e}")))
}

#[pyfunction]
fn assign_person_splits_json(
    recordings_json: &str,
    train_ratio: f32,
    val_ratio: f32,
    seed: u64,
) -> PyResult<String> {
    let recordings: Vec<(String, String, String)> = serde_json::from_str(recordings_json)
        .map_err(|e| PyValueError::new_err(format!("invalid recordings JSON: {e}")))?;
    let assigned = assign_person_splits(&recordings, train_ratio, val_ratio, seed)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&assigned)
        .map_err(|e| PyValueError::new_err(format!("serialize assigned splits failed: {e}")))
}

#[pyfunction]
fn evaluate_angle_baseline_json(exercise_id: &str, windows_json: &str) -> PyResult<String> {
    let ex = parse_exercise(exercise_id)?;
    let windows: Vec<BridgeWindow> = serde_json::from_str(windows_json)
        .map_err(|e| PyValueError::new_err(format!("invalid windows JSON: {e}")))?;
    let outputs = evaluate_sequence(ex, &windows);
    serde_json::to_string(&outputs)
        .map_err(|e| PyValueError::new_err(format!("serialize evaluation outputs failed: {e}")))
}

fn parse_rep_config(config_json: &str) -> PyResult<RepFinderConfig> {
    if config_json.trim().is_empty() {
        return Ok(RepFinderConfig::default());
    }
    serde_json::from_str::<RepFinderConfig>(config_json)
        .map_err(|e| PyValueError::new_err(format!("invalid RepFinderConfig JSON: {e}")))
}

#[pyfunction]
fn find_reps_json(table_json: &str, exercise_id: &str, config_json: &str) -> PyResult<String> {
    let table: DotTable = serde_json::from_str(table_json)
        .map_err(|e| PyValueError::new_err(format!("invalid DotTable JSON: {e}")))?;
    let ex = parse_exercise(exercise_id)?;
    let cfg = parse_rep_config(config_json)?;
    let reps = find_reps(&table, ex, &cfg);
    serde_json::to_string(&reps)
        .map_err(|e| PyValueError::new_err(format!("serialize RepSegment list failed: {e}")))
}

#[pyfunction]
fn pick_keyframes_json(
    segment_json: &str,
    frames_json: &str,
    skeleton_id: &str,
    config_json: &str,
    n: usize,
) -> PyResult<String> {
    let segment: RepSegment = serde_json::from_str(segment_json)
        .map_err(|e| PyValueError::new_err(format!("invalid RepSegment JSON: {e}")))?;
    let frames: Vec<DotTableFrame> = serde_json::from_str(frames_json)
        .map_err(|e| PyValueError::new_err(format!("invalid frames JSON: {e}")))?;
    let skeleton = parse_skeleton(skeleton_id)?;
    let cfg = parse_rep_config(config_json)?;
    let kfs = pick_keyframes(&segment, &frames, skeleton, &cfg, n);
    serde_json::to_string(&kfs)
        .map_err(|e| PyValueError::new_err(format!("serialize Keyframe list failed: {e}")))
}

#[pyfunction]
fn compute_rep_metrics_json(
    segment_json: &str,
    frames_json: &str,
    skeleton_id: &str,
    config_json: &str,
) -> PyResult<String> {
    let segment: RepSegment = serde_json::from_str(segment_json)
        .map_err(|e| PyValueError::new_err(format!("invalid RepSegment JSON: {e}")))?;
    let frames: Vec<DotTableFrame> = serde_json::from_str(frames_json)
        .map_err(|e| PyValueError::new_err(format!("invalid frames JSON: {e}")))?;
    let skeleton = parse_skeleton(skeleton_id)?;
    let cfg = parse_rep_config(config_json)?;
    let metrics = compute_rep_metrics(&segment, &frames, skeleton, &cfg);
    serde_json::to_string(&metrics)
        .map_err(|e| PyValueError::new_err(format!("serialize RepMetrics failed: {e}")))
}

#[pymodule]
fn motions_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bridge_version, m)?)?;
    m.add_function(wrap_pyfunction!(skeleton_joint_names, m)?)?;
    m.add_function(wrap_pyfunction!(build_window_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_person_splits_json, m)?)?;
    m.add_function(wrap_pyfunction!(assign_person_splits_json, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_angle_baseline_json, m)?)?;
    m.add_function(wrap_pyfunction!(find_reps_json, m)?)?;
    m.add_function(wrap_pyfunction!(pick_keyframes_json, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rep_metrics_json, m)?)?;
    Ok(())
}
