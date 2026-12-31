//! Shipping-bundle verification (`manifest.json` + SHA-256 + ONNX smoke pass)
//! and CPU latency budgeting (`Device Gate` host pre-check).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use motions_core::{
    BRIDGE_VERSION, BridgeConfig, BridgeWindow, CoordinateSpace, DotTableFrame, Keypoint, Manifest,
    build_window,
};
use serde::{Deserialize, Serialize};

use crate::checksum::verify_sha256_file;
use crate::judging::{OnnxJudgingBackend, ReferenceLibrary};
use crate::pose::{OneStageFormat, OneStageOnnxPoseBackend, PoseBackend};
use crate::video::DecodedFrame;

/// Result of verifying a shipping bundle directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleVerificationReport {
    pub bundle_dir: String,
    pub bundle_version: String,
    pub bridge_version: String,
    pub skeleton_id: String,
    pub pose_sha256_ok: bool,
    pub judging_sha256_ok: bool,
    pub detector_sha256_ok: Option<bool>,
    pub smoke_inference_ok: bool,
    pub embedding_dim: usize,
    pub all_outputs_finite: bool,
    #[serde(default)]
    pub parity_probe_ok: bool,
}

/// `parity_probe.json` contract produced by training export scripts.
#[derive(Debug, Clone, Deserialize)]
pub struct ParityProbe {
    pub version: u32,
    #[serde(default)]
    pub cases: Vec<ParityProbeCase>,
}

/// One parity probe case: a real bridge window plus expected ONNX outputs.
#[derive(Debug, Clone, Deserialize)]
pub struct ParityProbeCase {
    pub bridge_window: BridgeWindow,
    pub outputs: BTreeMap<String, Vec<f32>>,
}

/// Returns `true` when `rust_val` is within `atol=1e-3, rtol=1e-2` of `probe_val`.
pub fn parity_tolerance_ok(rust_val: f32, probe_val: f32) -> bool {
    rust_val.is_finite()
        && probe_val.is_finite()
        && (rust_val - probe_val).abs() <= 1e-3 + 1e-2 * probe_val.abs()
}

/// Compares one output tensor against the parity probe expectation. Returns
/// `Ok(max_abs_diff)` when every element is within tolerance, or `Err(max_diff)`
/// describing the worst violating element.
fn check_parity_tensor(rust_vals: &[f32], probe_vals: &[f32]) -> std::result::Result<f32, f32> {
    if rust_vals.len() != probe_vals.len() {
        return Err(f32::INFINITY);
    }
    let mut max_abs_diff = 0.0f32;
    let mut worst_violation: Option<f32> = None;
    for (&rust_val, &probe_val) in rust_vals.iter().zip(probe_vals.iter()) {
        let diff = (rust_val - probe_val).abs();
        if diff.is_finite() {
            max_abs_diff = max_abs_diff.max(diff);
        }
        if !parity_tolerance_ok(rust_val, probe_val) {
            let violation = if diff.is_finite() {
                diff
            } else {
                f32::INFINITY
            };
            worst_violation = Some(worst_violation.map_or(violation, |w| w.max(violation)));
        }
    }
    match worst_violation {
        Some(violation) => Err(violation),
        None => Ok(max_abs_diff),
    }
}

/// Latency percentiles for one pipeline stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkTiming {
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
}

/// Host CPU latency benchmark report for a shipping bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleBenchmarkReport {
    pub bundle_dir: String,
    pub iterations: usize,
    pub pose_timing: BenchmarkTiming,
    pub bridge_timing: BenchmarkTiming,
    pub judging_timing: BenchmarkTiming,
    pub estimated_pose_fps: f32,
    pub estimated_judging_hz: f32,
    pub fits_15fps_pose_budget: bool,
    pub fits_10hz_judging_budget: bool,
}

/// Parses `manifest.json`, checks bridge version, verifies SHA-256 digests, and
/// runs a smoke forward pass through the ONNX judging model.
pub fn verify_bundle(bundle_dir: &Path) -> Result<BundleVerificationReport> {
    let manifest_path = bundle_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read bundle manifest: {}", manifest_path.display()))?;
    let manifest: Manifest =
        serde_json::from_str(&raw).context("parse bundle manifest.json")?;
    manifest.validate().context("invalid bundle manifest")?;

    if manifest.bridge_version != BRIDGE_VERSION {
        bail!(
            "bundle bridge_version {} does not match motions-core {}",
            manifest.bridge_version,
            BRIDGE_VERSION
        );
    }

    let detector_sha256_ok = if let Some(det) = &manifest.models.detector {
        let p = bundle_dir.join(&det.path);
        verify_sha256_file(&p, &det.sha256)?;
        Some(true)
    } else {
        None
    };

    let pose_path = bundle_dir.join(&manifest.models.pose.path);
    verify_sha256_file(&pose_path, &manifest.models.pose.sha256)?;

    let judging_path = bundle_dir.join(&manifest.models.judging.path);
    verify_sha256_file(&judging_path, &manifest.models.judging.sha256)?;

    let mut judging = OnnxJudgingBackend::load_for_manifest(&manifest_path, bundle_dir, None)?;
    let output_spec = manifest.output_spec.clone().unwrap_or_default();

    let dummy_window = make_smoke_window(&manifest);
    let named_out = judging.run_raw_named(&dummy_window)?;
    let embedding = named_out
        .get(&output_spec.embedding_output)
        .with_context(|| {
            format!(
                "output_spec_mismatch: missing embedding output '{}'",
                output_spec.embedding_output
            )
        })?;
    let phase_logits = named_out
        .get(&output_spec.phase_output)
        .with_context(|| {
            format!(
                "output_spec_mismatch: missing phase output '{}'",
                output_spec.phase_output
            )
        })?;
    let quality_logit = named_out
        .get(&output_spec.quality_output)
        .with_context(|| {
            format!(
                "output_spec_mismatch: missing quality output '{}'",
                output_spec.quality_output
            )
        })?;
    let fault_logits = named_out
        .get(&output_spec.fault_output_name)
        .with_context(|| {
            format!(
                "output_spec_mismatch: missing fault output '{}'",
                output_spec.fault_output_name
            )
        })?;

    let references_path = bundle_dir.join("references.json");
    let expected_embedding_dim = manifest
        .models
        .judging
        .output_dim
        .or_else(|| {
            references_path
                .is_file()
                .then(|| ReferenceLibrary::load(&references_path).ok())
                .flatten()
                .map(|lib| lib.embedding_dim)
        });
    if let Some(expected_dim) = expected_embedding_dim
        && embedding.len() != expected_dim
    {
        bail!(
            "output_spec_mismatch: embedding output length {} does not match expected output_dim {}",
            embedding.len(),
            expected_dim
        );
    }
    if phase_logits.len() != output_spec.phase_labels.len() {
        bail!(
            "output_spec_mismatch: phase output '{}' length {} does not match phase_labels length {}",
            output_spec.phase_output,
            phase_logits.len(),
            output_spec.phase_labels.len()
        );
    }
    if quality_logit.len() != 1 {
        bail!(
            "output_spec_mismatch: quality output '{}' length {} does not match expected 1",
            output_spec.quality_output,
            quality_logit.len()
        );
    }
    if fault_logits.len() != output_spec.fault_labels.len() {
        bail!(
            "output_spec_mismatch: fault output '{}' length {} does not match fault_labels length {}",
            output_spec.fault_output_name,
            fault_logits.len(),
            output_spec.fault_labels.len()
        );
    }

    let all_finite = named_out.values().all(|vals| vals.iter().all(|v| v.is_finite()));
    if !all_finite {
        bail!("bundle smoke inference produced non-finite values");
    }

    let mut parity_probe_ok = false;
    let probe_path = bundle_dir.join("parity_probe.json");
    if probe_path.is_file() {
        let raw_probe = fs::read_to_string(&probe_path)
            .with_context(|| format!("read parity probe: {}", probe_path.display()))?;
        let probe: ParityProbe =
            serde_json::from_str(&raw_probe).context("parse parity_probe.json")?;
        if probe.version != 1 {
            bail!(
                "parity_probe_mismatch: unsupported parity_probe version {}",
                probe.version
            );
        }
        for (case_idx, case) in probe.cases.iter().enumerate() {
            if case.bridge_window.bridge_version != manifest.bridge_version {
                bail!(
                    "parity_probe_mismatch: case {case_idx} bridge_version '{}' does not match manifest bridge_version '{}'",
                    case.bridge_window.bridge_version,
                    manifest.bridge_version
                );
            }
            let rust_outputs = judging.run_raw_named(&case.bridge_window)?;
            for (name, probe_vals) in &case.outputs {
                let Some(rust_vals) = rust_outputs.get(name) else {
                    bail!(
                        "parity_probe_mismatch: case {case_idx} tensor '{name}' is not produced by the judging model"
                    );
                };
                if let Err(diff) = check_parity_tensor(rust_vals, probe_vals) {
                    bail!(
                        "parity_probe_mismatch: case {case_idx} tensor '{name}' max_abs_diff={diff}"
                    );
                }
            }
        }
        parity_probe_ok = true;
    }

    Ok(BundleVerificationReport {
        bundle_dir: bundle_dir.display().to_string(),
        bundle_version: manifest.bundle_version,
        bridge_version: manifest.bridge_version,
        skeleton_id: format!("{:?}", manifest.skeleton_id),
        pose_sha256_ok: true,
        judging_sha256_ok: true,
        detector_sha256_ok,
        smoke_inference_ok: true,
        embedding_dim: embedding.len(),
        all_outputs_finite: true,
        parity_probe_ok,
    })
}

/// Benchmarks `pose.onnx`, `motions_core::build_window`, and `movement_encoder.onnx`.
pub fn benchmark_bundle(bundle_dir: &Path, num_iters: usize) -> Result<BundleBenchmarkReport> {
    let iters = num_iters.max(5);
    let manifest_path = bundle_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let manifest: Manifest = serde_json::from_str(&raw)?;
    manifest.validate()?;

    let pose_path = bundle_dir.join(&manifest.models.pose.path);
    let pose_h = manifest.models.pose.input_size.get(2).copied().unwrap_or(256);
    let pose_w = manifest.models.pose.input_size.get(3).copied().unwrap_or(256);
    let mut pose_backend = OneStageOnnxPoseBackend::load(
        &pose_path,
        "pose_bench",
        &manifest.models.pose.version,
        manifest.skeleton_id,
        pose_w,
        pose_h,
        OneStageFormat::SimpleKeypoints,
    )?;

    let mut judging_backend = OnnxJudgingBackend::load_for_manifest(
        &manifest_path,
        bundle_dir,
        Some(&manifest.models.judging.sha256),
    )?;

    let frame = DecodedFrame {
        frame_index: 0,
        timestamp_ms: 0,
        width: 320,
        height: 240,
        rgb24: vec![128u8; 320 * 240 * 3],
    };
    let k = manifest.skeleton_id.num_joints();
    let sample_frames: Vec<DotTableFrame> = (0..=50u64)
        .map(|i| DotTableFrame {
            frame_index: i,
            timestamp_ms: i * 100,
            person_bbox: None,
            keypoints: vec![Keypoint::new(160.0, 120.0, 0.95); k],
        })
        .collect();
    let bridge_cfg = BridgeConfig {
        window: manifest.window_config,
        ..BridgeConfig::default()
    };

    // Warmup
    let _ = pose_backend.infer_frame(&frame, None)?;
    let warmup_win = build_window(
        &sample_frames,
        320,
        240,
        manifest.skeleton_id,
        CoordinateSpace::Pixels,
        5000,
        Some(0.0),
        &bridge_cfg,
    );
    let _ = judging_backend.run_raw(&warmup_win)?;

    let mut pose_ms = Vec::with_capacity(iters);
    let mut bridge_ms = Vec::with_capacity(iters);
    let mut judging_ms = Vec::with_capacity(iters);

    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = pose_backend.infer_frame(&frame, None)?;
        pose_ms.push(t0.elapsed().as_secs_f32() * 1000.0);

        let t1 = Instant::now();
        let win = build_window(
            &sample_frames,
            320,
            240,
            manifest.skeleton_id,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &bridge_cfg,
        );
        bridge_ms.push(t1.elapsed().as_secs_f32() * 1000.0);

        let t2 = Instant::now();
        let _ = judging_backend.run_raw(&win)?;
        judging_ms.push(t2.elapsed().as_secs_f32() * 1000.0);
    }

    let pose_timing = summarize_timings(&mut pose_ms);
    let bridge_timing = summarize_timings(&mut bridge_ms);
    let judging_timing = summarize_timings(&mut judging_ms);

    let est_pose_fps = if pose_timing.p50_ms > 1e-4 {
        1000.0 / pose_timing.p50_ms
    } else {
        0.0
    };
    let judge_total = bridge_timing.p50_ms + judging_timing.p50_ms;
    let est_judging_hz = if judge_total > 1e-4 {
        1000.0 / judge_total
    } else {
        0.0
    };

    Ok(BundleBenchmarkReport {
        bundle_dir: bundle_dir.display().to_string(),
        iterations: iters,
        pose_timing,
        bridge_timing,
        judging_timing,
        estimated_pose_fps: est_pose_fps,
        estimated_judging_hz: est_judging_hz,
        fits_15fps_pose_budget: est_pose_fps >= 15.0,
        fits_10hz_judging_budget: est_judging_hz >= 10.0,
    })
}

fn summarize_timings(samples: &mut [f32]) -> BenchmarkTiming {
    samples.sort_by(f32::total_cmp);
    let n = samples.len();
    let idx = |pct: f32| -> usize { ((n.saturating_sub(1) as f32) * pct).round() as usize };
    BenchmarkTiming {
        p50_ms: samples[idx(0.50)],
        p95_ms: samples[idx(0.95)],
        max_ms: samples[n - 1],
    }
}

fn make_smoke_window(manifest: &Manifest) -> BridgeWindow {
    let t = manifest.window_config.num_steps;
    let k = manifest.skeleton_id.num_joints();
    BridgeWindow {
        bridge_version: manifest.bridge_version.clone(),
        skeleton_id: manifest.skeleton_id,
        end_timestamp_ms: manifest.window_config.duration_ms,
        window_config: manifest.window_config,
        coords: vec![vec![[0.0, 0.0]; k]; t],
        visibility: vec![vec![1.0; k]; t],
        torso_angle_rad: vec![0.0; t],
        torso_angle_valid: vec![true; t],
        scale_px: 120.0,
        raw_scale_px: 120.0,
        not_sure_reasons: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_tolerance_accepts_small_float_drift() {
        assert!(parity_tolerance_ok(1.0, 1.0));
        assert!(parity_tolerance_ok(1.005, 1.0));
        assert!(parity_tolerance_ok(0.0, 0.0005));
        assert!(parity_tolerance_ok(-0.999, -1.0));
        let rust = vec![0.1f32, 0.2, -0.3, 2.0];
        let probe = vec![0.1005f32, 0.2005, -0.299, 2.001];
        let max_diff = check_parity_tensor(&rust, &probe).expect("within tolerance");
        assert!(max_diff <= 0.0011);
    }

    #[test]
    fn parity_tolerance_rejects_mismatch() {
        assert!(!parity_tolerance_ok(1.5, 1.0));
        assert!(!parity_tolerance_ok(f32::NAN, 1.0));
        let rust = vec![0.1f32, 0.2, 0.3];
        let probe = vec![0.1f32, 0.9, 0.3];
        let violation = check_parity_tensor(&rust, &probe).expect_err("should fail");
        assert!((violation - 0.7).abs() < 1e-5);
        // Length mismatch is also a parity failure.
        assert!(check_parity_tensor(&rust, &[0.1, 0.2]).is_err());
    }
}
