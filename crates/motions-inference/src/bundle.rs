//! Shipping-bundle verification (`manifest.json` + SHA-256 + ONNX smoke pass)
//! and CPU latency budgeting (`Device Gate` host pre-check).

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
use crate::judging::OnnxJudgingBackend;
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

    let refs_path = bundle_dir.join("references.json");
    let mut judging = OnnxJudgingBackend::load(
        &judging_path,
        None,
        manifest.skeleton_id,
        manifest.window_config.num_steps,
        refs_path.exists().then_some(refs_path.as_path()),
    )?;

    let dummy_window = make_smoke_window(&manifest);
    let (raw_out, _) = judging.run_raw(&dummy_window)?;
    let all_finite = raw_out.embedding.iter().all(|v| v.is_finite())
        && raw_out.phase_logits.iter().all(|v| v.is_finite())
        && raw_out.quality_logit.is_finite()
        && raw_out.joint_fault_logits.iter().all(|v| v.is_finite());

    if !all_finite {
        bail!("bundle smoke inference produced non-finite values");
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
        embedding_dim: raw_out.embedding.len(),
        all_outputs_finite: true,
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

    let judging_path = bundle_dir.join(&manifest.models.judging.path);
    let mut judging_backend = OnnxJudgingBackend::load(
        &judging_path,
        Some(&manifest.models.judging.sha256),
        manifest.skeleton_id,
        manifest.window_config.num_steps,
        None,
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
