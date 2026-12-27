//! Automated Phase 5 stress tests: low-FPS dropout, bystander crossing,
//! edge-clipped limbs, tilted phone, and dual-angle view sensitivity.

use std::fs;
use std::path::Path;

use anyhow::Result;
use motions_core::{
    BoundingBox, BridgeConfig, CoordinateSpace, DetectionCandidate, DotTableFrame, Keypoint,
    Manifest, NotSureReason, PersonTracker, SkeletonId, TrackerConfig, build_window,
};
use serde::{Deserialize, Serialize};

use crate::judging::OnnxJudgingBackend;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StressCaseResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StressReport {
    pub all_passed: bool,
    pub cases: Vec<StressCaseResult>,
}

/// Runs the deterministic Phase 5 stress suite against the bridge, tracker, and
/// (when provided) the exported ONNX judging bundle.
pub fn run_stress_suite(bundle_dir: Option<&Path>) -> Result<StressReport> {
    let cfg = BridgeConfig::default();
    let sk = SkeletonId::Coco17;
    let mut cases = Vec::new();

    // 1. Dim room low FPS + 700 ms dropout gap -> InsufficientHistory
    {
        let mut frames = Vec::new();
        for &ts in &[0u64, 250, 500, 1200, 1500, 1800, 2500, 2800, 3500, 4200, 5000] {
            frames.push(make_upright_frame(ts, 120.0, 320.0, 360.0, 0.0));
        }
        let w = build_window(
            &frames,
            640,
            720,
            sk,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        let passed = w.not_sure_reasons.contains(&NotSureReason::InsufficientHistory)
            && w.coords.iter().flatten().all(|c| c[0].is_finite() && c[1].is_finite());
        cases.push(StressCaseResult {
            name: "low_fps_dropout_gap".to_string(),
            passed,
            detail: format!("not_sure={:?}", w.not_sure_reasons),
        });
    }

    // 2. Bystander walking across patient -> 0% hijack
    {
        let mut tracker = PersonTracker::new(TrackerConfig::default());
        let mut hijacks = 0usize;
        for step in 0..30usize {
            let patient = DetectionCandidate {
                bbox: BoundingBox::new(260.0, 120.0, 440.0, 620.0, 0.92),
                keypoints: None,
            };
            let bx1 = 10.0 + step as f32 * 18.0;
            let bystander = DetectionCandidate {
                bbox: BoundingBox::new(bx1, 140.0, bx1 + 120.0, 600.0, 0.96),
                keypoints: None,
            };
            let cands = if step == 0 {
                vec![patient]
            } else {
                vec![bystander, patient]
            };
            let u = tracker.update(&cands, 640, 720);
            if step > 0 && u.selected_index != Some(1) {
                hijacks += 1;
            }
        }
        cases.push(StressCaseResult {
            name: "bystander_crossing_tracker".to_string(),
            passed: hijacks == 0,
            detail: format!("hijacks={hijacks}/29"),
        });
    }

    // 3. Edge-clipped limbs -> ClippedEdge
    {
        let frames: Vec<DotTableFrame> = (0..=50u64)
            .map(|i| make_upright_frame(i * 100, 120.0, 20.0, 360.0, 0.0))
            .collect();
        let w = build_window(
            &frames,
            640,
            720,
            sk,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        let passed = w.not_sure_reasons.contains(&NotSureReason::ClippedEdge);
        cases.push(StressCaseResult {
            name: "edge_clipped_limbs".to_string(),
            passed,
            detail: format!("not_sure={:?}", w.not_sure_reasons),
        });
    }

    // 4. Tilted phone (roll = 0.38 rad) -> CameraTilted
    {
        let frames: Vec<DotTableFrame> = (0..=50u64)
            .map(|i| make_upright_frame(i * 100, 120.0, 320.0, 360.0, 0.0))
            .collect();
        let w = build_window(
            &frames,
            640,
            720,
            sk,
            CoordinateSpace::Pixels,
            5000,
            Some(0.38),
            &cfg,
        );
        let passed = w.not_sure_reasons.contains(&NotSureReason::CameraTilted);
        cases.push(StressCaseResult {
            name: "tilted_phone_camera".to_string(),
            passed,
            detail: format!("not_sure={:?}", w.not_sure_reasons),
        });
    }

    // 5. Dual-angle view sensitivity (0° vs 35° oblique foreshortening)
    {
        let frames_0: Vec<DotTableFrame> = (0..=50u64)
            .map(|i| make_upright_frame(i * 100, 120.0, 320.0, 360.0, 0.0))
            .collect();
        let frames_35: Vec<DotTableFrame> = (0..=50u64)
            .map(|i| make_upright_frame(i * 100, 120.0, 320.0, 360.0, 35.0))
            .collect();
        let w0 = build_window(&frames_0, 640, 720, sk, CoordinateSpace::Pixels, 5000, Some(0.0), &cfg);
        let w35 = build_window(&frames_35, 640, 720, sk, CoordinateSpace::Pixels, 5000, Some(0.0), &cfg);

        let mut detail = format!("scale_0={:.1}px scale_35={:.1}px", w0.scale_px, w35.scale_px);
        let mut passed = w0.scale_px.is_finite() && w35.scale_px.is_finite() && !w35.is_not_sure();

        if let Some(dir) = bundle_dir {
            let manifest_path = dir.join("manifest.json");
            if manifest_path.exists() {
                let manifest: Manifest = serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;
                let mut judging = OnnxJudgingBackend::load(
                    &dir.join(&manifest.models.judging.path),
                    Some(&manifest.models.judging.sha256),
                    manifest.skeleton_id,
                    manifest.window_config.num_steps,
                    None,
                )?;
                let (r0, _) = judging.run_raw(&w0)?;
                let (r35, _) = judging.run_raw(&w35)?;
                let sim = cosine(&r0.embedding, &r35.embedding);
                detail = format!("{detail} embedding_cosine={sim:.4}");
                passed = passed && sim.is_finite();
            }
        }
        cases.push(StressCaseResult {
            name: "dual_angle_view_sensitivity".to_string(),
            passed,
            detail,
        });
    }

    let all_passed = cases.iter().all(|c| c.passed);
    Ok(StressReport { all_passed, cases })
}

fn make_upright_frame(ts_ms: u64, scale: f32, cx: f32, cy: f32, yaw_deg: f32) -> DotTableFrame {
    let mut kps = vec![Keypoint::new(0.0, 0.0, 0.0); SkeletonId::Coco17.num_joints()];
    let yaw_cos = yaw_deg.to_radians().cos().max(0.2);
    let hw = 0.25 * scale * yaw_cos;
    let hip_y = cy;
    let sh_y = hip_y - scale;
    let knee_y = hip_y + 0.85 * scale;
    let ankle_y = hip_y + 1.65 * scale;

    kps[0] = Keypoint::new(cx, sh_y - 0.35 * scale, 0.98);
    kps[5] = Keypoint::new(cx + hw, sh_y, 0.99);
    kps[6] = Keypoint::new(cx - hw, sh_y, 0.99);
    kps[7] = Keypoint::new(cx + hw + 0.1 * scale * yaw_cos, sh_y + 0.6 * scale, 0.96);
    kps[8] = Keypoint::new(cx - hw - 0.1 * scale * yaw_cos, sh_y + 0.6 * scale, 0.96);
    kps[9] = Keypoint::new(cx + hw + 0.15 * scale * yaw_cos, sh_y + 1.0 * scale, 0.94);
    kps[10] = Keypoint::new(cx - hw - 0.15 * scale * yaw_cos, sh_y + 1.0 * scale, 0.94);
    kps[11] = Keypoint::new(cx + hw * 0.85, hip_y, 0.99);
    kps[12] = Keypoint::new(cx - hw * 0.85, hip_y, 0.99);
    kps[13] = Keypoint::new(cx + hw * 0.95, knee_y, 0.98);
    kps[14] = Keypoint::new(cx - hw * 0.95, knee_y, 0.98);
    kps[15] = Keypoint::new(cx + hw * 0.85, ankle_y, 0.97);
    kps[16] = Keypoint::new(cx - hw * 0.85, ankle_y, 0.97);

    DotTableFrame {
        frame_index: ts_ms / 100,
        timestamp_ms: ts_ms,
        person_bbox: Some(BoundingBox::new(
            cx - 0.65 * scale * yaw_cos,
            sh_y - 0.55 * scale,
            cx + 0.65 * scale * yaw_cos,
            ankle_y + 0.15 * scale,
            0.97,
        )),
        keypoints: kps,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-6 { dot / denom } else { 0.0 }
}
