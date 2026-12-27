//! End-to-end integration tests for `motions-inference`:
//! ffmpeg test MP4 decode -> tracker -> dot table roundtrip -> ONNX bundle verify/bench -> stress suite.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use anyhow::Result;
use motions_core::{
    BoundingBox, DetectionCandidate, Keypoint, Manifest, SkeletonId, TrackerConfig,
};
use motions_inference::{
    DecodedFrame, OneStageFormat, OneStageOnnxPoseBackend, PoseBackend, PoseFrameResult,
    PoseModelInfo, benchmark_bundle, evaluate_dot_table_stability, extract_dot_table,
    read_dot_table, run_stress_suite, verify_bundle, write_dot_table,
};

struct StubPoseBackend {
    info: PoseModelInfo,
}

impl StubPoseBackend {
    fn new(skeleton_id: SkeletonId) -> Self {
        Self {
            info: PoseModelInfo {
                model_id: "test_stub_pose".to_string(),
                model_version: "1.0.0".to_string(),
                skeleton_id,
                pose_sha256: "0".repeat(64),
                detector_model_id: Some("test_stub_detector".to_string()),
                detector_sha256: Some("0".repeat(64)),
            },
        }
    }
}

impl PoseBackend for StubPoseBackend {
    fn info(&self) -> &PoseModelInfo {
        &self.info
    }

    fn infer_frame(
        &mut self,
        frame: &DecodedFrame,
        hint_crop: Option<BoundingBox>,
    ) -> Result<PoseFrameResult> {
        let fw = frame.width as f32;
        let fh = frame.height as f32;
        let cx = fw * 0.5;
        let cy = fh * 0.5;
        let scale = (fw.min(fh) * 0.22).max(40.0);
        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.0); self.info.skeleton_id.num_joints()];
        let hw = 0.25 * scale;
        let sh_y = cy - scale;
        let hip_y = cy;
        let knee_y = cy + 0.85 * scale;
        let ankle_y = cy + 1.65 * scale;
        kps[0] = Keypoint::new(cx, sh_y - 0.35 * scale, 0.98);
        kps[5] = Keypoint::new(cx + hw, sh_y, 0.99);
        kps[6] = Keypoint::new(cx - hw, sh_y, 0.99);
        kps[11] = Keypoint::new(cx + hw * 0.85, hip_y, 0.99);
        kps[12] = Keypoint::new(cx - hw * 0.85, hip_y, 0.99);
        kps[13] = Keypoint::new(cx + hw * 0.95, knee_y, 0.98);
        kps[14] = Keypoint::new(cx - hw * 0.95, knee_y, 0.98);
        kps[15] = Keypoint::new(cx + hw * 0.85, ankle_y, 0.97);
        kps[16] = Keypoint::new(cx - hw * 0.85, ankle_y, 0.97);

        let patient_bbox = BoundingBox::new(
            (cx - scale * 0.5).max(0.0),
            (sh_y - scale * 0.4).max(0.0),
            (cx + scale * 0.5).min(fw),
            ankle_y.min(fh),
            0.97,
        );
        let bystander_bbox = BoundingBox::new(10.0, fh * 0.2, fw * 0.22, fh * 0.85, 0.97);

        Ok(PoseFrameResult {
            detections: vec![
                DetectionCandidate {
                    bbox: bystander_bbox,
                    keypoints: None,
                },
                DetectionCandidate {
                    bbox: patient_bbox,
                    keypoints: Some(kps),
                },
            ],
            ran_detector: hint_crop.is_none(),
            inference_ms: 0.25,
        })
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

#[test]
fn ffmpeg_extract_dot_table_roundtrip_and_detector_skip() {
    let tmp_mp4 = std::env::temp_dir().join("motions_inf_test.mp4");
    let tmp_dots = std::env::temp_dir().join("motions_inf_test_dots.json");

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.5:size=320x240:rate=20",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&tmp_mp4)
        .status()
        .expect("run ffmpeg to generate synthetic clip");
    assert!(status.success(), "ffmpeg failed");

    let mut backend = StubPoseBackend::new(SkeletonId::Coco17);
    let (table, total_ms, skipped) = extract_dot_table(
        &tmp_mp4,
        "test_vid",
        "person_01",
        &mut backend,
        TrackerConfig::default(),
        Some(30),
    )
    .expect("extract dot table");

    assert_eq!(table.frames.len(), 30);
    assert!(skipped > 0, "expected detector skipping on intermediate frames");
    let metrics = evaluate_dot_table_stability(&table, None, total_ms, skipped);
    assert!(metrics.detector_skip_ratio > 0.5);
    assert_eq!(metrics.limb_swap_rate, 0.0);

    write_dot_table(&tmp_dots, &table).expect("write dot table");
    let reloaded = read_dot_table(&tmp_dots).expect("read dot table");
    assert_eq!(reloaded, table);

    let _ = std::fs::remove_file(&tmp_mp4);
    let _ = std::fs::remove_file(&tmp_dots);
}

#[test]
fn bundle_verify_benchmark_and_stress_suite() {
    let bundle_dir = repo_root().join("bundle");
    if !bundle_dir.join("manifest.json").exists() {
        eprintln!("bundle/manifest.json missing; skipping ONNX bundle test");
        return;
    }

    let report = verify_bundle(&bundle_dir).expect("verify bundle");
    assert!(report.pose_sha256_ok);
    assert!(report.judging_sha256_ok);
    assert!(report.smoke_inference_ok);
    assert!(report.all_outputs_finite);
    assert_eq!(report.embedding_dim, 64);

    let bench = benchmark_bundle(&bundle_dir, 10).expect("bench bundle");
    assert!(bench.estimated_pose_fps > 0.0);
    assert!(bench.estimated_judging_hz > 0.0);

    let stress = run_stress_suite(Some(&bundle_dir)).expect("stress suite");
    assert!(stress.all_passed, "stress cases failed: {:?}", stress.cases);

    // Confirm 1-stage ONNX pose backend loads the manifest pose model cleanly
    let manifest: Manifest =
        serde_json::from_str(&fs::read_to_string(bundle_dir.join("manifest.json")).expect("read manifest"))
            .expect("parse manifest");
    let pose_h = manifest.models.pose.input_size.get(2).copied().unwrap_or(256);
    let pose_w = manifest.models.pose.input_size.get(3).copied().unwrap_or(256);
    let _pose = OneStageOnnxPoseBackend::load(
        &bundle_dir.join(&manifest.models.pose.path),
        "bundle_pose",
        &manifest.models.pose.version,
        manifest.skeleton_id,
        pose_w,
        pose_h,
        OneStageFormat::SimpleKeypoints,
    )
    .expect("load bundle pose model");
}
