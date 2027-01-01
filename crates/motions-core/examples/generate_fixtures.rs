//! Generates shared golden JSON fixtures in `fixtures/` for `motions-core`
//! and Phase 4 `motions-py` parity testing.
//!
//! Run with: `cargo run -p motions-core --example generate_fixtures`

use std::fs;
use std::path::PathBuf;

use motions_core::{
    BoundingBox, BridgeConfig, BridgeWindow, CoordinateSpace, DotTable, DotTableFrame, DotTableHeader,
    ExerciseId, Keyframe, Keypoint, NotSureReason, RecordingRecord, RepFinderConfig, RepMetrics,
    RepSegment, SkeletonId, Split, build_window, compute_rep_metrics, find_reps, pick_keyframes,
    validate_person_splits,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BridgeFixture {
    name: String,
    description: String,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SplitsFixtureCase {
    name: String,
    description: String,
    records: Vec<RecordingRecord>,
    expect_ok: bool,
    expected_error_kind: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SplitsFixture {
    cases: Vec<SplitsFixtureCase>,
}

fn blank_keypoints(skeleton: SkeletonId) -> Vec<Keypoint> {
    vec![Keypoint::new(0.0, 0.0, 0.0); skeleton.num_joints()]
}

fn make_upright_frame(
    idx: u64,
    ts_ms: u64,
    skeleton: SkeletonId,
    hip_y_offset: f32,
    scale: f32,
    cx: f32,
    cy: f32,
) -> DotTableFrame {
    let mut kps = blank_keypoints(skeleton);
    let hip_y = cy + hip_y_offset;
    let sh_y = hip_y - scale;
    let knee_y = hip_y + 0.85 * scale - hip_y_offset * 0.5;
    let ankle_y = cy + 1.65 * scale;
    let half_w = 0.25 * scale;

    kps[0] = Keypoint::new(cx, sh_y - 0.35 * scale, 0.98); // nose
    kps[1] = Keypoint::new(cx + 0.06 * scale, sh_y - 0.40 * scale, 0.97); // l_eye
    kps[2] = Keypoint::new(cx - 0.06 * scale, sh_y - 0.40 * scale, 0.97); // r_eye
    kps[3] = Keypoint::new(cx + 0.12 * scale, sh_y - 0.36 * scale, 0.95); // l_ear
    kps[4] = Keypoint::new(cx - 0.12 * scale, sh_y - 0.36 * scale, 0.95); // r_ear
    kps[5] = Keypoint::new(cx + half_w, sh_y, 0.99); // l_shoulder
    kps[6] = Keypoint::new(cx - half_w, sh_y, 0.99); // r_shoulder
    kps[7] = Keypoint::new(cx + half_w + 0.12 * scale, sh_y + 0.60 * scale, 0.96); // l_elbow
    kps[8] = Keypoint::new(cx - half_w - 0.12 * scale, sh_y + 0.60 * scale, 0.96); // r_elbow
    kps[9] = Keypoint::new(cx + half_w + 0.18 * scale, sh_y + 1.05 * scale, 0.94); // l_wrist
    kps[10] = Keypoint::new(cx - half_w - 0.18 * scale, sh_y + 1.05 * scale, 0.94); // r_wrist
    kps[11] = Keypoint::new(cx + half_w * 0.85, hip_y, 0.99); // l_hip
    kps[12] = Keypoint::new(cx - half_w * 0.85, hip_y, 0.99); // r_hip
    kps[13] = Keypoint::new(cx + half_w * 0.95, knee_y, 0.98); // l_knee
    kps[14] = Keypoint::new(cx - half_w * 0.95, knee_y, 0.98); // r_knee
    kps[15] = Keypoint::new(cx + half_w * 0.85, ankle_y, 0.97); // l_ankle
    kps[16] = Keypoint::new(cx - half_w * 0.85, ankle_y, 0.97); // r_ankle

    if skeleton == SkeletonId::Halpe26 {
        kps[17] = Keypoint::new(cx, sh_y - 0.55 * scale, 0.96); // head
        kps[18] = Keypoint::new(cx, sh_y - 0.08 * scale, 0.98); // neck
        kps[19] = Keypoint::new(cx, hip_y, 0.99); // hip/pelvis
        kps[20] = Keypoint::new(cx + half_w * 0.90, ankle_y + 0.12 * scale, 0.92);
        kps[21] = Keypoint::new(cx - half_w * 0.90, ankle_y + 0.12 * scale, 0.92);
        kps[22] = Keypoint::new(cx + half_w * 1.05, ankle_y + 0.12 * scale, 0.90);
        kps[23] = Keypoint::new(cx - half_w * 1.05, ankle_y + 0.12 * scale, 0.90);
        kps[24] = Keypoint::new(cx + half_w * 0.80, ankle_y + 0.10 * scale, 0.91);
        kps[25] = Keypoint::new(cx - half_w * 0.80, ankle_y + 0.10 * scale, 0.91);
    }

    let bbox = BoundingBox::new(
        cx - 0.65 * scale,
        sh_y - 0.65 * scale,
        cx + 0.65 * scale,
        ankle_y + 0.18 * scale,
        0.98,
    );

    DotTableFrame {
        frame_index: idx,
        timestamp_ms: ts_ms,
        person_bbox: Some(bbox),
        keypoints: kps,
    }
}

fn make_lying_bridge_frame(idx: u64, ts_ms: u64, hip_lift: f32) -> DotTableFrame {
    let skeleton = SkeletonId::Coco17;
    let mut kps = blank_keypoints(skeleton);
    let scale = 120.0f32;
    let sh_x = 220.0f32;
    let sh_y = 480.0f32;
    let hip_x = sh_x + scale;
    let hip_y = sh_y - hip_lift;
    let knee_x = hip_x + 0.60 * scale;
    let knee_y = sh_y - 0.60 * scale;
    let ankle_x = knee_x + 0.45 * scale;
    let ankle_y = sh_y;

    kps[0] = Keypoint::new(sh_x - 36.0, sh_y - 18.0, 0.97);
    kps[1] = Keypoint::new(sh_x - 40.0, sh_y - 22.0, 0.95);
    kps[2] = Keypoint::new(sh_x - 38.0, sh_y - 20.0, 0.95);
    kps[3] = Keypoint::new(sh_x - 28.0, sh_y - 16.0, 0.94);
    kps[4] = Keypoint::new(sh_x - 26.0, sh_y - 14.0, 0.94);
    kps[5] = Keypoint::new(sh_x, sh_y - 4.0, 0.98);
    kps[6] = Keypoint::new(sh_x, sh_y + 4.0, 0.98);
    kps[7] = Keypoint::new(sh_x + 0.60 * scale, sh_y - 2.0, 0.96);
    kps[8] = Keypoint::new(sh_x + 0.60 * scale, sh_y + 6.0, 0.96);
    kps[9] = Keypoint::new(sh_x + 1.10 * scale, sh_y, 0.95);
    kps[10] = Keypoint::new(sh_x + 1.10 * scale, sh_y + 8.0, 0.95);
    kps[11] = Keypoint::new(hip_x, hip_y - 4.0, 0.98);
    kps[12] = Keypoint::new(hip_x, hip_y + 4.0, 0.98);
    kps[13] = Keypoint::new(knee_x, knee_y - 4.0, 0.97);
    kps[14] = Keypoint::new(knee_x, knee_y + 4.0, 0.97);
    kps[15] = Keypoint::new(ankle_x, ankle_y - 4.0, 0.97);
    kps[16] = Keypoint::new(ankle_x, ankle_y + 4.0, 0.97);

    DotTableFrame {
        frame_index: idx,
        timestamp_ms: ts_ms,
        person_bbox: Some(BoundingBox::new(
            sh_x - 60.0,
            knee_y - 30.0,
            ankle_x + 30.0,
            sh_y + 30.0,
            0.97,
        )),
        keypoints: kps,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepsKeyframeCase {
    n: usize,
    expected: Vec<Vec<Keyframe>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepsGoldenFixture {
    name: String,
    description: String,
    exercise: ExerciseId,
    config: RepFinderConfig,
    table: DotTable,
    expected_reps: Vec<RepSegment>,
    keyframe_cases: Vec<RepsKeyframeCase>,
    expected_metrics: Vec<RepMetrics>,
}

/// Side-view leg with exact interior knee angle `theta_deg` at the knee.
fn squat_leg_points(ax: f32, ay: f32, theta_deg: f32, shift: f32, lt: f32, ls: f32) -> ([f32; 2], [f32; 2]) {
    let th = theta_deg.to_radians();
    let d2 = lt * lt + ls * ls - 2.0 * lt * ls * th.cos();
    let d = d2.sqrt();
    let sh = shift.clamp(-0.85 * d, 0.85 * d);
    let hy = ay - (d * d - sh * sh).max(1.0).sqrt();
    let hx = ax - sh;
    let dx = ax - hx;
    let dy = ay - hy;
    let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
    let a = (lt * lt - ls * ls + dist * dist) / (2.0 * dist);
    let h = (lt * lt - a * a).max(0.0).sqrt();
    let mx = hx + a * dx / dist;
    let my = hy + a * dy / dist;
    let px = dy / dist;
    let py = -dx / dist;
    ([hx, hy], [mx + h * px, my + h * py])
}

fn make_cosine_squat_table() -> DotTable {
    let skeleton = SkeletonId::Coco17;
    let mut frames = Vec::with_capacity(270);
    for i in 0..270u64 {
        let ts = (i * 1000) / 30;
        // 3 cosine dips with period 3000 ms: bottom at t = 1500, 4500, 7500 ms.
        let phase = (ts as f32 / 3000.0) * std::f32::consts::TAU;
        // theta_mean = 172 - 40*(1 - cos(phase)): 172 deg standing, 92 deg bottom.
        let theta_mean = 172.0 - 40.0 * (1.0 - phase.cos());
        let depth = (172.0 - theta_mean) / 80.0;
        let theta_l = theta_mean - 3.0 * depth;
        let theta_r = theta_mean + 2.0 * depth;

        let ay = 600.0f32;
        let (hl, kl) = squat_leg_points(300.0, ay, theta_l, 20.0, 120.0, 115.0);
        let (hr, kr) = squat_leg_points(350.0, ay, theta_r, 24.0, 120.0, 115.0);
        let tilt = (8.0 + 0.35 * (170.0 - theta_mean)).to_radians();
        let torso = 130.0f32;
        let (tdx, tdy) = (torso * tilt.sin(), -torso * tilt.cos());
        let sl = [hl[0] + tdx, hl[1] + tdy];
        let sr = [hr[0] + tdx, hr[1] + tdy];
        let mx = (sl[0] + sr[0]) * 0.5;
        let my = (sl[1] + sr[1]) * 0.5;
        let nose = [mx + 20.0 * tilt.sin(), my - 32.0 * tilt.cos()];

        let mut kps = vec![Keypoint::new(0.0, 0.0, 0.98); skeleton.num_joints()];
        kps[0] = Keypoint::new(nose[0], nose[1], 0.98);
        kps[1] = Keypoint::new(nose[0] + 6.0, nose[1] - 5.0, 0.97);
        kps[2] = Keypoint::new(nose[0] - 6.0, nose[1] - 5.0, 0.97);
        kps[3] = Keypoint::new(nose[0] + 11.0, nose[1] + 2.0, 0.97);
        kps[4] = Keypoint::new(nose[0] - 11.0, nose[1] + 2.0, 0.97);
        kps[5] = Keypoint::new(sl[0], sl[1], 0.99);
        kps[6] = Keypoint::new(sr[0], sr[1], 0.99);
        kps[7] = Keypoint::new(sl[0] + 26.0, sl[1] + 52.0, 0.96);
        kps[8] = Keypoint::new(sr[0] + 24.0, sr[1] + 52.0, 0.96);
        kps[9] = Keypoint::new(sl[0] + 56.0, sl[1] + 88.0, 0.95);
        kps[10] = Keypoint::new(sr[0] + 54.0, sr[1] + 88.0, 0.95);
        kps[11] = Keypoint::new(hl[0], hl[1], 0.99);
        kps[12] = Keypoint::new(hr[0], hr[1], 0.99);
        kps[13] = Keypoint::new(kl[0], kl[1], 0.98);
        kps[14] = Keypoint::new(kr[0], kr[1], 0.98);
        kps[15] = Keypoint::new(300.0, ay, 0.98);
        kps[16] = Keypoint::new(350.0, ay, 0.98);

        let (mut x1, mut y1, mut x2, mut y2) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for kp in &kps {
            x1 = x1.min(kp.x);
            y1 = y1.min(kp.y);
            x2 = x2.max(kp.x);
            y2 = y2.max(kp.y);
        }

        frames.push(DotTableFrame {
            frame_index: i,
            timestamp_ms: ts,
            person_bbox: Some(BoundingBox::new(x1 - 15.0, y1 - 15.0, x2 + 15.0, y2 + 15.0, 0.98)),
            keypoints: kps,
        });
    }

    DotTable {
        header: DotTableHeader {
            video_id: "fixture_squat_3dips".to_string(),
            person_id: "fixture_person_squat".to_string(),
            source_fps: 30.0,
            width: 640,
            height: 720,
            duration_ms: 9000,
            skeleton_id: skeleton,
            joint_names: skeleton.joint_names().iter().map(|s| s.to_string()).collect(),
            coordinate_space: CoordinateSpace::Pixels,
            pose_model_id: "fixture_pose_movenet17".to_string(),
            pose_model_version: "1.0.0".to_string(),
            pose_model_sha256: "a".repeat(64),
            detector_model_id: None,
            detector_model_sha256: None,
            source_joint_map: None,
            source_landmarks_sha256: None,
            source_video_sha256: None,
            extraction_config_fingerprint: None,
        },
        frames,
    }
}

fn write_fixture(path: &PathBuf, fixture: &BridgeFixture) {
    let json = serde_json::to_string_pretty(fixture).expect("serialize fixture");
    fs::write(path, format!("{json}\n")).expect("write fixture file");
    println!("wrote {}", path.display());
}

fn main() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures");
    fs::create_dir_all(&out_dir).expect("create fixtures directory");

    let cfg = BridgeConfig::default();

    // 1. Normal upright squat (Halpe-26)
    {
        let mut frames = Vec::new();
        for i in 0..=50u64 {
            let ts = i * 100;
            let phase = (i as f32 / 50.0) * std::f32::consts::TAU;
            let hip_drop = 20.0 * (1.0 - phase.cos()) * 0.5;
            frames.push(make_upright_frame(i, ts, SkeletonId::Halpe26, hip_drop, 120.0, 320.0, 360.0));
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Halpe26,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        assert!(expected.not_sure_reasons.is_empty(), "fixture 01 should be sure");
        assert!((expected.scale_px - 120.0).abs() < 8.0, "scale_px={}", expected.scale_px);
        assert_eq!(expected.coords[0][19], [0.0, 0.0]);
        write_fixture(
            &out_dir.join("bridge_01_normal_squat_halpe26.json"),
            &BridgeFixture {
                name: "bridge_01_normal_squat_halpe26".to_string(),
                description: "Clean upright squat in Halpe-26 pixels with default 5000 ms / 60 step window.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Halpe26,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.0),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 2. Lying glute bridge (COCO-17) — gravity preserved
    {
        let mut frames = Vec::new();
        for i in 0..=50u64 {
            let ts = i * 100;
            let phase = (i as f32 / 50.0) * std::f32::consts::TAU;
            let hip_lift = 10.0 * (1.0 - phase.cos()) * 0.5;
            frames.push(make_lying_bridge_frame(i, ts, hip_lift));
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.01),
            &cfg,
        );
        assert!(expected.not_sure_reasons.is_empty(), "fixture 02 should be sure: {:?}", expected.not_sure_reasons);
        let mean_abs_angle = expected
            .torso_angle_rad
            .iter()
            .map(|a| a.abs())
            .sum::<f32>()
            / expected.torso_angle_rad.len() as f32;
        assert!((mean_abs_angle - std::f32::consts::FRAC_PI_2).abs() < 0.25, "angle={mean_abs_angle}");
        write_fixture(
            &out_dir.join("bridge_02_lying_glute_bridge_coco17.json"),
            &BridgeFixture {
                name: "bridge_02_lying_glute_bridge_coco17".to_string(),
                description: "Side-view lying glute bridge (COCO-17) proving gravity/horizon orientation is preserved.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.01),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 3. Variable FPS (15/30/60 fps jitter) with linear wrist drift
    {
        let mut timestamps = Vec::new();
        let mut t = 0u64;
        let deltas = [67u64, 33, 17, 16, 66, 34, 17];
        let mut d_idx = 0usize;
        while t < 5000 {
            timestamps.push(t);
            t += deltas[d_idx % deltas.len()];
            d_idx += 1;
        }
        timestamps.push(5000);

        let frames: Vec<DotTableFrame> = timestamps
            .iter()
            .enumerate()
            .map(|(i, &ts)| {
                let mut f = make_upright_frame(i as u64, ts, SkeletonId::Coco17, 0.0, 120.0, 320.0, 360.0);
                // Move left wrist horizontally at constant velocity: +0.01 px/ms
                f.keypoints[9].x = 320.0 + 30.0 + 0.01 * ts as f32;
                f
            })
            .collect();

        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        assert!(expected.not_sure_reasons.is_empty(), "fixture 03 should be sure");
        write_fixture(
            &out_dir.join("bridge_03_variable_fps_resampling.json"),
            &BridgeFixture {
                name: "bridge_03_variable_fps_resampling".to_string(),
                description: "Mixed 15/30/60 fps irregular timestamps of linear wrist motion proving clock-time resampling.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.0),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 4. Missing hips + foreshortened (~2 px) torso — scale remains stable
    {
        let mut frames = Vec::new();
        for i in 0..=50u64 {
            let ts = i * 100;
            let mut f = make_upright_frame(i, ts, SkeletonId::Coco17, 0.0, 120.0, 320.0, 360.0);
            // Collapse torso vertically to ~2 px (extreme foreshortening)
            let sh_y = 358.0;
            let hip_y = 360.0;
            f.keypoints[5].y = sh_y;
            f.keypoints[6].y = sh_y;
            f.keypoints[11].y = hip_y;
            f.keypoints[12].y = hip_y;
            // Make both hips missing (score = 0.0)
            f.keypoints[11].score = 0.0;
            f.keypoints[12].score = 0.0;
            // Keep limbs full anatomical size relative to scale 120
            f.keypoints[13].y = hip_y + 0.85 * 120.0;
            f.keypoints[14].y = hip_y + 0.85 * 120.0;
            f.keypoints[15].y = hip_y + 1.65 * 120.0;
            f.keypoints[16].y = hip_y + 1.65 * 120.0;
            frames.push(f);
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        assert!(expected.scale_px.is_finite() && expected.scale_px >= 90.0, "scale_px={}", expected.scale_px);
        write_fixture(
            &out_dir.join("bridge_04_missing_hips_foreshortened_torso.json"),
            &BridgeFixture {
                name: "bridge_04_missing_hips_foreshortened_torso".to_string(),
                description: "Missing hips (score 0.0) and ~2 px foreshortened torso; multi-bone median stays stable with no NaN/Inf.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.0),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 5. Clipped edges & tiny person
    {
        let mut frames = Vec::new();
        for i in 0..=50u64 {
            let ts = i * 100;
            let f = make_upright_frame(i, ts, SkeletonId::Coco17, 0.0, 22.0, 12.0, 40.0);
            frames.push(f);
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        assert!(expected.not_sure_reasons.contains(&NotSureReason::ClippedEdge));
        assert!(expected.not_sure_reasons.contains(&NotSureReason::PersonTooSmall));
        write_fixture(
            &out_dir.join("bridge_05_clipped_edges_and_small_person.json"),
            &BridgeFixture {
                name: "bridge_05_clipped_edges_and_small_person".to_string(),
                description: "Tiny person clipped against image border triggering clipped_edge and person_too_small.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.0),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 6. Limb-swap spike & tilted camera
    {
        let mut frames = Vec::new();
        for i in 0..=50u64 {
            let ts = i * 100;
            let mut f = make_upright_frame(i, ts, SkeletonId::Coco17, 0.0, 120.0, 320.0, 360.0);
            // Wide stance so swapping left/right knees & ankles causes a clear swap spike
            f.keypoints[13].x = 320.0 + 70.0;
            f.keypoints[14].x = 320.0 - 70.0;
            f.keypoints[15].x = 320.0 + 95.0;
            f.keypoints[16].x = 320.0 - 95.0;
            if (25..=27).contains(&i) {
                f.keypoints.swap(13, 14);
                f.keypoints.swap(15, 16);
            }
            frames.push(f);
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.40),
            &cfg,
        );
        assert!(expected.not_sure_reasons.contains(&NotSureReason::CameraTilted));
        assert!(expected.not_sure_reasons.contains(&NotSureReason::LargeJump));
        write_fixture(
            &out_dir.join("bridge_06_limb_swap_spike_and_tilted_camera.json"),
            &BridgeFixture {
                name: "bridge_06_limb_swap_spike_and_tilted_camera".to_string(),
                description: "Mid-window left/right leg swap plus 0.40 rad camera tilt triggering large_jump and camera_tilted.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.40),
                config: cfg.clone(),
                frames,
                expected,
            },
        );
    }

    // 7. Insufficient history & low confidence
    {
        let mut frames = Vec::new();
        for i in 0..=12u64 {
            let ts = 3800 + i * 100;
            let mut f = make_upright_frame(i, ts, SkeletonId::Coco17, 0.0, 120.0, 320.0, 360.0);
            for kp in &mut f.keypoints[5..=14] {
                kp.score = 0.10;
            }
            frames.push(f);
        }
        let expected = build_window(
            &frames,
            640,
            720,
            SkeletonId::Coco17,
            CoordinateSpace::Pixels,
            5000,
            Some(0.0),
            &cfg,
        );
        assert!(expected.not_sure_reasons.contains(&NotSureReason::LowConfidence));
        assert!(expected.not_sure_reasons.contains(&NotSureReason::InsufficientHistory));
        write_fixture(
            &out_dir.join("bridge_07_insufficient_history_and_low_confidence.json"),
            &BridgeFixture {
                name: "bridge_07_insufficient_history_and_low_confidence".to_string(),
                description: "Short 1200 ms clip with low-confidence core joints triggering low_confidence and insufficient_history.".to_string(),
                frame_width: 640,
                frame_height: 720,
                skeleton_id: SkeletonId::Coco17,
                coordinate_space: CoordinateSpace::Pixels,
                end_timestamp_ms: 5000,
                camera_roll_rad: Some(0.0),
                config: cfg,
                frames,
                expected,
            },
        );
    }

    // 8. Splits golden fixture
    let splits_fixture = SplitsFixture {
        cases: vec![
            SplitsFixtureCase {
                name: "valid_person_splits".to_string(),
                description: "Each person_id belongs to exactly one split partition.".to_string(),
                records: vec![
                    RecordingRecord { video_id: "v1".into(), person_id: "p1".into(), exercise_id: "squat".into(), split: Split::Train },
                    RecordingRecord { video_id: "v2".into(), person_id: "p1".into(), exercise_id: "glute_bridge".into(), split: Split::Train },
                    RecordingRecord { video_id: "v3".into(), person_id: "p2".into(), exercise_id: "squat".into(), split: Split::Val },
                    RecordingRecord { video_id: "v4".into(), person_id: "p3".into(), exercise_id: "bird_dog".into(), split: Split::Test },
                ],
                expect_ok: true,
                expected_error_kind: None,
            },
            SplitsFixtureCase {
                name: "person_leakage_across_splits".to_string(),
                description: "p1 appears in both train and test; must fail hard.".to_string(),
                records: vec![
                    RecordingRecord { video_id: "v1".into(), person_id: "p1".into(), exercise_id: "squat".into(), split: Split::Train },
                    RecordingRecord { video_id: "v2".into(), person_id: "p1".into(), exercise_id: "squat".into(), split: Split::Test },
                ],
                expect_ok: false,
                expected_error_kind: Some("person_leakage".to_string()),
            },
            SplitsFixtureCase {
                name: "empty_person_id".to_string(),
                description: "Blank person_id must fail hard.".to_string(),
                records: vec![
                    RecordingRecord { video_id: "v1".into(), person_id: "  ".into(), exercise_id: "squat".into(), split: Split::Train },
                ],
                expect_ok: false,
                expected_error_kind: Some("empty_person_id".to_string()),
            },
        ],
    };

    // Sanity check split expectations
    assert!(validate_person_splits(&splits_fixture.cases[0].records).is_ok());
    assert!(validate_person_splits(&splits_fixture.cases[1].records).is_err());
    assert!(validate_person_splits(&splits_fixture.cases[2].records).is_err());

    let splits_path = out_dir.join("splits_golden.json");
    let splits_json = serde_json::to_string_pretty(&splits_fixture).expect("serialize splits fixture");
    fs::write(&splits_path, format!("{splits_json}\n")).expect("write splits fixture");
    println!("wrote {}", splits_path.display());

    // 9. Offline rep finder / keyframes / metrics golden fixture
    {
        let table = make_cosine_squat_table();
        table.validate().expect("valid golden squat dot table");
        let exercise = ExerciseId::Squat;
        let config = RepFinderConfig::default();
        let expected_reps = find_reps(&table, exercise, &config);
        assert_eq!(
            expected_reps.len(),
            3,
            "golden squat fixture must yield 3 reps: {expected_reps:#?}"
        );
        let keyframe_cases: Vec<RepsKeyframeCase> = [5usize, 9, 12]
            .into_iter()
            .map(|n| RepsKeyframeCase {
                n,
                expected: expected_reps
                    .iter()
                    .map(|seg| {
                        pick_keyframes(seg, &table.frames, table.header.skeleton_id, &config, n)
                    })
                    .collect(),
            })
            .collect();
        let expected_metrics: Vec<RepMetrics> = expected_reps
            .iter()
            .map(|seg| compute_rep_metrics(seg, &table.frames, table.header.skeleton_id, &config))
            .collect();

        let fixture = RepsGoldenFixture {
            name: "reps_squat_3_cosine_dips_coco17".to_string(),
            description: "Three cosine squat dips (172->92->172 deg) at 30 fps in COCO-17 pixel geometry with slight left/right asymmetry, testing rep segmentation, keyframes at n=5/9/12, and per-rep metrics.".to_string(),
            exercise,
            config,
            table,
            expected_reps,
            keyframe_cases,
            expected_metrics,
        };
        let path = out_dir.join("reps_golden.json");
        let json = serde_json::to_string_pretty(&fixture).expect("serialize reps fixture");
        fs::write(&path, format!("{json}\n")).expect("write reps fixture");
        println!("wrote {}", path.display());
    }
}
