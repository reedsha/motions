//! Unit/integration tests for contracts, tracker, streaming buffer, angle-rule baseline, and splits.

use motions_core::{
    AngleRuleEvaluator, BRIDGE_VERSION, BoundingBox, BridgeBuffer, BridgeConfig, BridgeWindow,
    CoordinateSpace, DataContractError, DetectionCandidate, DotTable, DotTableFrame,
    DotTableHeader, ExerciseId, ExerciseSpec, Keypoint, Manifest, ManifestModels, ModelArtifact,
    MovementPhase, NotSureReason, PersonTracker, SkeletonId, Split, TrackerConfig, WindowConfig,
    assign_person_splits, build_window, compute_display_angles, joint_angle_deg,
    validate_person_splits,
};

fn valid_sha() -> String {
    "a".repeat(64)
}

fn make_coco_frame(ts_ms: u64, idx: u64) -> DotTableFrame {
    DotTableFrame {
        frame_index: idx,
        timestamp_ms: ts_ms,
        person_bbox: Some(BoundingBox::new(200.0, 100.0, 420.0, 620.0, 0.95)),
        keypoints: vec![Keypoint::new(300.0, 300.0, 0.95); SkeletonId::Coco17.num_joints()],
    }
}

fn make_window_with_pose(
    skeleton: SkeletonId,
    coords: Vec<[f32; 2]>,
    torso_angle_rad: f32,
    not_sure_reasons: Vec<NotSureReason>,
) -> BridgeWindow {
    let k = skeleton.num_joints();
    BridgeWindow {
        bridge_version: BRIDGE_VERSION.to_string(),
        skeleton_id: skeleton,
        end_timestamp_ms: 5000,
        window_config: WindowConfig::default(),
        coords: vec![coords],
        visibility: vec![vec![1.0; k]],
        torso_angle_rad: vec![torso_angle_rad],
        torso_angle_valid: vec![true],
        scale_px: 120.0,
        raw_scale_px: 120.0,
        not_sure_reasons,
    }
}

fn make_squat_pose(knee_deg: f32, torso_tilt_deg: f32, asymmetry_deg: f32) -> BridgeWindow {
    let sk = SkeletonId::Coco17;
    let mut c = vec![[0.0, 0.0]; sk.num_joints()];
    let tilt = torso_tilt_deg.to_radians();
    // Shoulders tilted forward relative to vertical (-y)
    let sh_x = tilt.sin();
    let sh_y = -tilt.cos();
    c[5] = [sh_x + 0.1, sh_y];
    c[6] = [sh_x - 0.1, sh_y];
    c[11] = [0.1, 0.0];
    c[12] = [-0.1, 0.0];

    let mut place_leg = |hip: usize, knee: usize, ankle: usize, target_knee_deg: f32| {
        let hx = c[hip][0];
        let hy = c[hip][1];
        // Thigh straight down; bend shin back to realize interior angle target_knee_deg
        let kx = hx;
        let ky = hy + 0.85;
        let bend = (180.0 - target_knee_deg).to_radians();
        let ax = kx - bend.sin() * 0.80;
        let ay = ky + bend.cos() * 0.80;
        c[knee] = [kx, ky];
        c[ankle] = [ax, ay];
    };
    place_leg(11, 13, 15, knee_deg);
    place_leg(12, 14, 16, (knee_deg - asymmetry_deg).clamp(40.0, 180.0));

    make_window_with_pose(sk, c, tilt, vec![])
}

#[test]
fn dot_table_validation_catches_errors() {
    let header = DotTableHeader {
        video_id: "vid_1".into(),
        person_id: "p_1".into(),
        source_fps: 30.0,
        width: 640,
        height: 480,
        duration_ms: 1000,
        skeleton_id: SkeletonId::Coco17,
        joint_names: SkeletonId::Coco17
            .joint_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        coordinate_space: CoordinateSpace::Pixels,
        pose_model_id: "rtmo_s".into(),
        pose_model_version: "1.0.0".into(),
        pose_model_sha256: valid_sha(),
        detector_model_id: None,
        detector_model_sha256: None,
        source_joint_map: None,
        source_landmarks_sha256: None,
        source_video_sha256: None,
        extraction_config_fingerprint: None,
    };
    let dt = DotTable {
        header: header.clone(),
        frames: vec![make_coco_frame(0, 0), make_coco_frame(33, 1)],
    };
    assert!(dt.validate().is_ok());

    let mut bad_sha = dt.clone();
    bad_sha.header.pose_model_sha256 = "ABC".into();
    assert!(matches!(bad_sha.validate(), Err(DataContractError::InvalidSha256 { .. })));

    let mut bad_ts = dt.clone();
    bad_ts.frames[1].timestamp_ms = 0;
    bad_ts.frames[0].timestamp_ms = 100;
    assert!(matches!(bad_ts.validate(), Err(DataContractError::NonMonotonicTimestamp { .. })));

    let mut bad_kp = dt;
    bad_kp.frames[0].keypoints.pop();
    assert!(matches!(bad_kp.validate(), Err(DataContractError::KeypointCountMismatch { .. })));
}

#[test]
fn manifest_validation_roundtrip() {
    let manifest = Manifest {
        bundle_version: "0.1.0".into(),
        bridge_version: BRIDGE_VERSION.into(),
        skeleton_id: SkeletonId::Halpe26,
        joint_names: SkeletonId::Halpe26
            .joint_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        window_config: WindowConfig::default(),
        models: ManifestModels {
            detector: None,
            pose: ModelArtifact {
                path: "pose.onnx".into(),
                version: "1.0".into(),
                sha256: valid_sha(),
                input_size: vec![1, 3, 640, 640],
                output_dim: None,
                licence_note: "Apache-2.0".into(),
            },
            judging: ModelArtifact {
                path: "movement_encoder.onnx".into(),
                version: "0.1".into(),
                sha256: valid_sha(),
                input_size: vec![1, 60, 52],
                output_dim: Some(128),
                licence_note: "internal".into(),
            },
        },
        exercises: vec![ExerciseSpec {
            id: "squat".into(),
            name: "Squat".into(),
            expected_camera_view: "side_or_45".into(),
            reference_path: None,
            fault_head_path: None,
            phase_labels: None,
        }],
        label_summary: None,
        output_spec: None,
        training_method: None,
        method_sha256: None,
        test_adaptive_reuse: None,
    };
    assert!(manifest.validate().is_ok());

    // Manifests serialized without label_summary must still parse and validate.
    let mut json_val: serde_json::Value = serde_json::to_value(&manifest).unwrap();
    assert!(json_val.get("label_summary").is_none());
    let from_legacy: Manifest = serde_json::from_value(json_val.clone()).unwrap();
    assert!(from_legacy.label_summary.is_none());
    assert!(from_legacy.validate().is_ok());

    // Typed label_summary round-trips and validates cleanly.
    let mut by_status = std::collections::BTreeMap::new();
    by_status.insert("accepted".to_string(), 4usize);
    by_status.insert("gold".to_string(), 2usize);
    let mut by_source = std::collections::BTreeMap::new();
    by_source.insert("agent".to_string(), 4usize);
    by_source.insert("dataset_expert".to_string(), 2usize);
    let mut with_summary = manifest;
    with_summary.label_summary = Some(motions_core::LabelSummary {
        total_in_index: 9,
        used_for_training: 6,
        skipped_proposed: 2,
        skipped_disputed: 1,
        counts_by_status: by_status,
        counts_by_source: by_source,
        models_used: vec!["model-a".into(), "model-b".into()],
        rubric_versions: vec!["1.0.0".into()],
        test_split_used_gold_only: true,
    });
    json_val = serde_json::to_value(&with_summary).unwrap();
    let parsed: Manifest = serde_json::from_value(json_val).unwrap();
    assert_eq!(parsed, with_summary);
    assert!(parsed.validate().is_ok());
}

#[test]
fn manifest_output_spec_validation() {
    let base = || Manifest {
        bundle_version: "0.1.0".into(),
        bridge_version: BRIDGE_VERSION.into(),
        skeleton_id: SkeletonId::Coco17,
        joint_names: SkeletonId::Coco17
            .joint_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        window_config: WindowConfig::default(),
        models: ManifestModels {
            detector: None,
            pose: ModelArtifact {
                path: "pose.onnx".into(),
                version: "1.0".into(),
                sha256: valid_sha(),
                input_size: vec![1, 3, 640, 640],
                output_dim: None,
                licence_note: "Apache-2.0".into(),
            },
            judging: ModelArtifact {
                path: "movement_encoder.onnx".into(),
                version: "0.1".into(),
                sha256: valid_sha(),
                input_size: vec![1, 60, 52],
                output_dim: Some(128),
                licence_note: "internal".into(),
            },
        },
        exercises: vec![],
        label_summary: None,
        output_spec: None,
        training_method: None,
        method_sha256: None,
        test_adaptive_reuse: None,
    };

    // Default OutputSpec round-trips and validates.
    let mut m = base();
    let spec = motions_core::OutputSpec::default();
    assert_eq!(spec.phase_output, "phase_logits");
    assert_eq!(spec.quality_output, "quality_logit");
    assert_eq!(spec.embedding_output, "embedding");
    assert_eq!(spec.fault_output_name, "joint_fault_logits");
    assert_eq!(spec.phase_labels, vec!["rest", "initiating", "peak", "returning"]);
    assert_eq!(spec.fault_labels.len(), 12);
    m.output_spec = Some(spec);
    assert!(m.validate().is_ok());

    // Optional fields are skipped when None / serialization stays legacy-shaped.
    let json_val = serde_json::to_value(base()).unwrap();
    for key in ["output_spec", "training_method", "method_sha256", "test_adaptive_reuse"] {
        assert!(json_val.get(key).is_none(), "{key} should be skipped when None");
    }

    // Reject unsupported output_spec_version.
    let mut m_bad_ver = base();
    m_bad_ver.output_spec = Some(motions_core::OutputSpec {
        output_spec_version: 2,
        ..Default::default()
    });
    assert!(m_bad_ver.validate().is_err());

    // Reject empty tensor name.
    let mut m_empty_name = base();
    m_empty_name.output_spec = Some(motions_core::OutputSpec {
        phase_output: "  ".into(),
        ..Default::default()
    });
    assert!(m_empty_name.validate().is_err());

    // Reject wrong phase label count.
    let mut m_phase = base();
    m_phase.output_spec = Some(motions_core::OutputSpec {
        phase_labels: vec!["rest".into(), "peak".into()],
        ..Default::default()
    });
    assert!(m_phase.validate().is_err());

    // Reject empty phase label string.
    let mut m_empty_phase = base();
    m_empty_phase.output_spec = Some(motions_core::OutputSpec {
        phase_labels: vec![
            "rest".into(),
            "".into(),
            "peak".into(),
            "returning".into(),
        ],
        ..Default::default()
    });
    assert!(m_empty_phase.validate().is_err());

    // Reject empty fault labels and duplicates.
    let mut m_fault_empty = base();
    m_fault_empty.output_spec = Some(motions_core::OutputSpec {
        fault_labels: Vec::new(),
        ..Default::default()
    });
    assert!(m_fault_empty.validate().is_err());

    let mut m_fault_dup = base();
    m_fault_dup.output_spec = Some(motions_core::OutputSpec {
        fault_labels: vec!["a".into(), "b".into(), "a".into()],
        ..Default::default()
    });
    assert!(m_fault_dup.validate().is_err());
}

#[test]
fn person_tracker_stays_locked_and_recovers() {
    let mut tracker = PersonTracker::new(TrackerConfig::default());
    let patient = DetectionCandidate {
        bbox: BoundingBox::new(220.0, 120.0, 420.0, 600.0, 0.95),
        keypoints: None,
    };
    let small_reflection = DetectionCandidate {
        bbox: BoundingBox::new(20.0, 20.0, 70.0, 140.0, 0.99),
        keypoints: None,
    };
    let u0 = tracker.update(&[small_reflection, patient.clone()], 640, 720);
    assert_eq!(u0.selected_index, Some(1));
    assert!(u0.next_crop_box.is_some());

    // Bystander crosses elsewhere; tracker stays on patient
    let bystander = DetectionCandidate {
        bbox: BoundingBox::new(0.0, 100.0, 180.0, 620.0, 0.98),
        keypoints: None,
    };
    let moved_patient = DetectionCandidate {
        bbox: BoundingBox::new(228.0, 122.0, 428.0, 602.0, 0.92),
        keypoints: None,
    };
    let u1 = tracker.update(&[bystander, moved_patient], 640, 720);
    assert_eq!(u1.selected_index, Some(1));
    assert_eq!(u1.missed_frames, 0);

    // Brief occlusion keeps crop box and asks to run detector
    let u_miss = tracker.update(&[], 640, 720);
    assert_eq!(u_miss.selected_index, None);
    assert!(u_miss.should_run_detector);
    assert!(u_miss.next_crop_box.is_some());

    // Long dropout resets the active track
    for _ in 0..20 {
        tracker.update(&[], 640, 720);
    }
    let u_reset = tracker.update(&[], 640, 720);
    assert!(u_reset.next_crop_box.is_none());
}

#[test]
fn bridge_buffer_matches_build_window() {
    let cfg = BridgeConfig::default();
    let mut buf = BridgeBuffer::new(
        640,
        720,
        SkeletonId::Coco17,
        CoordinateSpace::Pixels,
        cfg.clone(),
    );
    let mut frames = Vec::new();
    for i in 0..=50u64 {
        let f = make_coco_frame(i * 100, i);
        frames.push(f.clone());
        buf.push(f);
    }
    let streamed = buf.build_latest(Some(0.0)).expect("window");
    let batch = build_window(
        &frames,
        640,
        720,
        SkeletonId::Coco17,
        CoordinateSpace::Pixels,
        5000,
        Some(0.0),
        &cfg,
    );
    assert_eq!(streamed, batch);
}

#[test]
fn joint_angle_math_and_display_angles() {
    let deg = joint_angle_deg([0.0, 1.0], [0.0, 0.0], [1.0, 0.0]).expect("90 deg");
    assert!((deg - 90.0).abs() < 1e-3);
    assert!(joint_angle_deg([0.0, 0.0], [0.0, 0.0], [1.0, 0.0]).is_none());

    let mut kps = vec![Keypoint::new(0.0, 0.0, 0.95); SkeletonId::Coco17.num_joints()];
    kps[11] = Keypoint::new(0.0, 0.0, 0.95);
    kps[13] = Keypoint::new(0.0, 100.0, 0.95);
    kps[15] = Keypoint::new(100.0, 100.0, 0.95);
    let angles = compute_display_angles(&kps, SkeletonId::Coco17, 0.30);
    assert!((angles.left_knee_deg.expect("left knee") - 90.0).abs() < 1e-2);
}

#[test]
fn squat_baseline_counts_two_reps_and_suppresses_not_sure() {
    let mut eval = AngleRuleEvaluator::new(ExerciseId::Squat);
    let seq = [165.0, 130.0, 95.0, 125.0, 162.0, 135.0, 92.0, 120.0, 160.0];
    for &k in &seq {
        let out = eval.evaluate_window(&make_squat_pose(k, 15.0, 0.0));
        assert!(!out.is_not_sure);
        assert!(out.quality_score.is_some());
    }
    assert_eq!(eval.rep_count(), 2);

    // Not-sure window must never emit a score or count a rep
    let mut not_sure = make_squat_pose(90.0, 15.0, 0.0);
    not_sure.not_sure_reasons = vec![NotSureReason::LowConfidence];
    let out_ns = eval.evaluate_window(&not_sure);
    assert!(out_ns.is_not_sure);
    assert_eq!(out_ns.phase, MovementPhase::Unknown);
    assert!(out_ns.quality_score.is_none());
    assert!(out_ns.joint_feedback.is_empty());
    assert_eq!(out_ns.rep_count, 2);

    // Form error detection (forward lean + knee asymmetry)
    let bad = eval.evaluate_window(&make_squat_pose(95.0, 58.0, 25.0));
    assert!(bad.quality_score.unwrap() < 0.9);
    assert!(bad.joint_feedback.iter().any(|f| f.joint_name == "torso"));
    assert!(bad.joint_feedback.iter().any(|f| f.joint_name.contains("knee")));
}

#[test]
fn glute_bridge_and_bird_dog_count_reps() {
    // Glute bridge: lying torso (tilt = pi/2), hips rise from ~120 deg to ~170 deg and back
    let make_bridge = |hip_deg: f32| {
        let sk = SkeletonId::Coco17;
        let mut c = vec![[0.0, 0.0]; sk.num_joints()];
        c[5] = [-1.0, 0.0];
        c[6] = [-1.0, 0.0];
        c[11] = [0.0, 0.0];
        c[12] = [0.0, 0.0];
        let a = hip_deg.to_radians();
        c[13] = [-a.cos() * 0.85, -a.sin() * 0.85];
        c[14] = c[13];
        // Ankle roughly 90 deg from knee
        c[15] = [c[13][0] + 0.5, c[13][1] + 0.6];
        c[16] = c[15];
        make_window_with_pose(sk, c, std::f32::consts::FRAC_PI_2, vec![])
    };
    let mut bridge_eval = AngleRuleEvaluator::new(ExerciseId::GluteBridge);
    for &h in &[120.0, 145.0, 168.0, 145.0, 125.0] {
        bridge_eval.evaluate_window(&make_bridge(h));
    }
    assert_eq!(bridge_eval.rep_count(), 1);

    // Bird-dog: horizontal torso (tilt = pi/2), right shoulder & left hip extend to ~170 deg
    let make_birddog = |ext_deg: f32| {
        let sk = SkeletonId::Coco17;
        let mut c = vec![[0.0, 0.0]; sk.num_joints()];
        c[5] = [-1.0, 0.0];
        c[6] = [-1.0, 0.0];
        c[11] = [0.0, 0.0];
        c[12] = [0.0, 0.0];
        let a = ext_deg.to_radians();
        // Left shoulder hangs down at 90 deg; right shoulder extends
        c[7] = [-1.0, 0.60];
        c[8] = [-1.0 + a.cos() * 0.60, a.sin() * 0.60];
        // Left hip extends; right hip stays bent near 90 deg
        c[13] = [-a.cos() * 0.85, a.sin() * 0.85];
        c[14] = [0.0, 0.85];
        make_window_with_pose(sk, c, std::f32::consts::FRAC_PI_2, vec![])
    };
    let mut bd_eval = AngleRuleEvaluator::new(ExerciseId::BirdDog);
    for &e in &[95.0, 130.0, 165.0, 130.0, 100.0] {
        bd_eval.evaluate_window(&make_birddog(e));
    }
    assert_eq!(bd_eval.rep_count(), 1);
}

#[test]
fn assign_person_splits_is_deterministic_and_leak_free() {
    let items: Vec<(String, String, String)> = (0..10)
        .flat_map(|p| {
            vec![
                (format!("v{p}_a"), format!("person_{p}"), "squat".to_string()),
                (format!("v{p}_b"), format!("person_{p}"), "glute_bridge".to_string()),
            ]
        })
        .collect();

    let s1 = assign_person_splits(&items, 0.6, 0.2, 42).expect("assign 1");
    let s2 = assign_person_splits(&items, 0.6, 0.2, 42).expect("assign 2");
    assert_eq!(s1, s2);

    let summary = validate_person_splits(&s1).expect("valid summary");
    assert_eq!(summary.total_recordings, 20);
    assert_eq!(summary.unique_people, 10);
    assert_eq!(summary.people_per_split[&Split::Train], 6);
    assert_eq!(summary.people_per_split[&Split::Val], 2);
    assert_eq!(summary.people_per_split[&Split::Test], 2);
}
