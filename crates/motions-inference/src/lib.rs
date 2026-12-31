//! `motions-inference` — Rust ONNX Runtime inference engine (`ort`), `ffmpeg`
//! frame decoding, checksummed dot-table persistence, seeing-model shootout,
//! shipping-bundle verification/benchmarking, and Phase 5 stress tests.

pub mod bundle;
pub mod checksum;
pub mod dot_table;
pub mod judging;
pub mod pose;
pub mod shootout;
pub mod stress;
pub mod video;

use std::sync::OnceLock;

/// Returns a process-wide ONNX Runtime [`ort::environment::Environment`].
pub fn ort_env() -> &'static ort::environment::Environment {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::environment::init()
            .build()
            .expect("initialize ONNX Runtime environment")
    })
}

/// Converts an `ort::Result<T>` (including non-Send builder errors) into `anyhow::Result<T>`.
pub(crate) fn ort_err<T, R>(res: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    res.map_err(|e| anyhow::anyhow!("{e}"))
}

pub use bundle::{
    BenchmarkTiming, BundleBenchmarkReport, BundleVerificationReport, ParityProbe,
    ParityProbeCase, benchmark_bundle, parity_tolerance_ok, verify_bundle,
};
pub use checksum::{sha256_bytes, sha256_file, verify_sha256_file};
pub use dot_table::{read_dot_table, write_dot_table};
pub use judging::{
    ExerciseReference, JudgingOutput, NamedFaultScore, OnnxJudgingBackend, RawJudgingTensors,
    ReferenceLibrary, RepPhaseCounter, JOINT_FAULT_NAMES,
};
pub use pose::{
    OneStageFormat, OneStageOnnxPoseBackend, PoseBackend, PoseFrameResult, PoseModelInfo,
    TwoStageOnnxPoseBackend, extract_dot_table, extract_dot_table_with_joint_map,
    inspect_onnx_input_size, remap_keypoints_with_joint_map,
};
pub use shootout::{ShootoutMetrics, evaluate_dot_table_stability, run_shootout};
pub use stress::{StressCaseResult, StressReport, run_stress_suite};
pub use video::{
    DecodedFrame, LetterboxTransform, VideoMetadata, configure_hidden_command,
    crop_and_resize_rgb, find_ffmpeg_binary, find_ffprobe_binary, find_media_tool_in,
    letterbox_rgb, probe_frame_timestamps_ms, probe_video, read_video_frames,
    resize_rgb_bilinear, rgb_to_nchw_f32,
};
