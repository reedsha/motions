//! `motions-infer` CLI: extract dot tables, run mini-clip shootouts, verify/benchmark
//! shipping bundles, and run Phase 5 stress tests.

use std::fs;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use motions_core::{SkeletonId, TrackerConfig};
use motions_inference::{
    OneStageFormat, OneStageOnnxPoseBackend, PoseBackend, benchmark_bundle, extract_dot_table,
    run_shootout, run_stress_suite, verify_bundle, write_dot_table,
};

#[derive(Debug, Parser)]
#[command(name = "motions-infer", about = "Local ONNX pose & judging CLI for motions")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Extract a checksummed dot table from a local video file.
    Extract {
        #[arg(long)]
        video: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        person_id: String,
        #[arg(long, default_value = "clip_0")]
        video_id: String,
        #[arg(long)]
        pose_model: PathBuf,
        #[arg(long, default_value = "256")]
        input_size: usize,
        #[arg(long)]
        max_frames: Option<usize>,
    },
    /// Run seeing-model shootout on one or more local mini-clips.
    Shootout {
        #[arg(long, num_args = 1..)]
        clips: Vec<PathBuf>,
        #[arg(long = "pose-model", required = true, num_args = 1..)]
        pose_models: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        max_frames: Option<usize>,
    },
    /// Verify a shipping bundle's manifest, SHA-256 checksums, and ONNX smoke inference.
    VerifyBundle {
        #[arg(long, default_value = "bundle")]
        bundle: PathBuf,
    },
    /// Benchmark pose, bridge, and judging latency on host CPU.
    BenchBundle {
        #[arg(long, default_value = "bundle")]
        bundle: PathBuf,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run automated Phase 5 stress tests against bridge, tracker, and optional bundle.
    StressTest {
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Extract {
            video,
            out,
            person_id,
            video_id,
            pose_model,
            input_size,
            max_frames,
        } => {
            let mut backend = OneStageOnnxPoseBackend::load(
                &pose_model,
                "onnx_pose",
                "1.0.0",
                SkeletonId::Coco17,
                input_size,
                input_size,
                OneStageFormat::SimpleKeypoints,
            )?;
            let (table, total_ms, skipped) = extract_dot_table(
                &video,
                &video_id,
                &person_id,
                &mut backend,
                TrackerConfig::default(),
                max_frames,
            )?;
            write_dot_table(&out, &table)?;
            println!(
                "Extracted {} frames to {} ({:.1} ms total, {} detector skips)",
                table.frames.len(),
                out.display(),
                total_ms,
                skipped
            );
        }
        Commands::Shootout {
            clips,
            pose_models,
            out,
            max_frames,
        } => {
            let mut backends: Vec<Box<dyn PoseBackend>> = Vec::with_capacity(pose_models.len());
            for (idx, path) in pose_models.iter().enumerate() {
                let model_id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("onnx_pose_{idx}"));
                backends.push(Box::new(OneStageOnnxPoseBackend::load(
                    path,
                    &model_id,
                    "1.0.0",
                    SkeletonId::Coco17,
                    256,
                    256,
                    OneStageFormat::SimpleKeypoints,
                )?));
            }
            let results = run_shootout(&clips, &mut backends, max_frames)?;
            let json = serde_json::to_string_pretty(&results)?;
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, format!("{json}\n"))?;
            }
            println!("{json}");
        }
        Commands::VerifyBundle { bundle } => {
            let report = verify_bundle(&bundle)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::BenchBundle { bundle, iters, out } => {
            let report = benchmark_bundle(&bundle, iters)?;
            let json = serde_json::to_string_pretty(&report)?;
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, format!("{json}\n"))?;
            }
            println!("{json}");
        }
        Commands::StressTest { bundle, out } => {
            let report = run_stress_suite(bundle.as_deref())?;
            let json = serde_json::to_string_pretty(&report)?;
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, format!("{json}\n"))?;
            }
            println!("{json}");
            if !report.all_passed {
                anyhow::bail!("one or more stress test cases failed");
            }
        }
    }
    Ok(())
}
