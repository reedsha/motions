//! `motions` — self-contained CLI, MCP server, and interactive TUI for `motions-lab`.
//!
//! One-shot commands write exactly one JSON document to stdout by default
//! (pass `--human` for readable tables) and exit with stable codes:
//! 0 success, 1 API error or failed/timed-out job, 2 usage error,
//! 3 server unreachable. Running bare `motions` in an interactive terminal
//! opens the full-screen terminal UI (`motions tui`).

pub mod human;
pub mod tui;

pub use motions_workbench::{
    ExitClass, MotionsClient, autostart, client, exit_code, guide, mcp, mcp_install, path_install,
    service, set_dotted_key, updater,
};

use std::ffi::OsString;
use std::io::{IsTerminal as _, Read};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::{CommandFactory as _, Parser, Subcommand, error::ErrorKind};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::client::{Client, ClientError, encode_path_segment};

#[derive(Debug, Parser)]
#[command(
    name = "motions",
    version,
    about = "CLI & interactive terminal UI for the local motions-lab workbench",
    after_help = "New to motions-lab? Run `motions guide --human` (or `motions guide` for JSON) for the full overview, quickstart, labeling, and troubleshooting manual."
)]
pub struct Cli {
    /// Workbench base URL (defaults to MOTIONS_SERVER, server.json discovery, or http://127.0.0.1:8765).
    #[arg(long, global = true)]
    pub server: Option<String>,
    /// Actor name recorded in the server audit log (defaults to MOTIONS_ACTOR or agent:unknown).
    #[arg(long, global = true)]
    pub actor: Option<String>,
    /// Disable automatic startup of the local motions server (also MOTIONS_NO_AUTOSTART=1).
    #[arg(long, global = true)]
    pub no_autostart: bool,
    /// Print readable tables/summaries instead of raw JSON (for interactive human use).
    #[arg(long, global = true, default_value_t = false)]
    pub human: bool,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Show pipeline steps and the exact next command to run.
    Status,
    /// Show workbench server health.
    Health,
    /// Show the full project index.
    Index,
    /// Import, list, or update videos.
    Videos {
        #[command(subcommand)]
        command: VideosCommand,
    },
    /// Import public datasets from a JSON manifest.
    Dataset {
        #[command(subcommand)]
        command: DatasetCommand,
    },
    /// Extract body-dot tables from videos.
    Extract {
        /// Video ID(s) to extract (repeat flag or comma-separate; defaults to all videos).
        #[arg(long = "video-id", alias = "video-ids", value_delimiter = ',')]
        video_ids: Vec<String>,
        /// Optional override path to a local ONNX pose model.
        #[arg(long)]
        pose_model_path: Option<String>,
        /// Skip videos whose dot table already exists on disk.
        #[arg(long)]
        skip_existing: bool,
        /// Wait for the background job to finish and print the final job record.
        #[arg(long)]
        wait: bool,
        /// Maximum seconds to wait when --wait is set.
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Assign dataset splits.
    Splits {
        #[command(subcommand)]
        command: SplitsCommand,
    },
    /// Train, benchmark, and export a versioned judging bundle snapshot.
    Train {
        #[arg(long)]
        epochs: Option<u32>,
        /// Promote the new snapshot to live bundle/ even if its locked-test score is lower than the current champion.
        #[arg(long)]
        force_promote: bool,
        #[arg(long)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Inspect, promote/roll back, or delete versioned training runs.
    Runs {
        #[command(subcommand)]
        command: RunsCommand,
    },
    /// List, inspect, or wait on background jobs.
    Jobs {
        #[command(subcommand)]
        command: JobsCommand,
    },
    /// Download, register, or select seeing models.
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// List, create, or delete rep labels.
    Labels {
        #[command(subcommand)]
        command: LabelsCommand,
    },
    /// Propose rep evidence task cards, list them, or download card files.
    Reps {
        #[command(subcommand)]
        command: RepsCommand,
    },
    /// List or inspect versioned exercise rubrics.
    Rubrics {
        #[command(subcommand)]
        command: RubricsCommand,
    },
    /// Pull, submit, and resolve labels through the consensus label queue.
    Label {
        #[command(subcommand)]
        command: LabelCommand,
    },
    /// Verify or load an ONNX bundle.
    Bundle {
        #[command(subcommand)]
        command: BundleCommand,
    },
    /// Read the latest benchmark report.
    Benchmark,
    /// Inspect, preview, update, or reset workbench settings.
    Settings {
        #[command(subcommand)]
        command: SettingsCommand,
    },
    /// Read recent entries from the server audit log.
    Log {
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Run a JSON-RPC 2.0 stdio MCP server for AI agents (default when no subcommand is given),
    /// or inspect/install/uninstall `motions` MCP in local AI agent configs.
    Mcp {
        /// Optional MCP management subcommand (`status`, `install`, `uninstall`). Omit to run stdio MCP server.
        #[command(subcommand)]
        action: Option<McpCommand>,
        /// Explicit path to `motions` (or legacy `motions-workbench`) binary (also MOTIONS_WORKBENCH_BIN).
        #[arg(long)]
        workbench_bin: Option<PathBuf>,
        /// Explicit repo/resource directory containing `ui/` and `rubrics/` (also MOTIONS_REPO_ROOT).
        #[arg(long)]
        repo_root: Option<PathBuf>,
        /// Explicit persistent data directory for auto-started server (also MOTIONS_DATA_DIR).
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Run the local HTTP/WebSocket/MCP server (and embedded offline browser UI) directly in-process.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Fall back to an ephemeral free loopback port if `--port` is already in use.
        #[arg(long, default_value_t = false)]
        port_fallback: bool,
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        ui_dir: Option<PathBuf>,
        #[arg(long)]
        bundle_dir: Option<PathBuf>,
        /// Disable automatic per-user `PATH` registration on server startup.
        #[arg(long, default_value_t = false)]
        no_auto_path: bool,
    },
    /// Manage the shared local `motions` engine (`status`, `start`, `stop`, `restart`).
    Server {
        #[command(subcommand)]
        command: ServerCommand,
    },
    /// Start the local server (if needed) and open the Desktop App (if installed) or default browser.
    #[command(alias = "open")]
    Ui {
        /// Optional view to open (`testing`, `training`, or `settings`). Forces browser when set.
        #[arg(long, value_parser = ["testing", "training", "settings"])]
        view: Option<String>,
        /// Always open in the default web browser even if the Desktop App is installed.
        #[arg(long, default_value_t = false)]
        browser: bool,
        /// Only ensure the server is running and print its URL without opening a window/browser.
        #[arg(long, default_value_t = false)]
        no_browser: bool,
        /// Explicit path to `motions` (or legacy `motions-workbench`) binary (also MOTIONS_WORKBENCH_BIN).
        #[arg(long)]
        workbench_bin: Option<PathBuf>,
        /// Explicit repo/resource directory containing `ui/` and `rubrics/` (also MOTIONS_REPO_ROOT).
        #[arg(long)]
        repo_root: Option<PathBuf>,
        /// Explicit persistent data directory for auto-started server (also MOTIONS_DATA_DIR).
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Manage optional per-user login auto-start for the local `motions-workbench` & HTTP MCP server.
    Service {
        #[command(subcommand)]
        command: ServiceCommand,
    },
    /// Manage isolated Testing-only clips (never enter Training datasets or splits).
    Testing {
        #[command(subcommand)]
        command: TestingCommand,
    },
    /// Run seeing-model shootout on local mini-clips (folded from `motions-infer`).
    Shootout {
        #[arg(long, num_args = 1.., required = true)]
        clips: Vec<PathBuf>,
        #[arg(long = "pose-model", required = true, num_args = 1..)]
        pose_models: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        max_frames: Option<usize>,
    },
    /// Run automated Phase 5 bridge/tracker/bundle stress tests (folded from `motions-infer`).
    StressTest {
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Open the full-screen interactive terminal UI (`motions` bare in a TTY launches this).
    #[command(alias = "dashboard")]
    Tui {
        /// Initial tab to display.
        #[arg(long, value_parser = ["overview", "dataset", "review", "models", "testing", "jobs", "system"])]
        tab: Option<String>,
    },
    /// Check for new releases and install SHA-256-verified CLI or desktop updates.
    Update {
        #[command(subcommand)]
        command: Option<UpdateCommand>,
    },
    /// Inspect, install, or remove automatic `PATH` setup for the `motions` CLI.
    Path {
        #[command(subcommand)]
        command: PathCommand,
    },
    /// Inspect local prerequisites or set up the Python training environment (`training/.venv`).
    Setup {
        #[command(subcommand)]
        command: SetupCommand,
    },
    /// Read the built-in motions-lab operating manual (overview, quickstart, labeling, troubleshooting, all).
    Guide {
        /// Manual topic to print.
        #[arg(default_value = "overview", value_parser = ["overview", "quickstart", "labeling", "troubleshooting", "all"])]
        topic: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum SetupCommand {
    /// Inspect ffmpeg/ffprobe, Python training environment, GPU, and MCP config health.
    Status,
    /// Create/repair `training/.venv`, install PyTorch (auto CUDA/MPS/CPU), deps, and `motions_py`.
    Python {
        /// Optional path to a Python 3.11+ interpreter.
        #[arg(long)]
        python_bin: Option<String>,
        /// PyTorch accelerator selection (`auto`, `cpu`, or `cuda`).
        #[arg(long, default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
        cuda: String,
        /// Delete and recreate `training/.venv` from scratch.
        #[arg(long, default_value_t = false)]
        recreate: bool,
        /// Wait until the setup job finishes.
        #[arg(long, default_value_t = false)]
        wait: bool,
        /// Maximum seconds to wait when `--wait` is set.
        #[arg(long, default_value_t = 600)]
        timeout: u64,
    },
}

#[derive(Debug, Subcommand)]
pub enum UpdateCommand {
    /// Check GitHub Releases for a newer version of `motions-lab` or `motions` CLI.
    Check {
        /// Bypass the 6-hour local cache and check immediately.
        #[arg(long)]
        force: bool,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Download, verify SHA-256, and install or open an update.
    Install {
        /// Target component: `auto`, `cli`, or `desktop`.
        #[arg(long, default_value = "auto", value_parser = ["auto", "cli", "desktop"])]
        target: String,
        /// Optional release tag/version (defaults to latest release).
        #[arg(long)]
        version: Option<String>,
        /// Preview matched asset and expected SHA-256 without downloading or installing.
        #[arg(long)]
        dry_run: bool,
        /// Do not launch installer / open folder after downloading desktop package.
        #[arg(long)]
        no_launch: bool,
        /// Do not automatically restart the local running server after replacing CLI.
        #[arg(long)]
        no_restart: bool,
        /// Explicit CLI destination path (useful for custom installs or testing).
        #[arg(long)]
        target_path: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Configure automatic startup update checks or dismissed version.
    Prefs {
        #[arg(long, action = clap::ArgAction::Set)]
        auto_check: Option<bool>,
        #[arg(long)]
        dismiss: Option<String>,
        #[arg(long)]
        clear_dismissed: bool,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum ServerCommand {
    /// Inspect the running local `motions` engine without auto-starting it.
    Status {
        /// Explicit persistent data directory to check for `server.json`.
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Start the shared local `motions` engine in the background (or reuse if already running).
    Start {
        /// Preferred loopback port (defaults to 8765, falling back to a free port if busy).
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        workbench_bin: Option<PathBuf>,
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Gracefully stop the running local `motions` engine.
    Stop {
        /// Stop even if background jobs are currently running.
        #[arg(long, default_value_t = false)]
        force: bool,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Restart the shared local `motions` engine (useful after updating `motions`).
    Restart {
        /// Stop the running engine even if background jobs are active.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Preferred loopback port for the new server (defaults to 8765).
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        workbench_bin: Option<PathBuf>,
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum PathCommand {
    /// Show whether the `motions` CLI is installed on `PATH` and in shell profiles.
    Status,
    /// Link/copy `motions` into the per-user bin directory and add it to `PATH`.
    Install {
        /// Explicit path to the `motions` CLI executable (defaults to current executable).
        #[arg(long)]
        bin: Option<PathBuf>,
        /// Re-apply shell profile or User `PATH` registration even if already on `PATH`.
        #[arg(long)]
        force: bool,
        /// Preview changes without modifying any files or `PATH`.
        #[arg(long)]
        dry_run: bool,
        /// Silent automatic mode (no-op if already on `PATH` or `MOTIONS_NO_AUTO_PATH=1`).
        #[arg(long)]
        auto: bool,
    },
    /// Remove the managed `motions` CLI link/copy and its `PATH` entry.
    Uninstall {
        /// Preview removals without modifying any files or `PATH`.
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum McpCommand {
    /// Detect installed AI agents and check whether `motions` MCP is registered in each.
    Status,
    /// Print ready-to-paste stdio and Streamable HTTP MCP JSON snippets.
    Config,
    /// Register `motions` MCP with installed (or explicitly chosen) AI agents across Linux, macOS, and Windows.
    Install {
        /// Comma-separated or repeated agent IDs (e.g. antigravity,claude-desktop,claude-code,cursor,windsurf,opencode,vscode,codex). Defaults to all detected agents.
        #[arg(long)]
        clients: Vec<String>,
        /// Register in all 8 supported AI agent config locations even if not yet detected on disk.
        #[arg(long)]
        all: bool,
        /// Transport written to configs: `stdio` (default, auto-starts server) or `http` (Streamable HTTP `/mcp`).
        #[arg(long, default_value = "stdio", value_parser = ["stdio", "http"])]
        transport: String,
        /// Explicit `motions` binary path to embed in stdio configs (defaults to current executable).
        #[arg(long)]
        motions_bin: Option<String>,
        /// Preview changes without modifying any config files.
        #[arg(long)]
        dry_run: bool,
    },
    /// Remove `motions` MCP from AI agent config files without touching other servers.
    Uninstall {
        /// Comma-separated or repeated agent IDs. Defaults to all currently installed agents.
        #[arg(long)]
        clients: Vec<String>,
        /// Attempt removal across all 8 supported AI agent config files.
        #[arg(long)]
        all: bool,
        /// Preview removals without modifying any config files.
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ServiceCommand {
    /// Check whether per-user login auto-start is installed and if `motions-workbench` is running.
    Status {
        #[arg(long, default_value_t = 8765)]
        port: u16,
    },
    /// Install and enable per-user login auto-start (`systemd --user`, `launchd`, or Windows Startup).
    Install {
        #[arg(long, default_value_t = 8765)]
        port: u16,
        #[arg(long)]
        workbench_bin: Option<PathBuf>,
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Disable and remove per-user login auto-start.
    Uninstall {
        #[arg(long, default_value_t = 8765)]
        port: u16,
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum VideosCommand {
    /// List imported videos (array by default; pass --envelope/--limit/--offset for paged object).
    List {
        #[arg(long, value_parser = ["train", "val", "test"])]
        split: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        person_id: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        has_dots: Option<bool>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        /// Return paged `{total, offset, limit, has_more, videos}` object even without limit/offset.
        #[arg(long)]
        envelope: bool,
    },
    /// Import one local video file.
    Import {
        #[arg(long)]
        path: String,
        #[arg(long)]
        person_id: String,
        #[arg(long)]
        exercise_id: String,
        #[arg(long)]
        is_reference: bool,
        #[arg(long, value_parser = ["side", "front", "other"])]
        camera_view: Option<String>,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        licence: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        commercial_ok: Option<bool>,
        /// Skip cleanly instead of erroring if the same file is already imported.
        #[arg(long, default_value_t = false)]
        skip_existing: bool,
    },
    /// Update fields on an imported video.
    Update {
        id: String,
        #[arg(long)]
        person_id: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long, value_parser = ["train", "val", "test"])]
        split: Option<String>,
        /// Pass `--is-reference` or `--is-reference true|false`.
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        is_reference: Option<bool>,
        #[arg(long, value_parser = ["side", "front", "other"])]
        camera_view: Option<String>,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        licence: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        commercial_ok: Option<bool>,
    },
    /// Delete an imported video, its dot table, labels, and rep cards (respects locked test split).
    Delete { id: String },
    /// Show pose-model provenance and keypoint confidence stats for a video's dot table.
    DotsSummary { id: String },
}

#[derive(Debug, Subcommand)]
pub enum TestingCommand {
    /// List isolated Testing-only clips.
    List,
    /// Copy a local video file into the isolated Testing-only sandbox.
    #[command(alias = "add")]
    Import {
        #[arg(long)]
        path: String,
        #[arg(long, default_value = "squat")]
        exercise_id: String,
    },
    /// Extract body dots for one isolated Testing clip.
    Extract {
        id: String,
        #[arg(long)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Delete one isolated Testing clip and its dot table.
    Delete { id: String },
    /// Run full-clip judging evaluation on an extracted Testing clip.
    Eval {
        id: String,
        #[arg(long, value_parser = ["onnx", "baseline"])]
        engine: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum DatasetCommand {
    /// Import all videos listed in a dataset manifest file.
    Import {
        #[arg(long)]
        manifest: PathBuf,
        /// Skip entries whose video file is missing instead of failing the import.
        #[arg(long, default_value_t = false)]
        skip_missing: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum SplitsCommand {
    /// Automatically assign person-level train/val/test splits.
    Auto {
        #[arg(long)]
        train_ratio: Option<f32>,
        #[arg(long)]
        val_ratio: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Lock the test split so no video can move into or out of Split::Test.
    Lock,
}

#[derive(Debug, Subcommand)]
pub enum JobsCommand {
    List {
        #[arg(long, value_parser = ["queued", "running", "succeeded", "failed", "cancelled"])]
        status: Option<String>,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        #[arg(long)]
        max_logs: Option<usize>,
        #[arg(long)]
        envelope: bool,
    },
    Get { id: String },
    Wait {
        id: String,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Cancel a queued or running background job cleanly.
    Cancel { id: String },
}

#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    List {
        /// Return `{active_pose_model_id, models}` instead of a bare array.
        #[arg(long)]
        with_active: bool,
    },
    Catalog,
    Download {
        catalog_id: String,
        #[arg(long)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    Use { model_id: String },
    Register {
        #[arg(long)]
        model_id: String,
        /// Display name (defaults to --model-id).
        #[arg(long)]
        name: Option<String>,
        #[arg(long = "local-path", alias = "path")]
        local_path: String,
        #[arg(long, default_value = "coco17", value_parser = ["coco17", "halpe26"])]
        skeleton_id: String,
        #[arg(long, default_value = "Apache-2.0")]
        licence: String,
        #[arg(long)]
        commercial_ok: bool,
        #[arg(long)]
        expected_sha256: Option<String>,
        #[arg(long, value_parser = ["simple_keypoints", "movenet17", "rtmo_coco17"])]
        output_format: Option<String>,
        /// Optional 4D input tensor shape (comma-separated, e.g. 1,192,192,3).
        #[arg(long, value_delimiter = ',')]
        input_size: Vec<usize>,
    },
}

#[derive(Debug, Subcommand)]
pub enum LabelsCommand {
    List {
        #[arg(long, value_parser = ["proposed", "accepted", "disputed", "gold"])]
        status: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        video_id: Option<String>,
        #[arg(long)]
        rep_id: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        include_submissions: Option<bool>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        #[arg(long)]
        envelope: bool,
    },
    Delete { id: String },
    /// Record a clinician rep label via POST /api/labels.
    Create {
        #[arg(long)]
        video_id: String,
        #[arg(long)]
        person_id: String,
        #[arg(long)]
        exercise_id: String,
        #[arg(long)]
        start_ms: u64,
        #[arg(long)]
        end_ms: u64,
        #[arg(long, value_parser = ["good", "needs_work"])]
        quality: String,
        /// Comma-separated fault joint names (for example left_knee,left_hip).
        #[arg(long, value_delimiter = ',')]
        fault_joints: Vec<String>,
        #[arg(long, default_value = "")]
        notes: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum RepsCommand {
    /// Find reps and build task cards in the background via POST /api/jobs/reps.
    Propose {
        /// Only propose for this video ID (defaults to all videos with dot tables).
        #[arg(long, alias = "video")]
        video_id: Option<String>,
        /// Number of keyframes per rep card (5..=12, server default is 9).
        #[arg(long)]
        keyframes: Option<usize>,
        /// Rebuild cards that already exist on disk.
        #[arg(long)]
        overwrite: bool,
        /// Wait for the background job to finish and print the final job record.
        #[arg(long)]
        wait: bool,
        /// Maximum seconds to wait when --wait is set.
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// List task cards from GET /api/reps (optionally filtered).
    List {
        #[arg(long, alias = "video")]
        video_id: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long, value_parser = ["train", "val", "test"])]
        split: Option<String>,
        #[arg(long)]
        compact: bool,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        #[arg(long)]
        envelope: bool,
    },
    /// Inspect one rep card's task.json (and optional metrics.json) without acquiring a lease.
    Inspect {
        rep_id: String,
        #[arg(long)]
        include_metrics: bool,
    },
    /// Download one card file (grid.png, chart.png, reference.png, clip.mp4, metrics.json, task.json) to --out.
    File {
        rep_id: String,
        name: String,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
pub enum RubricsCommand {
    /// List all loaded exercise rubrics sorted by exercise_id.
    List,
    /// Print one exercise rubric by exercise_id (for example `squat`).
    Get { exercise_id: String },
    /// Enable or disable auto_label_enabled on one LLM-judged rubric fault.
    SetFault {
        exercise_id: String,
        fault_id: String,
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum LabelCommand {
    /// Lease and print the next available task card from the queue.
    Next {
        /// Model name of this reviewer (used for lease and independent-vote tracking).
        #[arg(long)]
        model: Option<String>,
        /// Only pull tasks for this exercise_id.
        #[arg(long)]
        exercise_id: Option<String>,
        /// Only pull tasks from this person-level split (`train`, `val`, or `test`).
        #[arg(long, value_parser = ["train", "val", "test"])]
        split: Option<String>,
    },
    /// Submit a label answer JSON from `--file PATH` or from `--stdin`.
    Submit {
        rep_id: String,
        /// Path to a JSON file containing the submission body.
        #[arg(long, conflicts_with = "stdin", required_unless_present = "stdin")]
        file: Option<PathBuf>,
        /// Read the JSON submission body from standard input.
        #[arg(long)]
        stdin: bool,
    },
    /// Show label queue counts (total, pending, leased, proposed, accepted, disputed, gold).
    Summary,
    /// Release an active label task lease early.
    Release {
        rep_id: String,
        #[arg(long)]
        model: Option<String>,
    },
    /// List labels whose consensus status is `disputed`.
    Disputed {
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        video_id: Option<String>,
        #[arg(long)]
        rep_id: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        include_submissions: Option<bool>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        #[arg(long)]
        envelope: bool,
    },
    /// Resolve a disputed label with a human or agent override.
    Resolve {
        label_id: String,
        #[arg(long, value_parser = ["good", "needs_work"])]
        overall: String,
        #[arg(long, value_parser = ["accepted", "gold"])]
        status: Option<String>,
        #[arg(long)]
        notes: Option<String>,
        /// Optional JSON array of per-fault verdicts, or `@path/to/file.json`.
        #[arg(long)]
        fault_verdicts: Option<String>,
    },
    /// Run the built-in batch vision-LLM auto-labeler job on the server.
    Autolabel {
        #[arg(long, value_parser = ["openai_compat", "gemini"])]
        provider: String,
        #[arg(long)]
        model: String,
        /// Name of the environment variable holding the API key (never pass the key itself).
        #[arg(long)]
        api_key_env: String,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        max_tasks: Option<usize>,
        #[arg(long)]
        max_retries: Option<usize>,
        #[arg(long)]
        delay_ms: Option<u64>,
        #[arg(long)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Import expert gold labels from a JSON file into the server.
    ImportGold {
        #[arg(long)]
        file: PathBuf,
    },
    /// Compute calibration of agent labels against expert gold labels.
    Calibrate {
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        kappa_threshold: Option<f32>,
        #[arg(long)]
        min_samples: Option<usize>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        apply: bool,
    },
    /// Print the latest saved calibration report from the server.
    Calibration,
}

#[derive(Debug, Subcommand)]
pub enum RunsCommand {
    /// List versioned training runs newest-first.
    List {
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
    },
    /// Show details and full benchmark report for one saved run.
    Get { id: String },
    /// Promote or roll back live bundle/ to a specific saved run.
    Promote { id: String },
    /// Delete a non-active archived training run from disk.
    Delete { id: String },
}

#[derive(Debug, Subcommand)]
pub enum BundleCommand {
    Verify {
        /// Optional bundle directory override.
        #[arg(long)]
        dir: Option<String>,
    },
    Load {
        /// Bundle directory override (defaults to settings.bundle_dir on the server).
        #[arg(long)]
        dir: Option<String>,
    },
    /// Benchmark pose, bridge, and judging latency on host CPU (local, no server needed).
    Bench {
        #[arg(long, default_value = "bundle")]
        dir: PathBuf,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum SettingsCommand {
    Get,
    Schema,
    /// Set one or more dotted KEY=VALUE settings (VALUE parsed as JSON when valid).
    Set {
        #[arg(value_name = "KEY=VALUE", required = true, num_args = 1.., value_parser = parse_kv_pair)]
        pairs: Vec<(String, Value)>,
        #[arg(long)]
        dry_run: bool,
    },
    Reset,
}

/// Parses a `KEY=VALUE` argument. VALUE is parsed as JSON when valid, else kept as a string.
pub fn parse_kv_pair(raw: &str) -> Result<(String, Value), String> {
    let Some((key, value_raw)) = raw.split_once('=') else {
        return Err(format!("expected KEY=VALUE, got '{raw}'"));
    };
    if key.trim().is_empty() {
        return Err(format!("setting key must not be empty in '{raw}'"));
    }
    let value = serde_json::from_str::<Value>(value_raw)
        .unwrap_or_else(|_| Value::String(value_raw.to_string()));
    Ok((key.trim().to_string(), value))
}

#[derive(Debug, Serialize)]
struct ImportVideoPayload<'a> {
    path: &'a str,
    person_id: &'a str,
    exercise_id: &'a str,
    is_reference: bool,
}

/// Runs the CLI against `std::env::args_os()` and returns the process exit code.
pub fn run() -> i32 {
    updater::cleanup_stale_windows_old_binary();
    let args: Vec<OsString> = std::env::args_os().collect();
    let skip_auto_path = args.iter().skip(1).any(|arg| {
        let s = arg.to_string_lossy();
        matches!(
            s.as_ref(),
            "path" | "help" | "--help" | "-h" | "--version" | "-V" | "--no-auto-path"
        )
    });
    if !skip_auto_path {
        let _ = path_install::ensure_on_path_auto(None);
    }
    run_from(args)
}

/// Runs the CLI with an explicit argument iterator (useful for tests).
pub fn run_from<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    match Cli::try_parse_from(args) {
        Ok(cli) => {
            let human_mode = cli.human;
            let Some(ref cmd) = cli.command else {
                if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                    return tui::run_tui(cli.server, cli.actor, cli.no_autostart, None);
                }
                let _ = Cli::command().print_help();
                println!();
                return 2;
            };
            match cmd {
                Command::Mcp { action: None, .. } => return run_mcp_command(cli),
                Command::Serve { .. } => return run_serve_command(cli),
                Command::Tui { tab } => {
                    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
                        let out = json!({ "error": "interactive TUI requires a terminal (TTY)", "status": Value::Null });
                        print_output("tui", ExitClass::Usage, &out, human_mode);
                        return 2;
                    }
                    return tui::run_tui(cli.server, cli.actor, cli.no_autostart, tab.clone());
                }
                _ => {}
            }
            let hint = command_hint(cmd);
            let (class, out) = execute(cli);
            print_output(&hint, class, &out, human_mode);
            exit_code(class)
        }
        Err(err) => {
            let code = match err.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => 0,
                _ => 2,
            };
            let _ = err.print();
            code
        }
    }
}

fn command_hint(cmd: &Command) -> String {
    match cmd {
        Command::Status => "status",
        Command::Health => "health",
        Command::Videos { command: VideosCommand::List { .. } } => "videos list",
        Command::Testing { command: TestingCommand::List } => "testing list",
        Command::Testing { command: TestingCommand::Eval { .. } } => "testing eval",
        Command::Testing { command: TestingCommand::Extract { .. } } => "testing extract",
        Command::Models { command: ModelsCommand::List { .. } } => "models list",
        Command::Models { command: ModelsCommand::Catalog } => "models catalog",
        Command::Models { command: ModelsCommand::Download { .. } } => "models download",
        Command::Jobs { command: JobsCommand::List { .. } } => "jobs list",
        Command::Jobs { command: JobsCommand::Get { .. } } => "jobs get",
        Command::Extract { .. } => "extract",
        Command::Reps { command: RepsCommand::Propose { .. } } => "reps propose",
        Command::Reps { command: RepsCommand::List { .. } } => "reps list",
        Command::Train { .. } => "train",
        Command::Runs { command: RunsCommand::List { .. } } => "runs list",
        Command::Labels { command: LabelsCommand::List { .. } } => "labels list",
        Command::Label { command: LabelCommand::Disputed { .. } } => "label disputed",
        Command::Label { command: LabelCommand::Summary } => "label summary",
        Command::Label { command: LabelCommand::Autolabel { .. } } => "label autolabel",
        Command::Rubrics { command: RubricsCommand::List } => "rubrics list",
        Command::Mcp { action: Some(McpCommand::Status), .. } => "mcp status",
        Command::Server { command: ServerCommand::Status { .. } } => "server status",
        Command::Service { command: ServiceCommand::Status { .. } } => "service status",
        Command::Path { command: PathCommand::Status } => "path status",
        Command::Bundle { command: BundleCommand::Verify { .. } } => "bundle verify",
        Command::Update { command: Some(UpdateCommand::Install { .. }) } => "update install",
        Command::Update { command: None | Some(UpdateCommand::Check { .. }) | Some(UpdateCommand::Prefs { .. }) } => "update check",
        Command::Setup { command: SetupCommand::Status } => "health",
        Command::Setup { command: SetupCommand::Python { .. } } => "setup python",
        Command::Guide { .. } => "guide",
        Command::Benchmark => "benchmark",
        _ => "",
    }
    .to_string()
}

fn print_output(hint: &str, class: ExitClass, value: &Value, human_mode: bool) {
    if human_mode {
        let use_color =
            std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal();
        println!("{}", human::format_human(hint, class, value, use_color));
    } else {
        print_json(value);
    }
}

fn print_json(value: &Value) {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|err| {
        json!({ "error": format!("failed to serialize JSON output: {err}"), "status": Value::Null })
            .to_string()
    });
    println!("{text}");
}

fn ok(value: Value) -> (ExitClass, Value) {
    (ExitClass::Success, value)
}

fn from_client(res: Result<Value, ClientError>) -> (ExitClass, Value) {
    match res {
        Ok(v) => ok(v),
        Err(err) => (err.exit_class(), err.to_json()),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedServer {
    pub url: String,
    pub source: &'static str,
    pub explicit: bool,
    pub discovered: Option<autostart::ServerRecord>,
}

pub(crate) fn resolve_server_target(
    server_opt: Option<&str>,
    data_dir_opt: Option<&std::path::Path>,
) -> ResolvedServer {
    if let Some(s) = server_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return ResolvedServer {
            url: s.to_string(),
            source: "explicit",
            explicit: true,
            discovered: None,
        };
    }
    if let Ok(env_s) = std::env::var("MOTIONS_SERVER") {
        let trimmed = env_s.trim();
        if !trimmed.is_empty() {
            return ResolvedServer {
                url: trimmed.to_string(),
                source: "env",
                explicit: true,
                discovered: None,
            };
        }
    }
    if let Some((rec, _)) = autostart::discover_running_server(data_dir_opt) {
        return ResolvedServer {
            url: rec.url.clone(),
            source: "server.json",
            explicit: false,
            discovered: Some(rec),
        };
    }
    ResolvedServer {
        url: "http://127.0.0.1:8765".to_string(),
        source: "default",
        explicit: false,
        discovered: None,
    }
}

fn warn_if_version_mismatch(resolved: &ResolvedServer) {
    let cli_version = env!("CARGO_PKG_VERSION");
    if let Some(rec) = &resolved.discovered
        && rec.version != cli_version
    {
        eprintln!(
            "motions: notice: running server is v{} while CLI is v{} (run `motions server restart` to sync)",
            rec.version, cli_version
        );
    }
}

fn resolve_actor(actor_opt: Option<String>, default_actor: &str) -> String {
    actor_opt
        .or_else(|| std::env::var("MOTIONS_ACTOR").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_actor.to_string())
}

fn resolve_server_actor(
    server_opt: Option<String>,
    actor_opt: Option<String>,
    default_actor: &str,
) -> (String, String) {
    let resolved = resolve_server_target(server_opt.as_deref(), None);
    warn_if_version_mismatch(&resolved);
    let actor = resolve_actor(actor_opt, default_actor);
    (resolved.url, actor)
}

pub(crate) fn build_autostart_config(
    no_autostart: bool,
    workbench_bin: Option<PathBuf>,
    repo_root: Option<PathBuf>,
    data_dir: Option<PathBuf>,
) -> autostart::AutostartConfig {
    let env_no_autostart = std::env::var("MOTIONS_NO_AUTOSTART")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    autostart::AutostartConfig {
        enabled: !no_autostart && !env_no_autostart,
        workbench_bin: workbench_bin
            .or_else(|| std::env::var_os("MOTIONS_WORKBENCH_BIN").map(PathBuf::from)),
        repo_root: repo_root.or_else(|| std::env::var_os("MOTIONS_REPO_ROOT").map(PathBuf::from)),
        data_dir: data_dir.or_else(|| std::env::var_os("MOTIONS_DATA_DIR").map(PathBuf::from)),
        ..autostart::AutostartConfig::default()
    }
}

fn run_serve_command(cli: Cli) -> i32 {
    let opts = match cli.command {
        Some(Command::Serve {
            host,
            port,
            port_fallback,
            repo_root,
            data_dir,
            ui_dir,
            bundle_dir,
            no_auto_path,
        }) => motions_workbench::ServeOptions {
            host,
            port,
            repo_root,
            data_dir,
            ui_dir,
            bundle_dir,
            no_auto_path,
            port_fallback,
        },
        _ => unreachable!("run_serve_command only called for Command::Serve"),
    };
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("motions serve error: failed to start runtime: {err}");
            return exit_code(ExitClass::ApiError);
        }
    };
    match rt.block_on(motions_workbench::run_server(opts)) {
        Ok(()) => exit_code(ExitClass::Success),
        Err(err) => {
            eprintln!("motions serve error: {err:#}");
            exit_code(ExitClass::ApiError)
        }
    }
}

pub(crate) fn open_url_in_browser(url: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(url)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display {
            return false;
        }
        std::process::Command::new("xdg-open")
            .arg(url)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .is_ok()
    }
}

fn run_mcp_command(cli: Cli) -> i32 {
    let no_autostart = cli.no_autostart;
    let (workbench_bin, repo_root, data_dir) = match cli.command {
        Some(Command::Mcp {
            action: None,
            workbench_bin,
            repo_root,
            data_dir,
        }) => (workbench_bin, repo_root, data_dir),
        _ => unreachable!("run_mcp_command only called for Command::Mcp with no subcommand"),
    };
    let (server, actor) = resolve_server_actor(cli.server.clone(), cli.actor, "agent:mcp");
    let explicit = cli.server.as_deref().is_some_and(|s| !s.trim().is_empty())
        || std::env::var("MOTIONS_SERVER").is_ok_and(|s| !s.trim().is_empty());
    let autostart_cfg = build_autostart_config(no_autostart, workbench_bin, repo_root, data_dir);
    let client = if explicit {
        Client::with_autostart(&server, &actor, autostart_cfg)
    } else {
        Client::with_dynamic_autostart(&server, &actor, autostart_cfg)
    };
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    match mcp::run_mcp_stdio(stdin.lock(), stdout.lock(), &client) {
        Ok(()) => exit_code(ExitClass::Success),
        Err(err) => {
            eprintln!("motions mcp error: {err:#}");
            exit_code(ExitClass::ApiError)
        }
    }
}

fn stop_running_server(url: &str, actor: &str, force: bool) -> (ExitClass, Value) {
    let client = Client::new(url, actor);
    match client.post("/api/shutdown", &json!({ "force": force })) {
        Ok(resp) => {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if !autostart::is_workbench_healthy(url) {
                    return ok(json!({
                        "ok": true,
                        "stopped": true,
                        "url": url,
                        "response": resp,
                    }));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            (
                ExitClass::ApiError,
                json!({
                    "ok": false,
                    "error": format!("server at {url} did not exit within 5 seconds"),
                    "url": url,
                    "status": Value::Null,
                }),
            )
        }
        Err(err) => (err.exit_class(), err.to_json()),
    }
}

fn execute_server_command(
    server_opt: Option<&str>,
    actor: &str,
    no_autostart: bool,
    command: ServerCommand,
) -> (ExitClass, Value) {
    let cli_version = env!("CARGO_PKG_VERSION");
    match command {
        ServerCommand::Status { data_dir } => {
            let resolved = resolve_server_target(server_opt, data_dir.as_deref());
            let health = autostart::fetch_health(&resolved.url);
            if let Some(h) = health {
                let server_version = h.get("version").and_then(Value::as_str);
                let version_mismatch = server_version.is_some_and(|v| v != cli_version);
                ok(json!({
                    "running": true,
                    "url": resolved.url,
                    "source": resolved.source,
                    "pid": h.get("pid").cloned().unwrap_or(Value::Null),
                    "version": h.get("version").cloned().unwrap_or(Value::Null),
                    "cli_version": cli_version,
                    "version_mismatch": version_mismatch,
                    "bin_path": h.get("bin_path").cloned().unwrap_or(Value::Null),
                    "data_dir": h.pointer("/environment/data_dir").cloned().unwrap_or(Value::Null),
                    "ui_source": h.pointer("/environment/ui_source").cloned().unwrap_or(Value::Null),
                    "active_jobs": h.pointer("/counts/active_jobs").cloned().unwrap_or(json!(0)),
                    "active_mcp_sessions": h.pointer("/counts/active_mcp_sessions").cloned().unwrap_or(json!(0)),
                }))
            } else {
                ok(json!({
                    "running": false,
                    "url": resolved.url,
                    "source": resolved.source,
                    "cli_version": cli_version,
                    "version_mismatch": false,
                }))
            }
        }
        ServerCommand::Start {
            port,
            workbench_bin,
            repo_root,
            data_dir,
        } => {
            let resolved = resolve_server_target(server_opt, data_dir.as_deref());
            let cfg = build_autostart_config(no_autostart, workbench_bin, repo_root, data_dir);
            let started_res = if resolved.explicit {
                autostart::ensure_workbench_running(&resolved.url, &cfg)
                    .map(|started| (resolved.url.clone(), started))
            } else {
                autostart::ensure_default_server_running(port.unwrap_or(8765), &cfg)
            };
            let (url, started) = match started_res {
                Ok(pair) => pair,
                Err(err) => {
                    return (
                        ExitClass::Unreachable,
                        json!({ "ok": false, "error": err, "status": Value::Null }),
                    );
                }
            };
            let h = autostart::fetch_health(&url).unwrap_or(Value::Null);
            ok(json!({
                "ok": true,
                "started": started,
                "url": url,
                "pid": h.get("pid").cloned().unwrap_or(Value::Null),
                "version": h.get("version").cloned().unwrap_or(Value::Null),
            }))
        }
        ServerCommand::Stop { force, data_dir } => {
            let resolved = resolve_server_target(server_opt, data_dir.as_deref());
            if !autostart::is_workbench_healthy(&resolved.url) {
                return ok(json!({
                    "ok": true,
                    "running": false,
                    "stopped": false,
                    "note": "No running motions server found.",
                }));
            }
            stop_running_server(&resolved.url, actor, force)
        }
        ServerCommand::Restart {
            force,
            port,
            workbench_bin,
            repo_root,
            data_dir,
        } => {
            let resolved = resolve_server_target(server_opt, data_dir.as_deref());
            if autostart::is_workbench_healthy(&resolved.url) {
                let (stop_class, stop_val) = stop_running_server(&resolved.url, actor, force);
                if stop_class != ExitClass::Success {
                    return (stop_class, stop_val);
                }
            }
            let cfg = build_autostart_config(no_autostart, workbench_bin, repo_root, data_dir);
            let started_res = if resolved.explicit {
                autostart::ensure_workbench_running(&resolved.url, &cfg)
                    .map(|_| resolved.url.clone())
            } else {
                autostart::ensure_default_server_running(port.unwrap_or(8765), &cfg)
                    .map(|(url, _)| url)
            };
            let url = match started_res {
                Ok(u) => u,
                Err(err) => {
                    return (
                        ExitClass::Unreachable,
                        json!({ "ok": false, "error": err, "status": Value::Null }),
                    );
                }
            };
            let h = autostart::fetch_health(&url).unwrap_or(Value::Null);
            ok(json!({
                "ok": true,
                "restarted": true,
                "url": url,
                "pid": h.get("pid").cloned().unwrap_or(Value::Null),
                "version": h.get("version").cloned().unwrap_or(Value::Null),
            }))
        }
    }
}

fn execute(cli: Cli) -> (ExitClass, Value) {
    let raw_server_opt = cli.server.clone();
    let actor = resolve_actor(cli.actor, "agent:unknown");
    let no_autostart = cli.no_autostart;

    let cmd = cli.command.expect("command presence checked in run_from");
    match cmd {
        Command::Serve { .. } => unreachable!("Command::Serve handled before execute"),
        Command::Tui { .. } => unreachable!("Command::Tui handled before execute"),
        Command::Mcp { action: None, .. } => unreachable!("stdio mcp handled in run_from"),
        Command::Mcp {
            action: Some(McpCommand::Config),
            ..
        } => {
            let resolved = resolve_server_target(raw_server_opt.as_deref(), None);
            return build_mcp_config_json(&resolved.url);
        }
        Command::Bundle {
            command: BundleCommand::Bench { dir, iters, out },
        } => return run_local_bench_bundle(&dir, iters, out.as_deref()),
        Command::Shootout {
            clips,
            pose_models,
            out,
            max_frames,
        } => return run_local_shootout(&clips, &pose_models, out.as_deref(), max_frames),
        Command::StressTest { bundle, out } => {
            return run_local_stress_test(bundle.as_deref(), out.as_deref());
        }
        Command::Update { command } => {
            return execute_update_command(command, raw_server_opt.as_deref(), &actor);
        }
        Command::Guide { topic } => {
            return match guide::render_guide_json(&topic) {
                Ok(val) => ok(val),
                Err(msg) => (
                    ExitClass::Usage,
                    json!({ "error": msg, "status": Value::Null }),
                ),
            };
        }
        _ => {}
    }

    let raw_server_opt_clone = raw_server_opt.clone();
    let cli_cmd = cmd;
    if let Command::Server { command } = cli_cmd {
        return execute_server_command(raw_server_opt_clone.as_deref(), &actor, no_autostart, command);
    }

    if let Command::Ui {
        view,
        browser,
        no_browser,
        workbench_bin,
        repo_root,
        data_dir,
    } = cli_cmd
    {
        let resolved = resolve_server_target(raw_server_opt_clone.as_deref(), data_dir.as_deref());
        warn_if_version_mismatch(&resolved);
        let cfg = build_autostart_config(no_autostart, workbench_bin, repo_root, data_dir);
        let started_res = if resolved.explicit {
            autostart::ensure_workbench_running(&resolved.url, &cfg)
                .map(|started| (resolved.url.clone(), started))
        } else {
            autostart::ensure_default_server_running(8765, &cfg)
        };
        let (server_url, started_server) = match started_res {
            Ok(pair) => pair,
            Err(err) => {
                return (
                    ExitClass::Unreachable,
                    json!({
                        "ok": false,
                        "error": format!("could not start local motions server: {err}"),
                        "status": Value::Null,
                    }),
                );
            }
        };
        let base = server_url.trim().trim_end_matches('/');
        let url = match view.as_deref() {
            Some(v) => format!("{base}/#{v}"),
            None => base.to_string(),
        };
        let desktop_app = autostart::find_desktop_app();
        let (opened_in, desktop_opened, browser_opened) = if no_browser {
            ("none", false, false)
        } else if !browser
            && view.is_none()
            && let Some(app_path) = desktop_app.as_deref()
            && autostart::launch_desktop_app(app_path)
        {
            ("desktop", true, false)
        } else {
            let opened = open_url_in_browser(&url);
            (if opened { "browser" } else { "none" }, false, opened)
        };
        return ok(json!({
            "ok": true,
            "url": url,
            "started_server": started_server,
            "opened_in": opened_in,
            "browser_opened": browser_opened,
            "desktop_opened": desktop_opened,
            "desktop_app_path": desktop_app.map(|p| p.display().to_string()),
        }));
    }

    let resolved = resolve_server_target(raw_server_opt_clone.as_deref(), None);
    warn_if_version_mismatch(&resolved);
    let autostart_cfg = build_autostart_config(no_autostart, None, None, None);
    let client = if resolved.explicit {
        Client::with_autostart(&resolved.url, &actor, autostart_cfg)
    } else {
        Client::with_dynamic_autostart(&resolved.url, &actor, autostart_cfg)
    };

    match cli_cmd {
        Command::Status => from_client(client.get("/api/pipeline/status")),
        Command::Health => from_client(client.get("/api/health")),
        Command::Index => from_client(client.get("/api/index")),
        Command::Serve { .. } => unreachable!("Command::Serve handled before execute"),
        Command::Server { .. } => unreachable!("Command::Server handled above"),
        Command::Ui { .. } => unreachable!("Command::Ui handled above"),
        Command::Tui { .. } => unreachable!("Command::Tui handled before execute"),
        Command::Shootout { .. } => unreachable!("Command::Shootout handled above"),
        Command::StressTest { .. } => unreachable!("Command::StressTest handled above"),
        Command::Update { .. } => unreachable!("Command::Update handled above"),
        Command::Guide { .. } => unreachable!("Command::Guide handled above"),
        Command::Setup { command } => match command {
            SetupCommand::Status => from_client(client.get("/api/health")),
            SetupCommand::Python {
                python_bin,
                cuda,
                recreate,
                wait,
                timeout,
            } => {
                let mut body = serde_json::Map::new();
                if let Some(p) = python_bin {
                    body.insert("python_bin".to_string(), json!(p));
                }
                body.insert("cuda".to_string(), json!(cuda));
                body.insert("recreate".to_string(), json!(recreate));
                start_job(
                    &client,
                    client.post("/api/environment/setup-python", &Value::Object(body)),
                    wait,
                    timeout,
                )
            }
        },
        Command::Videos { command } => match command {
            VideosCommand::List {
                split,
                exercise_id,
                person_id,
                has_dots,
                limit,
                offset,
                envelope,
            } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(s) = split {
                    owned.push(("split", s));
                }
                if let Some(ex) = exercise_id {
                    owned.push(("exercise_id", ex));
                }
                if let Some(p) = person_id {
                    owned.push(("person_id", p));
                }
                if let Some(hd) = has_dots {
                    owned.push(("has_dots", hd.to_string()));
                }
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                let want_env = envelope || limit.is_some() || offset.is_some();
                match client.get_with_query("/api/videos", &qref) {
                    Ok(resp) => {
                        if want_env {
                            ok(resp)
                        } else {
                            ok(resp.get("videos").cloned().unwrap_or_else(|| json!([])))
                        }
                    }
                    Err(err) => (err.exit_class(), err.to_json()),
                }
            }
            VideosCommand::Import {
                path,
                person_id,
                exercise_id,
                is_reference,
                camera_view,
                dataset,
                licence,
                commercial_ok,
                skip_existing,
            } => {
                let mut body = match serde_json::to_value(ImportVideoPayload {
                    path: &path,
                    person_id: &person_id,
                    exercise_id: &exercise_id,
                    is_reference,
                }) {
                    Ok(v) => v,
                    Err(err) => {
                        return (
                            ExitClass::ApiError,
                            json!({ "error": format!("failed to encode request: {err}"), "status": Value::Null }),
                        );
                    }
                };
                if let Some(obj) = body.as_object_mut() {
                    if let Some(cv) = camera_view {
                        obj.insert("camera_view".to_string(), json!(cv));
                    }
                    if let Some(ds) = dataset {
                        obj.insert("dataset".to_string(), json!(ds));
                    }
                    if let Some(lic) = licence {
                        obj.insert("licence".to_string(), json!(lic));
                    }
                    if let Some(ok_flag) = commercial_ok {
                        obj.insert("commercial_ok".to_string(), json!(ok_flag));
                    }
                    if skip_existing {
                        obj.insert("skip_existing".to_string(), json!(true));
                    }
                }
                from_client(client.post("/api/videos/import", &body))
            }
            VideosCommand::Update {
                id,
                person_id,
                exercise_id,
                split,
                is_reference,
                camera_view,
                dataset,
                licence,
                commercial_ok,
            } => {
                let mut body = Map::new();
                if let Some(v) = person_id {
                    body.insert("person_id".to_string(), json!(v));
                }
                if let Some(v) = exercise_id {
                    body.insert("exercise_id".to_string(), json!(v));
                }
                if let Some(v) = split {
                    body.insert("split".to_string(), json!(v));
                }
                if let Some(v) = is_reference {
                    body.insert("is_reference".to_string(), json!(v));
                }
                if let Some(v) = camera_view {
                    body.insert("camera_view".to_string(), json!(v));
                }
                if let Some(v) = dataset {
                    body.insert("dataset".to_string(), json!(v));
                }
                if let Some(v) = licence {
                    body.insert("licence".to_string(), json!(v));
                }
                if let Some(v) = commercial_ok {
                    body.insert("commercial_ok".to_string(), json!(v));
                }
                from_client(client.patch(
                    &format!("/api/videos/{}", encode_path_segment(&id)),
                    &Value::Object(body),
                ))
            }
            VideosCommand::Delete { id } => from_client(client.delete(&format!(
                "/api/videos/{}",
                encode_path_segment(&id)
            ))),
            VideosCommand::DotsSummary { id } => from_client(client.get(&format!(
                "/api/videos/{}/dots/summary",
                encode_path_segment(&id)
            ))),
        },
        Command::Testing { command } => match command {
            TestingCommand::List => from_client(client.get("/api/testing/videos")),
            TestingCommand::Import { path, exercise_id } => from_client(client.post(
                "/api/testing/videos/import",
                &json!({ "path": path, "exercise_id": exercise_id }),
            )),
            TestingCommand::Extract {
                id,
                wait,
                timeout_secs,
            } => start_job(
                &client,
                client.post(
                    &format!("/api/testing/videos/{}/extract", encode_path_segment(&id)),
                    &json!({}),
                ),
                wait,
                timeout_secs,
            ),
            TestingCommand::Delete { id } => from_client(client.delete(&format!(
                "/api/testing/videos/{}",
                encode_path_segment(&id)
            ))),
            TestingCommand::Eval {
                id,
                engine,
                exercise_id,
            } => {
                let mut body = Map::new();
                if let Some(eng) = engine {
                    body.insert("engine".to_string(), json!(eng));
                }
                if let Some(ex) = exercise_id {
                    body.insert("exercise_id".to_string(), json!(ex));
                }
                from_client(client.post(
                    &format!("/api/testing/videos/{}/evaluate", encode_path_segment(&id)),
                    &Value::Object(body),
                ))
            }
        },
        Command::Dataset { command } => match command {
            DatasetCommand::Import {
                manifest,
                skip_missing,
            } => {
                let mut body = json!({ "manifest_path": manifest.to_string_lossy() });
                if skip_missing && let Some(obj) = body.as_object_mut() {
                    obj.insert("skip_missing".to_string(), json!(true));
                }
                from_client(client.post("/api/datasets/import", &body))
            }
        },
        Command::Extract {
            video_ids,
            pose_model_path,
            skip_existing,
            wait,
            timeout_secs,
        } => {
            let mut body = Map::new();
            let clean_ids: Vec<String> = video_ids
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !clean_ids.is_empty() {
                body.insert("video_ids".to_string(), json!(clean_ids));
            }
            if let Some(p) = pose_model_path {
                body.insert("pose_model_path".to_string(), json!(p));
            }
            if skip_existing {
                body.insert("skip_existing".to_string(), json!(true));
            }
            start_job(
                &client,
                client.post("/api/jobs/extract", &Value::Object(body)),
                wait,
                timeout_secs,
            )
        }
        Command::Splits { command } => match command {
            SplitsCommand::Auto {
                train_ratio,
                val_ratio,
                seed,
            } => {
                let mut body = Map::new();
                if let Some(r) = train_ratio {
                    body.insert("train_ratio".to_string(), json!(r));
                }
                if let Some(r) = val_ratio {
                    body.insert("val_ratio".to_string(), json!(r));
                }
                if let Some(s) = seed {
                    body.insert("seed".to_string(), json!(s));
                }
                from_client(client.post("/api/splits/auto", &Value::Object(body)))
            }
            SplitsCommand::Lock => from_client(client.post("/api/splits/lock", &json!({}))),
        },
        Command::Train {
            epochs,
            force_promote,
            wait,
            timeout_secs,
        } => {
            let mut body = serde_json::Map::new();
            if let Some(n) = epochs {
                body.insert("epochs".to_string(), json!(n));
            }
            if force_promote {
                body.insert("force_promote".to_string(), json!(true));
            }
            start_job(
                &client,
                client.post("/api/jobs/train", &Value::Object(body)),
                wait,
                timeout_secs,
            )
        }
        Command::Runs { command } => match command {
            RunsCommand::List { limit, offset } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                let query: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/runs", &query))
            }
            RunsCommand::Get { id } => from_client(client.get(&format!(
                "/api/runs/{}",
                encode_path_segment(&id)
            ))),
            RunsCommand::Promote { id } => from_client(client.post(
                &format!("/api/runs/{}/promote", encode_path_segment(&id)),
                &json!({}),
            )),
            RunsCommand::Delete { id } => from_client(client.delete(&format!(
                "/api/runs/{}",
                encode_path_segment(&id)
            ))),
        },
        Command::Jobs { command } => match command {
            JobsCommand::List {
                status,
                kind,
                limit,
                offset,
                max_logs,
                envelope,
            } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(s) = status {
                    owned.push(("status", s));
                }
                if let Some(k) = kind {
                    owned.push(("kind", k));
                }
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                if let Some(m) = max_logs {
                    owned.push(("max_logs", m.to_string()));
                }
                if envelope {
                    owned.push(("envelope", "true".to_string()));
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/jobs", &qref))
            }
            JobsCommand::Get { id } => from_client(client.get(&format!(
                "/api/jobs/{}",
                encode_path_segment(&id)
            ))),
            JobsCommand::Wait { id, timeout_secs } => wait_for_job(&client, &id, timeout_secs),
            JobsCommand::Cancel { id } => from_client(client.post(
                &format!("/api/jobs/{}/cancel", encode_path_segment(&id)),
                &json!({}),
            )),
        },
        Command::Models { command } => match command {
            ModelsCommand::List { with_active } => {
                let query: &[(&str, &str)] = if with_active {
                    &[("with_active", "true")]
                } else {
                    &[]
                };
                from_client(client.get_with_query("/api/models", query))
            }
            ModelsCommand::Catalog => from_client(client.get("/api/models/catalog")),
            ModelsCommand::Download {
                catalog_id,
                wait,
                timeout_secs,
            } => start_job(
                &client,
                client.post("/api/models/download", &json!({ "model_id": catalog_id })),
                wait,
                timeout_secs,
            ),
            ModelsCommand::Use { model_id } => from_client(
                client.put("/api/models/active", &json!({ "model_id": model_id })),
            ),
            ModelsCommand::Register {
                model_id,
                name,
                local_path,
                skeleton_id,
                licence,
                commercial_ok,
                expected_sha256,
                output_format,
                input_size,
            } => {
                if !input_size.is_empty() && input_size.len() != 4 {
                    return (
                        ExitClass::Usage,
                        json!({
                            "error": format!("--input-size must have exactly 4 dimensions (got {})", input_size.len()),
                            "status": Value::Null,
                        }),
                    );
                }
                let display_name = name.unwrap_or_else(|| model_id.clone());
                let mut body = json!({
                    "model_id": model_id,
                    "name": display_name,
                    "local_path": local_path,
                    "skeleton_id": skeleton_id,
                    "licence": licence,
                    "commercial_ok": commercial_ok,
                });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(sha) = expected_sha256 {
                        obj.insert("expected_sha256".to_string(), json!(sha));
                    }
                    if let Some(fmt) = output_format {
                        obj.insert("output_format".to_string(), json!(fmt));
                    }
                    if !input_size.is_empty() {
                        obj.insert("input_size".to_string(), json!(input_size));
                    }
                }
                from_client(client.post("/api/models/register", &body))
            }
        },
        Command::Labels { command } => match command {
            LabelsCommand::List {
                status,
                exercise_id,
                video_id,
                rep_id,
                include_submissions,
                limit,
                offset,
                envelope,
            } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(s) = status {
                    owned.push(("status", s));
                }
                if let Some(ex) = exercise_id {
                    owned.push(("exercise_id", ex));
                }
                if let Some(v) = video_id {
                    owned.push(("video_id", v));
                }
                if let Some(r) = rep_id {
                    owned.push(("rep_id", r));
                }
                if let Some(inc) = include_submissions {
                    owned.push(("include_submissions", inc.to_string()));
                }
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                if envelope {
                    owned.push(("envelope", "true".to_string()));
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/labels", &qref))
            }
            LabelsCommand::Delete { id } => from_client(client.delete(&format!(
                "/api/labels/{}",
                encode_path_segment(&id)
            ))),
            LabelsCommand::Create {
                video_id,
                person_id,
                exercise_id,
                start_ms,
                end_ms,
                quality,
                fault_joints,
                notes,
            } => from_client(client.post(
                "/api/labels",
                &json!({
                    "video_id": video_id,
                    "person_id": person_id,
                    "exercise_id": exercise_id,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "quality": quality,
                    "fault_joints": fault_joints,
                    "notes": notes,
                }),
            )),
        },
        Command::Reps { command } => match command {
            RepsCommand::Propose {
                video_id,
                keyframes,
                overwrite,
                wait,
                timeout_secs,
            } => {
                let mut body = Map::new();
                if let Some(id) = video_id {
                    body.insert("video_id".to_string(), json!(id));
                }
                if let Some(n) = keyframes {
                    body.insert("keyframes".to_string(), json!(n));
                }
                body.insert("overwrite".to_string(), json!(overwrite));
                start_job(
                    &client,
                    client.post("/api/jobs/reps", &Value::Object(body)),
                    wait,
                    timeout_secs,
                )
            }
            RepsCommand::List {
                video_id,
                exercise_id,
                split,
                compact,
                limit,
                offset,
                envelope,
            } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(v) = video_id.filter(|s| !s.trim().is_empty()) {
                    owned.push(("video_id", v));
                }
                if let Some(ex) = exercise_id {
                    owned.push(("exercise_id", ex));
                }
                if let Some(s) = split {
                    owned.push(("split", s));
                }
                if compact {
                    owned.push(("compact", "true".to_string()));
                }
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                if envelope {
                    owned.push(("envelope", "true".to_string()));
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/reps", &qref))
            }
            RepsCommand::Inspect {
                rep_id,
                include_metrics,
            } => {
                let task_path = format!(
                    "/api/label-tasks/{}/files/task.json",
                    encode_path_segment(&rep_id)
                );
                let task = match client.get(&task_path) {
                    Ok(v) => v,
                    Err(err) => return (err.exit_class(), err.to_json()),
                };
                let metrics = if include_metrics {
                    let m_path = format!(
                        "/api/label-tasks/{}/files/metrics.json",
                        encode_path_segment(&rep_id)
                    );
                    match client.get(&m_path) {
                        Ok(v) => Some(v),
                        Err(err) => return (err.exit_class(), err.to_json()),
                    }
                } else {
                    None
                };
                let mut obj = json!({ "rep_id": rep_id, "task": task });
                if let Some(m) = metrics {
                    obj["metrics"] = m;
                }
                ok(obj)
            }
            RepsCommand::File { rep_id, name, out } => {
                let path = format!(
                    "/api/label-tasks/{}/files/{}",
                    encode_path_segment(&rep_id),
                    encode_path_segment(&name)
                );
                from_client(client.download_to_file(&path, &out))
            }
        },
        Command::Rubrics { command } => match command {
            RubricsCommand::List => from_client(client.get("/api/rubrics")),
            RubricsCommand::Get { exercise_id } => from_client(client.get(&format!(
                "/api/rubrics/{}",
                encode_path_segment(&exercise_id)
            ))),
            RubricsCommand::SetFault {
                exercise_id,
                fault_id,
                enabled,
            } => from_client(client.patch(
                &format!(
                    "/api/rubrics/{}/faults/{}",
                    encode_path_segment(&exercise_id),
                    encode_path_segment(&fault_id)
                ),
                &json!({ "auto_label_enabled": enabled }),
            )),
        },
        Command::Label { command } => match command {
            LabelCommand::Next {
                model,
                exercise_id,
                split,
            } => {
                let mut owned: Vec<(&str, &str)> = Vec::new();
                if let Some(m) = model.as_deref().filter(|s| !s.trim().is_empty()) {
                    owned.push(("model", m));
                }
                if let Some(e) = exercise_id.as_deref().filter(|s| !s.trim().is_empty()) {
                    owned.push(("exercise_id", e));
                }
                if let Some(sp) = split.as_deref().filter(|s| !s.trim().is_empty()) {
                    owned.push(("split", sp));
                }
                from_client(client.get_with_query("/api/label-tasks/next", &owned))
            }
            LabelCommand::Submit { rep_id, file, stdin } => {
                let raw = if stdin {
                    let mut buf = String::new();
                    match std::io::stdin().read_to_string(&mut buf) {
                        Ok(_) => buf,
                        Err(err) => {
                            return (
                                ExitClass::ApiError,
                                json!({ "error": format!("failed to read submission from stdin: {err}"), "status": Value::Null }),
                            );
                        }
                    }
                } else if let Some(path) = file {
                    match std::fs::read_to_string(&path) {
                        Ok(s) => s,
                        Err(err) => {
                            return (
                                ExitClass::ApiError,
                                json!({ "error": format!("cannot read submission file {}: {err}", path.display()), "status": Value::Null }),
                            );
                        }
                    }
                } else {
                    return (
                        ExitClass::Usage,
                        json!({ "error": "either --file PATH or --stdin is required", "status": Value::Null }),
                    );
                };
                let body: Value = match serde_json::from_str(&raw) {
                    Ok(v @ Value::Object(_)) => v,
                    Ok(_) => {
                        return (
                            ExitClass::ApiError,
                            json!({ "error": "submission JSON must be an object", "status": Value::Null }),
                        );
                    }
                    Err(err) => {
                        return (
                            ExitClass::ApiError,
                            json!({ "error": format!("invalid submission JSON: {err}"), "status": Value::Null }),
                        );
                    }
                };
                from_client(client.post(
                    &format!("/api/label-tasks/{}/submit", encode_path_segment(&rep_id)),
                    &body,
                ))
            }
            LabelCommand::Summary => from_client(client.get("/api/label-tasks/summary")),
            LabelCommand::Release { rep_id, model } => {
                let mut body = Map::new();
                if let Some(m) = model {
                    body.insert("model".to_string(), json!(m));
                }
                from_client(client.post(
                    &format!("/api/label-tasks/{}/release", encode_path_segment(&rep_id)),
                    &Value::Object(body),
                ))
            }
            LabelCommand::Disputed {
                exercise_id,
                video_id,
                rep_id,
                include_submissions,
                limit,
                offset,
                envelope,
            } => {
                let mut owned: Vec<(&str, String)> = vec![("status", "disputed".to_string())];
                if let Some(ex) = exercise_id {
                    owned.push(("exercise_id", ex));
                }
                if let Some(v) = video_id {
                    owned.push(("video_id", v));
                }
                if let Some(r) = rep_id {
                    owned.push(("rep_id", r));
                }
                if let Some(inc) = include_submissions {
                    owned.push(("include_submissions", inc.to_string()));
                }
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                if envelope {
                    owned.push(("envelope", "true".to_string()));
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/labels", &qref))
            }
            LabelCommand::Resolve {
                label_id,
                overall,
                status,
                notes,
                fault_verdicts,
            } => {
                let mut body = json!({ "overall": overall });
                if let (Some(obj), Some(st)) = (body.as_object_mut(), status) {
                    obj.insert("status".to_string(), json!(st));
                }
                if let (Some(obj), Some(n)) = (body.as_object_mut(), notes) {
                    obj.insert("notes".to_string(), json!(n));
                }
                if let (Some(obj), Some(fv_raw)) = (body.as_object_mut(), fault_verdicts) {
                    let parsed_text = if let Some(path) = fv_raw.strip_prefix('@') {
                        match std::fs::read_to_string(path) {
                            Ok(s) => s,
                            Err(err) => {
                                return (
                                    ExitClass::ApiError,
                                    json!({ "error": format!("cannot read fault verdicts file {path}: {err}"), "status": Value::Null }),
                                );
                            }
                        }
                    } else {
                        fv_raw
                    };
                    match serde_json::from_str::<Value>(&parsed_text) {
                        Ok(arr @ Value::Array(_)) => {
                            obj.insert("fault_verdicts".to_string(), arr);
                        }
                        Ok(_) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": "--fault-verdicts must be a JSON array", "status": Value::Null }),
                            );
                        }
                        Err(err) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": format!("invalid --fault-verdicts JSON: {err}"), "status": Value::Null }),
                            );
                        }
                    }
                }
                from_client(client.post(
                    &format!("/api/labels/{}/resolve", encode_path_segment(&label_id)),
                    &body,
                ))
            }
            LabelCommand::Autolabel {
                provider,
                model,
                api_key_env,
                base_url,
                exercise_id,
                max_tasks,
                max_retries,
                delay_ms,
                wait,
                timeout_secs,
            } => {
                let mut body = json!({
                    "provider": provider,
                    "model": model,
                    "api_key_env": api_key_env,
                });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(u) = base_url {
                        obj.insert("base_url".to_string(), json!(u));
                    }
                    if let Some(e) = exercise_id {
                        obj.insert("exercise_id".to_string(), json!(e));
                    }
                    if let Some(n) = max_tasks {
                        obj.insert("max_tasks".to_string(), json!(n));
                    }
                    if let Some(n) = max_retries {
                        obj.insert("max_retries".to_string(), json!(n));
                    }
                    if let Some(d) = delay_ms {
                        obj.insert("delay_ms".to_string(), json!(d));
                    }
                }
                start_job(&client, client.post("/api/jobs/autolabel", &body), wait, timeout_secs)
            }
            LabelCommand::ImportGold { file } => from_client(client.post(
                "/api/labels/gold/import",
                &json!({ "path": file.to_string_lossy() }),
            )),
            LabelCommand::Calibrate {
                exercise_id,
                kappa_threshold,
                min_samples,
                seed,
                apply,
            } => {
                let mut body = json!({ "apply": apply });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(e) = exercise_id {
                        obj.insert("exercise_id".to_string(), json!(e));
                    }
                    if let Some(k) = kappa_threshold {
                        obj.insert("kappa_threshold".to_string(), json!(k));
                    }
                    if let Some(n) = min_samples {
                        obj.insert("min_samples".to_string(), json!(n));
                    }
                    if let Some(s) = seed {
                        obj.insert("seed".to_string(), json!(s));
                    }
                }
                from_client(client.post("/api/label-tasks/calibrate", &body))
            }
            LabelCommand::Calibration => {
                from_client(client.get("/api/label-tasks/calibration"))
            }
        },
        Command::Bundle { command } => match command {
            BundleCommand::Verify { dir } => {
                let query: Vec<(&str, &str)> = match dir.as_deref().filter(|s| !s.trim().is_empty()) {
                    Some(d) => vec![("dir", d)],
                    None => vec![],
                };
                from_client(client.get_with_query("/api/bundle/verify", &query))
            }
            BundleCommand::Load { dir } => {
                let body = match dir {
                    Some(d) => json!({ "dir": d }),
                    None => json!({}),
                };
                from_client(client.post("/api/bundle/load", &body))
            }
            BundleCommand::Bench { .. } => unreachable!("Command::Bundle::Bench handled above"),
        },
        Command::Benchmark => from_client(client.get("/api/benchmark")),
        Command::Settings { command } => match command {
            SettingsCommand::Get => from_client(client.get("/api/settings")),
            SettingsCommand::Schema => from_client(client.get("/api/settings/schema")),
            SettingsCommand::Set { pairs, dry_run } => {
                let current = match client.get("/api/settings") {
                    Ok(v) => v.get("settings").cloned().unwrap_or(Value::Null),
                    Err(err) => return (err.exit_class(), err.to_json()),
                };
                let mut updated = current;
                for (key, value) in pairs {
                    if let Err(err) = set_dotted_key(&mut updated, &key, value) {
                        return (
                            ExitClass::Usage,
                            json!({ "error": err.to_string(), "status": Value::Null }),
                        );
                    }
                }
                let query: &[(&str, &str)] = if dry_run {
                    &[("dry_run", "true")]
                } else {
                    &[]
                };
                from_client(client.put_with_query("/api/settings", query, &updated))
            }
            SettingsCommand::Reset => {
                from_client(client.post("/api/settings/reset", &json!({})))
            }
        },
        Command::Log { limit } => {
            let query_value = limit.map(|n| n.to_string());
            let query: &[(&str, &str)] = match query_value.as_deref() {
                Some(s) => &[("limit", s)],
                None => &[],
            };
            from_client(client.get_with_query("/api/agent-log", query))
        }
        Command::Mcp {
            action: Some(action),
            ..
        } => execute_mcp_action(action, &resolved.url),
        Command::Mcp { action: None, .. } => unreachable!("stdio mcp handled in run_from"),
        Command::Service { command } => execute_service_command(command),
        Command::Path { command } => execute_path_command(command),
    }
}

fn execute_update_command(
    command: Option<UpdateCommand>,
    server_opt: Option<&str>,
    actor: &str,
) -> (ExitClass, Value) {
    match command.unwrap_or(UpdateCommand::Check {
        force: true,
        data_dir: None,
    }) {
        UpdateCommand::Check { force, data_dir } => {
            let dir = data_dir.unwrap_or_else(autostart::default_user_data_dir);
            let status = updater::check_for_updates(&dir, force);
            match serde_json::to_value(status) {
                Ok(v) => ok(v),
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        UpdateCommand::Install {
            target,
            version,
            dry_run,
            no_launch,
            no_restart,
            target_path,
            data_dir,
        } => {
            let dir = data_dir.unwrap_or_else(autostart::default_user_data_dir);
            let opts = updater::ApplyUpdateOptions {
                target,
                version,
                dry_run,
                launch_installer: !no_launch,
                target_cli_path: target_path,
            };
            match updater::apply_update(&dir, &opts, |_, _| {}, || false) {
                Ok(mut res) => {
                    if !res.dry_run
                        && res.action_taken == "replaced_cli"
                        && !no_restart
                    {
                        let resolved = resolve_server_target(server_opt, Some(&dir));
                        if autostart::is_workbench_healthy(&resolved.url) {
                            let (cls, _) = stop_running_server(&resolved.url, actor, false);
                            if cls == ExitClass::Success {
                                let cfg = build_autostart_config(false, None, None, Some(dir.clone()));
                                if autostart::ensure_default_server_running(8765, &cfg).is_ok() {
                                    res.restart_required = false;
                                    res.next_step = "CLI updated and local motions server restarted cleanly.".to_string();
                                }
                            }
                        }
                    }
                    match serde_json::to_value(res) {
                        Ok(v) => ok(v),
                        Err(e) => (
                            ExitClass::ApiError,
                            json!({ "error": e.to_string(), "status": Value::Null }),
                        ),
                    }
                }
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        UpdateCommand::Prefs {
            auto_check,
            dismiss,
            clear_dismissed,
            data_dir,
        } => {
            let dir = data_dir.unwrap_or_else(autostart::default_user_data_dir);
            let dismissed_opt = if clear_dismissed {
                Some(None)
            } else {
                dismiss.map(Some)
            };
            match updater::update_prefs(&dir, auto_check, dismissed_opt) {
                Ok(st) => match serde_json::to_value(st) {
                    Ok(v) => ok(v),
                    Err(e) => (
                        ExitClass::ApiError,
                        json!({ "error": e.to_string(), "status": Value::Null }),
                    ),
                },
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
    }
}

fn execute_path_command(command: PathCommand) -> (ExitClass, Value) {
    let env = path_install::PathEnv::current();
    match command {
        PathCommand::Status => {
            let status = path_install::path_status(&env, None);
            match serde_json::to_value(status) {
                Ok(v) => ok(v),
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        PathCommand::Install {
            bin,
            force,
            dry_run,
            auto,
        } => {
            let opts = path_install::PathOptions {
                source_bin: bin,
                auto_mode: auto,
                force,
                dry_run,
                apply_os_commands: true,
            };
            match path_install::install_to_path(&env, &opts) {
                Ok(res) => match serde_json::to_value(res) {
                    Ok(v) => ok(v),
                    Err(e) => (
                        ExitClass::ApiError,
                        json!({ "error": e.to_string(), "status": Value::Null }),
                    ),
                },
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        PathCommand::Uninstall { dry_run } => {
            match path_install::uninstall_from_path(&env, dry_run, true) {
                Ok(res) => match serde_json::to_value(res) {
                    Ok(v) => ok(v),
                    Err(e) => (
                        ExitClass::ApiError,
                        json!({ "error": e.to_string(), "status": Value::Null }),
                    ),
                },
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
    }
}

pub(crate) fn build_mcp_config_json(server_url: &str) -> (ExitClass, Value) {
    let base = server_url.trim().trim_end_matches('/');
    let mcp_http_url = format!("{base}/mcp");
    let motions_bin = mcp_install::resolve_motions_binary();
    let args = if autostart::parse_loopback_host_port(base).is_some() {
        vec![
            "mcp".to_string(),
            "--actor".to_string(),
            "agent:desktop".to_string(),
        ]
    } else {
        vec![
            "mcp".to_string(),
            "--server".to_string(),
            base.to_string(),
            "--actor".to_string(),
            "agent:desktop".to_string(),
        ]
    };
    let command_line = format!("\"{motions_bin}\" {}", args.join(" "));
    let cli_install_command = format!("\"{motions_bin}\" mcp install --server {base}");
    ok(json!({
        "server_url": base,
        "mcp_http_url": mcp_http_url,
        "motions_bin": motions_bin,
        "cli_available": true,
        "default_transport": "stdio",
        "autostart": true,
        "args": args,
        "command_line": command_line,
        "cli_install_command": cli_install_command,
        "config_json": {
            "mcpServers": {
                "motions": {
                    "command": motions_bin,
                    "args": args,
                }
            }
        },
        "http_config_json": {
            "mcpServers": {
                "motions": {
                    "url": mcp_http_url,
                }
            }
        },
    }))
}

fn write_optional_out(out: Option<&std::path::Path>, value: &Value) -> Result<(), String> {
    if let Some(path) = out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
        std::fs::write(path, format!("{text}\n")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_local_bench_bundle(
    dir: &std::path::Path,
    iters: usize,
    out: Option<&std::path::Path>,
) -> (ExitClass, Value) {
    match motions_inference::benchmark_bundle(dir, iters) {
        Ok(report) => match serde_json::to_value(report) {
            Ok(v) => {
                if let Err(e) = write_optional_out(out, &v) {
                    return (
                        ExitClass::ApiError,
                        json!({ "error": format!("failed writing output file: {e}"), "status": Value::Null }),
                    );
                }
                ok(v)
            }
            Err(e) => (
                ExitClass::ApiError,
                json!({ "error": e.to_string(), "status": Value::Null }),
            ),
        },
        Err(e) => (
            ExitClass::ApiError,
            json!({ "error": e.to_string(), "status": Value::Null }),
        ),
    }
}

fn run_local_shootout(
    clips: &[PathBuf],
    pose_models: &[PathBuf],
    out: Option<&std::path::Path>,
    max_frames: Option<usize>,
) -> (ExitClass, Value) {
    let mut backends: Vec<Box<dyn motions_inference::PoseBackend>> =
        Vec::with_capacity(pose_models.len());
    for (idx, path) in pose_models.iter().enumerate() {
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("onnx_pose_{idx}"));
        let shape = motions_inference::inspect_onnx_input_size(path)
            .ok()
            .flatten();
        let (h, w, fmt) = if let Some(ref dims) = shape
            && dims.len() == 4
            && dims[3] == 3
        {
            (dims[1], dims[2], motions_inference::OneStageFormat::MoveNet17)
        } else if let Some(ref dims) = shape
            && dims.len() == 4
        {
            let fmt = if model_id.to_ascii_lowercase().contains("movenet") {
                motions_inference::OneStageFormat::MoveNet17
            } else {
                motions_inference::OneStageFormat::SimpleKeypoints
            };
            (dims[2], dims[3], fmt)
        } else {
            (256, 256, motions_inference::OneStageFormat::SimpleKeypoints)
        };
        match motions_inference::OneStageOnnxPoseBackend::load(
            path,
            &model_id,
            "1.0.0",
            motions_core::SkeletonId::Coco17,
            h,
            w,
            fmt,
        ) {
            Ok(b) => backends.push(Box::new(b)),
            Err(e) => {
                return (
                    ExitClass::ApiError,
                    json!({ "error": format!("failed loading pose model {}: {e}", path.display()), "status": Value::Null }),
                );
            }
        }
    }
    match motions_inference::run_shootout(clips, &mut backends, max_frames) {
        Ok(results) => match serde_json::to_value(results) {
            Ok(v) => {
                if let Err(e) = write_optional_out(out, &v) {
                    return (
                        ExitClass::ApiError,
                        json!({ "error": format!("failed writing output file: {e}"), "status": Value::Null }),
                    );
                }
                ok(v)
            }
            Err(e) => (
                ExitClass::ApiError,
                json!({ "error": e.to_string(), "status": Value::Null }),
            ),
        },
        Err(e) => (
            ExitClass::ApiError,
            json!({ "error": e.to_string(), "status": Value::Null }),
        ),
    }
}

fn run_local_stress_test(
    bundle: Option<&std::path::Path>,
    out: Option<&std::path::Path>,
) -> (ExitClass, Value) {
    match motions_inference::run_stress_suite(bundle) {
        Ok(report) => {
            let passed = report.all_passed;
            match serde_json::to_value(report) {
                Ok(v) => {
                    if let Err(e) = write_optional_out(out, &v) {
                        return (
                            ExitClass::ApiError,
                            json!({ "error": format!("failed writing output file: {e}"), "status": Value::Null }),
                        );
                    }
                    let class = if passed {
                        ExitClass::Success
                    } else {
                        ExitClass::ApiError
                    };
                    (class, v)
                }
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        Err(e) => (
            ExitClass::ApiError,
            json!({ "error": e.to_string(), "status": Value::Null }),
        ),
    }
}

fn execute_mcp_action(action: McpCommand, server_url: &str) -> (ExitClass, Value) {
    let env = mcp_install::PlatformEnv::current();
    match action {
        McpCommand::Config => build_mcp_config_json(server_url),
        McpCommand::Status => {
            let clients = mcp_install::list_client_statuses_for_server(&env, Some(server_url));
            let detected_count = clients.iter().filter(|c| c.detected).count();
            let installed_count = clients.iter().filter(|c| c.installed).count();
            let unhealthy_count = clients.iter().filter(|c| c.installed && !c.healthy).count();
            ok(json!({
                "os": env.os,
                "motions_bin": mcp_install::resolve_motions_binary(),
                "server_url": server_url,
                "mcp_http_url": format!("{}/mcp", server_url.trim().trim_end_matches('/')),
                "detected_count": detected_count,
                "installed_count": installed_count,
                "unhealthy_count": unhealthy_count,
                "clients": clients,
            }))
        }
        McpCommand::Install {
            clients,
            all,
            transport,
            motions_bin,
            dry_run,
        } => {
            let Some(tr) = mcp_install::McpTransport::parse(&transport) else {
                return (
                    ExitClass::Usage,
                    json!({ "error": format!("invalid transport '{transport}'"), "status": Value::Null }),
                );
            };
            let selected = match mcp_install::select_target_clients(&env, &clients, all, false) {
                Ok(list) => list,
                Err(e) => {
                    return (
                        ExitClass::Usage,
                        json!({ "error": e.to_string(), "status": Value::Null }),
                    );
                }
            };
            let target = mcp_install::InstallTarget {
                motions_bin: motions_bin.unwrap_or_else(mcp_install::resolve_motions_binary),
                server_url: server_url.to_string(),
                transport: tr,
                cli_available: true,
            };
            let results: Vec<_> = selected
                .iter()
                .map(|&c| mcp_install::install_for_client(&env, c, &target, dry_run))
                .collect();
            let any_err = results.iter().any(|r| r.error.is_some());
            let class = if any_err {
                ExitClass::ApiError
            } else {
                ExitClass::Success
            };
            (
                class,
                json!({
                    "ok": !any_err,
                    "dry_run": dry_run,
                    "transport": tr.as_str(),
                    "motions_bin": target.motions_bin,
                    "server_url": target.server_url,
                    "mcp_http_url": target.mcp_http_url(),
                    "selected_count": selected.len(),
                    "results": results,
                    "note": if selected.is_empty() {
                        Some("No installed AI agent directories were detected. Pass --clients <id> or --all to write configs explicitly.")
                    } else {
                        None
                    },
                }),
            )
        }
        McpCommand::Uninstall {
            clients,
            all,
            dry_run,
        } => {
            let selected = match mcp_install::select_target_clients(&env, &clients, all, true) {
                Ok(list) => list,
                Err(e) => {
                    return (
                        ExitClass::Usage,
                        json!({ "error": e.to_string(), "status": Value::Null }),
                    );
                }
            };
            let results: Vec<_> = selected
                .iter()
                .map(|&c| mcp_install::uninstall_for_client(&env, c, dry_run))
                .collect();
            let any_err = results.iter().any(|r| r.error.is_some());
            let class = if any_err {
                ExitClass::ApiError
            } else {
                ExitClass::Success
            };
            (
                class,
                json!({
                    "ok": !any_err,
                    "dry_run": dry_run,
                    "selected_count": selected.len(),
                    "results": results,
                }),
            )
        }
    }
}

fn execute_service_command(command: ServiceCommand) -> (ExitClass, Value) {
    let env = mcp_install::PlatformEnv::current();
    match command {
        ServiceCommand::Status { port } => {
            let opts = service::ServiceOptions {
                port,
                ..service::ServiceOptions::default()
            };
            ok(serde_json::to_value(service::service_status(&env, &opts)).unwrap_or_default())
        }
        ServiceCommand::Install {
            port,
            workbench_bin,
            repo_root,
            data_dir,
            dry_run,
        } => {
            let opts = service::ServiceOptions {
                port,
                workbench_bin,
                repo_root,
                data_dir,
                dry_run,
                apply_os_commands: true,
            };
            match service::install_service(&env, &opts) {
                Ok(res) => ok(serde_json::to_value(res).unwrap_or_default()),
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        ServiceCommand::Uninstall { port, dry_run } => {
            let opts = service::ServiceOptions {
                port,
                dry_run,
                ..service::ServiceOptions::default()
            };
            match service::uninstall_service(&env, &opts) {
                Ok(res) => ok(serde_json::to_value(res).unwrap_or_default()),
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
    }
}

fn start_job(
    client: &Client,
    started: Result<Value, ClientError>,
    wait: bool,
    timeout_secs: u64,
) -> (ExitClass, Value) {
    let started = match started {
        Ok(v) => v,
        Err(err) => return (err.exit_class(), err.to_json()),
    };
    if !wait {
        return ok(started);
    }
    let Some(job_id) = started.get("job_id").and_then(Value::as_str) else {
        return (
            ExitClass::ApiError,
            json!({
                "error": "job-start response did not contain a job_id string",
                "status": Value::Null,
                "response": started,
            }),
        );
    };
    wait_for_job(client, job_id, timeout_secs)
}

fn wait_for_job(client: &Client, job_id: &str, timeout_secs: u64) -> (ExitClass, Value) {
    let start = Instant::now();
    let timeout = Duration::from_secs(timeout_secs);
    let path = format!("/api/jobs/{}", encode_path_segment(job_id));

    loop {
        match client.get(&path) {
            Ok(job) => {
                let status = job.get("status").and_then(Value::as_str).unwrap_or("");
                if status == "succeeded" {
                    return ok(job);
                }
                if status == "failed" || status == "cancelled" {
                    return (ExitClass::ApiError, job);
                }
            }
            Err(err) => return (err.exit_class(), err.to_json()),
        }

        if start.elapsed() >= timeout {
            return (
                ExitClass::ApiError,
                json!({
                    "error": format!("timed out waiting for job {job_id} after {timeout_secs} seconds"),
                    "status": Value::Null,
                    "job_id": job_id,
                }),
            );
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_code_mapping_is_stable() {
        assert_eq!(exit_code(ExitClass::Success), 0);
        assert_eq!(exit_code(ExitClass::ApiError), 1);
        assert_eq!(exit_code(ExitClass::Usage), 2);
        assert_eq!(exit_code(ExitClass::Unreachable), 3);
    }

    #[test]
    fn set_dotted_key_updates_nested_and_top_level_values() {
        let mut settings = serde_json::to_value(SettingsFixture::default()).expect("serialize settings");
        set_dotted_key(&mut settings, "bridge.window.duration_ms", json!(6000))
            .expect("set nested key");
        set_dotted_key(&mut settings, "split_seed", json!(7)).expect("set top-level key");

        assert_eq!(settings["bridge"]["window"]["duration_ms"], json!(6000));
        assert_eq!(settings["bridge"]["window"]["num_steps"], json!(60));
        assert_eq!(settings["split_seed"], json!(7));
    }

    #[test]
    fn set_dotted_key_rejects_unknown_or_invalid_paths() {
        let mut settings = json!({ "split_seed": 42, "bridge": { "window": { "num_steps": 60 } } });
        assert!(set_dotted_key(&mut settings, "typo_key", json!(1)).is_err());
        assert!(set_dotted_key(&mut settings, "bridge.typo.num_steps", json!(1)).is_err());
        assert!(set_dotted_key(&mut settings, "split_seed.child", json!(1)).is_err());
        assert!(set_dotted_key(&mut settings, "", json!(1)).is_err());
        assert!(set_dotted_key(&mut settings, "bridge..num_steps", json!(1)).is_err());
        assert_eq!(settings["split_seed"], json!(42));
    }

    #[test]
    fn set_dotted_key_rejects_wrong_value_types_with_key_name() {
        let mut settings = json!({
            "default_train_epochs": 12,
            "split_train_ratio": 0.7,
            "default_judging_engine": "onnx",
            "bridge": { "window": { "num_steps": 60 } }
        });
        let err_int = set_dotted_key(&mut settings, "default_train_epochs", json!("twelve"))
            .unwrap_err()
            .to_string();
        assert!(err_int.contains("default_train_epochs") && err_int.contains("integer"), "{err_int}");

        let err_float_in_int = set_dotted_key(&mut settings, "bridge.window.num_steps", json!(12.5))
            .unwrap_err()
            .to_string();
        assert!(err_float_in_int.contains("bridge.window.num_steps"), "{err_float_in_int}");

        let err_str = set_dotted_key(&mut settings, "default_judging_engine", json!(123))
            .unwrap_err()
            .to_string();
        assert!(err_str.contains("default_judging_engine") && err_str.contains("string"), "{err_str}");

        let err_obj = set_dotted_key(&mut settings, "bridge.window", json!(1))
            .unwrap_err()
            .to_string();
        assert!(err_obj.contains("bridge.window"), "{err_obj}");

        // Integer is valid for float fields.
        assert!(set_dotted_key(&mut settings, "split_train_ratio", json!(1)).is_ok());
    }

    #[test]
    fn parse_kv_pair_parses_json_values_else_strings() {
        assert_eq!(
            parse_kv_pair("bridge.window.duration_ms=6000").unwrap(),
            ("bridge.window.duration_ms".to_string(), json!(6000))
        );
        assert_eq!(
            parse_kv_pair("default_judging_engine=baseline").unwrap(),
            ("default_judging_engine".to_string(), json!("baseline"))
        );
        assert_eq!(
            parse_kv_pair("bridge.window.num_steps=60").unwrap().1,
            json!(60)
        );
        assert_eq!(
            parse_kv_pair("quoted=\"onnx\"").unwrap().1,
            json!("onnx")
        );
        assert_eq!(
            parse_kv_pair("arr=[1,2]").unwrap().1,
            json!([1, 2])
        );
        assert!(parse_kv_pair("no_equals_sign").is_err());
        assert!(parse_kv_pair("=5").is_err());
    }

    #[test]
    fn reps_cli_arguments_parse() {
        let cli = Cli::try_parse_from([
            "motions",
            "reps",
            "propose",
            "--video-id",
            "vid_1",
            "--keyframes",
            "10",
            "--overwrite",
            "--wait",
        ])
        .expect("propose args parse");
        match cli.command.expect("command") {
            Command::Reps {
                command:
                    RepsCommand::Propose {
                        video_id,
                        keyframes,
                        overwrite,
                        wait,
                        ..
                    },
            } => {
                assert_eq!(video_id.as_deref(), Some("vid_1"));
                assert_eq!(keyframes, Some(10));
                assert!(overwrite && wait);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "motions",
            "reps",
            "file",
            "vid_1_r0",
            "grid.png",
            "--out",
            "/tmp/g.png",
        ])
        .expect("file args parse");
        match cli.command.expect("command") {
            Command::Reps {
                command:
                    RepsCommand::File {
                        rep_id,
                        name,
                        out,
                    },
            } => {
                assert_eq!(rep_id, "vid_1_r0");
                assert_eq!(name, "grid.png");
                assert_eq!(out, PathBuf::from("/tmp/g.png"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        assert_eq!(
            run_from(["motions", "reps", "file", "vid_1_r0", "grid.png"]),
            2,
            "missing --out is a usage error"
        );
    }

    #[test]
    fn rubrics_and_label_cli_arguments_parse() {
        let cli = Cli::try_parse_from(["motions", "rubrics", "get", "squat"]).expect("rubrics get");
        assert!(matches!(
            cli.command,
            Some(Command::Rubrics { command: RubricsCommand::Get { exercise_id } }) if exercise_id == "squat"
        ));

        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "next",
            "--model",
            "claude-opus-5-5",
            "--exercise-id",
            "squat",
        ])
        .expect("label next");
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Next { model, exercise_id, split }
            }) if model.as_deref() == Some("claude-opus-5-5")
                && exercise_id.as_deref() == Some("squat")
                && split.is_none()
        ));

        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "submit",
            "vid_1_r0",
            "--file",
            "/tmp/sub.json",
        ])
        .expect("label submit --file");
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Submit { rep_id, file, stdin }
            }) if rep_id == "vid_1_r0"
                && file.as_deref() == Some(std::path::Path::new("/tmp/sub.json"))
                && !stdin
        ));

        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "submit",
            "vid_1_r0",
            "--stdin",
        ])
        .expect("label submit --stdin");
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Submit { stdin, file: None, .. }
            }) if stdin
        ));

        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "resolve",
            "lbl_1",
            "--overall",
            "good",
            "--status",
            "gold",
            "--notes",
            "reviewed by clinician",
            "--fault-verdicts",
            "[{\"fault_id\":\"knee_valgus\",\"decided_by\":\"llm\",\"verdict\":\"no\",\"confidence\":0.9,\"reason\":\"aligned\"}]",
        ])
        .expect("label resolve");
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Resolve { label_id, overall, status, notes, fault_verdicts }
            }) if label_id == "lbl_1"
                && overall == "good"
                && status.as_deref() == Some("gold")
                && notes.as_deref() == Some("reviewed by clinician")
                && fault_verdicts.is_some()
        ));

        // Missing --file/--stdin and invalid enum values are usage errors (exit code 2).
        assert_eq!(
            run_from(["motions", "label", "submit", "vid_1_r0"]),
            2
        );
        assert_eq!(
            run_from([
                "motions",
                "label",
                "resolve",
                "lbl_1",
                "--overall",
                "ok",
            ]),
            2
        );
    }

    #[test]
    fn step5_and_step6_cli_arguments_parse() {
        let mcp_default = Cli::try_parse_from(["motions", "mcp", "--server", "http://127.0.0.1:9000", "--actor", "agent:custom"]).unwrap();
        assert!(!mcp_default.no_autostart);
        assert!(matches!(
            mcp_default.command,
            Some(Command::Mcp { action: None, .. })
        ));
        let mcp_no_auto = Cli::try_parse_from(["motions", "mcp", "--no-autostart", "--data-dir", "/tmp/md"]).unwrap();
        assert!(mcp_no_auto.no_autostart);
        assert!(matches!(
            mcp_no_auto.command,
            Some(Command::Mcp { action: None, data_dir: Some(_), .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "serve", "--port", "9090", "--no-auto-path"]).unwrap().command,
            Some(Command::Serve { port: 9090, no_auto_path: true, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "ui", "--view", "training", "--no-browser"]).unwrap().command,
            Some(Command::Ui { view: Some(ref v), no_browser: true, .. }) if v == "training"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "open"]).unwrap().command,
            Some(Command::Ui { view: None, browser: false, no_browser: false, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "ui", "--browser"]).unwrap().command,
            Some(Command::Ui { browser: true, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "status"]).unwrap().command,
            Some(Command::Server { command: ServerCommand::Status { .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "start", "--port", "9001"]).unwrap().command,
            Some(Command::Server { command: ServerCommand::Start { port: Some(9001), .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "stop", "--force"]).unwrap().command,
            Some(Command::Server { command: ServerCommand::Stop { force: true, .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "restart", "--port", "9002"]).unwrap().command,
            Some(Command::Server { command: ServerCommand::Restart { port: Some(9002), .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "mcp", "status"]).unwrap().command,
            Some(Command::Mcp { action: Some(McpCommand::Status), .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "mcp", "config"]).unwrap().command,
            Some(Command::Mcp { action: Some(McpCommand::Config), .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "mcp", "install", "--clients", "antigravity,cursor", "--transport", "http", "--dry-run"]).unwrap().command,
            Some(Command::Mcp { action: Some(McpCommand::Install { dry_run: true, .. }), .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "service", "status"]).unwrap().command,
            Some(Command::Service { command: ServiceCommand::Status { port: 8765 } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "service", "install", "--dry-run"]).unwrap().command,
            Some(Command::Service { command: ServiceCommand::Install { dry_run: true, .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "status"]).unwrap().command,
            Some(Command::Path { command: PathCommand::Status })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "install", "--dry-run", "--auto"]).unwrap().command,
            Some(Command::Path { command: PathCommand::Install { dry_run: true, auto: true, .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "uninstall", "--dry-run"]).unwrap().command,
            Some(Command::Path { command: PathCommand::Uninstall { dry_run: true } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "splits", "lock"]).unwrap().command,
            Some(Command::Splits { command: SplitsCommand::Lock })
        ));
        let cli = Cli::try_parse_from([
            "motions", "label", "autolabel",
            "--provider", "gemini",
            "--model", "gemini-2.5-flash",
            "--api-key-env", "GEMINI_API_KEY",
            "--base-url", "http://127.0.0.1:8080",
            "--exercise-id", "squat",
            "--max-tasks", "10",
            "--wait",
        ]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Autolabel { ref provider, ref model, ref api_key_env, max_tasks: Some(10), wait: true, .. }
            }) if provider == "gemini" && model == "gemini-2.5-flash" && api_key_env == "GEMINI_API_KEY"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "import-gold", "--file", "/tmp/gold.json"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::ImportGold { .. } })
        ));
        let cli = Cli::try_parse_from([
            "motions", "label", "calibrate",
            "--exercise-id", "squat",
            "--kappa-threshold", "0.7",
            "--min-samples", "3",
            "--seed", "9",
            "--apply",
        ]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Calibrate { exercise_id: Some(_), kappa_threshold: Some(k), min_samples: Some(3), seed: Some(9), apply: true }
            }) if (k - 0.7).abs() < 1e-6
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "calibration"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::Calibration })
        ));
        // Invalid provider is a clap usage error (exit 2).
        assert_eq!(
            run_from(["motions", "label", "autolabel", "--provider", "bad", "--model", "m", "--api-key-env", "E"]),
            2
        );
    }

    #[test]
    fn parity_flags_and_tui_cli_arguments_parse() {
        let cli = Cli::try_parse_from([
            "motions", "--human", "videos", "list", "--split", "train", "--limit", "5", "--has-dots",
        ]).unwrap();
        assert!(cli.human);
        assert!(matches!(
            cli.command,
            Some(Command::Videos { command: VideosCommand::List { split: Some(ref s), limit: Some(5), has_dots: Some(true), .. } }) if s == "train"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "videos", "delete", "vid_1"]).unwrap().command,
            Some(Command::Videos { command: VideosCommand::Delete { ref id } }) if id == "vid_1"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "videos", "dots-summary", "vid_1"]).unwrap().command,
            Some(Command::Videos { command: VideosCommand::DotsSummary { ref id } }) if id == "vid_1"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "extract", "--video-id", "a", "--video-id", "b", "--skip-existing"]).unwrap().command,
            Some(Command::Extract { ref video_ids, skip_existing: true, .. }) if video_ids == &vec!["a".to_string(), "b".to_string()]
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "splits", "auto", "--train-ratio", "0.7", "--val-ratio", "0.15", "--seed", "9"]).unwrap().command,
            Some(Command::Splits { command: SplitsCommand::Auto { train_ratio: Some(_), val_ratio: Some(_), seed: Some(9) } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "jobs", "cancel", "job_1"]).unwrap().command,
            Some(Command::Jobs { command: JobsCommand::Cancel { ref id } }) if id == "job_1"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "rubrics", "set-fault", "squat", "knee_valgus", "--enabled", "false"]).unwrap().command,
            Some(Command::Rubrics { command: RubricsCommand::SetFault { ref exercise_id, ref fault_id, enabled: false } })
            if exercise_id == "squat" && fault_id == "knee_valgus"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "release", "vid_1_r0", "--model", "m1"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::Release { ref rep_id, model: Some(ref m) } })
            if rep_id == "vid_1_r0" && m == "m1"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "reps", "inspect", "vid_1_r0", "--include-metrics"]).unwrap().command,
            Some(Command::Reps { command: RepsCommand::Inspect { ref rep_id, include_metrics: true } })
            if rep_id == "vid_1_r0"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "testing", "eval", "testvid_1", "--engine", "baseline"]).unwrap().command,
            Some(Command::Testing { command: TestingCommand::Eval { ref id, engine: Some(ref e), .. } })
            if id == "testvid_1" && e == "baseline"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "bundle", "verify", "--dir", "/tmp/b"]).unwrap().command,
            Some(Command::Bundle { command: BundleCommand::Verify { dir: Some(ref d) } }) if d == "/tmp/b"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "bundle", "bench", "--dir", "bundle", "--iters", "10"]).unwrap().command,
            Some(Command::Bundle { command: BundleCommand::Bench { iters: 10, .. } })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "shootout", "--clips", "a.mp4", "--pose-model", "m.onnx"]).unwrap().command,
            Some(Command::Shootout { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "stress-test"]).unwrap().command,
            Some(Command::StressTest { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "tui", "--tab", "models"]).unwrap().command,
            Some(Command::Tui { tab: Some(ref t) }) if t == "models"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "models", "register", "--model-id", "m1", "--path", "m.onnx", "--input-size", "1,192,192,3"]).unwrap().command,
            Some(Command::Models { command: ModelsCommand::Register { ref input_size, .. } }) if input_size == &vec![1, 192, 192, 3]
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update"]).unwrap().command,
            Some(Command::Update { command: None })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update", "check", "--force"]).unwrap().command,
            Some(Command::Update { command: Some(UpdateCommand::Check { force: true, .. }) })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update", "install", "--target", "desktop", "--dry-run"]).unwrap().command,
            Some(Command::Update { command: Some(UpdateCommand::Install { ref target, dry_run: true, .. }) }) if target == "desktop"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update", "prefs", "--auto-check", "false"]).unwrap().command,
            Some(Command::Update { command: Some(UpdateCommand::Prefs { auto_check: Some(false), .. }) })
        ));
    }

    #[test]
    fn non_tty_bare_motions_prints_help_and_exits_two() {
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
            assert_eq!(run_from(["motions"]), 2);
        }
    }

    #[test]
    fn usage_errors_map_to_exit_code_two() {
        assert_eq!(
            run_from(["motions", "settings", "set", "not_a_pair"]),
            2
        );
        assert_eq!(run_from(["motions", "unknown-command"]), 2);
    }

    #[derive(Serialize)]
    struct SettingsFixture {
        bridge: serde_json::Value,
        split_seed: u64,
    }

    impl Default for SettingsFixture {
        fn default() -> Self {
            Self {
                bridge: json!({ "window": { "duration_ms": 5000, "num_steps": 60 } }),
                split_seed: 42,
            }
        }
    }
}
