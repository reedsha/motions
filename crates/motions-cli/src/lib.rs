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
    /// Target Training session by ID (e.g. `session_0002`). Resolves the session's
    /// data directory from the catalog (`sessions.json`) so server.json discovery and
    /// auto-start use that session's engine. Ignored when `--server` is explicit.
    #[arg(long, global = true)]
    pub session: Option<String>,
    /// Explicit persistent data directory (catalog root for `--session` lookup, or the
    /// session data directory itself; also MOTIONS_DATA_DIR). Subcommand-level
    /// `--data-dir` flags (serve/mcp/ui/server/…) still take precedence for those commands.
    #[arg(long, global = true)]
    pub data_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Show pipeline steps and the exact next command to run.
    Status {
        /// Scope status output to one experiment line (`?line_id=` on /api/pipeline/status).
        #[arg(long)]
        line: Option<String>,
    },
    /// Show workbench server health.
    Health,
    /// Manage Training sessions (list, create, inspect, update, or open one).
    Sessions {
        #[command(subcommand)]
        command: SessionsCommand,
    },
    /// Manage experiment lines inside the connected Training session.
    Lines {
        #[command(subcommand)]
        command: LinesCommand,
    },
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
        /// Use a registered pose model by ID instead of the active one or a path override.
        #[arg(long)]
        pose_model_id: Option<String>,
        /// Re-extract videos whose existing dot-table provenance does not match the selected model.
        #[arg(long)]
        reextract_mismatched: bool,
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
        /// Training device (`auto`, `cpu`, `cuda`, or `mps`). Auto warns and uses CPU if a detected accelerator is not usable; explicit cuda/mps fail pre-flight when not usable.
        #[arg(long, default_value = "auto", value_parser = ["auto", "cpu", "cuda", "mps"])]
        device: String,
        /// Promote the new snapshot to live bundle/ even if its locked-test score is lower than the current champion.
        #[arg(long)]
        force_promote: bool,
        /// Allow training when contributing dot tables were extracted by different seeing models.
        #[arg(long)]
        allow_mixed_pose_models: bool,
        /// Training method name ("builtin" or a saved custom method).
        #[arg(long, default_value = "builtin")]
        method: String,
        /// Optional method configuration JSON object or `@path.json`.
        #[arg(long)]
        config: Option<String>,
        /// Acknowledge reusing the locked-test evaluation budget if exhausted.
        #[arg(long)]
        acknowledge_test_reuse: bool,
        /// Experiment line to train in (forwarded as `line_id`).
        #[arg(long)]
        line: Option<String>,
        /// Run strategy (`from_scratch` default, or `continue` from parent runs).
        #[arg(long, value_parser = ["from_scratch", "continue"])]
        strategy: Option<String>,
        /// Parent run ID (`continue` strategy). Repeat the flag for multiple parents.
        #[arg(long = "parent-run", value_delimiter = ',')]
        parent_run: Vec<String>,
        /// Why this run is being trained (forwarded as `rationale`).
        #[arg(long)]
        rationale: Option<String>,
        #[arg(long)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Inspect, promote/roll back, delete, or combine versioned training runs.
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
    /// List, inspect, or save exercise profiles (cycle/hold/intervals).
    Exercises {
        #[command(subcommand)]
        command: ExercisesCommand,
    },
    /// Compute body-dot signal curves for a video.
    Signals {
        #[command(subcommand)]
        command: SignalsCommand,
    },
    /// List or save custom training methods.
    Methods {
        #[command(subcommand)]
        command: MethodsCommand,
    },
    /// Import external landmark JSON into a video body-dot table.
    Dots {
        #[command(subcommand)]
        command: DotsCommand,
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
        /// Initial view/tab to display (e.g. training, overview, testing, settings, jobs, seeing-model, videos, dots, splits, reps, labels, train, bundle, step1..step8, or legacy dataset/review/models/system).
        #[arg(long)]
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
    /// Force fresh accelerator detection and GPU self-test ("Try again"; never reinstalls PyTorch).
    Check,
    /// Create/repair `training/.venv`, install PyTorch (auto CUDA/MPS/CPU), deps, and `motions_py`.
    Python {
        /// Optional path to a Python 3.11+ interpreter.
        #[arg(long)]
        python_bin: Option<String>,
        /// PyTorch accelerator selection (`auto`, `cpu`, or `cuda`).
        #[arg(long, default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
        cuda: String,
        /// CUDA wheel channel (`auto`, `cu124`, `cu126`, `cu128`, `cu129`, `cu130`, or `cu132`).
        #[arg(long, default_value = "auto", value_parser = ["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"])]
        cuda_channel: String,
        /// Delete and recreate `training/.venv` from scratch.
        #[arg(long, default_value_t = false)]
        recreate: bool,
        /// Allow replacing an installed newer PyTorch with an older GPU build (default: stop and ask).
        #[arg(long, default_value_t = false)]
        allow_downgrade: bool,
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
    /// Read cached update status and preferences without forcing a network fetch (default when running bare `motions update`).
    Status {
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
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
        /// Comma-separated tags; all listed tags must be present (AND-match).
        #[arg(long, alias = "tag")]
        tags: Option<String>,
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
        /// Comma-separated tags (full replace when provided; pass empty to clear all tags).
        #[arg(long)]
        tags: Option<String>,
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
        /// Also start body-dot extraction immediately after importing (like the Testing page Add Video button).
        #[arg(long, default_value_t = false)]
        extract: bool,
        /// Wait for the extraction job to finish (only used together with --extract).
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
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
        #[arg(long, alias = "file")]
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
    Get {
        id: String,
    },
    Wait {
        id: String,
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Cancel a queued or running background job cleanly.
    Cancel {
        id: String,
    },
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
    Use {
        model_id: String,
    },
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
        #[arg(long, value_parser = ["simple_keypoints", "move_net17", "movenet17", "rtmo_coco17"])]
        output_format: Option<String>,
        /// Optional 4D input tensor shape (comma-separated, e.g. 1,192,192,3).
        #[arg(long, value_delimiter = ',')]
        input_size: Vec<usize>,
        /// Optional joint mapping JSON object (or `@path.json`): target canonical joint -> source index.
        #[arg(long)]
        joint_map: Option<String>,
        /// Optional number of keypoints in the source model output skeleton.
        #[arg(long)]
        source_keypoint_count: Option<usize>,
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
        /// Comma-separated tags; all listed tags must be present (AND-match).
        #[arg(long, alias = "tag")]
        tags: Option<String>,
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        include_submissions: Option<bool>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        #[arg(long)]
        envelope: bool,
    },
    /// Add, remove, or replace tags on one or more labels (`PATCH /api/labels/{id}/tags`).
    Tag {
        /// Label ID(s) to update.
        #[arg(required = true)]
        label_ids: Vec<String>,
        /// Comma-separated tags to add.
        #[arg(long)]
        add: Option<String>,
        /// Comma-separated tags to remove.
        #[arg(long)]
        remove: Option<String>,
        /// Comma-separated tags replacing all existing tags.
        #[arg(long)]
        set: Option<String>,
    },
    Delete {
        id: String,
    },
    /// Record a clinician rep label via POST /api/labels (`--person-id` and `--exercise-id` auto-fill from `--video-id` when omitted).
    Create {
        #[arg(long)]
        video_id: String,
        #[arg(long)]
        person_id: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        start_ms: u64,
        #[arg(long)]
        end_ms: u64,
        #[arg(long, value_parser = ["good", "needs_work"])]
        quality: String,
        /// Comma-separated fault joint names (for example left_knee,left_hip).
        #[arg(long, value_delimiter = ',')]
        fault_joints: Vec<String>,
        /// JSON array of rubric fault verdicts (or `@path.json`), e.g. '[{"fault_id":"shallow_depth","verdict":"yes","confidence":0.9}]'. Takes precedence over --fault-joints.
        #[arg(long)]
        fault_verdicts: Option<String>,
        #[arg(long, value_parser = ["proposed", "accepted"])]
        status: Option<String>,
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
        /// Comma-separated list of additional video IDs to propose cards for.
        #[arg(long, value_delimiter = ',')]
        video_ids: Vec<String>,
        /// Number of keyframes per rep card (5..=12, server default is 9).
        #[arg(long)]
        keyframes: Option<usize>,
        /// SegmentationSpec JSON override (or `@path.json`).
        #[arg(long)]
        segmentation: Option<String>,
        /// Explicit intervals map JSON `{video_id: [{start_ms, end_ms}]}` (or `@path.json`).
        #[arg(long)]
        intervals: Option<String>,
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
    /// Inspect one rep card (`rep_id`) or any stateless time interval without acquiring a lease.
    Inspect {
        /// Rep/task-card ID (omit to inspect a custom `--video-id` + `--start-ms` + `--end-ms` interval).
        rep_id: Option<String>,
        /// Video ID for custom interval inspection.
        #[arg(long, alias = "video")]
        video_id: Option<String>,
        /// Interval start timestamp in ms (>= 0, must be < --end-ms).
        #[arg(long)]
        start_ms: Option<u64>,
        /// Interval end timestamp in ms (> --start-ms).
        #[arg(long)]
        end_ms: Option<u64>,
        /// Keyframe count for interval inspection (server default 6).
        #[arg(long)]
        keyframes: Option<usize>,
        /// Include full metrics.json in rep_id mode.
        #[arg(long)]
        include_metrics: bool,
        /// Include evaluated signal stats for the range.
        #[arg(long)]
        include_signals: bool,
        /// Include overlapping saved labels for the range.
        #[arg(long)]
        include_labels: bool,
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
pub enum ExercisesCommand {
    /// List loaded exercise profiles with segmentation mode, source, and clip counts.
    List,
    /// Print one exercise profile by exercise_id.
    Get { exercise_id: String },
    /// Create or update an exercise profile from JSON (`--file`, `--json`, or `--stdin`).
    Save {
        /// Path to a JSON file containing the ExerciseProfile body.
        #[arg(long, conflicts_with_all = ["stdin", "json"], required_unless_present_any = ["stdin", "json"])]
        file: Option<PathBuf>,
        /// Read the JSON profile body from standard input.
        #[arg(long)]
        stdin: bool,
        /// Inline JSON profile object (alternative to --file or --stdin).
        #[arg(long, conflicts_with_all = ["file", "stdin"])]
        json: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum SignalsCommand {
    /// Compute 1..=8 named signal curves on an extracted dot table.
    Compute {
        /// Video ID (imported or Testing) that already has an extracted dot table.
        #[arg(long)]
        video_id: String,
        /// JSON array of SignalSpec objects, or `@path.json`.
        #[arg(long)]
        signals: String,
        /// Maximum curve points per signal after bucket averaging (1..=1000, default 200).
        #[arg(long)]
        max_points: Option<usize>,
        /// Compare this clip against reference segment profiles for the exercise.
        #[arg(long)]
        compare_reference: bool,
        /// Optional specific reference segment/card ID to compare against.
        #[arg(long)]
        reference_segment_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum MethodsCommand {
    /// List saved custom training methods.
    List,
    /// Save a custom training method from local train.py/export.py files.
    Save {
        /// Method name (stored under <data_dir>/methods/<name>).
        #[arg(long)]
        name: String,
        /// Path to the local train.py script.
        #[arg(long)]
        train_file: PathBuf,
        /// Path to the local export.py script.
        #[arg(long)]
        export_file: PathBuf,
        /// Optional human description of the method.
        #[arg(long)]
        description: Option<String>,
        /// Comma-separated Python packages required by the method.
        #[arg(long, value_delimiter = ',')]
        packages: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum DotsCommand {
    /// Import external landmark frames for one video (POST /api/jobs/import-dots).
    Import {
        /// Video ID that already exists in the project index.
        #[arg(long)]
        video_id: String,
        /// Path to landmarks JSON `{source, coordinate_space, joint_map, frames, ...}`.
        #[arg(long)]
        file: PathBuf,
        /// Wait for the background job to finish and print the final job record.
        #[arg(long)]
        wait: bool,
        /// Maximum seconds to wait when --wait is set.
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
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
        /// Comma-separated tags; all listed tags must be present (AND-match).
        #[arg(long, alias = "tag")]
        tags: Option<String>,
    },
    /// Submit a label answer JSON from `--file PATH`, `--stdin`, or inline `--json`.
    Submit {
        rep_id: String,
        /// Path to a JSON file containing the submission body.
        #[arg(long, conflicts_with_all = ["stdin", "json"], required_unless_present_any = ["stdin", "json"])]
        file: Option<PathBuf>,
        /// Read the JSON submission body from standard input.
        #[arg(long)]
        stdin: bool,
        /// Inline JSON submission object string (alternative to --file or --stdin).
        #[arg(long, conflicts_with_all = ["file", "stdin"])]
        json: Option<String>,
    },
    /// Show label queue counts (total, pending, leased, proposed, accepted, disputed, gold).
    Summary,
    /// Directly create an accepted rep label (alias of `motions labels create`; `person_id` and `exercise_id` auto-fill from `video_id`).
    Create {
        #[arg(long)]
        video_id: String,
        #[arg(long)]
        person_id: Option<String>,
        #[arg(long)]
        exercise_id: Option<String>,
        #[arg(long)]
        start_ms: u64,
        #[arg(long)]
        end_ms: u64,
        #[arg(long, value_parser = ["good", "needs_work"])]
        quality: String,
        #[arg(long, value_delimiter = ',')]
        fault_joints: Vec<String>,
        /// JSON array of rubric fault verdicts (or `@path.json`), e.g. '[{"fault_id":"shallow_depth","verdict":"yes","confidence":0.9}]'. Takes precedence over --fault-joints.
        #[arg(long)]
        fault_verdicts: Option<String>,
        #[arg(long, value_parser = ["proposed", "accepted"])]
        status: Option<String>,
        #[arg(long, default_value = "")]
        notes: String,
    },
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
        /// Comma-separated tags; all listed tags must be present (AND-match).
        #[arg(long, alias = "tag")]
        tags: Option<String>,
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
pub enum SessionsCommand {
    /// List all Training sessions (GET /api/training-sessions).
    List,
    /// Create a genuinely empty Training session (POST /api/training-sessions).
    Create {
        #[arg(long)]
        title: String,
        #[arg(long)]
        notes: Option<String>,
    },
    /// Show one Training session by ID (GET /api/training-sessions/{id}).
    Get { session_id: String },
    /// Show the full agent context for one Training session (GET /api/training-sessions/{id}/context).
    Context { session_id: String },
    /// Rename, archive/unarchive, or annotate a Training session; or run a guarded purge or catalog-wide storage maintenance (PATCH /api/training-sessions/{id}).
    Update {
        session_id: String,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, value_parser = ["active", "archived"])]
        status: Option<String>,
        #[arg(long)]
        notes: Option<String>,
        /// Guarded session purge mode: `dry_run` reports what would be deleted;
        /// `apply` permanently deletes the session and requires --purge-confirm <session_id>.
        #[arg(long, value_parser = ["dry_run", "apply"])]
        purge: Option<String>,
        /// Confirmation for `--purge apply`; must equal the session ID.
        #[arg(long)]
        purge_confirm: Option<String>,
        /// Catalog-wide storage maintenance: `dry_run` lists orphan cache candidates;
        /// `apply` sweeps unreferenced media/dot-cache files across all sessions.
        #[arg(long, value_parser = ["dry_run", "apply"])]
        maintenance: Option<String>,
    },
    /// Print launch info for opening a session (POST /api/training-sessions/{id}/open-info).
    /// Reports `safe_to_...` flags and `serve_cmd`; never kills a session with active jobs.
    Open { session_id: String },
}

#[derive(Debug, Subcommand)]
pub enum LinesCommand {
    /// List experiment lines in the connected session (GET /api/experiment-lines).
    List {
        #[arg(long, value_parser = ["active", "paused", "completed", "archived"])]
        status: Option<String>,
    },
    /// Create a blank or forked experiment line (POST /api/experiment-lines).
    Create {
        #[arg(long)]
        title: String,
        #[arg(long)]
        goal: Option<String>,
        /// Base (parent) run ID to fork from. Repeat the flag for multiple parents.
        #[arg(long = "base-run", value_delimiter = ',')]
        base_run: Vec<String>,
        /// How the line's data scope relates to the session (`follow_session` or `pinned`).
        #[arg(long, value_parser = ["follow_session", "pinned"])]
        data_mode: Option<String>,
        /// Initial data scope as JSON (or @file), matching MCP `experiment_lines_create`.
        #[arg(long)]
        data_scope: Option<String>,
        /// Initial training recipe as JSON (or @file), matching MCP `experiment_lines_create`.
        #[arg(long)]
        recipe: Option<String>,
        /// Initial working-brief summary for the line.
        #[arg(long)]
        working_brief: Option<String>,
        /// Initial next-action text for the working brief.
        #[arg(long)]
        next_action: Option<String>,
        /// Recorded as the initial decision-log entry when non-empty.
        #[arg(long)]
        rationale: Option<String>,
    },
    /// Show one experiment line by ID (GET /api/experiment-lines/{id}).
    Get { line_id: String },
    /// Show the full agent context for one line (GET /api/experiment-lines/{id}/context).
    Context { line_id: String },
    /// Edit a line's title/goal/status/outcome, brief, or append a decision (PATCH /api/experiment-lines/{id}).
    Update {
        line_id: String,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        goal: Option<String>,
        #[arg(long, value_parser = ["active", "paused", "completed", "archived"])]
        status: Option<String>,
        #[arg(long, value_parser = ["promoted", "rejected", "inconclusive", "superseded"])]
        outcome: Option<String>,
        /// Clear the recorded outcome (conflicts with --outcome).
        #[arg(long, conflicts_with = "outcome")]
        clear_outcome: bool,
        /// Working-brief summary text.
        #[arg(long)]
        working_brief: Option<String>,
        /// Working-brief next-action text.
        #[arg(long)]
        next_action: Option<String>,
        /// Data scope as JSON (or @file), matching MCP `experiment_lines_update`.
        #[arg(long)]
        data_scope: Option<String>,
        /// Training recipe as JSON (or @file), matching MCP `experiment_lines_update`.
        #[arg(long)]
        recipe: Option<String>,
        /// Append a decision-log entry with this rationale.
        #[arg(long)]
        rationale: Option<String>,
        /// Evidence run ID for the decision entry. Repeatable.
        #[arg(long = "evidence-run", value_delimiter = ',')]
        evidence_run: Vec<String>,
        /// Strategy recorded on the decision entry.
        #[arg(long)]
        strategy: Option<String>,
    },
    /// Delete an empty experiment line (DELETE /api/experiment-lines/{id}).
    Delete { line_id: String },
}

#[derive(Debug, Subcommand)]
pub enum RunsCommand {
    /// List versioned training runs newest-first.
    List {
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        offset: Option<usize>,
        /// Only list runs in this experiment line (`line_id` query param).
        #[arg(long)]
        line: Option<String>,
        /// Only list runs with this strategy (`strategy` query param).
        #[arg(long)]
        strategy: Option<String>,
    },
    /// Show details and full benchmark report for one saved run.
    Get { id: String },
    /// Evaluate a saved run's exported bundle on the val or test split.
    Evaluate {
        run_id: String,
        /// Evaluation split (`val` iterates safely; `test` consumes locked-test budget).
        #[arg(long, default_value = "val", value_parser = ["val", "test"])]
        split: String,
        /// Acknowledge reusing the locked-test evaluation budget if exhausted.
        #[arg(long)]
        acknowledge_test_reuse: bool,
        /// Wait for the evaluation job to finish and print the final job record.
        #[arg(long)]
        wait: bool,
        /// Maximum seconds to wait when --wait is set.
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
    /// Promote or roll back live bundle/ to a specific saved run.
    Promote { id: String },
    /// Delete a non-active archived training run from disk.
    Delete { id: String },
    /// Combine 2+ parent runs via ensemble, weight averaging, or distillation
    /// (POST /api/jobs/combine-runs).
    Combine {
        /// Combine strategy.
        #[arg(long, required = true, value_parser = ["ensemble", "weight_average", "distill"])]
        strategy: String,
        /// Parent run ID. Repeat the flag (2+ parents required).
        #[arg(long = "parent-run", required = true, value_delimiter = ',')]
        parent_run: Vec<String>,
        /// Experiment line the combined run should land in (forwarded as `line_id`).
        #[arg(long)]
        line: Option<String>,
        /// Optional combine configuration JSON or `@path.json`.
        #[arg(long)]
        config: Option<String>,
        #[arg(long)]
        epochs: Option<u32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Training device (`auto`, `cpu`, `cuda`, or `mps`).
        #[arg(long, value_parser = ["auto", "cpu", "cuda", "mps"])]
        device: Option<String>,
        /// Why these parents are being combined (forwarded as `rationale`).
        #[arg(long)]
        rationale: Option<String>,
        /// Promote the combined snapshot to live bundle/ even if its locked-test score is lower.
        #[arg(long)]
        force_promote: bool,
        /// Acknowledge reusing the locked-test evaluation budget if exhausted.
        #[arg(long)]
        acknowledge_test_reuse: bool,
        /// Wait for the combine job to finish and print the final job record.
        #[arg(long)]
        wait: bool,
        /// Maximum seconds to wait when --wait is set.
        #[arg(long, default_value_t = 3600)]
        timeout_secs: u64,
    },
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
            // `--session <id>` is ignored when an explicit `--server` URL wins,
            // and never applies to serve/tui/mcp-setup subcommands themselves.
            let session_ignored = cli.server.as_deref().is_some_and(|s| !s.trim().is_empty())
                || matches!(
                    cmd,
                    Command::Serve { .. } | Command::Tui { .. } | Command::Mcp { .. }
                );
            if !session_ignored
                && let Some(id) = cli
                    .session
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                && let Err((class, out)) = resolve_session_target(id, cli.data_dir.as_deref())
            {
                print_output(&command_hint(cmd), class, &out, human_mode);
                return exit_code(class);
            }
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
        Command::Status { .. } => "status",
        Command::Health => "health",
        Command::Sessions {
            command: SessionsCommand::List,
        } => "sessions list",
        Command::Sessions {
            command: SessionsCommand::Create { .. },
        } => "sessions create",
        Command::Sessions {
            command: SessionsCommand::Get { .. },
        } => "sessions get",
        Command::Sessions {
            command: SessionsCommand::Context { .. },
        } => "sessions context",
        Command::Sessions {
            command: SessionsCommand::Update { .. },
        } => "sessions update",
        Command::Sessions {
            command: SessionsCommand::Open { .. },
        } => "sessions open",
        Command::Lines {
            command: LinesCommand::List { .. },
        } => "lines list",
        Command::Lines {
            command: LinesCommand::Create { .. },
        } => "lines create",
        Command::Lines {
            command: LinesCommand::Get { .. },
        } => "lines get",
        Command::Lines {
            command: LinesCommand::Context { .. },
        } => "lines context",
        Command::Lines {
            command: LinesCommand::Update { .. },
        } => "lines update",
        Command::Lines {
            command: LinesCommand::Delete { .. },
        } => "lines delete",
        Command::Videos {
            command: VideosCommand::List { .. },
        } => "videos list",
        Command::Testing {
            command: TestingCommand::List,
        } => "testing list",
        Command::Testing {
            command: TestingCommand::Eval { .. },
        } => "testing eval",
        Command::Testing {
            command: TestingCommand::Extract { .. },
        } => "testing extract",
        Command::Models {
            command: ModelsCommand::List { .. },
        } => "models list",
        Command::Models {
            command: ModelsCommand::Catalog,
        } => "models catalog",
        Command::Models {
            command: ModelsCommand::Download { .. },
        } => "models download",
        Command::Jobs {
            command: JobsCommand::List { .. },
        } => "jobs list",
        Command::Jobs {
            command: JobsCommand::Get { .. },
        } => "jobs get",
        Command::Extract { .. } => "extract",
        Command::Reps {
            command: RepsCommand::Propose { .. },
        } => "reps propose",
        Command::Reps {
            command: RepsCommand::List { .. },
        } => "reps list",
        Command::Reps {
            command: RepsCommand::Inspect { .. },
        } => "reps inspect",
        Command::Exercises {
            command: ExercisesCommand::List,
        } => "exercises list",
        Command::Exercises {
            command: ExercisesCommand::Get { .. },
        } => "exercises get",
        Command::Exercises {
            command: ExercisesCommand::Save { .. },
        } => "exercises save",
        Command::Signals {
            command: SignalsCommand::Compute { .. },
        } => "signals compute",
        Command::Methods {
            command: MethodsCommand::List,
        } => "methods list",
        Command::Methods {
            command: MethodsCommand::Save { .. },
        } => "methods save",
        Command::Dots {
            command: DotsCommand::Import { .. },
        } => "dots import",
        Command::Train { .. } => "train",
        Command::Runs {
            command: RunsCommand::List { .. },
        } => "runs list",
        Command::Runs {
            command: RunsCommand::Combine { .. },
        } => "runs combine",
        Command::Runs {
            command: RunsCommand::Evaluate { .. },
        } => "runs evaluate",
        Command::Labels {
            command: LabelsCommand::List { .. },
        } => "labels list",
        Command::Labels {
            command: LabelsCommand::Tag { .. },
        } => "labels tag",
        Command::Labels {
            command: LabelsCommand::Create { .. },
        }
        | Command::Label {
            command: LabelCommand::Create { .. },
        } => "labels create",
        Command::Label {
            command: LabelCommand::Next { .. },
        } => "label next",
        Command::Label {
            command: LabelCommand::Resolve { .. },
        } => "label resolve",
        Command::Settings {
            command: SettingsCommand::Get,
        } => "settings get",
        Command::Settings {
            command: SettingsCommand::Schema,
        } => "settings schema",
        Command::Label {
            command: LabelCommand::Disputed { .. },
        } => "label disputed",
        Command::Label {
            command: LabelCommand::Summary,
        } => "label summary",
        Command::Label {
            command: LabelCommand::Autolabel { .. },
        } => "label autolabel",
        Command::Rubrics {
            command: RubricsCommand::List,
        } => "rubrics list",
        Command::Mcp {
            action: Some(McpCommand::Status),
            ..
        } => "mcp status",
        Command::Server {
            command: ServerCommand::Status { .. },
        } => "server status",
        Command::Service {
            command: ServiceCommand::Status { .. },
        } => "service status",
        Command::Path {
            command: PathCommand::Status,
        } => "path status",
        Command::Bundle {
            command: BundleCommand::Verify { .. },
        } => "bundle verify",
        Command::Update {
            command: Some(UpdateCommand::Install { .. }),
        } => "update install",
        Command::Update {
            command: None | Some(UpdateCommand::Status { .. }),
        } => "update status",
        Command::Update {
            command: Some(UpdateCommand::Check { .. }) | Some(UpdateCommand::Prefs { .. }),
        } => "update check",
        Command::Setup {
            command: SetupCommand::Status,
        } => "health",
        Command::Setup {
            command: SetupCommand::Check,
        } => "accelerator check",
        Command::Setup {
            command: SetupCommand::Python { .. },
        } => "setup python",
        Command::Guide { .. } => "guide",
        Command::Benchmark => "benchmark",
        _ => "",
    }
    .to_string()
}

fn print_output(hint: &str, class: ExitClass, value: &Value, human_mode: bool) {
    if human_mode {
        let use_color = std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal();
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
    if let Some(s) = server_opt.map(str::trim).filter(|s| !s.is_empty()) {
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

/// Resolved `--session <id>` target: the session's data directory.
pub(crate) struct SessionTarget {
    pub data_dir: PathBuf,
}

/// Candidate catalog roots for `--session` lookup, in priority order:
/// explicit `--data-dir`, then `MOTIONS_DATA_DIR`, then the default user data dir.
fn session_catalog_candidates(explicit_data_dir: Option<&std::path::Path>) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !roots.contains(&p) {
            roots.push(p);
        }
    };
    if let Some(p) = explicit_data_dir {
        push(p.to_path_buf());
    }
    if let Some(p) = std::env::var_os("MOTIONS_DATA_DIR").filter(|v| !v.is_empty()) {
        push(PathBuf::from(p));
    }
    push(autostart::default_user_data_dir());
    roots
}

/// Reads one `<root>/sessions.json` catalog without panicking; a missing or
/// malformed file simply yields no records (never destructive on read).
fn read_session_catalog(root: &std::path::Path) -> Vec<Value> {
    let raw = match std::fs::read_to_string(root.join("sessions.json")) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let catalog: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    catalog
        .get("sessions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// Resolves an explicit `--session <id>` to its data directory (ADR-038 Wave 3D).
///
/// Lookup order: the explicit `--data-dir` catalog root (if given), then
/// `$MOTIONS_DATA_DIR`, then `<default_user_data_dir>/sessions.json`. A record's
/// relative `data_dir` is resolved against its catalog root (matching the
/// desktop launcher), not the process CWD. When the session id is not found,
/// returns a clean Usage error (exit 2) listing the available session IDs.
pub(crate) fn resolve_session_target(
    session_id: &str,
    explicit_data_dir: Option<&std::path::Path>,
) -> Result<SessionTarget, (ExitClass, Value)> {
    let wanted = session_id.trim();
    if wanted.is_empty() {
        return Err((
            ExitClass::Usage,
            json!({
                "error": "--session requires a non-empty session id (e.g. session_0002)",
                "status": Value::Null,
            }),
        ));
    }
    let roots = session_catalog_candidates(explicit_data_dir);
    let mut available: Vec<String> = Vec::new();
    for root in &roots {
        let sessions = read_session_catalog(root);
        for record in &sessions {
            if let Some(id) = record.get("session_id").and_then(Value::as_str)
                && !available.contains(&id.to_string())
            {
                available.push(id.to_string());
            }
        }
        if let Some(record) = sessions
            .iter()
            .find(|r| r.get("session_id").and_then(Value::as_str) == Some(wanted))
        {
            let raw_dir = record
                .get("data_dir")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_dir.is_empty() {
                continue;
            }
            let path = PathBuf::from(raw_dir);
            let data_dir = if path.is_absolute() {
                path
            } else {
                root.join(path)
            };
            return Ok(SessionTarget { data_dir });
        }
    }
    Err((
        ExitClass::Usage,
        json!({
            "error": if available.is_empty() {
                format!("Training session '{wanted}' was not found in any session catalog (checked: {}); no sessions are registered yet", roots.iter().map(|r| r.join("sessions.json").display().to_string()).collect::<Vec<_>>().join(", "))
            } else {
                format!("Training session '{wanted}' was not found. Available session IDs: {}", available.join(", "))
            },
            "status": Value::Null,
            "session_id": wanted,
            "available_session_ids": available,
            "checked_catalogs": roots.iter().map(|r| r.join("sessions.json").display().to_string()).collect::<Vec<_>>(),
        }),
    ))
}

/// Effective data directory for server discovery / auto-start when `--session`
/// is set and no explicit `--server` URL overrides it. `None` keeps the
/// legacy default resolution untouched (100% backward compatible).
fn effective_data_dir(
    session_opt: Option<&str>,
    explicit_data_dir: Option<&std::path::Path>,
) -> Result<Option<PathBuf>, (ExitClass, Value)> {
    match session_opt.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => {
            let target = resolve_session_target(id, explicit_data_dir)?;
            Ok(Some(target.data_dir))
        }
        None => Ok(explicit_data_dir.map(std::path::Path::to_path_buf)),
    }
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
    let session_id = cli.session.clone();
    let global_data_dir = cli.data_dir.clone();
    let explicit_server_preset = cli.server.as_deref().is_some_and(|s| !s.trim().is_empty())
        || std::env::var("MOTIONS_SERVER").is_ok_and(|s| !s.trim().is_empty());
    let (workbench_bin, repo_root, data_dir) = match cli.command {
        Some(Command::Mcp {
            action: None,
            workbench_bin,
            repo_root,
            data_dir,
        }) => (workbench_bin, repo_root, data_dir),
        _ => unreachable!("run_mcp_command only called for Command::Mcp with no subcommand"),
    };
    let explicit_server = explicit_server_preset;
    // `--session` only steers MCP auto-start/discovery when no explicit server wins.
    let session_data_dir = if explicit_server {
        None
    } else {
        match effective_data_dir(session_id.as_deref(), global_data_dir.as_deref()) {
            Ok(Some(d)) => Some(d),
            // Unknown session on the stdio MCP path: never write to stdout (protocol);
            // fall back to legacy default resolution and let the server surface errors.
            _ => None,
        }
    };
    let merged_data_dir = data_dir.or(session_data_dir).or(global_data_dir);
    let discovery_dir = merged_data_dir.clone();
    let resolved = resolve_server_target(cli.server.as_deref(), discovery_dir.as_deref());
    warn_if_version_mismatch(&resolved);
    let server = resolved.url.clone();
    let actor = resolve_actor(cli.actor, "agent:mcp");
    let explicit = resolved.explicit;
    let autostart_cfg =
        build_autostart_config(no_autostart, workbench_bin, repo_root, merged_data_dir);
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
    session_data_dir: Option<PathBuf>,
) -> (ExitClass, Value) {
    let cli_version = env!("CARGO_PKG_VERSION");
    match command {
        ServerCommand::Status { data_dir } => {
            let eff_dir = data_dir.or(session_data_dir);
            let resolved = resolve_server_target(server_opt, eff_dir.as_deref());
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
            let data_dir = data_dir.or(session_data_dir);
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
            let data_dir = data_dir.or(session_data_dir);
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
            let data_dir = data_dir.or(session_data_dir);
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
    let session_opt = cli.session.clone();
    let global_data_dir = cli.data_dir.clone();
    let explicit_server = raw_server_opt
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || std::env::var("MOTIONS_SERVER").is_ok_and(|s| !s.trim().is_empty());

    let cmd = cli.command.expect("command presence checked in run_from");
    match cmd {
        Command::Serve { .. } => unreachable!("Command::Serve handled before execute"),
        Command::Tui { .. } => unreachable!("Command::Tui handled before execute"),
        Command::Mcp { action: None, .. } => unreachable!("stdio mcp handled in run_from"),
        Command::Mcp {
            action: Some(McpCommand::Config),
            ..
        } => {
            let eff_dir = if explicit_server {
                None
            } else {
                match effective_data_dir(session_opt.as_deref(), global_data_dir.as_deref()) {
                    Ok(d) => d,
                    Err(e) => return e,
                }
            };
            let resolved = resolve_server_target(raw_server_opt.as_deref(), eff_dir.as_deref());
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
        let eff_dir = if explicit_server {
            None
        } else {
            match effective_data_dir(session_opt.as_deref(), global_data_dir.as_deref()) {
                Ok(d) => d,
                Err(e) => return e,
            }
        };
        return execute_server_command(
            raw_server_opt_clone.as_deref(),
            &actor,
            no_autostart,
            command,
            eff_dir,
        );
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
        let eff_dir = data_dir.clone().or_else(|| {
            if explicit_server {
                None
            } else {
                effective_data_dir(session_opt.as_deref(), global_data_dir.as_deref())
                    .ok()
                    .flatten()
            }
        });
        // `motions ui --session <id>`: open that session's engine (already handled
        // above via eff_dir); the browser URL below is session-scoped by server data_dir.
        let resolved = resolve_server_target(raw_server_opt_clone.as_deref(), eff_dir.as_deref());
        warn_if_version_mismatch(&resolved);
        let cfg = build_autostart_config(no_autostart, workbench_bin, repo_root, eff_dir);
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

    let eff_dir = if explicit_server {
        None
    } else {
        match effective_data_dir(session_opt.as_deref(), global_data_dir.as_deref()) {
            Ok(d) => d,
            Err(e) => return e,
        }
    };
    let resolved = resolve_server_target(raw_server_opt_clone.as_deref(), eff_dir.as_deref());
    warn_if_version_mismatch(&resolved);
    let autostart_cfg = build_autostart_config(no_autostart, None, None, eff_dir.clone());
    let client = if resolved.explicit {
        Client::with_autostart(&resolved.url, &actor, autostart_cfg)
    } else {
        Client::with_dynamic_autostart(&resolved.url, &actor, autostart_cfg)
    };

    match cli_cmd {
        Command::Status { line } => {
            let query: Vec<(&str, &str)> =
                match line.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(id) => vec![("line_id", id)],
                    None => vec![],
                };
            from_client(client.get_with_query("/api/pipeline/status", &query))
        }
        Command::Health => from_client(client.get("/api/health")),
        Command::Sessions { command } => {
            execute_sessions_command(&client, command, eff_dir.as_deref())
        }
        Command::Lines { command } => execute_lines_command(&client, command),
        Command::Index => from_client(client.get("/api/index")),
        Command::Serve { .. } => unreachable!("Command::Serve handled before execute"),
        Command::Server { .. } => unreachable!("Command::Server handled above"),
        Command::Ui { .. } => unreachable!("Command::Ui handled above"),
        Command::Tui { .. } => unreachable!("Command::Tui handled before execute"),
        Command::Shootout { .. } => unreachable!("Command::Shootout handled above"),
        Command::StressTest { .. } => unreachable!("Command::StressTest handled above"),
        Command::Update { command } => execute_update_command(
            command,
            &client,
            raw_server_opt_clone.as_deref(),
            &actor,
            eff_dir.as_deref(),
        ),
        Command::Guide { .. } => unreachable!("Command::Guide handled above"),
        Command::Setup { command } => match command {
            SetupCommand::Status => from_client(client.get("/api/health")),
            SetupCommand::Check => from_client(
                client.post("/api/environment/accelerator/check", &serde_json::json!({})),
            ),
            SetupCommand::Python {
                python_bin,
                cuda,
                cuda_channel,
                recreate,
                allow_downgrade,
                wait,
                timeout,
            } => {
                let mut body = serde_json::Map::new();
                if let Some(p) = python_bin {
                    body.insert("python_bin".to_string(), json!(p));
                }
                body.insert("cuda".to_string(), json!(cuda));
                body.insert("cuda_channel".to_string(), json!(cuda_channel));
                body.insert("recreate".to_string(), json!(recreate));
                body.insert("allow_downgrade".to_string(), json!(allow_downgrade));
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
                tags,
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
                if let Some(raw) = tags {
                    let parsed = parse_csv_tags(&raw);
                    if !parsed.is_empty() {
                        owned.push(("tags", parsed.join(",")));
                    }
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
                tags,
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
                if let Some(raw) = tags {
                    body.insert("tags".to_string(), json!(parse_csv_tags(&raw)));
                }
                from_client(client.patch(
                    &format!("/api/videos/{}", encode_path_segment(&id)),
                    &Value::Object(body),
                ))
            }
            VideosCommand::Delete { id } => {
                from_client(client.delete(&format!("/api/videos/{}", encode_path_segment(&id))))
            }
            VideosCommand::DotsSummary { id } => from_client(client.get(&format!(
                "/api/videos/{}/dots/summary",
                encode_path_segment(&id)
            ))),
        },
        Command::Testing { command } => match command {
            TestingCommand::List => from_client(client.get("/api/testing/videos")),
            TestingCommand::Import {
                path,
                exercise_id,
                extract,
                wait,
                timeout_secs,
            } => run_testing_import(&client, &path, &exercise_id, extract, wait, timeout_secs),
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
            TestingCommand::Delete { id } => from_client(
                client.delete(&format!("/api/testing/videos/{}", encode_path_segment(&id))),
            ),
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
            pose_model_id,
            reextract_mismatched,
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
            if let Some(id) = pose_model_id {
                body.insert("pose_model_id".to_string(), json!(id));
            }
            if reextract_mismatched {
                body.insert("reextract_mismatched".to_string(), json!(true));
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
            device,
            force_promote,
            allow_mixed_pose_models,
            method,
            config,
            acknowledge_test_reuse,
            line,
            strategy,
            parent_run,
            rationale,
            wait,
            timeout_secs,
        } => {
            let parsed_config = match config.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(raw) => match parse_json_or_at_file(raw, "config") {
                    Ok(v) => Some(v),
                    Err(msg) => {
                        return (
                            ExitClass::Usage,
                            json!({ "error": msg, "status": Value::Null }),
                        );
                    }
                },
                None => None,
            };
            let mut body = serde_json::Map::new();
            if let Some(n) = epochs {
                body.insert("epochs".to_string(), json!(n));
            }
            body.insert("device".to_string(), json!(device));
            if force_promote {
                body.insert("force_promote".to_string(), json!(true));
            }
            if allow_mixed_pose_models {
                body.insert("allow_mixed_pose_models".to_string(), json!(true));
            }
            let method_name = if method.trim().is_empty() {
                "builtin"
            } else {
                method.trim()
            };
            body.insert("method".to_string(), json!(method_name));
            if let Some(cfg) = parsed_config {
                body.insert("config".to_string(), cfg);
            }
            if acknowledge_test_reuse {
                body.insert("acknowledge_test_reuse".to_string(), json!(true));
            }
            if let Some(id) = line.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                body.insert("line_id".to_string(), json!(id));
            }
            let strategy_clean: Vec<String> = strategy
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !strategy_clean.is_empty() {
                body.insert("strategy".to_string(), json!(strategy_clean.join(",")));
            }
            let clean_parents: Vec<String> = parent_run
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !clean_parents.is_empty() {
                body.insert("parent_run_ids".to_string(), json!(clean_parents));
            }
            if let Some(r) = rationale
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                body.insert("rationale".to_string(), json!(r));
            }
            start_job(
                &client,
                client.post("/api/jobs/train", &Value::Object(body)),
                wait,
                timeout_secs,
            )
        }
        Command::Runs { command } => match command {
            RunsCommand::List {
                limit,
                offset,
                line,
                strategy,
            } => {
                let mut owned: Vec<(&str, String)> = Vec::new();
                if let Some(l) = limit {
                    owned.push(("limit", l.to_string()));
                }
                if let Some(o) = offset {
                    owned.push(("offset", o.to_string()));
                }
                if let Some(id) = line.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    owned.push(("line_id", id.to_string()));
                }
                if let Some(s) = strategy.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    owned.push(("strategy", s.to_string()));
                }
                let query: Vec<(&str, &str)> =
                    owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/runs", &query))
            }
            RunsCommand::Get { id } => {
                from_client(client.get(&format!("/api/runs/{}", encode_path_segment(&id))))
            }
            RunsCommand::Evaluate {
                run_id,
                split,
                acknowledge_test_reuse,
                wait,
                timeout_secs,
            } => {
                let mut body = json!({ "run_id": run_id, "split": split });
                if acknowledge_test_reuse {
                    body["acknowledge_test_reuse"] = json!(true);
                }
                start_job(
                    &client,
                    client.post("/api/jobs/evaluate-run", &body),
                    wait,
                    timeout_secs,
                )
            }
            RunsCommand::Promote { id } => from_client(client.post(
                &format!("/api/runs/{}/promote", encode_path_segment(&id)),
                &json!({}),
            )),
            RunsCommand::Delete { id } => {
                from_client(client.delete(&format!("/api/runs/{}", encode_path_segment(&id))))
            }
            RunsCommand::Combine {
                strategy,
                parent_run,
                line,
                config,
                epochs,
                seed,
                device,
                rationale,
                force_promote,
                acknowledge_test_reuse,
                wait,
                timeout_secs,
            } => {
                let cleaned_parents: Vec<String> = parent_run
                    .iter()
                    .flat_map(|raw| raw.split(','))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                let min_parents = if strategy == "distill" { 1 } else { 2 };
                if cleaned_parents.len() < min_parents {
                    return (
                        ExitClass::Usage,
                        json!({
                            "error": format!("runs combine strategy `{}` requires at least {} --parent-run value(s) (got {})", strategy, min_parents, cleaned_parents.len()),
                            "status": Value::Null,
                        }),
                    );
                }
                let parsed_config = match config.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    Some(raw) => match parse_json_or_at_file(raw, "config") {
                        Ok(v @ Value::Object(_)) => Some(v),
                        Ok(_) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": "config must be a JSON object", "status": Value::Null }),
                            );
                        }
                        Err(msg) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": msg, "status": Value::Null }),
                            );
                        }
                    },
                    None => None,
                };
                let mut body = json!({
                    "strategy": strategy.trim(),
                    "parent_run_ids": cleaned_parents,
                });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(id) = line.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        obj.insert("line_id".to_string(), json!(id));
                    }
                    if let Some(cfg) = parsed_config {
                        obj.insert("config".to_string(), cfg);
                    }
                    if let Some(n) = epochs {
                        obj.insert("epochs".to_string(), json!(n));
                    }
                    if let Some(n) = seed {
                        obj.insert("seed".to_string(), json!(n));
                    }
                    if let Some(d) = device.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        obj.insert("device".to_string(), json!(d));
                    }
                    if let Some(r) = rationale
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        obj.insert("rationale".to_string(), json!(r));
                    }
                    if force_promote {
                        obj.insert("force_promote".to_string(), json!(true));
                    }
                    if acknowledge_test_reuse {
                        obj.insert("acknowledge_test_reuse".to_string(), json!(true));
                    }
                }
                start_job(
                    &client,
                    client.post("/api/jobs/combine-runs", &body),
                    wait,
                    timeout_secs,
                )
            }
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
            JobsCommand::Get { id } => {
                from_client(client.get(&format!("/api/jobs/{}", encode_path_segment(&id))))
            }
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
            ModelsCommand::Use { model_id } => {
                from_client(client.put("/api/models/active", &json!({ "model_id": model_id })))
            }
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
                joint_map,
                source_keypoint_count,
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
                let parsed_joint_map = match joint_map
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(raw) => match parse_joint_map_arg(raw) {
                        Ok(v) => Some(v),
                        Err(msg) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": msg, "status": Value::Null }),
                            );
                        }
                    },
                    None => None,
                };
                if source_keypoint_count == Some(0) {
                    return (
                        ExitClass::Usage,
                        json!({ "error": "--source-keypoint-count must be >= 1", "status": Value::Null }),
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
                    if let Some(map) = parsed_joint_map {
                        obj.insert("joint_map".to_string(), map);
                    }
                    if let Some(count) = source_keypoint_count {
                        obj.insert("source_keypoint_count".to_string(), json!(count));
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
                tags,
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
                if let Some(raw) = tags {
                    let parsed = parse_csv_tags(&raw);
                    if !parsed.is_empty() {
                        owned.push(("tags", parsed.join(",")));
                    }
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
            LabelsCommand::Tag {
                label_ids,
                add,
                remove,
                set,
            } => {
                let add_tags = add.as_deref().map(parse_csv_tags);
                let remove_tags = remove.as_deref().map(parse_csv_tags);
                let set_tags = set.as_deref().map(parse_csv_tags);
                run_labels_tag(
                    &client,
                    &label_ids,
                    add_tags.as_deref(),
                    remove_tags.as_deref(),
                    set_tags.as_deref(),
                )
            }
            LabelsCommand::Delete { id } => {
                from_client(client.delete(&format!("/api/labels/{}", encode_path_segment(&id))))
            }
            LabelsCommand::Create {
                video_id,
                person_id,
                exercise_id,
                start_ms,
                end_ms,
                quality,
                fault_joints,
                fault_verdicts,
                status,
                notes,
            } => run_labels_create(
                &client,
                &video_id,
                person_id.as_deref(),
                exercise_id.as_deref(),
                start_ms,
                end_ms,
                &quality,
                &fault_joints,
                fault_verdicts.as_deref(),
                &notes,
                status.as_deref(),
            ),
        },
        Command::Reps { command } => match command {
            RepsCommand::Propose {
                video_id,
                video_ids,
                keyframes,
                segmentation,
                intervals,
                overwrite,
                wait,
                timeout_secs,
            } => {
                let mut body = Map::new();
                if let Some(id) = video_id.filter(|s| !s.trim().is_empty()) {
                    body.insert("video_id".to_string(), json!(id));
                }
                let clean_ids: Vec<String> = video_ids
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !clean_ids.is_empty() {
                    body.insert("video_ids".to_string(), json!(clean_ids));
                }
                if let Some(n) = keyframes {
                    body.insert("keyframes".to_string(), json!(n));
                }
                if let Some(raw) = segmentation
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    match parse_json_or_at_file(raw, "segmentation") {
                        Ok(v @ Value::Object(_)) => {
                            body.insert("segmentation".to_string(), v);
                        }
                        Ok(_) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": "segmentation must be a JSON object", "status": Value::Null }),
                            );
                        }
                        Err(msg) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": msg, "status": Value::Null }),
                            );
                        }
                    }
                }
                if let Some(raw) = intervals
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    match parse_json_or_at_file(raw, "intervals") {
                        Ok(v @ Value::Object(_)) => {
                            body.insert("intervals".to_string(), v);
                        }
                        Ok(_) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": "intervals must be a JSON object", "status": Value::Null }),
                            );
                        }
                        Err(msg) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": msg, "status": Value::Null }),
                            );
                        }
                    }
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
                video_id,
                start_ms,
                end_ms,
                keyframes,
                include_metrics,
                include_signals,
                include_labels,
            } => {
                let rep_clean = rep_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
                if let Some(rep_id) = rep_clean {
                    if keyframes.is_some() {
                        return (
                            ExitClass::Usage,
                            json!({ "error": "--keyframes applies only to --video-id interval inspect (task cards have fixed keyframe tiles)", "status": Value::Null }),
                        );
                    }
                    let owned: Vec<(&str, String)> = vec![
                        ("include_images", "false".to_string()),
                        ("include_metrics", include_metrics.to_string()),
                        ("include_signals", include_signals.to_string()),
                        ("include_labels", include_labels.to_string()),
                    ];
                    let qref: Vec<(&str, &str)> =
                        owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                    let mut resp = match client.get_with_query(
                        &format!("/api/reps/{}", encode_path_segment(rep_id)),
                        &qref,
                    ) {
                        Ok(v) => v,
                        Err(err) => return (err.exit_class(), err.to_json()),
                    };
                    if !include_metrics && let Some(obj) = resp.as_object_mut() {
                        obj.remove("metrics");
                    }
                    ok(resp)
                } else {
                    let vid = video_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
                    let (Some(vid), Some(start_ms), Some(end_ms)) = (vid, start_ms, end_ms) else {
                        return (
                            ExitClass::Usage,
                            json!({
                                "error": "reps inspect requires either a rep_id or a complete interval (--video-id <id> --start-ms <ms> --end-ms <ms>)",
                                "status": Value::Null,
                            }),
                        );
                    };
                    let mut body = json!({
                        "video_id": vid,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "inline": false,
                        "include_signals": include_signals,
                        "include_labels": include_labels,
                    });
                    if let Some(kf) = keyframes {
                        body["keyframes"] = json!(kf);
                    }
                    from_client(client.post("/api/intervals/inspect", &body))
                }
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
        Command::Exercises { command } => match command {
            ExercisesCommand::List => from_client(client.get("/api/exercises")),
            ExercisesCommand::Get { exercise_id } => from_client(client.get(&format!(
                "/api/exercises/{}",
                encode_path_segment(&exercise_id)
            ))),
            ExercisesCommand::Save {
                file,
                stdin,
                json: json_arg,
            } => run_exercises_save(&client, file.as_deref(), stdin, json_arg.as_deref()),
        },
        Command::Signals { command } => match command {
            SignalsCommand::Compute {
                video_id,
                signals,
                max_points,
                compare_reference,
                reference_segment_id,
            } => run_signals_compute(
                &client,
                &video_id,
                &signals,
                max_points,
                compare_reference,
                reference_segment_id.as_deref(),
            ),
        },
        Command::Methods { command } => match command {
            MethodsCommand::List => from_client(client.get("/api/methods")),
            MethodsCommand::Save {
                name,
                train_file,
                export_file,
                description,
                packages,
            } => run_methods_save(
                &client,
                &name,
                &train_file,
                &export_file,
                description.as_deref(),
                &packages,
            ),
        },
        Command::Dots { command } => match command {
            DotsCommand::Import {
                video_id,
                file,
                wait,
                timeout_secs,
            } => run_dots_import(&client, &video_id, &file, wait, timeout_secs),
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
                tags,
            } => {
                let Some(m) = model.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                    return (
                        ExitClass::Usage,
                        json!({ "error": "label next requires a non-empty --model <reviewer-name> (tracks independent leases and votes, same rule as MCP label_next_task)", "status": Value::Null }),
                    );
                };
                let mut owned: Vec<(&str, String)> = vec![("model", m.to_string())];
                if let Some(e) = exercise_id.as_deref().filter(|s| !s.trim().is_empty()) {
                    owned.push(("exercise_id", e.to_string()));
                }
                if let Some(sp) = split.as_deref().filter(|s| !s.trim().is_empty()) {
                    owned.push(("split", sp.to_string()));
                }
                if let Some(raw) = tags {
                    let parsed = parse_csv_tags(&raw);
                    if !parsed.is_empty() {
                        owned.push(("tags", parsed.join(",")));
                    }
                }
                let qref: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
                from_client(client.get_with_query("/api/label-tasks/next", &qref))
            }
            LabelCommand::Submit {
                rep_id,
                file,
                stdin,
                json: json_arg,
            } => run_label_submit(
                &client,
                &rep_id,
                file.as_deref(),
                stdin,
                json_arg.as_deref(),
            ),
            LabelCommand::Summary => from_client(client.get("/api/label-tasks/summary")),
            LabelCommand::Create {
                video_id,
                person_id,
                exercise_id,
                start_ms,
                end_ms,
                quality,
                fault_joints,
                fault_verdicts,
                status,
                notes,
            } => run_labels_create(
                &client,
                &video_id,
                person_id.as_deref(),
                exercise_id.as_deref(),
                start_ms,
                end_ms,
                &quality,
                &fault_joints,
                fault_verdicts.as_deref(),
                &notes,
                status.as_deref(),
            ),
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
                if let (Some(obj), Some(fv_raw)) = (
                    body.as_object_mut(),
                    fault_verdicts
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                ) {
                    match parse_fault_verdicts_arg(fv_raw) {
                        Ok(arr) => {
                            obj.insert("fault_verdicts".to_string(), arr);
                        }
                        Err(msg) => {
                            return (
                                ExitClass::Usage,
                                json!({ "error": msg, "status": Value::Null }),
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
                tags,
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
                    if let Some(raw) = tags {
                        let parsed = parse_csv_tags(&raw);
                        if !parsed.is_empty() {
                            obj.insert("tags".to_string(), json!(parsed));
                        }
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
                start_job(
                    &client,
                    client.post("/api/jobs/autolabel", &body),
                    wait,
                    timeout_secs,
                )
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
            LabelCommand::Calibration => from_client(client.get("/api/label-tasks/calibration")),
        },
        Command::Bundle { command } => match command {
            BundleCommand::Verify { dir } => {
                let query: Vec<(&str, &str)> = match dir.as_deref().filter(|s| !s.trim().is_empty())
                {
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
                let query: &[(&str, &str)] = if dry_run { &[("dry_run", "true")] } else { &[] };
                from_client(client.put_with_query("/api/settings", query, &updated))
            }
            SettingsCommand::Reset => from_client(client.post("/api/settings/reset", &json!({}))),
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

pub(crate) fn execute_update_command(
    command: Option<UpdateCommand>,
    client: &Client,
    server_opt: Option<&str>,
    actor: &str,
    global_data_dir: Option<&std::path::Path>,
) -> (ExitClass, Value) {
    // Honor the global `--data-dir` for local/offline update cache and install paths.
    // When an explicit data dir is set, do not use the connected server's cache (which
    // may belong to a different session).
    let server_first = global_data_dir.is_none();
    let local_dir = |data_dir: Option<PathBuf>| -> PathBuf {
        data_dir
            .or_else(|| global_data_dir.map(std::path::Path::to_path_buf))
            .unwrap_or_else(autostart::default_user_data_dir)
    };
    match command.unwrap_or(UpdateCommand::Status { data_dir: None }) {
        UpdateCommand::Status { data_dir } => {
            if server_first && data_dir.is_none()
                && let Ok(st) = client.get("/api/updates/status")
            {
                return ok(st);
            }
            let dir = local_dir(data_dir);
            let (status, _) = updater::get_cached_status(&dir);
            match serde_json::to_value(status) {
                Ok(v) => ok(v),
                Err(e) => (
                    ExitClass::ApiError,
                    json!({ "error": e.to_string(), "status": Value::Null }),
                ),
            }
        }
        UpdateCommand::Check { force, data_dir } => {
            if server_first && data_dir.is_none() {
                match client.post("/api/updates/check", &json!({ "force": force })) {
                    Ok(v) => return ok(v),
                    Err(ref e) if e.exit_class() != ExitClass::Unreachable => {
                        return (e.exit_class(), e.to_json());
                    }
                    Err(_) => {} // server offline -> fall back to local cache check
                }
            }
            let dir = local_dir(data_dir);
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
            let dir = local_dir(data_dir);
            let opts = updater::ApplyUpdateOptions {
                target,
                version,
                dry_run,
                launch_installer: !no_launch,
                target_cli_path: target_path,
            };
            match updater::apply_update(&dir, &opts, |_, _| {}, || false) {
                Ok(mut res) => {
                    if !res.dry_run && res.action_taken == "replaced_cli" && !no_restart {
                        let resolved = resolve_server_target(server_opt, Some(&dir));
                        if autostart::is_workbench_healthy(&resolved.url) {
                            let (cls, _) = stop_running_server(&resolved.url, actor, false);
                            if cls == ExitClass::Success {
                                let cfg =
                                    build_autostart_config(false, None, None, Some(dir.clone()));
                                if autostart::ensure_default_server_running(8765, &cfg).is_ok() {
                                    res.restart_required = false;
                                    res.next_step =
                                        "CLI updated and local motions server restarted cleanly."
                                            .to_string();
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
            if server_first && data_dir.is_none() {
                let mut body = Map::new();
                if let Some(v) = auto_check {
                    body.insert("auto_check".to_string(), json!(v));
                }
                if let Some(ref d) = dismiss {
                    body.insert("dismissed_version".to_string(), json!(d));
                }
                if clear_dismissed {
                    body.insert("clear_dismissed".to_string(), json!(true));
                }
                match client.put("/api/updates/prefs", &Value::Object(body)) {
                    Ok(v) => return ok(v),
                    Err(ref e) if e.exit_class() != ExitClass::Unreachable => {
                        return (e.exit_class(), e.to_json());
                    }
                    Err(_) => {}
                }
            }
            let dir = local_dir(data_dir);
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

pub(crate) fn parse_fault_verdicts_arg(fv_raw: &str) -> Result<Value, String> {
    let parsed_text = if let Some(path) = fv_raw.strip_prefix('@') {
        std::fs::read_to_string(path)
            .map_err(|err| format!("cannot read fault verdicts file {path}: {err}"))?
    } else {
        fv_raw.to_string()
    };
    match serde_json::from_str::<Value>(&parsed_text) {
        Ok(arr @ Value::Array(_)) => Ok(arr),
        Ok(_) => Err("fault verdicts must be a JSON array".to_string()),
        Err(err) => Err(format!("invalid fault verdicts JSON: {err}")),
    }
}

/// Parses inline JSON or `@path` file contents (shared by CLI + TUI profile/signal/segmentation args).
pub(crate) fn parse_json_or_at_file(raw: &str, label: &str) -> Result<Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    let text = if let Some(path) = trimmed.strip_prefix('@') {
        std::fs::read_to_string(path)
            .map_err(|err| format!("cannot read {label} file {path}: {err}"))?
    } else {
        trimmed.to_string()
    };
    serde_json::from_str::<Value>(&text).map_err(|err| format!("invalid {label} JSON: {err}"))
}

/// Parses an optional inline JSON (or `@file`) argument used by experiment-line scope/recipe.
fn parse_optional_json_arg(raw: Option<String>, label: &str) -> Result<Option<Value>, String> {
    match raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => parse_json_or_at_file(r, label).map(Some),
        None => Ok(None),
    }
}

/// Parses a `joint_map` JSON object (or `@file`) mapping canonical joint names to source indices.
pub(crate) fn parse_joint_map_arg(raw: &str) -> Result<Value, String> {
    let value = parse_json_or_at_file(raw, "joint_map")?;
    let Some(obj) = value.as_object() else {
        return Err(
            "joint_map must be a JSON object mapping joint name to source keypoint index"
                .to_string(),
        );
    };
    for (joint, index) in obj {
        if joint.trim().is_empty() {
            return Err("joint_map keys must be non-empty joint names".to_string());
        }
        let Some(n) = index.as_u64() else {
            return Err(format!(
                "joint_map value for '{joint}' must be a non-negative integer source index"
            ));
        };
        if usize::try_from(n).is_err() {
            return Err(format!("joint_map value for '{joint}' is too large"));
        }
    }
    Ok(value)
}

/// Reads train.py/export.py from disk and PUTs a custom training method (shared by CLI + TUI).
pub(crate) fn run_methods_save(
    client: &Client,
    name: &str,
    train_file: &std::path::Path,
    export_file: &std::path::Path,
    description: Option<&str>,
    packages: &[String],
) -> (ExitClass, Value) {
    let name = name.trim();
    if name.is_empty() {
        return (
            ExitClass::Usage,
            json!({ "error": "method name must not be empty", "status": Value::Null }),
        );
    }
    let train_py = match std::fs::read_to_string(train_file) {
        Ok(s) => s,
        Err(err) => {
            return (
                ExitClass::Usage,
                json!({
                    "error": format!("cannot read train file {}: {err}", train_file.display()),
                    "status": Value::Null,
                }),
            );
        }
    };
    let export_py = match std::fs::read_to_string(export_file) {
        Ok(s) => s,
        Err(err) => {
            return (
                ExitClass::Usage,
                json!({
                    "error": format!("cannot read export file {}: {err}", export_file.display()),
                    "status": Value::Null,
                }),
            );
        }
    };
    let mut body = Map::new();
    body.insert("train_py".to_string(), json!(train_py));
    body.insert("export_py".to_string(), json!(export_py));
    if let Some(desc) = description
        && !desc.trim().is_empty()
    {
        body.insert("description".to_string(), json!(desc.trim()));
    }
    let clean_packages: Vec<String> = packages
        .iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    if !clean_packages.is_empty() {
        body.insert("packages".to_string(), json!(clean_packages));
    }
    from_client(client.put(
        &format!("/api/methods/{}", encode_path_segment(name)),
        &Value::Object(body),
    ))
}

/// Reads a landmarks JSON file, merges `video_id`, and starts an import-dots job (shared by CLI + TUI).
pub(crate) fn run_dots_import(
    client: &Client,
    video_id: &str,
    file: &std::path::Path,
    wait: bool,
    timeout_secs: u64,
) -> (ExitClass, Value) {
    let video_id = video_id.trim();
    if video_id.is_empty() {
        return (
            ExitClass::Usage,
            json!({ "error": "video_id must not be empty", "status": Value::Null }),
        );
    }
    let raw = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(err) => {
            return (
                ExitClass::Usage,
                json!({
                    "error": format!("cannot read landmarks file {}: {err}", file.display()),
                    "status": Value::Null,
                }),
            );
        }
    };
    let mut body: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            return (
                ExitClass::Usage,
                json!({
                    "error": format!("invalid landmarks JSON in {}: {err}", file.display()),
                    "status": Value::Null,
                }),
            );
        }
    };
    let Some(obj) = body.as_object_mut() else {
        return (
            ExitClass::Usage,
            json!({
                "error": "landmarks JSON must be an object",
                "status": Value::Null,
            }),
        );
    };
    obj.insert("video_id".to_string(), json!(video_id));
    start_job(
        client,
        client.post("/api/jobs/import-dots", &body),
        wait,
        timeout_secs,
    )
}

fn body_exercise_id(body: &Value) -> Result<String, String> {
    let Some(obj) = body.as_object() else {
        return Err("exercise profile JSON must be an object".to_string());
    };
    let id = obj
        .get("exercise_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if id.is_empty() {
        return Err(
            "exercise profile JSON must include a non-empty 'exercise_id' string".to_string(),
        );
    }
    Ok(id.to_string())
}

/// PUTs a parsed ExerciseProfile body to `/api/exercises/{exercise_id}` (shared by CLI + TUI).
pub(crate) fn run_exercises_save_body(client: &Client, body: Value) -> (ExitClass, Value) {
    let exercise_id = match body_exercise_id(&body) {
        Ok(id) => id,
        Err(msg) => {
            return (
                ExitClass::Usage,
                json!({ "error": msg, "status": Value::Null }),
            );
        }
    };
    from_client(client.put(
        &format!("/api/exercises/{}", encode_path_segment(&exercise_id)),
        &body,
    ))
}

pub(crate) fn run_exercises_save(
    client: &Client,
    file: Option<&std::path::Path>,
    stdin: bool,
    json_arg: Option<&str>,
) -> (ExitClass, Value) {
    let raw = if let Some(j) = json_arg {
        j.to_string()
    } else if stdin {
        let mut buf = String::new();
        match std::io::stdin().read_to_string(&mut buf) {
            Ok(_) => buf,
            Err(err) => {
                return (
                    ExitClass::ApiError,
                    json!({ "error": format!("failed to read exercise profile from stdin: {err}"), "status": Value::Null }),
                );
            }
        }
    } else if let Some(path) = file {
        match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(err) => {
                return (
                    ExitClass::ApiError,
                    json!({ "error": format!("cannot read exercise profile file {}: {err}", path.display()), "status": Value::Null }),
                );
            }
        }
    } else {
        return (
            ExitClass::Usage,
            json!({ "error": "one of --file PATH, --stdin, or --json JSON is required", "status": Value::Null }),
        );
    };
    let body: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            return (
                ExitClass::Usage,
                json!({ "error": format!("invalid exercise profile JSON: {err}"), "status": Value::Null }),
            );
        }
    };
    run_exercises_save_body(client, body)
}

pub(crate) fn parse_csv_tags(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

pub(crate) fn run_signals_compute(
    client: &Client,
    video_id: &str,
    signals_raw: &str,
    max_points: Option<usize>,
    compare_reference: bool,
    reference_segment_id: Option<&str>,
) -> (ExitClass, Value) {
    let signals = match parse_json_or_at_file(signals_raw, "signals") {
        Ok(v @ Value::Array(_)) => v,
        Ok(_) => {
            return (
                ExitClass::Usage,
                json!({ "error": "signals must be a JSON array of SignalSpec objects", "status": Value::Null }),
            );
        }
        Err(msg) => {
            return (
                ExitClass::Usage,
                json!({ "error": msg, "status": Value::Null }),
            );
        }
    };
    let mut body = json!({
        "video_id": video_id,
        "signals": signals,
    });
    if let Some(mp) = max_points {
        body["max_points"] = json!(mp);
    }
    if compare_reference {
        body["compare_reference"] = json!(true);
    }
    if let Some(rid) = reference_segment_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body["reference_segment_id"] = json!(rid);
    }
    from_client(client.post("/api/signals/compute", &body))
}

pub(crate) fn run_labels_tag(
    client: &Client,
    label_ids: &[String],
    add: Option<&[String]>,
    remove: Option<&[String]>,
    set: Option<&[String]>,
) -> (ExitClass, Value) {
    let clean_ids: Vec<String> = label_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if clean_ids.is_empty() {
        return (
            ExitClass::Usage,
            json!({ "error": "labels tag requires at least one label ID", "status": Value::Null }),
        );
    }
    let add = add.unwrap_or(&[]);
    let remove = remove.unwrap_or(&[]);
    if set.is_none() && add.is_empty() && remove.is_empty() {
        return (
            ExitClass::Usage,
            json!({
                "error": "labels tag requires at least one of --add, --remove, or --set",
                "status": Value::Null,
            }),
        );
    }
    if set.is_some() && (!add.is_empty() || !remove.is_empty()) {
        return (
            ExitClass::Usage,
            json!({
                "error": "cannot mix --set with --add or --remove",
                "status": Value::Null,
            }),
        );
    }
    let mut body = Map::new();
    if !add.is_empty() {
        body.insert("add".to_string(), json!(add));
    }
    if !remove.is_empty() {
        body.insert("remove".to_string(), json!(remove));
    }
    if let Some(set) = set {
        body.insert("set".to_string(), json!(set));
    }
    let body = Value::Object(body);
    let mut updated = Vec::new();
    let mut errors = Vec::new();
    for id in &clean_ids {
        match client.patch(
            &format!("/api/labels/{}/tags", encode_path_segment(id)),
            &body,
        ) {
            Ok(v) => updated.push(v),
            Err(err) => {
                let j = err.to_json();
                errors.push(json!({
                    "label_id": id,
                    "error": j.get("error").cloned().unwrap_or_else(|| j.clone()),
                    "status": j.get("status").cloned().unwrap_or(Value::Null),
                }));
            }
        }
    }
    let class = if errors.is_empty() || !updated.is_empty() {
        ExitClass::Success
    } else {
        ExitClass::ApiError
    };
    (class, json!({ "updated": updated, "errors": errors }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_labels_create(
    client: &Client,
    video_id: &str,
    person_id: Option<&str>,
    exercise_id: Option<&str>,
    start_ms: u64,
    end_ms: u64,
    quality: &str,
    fault_joints: &[String],
    fault_verdicts: Option<&str>,
    notes: &str,
    status: Option<&str>,
) -> (ExitClass, Value) {
    if quality != "good" && quality != "needs_work" {
        return (
            ExitClass::Usage,
            json!({ "error": "quality must be 'good' or 'needs_work'", "status": Value::Null }),
        );
    }
    let mut body = json!({
        "video_id": video_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "quality": quality,
        "fault_joints": fault_joints,
    });
    if let Some(obj) = body.as_object_mut() {
        if let Some(p) = person_id.map(str::trim).filter(|s| !s.is_empty()) {
            obj.insert("person_id".to_string(), json!(p));
        }
        if let Some(ex) = exercise_id.map(str::trim).filter(|s| !s.is_empty()) {
            obj.insert("exercise_id".to_string(), json!(ex));
        }
        if let Some(raw) = fault_verdicts.map(str::trim).filter(|s| !s.is_empty()) {
            match parse_fault_verdicts_arg(raw) {
                Ok(arr) => {
                    obj.insert("fault_verdicts".to_string(), arr);
                }
                Err(e) => {
                    return (
                        ExitClass::Usage,
                        json!({ "error": e, "status": Value::Null }),
                    );
                }
            }
        }
        if !notes.trim().is_empty() {
            obj.insert("notes".to_string(), json!(notes));
        }
        if let Some(st) = status.map(str::trim).filter(|s| !s.is_empty()) {
            if st != "proposed" && st != "accepted" {
                return (
                    ExitClass::Usage,
                    json!({ "error": "status must be 'proposed' or 'accepted'", "status": Value::Null }),
                );
            }
            obj.insert("status".to_string(), json!(st));
        }
    }
    from_client(client.post("/api/labels", &body))
}

pub(crate) fn run_label_submit(
    client: &Client,
    rep_id: &str,
    file: Option<&std::path::Path>,
    stdin: bool,
    json_arg: Option<&str>,
) -> (ExitClass, Value) {
    let raw = if let Some(j) = json_arg {
        j.to_string()
    } else if stdin {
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
        match std::fs::read_to_string(path) {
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
            json!({ "error": "one of --file PATH, --stdin, or --json JSON is required", "status": Value::Null }),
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
        &format!("/api/label-tasks/{}/submit", encode_path_segment(rep_id)),
        &body,
    ))
}

pub(crate) fn run_testing_import(
    client: &Client,
    path: &str,
    exercise_id: &str,
    extract: bool,
    wait: bool,
    timeout_secs: u64,
) -> (ExitClass, Value) {
    let entry = match client.post(
        "/api/testing/videos/import",
        &json!({ "path": path, "exercise_id": exercise_id }),
    ) {
        Ok(v) => v,
        Err(err) => return (err.exit_class(), err.to_json()),
    };
    if !extract {
        return ok(entry);
    }
    let vid = entry
        .get("video_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let ex_res = client.post(
        &format!("/api/testing/videos/{}/extract", encode_path_segment(&vid)),
        &json!({}),
    );
    match ex_res {
        Ok(job) if !wait => ok(json!({
            "video": entry,
            "extract_started": true,
            "extract_job": job,
            "job_id": job.get("job_id").cloned().unwrap_or(Value::Null),
        })),
        Ok(job) => match start_job(client, Ok(job), true, timeout_secs) {
            (ExitClass::Success, final_job) => ok(json!({
                "video": entry,
                "extract_started": true,
                "job": final_job,
            })),
            (cls, err_val) => (cls, err_val),
        },
        Err(err) => (
            err.exit_class(),
            json!({
                "error": format!("Testing clip imported as {vid}, but dot extraction could not start: {}", err.to_json().get("error").and_then(Value::as_str).unwrap_or("extract failed")),
                "video": entry,
                "extract_started": false,
                "status": err.to_json().get("status").cloned().unwrap_or(Value::Null),
            }),
        ),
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

pub(crate) fn run_local_shootout(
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
            (
                dims[1],
                dims[2],
                motions_inference::OneStageFormat::MoveNet17,
            )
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
                "cli_available": true,
                "default_transport": "stdio",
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

fn execute_sessions_command(
    client: &Client,
    command: SessionsCommand,
    session_data_dir: Option<&std::path::Path>,
) -> (ExitClass, Value) {
    match command {
        SessionsCommand::List => from_client(client.get("/api/training-sessions")),
        SessionsCommand::Create { title, notes } => {
            let mut body = Map::new();
            body.insert("title".to_string(), json!(title));
            if let Some(n) = notes {
                body.insert("notes".to_string(), json!(n));
            }
            from_client(client.post("/api/training-sessions", &Value::Object(body)))
        }
        SessionsCommand::Get { session_id } => from_client(client.get(&format!(
            "/api/training-sessions/{}",
            encode_path_segment(&session_id)
        ))),
        SessionsCommand::Context { session_id } => from_client(client.get(&format!(
            "/api/training-sessions/{}/context",
            encode_path_segment(&session_id)
        ))),
        SessionsCommand::Update {
            session_id,
            title,
            status,
            notes,
            purge,
            purge_confirm,
            maintenance,
        } => {
            let has_meta = title.is_some() || status.is_some() || notes.is_some();
            let has_storage =
                purge.is_some() || purge_confirm.is_some() || maintenance.is_some();
            if has_meta && has_storage {
                return (
                    ExitClass::Usage,
                    json!({
                        "error": "sessions update cannot mix --title/--status/--notes with --purge/--purge-confirm/--maintenance",
                        "reason_code": "invalid_session_update_fields",
                        "status": Value::Null,
                    }),
                );
            }
            if purge.is_some() && maintenance.is_some() {
                return (
                    ExitClass::Usage,
                    json!({
                        "error": "sessions update cannot combine --purge and --maintenance",
                        "reason_code": "invalid_session_update_fields",
                        "status": Value::Null,
                    }),
                );
            }
            if purge_confirm.is_some() && purge.is_none() {
                return (
                    ExitClass::Usage,
                    json!({
                        "error": "sessions update --purge-confirm requires --purge",
                        "reason_code": "invalid_session_update_fields",
                        "status": Value::Null,
                    }),
                );
            }
            let mut body = Map::new();
            if let Some(t) = title {
                body.insert("title".to_string(), json!(t));
            }
            if let Some(s) = status {
                body.insert("status".to_string(), json!(s));
            }
            if let Some(n) = notes {
                body.insert("notes".to_string(), json!(n));
            }
            if let Some(p) = purge {
                body.insert("purge".to_string(), json!(p));
            }
            if let Some(c) = purge_confirm {
                body.insert("purge_confirm".to_string(), json!(c));
            }
            if let Some(m) = maintenance {
                body.insert("maintenance".to_string(), json!(m));
            }
            from_client(client.patch(
                &format!(
                    "/api/training-sessions/{}",
                    encode_path_segment(&session_id)
                ),
                &Value::Object(body),
            ))
        }
        SessionsCommand::Open { session_id } => {
            run_sessions_open(client, &session_id, session_data_dir)
        }
    }
}

/// `motions sessions open <id>`: ask the connected engine for open-info, verify
/// switching away is safe, and print launch/URL info. Never kills or restarts
/// any engine — when the target session's server is not running we only return
/// its `serve_cmd` (plus `data_dir`/`last_url` fallbacks) so the caller can
/// start it explicitly. Safe and non-destructive by design.
fn run_sessions_open(
    client: &Client,
    session_id: &str,
    session_data_dir: Option<&std::path::Path>,
) -> (ExitClass, Value) {
    let id = session_id.trim();
    if id.is_empty() {
        return (
            ExitClass::Usage,
            json!({ "error": "sessions open requires a non-empty session id", "status": Value::Null }),
        );
    }
    let info = match client.post(
        &format!(
            "/api/training-sessions/{}/open-info",
            encode_path_segment(id)
        ),
        &json!({}),
    ) {
        Ok(v) => v,
        Err(err) => {
            // No reachable engine: fall back to the local catalog (when `--session`
            // targeted this id) and return a clear serve_cmd instead of a bare error.
            if let Some(dir) = session_data_dir {
                let serve_cmd = format!(
                    "motions serve --data-dir \"{}\" --port-fallback",
                    dir.display()
                );
                return ok(json!({
                    "session_id": id,
                    "title": Value::Null,
                    "data_dir": dir.display().to_string(),
                    "last_url": autostart::read_server_record(dir).map(|r| r.url),
                    "serve_cmd": serve_cmd,
                    "safe_to_switch_away": true,
                    "safe_to_restart": true,
                    "active_jobs": 0,
                    "server_running": false,
                    "note": format!("No reachable motions server for session '{id}' ({}). Start it detached with: {serve_cmd} (nothing was started automatically).", err.to_json().get("error").and_then(Value::as_str).unwrap_or("server unreachable")),
                }));
            }
            return (err.exit_class(), err.to_json());
        }
    };
    // POST /api/training-sessions/{id}/open-info returns
    // {session, open_instructions: {title, data_dir, last_url, serve_cmd, cli_open_cmd, active_jobs, safe_to_restart, ...}, safe_to_switch_away}.
    // Read the nested instructions so JSON output and --human rendering get the real values.
    let instructions = info
        .get("open_instructions")
        .filter(|v| v.is_object())
        .unwrap_or(&info);
    let safe = info
        .get("safe_to_switch_away")
        .or_else(|| instructions.get("safe_to_restart"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let serve_cmd = instructions
        .get("serve_cmd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            instructions
                .get("data_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|d| format!("motions serve --data-dir \"{d}\" --port-fallback"))
        })
        .or_else(|| {
            session_data_dir.map(|d| {
                format!(
                    "motions serve --data-dir \"{}\" --port-fallback",
                    d.display()
                )
            })
        });
    let data_dir_str = instructions
        .get("data_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| session_data_dir.map(|p| p.display().to_string()));
    let last_url = instructions
        .get("last_url")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let target_data_dir: Option<PathBuf> = instructions
        .get("data_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| session_data_dir.map(std::path::Path::to_path_buf));
    let running_now = target_data_dir.as_deref().is_some_and(|d| {
        autostart::read_server_record(d)
            .is_some_and(|rec| autostart::is_workbench_healthy(&rec.url))
    });
    let active_jobs = instructions
        .get("active_jobs")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| {
            info.get("connected_active_jobs")
                .and_then(Value::as_u64)
                .unwrap_or(0)
        });
    let mut out = info.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("session_id".to_string(), json!(id));
        obj.insert("safe_to_switch_away".to_string(), json!(safe));
        obj.entry("safe_to_restart".to_string())
            .or_insert_with(|| json!(instructions.get("safe_to_restart").cloned().unwrap_or(json!(safe))));
        if let Some(title) = instructions.get("title") {
            obj.entry("title".to_string()).or_insert_with(|| title.clone());
        }
        if let Some(cmd) = &serve_cmd {
            obj.insert("serve_cmd".to_string(), json!(cmd));
        }
        if let Some(dd) = &data_dir_str {
            obj.insert("data_dir".to_string(), json!(dd));
        }
        if let Some(url) = &last_url {
            obj.insert("last_url".to_string(), json!(url));
        }
        obj.insert("active_jobs".to_string(), json!(active_jobs));
        obj.insert("server_running".to_string(), json!(running_now));
        let note = if !safe {
            format!(
                "Session '{id}' has {active_jobs} active job(s); do NOT kill or restart its engine. \
                 Wait for jobs to finish, or leave the engine running and start this session's \
                 server alongside it."
            )
        } else if running_now {
            last_url
                .as_deref()
                .map(|u| format!("Session '{id}' server is already running at {u}. No server was started or stopped."))
                .unwrap_or_else(|| format!("Session '{id}' server is already running. No server was started or stopped."))
        } else {
            serve_cmd
                .as_deref()
                .map(|cmd| format!("No server is running for session '{id}' yet. Start it detached with: {cmd} (nothing was started automatically)."))
                .unwrap_or_else(|| format!("No server is running for session '{id}' yet. Start one with `motions serve --data-dir <session-data-dir> --port-fallback` (nothing was started automatically)."))
        };
        obj.insert("note".to_string(), json!(note));
    }
    (
        if safe {
            ExitClass::Success
        } else {
            ExitClass::ApiError
        },
        out,
    )
}

fn execute_lines_command(client: &Client, command: LinesCommand) -> (ExitClass, Value) {
    match command {
        LinesCommand::List { status } => {
            let query: Vec<(&str, &str)> =
                match status.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(s) => vec![("status", s)],
                    None => vec![],
                };
            from_client(client.get_with_query("/api/experiment-lines", &query))
        }
        LinesCommand::Create {
            title,
            goal,
            base_run,
            data_mode,
            data_scope,
            recipe,
            working_brief,
            next_action,
            rationale,
        } => {
            let data_scope = match parse_optional_json_arg(data_scope, "data-scope") {
                Ok(v) => v,
                Err(msg) => {
                    return (ExitClass::Usage, json!({ "error": msg, "status": Value::Null }));
                }
            };
            let recipe = match parse_optional_json_arg(recipe, "recipe") {
                Ok(v) => v,
                Err(msg) => {
                    return (ExitClass::Usage, json!({ "error": msg, "status": Value::Null }));
                }
            };
            let mut body = Map::new();
            body.insert("title".to_string(), json!(title));
            if let Some(g) = goal {
                body.insert("goal".to_string(), json!(g));
            }
            let bases: Vec<String> = base_run
                .iter()
                .flat_map(|raw| raw.split(','))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if !bases.is_empty() {
                body.insert("base_run_ids".to_string(), json!(bases));
            }
            if let Some(m) = data_mode {
                body.insert("data_mode".to_string(), json!(m));
            }
            if let Some(v) = data_scope {
                body.insert("data_scope".to_string(), v);
            }
            if let Some(v) = recipe {
                body.insert("recipe".to_string(), v);
            }
            if let Some(w) = working_brief {
                body.insert("working_brief".to_string(), json!(w));
            }
            if let Some(n) = next_action {
                body.insert("next_action".to_string(), json!(n));
            }
            if let Some(r) = rationale {
                body.insert("rationale".to_string(), json!(r));
            }
            from_client(client.post("/api/experiment-lines", &Value::Object(body)))
        }
        LinesCommand::Get { line_id } => from_client(client.get(&format!(
            "/api/experiment-lines/{}",
            encode_path_segment(&line_id)
        ))),
        LinesCommand::Context { line_id } => from_client(client.get(&format!(
            "/api/experiment-lines/{}/context",
            encode_path_segment(&line_id)
        ))),
        LinesCommand::Update {
            line_id,
            title,
            goal,
            status,
            outcome,
            clear_outcome,
            working_brief,
            next_action,
            data_scope,
            recipe,
            rationale,
            evidence_run,
            strategy,
        } => {
            let data_scope = match parse_optional_json_arg(data_scope, "data-scope") {
                Ok(v) => v,
                Err(msg) => {
                    return (ExitClass::Usage, json!({ "error": msg, "status": Value::Null }));
                }
            };
            let recipe = match parse_optional_json_arg(recipe, "recipe") {
                Ok(v) => v,
                Err(msg) => {
                    return (ExitClass::Usage, json!({ "error": msg, "status": Value::Null }));
                }
            };
            let mut body = Map::new();
            if let Some(t) = title {
                body.insert("title".to_string(), json!(t));
            }
            if let Some(g) = goal {
                body.insert("goal".to_string(), json!(g));
            }
            if let Some(s) = status {
                body.insert("status".to_string(), json!(s));
            }
            if clear_outcome {
                body.insert("clear_outcome".to_string(), json!(true));
            } else if let Some(o) = outcome {
                body.insert("outcome".to_string(), json!(o));
            }
            if let Some(w) = working_brief {
                body.insert("working_brief".to_string(), json!(w));
            }
            if let Some(n) = next_action {
                body.insert("next_action".to_string(), json!(n));
            }
            if let Some(v) = data_scope {
                body.insert("data_scope".to_string(), v);
            }
            if let Some(v) = recipe {
                body.insert("recipe".to_string(), v);
            }
            if let Some(r) = rationale {
                body.insert("decision_rationale".to_string(), json!(r));
            }
            let evidence: Vec<String> = evidence_run
                .iter()
                .flat_map(|raw| raw.split(','))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if !evidence.is_empty() {
                body.insert("decision_evidence_run_ids".to_string(), json!(evidence));
            }
            if let Some(s) = strategy {
                body.insert("decision_strategy".to_string(), json!(s));
            }
            from_client(client.patch(
                &format!("/api/experiment-lines/{}", encode_path_segment(&line_id)),
                &Value::Object(body),
            ))
        }
        LinesCommand::Delete { line_id } => from_client(client.delete(&format!(
            "/api/experiment-lines/{}",
            encode_path_segment(&line_id)
        ))),
    }
}

pub(crate) fn start_job(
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
        let mut settings =
            serde_json::to_value(SettingsFixture::default()).expect("serialize settings");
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
        assert!(
            err_int.contains("default_train_epochs") && err_int.contains("integer"),
            "{err_int}"
        );

        let err_float_in_int =
            set_dotted_key(&mut settings, "bridge.window.num_steps", json!(12.5))
                .unwrap_err()
                .to_string();
        assert!(
            err_float_in_int.contains("bridge.window.num_steps"),
            "{err_float_in_int}"
        );

        let err_str = set_dotted_key(&mut settings, "default_judging_engine", json!(123))
            .unwrap_err()
            .to_string();
        assert!(
            err_str.contains("default_judging_engine") && err_str.contains("string"),
            "{err_str}"
        );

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
        assert_eq!(parse_kv_pair("quoted=\"onnx\"").unwrap().1, json!("onnx"));
        assert_eq!(parse_kv_pair("arr=[1,2]").unwrap().1, json!([1, 2]));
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
                command: RepsCommand::File { rep_id, name, out },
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
                command: LabelCommand::Next { model, exercise_id, split, tags }
            }) if model.as_deref() == Some("claude-opus-5-5")
                && exercise_id.as_deref() == Some("squat")
                && split.is_none()
                && tags.is_none()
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
                command: LabelCommand::Submit { rep_id, file, stdin, .. }
            }) if rep_id == "vid_1_r0"
                && file.as_deref() == Some(std::path::Path::new("/tmp/sub.json"))
                && !stdin
        ));

        let cli = Cli::try_parse_from(["motions", "label", "submit", "vid_1_r0", "--stdin"])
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
        assert_eq!(run_from(["motions", "label", "submit", "vid_1_r0"]), 2);
        assert_eq!(
            run_from(["motions", "label", "resolve", "lbl_1", "--overall", "ok",]),
            2
        );
    }

    #[test]
    fn step5_and_step6_cli_arguments_parse() {
        let mcp_default = Cli::try_parse_from([
            "motions",
            "mcp",
            "--server",
            "http://127.0.0.1:9000",
            "--actor",
            "agent:custom",
        ])
        .unwrap();
        assert!(!mcp_default.no_autostart);
        assert!(matches!(
            mcp_default.command,
            Some(Command::Mcp { action: None, .. })
        ));
        let mcp_no_auto =
            Cli::try_parse_from(["motions", "mcp", "--no-autostart", "--data-dir", "/tmp/md"])
                .unwrap();
        assert!(mcp_no_auto.no_autostart);
        assert!(matches!(
            mcp_no_auto.command,
            Some(Command::Mcp {
                action: None,
                data_dir: Some(_),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "serve", "--port", "9090", "--no-auto-path"])
                .unwrap()
                .command,
            Some(Command::Serve {
                port: 9090,
                no_auto_path: true,
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "ui", "--view", "training", "--no-browser"]).unwrap().command,
            Some(Command::Ui { view: Some(ref v), no_browser: true, .. }) if v == "training"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "open"]).unwrap().command,
            Some(Command::Ui {
                view: None,
                browser: false,
                no_browser: false,
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "ui", "--browser"])
                .unwrap()
                .command,
            Some(Command::Ui { browser: true, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "status"])
                .unwrap()
                .command,
            Some(Command::Server {
                command: ServerCommand::Status { .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "start", "--port", "9001"])
                .unwrap()
                .command,
            Some(Command::Server {
                command: ServerCommand::Start {
                    port: Some(9001),
                    ..
                }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "stop", "--force"])
                .unwrap()
                .command,
            Some(Command::Server {
                command: ServerCommand::Stop { force: true, .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "server", "restart", "--port", "9002"])
                .unwrap()
                .command,
            Some(Command::Server {
                command: ServerCommand::Restart {
                    port: Some(9002),
                    ..
                }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "mcp", "status"])
                .unwrap()
                .command,
            Some(Command::Mcp {
                action: Some(McpCommand::Status),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "mcp", "config"])
                .unwrap()
                .command,
            Some(Command::Mcp {
                action: Some(McpCommand::Config),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions",
                "mcp",
                "install",
                "--clients",
                "antigravity,cursor",
                "--transport",
                "http",
                "--dry-run"
            ])
            .unwrap()
            .command,
            Some(Command::Mcp {
                action: Some(McpCommand::Install { dry_run: true, .. }),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "service", "status"])
                .unwrap()
                .command,
            Some(Command::Service {
                command: ServiceCommand::Status { port: 8765 }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "service", "install", "--dry-run"])
                .unwrap()
                .command,
            Some(Command::Service {
                command: ServiceCommand::Install { dry_run: true, .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "status"])
                .unwrap()
                .command,
            Some(Command::Path {
                command: PathCommand::Status
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "install", "--dry-run", "--auto"])
                .unwrap()
                .command,
            Some(Command::Path {
                command: PathCommand::Install {
                    dry_run: true,
                    auto: true,
                    ..
                }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "path", "uninstall", "--dry-run"])
                .unwrap()
                .command,
            Some(Command::Path {
                command: PathCommand::Uninstall { dry_run: true }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "splits", "lock"])
                .unwrap()
                .command,
            Some(Command::Splits {
                command: SplitsCommand::Lock
            })
        ));
        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "autolabel",
            "--provider",
            "gemini",
            "--model",
            "gemini-2.5-flash",
            "--api-key-env",
            "GEMINI_API_KEY",
            "--base-url",
            "http://127.0.0.1:8080",
            "--exercise-id",
            "squat",
            "--max-tasks",
            "10",
            "--wait",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Autolabel { ref provider, ref model, ref api_key_env, max_tasks: Some(10), wait: true, .. }
            }) if provider == "gemini" && model == "gemini-2.5-flash" && api_key_env == "GEMINI_API_KEY"
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions",
                "label",
                "import-gold",
                "--file",
                "/tmp/gold.json"
            ])
            .unwrap()
            .command,
            Some(Command::Label {
                command: LabelCommand::ImportGold { .. }
            })
        ));
        let cli = Cli::try_parse_from([
            "motions",
            "label",
            "calibrate",
            "--exercise-id",
            "squat",
            "--kappa-threshold",
            "0.7",
            "--min-samples",
            "3",
            "--seed",
            "9",
            "--apply",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Label {
                command: LabelCommand::Calibrate { exercise_id: Some(_), kappa_threshold: Some(k), min_samples: Some(3), seed: Some(9), apply: true }
            }) if (k - 0.7).abs() < 1e-6
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "calibration"])
                .unwrap()
                .command,
            Some(Command::Label {
                command: LabelCommand::Calibration
            })
        ));
        // Invalid provider is a clap usage error (exit 2).
        assert_eq!(
            run_from([
                "motions",
                "label",
                "autolabel",
                "--provider",
                "bad",
                "--model",
                "m",
                "--api-key-env",
                "E"
            ]),
            2
        );
    }

    #[test]
    fn adr038_cli_lines_data_scope_and_recipe_parse() {
        let cli = Cli::try_parse_from([
            "motions", "lines", "create", "--title", "Explore", "--data-scope",
            "{\"exercise_id\":\"squat\"}", "--recipe", "{\"lr\":0.001}",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Lines { command: LinesCommand::Create { ref data_scope, ref recipe, .. } })
                if data_scope.as_deref() == Some("{\"exercise_id\":\"squat\"}")
                    && recipe.as_deref() == Some("{\"lr\":0.001}")
        ));
        let cli = Cli::try_parse_from([
            "motions", "lines", "update", "line_0002", "--data-scope", "@scope.json",
            "--recipe", "{}",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Lines { command: LinesCommand::Update { ref data_scope, ref recipe, .. } })
                if data_scope.as_deref() == Some("@scope.json") && recipe.as_deref() == Some("{}")
        ));
        assert!(parse_optional_json_arg(Some("{bad".into()), "data-scope").is_err());
    }

    #[test]
    fn parity_flags_and_tui_cli_arguments_parse() {
        let cli = Cli::try_parse_from([
            "motions",
            "--human",
            "videos",
            "list",
            "--split",
            "train",
            "--limit",
            "5",
            "--has-dots",
        ])
        .unwrap();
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
            Cli::try_parse_from([
                "motions",
                "splits",
                "auto",
                "--train-ratio",
                "0.7",
                "--val-ratio",
                "0.15",
                "--seed",
                "9"
            ])
            .unwrap()
            .command,
            Some(Command::Splits {
                command: SplitsCommand::Auto {
                    train_ratio: Some(_),
                    val_ratio: Some(_),
                    seed: Some(9)
                }
            })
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
            Some(Command::Reps { command: RepsCommand::Inspect { ref rep_id, include_metrics: true, .. } })
            if rep_id.as_deref() == Some("vid_1_r0")
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "reps", "inspect", "--video-id", "vid_1", "--start-ms", "100", "--end-ms", "900", "--include-signals", "--include-labels"]).unwrap().command,
            Some(Command::Reps { command: RepsCommand::Inspect { rep_id: None, video_id: Some(ref v), start_ms: Some(100), end_ms: Some(900), include_signals: true, include_labels: true, .. } })
            if v == "vid_1"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "exercises", "save", "--json", "{}"])
                .unwrap()
                .command,
            Some(Command::Exercises {
                command: ExercisesCommand::Save {
                    json: Some(_),
                    file: None,
                    stdin: false
                }
            })
        ));
        assert!(
            Cli::try_parse_from([
                "motions",
                "exercises",
                "save",
                "--file",
                "a.json",
                "--json",
                "{}"
            ])
            .is_err()
        );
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
            Cli::try_parse_from([
                "motions", "bundle", "bench", "--dir", "bundle", "--iters", "10"
            ])
            .unwrap()
            .command,
            Some(Command::Bundle {
                command: BundleCommand::Bench { iters: 10, .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions",
                "shootout",
                "--clips",
                "a.mp4",
                "--pose-model",
                "m.onnx"
            ])
            .unwrap()
            .command,
            Some(Command::Shootout { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "stress-test"])
                .unwrap()
                .command,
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
            Cli::try_parse_from(["motions", "update", "check", "--force"])
                .unwrap()
                .command,
            Some(Command::Update {
                command: Some(UpdateCommand::Check { force: true, .. })
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update", "install", "--target", "desktop", "--dry-run"]).unwrap().command,
            Some(Command::Update { command: Some(UpdateCommand::Install { ref target, dry_run: true, .. }) }) if target == "desktop"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "update", "prefs", "--auto-check", "false"])
                .unwrap()
                .command,
            Some(Command::Update {
                command: Some(UpdateCommand::Prefs {
                    auto_check: Some(false),
                    ..
                })
            })
        ));
    }

    #[test]
    fn slice_1b_tags_extract_train_and_signals_cli_arguments_parse() {
        let cli = Cli::try_parse_from([
            "motions",
            "labels",
            "tag",
            "lbl_1",
            "lbl_2",
            "--add",
            "side_view,clean",
        ])
        .expect("labels tag parse");
        assert!(matches!(
            cli.command,
            Some(Command::Labels {
                command: LabelsCommand::Tag { ref label_ids, add: Some(ref a), remove: None, set: None }
            }) if label_ids == &vec!["lbl_1".to_string(), "lbl_2".to_string()]
                && a == "side_view,clean"
        ));

        assert!(matches!(
            Cli::try_parse_from(["motions", "videos", "list", "--tags", "side_view,clean"]).unwrap().command,
            Some(Command::Videos { command: VideosCommand::List { tags: Some(ref t), .. } })
                if t == "side_view,clean"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "videos", "list", "--tag", "side_view"]).unwrap().command,
            Some(Command::Videos { command: VideosCommand::List { tags: Some(ref t), .. } })
                if t == "side_view"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "videos", "update", "vid_1", "--tags", "side_view,ref"]).unwrap().command,
            Some(Command::Videos { command: VideosCommand::Update { tags: Some(ref t), .. } })
                if t == "side_view,ref"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "labels", "list", "--tags", "side_view"]).unwrap().command,
            Some(Command::Labels { command: LabelsCommand::List { tags: Some(ref t), .. } })
                if t == "side_view"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "next", "--model", "m1", "--tags", "side_view"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::Next { tags: Some(ref t), .. } })
                if t == "side_view"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "next", "--model", "m1", "--tag", "side_view"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::Next { tags: Some(ref t), .. } })
                if t == "side_view"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "labels", "create", "--video-id", "v", "--start-ms", "0", "--end-ms", "10", "--quality", "good", "--status", "proposed"]).unwrap().command,
            Some(Command::Labels { command: LabelsCommand::Create { status: Some(ref s), .. } })
                if s == "proposed"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "label", "create", "--video-id", "v", "--start-ms", "0", "--end-ms", "10", "--quality", "good", "--status", "accepted"]).unwrap().command,
            Some(Command::Label { command: LabelCommand::Create { status: Some(ref s), .. } })
                if s == "accepted"
        ));
        assert_eq!(
            run_from([
                "motions",
                "labels",
                "create",
                "--video-id",
                "v",
                "--start-ms",
                "0",
                "--end-ms",
                "10",
                "--quality",
                "good",
                "--status",
                "gold"
            ]),
            2
        );
        assert!(matches!(
            Cli::try_parse_from(["motions", "extract", "--pose-model-id", "movenet_thunder", "--reextract-mismatched"]).unwrap().command,
            Some(Command::Extract { pose_model_id: Some(ref id), reextract_mismatched: true, .. })
                if id == "movenet_thunder"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "train", "--allow-mixed-pose-models"])
                .unwrap()
                .command,
            Some(Command::Train {
                allow_mixed_pose_models: true,
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "signals", "compute", "--video-id", "v", "--signals", "[]",
                "--compare-reference", "--reference-segment-id", "seg_1",
            ]).unwrap().command,
            Some(Command::Signals { command: SignalsCommand::Compute { compare_reference: true, reference_segment_id: Some(ref id), .. } })
                if id == "seg_1"
        ));
    }

    #[test]
    fn slice_2_3_methods_evaluate_dots_and_joint_map_cli_arguments_parse() {
        assert!(matches!(
            Cli::try_parse_from(["motions", "methods", "list"])
                .unwrap()
                .command,
            Some(Command::Methods {
                command: MethodsCommand::List
            })
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "methods", "save", "--name", "custom", "--train-file", "train.py",
                "--export-file", "export.py", "--description", "desc", "--packages", "numpy,torch",
            ]).unwrap().command,
            Some(Command::Methods {
                command: MethodsCommand::Save { ref name, ref packages, .. }
            }) if name == "custom" && packages == &vec!["numpy".to_string(), "torch".to_string()]
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "runs", "evaluate", "run_0001"]).unwrap().command,
            Some(Command::Runs {
                command: RunsCommand::Evaluate { ref run_id, ref split, acknowledge_test_reuse: false, wait: false, .. }
            }) if run_id == "run_0001" && split == "val"
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "runs", "evaluate", "run_0001", "--split", "test",
                "--acknowledge-test-reuse", "--wait", "--timeout-secs", "30",
            ]).unwrap().command,
            Some(Command::Runs {
                command: RunsCommand::Evaluate { ref split, acknowledge_test_reuse: true, wait: true, timeout_secs: 30, .. }
            }) if split == "test"
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "train", "--method", "custom", "--config", "{}", "--acknowledge-test-reuse",
            ]).unwrap().command,
            Some(Command::Train {
                ref method, config: Some(ref cfg), acknowledge_test_reuse: true, ..
            }) if method == "custom" && cfg == "{}"
        ));
        assert!(matches!(
            Cli::try_parse_from(["motions", "train"]).unwrap().command,
            Some(Command::Train { ref method, .. }) if method == "builtin"
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "models", "register", "--model-id", "m", "--local-path", "m.onnx",
                "--joint-map", "{}", "--source-keypoint-count", "17",
            ]).unwrap().command,
            Some(Command::Models {
                command: ModelsCommand::Register { joint_map: Some(ref jm), source_keypoint_count: Some(17), .. }
            }) if jm == "{}"
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "motions", "dots", "import", "--video-id", "vid_1", "--file", "landmarks.json", "--wait",
            ]).unwrap().command,
            Some(Command::Dots {
                command: DotsCommand::Import { ref video_id, wait: true, .. }
            }) if video_id == "vid_1"
        ));
        assert!(parse_joint_map_arg("{\"left_shoulder\":5}").is_ok());
        assert!(parse_joint_map_arg("[]").is_err());
        assert!(parse_joint_map_arg("{\"left_shoulder\":-1}").is_err());
        assert!(parse_joint_map_arg("{\"left_shoulder\":1.5}").is_err());
    }

    #[test]
    fn labels_tag_validates_local_flags_without_network() {
        let client = Client::new("http://127.0.0.1:1", "agent:test");
        let ids = vec!["lbl_1".to_string()];
        assert_eq!(
            run_labels_tag(&client, &ids, None, None, None).0,
            ExitClass::Usage
        );
        let add = vec!["a".to_string()];
        let set = vec!["b".to_string()];
        assert_eq!(
            run_labels_tag(&client, &ids, Some(&add), None, Some(&set)).0,
            ExitClass::Usage
        );
    }

    #[test]
    fn non_tty_bare_motions_prints_help_and_exits_two() {
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
            assert_eq!(run_from(["motions"]), 2);
        }
    }

    #[test]
    fn usage_errors_map_to_exit_code_two() {
        assert_eq!(run_from(["motions", "settings", "set", "not_a_pair"]), 2);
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

    /// Minimal shell-word splitter for testing backticked guide commands (handles '...' and "..." quotes).
    fn split_shell_words(input: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut in_single = false;
        let mut in_double = false;
        let mut has_token = false;
        for ch in input.chars() {
            if in_single {
                if ch == '\'' {
                    in_single = false;
                } else {
                    cur.push(ch);
                }
            } else if in_double {
                if ch == '"' {
                    in_double = false;
                } else {
                    cur.push(ch);
                }
            } else {
                match ch {
                    '\'' => {
                        in_single = true;
                        has_token = true;
                    }
                    '"' => {
                        in_double = true;
                        has_token = true;
                    }
                    c if c.is_whitespace() => {
                        if has_token || !cur.is_empty() {
                            out.push(std::mem::take(&mut cur));
                            has_token = false;
                        }
                    }
                    _ => {
                        cur.push(ch);
                        has_token = true;
                    }
                }
            }
        }
        if has_token || !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    #[test]
    fn guide_cli_examples_all_parse_with_clap() {
        let md = guide::render_guide_markdown("all").expect("guide markdown");
        let mut rest = md.as_str();
        let mut checked = 0usize;
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            let span = after[..close].trim();
            rest = &after[close + 1..];
            if !span.starts_with("motions ") {
                continue;
            }
            // Skip alternation (`list|import`) or optional-bracket notation (`[--human]`) or ellipsis (`...`).
            if span.contains('|')
                || span.contains('[')
                || span.contains(']')
                || span.contains("...")
            {
                continue;
            }
            // Replace <placeholder> tokens with a benign literal token.
            let mut cleaned = String::new();
            let mut chars = span.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '<' {
                    let mut inner = String::new();
                    for c2 in chars.by_ref() {
                        if c2 == '>' {
                            break;
                        }
                        inner.push(c2);
                    }
                    cleaned.push_str(if inner.is_empty() {
                        "demo"
                    } else {
                        "demo_value"
                    });
                } else {
                    cleaned.push(c);
                }
            }
            let mut words = vec!["motions".to_string()];
            words.extend(split_shell_words(&cleaned[8..]));
            let res = Cli::try_parse_from(&words);
            assert!(
                res.is_ok(),
                "guide command `{span}` failed clap parse: {:?}",
                res.err().map(|e| e.to_string())
            );
            checked += 1;
        }
        assert!(
            checked >= 20,
            "expected to parse at least 20 literal CLI examples from guide, got {checked}"
        );
    }

    #[test]
    fn label_next_without_model_exits_usage_two_without_network() {
        assert_eq!(run_from(["motions", "--no-autostart", "label", "next"]), 2);
        assert_eq!(
            run_from([
                "motions",
                "--no-autostart",
                "label",
                "next",
                "--model",
                "  "
            ]),
            2
        );
    }

    #[test]
    fn adr036_cli_parses_device_setup_channel_and_check() {
        for dev in ["auto", "cpu", "cuda", "mps"] {
            let cli = Cli::try_parse_from(["motions", "train", "--device", dev])
                .expect("train --device parses");
            match cli.command {
                Some(Command::Train { device, .. }) => assert_eq!(device, dev),
                other => panic!("unexpected command: {other:?}"),
            }
        }
        assert!(Cli::try_parse_from(["motions", "train", "--device", "cuda", "--wait"]).is_ok());
        let bare = Cli::try_parse_from(["motions", "train"]).expect("bare train parses");
        assert!(matches!(
            bare.command,
            Some(Command::Train { ref device, .. }) if device == "auto"
        ));
        assert!(Cli::try_parse_from(["motions", "train", "--device", "tpu"]).is_err());

        let cli = Cli::try_parse_from([
            "motions",
            "setup",
            "python",
            "--cuda",
            "cuda",
            "--cuda-channel",
            "cu128",
            "--allow-downgrade",
            "--wait",
        ])
        .expect("setup python flags parse");
        match cli.command {
            Some(Command::Setup {
                command:
                    SetupCommand::Python {
                        cuda,
                        cuda_channel,
                        allow_downgrade,
                        recreate,
                        wait,
                        ..
                    },
            }) => {
                assert_eq!(cuda, "cuda");
                assert_eq!(cuda_channel, "cu128");
                assert!(allow_downgrade && wait && !recreate);
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let defaults =
            Cli::try_parse_from(["motions", "setup", "python"]).expect("setup python defaults");
        assert!(matches!(
            defaults.command,
            Some(Command::Setup {
                command: SetupCommand::Python {
                    ref cuda,
                    ref cuda_channel,
                    allow_downgrade: false,
                    recreate: false,
                    ..
                }
            }) if cuda == "auto" && cuda_channel == "auto"
        ));
        assert!(
            Cli::try_parse_from(["motions", "setup", "python", "--cuda-channel", "cu999"]).is_err()
        );
        assert!(Cli::try_parse_from(["motions", "setup", "python", "--cuda", "mps"]).is_err());

        let check = Cli::try_parse_from(["motions", "setup", "check"]).expect("setup check parses");
        assert!(matches!(
            check.command,
            Some(Command::Setup {
                command: SetupCommand::Check
            })
        ));
    }

    #[test]
    fn adr036_accelerator_cross_door_parity_and_browser_options_test() {
        let ui_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("ui");
        let html = std::fs::read_to_string(ui_dir.join("index.html")).expect("read ui/index.html");
        let js = std::fs::read_to_string(ui_dir.join("app.js")).expect("read ui/app.js");
        for id in [
            "envSetupCuda",
            "envSetupCudaChannel",
            "envSetupRecreate",
            "envSetupAllowDowngrade",
            "btnAcceleratorRecheck",
            "btnSetupPythonEnv",
            "envGpuState",
        ] {
            assert!(
                html.contains(&format!("id=\"{id}\"")),
                "ui/index.html must expose #{id}"
            );
        }
        assert!(js.contains("/api/environment/setup-python"));
        assert!(js.contains("cuda_channel") && js.contains("allow_downgrade"));
        assert!(
            !js.contains("{ cuda: \"auto\", recreate: false }"),
            "browser must not hardcode the setup request body"
        );
        for needle in [
            "envSetupCuda",
            "envSetupCudaChannel",
            "envSetupRecreate",
            "envSetupAllowDowngrade",
        ] {
            assert!(
                js.contains(needle),
                "ui/app.js must read and send #{needle}"
            );
        }
        assert!(
            js.contains("/api/environment/accelerator/check"),
            "browser Try again must call the accelerator check endpoint"
        );
        assert!(
            js.contains("body.device"),
            "browser Step 7 must send body.device to /api/jobs/train"
        );
        assert!(
            js.contains("wsTrainDevice"),
            "browser Step 7 must expose the wsTrainDevice selector"
        );

        // Structural checks: user-selected setup controls flow into the POST body builder.
        let setup_start = js
            .find("function runPythonSetup(")
            .expect("ui/app.js must define runPythonSetup");
        let setup_end = js[setup_start..]
            .find("\n  $(\"btnSetupPythonEnv\")")
            .map(|i| setup_start + i)
            .unwrap_or_else(|| (setup_start + 8000).min(js.len()));
        let setup_fn = &js[setup_start..setup_end];
        assert!(
            setup_fn.contains("/api/environment/setup-python"),
            "runPythonSetup must POST to /api/environment/setup-python:\n{setup_fn}"
        );
        assert!(
            setup_fn.contains("method: \"POST\""),
            "runPythonSetup must use POST:\n{setup_fn}"
        );
        assert!(
            setup_fn.contains("JSON.stringify("),
            "runPythonSetup must serialize the setup body as JSON:\n{setup_fn}"
        );
        for (field, source) in [
            ("cuda", "bodyObj.cuda"),
            ("recreate", "bodyObj.recreate"),
            ("cuda_channel", "bodyObj.cuda_channel"),
            ("allow_downgrade", "bodyObj.allow_downgrade"),
        ] {
            assert!(
                setup_fn.contains(&format!("{field}:")) && setup_fn.contains(source),
                "runPythonSetup body must derive `{field}` from `{source}` (not a constant):\n{setup_fn}"
            );
        }

        let handler_marker = "$(\"btnSetupPythonEnv\")?.addEventListener(\"click\"";
        let handler_start = js
            .find(handler_marker)
            .expect("ui/app.js must bind a click handler for #btnSetupPythonEnv");
        let handler_end = js[handler_start..]
            .find("\n  });")
            .map(|i| handler_start + i + "\n  });".len())
            .unwrap_or_else(|| (handler_start + 1500).min(js.len()));
        let handler = &js[handler_start..handler_end];
        assert!(
            handler.contains("runPythonSetup({"),
            "click handler must delegate to runPythonSetup with user-selected options:\n{handler}"
        );
        for (field, control, prop) in [
            ("cuda", "envSetupCuda", ".value"),
            ("recreate", "envSetupRecreate", ".checked"),
            ("cuda_channel", "envSetupCudaChannel", ".value"),
            ("allow_downgrade", "envSetupAllowDowngrade", ".checked"),
        ] {
            assert!(
                handler.contains(&format!("{field}:"))
                    && handler.contains(&format!("$(\"{control}\")"))
                    && handler.contains(prop),
                "click handler must read #${control}{prop} into `{field}`:\n{handler}"
            );
        }

        // MCP schemas expose the same options.
        let defs = motions_workbench::mcp::tool_definitions();
        let find_tool = |name: &str| {
            defs.iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
                .unwrap_or_else(|| panic!("MCP tool {name} missing"))
        };
        let train = find_tool("train_start");
        assert_eq!(
            train["inputSchema"]["properties"]["device"]["enum"],
            json!(["auto", "cpu", "cuda", "mps"])
        );
        let setup = find_tool("environment_setup_python");
        let props = &setup["inputSchema"]["properties"];
        assert_eq!(
            props["cuda_channel"]["enum"],
            json!(["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"])
        );
        assert!(props.get("allow_downgrade").is_some());
        let health = find_tool("server_health");
        assert!(
            health["inputSchema"]["properties"]
                .get("refresh_accelerator")
                .is_some()
        );

        // TUI action registry and CLI previews.
        let actions = crate::tui::actions::all_actions();
        let find_action = |id: crate::tui::actions::ActionId| {
            actions
                .iter()
                .find(|a| a.id == id)
                .unwrap_or_else(|| panic!("missing TUI action {id:?}"))
                .clone()
        };
        let train_spec = find_action(crate::tui::actions::ActionId::TrainStart);
        assert!(train_spec.fields.iter().any(|f| f.key == "device"));
        let setup_spec = find_action(crate::tui::actions::ActionId::SetupPython);
        assert!(setup_spec.fields.iter().any(|f| f.key == "cuda_channel"));
        assert!(setup_spec.fields.iter().any(|f| f.key == "allow_downgrade"));
        let check_spec = find_action(crate::tui::actions::ActionId::AcceleratorCheck);
        let check_vals = crate::tui::actions::default_values(&check_spec);
        let check_cmd = crate::tui::actions::build_cli_command(check_spec.id, &check_vals);
        assert_eq!(check_cmd, "motions setup check");
        assert!(Cli::try_parse_from(split_shell_words(&check_cmd)).is_ok());

        let mut train_vals = crate::tui::actions::default_values(&train_spec);
        train_vals.insert("device".into(), "mps".into());
        let train_cmd = crate::tui::actions::build_cli_command(train_spec.id, &train_vals);
        assert!(train_cmd.contains("--device mps"), "{train_cmd}");
        assert!(
            Cli::try_parse_from(split_shell_words(&train_cmd)).is_ok(),
            "{train_cmd}"
        );

        let mut setup_vals = crate::tui::actions::default_values(&setup_spec);
        setup_vals.insert("cuda".into(), "cuda".into());
        setup_vals.insert("cuda_channel".into(), "cu128".into());
        setup_vals.insert("allow_downgrade".into(), "true".into());
        let setup_cmd = crate::tui::actions::build_cli_command(setup_spec.id, &setup_vals);
        assert!(setup_cmd.contains("--cuda-channel cu128"), "{setup_cmd}");
        assert!(setup_cmd.contains("--allow-downgrade"), "{setup_cmd}");
        assert!(
            Cli::try_parse_from(split_shell_words(&setup_cmd)).is_ok(),
            "{setup_cmd}"
        );

        // CLI clap accepts the same options.
        assert!(Cli::try_parse_from(["motions", "train", "--device", "cuda"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "motions",
                "setup",
                "python",
                "--cuda",
                "cuda",
                "--cuda-channel",
                "cu128",
                "--allow-downgrade",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["motions", "setup", "check"]).is_ok());
    }

    #[test]
    fn sessions_update_storage_flags_parse_and_validate_modes() {
        let cli = Cli::try_parse_from([
            "motions",
            "sessions",
            "update",
            "session_0002",
            "--maintenance",
            "dry_run",
        ])
        .expect("maintenance flag parses");
        match cli.command.expect("command") {
            Command::Sessions {
                command: SessionsCommand::Update {
                    session_id,
                    maintenance,
                    purge,
                    purge_confirm,
                    ..
                },
            } => {
                assert_eq!(session_id, "session_0002");
                assert_eq!(maintenance.as_deref(), Some("dry_run"));
                assert!(purge.is_none() && purge_confirm.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        assert!(
            Cli::try_parse_from([
                "motions",
                "sessions",
                "update",
                "session_0002",
                "--purge",
                "apply",
                "--purge-confirm",
                "session_0002",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "motions",
                "sessions",
                "update",
                "session_0002",
                "--maintenance",
                "dry-run"
            ])
            .is_err(),
            "backend uses underscore mode names"
        );
        assert!(
            Cli::try_parse_from([
                "motions",
                "sessions",
                "update",
                "session_0002",
                "--purge",
                "purge"
            ])
            .is_err()
        );
    }
}
