//! Single shared action registry backing TUI tabs, the `/` command palette,
//! inline forms, confirmation dialogs, and live `CLI:` command previews.

use std::collections::BTreeMap;
use std::path::PathBuf;

use motions_workbench::client::{Client, encode_path_segment};
use motions_workbench::{autostart, mcp_install, path_install, service, updater};
use serde_json::{Map, Value, json};

/// Top-level tabs in the interactive `motions` TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiTab {
    Overview = 0,
    Dataset = 1,
    Review = 2,
    Models = 3,
    Testing = 4,
    Jobs = 5,
    System = 6,
}

impl TuiTab {
    pub const ALL: [TuiTab; 7] = [
        Self::Overview,
        Self::Dataset,
        Self::Review,
        Self::Models,
        Self::Testing,
        Self::Jobs,
        Self::System,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Dataset => "Dataset",
            Self::Review => "Review",
            Self::Models => "Models",
            Self::Testing => "Testing",
            Self::Jobs => "Jobs",
            Self::System => "System",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "overview" => Some(Self::Overview),
            "dataset" => Some(Self::Dataset),
            "review" => Some(Self::Review),
            "models" => Some(Self::Models),
            "testing" => Some(Self::Testing),
            "jobs" => Some(Self::Jobs),
            "system" => Some(Self::System),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum FieldKind {
    Text,
    Bool,
    Enum(&'static [&'static str]),
}

#[derive(Debug, Clone)]
pub struct FieldSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub placeholder: &'static str,
    pub default_value: &'static str,
    pub required: bool,
    pub kind: FieldKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionId {
    // Pipeline & Overview
    RefreshStatus,
    ShowHealth,
    OpenGui,
    OpenBrowser,
    // Dataset
    VideosImport,
    DatasetImport,
    VideosUpdate,
    VideosDelete,
    VideosDotsSummary,
    ExtractDots,
    SplitsAuto,
    SplitsLock,
    RepsPropose,
    RepsInspect,
    // Review / Labels / Rubrics
    LabelAutolabel,
    LabelResolve,
    LabelRelease,
    LabelImportGold,
    LabelCalibrate,
    LabelCalibrationGet,
    LabelDelete,
    RubricSetFault,
    // Models / Runs / Bundle
    ModelDownload,
    ModelRegister,
    ModelUse,
    TrainStart,
    RunPromote,
    RunDelete,
    BundleVerify,
    BundleLoad,
    BundleBench,
    BenchmarkGet,
    // Testing Sandbox
    TestingImport,
    TestingExtract,
    TestingEval,
    TestingDelete,
    // Jobs
    JobCancel,
    // System / Server / MCP / Service / PATH / Settings
    ServerStart,
    ServerStop,
    ServerRestart,
    McpInstall,
    McpUninstall,
    McpConfig,
    ServiceInstall,
    ServiceUninstall,
    PathInstall,
    PathUninstall,
    SettingSet,
    SettingsReset,
    StressTest,
    UpdateCheck,
    UpdateInstall,
    SetupPython,
    Guide,
}

#[derive(Debug, Clone)]
pub struct ActionSpec {
    pub id: ActionId,
    pub title: &'static str,
    pub description: &'static str,
    pub tab: TuiTab,
    pub fields: Vec<FieldSpec>,
    pub destructive: bool,
    pub confirm_summary: Option<&'static str>,
}

fn txt(key: &'static str, label: &'static str, placeholder: &'static str, default_value: &'static str, required: bool) -> FieldSpec {
    FieldSpec { key, label, placeholder, default_value, required, kind: FieldKind::Text }
}

fn flag(key: &'static str, label: &'static str, default_true: bool) -> FieldSpec {
    FieldSpec {
        key,
        label,
        placeholder: "",
        default_value: if default_true { "true" } else { "false" },
        required: false,
        kind: FieldKind::Bool,
    }
}

fn choice(key: &'static str, label: &'static str, options: &'static [&'static str], default_value: &'static str, required: bool) -> FieldSpec {
    FieldSpec {
        key,
        label,
        placeholder: "",
        default_value,
        required,
        kind: FieldKind::Enum(options),
    }
}

/// Returns every action exposed in the TUI and `/` Command Palette.
pub fn all_actions() -> Vec<ActionSpec> {
    vec![
        ActionSpec {
            id: ActionId::RefreshStatus,
            title: "Refresh workspace status",
            description: "Fetch fresh pipeline, dataset, job, and system state from the server.",
            tab: TuiTab::Overview,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ShowHealth,
            title: "Inspect server health",
            description: "Open full /api/health JSON including environment readiness and counts.",
            tab: TuiTab::Overview,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::OpenGui,
            title: "Open motions-lab GUI",
            description: "Launch the desktop app if installed, otherwise open the browser UI.",
            tab: TuiTab::Overview,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::OpenBrowser,
            title: "Open browser UI",
            description: "Open the local web UI in your default browser.",
            tab: TuiTab::Overview,
            fields: vec![choice("view", "View", &["testing", "training", "settings"], "training", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ModelDownload,
            title: "Download seeing model",
            description: "Download and SHA-verify an Apache-2.0 MoveNet pose model from the catalog.",
            tab: TuiTab::Models,
            fields: vec![choice("catalog_id", "Catalog Model", &["movenet_lightning", "movenet_thunder"], "movenet_lightning", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ModelRegister,
            title: "Register local ONNX model",
            description: "Register a local pose model .onnx file with SHA-256 verification.",
            tab: TuiTab::Models,
            fields: vec![
                txt("model_id", "Model ID", "my_pose_model", "", true),
                txt("local_path", "ONNX File Path", "/path/to/model.onnx", "", true),
                txt("name", "Display Name", "Optional display name", "", false),
                choice("skeleton_id", "Skeleton", &["coco17", "halpe26"], "coco17", true),
                txt("licence", "Licence", "Apache-2.0", "Apache-2.0", true),
                flag("commercial_ok", "Commercial OK", false),
                choice("output_format", "Output Format", &["simple_keypoints", "movenet17", "rtmo_coco17"], "movenet17", false),
                txt("input_size", "Input Shape (optional)", "1,192,192,3", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ModelUse,
            title: "Switch active seeing model",
            description: "Select which registered pose model is used for body-dot extraction.",
            tab: TuiTab::Models,
            fields: vec![txt("model_id", "Model ID", "movenet_lightning", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::VideosImport,
            title: "Import video into dataset",
            description: "Add one local video file with person ID, exercise, and licence metadata.",
            tab: TuiTab::Dataset,
            fields: vec![
                txt("path", "Video Path", "/path/to/clip.mp4", "", true),
                txt("person_id", "Person ID", "p01", "", true),
                choice("exercise_id", "Exercise", &["squat", "glute_bridge", "bird_dog"], "squat", true),
                choice("camera_view", "Camera View", &["side", "front", "other"], "side", false),
                txt("dataset", "Dataset Name", "optional", "", false),
                txt("licence", "Licence", "CC-BY-4.0", "", false),
                flag("commercial_ok", "Commercial OK", false),
                flag("is_reference", "Reference Clip", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::DatasetImport,
            title: "Import dataset manifest JSON",
            description: "Bulk-import videos from a local dataset manifest JSON file.",
            tab: TuiTab::Dataset,
            fields: vec![txt("manifest", "Manifest Path", "/path/to/manifest.json", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::VideosUpdate,
            title: "Update video metadata",
            description: "Update person ID, exercise, split, camera view, or licence on a clip.",
            tab: TuiTab::Dataset,
            fields: vec![
                txt("id", "Video ID", "vid_...", "", true),
                txt("person_id", "Person ID (blank=keep)", "", "", false),
                txt("exercise_id", "Exercise ID (blank=keep)", "", "", false),
                choice("split", "Split", &["", "train", "val", "test"], "", false),
                choice("camera_view", "Camera View", &["", "side", "front", "other"], "", false),
                txt("licence", "Licence (blank=keep)", "", "", false),
                flag("is_reference", "Reference Clip", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::VideosDelete,
            title: "Delete training video",
            description: "Remove a training video along with its dot table, labels, and rep cards.",
            tab: TuiTab::Dataset,
            fields: vec![txt("id", "Video ID", "vid_...", "", true)],
            destructive: true,
            confirm_summary: Some("This permanently deletes the video entry, dot table, labels, and rep cards (refused if locked test split)."),
        },
        ActionSpec {
            id: ActionId::VideosDotsSummary,
            title: "Inspect video dots summary",
            description: "Show pose-model provenance, SHA-256, frame count, and confidence stats.",
            tab: TuiTab::Dataset,
            fields: vec![txt("id", "Video ID", "vid_...", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ExtractDots,
            title: "Extract body dots",
            description: "Run the active ONNX seeing model on missing or selected videos.",
            tab: TuiTab::Dataset,
            fields: vec![
                txt("video_ids", "Video IDs (blank=all)", "vid_1,vid_2", "", false),
                flag("skip_existing", "Skip Existing Dot Tables", true),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::SplitsAuto,
            title: "Auto-assign person-level splits",
            description: "Partition unique people across train, val, and test with zero leakage.",
            tab: TuiTab::Dataset,
            fields: vec![
                txt("train_ratio", "Train Ratio (blank=default)", "0.7", "", false),
                txt("val_ratio", "Val Ratio (blank=default)", "0.15", "", false),
                txt("seed", "Seed (blank=default)", "42", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::SplitsLock,
            title: "Lock test split",
            description: "Permanently freeze the test split so people/clips cannot move across it.",
            tab: TuiTab::Dataset,
            fields: vec![],
            destructive: true,
            confirm_summary: Some("Locking the test split is permanent and prevents moving or deleting test clips."),
        },
        ActionSpec {
            id: ActionId::RepsPropose,
            title: "Propose rep task cards",
            description: "Find repetitions and build evidence task cards for labeling.",
            tab: TuiTab::Dataset,
            fields: vec![
                txt("video_id", "Video ID (blank=all)", "", "", false),
                txt("keyframes", "Keyframes (5..=12)", "9", "", false),
                flag("overwrite", "Overwrite Existing Cards", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::RepsInspect,
            title: "Inspect rep task card",
            description: "View task.json and metrics.json for one rep card without taking a lease.",
            tab: TuiTab::Review,
            fields: vec![
                txt("rep_id", "Rep ID", "vid_..._r0", "", true),
                flag("include_metrics", "Include metrics.json", true),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelAutolabel,
            title: "Run batch auto-labeler",
            description: "Score pending rep task cards using a configured vision LLM API key env var.",
            tab: TuiTab::Review,
            fields: vec![
                choice("provider", "Provider", &["openai_compat", "gemini"], "gemini", true),
                txt("model", "Model Name", "gemini-2.5-flash", "gemini-2.5-flash", true),
                txt("api_key_env", "API Key Env Var", "GEMINI_API_KEY", "GEMINI_API_KEY", true),
                txt("base_url", "Base URL (optional)", "", "", false),
                txt("exercise_id", "Exercise Filter (optional)", "", "", false),
                txt("max_tasks", "Max Tasks", "25", "25", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelResolve,
            title: "Resolve disputed label",
            description: "Record an authoritative verdict on a disputed or saved label.",
            tab: TuiTab::Review,
            fields: vec![
                txt("label_id", "Label ID", "lbl_...", "", true),
                choice("overall", "Overall Verdict", &["good", "needs_work"], "good", true),
                choice("status", "Target Status", &["accepted", "gold"], "accepted", true),
                txt("notes", "Notes", "Reviewed in TUI", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelRelease,
            title: "Release active label lease",
            description: "Return a leased rep card back to the labeling queue immediately.",
            tab: TuiTab::Review,
            fields: vec![
                txt("rep_id", "Rep ID", "vid_..._r0", "", true),
                txt("model", "Model (optional)", "", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelImportGold,
            title: "Import expert gold labels",
            description: "Import clinician gold labels from a JSON file for calibration & test gating.",
            tab: TuiTab::Review,
            fields: vec![txt("file", "Gold JSON Path", "/path/to/gold.json", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelCalibrate,
            title: "Calibrate agent labels vs gold",
            description: "Compute per-fault Cohen's kappa and optionally disable unreliable LLM faults.",
            tab: TuiTab::Review,
            fields: vec![
                txt("exercise_id", "Exercise Filter (blank=all)", "", "", false),
                txt("kappa_threshold", "Kappa Threshold", "0.6", "0.6", false),
                txt("min_samples", "Min Samples", "5", "5", false),
                flag("apply", "Apply (disable failing faults)", false),
            ],
            destructive: true,
            confirm_summary: Some("If 'apply' is true, unreliable LLM faults will be disabled in rubrics/*.json (reversible via rubric set-fault)."),
        },
        ActionSpec {
            id: ActionId::LabelCalibrationGet,
            title: "View latest calibration report",
            description: "Inspect the most recent saved Cohen's kappa calibration report.",
            tab: TuiTab::Review,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::LabelDelete,
            title: "Delete saved label",
            description: "Permanently remove one saved label record by ID.",
            tab: TuiTab::Review,
            fields: vec![txt("id", "Label ID", "lbl_...", "", true)],
            destructive: true,
            confirm_summary: Some("This permanently deletes the selected label from project_index.json."),
        },
        ActionSpec {
            id: ActionId::RubricSetFault,
            title: "Toggle rubric fault auto-label",
            description: "Enable or disable auto_label_enabled for one LLM-judged fault in a rubric.",
            tab: TuiTab::Review,
            fields: vec![
                choice("exercise_id", "Exercise", &["squat", "glute_bridge", "bird_dog"], "squat", true),
                txt("fault_id", "Fault ID", "knee_valgus", "", true),
                flag("enabled", "Auto-Label Enabled", true),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::TrainStart,
            title: "Start training & benchmark",
            description: "Train angle rules, supervised TCN, JEPA/MAE, and snapshot an ONNX bundle.",
            tab: TuiTab::Models,
            fields: vec![
                txt("epochs", "Epochs (blank=default)", "12", "", false),
                flag("force_promote", "Force Promote Over Champion", false),
            ],
            destructive: true,
            confirm_summary: Some("Starting training permanently locks the test split once pre-flight checks pass."),
        },
        ActionSpec {
            id: ActionId::RunPromote,
            title: "Promote / roll back run",
            description: "Verify and promote a saved training run snapshot to the live bundle.",
            tab: TuiTab::Models,
            fields: vec![txt("id", "Run ID", "run_0001", "", true)],
            destructive: true,
            confirm_summary: Some("This replaces the active live bundle/ used by Testing with the selected run snapshot."),
        },
        ActionSpec {
            id: ActionId::RunDelete,
            title: "Delete archived training run",
            description: "Delete a non-active archived or superseded training run snapshot.",
            tab: TuiTab::Models,
            fields: vec![txt("id", "Run ID", "run_0001", "", true)],
            destructive: true,
            confirm_summary: Some("This permanently deletes the saved run folder and ONNX snapshot (blocked for active champion)."),
        },
        ActionSpec {
            id: ActionId::BundleVerify,
            title: "Verify ONNX bundle",
            description: "Check manifest, SHA-256 checksums, and ONNX smoke inference.",
            tab: TuiTab::Models,
            fields: vec![txt("dir", "Bundle Dir (blank=default)", "", "", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::BundleLoad,
            title: "Load ONNX bundle into server",
            description: "Load a verified judging bundle into server memory for Testing.",
            tab: TuiTab::Models,
            fields: vec![txt("dir", "Bundle Dir (blank=default)", "", "", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::BundleBench,
            title: "Benchmark bundle latency",
            description: "Run local host CPU latency benchmark on an exported bundle.",
            tab: TuiTab::Models,
            fields: vec![
                txt("dir", "Bundle Dir", "bundle", "bundle", true),
                txt("iters", "Iterations", "50", "50", true),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::BenchmarkGet,
            title: "View latest benchmark report",
            description: "Open the latest 3-way/MAE benchmark report JSON.",
            tab: TuiTab::Models,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::TestingImport,
            title: "Import clip into Testing sandbox",
            description: "Copy a local video into isolated Testing storage (never touches Training).",
            tab: TuiTab::Testing,
            fields: vec![
                txt("path", "Video Path", "/path/to/test.mp4", "", true),
                choice("exercise_id", "Exercise", &["squat", "glute_bridge", "bird_dog"], "squat", true),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::TestingExtract,
            title: "Extract dots for Testing clip",
            description: "Run the active seeing model on one isolated Testing clip.",
            tab: TuiTab::Testing,
            fields: vec![txt("id", "Testing Clip ID", "testvid_...", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::TestingEval,
            title: "Evaluate Testing clip",
            description: "Run ONNX or Angle Rules judging over an extracted Testing clip.",
            tab: TuiTab::Testing,
            fields: vec![
                txt("id", "Testing Clip ID", "testvid_...", "", true),
                choice("engine", "Engine", &["onnx", "baseline"], "baseline", false),
                txt("exercise_id", "Exercise Override (optional)", "", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::TestingDelete,
            title: "Delete Testing clip",
            description: "Delete an isolated Testing clip and its dot table from disk.",
            tab: TuiTab::Testing,
            fields: vec![txt("id", "Testing Clip ID", "testvid_...", "", true)],
            destructive: true,
            confirm_summary: Some("This removes the copied Testing clip and its dot table from the sandbox."),
        },
        ActionSpec {
            id: ActionId::JobCancel,
            title: "Cancel running job",
            description: "Politely cancel a queued or running background job.",
            tab: TuiTab::Jobs,
            fields: vec![txt("id", "Job ID", "job_...", "", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ServerStart,
            title: "Start local server",
            description: "Start (or reuse) the shared local motions-lab engine in the background.",
            tab: TuiTab::System,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ServerRestart,
            title: "Restart local server",
            description: "Gracefully stop and restart the shared local motions-lab engine.",
            tab: TuiTab::System,
            fields: vec![flag("force", "Force stop active jobs", false)],
            destructive: true,
            confirm_summary: Some("Restarting briefly disconnects active HTTP MCP clients and UI tabs."),
        },
        ActionSpec {
            id: ActionId::ServerStop,
            title: "Stop local server",
            description: "Gracefully stop the running local motions-lab engine.",
            tab: TuiTab::System,
            fields: vec![flag("force", "Force stop active jobs", false)],
            destructive: true,
            confirm_summary: Some("Stopping the server ends live Evaluation and HTTP MCP connections."),
        },
        ActionSpec {
            id: ActionId::McpInstall,
            title: "Connect AI agents (MCP install)",
            description: "Safely register motions MCP into detected AI agent configs (.motions.bak backup).",
            tab: TuiTab::System,
            fields: vec![
                choice("transport", "Transport", &["stdio", "http"], "stdio", true),
                txt("clients", "Client IDs (blank=detected)", "antigravity,opencode", "", false),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::McpUninstall,
            title: "Disconnect AI agents (MCP uninstall)",
            description: "Remove motions MCP entries without touching other configured servers.",
            tab: TuiTab::System,
            fields: vec![
                txt("clients", "Client IDs (blank=installed)", "", "", false),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            destructive: true,
            confirm_summary: Some("Removes `motions` entries from selected AI agent MCP configs."),
        },
        ActionSpec {
            id: ActionId::McpConfig,
            title: "View MCP JSON config snippets",
            description: "Show ready-to-paste stdio and Streamable HTTP mcpServers JSON configs.",
            tab: TuiTab::System,
            fields: vec![],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ServiceInstall,
            title: "Enable login auto-start service",
            description: "Install per-user login auto-start (systemd --user / launchd / Startup).",
            tab: TuiTab::System,
            fields: vec![flag("dry_run", "Dry Run (preview only)", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::ServiceUninstall,
            title: "Disable login auto-start service",
            description: "Remove per-user login auto-start service definition.",
            tab: TuiTab::System,
            fields: vec![flag("dry_run", "Dry Run (preview only)", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::PathInstall,
            title: "Register `motions` on PATH",
            description: "Link/copy `motions` into your per-user bin directory and PATH.",
            tab: TuiTab::System,
            fields: vec![flag("dry_run", "Dry Run (preview only)", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::PathUninstall,
            title: "Remove `motions` from PATH",
            description: "Remove the managed `motions` link/copy and PATH block.",
            tab: TuiTab::System,
            fields: vec![flag("dry_run", "Dry Run (preview only)", false)],
            destructive: true,
            confirm_summary: Some("Removes the managed `motions` link/copy from your per-user PATH."),
        },
        ActionSpec {
            id: ActionId::SettingSet,
            title: "Update setting value",
            description: "Change any dotted workbench setting (for example split_seed=7).",
            tab: TuiTab::System,
            fields: vec![
                txt("key", "Setting Key", "bridge.window.duration_ms", "", true),
                txt("value", "Value (JSON or text)", "5000", "", true),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::SettingsReset,
            title: "Reset all settings to defaults",
            description: "Restore every workbench setting back to factory defaults.",
            tab: TuiTab::System,
            fields: vec![],
            destructive: true,
            confirm_summary: Some("This resets all bridge, tracker, split, training, and labeling settings."),
        },
        ActionSpec {
            id: ActionId::StressTest,
            title: "Run Phase 5 stress tests",
            description: "Run local bridge/tracker/bundle edge-case stress tests.",
            tab: TuiTab::System,
            fields: vec![txt("bundle", "Bundle Dir (optional)", "bundle", "", false)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::UpdateCheck,
            title: "Check for software updates",
            description: "Check GitHub Releases for newer verified motions-lab and CLI builds.",
            tab: TuiTab::System,
            fields: vec![flag("force", "Bypass 6h cache", true)],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::UpdateInstall,
            title: "Install software update",
            description: "Download, verify SHA-256 against SHA256SUMS.txt, and install/open update.",
            tab: TuiTab::System,
            fields: vec![
                choice("target", "Target", &["cli", "desktop", "auto"], "cli", true),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::SetupPython,
            title: "Set up Python training env",
            description: "Create/repair training/.venv, install PyTorch (auto CUDA/MPS/CPU), deps, and motions_py.",
            tab: TuiTab::System,
            fields: vec![
                choice("cuda", "Accelerator", &["auto", "cpu", "cuda"], "auto", true),
                flag("recreate", "Recreate venv from scratch", false),
                txt("python_bin", "Python 3.11+ path (optional)", "", "", false),
            ],
            destructive: false,
            confirm_summary: None,
        },
        ActionSpec {
            id: ActionId::Guide,
            title: "Open motions-lab manual / guide",
            description: "Read the built-in overview, quickstart + manifest schema, labeling guide, or troubleshooting.",
            tab: TuiTab::Overview,
            fields: vec![choice(
                "topic",
                "Topic",
                &["overview", "quickstart", "labeling", "troubleshooting", "all"],
                "all",
                true,
            )],
            destructive: false,
            confirm_summary: None,
        },
    ]
}

/// Looks up one action specification by ID.
pub fn get_action(id: ActionId) -> ActionSpec {
    all_actions()
        .into_iter()
        .find(|a| a.id == id)
        .expect("ActionId missing from registry")
}

/// Returns default field values for an action spec.
pub fn default_values(spec: &ActionSpec) -> BTreeMap<String, String> {
    spec.fields
        .iter()
        .map(|f| (f.key.to_string(), f.default_value.to_string()))
        .collect()
}

/// Filters actions by case-insensitive token matching against title, description, tab, and CLI syntax.
pub fn filter_actions(query: &str) -> Vec<ActionSpec> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return all_actions();
    }
    let tokens: Vec<&str> = q.split_whitespace().collect();
    all_actions()
        .into_iter()
        .filter(|a| {
            let cli = build_cli_command(a.id, &default_values(a));
            let haystack = format!(
                "{} {} {} {}",
                a.title,
                a.description,
                a.tab.label(),
                cli
            )
            .to_ascii_lowercase();
            tokens.iter().all(|tok| haystack.contains(tok))
        })
        .collect()
}

fn val<'a>(values: &'a BTreeMap<String, String>, key: &str) -> &'a str {
    values.get(key).map(String::as_str).unwrap_or("").trim()
}

fn is_true(values: &BTreeMap<String, String>, key: &str) -> bool {
    matches!(val(values, key).to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

fn shell_arg(s: &str) -> String {
    if s.is_empty() {
        "\"\"".to_string()
    } else if s.contains(' ') || s.contains('\t') {
        format!("\"{s}\"")
    } else {
        s.to_string()
    }
}

/// Builds the exact runnable one-command `motions ...` CLI equivalent for any action.
pub fn build_cli_command(id: ActionId, values: &BTreeMap<String, String>) -> String {
    let placeholder = |k: &str, fb: &str| {
        let v = val(values, k);
        if v.is_empty() { fb.to_string() } else { shell_arg(v) }
    };
    match id {
        ActionId::RefreshStatus => "motions status --human".to_string(),
        ActionId::ShowHealth => "motions health --human".to_string(),
        ActionId::OpenGui => "motions ui".to_string(),
        ActionId::OpenBrowser => {
            let view = val(values, "view");
            if view.is_empty() {
                "motions ui --browser".to_string()
            } else {
                format!("motions ui --browser --view {view}")
            }
        }
        ActionId::ModelDownload => {
            format!("motions models download {} --wait", placeholder("catalog_id", "movenet_lightning"))
        }
        ActionId::ModelRegister => {
            let mut cmd = format!(
                "motions models register --model-id {} --path {} --skeleton-id {} --licence {}",
                placeholder("model_id", "<model_id>"),
                placeholder("local_path", "<path.onnx>"),
                placeholder("skeleton_id", "coco17"),
                placeholder("licence", "Apache-2.0"),
            );
            if is_true(values, "commercial_ok") {
                cmd.push_str(" --commercial-ok");
            }
            if !val(values, "output_format").is_empty() {
                cmd.push_str(&format!(" --output-format {}", val(values, "output_format")));
            }
            if !val(values, "input_size").is_empty() {
                cmd.push_str(&format!(" --input-size {}", val(values, "input_size")));
            }
            cmd
        }
        ActionId::ModelUse => format!("motions models use {}", placeholder("model_id", "<model_id>")),
        ActionId::VideosImport => {
            let mut cmd = format!(
                "motions videos import --path {} --person-id {} --exercise-id {}",
                placeholder("path", "<video.mp4>"),
                placeholder("person_id", "<person_id>"),
                placeholder("exercise_id", "squat"),
            );
            if !val(values, "camera_view").is_empty() {
                cmd.push_str(&format!(" --camera-view {}", val(values, "camera_view")));
            }
            if !val(values, "dataset").is_empty() {
                cmd.push_str(&format!(" --dataset {}", shell_arg(val(values, "dataset"))));
            }
            if !val(values, "licence").is_empty() {
                cmd.push_str(&format!(" --licence {}", shell_arg(val(values, "licence"))));
            }
            if is_true(values, "commercial_ok") {
                cmd.push_str(" --commercial-ok true");
            }
            if is_true(values, "is_reference") {
                cmd.push_str(" --is-reference");
            }
            cmd
        }
        ActionId::DatasetImport => format!("motions dataset import --manifest {}", placeholder("manifest", "<manifest.json>")),
        ActionId::VideosUpdate => {
            let mut cmd = format!("motions videos update {}", placeholder("id", "<video_id>"));
            for (k, flag_name) in [
                ("person_id", "--person-id"),
                ("exercise_id", "--exercise-id"),
                ("split", "--split"),
                ("camera_view", "--camera-view"),
                ("licence", "--licence"),
            ] {
                if !val(values, k).is_empty() {
                    cmd.push_str(&format!(" {flag_name} {}", shell_arg(val(values, k))));
                }
            }
            cmd
        }
        ActionId::VideosDelete => format!("motions videos delete {}", placeholder("id", "<video_id>")),
        ActionId::VideosDotsSummary => format!("motions videos dots-summary {}", placeholder("id", "<video_id>")),
        ActionId::ExtractDots => {
            let mut cmd = "motions extract".to_string();
            if !val(values, "video_ids").is_empty() {
                cmd.push_str(&format!(" --video-ids {}", val(values, "video_ids")));
            }
            if is_true(values, "skip_existing") {
                cmd.push_str(" --skip-existing");
            }
            cmd.push_str(" --wait");
            cmd
        }
        ActionId::SplitsAuto => {
            let mut cmd = "motions splits auto".to_string();
            for (k, f) in [("train_ratio", "--train-ratio"), ("val_ratio", "--val-ratio"), ("seed", "--seed")] {
                if !val(values, k).is_empty() {
                    cmd.push_str(&format!(" {f} {}", val(values, k)));
                }
            }
            cmd
        }
        ActionId::SplitsLock => "motions splits lock".to_string(),
        ActionId::RepsPropose => {
            let mut cmd = "motions reps propose".to_string();
            if !val(values, "video_id").is_empty() {
                cmd.push_str(&format!(" --video-id {}", val(values, "video_id")));
            }
            if !val(values, "keyframes").is_empty() {
                cmd.push_str(&format!(" --keyframes {}", val(values, "keyframes")));
            }
            if is_true(values, "overwrite") {
                cmd.push_str(" --overwrite");
            }
            cmd.push_str(" --wait");
            cmd
        }
        ActionId::RepsInspect => {
            let mut cmd = format!("motions reps inspect {}", placeholder("rep_id", "<rep_id>"));
            if is_true(values, "include_metrics") {
                cmd.push_str(" --include-metrics");
            }
            cmd
        }
        ActionId::LabelAutolabel => {
            let mut cmd = format!(
                "motions label autolabel --provider {} --model {} --api-key-env {}",
                placeholder("provider", "gemini"),
                placeholder("model", "gemini-2.5-flash"),
                placeholder("api_key_env", "GEMINI_API_KEY"),
            );
            for (k, f) in [("base_url", "--base-url"), ("exercise_id", "--exercise-id"), ("max_tasks", "--max-tasks")] {
                if !val(values, k).is_empty() {
                    cmd.push_str(&format!(" {f} {}", shell_arg(val(values, k))));
                }
            }
            cmd.push_str(" --wait");
            cmd
        }
        ActionId::LabelResolve => {
            let mut cmd = format!(
                "motions label resolve {} --overall {} --status {}",
                placeholder("label_id", "<label_id>"),
                placeholder("overall", "good"),
                placeholder("status", "accepted"),
            );
            if !val(values, "notes").is_empty() {
                cmd.push_str(&format!(" --notes {}", shell_arg(val(values, "notes"))));
            }
            cmd
        }
        ActionId::LabelRelease => {
            let mut cmd = format!("motions label release {}", placeholder("rep_id", "<rep_id>"));
            if !val(values, "model").is_empty() {
                cmd.push_str(&format!(" --model {}", shell_arg(val(values, "model"))));
            }
            cmd
        }
        ActionId::LabelImportGold => format!("motions label import-gold --file {}", placeholder("file", "<gold.json>")),
        ActionId::LabelCalibrate => {
            let mut cmd = "motions label calibrate".to_string();
            for (k, f) in [("exercise_id", "--exercise-id"), ("kappa_threshold", "--kappa-threshold"), ("min_samples", "--min-samples")] {
                if !val(values, k).is_empty() {
                    cmd.push_str(&format!(" {f} {}", val(values, k)));
                }
            }
            if is_true(values, "apply") {
                cmd.push_str(" --apply");
            }
            cmd
        }
        ActionId::LabelCalibrationGet => "motions label calibration".to_string(),
        ActionId::LabelDelete => format!("motions labels delete {}", placeholder("id", "<label_id>")),
        ActionId::RubricSetFault => format!(
            "motions rubrics set-fault {} {} --enabled {}",
            placeholder("exercise_id", "squat"),
            placeholder("fault_id", "<fault_id>"),
            if is_true(values, "enabled") { "true" } else { "false" }
        ),
        ActionId::TrainStart => {
            let mut cmd = "motions train".to_string();
            if !val(values, "epochs").is_empty() {
                cmd.push_str(&format!(" --epochs {}", val(values, "epochs")));
            }
            if is_true(values, "force_promote") {
                cmd.push_str(" --force-promote");
            }
            cmd.push_str(" --wait");
            cmd
        }
        ActionId::RunPromote => format!("motions runs promote {}", placeholder("id", "<run_id>")),
        ActionId::RunDelete => format!("motions runs delete {}", placeholder("id", "<run_id>")),
        ActionId::BundleVerify => {
            if val(values, "dir").is_empty() {
                "motions bundle verify".to_string()
            } else {
                format!("motions bundle verify --dir {}", shell_arg(val(values, "dir")))
            }
        }
        ActionId::BundleLoad => {
            if val(values, "dir").is_empty() {
                "motions bundle load".to_string()
            } else {
                format!("motions bundle load --dir {}", shell_arg(val(values, "dir")))
            }
        }
        ActionId::BundleBench => format!(
            "motions bundle bench --dir {} --iters {}",
            placeholder("dir", "bundle"),
            placeholder("iters", "50")
        ),
        ActionId::BenchmarkGet => "motions benchmark".to_string(),
        ActionId::TestingImport => format!(
            "motions testing import --path {} --exercise-id {}",
            placeholder("path", "<video.mp4>"),
            placeholder("exercise_id", "squat")
        ),
        ActionId::TestingExtract => format!("motions testing extract {} --wait", placeholder("id", "<testvid_id>")),
        ActionId::TestingEval => {
            let mut cmd = format!("motions testing eval {}", placeholder("id", "<testvid_id>"));
            if !val(values, "engine").is_empty() {
                cmd.push_str(&format!(" --engine {}", val(values, "engine")));
            }
            if !val(values, "exercise_id").is_empty() {
                cmd.push_str(&format!(" --exercise-id {}", val(values, "exercise_id")));
            }
            cmd
        }
        ActionId::TestingDelete => format!("motions testing delete {}", placeholder("id", "<testvid_id>")),
        ActionId::JobCancel => format!("motions jobs cancel {}", placeholder("id", "<job_id>")),
        ActionId::ServerStart => "motions server start".to_string(),
        ActionId::ServerRestart => {
            if is_true(values, "force") {
                "motions server restart --force".to_string()
            } else {
                "motions server restart".to_string()
            }
        }
        ActionId::ServerStop => {
            if is_true(values, "force") {
                "motions server stop --force".to_string()
            } else {
                "motions server stop".to_string()
            }
        }
        ActionId::McpInstall => {
            let mut cmd = format!("motions mcp install --transport {}", placeholder("transport", "stdio"));
            if !val(values, "clients").is_empty() {
                cmd.push_str(&format!(" --clients {}", val(values, "clients")));
            }
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::McpUninstall => {
            let mut cmd = "motions mcp uninstall".to_string();
            if !val(values, "clients").is_empty() {
                cmd.push_str(&format!(" --clients {}", val(values, "clients")));
            }
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::McpConfig => "motions mcp config".to_string(),
        ActionId::ServiceInstall => {
            if is_true(values, "dry_run") {
                "motions service install --dry-run".to_string()
            } else {
                "motions service install".to_string()
            }
        }
        ActionId::ServiceUninstall => {
            if is_true(values, "dry_run") {
                "motions service uninstall --dry-run".to_string()
            } else {
                "motions service uninstall".to_string()
            }
        }
        ActionId::PathInstall => {
            if is_true(values, "dry_run") {
                "motions path install --dry-run".to_string()
            } else {
                "motions path install".to_string()
            }
        }
        ActionId::PathUninstall => {
            if is_true(values, "dry_run") {
                "motions path uninstall --dry-run".to_string()
            } else {
                "motions path uninstall".to_string()
            }
        }
        ActionId::SettingSet => {
            let mut cmd = format!(
                "motions settings set {}={}",
                placeholder("key", "<key>"),
                placeholder("value", "<value>")
            );
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::SettingsReset => "motions settings reset".to_string(),
        ActionId::StressTest => {
            if val(values, "bundle").is_empty() {
                "motions stress-test".to_string()
            } else {
                format!("motions stress-test --bundle {}", shell_arg(val(values, "bundle")))
            }
        }
        ActionId::UpdateCheck => {
            if is_true(values, "force") {
                "motions update check --force --human".to_string()
            } else {
                "motions update check --human".to_string()
            }
        }
        ActionId::UpdateInstall => {
            let mut cmd = format!("motions update install --target {}", placeholder("target", "cli"));
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::SetupPython => {
            let mut cmd = format!(
                "motions setup python --cuda {}",
                if val(values, "cuda").is_empty() { "auto" } else { val(values, "cuda") }
            );
            if is_true(values, "recreate") {
                cmd.push_str(" --recreate");
            }
            if !val(values, "python_bin").is_empty() {
                cmd.push_str(&format!(" --python-bin {}", shell_arg(val(values, "python_bin"))));
            }
            cmd.push_str(" --wait");
            cmd
        }
        ActionId::Guide => {
            let topic = if val(values, "topic").is_empty() {
                "all"
            } else {
                val(values, "topic")
            };
            format!("motions guide {topic} --human")
        }
    }
}

/// Outcome returned by executing an action on the background worker thread.
#[derive(Debug, Clone)]
pub struct ActionOutcome {
    pub id: ActionId,
    pub ok: bool,
    pub summary: String,
    pub detail_json: Option<Value>,
    pub viewer_title: Option<String>,
    pub refresh_needed: bool,
    pub switch_tab: Option<TuiTab>,
}

/// Executes one action against the server or local helpers.
pub fn execute_action(
    client: &Client,
    server_url: &str,
    autostart_cfg: &autostart::AutostartConfig,
    id: ActionId,
    values: &BTreeMap<String, String>,
) -> ActionOutcome {
    let ok_msg = |summary: String, detail: Option<Value>, refresh: bool| ActionOutcome {
        id,
        ok: true,
        summary,
        detail_json: detail,
        viewer_title: None,
        refresh_needed: refresh,
        switch_tab: None,
    };
    let ok_view = |title: &'static str, summary: String, detail: Value| ActionOutcome {
        id,
        ok: true,
        summary,
        detail_json: Some(detail),
        viewer_title: Some(title.to_string()),
        refresh_needed: false,
        switch_tab: None,
    };
    let err_msg = |msg: String| ActionOutcome {
        id,
        ok: false,
        summary: msg,
        detail_json: None,
        viewer_title: None,
        refresh_needed: false,
        switch_tab: None,
    };

    match id {
        ActionId::RefreshStatus => ok_msg("Refreshed workspace state.".into(), None, true),
        ActionId::ShowHealth => match client.get("/api/health") {
            Ok(v) => ok_view("Server Health", "Loaded /api/health.".into(), v),
            Err(e) => err_msg(e.to_json()["error"].as_str().unwrap_or("health failed").to_string()),
        },
        ActionId::OpenGui => {
            let desktop = autostart::find_desktop_app();
            if let Some(app) = desktop.as_deref()
                && autostart::launch_desktop_app(app)
            {
                ok_msg("Launched motions-lab desktop app.".into(), None, false)
            } else if crate::open_url_in_browser(server_url) {
                ok_msg(format!("Opened {server_url} in browser."), None, false)
            } else {
                err_msg(format!("Could not launch GUI/browser automatically. Open {server_url}"))
            }
        }
        ActionId::OpenBrowser => {
            let view = val(values, "view");
            let url = if view.is_empty() {
                server_url.to_string()
            } else {
                format!("{}/#{view}", server_url.trim_end_matches('/'))
            };
            if crate::open_url_in_browser(&url) {
                ok_msg(format!("Opened {url} in browser."), None, false)
            } else {
                err_msg(format!("Could not launch browser. Open {url}"))
            }
        }
        ActionId::ModelDownload => {
            let cid = val(values, "catalog_id");
            match client.post("/api/models/download", &json!({ "model_id": cid })) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: format!("Started download job for {cid}."),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ModelRegister => {
            let mid = val(values, "model_id");
            let lp = val(values, "local_path");
            if mid.is_empty() || lp.is_empty() {
                return err_msg("Model ID and ONNX file path are required.".into());
            }
            let name = if val(values, "name").is_empty() { mid } else { val(values, "name") };
            let mut body = json!({
                "model_id": mid,
                "name": name,
                "local_path": lp,
                "skeleton_id": if val(values, "skeleton_id").is_empty() { "coco17" } else { val(values, "skeleton_id") },
                "licence": if val(values, "licence").is_empty() { "Apache-2.0" } else { val(values, "licence") },
                "commercial_ok": is_true(values, "commercial_ok"),
            });
            if !val(values, "output_format").is_empty() {
                body["output_format"] = json!(val(values, "output_format"));
            }
            if !val(values, "input_size").is_empty() {
                let dims: Result<Vec<usize>, _> = val(values, "input_size")
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect();
                match dims {
                    Ok(d) if d.len() == 4 => body["input_size"] = json!(d),
                    _ => return err_msg("Input shape must be 4 comma-separated integers (e.g. 1,192,192,3).".into()),
                }
            }
            match client.post("/api/models/register", &body) {
                Ok(v) => ok_msg(format!("Registered seeing model {mid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ModelUse => {
            let mid = val(values, "model_id");
            match client.put("/api/models/active", &json!({ "model_id": mid })) {
                Ok(v) => ok_msg(format!("Active seeing model set to {mid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::VideosImport => {
            let mut body = json!({
                "path": val(values, "path"),
                "person_id": val(values, "person_id"),
                "exercise_id": val(values, "exercise_id"),
                "is_reference": is_true(values, "is_reference"),
                "commercial_ok": is_true(values, "commercial_ok"),
            });
            for k in ["camera_view", "dataset", "licence"] {
                if !val(values, k).is_empty() {
                    body[k] = json!(val(values, k));
                }
            }
            match client.post("/api/videos/import", &body) {
                Ok(v) => ok_msg(format!("Imported {}.", v["video_id"].as_str().unwrap_or("video")), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::DatasetImport => {
            let manifest = val(values, "manifest");
            match client.post("/api/datasets/import", &json!({ "manifest_path": manifest })) {
                Ok(v) => ok_view("Dataset Import Result", "Imported dataset manifest.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::VideosUpdate => {
            let vid = val(values, "id");
            let mut body = Map::new();
            for k in ["person_id", "exercise_id", "split", "camera_view", "licence"] {
                if !val(values, k).is_empty() {
                    body.insert(k.to_string(), json!(val(values, k)));
                }
            }
            if values.contains_key("is_reference") {
                body.insert("is_reference".to_string(), json!(is_true(values, "is_reference")));
            }
            match client.patch(&format!("/api/videos/{}", encode_path_segment(vid)), &Value::Object(body)) {
                Ok(v) => ok_msg(format!("Updated video {vid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::VideosDelete => {
            let vid = val(values, "id");
            match client.delete(&format!("/api/videos/{}", encode_path_segment(vid))) {
                Ok(v) => ok_msg(format!("Deleted video {vid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::VideosDotsSummary => {
            let vid = val(values, "id");
            match client.get(&format!("/api/videos/{}/dots/summary", encode_path_segment(vid))) {
                Ok(v) => ok_view("Dot Table Summary", format!("Loaded dots summary for {vid}."), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ExtractDots => {
            let mut body = Map::new();
            let ids: Vec<String> = val(values, "video_ids")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !ids.is_empty() {
                body.insert("video_ids".to_string(), json!(ids));
            }
            if is_true(values, "skip_existing") {
                body.insert("skip_existing".to_string(), json!(true));
            }
            match client.post("/api/jobs/extract", &Value::Object(body)) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: "Started body-dot extraction job.".into(),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SplitsAuto => {
            let mut body = Map::new();
            if !val(values, "train_ratio").is_empty() {
                match val(values, "train_ratio").parse::<f32>() {
                    Ok(n) => { body.insert("train_ratio".to_string(), json!(n)); }
                    Err(_) => return err_msg("Invalid train_ratio number.".into()),
                }
            }
            if !val(values, "val_ratio").is_empty() {
                match val(values, "val_ratio").parse::<f32>() {
                    Ok(n) => { body.insert("val_ratio".to_string(), json!(n)); }
                    Err(_) => return err_msg("Invalid val_ratio number.".into()),
                }
            }
            if !val(values, "seed").is_empty() {
                match val(values, "seed").parse::<u64>() {
                    Ok(n) => { body.insert("seed".to_string(), json!(n)); }
                    Err(_) => return err_msg("Invalid seed integer.".into()),
                }
            }
            match client.post("/api/splits/auto", &Value::Object(body)) {
                Ok(v) => ok_msg("Assigned person-level train/val/test splits.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SplitsLock => match client.post("/api/splits/lock", &json!({})) {
            Ok(v) => ok_msg("Locked test split.".into(), Some(v), true),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::RepsPropose => {
            let mut body = Map::new();
            if !val(values, "video_id").is_empty() {
                body.insert("video_id".to_string(), json!(val(values, "video_id")));
            }
            if !val(values, "keyframes").is_empty() {
                match val(values, "keyframes").parse::<usize>() {
                    Ok(n) => { body.insert("keyframes".to_string(), json!(n)); }
                    Err(_) => return err_msg("Keyframes must be an integer between 5 and 12.".into()),
                }
            }
            body.insert("overwrite".to_string(), json!(is_true(values, "overwrite")));
            match client.post("/api/jobs/reps", &Value::Object(body)) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: "Started rep task-card job.".into(),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RepsInspect => {
            let rid = val(values, "rep_id");
            let task = match client.get(&format!("/api/label-tasks/{}/files/task.json", encode_path_segment(rid))) {
                Ok(v) => v,
                Err(e) => return err_msg(err_text(&e)),
            };
            let mut obj = json!({ "rep_id": rid, "task": task });
            if is_true(values, "include_metrics")
                && let Ok(m) = client.get(&format!("/api/label-tasks/{}/files/metrics.json", encode_path_segment(rid)))
            {
                obj["metrics"] = m;
            }
            ok_view("Rep Card Inspection", format!("Loaded card {rid}."), obj)
        }
        ActionId::LabelAutolabel => {
            let mut body = json!({
                "provider": val(values, "provider"),
                "model": val(values, "model"),
                "api_key_env": val(values, "api_key_env"),
            });
            for k in ["base_url", "exercise_id"] {
                if !val(values, k).is_empty() {
                    body[k] = json!(val(values, k));
                }
            }
            if !val(values, "max_tasks").is_empty()
                && let Ok(n) = val(values, "max_tasks").parse::<usize>()
            {
                body["max_tasks"] = json!(n);
            }
            match client.post("/api/jobs/autolabel", &body) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: "Started batch auto-labeler job.".into(),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelResolve => {
            let lid = val(values, "label_id");
            let mut body = json!({
                "overall": val(values, "overall"),
                "status": val(values, "status"),
            });
            if !val(values, "notes").is_empty() {
                body["notes"] = json!(val(values, "notes"));
            }
            match client.post(&format!("/api/labels/{}/resolve", encode_path_segment(lid)), &body) {
                Ok(v) => ok_msg(format!("Resolved label {lid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelRelease => {
            let rid = val(values, "rep_id");
            let mut body = Map::new();
            if !val(values, "model").is_empty() {
                body.insert("model".to_string(), json!(val(values, "model")));
            }
            match client.post(&format!("/api/label-tasks/{}/release", encode_path_segment(rid)), &Value::Object(body)) {
                Ok(v) => ok_msg(format!("Released lease on {rid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelImportGold => match client.post("/api/labels/gold/import", &json!({ "path": val(values, "file") })) {
            Ok(v) => ok_msg(format!("Imported {} gold labels.", v["imported"].as_u64().unwrap_or(0)), Some(v), true),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::LabelCalibrate => {
            let mut body = json!({ "apply": is_true(values, "apply") });
            if !val(values, "exercise_id").is_empty() {
                body["exercise_id"] = json!(val(values, "exercise_id"));
            }
            if !val(values, "kappa_threshold").is_empty()
                && let Ok(n) = val(values, "kappa_threshold").parse::<f32>()
            {
                body["kappa_threshold"] = json!(n);
            }
            if !val(values, "min_samples").is_empty()
                && let Ok(n) = val(values, "min_samples").parse::<usize>()
            {
                body["min_samples"] = json!(n);
            }
            match client.post("/api/label-tasks/calibrate", &body) {
                Ok(v) => ok_view("Calibration Report", "Computed calibration against gold labels.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelCalibrationGet => match client.get("/api/label-tasks/calibration") {
            Ok(v) => ok_view("Calibration Report", "Loaded latest calibration report.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::LabelDelete => {
            let lid = val(values, "id");
            match client.delete(&format!("/api/labels/{}", encode_path_segment(lid))) {
                Ok(v) => ok_msg(format!("Deleted label {lid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RubricSetFault => {
            let ex = val(values, "exercise_id");
            let fault = val(values, "fault_id");
            let enabled = is_true(values, "enabled");
            match client.patch(
                &format!("/api/rubrics/{}/faults/{}", encode_path_segment(ex), encode_path_segment(fault)),
                &json!({ "auto_label_enabled": enabled }),
            ) {
                Ok(v) => ok_msg(format!("Set {ex}/{fault} auto_label_enabled={enabled}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::TrainStart => {
            let mut body = Map::new();
            if !val(values, "epochs").is_empty() {
                match val(values, "epochs").parse::<u32>() {
                    Ok(n) => { body.insert("epochs".to_string(), json!(n)); }
                    Err(_) => return err_msg("Epochs must be a positive integer.".into()),
                }
            }
            if is_true(values, "force_promote") {
                body.insert("force_promote".to_string(), json!(true));
            }
            match client.post("/api/jobs/train", &Value::Object(body)) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: "Started training & benchmark job.".into(),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RunPromote => {
            let rid = val(values, "id");
            match client.post(&format!("/api/runs/{}/promote", encode_path_segment(rid)), &json!({})) {
                Ok(v) => ok_msg(format!("Promoted run {rid} to live bundle."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RunDelete => {
            let rid = val(values, "id");
            match client.delete(&format!("/api/runs/{}", encode_path_segment(rid))) {
                Ok(v) => ok_msg(format!("Deleted archived run {rid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::BundleVerify => {
            let query: Vec<(&str, &str)> = if val(values, "dir").is_empty() {
                vec![]
            } else {
                vec![("dir", val(values, "dir"))]
            };
            match client.get_with_query("/api/bundle/verify", &query) {
                Ok(v) => ok_view("Bundle Verification", "Verified ONNX bundle.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::BundleLoad => {
            let body = if val(values, "dir").is_empty() {
                json!({})
            } else {
                json!({ "dir": val(values, "dir") })
            };
            match client.post("/api/bundle/load", &body) {
                Ok(v) => ok_msg("Loaded ONNX bundle into server.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::BundleBench => {
            let dir = PathBuf::from(if val(values, "dir").is_empty() { "bundle" } else { val(values, "dir") });
            let iters = val(values, "iters").parse::<usize>().unwrap_or(50);
            match motions_inference::benchmark_bundle(&dir, iters) {
                Ok(rep) => ok_view(
                    "Bundle Latency Benchmark",
                    format!("Benchmarked {} ({iters} iters).", dir.display()),
                    serde_json::to_value(rep).unwrap_or(Value::Null),
                ),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::BenchmarkGet => match client.get("/api/benchmark") {
            Ok(v) => ok_view("Benchmark Report", "Loaded latest benchmark report.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::TestingImport => {
            let ex = if val(values, "exercise_id").is_empty() { "squat" } else { val(values, "exercise_id") };
            match client.post("/api/testing/videos/import", &json!({ "path": val(values, "path"), "exercise_id": ex })) {
                Ok(v) => ok_msg(format!("Added Testing clip {}.", v["video_id"].as_str().unwrap_or("")), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::TestingExtract => {
            let vid = val(values, "id");
            match client.post(&format!("/api/testing/videos/{}/extract", encode_path_segment(vid)), &json!({})) {
                Ok(v) => ActionOutcome {
                    id,
                    ok: true,
                    summary: format!("Started dot extraction for Testing clip {vid}."),
                    detail_json: Some(v),
                    viewer_title: None,
                    refresh_needed: true,
                    switch_tab: Some(TuiTab::Jobs),
                },
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::TestingEval => {
            let vid = val(values, "id");
            let mut body = Map::new();
            if !val(values, "engine").is_empty() {
                body.insert("engine".to_string(), json!(val(values, "engine")));
            }
            if !val(values, "exercise_id").is_empty() {
                body.insert("exercise_id".to_string(), json!(val(values, "exercise_id")));
            }
            match client.post(&format!("/api/testing/videos/{}/evaluate", encode_path_segment(vid)), &Value::Object(body)) {
                Ok(v) => ok_msg(
                    format!("Evaluated {vid} ({} reps).", v["rep_count"].as_u64().unwrap_or(0)),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::TestingDelete => {
            let vid = val(values, "id");
            match client.delete(&format!("/api/testing/videos/{}", encode_path_segment(vid))) {
                Ok(v) => ok_msg(format!("Deleted Testing clip {vid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::JobCancel => {
            let jid = val(values, "id");
            match client.post(&format!("/api/jobs/{}/cancel", encode_path_segment(jid)), &json!({})) {
                Ok(v) => ok_msg(format!("Cancel requested for {jid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ServerStart => match autostart::ensure_default_server_running(8765, autostart_cfg) {
            Ok((url, started)) => ok_msg(
                if started { format!("Started server at {url}.") } else { format!("Server already running at {url}.") },
                None,
                true,
            ),
            Err(e) => err_msg(e),
        },
        ActionId::ServerStop => {
            match client.post("/api/shutdown", &json!({ "force": is_true(values, "force") })) {
                Ok(v) => ok_msg("Requested server shutdown.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ServerRestart => {
            if autostart::is_workbench_healthy(server_url)
                && let Err(e) = client.post("/api/shutdown", &json!({ "force": is_true(values, "force") }))
            {
                return err_msg(err_text(&e));
            }
            for _ in 0..40 {
                if !autostart::is_workbench_healthy(server_url) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(75));
            }
            match autostart::ensure_default_server_running(8765, autostart_cfg) {
                Ok((url, _)) => ok_msg(format!("Restarted server at {url}."), None, true),
                Err(e) => err_msg(e),
            }
        }
        ActionId::McpInstall => {
            let env = mcp_install::PlatformEnv::current();
            let tr = mcp_install::McpTransport::parse(val(values, "transport")).unwrap_or(mcp_install::McpTransport::Stdio);
            let list: Vec<String> = val(values, "clients").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            let selected = match mcp_install::select_target_clients(&env, &list, false, false) {
                Ok(s) => s,
                Err(e) => return err_msg(e.to_string()),
            };
            let target = mcp_install::InstallTarget {
                motions_bin: mcp_install::resolve_motions_binary(),
                server_url: server_url.to_string(),
                transport: tr,
                cli_available: true,
            };
            let dry = is_true(values, "dry_run");
            let results: Vec<_> = selected.iter().map(|&c| mcp_install::install_for_client(&env, c, &target, dry)).collect();
            ok_view("MCP Install Result", format!("Processed {} AI agent config(s).", results.len()), json!(results))
        }
        ActionId::McpUninstall => {
            let env = mcp_install::PlatformEnv::current();
            let list: Vec<String> = val(values, "clients").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            let selected = match mcp_install::select_target_clients(&env, &list, false, true) {
                Ok(s) => s,
                Err(e) => return err_msg(e.to_string()),
            };
            let dry = is_true(values, "dry_run");
            let results: Vec<_> = selected.iter().map(|&c| mcp_install::uninstall_for_client(&env, c, dry)).collect();
            ok_view("MCP Uninstall Result", format!("Processed {} AI agent config(s).", results.len()), json!(results))
        }
        ActionId::McpConfig => {
            let (_, val) = crate::build_mcp_config_json(server_url);
            ok_view("MCP Config Snippets", "Generated stdio & HTTP MCP configs.".into(), val)
        }
        ActionId::ServiceInstall => {
            let env = mcp_install::PlatformEnv::current();
            let opts = service::ServiceOptions {
                dry_run: is_true(values, "dry_run"),
                apply_os_commands: true,
                ..service::ServiceOptions::default()
            };
            match service::install_service(&env, &opts) {
                Ok(res) => ok_view("Login Auto-Start Installed", "Updated login auto-start service.".into(), serde_json::to_value(res).unwrap_or(Value::Null)),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::ServiceUninstall => {
            let env = mcp_install::PlatformEnv::current();
            match service::uninstall_service(&env, &service::ServiceOptions { dry_run: is_true(values, "dry_run"), ..service::ServiceOptions::default() }) {
                Ok(res) => ok_view("Login Auto-Start Removed", "Removed login auto-start service.".into(), serde_json::to_value(res).unwrap_or(Value::Null)),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::PathInstall => {
            let env = path_install::PathEnv::current();
            let opts = path_install::PathOptions {
                force: true,
                dry_run: is_true(values, "dry_run"),
                apply_os_commands: true,
                ..path_install::PathOptions::default()
            };
            match path_install::install_to_path(&env, &opts) {
                Ok(res) => ok_view("PATH Registration", "Updated `motions` PATH registration.".into(), serde_json::to_value(res).unwrap_or(Value::Null)),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::PathUninstall => {
            let env = path_install::PathEnv::current();
            match path_install::uninstall_from_path(&env, is_true(values, "dry_run"), true) {
                Ok(res) => ok_view("PATH Removed", "Removed `motions` PATH registration.".into(), serde_json::to_value(res).unwrap_or(Value::Null)),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::SettingSet => {
            let key = val(values, "key");
            let raw_val = val(values, "value");
            let parsed_val = serde_json::from_str::<Value>(raw_val).unwrap_or_else(|_| Value::String(raw_val.to_string()));
            let mut current = match client.get("/api/settings") {
                Ok(v) => v.get("settings").cloned().unwrap_or(Value::Null),
                Err(e) => return err_msg(err_text(&e)),
            };
            if let Err(e) = crate::set_dotted_key(&mut current, key, parsed_val) {
                return err_msg(e.to_string());
            }
            let query: &[(&str, &str)] = if is_true(values, "dry_run") { &[("dry_run", "true")] } else { &[] };
            match client.put_with_query("/api/settings", query, &current) {
                Ok(v) => ok_msg(format!("Updated setting {key}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SettingsReset => match client.post("/api/settings/reset", &json!({})) {
            Ok(v) => ok_msg("Reset settings to defaults.".into(), Some(v), true),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::StressTest => {
            let bundle = if val(values, "bundle").is_empty() {
                None
            } else {
                Some(PathBuf::from(val(values, "bundle")))
            };
            match motions_inference::run_stress_suite(bundle.as_deref()) {
                Ok(rep) => ok_view(
                    "Phase 5 Stress Tests",
                    if rep.all_passed { "All stress tests passed.".into() } else { "One or more stress tests failed.".into() },
                    serde_json::to_value(rep).unwrap_or(Value::Null),
                ),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::UpdateCheck => {
            let dir = autostart::default_user_data_dir();
            let st = updater::check_for_updates(&dir, is_true(values, "force"));
            let summary = if st.update_available {
                format!("Update available: {}", st.latest_tag.as_deref().unwrap_or("newer version"))
            } else if let Some(ref e) = st.error {
                format!("Update check failed: {e}")
            } else {
                "You are up to date.".to_string()
            };
            ok_view("Software Updates", summary, serde_json::to_value(st).unwrap_or(Value::Null))
        }
        ActionId::UpdateInstall => {
            let dir = autostart::default_user_data_dir();
            let opts = updater::ApplyUpdateOptions {
                target: if val(values, "target").is_empty() { "cli".into() } else { val(values, "target").into() },
                dry_run: is_true(values, "dry_run"),
                launch_installer: true,
                ..updater::ApplyUpdateOptions::default()
            };
            match updater::apply_update(&dir, &opts, |_, _| {}, || false) {
                Ok(res) => ok_view(
                    "Update Install Result",
                    res.next_step.clone(),
                    serde_json::to_value(res).unwrap_or(Value::Null),
                ),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::SetupPython => {
            let mut body = serde_json::Map::new();
            let cuda = if val(values, "cuda").is_empty() { "auto" } else { val(values, "cuda") };
            body.insert("cuda".to_string(), json!(cuda));
            body.insert("recreate".to_string(), json!(is_true(values, "recreate")));
            if !val(values, "python_bin").is_empty() {
                body.insert("python_bin".to_string(), json!(val(values, "python_bin")));
            }
            match client.post("/api/environment/setup-python", &Value::Object(body)) {
                Ok(v) => ok_msg(
                    format!(
                        "Started Python setup job {}.",
                        v.get("job_id").and_then(Value::as_str).unwrap_or("-")
                    ),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::Guide => {
            let topic = if val(values, "topic").is_empty() {
                "all"
            } else {
                val(values, "topic")
            };
            match crate::guide::render_guide_markdown(topic) {
                Ok(md) => ok_view(
                    "motions-lab Guide",
                    format!("Opened guide topic '{topic}'."),
                    Value::String(md),
                ),
                Err(e) => err_msg(e),
            }
        }
    }
}

fn err_text(e: &motions_workbench::client::ClientError) -> String {
    e.to_json()
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("request failed")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_action_builds_non_empty_cli_command_and_filters_cleanly() {
        let all = all_actions();
        assert!(all.len() >= 40, "expected broad registry coverage");
        for spec in &all {
            let cmd = build_cli_command(spec.id, &default_values(spec));
            assert!(cmd.starts_with("motions "), "action {:?} built bad command: {cmd}", spec.id);
        }
        assert!(filter_actions("extract").iter().any(|a| a.id == ActionId::ExtractDots));
        assert!(filter_actions("mcp").iter().any(|a| a.id == ActionId::McpInstall));
        assert!(filter_actions("testing").iter().any(|a| a.id == ActionId::TestingEval));
        assert!(filter_actions("promote").iter().any(|a| a.id == ActionId::RunPromote));
        assert!(filter_actions("bench").iter().any(|a| a.id == ActionId::BundleBench));
    }
}
