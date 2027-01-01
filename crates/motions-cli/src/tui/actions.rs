//! Single shared action registry backing the TUI navigation, `/` Command Palette,
//! inline/dynamic forms, confirmation dialogs, and live `CLI:` command previews.

use std::collections::BTreeMap;
use std::path::PathBuf;

use motions_workbench::client::{Client, ClientError, encode_path_segment};
use motions_workbench::{autostart, mcp_install, path_install, service, updater};
use serde_json::{Map, Value, json};

// ---------------------------------------------------------------------------
// Navigation model (mirrors Desktop: Training Overview + 8 steps, Testing,
// Settings 5 categories, plus TUI-native Activity/Jobs screen)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiTab {
    Training = 0,
    Testing = 1,
    Settings = 2,
    Activity = 3,
}

impl TuiTab {
    pub const ALL: [TuiTab; 4] = [
        Self::Training,
        Self::Testing,
        Self::Settings,
        Self::Activity,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Training => "Training",
            Self::Testing => "Testing",
            Self::Settings => "Settings",
            Self::Activity => "Activity",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "training" | "overview" | "train" => Some(Self::Training),
            "testing" | "test" => Some(Self::Testing),
            "settings" | "system" => Some(Self::Settings),
            "jobs" | "activity" => Some(Self::Activity),
            _ => None,
        }
    }
}

/// Training sub-views matching Desktop's `Overview` + 8 numbered steps (`ADR-029`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainView {
    Overview,
    Step(u8),
}

impl TrainView {
    pub const ORDER: [TrainView; 9] = [
        Self::Overview,
        Self::Step(1),
        Self::Step(2),
        Self::Step(3),
        Self::Step(4),
        Self::Step(5),
        Self::Step(6),
        Self::Step(7),
        Self::Step(8),
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Overview => 0,
            Self::Step(n) => n.clamp(1, 8) as usize,
        }
    }

    pub fn step_number(self) -> u8 {
        match self {
            Self::Overview => 0,
            Self::Step(n) => n.clamp(1, 8),
        }
    }

    pub fn step_id(self) -> Option<&'static str> {
        match self.step_number() {
            0 => None,
            1 => Some("seeing_model"),
            2 => Some("videos"),
            3 => Some("dots"),
            4 => Some("splits"),
            5 => Some("reps"),
            6 => Some("labels"),
            7 => Some("trained"),
            _ => Some("bundle"),
        }
    }

    pub fn title(self) -> &'static str {
        match self.step_number() {
            0 => "Overview",
            1 => "Seeing Model",
            2 => "Videos",
            3 => "Body Dots",
            4 => "Person Splits",
            5 => "Rep Cards",
            6 => "Rep Labels",
            7 => "Train & Compare",
            _ => "Load Bundle",
        }
    }

    pub fn short_label(self) -> String {
        match self.step_number() {
            0 => "Overview".to_string(),
            n => format!("{n}. {}", self.title()),
        }
    }

    pub fn browser_hash(self) -> String {
        match self.step_id() {
            None => "#training".to_string(),
            Some(id) => format!("#training/{id}"),
        }
    }

    pub fn from_step_id(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase().replace('_', "-");
        match s.as_str() {
            "overview" => Some(Self::Overview),
            "seeing-model" | "seeing" | "step1" | "step-1" => Some(Self::Step(1)),
            "videos" | "video" | "step2" | "step-2" => Some(Self::Step(2)),
            "dots" | "body-dots" | "step3" | "step-3" => Some(Self::Step(3)),
            "splits" | "split" | "person-splits" | "step4" | "step-4" => Some(Self::Step(4)),
            "reps" | "rep-cards" | "rep-card" | "step5" | "step-5" => Some(Self::Step(5)),
            "labels" | "label" | "labeling" | "rep-labels" | "review" | "step6" | "step-6" => {
                Some(Self::Step(6))
            }
            "trained" | "train" | "train-compare" | "models" | "step7" | "step-7" => {
                Some(Self::Step(7))
            }
            "bundle" | "load-bundle" | "step8" | "step-8" => Some(Self::Step(8)),
            _ => None,
        }
    }
}

/// Settings categories matching Desktop's exact 5 tabs (`ui/index.html`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsView {
    AiAgents = 0,
    SeeingModels = 1,
    Bundle = 2,
    Detection = 3,
    Training = 4,
}

impl SettingsView {
    pub const ALL: [SettingsView; 5] = [
        Self::AiAgents,
        Self::SeeingModels,
        Self::Bundle,
        Self::Detection,
        Self::Training,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AiAgents => "AI Agents & System",
            Self::SeeingModels => "Seeing Models",
            Self::Bundle => "Trained Bundle",
            Self::Detection => "Detection & Safety",
            Self::Training => "Training & Labeling",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::AiAgents => "AI & System",
            Self::SeeingModels => "Seeing Models",
            Self::Bundle => "Trained Bundle",
            Self::Detection => "Detection",
            Self::Training => "Train & Label",
        }
    }

    pub fn pref_id(self) -> &'static str {
        match self {
            Self::AiAgents => "pref-env",
            Self::SeeingModels => "pref-models",
            Self::Bundle => "pref-bundle",
            Self::Detection => "pref-bridge",
            Self::Training => "pref-tracker",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "ai-agents" | "ai" | "system" | "mcp" | "agents" | "pref-env" => Some(Self::AiAgents),
            "seeing-models" | "seeing-model" | "models" | "pref-models" => Some(Self::SeeingModels),
            "trained-bundle" | "bundle" | "pref-bundle" => Some(Self::Bundle),
            "detection" | "safety" | "bridge" | "detection-safety" | "pref-bridge" => {
                Some(Self::Detection)
            }
            "training-labeling" | "training-defaults" | "tracker" | "labeling-defaults"
            | "pref-tracker" => Some(Self::Training),
            _ => None,
        }
    }
}

/// Full current screen selection inside the TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiRoute {
    Train(TrainView),
    Testing,
    Settings(SettingsView),
    Activity,
}

impl TuiRoute {
    pub fn main_tab(self) -> TuiTab {
        match self {
            Self::Train(_) => TuiTab::Training,
            Self::Testing => TuiTab::Testing,
            Self::Settings(_) => TuiTab::Settings,
            Self::Activity => TuiTab::Activity,
        }
    }

    pub fn title(self) -> String {
        match self {
            Self::Train(TrainView::Overview) => "Training › Overview".to_string(),
            Self::Train(v) => format!("Training › Step {} of 8 · {}", v.step_number(), v.title()),
            Self::Testing => "Testing".to_string(),
            Self::Settings(sv) => format!("Settings › {}", sv.label()),
            Self::Activity => "Activity · Background Jobs & Agent Log".to_string(),
        }
    }

    pub fn browser_url(self, server_url: &str) -> String {
        let base = server_url.trim_end_matches('/');
        match self {
            Self::Train(v) => format!("{base}/{}", v.browser_hash()),
            Self::Testing => format!("{base}/#testing"),
            Self::Settings(_) => format!("{base}/#settings"),
            Self::Activity => format!("{base}/#training"),
        }
    }

    /// Accepts both new Desktop-aligned names and legacy TUI `--tab` names.
    pub fn from_name(raw: &str) -> Option<Self> {
        let n = raw.trim().to_ascii_lowercase().replace('_', "-");
        match n.as_str() {
            "training" | "overview" => return Some(Self::Train(TrainView::Overview)),
            "testing" | "test" => return Some(Self::Testing),
            "settings" => return Some(Self::Settings(SettingsView::AiAgents)),
            "jobs" | "activity" | "logs" => return Some(Self::Activity),
            // Legacy TUI tab aliases:
            "dataset" => return Some(Self::Train(TrainView::Step(2))),
            "review" => return Some(Self::Train(TrainView::Step(6))),
            "models" => return Some(Self::Train(TrainView::Step(7))),
            "system" => return Some(Self::Settings(SettingsView::AiAgents)),
            _ => {}
        }
        if let Some(tv) = TrainView::from_step_id(&n) {
            return Some(Self::Train(tv));
        }
        if let Some(sv) = SettingsView::from_name(&n) {
            return Some(Self::Settings(sv));
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Forms & Action specs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum FieldKind {
    Text,
    Bool,
    Enum(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct FieldSpec {
    pub key: String,
    pub label: String,
    pub placeholder: String,
    pub default_value: String,
    pub required: bool,
    pub read_only: bool,
    pub kind: FieldKind,
}

fn txt(
    key: &str,
    label: &str,
    placeholder: &str,
    default_value: &str,
    required: bool,
) -> FieldSpec {
    FieldSpec {
        key: key.to_string(),
        label: label.to_string(),
        placeholder: placeholder.to_string(),
        default_value: default_value.to_string(),
        required,
        read_only: false,
        kind: FieldKind::Text,
    }
}

fn flag(key: &str, label: &str, default_true: bool) -> FieldSpec {
    FieldSpec {
        key: key.to_string(),
        label: label.to_string(),
        placeholder: String::new(),
        default_value: if default_true { "true" } else { "false" }.to_string(),
        required: false,
        read_only: false,
        kind: FieldKind::Bool,
    }
}

fn choice(
    key: &str,
    label: &str,
    options: &[&str],
    default_value: &str,
    required: bool,
) -> FieldSpec {
    choice_vec(
        key,
        label,
        options.iter().map(|s| (*s).to_string()).collect(),
        default_value,
        required,
    )
}

fn choice_vec(
    key: &str,
    label: &str,
    options: Vec<String>,
    default_value: &str,
    required: bool,
) -> FieldSpec {
    FieldSpec {
        key: key.to_string(),
        label: label.to_string(),
        placeholder: String::new(),
        default_value: default_value.to_string(),
        required,
        read_only: false,
        kind: FieldKind::Enum(options),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActionId {
    // Global / Overview / Agent
    RefreshStatus,
    ShowHealth,
    ProjectIndex,
    OpenGui,
    OpenBrowser,
    AskAgent,
    AgentLog,
    // Training sessions & experiment lines (ADR-038 v2)
    SessionsList,
    SessionsGet,
    SessionsOpen,
    SessionCreate,
    SessionContext,
    SessionUpdate,
    LinesList,
    LinesGet,
    LineCreate,
    LineContext,
    LineUpdate,
    LineDelete,
    // Seeing models (Step 1 / Settings Seeing Models)
    ModelDownload,
    ModelRegister,
    ModelUse,
    Shootout,
    // Videos (Step 2)
    VideosImport,
    DatasetImport,
    VideosUpdate,
    VideosDelete,
    // Body dots (Step 3)
    VideosDotsSummary,
    ExtractDots,
    DotsImport,
    // Splits (Step 4)
    SplitsAuto,
    SplitsLock,
    // Rep cards (Step 5)
    RepsPropose,
    RepsList,
    RepsInspect,
    RepsFile,
    SignalsCompute,
    // Labels & rubrics (Step 6)
    LabelNext,
    LabelSubmit,
    LabelCreate,
    LabelsTag,
    LabelResolve,
    LabelRelease,
    LabelAutolabel,
    LabelImportGold,
    LabelCalibrate,
    LabelCalibrationGet,
    LabelDelete,
    RubricGet,
    RubricList,
    RubricSetFault,
    ExerciseList,
    ExerciseGet,
    ExerciseSave,
    // Train & Compare (Step 7)
    MethodsList,
    MethodsSave,
    TrainStart,
    RunsCombine,
    RunsList,
    RunGet,
    RunEvaluate,
    RunPromote,
    RunDelete,
    BenchmarkGet,
    // Bundle (Step 8 / Settings Bundle)
    BundleVerify,
    BundleLoad,
    BundleBench,
    // Testing sandbox
    TestingImport,
    TestingExtract,
    TestingEval,
    TestingDelete,
    // Jobs & Activity
    JobCancel,
    JobGet,
    // System / Server / MCP / Service / PATH / Settings
    ServerStart,
    ServerStop,
    ServerRestart,
    McpStatus,
    McpInstall,
    McpUninstall,
    McpConfig,
    ServiceStatus,
    ServiceInstall,
    ServiceUninstall,
    PathStatus,
    PathInstall,
    PathUninstall,
    SettingSet,
    SettingsSchema,
    SettingsReset,
    StressTest,
    UpdateStatus,
    UpdateCheck,
    UpdatePrefs,
    UpdateInstall,
    SetupPython,
    AcceleratorCheck,
    Guide,
}

impl ActionId {
    pub const ALL: &'static [ActionId] = &[
        Self::RefreshStatus,
        Self::ShowHealth,
        Self::ProjectIndex,
        Self::OpenGui,
        Self::OpenBrowser,
        Self::AskAgent,
        Self::AgentLog,
        Self::SessionsList,
        Self::SessionsGet,
        Self::SessionsOpen,
        Self::SessionCreate,
        Self::SessionContext,
        Self::SessionUpdate,
        Self::LinesList,
        Self::LinesGet,
        Self::LineCreate,
        Self::LineContext,
        Self::LineUpdate,
        Self::LineDelete,
        Self::ModelDownload,
        Self::ModelRegister,
        Self::ModelUse,
        Self::Shootout,
        Self::VideosImport,
        Self::DatasetImport,
        Self::VideosUpdate,
        Self::VideosDelete,
        Self::VideosDotsSummary,
        Self::ExtractDots,
        Self::DotsImport,
        Self::SplitsAuto,
        Self::SplitsLock,
        Self::RepsPropose,
        Self::RepsList,
        Self::RepsInspect,
        Self::RepsFile,
        Self::SignalsCompute,
        Self::LabelNext,
        Self::LabelSubmit,
        Self::LabelCreate,
        Self::LabelsTag,
        Self::LabelResolve,
        Self::LabelRelease,
        Self::LabelAutolabel,
        Self::LabelImportGold,
        Self::LabelCalibrate,
        Self::LabelCalibrationGet,
        Self::LabelDelete,
        Self::RubricGet,
        Self::RubricList,
        Self::RubricSetFault,
        Self::ExerciseList,
        Self::ExerciseGet,
        Self::ExerciseSave,
        Self::MethodsList,
        Self::MethodsSave,
        Self::TrainStart,
        Self::RunsCombine,
        Self::RunsList,
        Self::RunGet,
        Self::RunEvaluate,
        Self::RunPromote,
        Self::RunDelete,
        Self::BenchmarkGet,
        Self::BundleVerify,
        Self::BundleLoad,
        Self::BundleBench,
        Self::TestingImport,
        Self::TestingExtract,
        Self::TestingEval,
        Self::TestingDelete,
        Self::JobCancel,
        Self::JobGet,
        Self::ServerStart,
        Self::ServerStop,
        Self::ServerRestart,
        Self::McpStatus,
        Self::McpInstall,
        Self::McpUninstall,
        Self::McpConfig,
        Self::ServiceStatus,
        Self::ServiceInstall,
        Self::ServiceUninstall,
        Self::PathStatus,
        Self::PathInstall,
        Self::PathUninstall,
        Self::SettingSet,
        Self::SettingsSchema,
        Self::SettingsReset,
        Self::StressTest,
        Self::UpdateStatus,
        Self::UpdateCheck,
        Self::UpdatePrefs,
        Self::UpdateInstall,
        Self::SetupPython,
        Self::AcceleratorCheck,
        Self::Guide,
    ];

    /// Specific screen group label shown in `/` Command Palette and searched by tokens.
    pub fn group_label(self) -> &'static str {
        match self {
            Self::RefreshStatus
            | Self::ShowHealth
            | Self::ProjectIndex
            | Self::AskAgent
            | Self::Guide
            | Self::OpenGui
            | Self::OpenBrowser
            | Self::SessionsList
            | Self::SessionsGet
            | Self::SessionsOpen
            | Self::SessionCreate
            | Self::SessionContext
            | Self::SessionUpdate
            | Self::LinesList
            | Self::LinesGet
            | Self::LineCreate
            | Self::LineContext
            | Self::LineUpdate
            | Self::LineDelete => "Overview",
            Self::ModelDownload | Self::ModelRegister | Self::ModelUse | Self::Shootout => {
                "Step 1 · Seeing Model"
            }
            Self::VideosImport | Self::DatasetImport | Self::VideosUpdate | Self::VideosDelete => {
                "Step 2 · Videos"
            }
            Self::VideosDotsSummary | Self::ExtractDots | Self::DotsImport => "Step 3 · Body Dots",
            Self::SplitsAuto | Self::SplitsLock => "Step 4 · Splits",
            Self::RepsPropose
            | Self::RepsList
            | Self::RepsInspect
            | Self::RepsFile
            | Self::SignalsCompute => "Step 5 · Rep Cards",
            Self::LabelNext
            | Self::LabelSubmit
            | Self::LabelCreate
            | Self::LabelsTag
            | Self::LabelResolve
            | Self::LabelRelease
            | Self::LabelAutolabel
            | Self::LabelImportGold
            | Self::LabelCalibrate
            | Self::LabelCalibrationGet
            | Self::LabelDelete
            | Self::RubricGet
            | Self::RubricList
            | Self::RubricSetFault
            | Self::ExerciseList
            | Self::ExerciseGet
            | Self::ExerciseSave => "Step 6 · Labels",
            Self::MethodsList
            | Self::MethodsSave
            | Self::TrainStart
            | Self::RunsCombine
            | Self::RunsList
            | Self::RunGet
            | Self::RunEvaluate
            | Self::RunPromote
            | Self::RunDelete
            | Self::BenchmarkGet => "Step 7 · Train",
            Self::BundleVerify | Self::BundleLoad | Self::BundleBench => "Step 8 · Bundle",
            Self::TestingImport
            | Self::TestingExtract
            | Self::TestingEval
            | Self::TestingDelete => "Testing",
            Self::JobCancel | Self::JobGet | Self::AgentLog => "Activity",
            _ => "Settings",
        }
    }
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

fn spec(
    id: ActionId,
    title: &'static str,
    description: &'static str,
    fields: Vec<FieldSpec>,
    destructive: bool,
    confirm_summary: Option<&'static str>,
) -> ActionSpec {
    ActionSpec {
        id,
        title,
        description,
        tab: match id.group_label() {
            "Overview" => TuiTab::Training,
            "Testing" => TuiTab::Testing,
            "Activity" => TuiTab::Activity,
            "Settings" => TuiTab::Settings,
            _ => TuiTab::Training,
        },
        fields,
        destructive,
        confirm_summary,
    }
}

/// Builds a plain `ActionSpec` for `LabelSubmit` (used both by the palette and dynamic fault forms).
pub fn label_submit_base_spec(fields: Vec<FieldSpec>) -> ActionSpec {
    spec(
        ActionId::LabelSubmit,
        "Submit rep label verdicts",
        "Submit your review of a rep card to the consensus label queue (POST /api/label-tasks/{rep_id}/submit).",
        fields,
        false,
        None,
    )
}

/// Every action exposed in the TUI and `/` Command Palette.
pub fn all_actions() -> Vec<ActionSpec> {
    vec![
        spec(
            ActionId::RefreshStatus,
            "Refresh workspace status",
            "Fetch fresh pipeline, dataset, job, and system state from the server.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::ShowHealth,
            "Inspect server health",
            "Open full /api/health JSON including environment readiness and counts.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::ProjectIndex,
            "Inspect full project index",
            "Open raw project_index.json from the server (motions index).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::OpenGui,
            "Open motions-lab GUI",
            "Launch the desktop app if installed, otherwise open the browser UI (for video scrubbing & skeleton overlay).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::OpenBrowser,
            "Open screen in web browser",
            "Open the local browser UI at Testing, Training, or Settings.",
            vec![choice(
                "view",
                "View",
                &["training", "testing", "settings"],
                "training",
                true,
            )],
            false,
            None,
        ),
        spec(
            ActionId::AskAgent,
            "Ask AI agent (copy step handoff prompt)",
            "Show a ready-to-paste prompt for your AI agent with verified MCP tool names, arguments, and CLI command for the current screen.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::AgentLog,
            "View agent audit log",
            "Read recent agent/human API audit log entries (motions log).",
            vec![txt("limit", "Max Entries", "50", "50", true)],
            false,
            None,
        ),
        // Training sessions & experiment lines (ADR-038 v2)
        spec(
            ActionId::SessionsList,
            "List training sessions",
            "List all Training sessions with connected/default markers (GET /api/training-sessions).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::SessionsGet,
            "View one training session",
            "Show one Training session record plus open instructions (GET /api/training-sessions/{id}).",
            vec![txt("session_id", "Session ID", "session_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::SessionsOpen,
            "Open training session launch info",
            "Check switch safety and print the serve command/URL for a Training session (POST /api/training-sessions/{id}/open-info; never kills an engine).",
            vec![txt("session_id", "Session ID", "session_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::SessionCreate,
            "Create training session",
            "Create a genuinely empty Training session; creation never switches the connected engine (POST /api/training-sessions).",
            vec![
                txt("title", "Session Title", "My physio study", "", true),
                txt("notes", "Notes (optional)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::SessionContext,
            "View training session context",
            "Show the full agent context for one Training session (GET /api/training-sessions/{id}/context).",
            vec![txt("session_id", "Session ID", "session_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::SessionUpdate,
            "Update training session",
            "Rename, archive/unarchive, or annotate a Training session; or run a guarded session purge or catalog-wide storage maintenance (PATCH /api/training-sessions/{id}).",
            vec![
                txt("session_id", "Session ID", "session_0001", "", true),
                txt("title", "Title (blank = unchanged)", "", "", false),
                choice("status", "Status (blank = unchanged)", &["", "active", "archived"], "", false),
                txt("notes", "Notes (blank = unchanged)", "", "", false),
                choice(
                    "purge",
                    "Purge Mode (blank = none; apply needs confirm)",
                    &["", "dry_run", "apply"],
                    "",
                    false,
                ),
                txt(
                    "purge_confirm",
                    "Purge Confirmation (must equal Session ID for apply)",
                    "",
                    "",
                    false,
                ),
                choice(
                    "maintenance",
                    "Catalog Maintenance (blank = none; catalog-wide)",
                    &["", "dry_run", "apply"],
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LinesList,
            "List experiment lines",
            "List experiment lines in the connected Training session (GET /api/experiment-lines).",
            vec![choice(
                "status",
                "Status Filter (blank = all)",
                &["", "active", "paused", "completed", "archived"],
                "",
                false,
            )],
            false,
            None,
        ),
        spec(
            ActionId::LinesGet,
            "View one experiment line",
            "Show one experiment line record and edits (GET /api/experiment-lines/{id}).",
            vec![txt("line_id", "Line ID", "line_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::LineCreate,
            "Create experiment line",
            "Create a blank or forked experiment line in the connected session (POST /api/experiment-lines).",
            vec![
                txt("title", "Line Title", "Baseline TCN tweaks", "", true),
                txt("goal", "Goal (optional)", "", "", false),
                txt(
                    "base_run_ids",
                    "Base Run IDs (comma-separated, optional)",
                    "run_0001,run_0002",
                    "",
                    false,
                ),
                choice(
                    "data_mode",
                    "Data Mode (blank = follow session)",
                    &["", "follow_session", "pinned"],
                    "",
                    false,
                ),
                txt("data_scope", "Data Scope JSON / @file (optional)", "", "", false),
                txt("recipe", "Recipe JSON / @file (optional)", "", "", false),
                txt("working_brief", "Working Brief (optional)", "", "", false),
                txt("next_action", "Next Action (optional)", "", "", false),
                txt("rationale", "Rationale (optional)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LineContext,
            "View experiment line context",
            "Show the full agent context for one experiment line (GET /api/experiment-lines/{id}/context).",
            vec![txt("line_id", "Line ID", "line_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::LineUpdate,
            "Update experiment line",
            "Edit a line title/goal/status/outcome or working brief, or append a decision (PATCH /api/experiment-lines/{id}).",
            vec![
                txt("line_id", "Line ID", "line_0001", "", true),
                txt("title", "Title (blank = unchanged)", "", "", false),
                txt("goal", "Goal (blank = unchanged)", "", "", false),
                choice(
                    "status",
                    "Status (blank = unchanged)",
                    &["", "active", "paused", "completed", "archived"],
                    "",
                    false,
                ),
                choice(
                    "outcome",
                    "Outcome (blank = unchanged)",
                    &["", "promoted", "rejected", "inconclusive", "superseded"],
                    "",
                    false,
                ),
                flag("clear_outcome", "Clear Recorded Outcome", false),
                txt("data_scope", "Data Scope JSON / @file (blank = unchanged)", "", "", false),
                txt("recipe", "Recipe JSON / @file (blank = unchanged)", "", "", false),
                txt("working_brief", "Working Brief (blank = unchanged)", "", "", false),
                txt("next_action", "Next Action (blank = unchanged)", "", "", false),
                txt(
                    "rationale",
                    "Decision Rationale (optional, appends entry)",
                    "",
                    "",
                    false,
                ),
                txt(
                    "evidence_run_ids",
                    "Evidence Run IDs (comma-separated, optional)",
                    "run_0001",
                    "",
                    false,
                ),
                txt("strategy", "Decision Strategy (optional)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LineDelete,
            "Delete experiment line",
            "Delete an empty non-Main experiment line from the connected Training session (DELETE /api/experiment-lines/{id}).",
            vec![txt("line_id", "Line ID", "line_0002", "", true)],
            true,
            Some(
                "This permanently deletes the line record (brief, decisions and metadata). Refused for the Main line or any line with runs — archive those instead.",
            ),
        ),
        // Step 1 · Seeing Models
        spec(
            ActionId::ModelDownload,
            "Download seeing model",
            "Download and SHA-verify an Apache-2.0 MoveNet pose model from the catalog (sets active when missing).",
            vec![
                choice(
                    "catalog_id",
                    "Catalog Model",
                    &["movenet_lightning", "movenet_thunder"],
                    "movenet_lightning",
                    true,
                ),
                flag("wait", "Wait for download to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::ModelRegister,
            "Register custom ONNX model (sets active)",
            "Register a local pose model .onnx file with SHA-256 verification and set it active.",
            vec![
                txt("model_id", "Model ID", "my_pose_model", "", true),
                txt(
                    "local_path",
                    "ONNX File Path",
                    "/path/to/model.onnx",
                    "",
                    true,
                ),
                txt("name", "Display Name", "Defaults to model_id", "", false),
                choice(
                    "skeleton_id",
                    "Skeleton",
                    &["coco17", "halpe26"],
                    "coco17",
                    true,
                ),
                txt("licence", "Licence", "Apache-2.0", "Apache-2.0", true),
                flag("commercial_ok", "Commercial OK", false),
                txt(
                    "expected_sha256",
                    "Expected SHA-256 (optional)",
                    "",
                    "",
                    false,
                ),
                choice(
                    "output_format",
                    "Output Format (blank=auto/default)",
                    &[
                        "",
                        "simple_keypoints",
                        "move_net17",
                        "movenet17",
                        "rtmo_coco17",
                    ],
                    "",
                    false,
                ),
                txt(
                    "input_size",
                    "Input Shape (optional)",
                    "1,192,192,3",
                    "",
                    false,
                ),
                txt(
                    "joint_map",
                    "Joint Map JSON (optional)",
                    "{\"left_shoulder\":5,\"right_shoulder\":6,\"left_hip\":11,\"right_hip\":12}",
                    "",
                    false,
                ),
                txt(
                    "source_keypoint_count",
                    "Source Keypoint Count (optional)",
                    "17",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::Shootout,
            "Run seeing-model shootout",
            "Compare 1-stage ONNX pose candidates on local mini-clips (flicker/bone-length checks; local, no server needed).",
            vec![
                txt(
                    "clips",
                    "Mini-clip Paths (comma-separated)",
                    "/path/c1.mp4,/path/c2.mp4",
                    "",
                    true,
                ),
                txt(
                    "pose_models",
                    "Pose ONNX Paths (comma-separated)",
                    "/path/m1.onnx",
                    "",
                    true,
                ),
                txt(
                    "max_frames",
                    "Max Frames per Clip (optional)",
                    "150",
                    "",
                    false,
                ),
                txt(
                    "out",
                    "Save Report JSON To (optional)",
                    "/path/shootout.json",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::ModelUse,
            "Switch active seeing model",
            "Select which registered pose model is used for body-dot extraction.",
            vec![txt("model_id", "Model ID", "movenet_lightning", "", true)],
            false,
            None,
        ),
        // Step 2 · Videos
        spec(
            ActionId::VideosImport,
            "Import video into dataset",
            "Add one local video file with person ID, exercise, and licence metadata (never enters Testing sandbox).",
            vec![
                txt("path", "Video Path", "/path/to/clip.mp4", "", true),
                txt("person_id", "Person ID", "p01", "", true),
                txt("exercise_id", "Exercise ID", "squat", "squat", true),
                choice(
                    "camera_view",
                    "Camera View",
                    &["side", "front", "other"],
                    "side",
                    false,
                ),
                txt("dataset", "Dataset Name", "optional", "", false),
                txt("licence", "Licence", "CC-BY-4.0", "", false),
                flag("commercial_ok", "Commercial OK", false),
                flag("is_reference", "Reference Clip", false),
                flag("skip_existing", "Skip if Path Already Imported", true),
            ],
            false,
            None,
        ),
        spec(
            ActionId::DatasetImport,
            "Import dataset manifest JSON",
            "Bulk-import videos from a local dataset manifest JSON file.",
            vec![
                txt(
                    "manifest",
                    "Manifest Path",
                    "/path/to/manifest.json",
                    "",
                    true,
                ),
                flag("skip_missing", "Skip Missing Video Files", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::VideosUpdate,
            "Update video metadata",
            "Update selected fields on a clip; 'keep' or blank leaves that field unchanged. Respects locked test split.",
            vec![
                txt("id", "Video ID", "vid_...", "", true),
                txt("person_id", "Person ID", "blank = keep current", "", false),
                txt(
                    "exercise_id",
                    "Exercise ID",
                    "blank = keep current",
                    "",
                    false,
                ),
                choice("split", "Split", &["", "train", "val", "test"], "", false),
                choice(
                    "is_reference",
                    "Reference Clip",
                    &["keep", "true", "false"],
                    "keep",
                    false,
                ),
                choice(
                    "camera_view",
                    "Camera View",
                    &["", "side", "front", "other"],
                    "",
                    false,
                ),
                txt("dataset", "Dataset", "blank = keep current", "", false),
                txt("licence", "Licence", "blank = keep current", "", false),
                choice(
                    "commercial_ok",
                    "Commercial OK",
                    &["keep", "true", "false"],
                    "keep",
                    false,
                ),
                txt(
                    "tags",
                    "Tags (comma-separated, full replace; blank = keep)",
                    "",
                    "",
                    false,
                ),
                flag("clear_tags", "Clear All Tags", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::VideosDelete,
            "Delete training video",
            "Remove a training video along with its dot table, labels, and rep cards.",
            vec![txt("id", "Video ID", "vid_...", "", true)],
            true,
            Some(
                "This permanently deletes the video entry, dot table, labels, and rep cards (refused if locked test split).",
            ),
        ),
        // Step 3 · Body Dots
        spec(
            ActionId::VideosDotsSummary,
            "Inspect video dots summary",
            "Show pose-model provenance, SHA-256, frame count, and confidence stats.",
            vec![txt("id", "Video ID", "vid_...", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::ExtractDots,
            "Extract body dots",
            "Run the active ONNX seeing model on missing or selected videos.",
            vec![
                txt(
                    "video_ids",
                    "Video IDs (blank=all)",
                    "vid_1,vid_2",
                    "",
                    false,
                ),
                txt(
                    "pose_model_path",
                    "Pose Model ONNX Override",
                    "blank = active seeing model",
                    "",
                    false,
                ),
                txt(
                    "pose_model_id",
                    "Pose Model ID (registered, optional)",
                    "blank = active seeing model",
                    "",
                    false,
                ),
                flag(
                    "reextract_mismatched",
                    "Re-extract Mismatched Dot Tables",
                    false,
                ),
                flag("skip_existing", "Skip Existing Dot Tables", true),
                flag("wait", "Wait for extraction to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::DotsImport,
            "Import external landmarks JSON",
            "Import external landmark frames for one video from a local JSON file (POST /api/jobs/import-dots).",
            vec![
                txt("video_id", "Video ID", "vid_...", "", true),
                txt(
                    "file",
                    "Landmarks JSON File",
                    "/path/to/landmarks.json",
                    "",
                    true,
                ),
                flag("wait", "Wait for import job to finish", false),
            ],
            false,
            None,
        ),
        // Step 4 · Person Splits
        spec(
            ActionId::SplitsAuto,
            "Auto-assign person-level splits",
            "Partition unique people across train, val, and test with zero person leakage.",
            vec![
                txt(
                    "train_ratio",
                    "Train Ratio (blank=default)",
                    "0.7",
                    "",
                    false,
                ),
                txt("val_ratio", "Val Ratio (blank=default)", "0.15", "", false),
                txt("seed", "Seed (blank=default)", "42", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::SplitsLock,
            "Lock test split",
            "Permanently freeze the test split so people/clips cannot move across it.",
            vec![],
            true,
            Some(
                "Locking the test split is permanent and prevents moving or deleting test clips. (train_start also locks it automatically.)",
            ),
        ),
        // Step 5 · Rep Cards
        spec(
            ActionId::RepsPropose,
            "Propose rep task cards",
            "Find repetitions (cycle/hold/interval segments) and build evidence task cards (grid.png, chart.png, metrics.json, task.json).",
            vec![
                txt("video_id", "Video ID (blank=all)", "", "", false),
                txt(
                    "video_ids",
                    "More Video IDs (comma-separated)",
                    "vid_1,vid_2",
                    "",
                    false,
                ),
                txt("keyframes", "Keyframes (5..=12)", "9", "9", false),
                txt(
                    "segmentation",
                    "SegmentationSpec JSON / @file (optional)",
                    "{\"mode\":\"cycle\",...}",
                    "",
                    false,
                ),
                txt(
                    "intervals",
                    "Explicit Intervals JSON / @file (optional)",
                    "{\"vid_1\":[{\"start_ms\":0,\"end_ms\":2000}]}",
                    "",
                    false,
                ),
                flag("overwrite", "Overwrite Existing Cards", false),
                flag("wait", "Wait for job to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RepsList,
            "List rep task cards (filtered)",
            "Query /api/reps with optional video, exercise, or split filter.",
            vec![
                txt("video_id", "Video ID Filter", "blank = all", "", false),
                txt("exercise_id", "Exercise Filter", "blank = all", "", false),
                choice(
                    "split",
                    "Split Filter",
                    &["", "train", "val", "test"],
                    "",
                    false,
                ),
                txt("limit", "Max Cards", "50", "50", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RepsInspect,
            "Inspect rep card or custom time range (no lease)",
            "Inspect one rep card by rep_id OR any stateless interval (video_id + start_ms + end_ms) without taking a lease.",
            vec![
                txt(
                    "rep_id",
                    "Rep ID (blank = interval mode)",
                    "vid_..._r0",
                    "",
                    false,
                ),
                txt("video_id", "Video ID (interval mode)", "vid_...", "", false),
                txt("start_ms", "Start ms (interval mode)", "1000", "", false),
                txt(
                    "end_ms",
                    "End ms (interval mode, > start)",
                    "3000",
                    "",
                    false,
                ),
                txt(
                    "keyframes",
                    "Keyframes (interval mode, blank=6)",
                    "6",
                    "",
                    false,
                ),
                flag(
                    "include_metrics",
                    "Include metrics.json details (rep mode)",
                    true,
                ),
                flag("include_signals", "Include evaluated signal stats", false),
                flag("include_labels", "Include overlapping saved labels", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RepsFile,
            "Download rep card file",
            "Save one card file (grid.png, chart.png, reference.png, clip.mp4, metrics.json, task.json) to disk.",
            vec![
                txt("rep_id", "Rep ID", "vid_..._r0", "", true),
                choice(
                    "name",
                    "Card File",
                    &[
                        "grid.png",
                        "chart.png",
                        "reference.png",
                        "metrics.json",
                        "task.json",
                        "clip.mp4",
                    ],
                    "grid.png",
                    true,
                ),
                txt(
                    "out",
                    "Save To (blank = ./<rep_id>/<file>)",
                    "./vid_1_r0/grid.png",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::SignalsCompute,
            "Compute signal curves",
            "Compute 1..=8 named joint-angle/distance/tilt curves on an extracted dot table (POST /api/signals/compute).",
            vec![
                txt("video_id", "Video ID", "vid_...", "", true),
                txt(
                    "signals",
                    "Signals JSON Array",
                    "[{\"kind\":\"builtin\",\"name\":\"mean_knee\"}]",
                    "",
                    true,
                ),
                txt(
                    "max_points",
                    "Max Points (1..=1000, blank=200)",
                    "200",
                    "",
                    false,
                ),
                flag(
                    "compare_reference",
                    "Compare Against Reference Segments",
                    false,
                ),
                txt(
                    "reference_segment_id",
                    "Reference Segment/Card ID (optional)",
                    "blank = all reference segments",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        // Step 6 · Rep Labels & Rubrics
        spec(
            ActionId::LabelNext,
            "Lease next task & label it",
            "Lease the next available rep from the label queue and open a keyboard verdict form for every active LLM fault.",
            vec![
                txt(
                    "model",
                    "Reviewer Name / Model",
                    "human:tui",
                    "human:tui",
                    true,
                ),
                choice(
                    "exercise_id",
                    "Exercise Filter",
                    &["", "squat", "glute_bridge", "bird_dog"],
                    "",
                    false,
                ),
                choice(
                    "split",
                    "Split Filter",
                    &["", "train", "val", "test"],
                    "",
                    false,
                ),
                txt("tags", "Tags Filter (comma-separated, AND)", "", "", false),
            ],
            false,
            None,
        ),
        label_submit_base_spec(vec![
            txt("rep_id", "Rep ID", "vid_..._r0", "", true),
            txt(
                "model",
                "Reviewer Name / Model",
                "human:tui",
                "human:tui",
                true,
            ),
            choice(
                "overall",
                "Overall Quality",
                &["good", "needs_work"],
                "good",
                true,
            ),
            txt(
                "faults_json",
                "Fault Answers JSON (blank = per-fault form)",
                "[{\"fault_id\":\"...\",\"verdict\":\"no\",\"confidence\":0.9,\"reason\":\"...\"}]",
                "",
                false,
            ),
        ]),
        spec(
            ActionId::LabelCreate,
            "Score manual clip range (Mark Clip)",
            "Create a manual range label (motions labels create). Omit fault_verdicts for quality-only on any exercise; non-empty fault_verdicts require a rubric.",
            vec![
                txt("video_id", "Video ID", "vid_...", "", true),
                txt("start_ms", "Start ms", "1000", "", true),
                txt("end_ms", "End ms (> start)", "3500", "", true),
                choice("quality", "Quality", &["good", "needs_work"], "good", true),
                txt(
                    "fault_joints",
                    "Legacy Fault Joints (used only if no verdicts)",
                    "left_knee,left_hip",
                    "",
                    false,
                ),
                txt(
                    "fault_verdicts",
                    "Fault Verdicts JSON / @file (optional)",
                    "omit for quality-only; or [{\"fault_id\":\"knee_valgus\",\"verdict\":\"yes\"}]",
                    "",
                    false,
                ),
                txt("notes", "Notes", "", "", false),
                txt(
                    "person_id",
                    "Person ID (blank=auto)",
                    "auto from video",
                    "",
                    false,
                ),
                txt(
                    "exercise_id",
                    "Exercise ID (blank=auto)",
                    "auto from video",
                    "",
                    false,
                ),
                choice(
                    "status",
                    "Status (blank = default by actor)",
                    &["", "proposed", "accepted"],
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelsTag,
            "Tag labels (add / remove / set)",
            "Add, remove, or replace tags on one or more saved labels (PATCH /api/labels/{id}/tags).",
            vec![
                txt(
                    "label_ids",
                    "Label IDs (comma-separated)",
                    "lbl_1,lbl_2",
                    "",
                    true,
                ),
                txt("add", "Add Tags (comma-separated)", "", "", false),
                txt("remove", "Remove Tags (comma-separated)", "", "", false),
                txt("set", "Replace All Tags (comma-separated)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelResolve,
            "Resolve / set label verdict",
            "Record an authoritative verdict on a disputed or saved label (always allowed without lock).",
            vec![
                txt("label_id", "Label ID", "lbl_...", "", true),
                choice(
                    "overall",
                    "Overall Verdict",
                    &["good", "needs_work"],
                    "good",
                    true,
                ),
                choice(
                    "status",
                    "Target Status",
                    &["accepted", "gold"],
                    "accepted",
                    true,
                ),
                txt("notes", "Notes", "Reviewed in TUI", "", false),
                txt(
                    "fault_verdicts",
                    "Fault Verdicts JSON / @file",
                    "optional JSON array or @path.json",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelRelease,
            "Release active label lease",
            "Return a leased rep card back to the labeling queue immediately.",
            vec![
                txt("rep_id", "Rep ID", "vid_..._r0", "", true),
                txt("model", "Model (optional)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelAutolabel,
            "Run batch auto-labeler",
            "Score pending rep task cards using a configured vision LLM API key env var.",
            vec![
                choice(
                    "provider",
                    "Provider",
                    &["gemini", "openai_compat"],
                    "gemini",
                    true,
                ),
                txt(
                    "model",
                    "Model Name",
                    "gemini-2.5-flash",
                    "gemini-2.5-flash",
                    true,
                ),
                txt(
                    "api_key_env",
                    "API Key Env Var",
                    "GEMINI_API_KEY",
                    "GEMINI_API_KEY",
                    true,
                ),
                txt("base_url", "Base URL (optional)", "", "", false),
                txt("exercise_id", "Exercise Filter (optional)", "", "", false),
                txt("tags", "Tags Filter (comma-separated, AND)", "", "", false),
                txt("max_tasks", "Max Tasks", "25", "25", false),
                txt(
                    "max_retries",
                    "Max Retries (blank=default 2)",
                    "2",
                    "",
                    false,
                ),
                txt("delay_ms", "Delay ms (blank=default 200)", "200", "", false),
                flag("wait", "Wait for job to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelImportGold,
            "Import expert gold labels",
            "Import clinician gold labels from a JSON file for calibration & test gating.",
            vec![txt(
                "file",
                "Gold JSON Path",
                "/path/to/gold.json",
                "",
                true,
            )],
            false,
            None,
        ),
        spec(
            ActionId::LabelCalibrate,
            "Calibrate agent labels vs gold",
            "Compute per-fault Cohen's kappa; confirmation is only asked when 'apply' is true.",
            vec![
                txt("exercise_id", "Exercise Filter (blank=all)", "", "", false),
                txt("kappa_threshold", "Kappa Threshold", "0.6", "0.6", false),
                txt("min_samples", "Min Samples", "5", "5", false),
                txt("seed", "Person Split Seed", "42", "42", false),
                flag("apply", "Apply (disable failing faults)", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::LabelCalibrationGet,
            "View latest calibration report",
            "Inspect the most recent saved Cohen's kappa calibration report without recomputing.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::LabelDelete,
            "Delete saved label",
            "Permanently remove one saved label record by ID.",
            vec![txt("id", "Label ID", "lbl_...", "", true)],
            true,
            Some("This permanently deletes the selected label from project_index.json."),
        ),
        spec(
            ActionId::RubricGet,
            "View exercise rubric checklist",
            "List code-checked and LLM-judged faults, auto_label_enabled flags, and fault IDs for one exercise.",
            vec![choice(
                "exercise_id",
                "Exercise",
                &["squat", "glute_bridge", "bird_dog"],
                "squat",
                true,
            )],
            false,
            None,
        ),
        spec(
            ActionId::RubricList,
            "List all rubrics summary",
            "List loaded versioned exercise rubrics (motions rubrics list).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::RubricSetFault,
            "Toggle rubric fault auto-label",
            "Enable or disable auto_label_enabled for one LLM-judged fault in a rubric.",
            vec![
                choice(
                    "exercise_id",
                    "Exercise",
                    &["squat", "glute_bridge", "bird_dog"],
                    "squat",
                    true,
                ),
                txt("fault_id", "Fault ID", "knee_valgus", "", true),
                flag("enabled", "Auto-Label Enabled", true),
            ],
            false,
            None,
        ),
        spec(
            ActionId::ExerciseList,
            "List exercise profiles",
            "List loaded exercise profiles with segmentation mode, profile source, and clip counts (GET /api/exercises).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::ExerciseGet,
            "View exercise profile",
            "View one full ExerciseProfile including segmentation, signals, faults, and profile_contract (GET /api/exercises/{id}).",
            vec![txt("exercise_id", "Exercise ID", "squat", "squat", true)],
            false,
            None,
        ),
        spec(
            ActionId::ExerciseSave,
            "Save exercise profile (JSON)",
            "Create or update an ExerciseProfile via PUT /api/exercises/{exercise_id} from a JSON file or inline JSON.",
            vec![
                txt(
                    "file",
                    "Profile JSON File Path",
                    "/path/to/profile.json",
                    "",
                    false,
                ),
                txt(
                    "json",
                    "Profile JSON Inline",
                    "{\"exercise_id\":\"front_lunge\",\"faults\":[...]}",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        // Step 7 · Train & Compare
        spec(
            ActionId::MethodsList,
            "List custom training methods",
            "List saved custom training methods with contract version and method SHA-256 (GET /api/methods).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::MethodsSave,
            "Save custom training method",
            "Save a custom train.py + export.py method from local files (PUT /api/methods/{name}).",
            vec![
                txt("name", "Method Name", "my_method", "", true),
                txt(
                    "train_file",
                    "train.py File Path",
                    "/path/to/train.py",
                    "",
                    true,
                ),
                txt(
                    "export_file",
                    "export.py File Path",
                    "/path/to/export.py",
                    "",
                    true,
                ),
                txt("description", "Description (optional)", "", "", false),
                txt(
                    "packages",
                    "Required Python Packages (comma-separated)",
                    "torch,numpy",
                    "",
                    false,
                ),
            ],
            false,
            None,
        ),
        spec(
            ActionId::TrainStart,
            "Start training & benchmark",
            "Train Angle Rules, Supervised TCN, JEPA/MAE and snapshot an ONNX bundle (stays on Step 7 with live progress).",
            vec![
                txt("epochs", "Epochs (blank=default)", "12", "", false),
                choice(
                    "device",
                    "Training device",
                    &["auto", "cpu", "cuda", "mps"],
                    "auto",
                    true,
                ),
                flag("force_promote", "Force Promote Over Champion", false),
                flag(
                    "allow_mixed_pose_models",
                    "Allow Mixed Seeing-Model Dot Tables",
                    false,
                ),
                txt("method", "Training Method", "builtin", "builtin", false),
                txt(
                    "config",
                    "Method Config JSON / @file (optional)",
                    "{\"epochs\":12}",
                    "",
                    false,
                ),
                flag(
                    "acknowledge_test_reuse",
                    "Acknowledge Locked-Test Reuse",
                    false,
                ),
                txt(
                    "line_id",
                    "Experiment Line ID (blank = Main line_0001)",
                    "line_0001",
                    "",
                    false,
                ),
                choice(
                    "strategy",
                    "Run Strategy (blank = from_scratch)",
                    &["", "from_scratch", "continue"],
                    "",
                    false,
                ),
                txt(
                    "parent_run_ids",
                    "Parent Run IDs (comma-separated, exactly 1 for continue)",
                    "run_0001",
                    "",
                    false,
                ),
                txt("rationale", "Rationale (optional)", "", "", false),
                flag("wait", "Wait in background until done", false),
            ],
            true,
            Some("Starting training permanently locks the test split once pre-flight checks pass."),
        ),
        spec(
            ActionId::RunsCombine,
            "Combine parent runs (ensemble / weight-average / distill)",
            "Combine parent runs (2+ for ensemble/weight_average, 1+ for distill) into a new run in an experiment line (POST /api/jobs/combine-runs).",
            vec![
                choice(
                    "strategy",
                    "Combine Strategy",
                    &["ensemble", "weight_average", "distill"],
                    "ensemble",
                    true,
                ),
                txt(
                    "parent_run_ids",
                    "Parent Run IDs (comma-separated, 2+ for ensemble/weight_average, 1+ for distill)",
                    "run_0001,run_0002",
                    "",
                    true,
                ),
                txt("line_id", "Experiment Line ID (optional)", "line_0001", "", false),
                txt("config", "Combine Config JSON / @file (optional)", "{}", "", false),
                txt("epochs", "Epochs (optional, distill)", "12", "", false),
                txt("seed", "Seed (optional)", "42", "", false),
                choice(
                    "device",
                    "Training Device (blank = auto)",
                    &["", "auto", "cpu", "cuda", "mps"],
                    "",
                    false,
                ),
                txt("rationale", "Rationale (optional)", "", "", false),
                flag("force_promote", "Force Promote Over Champion", false),
                flag(
                    "acknowledge_test_reuse",
                    "Acknowledge Locked-Test Reuse",
                    false,
                ),
                flag("wait", "Wait for combine job to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RunsList,
            "List training runs",
            "List saved runs in the connected session, optionally scoped to an experiment line or strategy (GET /api/runs).",
            vec![
                txt("line_id", "Experiment Line ID (optional)", "line_0001", "", false),
                txt("strategy", "Strategy Filter (optional)", "from_scratch", "", false),
                txt("limit", "Max Runs (optional)", "50", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RunGet,
            "View saved run & benchmark",
            "Show details and benchmark report metadata for one saved training run (motions runs get).",
            vec![txt("id", "Run ID", "run_0001", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::RunEvaluate,
            "Evaluate saved run (val/test)",
            "Evaluate a saved run's exported bundle on the val or locked-test split (POST /api/jobs/evaluate-run).",
            vec![
                txt("run_id", "Run ID", "run_0001", "", true),
                choice("split", "Split", &["val", "test"], "val", true),
                flag(
                    "acknowledge_test_reuse",
                    "Acknowledge Locked-Test Reuse",
                    false,
                ),
                flag("wait", "Wait for evaluation job", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::RunPromote,
            "Promote / roll back run",
            "Verify and promote a saved training run snapshot to the live bundle.",
            vec![txt("id", "Run ID", "run_0001", "", true)],
            true,
            Some(
                "This replaces the active live bundle/ used by Testing with the selected run snapshot.",
            ),
        ),
        spec(
            ActionId::RunDelete,
            "Delete archived training run",
            "Delete a non-active archived or superseded training run snapshot.",
            vec![txt("id", "Run ID", "run_0001", "", true)],
            true,
            Some(
                "This permanently deletes the saved run folder and ONNX snapshot (blocked for active champion).",
            ),
        ),
        spec(
            ActionId::BenchmarkGet,
            "View latest benchmark report JSON",
            "Open the raw latest benchmark report JSON (/api/benchmark).",
            vec![],
            false,
            None,
        ),
        // Step 8 · Bundle
        spec(
            ActionId::BundleVerify,
            "Verify ONNX bundle",
            "Check manifest, SHA-256 checksums, and ONNX smoke inference (also caches summary inline on Step 8).",
            vec![txt("dir", "Bundle Dir (blank=default)", "", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::BundleLoad,
            "Load ONNX bundle into server",
            "Load a verified judging bundle into server memory for Testing.",
            vec![txt("dir", "Bundle Dir (blank=default)", "", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::BundleBench,
            "Benchmark bundle CPU latency",
            "Run local host CPU latency benchmark on an exported bundle (motions bundle bench).",
            vec![
                txt("dir", "Bundle Dir", "bundle", "bundle", true),
                txt("iters", "Iterations", "50", "50", true),
            ],
            false,
            None,
        ),
        // Testing sandbox
        spec(
            ActionId::TestingImport,
            "Add clip to Testing sandbox",
            "Copy a local video into isolated Testing storage (never touches Training) and optionally extract dots right away.",
            vec![
                txt("path", "Video Path", "/path/to/test.mp4", "", true),
                txt("exercise_id", "Exercise ID", "squat", "squat", true),
                flag("auto_extract", "Extract Dots After Import", true),
                flag("wait", "Wait for import + extraction to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::TestingExtract,
            "Extract dots for Testing clip",
            "Run the active seeing model on one isolated Testing clip.",
            vec![
                txt("id", "Testing Clip ID", "testvid_...", "", true),
                flag("wait", "Wait for extraction to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::TestingEval,
            "Evaluate Testing clip",
            "Run full-clip judging over an extracted Testing clip (blank engine = default from settings; never silently falls back).",
            vec![
                txt("id", "Testing Clip ID", "testvid_...", "", true),
                choice(
                    "engine",
                    "Engine (blank = settings default)",
                    &["", "onnx", "baseline"],
                    "",
                    false,
                ),
                txt("exercise_id", "Exercise Override (optional)", "", "", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::TestingDelete,
            "Delete Testing clip",
            "Delete an isolated Testing clip and its dot table from disk.",
            vec![txt("id", "Testing Clip ID", "testvid_...", "", true)],
            true,
            Some("This removes the copied Testing clip and its dot table from the sandbox."),
        ),
        // Jobs & Activity
        spec(
            ActionId::JobCancel,
            "Cancel running job",
            "Politely cancel a queued or running background job.",
            vec![txt("id", "Job ID", "job_...", "", true)],
            false,
            None,
        ),
        spec(
            ActionId::JobGet,
            "Inspect background job JSON",
            "Fetch full status, stats, and logs for one background job (motions jobs get).",
            vec![txt("id", "Job ID", "job_...", "", true)],
            false,
            None,
        ),
        // Settings / System
        spec(
            ActionId::ServerStart,
            "Start local server",
            "Start (or reuse) the shared local motions-lab engine in the background.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::ServerRestart,
            "Restart local server",
            "Gracefully stop and restart the shared local motions-lab engine.",
            vec![flag("force", "Force stop active jobs", false)],
            true,
            Some("Restarting briefly disconnects active HTTP MCP clients and UI tabs."),
        ),
        spec(
            ActionId::ServerStop,
            "Stop local server",
            "Gracefully stop the running local motions-lab engine.",
            vec![flag("force", "Force stop active jobs", false)],
            true,
            Some(
                "Stopping the server ends Testing and HTTP MCP connections (you can still start it again from Settings › AI & System).",
            ),
        ),
        spec(
            ActionId::McpStatus,
            "Check MCP client registrations",
            "Inspect which AI agents have motions MCP configured and whether each entry is healthy (motions mcp status).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::McpInstall,
            "Connect / repair AI agents (MCP)",
            "Register or repair motions MCP in AI agent configs via the server's exact policy (.motions.bak backups).",
            vec![
                choice(
                    "transport",
                    "Transport (blank = server default)",
                    &["", "stdio", "http"],
                    "",
                    false,
                ),
                txt(
                    "clients",
                    "Client IDs (blank=detected)",
                    "antigravity,opencode or type all",
                    "",
                    false,
                ),
                flag("all", "All 8 Supported Agents", false),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::McpUninstall,
            "Disconnect AI agents (MCP uninstall)",
            "Remove motions MCP entries without touching other configured servers.",
            vec![
                txt("clients", "Client IDs (blank=installed)", "", "", false),
                flag("all", "All 8 Supported Agents", false),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            true,
            Some("Removes `motions` entries from selected AI agent MCP configs."),
        ),
        spec(
            ActionId::McpConfig,
            "View MCP JSON config snippets",
            "Show ready-to-paste stdio and Streamable HTTP mcpServers JSON configs.",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::ServiceStatus,
            "Check login auto-start status",
            "Check whether Background Server Auto-Start is installed and running (motions service status).",
            vec![txt("port", "Listen Port (blank = connected server port)", "", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::ServiceInstall,
            "Enable Background Server Auto-Start",
            "Install per-user login auto-start (systemd --user / launchd / Startup) using server listen port.",
            vec![flag("dry_run", "Dry Run (preview only)", false), txt("port", "Listen Port (blank = connected server port)", "", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::ServiceUninstall,
            "Disable Background Server Auto-Start",
            "Remove per-user login auto-start service definition.",
            vec![flag("dry_run", "Dry Run (preview only)", false), txt("port", "Listen Port (blank = connected server port)", "", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::PathStatus,
            "Check CLI PATH status",
            "Show whether standalone `motions` CLI is on PATH (motions path status).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::PathInstall,
            "Register `motions` on PATH",
            "Link/copy `motions` into your per-user bin directory and PATH.",
            vec![
                flag("force", "Force re-apply shell profile", false),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::PathUninstall,
            "Remove `motions` from PATH",
            "Remove the managed `motions` link/copy and PATH block.",
            vec![flag("dry_run", "Dry Run (preview only)", false)],
            true,
            Some("Removes the managed `motions` link/copy from your per-user PATH."),
        ),
        spec(
            ActionId::SettingSet,
            "Update setting value",
            "Change a workbench setting with server-side validation (use Dry Run to preview diff first).",
            vec![
                txt("key", "Setting Key", "bridge.window.duration_ms", "", true),
                txt("value", "Value (JSON or text)", "5000", "", true),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::SettingsSchema,
            "View settings schema & ranges",
            "List every editable setting with type, allowed range/options, default, and description (motions settings schema).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::SettingsReset,
            "Reset all settings to defaults",
            "Restore every workbench setting back to factory defaults.",
            vec![],
            true,
            Some("This resets all bridge, tracker, split, training, and labeling settings."),
        ),
        spec(
            ActionId::StressTest,
            "Run Phase 5 stress tests",
            "Run local bridge/tracker/bundle edge-case stress tests.",
            vec![txt("bundle", "Bundle Dir (optional)", "bundle", "", false)],
            false,
            None,
        ),
        spec(
            ActionId::UpdateStatus,
            "View cached update status",
            "Read cached update status and preferences without forcing a network check (motions update status).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::UpdateCheck,
            "Check for software updates",
            "Check GitHub Releases for newer verified motions-lab and CLI builds.",
            vec![flag("force", "Bypass 6h cache", true)],
            false,
            None,
        ),
        spec(
            ActionId::UpdatePrefs,
            "Software update preferences",
            "Configure automatic update checks or dismiss/show a specific update version.",
            vec![
                choice(
                    "auto_check",
                    "Auto-Check on Startup",
                    &["keep", "true", "false"],
                    "keep",
                    false,
                ),
                txt(
                    "dismiss",
                    "Dismiss Version Tag (optional)",
                    "v0.0.7-prototype",
                    "",
                    false,
                ),
                flag("clear_dismissed", "Clear Dismissed Version", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::UpdateInstall,
            "Install software update",
            "Download, verify SHA-256 against SHA256SUMS.txt, and install/open update (same engine as CLI).",
            vec![
                choice(
                    "target",
                    "Target",
                    &["auto", "cli", "desktop"],
                    "auto",
                    true,
                ),
                txt(
                    "version",
                    "Version Tag (optional)",
                    "latest release",
                    "",
                    false,
                ),
                flag("dry_run", "Dry Run (preview only)", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::SetupPython,
            "Set up Python training env",
            "Create/repair training/.venv, install PyTorch (auto CUDA/MPS/CPU), deps, and motions_py.",
            vec![
                choice(
                    "cuda",
                    "Accelerator",
                    &["auto", "cpu", "cuda"],
                    "auto",
                    true,
                ),
                choice(
                    "cuda_channel",
                    "CUDA channel",
                    &["auto", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"],
                    "auto",
                    true,
                ),
                flag("recreate", "Recreate venv from scratch", false),
                flag(
                    "allow_downgrade",
                    "Allow older GPU PyTorch downgrade",
                    false,
                ),
                txt("python_bin", "Python 3.11+ path (optional)", "", "", false),
                flag("wait", "Wait for setup to finish", false),
            ],
            false,
            None,
        ),
        spec(
            ActionId::AcceleratorCheck,
            "Check GPU / accelerator now (Try again)",
            "Force a fresh accelerator detection and GPU self-test without reinstalling anything (Try again).",
            vec![],
            false,
            None,
        ),
        spec(
            ActionId::Guide,
            "Open motions-lab manual / guide",
            "Read the built-in overview, quickstart + manifest schema, labeling guide, or troubleshooting.",
            vec![choice(
                "topic",
                "Topic",
                &[
                    "overview",
                    "quickstart",
                    "labeling",
                    "troubleshooting",
                    "all",
                ],
                "all",
                true,
            )],
            false,
            None,
        ),
    ]
}

/// Looks up one action specification by ID.
pub fn get_action(id: ActionId) -> ActionSpec {
    all_actions()
        .into_iter()
        .find(|a| a.id == id)
        .expect("ActionId missing from registry")
}

pub fn default_values(spec: &ActionSpec) -> BTreeMap<String, String> {
    spec.fields
        .iter()
        .map(|f| (f.key.clone(), f.default_value.clone()))
        .collect()
}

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
                "{} {} {} {} {}",
                a.title,
                a.description,
                a.id.group_label(),
                a.tab.label(),
                cli
            )
            .to_ascii_lowercase();
            tokens.iter().all(|tok| haystack.contains(tok))
        })
        .collect()
}

/// Form-level validation that keeps the modal open and preserves typed input on error.
pub fn validate_form_values(
    spec: &ActionSpec,
    values: &BTreeMap<String, String>,
) -> Result<(), String> {
    for field in &spec.fields {
        if field.required
            && values
                .get(&field.key)
                .map(|s| s.trim().is_empty())
                .unwrap_or(true)
        {
            return Err(format!("{} is required.", field.label));
        }
    }

    // Dynamic per-fault LabelSubmit form (carries _ctx_faults JSON array of fault IDs).
    if let Some(ctx_faults) = values
        .get("_ctx_faults")
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        && let Some(arr) = ctx_faults.as_array()
    {
        let num_keyframes = values
            .get("_ctx_num_keyframes")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        for (i, fid_val) in arr.iter().enumerate() {
            let fid = fid_val.as_str().unwrap_or("?");
            let prefix = format!("f{i}_");
            let verdict = val(values, &format!("{prefix}verdict"));
            let reason = val(values, &format!("{prefix}reason"));
            if reason.chars().count() < 5 {
                return Err(format!(
                    "Fault '{fid}' reason must be at least 5 characters."
                ));
            }
            match val(values, &format!("{prefix}conf")).parse::<f64>() {
                Ok(c) if c.is_finite() && (0.0..=1.0).contains(&c) => {}
                _ => {
                    return Err(format!(
                        "Fault '{fid}' confidence must be a number from 0.0 to 1.0."
                    ));
                }
            }
            if verdict == "yes" {
                let tile_ok = match val(values, &format!("{prefix}frame")).parse::<usize>() {
                    Ok(n) if n >= 1 => num_keyframes == 0 || n <= num_keyframes,
                    _ => false,
                };
                if !tile_ok {
                    return Err(format!(
                        "Fault '{fid}' verdict 'yes' needs a tile number between 1 and {}.",
                        if num_keyframes > 0 {
                            num_keyframes.to_string()
                        } else {
                            "N".into()
                        }
                    ));
                }
            }
        }
    }

    if matches!(spec.id, ActionId::LabelCreate | ActionId::LabelResolve) {
        let fv = val(values, "fault_verdicts");
        if !fv.trim().is_empty()
            && let Err(e) = crate::parse_fault_verdicts_arg(fv)
        {
            return Err(e);
        }
    }

    if spec.id == ActionId::SettingSet
        && values
            .get("key")
            .map(String::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
    {
        return Err("Setting key is required.".into());
    }

    match spec.id {
        ActionId::ModelRegister => {
            let jm = val(values, "joint_map");
            if !jm.is_empty()
                && let Err(e) = crate::parse_joint_map_arg(jm)
            {
                return Err(e);
            }
            let skc = val(values, "source_keypoint_count");
            if !skc.is_empty() {
                match skc.parse::<usize>() {
                    Ok(n) if n >= 1 => {}
                    _ => return Err("source_keypoint_count must be an integer >= 1.".into()),
                }
            }
        }
        ActionId::RunsCombine => {
            let strat = val(values, "strategy");
            let min_p = if strat == "distill" { 1 } else { 2 };
            let n_parents = val(values, "parent_run_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .count();
            if n_parents < min_p {
                return Err(format!(
                    "runs combine strategy '{strat}' needs at least {min_p} parent run ID(s) (got {n_parents})."
                ));
            }
            if !val(values, "config").is_empty()
                && let Err(e) = crate::parse_json_or_at_file(val(values, "config"), "config")
            {
                return Err(e);
            }
        }
        ActionId::TrainStart => {
            let cfg = val(values, "config");
            if !cfg.is_empty() {
                match crate::parse_json_or_at_file(cfg, "config") {
                    Ok(Value::Object(_)) => {}
                    Ok(_) => return Err("config must be a JSON object.".into()),
                    Err(e) => return Err(e),
                }
            }
            // Server lineage guard (ADR-038): `continue` forks exactly one parent run.
            if val(values, "strategy") == "continue" {
                let parents: Vec<&str> = val(values, "parent_run_ids")
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if parents.len() != 1 {
                    return Err("strategy 'continue' requires exactly 1 parent run ID (use Combine for multiple parents).".into());
                }
            }
        }
        ActionId::LineCreate | ActionId::LineUpdate => {
            for key in ["data_scope", "recipe"] {
                let raw = val(values, key);
                if !raw.is_empty()
                    && let Err(e) = crate::parse_json_or_at_file(raw, key)
                {
                    return Err(e);
                }
            }
        }
        ActionId::LabelCreate => {
            for key in ["start_ms", "end_ms"] {
                let raw = val(values, key);
                if !raw.is_empty() && raw.parse::<u64>().is_err() {
                    return Err(format!("{key} must be a non-negative number of milliseconds."));
                }
            }
        }
        ActionId::ExerciseSave => {
            let file = val(values, "file");
            let json = val(values, "json");
            if file.is_empty() && json.is_empty() {
                return Err("Provide a profile JSON file path or inline JSON.".into());
            }
            if !json.is_empty() {
                match serde_json::from_str::<Value>(json) {
                    Ok(v @ Value::Object(_)) => {
                        if v.get("exercise_id")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("")
                            .is_empty()
                        {
                            return Err("Profile JSON must include a non-empty exercise_id.".into());
                        }
                    }
                    Ok(_) => return Err("Profile JSON must be a JSON object.".into()),
                    Err(e) => return Err(format!("Invalid profile JSON: {e}")),
                }
            }
        }
        ActionId::SignalsCompute => {
            let raw = val(values, "signals");
            if !raw.is_empty() {
                match crate::parse_json_or_at_file(raw, "signals") {
                    Ok(Value::Array(_)) => {}
                    Ok(_) => {
                        return Err("signals must be a JSON array of SignalSpec objects.".into());
                    }
                    Err(e) => return Err(e),
                }
            }
            let mp = val(values, "max_points");
            if !mp.is_empty() && mp.parse::<usize>().is_err() {
                return Err("max_points must be a positive integer (1..=1000).".into());
            }
        }
        ActionId::RepsPropose => {
            for (key, label) in [("segmentation", "segmentation"), ("intervals", "intervals")] {
                let raw = val(values, key);
                if raw.is_empty() {
                    continue;
                }
                match crate::parse_json_or_at_file(raw, label) {
                    Ok(Value::Object(_)) => {}
                    Ok(_) => return Err(format!("{label} must be a JSON object.")),
                    Err(e) => return Err(e),
                }
            }
        }
        ActionId::RepsInspect => {
            let rid = val(values, "rep_id");
            if rid.is_empty() {
                let vid = val(values, "video_id");
                let start = val(values, "start_ms");
                let end = val(values, "end_ms");
                if vid.is_empty() || start.is_empty() || end.is_empty() {
                    return Err(
                        "Provide rep_id OR video_id + start_ms + end_ms for interval mode.".into(),
                    );
                }
                if start.parse::<u64>().is_err() || end.parse::<u64>().is_err() {
                    return Err("start_ms and end_ms must be non-negative integers.".into());
                }
            }
            let kf = val(values, "keyframes");
            if !kf.is_empty() && kf.parse::<usize>().is_err() {
                return Err("keyframes must be a positive integer.".into());
            }
        }
        ActionId::SessionUpdate => {
            let has_meta =
                !val(values, "title").is_empty()
                    || !val(values, "status").is_empty()
                    || !val(values, "notes").is_empty();
            let purge = val(values, "purge");
            let purge_confirm = val(values, "purge_confirm");
            let maintenance = val(values, "maintenance");
            let has_storage = !purge.is_empty()
                || !purge_confirm.is_empty()
                || !maintenance.is_empty();
            if has_meta && has_storage {
                return Err(
                    "Cannot mix title/status/notes with purge/maintenance in one update.".into(),
                );
            }
            if !purge.is_empty() && !maintenance.is_empty() {
                return Err("Choose either purge or maintenance, not both.".into());
            }
            if purge.is_empty() && !purge_confirm.is_empty() {
                return Err("purge_confirm requires purge=apply.".into());
            }
            if purge == "dry_run" && !purge_confirm.is_empty() {
                return Err(
                    "purge_confirm is only for purge=apply; omit it for dry_run.".into(),
                );
            }
            if !maintenance.is_empty() && !purge_confirm.is_empty() {
                return Err("purge_confirm cannot be combined with maintenance.".into());
            }
        }
        ActionId::LabelsTag => {
            let add = crate::parse_csv_tags(val(values, "add"));
            let remove = crate::parse_csv_tags(val(values, "remove"));
            let set = crate::parse_csv_tags(val(values, "set"));
            if set.is_empty() && add.is_empty() && remove.is_empty() {
                return Err("Provide at least one of add, remove, or set tags.".into());
            }
            if !set.is_empty() && (!add.is_empty() || !remove.is_empty()) {
                return Err("Cannot mix set with add or remove tags.".into());
            }
        }
        _ => {}
    }
    Ok(())
}

fn val<'a>(values: &'a BTreeMap<String, String>, key: &str) -> &'a str {
    values.get(key).map(String::as_str).unwrap_or("").trim()
}

fn is_true(values: &BTreeMap<String, String>, key: &str) -> bool {
    matches!(
        val(values, key).to_ascii_lowercase().as_str(),
        "true" | "1" | "yes"
    )
}

fn shell_arg(s: &str) -> String {
    if s.is_empty() {
        "\"\"".to_string()
    } else if s.contains(' ') || s.contains('\t') || s.contains('"') || s.contains('\'') {
        format!("'{}'", s.replace('\'', "'\\''"))
    } else {
        s.to_string()
    }
}

fn push_opt(cmd: &mut String, values: &BTreeMap<String, String>, key: &str, flag_name: &str) {
    let v = val(values, key);
    if !v.is_empty() {
        cmd.push_str(&format!(" {flag_name} {}", shell_arg(v)));
    }
}

fn label_submit_body_from_values(values: &BTreeMap<String, String>) -> Result<Value, String> {
    let model = val(values, "model");
    if model.is_empty() {
        return Err("Reviewer model name is required.".into());
    }
    let mut body = Map::new();
    body.insert("model".to_string(), json!(model));
    let overall = val(values, "overall");
    body.insert(
        "overall".to_string(),
        json!(if overall.is_empty() { "good" } else { overall }),
    );

    if let Some(ctx_faults) = values.get("_ctx_faults") {
        let ids: Vec<String> = serde_json::from_str::<Vec<String>>(ctx_faults)
            .map_err(|e| format!("internal fault list error: {e}"))?;
        let mut faults = Vec::new();
        for (i, fid) in ids.iter().enumerate() {
            let prefix = format!("f{i}_");
            let verdict = {
                let v = val(values, &format!("{prefix}verdict"));
                if v.is_empty() { "no" } else { v }
            };
            let conf = val(values, &format!("{prefix}conf"))
                .parse::<f64>()
                .unwrap_or(0.9);
            let reason = val(values, &format!("{prefix}reason"));
            let mut fobj = json!({
                "fault_id": fid,
                "verdict": verdict,
                "confidence": conf,
                "reason": reason,
            });
            if verdict == "yes"
                && let Ok(frame) = val(values, &format!("{prefix}frame")).parse::<usize>()
            {
                fobj["evidence_frame"] = json!(frame);
            }
            faults.push(fobj);
        }
        body.insert("faults".to_string(), json!(faults));
        body.insert(
            "boundaries_ok".to_string(),
            json!(is_true(values, "boundaries_ok") || val(values, "boundaries_ok").is_empty()),
        );
        if !val(values, "_ctx_rubric_version").is_empty() {
            body.insert(
                "rubric_version".to_string(),
                json!(val(values, "_ctx_rubric_version")),
            );
        }
        if !val(values, "_ctx_card_sha256").is_empty() {
            body.insert(
                "card_sha256".to_string(),
                json!(val(values, "_ctx_card_sha256")),
            );
        }
    } else if !val(values, "faults_json").is_empty() {
        let arr: Value = serde_json::from_str(val(values, "faults_json"))
            .map_err(|e| format!("faults_json is not valid JSON: {e}"))?;
        if !arr.is_array() {
            return Err("faults_json must be a JSON array.".into());
        }
        body.insert("faults".to_string(), arr);
        body.insert("boundaries_ok".to_string(), json!(true));
    } else {
        body.insert("faults".to_string(), json!([]));
        body.insert("boundaries_ok".to_string(), json!(true));
    }

    if !val(values, "notes").is_empty() {
        body.insert("notes".to_string(), json!(val(values, "notes")));
    }
    Ok(Value::Object(body))
}

/// Builds the exact runnable one-command `motions ...` CLI equivalent for any action and values.
pub fn build_cli_command(id: ActionId, values: &BTreeMap<String, String>) -> String {
    let placeholder = |k: &str, fb: &str| {
        let v = val(values, k);
        if v.is_empty() {
            fb.to_string()
        } else {
            shell_arg(v)
        }
    };
    match id {
        ActionId::RefreshStatus => "motions status --human".to_string(),
        ActionId::ShowHealth => "motions health --human".to_string(),
        ActionId::ProjectIndex => "motions index".to_string(),
        ActionId::OpenGui => "motions ui".to_string(),
        ActionId::OpenBrowser => {
            let view = val(values, "view");
            if matches!(view, "training" | "testing" | "settings") {
                format!("motions ui --browser --view {view}")
            } else {
                "motions ui --browser".to_string()
            }
        }
        ActionId::AskAgent => "motions status --human".to_string(),
        ActionId::AgentLog => format!(
            "motions log --limit {}",
            val(values, "limit").parse::<usize>().unwrap_or(50)
        ),
        ActionId::SessionsList => "motions sessions list".to_string(),
        ActionId::SessionsGet => format!(
            "motions sessions get {}",
            placeholder("session_id", "<session_id>")
        ),
        ActionId::SessionsOpen => format!(
            "motions sessions open {}",
            placeholder("session_id", "<session_id>")
        ),
        ActionId::SessionCreate => {
            let mut cmd = format!(
                "motions sessions create --title {}",
                placeholder("title", "<title>")
            );
            push_opt(&mut cmd, values, "notes", "--notes");
            cmd
        }
        ActionId::SessionContext => format!(
            "motions sessions context {}",
            placeholder("session_id", "<session_id>")
        ),
        ActionId::SessionUpdate => {
            let mut cmd = format!(
                "motions sessions update {}",
                placeholder("session_id", "<session_id>")
            );
            push_opt(&mut cmd, values, "title", "--title");
            push_opt(&mut cmd, values, "status", "--status");
            push_opt(&mut cmd, values, "notes", "--notes");
            push_opt(&mut cmd, values, "purge", "--purge");
            push_opt(&mut cmd, values, "purge_confirm", "--purge-confirm");
            push_opt(&mut cmd, values, "maintenance", "--maintenance");
            cmd
        }
        ActionId::LinesList => {
            let mut cmd = "motions lines list".to_string();
            push_opt(&mut cmd, values, "status", "--status");
            cmd
        }
        ActionId::LinesGet => format!(
            "motions lines get {}",
            placeholder("line_id", "<line_id>")
        ),
        ActionId::LineCreate => {
            let mut cmd = format!(
                "motions lines create --title {}",
                placeholder("title", "<title>")
            );
            push_opt(&mut cmd, values, "goal", "--goal");
            for id in val(values, "base_run_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cmd.push_str(&format!(" --base-run {}", shell_arg(id)));
            }
            push_opt(&mut cmd, values, "data_mode", "--data-mode");
            push_opt(&mut cmd, values, "data_scope", "--data-scope");
            push_opt(&mut cmd, values, "recipe", "--recipe");
            push_opt(&mut cmd, values, "working_brief", "--working-brief");
            push_opt(&mut cmd, values, "next_action", "--next-action");
            push_opt(&mut cmd, values, "rationale", "--rationale");
            cmd
        }
        ActionId::LineContext => format!(
            "motions lines context {}",
            placeholder("line_id", "<line_id>")
        ),
        ActionId::LineUpdate => {
            let mut cmd = format!(
                "motions lines update {}",
                placeholder("line_id", "<line_id>")
            );
            push_opt(&mut cmd, values, "title", "--title");
            push_opt(&mut cmd, values, "goal", "--goal");
            push_opt(&mut cmd, values, "status", "--status");
            if is_true(values, "clear_outcome") {
                cmd.push_str(" --clear-outcome");
            } else {
                push_opt(&mut cmd, values, "outcome", "--outcome");
            }
            push_opt(&mut cmd, values, "data_scope", "--data-scope");
            push_opt(&mut cmd, values, "recipe", "--recipe");
            push_opt(&mut cmd, values, "working_brief", "--working-brief");
            push_opt(&mut cmd, values, "next_action", "--next-action");
            push_opt(&mut cmd, values, "rationale", "--rationale");
            for id in val(values, "evidence_run_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cmd.push_str(&format!(" --evidence-run {}", shell_arg(id)));
            }
            push_opt(&mut cmd, values, "strategy", "--strategy");
            cmd
        }
        ActionId::LineDelete => format!(
            "motions lines delete {}",
            placeholder("line_id", "<line_id>")
        ),

        ActionId::ModelDownload => {
            let mut c = format!(
                "motions models download {}",
                placeholder("catalog_id", "movenet_lightning")
            );
            if is_true(values, "wait") {
                c.push_str(" --wait");
            }
            c
        }
        ActionId::ModelRegister => {
            let mut cmd = format!(
                "motions models register --model-id {} --local-path {} --skeleton-id {} --licence {}",
                placeholder("model_id", "<model_id>"),
                placeholder("local_path", "<path.onnx>"),
                placeholder("skeleton_id", "coco17"),
                placeholder("licence", "Apache-2.0"),
            );
            push_opt(&mut cmd, values, "name", "--name");
            if is_true(values, "commercial_ok") {
                cmd.push_str(" --commercial-ok");
            }
            push_opt(&mut cmd, values, "expected_sha256", "--expected-sha256");
            push_opt(&mut cmd, values, "output_format", "--output-format");
            push_opt(&mut cmd, values, "input_size", "--input-size");
            push_opt(&mut cmd, values, "joint_map", "--joint-map");
            push_opt(
                &mut cmd,
                values,
                "source_keypoint_count",
                "--source-keypoint-count",
            );
            cmd
        }
        ActionId::ModelUse => format!(
            "motions models use {}",
            placeholder("model_id", "<model_id>")
        ),
        ActionId::Shootout => {
            let clips: Vec<String> = val(values, "clips")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(shell_arg)
                .collect();
            let models: Vec<String> = val(values, "pose_models")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(shell_arg)
                .collect();
            let cs = if clips.is_empty() {
                "<clip.mp4>".to_string()
            } else {
                clips.join(" ")
            };
            let ms = if models.is_empty() {
                "<model.onnx>".to_string()
            } else {
                models.join(" ")
            };
            let mut c = format!("motions shootout --clips {cs} --pose-model {ms}");
            if !val(values, "max_frames").is_empty() {
                c.push_str(&format!(" --max-frames {}", val(values, "max_frames")));
            }
            push_opt(&mut c, values, "out", "--out");
            c
        }

        ActionId::VideosImport => {
            let mut cmd = format!(
                "motions videos import --path {} --person-id {} --exercise-id {}",
                placeholder("path", "<video.mp4>"),
                placeholder("person_id", "<person_id>"),
                placeholder("exercise_id", "squat"),
            );
            push_opt(&mut cmd, values, "camera_view", "--camera-view");
            push_opt(&mut cmd, values, "dataset", "--dataset");
            push_opt(&mut cmd, values, "licence", "--licence");
            if is_true(values, "commercial_ok") {
                cmd.push_str(" --commercial-ok true");
            }
            if is_true(values, "is_reference") {
                cmd.push_str(" --is-reference");
            }
            if is_true(values, "skip_existing") {
                cmd.push_str(" --skip-existing");
            }
            cmd
        }
        ActionId::DatasetImport => {
            let mut c = format!(
                "motions dataset import --manifest {}",
                placeholder("manifest", "<manifest.json>")
            );
            if is_true(values, "skip_missing") {
                c.push_str(" --skip-missing");
            }
            c
        }
        ActionId::VideosUpdate => {
            let mut cmd = format!("motions videos update {}", placeholder("id", "<video_id>"));
            for (k, f) in [
                ("person_id", "--person-id"),
                ("exercise_id", "--exercise-id"),
                ("split", "--split"),
                ("camera_view", "--camera-view"),
                ("dataset", "--dataset"),
                ("licence", "--licence"),
            ] {
                push_opt(&mut cmd, values, k, f);
            }
            if is_true(values, "clear_tags") {
                cmd.push_str(" --tags \"\"");
            } else {
                push_opt(&mut cmd, values, "tags", "--tags");
            }
            for (k, f) in [
                ("is_reference", "--is-reference"),
                ("commercial_ok", "--commercial-ok"),
            ] {
                let v = val(values, k);
                if v == "true" || v == "false" {
                    cmd.push_str(&format!(" {f} {v}"));
                }
            }
            cmd
        }
        ActionId::VideosDelete => {
            format!("motions videos delete {}", placeholder("id", "<video_id>"))
        }

        ActionId::VideosDotsSummary => format!(
            "motions videos dots-summary {}",
            placeholder("id", "<video_id>")
        ),
        ActionId::ExtractDots => {
            let mut cmd = "motions extract".to_string();
            push_opt(&mut cmd, values, "video_ids", "--video-ids");
            push_opt(&mut cmd, values, "pose_model_path", "--pose-model-path");
            push_opt(&mut cmd, values, "pose_model_id", "--pose-model-id");
            if is_true(values, "reextract_mismatched") {
                cmd.push_str(" --reextract-mismatched");
            }
            if is_true(values, "skip_existing") {
                cmd.push_str(" --skip-existing");
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::DotsImport => {
            let mut cmd = format!(
                "motions dots import --video-id {} --file {}",
                placeholder("video_id", "<video_id>"),
                placeholder("file", "<landmarks.json>"),
            );
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::SplitsAuto => {
            let mut cmd = "motions splits auto".to_string();
            for (k, f) in [
                ("train_ratio", "--train-ratio"),
                ("val_ratio", "--val-ratio"),
                ("seed", "--seed"),
            ] {
                push_opt(&mut cmd, values, k, f);
            }
            cmd
        }
        ActionId::SplitsLock => "motions splits lock".to_string(),

        ActionId::RepsPropose => {
            let mut cmd = "motions reps propose".to_string();
            push_opt(&mut cmd, values, "video_id", "--video-id");
            push_opt(&mut cmd, values, "video_ids", "--video-ids");
            push_opt(&mut cmd, values, "keyframes", "--keyframes");
            push_opt(&mut cmd, values, "segmentation", "--segmentation");
            push_opt(&mut cmd, values, "intervals", "--intervals");
            if is_true(values, "overwrite") {
                cmd.push_str(" --overwrite");
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::RepsList => {
            let mut cmd = "motions reps list".to_string();
            push_opt(&mut cmd, values, "video_id", "--video-id");
            push_opt(&mut cmd, values, "exercise_id", "--exercise-id");
            push_opt(&mut cmd, values, "split", "--split");
            cmd.push_str(&format!(
                " --limit {}",
                val(values, "limit").parse::<usize>().unwrap_or(50)
            ));
            cmd
        }
        ActionId::RepsInspect => {
            let rid = val(values, "rep_id");
            let mut cmd = if !rid.is_empty() {
                format!("motions reps inspect {}", shell_arg(rid))
            } else {
                let vid = placeholder("video_id", "<video_id>");
                let start = if val(values, "start_ms").is_empty() {
                    "0".to_string()
                } else {
                    val(values, "start_ms").to_string()
                };
                let end = if val(values, "end_ms").is_empty() {
                    "1000".to_string()
                } else {
                    val(values, "end_ms").to_string()
                };
                let mut c = format!(
                    "motions reps inspect --video-id {vid} --start-ms {start} --end-ms {end}"
                );
                push_opt(&mut c, values, "keyframes", "--keyframes");
                c
            };
            if is_true(values, "include_metrics") {
                cmd.push_str(" --include-metrics");
            }
            if is_true(values, "include_signals") {
                cmd.push_str(" --include-signals");
            }
            if is_true(values, "include_labels") {
                cmd.push_str(" --include-labels");
            }
            cmd
        }
        ActionId::RepsFile => {
            let rep_raw = if val(values, "rep_id").is_empty() {
                "<rep_id>"
            } else {
                val(values, "rep_id")
            };
            let name = val(values, "name");
            let name = if name.is_empty() { "grid.png" } else { name };
            let out = val(values, "out");
            let out_str = if out.is_empty() {
                shell_arg(&format!("./{rep_raw}/{name}"))
            } else {
                shell_arg(out)
            };
            format!(
                "motions reps file {} {} --out {}",
                placeholder("rep_id", "<rep_id>"),
                shell_arg(name),
                out_str
            )
        }

        ActionId::LabelNext => {
            let mut cmd = format!(
                "motions label next --model {}",
                placeholder("model", "human:tui")
            );
            push_opt(&mut cmd, values, "exercise_id", "--exercise-id");
            push_opt(&mut cmd, values, "split", "--split");
            push_opt(&mut cmd, values, "tags", "--tags");
            cmd
        }
        ActionId::LabelSubmit => {
            let rep_id = val(values, "rep_id");
            let rep_id = if rep_id.is_empty() {
                "<rep_id>"
            } else {
                rep_id
            };
            match label_submit_body_from_values(values) {
                Ok(body) => {
                    let compact = serde_json::to_string(&body).unwrap_or_else(|_| "{}".into());
                    format!(
                        "motions label submit {} --json {}",
                        shell_arg(rep_id),
                        shell_arg(&compact)
                    )
                }
                Err(_) => format!(
                    "motions label submit {} --file <answer.json>",
                    shell_arg(rep_id)
                ),
            }
        }
        ActionId::LabelCreate => {
            let mut cmd = format!(
                "motions labels create --video-id {} --start-ms {} --end-ms {} --quality {}",
                placeholder("video_id", "<video_id>"),
                val(values, "start_ms").parse::<u64>().unwrap_or(1000),
                val(values, "end_ms").parse::<u64>().unwrap_or(3000),
                placeholder("quality", "good"),
            );
            let fj = val(values, "fault_joints");
            if !fj.is_empty() {
                cmd.push_str(&format!(" --fault-joints {}", shell_arg(fj)));
            }
            push_opt(&mut cmd, values, "fault_verdicts", "--fault-verdicts");
            push_opt(&mut cmd, values, "notes", "--notes");
            push_opt(&mut cmd, values, "person_id", "--person-id");
            push_opt(&mut cmd, values, "exercise_id", "--exercise-id");
            push_opt(&mut cmd, values, "status", "--status");
            cmd
        }
        ActionId::LabelsTag => {
            let ids: Vec<String> = crate::parse_csv_tags(val(values, "label_ids"))
                .into_iter()
                .map(|s| shell_arg(&s))
                .collect();
            let ids_str = if ids.is_empty() {
                "<label_id>".to_string()
            } else {
                ids.join(" ")
            };
            let mut cmd = format!("motions labels tag {ids_str}");
            push_opt(&mut cmd, values, "add", "--add");
            push_opt(&mut cmd, values, "remove", "--remove");
            push_opt(&mut cmd, values, "set", "--set");
            cmd
        }
        ActionId::LabelResolve => {
            let mut cmd = format!(
                "motions label resolve {} --overall {} --status {}",
                placeholder("label_id", "<label_id>"),
                placeholder("overall", "good"),
                placeholder("status", "accepted"),
            );
            push_opt(&mut cmd, values, "notes", "--notes");
            push_opt(&mut cmd, values, "fault_verdicts", "--fault-verdicts");
            cmd
        }
        ActionId::LabelRelease => {
            let mut cmd = format!(
                "motions label release {}",
                placeholder("rep_id", "<rep_id>")
            );
            push_opt(&mut cmd, values, "model", "--model");
            cmd
        }
        ActionId::LabelAutolabel => {
            let mut cmd = format!(
                "motions label autolabel --provider {} --model {} --api-key-env {}",
                placeholder("provider", "gemini"),
                placeholder("model", "gemini-2.5-flash"),
                placeholder("api_key_env", "GEMINI_API_KEY"),
            );
            for (k, f) in [
                ("base_url", "--base-url"),
                ("exercise_id", "--exercise-id"),
                ("tags", "--tags"),
                ("max_tasks", "--max-tasks"),
                ("max_retries", "--max-retries"),
                ("delay_ms", "--delay-ms"),
            ] {
                push_opt(&mut cmd, values, k, f);
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::LabelImportGold => format!(
            "motions label import-gold --file {}",
            placeholder("file", "<gold.json>")
        ),
        ActionId::LabelCalibrate => {
            let mut cmd = "motions label calibrate".to_string();
            push_opt(&mut cmd, values, "exercise_id", "--exercise-id");
            push_opt(&mut cmd, values, "kappa_threshold", "--kappa-threshold");
            push_opt(&mut cmd, values, "min_samples", "--min-samples");
            push_opt(&mut cmd, values, "seed", "--seed");
            if is_true(values, "apply") {
                cmd.push_str(" --apply");
            }
            cmd
        }
        ActionId::LabelCalibrationGet => "motions label calibration".to_string(),
        ActionId::LabelDelete => {
            format!("motions labels delete {}", placeholder("id", "<label_id>"))
        }
        ActionId::RubricGet => format!(
            "motions rubrics get {}",
            placeholder("exercise_id", "squat")
        ),
        ActionId::RubricList => "motions rubrics list".to_string(),
        ActionId::RubricSetFault => format!(
            "motions rubrics set-fault {} {} --enabled {}",
            placeholder("exercise_id", "squat"),
            placeholder("fault_id", "<fault_id>"),
            if is_true(values, "enabled") {
                "true"
            } else {
                "false"
            }
        ),
        ActionId::ExerciseList => "motions exercises list".to_string(),
        ActionId::ExerciseGet => format!(
            "motions exercises get {}",
            placeholder("exercise_id", "squat")
        ),
        ActionId::ExerciseSave => {
            let file = val(values, "file");
            let json = val(values, "json");
            if !file.is_empty() {
                format!("motions exercises save --file {}", shell_arg(file))
            } else if !json.is_empty() {
                format!("motions exercises save --json {}", shell_arg(json))
            } else {
                format!(
                    "motions exercises save --json {}",
                    shell_arg("{\"exercise_id\":\"sample_exercise\",\"faults\":[]}")
                )
            }
        }
        ActionId::SignalsCompute => {
            let mut cmd = format!(
                "motions signals compute --video-id {} --signals {}",
                placeholder("video_id", "<video_id>"),
                placeholder("signals", "[{\"kind\":\"builtin\",\"name\":\"mean_knee\"}]"),
            );
            push_opt(&mut cmd, values, "max_points", "--max-points");
            if is_true(values, "compare_reference") {
                cmd.push_str(" --compare-reference");
            }
            push_opt(
                &mut cmd,
                values,
                "reference_segment_id",
                "--reference-segment-id",
            );
            cmd
        }

        ActionId::MethodsList => "motions methods list".to_string(),
        ActionId::MethodsSave => {
            let mut cmd = format!(
                "motions methods save --name {} --train-file {} --export-file {}",
                placeholder("name", "<method_name>"),
                placeholder("train_file", "<train.py>"),
                placeholder("export_file", "<export.py>"),
            );
            push_opt(&mut cmd, values, "description", "--description");
            push_opt(&mut cmd, values, "packages", "--packages");
            cmd
        }
        ActionId::TrainStart => {
            let mut cmd = "motions train".to_string();
            push_opt(&mut cmd, values, "epochs", "--epochs");
            let device = val(values, "device");
            if !device.is_empty() && !device.eq_ignore_ascii_case("auto") {
                cmd.push_str(&format!(" --device {}", shell_arg(device)));
            }
            if is_true(values, "force_promote") {
                cmd.push_str(" --force-promote");
            }
            if is_true(values, "allow_mixed_pose_models") {
                cmd.push_str(" --allow-mixed-pose-models");
            }
            push_opt(&mut cmd, values, "method", "--method");
            push_opt(&mut cmd, values, "config", "--config");
            if is_true(values, "acknowledge_test_reuse") {
                cmd.push_str(" --acknowledge-test-reuse");
            }
            push_opt(&mut cmd, values, "line_id", "--line");
            let strategy = val(values, "strategy");
            if matches!(strategy, "from_scratch" | "continue") {
                cmd.push_str(&format!(" --strategy {}", shell_arg(strategy)));
            }
            for id in val(values, "parent_run_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cmd.push_str(&format!(" --parent-run {}", shell_arg(id)));
            }
            push_opt(&mut cmd, values, "rationale", "--rationale");
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::RunsCombine => {
            let mut cmd = format!(
                "motions runs combine --strategy {}",
                placeholder("strategy", "ensemble")
            );
            for id in val(values, "parent_run_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cmd.push_str(&format!(" --parent-run {}", shell_arg(id)));
            }
            if val(values, "parent_run_ids").trim().is_empty() {
                cmd.push_str(" --parent-run <run_id>");
            }
            push_opt(&mut cmd, values, "line_id", "--line");
            push_opt(&mut cmd, values, "config", "--config");
            push_opt(&mut cmd, values, "epochs", "--epochs");
            push_opt(&mut cmd, values, "seed", "--seed");
            push_opt(&mut cmd, values, "device", "--device");
            push_opt(&mut cmd, values, "rationale", "--rationale");
            if is_true(values, "force_promote") {
                cmd.push_str(" --force-promote");
            }
            if is_true(values, "acknowledge_test_reuse") {
                cmd.push_str(" --acknowledge-test-reuse");
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::RunsList => {
            let mut cmd = "motions runs list".to_string();
            push_opt(&mut cmd, values, "line_id", "--line");
            push_opt(&mut cmd, values, "strategy", "--strategy");
            push_opt(&mut cmd, values, "limit", "--limit");
            cmd
        }
        ActionId::RunGet => format!("motions runs get {}", placeholder("id", "<run_id>")),
        ActionId::RunEvaluate => {
            let mut cmd = format!(
                "motions runs evaluate {} --split {}",
                placeholder("run_id", "<run_id>"),
                placeholder("split", "val"),
            );
            if is_true(values, "acknowledge_test_reuse") {
                cmd.push_str(" --acknowledge-test-reuse");
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::RunPromote => format!("motions runs promote {}", placeholder("id", "<run_id>")),
        ActionId::RunDelete => format!("motions runs delete {}", placeholder("id", "<run_id>")),
        ActionId::BenchmarkGet => "motions benchmark".to_string(),

        ActionId::BundleVerify => {
            if val(values, "dir").is_empty() {
                "motions bundle verify".into()
            } else {
                format!(
                    "motions bundle verify --dir {}",
                    shell_arg(val(values, "dir"))
                )
            }
        }
        ActionId::BundleLoad => {
            if val(values, "dir").is_empty() {
                "motions bundle load".into()
            } else {
                format!(
                    "motions bundle load --dir {}",
                    shell_arg(val(values, "dir"))
                )
            }
        }
        ActionId::BundleBench => {
            let mut c = format!(
                "motions bundle bench --dir {}",
                placeholder("dir", "bundle")
            );
            c.push_str(&format!(
                " --iters {}",
                val(values, "iters").parse::<usize>().unwrap_or(50)
            ));
            c
        }

        ActionId::TestingImport => {
            let mut cmd = format!(
                "motions testing import --path {} --exercise-id {}",
                placeholder("path", "<video.mp4>"),
                placeholder("exercise_id", "squat"),
            );
            if is_true(values, "auto_extract") {
                cmd.push_str(" --extract");
            }
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::TestingExtract => {
            let mut cmd = format!(
                "motions testing extract {}",
                placeholder("id", "<testvid_id>")
            );
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::TestingEval => {
            let mut cmd = format!("motions testing eval {}", placeholder("id", "<testvid_id>"));
            push_opt(&mut cmd, values, "engine", "--engine");
            push_opt(&mut cmd, values, "exercise_id", "--exercise-id");
            cmd
        }
        ActionId::TestingDelete => format!(
            "motions testing delete {}",
            placeholder("id", "<testvid_id>")
        ),

        ActionId::JobCancel => format!("motions jobs cancel {}", placeholder("id", "<job_id>")),
        ActionId::JobGet => format!("motions jobs get {}", placeholder("id", "<job_id>")),

        ActionId::ServerStart => "motions server start".to_string(),
        ActionId::ServerRestart => {
            if is_true(values, "force") {
                "motions server restart --force".into()
            } else {
                "motions server restart".into()
            }
        }
        ActionId::ServerStop => {
            if is_true(values, "force") {
                "motions server stop --force".into()
            } else {
                "motions server stop".into()
            }
        }
        ActionId::McpStatus => "motions mcp status".to_string(),
        ActionId::McpInstall => {
            let clients = val(values, "clients");
            let all = is_true(values, "all") || clients.eq_ignore_ascii_case("all");
            let mut cmd = "motions mcp install".to_string();
            push_opt(&mut cmd, values, "transport", "--transport");
            if !clients.is_empty() && !clients.eq_ignore_ascii_case("all") {
                cmd.push_str(&format!(" --clients {}", shell_arg(clients)));
            }
            if all {
                cmd.push_str(" --all");
            }
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::McpUninstall => {
            let clients = val(values, "clients");
            let all = is_true(values, "all") || clients.eq_ignore_ascii_case("all");
            let mut cmd = "motions mcp uninstall".to_string();
            if !clients.is_empty() && !clients.eq_ignore_ascii_case("all") {
                cmd.push_str(&format!(" --clients {}", shell_arg(clients)));
            }
            if all {
                cmd.push_str(" --all");
            }
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::McpConfig => "motions mcp config".to_string(),
        ActionId::ServiceStatus => {
            let mut c = "motions service status".to_string();
            if !val(values, "port").is_empty() {
                c.push_str(&format!(" --port {}", shell_arg(val(values, "port"))));
            }
            c
        }
        ActionId::ServiceInstall => {
            let mut c = "motions service install".to_string();
            if !val(values, "port").is_empty() {
                c.push_str(&format!(" --port {}", shell_arg(val(values, "port"))));
            }
            if is_true(values, "dry_run") {
                c.push_str(" --dry-run");
            }
            c
        }
        ActionId::ServiceUninstall => {
            let mut c = "motions service uninstall".to_string();
            if !val(values, "port").is_empty() {
                c.push_str(&format!(" --port {}", shell_arg(val(values, "port"))));
            }
            if is_true(values, "dry_run") {
                c.push_str(" --dry-run");
            }
            c
        }
        ActionId::PathStatus => "motions path status".to_string(),
        ActionId::PathInstall => {
            let mut c = "motions path install".to_string();
            if is_true(values, "force") {
                c.push_str(" --force");
            }
            if is_true(values, "dry_run") {
                c.push_str(" --dry-run");
            }
            c
        }
        ActionId::PathUninstall => {
            if is_true(values, "dry_run") {
                "motions path uninstall --dry-run".into()
            } else {
                "motions path uninstall".into()
            }
        }
        ActionId::SettingSet => {
            let key = if val(values, "key").is_empty() {
                "<key>"
            } else {
                val(values, "key")
            };
            let value = val(values, "value");
            let mut cmd = format!(
                "motions settings set {}",
                shell_arg(&format!("{key}={value}"))
            );
            if is_true(values, "dry_run") {
                cmd.push_str(" --dry-run");
            }
            cmd
        }
        ActionId::SettingsSchema => "motions settings schema".to_string(),
        ActionId::SettingsReset => "motions settings reset".to_string(),
        ActionId::StressTest => {
            if val(values, "bundle").is_empty() {
                "motions stress-test".into()
            } else {
                format!(
                    "motions stress-test --bundle {}",
                    shell_arg(val(values, "bundle"))
                )
            }
        }
        ActionId::UpdateStatus => "motions update status".to_string(),
        ActionId::UpdateCheck => {
            if is_true(values, "force") {
                "motions update check --force".into()
            } else {
                "motions update check".into()
            }
        }
        ActionId::UpdatePrefs => {
            let mut c = "motions update prefs".to_string();
            let ac = val(values, "auto_check");
            if ac == "true" || ac == "false" {
                c.push_str(&format!(" --auto-check {ac}"));
            }
            push_opt(&mut c, values, "dismiss", "--dismiss");
            if is_true(values, "clear_dismissed") {
                c.push_str(" --clear-dismissed");
            }
            c
        }
        ActionId::UpdateInstall => {
            let mut c = format!(
                "motions update install --target {}",
                placeholder("target", "auto")
            );
            push_opt(&mut c, values, "version", "--version");
            if is_true(values, "dry_run") {
                c.push_str(" --dry-run");
            }
            c
        }
        ActionId::SetupPython => {
            let mut cmd = format!(
                "motions setup python --cuda {}",
                if val(values, "cuda").is_empty() {
                    "auto"
                } else {
                    val(values, "cuda")
                }
            );
            let channel = val(values, "cuda_channel");
            if !channel.is_empty() && !channel.eq_ignore_ascii_case("auto") {
                cmd.push_str(&format!(" --cuda-channel {}", shell_arg(channel)));
            }
            if is_true(values, "recreate") {
                cmd.push_str(" --recreate");
            }
            if is_true(values, "allow_downgrade") {
                cmd.push_str(" --allow-downgrade");
            }
            push_opt(&mut cmd, values, "python_bin", "--python-bin");
            if is_true(values, "wait") {
                cmd.push_str(" --wait");
            }
            cmd
        }
        ActionId::AcceleratorCheck => "motions setup check".to_string(),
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

// ---------------------------------------------------------------------------
// Dynamic form builders
// ---------------------------------------------------------------------------

/// Data returned by worker to open a pre-built form on the UI thread without blocking.
#[derive(Debug, Clone)]
pub struct NextFormData {
    pub spec: ActionSpec,
    pub values: BTreeMap<String, String>,
    pub note: Vec<String>,
    pub title: Option<String>,
}

fn clean_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Builds the interactive per-fault `LabelSubmit` form for a specific task card.
pub fn build_label_submit_form(
    rep_id: &str,
    default_model: &str,
    task: &Value,
    metrics: Option<&Value>,
    rubric: &Value,
    lease: Option<&Value>,
) -> NextFormData {
    let exercise = task
        .get("exercise_id")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let split = task.get("split").and_then(Value::as_str).unwrap_or("-");
    let person = task.get("person_id").and_then(Value::as_str).unwrap_or("-");
    let rep_obj = task.get("rep").unwrap_or(&Value::Null);
    let start_ms = rep_obj.get("start_ms").and_then(Value::as_u64).unwrap_or(0);
    let end_ms = rep_obj.get("end_ms").and_then(Value::as_u64).unwrap_or(0);

    let num_keyframes = metrics
        .and_then(|m| {
            m.get("keyframes")
                .and_then(Value::as_array)
                .map(|a| a.len())
        })
        .unwrap_or(9)
        .max(1);

    let rubric_version = rubric
        .get("rubric_version")
        .and_then(Value::as_str)
        .unwrap_or("");
    let card_sha = task
        .get("card_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");

    let mut note = Vec::new();
    note.push(format!(
        "Rep {rep_id} · {exercise} · split {split} · person {person} · {start_ms}–{end_ms} ms"
    ));
    if let Some(l) = lease {
        note.push(format!(
            "Lease held by model '{}' (actor '{}') until ts {}",
            l.get("model")
                .and_then(Value::as_str)
                .unwrap_or(default_model),
            l.get("actor").and_then(Value::as_str).unwrap_or("-"),
            l.get("expires_at_ms").and_then(Value::as_u64).unwrap_or(0),
        ));
    }
    if let Some(kfs) = metrics.and_then(|m| m.get("keyframes").and_then(Value::as_array)) {
        let tiles: Vec<String> = kfs
            .iter()
            .filter_map(|k| {
                let t = k.get("tile").and_then(Value::as_u64)?;
                let ph = k.get("phase").and_then(Value::as_str).unwrap_or("");
                Some(format!("{t}:{ph}"))
            })
            .collect();
        if !tiles.is_empty() {
            note.push(format!("Tiles: {}", tiles.join("  ")));
        }
    }
    if let Some(code_faults) = task
        .pointer("/rubric/code_faults")
        .and_then(Value::as_array)
    {
        for cf in code_faults {
            note.push(format!(
                "Code check {}: {} ({})",
                cf.get("fault_id").and_then(Value::as_str).unwrap_or("-"),
                cf.get("verdict").and_then(Value::as_str).unwrap_or("-"),
                clean_line(cf.get("reason").and_then(Value::as_str).unwrap_or("")),
            ));
        }
    }

    let empty_faults = Vec::new();
    let faults_arr = rubric
        .get("faults")
        .and_then(Value::as_array)
        .unwrap_or(&empty_faults);
    let llm_faults: Vec<&Value> = faults_arr
        .iter()
        .filter(|f| {
            f.get("decided_by").and_then(Value::as_str) == Some("llm")
                && f.get("auto_label_enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true)
        })
        .collect();

    note.push(format!(
        "Rubric {rubric_version} — {} active LLM fault(s). Rules: every fault needs a reason (>=5 chars); verdict 'yes' also needs tile 1..={num_keyframes}.",
        llm_faults.len()
    ));

    let mut fields = vec![
        txt(
            "model",
            "Reviewer / Model",
            "human:tui",
            default_model,
            true,
        ),
        choice(
            "overall",
            "Overall Quality",
            &["good", "needs_work"],
            "good",
            true,
        ),
        flag("boundaries_ok", "Boundaries capture 1 rep", true),
        txt("notes", "Overall Notes (optional)", "", "", false),
    ];

    for (i, f) in llm_faults.iter().enumerate() {
        let fid = f.get("id").and_then(Value::as_str).unwrap_or("fault");
        let title = clean_line(f.get("title").and_then(Value::as_str).unwrap_or(fid));
        let desc = clean_line(f.get("description").and_then(Value::as_str).unwrap_or(""));
        note.push(format!("F{} [{fid}] {title}: {desc}", i + 1));
        if let Some(good) = f
            .get("good_example")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            note.push(format!("    good: {}", clean_line(good)));
        }
        if let Some(bad) = f
            .get("bad_example")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            note.push(format!("    bad:  {}", clean_line(bad)));
        }

        let short: String = fid.chars().take(14).collect();
        fields.push(choice(
            &format!("f{i}_verdict"),
            &format!("F{} {short} verdict", i + 1),
            &["no", "yes", "cant_tell"],
            "no",
            true,
        ));
        fields.push(txt(
            &format!("f{i}_frame"),
            &format!("F{} {short} tile#", i + 1),
            &format!("tile 1..={num_keyframes} (if yes)"),
            "",
            false,
        ));
        fields.push(txt(
            &format!("f{i}_conf"),
            &format!("F{} {short} conf", i + 1),
            "0.0..1.0",
            "0.9",
            true,
        ));
        fields.push(txt(
            &format!("f{i}_reason"),
            &format!("F{} {short} reason", i + 1),
            "reason (>=5 chars)",
            "Reviewed on task card",
            true,
        ));
    }

    let mut values = default_values(&label_submit_base_spec(vec![]));
    for f in &fields {
        values.insert(f.key.clone(), f.default_value.clone());
    }
    values.insert("model".to_string(), default_model.to_string());
    values.insert("rep_id".to_string(), rep_id.to_string());
    let fault_ids: Vec<String> = llm_faults
        .iter()
        .map(|f| {
            f.get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        })
        .collect();
    values.insert(
        "_ctx_faults".to_string(),
        serde_json::to_string(&fault_ids).unwrap_or_else(|_| "[]".into()),
    );
    values.insert("_ctx_num_keyframes".to_string(), num_keyframes.to_string());
    values.insert(
        "_ctx_leased".to_string(),
        if lease.is_some() {
            "1".to_string()
        } else {
            "0".to_string()
        },
    );
    values.insert(
        "_ctx_rubric_version".to_string(),
        rubric_version.to_string(),
    );
    values.insert("_ctx_card_sha256".to_string(), card_sha.to_string());

    NextFormData {
        spec: label_submit_base_spec(fields),
        values,
        note,
        title: Some(format!("Label Rep {rep_id}")),
    }
}

/// Builds the `SettingSet` form pre-filled and constrained from `/api/settings/schema`.
pub fn build_setting_edit_form(
    entry: &Value,
    current_val: &str,
) -> (ActionSpec, BTreeMap<String, String>, Vec<String>) {
    let key = entry.get("key").and_then(Value::as_str).unwrap_or("");
    let kind = entry
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("string");
    let default = entry
        .get("default")
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .unwrap_or_default();
    let cur = if current_val.is_empty() {
        default.as_str()
    } else {
        current_val
    };

    let min_s = entry
        .get("min")
        .filter(|v| !v.is_null())
        .map(|v| v.to_string())
        .unwrap_or("-inf".into());
    let max_s = entry
        .get("max")
        .filter(|v| !v.is_null())
        .map(|v| v.to_string())
        .unwrap_or("+inf".into());
    let desc = entry
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");

    let value_field = if kind == "enum" {
        let opts: Vec<String> = entry
            .get("options")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        choice_vec("value", "Value", opts, cur, true)
    } else {
        txt(
            "value",
            &format!("Value ({kind})"),
            &format!("range {min_s} .. {max_s}"),
            cur,
            true,
        )
    };

    let spec = spec(
        ActionId::SettingSet,
        "Edit setting",
        "Update this setting with server-side range validation (enable Dry Run to preview the diff without saving).",
        vec![
            {
                let mut kf = txt("key", "Setting Key", key, key, true);
                kf.read_only = true;
                kf
            },
            value_field,
            flag("dry_run", "Dry Run (preview only)", false),
        ],
        false,
        None,
    );
    let mut values = default_values(&spec);
    values.insert("key".to_string(), key.to_string());
    values.insert("value".to_string(), cur.to_string());
    let note = vec![
        format!("Key: {key}  ·  Type: {kind}  ·  Range: {min_s} .. {max_s}  ·  Default: {default}"),
        clean_line(desc),
    ];
    (spec, values, note)
}

/// Formats a rich plain-text rep card inspection (task + metrics + live rubric) for the viewer modal.
pub fn format_rep_inspection(
    rep_id: &str,
    task: &Value,
    metrics: Option<&Value>,
    rubric: &Value,
    server_url: &str,
) -> String {
    let mut out = String::new();
    let mut p = |s: String| {
        out.push_str(&s);
        out.push('\n');
    };
    p(format!("Rep Card: {rep_id}"));
    p(format!(
        "Exercise: {}   Split: {}   Person: {}",
        task.get("exercise_id")
            .and_then(Value::as_str)
            .unwrap_or("-"),
        task.get("split").and_then(Value::as_str).unwrap_or("-"),
        task.get("person_id").and_then(Value::as_str).unwrap_or("-")
    ));
    let seg_kind = task
        .get("segment_kind")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let profile_mode = rubric
        .pointer("/segmentation/mode")
        .and_then(Value::as_str)
        .unwrap_or("-");
    p(format!(
        "Segment kind: {seg_kind}   ·   Profile segmentation: {profile_mode}"
    ));
    let rep = task.get("rep").unwrap_or(&Value::Null);
    p(format!(
        "Window: {} ms .. {} ms (peak {} ms)  ·  primary {}: {}°..{}°",
        rep.get("start_ms").and_then(Value::as_u64).unwrap_or(0),
        rep.get("end_ms").and_then(Value::as_u64).unwrap_or(0),
        rep.get("peak_ms").and_then(Value::as_u64).unwrap_or(0),
        rep.get("primary_signal")
            .and_then(Value::as_str)
            .unwrap_or("-"),
        rep.get("primary_min_deg")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        rep.get("primary_max_deg")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
    ));
    p(format!(
        "Card SHA-256: {}",
        task.get("card_sha256")
            .and_then(Value::as_str)
            .unwrap_or("-")
    ));
    if let Some(warnings) = task
        .get("warnings")
        .and_then(Value::as_array)
        .filter(|w| !w.is_empty())
    {
        p(format!("Warnings: {:?}", warnings));
    }
    p("".to_string());
    let base = format!(
        "{}/api/label-tasks/{}/files",
        server_url.trim_end_matches('/'),
        encode_path_segment(rep_id)
    );
    p("Visual evidence (open in GUI/browser or press Download Card File):".to_string());
    p(format!("  grid:  {base}/grid.png"));
    p(format!("  chart: {base}/chart.png"));

    if let Some(m) = metrics {
        p("".to_string());
        p("Metrics (metrics.json):".to_string());
        if let Some(metrics_inner) = m.get("metrics") {
            p(format!(
                "  duration_ms: {}",
                metrics_inner
                    .get("duration_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ));
            p(format!(
                "  descent/ascent ms: {} / {}",
                metrics_inner
                    .get("descent_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                metrics_inner
                    .get("ascent_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ));
            p(format!(
                "  low_confidence_fraction: {:.3}",
                metrics_inner
                    .get("low_confidence_fraction")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
            ));
            if let Some(pa) = metrics_inner.get("per_angle").and_then(Value::as_object) {
                p("  Joint angles (min / max / range °):".to_string());
                for (k, v) in pa {
                    p(format!(
                        "    {k:<24} {:.1} / {:.1} / {:.1}",
                        v.get("min").and_then(Value::as_f64).unwrap_or(0.0),
                        v.get("max").and_then(Value::as_f64).unwrap_or(0.0),
                        v.get("range").and_then(Value::as_f64).unwrap_or(0.0),
                    ));
                }
            }
        }
        if let Some(kfs) = m.get("keyframes").and_then(Value::as_array) {
            p("  Keyframe tiles:".to_string());
            for k in kfs {
                p(format!(
                    "    tile {:>2}: frame {:>4} @ {:>6} ms  ({})",
                    k.get("tile").and_then(Value::as_u64).unwrap_or(0),
                    k.get("frame_index").and_then(Value::as_u64).unwrap_or(0),
                    k.get("timestamp_ms").and_then(Value::as_u64).unwrap_or(0),
                    k.get("phase").and_then(Value::as_str).unwrap_or("-"),
                ));
            }
        }
    }

    p("".to_string());
    p(format!(
        "Rubric {} (version {}):",
        rubric
            .get("exercise_id")
            .and_then(Value::as_str)
            .unwrap_or(""),
        rubric
            .get("rubric_version")
            .and_then(Value::as_str)
            .unwrap_or("")
    ));
    if let Some(code_faults) = task
        .pointer("/rubric/code_faults")
        .and_then(Value::as_array)
    {
        p("  Code-measured results on this card:".to_string());
        for cf in code_faults {
            p(format!(
                "    [{}] {} — {}",
                cf.get("verdict").and_then(Value::as_str).unwrap_or("-"),
                cf.get("fault_id").and_then(Value::as_str).unwrap_or("-"),
                clean_line(cf.get("reason").and_then(Value::as_str).unwrap_or("")),
            ));
        }
    }
    if let Some(faults) = rubric.get("faults").and_then(Value::as_array) {
        p("  Fault checklist:".to_string());
        for f in faults {
            let by = f.get("decided_by").and_then(Value::as_str).unwrap_or("?");
            let on = f
                .get("auto_label_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            p(format!(
                "    {:<20} [{}] {} — {}",
                f.get("id").and_then(Value::as_str).unwrap_or(""),
                by,
                if on { "enabled " } else { "DISABLED" },
                clean_line(f.get("title").and_then(Value::as_str).unwrap_or("")),
            ));
        }
    }
    out
}

/// Builds `build_agent_handoff_markdown` with explicit session/line context (ADR-038 v2).
pub fn build_agent_handoff_markdown_for(
    route: TuiRoute,
    pipeline: &Value,
    server_url: &str,
    session_id: &str,
    session_title: &str,
    line_id: &str,
    line_title: &str,
) -> String {
    handoff_with_context(route, pipeline, server_url, session_id, session_title, line_id, line_title)
}

/// Ready-to-paste AI-agent handoff prompt for the current screen (Desktop's `Ask AI agent` in TUI).
pub fn build_agent_handoff_markdown(route: TuiRoute, pipeline: &Value, server_url: &str) -> String {
    let session_id = pipeline
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let line_obj = pipeline.get("experiment_line").unwrap_or(&Value::Null);
    let line_id = pipeline
        .get("line_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| line_obj.get("line_id").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "line_0001".to_string());
    let line_title = line_obj
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    handoff_with_context(route, pipeline, server_url, &session_id, "", &line_id, &line_title)
}

const HANDOFF_CONTEXT_MAX_CHARS: usize = 1400;

fn truncate_handoff_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut truncated: String = value
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    truncated.push('…');
    truncated
}

fn handoff_text(value: &str, max_chars: usize) -> String {
    truncate_handoff_chars(&clean_line(value), max_chars)
}

fn handoff_json(value: &Value, max_chars: usize) -> String {
    handoff_text(
        &serde_json::to_string(value).unwrap_or_else(|_| "null".to_string()),
        max_chars,
    )
}

fn cap_handoff_context(essential: Vec<String>, optional: Vec<String>) -> String {
    let mut block = essential.join("\n");
    for line in optional {
        let candidate = format!("{block}\n{line}");
        if candidate.chars().count() <= HANDOFF_CONTEXT_MAX_CHARS {
            block = candidate;
        }
    }
    truncate_handoff_chars(&block, HANDOFF_CONTEXT_MAX_CHARS)
}

#[allow(clippy::too_many_arguments)]
fn handoff_with_context(
    route: TuiRoute,
    pipeline: &Value,
    server_url: &str,
    session_id: &str,
    session_title: &str,
    line_id: &str,
    line_title: &str,
) -> String {
    let next = pipeline.get("next_action").unwrap_or(&Value::Null);
    let next_reason = next
        .get("explanation")
        .and_then(Value::as_str)
        .unwrap_or("Inspect pipeline_status first.");
    let next_cmd = next
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("motions status");
    let next_tool = next
        .get("mcp_tool")
        .and_then(Value::as_str)
        .unwrap_or("pipeline_status");
    let next_step = next.get("step_id").and_then(Value::as_str).unwrap_or("");
    let steps = pipeline.get("steps").and_then(Value::as_array);
    let done_count = steps.map_or(0, |items| {
        items
            .iter()
            .filter(|step| step.get("done").and_then(Value::as_bool) == Some(true))
            .count()
    });
    let first_time_setup = matches!(route, TuiRoute::Train(TrainView::Overview))
        && steps.is_some()
        && done_count == 0
        && next_step == "seeing_model";

    let (focus_line, tools_line) = match route {
        TuiRoute::Train(TrainView::Overview) if first_time_setup => (
            "Help me with first-time motions-lab setup. Use the compact context, call `server_health` for readiness not present in the pipeline snapshot, explain what is ready/missing, and ask my goal, exercise(s), dataset location/licence, labeling preference, and whether clinician gold labels exist. Stop after a short plan; do not download, import, split, train, or promote without my confirmation.".to_string(),
            "server_health, pipeline_status, training_sessions_list, experiment_lines_list, models_catalog, models_list, videos_list".to_string(),
        ),
        TuiRoute::Train(TrainView::Overview) => (
            "Guide me through the 8-step pipeline from the compact next action above. Explain done/next, ask only for missing inputs, fetch task-specific details on demand, enforce licence/person splits, select on val/internal holdout, and confirm before irreversible actions. Compare line-scoped runs and verify the bundle; ask before load/promotion.".to_string(),
            "pipeline_status, server_health, current-step tools, jobs_wait, benchmark_get, runs_list, bundle_verify".to_string(),
        ),
        TuiRoute::Train(v) => {
            let step_id = v.step_id().unwrap_or("overview");
            let tools = match v.step_number() {
                1 => "models_catalog, models_list, models_download (wait=false), models_use".to_string(),
                2 => "videos_list, videos_import, dataset_import, videos_update".to_string(),
                3 => "extract_dots (skip_existing=true, wait=false), videos_dots_summary, jobs_wait".to_string(),
                4 => "splits_auto, videos_list, splits_lock (only after confirmation)".to_string(),
                5 => "reps_propose (keyframes=9, wait=false), reps_list, reps_inspect, jobs_wait".to_string(),
                6 => "rubrics_list, label_next_task (jpeg), label_submit, label_release, label_disputed; label_summary only if stale".to_string(),
                7 => "server_health, train_start (after confirmation), runs_combine, jobs_wait, benchmark_get, runs_list, runs_get (finalists only), runs_promote (after confirmation)".to_string(),
                _ => "bundle_verify, bundle_load (after confirmation), runs_list, runs_promote (after confirmation)".to_string(),
            };
            (format!("Help me work on Training Step {} ({}, step_id `{step_id}`) using the compact context and only the relevant tools.", v.step_number(), v.title()), tools)
        }
        TuiRoute::Testing => (
            "Help me evaluate local movement clips in the isolated Testing sandbox; clips must never enter Training. Never fall back silently to Angle Rules when ONNX is requested.".to_string(),
            "testing_videos_list, testing_videos_import (extract=true), testing_videos_extract, testing_videos_evaluate, bundle_verify".to_string(),
        ),
        TuiRoute::Settings(sv) => (
            format!("Help me configure motions-lab in Settings › {}. Use dry_run first for settings_set and ask before environment changes.", sv.label()),
            "settings_get, settings_schema, settings_set (dry_run first), server_health; environment/update tools only for the requested setting".to_string(),
        ),
        TuiRoute::Activity => (
            "Help me inspect background jobs and recent agent activity. Return compact status and fetch full logs only for the relevant job.".to_string(),
            "jobs_list, jobs_get, jobs_wait, jobs_cancel (after confirmation), agent_log".to_string(),
        ),
    };

    let session_id = if session_id.trim().is_empty() {
        pipeline.get("session_id").and_then(Value::as_str).unwrap_or("")
    } else {
        session_id
    };
    let session_display = if session_title.trim().is_empty() {
        session_id
    } else {
        session_title
    };
    let line_display = if line_title.trim().is_empty() {
        line_id
    } else {
        line_title
    };
    let session_uri = if session_id.is_empty() {
        "motions://training-sessions/<session_id>/context".to_string()
    } else {
        format!("motions://training-sessions/{session_id}/context")
    };
    let line_uri = if session_id.is_empty() {
        "motions://training-sessions/<session_id>/lines/<line_id>/context".to_string()
    } else {
        format!("motions://training-sessions/{session_id}/lines/{line_id}/context")
    };
    let safe_session_id = handoff_text(session_id, 80);
    let safe_line_id = handoff_text(line_id, 80);
    let next_args = handoff_json(next.get("mcp_args").unwrap_or(&Value::Null), 120);
    let essential = vec![
        "[Compact context — refresh only if stale]".to_string(),
        format!(
            "Context: session \"{}\" ({safe_session_id}) · line \"{}\" ({safe_line_id}).",
            handoff_text(session_display, 80),
            handoff_text(line_display, 80)
        ),
        format!(
            "Scope: training_sessions_get(session_id=\"{safe_session_id}\"); experiment_lines_get(line_id=\"{safe_line_id}\"); pass line_id to line-scoped tools."
        ),
        format!(
            "Pipeline next: {} [{}] Tool: `{}` args `{}`; CLI: `{}`.",
            handoff_text(next_reason, 160),
            handoff_text(next_step, 40),
            handoff_text(next_tool, 80),
            next_args,
            handoff_text(next_cmd, 120)
        ),
        format!(
            "Details on demand: {session_uri} · {line_uri}. Fetch only task-specific details; never dump all runs/reports."
        ),
        format!(
            "MCP endpoint: {}/mcp · Relevant tools: {}",
            server_url.trim_end_matches('/'),
            tools_line
        ),
    ];
    let mut optional = Vec::new();
    match route {
        TuiRoute::Train(TrainView::Step(6)) => {
            if let Some(counts) = pipeline.get("label_counts") {
                optional.push(format!("Queue snapshot: `{}`.", handoff_json(counts, 260)));
            }
        }
        TuiRoute::Train(TrainView::Step(7))
            if pipeline.get("label_counts").is_some()
                || pipeline.get("test_budget").is_some()
                || pipeline.get("run").is_some() =>
        {
            let facts = json!({
                "accepted_train": pipeline.pointer("/label_counts/accepted_train").cloned().unwrap_or(json!(0)),
                "accepted_test": pipeline.pointer("/label_counts/accepted_test").cloned().unwrap_or(json!(0)),
                "test_split_locked": pipeline.get("test_split_locked").cloned().unwrap_or(Value::Null),
                "test_budget": pipeline.get("test_budget").cloned().unwrap_or(Value::Null),
                "completed_runs": pipeline.pointer("/run/completed_runs").cloned().unwrap_or(json!(0)),
            });
            optional.push(format!("Train snapshot: `{}`.", handoff_json(&facts, 280)));
        }
        TuiRoute::Train(TrainView::Step(8)) if pipeline.get("run").is_some() => {
            let facts = json!({
                "active_run_id": pipeline.pointer("/run/active_run_id").cloned().unwrap_or(Value::Null),
                "latest_run_id": pipeline.pointer("/run/latest_run_id").cloned().unwrap_or(Value::Null),
                "completed_runs": pipeline.pointer("/run/completed_runs").cloned().unwrap_or(json!(0)),
            });
            optional.push(format!("Bundle snapshot: `{}`.", handoff_json(&facts, 240)));
        }
        TuiRoute::Train(TrainView::Overview) if first_time_setup => {
            optional.push(format!("Setup snapshot: {done_count}/8 steps done; call `server_health` for ffmpeg/Python/model/bundle readiness."));
        }
        TuiRoute::Train(TrainView::Overview)
            if pipeline.get("run").is_some() || pipeline.get("test_budget").is_some() =>
        {
            let facts = json!({
                "completed_runs": pipeline.pointer("/run/completed_runs").cloned().unwrap_or(json!(0)),
                "test_budget": pipeline.get("test_budget").cloned().unwrap_or(Value::Null),
            });
            optional.push(format!("Pipeline snapshot: `{}`.", handoff_json(&facts, 220)));
        }
        _ => {}
    }
    let context = cap_handoff_context(essential, optional);
    format!(
        "# motions-lab Agent Handoff — {}\n\n\
         Copy the prompt block below and paste it to your MCP-connected AI agent.\n\n\
         --- BEGIN PROMPT ---\n\
         {context}\n\n\
         {focus_line}\n\n\
         Working rules:\n\
         - Use the compact snapshot; refresh only stale/missing facts and read `motions_guide` only when needed.\n\
         - Confirm before irreversible/destructive actions; use `wait: false` + `jobs_wait`/`jobs_get` for slow jobs.\n\
         - Video stays on this machine; keep person-level splits strict and never fall back silently to Angle Rules.\n\
         --- END PROMPT ---\n",
        route.title(),
    )
}

// ---------------------------------------------------------------------------
// Action execution on the background worker thread
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ActionOutcome {
    pub id: ActionId,
    pub ok: bool,
    pub summary: String,
    pub detail_json: Option<Value>,
    pub viewer_title: Option<String>,
    pub refresh_needed: bool,
    pub switch_tab: Option<TuiTab>,
    pub switch_route: Option<TuiRoute>,
    pub next_form: Option<Box<NextFormData>>,
}

fn outcome_ok(summary: String, detail: Option<Value>, refresh: bool) -> ActionOutcome {
    ActionOutcome {
        id: ActionId::RefreshStatus,
        ok: true,
        summary,
        detail_json: detail,
        viewer_title: None,
        refresh_needed: refresh,
        switch_tab: None,
        switch_route: None,
        next_form: None,
    }
}

/// Converts an optional lease query from `LabelNext` into the dynamic per-fault form.
fn label_submit_form_outcome(
    action_id: ActionId,
    client: &Client,
    rep_id: &str,
    model_hint: &str,
    lease: Option<&Value>,
    route_on_open: Option<TuiRoute>,
) -> ActionOutcome {
    let base = format!("/api/label-tasks/{}/files", encode_path_segment(rep_id));
    let task = match client.get(&format!("{base}/task.json")) {
        Ok(t) => t,
        Err(e) => return err_outcome(action_id, err_text(&e)),
    };
    let metrics = client.get(&format!("{base}/metrics.json")).ok();
    let exercise = task
        .get("exercise_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let live_rubric = if !exercise.is_empty() {
        client
            .get(&format!("/api/rubrics/{}", encode_path_segment(exercise)))
            .ok()
    } else {
        None
    };
    let rubric = live_rubric
        .or_else(|| {
            task.get("rubric")
                .cloned()
                .filter(|r| r.get("faults").and_then(Value::as_array).is_some())
        })
        .unwrap_or_else(|| json!({ "faults": [], "rubric_version": "", "exercise_id": exercise }));

    let model = if model_hint.trim().is_empty() {
        "human:tui"
    } else {
        model_hint.trim()
    };
    let nf = build_label_submit_form(rep_id, model, &task, metrics.as_ref(), &rubric, lease);
    ActionOutcome {
        id: action_id,
        ok: true,
        summary: format!("Loaded {rep_id} for labeling — fill verdicts and press Enter."),
        detail_json: None,
        viewer_title: None,
        refresh_needed: false,
        switch_tab: None,
        switch_route: route_on_open,
        next_form: Some(Box::new(nf)),
    }
}

fn err_outcome(id: ActionId, msg: String) -> ActionOutcome {
    ActionOutcome {
        id,
        ok: false,
        summary: msg,
        detail_json: None,
        viewer_title: None,
        refresh_needed: false,
        switch_tab: None,
        switch_route: None,
        next_form: None,
    }
}

fn err_text(e: &ClientError) -> String {
    let j = e.to_json();
    let msg = j
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("request failed");
    let status = j.get("status").and_then(Value::as_u64).unwrap_or(0);
    let mut text = if status > 0 {
        format!("{msg} (HTTP {status})")
    } else {
        msg.to_string()
    };
    if let Some(reason) = j.get("reason_code").and_then(Value::as_str) {
        text.push_str(&format!(" [{reason}]"));
    }
    text
}

fn format_settings_schema_text(schema: &[Value]) -> String {
    let mut out = String::from("Editable Workbench Settings Schema (GET /api/settings/schema)\n\n");
    for entry in schema {
        let key = entry.get("key").and_then(Value::as_str).unwrap_or("?");
        let ty = entry.get("type").and_then(Value::as_str).unwrap_or("?");
        let min_s = entry
            .get("min")
            .filter(|v| !v.is_null())
            .map(|v| v.to_string())
            .unwrap_or("-inf".into());
        let max_s = entry
            .get("max")
            .filter(|v| !v.is_null())
            .map(|v| v.to_string())
            .unwrap_or("+inf".into());
        let def = entry
            .get("default")
            .map(|v| v.to_string())
            .unwrap_or_default();
        let desc = entry
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        out.push_str(&format!(
            "• {key} ({ty}, {min_s}..{max_s}, default={def})\n  {desc}\n"
        ));
        if let Some(opts) = entry.get("options").and_then(Value::as_array) {
            let names: Vec<&str> = opts.iter().filter_map(Value::as_str).collect();
            out.push_str(&format!("  options: {}\n", names.join(" | ")));
        }
    }
    out
}

fn format_rubric_text(r: &Value) -> String {
    let mut out = String::new();
    let mode = r
        .pointer("/segmentation/mode")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let contract = r
        .get("profile_contract")
        .and_then(Value::as_u64)
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    let source = r.get("source").and_then(Value::as_str).unwrap_or("-");
    out.push_str(&format!(
        "Rubric: {} (v{}) — {}\n{}\nSegmentation: {mode} · profile_contract: {contract} · source: {source}\n\nFaults (ID | decider | auto_label | title):\n",
        r.get("exercise_id").and_then(Value::as_str).unwrap_or("-"),
        r.get("rubric_version").and_then(Value::as_str).unwrap_or("-"),
        r.get("title").and_then(Value::as_str).unwrap_or("-"),
        r.get("summary").and_then(Value::as_str).unwrap_or(""),
    ));
    if let Some(faults) = r.get("faults").and_then(Value::as_array) {
        for f in faults {
            let on = f
                .get("auto_label_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            out.push_str(&format!(
                "\n• {}  [{}]  auto_label={}  {}",
                f.get("id").and_then(Value::as_str).unwrap_or("-"),
                f.get("decided_by").and_then(Value::as_str).unwrap_or("-"),
                if on { "on" } else { "off" },
                f.get("title").and_then(Value::as_str).unwrap_or("-"),
            ));
            let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
            if !desc.trim().is_empty() {
                out.push_str(&format!("\n    {}", clean_line(desc)));
            }
        }
    }
    out
}

fn format_agent_log_text(v: &Value) -> String {
    let arr = v.as_array().cloned().unwrap_or_else(|| {
        v.get("entries")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    });
    let mut out = format!("Agent Audit Log ({} entries, newest first)\n\n", arr.len());
    for e in arr.iter().take(200) {
        let actor = e.get("actor").and_then(Value::as_str).unwrap_or("-");
        let method = e.get("method").and_then(Value::as_str).unwrap_or("");
        let path = e.get("path").and_then(Value::as_str).unwrap_or("");
        let status = e
            .get("status")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        let summary = e.get("summary").and_then(Value::as_str).unwrap_or("");
        out.push_str(&format!(
            "• [{status}] {actor}  {method} {path}  {summary}\n"
        ));
    }
    out
}

fn local_mcp_clients_fallback(server_url: &str) -> Value {
    let env = mcp_install::PlatformEnv::current();
    let clients = mcp_install::list_client_statuses_for_server(&env, Some(server_url));
    let detected = clients.iter().filter(|c| c.detected).count();
    let installed = clients.iter().filter(|c| c.installed).count();
    let unhealthy = clients.iter().filter(|c| c.installed && !c.healthy).count();
    json!({
        "os": env.os,
        "motions_bin": mcp_install::resolve_motions_binary(),
        "cli_available": true,
        "default_transport": "stdio",
        "server_url": server_url,
        "mcp_http_url": format!("{}/mcp", server_url.trim_end_matches('/')),
        "detected_count": detected,
        "installed_count": installed,
        "unhealthy_count": unhealthy,
        "clients": clients,
        "offline_local": true,
    })
}

/// Executes one action against the server or local helpers.
pub fn execute_action(
    client: &Client,
    server_url: &str,
    autostart_cfg: &autostart::AutostartConfig,
    id: ActionId,
    values: &BTreeMap<String, String>,
) -> ActionOutcome {
    let ok_msg = |summary: String, detail: Option<Value>, refresh: bool| {
        let mut o = outcome_ok(summary, detail, refresh);
        o.id = id;
        o
    };
    let ok_view = |title: &'static str, summary: String, detail: Value| {
        let mut o = outcome_ok(summary, Some(detail), false);
        o.id = id;
        o.viewer_title = Some(title.to_string());
        o
    };
    let err_msg = |msg: String| ActionOutcome {
        id,
        ok: false,
        summary: msg,
        detail_json: None,
        viewer_title: None,
        refresh_needed: false,
        switch_tab: None,
        switch_route: None,
        next_form: None,
    };
    if let Err(msg) = validate_form_values(&get_action_for_values(id, values), values) {
        return err_msg(msg);
    }

    match id {
        ActionId::RefreshStatus => ok_msg("Refreshed workspace state.".into(), None, true),
        ActionId::ShowHealth => match client.get("/api/health") {
            Ok(v) => ok_view("Server Health", "Loaded /api/health.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::ProjectIndex => match client.get("/api/index") {
            Ok(v) => ok_view("Project Index", "Loaded project_index.json.".into(), v),
            Err(e) => err_msg(err_text(&e)),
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
                err_msg(format!(
                    "Could not launch GUI/browser automatically. Open {server_url}"
                ))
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
        ActionId::AskAgent => {
            let route_name = val(values, "_ctx_route");
            let route =
                TuiRoute::from_name(route_name).unwrap_or(TuiRoute::Train(TrainView::Overview));
            let requested_line = val(values, "_ctx_line_id");
            let line_id = if requested_line.trim().is_empty() {
                "line_0001".to_string()
            } else {
                requested_line.to_string()
            };
            match client.get_with_query(
                "/api/pipeline/status",
                &[("line_id", line_id.as_str())],
            ) {
                Ok(p) => {
                    let md = build_agent_handoff_markdown_for(
                        route,
                        &p,
                        server_url,
                        val(values, "_ctx_session_id"),
                        val(values, "_ctx_session_title"),
                        &line_id,
                        val(values, "_ctx_line_title"),
                    );
                    ok_view(
                        "AI Agent Handoff Prompt",
                        "Ready-to-copy AI agent prompt prepared.".into(),
                        Value::String(md),
                    )
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SessionsList => match client.get("/api/training-sessions") {
            Ok(v) => ok_view("Training Sessions", "Loaded training sessions.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::SessionsGet => match client.get(&format!(
            "/api/training-sessions/{}",
            encode_path_segment(val(values, "session_id"))
        )) {
            Ok(v) => ok_view("Training Session", "Loaded training session.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::SessionsOpen => match client.post(
            &format!(
                "/api/training-sessions/{}/open-info",
                encode_path_segment(val(values, "session_id"))
            ),
            &json!({}),
        ) {
            Ok(v) => ok_view("Training Session Open Info", "Loaded launch info (no engine started/stopped).".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::SessionCreate => {
            let mut body = json!({ "title": val(values, "title") });
            if !val(values, "notes").is_empty() {
                body["notes"] = json!(val(values, "notes"));
            }
            match client.post("/api/training-sessions", &body) {
                Ok(v) => ok_msg("Created training session (connection not switched).".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SessionContext => match client.get(&format!(
            "/api/training-sessions/{}/context",
            encode_path_segment(val(values, "session_id"))
        )) {
            Ok(v) => ok_view("Training Session Context", "Loaded training session context.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::SessionUpdate => {
            let has_updates = [
                "title",
                "status",
                "notes",
                "purge",
                "purge_confirm",
                "maintenance",
            ]
            .iter()
            .any(|k| !val(values, k).is_empty());
            if !has_updates {
                return err_msg(
                    "No fields to update — change title, status, notes, purge, or maintenance."
                        .into(),
                );
            }
            let mut body = Map::new();
            for k in ["title", "status", "notes"] {
                let v = val(values, k);
                body.insert(
                    k.to_string(),
                    if v.is_empty() { Value::Null } else { json!(v) },
                );
            }
            for k in ["purge", "purge_confirm", "maintenance"] {
                let v = val(values, k);
                body.insert(
                    k.to_string(),
                    if v.is_empty() { Value::Null } else { json!(v) },
                );
            }
            match client.patch(
                &format!("/api/training-sessions/{}", encode_path_segment(val(values, "session_id"))),
                &Value::Object(body),
            ) {
                Ok(v) => ok_msg("Updated training session.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LinesList => {
            let query: Vec<(&str, &str)> = if val(values, "status").is_empty() {
                vec![]
            } else {
                vec![("status", val(values, "status"))]
            };
            match client.get_with_query("/api/experiment-lines", &query) {
                Ok(v) => ok_view("Experiment Lines", "Loaded experiment lines.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LinesGet => match client.get(&format!(
            "/api/experiment-lines/{}",
            encode_path_segment(val(values, "line_id"))
        )) {
            Ok(v) => ok_view("Experiment Line", "Loaded experiment line.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::LineCreate => {
            let mut body = json!({ "title": val(values, "title") });
            for (k, key) in [
                ("goal", "goal"),
                ("data_mode", "data_mode"),
                ("working_brief", "working_brief"),
                ("next_action", "next_action"),
                ("rationale", "rationale"),
            ] {
                if !val(values, k).is_empty() {
                    body[key] = json!(val(values, k));
                }
            }
            let bases: Vec<String> = val(values, "base_run_ids")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !bases.is_empty() {
                body["base_run_ids"] = json!(bases);
            }
            for key in ["data_scope", "recipe"] {
                let raw = val(values, key);
                if !raw.is_empty()
                    && let Ok(v) = crate::parse_json_or_at_file(raw, key)
                {
                    body[key] = v;
                }
            }
            match client.post("/api/experiment-lines", &body) {
                Ok(v) => ok_msg("Created experiment line.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LineContext => match client.get(&format!(
            "/api/experiment-lines/{}/context",
            encode_path_segment(val(values, "line_id"))
        )) {
            Ok(v) => ok_view("Experiment Line Context", "Loaded experiment line context.".into(), v),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::LineUpdate => {
            if is_true(values, "clear_outcome") && !val(values, "outcome").is_empty() {
                return err_msg("--clear-outcome conflicts with --outcome; clear one first.".into());
            }
            let mut body = Map::new();
            for (k, key) in [
                ("title", "title"),
                ("goal", "goal"),
                ("status", "status"),
                ("outcome", "outcome"),
                ("working_brief", "working_brief"),
                ("next_action", "next_action"),
                ("rationale", "decision_rationale"),
                ("strategy", "decision_strategy"),
            ] {
                if !val(values, k).is_empty() {
                    body.insert(key.to_string(), json!(val(values, k)));
                }
            }
            if is_true(values, "clear_outcome") {
                body.remove("outcome");
                body.insert("clear_outcome".to_string(), json!(true));
            }
            let evidence: Vec<String> = val(values, "evidence_run_ids")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !evidence.is_empty() {
                body.insert("decision_evidence_run_ids".to_string(), json!(evidence));
            }
            for key in ["data_scope", "recipe"] {
                let raw = val(values, key);
                if !raw.is_empty()
                    && let Ok(v) = crate::parse_json_or_at_file(raw, key)
                {
                    body.insert(key.to_string(), v);
                }
            }
            if body.is_empty() {
                return err_msg("No fields to update — change at least one field or add a decision.".into());
            }
            match client.patch(
                &format!("/api/experiment-lines/{}", encode_path_segment(val(values, "line_id"))),
                &Value::Object(body),
            ) {
                Ok(v) => ok_msg("Updated experiment line.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LineDelete => match client.delete(&format!(
            "/api/experiment-lines/{}",
            encode_path_segment(val(values, "line_id"))
        )) {
            Ok(v) => ok_msg("Deleted experiment line.".into(), Some(v), true),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::AgentLog => {
            let limit = val(values, "limit").parse::<usize>().unwrap_or(50);
            match client.get_with_query("/api/agent-log", &[("limit", &limit.to_string())]) {
                Ok(v) => ok_view(
                    "Agent Audit Log",
                    "Loaded agent audit log.".into(),
                    Value::String(format_agent_log_text(&v)),
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }

        // Step 1 · Models
        ActionId::ModelDownload => {
            let cid = val(values, "catalog_id");
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/models/download", &json!({ "model_id": cid })),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => {
                    let msg = if wait {
                        format!("Seeing model {cid} download finished.")
                    } else {
                        format!(
                            "Started seeing model download for {cid} — watch live job strip (cancels via Activity)."
                        )
                    };
                    ok_msg(msg, Some(v), true)
                }
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Model download failed.")
                        .to_string(),
                ),
            }
        }
        ActionId::ModelRegister => {
            let mid = val(values, "model_id");
            let lp = val(values, "local_path");
            let name = if val(values, "name").is_empty() {
                mid
            } else {
                val(values, "name")
            };
            let mut body = json!({
                "model_id": mid,
                "name": name,
                "local_path": lp,
                "skeleton_id": if val(values, "skeleton_id").is_empty() { "coco17" } else { val(values, "skeleton_id") },
                "licence": if val(values, "licence").is_empty() { "Apache-2.0" } else { val(values, "licence") },
                "commercial_ok": is_true(values, "commercial_ok"),
            });
            if !val(values, "expected_sha256").is_empty() {
                body["expected_sha256"] = json!(val(values, "expected_sha256"));
            }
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
                    _ => {
                        return err_msg(
                            "Input shape must be 4 comma-separated integers (e.g. 1,192,192,3)."
                                .into(),
                        );
                    }
                }
            }
            if !val(values, "joint_map").is_empty() {
                match crate::parse_joint_map_arg(val(values, "joint_map")) {
                    Ok(v) => body["joint_map"] = v,
                    Err(e) => return err_msg(e),
                }
            }
            if !val(values, "source_keypoint_count").is_empty() {
                match val(values, "source_keypoint_count").parse::<usize>() {
                    Ok(n) if n >= 1 => body["source_keypoint_count"] = json!(n),
                    _ => return err_msg("source_keypoint_count must be an integer >= 1.".into()),
                }
            }
            match client.post("/api/models/register", &body) {
                Ok(v) => ok_msg(
                    format!("Registered seeing model {mid} and set it active."),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ModelUse => match client.put(
            "/api/models/active",
            &json!({ "model_id": val(values, "model_id") }),
        ) {
            Ok(v) => ok_msg(
                format!("Active seeing model set to {}.", val(values, "model_id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },

        ActionId::Shootout => {
            let clips: Vec<PathBuf> = val(values, "clips")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect();
            let models: Vec<PathBuf> = val(values, "pose_models")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect();
            if clips.is_empty() || models.is_empty() {
                return err_msg("Shootout needs at least one clip path and one pose ONNX path (comma-separated).".into());
            }
            let max_frames = if val(values, "max_frames").is_empty() {
                None
            } else {
                val(values, "max_frames").parse::<usize>().ok()
            };
            let out_path = if val(values, "out").is_empty() {
                None
            } else {
                Some(PathBuf::from(val(values, "out")))
            };
            let (cls, v) =
                crate::run_local_shootout(&clips, &models, out_path.as_deref(), max_frames);
            if cls == motions_workbench::ExitClass::Success {
                ok_view(
                    "Seeing-Model Shootout Results",
                    "Shootout completed.".into(),
                    v,
                )
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Shootout failed — see JSON output.")
                        .to_string(),
                )
            }
        }

        // Step 2 · Videos
        ActionId::VideosImport => {
            let mut body = json!({
                "path": val(values, "path"),
                "person_id": val(values, "person_id"),
                "exercise_id": val(values, "exercise_id"),
                "is_reference": is_true(values, "is_reference"),
                "commercial_ok": is_true(values, "commercial_ok"),
                "skip_existing": is_true(values, "skip_existing"),
            });
            for k in ["camera_view", "dataset", "licence"] {
                if !val(values, k).is_empty() {
                    body[k] = json!(val(values, k));
                }
            }
            match client.post("/api/videos/import", &body) {
                Ok(v) => {
                    if v.get("skipped").and_then(Value::as_bool) == Some(true) {
                        ok_msg(
                            "Path already imported — skipped cleanly.".into(),
                            Some(v),
                            true,
                        )
                    } else {
                        ok_msg(
                            format!("Imported {}.", v["video_id"].as_str().unwrap_or("video")),
                            Some(v),
                            true,
                        )
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::DatasetImport => {
            let manifest = val(values, "manifest");
            let skip_missing = is_true(values, "skip_missing");
            match client.post(
                "/api/datasets/import",
                &json!({ "manifest_path": manifest, "skip_missing": skip_missing }),
            ) {
                Ok(v) => {
                    let count = |k: &str| {
                        v.get(k)
                            .and_then(Value::as_array)
                            .map(|a| a.len())
                            .or_else(|| v.get(k).and_then(Value::as_u64).map(|n| n as usize))
                            .unwrap_or(0)
                    };
                    let mut o = ok_view(
                        "Dataset Import Result",
                        format!(
                            "Dataset import: {} imported, {} already present skipped, {} missing skipped.",
                            count("imported"),
                            count("skipped"),
                            count("skipped_missing")
                        ),
                        v,
                    );
                    o.refresh_needed = true;
                    o
                }
                Err(e) => {
                    let mut o = err_msg(err_text(&e));
                    o.detail_json = Some(e.to_json());
                    o
                }
            }
        }
        ActionId::VideosUpdate => {
            let vid = val(values, "id");
            let mut body = Map::new();
            for k in [
                "person_id",
                "exercise_id",
                "split",
                "camera_view",
                "dataset",
                "licence",
            ] {
                if !val(values, k).is_empty() {
                    body.insert(k.to_string(), json!(val(values, k)));
                }
            }
            if is_true(values, "clear_tags") {
                body.insert("tags".to_string(), json!(Vec::<String>::new()));
            } else {
                let tags = crate::parse_csv_tags(val(values, "tags"));
                if !tags.is_empty() {
                    body.insert("tags".to_string(), json!(tags));
                }
            }
            for k in ["is_reference", "commercial_ok"] {
                let v = val(values, k);
                if v == "true" || v == "false" {
                    body.insert(k.to_string(), json!(v == "true"));
                }
            }
            if body.is_empty() {
                return err_msg(
                    "No fields to update — change at least one field away from blank/keep.".into(),
                );
            }
            match client.patch(
                &format!("/api/videos/{}", encode_path_segment(vid)),
                &Value::Object(body),
            ) {
                Ok(v) => ok_msg(format!("Updated video {vid}."), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::VideosDelete => match client.delete(&format!(
            "/api/videos/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => ok_msg(
                format!("Deleted video {}.", val(values, "id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },

        // Step 3 · Body Dots
        ActionId::VideosDotsSummary => {
            match client.get(&format!(
                "/api/videos/{}/dots/summary",
                encode_path_segment(val(values, "id"))
            )) {
                Ok(v) => ok_view(
                    "Dot Table Summary",
                    format!("Loaded dots summary for {}.", val(values, "id")),
                    v,
                ),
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
            if !val(values, "pose_model_path").is_empty() {
                body.insert(
                    "pose_model_path".to_string(),
                    json!(val(values, "pose_model_path")),
                );
            }
            if !val(values, "pose_model_id").is_empty() {
                body.insert(
                    "pose_model_id".to_string(),
                    json!(val(values, "pose_model_id")),
                );
            }
            if is_true(values, "reextract_mismatched") {
                body.insert("reextract_mismatched".to_string(), json!(true));
            }
            if is_true(values, "skip_existing") {
                body.insert("skip_existing".to_string(), json!(true));
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/extract", &Value::Object(body)),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        "Body-dot extraction finished.".into()
                    } else {
                        "Started body-dot extraction job (staying on this screen — see live job bar).".into()
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Extraction failed.")
                        .to_string(),
                ),
            }
        }
        ActionId::DotsImport => {
            let video_id = val(values, "video_id");
            let file = PathBuf::from(val(values, "file"));
            let wait = is_true(values, "wait");
            let (cls, v) = crate::run_dots_import(client, video_id, &file, wait, 3600);
            if cls == motions_workbench::ExitClass::Success {
                ok_msg(
                    if wait {
                        "External landmarks imported.".into()
                    } else {
                        "Started landmark import job (see live job bar).".into()
                    },
                    Some(v),
                    true,
                )
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Landmark import failed.")
                        .to_string(),
                )
            }
        }

        // Step 4 · Splits
        ActionId::SplitsAuto => {
            let mut body = Map::new();
            for (k, is_float) in [("train_ratio", true), ("val_ratio", true), ("seed", false)] {
                if !val(values, k).is_empty() {
                    if is_float {
                        match val(values, k).parse::<f32>() {
                            Ok(n) if n.is_finite() => {
                                body.insert(k.to_string(), json!(n));
                            }
                            _ => return err_msg(format!("Invalid {k} number.")),
                        }
                    } else {
                        match val(values, k).parse::<u64>() {
                            Ok(n) => {
                                body.insert(k.to_string(), json!(n));
                            }
                            Err(_) => return err_msg(format!("Invalid {k} integer.")),
                        }
                    }
                }
            }
            match client.post("/api/splits/auto", &Value::Object(body)) {
                Ok(v) => ok_msg(
                    "Assigned person-level train/val/test splits.".into(),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SplitsLock => match client.post("/api/splits/lock", &json!({})) {
            Ok(v) => ok_msg("Locked test split.".into(), Some(v), true),
            Err(e) => err_msg(err_text(&e)),
        },

        // Step 5 · Rep Cards
        ActionId::RepsPropose => {
            let mut body = Map::new();
            if !val(values, "video_id").is_empty() {
                body.insert("video_id".to_string(), json!(val(values, "video_id")));
            }
            let ids: Vec<String> = val(values, "video_ids")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if !ids.is_empty() {
                body.insert("video_ids".to_string(), json!(ids));
            }
            if !val(values, "keyframes").is_empty() {
                match val(values, "keyframes").parse::<usize>() {
                    Ok(n) => {
                        body.insert("keyframes".to_string(), json!(n));
                    }
                    Err(_) => {
                        return err_msg("Keyframes must be an integer between 5 and 12.".into());
                    }
                }
            }
            for (key, label) in [("segmentation", "segmentation"), ("intervals", "intervals")] {
                let raw = val(values, key);
                if raw.is_empty() {
                    continue;
                }
                match crate::parse_json_or_at_file(raw, label) {
                    Ok(v @ Value::Object(_)) => {
                        body.insert(key.to_string(), v);
                    }
                    Ok(_) => return err_msg(format!("{label} must be a JSON object.")),
                    Err(e) => return err_msg(e),
                }
            }
            body.insert("overwrite".to_string(), json!(is_true(values, "overwrite")));
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/reps", &Value::Object(body)),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        "Rep task-card proposal finished.".into()
                    } else {
                        "Started rep task-card job (watch live job strip; press r or auto-refresh to update cards).".into()
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Rep proposal failed.")
                        .to_string(),
                ),
            }
        }
        ActionId::RepsList => {
            let limit_s = val(values, "limit")
                .parse::<usize>()
                .unwrap_or(50)
                .to_string();
            let mut q: Vec<(&str, &str)> = vec![("limit", limit_s.as_str())];
            for (k, qk) in [
                ("video_id", "video_id"),
                ("exercise_id", "exercise_id"),
                ("split", "split"),
            ] {
                let v = val(values, k);
                if !v.is_empty() {
                    q.push((qk, v));
                }
            }
            match client.get_with_query("/api/reps", &q) {
                Ok(v) => ok_view("Rep Task Cards", "Loaded rep task cards.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RepsInspect => {
            let rid = val(values, "rep_id");
            let include_metrics = is_true(values, "include_metrics");
            let include_signals = is_true(values, "include_signals");
            let include_labels = is_true(values, "include_labels");
            if !rid.is_empty() {
                let q = [
                    ("include_images", "false".to_string()),
                    ("include_metrics", include_metrics.to_string()),
                    ("include_signals", include_signals.to_string()),
                    ("include_labels", include_labels.to_string()),
                ];
                let q: Vec<(&str, &str)> = q.iter().map(|(k, v)| (*k, v.as_str())).collect();
                let resp = match client
                    .get_with_query(&format!("/api/reps/{}", encode_path_segment(rid)), &q)
                {
                    Ok(v) => v,
                    Err(e) => return err_msg(err_text(&e)),
                };
                let task = resp.get("task").cloned().unwrap_or(Value::Null);
                let metrics = if include_metrics {
                    resp.get("metrics").cloned()
                } else {
                    None
                };
                let exercise = task
                    .get("exercise_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let rubric = client
                    .get(&format!("/api/rubrics/{}", encode_path_segment(exercise)))
                    .ok()
                    .or_else(|| resp.get("rubric").cloned().filter(|v| !v.is_null()))
                    .or_else(|| task.get("rubric").cloned())
                    .unwrap_or(json!({}));
                let mut text =
                    format_rep_inspection(rid, &task, metrics.as_ref(), &rubric, server_url);
                if let Some(signals) = resp.get("signals") {
                    text.push_str(&format!(
                        "\nSignals: {}\n",
                        serde_json::to_string_pretty(signals).unwrap_or_default()
                    ));
                }
                if let Some(labels) = resp.get("labels") {
                    text.push_str(&format!(
                        "\nOverlapping labels: {}\n",
                        serde_json::to_string_pretty(labels).unwrap_or_default()
                    ));
                }
                ok_view(
                    "Rep Card Inspection",
                    format!("Loaded card {rid} (no lease taken)."),
                    Value::String(text),
                )
            } else {
                let vid = val(values, "video_id");
                let start = val(values, "start_ms").parse::<u64>();
                let end = val(values, "end_ms").parse::<u64>();
                let (Ok(start_ms), Ok(end_ms)) = (start, end) else {
                    return err_msg(
                        "Interval inspection needs video_id, start_ms and end_ms (integers)."
                            .into(),
                    );
                };
                if vid.is_empty() {
                    return err_msg(
                        "Interval inspection needs video_id, start_ms and end_ms.".into(),
                    );
                }
                let mut body = json!({
                    "video_id": vid,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "inline": false,
                    "include_signals": include_signals,
                    "include_labels": include_labels,
                });
                if !val(values, "keyframes").is_empty() {
                    match val(values, "keyframes").parse::<usize>() {
                        Ok(n) => body["keyframes"] = json!(n),
                        Err(_) => return err_msg("keyframes must be a positive integer.".into()),
                    }
                }
                match client.post("/api/intervals/inspect", &body) {
                    Ok(v) => ok_view(
                        "Interval Inspection",
                        format!("Inspected {vid} {start_ms}–{end_ms} ms (no lease taken)."),
                        v,
                    ),
                    Err(e) => err_msg(err_text(&e)),
                }
            }
        }
        ActionId::RepsFile => {
            let rid = val(values, "rep_id");
            let name = if val(values, "name").is_empty() {
                "grid.png"
            } else {
                val(values, "name")
            };
            let out_str = if val(values, "out").is_empty() {
                format!("./{rid}/{name}")
            } else {
                val(values, "out").to_string()
            };
            let out_path = PathBuf::from(&out_str);
            let path = format!(
                "/api/label-tasks/{}/files/{}",
                encode_path_segment(rid),
                encode_path_segment(name)
            );
            match client.download_to_file(&path, &out_path) {
                Ok(info) => {
                    let bytes = info.get("bytes").and_then(Value::as_u64).unwrap_or(0);
                    ok_msg(
                        format!("Saved {name} to {out_str} ({bytes} bytes)."),
                        Some(info),
                        false,
                    )
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }

        ActionId::SignalsCompute => {
            let video_id = val(values, "video_id");
            if video_id.is_empty() {
                return err_msg("Video ID is required for signals compute.".into());
            }
            let signals = match crate::parse_json_or_at_file(val(values, "signals"), "signals") {
                Ok(v @ Value::Array(_)) => v,
                Ok(_) => {
                    return err_msg("signals must be a JSON array of SignalSpec objects.".into());
                }
                Err(e) => return err_msg(e),
            };
            let mut body = json!({ "video_id": video_id, "signals": signals });
            if !val(values, "max_points").is_empty() {
                match val(values, "max_points").parse::<usize>() {
                    Ok(n) => body["max_points"] = json!(n),
                    Err(_) => {
                        return err_msg("max_points must be a positive integer (1..=1000).".into());
                    }
                }
            }
            if is_true(values, "compare_reference") {
                body["compare_reference"] = json!(true);
            }
            if !val(values, "reference_segment_id").is_empty() {
                body["reference_segment_id"] = json!(val(values, "reference_segment_id"));
            }
            match client.post("/api/signals/compute", &body) {
                Ok(v) => ok_view(
                    "Signal Curves",
                    format!("Computed signal curves for {video_id}."),
                    v,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }

        // Step 6 · Labels & Rubrics
        ActionId::LabelNext => {
            let model = val(values, "model");
            if model.is_empty() {
                return err_msg("Reviewer model name is required for label next.".into());
            }
            let mut q: Vec<(&str, &str)> = vec![("model", model)];
            if !val(values, "exercise_id").is_empty() {
                q.push(("exercise_id", val(values, "exercise_id")));
            }
            if !val(values, "split").is_empty() {
                q.push(("split", val(values, "split")));
            }
            let tags_owned = crate::parse_csv_tags(val(values, "tags")).join(",");
            if !tags_owned.is_empty() {
                q.push(("tags", tags_owned.as_str()));
            }
            match client.get_with_query("/api/label-tasks/next", &q) {
                Ok(resp) => {
                    let rid = resp
                        .pointer("/lease/rep_id")
                        .and_then(Value::as_str)
                        .or_else(|| resp.pointer("/task/rep_id").and_then(Value::as_str));
                    if let Some(rid) = rid {
                        let lease = resp.get("lease");
                        let lease_model = lease
                            .and_then(|l| l.get("model"))
                            .and_then(Value::as_str)
                            .unwrap_or(model);
                        let mut out = label_submit_form_outcome(
                            id,
                            client,
                            rid,
                            lease_model,
                            lease,
                            Some(TuiRoute::Train(TrainView::Step(6))),
                        );
                        out.refresh_needed = true;
                        out
                    } else {
                        ok_view(
                            "Label Queue Empty — Diagnostics",
                            "No leasable rep card right now — see diagnostics.".into(),
                            resp,
                        )
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelSubmit => {
            if values.contains_key("_ctx_faults") || !val(values, "faults_json").is_empty() {
                let rep_id = val(values, "rep_id");
                let body = match label_submit_body_from_values(values) {
                    Ok(b) => b,
                    Err(msg) => return err_msg(msg),
                };
                if values.get("_ctx_faults").is_some()
                    && let Err(msg) = validate_form_values(&label_submit_base_spec(vec![]), values)
                {
                    return err_msg(msg);
                }
                match client.post(
                    &format!("/api/label-tasks/{}/submit", encode_path_segment(rep_id)),
                    &body,
                ) {
                    Ok(v) => {
                        let status = v
                            .get("status")
                            .and_then(Value::as_str)
                            .or_else(|| v.pointer("/label/status").and_then(Value::as_str))
                            .unwrap_or("submitted");
                        let contra = v
                            .get("contradictions")
                            .and_then(Value::as_array)
                            .map(|a| a.len())
                            .unwrap_or(0);
                        let mut msg = format!("Submitted label for {rep_id} → {status}.");
                        if contra > 0 {
                            msg.push_str(&format!(" ({contra} code contradiction(s) flagged)"));
                        }
                        ok_msg(msg, Some(v), true)
                    }
                    Err(e) => {
                        let j = e.to_json();
                        let extra = j
                            .get("validation_errors")
                            .and_then(Value::as_array)
                            .and_then(|a| a.first())
                            .and_then(Value::as_str);
                        let msg = match extra {
                            Some(first) => format!(
                                "{}: {first}",
                                j.get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("submission rejected")
                            ),
                            None => err_text(&e),
                        };
                        err_msg(msg)
                    }
                }
            } else {
                label_submit_form_outcome(
                    id,
                    client,
                    val(values, "rep_id"),
                    if val(values, "model").is_empty() {
                        "human:tui"
                    } else {
                        val(values, "model")
                    },
                    None,
                    None,
                )
            }
        }
        ActionId::LabelCreate => {
            let s = val(values, "start_ms").parse::<u64>();
            let e = val(values, "end_ms").parse::<u64>();
            let (Ok(start_ms), Ok(end_ms)) = (s, e) else {
                return err_msg(
                    "start_ms and end_ms must be non-negative integers (milliseconds).".into(),
                );
            };
            let fj: Vec<String> = val(values, "fault_joints")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let fv_raw = val(values, "fault_verdicts");
            let status = val(values, "status");
            let (cls, v) = crate::run_labels_create(
                client,
                val(values, "video_id"),
                Some(val(values, "person_id")),
                Some(val(values, "exercise_id")),
                start_ms,
                end_ms,
                val(values, "quality"),
                &fj,
                (!fv_raw.is_empty()).then_some(fv_raw),
                val(values, "notes"),
                (!status.is_empty()).then_some(status),
            );
            if cls == motions_workbench::ExitClass::Success {
                let lid = v.get("label_id").and_then(Value::as_str).unwrap_or("");
                let st = v.get("status").and_then(Value::as_str).unwrap_or("created");
                ok_msg(
                    format!("Created {st} label {lid} ({}–{} ms).", start_ms, end_ms),
                    Some(v),
                    true,
                )
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Label creation failed.")
                        .to_string(),
                )
            }
        }
        ActionId::LabelsTag => {
            let ids = crate::parse_csv_tags(val(values, "label_ids"));
            let add = crate::parse_csv_tags(val(values, "add"));
            let remove = crate::parse_csv_tags(val(values, "remove"));
            let set = crate::parse_csv_tags(val(values, "set"));
            let set_opt = (!set.is_empty()).then_some(set.as_slice());
            let (cls, v) = crate::run_labels_tag(
                client,
                &ids,
                Some(add.as_slice()),
                Some(remove.as_slice()),
                set_opt,
            );
            if cls == motions_workbench::ExitClass::Success {
                let updated = v
                    .get("updated")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                let failed = v
                    .get("errors")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                let summary = if failed > 0 {
                    format!("Updated tags on {updated} label(s); {failed} failed — see details.")
                } else {
                    format!("Updated tags on {updated} label(s).")
                };
                let mut o = ok_msg(summary, Some(v), true);
                if failed > 0 {
                    o.ok = false;
                }
                o
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Label tag update failed.")
                        .to_string(),
                )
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
            if !val(values, "fault_verdicts").is_empty() {
                match crate::parse_fault_verdicts_arg(val(values, "fault_verdicts")) {
                    Ok(arr) => body["fault_verdicts"] = arr,
                    Err(msg) => return err_msg(msg),
                }
            }
            match client.post(
                &format!("/api/labels/{}/resolve", encode_path_segment(lid)),
                &body,
            ) {
                Ok(v) => ok_msg(
                    format!("Resolved label {lid} as {}.", val(values, "status")),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelRelease => {
            let rid = val(values, "rep_id");
            let mut body = Map::new();
            if !val(values, "model").is_empty() {
                body.insert("model".to_string(), json!(val(values, "model")));
            }
            match client.post(
                &format!("/api/label-tasks/{}/release", encode_path_segment(rid)),
                &Value::Object(body),
            ) {
                Ok(v) => {
                    let rel = v.get("released").and_then(Value::as_bool).unwrap_or(false);
                    ok_msg(
                        if rel {
                            format!("Released lease on {rid}.")
                        } else {
                            format!("No matching active lease on {rid} to release.")
                        },
                        Some(v),
                        true,
                    )
                }
                Err(e) => err_msg(err_text(&e)),
            }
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
            let tags = crate::parse_csv_tags(val(values, "tags"));
            if !tags.is_empty() {
                body["tags"] = json!(tags);
            }
            for k in ["max_tasks", "max_retries", "delay_ms"] {
                if !val(values, k).is_empty() {
                    match val(values, k).parse::<u64>() {
                        Ok(n) => body[k] = json!(n),
                        Err(_) => return err_msg(format!("{k} must be a non-negative integer.")),
                    }
                }
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/autolabel", &body),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        "Batch auto-labeler finished.".into()
                    } else {
                        "Started batch auto-labeler job.".into()
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Auto-label failed.")
                        .to_string(),
                ),
            }
        }
        ActionId::LabelImportGold => match client.post(
            "/api/labels/gold/import",
            &json!({ "path": val(values, "file") }),
        ) {
            Ok(v) => ok_msg(
                format!(
                    "Imported {} gold labels.",
                    v["imported"]
                        .as_u64()
                        .or_else(|| v
                            .get("imported")
                            .and_then(Value::as_array)
                            .map(|a| a.len() as u64))
                        .unwrap_or(0)
                ),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::LabelCalibrate => {
            let apply = is_true(values, "apply");
            let mut body = json!({ "apply": apply });
            if !val(values, "exercise_id").is_empty() {
                body["exercise_id"] = json!(val(values, "exercise_id"));
            }
            for (k, is_float) in [
                ("kappa_threshold", true),
                ("min_samples", false),
                ("seed", false),
            ] {
                if !val(values, k).is_empty() {
                    if is_float {
                        match val(values, k).parse::<f32>() {
                            Ok(n) => body[k] = json!(n),
                            Err(_) => return err_msg(format!("Invalid {k} number.")),
                        }
                    } else {
                        match val(values, k).parse::<u64>() {
                            Ok(n) => body[k] = json!(n),
                            Err(_) => return err_msg(format!("Invalid {k} integer.")),
                        }
                    }
                }
            }
            match client.post("/api/label-tasks/calibrate", &body) {
                Ok(v) => ok_view(
                    "Calibration Report",
                    "Computed calibration against gold labels.".into(),
                    v,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::LabelCalibrationGet => match client.get("/api/label-tasks/calibration") {
            Ok(v) => ok_view(
                "Calibration Report",
                "Loaded latest calibration report.".into(),
                v,
            ),
            Err(e) => {
                let s = err_text(&e);
                if s.contains("404") || s.contains("not found") || s.contains("not generated") {
                    ok_view(
                        "Calibration Report",
                        "No calibration report saved yet.".into(),
                        json!({ "note": "No calibration report saved yet. Import gold labels (G) and run Calibrate (c) first." }),
                    )
                } else {
                    err_msg(s)
                }
            }
        },
        ActionId::LabelDelete => match client.delete(&format!(
            "/api/labels/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => ok_msg(
                format!("Deleted label {}.", val(values, "id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::RubricGet => {
            let ex = val(values, "exercise_id");
            match client.get(&format!("/api/rubrics/{}", encode_path_segment(ex))) {
                Ok(v) => ok_view(
                    "Rubric Checklist",
                    format!("Loaded {ex} rubric."),
                    Value::String(format_rubric_text(&v)),
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RubricList => match client.get("/api/rubrics") {
            Ok(v) => {
                let mut lines = String::from("Loaded Rubrics\n\n");
                if let Some(arr) = v.as_array() {
                    for r in arr {
                        lines.push_str(&format!(
                            "• {} v{} — {} ({} faults)\n",
                            r.get("exercise_id").and_then(Value::as_str).unwrap_or("-"),
                            r.get("rubric_version")
                                .and_then(Value::as_str)
                                .unwrap_or("-"),
                            r.get("title").and_then(Value::as_str).unwrap_or("-"),
                            r.get("faults")
                                .and_then(Value::as_array)
                                .map(|a| a.len())
                                .unwrap_or(0),
                        ));
                    }
                }
                ok_view(
                    "Rubrics List",
                    "Loaded rubrics list.".into(),
                    Value::String(lines),
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::RubricSetFault => {
            let ex = val(values, "exercise_id");
            let fault = val(values, "fault_id");
            let enabled = is_true(values, "enabled");
            match client.patch(
                &format!(
                    "/api/rubrics/{}/faults/{}",
                    encode_path_segment(ex),
                    encode_path_segment(fault)
                ),
                &json!({ "auto_label_enabled": enabled }),
            ) {
                Ok(v) => ok_msg(
                    format!("Set {ex}/{fault} auto_label_enabled={enabled}."),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ExerciseList => match client.get("/api/exercises") {
            Ok(v) => {
                let txt = |e: &Value, key: &str| {
                    e.get(key)
                        .and_then(Value::as_str)
                        .unwrap_or("-")
                        .to_string()
                };
                let mut lines = String::from("Exercise Profiles (GET /api/exercises)\n\n");
                if let Some(arr) = v.get("exercises").and_then(Value::as_array) {
                    for e in arr {
                        lines.push_str(&format!(
                            "• {} [mode={} source={} clips={}] {}\n",
                            txt(e, "exercise_id"),
                            txt(e, "segmentation_mode"),
                            txt(e, "profile_source"),
                            e.get("clip_count")
                                .and_then(Value::as_u64)
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "-".into()),
                            txt(e, "title"),
                        ));
                    }
                }
                ok_view(
                    "Exercise Profiles",
                    "Loaded exercise profiles.".into(),
                    Value::String(lines),
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::ExerciseGet => {
            let ex = val(values, "exercise_id");
            match client.get(&format!("/api/exercises/{}", encode_path_segment(ex))) {
                Ok(v) => ok_view(
                    "Exercise Profile",
                    format!("Loaded exercise profile {ex}."),
                    v,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ExerciseSave => {
            let file = val(values, "file");
            let inline = val(values, "json");
            let raw = if !file.is_empty() {
                match std::fs::read_to_string(file) {
                    Ok(s) => s,
                    Err(e) => return err_msg(format!("Cannot read profile file {file}: {e}")),
                }
            } else if !inline.is_empty() {
                inline.to_string()
            } else {
                return err_msg("Provide a profile JSON file path or inline JSON.".into());
            };
            let body: Value = match serde_json::from_str(&raw) {
                Ok(v) => v,
                Err(e) => return err_msg(format!("Invalid profile JSON: {e}")),
            };
            let (cls, v) = crate::run_exercises_save_body(client, body);
            if cls == motions_workbench::ExitClass::Success {
                let ex = v
                    .pointer("/profile/exercise_id")
                    .and_then(Value::as_str)
                    .unwrap_or("-");
                let ver = v
                    .get("new_rubric_version")
                    .and_then(Value::as_str)
                    .unwrap_or("-");
                ok_msg(
                    format!("Saved exercise profile {ex} (v{ver})."),
                    Some(v),
                    true,
                )
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Exercise profile save failed.")
                        .to_string(),
                )
            }
        }

        // Step 7 · Train & Runs
        ActionId::MethodsList => match client.get("/api/methods") {
            Ok(v) => {
                let mut lines = String::from("Custom Training Methods (GET /api/methods)\n\n");
                if let Some(arr) = v.get("methods").and_then(Value::as_array) {
                    for m in arr {
                        lines.push_str(&format!(
                            "• {} [contract={}] {}\n",
                            m.get("name").and_then(Value::as_str).unwrap_or("-"),
                            m.get("method_contract")
                                .and_then(Value::as_u64)
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "-".into()),
                            m.get("description").and_then(Value::as_str).unwrap_or(""),
                        ));
                    }
                }
                ok_view(
                    "Custom Training Methods",
                    "Loaded custom methods.".into(),
                    Value::String(lines),
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::MethodsSave => {
            let name = val(values, "name");
            let train_file = PathBuf::from(val(values, "train_file"));
            let export_file = PathBuf::from(val(values, "export_file"));
            let packages = crate::parse_csv_tags(val(values, "packages"));
            let (cls, v) = crate::run_methods_save(
                client,
                name,
                &train_file,
                &export_file,
                if val(values, "description").is_empty() {
                    None
                } else {
                    Some(val(values, "description"))
                },
                &packages,
            );
            if cls == motions_workbench::ExitClass::Success {
                ok_msg(
                    format!("Saved custom training method {name}."),
                    Some(v),
                    true,
                )
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Method save failed.")
                        .to_string(),
                )
            }
        }
        ActionId::TrainStart => {
            let mut body = Map::new();
            if !val(values, "epochs").is_empty() {
                match val(values, "epochs").parse::<u32>() {
                    Ok(n) if n >= 1 => {
                        body.insert("epochs".to_string(), json!(n));
                    }
                    _ => return err_msg("Epochs must be a positive integer (1..=200).".into()),
                }
            }
            if is_true(values, "force_promote") {
                body.insert("force_promote".to_string(), json!(true));
            }
            if is_true(values, "allow_mixed_pose_models") {
                body.insert("allow_mixed_pose_models".to_string(), json!(true));
            }
            let device = if val(values, "device").is_empty() {
                "auto"
            } else {
                val(values, "device")
            };
            body.insert("device".to_string(), json!(device));
            let method = if val(values, "method").is_empty() {
                "builtin"
            } else {
                val(values, "method")
            };
            body.insert("method".to_string(), json!(method));
            if !val(values, "config").is_empty() {
                match crate::parse_json_or_at_file(val(values, "config"), "config") {
                    Ok(v @ Value::Object(_)) => {
                        body.insert("config".to_string(), v);
                    }
                    Ok(_) => return err_msg("config must be a JSON object.".into()),
                    Err(e) => return err_msg(e),
                }
            }
            if is_true(values, "acknowledge_test_reuse") {
                body.insert("acknowledge_test_reuse".to_string(), json!(true));
            }
            if !val(values, "line_id").is_empty() {
                body.insert("line_id".to_string(), json!(val(values, "line_id")));
            }
            if matches!(val(values, "strategy"), "from_scratch" | "continue") {
                body.insert("strategy".to_string(), json!(val(values, "strategy")));
            }
            let parents: Vec<String> = val(values, "parent_run_ids")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !parents.is_empty() {
                body.insert("parent_run_ids".to_string(), json!(parents));
            }
            if !val(values, "rationale").is_empty() {
                body.insert("rationale".to_string(), json!(val(values, "rationale")));
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/train", &Value::Object(body)),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => {
                    let base = if wait {
                        "Training & benchmark completed.".to_string()
                    } else {
                        "Training started — live progress shown in left dock (staying on this screen).".to_string()
                    };
                    let summary = match v
                        .pointer("/stats/gpu_warning")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        Some(warn) => format!("{base} GPU warning: {warn}"),
                        None => base,
                    };
                    let mut o = ok_msg(summary, Some(v), true);
                    o.switch_route = Some(TuiRoute::Train(TrainView::Step(7)));
                    o
                }
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Training failed to start.")
                        .to_string(),
                ),
            }
        }
        ActionId::RunsCombine => {
            let strategy = val(values, "strategy");
            let parents: Vec<String> = val(values, "parent_run_ids")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let min_parents = if strategy == "distill" { 1 } else { 2 };
            if parents.len() < min_parents {
                return err_msg(format!(
                    "runs combine strategy '{strategy}' requires at least {min_parents} parent run(s) (got {}).",
                    parents.len()
                ));
            }
            let mut body = json!({ "strategy": strategy, "parent_run_ids": parents });
            if let Some(obj) = body.as_object_mut() {
                if !val(values, "line_id").is_empty() {
                    obj.insert("line_id".to_string(), json!(val(values, "line_id")));
                }
                if !val(values, "config").is_empty() {
                    match crate::parse_json_or_at_file(val(values, "config"), "config") {
                        Ok(v @ Value::Object(_)) => {
                            obj.insert("config".to_string(), v);
                        }
                        Ok(_) => return err_msg("config must be a JSON object.".into()),
                        Err(e) => return err_msg(e),
                    }
                }
                if !val(values, "epochs").is_empty() {
                    match val(values, "epochs").parse::<u32>() {
                        Ok(n) if n >= 1 => {
                            obj.insert("epochs".to_string(), json!(n));
                        }
                        _ => return err_msg("Epochs must be a positive integer.".into()),
                    }
                }
                if !val(values, "seed").is_empty() {
                    match val(values, "seed").parse::<u64>() {
                        Ok(n) => {
                            obj.insert("seed".to_string(), json!(n));
                        }
                        _ => return err_msg("Seed must be a non-negative integer.".into()),
                    }
                }
                if !val(values, "device").is_empty() {
                    obj.insert("device".to_string(), json!(val(values, "device")));
                }
                if !val(values, "rationale").is_empty() {
                    obj.insert("rationale".to_string(), json!(val(values, "rationale")));
                }
                if is_true(values, "force_promote") {
                    obj.insert("force_promote".to_string(), json!(true));
                }
                if is_true(values, "acknowledge_test_reuse") {
                    obj.insert("acknowledge_test_reuse".to_string(), json!(true));
                }
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/combine-runs", &body),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        "Combined parent runs finished.".into()
                    } else {
                        "Started combine-runs job (staying on this screen — see live job bar).".into()
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Run combine failed to start.")
                        .to_string(),
                ),
            }
        }
        ActionId::RunsList => {
            let mut query: Vec<(&str, &str)> = Vec::new();
            for (k, q) in [("line_id", "line_id"), ("strategy", "strategy"), ("limit", "limit")] {
                if !val(values, k).is_empty() {
                    query.push((q, val(values, k)));
                }
            }
            match client.get_with_query("/api/runs", &query) {
                Ok(v) => ok_view("Training Runs", "Loaded training runs.".into(), v),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::RunGet => match client.get(&format!(
            "/api/runs/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => {
                // Cache report on Step 7 if present via a lightweight marker field.
                ok_view(
                    "Saved Run Details",
                    format!("Loaded run {}.", val(values, "id")),
                    v,
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::RunEvaluate => {
            let run_id = val(values, "run_id");
            let split = if val(values, "split").is_empty() {
                "val"
            } else {
                val(values, "split")
            };
            let mut body = json!({ "run_id": run_id, "split": split });
            if is_true(values, "acknowledge_test_reuse") {
                body["acknowledge_test_reuse"] = json!(true);
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/jobs/evaluate-run", &body),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        format!("Evaluated run {run_id} on split '{split}'.")
                    } else {
                        format!(
                            "Started evaluation of {run_id} on split '{split}' (see live job bar)."
                        )
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Run evaluation failed to start.")
                        .to_string(),
                ),
            }
        }
        ActionId::RunPromote => match client.post(
            &format!(
                "/api/runs/{}/promote",
                encode_path_segment(val(values, "id"))
            ),
            &json!({}),
        ) {
            Ok(v) => ok_msg(
                format!(
                    "Promoted run {} to live bundle in Testing.",
                    val(values, "id")
                ),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::RunDelete => match client.delete(&format!(
            "/api/runs/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => ok_msg(
                format!("Deleted archived run {}.", val(values, "id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::BenchmarkGet => match client.get("/api/benchmark") {
            Ok(v) => ok_view(
                "Benchmark Report",
                "Loaded latest benchmark report.".into(),
                v,
            ),
            Err(e) => {
                let s = err_text(&e);
                if s.contains("404") {
                    ok_view(
                        "Benchmark Report",
                        "No benchmark report yet.".into(),
                        json!({"note": "No benchmark report generated yet. Run Step 7 training first."}),
                    )
                } else {
                    err_msg(s)
                }
            }
        },

        // Step 8 · Bundle
        ActionId::BundleVerify => {
            let query: Vec<(&str, &str)> = if val(values, "dir").is_empty() {
                vec![]
            } else {
                vec![("dir", val(values, "dir"))]
            };
            match client.get_with_query("/api/bundle/verify", &query) {
                Ok(v) => ok_view("Bundle Verification", "Verified ONNX bundle.".into(), v),
                Err(e) => {
                    // Bundle verify can return structured JSON report on non-200 or error string; surface cleanly.
                    let j = e.to_json();
                    ok_view(
                        "Bundle Verification Issues",
                        format!(
                            "Bundle verification reported issues: {}",
                            j.get("error").and_then(Value::as_str).unwrap_or("failed")
                        ),
                        j,
                    )
                }
            }
        }
        ActionId::BundleLoad => {
            let body = if val(values, "dir").is_empty() {
                json!({})
            } else {
                json!({ "dir": val(values, "dir") })
            };
            match client.post("/api/bundle/load", &body) {
                Ok(v) => ok_msg(
                    "Loaded ONNX bundle into server (Testing now uses trained model).".into(),
                    Some(v),
                    true,
                ),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::BundleBench => {
            let dir = PathBuf::from(if val(values, "dir").is_empty() {
                "bundle"
            } else {
                val(values, "dir")
            });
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

        // Testing sandbox
        ActionId::TestingImport => {
            let ex = if val(values, "exercise_id").is_empty() {
                "squat"
            } else {
                val(values, "exercise_id")
            };
            let auto_extract = is_true(values, "auto_extract");
            let (cls, v) = crate::run_testing_import(
                client,
                val(values, "path"),
                ex,
                auto_extract,
                is_true(values, "wait"),
                3600,
            );
            if cls == motions_workbench::ExitClass::Success {
                if auto_extract {
                    let vid = v
                        .pointer("/video/video_id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    ok_msg(
                        format!(
                            "Added Testing clip {vid} and started dot extraction (watch live job bar, then press Enter)."
                        ),
                        Some(v),
                        true,
                    )
                } else {
                    let vid = v.get("video_id").and_then(Value::as_str).unwrap_or("");
                    ok_msg(
                        format!("Added Testing clip {vid}. Extract dots with 'e' when ready."),
                        Some(v),
                        true,
                    )
                }
            } else {
                let mut o = err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Testing import failed.")
                        .to_string(),
                );
                // Even if extraction failed to start, the clip may have imported — refresh list!
                o.refresh_needed = v.get("video").is_some();
                o.detail_json = Some(v);
                o
            }
        }
        ActionId::TestingExtract => {
            let vid = val(values, "id");
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post(
                    &format!("/api/testing/videos/{}/extract", encode_path_segment(vid)),
                    &json!({}),
                ),
                wait,
                3600,
            ) {
                (motions_workbench::ExitClass::Success, v) => ok_msg(
                    if wait {
                        format!("Dot extraction for Testing clip {vid} finished.")
                    } else {
                        format!(
                            "Started dot extraction for Testing clip {vid} (staying on Testing)."
                        )
                    },
                    Some(v),
                    true,
                ),
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Testing extract failed.")
                        .to_string(),
                ),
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
            match client.post(
                &format!("/api/testing/videos/{}/evaluate", encode_path_segment(vid)),
                &Value::Object(body),
            ) {
                Ok(v) => {
                    let reps = v.get("rep_count").and_then(Value::as_u64).unwrap_or(0);
                    let eng = v.get("engine").and_then(Value::as_str).unwrap_or("");
                    let mut o = ok_msg(
                        format!("Evaluated {vid} with {eng}: {reps} rep(s)."),
                        Some(v),
                        true,
                    );
                    // Also ensure Testing result panel refreshes immediately without switching view.
                    o.switch_tab = None;
                    o
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::TestingDelete => match client.delete(&format!(
            "/api/testing/videos/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => ok_msg(
                format!("Deleted Testing clip {}.", val(values, "id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },

        // Jobs
        ActionId::JobCancel => match client.post(
            &format!(
                "/api/jobs/{}/cancel",
                encode_path_segment(val(values, "id"))
            ),
            &json!({}),
        ) {
            Ok(v) => ok_msg(
                format!("Cancel requested for {}.", val(values, "id")),
                Some(v),
                true,
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::JobGet => match client.get(&format!(
            "/api/jobs/{}",
            encode_path_segment(val(values, "id"))
        )) {
            Ok(v) => ok_view(
                "Background Job Details",
                format!("Loaded job {}.", val(values, "id")),
                v,
            ),
            Err(e) => err_msg(err_text(&e)),
        },

        // Settings / System
        ActionId::ServerStart => {
            match autostart::ensure_default_server_running(server_port(server_url), autostart_cfg) {
                Ok((url, started)) => {
                    let mut o = ok_msg(
                        if started {
                            format!("Started server at {url}.")
                        } else {
                            format!("Server already running at {url}.")
                        },
                        Some(json!({ "url": url })),
                        true,
                    );
                    o.switch_route = None;
                    o
                }
                Err(e) => err_msg(e),
            }
        }
        ActionId::ServerStop => {
            if !autostart::is_workbench_healthy(server_url) {
                return ok_msg("Server is already stopped.".into(), None, true);
            }
            match client.post(
                "/api/shutdown",
                &json!({ "force": is_true(values, "force") }),
            ) {
                Ok(v) => ok_msg("Requested server shutdown.".into(), Some(v), true),
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ServerRestart => {
            if autostart::is_workbench_healthy(server_url)
                && let Err(e) = client.post(
                    "/api/shutdown",
                    &json!({ "force": is_true(values, "force") }),
                )
            {
                return err_msg(err_text(&e));
            }
            for _ in 0..40 {
                if !autostart::is_workbench_healthy(server_url) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(75));
            }
            match autostart::ensure_default_server_running(server_port(server_url), autostart_cfg) {
                Ok((url, _)) => ok_msg(
                    format!("Restarted server at {url}."),
                    Some(json!({ "url": url })),
                    true,
                ),
                Err(e) => err_msg(e),
            }
        }
        ActionId::McpStatus => match client.get("/api/mcp/clients") {
            Ok(v) => ok_view(
                "MCP Client Status",
                "Loaded MCP client statuses from server.".into(),
                v,
            ),
            Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => ok_view(
                "MCP Client Status (local offline check)",
                "Server offline — computed locally.".into(),
                local_mcp_clients_fallback(server_url),
            ),
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::McpInstall => {
            let clients_s = val(values, "clients");
            let all = is_true(values, "all") || clients_s.eq_ignore_ascii_case("all");
            let list: Vec<String> = if clients_s.eq_ignore_ascii_case("all") {
                vec![]
            } else {
                clients_s
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            };
            let tr = val(values, "transport");
            let mut body = json!({
                "clients": list,
                "all": all,
                "dry_run": is_true(values, "dry_run"),
            });
            if !tr.is_empty() {
                body["transport"] = json!(tr);
            }
            match client.post("/api/mcp/install", &body) {
                Ok(v) => {
                    let mut o = ok_view(
                        "MCP Connect / Repair Result",
                        format!(
                            "Processed {} agent config(s).",
                            v.get("selected_count").and_then(Value::as_u64).unwrap_or(0)
                        ),
                        v,
                    );
                    o.refresh_needed = true;
                    o
                }
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let env = mcp_install::PlatformEnv::current();
                    let tr_parsed = if tr.is_empty() {
                        mcp_install::McpTransport::Stdio
                    } else {
                        match mcp_install::McpTransport::parse(tr) {
                            Some(t) => t,
                            None => return err_msg(format!("Invalid transport '{tr}'.")),
                        }
                    };
                    let selected = match mcp_install::select_target_clients(&env, &list, all, false)
                    {
                        Ok(s) => s,
                        Err(er) => return err_msg(er.to_string()),
                    };
                    let target = mcp_install::InstallTarget {
                        motions_bin: mcp_install::resolve_motions_binary(),
                        server_url: server_url.to_string(),
                        transport: tr_parsed,
                        cli_available: true,
                    };
                    let dry = is_true(values, "dry_run");
                    let results: Vec<_> = selected
                        .iter()
                        .map(|&c| mcp_install::install_for_client(&env, c, &target, dry))
                        .collect();
                    ok_view(
                        "MCP Install Result (local offline)",
                        format!("Processed {} AI agent config(s) locally.", results.len()),
                        json!(results),
                    )
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::McpUninstall => {
            let clients_s = val(values, "clients");
            let all = is_true(values, "all") || clients_s.eq_ignore_ascii_case("all");
            let list: Vec<String> = if clients_s.eq_ignore_ascii_case("all") {
                vec![]
            } else {
                clients_s
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            };
            let body =
                json!({ "clients": list, "all": all, "dry_run": is_true(values, "dry_run") });
            match client.post("/api/mcp/uninstall", &body) {
                Ok(v) => {
                    let mut o = ok_view(
                        "MCP Uninstall Result",
                        format!(
                            "Processed {} agent config(s).",
                            v.get("selected_count").and_then(Value::as_u64).unwrap_or(0)
                        ),
                        v,
                    );
                    o.refresh_needed = true;
                    o
                }
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let env = mcp_install::PlatformEnv::current();
                    let selected = match mcp_install::select_target_clients(&env, &list, all, true)
                    {
                        Ok(s) => s,
                        Err(er) => return err_msg(er.to_string()),
                    };
                    let dry = is_true(values, "dry_run");
                    let results: Vec<_> = selected
                        .iter()
                        .map(|&c| mcp_install::uninstall_for_client(&env, c, dry))
                        .collect();
                    ok_view(
                        "MCP Uninstall Result (local offline)",
                        format!("Processed {} AI agent config(s) locally.", results.len()),
                        json!(results),
                    )
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::McpConfig => match client.get("/api/mcp/config") {
            Ok(v) => ok_view(
                "MCP Config Snippets",
                "Loaded MCP config snippets from server.".into(),
                v,
            ),
            Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                let (_, v) = crate::build_mcp_config_json(server_url);
                ok_view(
                    "MCP Config Snippets (local)",
                    "Generated local MCP config snippets.".into(),
                    v,
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::ServiceStatus => match client.get("/api/service/status") {
            Ok(v) => ok_view(
                "Login Auto-Start Status",
                "Loaded service status.".into(),
                v,
            ),
            Err(_) => {
                let env = mcp_install::PlatformEnv::current();
                let st = service::service_status(
                    &env,
                    &service::ServiceOptions {
                        port: val(values, "port")
                            .parse::<u16>()
                            .unwrap_or_else(|_| server_port(server_url)),
                        ..service::ServiceOptions::default()
                    },
                );
                ok_view(
                    "Login Auto-Start Status (local)",
                    "Loaded local service status.".into(),
                    serde_json::to_value(st).unwrap_or(Value::Null),
                )
            }
        },
        ActionId::ServiceInstall => {
            let dry = is_true(values, "dry_run");
            match client.post("/api/service/install", &json!({ "dry_run": dry })) {
                Ok(v) => ok_view(
                    "Login Auto-Start Enabled",
                    "Background Server Auto-Start updated.".into(),
                    v,
                ),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let env = mcp_install::PlatformEnv::current();
                    let opts = service::ServiceOptions {
                        port: val(values, "port")
                            .parse::<u16>()
                            .unwrap_or_else(|_| server_port(server_url)),
                        dry_run: dry,
                        apply_os_commands: true,
                        ..service::ServiceOptions::default()
                    };
                    match service::install_service(&env, &opts) {
                        Ok(res) => ok_view(
                            "Login Auto-Start Enabled (local)",
                            "Enabled login auto-start locally.".into(),
                            serde_json::to_value(res).unwrap_or(Value::Null),
                        ),
                        Err(er) => err_msg(er.to_string()),
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::ServiceUninstall => {
            let dry = is_true(values, "dry_run");
            match client.post("/api/service/uninstall", &json!({ "dry_run": dry })) {
                Ok(v) => ok_view(
                    "Login Auto-Start Disabled",
                    "Disabled Background Server Auto-Start.".into(),
                    v,
                ),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let env = mcp_install::PlatformEnv::current();
                    let opts = service::ServiceOptions {
                        port: val(values, "port")
                            .parse::<u16>()
                            .unwrap_or_else(|_| server_port(server_url)),
                        dry_run: dry,
                        apply_os_commands: true,
                        ..service::ServiceOptions::default()
                    };
                    match service::uninstall_service(&env, &opts) {
                        Ok(res) => ok_view(
                            "Login Auto-Start Removed (local)",
                            "Removed login auto-start locally.".into(),
                            serde_json::to_value(res).unwrap_or(Value::Null),
                        ),
                        Err(er) => err_msg(er.to_string()),
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::PathStatus => match client.get("/api/path/status") {
            Ok(v) => ok_view("CLI PATH Status", "Loaded CLI PATH status.".into(), v),
            Err(_) => {
                let st = path_install::path_status(&path_install::PathEnv::current(), None);
                ok_view(
                    "CLI PATH Status (local)",
                    "Loaded local PATH status.".into(),
                    serde_json::to_value(st).unwrap_or(Value::Null),
                )
            }
        },
        ActionId::PathInstall => {
            let force = is_true(values, "force");
            let dry = is_true(values, "dry_run");
            match client.post(
                "/api/path/install",
                &json!({ "force": force, "dry_run": dry }),
            ) {
                Ok(v) => ok_view(
                    "PATH Registration",
                    "Updated `motions` PATH registration.".into(),
                    v,
                ),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let opts = path_install::PathOptions {
                        force,
                        dry_run: dry,
                        apply_os_commands: true,
                        source_bin: std::env::current_exe().ok(),
                        ..path_install::PathOptions::default()
                    };
                    match path_install::install_to_path(&path_install::PathEnv::current(), &opts) {
                        Ok(res) => ok_view(
                            "PATH Registration (local)",
                            "Updated PATH registration locally.".into(),
                            serde_json::to_value(res).unwrap_or(Value::Null),
                        ),
                        Err(er) => err_msg(er.to_string()),
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::PathUninstall => {
            let dry = is_true(values, "dry_run");
            match client.post("/api/path/uninstall", &json!({ "dry_run": dry })) {
                Ok(v) => ok_view(
                    "PATH Removed",
                    "Removed managed `motions` PATH entry.".into(),
                    v,
                ),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    match path_install::uninstall_from_path(
                        &path_install::PathEnv::current(),
                        dry,
                        true,
                    ) {
                        Ok(res) => ok_view(
                            "PATH Removed (local)",
                            "Removed PATH entry locally.".into(),
                            serde_json::to_value(res).unwrap_or(Value::Null),
                        ),
                        Err(er) => err_msg(er.to_string()),
                    }
                }
                Err(e) => err_msg(err_text(&e)),
            }
        }
        ActionId::SettingSet => {
            let key = val(values, "key");
            let raw_val = val(values, "value");
            let parsed_val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_string()));
            let mut current = match client.get("/api/settings") {
                Ok(v) => v.get("settings").cloned().unwrap_or(Value::Null),
                Err(e) => return err_msg(err_text(&e)),
            };
            if let Err(e) = crate::set_dotted_key(&mut current, key, parsed_val) {
                return err_msg(e.to_string());
            }
            let dry = is_true(values, "dry_run");
            let query: &[(&str, &str)] = if dry { &[("dry_run", "true")] } else { &[] };
            match client.put_with_query("/api/settings", query, &current) {
                Ok(v) => {
                    if dry {
                        ok_view(
                            "Settings Dry-Run Preview",
                            format!("Dry run OK for {key} — no changes saved."),
                            v,
                        )
                    } else {
                        ok_msg(format!("Updated setting {key}."), Some(v), true)
                    }
                }
                Err(e) => {
                    if dry {
                        // 400 with dry_run JSON includes changes and validation error — show in viewer
                        ok_view(
                            "Settings Dry-Run Validation",
                            "Dry run found validation issues (nothing saved).".into(),
                            e.to_json(),
                        )
                    } else {
                        err_msg(err_text(&e))
                    }
                }
            }
        }
        ActionId::SettingsSchema => match client.get("/api/settings/schema") {
            Ok(v) => {
                let arr = v.as_array().cloned().unwrap_or_default();
                ok_view(
                    "Settings Schema & Ranges",
                    "Loaded settings schema.".into(),
                    Value::String(format_settings_schema_text(&arr)),
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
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
                    if rep.all_passed {
                        "All stress tests passed.".into()
                    } else {
                        "One or more stress tests failed.".into()
                    },
                    serde_json::to_value(rep).unwrap_or(Value::Null),
                ),
                Err(e) => err_msg(e.to_string()),
            }
        }
        ActionId::UpdateStatus => match client.get("/api/updates/status") {
            Ok(v) => ok_view("Update Status", "Loaded cached update status.".into(), v),
            Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                let (st, _) = updater::get_cached_status(
                    &autostart_cfg
                        .data_dir
                        .clone()
                        .unwrap_or_else(autostart::default_user_data_dir),
                );
                ok_view(
                    "Update Status (local cache)",
                    "Loaded local cached update status.".into(),
                    serde_json::to_value(st).unwrap_or(Value::Null),
                )
            }
            Err(e) => err_msg(err_text(&e)),
        },
        ActionId::UpdateCheck => {
            let force = is_true(values, "force");
            let st_res = match client.post("/api/updates/check", &json!({ "force": force })) {
                Ok(v) => Ok(v),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let dir = autostart_cfg
                        .data_dir
                        .clone()
                        .unwrap_or_else(autostart::default_user_data_dir);
                    serde_json::to_value(updater::check_for_updates(&dir, force))
                        .map_err(|er| er.to_string())
                }
                Err(e) => Err(err_text(&e)),
            };
            match st_res {
                Ok(st) => {
                    let summary =
                        if st.get("update_available").and_then(Value::as_bool) == Some(true) {
                            format!(
                                "Update available: {}",
                                st.get("latest_tag")
                                    .and_then(Value::as_str)
                                    .unwrap_or("newer version")
                            )
                        } else if let Some(err) = st
                            .get("error")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            format!("Update check note: {err}")
                        } else {
                            "You are up to date.".to_string()
                        };
                    let mut o = ok_view("Software Updates", summary, st);
                    o.refresh_needed = true;
                    o
                }
                Err(msg) => err_msg(msg),
            }
        }
        ActionId::UpdatePrefs => {
            let ac = val(values, "auto_check");
            let mut body = Map::new();
            if ac == "true" || ac == "false" {
                body.insert("auto_check".to_string(), json!(ac == "true"));
            }
            if !val(values, "dismiss").is_empty() {
                body.insert(
                    "dismissed_version".to_string(),
                    json!(val(values, "dismiss")),
                );
            }
            if is_true(values, "clear_dismissed") {
                body.insert("clear_dismissed".to_string(), json!(true));
            }
            if body.is_empty() {
                return err_msg(
                    "Pick auto_check true/false, enter a dismiss tag, or enable clear_dismissed."
                        .into(),
                );
            }
            let res = match client.put("/api/updates/prefs", &Value::Object(body.clone())) {
                Ok(v) => Ok(v),
                Err(e) if e.exit_class() == motions_workbench::ExitClass::Unreachable => {
                    let dir = autostart_cfg
                        .data_dir
                        .clone()
                        .unwrap_or_else(autostart::default_user_data_dir);
                    let ac_opt = ac.parse::<bool>().ok();
                    let d_opt: Option<Option<String>> = if is_true(values, "clear_dismissed") {
                        Some(None)
                    } else if !val(values, "dismiss").is_empty() {
                        Some(Some(val(values, "dismiss").to_string()))
                    } else {
                        None
                    };
                    updater::update_prefs(&dir, ac_opt, d_opt)
                        .and_then(|st| serde_json::to_value(st).map_err(Into::into))
                        .map_err(|e: anyhow::Error| e.to_string())
                }
                Err(e) => Err(err_text(&e)),
            };
            match res {
                Ok(v) => ok_msg(
                    "Updated software update preferences.".into(),
                    Some(v),
                    false,
                ),
                Err(msg) => err_msg(msg),
            }
        }
        ActionId::UpdateInstall => {
            let (cls, v) = crate::execute_update_command(
                Some(crate::UpdateCommand::Install {
                    target: if val(values, "target").is_empty() {
                        "auto".into()
                    } else {
                        val(values, "target").into()
                    },
                    version: if val(values, "version").is_empty() {
                        None
                    } else {
                        Some(val(values, "version").into())
                    },
                    dry_run: is_true(values, "dry_run"),
                    no_launch: false,
                    no_restart: false,
                    target_path: None,
                    data_dir: autostart_cfg.data_dir.clone(),
                }),
                client,
                Some(server_url),
                client.actor(),
                None,
            );
            if cls == motions_workbench::ExitClass::Success {
                let summary = v
                    .get("next_step")
                    .and_then(Value::as_str)
                    .unwrap_or("Update action completed.")
                    .to_string();
                ok_view("Update Install Result", summary, v)
            } else {
                err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Update install failed.")
                        .to_string(),
                )
            }
        }
        ActionId::SetupPython => {
            let mut body = Map::new();
            body.insert(
                "cuda".to_string(),
                json!(if val(values, "cuda").is_empty() {
                    "auto"
                } else {
                    val(values, "cuda")
                }),
            );
            body.insert(
                "cuda_channel".to_string(),
                json!(if val(values, "cuda_channel").is_empty() {
                    "auto"
                } else {
                    val(values, "cuda_channel")
                }),
            );
            body.insert("recreate".to_string(), json!(is_true(values, "recreate")));
            body.insert(
                "allow_downgrade".to_string(),
                json!(is_true(values, "allow_downgrade")),
            );
            if !val(values, "python_bin").is_empty() {
                body.insert("python_bin".to_string(), json!(val(values, "python_bin")));
            }
            let wait = is_true(values, "wait");
            match crate::start_job(
                client,
                client.post("/api/environment/setup-python", &Value::Object(body)),
                wait,
                1200,
            ) {
                (motions_workbench::ExitClass::Success, v) => {
                    let label = v
                        .pointer("/stats/accelerator/label")
                        .or_else(|| v.pointer("/accelerator/label"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let summary = match (wait, label) {
                        (true, Some(l)) => {
                            format!("Python training environment setup finished — {l}")
                        }
                        (true, None) => "Python training environment setup finished.".into(),
                        (false, Some(l)) => format!(
                            "Started Python environment setup job (watch live job strip) — {l}"
                        ),
                        (false, None) => {
                            "Started Python environment setup job (watch live job strip).".into()
                        }
                    };
                    ok_msg(summary, Some(v), true)
                }
                (_, v) => err_msg(
                    v.get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Python setup failed.")
                        .to_string(),
                ),
            }
        }
        ActionId::AcceleratorCheck => {
            match client.post("/api/environment/accelerator/check", &json!({})) {
                Ok(v) => {
                    let acc = v.get("accelerator");
                    let label = acc
                        .and_then(|a| a.get("label"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("CPU only");
                    let state = acc
                        .and_then(|a| a.get("state"))
                        .and_then(Value::as_str)
                        .unwrap_or("none");
                    if state == "usable" {
                        ok_msg(format!("Accelerator checked: {label}"), Some(v), true)
                    } else {
                        let mut msg = format!("Accelerator checked: {label}");
                        if let Some(detail) = acc
                            .and_then(|a| a.get("detail"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            msg.push_str(&format!(" — {detail}"));
                        }
                        msg.push_str(" (re-check: motions setup check)");
                        ok_msg(msg, Some(v), true)
                    }
                }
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

fn server_port(server_url: &str) -> u16 {
    server_url
        .trim()
        .trim_end_matches('/')
        .rsplit(':')
        .next()
        .and_then(|s| s.split('/').next().unwrap_or("8765").parse::<u16>().ok())
        .unwrap_or(8765)
}

/// Resolves which field spec to validate against (dynamic specs pass their own field list via sentinel).
fn get_action_for_values(id: ActionId, values: &BTreeMap<String, String>) -> ActionSpec {
    // Dynamic LabelSubmit forms carry dynamic f{i}_ fields; build matching specs on the fly.
    if id == ActionId::LabelSubmit
        && let Some(ctx) = values.get("_ctx_faults")
        && let Ok(ids) = serde_json::from_str::<Vec<String>>(ctx)
    {
        let mut fields = vec![
            txt("model", "Reviewer", "", "human:tui", true),
            choice("overall", "Overall", &["good", "needs_work"], "good", true),
        ];
        for (i, fid) in ids.iter().enumerate() {
            fields.push(txt(&format!("f{i}_reason"), fid, "", "placeholder", true));
        }
        return label_submit_base_spec(fields);
    }
    get_action(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn every_action_id_has_exactly_one_spec_and_builds_parseable_cli() {
        let all = all_actions();
        assert_eq!(
            all.len(),
            ActionId::ALL.len(),
            "all_actions count mismatch with ActionId::ALL"
        );
        for &id in ActionId::ALL {
            assert_eq!(
                all.iter().filter(|a| a.id == id).count(),
                1,
                "missing or duplicate spec for {id:?}"
            );
        }

        for spec in &all {
            // Build realistic sample values for each field type/key so CLI flags pass clap's value_parser.
            let mut values = default_values(spec);
            for f in &spec.fields {
                let sample = sample_field_value(f);
                // For default-blank optional text fields, sample non-blank to exercise flag branches.
                values.insert(f.key.clone(), sample);
            }
            let cmd = build_cli_command(spec.id, &values);
            assert_cli_parses(spec.id, &cmd);
            // Flip each bool field to true one at a time so every `--flag` branch is
            // exercised without creating artificial mutually-exclusive combinations.
            for f in spec.fields.iter().filter(|f| matches!(f.kind, FieldKind::Bool)) {
                let mut bvals = values.clone();
                bvals.insert(f.key.clone(), "true".into());
                let bcmd = build_cli_command(spec.id, &bvals);
                assert_cli_parses(spec.id, &bcmd);
            }
        }
    }

    fn sample_field_value(f: &crate::tui::actions::FieldSpec) -> String {
        match &f.kind {
            FieldKind::Bool => "false".into(),
            FieldKind::Enum(opts) => {
                let non_empty: Vec<&String> = opts.iter().filter(|s| !s.is_empty()).collect();
                if f.default_value.is_empty() && non_empty.is_empty() {
                    String::new()
                } else if !f.default_value.is_empty() {
                    f.default_value.clone()
                } else {
                    non_empty.first().map(|s| (*s).clone()).unwrap_or_default()
                }
            }
            FieldKind::Text => sample_text_for_key(&f.key, &f.default_value),
        }
    }

    fn assert_cli_parses(id: ActionId, cmd: &str) {
        assert!(
            cmd.starts_with("motions "),
            "action {id:?} built bad command: {cmd}"
        );
        let words = shell_words_for_test(cmd);
        let parsed = crate::Cli::try_parse_from(&words);
        assert!(
            parsed.is_ok(),
            "built CLI for {id:?} failed clap parse:\n  cmd: {cmd}\n  err: {}",
            parsed.err().map(|e| e.to_string()).unwrap_or_default()
        );
    }

    fn sample_text_for_key(key: &str, default_val: &str) -> String {
        if !default_val.is_empty() {
            return default_val.to_string();
        }
        match key {
            "start_ms" => "100".into(),
            "end_ms" => "1500".into(),
            "train_ratio" => "0.7".into(),
            "val_ratio" => "0.15".into(),
            "seed" => "42".into(),
            "keyframes" | "max_frames" | "max_points" => "9".into(),
            "epochs" => "12".into(),
            "max_tasks" | "max_retries" | "delay_ms" | "iters" | "limit" => "10".into(),
            "kappa_threshold" => "0.6".into(),
            "min_samples" => "5".into(),
            "input_size" => "1,192,192,3".into(),
            "joint_map" => {
                "{\"left_shoulder\":5,\"right_shoulder\":6,\"left_hip\":11,\"right_hip\":12}".into()
            }
            "source_keypoint_count" => "17".into(),
            "path" => "/tmp/clip.mp4".into(),
            "manifest" => "/tmp/manifest.json".into(),
            "file" => "/tmp/gold.json".into(),
            "json" => "{\"exercise_id\":\"sample_exercise\",\"faults\":[]}".into(),
            "run_id" => "run_0001".into(),
            "train_file" => "/tmp/train.py".into(),
            "export_file" => "/tmp/export.py".into(),
            "packages" => "numpy,torch".into(),
            "config" => "{\"epochs\":12}".into(),
            "data_scope" | "recipe" => "{\"exercise_id\":\"squat\"}".into(),
            "video_ids" => "vid_a,vid_b".into(),
            "label_ids" => "lbl_a,lbl_b".into(),
            "segmentation" => "{\"mode\":\"intervals\"}".into(),
            "intervals" => "{\"vid_a\":[{\"start_ms\":0,\"end_ms\":1000}]}".into(),
            "signals" => "[{\"kind\":\"builtin\",\"name\":\"mean_knee\"}]".into(),
            "local_path" => "/tmp/model.onnx".into(),
            "out" => "/tmp/out.json".into(),
            "clips" => "/tmp/a.mp4,/tmp/b.mp4".into(),
            "pose_models" => "/tmp/m1.onnx".into(),
            "port" => "8765".into(),
            "value" => "42".into(),
            "key" => "split_seed".into(),
            "title" => "Sample Title".into(),
            "session_id" => "session_0001".into(),
            "line_id" => "line_0001".into(),
            "base_run_ids" => "run_0001,run_0002".into(),
            "parent_run_ids" => "run_0001,run_0002".into(),
            "evidence_run_ids" => "run_0001".into(),
            _ => "sample_value".into(),
        }
    }

    fn shell_words_for_test(input: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut in_s = false;
        let mut in_d = false;
        let mut started = false;
        let mut chars = input.chars().peekable();
        while let Some(c) = chars.next() {
            if in_s {
                if c == '\'' {
                    in_s = false;
                } else {
                    cur.push(c);
                }
            } else if in_d {
                if c == '"' {
                    in_d = false;
                } else {
                    cur.push(c);
                }
            } else {
                match c {
                    '\'' => {
                        in_s = true;
                        started = true;
                    }
                    '"' => {
                        in_d = true;
                        started = true;
                    }
                    '\\' if chars.peek() == Some(&'\'') => {
                        cur.push(chars.next().unwrap());
                        started = true;
                    }
                    c if c.is_whitespace() => {
                        if started || !cur.is_empty() {
                            out.push(std::mem::take(&mut cur));
                            started = false;
                        }
                    }
                    _ => {
                        cur.push(c);
                        started = true;
                    }
                }
            }
        }
        if started || !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    #[test]
    fn label_create_and_resolve_validate_fault_verdicts_json_locally() {
        let create_spec = get_action(ActionId::LabelCreate);
        let mut values = default_values(&create_spec);
        values.insert("video_id".into(), "vid_1".into());
        values.insert("start_ms".into(), "0".into());
        values.insert("end_ms".into(), "1500".into());
        values.insert("fault_verdicts".into(), "not json".into());
        assert!(validate_form_values(&create_spec, &values).is_err());

        values.insert(
            "fault_verdicts".into(),
            "[{\"fault_id\":\"knee_valgus\",\"verdict\":\"yes\"}]".into(),
        );
        assert!(validate_form_values(&create_spec, &values).is_ok());

        values.insert("fault_verdicts".into(), "".into());
        assert!(validate_form_values(&create_spec, &values).is_ok());

        let resolve_spec = get_action(ActionId::LabelResolve);
        let mut rv = default_values(&resolve_spec);
        rv.insert("label_id".into(), "lbl_1".into());
        rv.insert("fault_verdicts".into(), "{bad".into());
        assert!(validate_form_values(&resolve_spec, &rv).is_err());
    }

    #[test]
    fn route_parsing_handles_new_and_legacy_tab_names() {
        assert_eq!(
            TuiRoute::from_name("overview"),
            Some(TuiRoute::Train(TrainView::Overview))
        );
        assert_eq!(
            TuiRoute::from_name("dataset"),
            Some(TuiRoute::Train(TrainView::Step(2)))
        );
        assert_eq!(
            TuiRoute::from_name("review"),
            Some(TuiRoute::Train(TrainView::Step(6)))
        );
        assert_eq!(
            TuiRoute::from_name("models"),
            Some(TuiRoute::Train(TrainView::Step(7)))
        );
        assert_eq!(
            TuiRoute::from_name("system"),
            Some(TuiRoute::Settings(SettingsView::AiAgents))
        );
        assert_eq!(TuiRoute::from_name("jobs"), Some(TuiRoute::Activity));
        assert_eq!(
            TuiRoute::from_name("step8"),
            Some(TuiRoute::Train(TrainView::Step(8)))
        );
        assert_eq!(TuiRoute::from_name("testing"), Some(TuiRoute::Testing));
        assert_eq!(TrainView::Step(6).browser_hash(), "#training/labels");
    }

    #[test]
    fn dynamic_label_submit_form_requires_reason_and_tile_on_yes() {
        let task = json!({
            "rep_id": "vid_1_r0", "video_id": "vid_1", "exercise_id": "squat",
            "person_id": "p1", "split": "train", "card_sha256": "abc",
            "rep": {"start_ms": 100, "end_ms": 1500, "peak_ms": 800},
            "rubric": {"code_faults": [{"fault_id":"depth","verdict":"no","reason":"Knee angle within target"}]}
        });
        let rubric = json!({
            "exercise_id": "squat", "rubric_version": "1.0.0",
            "faults": [
                {"id": "knee_valgus", "title": "Knee valgus", "description": "Knees cave in", "decided_by": "llm", "auto_label_enabled": true},
                {"id": "depth_code", "title": "Depth", "description": "Angle rule", "decided_by": "code", "auto_label_enabled": true}
            ]
        });
        let nf = build_label_submit_form("vid_1_r0", "human:tui", &task, None, &rubric, None);
        assert!(nf.values.contains_key("_ctx_faults"));
        assert_eq!(nf.values["_ctx_faults"], json!(["knee_valgus"]).to_string());
        assert!(validate_form_values(&nf.spec, &nf.values).is_ok());

        let mut v = nf.values.clone();
        v.insert("f0_verdict".into(), "yes".into());
        assert!(
            validate_form_values(&nf.spec, &v).is_err(),
            "yes without tile must fail"
        );
        v.insert("f0_frame".into(), "3".into());
        assert!(
            validate_form_values(&nf.spec, &v).is_ok(),
            "yes with tile must pass"
        );
        v.insert("f0_reason".into(), "bad".into());
        assert!(
            validate_form_values(&nf.spec, &v).is_err(),
            "short reason must fail"
        );
    }

    #[test]
    fn setting_edit_form_uses_enum_options_from_schema() {
        let entry = json!({
            "key": "default_judging_engine", "type": "enum", "options": ["baseline", "onnx"],
            "default": "onnx", "description": "Default engine"
        });
        let (spec, values, note) = build_setting_edit_form(&entry, "baseline");
        assert_eq!(values["value"], "baseline");
        assert!(!note.is_empty());
        assert!(matches!(spec.fields[1].kind, FieldKind::Enum(_)));
    }

    #[test]
    fn adr036_tui_accelerator_setup_and_device_previews_parse() {
        let train_spec = get_action(ActionId::TrainStart);
        assert!(train_spec.fields.iter().any(|f| f.key == "device"));
        let mut train_vals = default_values(&train_spec);
        train_vals.insert("device".into(), "mps".into());
        assert!(validate_form_values(&train_spec, &train_vals).is_ok());
        let cmd = build_cli_command(ActionId::TrainStart, &train_vals);
        assert!(cmd.contains("--device mps"), "{cmd}");
        assert!(
            crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok(),
            "{cmd}"
        );
        let def_cmd = build_cli_command(ActionId::TrainStart, &default_values(&train_spec));
        assert!(!def_cmd.contains("--device"), "{def_cmd}");

        let setup_spec = get_action(ActionId::SetupPython);
        assert!(setup_spec.fields.iter().any(|f| f.key == "cuda_channel"));
        assert!(setup_spec.fields.iter().any(|f| f.key == "allow_downgrade"));
        let mut setup_vals = default_values(&setup_spec);
        setup_vals.insert("cuda".into(), "cuda".into());
        setup_vals.insert("cuda_channel".into(), "cu128".into());
        setup_vals.insert("allow_downgrade".into(), "true".into());
        assert!(validate_form_values(&setup_spec, &setup_vals).is_ok());
        let cmd = build_cli_command(ActionId::SetupPython, &setup_vals);
        assert!(cmd.contains("--cuda-channel cu128"), "{cmd}");
        assert!(cmd.contains("--allow-downgrade"), "{cmd}");
        assert!(
            crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok(),
            "{cmd}"
        );

        let check_spec = get_action(ActionId::AcceleratorCheck);
        let check_cmd = build_cli_command(ActionId::AcceleratorCheck, &default_values(&check_spec));
        assert_eq!(check_cmd, "motions setup check");
        assert!(crate::Cli::try_parse_from(shell_words_for_test(&check_cmd)).is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn adr036_tui_actions_post_device_cuda_options_and_accelerator_check() {
        let captured: std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap = captured.clone();
        let app = axum::Router::new().fallback(
            move |uri: axum::http::Uri, body: axum::body::Bytes| {
                let cap = cap.clone();
                async move {
                    let path = uri.path().to_string();
                    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    cap.lock().unwrap().push((path.clone(), v));
                    match path.as_str() {
                        "/api/environment/accelerator/check" => axum::Json(json!({
                            "ok": true,
                            "accelerator": {
                                "state": "detected_not_usable",
                                "kind": "cuda",
                                "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
                                "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA"
                            }
                        })),
                        _ => axum::Json(json!({ "job_id": "job_test", "ok": true })),
                    }
                }
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = motions_workbench::client::Client::new(&url, "agent:tui_test");
        let cfg = autostart::AutostartConfig::default();

        let setup_spec = get_action(ActionId::SetupPython);
        let mut setup_vals = default_values(&setup_spec);
        setup_vals.insert("cuda".into(), "cuda".into());
        setup_vals.insert("cuda_channel".into(), "cu128".into());
        setup_vals.insert("allow_downgrade".into(), "true".into());
        let out = execute_action(&client, &url, &cfg, ActionId::SetupPython, &setup_vals);
        assert!(out.ok, "{}", out.summary);
        let setup_req = captured
            .lock()
            .unwrap()
            .iter()
            .find(|(p, _)| p == "/api/environment/setup-python")
            .cloned()
            .expect("setup-python request captured");
        assert_eq!(setup_req.1["cuda"], json!("cuda"));
        assert_eq!(setup_req.1["cuda_channel"], json!("cu128"));
        assert_eq!(setup_req.1["allow_downgrade"], json!(true));

        let train_spec = get_action(ActionId::TrainStart);
        let mut train_vals = default_values(&train_spec);
        train_vals.insert("device".into(), "mps".into());
        let out = execute_action(&client, &url, &cfg, ActionId::TrainStart, &train_vals);
        assert!(out.ok, "{}", out.summary);
        let train_req = captured
            .lock()
            .unwrap()
            .iter()
            .find(|(p, _)| p == "/api/jobs/train")
            .cloned()
            .expect("train request captured");
        assert_eq!(train_req.1["device"], json!("mps"));

        let out = execute_action(
            &client,
            &url,
            &cfg,
            ActionId::AcceleratorCheck,
            &BTreeMap::new(),
        );
        assert!(out.ok, "{}", out.summary);
        assert!(
            captured
                .lock()
                .unwrap()
                .iter()
                .any(|(p, _)| p == "/api/environment/accelerator/check")
        );
        assert!(
            out.summary.contains("detected, not usable"),
            "{}",
            out.summary
        );
        assert!(
            out.summary.contains("motions setup check"),
            "{}",
            out.summary
        );

        server.abort();
    }

    #[test]
    fn adr038_tui_sessions_lines_combine_and_train_flags_parse_and_post() {
        let mut vals = BTreeMap::new();
        vals.insert("strategy".into(), "continue".into());
        let train_spec = get_action(ActionId::TrainStart);
        let mut tv = default_values(&train_spec);
        tv.extend(vals.clone());
        // Server lineage guard (ADR-038): continue accepts exactly one parent.
        vals.insert("parent_run_ids".into(), "run_0001,run_0002".into());
        tv.extend(vals.clone());
        assert!(validate_form_values(&train_spec, &tv).is_err());
        vals.insert("parent_run_ids".into(), "run_0001".into());
        vals.insert("line_id".into(), "line_0002".into());
        vals.insert("rationale".into(), "continue from run_0001".into());
        tv.extend(vals.clone());
        assert!(validate_form_values(&train_spec, &tv).is_ok());
        let cmd = build_cli_command(ActionId::TrainStart, &tv);
        assert!(cmd.contains("--line line_0002"), "{cmd}");
        assert!(cmd.contains("--strategy continue"), "{cmd}");
        assert!(cmd.contains("--parent-run run_0001"), "{cmd}");
        assert!(cmd.contains("--rationale 'continue from run_0001'"), "{cmd}");
        assert!(crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok(), "{cmd}");

        let combine_spec = get_action(ActionId::RunsCombine);
        let mut cv = default_values(&combine_spec);
        cv.insert("strategy".into(), "ensemble".into());
        cv.insert("parent_run_ids".into(), "run_0001,run_0002".into());
        cv.insert("line_id".into(), "line_0002".into());
        cv.insert("config".into(), "{}".into());
        cv.insert("epochs".into(), "12".into());
        cv.insert("seed".into(), "42".into());
        cv.insert("device".into(), "cpu".into());
        cv.insert("rationale".into(), "soup test".into());
        cv.insert("wait".into(), "false".into());
        assert!(validate_form_values(&combine_spec, &cv).is_ok());
        let cmd = build_cli_command(ActionId::RunsCombine, &cv);
        assert!(cmd.contains("motions runs combine --strategy ensemble"), "{cmd}");
        assert!(cmd.contains("--parent-run run_0001"), "{cmd}");
        assert!(cmd.contains("--parent-run run_0002"), "{cmd}");
        assert!(cmd.contains("--line line_0002"), "{cmd}");
        assert!(crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok(), "{cmd}");

        let handoff = build_agent_handoff_markdown_for(
            TuiRoute::Train(TrainView::Step(7)),
            &json!({
                "session_id": "session_0001",
                "line_id": "line_0002",
                "next_action": {
                    "step_id": "trained",
                    "explanation": "next",
                    "command": "motions status",
                    "mcp_tool": "pipeline_status",
                    "mcp_args": {"line_id": "line_0002"}
                },
                "label_counts": {"accepted_train": 3, "accepted_test": 2},
                "test_split_locked": true,
                "test_budget": {"used": 1, "limit": 10},
                "run": {"completed_runs": 4}
            }),
            "http://127.0.0.1:8765",
            "session_0001",
            "Study A",
            "line_0002",
            "Baseline tweaks",
        );
        assert!(handoff.contains("session_0001"), "{handoff}");
        assert!(handoff.contains("line_0002"), "{handoff}");
        assert!(handoff.contains("motions://training-sessions/session_0001/context"), "{handoff}");
        assert!(handoff.contains("motions://training-sessions/session_0001/lines/line_0002/context"), "{handoff}");
        assert!(handoff.contains("training_sessions_get"), "{handoff}");
        assert!(handoff.contains("experiment_lines_get"), "{handoff}");
        assert!(handoff.contains("runs_combine"), "{handoff}");
        assert!(handoff.contains("Train snapshot:"), "{handoff}");
        assert!(handoff.contains("\"accepted_train\":3"), "{handoff}");
        assert!(handoff.contains("\"accepted_test\":2"), "{handoff}");
        let context = handoff
            .split("--- BEGIN PROMPT ---\n")
            .nth(1)
            .and_then(|rest| rest.split("\n\n").next())
            .unwrap();
        assert!(context.chars().count() <= HANDOFF_CONTEXT_MAX_CHARS);
    }

    #[test]
    fn session_update_storage_flags_preview_and_validate() {
        let spec = get_action(ActionId::SessionUpdate);
        assert!(spec.fields.iter().any(|f| f.key == "purge"));
        assert!(spec.fields.iter().any(|f| f.key == "purge_confirm"));
        assert!(spec.fields.iter().any(|f| f.key == "maintenance"));

        let mut vals = default_values(&spec);
        vals.insert("session_id".into(), "session_0002".into());
        vals.insert("maintenance".into(), "dry_run".into());
        assert!(validate_form_values(&spec, &vals).is_ok());
        let cmd = build_cli_command(ActionId::SessionUpdate, &vals);
        assert_eq!(
            cmd,
            "motions sessions update session_0002 --maintenance dry_run"
        );
        assert!(crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok());

        let mut purge = default_values(&spec);
        purge.insert("session_id".into(), "session_0002".into());
        purge.insert("purge".into(), "apply".into());
        purge.insert("purge_confirm".into(), "session_0002".into());
        assert!(validate_form_values(&spec, &purge).is_ok());
        let cmd = build_cli_command(ActionId::SessionUpdate, &purge);
        assert_eq!(
            cmd,
            "motions sessions update session_0002 --purge apply --purge-confirm session_0002"
        );
        assert!(crate::Cli::try_parse_from(shell_words_for_test(&cmd)).is_ok());

        let mut mixed = purge.clone();
        mixed.insert("title".into(), "Renamed".into());
        assert!(
            validate_form_values(&spec, &mixed)
                .unwrap_err()
                .contains("Cannot mix title/status/notes")
        );

        let mut dry_confirm = default_values(&spec);
        dry_confirm.insert("session_id".into(), "session_0002".into());
        dry_confirm.insert("purge".into(), "dry_run".into());
        dry_confirm.insert("purge_confirm".into(), "session_0002".into());
        assert!(
            validate_form_values(&spec, &dry_confirm)
                .unwrap_err()
                .contains("omit it for dry_run")
        );

        let mut both = default_values(&spec);
        both.insert("session_id".into(), "session_0002".into());
        both.insert("purge".into(), "dry_run".into());
        both.insert("maintenance".into(), "dry_run".into());
        assert!(
            validate_form_values(&spec, &both)
                .unwrap_err()
                .contains("Choose either purge or maintenance")
        );
    }

    #[test]
    fn tui_handoff_has_first_time_setup_and_only_relevant_tools() {
        let empty = json!({
            "session_id": "session_0001",
            "line_id": "line_0001",
            "steps": [{"id": "seeing_model", "done": false}],
            "next_action": {
                "step_id": "seeing_model",
                "explanation": "Choose a seeing model",
                "command": "motions models list",
                "mcp_tool": "models_catalog",
                "mcp_args": {}
            }
        });
        let setup = build_agent_handoff_markdown_for(
            TuiRoute::Train(TrainView::Overview),
            &empty,
            "http://127.0.0.1:8765",
            "session_0001",
            "Main Training session",
            "line_0001",
            "Main",
        );
        assert!(setup.contains("first-time motions-lab setup"), "{setup}");
        assert!(setup.contains("do not download"), "{setup}");
        assert!(setup.contains("server_health"), "{setup}");
        assert!(!setup.contains("runs_combine"), "{setup}");
        assert!(!setup.contains("models_download (wait=false)"), "{setup}");

        let step_one = build_agent_handoff_markdown_for(
            TuiRoute::Train(TrainView::Step(1)),
            &empty,
            "http://127.0.0.1:8765",
            "session_0001",
            "Main Training session",
            "line_0001",
            "Main",
        );
        assert!(step_one.contains("models_download (wait=false)"), "{step_one}");
        assert!(!step_one.contains("runs_combine"), "{step_one}");
    }
}
