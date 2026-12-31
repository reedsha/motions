//! Non-blocking TUI application state, derived Desktop-aligned views, and background worker thread.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use motions_workbench::client::Client;
use motions_workbench::{autostart, mcp_install, path_install, service, updater};
use ratatui::text::Line;
use serde_json::{Value, json};

use super::actions::{
    ActionId, ActionOutcome, ActionSpec, FieldKind, NextFormData, SettingsView, TrainView,
    TuiRoute, TuiTab, build_cli_command, default_values, execute_action, filter_actions,
};
use super::logo::render_logo_lines;
use super::theme::Theme;

pub const CANONICAL_STEP_IDS: [&str; 8] = [
    "seeing_model",
    "videos",
    "dots",
    "splits",
    "reps",
    "labels",
    "trained",
    "bundle",
];

pub const LABEL_FILTER_ORDER: [(&str, &str); 7] = [
    ("all", "All"),
    ("pending", "Pending"),
    ("leased", "Reviewing"),
    ("proposed", "Proposed"),
    ("accepted", "Accepted"),
    ("disputed", "Disputed"),
    ("gold", "Gold"),
];

/// Full snapshot fetched off the UI thread so rendering never blocks.
#[derive(Debug, Default)]
pub struct WorkspaceSnapshot {
    pub connected: bool,
    pub server_url: String,
    pub error: Option<String>,
    pub health: Value,
    pub pipeline: Value,
    pub videos: Vec<Value>,
    pub models: Vec<Value>,
    pub active_model_id: Option<String>,
    pub catalog: Vec<Value>,
    pub reps: Vec<Value>,
    pub labels: Vec<Value>,
    pub label_summary: Value,
    pub rubrics: Vec<Value>,
    pub exercises: Vec<Value>,
    pub runs: Vec<Value>,
    pub active_run_id: Option<String>,
    pub jobs: Vec<Value>,
    pub testing_videos: Vec<Value>,
    pub mcp_clients: Vec<Value>,
    pub mcp_meta: Value,
    pub service_status: Value,
    pub path_status: Value,
    pub update_status: Value,
    pub settings: Value,
    pub settings_schema: Vec<Value>,
    pub benchmark: Value,
    pub agent_log: Vec<Value>,
    pub session_id: Option<String>,
    pub session_title: Option<String>,
    pub experiment_lines: Vec<Value>,
}

#[derive(Debug, Clone)]
pub enum DetailFetch {
    DotsSummary(String),
    RunReport(String),
}

pub enum WorkerCmd {
    Refresh,
    RunAction {
        id: ActionId,
        values: BTreeMap<String, String>,
    },
    FetchDetail(DetailFetch),
    Shutdown,
}

pub enum UiEvent {
    Snapshot(Box<WorkspaceSnapshot>),
    ActionDone(ActionOutcome),
    DetailReady { kind: DetailFetch, value: Value },
}

pub struct PaletteState {
    pub query: String,
    pub selected: usize,
    pub matches: Vec<ActionSpec>,
}

impl PaletteState {
    pub fn new() -> Self {
        Self {
            query: String::new(),
            selected: 0,
            matches: filter_actions(""),
        }
    }

    pub fn update_query(&mut self) {
        self.matches = filter_actions(&self.query);
        if self.selected >= self.matches.len() {
            self.selected = self.matches.len().saturating_sub(1);
        }
    }
}

impl Default for PaletteState {
    fn default() -> Self {
        Self::new()
    }
}

pub struct FormState {
    pub spec: ActionSpec,
    pub values: BTreeMap<String, String>,
    pub active_field: usize,
    pub error: Option<String>,
    pub note: Vec<String>,
    pub title_override: Option<String>,
}

impl FormState {
    pub fn new(spec: ActionSpec, prefill: BTreeMap<String, String>) -> Self {
        let mut values = default_values(&spec);
        for (k, v) in prefill {
            values.insert(k, v);
        }
        Self {
            spec,
            values,
            active_field: 0,
            error: None,
            note: Vec::new(),
            title_override: None,
        }
    }

    pub fn from_next(nf: NextFormData) -> Self {
        Self {
            spec: nf.spec,
            values: nf.values,
            active_field: 0,
            error: None,
            note: nf.note,
            title_override: nf.title,
        }
    }

    pub fn current_cli(&self) -> String {
        build_cli_command(self.spec.id, &self.values)
    }

    pub fn cycle_or_toggle_active(&mut self, forward: bool) {
        let Some(field) = self.spec.fields.get(self.active_field) else {
            return;
        };
        if field.read_only {
            return;
        }
        let entry = self
            .values
            .entry(field.key.clone())
            .or_insert_with(|| field.default_value.clone());
        match &field.kind {
            FieldKind::Bool => {
                let is_on = matches!(entry.to_ascii_lowercase().as_str(), "true" | "1" | "yes");
                *entry = if is_on { "false" } else { "true" }.to_string();
            }
            FieldKind::Enum(opts) if !opts.is_empty() => {
                let idx = opts.iter().position(|o| *o == entry.as_str()).unwrap_or(0);
                let next = if forward {
                    (idx + 1) % opts.len()
                } else {
                    (idx + opts.len() - 1) % opts.len()
                };
                *entry = opts[next].clone();
            }
            FieldKind::Text | FieldKind::Enum(_) => {}
        }
    }
}

pub struct ConfirmState {
    pub spec: ActionSpec,
    pub values: BTreeMap<String, String>,
    pub message: String,
}

impl ConfirmState {
    pub fn new(spec: ActionSpec, values: BTreeMap<String, String>) -> Self {
        let message = confirm_message_for(&spec, &values);
        Self {
            spec,
            values,
            message,
        }
    }
}

pub fn confirm_message_for(spec: &ActionSpec, _values: &BTreeMap<String, String>) -> String {
    if spec.id == ActionId::LabelCalibrate {
        return "apply=true will write auto_label_enabled=false into rubrics/<exercise>.json for LLM faults below the kappa threshold (reversible via rubrics set-fault / TUI rubric toggle).".into();
    }
    spec.confirm_summary
        .unwrap_or("Proceed with this action?")
        .to_string()
}

/// True when an action should ask for destructive confirmation before dispatch.
pub fn needs_confirm(spec: &ActionSpec, values: &BTreeMap<String, String>) -> bool {
    if spec.destructive {
        return true;
    }
    if spec.id == ActionId::LabelCalibrate {
        return matches!(
            values.get("apply").map(String::as_str),
            Some("true" | "1" | "yes")
        );
    }
    false
}

pub struct ViewerState {
    pub title: String,
    pub lines: Vec<String>,
    pub scroll: u16,
}

impl ViewerState {
    pub fn from_json(title: String, value: &Value) -> Self {
        let text = if let Some(s) = value.as_str() {
            s.to_string()
        } else {
            serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
        };
        let lines = text.lines().map(str::to_string).collect();
        Self {
            title,
            lines,
            scroll: 0,
        }
    }
}

/// One row in Desktop's `Action`-style panels (`Settings › AI Agents & System`, `Settings › Trained Bundle`).
#[derive(Debug, Clone)]
pub struct ActionRow {
    pub id: ActionId,
    pub label: String,
    pub sub: String,
    pub values: BTreeMap<String, String>,
}

/// One merged Step 6 item matching Desktop's `buildLabelBrowserItems()` shape.
#[derive(Debug, Clone)]
pub struct LabelBrowserItem {
    pub key: String,
    pub rep_id: Option<String>,
    pub label_id: Option<String>,
    pub video_id: String,
    pub exercise_id: String,
    pub split: String,
    pub status: String,
    pub leased: bool,
    pub lease_model: Option<String>,
    pub quality: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub has_label: bool,
    pub label: Option<Value>,
    pub card: Option<Value>,
    pub segment_kind: Option<String>,
}

/// One person group on Step 4 (`Person Splits`).
#[derive(Debug, Clone)]
pub struct PersonRow {
    pub person_id: String,
    pub splits: Vec<String>,
    pub clips: usize,
    pub with_dots: usize,
    pub exercises: Vec<String>,
    pub leak: bool,
    pub first_video_id: String,
}

impl PersonRow {
    pub fn split_label(&self) -> String {
        if self.leak {
            format!("LEAK: {}", self.splits.join("+"))
        } else {
            self.splits.first().cloned().unwrap_or_else(|| "-".into())
        }
    }
}

#[derive(Debug, Clone)]
pub struct GateRow {
    pub key: &'static str,
    pub title: &'static str,
    pub sub: String,
    pub ok: bool,
    pub fix_hint: &'static str,
}

pub struct LiveTrainInfo {
    pub job_id: String,
    pub run_label: String,
    pub progress: f64,
    pub stage_idx: usize,
    pub done_evals: usize,
    pub log_tail: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum TrainingSettingRow {
    Setting(Value),
    TrackerToggle { count: usize, expanded: bool },
}

pub struct AppState {
    pub theme: Theme,
    pub hero_logo: Vec<Line<'static>>,
    pub sidebar_logo: Vec<Line<'static>>,
    pub server_url: String,
    pub actor: String,
    pub connected: bool,
    pub connecting: bool,
    pub last_error: Option<String>,
    pub last_refresh: Instant,
    pub tick_count: u64,

    // Cached server data
    pub health: Value,
    pub pipeline: Value,
    pub videos: Vec<Value>,
    pub models: Vec<Value>,
    pub active_model_id: Option<String>,
    pub catalog: Vec<Value>,
    pub reps: Vec<Value>,
    pub labels: Vec<Value>,
    pub label_summary: Value,
    pub rubrics: Vec<Value>,
    pub exercises: Vec<Value>,
    pub runs: Vec<Value>,
    pub active_run_id: Option<String>,
    pub jobs: Vec<Value>,
    pub testing_videos: Vec<Value>,
    pub last_testing_eval: Option<Value>,
    pub last_bundle_verify: Option<Value>,
    pub mcp_clients: Vec<Value>,
    pub mcp_meta: Value,
    pub service_status: Value,
    pub path_status: Value,
    pub update_status: Value,
    pub settings: Value,
    pub settings_schema: Vec<Value>,
    pub benchmark: Value,
    pub agent_log: Vec<Value>,
    pub session_id: Option<String>,
    pub session_title: Option<String>,
    pub experiment_lines: Vec<Value>,
    pub selected_line_id: String,
    pub dots_summaries: BTreeMap<String, Value>,
    pub run_reports: BTreeMap<String, Value>,

    // Navigation & sub-views
    pub active_tab: TuiTab,
    pub train_view: TrainView,
    pub settings_view: SettingsView,
    pub sidebar_collapsed: bool,
    pub sel_main: [usize; 4],
    pub sel_train: [usize; 9],
    pub sel_settings: [usize; 5],

    // Filters & sub-view toggles
    pub step2_split_filter: Option<String>,
    pub step2_ex_filter: Option<String>,
    pub step5_split_filter: Option<String>,
    pub step5_ex_filter: Option<String>,
    pub label_status_filter: String,
    pub label_ex_filter: Option<String>,
    pub jobs_filter: String, // "all" | "active" | "failed" | "succeeded"
    pub show_tracker_advanced: bool,
    pub step7_budget: String, // "1" | "0.5" | "0.25" | "all"
    pub step7_source_run: Option<String>,
    pub job_log_scroll: u16,
    pub follow_job_logs: bool,

    // Modals & feedback
    pub palette: Option<PaletteState>,
    pub form: Option<FormState>,
    pub confirm: Option<ConfirmState>,
    pub viewer: Option<ViewerState>,
    pub show_help: bool,
    pub help_scroll: u16,
    pub busy_label: Option<String>,
    pub toast: Option<(String, bool, Instant)>,
    pub should_quit: bool,
}

impl AppState {
    pub fn new(theme: Theme, server_url: String, actor: String, initial_route: TuiRoute) -> Self {
        let hero_logo = render_logo_lines(22, 7, theme.bg_shell_rgb(), theme.mode);
        let sidebar_logo = render_logo_lines(20, 6, theme.bg_shell_rgb(), theme.mode);
        let mut s = Self {
            theme,
            hero_logo,
            sidebar_logo,
            server_url,
            actor,
            connected: false,
            connecting: true,
            last_error: None,
            last_refresh: Instant::now() - Duration::from_secs(60),
            tick_count: 0,
            health: Value::Null,
            pipeline: Value::Null,
            videos: Vec::new(),
            models: Vec::new(),
            active_model_id: None,
            catalog: Vec::new(),
            reps: Vec::new(),
            labels: Vec::new(),
            label_summary: Value::Null,
            rubrics: Vec::new(),
            exercises: Vec::new(),
            runs: Vec::new(),
            active_run_id: None,
            jobs: Vec::new(),
            testing_videos: Vec::new(),
            last_testing_eval: None,
            last_bundle_verify: None,
            mcp_clients: Vec::new(),
            mcp_meta: Value::Null,
            service_status: Value::Null,
            path_status: Value::Null,
            update_status: Value::Null,
            settings: Value::Null,
            settings_schema: Vec::new(),
            benchmark: Value::Null,
            agent_log: Vec::new(),
            session_id: None,
            session_title: None,
            experiment_lines: Vec::new(),
            selected_line_id: "line_0001".to_string(),
            dots_summaries: BTreeMap::new(),
            run_reports: BTreeMap::new(),
            active_tab: initial_route.main_tab(),
            train_view: TrainView::Overview,
            settings_view: SettingsView::AiAgents,
            sidebar_collapsed: false,
            sel_main: [0; 4],
            sel_train: [0; 9],
            sel_settings: [0; 5],
            step2_split_filter: None,
            step2_ex_filter: None,
            step5_split_filter: None,
            step5_ex_filter: None,
            label_status_filter: "all".to_string(),
            label_ex_filter: None,
            jobs_filter: "all".to_string(),
            show_tracker_advanced: false,
            step7_budget: "1".to_string(),
            step7_source_run: None,
            job_log_scroll: 0,
            follow_job_logs: true,
            palette: None,
            form: None,
            confirm: None,
            viewer: None,
            show_help: false,
            help_scroll: 0,
            busy_label: None,
            toast: None,
            should_quit: false,
        };
        s.set_route(initial_route);
        s
    }

    pub fn route(&self) -> TuiRoute {
        match self.active_tab {
            TuiTab::Training => TuiRoute::Train(self.train_view),
            TuiTab::Testing => TuiRoute::Testing,
            TuiTab::Settings => TuiRoute::Settings(self.settings_view),
            TuiTab::Activity => TuiRoute::Activity,
        }
    }

    pub fn set_route(&mut self, r: TuiRoute) {
        self.active_tab = r.main_tab();
        match r {
            TuiRoute::Train(v) => self.train_view = v,
            TuiRoute::Testing => {}
            TuiRoute::Settings(sv) => self.settings_view = sv,
            TuiRoute::Activity => {}
        }
        self.job_log_scroll = 0;
        self.clamp_selections();
    }

    /// Pressing main-tab hotkey `1` while inside a Training step returns to Overview (like Desktop sidebar).
    pub fn select_main_tab(&mut self, tab: TuiTab) {
        match tab {
            TuiTab::Training => {
                if self.active_tab == TuiTab::Training {
                    self.train_view = TrainView::Overview;
                }
                self.active_tab = TuiTab::Training;
            }
            other => self.active_tab = other,
        }
        self.clamp_selections();
    }

    pub fn cycle_subview(&mut self, forward: bool) {
        match self.active_tab {
            TuiTab::Training => {
                let len = TrainView::ORDER.len();
                let cur = self.train_view.index();
                let next = if forward {
                    (cur + 1) % len
                } else {
                    (cur + len - 1) % len
                };
                self.train_view = TrainView::ORDER[next];
                self.clamp_selections();
            }
            TuiTab::Settings => {
                let len = SettingsView::ALL.len();
                let cur = self.settings_view.index();
                let next = if forward {
                    (cur + 1) % len
                } else {
                    (cur + len - 1) % len
                };
                self.settings_view = SettingsView::ALL[next];
                self.clamp_selections();
            }
            TuiTab::Testing | TuiTab::Activity => {}
        }
    }

    pub fn settings_obj(&self) -> &Value {
        self.settings.get("settings").unwrap_or(&self.settings)
    }

    pub fn settings_value_at(&self, dotted: &str) -> String {
        let mut cur = self.settings_obj();
        for part in dotted.split('.') {
            cur = match cur.get(part) {
                Some(v) => v,
                None => return String::new(),
            };
        }
        match cur {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }

    pub fn has_active_job(&self) -> bool {
        self.jobs.iter().any(|j| {
            matches!(
                j.get("status").and_then(Value::as_str),
                Some("queued" | "running")
            )
        })
    }

    pub fn active_job(&self) -> Option<&Value> {
        self.jobs.iter().find(|j| {
            matches!(
                j.get("status").and_then(Value::as_str),
                Some("queued" | "running")
            )
        })
    }

    pub fn running_job_for_kind(&self, kind: &str) -> Option<&Value> {
        self.jobs.iter().find(|j| {
            j.get("kind").and_then(Value::as_str) == Some(kind)
                && matches!(
                    j.get("status").and_then(Value::as_str),
                    Some("queued" | "running")
                )
        })
    }

    pub fn selected_line_title(&self) -> Option<String> {
        self.experiment_lines
            .iter()
            .find(|l| l.get("line_id").and_then(Value::as_str) == Some(self.selected_line_id.as_str()))
            .and_then(|l| l.get("title").and_then(Value::as_str))
            .map(str::to_string)
    }

    pub fn cycle_selected_line(&mut self) {
        if self.experiment_lines.is_empty() {
            self.selected_line_id = "line_0001".to_string();
            return;
        }
        let cur = self
            .experiment_lines
            .iter()
            .position(|l| l.get("line_id").and_then(Value::as_str) == Some(self.selected_line_id.as_str()))
            .unwrap_or(0);
        let next = self.experiment_lines[(cur + 1) % self.experiment_lines.len()]
            .get("line_id")
            .and_then(Value::as_str)
            .unwrap_or("line_0001");
        self.selected_line_id = next.to_string();
    }

    pub fn disputed_count(&self) -> usize {
        self.label_summary
            .get("disputed")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or_else(|| {
                self.labels
                    .iter()
                    .filter(|l| l.get("status").and_then(Value::as_str) == Some("disputed"))
                    .count()
            })
    }

    pub fn available_update_tag(&self) -> Option<&str> {
        if self
            .update_status
            .get("update_available")
            .and_then(Value::as_bool)
            != Some(true)
        {
            return None;
        }
        let tag = self
            .update_status
            .get("latest_tag")
            .and_then(Value::as_str)?;
        let dismissed = self
            .update_status
            .get("dismissed_version")
            .and_then(Value::as_str);
        if dismissed == Some(tag) {
            None
        } else {
            Some(tag)
        }
    }

    pub fn broken_mcp_count(&self) -> usize {
        self.mcp_clients
            .iter()
            .filter(|c| {
                c.get("installed").and_then(Value::as_bool) == Some(true)
                    && c.get("healthy").and_then(Value::as_bool) == Some(false)
            })
            .count()
    }

    pub fn apply_snapshot(&mut self, snap: WorkspaceSnapshot) {
        self.connecting = false;
        self.connected = snap.connected;
        if !snap.server_url.is_empty() {
            self.server_url = snap.server_url;
        }
        self.last_error = snap.error;
        self.last_refresh = Instant::now();
        self.health = snap.health;
        self.pipeline = snap.pipeline;
        self.videos = snap.videos;
        self.models = snap.models;
        self.active_model_id = snap.active_model_id;
        self.catalog = snap.catalog;
        self.reps = snap.reps;
        self.labels = snap.labels;
        self.label_summary = snap.label_summary;
        self.rubrics = snap.rubrics;
        self.exercises = snap.exercises;
        self.runs = snap.runs;
        self.active_run_id = snap.active_run_id.or_else(|| {
            self.health
                .get("active_run_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
        self.jobs = snap.jobs;
        self.testing_videos = snap.testing_videos;
        self.mcp_clients = snap.mcp_clients;
        self.mcp_meta = snap.mcp_meta;
        self.service_status = snap.service_status;
        self.path_status = snap.path_status;
        self.update_status = snap.update_status;
        self.settings = snap.settings;
        self.settings_schema = snap.settings_schema;
        self.benchmark = snap.benchmark;
        self.agent_log = snap.agent_log;
        if snap.session_id.is_some() {
            self.session_id = snap.session_id;
        }
        if snap.session_title.is_some() {
            self.session_title = snap.session_title;
        }
        if !snap.experiment_lines.is_empty() {
            self.experiment_lines = snap.experiment_lines;
        }
        self.clamp_selections();
    }

    pub fn apply_outcome(&mut self, out: ActionOutcome) {
        self.busy_label = None;
        self.set_toast(out.summary.clone(), !out.ok);
        if out.id == ActionId::TestingEval
            && out.ok
            && let Some(val) = out.detail_json.clone()
        {
            self.last_testing_eval = Some(val);
        }
        if out.id == ActionId::BundleVerify && out.ok {
            self.last_bundle_verify = out.detail_json.clone();
        }
        if out.id == ActionId::UpdatePrefs
            && out.ok
            && let Some(v) = out.detail_json.clone()
        {
            self.update_status = v;
        }
        if matches!(
            out.id,
            ActionId::ExtractDots
                | ActionId::DotsImport
                | ActionId::VideosDelete
                | ActionId::VideosImport
                | ActionId::DatasetImport
        ) {
            self.dots_summaries.clear();
        }
        if matches!(
            out.id,
            ActionId::TrainStart | ActionId::RunsCombine | ActionId::RunDelete
        ) {
            self.run_reports.clear();
        }
        if out.id == ActionId::RunGet
            && let Some(v) = out.detail_json.as_ref()
            && let Some(run_id) = v.pointer("/run/run_id").and_then(Value::as_str)
            && v.get("benchmark_report").is_some_and(|r| !r.is_null())
        {
            self.run_reports.insert(run_id.to_string(), v.clone());
        }

        if let Some(nf) = out.next_form {
            self.form = Some(FormState::from_next(*nf));
        } else if let (Some(title), Some(val)) = (out.viewer_title, out.detail_json) {
            self.viewer = Some(ViewerState::from_json(title, &val));
        }
        if let Some(tab) = out.switch_tab {
            self.active_tab = tab;
        }
        if let Some(route) = out.switch_route {
            self.set_route(route);
        }
        self.clamp_selections();
    }

    pub fn apply_detail(&mut self, kind: DetailFetch, value: Value) {
        match kind {
            DetailFetch::DotsSummary(vid) => {
                self.dots_summaries.insert(vid, value);
            }
            DetailFetch::RunReport(rid) => {
                self.run_reports.insert(rid, value);
            }
        }
    }

    pub fn set_toast(&mut self, msg: String, is_err: bool) {
        self.toast = Some((msg, is_err, Instant::now() + Duration::from_secs(6)));
    }

    pub fn active_toast(&self) -> Option<(&str, bool)> {
        self.toast.as_ref().and_then(|(msg, is_err, exp)| {
            if Instant::now() < *exp {
                Some((msg.as_str(), *is_err))
            } else {
                None
            }
        })
    }

    // -----------------------------------------------------------------------
    // Canonical derived views (Desktop parity)
    // -----------------------------------------------------------------------

    /// Always 8 canonical Training steps in order, merged with server `pipeline.steps`.
    pub fn all_steps(&self) -> Vec<Value> {
        let titles = [
            "Seeing Model",
            "Videos",
            "Body Dots",
            "Person Splits",
            "Rep Cards",
            "Rep Labels",
            "Train & Compare",
            "Load Bundle",
        ];
        let server_steps = self.pipeline.get("steps").and_then(Value::as_array);
        CANONICAL_STEP_IDS
            .iter()
            .enumerate()
            .map(|(i, id)| {
                if let Some(st) = server_steps.and_then(|arr| {
                    arr.iter()
                        .find(|s| s.get("id").and_then(Value::as_str) == Some(*id))
                }) {
                    st.clone()
                } else {
                    json!({
                        "id": id,
                        "title": titles[i],
                        "done": false,
                        "run_state": "pending",
                        "detail": "Waiting for server data…",
                    })
                }
            })
            .collect()
    }

    pub fn pipeline_run(&self) -> &Value {
        self.pipeline.get("run").unwrap_or(&Value::Null)
    }

    pub fn next_action_step_id(&self) -> Option<&str> {
        self.pipeline
            .pointer("/next_action/step_id")
            .and_then(Value::as_str)
    }

    /// Unified Seeing Models list merging catalog and installed models (Desktop Step 1 unified grid).
    pub fn unified_models(&self) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::new();
        for m in &self.models {
            let mut item = m.clone();
            item["source"] = json!("installed");
            item["installed"] = json!(true);
            item["active"] = json!(
                self.active_model_id.as_deref() == item.get("model_id").and_then(Value::as_str)
            );
            out.push(item);
        }
        for c in &self.catalog {
            let cid = c.get("model_id").and_then(Value::as_str).unwrap_or("");
            if out
                .iter()
                .any(|m| m.get("model_id").and_then(Value::as_str) == Some(cid))
            {
                // Enrich installed entry with catalog metadata (input size, download info).
                if let Some(existing) = out
                    .iter_mut()
                    .find(|m| m.get("model_id").and_then(Value::as_str) == Some(cid))
                {
                    for k in ["input_size", "notes", "sha256"] {
                        if existing.get(k).is_none_or(|v| v.is_null()) && c.get(k).is_some() {
                            existing[k] = c[k].clone();
                        }
                    }
                }
                continue;
            }
            let mut item = c.clone();
            item["source"] = json!("catalog");
            item["installed"] = json!(false);
            item["active"] = json!(false);
            out.push(item);
        }
        out
    }

    pub fn filtered_videos(&self) -> Vec<&Value> {
        self.videos
            .iter()
            .filter(|v| {
                self.step2_split_filter
                    .as_deref()
                    .is_none_or(|s| v.get("split").and_then(Value::as_str) == Some(s))
            })
            .filter(|v| {
                self.step2_ex_filter
                    .as_deref()
                    .is_none_or(|e| v.get("exercise_id").and_then(Value::as_str) == Some(e))
            })
            .collect()
    }

    pub fn people_rows(&self) -> Vec<PersonRow> {
        type PersonAcc = (BTreeSet<String>, usize, usize, BTreeSet<String>, String);
        let mut map: BTreeMap<String, PersonAcc> = BTreeMap::new();
        for v in &self.videos {
            let pid = v
                .get("person_id")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let sp = v
                .get("split")
                .and_then(Value::as_str)
                .unwrap_or("train")
                .to_string();
            let ex = v
                .get("exercise_id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string();
            let vid = v
                .get("video_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let has_dots = v
                .get("dot_table_path")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let entry = map
                .entry(pid)
                .or_insert_with(|| (BTreeSet::new(), 0, 0, BTreeSet::new(), vid));
            entry.0.insert(sp);
            entry.1 += 1;
            if has_dots {
                entry.2 += 1;
            }
            entry.3.insert(ex);
        }
        map.into_iter()
            .map(
                |(person_id, (splits, clips, with_dots, ex_set, first_video_id))| {
                    let splits_vec: Vec<String> = splits.into_iter().collect();
                    PersonRow {
                        leak: splits_vec.len() > 1,
                        person_id,
                        splits: splits_vec,
                        clips,
                        with_dots,
                        exercises: ex_set.into_iter().collect(),
                        first_video_id,
                    }
                },
            )
            .collect()
    }

    pub fn filtered_reps(&self) -> Vec<&Value> {
        self.reps
            .iter()
            .filter(|r| {
                self.step5_split_filter
                    .as_deref()
                    .is_none_or(|s| r.get("split").and_then(Value::as_str) == Some(s))
            })
            .filter(|r| {
                self.step5_ex_filter
                    .as_deref()
                    .is_none_or(|e| r.get("exercise_id").and_then(Value::as_str) == Some(e))
            })
            .collect()
    }

    pub fn active_lease_map(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        if let Some(arr) = self
            .label_summary
            .get("active_leases")
            .and_then(Value::as_array)
        {
            for l in arr {
                if let Some(rid) = l.get("rep_id").and_then(Value::as_str) {
                    out.insert(
                        rid.to_string(),
                        l.get("model")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    );
                }
            }
        }
        out
    }

    /// Exact Desktop `buildLabelBrowserItems()` logic (cards ∪ labels, matching by rep_id or time overlap).
    pub fn all_label_browser_items(&self) -> Vec<LabelBrowserItem> {
        let leases = self.active_lease_map();
        let mut items = Vec::new();
        let mut by_rep: BTreeMap<&str, &Value> = BTreeMap::new();
        for l in &self.labels {
            if let Some(rid) = l
                .get("rep_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && !by_rep.contains_key(rid)
            {
                by_rep.insert(rid, l);
            }
        }
        let mut matched_ids: BTreeSet<String> = BTreeSet::new();
        let video_splits: BTreeMap<&str, &str> = self
            .videos
            .iter()
            .filter_map(|v| Some((v.get("video_id")?.as_str()?, v.get("split")?.as_str()?)))
            .collect();

        for card in &self.reps {
            let Some(rid) = card
                .get("rep_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let mut label = by_rep.get(rid).copied();
            if label.is_none() {
                let c_start = card
                    .pointer("/rep/start_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let c_end = card
                    .pointer("/rep/end_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let c_vid = card.get("video_id").and_then(Value::as_str).unwrap_or("");
                label = self.labels.iter().find(|l| {
                    let l_rep_empty = l
                        .get("rep_id")
                        .and_then(Value::as_str)
                        .is_none_or(|s| s.is_empty());
                    let l_vid = l.get("video_id").and_then(Value::as_str).unwrap_or("");
                    if !l_rep_empty || l_vid != c_vid {
                        return false;
                    }
                    let l_start = l.get("start_ms").and_then(Value::as_u64).unwrap_or(0);
                    let l_end = l.get("end_ms").and_then(Value::as_u64).unwrap_or(0);
                    l_start.max(c_start) < l_end.min(c_end)
                });
            }
            if let Some(l) = label
                && let Some(lid) = l.get("label_id").and_then(Value::as_str)
            {
                matched_ids.insert(lid.to_string());
            }
            let status = label
                .and_then(|l| l.get("status").and_then(Value::as_str))
                .unwrap_or("pending")
                .to_string();
            let quality = label
                .and_then(|l| l.get("quality").and_then(Value::as_str))
                .unwrap_or("-")
                .to_string();
            let video_id = card
                .get("video_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let split = card
                .get("split")
                .and_then(Value::as_str)
                .or_else(|| video_splits.get(video_id.as_str()).copied())
                .unwrap_or("-")
                .to_string();
            let exercise_id = card
                .get("exercise_id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string();
            let segment_kind = card
                .get("segment_kind")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| self.segmentation_mode_for(&exercise_id));
            items.push(LabelBrowserItem {
                key: format!("rep:{rid}"),
                rep_id: Some(rid.to_string()),
                label_id: label
                    .and_then(|l| l.get("label_id").and_then(Value::as_str))
                    .map(str::to_string),
                video_id,
                exercise_id,
                split,
                status,
                leased: leases.contains_key(rid),
                lease_model: leases.get(rid).cloned(),
                quality,
                start_ms: card
                    .pointer("/rep/start_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                end_ms: card
                    .pointer("/rep/end_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                has_label: label.is_some(),
                label: label.cloned(),
                card: Some(card.clone()),
                segment_kind,
            });
        }

        for l in &self.labels {
            let lid = l.get("label_id").and_then(Value::as_str).unwrap_or("");
            if matched_ids.contains(lid) {
                continue;
            }
            let rid_opt = l
                .get("rep_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let leased = rid_opt.as_ref().is_some_and(|r| leases.contains_key(r));
            let video_id = l
                .get("video_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let split = video_splits
                .get(video_id.as_str())
                .copied()
                .unwrap_or("-")
                .to_string();
            let exercise_id = l
                .get("exercise_id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string();
            items.push(LabelBrowserItem {
                key: format!("label:{lid}"),
                rep_id: rid_opt,
                label_id: if lid.is_empty() {
                    None
                } else {
                    Some(lid.to_string())
                },
                video_id,
                exercise_id: exercise_id.clone(),
                split,
                status: l
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("accepted")
                    .to_string(),
                leased,
                lease_model: None,
                quality: l
                    .get("quality")
                    .and_then(Value::as_str)
                    .unwrap_or("-")
                    .to_string(),
                start_ms: l.get("start_ms").and_then(Value::as_u64).unwrap_or(0),
                end_ms: l.get("end_ms").and_then(Value::as_u64).unwrap_or(0),
                has_label: true,
                label: Some(l.clone()),
                card: None,
                segment_kind: self.segmentation_mode_for(&exercise_id),
            });
        }
        items
    }

    pub fn label_items_for_filter<'a>(
        all: &'a [LabelBrowserItem],
        filter: &str,
    ) -> Vec<&'a LabelBrowserItem> {
        // Exact Desktop `getBrowserItemsForFilter` predicates.
        match filter {
            "all" => all.iter().collect(),
            "leased" => all
                .iter()
                .filter(|it| it.rep_id.is_some() && it.leased)
                .collect(),
            "pending" => all
                .iter()
                .filter(|it| !it.has_label && !it.leased)
                .collect(),
            other => all
                .iter()
                .filter(|it| it.has_label && it.status == other)
                .collect(),
        }
    }

    pub fn label_filter_pills(&self) -> Vec<(&'static str, &'static str, usize, bool)> {
        let all = self.all_label_browser_items();
        LABEL_FILTER_ORDER
            .iter()
            .map(|(key, label)| {
                let count = Self::label_items_for_filter(&all, key).len();
                (*key, *label, count, *key == self.label_status_filter)
            })
            .collect()
    }

    pub fn filtered_label_items(&self) -> Vec<LabelBrowserItem> {
        let all = self.all_label_browser_items();
        let by_status = Self::label_items_for_filter(&all, &self.label_status_filter);
        by_status
            .into_iter()
            .filter(|it| {
                self.label_ex_filter
                    .as_deref()
                    .is_none_or(|ex| it.exercise_id == ex)
            })
            .cloned()
            .collect()
    }

    pub fn display_runs(&self) -> Vec<Value> {
        // ADR-038: the selected Experiment line scopes Step 7 Run History and
        // Combine parent prefill, matching the HTTP `GET /api/runs?line_id=` filter.
        let selected_line = self.selected_line_id.as_str();
        let mut runs: Vec<Value> = if selected_line.is_empty() || selected_line == "all" {
            self.runs.clone()
        } else {
            self.runs
                .iter()
                .filter(|r| {
                    r.get("line_id")
                        .and_then(Value::as_str)
                        .unwrap_or("line_0001")
                        == selected_line
                })
                .cloned()
                .collect()
        };
        // Pin live run first like Desktop Run History.
        runs.sort_by_key(|r| {
            let is_live = self
                .active_run_id
                .as_deref()
                .is_some_and(|a| r.get("run_id").and_then(Value::as_str) == Some(a))
                || r.get("status").and_then(Value::as_str) == Some("promoted");
            (
                !is_live,
                -(r.get("created_at_ms").and_then(Value::as_u64).unwrap_or(0) as i128),
            )
        });
        runs
    }

    pub fn filtered_jobs(&self) -> Vec<&Value> {
        self.jobs
            .iter()
            .filter(|j| {
                let st = j.get("status").and_then(Value::as_str).unwrap_or("");
                match self.jobs_filter.as_str() {
                    "active" => matches!(st, "queued" | "running"),
                    "failed" => st == "failed",
                    "succeeded" => st == "succeeded",
                    _ => true,
                }
            })
            .collect()
    }

    pub fn segmentation_mode_for(&self, exercise_id: &str) -> Option<String> {
        self.exercises
            .iter()
            .find(|e| e.get("exercise_id").and_then(Value::as_str) == Some(exercise_id))
            .and_then(|e| e.get("segmentation_mode").and_then(Value::as_str))
            .map(str::to_string)
    }

    pub fn exercise_list(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for r in &self.rubrics {
            if let Some(ex) = r.get("exercise_id").and_then(Value::as_str) {
                set.insert(ex.to_string());
            }
        }
        if set.is_empty() {
            for ex in ["squat", "glute_bridge", "bird_dog"] {
                set.insert(ex.to_string());
            }
        }
        set.into_iter().collect()
    }

    pub fn step7_gates(&self) -> Vec<GateRow> {
        let with_dots = self
            .videos
            .iter()
            .filter(|v| {
                v.get("dot_table_path")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            })
            .count();
        let lc = self.pipeline.get("label_counts").unwrap_or(&Value::Null);
        let train_labels = lc
            .get("accepted_train")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let test_labels = lc.get("accepted_test").and_then(Value::as_u64).unwrap_or(0);
        let rec_per = self
            .pipeline
            .pointer("/split_health/summary/recordings_per_split")
            .unwrap_or(&Value::Null);
        let tr_clips = rec_per
            .get("train")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| {
                self.videos
                    .iter()
                    .filter(|v| v.get("split").and_then(Value::as_str) == Some("train"))
                    .count() as u64
            });
        let te_clips = rec_per
            .get("test")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| {
                self.videos
                    .iter()
                    .filter(|v| v.get("split").and_then(Value::as_str) == Some("test"))
                    .count() as u64
            });
        let env = self.health.get("environment").unwrap_or(&Value::Null);
        let py_ready = env
            .get("python_training_ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let py_sub = if py_ready {
            "PyTorch virtual environment and motions_py ready".to_string()
        } else {
            env.get("python_issue")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("Missing Python training env")
                .to_string()
        };
        vec![
            GateRow {
                key: "dots",
                title: "Body dots extracted",
                sub: format!("{with_dots} of {} clips have dot tables", self.videos.len()),
                ok: with_dots > 0,
                fix_hint: "press 3 (or [ ) to open Step 3 Body Dots",
            },
            GateRow {
                key: "train",
                title: "Train labels",
                sub: format!("{train_labels} accepted/gold in train ({tr_clips} train clips)"),
                ok: train_labels > 0,
                fix_hint: if tr_clips == 0 {
                    "open Step 4 Splits (s)"
                } else {
                    "open Step 6 Labels (l)"
                },
            },
            GateRow {
                key: "test",
                title: "Held-out test labels",
                sub: format!("{test_labels} accepted/gold in test ({te_clips} test clips)"),
                ok: test_labels > 0,
                fix_hint: if te_clips == 0 {
                    "open Step 4 Splits (s)"
                } else {
                    "open Step 6 Labels (l)"
                },
            },
            GateRow {
                key: "python",
                title: "Python training environment",
                sub: py_sub,
                ok: py_ready,
                fix_hint: "press E to run Python setup now",
            },
        ]
    }

    pub fn live_train_info(&self) -> Option<LiveTrainInfo> {
        let job = self.running_job_for_kind("train_benchmark")?;
        let progress = job
            .get("progress")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let logs: Vec<String> = job
            .get("logs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let has_bench = logs
            .iter()
            .any(|l| l.contains("Running 3-way + MAE benchmark"))
            || progress >= 0.1;
        let has_export = logs
            .iter()
            .any(|l| l.contains("Exporting ONNX shipping bundle"))
            || progress >= 0.78;
        let has_final = logs.iter().any(|l| l.trim().starts_with("Promoting ")) || progress >= 0.92;
        let stage_idx = if has_final {
            3
        } else if has_export {
            2
        } else if has_bench {
            1
        } else {
            0
        };

        let mut tags = BTreeSet::new();
        for l in &logs {
            let t = l.trim();
            if let Some(rest) = t.strip_prefix('[')
                && let Some(end) = rest.find(']')
            {
                let head = &rest[..end];
                let tail = rest[end + 1..].trim_start();
                let model_ok = [
                    "baseline_1_rust_angle_rules",
                    "supervised_tcn",
                    "jepa_sigreg",
                    "mae",
                ]
                .iter()
                .any(|p| head.starts_with(p));
                if model_ok && tail.starts_with("phase_acc=") {
                    tags.insert(head.to_string());
                }
            }
        }
        let done_evals = if stage_idx > 1 {
            10
        } else {
            tags.len().min(10)
        };
        let non_empty: Vec<String> = logs
            .iter()
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .collect();
        let tail: Vec<String> = non_empty.iter().rev().take(5).rev().cloned().collect();
        let run_label = job
            .pointer("/stats/run_id")
            .and_then(Value::as_str)
            .or_else(|| job.get("run_id").and_then(Value::as_str))
            .map(str::to_string)
            .unwrap_or_else(|| {
                let n = self
                    .pipeline_run()
                    .get("current_number")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                format!("Run {n}")
            });
        Some(LiveTrainInfo {
            job_id: job
                .get("job_id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string(),
            run_label,
            progress,
            stage_idx,
            done_evals,
            log_tail: tail,
        })
    }

    /// Benchmark rows + selected_model + source label for Step 7's right stage.
    pub fn step7_benchmark_view(&self) -> (Vec<Value>, Option<String>, String, bool) {
        match &self.step7_source_run {
            None => {
                let rows = self
                    .benchmark
                    .get("results")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let sel = self
                    .benchmark
                    .get("selected_model")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                (rows, sel, "Live champion report".to_string(), false)
            }
            Some(rid) => {
                if let Some(cached) = self.run_reports.get(rid) {
                    let report = cached
                        .get("benchmark_report")
                        .filter(|r| !r.is_null())
                        .unwrap_or(cached);
                    let rows = report
                        .get("results")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let sel = report
                        .get("selected_model")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            cached
                                .pointer("/run/selected_model")
                                .and_then(Value::as_str)
                        })
                        .map(str::to_string);
                    (rows, sel, format!("{rid} snapshot"), false)
                } else {
                    (Vec::new(), None, format!("{rid} (loading…)"), true)
                }
            }
        }
    }

    pub fn cycle_step7_source(&mut self, cmd_tx: &Sender<WorkerCmd>) {
        let mut options: Vec<Option<String>> = vec![None];
        for r in &self.runs {
            if let Some(id) = r.get("run_id").and_then(Value::as_str) {
                options.push(Some(id.to_string()));
            }
        }
        let cur_idx = options
            .iter()
            .position(|o| *o == self.step7_source_run)
            .unwrap_or(0);
        let next = options[(cur_idx + 1) % options.len()].clone();
        self.step7_source_run = next.clone();
        if let Some(rid) = next
            && !self.run_reports.contains_key(&rid)
        {
            let _ = cmd_tx.send(WorkerCmd::FetchDetail(DetailFetch::RunReport(rid)));
        }
    }

    pub fn cycle_step7_budget(&mut self) {
        self.step7_budget = match self.step7_budget.as_str() {
            "1" => "0.5",
            "0.5" => "0.25",
            "0.25" => "all",
            _ => "1",
        }
        .to_string();
    }

    // -----------------------------------------------------------------------
    // Settings categories (Desktop's 5 settings tabs)
    // -----------------------------------------------------------------------

    pub fn detection_settings(&self) -> Vec<Value> {
        self.settings_schema
            .iter()
            .filter(|e| {
                e.get("key")
                    .and_then(Value::as_str)
                    .is_some_and(|k| k.starts_with("bridge."))
            })
            .cloned()
            .collect()
    }

    pub fn training_settings_rows(&self) -> Vec<TrainingSettingRow> {
        let main_keys = [
            "default_judging_engine",
            "default_train_epochs",
            "split_train_ratio",
            "split_val_ratio",
            "split_seed",
            "consensus_min_votes",
            "label_lease_secs",
        ];
        let mut out = Vec::new();
        for k in main_keys {
            if let Some(e) = self
                .settings_schema
                .iter()
                .find(|e| e.get("key").and_then(Value::as_str) == Some(k))
            {
                out.push(TrainingSettingRow::Setting(e.clone()));
            }
        }
        let tracker: Vec<Value> = self
            .settings_schema
            .iter()
            .filter(|e| {
                e.get("key")
                    .and_then(Value::as_str)
                    .is_some_and(|k| k.starts_with("tracker."))
            })
            .cloned()
            .collect();
        if !tracker.is_empty() || self.settings_schema.is_empty() {
            out.push(TrainingSettingRow::TrackerToggle {
                count: tracker.len(),
                expanded: self.show_tracker_advanced,
            });
            if self.show_tracker_advanced {
                for t in tracker {
                    out.push(TrainingSettingRow::Setting(t));
                }
            }
        }
        out
    }

    pub fn ai_agents_action_rows(&self) -> Vec<ActionRow> {
        let def_tr = self
            .mcp_meta
            .get("default_transport")
            .and_then(Value::as_str)
            .unwrap_or("stdio");
        let mk = |id: ActionId, label: &str, sub: &str, pre: &[(&str, &str)]| ActionRow {
            id,
            label: label.to_string(),
            sub: sub.to_string(),
            values: pre
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        };
        vec![
            mk(
                ActionId::McpInstall,
                "Connect / Repair Selected AI Agents",
                "Server policy; backs up configs (.motions.bak) first",
                &[("transport", def_tr)],
            ),
            mk(
                ActionId::McpStatus,
                "Inspect MCP Client Status JSON",
                "Full /api/mcp/clients report with health diagnostics",
                &[],
            ),
            mk(
                ActionId::McpConfig,
                "Copy / View MCP Config Snippets",
                "stdio and Streamable HTTP mcpServers JSON",
                &[],
            ),
            mk(
                ActionId::McpUninstall,
                "Disconnect AI Agents (MCP)",
                "Remove motions entries without touching other servers",
                &[],
            ),
            mk(
                ActionId::SetupPython,
                "Set Up Python Training Env",
                "Create/repair .venv with PyTorch + motions_py wheel",
                &[],
            ),
            mk(
                ActionId::AcceleratorCheck,
                "Try Again: Check GPU / Accelerator",
                "Force fresh detection and GPU self-test (no reinstall)",
                &[],
            ),
            mk(
                ActionId::ServiceInstall,
                "Enable Background Server Auto-Start",
                "Per-user login auto-start on server listen port",
                &[],
            ),
            mk(
                ActionId::ServiceUninstall,
                "Disable Background Server Auto-Start",
                "Remove login auto-start service",
                &[],
            ),
            mk(
                ActionId::ServiceStatus,
                "View Service Status",
                "Login auto-start mechanism & port status",
                &[],
            ),
            mk(
                ActionId::PathInstall,
                "Add motions CLI to PATH",
                "Per-user bin link + shell profile block",
                &[],
            ),
            mk(
                ActionId::PathUninstall,
                "Remove motions CLI from PATH",
                "Undo managed PATH registration",
                &[],
            ),
            mk(
                ActionId::UpdateStatus,
                "View Software Update Status",
                "Cached version & auto-check settings",
                &[],
            ),
            mk(
                ActionId::UpdateCheck,
                "Check for Software Updates",
                "Query GitHub Releases now",
                &[],
            ),
            mk(
                ActionId::UpdatePrefs,
                "Update Preferences (auto-check / dismiss)",
                "Toggle auto-check or dismiss version",
                &[],
            ),
            mk(
                ActionId::UpdateInstall,
                "Install Software Update",
                "SHA-256 verified CLI/desktop update",
                &[],
            ),
            mk(
                ActionId::ServerStart,
                "Start Local Server",
                "Start shared engine in background",
                &[],
            ),
            mk(
                ActionId::ServerRestart,
                "Restart Local Server",
                "Graceful stop + start (sync version)",
                &[],
            ),
            mk(
                ActionId::ServerStop,
                "Stop Local Server",
                "Graceful shutdown of HTTP server",
                &[],
            ),
            mk(
                ActionId::StressTest,
                "Run Bridge/Bundle Stress Tests",
                "Local Phase 5 edge-case diagnostics",
                &[],
            ),
            mk(
                ActionId::SettingsSchema,
                "View Settings Schema & Ranges",
                "All 32 editable keys, types, min/max, defaults",
                &[],
            ),
        ]
    }

    pub fn bundle_action_rows(&self) -> Vec<ActionRow> {
        let mk = |id: ActionId, label: &str, sub: &str, pre: &[(&str, &str)]| ActionRow {
            id,
            label: label.to_string(),
            sub: sub.to_string(),
            values: pre
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        };
        let cur_dir = self.settings_value_at("bundle_dir");
        vec![
            mk(
                ActionId::BundleVerify,
                "Verify Current Bundle (v)",
                "Check manifest, SHA-256 checksums & smoke inference",
                &[],
            ),
            mk(
                ActionId::BundleLoad,
                "Load Bundle into Server (l)",
                "Load verified bundle so Testing uses trained model",
                &[],
            ),
            mk(
                ActionId::BundleVerify,
                "Verify Custom Bundle Folder…",
                "Verify any bundle directory path",
                &[("dir", cur_dir.as_str())],
            ),
            mk(
                ActionId::SettingSet,
                "Edit Bundle Folder Setting (bundle_dir)",
                "Change settings.bundle_dir (auto-reloads if changed)",
                &[("key", "bundle_dir"), ("value", cur_dir.as_str())],
            ),
            mk(
                ActionId::BundleBench,
                "Benchmark Bundle CPU Latency",
                "Local host pose/bridge/judging timing (motions bundle bench)",
                &[],
            ),
            mk(
                ActionId::SettingsReset,
                "Reset All Settings to Defaults",
                "Factory defaults for bridge, tracker, splits & training",
                &[],
            ),
        ]
    }

    // -----------------------------------------------------------------------
    // Selection & CLI preview (always points to a runnable one-command CLI)
    // -----------------------------------------------------------------------

    pub fn current_sel(&self) -> usize {
        self.get_route_sel()
    }

    pub fn current_list_len(&self) -> usize {
        match self.route() {
            TuiRoute::Train(TrainView::Overview) => 8,
            TuiRoute::Train(TrainView::Step(1)) => self.unified_models().len(),
            TuiRoute::Train(TrainView::Step(2)) => self.filtered_videos().len(),
            TuiRoute::Train(TrainView::Step(3)) => self.videos.len(),
            TuiRoute::Train(TrainView::Step(4)) => self.people_rows().len(),
            TuiRoute::Train(TrainView::Step(5)) => self.filtered_reps().len(),
            TuiRoute::Train(TrainView::Step(6)) => self.filtered_label_items().len(),
            TuiRoute::Train(TrainView::Step(7)) => self.display_runs().len(),
            TuiRoute::Train(TrainView::Step(_)) => self.display_runs().len(),
            TuiRoute::Testing => self.testing_videos.len(),
            TuiRoute::Settings(SettingsView::AiAgents) => self.ai_agents_action_rows().len(),
            TuiRoute::Settings(SettingsView::SeeingModels) => self.unified_models().len(),
            TuiRoute::Settings(SettingsView::Bundle) => self.bundle_action_rows().len(),
            TuiRoute::Settings(SettingsView::Detection) => self.detection_settings().len(),
            TuiRoute::Settings(SettingsView::Training) => self.training_settings_rows().len(),
            TuiRoute::Activity => self.filtered_jobs().len(),
        }
    }

    pub fn move_selection(&mut self, delta: isize) {
        let max = self.current_list_len();
        let next = {
            let cur = self.get_route_sel();
            if max == 0 {
                0
            } else {
                (cur as isize + delta).clamp(0, max as isize - 1) as usize
            }
        };
        self.set_route_sel(next);
        if self.active_tab == TuiTab::Activity {
            self.job_log_scroll = 0;
            self.follow_job_logs = true;
        }
    }

    pub fn clamp_selections(&mut self) {
        let max = self.current_list_len();
        if max == 0 {
            self.set_route_sel(0);
        } else if self.get_route_sel() >= max {
            self.set_route_sel(max - 1);
        }
    }

    pub fn get_route_sel(&self) -> usize {
        match self.route() {
            TuiRoute::Train(TrainView::Overview) => self.sel_train[0],
            TuiRoute::Train(v) => self.sel_train[v.index()],
            TuiRoute::Testing => self.sel_main[1],
            TuiRoute::Settings(sv) => self.sel_settings[sv.index()],
            TuiRoute::Activity => self.sel_main[3],
        }
    }

    pub fn set_route_sel(&mut self, val: usize) {
        match self.route() {
            TuiRoute::Train(TrainView::Overview) => self.sel_train[0] = val,
            TuiRoute::Train(v) => self.sel_train[v.index()] = val,
            TuiRoute::Testing => self.sel_main[1] = val,
            TuiRoute::Settings(sv) => self.sel_settings[sv.index()] = val,
            TuiRoute::Activity => self.sel_main[3] = val,
        }
    }

    pub fn current_cli_preview(&self) -> String {
        if let Some(ref c) = self.confirm {
            return build_cli_command(c.spec.id, &c.values);
        }
        if let Some(ref f) = self.form {
            return f.current_cli();
        }
        if let Some(ref p) = self.palette
            && let Some(spec) = p.matches.get(p.selected)
        {
            return build_cli_command(spec.id, &default_values(spec));
        }
        match self.route() {
            TuiRoute::Train(TrainView::Overview) => {
                let n = self.get_route_sel().min(7) as u8 + 1;
                match n {
                    1 => "motions models list --with-active --human".into(),
                    2 => "motions videos list --human".into(),
                    3 => "motions extract --skip-existing --human".into(),
                    4 => "motions splits auto --human".into(),
                    5 => "motions reps propose --human".into(),
                    6 => "motions label summary --human".into(),
                    7 => format!("motions train --line {}", self.selected_line_id),
                    _ => "motions bundle verify --human".into(),
                }
            }
            TuiRoute::Train(TrainView::Step(1)) => {
                let models = self.unified_models();
                if let Some(m) = models.get(self.get_route_sel()) {
                    let mid = m
                        .get("model_id")
                        .and_then(Value::as_str)
                        .unwrap_or("movenet_lightning");
                    let installed = m.get("installed").and_then(Value::as_bool).unwrap_or(false);
                    if installed {
                        format!("motions models use {mid}")
                    } else {
                        format!("motions models download {mid}")
                    }
                } else {
                    "motions models list --with-active --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(2)) => {
                let vids = self.filtered_videos();
                if let Some(v) = vids.get(self.get_route_sel()) {
                    let id = v
                        .get("video_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<video_id>");
                    format!("motions videos dots-summary {id}")
                } else {
                    "motions videos list --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(3)) => {
                if let Some(v) = self.videos.get(self.get_route_sel()) {
                    let id = v
                        .get("video_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<video_id>");
                    format!("motions extract --video-id {id} --skip-existing")
                } else {
                    "motions extract --skip-existing".into()
                }
            }
            TuiRoute::Train(TrainView::Step(4)) => {
                if let Some(p) = self.people_rows().get(self.get_route_sel()) {
                    format!("motions videos list --person-id {} --human", p.person_id)
                } else {
                    "motions splits auto --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(5)) => {
                let reps = self.filtered_reps();
                if let Some(r) = reps.get(self.get_route_sel()) {
                    let rid = r
                        .get("rep_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<rep_id>");
                    format!("motions reps inspect {rid} --include-metrics")
                } else {
                    "motions reps list --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(6)) => {
                let items = self.filtered_label_items();
                if let Some(it) = items.get(self.get_route_sel()) {
                    if let Some(lid) = it.label_id.as_deref() {
                        format!(
                            "motions label resolve {lid} --overall {} --status accepted",
                            if it.quality.is_empty() || it.quality == "-" {
                                "good"
                            } else {
                                &it.quality
                            }
                        )
                    } else if let Some(rid) = it.rep_id.as_deref() {
                        format!("motions reps inspect {rid} --include-metrics")
                    } else {
                        "motions label summary --human".into()
                    }
                } else {
                    "motions label summary --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(7)) => {
                let runs = self.display_runs();
                if let Some(r) = runs.get(self.get_route_sel()) {
                    let rid = r
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<run_id>");
                    format!("motions runs get {rid}")
                } else {
                    "motions benchmark --human".into()
                }
            }
            TuiRoute::Train(TrainView::Step(_)) => {
                let runs = self.display_runs();
                if let Some(r) = runs.get(self.get_route_sel()) {
                    let rid = r
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<run_id>");
                    format!("motions runs promote {rid}")
                } else {
                    "motions bundle verify --human".into()
                }
            }
            TuiRoute::Testing => {
                if let Some(v) = self.testing_videos.get(self.get_route_sel()) {
                    let id = v
                        .get("video_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<testvid_id>");
                    let has_dots = v.get("dot_table_path").and_then(Value::as_str).is_some();
                    if has_dots {
                        format!("motions testing eval {id}")
                    } else {
                        format!("motions testing extract {id}")
                    }
                } else {
                    "motions testing list --human".into()
                }
            }
            TuiRoute::Settings(SettingsView::AiAgents) => {
                let rows = self.ai_agents_action_rows();
                if let Some(r) = rows.get(self.get_route_sel()) {
                    build_cli_command(r.id, &r.values)
                } else {
                    "motions mcp status --human".into()
                }
            }
            TuiRoute::Settings(SettingsView::SeeingModels) => {
                let models = self.unified_models();
                if let Some(m) = models.get(self.get_route_sel()) {
                    let mid = m
                        .get("model_id")
                        .and_then(Value::as_str)
                        .unwrap_or("movenet_lightning");
                    if m.get("installed").and_then(Value::as_bool).unwrap_or(false) {
                        format!("motions models use {mid}")
                    } else {
                        format!("motions models download {mid}")
                    }
                } else {
                    "motions models catalog --human".into()
                }
            }
            TuiRoute::Settings(SettingsView::Bundle) => {
                let rows = self.bundle_action_rows();
                if let Some(r) = rows.get(self.get_route_sel()) {
                    build_cli_command(r.id, &r.values)
                } else {
                    "motions bundle verify --human".into()
                }
            }
            TuiRoute::Settings(SettingsView::Detection) => {
                let entries = self.detection_settings();
                if let Some(e) = entries.get(self.get_route_sel()) {
                    let k = e.get("key").and_then(Value::as_str).unwrap_or("");
                    let v = self.settings_value_at(k);
                    format!(
                        "motions settings set {k}={}",
                        if v.is_empty() { "<value>" } else { &v }
                    )
                } else {
                    "motions settings schema".into()
                }
            }
            TuiRoute::Settings(SettingsView::Training) => {
                let rows = self.training_settings_rows();
                match rows.get(self.get_route_sel()) {
                    Some(TrainingSettingRow::Setting(e)) => {
                        let k = e.get("key").and_then(Value::as_str).unwrap_or("");
                        let v = self.settings_value_at(k);
                        format!(
                            "motions settings set {k}={}",
                            if v.is_empty() { "<value>" } else { &v }
                        )
                    }
                    _ => "motions settings get".into(),
                }
            }
            TuiRoute::Activity => {
                let jobs = self.filtered_jobs();
                if let Some(j) = jobs.get(self.get_route_sel()) {
                    let id = j
                        .get("job_id")
                        .and_then(Value::as_str)
                        .unwrap_or("<job_id>");
                    format!("motions jobs get {id} --human")
                } else {
                    "motions jobs list --human".into()
                }
            }
        }
    }
}

/// Latest log line for a JobRecord (JobRecord has `logs`, not `message`).
pub fn job_status_line(j: &Value) -> String {
    if let Some(err) = j
        .get("error")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return err.to_string();
    }
    if let Some(last) = j
        .get("logs")
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .rev()
                .find(|l| l.as_str().is_some_and(|s| !s.trim().is_empty()))
        })
        .and_then(Value::as_str)
    {
        return last.to_string();
    }
    j.get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

/// Spawns the background worker thread handling HTTP calls & local helpers.
pub fn spawn_worker(
    initial_server: String,
    actor: String,
    autostart_cfg: autostart::AutostartConfig,
) -> (Sender<WorkerCmd>, Receiver<UiEvent>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ev_tx, ev_rx) = mpsc::channel::<UiEvent>();

    thread::spawn(move || {
        let mut server_url = initial_server;
        let mut client = Client::with_dynamic_autostart(&server_url, &actor, autostart_cfg.clone());

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Refresh => {
                    if !autostart::is_workbench_healthy(&server_url) {
                        if let Some((rec, _)) =
                            autostart::discover_running_server(autostart_cfg.data_dir.as_deref())
                        {
                            server_url = rec.url;
                        } else if autostart_cfg.enabled
                            && let Ok((url, _)) =
                                autostart::ensure_default_server_running(8765, &autostart_cfg)
                        {
                            server_url = url;
                        }
                    }
                    if server_url != client.server() {
                        client = Client::with_dynamic_autostart(
                            &server_url,
                            &actor,
                            autostart_cfg.clone(),
                        );
                    }
                    let snap = fetch_snapshot(&server_url, &actor);
                    if ev_tx.send(UiEvent::Snapshot(Box::new(snap))).is_err() {
                        break;
                    }
                }
                WorkerCmd::FetchDetail(df) => {
                    if server_url != client.server() {
                        client = Client::with_dynamic_autostart(
                            &server_url,
                            &actor,
                            autostart_cfg.clone(),
                        );
                    }
                    let res = match &df {
                        DetailFetch::DotsSummary(vid) => client.get(&format!(
                            "/api/videos/{}/dots/summary",
                            motions_workbench::client::encode_path_segment(vid)
                        )),
                        DetailFetch::RunReport(rid) => client.get(&format!(
                            "/api/runs/{}",
                            motions_workbench::client::encode_path_segment(rid)
                        )),
                    };
                    if let Ok(val) = res
                        && ev_tx
                            .send(UiEvent::DetailReady {
                                kind: df,
                                value: val,
                            })
                            .is_err()
                    {
                        break;
                    }
                }
                WorkerCmd::RunAction { id, values } => {
                    if server_url != client.server() {
                        client = Client::with_dynamic_autostart(
                            &server_url,
                            &actor,
                            autostart_cfg.clone(),
                        );
                    }
                    let outcome = execute_action(&client, &server_url, &autostart_cfg, id, &values);
                    // Pick up any new server URL returned by ServerStart/ServerRestart immediately.
                    if let Some(new_url) = outcome
                        .detail_json
                        .as_ref()
                        .and_then(|d| d.get("url"))
                        .and_then(Value::as_str)
                        && new_url != server_url
                        && autostart::is_workbench_healthy(new_url)
                    {
                        server_url = new_url.to_string();
                        client = Client::with_dynamic_autostart(
                            &server_url,
                            &actor,
                            autostart_cfg.clone(),
                        );
                    }
                    let discovered = client.server();
                    if discovered != server_url && autostart::is_workbench_healthy(&discovered) {
                        server_url = discovered;
                    }
                    let refresh = outcome.refresh_needed;
                    if ev_tx.send(UiEvent::ActionDone(outcome)).is_err() {
                        break;
                    }
                    if refresh {
                        let snap = fetch_snapshot(&server_url, &actor);
                        if ev_tx.send(UiEvent::Snapshot(Box::new(snap))).is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });

    (cmd_tx, ev_rx)
}

fn extract_array(v: &Value, key: &str) -> Vec<Value> {
    v.as_array()
        .cloned()
        .or_else(|| v.get(key).and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

fn fetch_snapshot(server_url: &str, actor: &str) -> WorkspaceSnapshot {
    // Polling uses no-autostart client so manually stopping the server is respected.
    let client = Client::new(server_url, actor);
    let mut snap = WorkspaceSnapshot {
        server_url: server_url.to_string(),
        ..WorkspaceSnapshot::default()
    };

    // Local fallbacks used only if server is offline.
    let env = mcp_install::PlatformEnv::current();
    let local_clients = mcp_install::list_client_statuses_for_server(&env, Some(server_url));
    snap.mcp_clients = serde_json::to_value(&local_clients)
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    snap.mcp_meta = json!({
        "clients": local_clients,
        "cli_available": true,
        "default_transport": "stdio",
        "unhealthy_count": snap.mcp_clients.iter().filter(|c| c.get("installed").and_then(Value::as_bool) == Some(true) && c.get("healthy").and_then(Value::as_bool) == Some(false)).count(),
    });
    let port = server_url
        .trim_end_matches('/')
        .rsplit(':')
        .next()
        .and_then(|s| s.split('/').next().unwrap_or("8765").parse::<u16>().ok())
        .unwrap_or(8765);
    snap.service_status = serde_json::to_value(service::service_status(
        &env,
        &service::ServiceOptions {
            port,
            ..service::ServiceOptions::default()
        },
    ))
    .unwrap_or(Value::Null);
    snap.path_status = serde_json::to_value(path_install::path_status(
        &path_install::PathEnv::current(),
        None,
    ))
    .unwrap_or(Value::Null);
    let data_dir = autostart::default_user_data_dir();
    let (cached_upd, _) = updater::get_cached_status(&data_dir);
    snap.update_status = serde_json::to_value(cached_upd).unwrap_or(Value::Null);

    match client.get("/api/health") {
        Ok(h) => {
            snap.connected = true;
            snap.health = h;
            if let Some(arid) = snap.health.get("active_run_id").and_then(Value::as_str) {
                snap.active_run_id = Some(arid.to_string());
            }
        }
        Err(err) => {
            snap.connected = false;
            snap.error = err
                .to_json()
                .get("error")
                .and_then(Value::as_str)
                .map(str::to_string);
            return snap;
        }
    }

    // Server-backed endpoints (identical source of truth as Desktop UI).
    if let Ok(upd) = client.get("/api/updates/status") {
        snap.update_status = upd;
    }
    if let Ok(mc) = client.get("/api/mcp/clients") {
        if let Some(arr) = mc.get("clients").and_then(Value::as_array) {
            snap.mcp_clients = arr.clone();
        }
        snap.mcp_meta = mc;
    }
    if let Ok(st) = client.get("/api/service/status") {
        snap.service_status = st;
    }
    if let Ok(ps) = client.get("/api/path/status") {
        snap.path_status = ps;
    }

    snap.pipeline = client.get("/api/pipeline/status").unwrap_or(Value::Null);
    if let Ok(v) = client.get_with_query("/api/videos", &[("limit", "500")]) {
        snap.videos = extract_array(&v, "videos");
    }
    if let Ok(m) = client.get_with_query("/api/models", &[("with_active", "true")]) {
        snap.active_model_id = m
            .get("active_pose_model_id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or(snap.active_model_id);
        snap.models = m
            .get("models")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
    }
    snap.catalog = client
        .get("/api/models/catalog")
        .ok()
        .map(|v| extract_array(&v, "catalog"))
        .unwrap_or_default();
    if let Ok(r) = client.get_with_query(
        "/api/reps",
        &[("compact", "true"), ("limit", "500"), ("offset", "0")],
    ) {
        snap.reps = extract_array(&r, "reps");
    }
    if let Ok(l) = client.get_with_query(
        "/api/labels",
        &[
            ("include_submissions", "false"),
            ("limit", "500"),
            ("offset", "0"),
        ],
    ) {
        snap.labels = extract_array(&l, "labels");
    }
    snap.label_summary = client
        .get("/api/label-tasks/summary")
        .unwrap_or(Value::Null);
    snap.rubrics = client
        .get("/api/rubrics")
        .ok()
        .map(|v| extract_array(&v, "rubrics"))
        .unwrap_or_default();
    snap.exercises = client
        .get("/api/exercises")
        .ok()
        .map(|v| extract_array(&v, "exercises"))
        .unwrap_or_default();
    if let Ok(r) = client.get_with_query("/api/runs", &[("limit", "50")]) {
        if let Some(aid) = r.get("active_run_id").and_then(Value::as_str) {
            snap.active_run_id = Some(aid.to_string());
        }
        snap.runs = r
            .get("runs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
    }
    if let Ok(j) = client.get_with_query(
        "/api/jobs",
        &[("envelope", "true"), ("limit", "50"), ("max_logs", "200")],
    ) {
        snap.jobs = extract_array(&j, "jobs");
    }
    snap.testing_videos = client
        .get("/api/testing/videos")
        .ok()
        .map(|v| extract_array(&v, "videos"))
        .unwrap_or_default();
    snap.settings = client.get("/api/settings").unwrap_or(json!({}));
    snap.settings_schema = client
        .get("/api/settings/schema")
        .ok()
        .map(|v| extract_array(&v, "schema"))
        .unwrap_or_default();
    snap.benchmark = client.get("/api/benchmark").unwrap_or(Value::Null);
    snap.agent_log = client
        .get_with_query("/api/agent-log", &[("limit", "30")])
        .ok()
        .map(|v| extract_array(&v, "entries"))
        .unwrap_or_default();
    snap.session_id = snap
        .health
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| snap.pipeline.get("session_id").and_then(Value::as_str).map(str::to_string));
    snap.session_title = snap
        .health
        .get("session_title")
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Ok(lines) = client.get("/api/experiment-lines") {
        snap.experiment_lines = extract_array(&lines, "lines");
        if snap.session_id.is_none() {
            snap.session_id = lines
                .get("session_id")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
    }
    snap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::theme::{ColorMode, Theme};

    fn app() -> AppState {
        AppState::new(
            Theme::new(ColorMode::TrueColor),
            "http://127.0.0.1:8765".into(),
            "human:tui".into(),
            TuiRoute::Train(TrainView::Overview),
        )
    }

    #[test]
    fn display_runs_scopes_to_selected_experiment_line() {
        let mut a = app();
        a.runs = vec![
            json!({"run_id": "run_0001", "line_id": "line_0001", "created_at_ms": 100}),
            json!({"run_id": "run_0002", "line_id": "line_0002", "created_at_ms": 200}),
            json!({"run_id": "run_0003", "line_id": "line_0002", "created_at_ms": 300}),
        ];
        a.selected_line_id = "line_0001".into();
        let runs = a.display_runs();
        let ids: Vec<&str> = runs.iter().filter_map(|r| r["run_id"].as_str()).collect();
        assert_eq!(ids, vec!["run_0001"]);
        a.selected_line_id = "line_0002".into();
        let runs = a.display_runs();
        let ids: Vec<&str> = runs.iter().filter_map(|r| r["run_id"].as_str()).collect();
        assert_eq!(ids, vec!["run_0003", "run_0002"]);
        a.selected_line_id = "all".into();
        assert_eq!(a.display_runs().len(), 3);
    }

    #[test]
    fn label_browser_matches_desktop_filter_predicates_and_quality_field() {
        let mut a = app();
        a.reps = vec![
            json!({"rep_id": "vid1_r0", "video_id": "vid1", "exercise_id": "squat", "split": "train", "rep": {"start_ms": 0, "end_ms": 1000}}),
            json!({"rep_id": "vid1_r1", "video_id": "vid1", "exercise_id": "squat", "split": "train", "rep": {"start_ms": 1100, "end_ms": 2000}}),
            json!({"rep_id": "vid2_r0", "video_id": "vid2", "exercise_id": "bird_dog", "split": "test", "rep": {"start_ms": 0, "end_ms": 1000}}),
        ];
        a.labels = vec![
            json!({"label_id": "lbl_1", "rep_id": "vid1_r0", "video_id": "vid1", "exercise_id": "squat", "status": "disputed", "quality": "needs_work"}),
            json!({"label_id": "lbl_manual", "rep_id": null, "video_id": "vid1", "exercise_id": "squat", "status": "accepted", "quality": "good", "start_ms": 1200, "end_ms": 1900}),
        ];
        a.label_summary = json!({
            "active_leases": [{"rep_id": "vid2_r0", "model": "m1"}]
        });
        a.videos = vec![
            json!({"video_id": "vid1", "split": "train"}),
            json!({"video_id": "vid2", "split": "test"}),
        ];

        let pills: std::collections::BTreeMap<&str, usize> = a
            .label_filter_pills()
            .into_iter()
            .map(|(k, _, n, _)| (k, n))
            .collect();
        // vid1_r0 -> disputed, vid1_r1 -> matches manual label via overlap -> accepted, vid2_r0 -> leased
        assert_eq!(pills["all"], 3);
        assert_eq!(pills["disputed"], 1);
        assert_eq!(pills["accepted"], 1);
        assert_eq!(pills["leased"], 1);
        assert_eq!(pills["pending"], 0);

        a.label_status_filter = "disputed".into();
        let disp = a.filtered_label_items();
        assert_eq!(disp.len(), 1);
        assert_eq!(
            disp[0].quality, "needs_work",
            "must read RepLabel.quality not 'overall'"
        );
    }

    #[test]
    fn people_rows_flags_cross_split_person_leakage() {
        let mut a = app();
        a.videos = vec![
            json!({"video_id": "v1", "person_id": "p1", "split": "train", "exercise_id": "squat"}),
            json!({"video_id": "v2", "person_id": "p1", "split": "test", "exercise_id": "squat"}),
            json!({"video_id": "v3", "person_id": "p2", "split": "train", "exercise_id": "squat"}),
        ];
        let rows = a.people_rows();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].leak);
        assert!(rows[0].split_label().starts_with("LEAK"));
        assert!(!rows[1].leak);
    }

    #[test]
    fn unified_models_deduplicates_catalog_and_installed() {
        let mut a = app();
        a.models = vec![json!({"model_id": "mv1", "name": "MoveNet Lightning"})];
        a.active_model_id = Some("mv1".into());
        a.catalog = vec![
            json!({"model_id": "mv1", "name": "Catalog Lightning"}),
            json!({"model_id": "mv2", "name": "MoveNet Thunder"}),
        ];
        let u = a.unified_models();
        assert_eq!(u.len(), 2);
        assert_eq!(u[0]["installed"], json!(true));
        assert_eq!(u[0]["active"], json!(true));
        assert_eq!(u[1]["installed"], json!(false));
    }

    #[test]
    fn step7_live_train_info_tracks_stage_and_eval_counter_like_desktop() {
        let mut a = app();
        a.jobs = vec![json!({
            "job_id": "job_1", "kind": "train_benchmark", "status": "running", "progress": 0.2,
            "logs": [
                "[supervised_tcn budget=1] phase_acc=0.4",
                "[jepa_sigreg budget=1] phase_acc=0.5",
                "[supervised_tcn budget=1] phase_acc=0.4",
                "Running 3-way + MAE benchmark started"
            ]
        })];
        let info = a.live_train_info().expect("live training info");
        assert_eq!(info.stage_idx, 1);
        assert_eq!(info.done_evals, 2, "unique model+budget tags counted once");
        assert!(a.step7_gates().len() == 4);
    }
}
