//! Non-blocking TUI application state and background worker thread.

use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use motions_workbench::client::Client;
use motions_workbench::{autostart, mcp_install, path_install, service, updater};
use ratatui::text::Line;
use serde_json::{Value, json};

use super::actions::{ActionId, ActionOutcome, ActionSpec, FieldKind, TuiTab, build_cli_command, default_values, execute_action, filter_actions, get_action};
use super::logo::render_logo_lines;
use super::theme::Theme;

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
    pub runs: Vec<Value>,
    pub active_run_id: Option<String>,
    pub jobs: Vec<Value>,
    pub testing_videos: Vec<Value>,
    pub mcp_clients: Vec<Value>,
    pub service_status: Value,
    pub path_status: Value,
    pub update_status: Value,
    pub settings: Value,
    pub benchmark: Value,
    pub agent_log: Vec<Value>,
}

pub enum WorkerCmd {
    Refresh,
    RunAction {
        id: ActionId,
        values: BTreeMap<String, String>,
    },
    Shutdown,
}

pub enum UiEvent {
    Snapshot(Box<WorkspaceSnapshot>),
    ActionDone(ActionOutcome),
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
}

impl FormState {
    pub fn new(spec: ActionSpec, prefill: BTreeMap<String, String>) -> Self {
        let mut values = default_values(&spec);
        for (k, v) in prefill {
            if !v.is_empty() {
                values.insert(k, v);
            }
        }
        Self {
            spec,
            values,
            active_field: 0,
            error: None,
        }
    }

    pub fn current_cli(&self) -> String {
        build_cli_command(self.spec.id, &self.values)
    }

    pub fn cycle_or_toggle_active(&mut self, forward: bool) {
        let Some(field) = self.spec.fields.get(self.active_field) else {
            return;
        };
        let entry = self
            .values
            .entry(field.key.to_string())
            .or_insert_with(|| field.default_value.to_string());
        match field.kind {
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
                *entry = opts[next].to_string();
            }
            FieldKind::Text | FieldKind::Enum(_) => {}
        }
    }
}

pub struct ConfirmState {
    pub spec: ActionSpec,
    pub values: BTreeMap<String, String>,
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

pub struct AppState {
    pub theme: Theme,
    pub hero_logo: Vec<Line<'static>>,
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
    pub runs: Vec<Value>,
    pub active_run_id: Option<String>,
    pub jobs: Vec<Value>,
    pub testing_videos: Vec<Value>,
    pub last_testing_eval: Option<Value>,
    pub mcp_clients: Vec<Value>,
    pub service_status: Value,
    pub path_status: Value,
    pub update_status: Value,
    pub settings: Value,
    pub settings_rows: Vec<(String, String)>,
    pub benchmark: Value,
    pub agent_log: Vec<Value>,

    // Navigation & overlays
    pub active_tab: TuiTab,
    pub selected: [usize; 7],
    pub job_log_scroll: u16,
    pub palette: Option<PaletteState>,
    pub form: Option<FormState>,
    pub confirm: Option<ConfirmState>,
    pub viewer: Option<ViewerState>,
    pub show_help: bool,

    // Status feedback
    pub busy_label: Option<String>,
    pub toast: Option<(String, bool, Instant)>,
    pub should_quit: bool,
}

impl AppState {
    pub fn new(
        theme: Theme,
        server_url: String,
        actor: String,
        initial_tab: TuiTab,
    ) -> Self {
        let hero_logo = render_logo_lines(22, 8, theme.bg_panel_rgb(), theme.mode);
        Self {
            theme,
            hero_logo,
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
            runs: Vec::new(),
            active_run_id: None,
            jobs: Vec::new(),
            testing_videos: Vec::new(),
            last_testing_eval: None,
            mcp_clients: Vec::new(),
            service_status: Value::Null,
            path_status: Value::Null,
            update_status: Value::Null,
            settings: Value::Null,
            settings_rows: Vec::new(),
            benchmark: Value::Null,
            agent_log: Vec::new(),
            active_tab: initial_tab,
            selected: [0; 7],
            job_log_scroll: 0,
            palette: None,
            form: None,
            confirm: None,
            viewer: None,
            show_help: false,
            busy_label: None,
            toast: None,
            should_quit: false,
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
        if self.update_status.get("update_available").and_then(Value::as_bool) != Some(true) {
            return None;
        }
        let tag = self.update_status.get("latest_tag").and_then(Value::as_str)?;
        let dismissed = self.update_status.get("dismissed_version").and_then(Value::as_str);
        if dismissed == Some(tag) {
            None
        } else {
            Some(tag)
        }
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
        self.runs = snap.runs;
        self.active_run_id = snap.active_run_id;
        self.jobs = snap.jobs;
        self.testing_videos = snap.testing_videos;
        self.mcp_clients = snap.mcp_clients;
        self.service_status = snap.service_status;
        self.path_status = snap.path_status;
        self.update_status = snap.update_status;
        self.settings = snap.settings;
        self.settings_rows = flatten_settings(&self.settings);
        self.benchmark = snap.benchmark;
        self.agent_log = snap.agent_log;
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
        if let Some(title) = out.viewer_title
            && let Some(val) = out.detail_json
        {
            self.viewer = Some(ViewerState::from_json(title, &val));
        }
        if let Some(tab) = out.switch_tab {
            self.active_tab = tab;
        }
    }

    pub fn set_toast(&mut self, msg: String, is_err: bool) {
        self.toast = Some((msg, is_err, Instant::now() + Duration::from_secs(5)));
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

    pub fn clamp_selections(&mut self) {
        let lens = [
            self.overview_items().len(),
            self.videos.len(),
            self.labels.len(),
            self.runs.len(),
            self.testing_videos.len(),
            self.jobs.len(),
            self.settings_rows.len(),
        ];
        for (idx, &max) in lens.iter().enumerate() {
            if max == 0 {
                self.selected[idx] = 0;
            } else if self.selected[idx] >= max {
                self.selected[idx] = max - 1;
            }
        }
    }

    pub fn current_sel(&self) -> usize {
        self.selected[self.active_tab as usize]
    }

    pub fn move_selection(&mut self, delta: isize) {
        let max = match self.active_tab {
            TuiTab::Overview => self.overview_items().len(),
            TuiTab::Dataset => self.videos.len(),
            TuiTab::Review => self.labels.len(),
            TuiTab::Models => self.runs.len(),
            TuiTab::Testing => self.testing_videos.len(),
            TuiTab::Jobs => self.jobs.len(),
            TuiTab::System => self.settings_rows.len(),
        };
        if max == 0 {
            self.selected[self.active_tab as usize] = 0;
            return;
        }
        let cur = self.selected[self.active_tab as usize] as isize;
        let next = (cur + delta).clamp(0, max as isize - 1) as usize;
        self.selected[self.active_tab as usize] = next;
        if self.active_tab == TuiTab::Jobs {
            self.job_log_scroll = 0;
        }
    }

    /// Returns the quick actions displayed on the `Overview` tab.
    pub fn overview_items(&self) -> Vec<(ActionId, String)> {
        vec![
            (ActionId::ModelDownload, "Download Apache-2.0 seeing model".to_string()),
            (ActionId::VideosImport, "Import video into dataset".to_string()),
            (ActionId::DatasetImport, "Import dataset manifest JSON".to_string()),
            (ActionId::ExtractDots, "Extract body dots (skip existing)".to_string()),
            (ActionId::SplitsAuto, "Auto-assign person-level splits".to_string()),
            (ActionId::RepsPropose, "Propose rep task cards".to_string()),
            (ActionId::LabelAutolabel, "Run batch auto-labeler".to_string()),
            (ActionId::TrainStart, "Train & benchmark models".to_string()),
            (ActionId::BundleVerify, "Verify ONNX bundle".to_string()),
            (ActionId::McpInstall, "Connect AI agents (MCP)".to_string()),
            (ActionId::OpenGui, "Open motions-lab GUI (video views)".to_string()),
        ]
    }

    /// Returns the exact one-command CLI equivalent for the currently focused UI item.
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
        match self.active_tab {
            TuiTab::Overview => {
                let items = self.overview_items();
                if let Some((id, _)) = items.get(self.current_sel()) {
                    let spec = get_action(*id);
                    build_cli_command(*id, &default_values(&spec))
                } else {
                    "motions status --human".to_string()
                }
            }
            TuiTab::Dataset => {
                if let Some(v) = self.videos.get(self.current_sel()) {
                    let id = v.get("video_id").and_then(Value::as_str).unwrap_or("<video_id>");
                    format!("motions videos dots-summary {id}")
                } else {
                    "motions videos list --human".to_string()
                }
            }
            TuiTab::Review => {
                if let Some(l) = self.labels.get(self.current_sel()) {
                    let id = l.get("label_id").and_then(Value::as_str).unwrap_or("<label_id>");
                    let status = l.get("status").and_then(Value::as_str).unwrap_or("");
                    if status == "disputed" {
                        format!("motions label resolve {id} --overall good --status accepted")
                    } else {
                        format!("motions labels list --rep-id {}", l.get("rep_id").and_then(Value::as_str).unwrap_or("<rep_id>"))
                    }
                } else {
                    "motions label summary --human".to_string()
                }
            }
            TuiTab::Models => {
                if let Some(r) = self.runs.get(self.current_sel()) {
                    let id = r.get("run_id").and_then(Value::as_str).unwrap_or("<run_id>");
                    format!("motions runs promote {id}")
                } else {
                    "motions runs list --human".to_string()
                }
            }
            TuiTab::Testing => {
                if let Some(v) = self.testing_videos.get(self.current_sel()) {
                    let id = v.get("video_id").and_then(Value::as_str).unwrap_or("<testvid_id>");
                    if v.get("dot_table_path").and_then(Value::as_str).is_some() {
                        format!("motions testing eval {id} --engine baseline")
                    } else {
                        format!("motions testing extract {id} --wait")
                    }
                } else {
                    "motions testing list --human".to_string()
                }
            }
            TuiTab::Jobs => {
                if let Some(j) = self.jobs.get(self.current_sel()) {
                    let id = j.get("job_id").and_then(Value::as_str).unwrap_or("<job_id>");
                    format!("motions jobs get {id} --human")
                } else {
                    "motions jobs list --human".to_string()
                }
            }
            TuiTab::System => {
                if let Some((k, v)) = self.settings_rows.get(self.current_sel()) {
                    format!("motions settings set {k}={v}")
                } else {
                    "motions mcp status --human".to_string()
                }
            }
        }
    }
}

fn flatten_settings(root: &Value) -> Vec<(String, String)> {
    let target = root.get("settings").unwrap_or(root);
    let mut rows = Vec::new();
    flatten_inner("", target, &mut rows);
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

fn flatten_inner(prefix: &str, v: &Value, out: &mut Vec<(String, String)>) {
    match v {
        Value::Object(map) => {
            for (k, child) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_inner(&path, child, out);
            }
        }
        Value::Null => {}
        other => {
            let val_str = match other {
                Value::String(s) => s.clone(),
                _ => other.to_string(),
            };
            out.push((prefix.to_string(), val_str));
        }
    }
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
        let mut first_refresh = true;

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Refresh => {
                    if !autostart::is_workbench_healthy(&server_url) {
                        if let Some((rec, _)) =
                            autostart::discover_running_server(autostart_cfg.data_dir.as_deref())
                        {
                            server_url = rec.url;
                        } else if first_refresh
                            && autostart_cfg.enabled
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
                    first_refresh = false;
                    let snap = fetch_snapshot(&server_url, &actor, &autostart_cfg);
                    if ev_tx.send(UiEvent::Snapshot(Box::new(snap))).is_err() {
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
                    let outcome =
                        execute_action(&client, &server_url, &autostart_cfg, id, &values);
                    let discovered = client.server();
                    if discovered != server_url && autostart::is_workbench_healthy(&discovered) {
                        server_url = discovered;
                    }
                    let refresh = outcome.refresh_needed;
                    if ev_tx.send(UiEvent::ActionDone(outcome)).is_err() {
                        break;
                    }
                    if refresh {
                        let snap = fetch_snapshot(&server_url, &actor, &autostart_cfg);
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

fn fetch_snapshot(
    server_url: &str,
    actor: &str,
    autostart_cfg: &autostart::AutostartConfig,
) -> WorkspaceSnapshot {
    // Use no-autostart client for polling so stopping the server doesn't silently restart it.
    let client = Client::new(server_url, actor);
    let mut snap = WorkspaceSnapshot {
        server_url: server_url.to_string(),
        ..WorkspaceSnapshot::default()
    };

    // Local host checks always succeed even if server is offline.
    let env = mcp_install::PlatformEnv::current();
    snap.mcp_clients = serde_json::to_value(mcp_install::list_client_statuses_for_server(
        &env,
        Some(server_url),
    ))
    .ok()
    .and_then(|v| v.as_array().cloned())
    .unwrap_or_default();
    snap.service_status =
        serde_json::to_value(service::service_status(&env, &service::ServiceOptions::default()))
            .unwrap_or(Value::Null);
    snap.path_status =
        serde_json::to_value(path_install::path_status(&path_install::PathEnv::current(), None))
            .unwrap_or(Value::Null);
    let data_dir = autostart::default_user_data_dir();
    let (cached_upd, _) = updater::get_cached_status(&data_dir);
    snap.update_status = serde_json::to_value(cached_upd).unwrap_or(Value::Null);
    let _ = autostart_cfg;

    match client.get("/api/health") {
        Ok(h) => {
            snap.connected = true;
            snap.health = h;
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

    if let Ok(upd) = client.get("/api/updates/status") {
        snap.update_status = upd;
    }

    snap.pipeline = client.get("/api/pipeline/status").unwrap_or(Value::Null);
    snap.videos = client
        .get_with_query("/api/videos", &[("limit", "200")])
        .ok()
        .and_then(|v| v.get("videos").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    if let Ok(m) = client.get_with_query("/api/models", &[("with_active", "true")]) {
        snap.active_model_id = m
            .get("active_pose_model_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        snap.models = m
            .get("models")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
    }
    snap.catalog = client
        .get("/api/models/catalog")
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    snap.reps = client
        .get_with_query("/api/reps", &[("compact", "true"), ("limit", "200")])
        .ok()
        .and_then(|v| v.get("reps").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    snap.labels = client
        .get_with_query(
            "/api/labels",
            &[("include_submissions", "false"), ("limit", "200")],
        )
        .ok()
        .and_then(|v| {
            v.as_array()
                .cloned()
                .or_else(|| v.get("labels").and_then(Value::as_array).cloned())
        })
        .unwrap_or_default();
    snap.label_summary = client.get("/api/label-tasks/summary").unwrap_or(Value::Null);
    snap.rubrics = client
        .get("/api/rubrics")
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    if let Ok(r) = client.get_with_query("/api/runs", &[("limit", "50")]) {
        snap.active_run_id = r
            .get("active_run_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        snap.runs = r
            .get("runs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
    }
    snap.jobs = client
        .get_with_query(
            "/api/jobs",
            &[("envelope", "true"), ("limit", "50"), ("max_logs", "40")],
        )
        .ok()
        .and_then(|v| {
            v.get("jobs")
                .and_then(Value::as_array)
                .cloned()
                .or_else(|| v.as_array().cloned())
        })
        .unwrap_or_default();
    snap.testing_videos = client
        .get("/api/testing/videos")
        .ok()
        .and_then(|v| v.get("videos").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    snap.settings = client.get("/api/settings").unwrap_or(json!({}));
    snap.benchmark = client.get("/api/benchmark").unwrap_or(Value::Null);
    snap.agent_log = client
        .get_with_query("/api/agent-log", &[("limit", "30")])
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    snap
}
