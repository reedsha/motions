//! Interactive full-screen terminal UI (`motions` in a TTY or `motions tui`).

pub mod actions;
pub mod logo;
pub mod state;
pub mod theme;
pub mod ui;

use std::collections::BTreeMap;
use std::io;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use serde_json::Value;

use self::actions::{ActionId, ActionSpec, FieldKind, TuiTab, get_action};
use self::state::{AppState, ConfirmState, FormState, PaletteState, WorkerCmd, spawn_worker};
use self::theme::{ColorMode, Theme};

/// RAII guard guaranteeing raw mode and alternate screen are restored on exit or panic.
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Runs the interactive `motions-lab` TUI and returns the process exit code.
pub fn run_tui(
    server_opt: Option<String>,
    actor_opt: Option<String>,
    no_autostart: bool,
    tab_opt: Option<String>,
) -> i32 {
    let resolved = crate::resolve_server_target(server_opt.as_deref(), None);
    let actor = actor_opt
        .or_else(|| std::env::var("MOTIONS_ACTOR").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "human:tui".to_string());
    let autostart_cfg = crate::build_autostart_config(no_autostart, None, None, None);
    let initial_tab = tab_opt
        .as_deref()
        .and_then(TuiTab::from_name)
        .unwrap_or(TuiTab::Overview);

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        prev_hook(info);
    }));

    let _guard = match TerminalGuard::enter() {
        Ok(g) => g,
        Err(err) => {
            eprintln!("motions tui error: failed to initialize terminal: {err}");
            return 1;
        }
    };
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = match Terminal::new(backend) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("motions tui error: failed to create terminal backend: {err}");
            return 1;
        }
    };

    let theme = Theme::new(ColorMode::detect());
    let mut app = AppState::new(theme, resolved.url.clone(), actor.clone(), initial_tab);
    let (cmd_tx, ev_rx) = spawn_worker(resolved.url, actor, autostart_cfg);
    let _ = cmd_tx.send(WorkerCmd::Refresh);

    while !app.should_quit {
        while let Ok(ev) = ev_rx.try_recv() {
            match ev {
                state::UiEvent::Snapshot(snap) => app.apply_snapshot(*snap),
                state::UiEvent::ActionDone(out) => app.apply_outcome(out),
            }
        }

        let poll_interval = if app.has_active_job() {
            Duration::from_millis(1500)
        } else {
            Duration::from_secs(6)
        };
        if app.last_refresh.elapsed() >= poll_interval && !app.connecting {
            let _ = cmd_tx.send(WorkerCmd::Refresh);
            app.last_refresh = Instant::now();
        }

        if let Err(err) = terminal.draw(|f| ui::draw(f, &app)) {
            let _ = cmd_tx.send(WorkerCmd::Shutdown);
            eprintln!("motions tui draw error: {err}");
            return 1;
        }

        if event::poll(Duration::from_millis(120)).unwrap_or(false)
            && let Ok(Event::Key(key)) = event::read()
            && key.kind == KeyEventKind::Press
        {
            handle_key(&mut app, &cmd_tx, key);
        }
        app.tick_count = app.tick_count.wrapping_add(1);
    }

    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    0
}

fn handle_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, key: KeyEvent) {
    // Ctrl+C always exits cleanly.
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
        app.should_quit = true;
        return;
    }

    // Active modal layers capture input first.
    if app.show_help {
        if matches!(key.code, KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Enter) {
            app.show_help = false;
        }
        return;
    }
    if let Some(ref mut v) = app.viewer {
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => app.viewer = None,
            KeyCode::Down | KeyCode::Char('j') => v.scroll = v.scroll.saturating_add(1),
            KeyCode::Up | KeyCode::Char('k') => v.scroll = v.scroll.saturating_sub(1),
            KeyCode::PageDown => v.scroll = v.scroll.saturating_add(12),
            KeyCode::PageUp => v.scroll = v.scroll.saturating_sub(12),
            _ => {}
        }
        return;
    }
    if app.confirm.is_some() {
        match key.code {
            KeyCode::Char('y') | KeyCode::Enter => {
                let c = app.confirm.take().unwrap();
                dispatch_action(app, cmd_tx, c.spec.id, c.values);
            }
            KeyCode::Char('n') | KeyCode::Esc => app.confirm = None,
            _ => {}
        }
        return;
    }
    if app.form.is_some() {
        handle_form_key(app, cmd_tx, key);
        return;
    }
    if app.palette.is_some() {
        handle_palette_key(app, cmd_tx, key);
        return;
    }

    // Global navigation shortcuts.
    if (key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('p'))
        || key.code == KeyCode::Char('/')
    {
        app.palette = Some(PaletteState::new());
        return;
    }

    match key.code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Char('?') => app.show_help = true,
        KeyCode::Char('g') => {
            if let Ok(md) = crate::guide::render_guide_markdown("all") {
                app.viewer = Some(state::ViewerState::from_json(
                    "motions-lab Manual (all topics)".to_string(),
                    &serde_json::Value::String(md),
                ));
            }
        }
        KeyCode::Char('r') => {
            app.set_toast("Refreshing...".into(), false);
            let _ = cmd_tx.send(WorkerCmd::Refresh);
        }
        KeyCode::Char('o') => trigger_action(app, cmd_tx, ActionId::OpenGui, BTreeMap::new()),
        KeyCode::Char('U') => {
            let mut m = BTreeMap::new();
            m.insert("target".to_string(), "cli".to_string());
            trigger_action(app, cmd_tx, ActionId::UpdateInstall, m);
        }
        KeyCode::Tab => {
            let next = (app.active_tab as usize + 1) % TuiTab::ALL.len();
            app.active_tab = TuiTab::ALL[next];
        }
        KeyCode::BackTab => {
            let prev = (app.active_tab as usize + TuiTab::ALL.len() - 1) % TuiTab::ALL.len();
            app.active_tab = TuiTab::ALL[prev];
        }
        KeyCode::Char(c @ '1'..='7') => {
            let idx = (c as u8 - b'1') as usize;
            app.active_tab = TuiTab::ALL[idx];
        }
        KeyCode::Down | KeyCode::Char('j') => app.move_selection(1),
        KeyCode::Up | KeyCode::Char('k') => app.move_selection(-1),
        KeyCode::PageDown if app.active_tab == TuiTab::Jobs => {
            app.job_log_scroll = app.job_log_scroll.saturating_add(10);
        }
        KeyCode::PageUp if app.active_tab == TuiTab::Jobs => {
            app.job_log_scroll = app.job_log_scroll.saturating_sub(10);
        }
        _ => handle_tab_action_key(app, cmd_tx, key.code),
    }
}

fn handle_palette_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, key: KeyEvent) {
    let p = app.palette.as_mut().unwrap();
    match key.code {
        KeyCode::Esc => app.palette = None,
        KeyCode::Down => {
            if !p.matches.is_empty() && p.selected + 1 < p.matches.len() {
                p.selected += 1;
            }
        }
        KeyCode::Up => {
            p.selected = p.selected.saturating_sub(1);
        }
        KeyCode::Backspace => {
            p.query.pop();
            p.update_query();
        }
        KeyCode::Enter => {
            if let Some(spec) = p.matches.get(p.selected).cloned() {
                app.palette = None;
                open_action(app, cmd_tx, spec, BTreeMap::new());
            }
        }
        KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            p.query.push(ch);
            p.update_query();
        }
        _ => {}
    }
}

fn handle_form_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, key: KeyEvent) {
    let f = app.form.as_mut().unwrap();
    match key.code {
        KeyCode::Esc => app.form = None,
        KeyCode::Down | KeyCode::Tab => {
            if !f.spec.fields.is_empty() {
                f.active_field = (f.active_field + 1) % f.spec.fields.len();
            }
        }
        KeyCode::Up | KeyCode::BackTab => {
            if !f.spec.fields.is_empty() {
                f.active_field = (f.active_field + f.spec.fields.len() - 1) % f.spec.fields.len();
            }
        }
        KeyCode::Right => f.cycle_or_toggle_active(true),
        KeyCode::Left => f.cycle_or_toggle_active(false),
        KeyCode::Char(' ') => {
            if let Some(field) = f.spec.fields.get(f.active_field) {
                match field.kind {
                    FieldKind::Bool | FieldKind::Enum(_) => f.cycle_or_toggle_active(true),
                    FieldKind::Text => {
                        f.values.entry(field.key.to_string()).or_default().push(' ');
                    }
                }
            }
        }
        KeyCode::Backspace => {
            if let Some(field) = f.spec.fields.get(f.active_field)
                && matches!(field.kind, FieldKind::Text)
                && let Some(val) = f.values.get_mut(field.key)
            {
                val.pop();
            }
        }
        KeyCode::Enter => {
            for field in &f.spec.fields {
                if field.required
                    && f.values
                        .get(field.key)
                        .map(|s| s.trim().is_empty())
                        .unwrap_or(true)
                {
                    f.error = Some(format!("{} is required.", field.label));
                    return;
                }
            }
            let form = app.form.take().unwrap();
            if form.spec.destructive {
                app.confirm = Some(ConfirmState {
                    spec: form.spec,
                    values: form.values,
                });
            } else {
                dispatch_action(app, cmd_tx, form.spec.id, form.values);
            }
        }
        KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            if let Some(field) = f.spec.fields.get(f.active_field)
                && matches!(field.kind, FieldKind::Text)
            {
                f.error = None;
                f.values.entry(field.key.to_string()).or_default().push(ch);
            }
        }
        _ => {}
    }
}

fn handle_tab_action_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, code: KeyCode) {
    let pre = |k: &str, v: Option<&str>| -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        if let Some(s) = v {
            m.insert(k.to_string(), s.to_string());
        }
        m
    };

    match app.active_tab {
        TuiTab::Overview => {
            if code == KeyCode::Enter {
                let items = app.overview_items();
                if let Some((id, _)) = items.get(app.current_sel()) {
                    trigger_action(app, cmd_tx, *id, BTreeMap::new());
                }
            }
        }
        TuiTab::Dataset => {
            let vid = app.videos.get(app.current_sel()).and_then(|v| v.get("video_id")).and_then(Value::as_str).map(str::to_string);
            match code {
                KeyCode::Char('a') => trigger_action(app, cmd_tx, ActionId::VideosImport, BTreeMap::new()),
                KeyCode::Char('M') => trigger_action(app, cmd_tx, ActionId::DatasetImport, BTreeMap::new()),
                KeyCode::Char('e') => trigger_action(app, cmd_tx, ActionId::ExtractDots, pre("video_ids", vid.as_deref())),
                KeyCode::Char('s') => trigger_action(app, cmd_tx, ActionId::SplitsAuto, BTreeMap::new()),
                KeyCode::Char('L') => trigger_action(app, cmd_tx, ActionId::SplitsLock, BTreeMap::new()),
                KeyCode::Char('p') => trigger_action(app, cmd_tx, ActionId::RepsPropose, pre("video_id", vid.as_deref())),
                KeyCode::Char('u') => trigger_action(app, cmd_tx, ActionId::VideosUpdate, pre("id", vid.as_deref())),
                KeyCode::Char('d') => trigger_action(app, cmd_tx, ActionId::VideosDelete, pre("id", vid.as_deref())),
                KeyCode::Enter if vid.is_some() => {
                    dispatch_action(app, cmd_tx, ActionId::VideosDotsSummary, pre("id", vid.as_deref()));
                }
                _ => {}
            }
        }
        TuiTab::Review => {
            let lbl = app.labels.get(app.current_sel());
            let lid = lbl.and_then(|l| l.get("label_id")).and_then(Value::as_str).map(str::to_string);
            let rid = lbl.and_then(|l| l.get("rep_id")).and_then(Value::as_str).map(str::to_string);
            match code {
                KeyCode::Enter => trigger_action(app, cmd_tx, ActionId::LabelResolve, pre("label_id", lid.as_deref())),
                KeyCode::Char('A') => trigger_action(app, cmd_tx, ActionId::LabelAutolabel, BTreeMap::new()),
                KeyCode::Char('i') => trigger_action(app, cmd_tx, ActionId::RepsInspect, pre("rep_id", rid.as_deref())),
                KeyCode::Char('x') => trigger_action(app, cmd_tx, ActionId::LabelRelease, pre("rep_id", rid.as_deref())),
                KeyCode::Char('g') => trigger_action(app, cmd_tx, ActionId::LabelImportGold, BTreeMap::new()),
                KeyCode::Char('c') => trigger_action(app, cmd_tx, ActionId::LabelCalibrate, BTreeMap::new()),
                KeyCode::Char('f') => trigger_action(app, cmd_tx, ActionId::RubricSetFault, BTreeMap::new()),
                KeyCode::Char('d') => trigger_action(app, cmd_tx, ActionId::LabelDelete, pre("id", lid.as_deref())),
                _ => {}
            }
        }
        TuiTab::Models => {
            let rid = app.runs.get(app.current_sel()).and_then(|r| r.get("run_id")).and_then(Value::as_str).map(str::to_string);
            match code {
                KeyCode::Char('D') => trigger_action(app, cmd_tx, ActionId::ModelDownload, BTreeMap::new()),
                KeyCode::Char('R') => trigger_action(app, cmd_tx, ActionId::ModelRegister, BTreeMap::new()),
                KeyCode::Char('u') => trigger_action(app, cmd_tx, ActionId::ModelUse, pre("model_id", app.active_model_id.as_deref())),
                KeyCode::Char('t') => trigger_action(app, cmd_tx, ActionId::TrainStart, BTreeMap::new()),
                KeyCode::Char('P') => trigger_action(app, cmd_tx, ActionId::RunPromote, pre("id", rid.as_deref())),
                KeyCode::Char('v') => trigger_action(app, cmd_tx, ActionId::BundleVerify, BTreeMap::new()),
                KeyCode::Char('l') => trigger_action(app, cmd_tx, ActionId::BundleLoad, BTreeMap::new()),
                KeyCode::Char('b') => trigger_action(app, cmd_tx, ActionId::BundleBench, BTreeMap::new()),
                KeyCode::Char('B') => trigger_action(app, cmd_tx, ActionId::BenchmarkGet, BTreeMap::new()),
                KeyCode::Char('d') => trigger_action(app, cmd_tx, ActionId::RunDelete, pre("id", rid.as_deref())),
                _ => {}
            }
        }
        TuiTab::Testing => {
            let tid = app.testing_videos.get(app.current_sel()).and_then(|v| v.get("video_id")).and_then(Value::as_str).map(str::to_string);
            match code {
                KeyCode::Char('a') => trigger_action(app, cmd_tx, ActionId::TestingImport, BTreeMap::new()),
                KeyCode::Char('e') => trigger_action(app, cmd_tx, ActionId::TestingExtract, pre("id", tid.as_deref())),
                KeyCode::Enter | KeyCode::Char('x') => trigger_action(app, cmd_tx, ActionId::TestingEval, pre("id", tid.as_deref())),
                KeyCode::Char('d') => trigger_action(app, cmd_tx, ActionId::TestingDelete, pre("id", tid.as_deref())),
                _ => {}
            }
        }
        TuiTab::Jobs => {
            let jid = app.jobs.get(app.current_sel()).and_then(|j| j.get("job_id")).and_then(Value::as_str).map(str::to_string);
            if code == KeyCode::Char('c') && let Some(id) = jid {
                dispatch_action(app, cmd_tx, ActionId::JobCancel, pre("id", Some(&id)));
            }
        }
        TuiTab::System => {
            match code {
                KeyCode::Enter => {
                    if let Some((k, v)) = app.settings_rows.get(app.current_sel()).cloned() {
                        let mut m = BTreeMap::new();
                        m.insert("key".to_string(), k);
                        m.insert("value".to_string(), v);
                        trigger_action(app, cmd_tx, ActionId::SettingSet, m);
                    }
                }
                KeyCode::Char('i') => trigger_action(app, cmd_tx, ActionId::McpInstall, BTreeMap::new()),
                KeyCode::Char('X') => trigger_action(app, cmd_tx, ActionId::McpUninstall, BTreeMap::new()),
                KeyCode::Char('m') => trigger_action(app, cmd_tx, ActionId::McpConfig, BTreeMap::new()),
                KeyCode::Char('C') => trigger_action(app, cmd_tx, ActionId::UpdateCheck, BTreeMap::new()),
                KeyCode::Char('E') => trigger_action(app, cmd_tx, ActionId::SetupPython, BTreeMap::new()),
                KeyCode::Char('S') => trigger_action(app, cmd_tx, ActionId::ServerRestart, BTreeMap::new()),
                KeyCode::Char('K') => trigger_action(app, cmd_tx, ActionId::ServerStop, BTreeMap::new()),
                KeyCode::Char('I') => trigger_action(app, cmd_tx, ActionId::ServiceInstall, BTreeMap::new()),
                KeyCode::Char('P') => trigger_action(app, cmd_tx, ActionId::PathInstall, BTreeMap::new()),
                KeyCode::Char('T') => trigger_action(app, cmd_tx, ActionId::StressTest, BTreeMap::new()),
                KeyCode::Char('R') => trigger_action(app, cmd_tx, ActionId::SettingsReset, BTreeMap::new()),
                _ => {}
            }
        }
    }
}

fn trigger_action(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    id: ActionId,
    prefill: BTreeMap<String, String>,
) {
    let spec = get_action(id);
    open_action(app, cmd_tx, spec, prefill);
}

fn open_action(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    spec: ActionSpec,
    prefill: BTreeMap<String, String>,
) {
    if !spec.fields.is_empty() {
        app.form = Some(FormState::new(spec, prefill));
    } else if spec.destructive {
        app.confirm = Some(ConfirmState {
            spec,
            values: prefill,
        });
    } else {
        dispatch_action(app, cmd_tx, spec.id, prefill);
    }
}

fn dispatch_action(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    id: ActionId,
    values: BTreeMap<String, String>,
) {
    let spec = get_action(id);
    app.busy_label = Some(spec.title.to_string());
    let _ = cmd_tx.send(WorkerCmd::RunAction { id, values });
}
