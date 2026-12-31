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
use serde_json::{Value, json};

use self::actions::{
    ActionId, ActionSpec, FieldKind, SettingsView, TrainView, TuiRoute, TuiTab,
    build_setting_edit_form, default_values, get_action, validate_form_values,
};
use self::state::{
    AppState, ConfirmState, DetailFetch, FormState, LABEL_FILTER_ORDER, PaletteState, ViewerState,
    WorkerCmd, spawn_worker,
};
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
    let initial_route = match tab_opt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => match TuiRoute::from_name(raw) {
            Some(r) => r,
            None => {
                eprintln!(
                    "motions tui: unknown --tab '{raw}'.\nValid tabs: training, overview, testing, settings, jobs (activity), seeing-model, videos, dots, splits, reps, labels, train, bundle, step1..step8 (legacy aliases: dataset, review, models, system)."
                );
                return 2;
            }
        },
        None => TuiRoute::Train(TrainView::Overview),
    };

    let resolved = crate::resolve_server_target(server_opt.as_deref(), None);
    let actor = actor_opt
        .or_else(|| std::env::var("MOTIONS_ACTOR").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "human:tui".to_string());
    let autostart_cfg = crate::build_autostart_config(no_autostart, None, None, None);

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
    let mut app = AppState::new(theme, resolved.url.clone(), actor.clone(), initial_route);
    let (cmd_tx, ev_rx) = spawn_worker(resolved.url, actor, autostart_cfg);
    let _ = cmd_tx.send(WorkerCmd::Refresh);

    let mut requested_dots = std::collections::BTreeSet::new();
    let mut last_dots_cache_len = app.dots_summaries.len();

    while !app.should_quit {
        while let Ok(ev) = ev_rx.try_recv() {
            match ev {
                state::UiEvent::Snapshot(snap) => app.apply_snapshot(*snap),
                state::UiEvent::ActionDone(out) => app.apply_outcome(out),
                state::UiEvent::DetailReady { kind, value } => app.apply_detail(kind, value),
            }
        }

        let poll_interval = if app.has_active_job() {
            Duration::from_millis(1500)
        } else if matches!(app.route(), TuiRoute::Train(TrainView::Step(6))) {
            Duration::from_secs(4)
        } else {
            Duration::from_secs(6)
        };
        if app.last_refresh.elapsed() >= poll_interval && !app.connecting {
            let _ = cmd_tx.send(WorkerCmd::Refresh);
            app.last_refresh = Instant::now();
        }

        // Lazily load body-dot quality summary for the selected clip on Step 3.
        if app.dots_summaries.len() != last_dots_cache_len {
            last_dots_cache_len = app.dots_summaries.len();
            requested_dots.clear();
        }
        if app.route() == TuiRoute::Train(TrainView::Step(3))
            && let Some(v) = app.videos.get(app.current_sel())
            && v.get("dot_table_path").and_then(Value::as_str).is_some()
            && let Some(vid) = v.get("video_id").and_then(Value::as_str)
            && !app.dots_summaries.contains_key(vid)
            && requested_dots.insert(vid.to_string())
        {
            let _ = cmd_tx.send(WorkerCmd::FetchDetail(DetailFetch::DotsSummary(
                vid.to_string(),
            )));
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
        match key.code {
            KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Enter => {
                app.show_help = false;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                app.help_scroll = app.help_scroll.saturating_add(1)
            }
            KeyCode::Up | KeyCode::Char('k') => app.help_scroll = app.help_scroll.saturating_sub(1),
            KeyCode::PageDown => app.help_scroll = app.help_scroll.saturating_add(10),
            KeyCode::PageUp => app.help_scroll = app.help_scroll.saturating_sub(10),
            _ => {}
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
            KeyCode::Home => v.scroll = 0,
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

    // Global navigation shortcuts (non-modal).
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('p') => app.palette = Some(PaletteState::new()),
            KeyCode::Char('b') => app.sidebar_collapsed = !app.sidebar_collapsed,
            _ => {}
        }
        return;
    }

    // Desktop-compatible Alt+1/2/3 view switches.
    if key.modifiers.contains(KeyModifiers::ALT) {
        match key.code {
            KeyCode::Char('1') => app.set_route(TuiRoute::Testing),
            KeyCode::Char('2') => app.set_route(TuiRoute::Train(TrainView::Overview)),
            KeyCode::Char('3') => app.set_route(TuiRoute::Settings(SettingsView::AiAgents)),
            _ => {}
        }
        return;
    }

    match key.code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Char('?') => {
            app.show_help = true;
            app.help_scroll = 0;
        }
        KeyCode::Char('g') => {
            if let Ok(md) = crate::guide::render_guide_markdown("all") {
                app.viewer = Some(ViewerState::from_json(
                    "motions-lab Manual (all topics)".to_string(),
                    &Value::String(md),
                ));
            }
        }
        KeyCode::Char('r') => {
            app.set_toast("Refreshing from server…".into(), false);
            app.run_reports.clear();
            let _ = cmd_tx.send(WorkerCmd::Refresh);
        }
        KeyCode::Char('E') => trigger_form(app, cmd_tx, ActionId::SetupPython, BTreeMap::new()),
        KeyCode::Char('U') => {
            let mut m = BTreeMap::new();
            m.insert("target".to_string(), "auto".to_string());
            trigger_form(app, cmd_tx, ActionId::UpdateInstall, m);
        }
        KeyCode::Char('A') => {
            let mut m = BTreeMap::new();
            m.insert("_ctx_route".to_string(), route_context_key(app.route()));
            m.insert(
                "_ctx_session_id".to_string(),
                app.session_id.clone().unwrap_or_default(),
            );
            m.insert(
                "_ctx_session_title".to_string(),
                app.session_title.clone().unwrap_or_default(),
            );
            m.insert("_ctx_line_id".to_string(), app.selected_line_id.clone());
            m.insert(
                "_ctx_line_title".to_string(),
                app.selected_line_title().unwrap_or_default(),
            );
            trigger_quick(app, cmd_tx, ActionId::AskAgent, m);
        }
        KeyCode::Char('o') => trigger_quick(app, cmd_tx, ActionId::OpenGui, BTreeMap::new()),
        KeyCode::Char('O') => {
            let url = app.route().browser_url(&app.server_url);
            if crate::open_url_in_browser(&url) {
                app.set_toast(format!("Opened {url} in browser."), false);
            } else {
                app.set_toast(
                    format!("Could not open browser automatically. URL: {url}"),
                    true,
                );
            }
        }
        KeyCode::Tab => {
            let next = (app.active_tab as usize + 1) % TuiTab::ALL.len();
            app.select_main_tab(TuiTab::ALL[next]);
        }
        KeyCode::BackTab => {
            let prev = (app.active_tab as usize + TuiTab::ALL.len() - 1) % TuiTab::ALL.len();
            app.select_main_tab(TuiTab::ALL[prev]);
        }
        KeyCode::Char(c @ '1'..='4') => {
            let idx = (c as u8 - b'1') as usize;
            app.select_main_tab(TuiTab::ALL[idx]);
        }
        KeyCode::Char('[') | KeyCode::Char(',') | KeyCode::Left => app.cycle_subview(false),
        KeyCode::Char(']') | KeyCode::Char('.') | KeyCode::Right => app.cycle_subview(true),
        KeyCode::Down | KeyCode::Char('j') => app.move_selection(1),
        KeyCode::Up | KeyCode::Char('k') => app.move_selection(-1),
        KeyCode::Home => {
            if app.active_tab == TuiTab::Activity {
                app.job_log_scroll = 0;
            } else {
                app.move_selection(-100_000);
            }
        }
        KeyCode::End => {
            if app.active_tab == TuiTab::Activity {
                app.job_log_scroll = 0;
            } else {
                app.move_selection(100_000);
            }
        }
        KeyCode::PageDown => {
            if app.active_tab == TuiTab::Activity {
                app.job_log_scroll = app.job_log_scroll.saturating_sub(10);
            } else {
                app.move_selection(10);
            }
        }
        KeyCode::PageUp => {
            if app.active_tab == TuiTab::Activity {
                app.job_log_scroll = app.job_log_scroll.saturating_add(10);
            } else {
                app.move_selection(-10);
            }
        }
        _ => handle_tab_action_key(app, cmd_tx, key.code),
    }
}

fn route_context_key(route: TuiRoute) -> String {
    match route {
        TuiRoute::Train(v) => v.step_id().unwrap_or("overview").to_string(),
        TuiRoute::Testing => "testing".to_string(),
        TuiRoute::Settings(sv) => sv.pref_id().to_string(),
        TuiRoute::Activity => "activity".to_string(),
    }
}

fn handle_palette_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, key: KeyEvent) {
    let p = app.palette.as_mut().unwrap();
    match key.code {
        KeyCode::Esc => app.palette = None,
        KeyCode::Down | KeyCode::Tab => {
            if !p.matches.is_empty() && p.selected + 1 < p.matches.len() {
                p.selected += 1;
            } else if !p.matches.is_empty() && key.code == KeyCode::Tab {
                p.selected = 0;
            }
        }
        KeyCode::Up | KeyCode::BackTab => {
            p.selected = if p.selected == 0 {
                p.matches.len().saturating_sub(1)
            } else {
                p.selected - 1
            };
        }
        KeyCode::PageDown => {
            p.selected = (p.selected + 10).min(p.matches.len().saturating_sub(1));
        }
        KeyCode::PageUp => {
            p.selected = p.selected.saturating_sub(10);
        }
        KeyCode::Backspace => {
            p.query.pop();
            p.update_query();
        }
        KeyCode::Enter => {
            if let Some(spec) = p.matches.get(p.selected).cloned() {
                app.palette = None;
                // Palette always opens full form when fields exist so users can customize parameters.
                open_with_mode(app, cmd_tx, spec, BTreeMap::new(), OpenMode::Form);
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
        KeyCode::Esc => {
            let closed = app.form.take().unwrap();
            // Backing out of a leased review releases the lease right away (no stale reservations).
            if closed.spec.id == ActionId::LabelSubmit
                && closed.values.get("_ctx_leased").map(String::as_str) == Some("1")
            {
                let mut rel_vals = BTreeMap::new();
                rel_vals.insert(
                    "rep_id".to_string(),
                    closed.values.get("rep_id").cloned().unwrap_or_default(),
                );
                rel_vals.insert(
                    "model".to_string(),
                    closed.values.get("model").cloned().unwrap_or_default(),
                );
                dispatch_action(app, cmd_tx, ActionId::LabelRelease, rel_vals);
            }
        }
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
        KeyCode::PageDown => {
            if !f.spec.fields.is_empty() {
                f.active_field = (f.active_field + 4).min(f.spec.fields.len() - 1);
            }
        }
        KeyCode::PageUp => {
            f.active_field = f.active_field.saturating_sub(4);
        }
        KeyCode::Right => f.cycle_or_toggle_active(true),
        KeyCode::Left => f.cycle_or_toggle_active(false),
        KeyCode::Char(' ') => {
            if let Some(field) = f.spec.fields.get(f.active_field) {
                if field.read_only {
                    return;
                }
                match field.kind {
                    FieldKind::Bool | FieldKind::Enum(_) => f.cycle_or_toggle_active(true),
                    FieldKind::Text => {
                        f.values.entry(field.key.clone()).or_default().push(' ');
                    }
                }
            }
        }
        KeyCode::Backspace => {
            if let Some(field) = f.spec.fields.get(f.active_field)
                && !field.read_only
                && matches!(field.kind, FieldKind::Text)
                && let Some(val) = f.values.get_mut(&field.key)
            {
                val.pop();
                f.error = None;
            }
        }
        KeyCode::Enter => {
            if let Err(msg) = validate_form_values(&f.spec, &f.values) {
                f.error = Some(msg);
                return;
            }
            let form = app.form.take().unwrap();
            if state::needs_confirm(&form.spec, &form.values) {
                app.confirm = Some(ConfirmState::new(form.spec, form.values));
            } else {
                dispatch_action(app, cmd_tx, form.spec.id, form.values);
            }
        }
        KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            if let Some(field) = f.spec.fields.get(f.active_field)
                && !field.read_only
                && matches!(field.kind, FieldKind::Text)
            {
                f.error = None;
                f.values.entry(field.key.clone()).or_default().push(ch);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenMode {
    /// Open form whenever fields exist (palette, explicit "…options" hotkeys).
    Form,
    /// Fast path for row actions: run immediately with prefilled/default values unless required fields are missing.
    Quick,
}

fn all_required_filled(spec: &ActionSpec, values: &BTreeMap<String, String>) -> bool {
    spec.fields
        .iter()
        .filter(|f| f.required)
        .all(|f| values.get(&f.key).is_some_and(|v| !v.trim().is_empty()))
}

fn open_with_mode(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    mut spec: ActionSpec,
    prefill: BTreeMap<String, String>,
    mode: OpenMode,
) {
    // SettingSet always opens the schema-aware editor so users see ranges/descriptions and edit value.
    if spec.id == ActionId::SettingSet {
        let key = prefill.get("key").cloned().unwrap_or_default();
        open_setting_form(app, &key);
        return;
    }

    apply_live_exercise_fields(app, &mut spec);

    let mut merged = default_values(&spec);
    for (k, v) in prefill {
        merged.insert(k, v);
    }
    // Keep enum selections valid once options were refreshed from live rubrics.
    for field in &spec.fields {
        if let FieldKind::Enum(opts) = &field.kind
            && !opts.is_empty()
        {
            let cur = merged.get(&field.key).map(String::as_str).unwrap_or("");
            if !opts.iter().any(|o| o == cur) {
                let next = if opts.iter().any(|o| o == &field.default_value) {
                    field.default_value.clone()
                } else {
                    opts.iter()
                        .find(|o| !o.is_empty())
                        .cloned()
                        .unwrap_or_else(|| opts[0].clone())
                };
                merged.insert(field.key.clone(), next);
            }
        }
    }

    match mode {
        OpenMode::Form if !spec.fields.is_empty() => {
            let is_label_create = spec.id == ActionId::LabelCreate;
            let is_label_resolve = spec.id == ActionId::LabelResolve;
            let mut f = FormState::new(spec, merged);
            if is_label_create {
                f.note = vec![
                    "Omit fault_verdicts for quality-only labels on any exercise.".into(),
                    "Non-empty fault_verdicts require rubrics/<exercise_id>.json with matching fault_ids (only explicit verdicts are stored).".into(),
                ];
            } else if is_label_resolve {
                f.note = vec![
                    "Optional fault_verdicts replace fault verdicts and must use fault_ids from the label's exercise rubric.".into(),
                ];
            }
            app.form = Some(f);
        }
        OpenMode::Quick if !all_required_filled(&spec, &merged) => {
            app.form = Some(FormState::new(spec, merged));
        }
        _ => {
            if state::needs_confirm(&spec, &merged) {
                app.confirm = Some(ConfirmState::new(spec, merged));
            } else {
                dispatch_action(app, cmd_tx, spec.id, merged);
            }
        }
    }
}

fn apply_live_exercise_fields(app: &AppState, spec: &mut ActionSpec) {
    let mut rubric_ids: Vec<String> = app
        .rubrics
        .iter()
        .filter_map(|r| r.get("exercise_id").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    rubric_ids.sort();
    rubric_ids.dedup();

    let mut all_ids: std::collections::BTreeSet<String> = rubric_ids.iter().cloned().collect();
    for v in &app.videos {
        if let Some(ex) = v.get("exercise_id").and_then(Value::as_str).map(str::trim)
            && !ex.is_empty()
        {
            all_ids.insert(ex.to_string());
        }
    }
    for e in &app.exercises {
        if let Some(ex) = e.get("exercise_id").and_then(Value::as_str).map(str::trim)
            && !ex.is_empty()
        {
            all_ids.insert(ex.to_string());
        }
    }
    let all_ids: Vec<String> = all_ids.into_iter().collect();

    for field in &mut spec.fields {
        if field.key != "exercise_id" {
            continue;
        }
        match &field.kind {
            FieldKind::Enum(_) => {
                let mut opts = Vec::new();
                if spec.id == ActionId::LabelNext {
                    opts.push(String::new());
                }
                if matches!(spec.id, ActionId::RubricGet | ActionId::RubricSetFault) {
                    if !rubric_ids.is_empty() {
                        opts.extend(rubric_ids.iter().cloned());
                    } else {
                        opts.extend(
                            ["squat", "glute_bridge", "bird_dog"]
                                .into_iter()
                                .map(str::to_string),
                        );
                    }
                } else if !all_ids.is_empty() {
                    opts.extend(all_ids.iter().cloned());
                } else {
                    opts.extend(
                        ["squat", "glute_bridge", "bird_dog"]
                            .into_iter()
                            .map(str::to_string),
                    );
                }
                field.kind = FieldKind::Enum(opts);
            }
            FieldKind::Text => {
                if !all_ids.is_empty() {
                    field.placeholder = all_ids.join(", ");
                }
            }
            FieldKind::Bool => {}
        }
    }
}

fn open_setting_form(app: &mut AppState, key: &str) {
    let cur = app.settings_value_at(key);
    if let Some(entry) = app
        .settings_schema
        .iter()
        .find(|e| e.get("key").and_then(Value::as_str) == Some(key))
    {
        let (spec, values, note) = build_setting_edit_form(entry, &cur);
        let mut f = FormState::new(spec, values);
        f.note = note;
        f.title_override = Some(format!("Edit Setting · {key}"));
        app.form = Some(f);
    } else {
        let spec = get_action(ActionId::SettingSet);
        let mut pre = BTreeMap::new();
        pre.insert("key".to_string(), key.to_string());
        pre.insert("value".to_string(), cur);
        app.form = Some(FormState::new(spec, pre));
    }
}

fn trigger_form(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    id: ActionId,
    prefill: BTreeMap<String, String>,
) {
    open_with_mode(app, cmd_tx, get_action(id), prefill, OpenMode::Form);
}

fn trigger_quick(
    app: &mut AppState,
    cmd_tx: &Sender<WorkerCmd>,
    id: ActionId,
    prefill: BTreeMap<String, String>,
) {
    open_with_mode(app, cmd_tx, get_action(id), prefill, OpenMode::Quick);
}

fn pre(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), (*v).to_string()))
        .collect()
}

fn cycle_option(current: &Option<String>, options: &[String]) -> Option<String> {
    match current.as_deref() {
        None => options.first().cloned(),
        Some(cur) => {
            let pos = options.iter().position(|o| o == cur);
            match pos {
                Some(i) if i + 1 < options.len() => Some(options[i + 1].clone()),
                _ => None,
            }
        }
    }
}

fn split_filter_cycle(cur: &Option<String>) -> Option<String> {
    let opts = ["train", "val", "test"];
    match cur.as_deref() {
        None => Some(opts[0].into()),
        Some("train") => Some(opts[1].into()),
        Some("val") => Some(opts[2].into()),
        _ => None,
    }
}

fn handle_tab_action_key(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, code: KeyCode) {
    match app.route() {
        TuiRoute::Train(TrainView::Overview) => match code {
            KeyCode::Enter => {
                let n = (app.current_sel() % 8) as u8 + 1;
                app.set_route(TuiRoute::Train(TrainView::Step(n)));
            }
            KeyCode::Char('a') => {
                trigger_form(app, cmd_tx, ActionId::VideosImport, BTreeMap::new())
            }
            KeyCode::Char('t') => {
                let mut m = BTreeMap::new();
                m.insert(
                    "epochs".to_string(),
                    app.settings_value_at("default_train_epochs"),
                );
                m.insert("line_id".to_string(), app.selected_line_id.clone());
                trigger_form(app, cmd_tx, ActionId::TrainStart, m);
            }
            KeyCode::Char('n') => {
                if let Some(sid) = app.next_action_step_id()
                    && let Some(tv) = TrainView::from_step_id(sid)
                {
                    app.set_route(TuiRoute::Train(tv));
                } else {
                    app.set_toast("Pipeline next action is already up to date — check Testing or run bundle verify.".into(), false);
                }
            }
            _ => {}
        },
        TuiRoute::Train(TrainView::Step(1)) => {
            let models = app.unified_models();
            let sel_model = models.get(app.current_sel()).cloned();
            match code {
                KeyCode::Enter | KeyCode::Char('u') => {
                    if let Some(m) = sel_model {
                        let mid = m
                            .get("model_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if m.get("installed").and_then(Value::as_bool).unwrap_or(false) {
                            trigger_quick(
                                app,
                                cmd_tx,
                                ActionId::ModelUse,
                                pre(&[("model_id", &mid)]),
                            );
                        } else {
                            trigger_form(
                                app,
                                cmd_tx,
                                ActionId::ModelDownload,
                                pre(&[("catalog_id", &mid)]),
                            );
                        }
                    }
                }
                KeyCode::Char('d') | KeyCode::Char('D') => {
                    let cid = sel_model
                        .and_then(|m| {
                            m.get("model_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .unwrap_or_else(|| "movenet_lightning".to_string());
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::ModelDownload,
                        pre(&[("catalog_id", &cid)]),
                    );
                }
                KeyCode::Char('c') => {
                    trigger_form(app, cmd_tx, ActionId::ModelRegister, BTreeMap::new())
                }
                KeyCode::Char('S') => {
                    trigger_form(app, cmd_tx, ActionId::Shootout, BTreeMap::new())
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(2)) => {
            let vids = app.filtered_videos();
            let sel = vids.get(app.current_sel()).copied().cloned();
            let vid = sel
                .as_ref()
                .and_then(|v| v.get("video_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            match code {
                KeyCode::Char('a') => {
                    trigger_form(app, cmd_tx, ActionId::VideosImport, BTreeMap::new())
                }
                KeyCode::Char('M') => {
                    trigger_form(app, cmd_tx, ActionId::DatasetImport, BTreeMap::new())
                }
                KeyCode::Char('f') => {
                    app.step2_split_filter = split_filter_cycle(&app.step2_split_filter)
                }
                KeyCode::Char('F') => {
                    let opts: Vec<String> = app.exercise_list();
                    app.step2_ex_filter = cycle_option(&app.step2_ex_filter, &opts);
                }
                KeyCode::Char('e') => trigger_form(
                    app,
                    cmd_tx,
                    ActionId::ExtractDots,
                    vid.as_deref()
                        .map(|id| pre(&[("video_ids", id)]))
                        .unwrap_or_default(),
                ),
                KeyCode::Char('x') => {
                    let mut m = BTreeMap::new();
                    if let Some(id) = &vid {
                        m.insert("video_ids".into(), id.clone());
                    }
                    m.insert("skip_existing".into(), "false".into());
                    trigger_form(app, cmd_tx, ActionId::ExtractDots, m);
                }
                KeyCode::Char('s') => {
                    let m = pre(&[
                        ("train_ratio", &app.settings_value_at("split_train_ratio")),
                        ("val_ratio", &app.settings_value_at("split_val_ratio")),
                        ("seed", &app.settings_value_at("split_seed")),
                    ]);
                    trigger_form(app, cmd_tx, ActionId::SplitsAuto, m);
                }
                KeyCode::Char('L') => {
                    trigger_quick(app, cmd_tx, ActionId::SplitsLock, BTreeMap::new())
                }
                KeyCode::Char('u') => {
                    if let Some(v) = &sel {
                        open_video_edit_form(app, v);
                    }
                }
                KeyCode::Char('d') => {
                    if let Some(id) = vid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::VideosDelete, pre(&[("id", id)]));
                    }
                }
                KeyCode::Enter => {
                    if let Some(id) = vid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::VideosDotsSummary, pre(&[("id", id)]));
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(3)) => {
            let vid = app
                .videos
                .get(app.current_sel())
                .and_then(|v| v.get("video_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            match code {
                KeyCode::Char('e') => trigger_form(
                    app,
                    cmd_tx,
                    ActionId::ExtractDots,
                    vid.as_deref()
                        .map(|id| pre(&[("video_ids", id)]))
                        .unwrap_or_default(),
                ),
                KeyCode::Char('x') => {
                    let mut m = BTreeMap::new();
                    if let Some(id) = &vid {
                        m.insert("video_ids".into(), id.clone());
                    }
                    m.insert("skip_existing".into(), "false".into());
                    trigger_form(app, cmd_tx, ActionId::ExtractDots, m);
                }
                KeyCode::Char('a') => {
                    let mut m = BTreeMap::new();
                    m.insert("skip_existing".into(), "true".into());
                    trigger_form(app, cmd_tx, ActionId::ExtractDots, m);
                }
                KeyCode::Char('I') => {
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::DotsImport,
                        vid.as_deref()
                            .map(|id| pre(&[("video_id", id)]))
                            .unwrap_or_default(),
                    );
                }
                KeyCode::Enter => {
                    if let Some(id) = vid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::VideosDotsSummary, pre(&[("id", id)]));
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(4)) => {
            let people = app.people_rows();
            let person = people.get(app.current_sel()).cloned();
            match code {
                KeyCode::Char('s') => {
                    let m = pre(&[
                        ("train_ratio", &app.settings_value_at("split_train_ratio")),
                        ("val_ratio", &app.settings_value_at("split_val_ratio")),
                        ("seed", &app.settings_value_at("split_seed")),
                    ]);
                    trigger_form(app, cmd_tx, ActionId::SplitsAuto, m);
                }
                KeyCode::Char('L') => {
                    trigger_quick(app, cmd_tx, ActionId::SplitsLock, BTreeMap::new())
                }
                KeyCode::Enter => {
                    if let Some(p) = person {
                        let clips: Vec<Value> = app
                            .videos
                            .iter()
                            .filter(|v| {
                                v.get("person_id").and_then(Value::as_str)
                                    == Some(p.person_id.as_str())
                            })
                            .cloned()
                            .collect();
                        app.viewer = Some(ViewerState::from_json(
                            format!("Person {} — {} clip(s)", p.person_id, clips.len()),
                            &json!({ "person_id": p.person_id, "split_label": p.split_label(), "clips": clips }),
                        ));
                    }
                }
                KeyCode::Char('u') => {
                    if let Some(p) = person
                        && let Some(v) = app
                            .videos
                            .iter()
                            .find(|v| {
                                v.get("video_id").and_then(Value::as_str)
                                    == Some(p.first_video_id.as_str())
                            })
                            .cloned()
                    {
                        open_video_edit_form(app, &v);
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(5)) => {
            let reps = app.filtered_reps();
            let sel = reps.get(app.current_sel()).copied().cloned();
            let rid = sel
                .as_ref()
                .and_then(|r| r.get("rep_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let vid = sel
                .as_ref()
                .and_then(|r| r.get("video_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            match code {
                KeyCode::Char('p') => {
                    trigger_form(app, cmd_tx, ActionId::RepsPropose, BTreeMap::new())
                }
                KeyCode::Char('P') => trigger_form(
                    app,
                    cmd_tx,
                    ActionId::RepsPropose,
                    vid.as_deref()
                        .map(|v| pre(&[("video_id", v)]))
                        .unwrap_or_default(),
                ),
                KeyCode::Char('f') => {
                    app.step5_split_filter = split_filter_cycle(&app.step5_split_filter)
                }
                KeyCode::Char('F') => {
                    let opts = app.exercise_list();
                    app.step5_ex_filter = cycle_option(&app.step5_ex_filter, &opts);
                }
                KeyCode::Enter | KeyCode::Char('i') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RepsInspect, pre(&[("rep_id", id)]));
                    }
                }
                KeyCode::Char('d') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_form(app, cmd_tx, ActionId::RepsFile, pre(&[("rep_id", id)]));
                    }
                }
                KeyCode::Char('v') => {
                    // Jump straight to Step 6 focused on this rep card (like Desktop Step 5 review handoff).
                    app.set_route(TuiRoute::Train(TrainView::Step(6)));
                    app.label_status_filter = "all".to_string();
                    if let Some(rid_str) = rid.as_deref() {
                        let items = app.filtered_label_items();
                        if let Some(idx) = items
                            .iter()
                            .position(|it| it.rep_id.as_deref() == Some(rid_str))
                        {
                            app.set_route_sel(idx);
                        }
                    }
                    app.clamp_selections();
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(6)) => {
            let items = app.filtered_label_items();
            let sel = items.get(app.current_sel()).cloned();
            match code {
                KeyCode::Char('f') => {
                    let keys: Vec<String> = LABEL_FILTER_ORDER
                        .iter()
                        .map(|(k, _)| (*k).to_string())
                        .collect();
                    app.label_status_filter =
                        cycle_option(&Some(app.label_status_filter.clone()), &keys)
                            .unwrap_or_else(|| "all".into());
                    app.clamp_selections();
                }
                KeyCode::Char('F') => {
                    let keys: Vec<String> = LABEL_FILTER_ORDER
                        .iter()
                        .map(|(k, _)| (*k).to_string())
                        .collect();
                    let cur_idx = keys
                        .iter()
                        .position(|k| *k == app.label_status_filter)
                        .unwrap_or(0);
                    app.label_status_filter = keys[(cur_idx + keys.len() - 1) % keys.len()].clone();
                    app.clamp_selections();
                }
                KeyCode::Char('e') => {
                    let opts = app.exercise_list();
                    app.label_ex_filter = cycle_option(&app.label_ex_filter, &opts);
                    app.clamp_selections();
                }
                KeyCode::Enter => {
                    if let Some(it) = sel {
                        if let Some(lid) = it.label_id.as_deref() {
                            let overall = if it.quality == "needs_work" {
                                "needs_work"
                            } else {
                                "good"
                            };
                            let status = if it.status == "gold" {
                                "gold"
                            } else {
                                "accepted"
                            };
                            trigger_form(
                                app,
                                cmd_tx,
                                ActionId::LabelResolve,
                                pre(&[("label_id", lid), ("overall", overall), ("status", status)]),
                            );
                        } else if let Some(rid) = it.rep_id.as_deref() {
                            trigger_quick(
                                app,
                                cmd_tx,
                                ActionId::LabelSubmit,
                                pre(&[("rep_id", rid), ("model", "human:tui")]),
                            );
                        }
                    } else {
                        app.set_toast("Queue empty for this filter — press n to pull from lease queue or f to show All.".into(), false);
                    }
                }
                KeyCode::Char('n') => {
                    let ex = app.label_ex_filter.clone().unwrap_or_default();
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::LabelNext,
                        pre(&[("model", "human:tui"), ("exercise_id", &ex)]),
                    );
                }
                KeyCode::Char('m') => {
                    let mut m = BTreeMap::new();
                    if let Some(ref it) = sel {
                        m.insert("video_id".into(), it.video_id.clone());
                        if it.end_ms > it.start_ms {
                            m.insert("start_ms".into(), it.start_ms.to_string());
                            m.insert("end_ms".into(), it.end_ms.to_string());
                        }
                    }
                    trigger_form(app, cmd_tx, ActionId::LabelCreate, m);
                }
                KeyCode::Char('i') => {
                    if let Some(rid) = sel.as_ref().and_then(|it| it.rep_id.as_deref()) {
                        trigger_quick(app, cmd_tx, ActionId::RepsInspect, pre(&[("rep_id", rid)]));
                    } else {
                        app.set_toast(
                            "This label has no rep card to inspect (manual range label).".into(),
                            false,
                        );
                    }
                }
                KeyCode::Char('x') => {
                    if let Some(rid) = sel.as_ref().and_then(|it| it.rep_id.as_deref()) {
                        let lm = sel
                            .as_ref()
                            .and_then(|it| it.lease_model.as_deref())
                            .unwrap_or("");
                        trigger_quick(
                            app,
                            cmd_tx,
                            ActionId::LabelRelease,
                            pre(&[("rep_id", rid), ("model", lm)]),
                        );
                    } else {
                        app.set_toast(
                            "Selected item has no rep card lease to release.".into(),
                            false,
                        );
                    }
                }
                KeyCode::Char('b') => {
                    trigger_form(app, cmd_tx, ActionId::LabelAutolabel, BTreeMap::new())
                }
                KeyCode::Char('G') => {
                    trigger_form(app, cmd_tx, ActionId::LabelImportGold, BTreeMap::new())
                }
                KeyCode::Char('c') => {
                    let ex = app.label_ex_filter.clone().unwrap_or_default();
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::LabelCalibrate,
                        pre(&[("exercise_id", &ex)]),
                    );
                }
                KeyCode::Char('C') => {
                    trigger_quick(app, cmd_tx, ActionId::LabelCalibrationGet, BTreeMap::new())
                }
                KeyCode::Char('v') => {
                    let ex = sel
                        .as_ref()
                        .map(|it| it.exercise_id.as_str())
                        .unwrap_or("squat");
                    trigger_quick(
                        app,
                        cmd_tx,
                        ActionId::RubricGet,
                        pre(&[("exercise_id", ex)]),
                    );
                }
                KeyCode::Char('t') => {
                    let (ex, fid, enabled) = rubric_fault_prefill(app, sel.as_ref());
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::RubricSetFault,
                        pre(&[
                            ("exercise_id", &ex),
                            ("fault_id", &fid),
                            ("enabled", &enabled),
                        ]),
                    );
                }
                KeyCode::Char('d') => {
                    if let Some(lid) = sel.as_ref().and_then(|it| it.label_id.as_deref()) {
                        trigger_quick(app, cmd_tx, ActionId::LabelDelete, pre(&[("id", lid)]));
                    } else {
                        app.set_toast(
                            "Selected item has no saved label to delete yet.".into(),
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(7)) => {
            let runs = app.display_runs();
            let rid = runs
                .get(app.current_sel())
                .and_then(|r| r.get("run_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            match code {
                KeyCode::Char('t') => {
                    let mut m = BTreeMap::new();
                    m.insert(
                        "epochs".to_string(),
                        app.settings_value_at("default_train_epochs"),
                    );
                    m.insert("line_id".to_string(), app.selected_line_id.clone());
                    trigger_form(app, cmd_tx, ActionId::TrainStart, m);
                }
                KeyCode::Char('K') => {
                    let parents = {
                        let mut ids: Vec<String> = app
                            .display_runs()
                            .iter()
                            .filter_map(|r| r.get("run_id").and_then(Value::as_str).map(str::to_string))
                            .take(2)
                            .collect();
                        if let Some(cur) = rid.clone()
                            && !ids.contains(&cur)
                        {
                            ids.push(cur);
                        }
                        ids.join(",")
                    };
                    let mut m = BTreeMap::new();
                    m.insert("parent_run_ids".to_string(), parents);
                    m.insert("line_id".to_string(), app.selected_line_id.clone());
                    trigger_form(app, cmd_tx, ActionId::RunsCombine, m);
                }
                KeyCode::Char('y') => {
                    app.cycle_selected_line();
                    app.set_toast(
                        format!("Selected experiment line: {}", app.selected_line_id),
                        false,
                    );
                }
                KeyCode::Char('c') => {
                    if let Some(j) = app.running_job_for_kind("train_benchmark") {
                        let jid = j
                            .get("job_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        trigger_quick(app, cmd_tx, ActionId::JobCancel, pre(&[("id", &jid)]));
                    } else {
                        app.set_toast("No training job is currently running.".into(), false);
                    }
                }
                KeyCode::Char('b') => app.cycle_step7_budget(),
                KeyCode::Char('s') => app.cycle_step7_source(cmd_tx),
                KeyCode::Enter | KeyCode::Char('i') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RunGet, pre(&[("id", id)]));
                    } else {
                        app.set_toast("No saved runs yet — press t to start Run 1.".into(), false);
                    }
                }
                KeyCode::Char('e') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_form(app, cmd_tx, ActionId::RunEvaluate, pre(&[("run_id", id)]));
                    } else {
                        app.set_toast("No saved runs yet — press t to start Run 1.".into(), false);
                    }
                }
                KeyCode::Char('p') | KeyCode::Char('P') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RunPromote, pre(&[("id", id)]));
                    }
                }
                KeyCode::Char('d') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RunDelete, pre(&[("id", id)]));
                    }
                }
                KeyCode::Char('v') => {
                    trigger_quick(app, cmd_tx, ActionId::BundleVerify, BTreeMap::new())
                }
                KeyCode::Char('l') => {
                    trigger_quick(app, cmd_tx, ActionId::BundleLoad, BTreeMap::new())
                }
                KeyCode::Char('B') => {
                    trigger_quick(app, cmd_tx, ActionId::BenchmarkGet, BTreeMap::new())
                }
                KeyCode::Char('m') => {
                    app.viewer = Some(ViewerState::from_json(
                        "Metric Guide (Desktop Step 7 parity)".into(),
                        &Value::String(metric_guide_text()),
                    ));
                }
                _ => {}
            }
        }
        TuiRoute::Train(TrainView::Step(_)) => {
            // Step 8 · Load Bundle
            let runs = app.display_runs();
            let sel_run = runs.get(app.current_sel()).cloned();
            let rid = sel_run
                .as_ref()
                .and_then(|r| r.get("run_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let rdir = sel_run
                .as_ref()
                .and_then(|r| r.get("bundle_dir"))
                .and_then(Value::as_str)
                .map(str::to_string);
            match code {
                KeyCode::Char('v') => {
                    trigger_quick(app, cmd_tx, ActionId::BundleVerify, BTreeMap::new())
                }
                KeyCode::Char('V') => trigger_form(
                    app,
                    cmd_tx,
                    ActionId::BundleVerify,
                    rdir.as_deref()
                        .map(|d| pre(&[("dir", d)]))
                        .unwrap_or_default(),
                ),
                KeyCode::Char('l') => {
                    trigger_quick(app, cmd_tx, ActionId::BundleLoad, BTreeMap::new())
                }
                KeyCode::Char('L') => trigger_form(
                    app,
                    cmd_tx,
                    ActionId::BundleLoad,
                    rdir.as_deref()
                        .map(|d| pre(&[("dir", d)]))
                        .unwrap_or_default(),
                ),
                KeyCode::Char('p') | KeyCode::Char('P') => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RunPromote, pre(&[("id", id)]));
                    }
                }
                KeyCode::Char('b') => {
                    trigger_form(app, cmd_tx, ActionId::BundleBench, BTreeMap::new())
                }
                KeyCode::Char('t') => app.set_route(TuiRoute::Testing),
                KeyCode::Enter => {
                    if let Some(id) = rid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::RunGet, pre(&[("id", id)]));
                    } else {
                        trigger_quick(app, cmd_tx, ActionId::BundleVerify, BTreeMap::new());
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Testing => {
            let sel = app.testing_videos.get(app.current_sel());
            let tid = sel
                .and_then(|v| v.get("video_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let has_dots = sel
                .and_then(|v| v.get("dot_table_path"))
                .and_then(Value::as_str)
                .is_some();
            match code {
                KeyCode::Char('a') => {
                    trigger_form(app, cmd_tx, ActionId::TestingImport, BTreeMap::new())
                }
                KeyCode::Char('e') => {
                    if let Some(id) = tid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::TestingExtract, pre(&[("id", id)]));
                    }
                }
                KeyCode::Enter | KeyCode::Char('x') => {
                    if let Some(id) = tid.as_deref() {
                        if !has_dots {
                            app.set_toast(format!("Dots not extracted for {id} yet — press e on this clip to extract body dots first."), false);
                        } else {
                            trigger_quick(app, cmd_tx, ActionId::TestingEval, pre(&[("id", id)]));
                        }
                    }
                }
                KeyCode::Char('b') => {
                    if let Some(id) = tid.as_deref() {
                        if !has_dots {
                            app.set_toast(
                                format!(
                                    "Dots not extracted for {id} yet — press e on this clip first."
                                ),
                                false,
                            );
                        } else {
                            trigger_quick(
                                app,
                                cmd_tx,
                                ActionId::TestingEval,
                                pre(&[("id", id), ("engine", "baseline")]),
                            );
                        }
                    }
                }
                KeyCode::Char('d') => {
                    if let Some(id) = tid.as_deref() {
                        trigger_quick(app, cmd_tx, ActionId::TestingDelete, pre(&[("id", id)]));
                    }
                }
                _ => {}
            }
        }
        TuiRoute::Settings(SettingsView::AiAgents) => match code {
            KeyCode::Enter => {
                let rows = app.ai_agents_action_rows();
                if let Some(r) = rows.get(app.current_sel()) {
                    open_with_mode(
                        app,
                        cmd_tx,
                        get_action(r.id),
                        r.values.clone(),
                        OpenMode::Form,
                    );
                }
            }
            KeyCode::Char('i') => trigger_form(
                app,
                cmd_tx,
                ActionId::McpInstall,
                pre(&[(
                    "transport",
                    app.mcp_meta
                        .get("default_transport")
                        .and_then(Value::as_str)
                        .unwrap_or("stdio"),
                )]),
            ),
            KeyCode::Char('X') => {
                trigger_form(app, cmd_tx, ActionId::McpUninstall, BTreeMap::new())
            }
            KeyCode::Char('m') => trigger_quick(app, cmd_tx, ActionId::McpConfig, BTreeMap::new()),
            _ => {}
        },
        TuiRoute::Settings(SettingsView::SeeingModels) => {
            let models = app.unified_models();
            let sel = models.get(app.current_sel()).cloned();
            match code {
                KeyCode::Enter | KeyCode::Char('u') => {
                    if let Some(m) = sel {
                        let mid = m
                            .get("model_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if m.get("installed").and_then(Value::as_bool).unwrap_or(false) {
                            trigger_quick(
                                app,
                                cmd_tx,
                                ActionId::ModelUse,
                                pre(&[("model_id", &mid)]),
                            );
                        } else {
                            trigger_form(
                                app,
                                cmd_tx,
                                ActionId::ModelDownload,
                                pre(&[("catalog_id", &mid)]),
                            );
                        }
                    }
                }
                KeyCode::Char('d') | KeyCode::Char('D') => {
                    let cid = sel
                        .and_then(|m| {
                            m.get("model_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .unwrap_or_else(|| "movenet_lightning".into());
                    trigger_form(
                        app,
                        cmd_tx,
                        ActionId::ModelDownload,
                        pre(&[("catalog_id", &cid)]),
                    );
                }
                KeyCode::Char('c') => {
                    trigger_form(app, cmd_tx, ActionId::ModelRegister, BTreeMap::new())
                }
                _ => {}
            }
        }
        TuiRoute::Settings(SettingsView::Bundle) => match code {
            KeyCode::Enter => {
                let rows = app.bundle_action_rows();
                if let Some(r) = rows.get(app.current_sel()) {
                    open_with_mode(
                        app,
                        cmd_tx,
                        get_action(r.id),
                        r.values.clone(),
                        OpenMode::Form,
                    );
                }
            }
            KeyCode::Char('v') => {
                trigger_quick(app, cmd_tx, ActionId::BundleVerify, BTreeMap::new())
            }
            KeyCode::Char('l') => trigger_quick(app, cmd_tx, ActionId::BundleLoad, BTreeMap::new()),
            KeyCode::Char('R') => {
                trigger_quick(app, cmd_tx, ActionId::SettingsReset, BTreeMap::new())
            }
            _ => {}
        },
        TuiRoute::Settings(SettingsView::Detection) => match code {
            KeyCode::Enter => {
                if let Some(e) = app.detection_settings().get(app.current_sel())
                    && let Some(k) = e.get("key").and_then(Value::as_str)
                {
                    open_setting_form(app, k);
                }
            }
            KeyCode::Char('s') => {
                trigger_quick(app, cmd_tx, ActionId::SettingsSchema, BTreeMap::new())
            }
            KeyCode::Char('R') => {
                trigger_quick(app, cmd_tx, ActionId::SettingsReset, BTreeMap::new())
            }
            _ => {}
        },
        TuiRoute::Settings(SettingsView::Training) => match code {
            KeyCode::Enter => match app.training_settings_rows().get(app.current_sel()) {
                Some(state::TrainingSettingRow::Setting(e)) => {
                    if let Some(k) = e.get("key").and_then(Value::as_str) {
                        open_setting_form(app, k);
                    }
                }
                Some(state::TrainingSettingRow::TrackerToggle { .. }) => {
                    app.show_tracker_advanced = !app.show_tracker_advanced;
                    app.clamp_selections();
                }
                None => {}
            },
            KeyCode::Char('z') => {
                app.show_tracker_advanced = !app.show_tracker_advanced;
                app.clamp_selections();
            }
            KeyCode::Char('s') => {
                trigger_quick(app, cmd_tx, ActionId::SettingsSchema, BTreeMap::new())
            }
            KeyCode::Char('R') => {
                trigger_quick(app, cmd_tx, ActionId::SettingsReset, BTreeMap::new())
            }
            _ => {}
        },
        TuiRoute::Activity => {
            let jobs = app.filtered_jobs();
            let job = jobs.get(app.current_sel()).copied();
            match code {
                KeyCode::Enter | KeyCode::Char('i') => {
                    if let Some(j) = job {
                        let id = j.get("job_id").and_then(Value::as_str).unwrap_or("");
                        trigger_quick(app, cmd_tx, ActionId::JobGet, pre(&[("id", id)]));
                    }
                }
                KeyCode::Char('c') => {
                    if let Some(j) = job {
                        let st = j.get("status").and_then(Value::as_str).unwrap_or("");
                        let id = j.get("job_id").and_then(Value::as_str).unwrap_or("");
                        if matches!(st, "queued" | "running") {
                            trigger_quick(app, cmd_tx, ActionId::JobCancel, pre(&[("id", id)]));
                        } else {
                            app.set_toast(
                                format!("Job {id} is already {st} — nothing to cancel."),
                                false,
                            );
                        }
                    }
                }
                KeyCode::Char('f') => {
                    app.jobs_filter = match app.jobs_filter.as_str() {
                        "all" => "active",
                        "active" => "failed",
                        "failed" => "succeeded",
                        _ => "all",
                    }
                    .to_string();
                    app.clamp_selections();
                }
                KeyCode::Char('v') => {
                    trigger_quick(app, cmd_tx, ActionId::AgentLog, pre(&[("limit", "100")]))
                }
                _ => {}
            }
        }
    }
}

fn open_video_edit_form(app: &mut AppState, v: &Value) {
    let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let is_ref = if v
        .get("is_reference")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        "true"
    } else {
        "false"
    };
    let comm = match v.get("commercial_ok").and_then(Value::as_bool) {
        Some(true) => "true",
        Some(false) => "false",
        None => "keep",
    };
    let prefill = pre(&[
        ("id", &s("video_id")),
        ("person_id", &s("person_id")),
        ("exercise_id", &s("exercise_id")),
        ("split", &s("split")),
        ("is_reference", is_ref),
        ("camera_view", &s("camera_view")),
        ("dataset", &s("dataset")),
        ("licence", &s("licence")),
        ("commercial_ok", comm),
    ]);
    let mut f = FormState::new(get_action(ActionId::VideosUpdate), prefill);
    f.note = vec!["Values shown are the clip's CURRENT values — edit what you need, leave fields blank/'keep' to leave unchanged.".into()];
    app.form = Some(f);
}

fn rubric_fault_prefill(
    app: &AppState,
    sel: Option<&state::LabelBrowserItem>,
) -> (String, String, String) {
    let ex = sel
        .map(|it| it.exercise_id.as_str())
        .unwrap_or("squat")
        .to_string();
    let rubric = app
        .rubrics
        .iter()
        .find(|r| r.get("exercise_id").and_then(Value::as_str) == Some(ex.as_str()));
    if let Some(lbl) = sel.and_then(|it| it.label.as_ref())
        && let Some(verdicts) = lbl.get("fault_verdicts").and_then(Value::as_array)
        && let Some(first) = verdicts
            .iter()
            .find(|v| v.get("verdict").and_then(Value::as_str) != Some("no"))
            .or_else(|| verdicts.first())
        && let Some(fid) = first.get("fault_id").and_then(Value::as_str)
    {
        let cur = rubric
            .and_then(|r| r.get("faults").and_then(Value::as_array))
            .and_then(|fs| {
                fs.iter()
                    .find(|f| f.get("id").and_then(Value::as_str) == Some(fid))
            })
            .and_then(|f| f.get("auto_label_enabled").and_then(Value::as_bool))
            .unwrap_or(true);
        return (ex, fid.to_string(), (!cur).to_string());
    }
    if let Some(fs) = rubric.and_then(|r| r.get("faults").and_then(Value::as_array))
        && let Some(f) = fs
            .iter()
            .find(|f| f.get("decided_by").and_then(Value::as_str) == Some("llm"))
    {
        let fid = f
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let cur = f
            .get("auto_label_enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        return (ex, fid, (!cur).to_string());
    }
    (ex, "knee_valgus".to_string(), "true".to_string())
}

fn metric_guide_text() -> String {
    "Step 7 Metric Guide (matches Desktop UI & train_and_eval.py)\n\n\
     • Combined score = Phase accuracy + Quality F1 + Fault F1 (0 to 3.00).\n\
       Highest combined score among LEARNED models (Supervised TCN, JEPA SIGReg, MAE)\n\
       at the 100% label budget is exported as the ONNX judging model.\n\n\
     • Angle Rules ('Baseline · rules') is a fixed joint-angle baseline using 0 labels.\n\
       It is shown as a reference and is never exported as an ONNX model.\n\n\
     • Rep MAE is the average number of reps miscounted (lower is better). It is NOT\n\
       part of combined_score, so it never decides the winner by itself.\n\n\
     • Label budgets: TCN, JEPA, and MAE are each evaluated at 100%, 50%, and 25% of\n\
       training labels (9 learned runs) + Angle Rules (1) = 10 evaluations total.\n\n\
     • Scores are measured on the locked held-out person-level test split. `train_start`\n\
       permanently locks the test split once pre-flight gates pass.\n\n\
     • Promotion rule: a new run automatically replaces live bundle/ in Testing ONLY\n\
       when it beats or ties the live champion's combined_score (or Force Promote is on).\n"
        .to_string()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_quick_skips_form_when_required_prefilled_and_form_mode_opens() {
        let mut app = AppState::new(
            Theme::new(ColorMode::TrueColor),
            "http://127.0.0.1:8765".into(),
            "human:tui".into(),
            TuiRoute::Train(TrainView::Step(2)),
        );
        let (tx, _rx) = std::sync::mpsc::channel::<WorkerCmd>();
        let del_spec = get_action(ActionId::VideosDelete);
        open_with_mode(
            &mut app,
            &tx,
            del_spec,
            pre(&[("id", "vid_1")]),
            OpenMode::Quick,
        );
        assert!(
            app.form.is_none(),
            "quick mode must skip form when id prefilled"
        );
        assert!(
            app.confirm.is_some(),
            "destructive action must open confirm modal instead"
        );

        app.confirm = None;
        let up_spec = get_action(ActionId::VideosUpdate);
        open_with_mode(
            &mut app,
            &tx,
            up_spec,
            pre(&[("id", "vid_1")]),
            OpenMode::Quick,
        );
        assert!(
            app.form.is_none(),
            "blank optional fields should dispatch unchanged rather than open form"
        );
    }

    #[test]
    fn exercise_fields_use_live_rubrics_and_custom_text_allowed() {
        let mut app = AppState::new(
            Theme::new(ColorMode::TrueColor),
            "http://127.0.0.1:8765".into(),
            "human:tui".into(),
            TuiRoute::Train(TrainView::Step(6)),
        );
        app.rubrics = vec![
            serde_json::json!({"exercise_id": "squat"}),
            serde_json::json!({"exercise_id": "custom_lunge"}),
        ];
        app.videos = vec![serde_json::json!({"exercise_id": "plank"})];
        let (tx, _rx) = std::sync::mpsc::channel::<WorkerCmd>();

        open_with_mode(
            &mut app,
            &tx,
            get_action(ActionId::RubricGet),
            BTreeMap::new(),
            OpenMode::Form,
        );
        let form = app.form.as_ref().expect("rubric get form");
        let ex_field = form
            .spec
            .fields
            .iter()
            .find(|f| f.key == "exercise_id")
            .unwrap();
        match &ex_field.kind {
            FieldKind::Enum(opts) => {
                assert!(opts.contains(&"squat".to_string()));
                assert!(opts.contains(&"custom_lunge".to_string()));
                assert!(
                    !opts.contains(&"plank".to_string()),
                    "rubric enum excludes non-rubric clip exercise"
                );
            }
            _ => panic!("expected Enum field for RubricGet"),
        }

        open_with_mode(
            &mut app,
            &tx,
            get_action(ActionId::LabelNext),
            BTreeMap::new(),
            OpenMode::Form,
        );
        let form = app.form.as_ref().expect("label next form");
        let ex_field = form
            .spec
            .fields
            .iter()
            .find(|f| f.key == "exercise_id")
            .unwrap();
        match &ex_field.kind {
            FieldKind::Enum(opts) => {
                assert!(opts.contains(&String::new()));
                assert!(opts.contains(&"custom_lunge".to_string()));
                assert!(opts.contains(&"plank".to_string()));
            }
            _ => panic!("expected Enum filter for LabelNext"),
        }

        open_with_mode(
            &mut app,
            &tx,
            get_action(ActionId::LabelCreate),
            BTreeMap::new(),
            OpenMode::Form,
        );
        let form = app.form.as_ref().expect("label create form");
        assert!(
            !form.note.is_empty(),
            "LabelCreate shows rubric-optional note"
        );
        let ex_field = form
            .spec
            .fields
            .iter()
            .find(|f| f.key == "exercise_id")
            .unwrap();
        assert!(
            matches!(ex_field.kind, FieldKind::Text),
            "manual exercise_id allows custom text"
        );
    }

    #[test]
    fn step6_label_calibrate_only_confirms_when_apply_true() {
        let mut vals = BTreeMap::new();
        vals.insert("apply".to_string(), "false".into());
        let spec = get_action(ActionId::LabelCalibrate);
        assert!(!state::needs_confirm(&spec, &vals));
        vals.insert("apply".to_string(), "true".into());
        assert!(state::needs_confirm(&spec, &vals));
    }

    #[test]
    fn invalid_tui_tab_name_returns_usage_error_without_tty() {
        assert_eq!(
            run_tui(None, None, true, Some("definitely_not_a_tab".into())),
            2
        );
    }

    #[test]
    fn metric_guide_mentions_combined_score_components() {
        let g = metric_guide_text();
        assert!(g.contains("Phase accuracy + Quality F1 + Fault F1"));
        assert!(g.contains("Rep MAE"));
    }

    #[test]
    fn model_form_values_type_compiles() {
        // Compile-time sanity that FormState values map matches String keys.
        let mut v: BTreeMap<String, String> = BTreeMap::new();
        v.insert("a".into(), "b".into());
        assert_eq!(v.get("a").map(String::as_str), Some("b"));
    }
}
