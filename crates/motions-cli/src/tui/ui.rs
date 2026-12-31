//! Ratatui rendering for the interactive `motions-lab` terminal workstation.
//! Mirrors the Desktop/Browser workstation views and 8-step Training flow while
//! keeping terminal-native UX (key navigation, `/` palette, live `CLI:` bar, forms).

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Gauge, Paragraph, Row, Table, Wrap};
use serde_json::Value;

use super::actions::{FieldKind, SettingsView, TrainView, TuiRoute, TuiTab};
use super::state::{AppState, FormState, TrainingSettingRow, ViewerState};
use super::theme::Theme;

const SPINNER: [&str; 4] = ["|", "/", "-", "\\"];

/// Draws the full TUI frame (sidebar rail, top status bar, context sub-bar, workspace, footer, modal).
pub fn draw(frame: &mut Frame, app: &AppState) {
    let area = frame.area();
    let t = app.theme;
    frame.render_widget(
        Block::default().style(Style::default().bg(t.bg_ground()).fg(t.ink_primary())),
        area,
    );

    let show_sidebar = !app.sidebar_collapsed && area.width >= 96;
    let (sidebar_area, main_area) = if show_sidebar {
        let w = if area.width >= 130 { 29 } else { 26 };
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(w), Constraint::Min(40)])
            .split(area);
        (Some(cols[0]), cols[1])
    } else {
        (None, area)
    };

    if let Some(sa) = sidebar_area {
        draw_sidebar(frame, sa, app);
    }

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top breadcrumb + status bar
            Constraint::Length(1), // Context sub-nav / filter bar
            Constraint::Min(5),    // Main workspace
            Constraint::Length(3), // Job/toast strip + CLI preview + key legend
        ])
        .split(main_area);

    draw_top_bar(frame, root[0], app);
    draw_sub_bar(frame, root[1], app);

    match app.route() {
        TuiRoute::Train(TrainView::Overview) => draw_training_overview(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(1)) => draw_step1_models(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(2)) => draw_step2_videos(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(3)) => draw_step3_dots(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(4)) => draw_step4_splits(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(5)) => draw_step5_reps(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(6)) => draw_step6_labels(frame, root[2], app),
        TuiRoute::Train(TrainView::Step(7)) => draw_step7_train(frame, root[2], app),
        TuiRoute::Train(_) => draw_step8_bundle(frame, root[2], app),
        TuiRoute::Testing => draw_testing(frame, root[2], app),
        TuiRoute::Settings(_) => draw_settings(frame, root[2], app),
        TuiRoute::Activity => draw_activity(frame, root[2], app),
    }

    draw_footer(frame, root[3], app);

    if app.show_help {
        draw_help_modal(frame, area, app);
    } else if app.viewer.is_some() {
        draw_viewer_modal(frame, area, app);
    } else if app.confirm.is_some() {
        draw_confirm_modal(frame, area, app);
    } else if app.form.is_some() {
        draw_form_modal(frame, area, app);
    } else if app.palette.is_some() {
        draw_palette_modal(frame, area, app);
    }
}

// ---------------------------------------------------------------------------
// Chrome: Sidebar, Top Bar, Sub Bar, Footer
// ---------------------------------------------------------------------------

fn draw_sidebar(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let block = Block::default()
        .borders(Borders::RIGHT)
        .border_style(Style::default().fg(t.border_subtle()))
        .style(Style::default().bg(t.bg_shell()).fg(t.ink_primary()));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 10 || inner.height < 5 {
        return;
    }

    let has_logo = inner.height >= 30;
    let header_h: u16 = if has_logo { 9 } else { 2 };
    let footer_h: u16 = 6u16.min(inner.height.saturating_sub(header_h + 4));
    let nav_h = inner
        .height
        .saturating_sub(header_h)
        .saturating_sub(footer_h);

    if has_logo {
        frame.render_widget(
            Paragraph::new(app.sidebar_logo.clone()).style(Style::default().bg(t.bg_shell())),
            Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: 6,
            },
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "  motions-lab".to_string(),
                Style::default()
                    .bg(t.bg_shell())
                    .fg(t.accent_bright())
                    .add_modifier(Modifier::BOLD),
            ))),
            Rect {
                x: inner.x,
                y: inner.y + 6,
                width: inner.width,
                height: 1,
            },
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "  Movement Workbench".to_string(),
                Style::default().bg(t.bg_shell()).fg(t.ink_secondary()),
            ))),
            Rect {
                x: inner.x,
                y: inner.y + 7,
                width: inner.width,
                height: 1,
            },
        );
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " motions-lab".to_string(),
                Style::default()
                    .bg(t.bg_shell())
                    .fg(t.accent_bright())
                    .add_modifier(Modifier::BOLD),
            ))),
            Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: 1,
            },
        );
    }

    let mut nav: Vec<Line<'static>> = Vec::new();
    let mk_item = |label: String, active: bool, badge: Option<(String, Color)>| -> Line<'static> {
        let mut spans = vec![Span::raw(" ")];
        spans.push(Span::styled(
            label,
            Style::default()
                .fg(if active {
                    t.accent_ink()
                } else {
                    t.ink_primary()
                })
                .add_modifier(if active {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                }),
        ));
        if let Some((btxt, bcol)) = badge {
            spans.push(Span::styled(format!("  {btxt}"), Style::default().fg(bcol)));
        }
        let st = if active {
            Style::default().bg(t.bg_accent_tint())
        } else {
            Style::default().bg(t.bg_shell())
        };
        Line::from(spans).style(st)
    };

    // Desktop order: Testing, Training (8 numbered steps inline), Settings.
    let testing_active = matches!(app.route(), TuiRoute::Testing);
    nav.push(mk_item(
        "Testing".to_string(),
        testing_active,
        if app.testing_videos.is_empty() {
            None
        } else {
            Some((format!("({})", app.testing_videos.len()), t.ink_secondary()))
        },
    ));

    let training_active = app.active_tab == TuiTab::Training;
    let runs_exist = !app.runs.is_empty()
        || app
            .pipeline_run()
            .get("completed_runs")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0;
    let run_num = app
        .pipeline_run()
        .get("current_number")
        .and_then(Value::as_u64)
        .or_else(|| {
            app.pipeline_run()
                .get("active_run_number")
                .and_then(Value::as_u64)
        })
        .unwrap_or(1);
    let tr_badge = if runs_exist {
        Some((format!("Run {run_num}"), t.accent_ink()))
    } else {
        None
    };
    nav.push(mk_item("Training".into(), training_active, tr_badge));

    let steps = app.all_steps();
    let next_sid = app.next_action_step_id();
    let disputed = app.disputed_count();
    let sp_idx = (app.tick_count as usize / 2) % SPINNER.len();
    for (i, st) in steps.iter().enumerate() {
        let n = i + 1;
        let tv = TrainView::Step(n as u8);
        let sid = tv.step_id().unwrap_or("");
        let rs = st.get("run_state").and_then(Value::as_str).unwrap_or("");
        let done = st.get("done").and_then(Value::as_bool).unwrap_or(false);
        let is_next = next_sid == Some(sid);
        let (glyph, gcol) = if rs == "working" {
            (SPINNER[sp_idx], t.accent_bright())
        } else if rs == "reused" {
            ("=", t.ink_secondary())
        } else if rs == "done" || (rs.is_empty() && done) {
            ("✓", t.pass())
        } else if is_next {
            ("›", t.accent_bright())
        } else {
            ("·", t.ink_secondary())
        };
        let active = app.train_view == tv;
        let mut badge = None;
        if tv == TrainView::Step(6) && disputed > 0 {
            badge = Some((format!("({disputed})"), t.caution()));
        }
        let style = if active {
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().bg(t.bg_shell()).fg(gcol)
        };
        let text_style = if active {
            style
        } else {
            Style::default().bg(t.bg_shell()).fg(t.ink_primary())
        };
        let mut spans = vec![
            Span::styled(
                format!("  {glyph} "),
                Style::default()
                    .bg(t.bg_shell())
                    .fg(if active { t.accent_ink() } else { gcol }),
            ),
            Span::styled(format!("{n}. {}", tv.title()), text_style),
        ];
        if let Some((bt, bc)) = badge {
            spans.push(Span::styled(
                format!(" {bt}"),
                Style::default().bg(t.bg_shell()).fg(bc),
            ));
        }
        nav.push(Line::from(spans).style(style));
    }

    nav.push(Line::from(""));
    let settings_active = app.active_tab == TuiTab::Settings;
    let sys_warn = app.broken_mcp_count() > 0
        || app
            .health
            .pointer("/environment/python_training_ready")
            .and_then(Value::as_bool)
            == Some(false);
    nav.push(mk_item(
        "Settings".into(),
        settings_active,
        if sys_warn {
            Some(("(!)".into(), t.caution()))
        } else {
            None
        },
    ));
    nav.push(mk_item(
        "Activity (Jobs)".into(),
        app.active_tab == TuiTab::Activity,
        if app.has_active_job() {
            Some(("* live".into(), t.accent_bright()))
        } else {
            None
        },
    ));

    let nav_area = Rect {
        x: inner.x,
        y: inner.y + header_h,
        width: inner.width,
        height: nav_h,
    };
    frame.render_widget(Paragraph::new(nav), nav_area);

    if footer_h > 0 {
        let mut fl: Vec<Line> = Vec::new();
        let (dot, dtxt, dcol) = if app.connecting {
            ("◐", "connecting…".to_string(), t.caution())
        } else if app.connected {
            (
                "●",
                format!(
                    "engine :{}",
                    app.server_url.rsplit(':').next().unwrap_or("8765")
                ),
                t.pass(),
            )
        } else {
            ("○", "server offline".to_string(), t.alert())
        };
        fl.push(Line::from(vec![Span::styled(
            format!(" {dot} {dtxt}"),
            Style::default().fg(dcol),
        )]));
        fl.push(Line::from(Span::styled(
            format!(
                " Model: {}",
                app.active_model_id.as_deref().unwrap_or("none")
            ),
            Style::default().fg(t.ink_secondary()),
        )));
        if app.session_id.is_some() || !app.experiment_lines.is_empty() {
            let session_title = app.session_title.as_deref().unwrap_or("");
            let line_title = app.selected_line_title().unwrap_or_default();
            let session_part = match (app.session_id.as_deref(), session_title) {
                (Some(sid), "") => sid.to_string(),
                (Some(sid), title) => format!("{sid} ({title})"),
                (None, title) if !title.is_empty() => title.to_string(),
                (None, _) => "-".to_string(),
            };
            let line_part = if line_title.is_empty() {
                app.selected_line_id.clone()
            } else {
                format!("{} ({line_title})", app.selected_line_id)
            };
            fl.push(Line::from(Span::styled(
                format!(" Session: {session_part}"),
                Style::default().fg(t.ink_secondary()),
            )));
            fl.push(Line::from(Span::styled(
                format!(" Line: {line_part}"),
                Style::default().fg(t.ink_secondary()),
            )));
        }
        if let Some(tag) = app.available_update_tag() {
            fl.push(Line::from(Span::styled(
                format!(" ↑ {tag} (U)"),
                Style::default()
                    .bg(t.bg_accent_tint())
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD),
            )));
        } else {
            fl.push(Line::from(Span::styled(
                " Ctrl+B rail · A agent · ? help",
                Style::default().fg(t.ink_secondary()),
            )));
        }
        frame.render_widget(
            Paragraph::new(fl).style(Style::default().bg(t.bg_shell())),
            Rect {
                x: inner.x,
                y: inner.bottom().saturating_sub(footer_h),
                width: inner.width,
                height: footer_h,
            },
        );
    }
}

fn draw_top_bar(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let ver = env!("CARGO_PKG_VERSION");
    let mut spans = vec![
        Span::styled(
            format!(" motions-lab v{ver} "),
            Style::default()
                .bg(t.bg_shell())
                .fg(t.accent_bright())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {}", app.route().title()),
            Style::default()
                .bg(t.bg_shell())
                .fg(t.ink_primary())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("   ", Style::default().bg(t.bg_shell())),
    ];

    if app.session_id.is_some() {
        let title = app.session_title.as_deref().unwrap_or("");
        let sid = app.session_id.as_deref().unwrap_or("");
        let text = if title.is_empty() {
            format!(" {sid} ")
        } else {
            format!(" {sid} · {title} ")
        };
        spans.push(Span::styled(
            text,
            Style::default().bg(t.bg_well()).fg(t.ink_secondary()),
        ));
        spans.push(Span::styled(" ", Style::default().bg(t.bg_shell())));
    }

    if !app.experiment_lines.is_empty() {
        let lt = app.selected_line_title().unwrap_or_default();
        let text = if lt.is_empty() {
            format!(" Line {} ", app.selected_line_id)
        } else {
            format!(" Line {} · {lt} ", app.selected_line_id)
        };
        spans.push(Span::styled(
            text,
            Style::default().bg(t.bg_well()).fg(t.accent_ink()),
        ));
        spans.push(Span::styled(" ", Style::default().bg(t.bg_shell())));
    }

    if app.active_tab == TuiTab::Training {
        let run = app.pipeline_run();
        if !run.is_null() {
            let num = run
                .get("current_number")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let phase = run
                .get("phase")
                .and_then(Value::as_str)
                .unwrap_or("in_progress")
                .replace('_', " ");
            spans.push(Span::styled(
                format!(" Run {num} · {phase} "),
                Style::default().bg(t.bg_well()).fg(t.accent_ink()),
            ));
            spans.push(Span::styled(" ", Style::default().bg(t.bg_shell())));
        }
    }

    if let Some(tag) = app.available_update_tag() {
        spans.push(Span::styled(
            format!(" ↑ {tag} (U) "),
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(" ", Style::default().bg(t.bg_shell())));
    }

    if let Some(ref busy) = app.busy_label {
        let sp = SPINNER[(app.tick_count as usize) % SPINNER.len()];
        spans.push(Span::styled(
            format!("{sp} {busy}"),
            Style::default().bg(t.bg_shell()).fg(t.accent_bright()),
        ));
    } else {
        let (dot, txt, col) = if app.connecting {
            ("◐", "connecting…".to_string(), t.caution())
        } else if app.connected {
            let port = app.server_url.rsplit(':').next().unwrap_or("8765");
            ("●", format!(":{port}"), t.pass())
        } else {
            ("○", "offline (E setup · r retry)".to_string(), t.alert())
        };
        spans.push(Span::styled(
            format!("{dot} {txt} "),
            Style::default().bg(t.bg_shell()).fg(col),
        ));
    }

    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg_shell())),
        area,
    );
}

fn draw_sub_bar(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    match app.route() {
        TuiRoute::Train(_) => {
            let steps = app.all_steps();
            let mut spans = vec![Span::styled(" ", Style::default().bg(t.bg_panel()))];
            for (idx, tv) in TrainView::ORDER.into_iter().enumerate() {
                let active = app.train_view == tv;
                let label = match tv {
                    TrainView::Overview => "Overview".to_string(),
                    _ => format!("{} {}", tv.step_number(), short_step_name(tv.step_number())),
                };
                let marker = if tv == TrainView::Overview {
                    None
                } else {
                    let st = steps.get((tv.step_number() - 1) as usize);
                    st.and_then(|s| {
                        let rs = s.get("run_state").and_then(Value::as_str).unwrap_or("");
                        let done = s.get("done").and_then(Value::as_bool).unwrap_or(false);
                        let sid = s.get("id").and_then(Value::as_str);
                        if rs == "working" {
                            Some(SPINNER[(app.tick_count as usize / 2) % SPINNER.len()].to_string())
                        } else if rs == "reused" {
                            Some("=".to_string())
                        } else if rs == "done" || done {
                            Some("✓".to_string())
                        } else if app.next_action_step_id().is_some()
                            && app.next_action_step_id() == sid
                        {
                            Some("›".to_string())
                        } else {
                            None
                        }
                    })
                };
                let text = match marker {
                    Some(m) => format!(" {label} {m} "),
                    None => format!(" {label} "),
                };
                let style = if active {
                    Style::default()
                        .bg(t.accent_primary())
                        .fg(t.ink_on_accent())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .bg(t.bg_panel())
                        .fg(if tv == TrainView::Overview {
                            t.ink_primary()
                        } else {
                            t.ink_secondary()
                        })
                };
                if idx > 0 {
                    spans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
                }
                spans.push(Span::styled(text, style));
            }
            frame.render_widget(
                Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg_panel())),
                area,
            );
        }
        TuiRoute::Settings(_) => {
            let mut spans = vec![Span::styled(" ", Style::default().bg(t.bg_panel()))];
            for sv in SettingsView::ALL {
                let active = app.settings_view == sv;
                let label = if area.width >= 125 {
                    sv.label()
                } else {
                    sv.short_label()
                };
                let style = if active {
                    Style::default()
                        .bg(t.accent_primary())
                        .fg(t.ink_on_accent())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().bg(t.bg_panel()).fg(t.ink_secondary())
                };
                spans.push(Span::styled(format!(" {label} "), style));
                spans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
            }
            frame.render_widget(
                Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg_panel())),
                area,
            );
        }
        TuiRoute::Testing => {
            let engine = app.settings_value_at("default_judging_engine");
            let engine = if engine.is_empty() {
                "onnx".to_string()
            } else {
                engine
            };
            let bundle_ok = app
                .health
                .get("bundle_loaded")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(
                        " Engine: ",
                        Style::default().bg(t.bg_panel()).fg(t.ink_secondary()),
                    ),
                    Span::styled(engine, Style::default().bg(t.bg_panel()).fg(t.accent_ink())),
                    Span::styled(
                        "  ·  Trained bundle: ",
                        Style::default().bg(t.bg_panel()).fg(t.ink_secondary()),
                    ),
                    Span::styled(
                        if bundle_ok { "Loaded" } else { "Not loaded" },
                        Style::default().bg(t.bg_panel()).fg(if bundle_ok {
                            t.pass()
                        } else {
                            t.caution()
                        }),
                    ),
                    Span::styled(
                        "  ·  Isolated from Training  ·  ←/→ or 1–4 switch view",
                        Style::default().bg(t.bg_panel()).fg(t.ink_secondary()),
                    ),
                ]))
                .style(Style::default().bg(t.bg_panel())),
                area,
            );
        }
        TuiRoute::Activity => {
            let mut spans = vec![Span::styled(
                " Filter: ",
                Style::default().bg(t.bg_panel()).fg(t.ink_secondary()),
            )];
            for (key, label) in [
                ("all", "All Jobs"),
                ("active", "Active"),
                ("failed", "Failed"),
                ("succeeded", "Succeeded"),
            ] {
                let active = app.jobs_filter == key;
                let st = if active {
                    Style::default()
                        .bg(t.accent_primary())
                        .fg(t.ink_on_accent())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().bg(t.bg_well()).fg(t.ink_secondary())
                };
                spans.push(Span::styled(format!(" {label} "), st));
                spans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
            }
            spans.push(Span::styled(
                "  f filter · Enter full job · c cancel · v agent audit log",
                Style::default().bg(t.bg_panel()).fg(t.ink_secondary()),
            ));
            frame.render_widget(
                Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg_panel())),
                area,
            );
        }
    }
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(area);

    // Row 0: active job strip (live non-blocking feedback) or toast feedback.
    if let Some(job) = app.active_job() {
        let kind = job.get("kind").and_then(Value::as_str).unwrap_or("job");
        let pct = job.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
        let msg = super::state::job_status_line(job);
        let sp = SPINNER[(app.tick_count as usize) % SPINNER.len()];
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    format!(" {sp} LIVE "),
                    Style::default()
                        .bg(t.bg_well())
                        .fg(t.accent_bright())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" {kind} {pct:.0}%"),
                    Style::default()
                        .bg(t.bg_well())
                        .fg(t.ink_primary())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("  {msg}  (4 Activity for logs/cancel)"),
                    Style::default().bg(t.bg_well()).fg(t.ink_secondary()),
                ),
            ]))
            .style(Style::default().bg(t.bg_well())),
            rows[0],
        );
    } else if let Some((msg, is_err)) = app.active_toast() {
        let fg = if is_err { t.alert() } else { t.pass() };
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    if is_err { " ERR " } else { " OK  " },
                    Style::default()
                        .bg(t.bg_well())
                        .fg(fg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" {msg}"), Style::default().bg(t.bg_well()).fg(fg)),
            ]))
            .style(Style::default().bg(t.bg_well())),
            rows[0],
        );
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " Ready — video stays on this device.",
                Style::default().bg(t.bg_shell()).fg(t.ink_secondary()),
            )))
            .style(Style::default().bg(t.bg_shell())),
            rows[0],
        );
    }

    // Row 1: Always-visible truthful one-command CLI preview.
    let cli = app.current_cli_preview();
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                " CLI ",
                Style::default()
                    .bg(t.accent_primary())
                    .fg(t.ink_on_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" $ {cli}"),
                Style::default().bg(t.bg_shell()).fg(t.accent_ink()),
            ),
        ]))
        .style(Style::default().bg(t.bg_shell())),
        rows[1],
    );

    // Row 2: Context-specific key legend.
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!(" {}", context_key_legend(app)),
            Style::default().bg(t.bg_ground()).fg(t.ink_secondary()),
        )))
        .style(Style::default().bg(t.bg_ground())),
        rows[2],
    );
}

fn context_key_legend(app: &AppState) -> String {
    match app.route() {
        TuiRoute::Train(TrainView::Overview) => "Enter Open step · n Next step · [/] Steps · Tab Views · A Agent prompt · g Guide · ? Help".into(),
        TuiRoute::Train(TrainView::Step(1)) => "Enter/u Use model · d Download catalog · c Register ONNX · S Shootout · [/] Steps · ? Help".into(),
        TuiRoute::Train(TrainView::Step(2)) => "a Import · M Manifest · u Edit · e Extract · f/F Filter · L Lock test · d Delete · ? Help".into(),
        TuiRoute::Train(TrainView::Step(3)) => "a Extract all missing · e Selected · x Re-extract · I Import landmarks JSON · Enter Full summary · r Refresh · ? Help".into(),
        TuiRoute::Train(TrainView::Step(4)) => "s Auto-assign splits · L Lock test · Enter Person clips · u Edit clip tags · ? Help".into(),
        TuiRoute::Train(TrainView::Step(5)) => "p Propose all · P Propose clip · Enter/i Inspect · d Download file · v To Step 6 · f/F Filter".into(),
        TuiRoute::Train(TrainView::Step(6)) => "Enter Review/Resolve · n Lease next · m Mark range · i Inspect · b Auto-label · f Filter · ? All keys".into(),
        TuiRoute::Train(TrainView::Step(7)) => "t Train options · K Combine runs · y Cycle line · e Evaluate run · c Cancel train · b Budget · s Report source · Enter Run details · P Promote · m Guide".into(),
        TuiRoute::Train(_) => "v Verify live · V Verify folder · l Load · L Load folder · P Promote run · b Bench CPU · t Open Testing".into(),
        TuiRoute::Testing => "a Add clip (+dots) · e Extract dots · Enter/x Evaluate (default) · b Angle Rules now · d Delete · o GUI".into(),
        TuiRoute::Settings(SettingsView::AiAgents) => "Enter Run action · i MCP connect/repair · X MCP remove · m MCP JSON · E Python env · ? Help".into(),
        TuiRoute::Settings(SettingsView::SeeingModels) => "Enter/u Use model · d/D Download · c Register custom ONNX · ←/→ Category · ? Help".into(),
        TuiRoute::Settings(SettingsView::Bundle) => "Enter Run action · v Verify · l Load bundle · R Reset settings · ←/→ Category · ? Help".into(),
        TuiRoute::Settings(SettingsView::Detection) | TuiRoute::Settings(SettingsView::Training) => "Enter Edit setting (dry-run option) · z Toggle tracker · s Schema · R Reset all · ←/→ Category".into(),
        TuiRoute::Activity => "j/k Select job · PgUp/PgDn Log history · End Tail · c Cancel · f Filter · Enter Full JSON".into(),
    }
}

fn context_help_lines(app: &AppState) -> Vec<String> {
    let mut lines: Vec<String> = vec![
        "GLOBAL (work on every screen)".into(),
        "  1–4            Switch main view: 1 Training · 2 Testing · 3 Settings · 4 Activity"
            .into(),
        "  Tab / S-Tab    Cycle main views forward / backward".into(),
        "  [ / ] or ←/→   Previous / next Training step or Settings category".into(),
        "  Alt+1/2/3      Desktop shortcuts: Testing / Training Overview / Settings".into(),
        "  j/k or ↑/↓     Move selection   ·   Home/End First/last item   ·   PgUp/PgDn ±10".into(),
        "  / or Ctrl+P    Command Palette — search every action with parameters".into(),
        "  Ctrl+B         Collapse / expand left sidebar rail".into(),
        "  A              AI-agent handoff prompt for current step (copy & paste)".into(),
        "  o / O          Open GUI (desktop/browser) / open current screen in browser".into(),
        "  r              Refresh from server now     ·   g Built-in Manual".into(),
        "  E / U          Set up Python env (E) / Install software update (U)".into(),
        "  ?              This help     ·     q or Ctrl+C Quit (server keeps running)".into(),
        "".into(),
        format!("CURRENT SCREEN: {}", app.route().title()),
    ];
    let extra: &[&str] = match app.route() {
        TuiRoute::Train(TrainView::Overview) => &[
            "  Enter          Open selected numbered step screen",
            "  n              Jump to pipeline's recommended next step",
            "  a / t          Quick Import video / Quick Train options",
        ],
        TuiRoute::Train(TrainView::Step(1)) => &[
            "  Enter / u      Use selected installed model (or download if catalog item)",
            "  d / D          Download selected catalog model (SHA-256 verified)",
            "  c              Register custom local ONNX model (sets active)",
            "  S              Run seeing-model shootout on local mini-clips & ONNX files",
        ],
        TuiRoute::Train(TrainView::Step(2)) => &[
            "  a / M          Import single video / Import dataset manifest JSON",
            "  u              Edit selected clip metadata (prefilled current values)",
            "  d              Delete selected clip (confirm modal; respects test lock)",
            "  e / x          Extract selected dots (skip existing) / Re-extract selected",
            "  f / F          Cycle split filter / cycle exercise filter",
            "  s / L          Auto-assign person splits (ratios/seed) / Lock test split",
            "  Enter          Inspect selected clip dot-table summary",
        ],
        TuiRoute::Train(TrainView::Step(3)) => &[
            "  a / e / x      Extract all missing / selected / re-extract selected",
            "  I              Import external landmarks JSON for selected clip",
            "  Enter          Open full dots summary JSON (provenance & SHA-256)",
            "  Right panel    Shows frames, mean conf, low-conf %, active SHA match",
        ],
        TuiRoute::Train(TrainView::Step(4)) => &[
            "  s              Auto-assign splits with ratios & seed",
            "  L              Permanently lock test split (confirmation required)",
            "  Enter          View all clips belonging to selected person",
            "  u              Edit first clip of selected person (fix tags/leaks)",
        ],
        TuiRoute::Train(TrainView::Step(5)) => &[
            "  p / P          Generate rep cards for all / for selected clip",
            "  Enter / i      Inspect card metrics & rubric (no lease taken)",
            "  d              Download card file (grid.png, chart.png, metrics.json…)",
            "  v              Jump to Step 6 focused on this rep card",
            "  f / F          Cycle split filter / cycle exercise filter",
        ],
        TuiRoute::Train(TrainView::Step(6)) => &[
            "  Enter          Disputed/saved label -> Resolve form; pending card -> label form",
            "  n              Lease next task & open per-fault verdict form (Esc releases lease!)",
            "  m              Mark Clip — manual time range label (labels create)",
            "  i              Inspect selected card without lease",
            "  x              Release selected card's lease",
            "  b              Batch auto-labeler (API key env var)",
            "  f / F / e      Cycle status filter pills / cycle exercise filter",
            "  G / c / C      Import gold labels / Calibrate (confirms only if apply) / Last report",
            "  v / t          View rubric fault IDs / Toggle fault auto_label_enabled",
            "  d              Delete saved label (confirm modal)",
        ],
        TuiRoute::Train(TrainView::Step(7)) => &[
            "  t              Open Train Run options (epochs, method, config, line, strategy, parents, rationale, force_promote, wait)",
            "  K              Combine parent runs (ensemble/weight_average/distill) into selected line",
            "  y              Cycle selected experiment line (scopes Step 7 Run History & Combine parents; default line_0001)",
            "  e              Evaluate selected run on val/test split",
            "  c              Cancel running training job (stays on this screen)",
            "  b              Cycle label budget: 100% -> 50% -> 25% -> All",
            "  s              Cycle benchmark report source (Live vs saved run snapshot)",
            "  j/k, Enter     Select run in Run History / view run details",
            "  P / d          Promote or roll back selected run / Delete archived run",
            "  v / l / B / m  Verify bundle / Load bundle / Raw report / Metric guide",
        ],
        TuiRoute::Train(_) => &[
            "  v / V          Verify live bundle / verify custom or selected run folder",
            "  l / L          Load live bundle / load custom or selected run bundle",
            "  P              Promote selected run snapshot to live Testing bundle",
            "  b              Benchmark bundle CPU latency",
            "  t              Open Testing view with loaded bundle",
        ],
        TuiRoute::Testing => &[
            "  a              Add clip to isolated Testing (+ auto dot extraction by default)",
            "  e              Extract body dots for selected Testing clip",
            "  Enter / x      Evaluate with default engine from settings (no silent fallback)",
            "  b              Try Angle Rules baseline right now (never touches Training)",
            "  d              Delete Testing clip (confirm modal)",
        ],
        TuiRoute::Settings(SettingsView::AiAgents) => &[
            "  j/k + Enter    Browse and run system actions from the right-hand list",
            "  i / X / m      Connect or repair MCP clients / Uninstall / View MCP JSON",
            "  Ctrl+B         Collapse sidebar; server stays running when quitting TUI",
        ],
        TuiRoute::Settings(SettingsView::SeeingModels) => &[
            "  Enter / u      Switch active seeing model (or download if not installed)",
            "  d / D / c      Download catalog model / Register local ONNX",
        ],
        TuiRoute::Settings(SettingsView::Bundle) => &[
            "  Enter          Run selected bundle action",
            "  v / l / R      Verify live bundle / Load bundle / Reset all settings",
        ],
        TuiRoute::Settings(SettingsView::Detection) => &[
            "  Enter          Edit selected setting (shows description & range, dry-run toggle)",
            "  s / R          View full settings schema / Reset settings to defaults",
        ],
        TuiRoute::Settings(SettingsView::Training) => &[
            "  Enter          Edit setting / toggle Advanced Person Tracker fold",
            "  z / s / R      Toggle tracker fold / Settings schema / Reset settings",
        ],
        TuiRoute::Activity => &[
            "  Enter / i      Full job JSON & logs viewer",
            "  c              Cancel running/queued selected job",
            "  f              Filter: All -> Active -> Failed -> Succeeded",
            "  PgUp / PgDn    Scroll job log history / back to tail (End = live tail)",
            "  v              Open agent audit log viewer",
        ],
    };
    for e in extra {
        lines.push((*e).to_string());
    }
    lines.push("".into());
    lines.push(
        "Every screen shows the exact runnable `motions ...` command in the bottom CLI bar.".into(),
    );
    lines.push("Press Esc or ? to close this help.".into());
    lines
}

// ---------------------------------------------------------------------------
// Shared table & text helpers
// ---------------------------------------------------------------------------

fn window_range(len: usize, sel: usize, visible: usize) -> (usize, usize) {
    if len == 0 || visible == 0 {
        return (0, 0);
    }
    if len <= visible {
        return (0, len);
    }
    let half = visible / 2;
    let start = sel.saturating_sub(half).min(len - visible);
    (start, (start + visible).min(len))
}

#[allow(clippy::too_many_arguments)]
fn render_table(
    frame: &mut Frame,
    area: Rect,
    title: String,
    app: &AppState,
    headers: Vec<&str>,
    rows: Vec<(Vec<String>, Style)>,
    sel: usize,
    widths: Vec<Constraint>,
) {
    let t = app.theme;
    let (s, e) = {
        let vis = area.height.saturating_sub(3) as usize;
        window_range(rows.len(), sel, vis.max(1))
    };
    let full_title = if rows.len() > (e.saturating_sub(s)) {
        format!("{title}  ({}–{}/{})", s + 1, e, rows.len())
    } else {
        format!("{title}  ({})", rows.len())
    };
    let block = panel_block(&full_title, app, true);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 2 {
        return;
    }

    let slice: Vec<Row> = rows
        .into_iter()
        .enumerate()
        .skip(s)
        .take(e.saturating_sub(s).max(1))
        .map(|(idx, (cells, base_style))| {
            let st = if idx == sel {
                Style::default()
                    .bg(t.bg_accent_tint())
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD)
            } else {
                base_style
            };
            Row::new(
                cells
                    .into_iter()
                    .map(|c| Span::styled(c, st))
                    .collect::<Vec<_>>(),
            )
            .style(st)
        })
        .collect();
    let header_row = Row::new(
        headers
            .into_iter()
            .map(|h| {
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .bg(t.bg_well())
                        .fg(t.ink_secondary())
                        .add_modifier(Modifier::BOLD),
                )
            })
            .collect::<Vec<_>>(),
    );
    frame.render_widget(
        Table::new(slice, widths)
            .header(header_row)
            .column_spacing(1)
            .style(Style::default().bg(t.bg_panel()).fg(t.ink_primary())),
        inner,
    );
}

fn panel_block<'a>(title: &str, app: &AppState, focused: bool) -> Block<'a> {
    let t = app.theme;
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(if focused {
                    t.accent_ink()
                } else {
                    t.ink_secondary()
                })
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if focused {
            t.border_strong()
        } else {
            t.border_subtle()
        }))
        .style(Style::default().bg(t.bg_panel()).fg(t.ink_primary()))
}

fn split_main_detail(area: Rect) -> std::rc::Rc<[Rect]> {
    if area.width >= 100 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
            .split(area)
    }
}

fn centered_rect(pct_x: u16, pct_y: u16, area: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - pct_y) / 2),
            Constraint::Percentage(pct_y),
            Constraint::Percentage((100 - pct_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - pct_x) / 2),
            Constraint::Percentage(pct_x),
            Constraint::Percentage((100 - pct_x) / 2),
        ])
        .split(vert[1])[1]
}

fn kv_line<'a>(k: &str, v: &str, t: Theme) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("{k:<15}: "), Style::default().fg(t.ink_secondary())),
        Span::styled(v.to_string(), Style::default().fg(t.ink_primary())),
    ])
}

fn field_s(v: &Value, key: &str) -> String {
    v.get(key)
        .filter(|x| !x.is_null())
        .map(|x| match x {
            Value::String(s) => {
                if s.is_empty() {
                    "-".into()
                } else {
                    s.clone()
                }
            }
            Value::Bool(b) => if *b { "yes" } else { "no" }.to_string(),
            other => other.to_string(),
        })
        .unwrap_or_else(|| "-".to_string())
}

fn compact_kv_summary(v: &Value, max_items: usize) -> String {
    let Some(obj) = v.as_object() else {
        return v.to_string();
    };
    let mut parts = Vec::new();
    for (k, val) in obj {
        if matches!(val, Value::Object(_) | Value::Array(_)) {
            continue;
        }
        let s = match val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        parts.push(format!("{k}={s}"));
        if parts.len() >= max_items {
            break;
        }
    }
    if parts.is_empty() {
        "—".to_string()
    } else {
        parts.join("  ·  ")
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let skip = count - max_chars.saturating_sub(1);
    let tail: String = s.chars().skip(skip).collect();
    format!("…{tail}")
}

fn short_step_name(n: u8) -> &'static str {
    match n {
        1 => "Seeing",
        2 => "Videos",
        3 => "Dots",
        4 => "Splits",
        5 => "Cards",
        6 => "Labels",
        7 => "Train",
        _ => "Bundle",
    }
}

fn step_status_label(s: &Value, next_sid: Option<&str>) -> &'static str {
    let rs = s.get("run_state").and_then(Value::as_str).unwrap_or("");
    match rs {
        "working" => "Working",
        "reused" => "Reused",
        "done" => "Done",
        _ => {
            let id = s.get("id").and_then(Value::as_str);
            let done = s.get("done").and_then(Value::as_bool).unwrap_or(false);
            if done {
                "Done"
            } else if id.is_some() && id == next_sid {
                "Up next"
            } else {
                "Not started"
            }
        }
    }
}

fn model_display_name(id: &str) -> String {
    match id {
        "baseline_1_rust_angle_rules" => "Rust Angle Rules".to_string(),
        "baseline_2_supervised_tcn" => "Supervised TCN".to_string(),
        "candidate_3a_jepa_sigreg" => "JEPA (SIGReg)".to_string(),
        "candidate_3b_mae" => "Masked Autoencoder (MAE)".to_string(),
        other => other.to_string(),
    }
}

fn meter_bar(frac: f64, width: usize) -> String {
    let f = frac.clamp(0.0, 1.0);
    let filled = ((f * width as f64).round() as usize).min(width);
    format!(
        "{}{}",
        "█".repeat(filled),
        "░".repeat(width.saturating_sub(filled))
    )
}

// ---------------------------------------------------------------------------
// Training screens
// ---------------------------------------------------------------------------

fn draw_training_overview(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(8)])
        .split(area);

    // Top: 4-stage pipeline band with run pill, change summary, and progress gauge.
    let block = panel_block("Training Pipeline · 4 Stages · 8 Steps", app, false);
    let inner = block.inner(vchunks[0]);
    frame.render_widget(block, vchunks[0]);

    let run = app.pipeline_run();
    let run_num = run
        .get("current_number")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let phase = run
        .get("phase")
        .and_then(Value::as_str)
        .unwrap_or("in_progress")
        .replace('_', " ");
    let steps = app.all_steps();
    let is_sat = |s: &Value| {
        let rs = s.get("run_state").and_then(Value::as_str);
        matches!(rs, Some("done" | "reused"))
            || (rs.is_none() && s.get("done").and_then(Value::as_bool) == Some(true))
    };
    let satisfied = steps.iter().filter(|s| is_sat(s)).count();
    let ratio = (satisfied as f64 / 8.0).clamp(0.0, 1.0);

    let change_reasons: Vec<&str> = run
        .get("change_reasons")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let hint = if run
        .get("has_changes_since_last_run")
        .and_then(Value::as_bool)
        == Some(true)
        && !change_reasons.is_empty()
    {
        format!("Changes: {}", change_reasons.join("; "))
    } else if !app.runs.is_empty() {
        format!(
            "Live Testing run: {} · unchanged steps carried over (Reused)",
            app.active_run_id.as_deref().unwrap_or("-")
        )
    } else {
        "First run — complete steps 1–6 to train and export your first bundle".to_string()
    };

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                format!(" Run {run_num} "),
                Style::default()
                    .bg(t.bg_accent_tint())
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  {phase}  ·  {satisfied}/8 steps satisfied ({:.0}%)",
                    ratio * 100.0
                ),
                Style::default().fg(t.ink_primary()),
            ),
            Span::styled("   |   ", Style::default().fg(t.ink_secondary())),
            Span::styled(hint, Style::default().fg(t.ink_secondary())),
        ])),
        Rect {
            x: inner.x,
            y: inner.y,
            width: inner.width,
            height: 1,
        },
    );

    let stage_info = |ids: &[&str]| -> (usize, usize, bool, bool, bool) {
        let matched: Vec<&Value> = steps
            .iter()
            .filter(|s| {
                s.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| ids.contains(&id))
            })
            .collect();
        let d = matched.iter().filter(|s| is_sat(s)).count();
        let working = matched
            .iter()
            .any(|s| s.get("run_state").and_then(Value::as_str) == Some("working"));
        let all_reused = !matched.is_empty()
            && matched
                .iter()
                .all(|s| s.get("run_state").and_then(Value::as_str) == Some("reused"));
        let any_done = matched
            .iter()
            .any(|s| s.get("run_state").and_then(Value::as_str) == Some("done"));
        (d, matched.len(), working, all_reused, any_done)
    };
    let mk_stage = |name: &str, info: (usize, usize, bool, bool, bool)| -> Span<'static> {
        let (d, tot, working, all_reused, any_done) = info;
        let color = if working {
            t.accent_bright()
        } else if all_reused {
            t.ink_secondary()
        } else if tot > 0 && d == tot && any_done {
            t.pass()
        } else if d > 0 {
            t.accent_bright()
        } else {
            t.ink_secondary()
        };
        let suffix = if working {
            "*"
        } else if all_reused {
            "="
        } else {
            ""
        };
        Span::styled(
            format!("[{name} {d}/{tot}{suffix}]"),
            Style::default().fg(color),
        )
    };
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            mk_stage("01 Inputs", stage_info(&["seeing_model", "videos"])),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            mk_stage("02 Prep", stage_info(&["dots", "splits", "reps"])),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            mk_stage("03 Review", stage_info(&["labels"])),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            mk_stage("04 Model", stage_info(&["trained", "bundle"])),
        ])),
        Rect {
            x: inner.x,
            y: inner.y + 1,
            width: inner.width,
            height: 1,
        },
    );

    if inner.height >= 3 {
        frame.render_widget(
            Gauge::default()
                .gauge_style(Style::default().fg(t.accent_bright()).bg(t.bg_well()))
                .ratio(ratio)
                .label(format!(
                    "Run {run_num}: {satisfied}/8 steps ({:.0}%)  ·  * working  = reused  ✓ done",
                    ratio * 100.0
                )),
            Rect {
                x: inner.x,
                y: inner.y + 2,
                width: inner.width,
                height: 1,
            },
        );
    }

    let bottom = if area.width >= 104 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
            .split(vchunks[1])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
            .split(vchunks[1])
    };

    // Left: all 8 numbered steps listed inline grouped with stage names (ADR-029 Overview).
    let next_sid = app.next_action_step_id();
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let st_label = step_status_label(s, next_sid);
            let st_style_fg = match st_label {
                "Done" => t.pass(),
                "Working" => t.accent_bright(),
                "Up next" => t.accent_ink(),
                "Reused" => t.ink_secondary(),
                _ => t.ink_primary(),
            };
            let row_st = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(st_style_fg)
            };
            (
                vec![
                    format!("{}", i + 1),
                    TrainView::Step((i + 1) as u8).title().to_string(),
                    st_label.to_string(),
                    s.get("detail")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                ],
                row_st,
            )
        })
        .collect();
    render_table(
        frame,
        bottom[0],
        "8 Pipeline Steps (Enter open · n jump to next action)".into(),
        app,
        vec!["#", "STEP", "STATE", "DETAIL"],
        rows,
        sel,
        vec![
            Constraint::Length(3),
            Constraint::Length(18),
            Constraint::Length(12),
            Constraint::Min(12),
        ],
    );

    // Right: Agent Report / Next Action on top, Dataset by Exercise & Readiness below.
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(bottom[1]);
    let next = app.pipeline.get("next_action").unwrap_or(&Value::Null);
    let env = app.health.get("environment").unwrap_or(&Value::Null);
    let ff = env
        .get("ffmpeg_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let py = env
        .get("python_training_ready")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let broken = app.broken_mcp_count();
    let mut al: Vec<Line> = Vec::new();
    if app.session_id.is_some() || !app.experiment_lines.is_empty() {
        let sid = app.session_id.as_deref().unwrap_or("-");
        let stitle = app.session_title.as_deref().unwrap_or("");
        let sid_text = if stitle.is_empty() {
            sid.to_string()
        } else {
            format!("{sid} ({stitle})")
        };
        let ltitle = app.selected_line_title().unwrap_or_default();
        let lid_text = if ltitle.is_empty() {
            app.selected_line_id.clone()
        } else {
            format!("{} ({ltitle})", app.selected_line_id)
        };
        al.push(Line::from(vec![
            Span::styled("Session ", Style::default().fg(t.ink_secondary())),
            Span::styled(sid_text, Style::default().fg(t.ink_primary())),
            Span::styled("  ·  Line ", Style::default().fg(t.ink_secondary())),
            Span::styled(lid_text, Style::default().fg(t.accent_ink())),
        ]));
    }
    al.push(Line::from(Span::styled(
        next.get("explanation")
            .and_then(Value::as_str)
            .unwrap_or("Checking pipeline status…"),
        Style::default()
            .fg(t.accent_ink())
            .add_modifier(Modifier::BOLD),
    )));
    al.push(Line::from(Span::styled(
        format!(
            "$ {}",
            next.get("command")
                .and_then(Value::as_str)
                .unwrap_or("motions status --human")
        ),
        Style::default().fg(t.accent_bright()),
    )));
    al.push(Line::from(vec![
        Span::styled("MCP: ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            next.get("mcp_tool")
                .and_then(Value::as_str)
                .unwrap_or("pipeline_status"),
            Style::default().fg(t.ink_primary()),
        ),
    ]));
    al.push(Line::from(vec![
        Span::styled(
            if ff { "ffmpeg ✓" } else { "ffmpeg ✗" },
            Style::default().fg(if ff { t.pass() } else { t.alert() }),
        ),
        Span::styled("  ·  ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            if py {
                "Python ✓"
            } else {
                "Python setup needed (E)"
            },
            Style::default().fg(if py { t.pass() } else { t.caution() }),
        ),
        Span::styled(
            if broken > 0 {
                format!("  ·  {broken} MCP broken")
            } else {
                "  ·  MCP ok".into()
            },
            Style::default().fg(if broken > 0 { t.alert() } else { t.pass() }),
        ),
    ]));
    al.push(Line::from(Span::styled(
        "Press A for ready-to-paste AI agent prompt · g Manual · o GUI",
        Style::default().fg(t.ink_secondary()),
    )));
    if let Some(tag) = app.available_update_tag() {
        al.push(Line::from(Span::styled(
            format!("↑ Update {tag} available — press U to install"),
            Style::default()
                .fg(t.caution())
                .add_modifier(Modifier::BOLD),
        )));
    }
    frame.render_widget(
        Paragraph::new(al)
            .block(panel_block("Agent Report · Next Best Action", app, false))
            .wrap(Wrap { trim: true }),
        right[0],
    );

    let mut dl: Vec<Line> = Vec::new();
    let by_ex = app.pipeline.get("by_exercise").and_then(Value::as_object);
    if let Some(map) = by_ex.filter(|m| !m.is_empty()) {
        dl.push(Line::from(Span::styled(
            "Exercise          Clips   Train Lbl   Test Lbl",
            Style::default()
                .fg(t.ink_secondary())
                .add_modifier(Modifier::BOLD),
        )));
        for (ex, cells) in map.iter().take(6) {
            let c = |sp: &str, field: &str| {
                cells
                    .get(sp)
                    .and_then(|x| x.get(field))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            let clips = c("train", "videos") + c("val", "videos") + c("test", "videos");
            let tr = c("train", "accepted") + c("train", "gold");
            let te = c("test", "accepted") + c("test", "gold");
            let col = if clips > 0 && tr == 0 {
                t.caution()
            } else {
                t.ink_primary()
            };
            dl.push(Line::from(Span::styled(
                format!("{ex:<16} {clips:>5}   {tr:>9}   {te:>8}"),
                Style::default().fg(col),
            )));
        }
    } else {
        let counts = app.health.get("counts").unwrap_or(&Value::Null);
        dl.push(kv_line(
            "Videos",
            &counts
                .get("videos")
                .map(|v| v.to_string())
                .unwrap_or_else(|| app.videos.len().to_string()),
            t,
        ));
        dl.push(kv_line(
            "Labels",
            &counts
                .get("labels")
                .map(|v| v.to_string())
                .unwrap_or_else(|| app.labels.len().to_string()),
            t,
        ));
        dl.push(kv_line(
            "Runs",
            &counts
                .get("runs")
                .map(|v| v.to_string())
                .unwrap_or_else(|| app.runs.len().to_string()),
            t,
        ));
    }
    dl.push(Line::from(""));
    for entry in app.agent_log.iter().take(3) {
        let summary = entry.get("summary").and_then(Value::as_str).unwrap_or("-");
        dl.push(Line::from(Span::styled(
            format!("• {summary}"),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(dl)
            .block(panel_block(
                "Labels by Exercise & Recent Activity",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        right[1],
    );
}

fn draw_step1_models(frame: &mut Frame, area: Rect, app: &AppState) {
    draw_models_screen(
        frame,
        area,
        app,
        "Seeing Models · Unified Installed & Catalog (Step 1)",
    );
}

fn draw_models_screen(frame: &mut Frame, area: Rect, app: &AppState, title: &str) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let models = app.unified_models();
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let installed = m.get("installed").and_then(Value::as_bool).unwrap_or(false);
            let active = m.get("active").and_then(Value::as_bool).unwrap_or(false);
            let status = if active {
                "★ Active"
            } else if installed {
                "Installed"
            } else {
                "Catalog"
            };
            let col = if active {
                t.pass()
            } else if installed {
                t.ink_primary()
            } else {
                t.ink_secondary()
            };
            let input = m
                .get("input_size")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                        .join("×")
                })
                .unwrap_or_else(|| "-".into());
            (
                vec![
                    field_s(m, "model_id"),
                    field_s(m, "name"),
                    status.to_string(),
                    input,
                    field_s(m, "licence"),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        title.into(),
        app,
        vec!["MODEL ID", "NAME", "STATUS", "INPUT SHAPE", "LICENCE"],
        rows,
        sel,
        vec![
            Constraint::Length(20),
            Constraint::Min(12),
            Constraint::Length(10),
            Constraint::Length(15),
            Constraint::Length(11),
        ],
    );

    let mut lines = Vec::new();
    lines.push(kv_line(
        "Active model",
        app.active_model_id.as_deref().unwrap_or("none"),
        t,
    ));
    lines.push(Line::from(""));
    if let Some(m) = models.get(sel) {
        lines.push(kv_line("Model ID", &field_s(m, "model_id"), t));
        lines.push(kv_line("Name", &field_s(m, "name"), t));
        lines.push(kv_line("Skeleton", &field_s(m, "skeleton_id"), t));
        lines.push(kv_line("Format", &field_s(m, "output_format"), t));
        lines.push(kv_line("Commercial", &field_s(m, "commercial_ok"), t));
        lines.push(kv_line("Licence", &field_s(m, "licence"), t));
        let sha = m.get("sha256").and_then(Value::as_str).unwrap_or("-");
        lines.push(kv_line(
            "SHA-256",
            &sha.chars().take(20).collect::<String>(),
            t,
        ));
        lines.push(kv_line("Path", &field_s(m, "local_path"), t));
    } else {
        lines.push(Line::from(Span::styled(
            "No models installed or catalog yet.",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    lines.push(Line::from(""));
    for l in [
        "Actions:",
        "  Enter / u   Use installed model",
        "  d / D       Download catalog model",
        "  c           Register custom ONNX",
        "  A / o       AI handoff / Open GUI",
    ] {
        lines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Model Details & Actions", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_step2_videos(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let vids = app.filtered_videos();
    let sel = app.current_sel();
    let sp = app.step2_split_filter.as_deref().unwrap_or("all");
    let ex = app.step2_ex_filter.as_deref().unwrap_or("all");
    let rows: Vec<(Vec<String>, Style)> = vids
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let dots = if v.get("dot_table_path").and_then(Value::as_str).is_some() {
                "yes"
            } else {
                "no"
            };
            let st = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(t.ink_primary())
            };
            (
                vec![
                    field_s(v, "video_id"),
                    field_s(v, "filename"),
                    field_s(v, "person_id"),
                    field_s(v, "exercise_id"),
                    field_s(v, "split"),
                    dots.to_string(),
                    field_s(v, "camera_view"),
                ],
                st,
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        format!("Imported clips [split={sp}, ex={ex}] (never mixes with Testing)"),
        app,
        vec![
            "VIDEO ID", "FILE", "PERSON", "EXERCISE", "SPLIT", "DOTS", "CAM",
        ],
        rows,
        sel,
        vec![
            Constraint::Length(16),
            Constraint::Min(12),
            Constraint::Length(10),
            Constraint::Length(12),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Length(6),
        ],
    );

    let mut lines = Vec::new();
    if let Some(v) = vids.get(sel) {
        lines.push(kv_line("File", &field_s(v, "filename"), t));
        lines.push(kv_line("Path", &field_s(v, "local_path"), t));
        lines.push(kv_line("Person", &field_s(v, "person_id"), t));
        lines.push(kv_line("Exercise", &field_s(v, "exercise_id"), t));
        lines.push(kv_line("Split", &field_s(v, "split"), t));
        lines.push(kv_line("Camera", &field_s(v, "camera_view"), t));
        lines.push(kv_line("Dataset", &field_s(v, "dataset"), t));
        lines.push(kv_line("Licence", &field_s(v, "licence"), t));
        lines.push(kv_line("Commercial", &field_s(v, "commercial_ok"), t));
        lines.push(kv_line("Ref clip", &field_s(v, "is_reference"), t));
        let w = v.get("width").and_then(Value::as_u64).unwrap_or(0);
        let h = v.get("height").and_then(Value::as_u64).unwrap_or(0);
        let fps = v.get("fps").and_then(Value::as_f64).unwrap_or(0.0);
        let dur = v.get("duration_ms").and_then(Value::as_u64).unwrap_or(0);
        lines.push(kv_line(
            "Format",
            &format!("{w}x{h} @ {fps:.1}fps · {:.1}s", dur as f64 / 1000.0),
            t,
        ));
        lines.push(kv_line(
            "Rep cards",
            &format!("proposed={}", field_s(v, "reps_proposed")),
            t,
        ));
    } else {
        lines.push(Line::from(Span::styled(
            "No videos match current filter — press a to import or f to clear filter.",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    lines.push(Line::from(""));
    for l in [
        "Actions (1-command CLI equivalents in bar):",
        "  a Import clip     M Import manifest",
        "  u Edit metadata   d Delete selected",
        "  e Extract dots    x Re-extract selected",
        "  s Auto splits     L Lock test split",
        "  f Split filter    F Exercise filter",
        "  Enter Dots JSON   O Open in browser",
    ] {
        lines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Clip Details & Shortcuts", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_step3_dots(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let sel = app.current_sel();
    let active_sha = app
        .models
        .iter()
        .find(|m| m.get("model_id").and_then(Value::as_str) == app.active_model_id.as_deref())
        .and_then(|m| m.get("sha256").and_then(Value::as_str))
        .map(str::to_string);

    let rows: Vec<(Vec<String>, Style)> = app
        .videos
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let vid = v.get("video_id").and_then(Value::as_str).unwrap_or("");
            let has_dots = v.get("dot_table_path").and_then(Value::as_str).is_some();
            let ds = app.dots_summaries.get(vid);
            let frames = ds
                .and_then(|d| d.get("frame_count"))
                .and_then(Value::as_u64)
                .map(|n| n.to_string())
                .unwrap_or_else(|| if has_dots { "…".into() } else { "—".into() });
            let mean_conf = ds
                .and_then(|d| d.get("mean_keypoint_score"))
                .and_then(Value::as_f64)
                .map(|x| format!("{x:.2}"))
                .unwrap_or_else(|| "—".into());
            let low_conf = ds
                .and_then(|d| d.get("low_confidence_frame_fraction"))
                .and_then(Value::as_f64)
                .map(|x| format!("{:.0}%", x * 100.0))
                .unwrap_or_else(|| "—".into());
            let col = if !has_dots {
                t.ink_secondary()
            } else {
                t.ink_primary()
            };
            (
                vec![
                    field_s(v, "video_id"),
                    field_s(v, "exercise_id"),
                    if has_dots { "yes".into() } else { "no".into() },
                    frames,
                    mean_conf,
                    low_conf,
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        "Body Dots Quality".into(),
        app,
        vec![
            "VIDEO ID",
            "EXERCISE",
            "DOTS",
            "FRAMES",
            "MEAN CONF",
            "LOW-CONF",
        ],
        rows,
        sel,
        vec![
            Constraint::Length(16),
            Constraint::Min(11),
            Constraint::Length(5),
            Constraint::Length(7),
            Constraint::Length(10),
            Constraint::Length(9),
        ],
    );

    let mut lines = Vec::new();
    if let Some(v) = app.videos.get(sel) {
        let vid = v.get("video_id").and_then(Value::as_str).unwrap_or("");
        lines.push(kv_line("Video", vid, t));
        if let Some(d) = app.dots_summaries.get(vid) {
            lines.push(kv_line("Frames", &field_s(d, "frame_count"), t));
            lines.push(kv_line("BBox frames", &field_s(d, "frames_with_bbox"), t));
            lines.push(kv_line("Pose model", &field_s(d, "pose_model_id"), t));
            lines.push(kv_line("Skeleton", &field_s(d, "skeleton_id"), t));
            lines.push(kv_line("Mean conf", &field_s(d, "mean_keypoint_score"), t));
            lines.push(kv_line(
                "Min frame conf",
                &field_s(d, "min_frame_mean_score"),
                t,
            ));
            let dsha = d
                .get("pose_model_sha256")
                .and_then(Value::as_str)
                .unwrap_or("");
            lines.push(kv_line(
                "Model SHA",
                &dsha.chars().take(20).collect::<String>(),
                t,
            ));
            if let (Some(act), false) = (active_sha.as_deref(), dsha.is_empty()) {
                let _ = act;
            }
            if let Some(act) = active_sha.as_deref() {
                let matches = !dsha.is_empty() && dsha == act;
                lines.push(Line::from(vec![
                    Span::styled("Active SHA    : ", Style::default().fg(t.ink_secondary())),
                    Span::styled(
                        if matches {
                            "Matches active seeing model"
                        } else {
                            "Mismatch — re-extract recommended"
                        },
                        Style::default()
                            .fg(if matches { t.pass() } else { t.caution() })
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
        } else if v.get("dot_table_path").and_then(Value::as_str).is_some() {
            lines.push(Line::from(Span::styled(
                "Loading dot quality stats for selected clip…",
                Style::default().fg(t.ink_secondary()),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                "No dot table yet — press 'e' to extract body dots for this clip.",
                Style::default().fg(t.caution()),
            )));
        }
    } else {
        lines.push(Line::from(Span::styled(
            "No videos imported — go to Step 2 (] from here, or sidebar) to import clips.",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    lines.push(Line::from(""));
    for l in [
        "Actions:",
        "  a   Extract all missing dots",
        "  e   Extract selected clip",
        "  x   Re-extract selected (overwrite)",
        "  Enter Full summary JSON",
        "  r   Refresh table",
    ] {
        lines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Skeleton & Provenance Summary", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_step4_splits(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(6)])
        .split(area);

    let people = app.people_rows();
    let leaks = people.iter().filter(|p| p.leak).count();
    let locked = app
        .health
        .get("test_split_locked")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || app
            .pipeline
            .get("test_split_locked")
            .and_then(Value::as_bool)
            .unwrap_or(false);

    let count_sp = |sp: &str| {
        people
            .iter()
            .filter(|p| p.splits.len() == 1 && p.splits[0] == sp)
            .count()
    };
    let (tr_n, va_n, te_n) = (count_sp("train"), count_sp("val"), count_sp("test"));
    let tot_p = (tr_n + va_n + te_n).max(1);
    let bar_w = (vchunks[0].width as usize).saturating_sub(28).clamp(10, 60);
    let tr_w = (tr_n * bar_w / tot_p).min(bar_w);
    let va_w = (va_n * bar_w / tot_p).min(bar_w - tr_w);
    let te_w = bar_w - tr_w - va_w;

    let block = panel_block("Person-Level Split Allocation & Leakage Guard", app, false);
    let inner = block.inner(vchunks[0]);
    frame.render_widget(block, vchunks[0]);

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" Test split: ", Style::default().fg(t.ink_secondary())),
            Span::styled(
                if locked { "LOCKED" } else { "Unlocked" },
                Style::default()
                    .fg(if locked { t.caution() } else { t.ink_primary() })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "   ·   Leakage check: ",
                Style::default().fg(t.ink_secondary()),
            ),
            Span::styled(
                if leaks == 0 {
                    format!("0 leakage ({} people, strict person-level)", people.len())
                } else {
                    format!("{leaks} person(s) LEAK across splits!")
                },
                Style::default()
                    .fg(if leaks == 0 { t.pass() } else { t.alert() })
                    .add_modifier(Modifier::BOLD),
            ),
        ])),
        Rect {
            x: inner.x,
            y: inner.y,
            width: inner.width,
            height: 1,
        },
    );
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" Train ", Style::default().fg(t.accent_ink())),
            Span::styled("█".repeat(tr_w), Style::default().fg(t.accent_primary())),
            Span::styled("▓".repeat(va_w), Style::default().fg(t.accent_ink())),
            Span::styled("░".repeat(te_w), Style::default().fg(t.border_strong())),
            Span::styled(
                format!("  Train {tr_n} · Val {va_n} · Test {te_n} people"),
                Style::default().fg(t.ink_secondary()),
            ),
        ])),
        Rect {
            x: inner.x,
            y: inner.y + 1,
            width: inner.width,
            height: 1,
        },
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            " s Auto-assign splits (ratios/seed)   L Lock test split   Enter Person clips   u Edit clip person/split tags",
            Style::default().fg(t.ink_secondary()),
        ))),
        Rect { x: inner.x, y: inner.y + 2, width: inner.width, height: 1 },
    );

    let cols = split_main_detail(vchunks[1]);
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = people
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let col = if p.leak { t.alert() } else { t.ink_primary() };
            (
                vec![
                    p.person_id.clone(),
                    p.split_label(),
                    p.clips.to_string(),
                    p.with_dots.to_string(),
                    p.exercises.join(", "),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        "Who is in Each Split?".into(),
        app,
        vec!["PERSON", "SPLIT", "CLIPS", "DOTS", "EXERCISES"],
        rows,
        sel,
        vec![
            Constraint::Length(14),
            Constraint::Length(16),
            Constraint::Length(6),
            Constraint::Length(5),
            Constraint::Min(10),
        ],
    );

    let mut lines = Vec::new();
    if let Some(p) = people.get(sel) {
        lines.push(kv_line("Person", &p.person_id, t));
        lines.push(kv_line("Split(s)", &p.split_label(), t));
        lines.push(kv_line(
            "Clips / dots",
            &format!("{} clips · {} with dots", p.clips, p.with_dots),
            t,
        ));
        lines.push(kv_line("Exercises", &p.exercises.join(", "), t));
        lines.push(Line::from(""));
        if p.leak {
            lines.push(Line::from(Span::styled("LEAKAGE WARNING: This person_id appears in multiple splits. A model can memorize this person's body shape and cheat!", Style::default().fg(t.alert()).add_modifier(Modifier::BOLD))));
        } else {
            lines.push(Line::from(Span::styled(
                "Person is cleanly isolated to a single split.",
                Style::default().fg(t.pass()),
            )));
        }
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Clips of this person:",
            Style::default().fg(t.accent_ink()),
        )));
        for v in app
            .videos
            .iter()
            .filter(|v| v.get("person_id").and_then(Value::as_str) == Some(p.person_id.as_str()))
            .take(6)
        {
            lines.push(Line::from(Span::styled(
                format!(
                    "  {}  ({}, {})",
                    field_s(v, "video_id"),
                    field_s(v, "exercise_id"),
                    field_s(v, "split")
                ),
                Style::default().fg(t.ink_secondary()),
            )));
        }
    } else {
        lines.push(Line::from(Span::styled(
            "No people yet — import videos in Step 2 first.",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Person Isolation Details", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_step5_reps(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);
    let reps = app.filtered_reps();
    let with_dots = app
        .videos
        .iter()
        .filter(|v| v.get("dot_table_path").and_then(Value::as_str).is_some())
        .count();
    let proposed_vids = app
        .videos
        .iter()
        .filter(|v| v.get("reps_proposed").and_then(Value::as_bool) == Some(true))
        .count();
    let leases = app.active_lease_map();

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(format!(" Rep cards: {}   ", reps.len()), Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD)),
            Span::styled(format!("Clips with dots: {with_dots}   Clips processed (reps_proposed): {proposed_vids}   "), Style::default().fg(t.ink_primary())),
            Span::styled(format!("Filters: split={} · ex={}", app.step5_split_filter.as_deref().unwrap_or("all"), app.step5_ex_filter.as_deref().unwrap_or("all")), Style::default().fg(t.ink_secondary())),
        ])).block(panel_block("Rep Evidence Coverage", app, false)),
        vchunks[0],
    );

    let cols = split_main_detail(vchunks[1]);
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = reps
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let rid = r.get("rep_id").and_then(Value::as_str).unwrap_or("");
            let lbl_status = app
                .labels
                .iter()
                .find(|l| l.get("rep_id").and_then(Value::as_str) == Some(rid))
                .and_then(|l| l.get("status").and_then(Value::as_str))
                .map(str::to_string)
                .unwrap_or_else(|| {
                    if leases.contains_key(rid) {
                        "reviewing".into()
                    } else {
                        "unlabeled".into()
                    }
                });
            let s_ms = r
                .pointer("/rep/start_ms")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let e_ms = r
                .pointer("/rep/end_ms")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let dur = format!("{:.1}s", e_ms.saturating_sub(s_ms) as f64 / 1000.0);
            let code_yes = r
                .get("code_faults_yes")
                .and_then(Value::as_array)
                .map(|a| a.len().to_string())
                .unwrap_or_else(|| "-".into());
            let col = if lbl_status == "disputed" {
                t.caution()
            } else {
                t.ink_primary()
            };
            let seg_kind = r
                .get("segment_kind")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| app.segmentation_mode_for(&field_s(r, "exercise_id")))
                .unwrap_or_else(|| "-".into());
            (
                vec![
                    rid.to_string(),
                    field_s(r, "exercise_id"),
                    seg_kind,
                    field_s(r, "split"),
                    dur,
                    code_yes,
                    lbl_status,
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        "Rep Task Cards".into(),
        app,
        vec![
            "REP ID", "EXERCISE", "SEG", "SPLIT", "DUR", "C-FAULT", "LABEL",
        ],
        rows,
        sel,
        vec![
            Constraint::Min(20),
            Constraint::Length(11),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Length(10),
        ],
    );

    let mut lines = Vec::new();
    if let Some(r) = reps.get(sel) {
        lines.push(kv_line("Rep ID", &field_s(r, "rep_id"), t));
        lines.push(kv_line("Video", &field_s(r, "video_id"), t));
        let ex_id = field_s(r, "exercise_id");
        let seg_kind = r
            .get("segment_kind")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| app.segmentation_mode_for(&ex_id))
            .unwrap_or_else(|| "-".into());
        lines.push(kv_line("Exercise", &ex_id, t));
        lines.push(kv_line("Seg kind", &seg_kind, t));
        if let Some(mode) = app.segmentation_mode_for(&ex_id) {
            lines.push(kv_line("Profile mode", &mode, t));
        }
        lines.push(kv_line("Split", &field_s(r, "split"), t));
        lines.push(kv_line("Rubric ver", &field_s(r, "rubric_version"), t));
        let cf: Vec<&str> = r
            .get("code_faults_yes")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let cf_str = if cf.is_empty() {
            "none triggered".to_string()
        } else {
            cf.join(", ")
        };
        lines.push(kv_line("Code faults", &cf_str, t));
        if let Some(files) = r.get("files").and_then(Value::as_object) {
            lines.push(kv_line(
                "Card files",
                &format!(
                    "ref={} clip={}",
                    if files.get("reference").is_some_and(|v| !v.is_null()) {
                        "yes"
                    } else {
                        "no"
                    },
                    if files.get("clip").is_some_and(|v| !v.is_null()) {
                        "yes"
                    } else {
                        "no"
                    }
                ),
                t,
            ));
        }
    } else {
        lines.push(Line::from(Span::styled(
            "No rep cards yet. Press 'p' to generate evidence cards from extracted dot tables.",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    lines.push(Line::from(""));
    for l in [
        "Actions:",
        "  p / P     Propose cards (all / this clip)",
        "  Enter / i Inspect card (no lease)",
        "  d         Download card PNG/JSON file",
        "  v         Open this rep in Step 6 Labels",
        "  f / F     Split / exercise filter",
    ] {
        lines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Rep Card Details & Actions", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_step6_labels(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(6)])
        .split(area);

    // Top summary + Desktop's exact 7 filter pills on a single row.
    let top_block = panel_block("Rep Labels · Consensus Queue & Status Filters", app, true);
    let inner = top_block.inner(vchunks[0]);
    frame.render_widget(top_block, vchunks[0]);

    let s = &app.label_summary;
    let buckets = [
        "total", "pending", "leased", "proposed", "accepted", "disputed", "gold",
    ];
    let mut bucket_spans: Vec<Span> = vec![Span::raw(" ")];
    for k in buckets {
        let val = s.get(k).and_then(Value::as_u64).unwrap_or(0);
        let col = if k == "disputed" && val > 0 {
            t.caution()
        } else if matches!(k, "accepted" | "gold") && val > 0 {
            t.pass()
        } else {
            t.ink_primary()
        };
        bucket_spans.push(Span::styled(
            format!(" {k}: "),
            Style::default().fg(t.ink_secondary()),
        ));
        bucket_spans.push(Span::styled(
            format!("{val}"),
            Style::default().fg(col).add_modifier(Modifier::BOLD),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(bucket_spans)),
        Rect {
            x: inner.x,
            y: inner.y,
            width: inner.width,
            height: 1,
        },
    );

    let pills = app.label_filter_pills();
    let mut pill_spans: Vec<Span> = vec![Span::raw(" ")];
    for (_, label, count, active) in &pills {
        let st = if *active {
            Style::default()
                .bg(t.accent_primary())
                .fg(t.ink_on_accent())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().bg(t.bg_well()).fg(t.ink_secondary())
        };
        pill_spans.push(Span::styled(format!(" {label} {count} "), st));
        pill_spans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
    }
    let ex_txt = app.label_ex_filter.as_deref().unwrap_or("all");
    pill_spans.push(Span::styled(
        format!(" f/F status · e ex={ex_txt}"),
        Style::default().fg(t.ink_secondary()),
    ));
    frame.render_widget(
        Paragraph::new(Line::from(pill_spans)),
        Rect {
            x: inner.x,
            y: inner.y + 1,
            width: inner.width,
            height: 1,
        },
    );

    let cols = split_main_detail(vchunks[1]);
    let items = app.filtered_label_items();
    let sel = app.current_sel();

    let rows: Vec<(Vec<String>, Style)> = items
        .iter()
        .enumerate()
        .map(|(i, it)| {
            let st_disp = if it.status == "pending" && it.leased {
                "reviewing"
            } else {
                &it.status
            };
            let col = match st_disp {
                "disputed" => t.alert(),
                "proposed" | "reviewing" => t.caution(),
                "accepted" | "gold" => t.pass(),
                _ => t.ink_primary(),
            };
            let ident = it
                .rep_id
                .clone()
                .unwrap_or_else(|| it.label_id.clone().unwrap_or_else(|| it.key.clone()));
            let seg = it.segment_kind.clone().unwrap_or_else(|| "-".into());
            (
                vec![
                    ident,
                    it.exercise_id.clone(),
                    seg,
                    it.split.clone(),
                    st_disp.to_string(),
                    it.quality.clone(),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();

    render_table(
        frame,
        cols[0],
        "Rep Label Browser".into(),
        app,
        vec![
            "REP / LABEL",
            "EXERCISE",
            "SEG",
            "SPLIT",
            "STATUS",
            "QUALITY",
        ],
        rows,
        sel,
        vec![
            Constraint::Min(20),
            Constraint::Length(11),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(11),
            Constraint::Length(11),
        ],
    );

    let mut lines: Vec<Line> = Vec::new();
    if let Some(it) = items.get(sel) {
        lines.push(kv_line("Status", &it.status, t));
        lines.push(kv_line("Quality", &it.quality, t));
        lines.push(kv_line("Rep ID", it.rep_id.as_deref().unwrap_or("-"), t));
        lines.push(kv_line(
            "Label ID",
            it.label_id.as_deref().unwrap_or("-"),
            t,
        ));
        lines.push(kv_line("Video", &it.video_id, t));
        lines.push(kv_line(
            "Seg kind",
            it.segment_kind.as_deref().unwrap_or("-"),
            t,
        ));
        if let Some(mode) = app.segmentation_mode_for(&it.exercise_id) {
            lines.push(kv_line("Profile mode", &mode, t));
        }
        lines.push(kv_line(
            "Window",
            &format!("{}–{} ms", it.start_ms, it.end_ms),
            t,
        ));
        if it.leased {
            lines.push(Line::from(vec![
                Span::styled("Lease          : ", Style::default().fg(t.ink_secondary())),
                Span::styled(
                    format!(
                        "active (model {}) — x releases",
                        it.lease_model.as_deref().unwrap_or("?")
                    ),
                    Style::default().fg(t.accent_bright()),
                ),
            ]));
        }
        if let Some(lbl) = it.label.as_ref() {
            lines.push(kv_line("Source", &field_s(lbl, "source"), t));
            lines.push(kv_line("Votes", &field_s(lbl, "submission_count"), t));
            let notes = field_s(lbl, "notes");
            if notes != "-" {
                lines.push(kv_line("Notes", &notes, t));
            }
            if let Some(fv) = lbl
                .get("fault_verdicts")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
            {
                lines.push(Line::from(Span::styled(
                    "Fault verdicts:",
                    Style::default().fg(t.accent_ink()),
                )));
                for v in fv.iter().take(6) {
                    let verd = v.get("verdict").and_then(Value::as_str).unwrap_or("?");
                    let c = match verd {
                        "yes" => t.caution(),
                        "no" => t.pass(),
                        _ => t.ink_secondary(),
                    };
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!(
                                "  {}: ",
                                v.get("fault_id").and_then(Value::as_str).unwrap_or("-")
                            ),
                            Style::default().fg(t.ink_primary()),
                        ),
                        Span::styled(
                            verd.to_string(),
                            Style::default().fg(c).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
            }
        }
    } else {
        lines.push(Line::from(Span::styled("No items match this filter. Press n to lease next card from the queue, or f to switch to All.", Style::default().fg(t.ink_secondary()))));
    }
    lines.push(Line::from(""));
    for l in [
        "Keys (all map to CLI):",
        "  Enter Review / Resolve verdict",
        "  n Lease next & open fault form",
        "  m Mark Clip (manual ms range)",
        "  i Inspect card   x Release lease",
        "  b Batch auto-labeler   G Gold",
        "  c Calibrate   C Report   v Rubric",
        "  t Toggle fault auto-label   d Del",
    ] {
        lines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block(
                "Label Detail, Fault Verdicts & Shortcuts",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn step7_score_of(r: &Value) -> f64 {
    r.get("phase_accuracy")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        + r.get("quality_f1").and_then(Value::as_f64).unwrap_or(0.0)
        + r.get("fault_f1").and_then(Value::as_f64).unwrap_or(0.0)
}

fn draw_step7_train(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let wide = area.width >= 104;
    let panes = if wide {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(38), Constraint::Percentage(62)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
            .split(area)
    };

    // ---------------- Left dock: Train control / live module + readiness gates + data delta ----------------
    let gates = app.step7_gates();
    let gates_ready = gates.iter().filter(|g| g.ok).count();
    let has_live = app.live_train_info().is_some();
    let acc_status = app
        .health
        .get("accelerator")
        .or_else(|| {
            app.health
                .get("environment")
                .and_then(|e| e.get("accelerator"))
        })
        .filter(|a| a.is_object())
        .map(|a| {
            let state = a
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("none")
                .to_string();
            let label = a
                .get("label")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("CPU only")
                .to_string();
            (state, label)
        });
    let acc_lines = match &acc_status {
        Some((state, _)) if state != "usable" => 2,
        Some(_) => 1,
        None => 0,
    };

    let dock = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(if has_live { 13 } else { 7 + acc_lines }),
            Constraint::Length(if gates_ready < 4 { 8 } else { 4 }),
            Constraint::Min(5),
        ])
        .split(panes[0]);

    if let Some(info) = app.live_train_info() {
        let block = panel_block(
            &format!(
                "Live Training · {} ({:.0}%)",
                info.run_label,
                info.progress * 100.0
            ),
            app,
            true,
        );
        let inner = block.inner(dock[0]);
        frame.render_widget(block, dock[0]);
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(4),
                Constraint::Length(1),
                Constraint::Min(1),
            ])
            .split(inner);
        frame.render_widget(
            Gauge::default()
                .gauge_style(Style::default().fg(t.accent_bright()).bg(t.bg_well()))
                .ratio(info.progress)
                .label(format!("{:.0}%", info.progress * 100.0)),
            rows[0],
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("Evaluations logged: {} / 10", info.done_evals),
                Style::default().fg(t.accent_ink()),
            ))),
            rows[1],
        );
        let stage_labels = [
            "Lock test & verify 0 leakage",
            "Benchmark TCN, JEPA, MAE & rules",
            "Export & verify ONNX bundle",
            "Compare score & promote check",
        ];
        let stage_lines: Vec<Line> = stage_labels
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let (mark, col) = if i < info.stage_idx {
                    ("[✓]", t.pass())
                } else if i == info.stage_idx {
                    ("[*]", t.accent_bright())
                } else {
                    ("[ ]", t.ink_secondary())
                };
                Line::from(vec![
                    Span::styled(format!(" {mark} "), Style::default().fg(col)),
                    Span::styled((*s).to_string(), Style::default().fg(col)),
                ])
            })
            .collect();
        frame.render_widget(Paragraph::new(stage_lines), rows[2]);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("{} (press c cancel)", info.job_id),
                Style::default().fg(t.ink_secondary()),
            ))),
            rows[3],
        );
        let tail: Vec<Line> = info
            .log_tail
            .iter()
            .map(|l| {
                Line::from(Span::styled(
                    l.clone(),
                    Style::default().fg(t.ink_primary()),
                ))
            })
            .collect();
        frame.render_widget(Paragraph::new(tail).wrap(Wrap { trim: false }), rows[4]);
    } else {
        let live_run = app
            .runs
            .iter()
            .find(|r| {
                app.active_run_id.as_deref()
                    == Some(r.get("run_id").and_then(Value::as_str).unwrap_or(""))
            })
            .or_else(|| app.runs.first());
        let rule_note = if let Some(lr) = live_run {
            let score = lr
                .pointer("/metrics/combined_score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            format!(
                "Score to beat: ≥ {score:.3} (live {})",
                field_s(lr, "run_id")
            )
        } else {
            "First run sets the initial champion in Testing.".to_string()
        };
        let epochs = app.settings_value_at("default_train_epochs");
        let next_num = app
            .pipeline_run()
            .get("current_number")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let train_label = if app.runs.is_empty() {
            "Train & Benchmark".to_string()
        } else {
            format!("Train Run {next_num}")
        };
        let mut lines = vec![
            Line::from(Span::styled(
                format!("{train_label}   (epochs={epochs})"),
                Style::default()
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "Press t to open Train options & start",
                Style::default().fg(t.accent_bright()),
            )),
            Line::from(Span::styled(
                rule_note,
                Style::default().fg(if gates_ready == 4 {
                    t.ink_secondary()
                } else {
                    t.caution()
                }),
            )),
            Line::from(Span::styled(
                if gates_ready == 4 {
                    "Gates 4/4 ready — Rust pre-flight checks still run on start."
                } else {
                    "Blocked by readiness gates below (server also enforces)."
                },
                Style::default().fg(t.ink_secondary()),
            )),
        ];
        if let Some((state, label)) = &acc_status {
            let col = match state.as_str() {
                "usable" => t.pass(),
                "detected_not_usable" => t.caution(),
                _ => t.ink_primary(),
            };
            lines.push(Line::from(vec![
                Span::styled("Accelerator: ", Style::default().fg(t.ink_secondary())),
                Span::styled(label.clone(), Style::default().fg(col)),
            ]));
            if state != "usable" {
                lines.push(Line::from(Span::styled(
                    "auto warns & runs on CPU; fix in Settings (E) or Try Again action",
                    Style::default().fg(t.caution()),
                )));
            }
        }
        frame.render_widget(
            Paragraph::new(lines)
                .block(panel_block("Training Controls", app, false))
                .wrap(Wrap { trim: true }),
            dock[0],
        );
    }

    // Readiness gates (collapsible summary behavior like Desktop <details>: compact when 4/4 ready, detailed when failing).
    {
        let h = dock[1].height;
        let block = panel_block(
            &format!("Readiness Gates · {gates_ready}/4 ready"),
            app,
            false,
        );
        let inner = block.inner(dock[1]);
        frame.render_widget(block, dock[1]);
        if h >= 3 {
            if gates_ready == 4 {
                let gl = vec![
                    Line::from(Span::styled(
                        "✓ All 4 readiness gates pass (dots, train/test labels, Python env).",
                        Style::default().fg(t.pass()),
                    )),
                    Line::from(Span::styled(
                        "Checked in Rust on start — same rules as CLI & MCP.",
                        Style::default().fg(t.ink_secondary()),
                    )),
                ];
                frame.render_widget(Paragraph::new(gl).wrap(Wrap { trim: true }), inner);
            } else {
                let with_dots_n = app
                    .videos
                    .iter()
                    .filter(|v| {
                        v.get("dot_table_path")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                    })
                    .count();
                let lc = app.pipeline.get("label_counts").unwrap_or(&Value::Null);
                let tr_l = lc
                    .get("accepted_train")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let te_l = lc.get("accepted_test").and_then(Value::as_u64).unwrap_or(0);
                let short_subs = [
                    format!("{with_dots_n}/{} clips have dots", app.videos.len()),
                    format!("{tr_l} usable train labels"),
                    format!("{te_l} usable test labels"),
                    if gates.get(3).is_some_and(|g| g.ok) {
                        "PyTorch + motions_py ready".into()
                    } else {
                        "missing — press E".into()
                    },
                ];
                let gate_short_titles = ["Body dots", "Train labels", "Test labels", "Python env"];
                let max_gates = (inner.height as usize).saturating_sub(1).min(4);
                let mut y = inner.y;
                for i in 0..max_gates {
                    let g = &gates[i];
                    let col = if g.ok { t.pass() } else { t.caution() };
                    let mark = if g.ok { "✓" } else { "!" };
                    let line = Line::from(vec![
                        Span::styled(
                            format!("{mark} {}: ", gate_short_titles[i]),
                            Style::default().fg(col),
                        ),
                        Span::styled(short_subs[i].clone(), Style::default().fg(t.ink_primary())),
                    ]);
                    frame.render_widget(
                        Paragraph::new(line),
                        Rect {
                            x: inner.x,
                            y,
                            width: inner.width,
                            height: 1,
                        },
                    );
                    y += 1;
                }
                if let Some(first_fail) = gates.iter().find(|g| !g.ok)
                    && y < inner.bottom()
                {
                    frame.render_widget(
                        Paragraph::new(Line::from(Span::styled(
                            format!("Fix: {}", first_fail.fix_hint),
                            Style::default().fg(t.accent_ink()),
                        ))),
                        Rect {
                            x: inner.x,
                            y,
                            width: inner.width,
                            height: 1,
                        },
                    );
                }
            }
        }
    }

    // Labels by exercise + data delta vs live champion.
    {
        let block = panel_block("Labels by Exercise & Data Delta", app, false);
        let inner = block.inner(dock[2]);
        frame.render_widget(block, dock[2]);
        let mut lines: Vec<Line> = Vec::new();
        let by_ex = app.pipeline.get("by_exercise").and_then(Value::as_object);
        if let Some(map) = by_ex.filter(|m| !m.is_empty()) {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by_key(|(_, cells)| {
                let tr = cells
                    .get("train")
                    .and_then(|c| c.get("accepted"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                -(tr as i64)
            });
            lines.push(Line::from(Span::styled(
                " Exercise           TrainUsable  TestUsable  Clips",
                Style::default().fg(t.ink_secondary()),
            )));
            for (ex, cells) in entries.iter().take(6) {
                let c = |sp: &str, f: &str| {
                    cells
                        .get(sp)
                        .and_then(|x| x.get(f))
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                };
                let tr_l = c("train", "accepted") + c("train", "gold");
                let te_l = c("test", "accepted") + c("test", "gold");
                let clips = c("train", "videos") + c("val", "videos") + c("test", "videos");
                let warn = clips > 0 && tr_l == 0;
                lines.push(Line::from(Span::styled(
                    format!(
                        " {ex:<18} {tr_l:>11}  {te_l:>10}  {clips:>5}{}",
                        if warn { " !" } else { "" }
                    ),
                    Style::default().fg(if warn { t.caution() } else { t.ink_primary() }),
                )));
            }
        } else {
            lines.push(Line::from(Span::styled(
                "Import clips to see per-exercise label coverage.",
                Style::default().fg(t.ink_secondary()),
            )));
        }
        if let Some(live) = app
            .runs
            .iter()
            .find(|r| {
                app.active_run_id.as_deref()
                    == Some(r.get("run_id").and_then(Value::as_str).unwrap_or(""))
            })
            .or_else(|| app.runs.first())
        {
            let lc = app.pipeline.get("label_counts").unwrap_or(&Value::Null);
            let cur_train = lc
                .get("accepted_train")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let old_labels = live.get("labels_used").and_then(Value::as_u64).unwrap_or(0);
            let old_vids = live
                .get("videos_total")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                format!(
                    "Since {}: labels {} → {cur_train} · clips {} → {}",
                    field_s(live, "run_id"),
                    old_labels,
                    old_vids,
                    app.videos.len()
                ),
                Style::default().fg(t.ink_secondary()),
            )));
        }
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
    }

    // ---------------- Right stage: Benchmark + Run History ----------------
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(11)])
        .split(panes[1]);

    let (bench_rows, bench_selected, source_label, loading) = app.step7_benchmark_view();
    let live_model = app
        .runs
        .iter()
        .find(|r| {
            app.active_run_id.as_deref()
                == Some(r.get("run_id").and_then(Value::as_str).unwrap_or(""))
        })
        .and_then(|r| r.get("selected_model").and_then(Value::as_str))
        .map(str::to_string);

    {
        let block = panel_block(&format!("Benchmark · {source_label}"), app, false);
        let inner = block.inner(right[0]);
        frame.render_widget(block, right[0]);
        if inner.height < 3 {
            return;
        }
        // Budget switcher pills (100% / 50% / 25% / All).
        let mut bspans: Vec<Span> = vec![Span::styled(
            " Labels ",
            Style::default().fg(t.ink_secondary()),
        )];
        for (key, label) in [
            ("1", "100%"),
            ("0.5", "50%"),
            ("0.25", "25%"),
            ("all", "All"),
        ] {
            let active = app.step7_budget == key;
            let st = if active {
                Style::default()
                    .bg(t.accent_primary())
                    .fg(t.ink_on_accent())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().bg(t.bg_well()).fg(t.ink_secondary())
            };
            bspans.push(Span::styled(format!(" {label} "), st));
            bspans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
        }
        bspans.push(Span::styled(
            " b budget · s report · m guide",
            Style::default().fg(t.ink_secondary()),
        ));
        frame.render_widget(
            Paragraph::new(Line::from(bspans)),
            Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: 1,
            },
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " Score = Phase + Quality F1 + Fault F1 (0–3.00) · MAE not in score",
                Style::default().fg(t.ink_secondary()),
            ))),
            Rect {
                x: inner.x,
                y: inner.y + 1,
                width: inner.width,
                height: 1,
            },
        );

        let body_area = Rect {
            x: inner.x,
            y: inner.y + 2,
            width: inner.width,
            height: inner.height.saturating_sub(2),
        };
        let mut lines: Vec<Line> = Vec::new();

        if loading {
            lines.push(Line::from(Span::styled(
                "Loading run benchmark report…",
                Style::default().fg(t.accent_ink()),
            )));
        } else if bench_rows.is_empty() {
            for s in [
                "No benchmark rows in this report yet. Press 't' to train & compare the 4 contenders.",
                "• Angle Rules — fixed joint thresholds (0 labels, baseline reference, never exported).",
                "• Supervised TCN — small temporal conv net trained on labeled dot windows.",
                "• JEPA (SIGReg) & MAE — self-supervised encoders; ship only if they beat baselines.",
            ] {
                lines.push(Line::from(Span::styled(
                    s.to_string(),
                    Style::default().fg(t.ink_secondary()),
                )));
            }
        } else {
            let ref_row = bench_rows
                .iter()
                .find(|r| {
                    r.get("model").and_then(Value::as_str) == Some("baseline_1_rust_angle_rules")
                        || r.get("label_budget").and_then(Value::as_f64) == Some(0.0)
                })
                .cloned();
            let top_learned_at_1 = {
                let mut l1: Vec<&Value> = bench_rows
                    .iter()
                    .filter(|r| {
                        (r.get("label_budget").and_then(Value::as_f64).unwrap_or(0.0) - 1.0).abs()
                            < 1e-6
                            && r.get("model").and_then(Value::as_str)
                                != Some("baseline_1_rust_angle_rules")
                    })
                    .collect();
                l1.sort_by(|a, b| {
                    step7_score_of(b)
                        .partial_cmp(&step7_score_of(a))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                l1.first()
                    .and_then(|r| r.get("model").and_then(Value::as_str))
                    .map(str::to_string)
            };

            let budgets: Vec<(f64, String)> = if app.step7_budget == "all" {
                vec![
                    (
                        1.0,
                        "100% labels — decides which learned model ships".into(),
                    ),
                    (0.5, "50% labels — efficiency check".into()),
                    (0.25, "25% labels — efficiency check".into()),
                ]
            } else {
                let bnum = app.step7_budget.parse::<f64>().unwrap_or(1.0);
                vec![(bnum, String::new())]
            };

            for (bnum, group_label) in budgets {
                if !group_label.is_empty() {
                    lines.push(Line::from(Span::styled(
                        group_label,
                        Style::default()
                            .fg(t.accent_ink())
                            .add_modifier(Modifier::BOLD),
                    )));
                }
                let mut learned: Vec<Value> = bench_rows
                    .iter()
                    .filter(|r| {
                        (r.get("label_budget").and_then(Value::as_f64).unwrap_or(0.0) - bnum).abs()
                            < 1e-6
                            && r.get("model").and_then(Value::as_str)
                                != Some("baseline_1_rust_angle_rules")
                    })
                    .cloned()
                    .collect();
                learned.sort_by(|a, b| {
                    step7_score_of(b)
                        .partial_cmp(&step7_score_of(a))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                for (idx, r) in learned.iter().enumerate() {
                    let model = r.get("model").and_then(Value::as_str).unwrap_or("?");
                    let score = step7_score_of(r);
                    let is_sel = (bnum - 1.0).abs() < 1e-6
                        && if let Some(bs) = bench_selected.as_deref() {
                            model == bs
                        } else {
                            Some(model) == top_learned_at_1.as_deref()
                        };
                    let is_live_model =
                        (bnum - 1.0).abs() < 1e-6 && live_model.as_deref() == Some(model);
                    let mut badges = String::new();
                    if is_sel {
                        badges.push_str(" [Selected]");
                    }
                    if is_live_model {
                        badges.push_str(" [Live]");
                    }
                    let name_col = if is_sel {
                        t.accent_ink()
                    } else {
                        t.ink_primary()
                    };
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!(" #{:<2} ", idx + 1),
                            Style::default().fg(t.ink_secondary()),
                        ),
                        Span::styled(
                            format!("{}{badges}", model_display_name(model)),
                            Style::default().fg(name_col).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("   {score:.3}"),
                            Style::default().fg(name_col).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                    let phase = r
                        .get("phase_accuracy")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                        * 100.0;
                    let qual = r.get("quality_f1").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
                    let fault = r.get("fault_f1").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
                    let mae = r
                        .get("rep_count_mae")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("    {} ", meter_bar(score / 3.0, 14)),
                            Style::default().fg(if is_sel {
                                t.accent_bright()
                            } else {
                                t.border_strong()
                            }),
                        ),
                        Span::styled(
                            format!(" Ph {phase:.0}%  Q {qual:.0}%  F {fault:.0}%  MAE {mae:.2}"),
                            Style::default().fg(t.ink_secondary()),
                        ),
                    ]));
                }
                if let Some(rf) = ref_row.as_ref() {
                    let score = step7_score_of(rf);
                    let mae = rf
                        .get("rep_count_mae")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    lines.push(Line::from(vec![
                        Span::styled(" —  ", Style::default().fg(t.ink_secondary())),
                        Span::styled(
                            format!("Angle Rules [Baseline · rules] {score:.3}  MAE {mae:.2}"),
                            Style::default().fg(t.ink_secondary()),
                        ),
                    ]));
                }
            }

            // Desktop label-efficiency strip at 100% view.
            if app.step7_budget == "1" {
                let find_b = |m: &str| {
                    bench_rows.iter().find(|r| {
                        r.get("model").and_then(Value::as_str) == Some(m)
                            && (r.get("label_budget").and_then(Value::as_f64).unwrap_or(0.0) - 0.5)
                                .abs()
                                < 1e-6
                    })
                };
                if let (Some(tr), Some(mr)) = (
                    find_b("baseline_2_supervised_tcn"),
                    find_b("candidate_3b_mae"),
                ) {
                    let ts = step7_score_of(tr);
                    let ms = step7_score_of(mr);
                    let txt = if ms >= ts {
                        format!(
                            "Label efficiency: at 50% labels MAE ({ms:.3}) leads TCN ({ts:.3}) — press b → 50% to compare."
                        )
                    } else {
                        format!(
                            "Label efficiency: at 50% labels TCN ({ts:.3}) leads MAE ({ms:.3}) — press b → 50% to compare."
                        )
                    };
                    lines.push(Line::from(Span::styled(
                        txt,
                        Style::default().fg(t.accent_ink()),
                    )));
                }
            }
        }
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), body_area);
    }

    // Run History with chronological delta & pinned live run (selected_model fixed!).
    {
        let runs = app.display_runs();
        let sel = app.current_sel();
        // Compute chronological previous-score delta.
        let mut asc: Vec<Value> = runs.clone();
        asc.sort_by_key(|r| r.get("created_at_ms").and_then(Value::as_u64).unwrap_or(0));
        let mut prev_scores: std::collections::BTreeMap<String, Option<f64>> =
            std::collections::BTreeMap::new();
        for (i, r) in asc.iter().enumerate() {
            let rid = r
                .get("run_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let prev = if i == 0 {
                None
            } else {
                asc[i - 1]
                    .pointer("/metrics/combined_score")
                    .and_then(Value::as_f64)
            };
            prev_scores.insert(rid, prev);
        }

        let rows: Vec<(Vec<String>, Style)> = runs
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let rid = field_s(r, "run_id");
                let is_live = app.active_run_id.as_deref() == Some(rid.as_str())
                    || r.get("status").and_then(Value::as_str) == Some("promoted");
                let score = r.pointer("/metrics/combined_score").and_then(Value::as_f64);
                let delta = match (score, prev_scores.get(&rid).copied().flatten()) {
                    (Some(s), Some(p)) => format!("{:+.3}", s - p),
                    _ => "—".into(),
                };
                let status = if is_live {
                    "● Live".into()
                } else {
                    field_s(r, "status")
                };
                let device = r
                    .get("device")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("-")
                    .to_string();
                let line_id = r
                    .get("line_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("line_0001")
                    .to_string();
                let strategy = r
                    .get("strategy")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("from_scratch")
                    .to_string();
                // Small lineage badge: parent count for continue/combine runs.
                let parent_count = r
                    .get("parent_run_ids")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                let strategy_badge = if parent_count > 0 {
                    format!("{strategy}·{parent_count}p")
                } else {
                    strategy
                };
                (
                    vec![
                        rid,
                        model_display_name(
                            r.get("selected_model")
                                .and_then(Value::as_str)
                                .unwrap_or("-"),
                        ),
                        score
                            .map(|s| format!("{s:.3}"))
                            .unwrap_or_else(|| "-".into()),
                        device,
                        delta,
                        line_id,
                        strategy_badge,
                        status,
                    ],
                    if i == sel {
                        Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                    } else if is_live {
                        Style::default().fg(t.pass())
                    } else {
                        Style::default().fg(t.ink_primary())
                    },
                )
            })
            .collect();
        render_table(
            frame,
            right[1],
            format!(
                "Run History · {} saved (Enter details · P Promote · d Delete)",
                runs.len()
            ),
            app,
            vec![
                "RUN ID",
                "WINNER MODEL",
                "SCORE",
                "DEVICE",
                "DELTA",
                "LINE",
                "STRATEGY",
                "STATUS",
            ],
            rows,
            sel,
            vec![
                Constraint::Length(10),
                Constraint::Min(8),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(12),
            ],
        );
    }
}

fn draw_step8_bundle(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(6)])
        .split(area);
    let bundle_loaded = app
        .health
        .get("bundle_loaded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let binfo = app.health.get("bundle_info").unwrap_or(&Value::Null);
    let bundle_dir = app.settings_value_at("bundle_dir");

    let mut status_spans = vec![
        Span::styled(" Live Bundle: ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            if bundle_loaded {
                "Loaded & Ready for Testing"
            } else {
                "Not Loaded"
            },
            Style::default()
                .fg(if bundle_loaded { t.pass() } else { t.caution() })
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some(aid) = app.active_run_id.as_deref() {
        status_spans.push(Span::styled(
            format!("   ·   Active run: {aid}"),
            Style::default().fg(t.accent_ink()),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(status_spans)).block(panel_block(
            "Active Champion Bundle (used by Testing)",
            app,
            false,
        )),
        vchunks[0],
    );
    // Render bundle_info details into rows 2..4 of that block's inner area by overlaying inside a slightly larger block:
    let inner0 =
        panel_block("Active Champion Bundle (used by Testing)", app, false).inner(vchunks[0]);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                format!("bundle_info: {}", compact_kv_summary(binfo, 4)),
                Style::default().fg(t.ink_secondary()),
            )),
            Line::from(Span::styled(
                format!("bundle_dir: {bundle_dir}   ·   Press 't' to open Testing view"),
                Style::default().fg(t.ink_secondary()),
            )),
        ]),
        Rect {
            x: inner0.x,
            y: inner0.y + 1,
            width: inner0.width,
            height: 2,
        },
    );

    let cols = split_main_detail(vchunks[1]);
    let mut vlines = Vec::new();
    if let Some(rep) = app.last_bundle_verify.as_ref() {
        vlines.push(Line::from(Span::styled(
            "Last verification report:",
            Style::default()
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD),
        )));
        vlines.push(Line::from(Span::styled(
            compact_kv_summary(rep, 5),
            Style::default().fg(t.ink_primary()),
        )));
        let pretty = serde_json::to_string_pretty(rep).unwrap_or_default();
        for l in pretty.lines().take(8) {
            vlines.push(Line::from(Span::styled(
                l.to_string(),
                Style::default().fg(t.ink_secondary()),
            )));
        }
    } else {
        vlines.push(Line::from(Span::styled(
            "Press 'v' to run bundle verify (manifest, SHA-256 checksums, ONNX smoke test).",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    vlines.push(Line::from(""));
    for l in [
        "v Verify live bundle      V Verify custom/selected folder",
        "l Load live bundle        L Load folder into server",
        "P Promote selected run to live Testing bundle",
        "b CPU latency benchmark   t Open Testing screen",
    ] {
        vlines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(vlines)
            .block(panel_block("Verification & Load Actions", app, false))
            .wrap(Wrap { trim: true }),
        cols[0],
    );

    let runs = app.display_runs();
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (
                vec![
                    field_s(r, "run_id"),
                    field_s(r, "selected_model"),
                    r.get("device")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("-")
                        .to_string(),
                    field_s(r, "bundle_dir"),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(t.ink_primary())
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[1],
        "Run Snapshots (self-contained rollback bundles)".into(),
        app,
        vec!["RUN", "MODEL", "DEVICE", "BUNDLE DIR"],
        rows,
        sel,
        vec![
            Constraint::Length(12),
            Constraint::Length(18),
            Constraint::Length(8),
            Constraint::Min(10),
        ],
    );
}

// ---------------------------------------------------------------------------
// Testing sandbox (Desktop #testing equivalent without HTML5 video)
// ---------------------------------------------------------------------------

fn draw_testing(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(6)])
        .split(area);
    let bundle_loaded = app
        .health
        .get("bundle_loaded")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut banner_lines = Vec::new();
    if !bundle_loaded {
        banner_lines.push(Line::from(vec![
            Span::styled(" Missing trained bundle: ", Style::default().fg(t.caution()).add_modifier(Modifier::BOLD)),
            Span::styled("Press b on a clip for Angle Rules baseline now, or train/load a model in Training Step 7–8.", Style::default().fg(t.ink_primary())),
        ]));
    } else {
        banner_lines.push(Line::from(vec![
            Span::styled(" Trained bundle ready: ", Style::default().fg(t.pass()).add_modifier(Modifier::BOLD)),
            Span::styled("Press Enter to evaluate selected clip with default engine (ONNX by default; never silent fallback).", Style::default().fg(t.ink_primary())),
        ]));
    }
    banner_lines.push(Line::from(Span::styled(
        " Testing clips live in testing_videos/ + testing_dots/ and never enter Training datasets, splits, labels, or runs.",
        Style::default().fg(t.ink_secondary()),
    )));
    frame.render_widget(
        Paragraph::new(banner_lines)
            .block(panel_block(
                "Testing · Human Movement Evaluation Sandbox",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        vchunks[0],
    );

    let cols = if area.width >= 104 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
            .split(vchunks[1])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(vchunks[1])
    };

    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = app
        .testing_videos
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let dur = v.get("duration_ms").and_then(Value::as_u64).unwrap_or(0) as f64 / 1000.0;
            let dots = if v.get("dot_table_path").and_then(Value::as_str).is_some() {
                "yes"
            } else {
                "no"
            };
            (
                vec![
                    field_s(v, "video_id"),
                    field_s(v, "filename"),
                    field_s(v, "exercise_id"),
                    format!("{dur:.1}s"),
                    dots.into(),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(t.ink_primary())
                },
            )
        })
        .collect();
    render_table(
        frame,
        cols[0],
        "Isolated Testing Clips".into(),
        app,
        vec!["CLIP ID", "FILE", "EXERCISE", "DUR", "DOTS"],
        rows,
        sel,
        vec![
            Constraint::Length(17),
            Constraint::Min(12),
            Constraint::Length(12),
            Constraint::Length(6),
            Constraint::Length(5),
        ],
    );

    // Right inspector: selected clip details + evaluation summary + joint feedback + not_sure reasons.
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(7), Constraint::Min(8)])
        .split(cols[1]);
    let mut clines = Vec::new();
    if let Some(v) = app.testing_videos.get(sel) {
        clines.push(kv_line("Clip", &field_s(v, "video_id"), t));
        clines.push(kv_line("File", &field_s(v, "filename"), t));
        clines.push(kv_line("Exercise", &field_s(v, "exercise_id"), t));
        let w = v.get("width").and_then(Value::as_u64).unwrap_or(0);
        let h = v.get("height").and_then(Value::as_u64).unwrap_or(0);
        clines.push(kv_line(
            "Format",
            &format!("{w}x{h} · {}", field_s(v, "duration_ms")),
            t,
        ));
        clines.push(kv_line(
            "Dots",
            if v.get("dot_table_path").and_then(Value::as_str).is_some() {
                "extracted"
            } else {
                "not extracted — press e"
            },
            t,
        ));
    } else {
        clines.push(Line::from(Span::styled(
            "No Testing clips yet — press 'a' to add a video (auto-extracts dots by default).",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(clines)
            .block(panel_block("Selected Testing Clip", app, false))
            .wrap(Wrap { trim: true }),
        right[0],
    );

    let mut elines = Vec::new();
    if let Some(ev) = app.last_testing_eval.as_ref() {
        elines.push(Line::from(Span::styled(
            format!("Evaluation Result ({})", field_s(ev, "video_id")),
            Style::default().fg(t.pass()).add_modifier(Modifier::BOLD),
        )));
        elines.push(kv_line("Engine", &field_s(ev, "engine"), t));
        elines.push(kv_line("Reps counted", &field_s(ev, "rep_count"), t));
        let avg_str = ev
            .get("avg_quality_score")
            .and_then(Value::as_f64)
            .map(|x| format!("{x:.3}"))
            .unwrap_or_else(|| "not sure (safety gate)".into());
        elines.push(kv_line("Avg score", &avg_str, t));
        let min_s = ev
            .get("min_quality_score")
            .and_then(Value::as_f64)
            .map(|x| format!("{x:.2}"))
            .unwrap_or("--".into());
        let max_s = ev
            .get("max_quality_score")
            .and_then(Value::as_f64)
            .map(|x| format!("{x:.2}"))
            .unwrap_or("--".into());
        elines.push(kv_line("Min / Max", &format!("{min_s} / {max_s}"), t));
        elines.push(kv_line("Last phase", &field_s(ev, "last_phase"), t));
        elines.push(kv_line(
            "Not-sure windows",
            &format!(
                "{} of {} evaluated windows",
                field_s(ev, "not_sure_windows"),
                field_s(ev, "evaluated_windows")
            ),
            t,
        ));
        if let Some(ns) = ev
            .get("not_sure_reason_counts")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
        {
            let reasons: Vec<String> = ns.iter().map(|(k, v)| format!("{k}={v}")).collect();
            elines.push(kv_line("Not-sure causes", &reasons.join(", "), t));
        }
        if let Some(jc) = ev
            .get("joint_feedback_counts")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
        {
            let mut joints: Vec<(&String, u64)> = jc
                .iter()
                .filter_map(|(k, v)| v.as_u64().map(|n| (k, n)))
                .collect();
            joints.sort_by_key(|(_, cnt)| std::cmp::Reverse(*cnt));
            elines.push(Line::from(Span::styled(
                "Body parts flagged (joint feedback):",
                Style::default()
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD),
            )));
            for (jname, cnt) in joints.into_iter().take(5) {
                elines.push(Line::from(Span::styled(
                    format!("  {jname}: {cnt} window(s)"),
                    Style::default().fg(t.caution()),
                )));
            }
        }
    } else {
        elines.push(Line::from(Span::styled(
            "No evaluation run yet this session.",
            Style::default().fg(t.ink_secondary()),
        )));
        elines.push(Line::from(Span::styled(
            "Select a clip with dots and press Enter (or 'b' for Angle Rules).",
            Style::default().fg(t.ink_secondary()),
        )));
    }
    elines.push(Line::from(""));
    for l in [
        "Actions:  a Add clip (+dots)   e Extract dots",
        "          Enter/x Evaluate default engine",
        "          b Try Angle Rules now   d Delete",
        "          o Open GUI for live skeleton/video",
    ] {
        elines.push(Line::from(Span::styled(
            l.to_string(),
            Style::default().fg(t.ink_secondary()),
        )));
    }
    frame.render_widget(
        Paragraph::new(elines)
            .block(panel_block(
                "Form Score, Reps & 'Not Sure' Inspector",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        right[1],
    );
}

// ---------------------------------------------------------------------------
// Settings (Desktop's 5 categories)
// ---------------------------------------------------------------------------

fn draw_settings(frame: &mut Frame, area: Rect, app: &AppState) {
    match app.settings_view {
        SettingsView::AiAgents => {
            let cols = if area.width >= 100 {
                Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
                    .split(area)
            } else {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
                    .split(area)
            };
            frame.render_widget(
                Paragraph::new(ai_agents_info_lines(app))
                    .block(panel_block(
                        "AI Agents, MCP & Local Machine Readiness",
                        app,
                        false,
                    ))
                    .wrap(Wrap { trim: true }),
                cols[0],
            );

            let rows = app.ai_agents_action_rows();
            let sel = app.current_sel();
            let table_rows: Vec<(Vec<String>, Style)> = rows
                .iter()
                .map(|r| {
                    (
                        vec![r.label.clone()],
                        Style::default().fg(app.theme.ink_primary()),
                    )
                })
                .collect();
            let (s, e) = window_range(
                rows.len(),
                sel,
                (cols[1].height as usize).saturating_sub(5).max(1),
            );
            let vchunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(3)])
                .split(cols[1]);
            render_table(
                frame,
                vchunks[0],
                format!(
                    "System Actions ({}–{})",
                    s.saturating_add(1).min(rows.len()),
                    e.min(rows.len())
                ),
                app,
                vec!["ACTION (Enter run)"],
                table_rows,
                sel,
                vec![Constraint::Min(10)],
            );
            let sub = rows.get(sel).map(|r| r.sub.as_str()).unwrap_or("");
            frame.render_widget(
                Paragraph::new(sub)
                    .block(panel_block("Selected Action Info", app, false))
                    .wrap(Wrap { trim: true }),
                vchunks[1],
            );
        }
        SettingsView::SeeingModels => draw_models_screen(
            frame,
            area,
            app,
            "Seeing Models & Local Registration (Settings)",
        ),
        SettingsView::Bundle => {
            let cols = if area.width >= 100 {
                Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
                    .split(area)
            } else {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(area)
            };
            let binfo = app.health.get("bundle_info").unwrap_or(&Value::Null);
            let loaded = app
                .health
                .get("bundle_loaded")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut lines = vec![
                kv_line(
                    "bundle_dir",
                    &app.settings_value_at("bundle_dir"),
                    tcol(app),
                ),
                kv_line(
                    "Loaded",
                    if loaded {
                        "yes — Testing uses ONNX"
                    } else {
                        "no"
                    },
                    tcol(app),
                ),
                Line::from(""),
                Line::from(Span::styled(
                    "Bundle metadata:",
                    Style::default().fg(tcol(app).accent_ink()),
                )),
                Line::from(Span::styled(
                    compact_kv_summary(binfo, 6),
                    Style::default().fg(tcol(app).ink_primary()),
                )),
            ];
            if let Some(v) = app.last_bundle_verify.as_ref() {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Last verification:",
                    Style::default().fg(tcol(app).accent_ink()),
                )));
                lines.push(Line::from(Span::styled(
                    compact_kv_summary(v, 5),
                    Style::default().fg(tcol(app).ink_primary()),
                )));
            }
            frame.render_widget(
                Paragraph::new(lines)
                    .block(panel_block(
                        "Trained Bundle Status & Verification",
                        app,
                        false,
                    ))
                    .wrap(Wrap { trim: true }),
                cols[0],
            );

            let rows = app.bundle_action_rows();
            let sel = app.current_sel();
            let table_rows: Vec<(Vec<String>, Style)> = rows
                .iter()
                .map(|r| {
                    (
                        vec![r.label.clone()],
                        Style::default().fg(app.theme.ink_primary()),
                    )
                })
                .collect();
            let sub = rows.get(sel).map(|r| r.sub.as_str()).unwrap_or("");
            let vc = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(3)])
                .split(cols[1]);
            render_table(
                frame,
                vc[0],
                "Bundle Actions".into(),
                app,
                vec!["ACTION (Enter)"],
                table_rows,
                sel,
                vec![Constraint::Min(10)],
            );
            frame.render_widget(
                Paragraph::new(sub)
                    .block(panel_block("Selected Action Info", app, false))
                    .wrap(Wrap { trim: true }),
                vc[1],
            );
        }
        SettingsView::Detection => {
            let cols = if area.width >= 100 {
                Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(34), Constraint::Percentage(66)])
                    .split(area)
            } else {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
                    .split(area)
            };
            let info = vec![
                Line::from(Span::styled(
                    "Time Window (bridge.window.*)",
                    Style::default()
                        .fg(tcol(app).accent_ink())
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    "Clock-time resampling window length, steps, sample rate & stride (gravity preserved, never rotated straight up).",
                    Style::default().fg(tcol(app).ink_secondary()),
                )),
                Line::from(""),
                Line::from(Span::styled(
                    "\"NOT SURE\" Safety Checks",
                    Style::default()
                        .fg(tcol(app).accent_ink())
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    "Deterministic Rust bridge gates that suppress scores & rep counting (Rule #7):",
                    Style::default().fg(tcol(app).ink_secondary()),
                )),
            ];
            let mut all_info = info;
            for r in [
                "low_confidence — dots below confidence threshold",
                "clipped_edge — person touches frame border",
                "person_too_small — person occupies too little of frame",
                "camera_tilted — camera roll above max tilt",
                "large_jump — sudden skeleton jump between frames",
                "insufficient_history — not enough valid frames yet",
            ] {
                all_info.push(Line::from(Span::styled(
                    format!("  • {r}"),
                    Style::default().fg(tcol(app).ink_primary()),
                )));
            }
            all_info.push(Line::from(""));
            all_info.push(Line::from(Span::styled("Enter edits a setting with Dry-Run preview option. Press r to discard local view & refresh from server.", Style::default().fg(tcol(app).ink_secondary()))));
            frame.render_widget(
                Paragraph::new(all_info)
                    .block(panel_block("Detection & Safety Guide", app, false))
                    .wrap(Wrap { trim: true }),
                cols[0],
            );

            draw_settings_kv_table(
                frame,
                cols[1],
                app,
                &app.detection_settings(),
                "Detection & Safety Settings (bridge.*)",
            );
        }
        SettingsView::Training => {
            let cols = if area.width >= 100 {
                Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(34), Constraint::Percentage(66)])
                    .split(area)
            } else {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
                    .split(area)
            };
            let info = vec![
                Line::from(Span::styled(
                    "Testing & Training Defaults",
                    Style::default()
                        .fg(tcol(app).accent_ink())
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    "Default judging engine, training epochs, person-level train/val split ratios and deterministic split seed.",
                    Style::default().fg(tcol(app).ink_secondary()),
                )),
                Line::from(""),
                Line::from(Span::styled(
                    "Agent Labeling Queue",
                    Style::default()
                        .fg(tcol(app).accent_ink())
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    "consensus_min_votes independent model votes before a label is accepted; label_lease_secs reservation window per reviewer.",
                    Style::default().fg(tcol(app).ink_secondary()),
                )),
                Line::from(""),
                Line::from(Span::styled(
                    "Advanced Person Tracker (Step 3) is folded at the bottom of the list — press z or Enter on it to expand/collapse (same as Desktop <details>).",
                    Style::default().fg(tcol(app).ink_secondary()),
                )),
            ];
            frame.render_widget(
                Paragraph::new(info)
                    .block(panel_block(
                        "Training & Labeling Defaults Guide",
                        app,
                        false,
                    ))
                    .wrap(Wrap { trim: true }),
                cols[0],
            );

            let rows_cfg = app.training_settings_rows();
            let sel = app.current_sel();
            let mut table_rows: Vec<(Vec<String>, Style)> = Vec::new();
            let mut desc_map: Vec<String> = Vec::new();
            for r in &rows_cfg {
                match r {
                    TrainingSettingRow::Setting(e) => {
                        let k = e.get("key").and_then(Value::as_str).unwrap_or("");
                        let val = app.settings_value_at(k);
                        table_rows.push((
                            vec![k.to_string(), if val.is_empty() { "—".into() } else { val }],
                            Style::default().fg(tcol(app).ink_primary()),
                        ));
                        let ty = e.get("type").and_then(Value::as_str).unwrap_or("?");
                        let d = e.get("description").and_then(Value::as_str).unwrap_or("");
                        desc_map.push(format!("{ty} · {d}"));
                    }
                    TrainingSettingRow::TrackerToggle { count, expanded } => {
                        let label = if *expanded {
                            format!(
                                "▾ Advanced Person Tracker ({count} settings — Enter/z to collapse)"
                            )
                        } else {
                            format!(
                                "▸ Advanced Person Tracker ({count} settings — Enter/z to expand)"
                            )
                        };
                        table_rows.push((
                            vec![label, String::new()],
                            Style::default().fg(tcol(app).accent_ink()),
                        ));
                        desc_map.push("Low-level Step 3 person detection & crop tracking parameters (like Desktop Advanced Person Tracker fold).".into());
                    }
                }
            }
            let sub = desc_map.get(sel).cloned().unwrap_or_default();
            let vc = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(4)])
                .split(cols[1]);
            render_table(
                frame,
                vc[0],
                "Training, Labeling & Tracker Settings".into(),
                app,
                vec!["SETTING KEY", "CURRENT VALUE"],
                table_rows,
                sel,
                vec![Constraint::Percentage(64), Constraint::Percentage(36)],
            );
            frame.render_widget(
                Paragraph::new(sub)
                    .block(panel_block("Selected Setting Help", app, false))
                    .wrap(Wrap { trim: true }),
                vc[1],
            );
        }
    }
}

fn tcol(app: &AppState) -> Theme {
    app.theme
}

fn ai_agents_info_lines(app: &AppState) -> Vec<Line<'static>> {
    let t = app.theme;
    let mut out = Vec::new();
    let meta = &app.mcp_meta;
    let cli_avail = meta
        .get("cli_available")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let def_tr = meta
        .get("default_transport")
        .and_then(Value::as_str)
        .unwrap_or("stdio");
    out.push(Line::from(vec![
        Span::styled("Transport: ", Style::default().fg(t.ink_secondary())),
        Span::styled(def_tr.to_string(), Style::default().fg(t.accent_ink())),
        Span::styled(
            format!(
                "  ·  Standalone CLI available: {}",
                if cli_avail {
                    "yes"
                } else {
                    "no (HTTP MCP only)"
                }
            ),
            Style::default().fg(t.ink_secondary()),
        ),
    ]));
    if let Some(url) = meta.get("mcp_http_url").and_then(Value::as_str) {
        out.push(kv_line("HTTP MCP", url, t));
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "AI Agents (MCP registration & health):",
        Style::default()
            .fg(t.accent_ink())
            .add_modifier(Modifier::BOLD),
    )));
    for c in &app.mcp_clients {
        let id = field_s(c, "id");
        let det = c.get("detected").and_then(Value::as_bool).unwrap_or(false);
        let inst = c.get("installed").and_then(Value::as_bool).unwrap_or(false);
        let healthy = c.get("healthy").and_then(Value::as_bool).unwrap_or(true);
        let (badge, col) = if inst && !healthy {
            ("[Needs repair]".to_string(), t.alert())
        } else if inst {
            ("[Connected]".to_string(), t.pass())
        } else if det {
            ("[Detected]".to_string(), t.caution())
        } else {
            ("[Absent]".to_string(), t.ink_secondary())
        };
        out.push(Line::from(vec![
            Span::styled(format!(" {badge:<15}"), Style::default().fg(col)),
            Span::styled(format!(" {id}"), Style::default().fg(t.ink_primary())),
        ]));
        if inst
            && !healthy
            && let Some(issue) = c.get("issue").and_then(Value::as_str)
        {
            out.push(Line::from(Span::styled(
                format!("    {issue}"),
                Style::default().fg(t.alert()),
            )));
        }
    }

    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Local Machine Readiness:",
        Style::default()
            .fg(t.accent_ink())
            .add_modifier(Modifier::BOLD),
    )));
    let env = app.health.get("environment").unwrap_or(&Value::Null);
    let ff = env
        .get("ffmpeg_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ffp = env
        .get("ffprobe_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(kv_line(
        "ffmpeg / ffprobe",
        &format!(
            "{} / {}",
            if ff { "ok" } else { "missing" },
            if ffp { "ok" } else { "missing" }
        ),
        t,
    ));
    let py_ready = env
        .get("python_training_ready")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let py_label = if py_ready {
        "ready (torch + motions_py)".to_string()
    } else {
        let missing: Vec<&str> = env
            .get("python_missing_packages")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if missing.is_empty() {
            "not set up — press E or select Set Up Python".into()
        } else {
            format!("missing: {}", missing.join(", "))
        }
    };
    out.push(kv_line("Python env", &py_label, t));
    let acc = app
        .health
        .get("accelerator")
        .or_else(|| env.get("accelerator"))
        .filter(|a| a.is_object());
    if let Some(a) = acc {
        let state = a.get("state").and_then(Value::as_str).unwrap_or("none");
        let label = a
            .get("label")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("CPU only");
        let col = match state {
            "usable" => t.pass(),
            "detected_not_usable" => t.caution(),
            _ => t.ink_primary(),
        };
        out.push(Line::from(vec![
            Span::styled(
                format!("{:<15}: ", "Accelerator"),
                Style::default().fg(t.ink_secondary()),
            ),
            Span::styled(label.to_string(), Style::default().fg(col)),
        ]));
        if state != "usable" {
            if let Some(detail) = a
                .get("detail")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                out.push(Line::from(Span::styled(
                    format!("    {detail}"),
                    Style::default().fg(t.caution()),
                )));
            }
            let mut fix_line = String::new();
            if let Some(fix) = a.get("fix").filter(|f| f.is_object())
                && fix.get("action").and_then(Value::as_str) == Some("setup_python")
            {
                let cuda = fix.get("cuda").and_then(Value::as_str).unwrap_or("cuda");
                let ch = fix
                    .get("cuda_channel")
                    .and_then(Value::as_str)
                    .unwrap_or("auto");
                let mut flags = format!("--cuda {cuda} --cuda-channel {ch}");
                if fix.get("allow_downgrade").and_then(Value::as_bool) == Some(true) {
                    flags.push_str(" --allow-downgrade");
                }
                fix_line.push_str(&format!("    Fix: press E (Set Up Python: {flags}) · "));
            } else {
                fix_line.push_str("    ");
            }
            fix_line.push_str("Try again: Check GPU / accelerator in Settings actions");
            out.push(Line::from(Span::styled(
                fix_line,
                Style::default().fg(t.accent_ink()),
            )));
        }
        if let Some(warn) = a
            .get("setup_warning")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push(Line::from(Span::styled(
                format!("    {warn}"),
                Style::default().fg(t.caution()),
            )));
        }
    } else if let Some(gpu) = env.get("gpu_name").and_then(Value::as_str) {
        out.push(kv_line(
            "GPU",
            &format!(
                "{gpu} ({})",
                if env
                    .get("gpu_available")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    "CUDA/MPS ready"
                } else {
                    "CPU mode"
                }
            ),
            t,
        ));
    }
    let path_ok = app
        .path_status
        .get("on_path")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(kv_line(
        "CLI on PATH",
        if path_ok { "yes" } else { "no" },
        t,
    ));
    let svc_inst = app
        .service_status
        .get("installed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(kv_line(
        "Login auto-start",
        if svc_inst { "enabled" } else { "off" },
        t,
    ));
    out.push(kv_line(
        "App version",
        &format!("v{}", env!("CARGO_PKG_VERSION")),
        t,
    ));
    if let Some(sv) = app.health.get("version").and_then(Value::as_str) {
        out.push(kv_line("Server version", sv, t));
    }
    if let Some(dd) = env.get("data_dir").and_then(Value::as_str) {
        out.push(kv_line("Data folder", dd, t));
    }
    let upd_ac = app
        .update_status
        .get("auto_check")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    out.push(kv_line(
        "Auto-check updates",
        if upd_ac { "on" } else { "off" },
        t,
    ));
    out
}

fn draw_settings_kv_table(
    frame: &mut Frame,
    area: Rect,
    app: &AppState,
    entries: &[Value],
    title: &str,
) {
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = entries
        .iter()
        .map(|e| {
            let k = e.get("key").and_then(Value::as_str).unwrap_or("");
            let v = app.settings_value_at(k);
            (
                vec![k.to_string(), if v.is_empty() { "—".into() } else { v }],
                Style::default().fg(app.theme.ink_primary()),
            )
        })
        .collect();
    let sub = entries
        .get(sel)
        .map(|e| {
            let ty = e.get("type").and_then(Value::as_str).unwrap_or("?");
            let d = e.get("description").and_then(Value::as_str).unwrap_or("");
            format!("{ty} · {d}")
        })
        .unwrap_or_else(|| "No schema entries loaded yet.".into());

    let vc = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(4)])
        .split(area);
    render_table(
        frame,
        vc[0],
        title.into(),
        app,
        vec!["SETTING KEY", "CURRENT VALUE"],
        rows,
        sel,
        vec![Constraint::Percentage(62), Constraint::Percentage(38)],
    );
    frame.render_widget(
        Paragraph::new(sub)
            .block(panel_block(
                "Selected Setting Help (Enter edit · Dry Run available)",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        vc[1],
    );
}

// ---------------------------------------------------------------------------
// Activity (Jobs + Agent Audit Log — Desktop Activity drawer in TUI)
// ---------------------------------------------------------------------------

fn draw_activity(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = if area.width >= 100 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(44), Constraint::Percentage(56)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(area)
    };

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(8)])
        .split(cols[0]);
    let jobs = app.filtered_jobs();
    let sel = app.current_sel();
    let rows: Vec<(Vec<String>, Style)> = jobs
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let pct = j.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
            let st = field_s(j, "status");
            let col = match st.as_str() {
                "succeeded" => t.pass(),
                "failed" => t.alert(),
                "running" | "queued" => t.accent_bright(),
                _ => t.ink_secondary(),
            };
            (
                vec![
                    field_s(j, "job_id"),
                    field_s(j, "kind"),
                    st,
                    format!("{pct:.0}%"),
                ],
                if i == sel {
                    Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
                } else {
                    Style::default().fg(col)
                },
            )
        })
        .collect();
    render_table(
        frame,
        left[0],
        format!("Background Jobs [{}]", app.jobs_filter),
        app,
        vec!["JOB ID", "KIND", "STATUS", "PCT"],
        rows,
        sel,
        vec![
            Constraint::Length(17),
            Constraint::Length(16),
            Constraint::Length(11),
            Constraint::Min(5),
        ],
    );

    let mut al: Vec<Line> = Vec::new();
    if app.agent_log.is_empty() {
        al.push(Line::from(Span::styled(
            "No audit entries yet — press v to query audit log.",
            Style::default().fg(t.ink_secondary()),
        )));
    } else {
        for e in app.agent_log.iter().take(6) {
            let summary = e.get("summary").and_then(Value::as_str).unwrap_or("");
            let actor = e.get("actor").and_then(Value::as_str).unwrap_or("");
            al.push(Line::from(Span::styled(
                format!("• {actor}: {summary}"),
                Style::default().fg(t.ink_secondary()),
            )));
        }
    }
    frame.render_widget(
        Paragraph::new(al)
            .block(panel_block(
                "Recent Agent Activity (v full log)",
                app,
                false,
            ))
            .wrap(Wrap { trim: true }),
        left[1],
    );

    // Right: selected job status + error + live log tail (tail-follow by default; PgUp scrolls history).
    let rblock = panel_block(
        "Job Details & Logs (PgUp history · PgDn/End tail · c cancel)",
        app,
        false,
    );
    let inner = rblock.inner(cols[1]);
    frame.render_widget(rblock, cols[1]);
    if inner.height < 4 {
        return;
    }
    let rrows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(inner);

    let mut header = Vec::new();
    let logs: Vec<String> = if let Some(j) = jobs.get(sel) {
        header.push(Line::from(vec![
            Span::styled(
                format!("{} ", field_s(j, "job_id")),
                Style::default()
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("· {} · {}", field_s(j, "status"), field_s(j, "kind")),
                Style::default().fg(t.ink_primary()),
            ),
        ]));
        let err = j
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        if let Some(e) = err {
            header.push(Line::from(Span::styled(
                format!("ERROR: {e}"),
                Style::default().fg(t.alert()).add_modifier(Modifier::BOLD),
            )));
        } else {
            header.push(Line::from(Span::styled(
                super::state::job_status_line(j),
                Style::default().fg(t.ink_secondary()),
            )));
        }
        j.get("logs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|l| l.as_str().unwrap_or("").to_string())
                    .collect()
            })
            .unwrap_or_default()
    } else {
        header.push(Line::from(Span::styled(
            "No background jobs match this filter.",
            Style::default().fg(t.ink_secondary()),
        )));
        header.push(Line::from(""));
        Vec::new()
    };
    frame.render_widget(Paragraph::new(header).wrap(Wrap { trim: true }), rrows[0]);

    let pct = jobs
        .get(sel)
        .and_then(|j| j.get("progress"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    frame.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(t.accent_bright()).bg(t.bg_well()))
            .ratio(pct.clamp(0.0, 1.0))
            .label(format!("{:.0}%", pct * 100.0)),
        rrows[1],
    );

    let vis_h = rrows[2].height as usize;
    let max_offset = logs.len().saturating_sub(vis_h);
    let off = (app.job_log_scroll as usize).min(max_offset);
    let end = logs.len().saturating_sub(off);
    let start = end.saturating_sub(vis_h);
    let log_lines: Vec<Line> = logs
        .get(start..end)
        .unwrap_or(&[])
        .iter()
        .map(|s| {
            Line::from(Span::styled(
                s.clone(),
                Style::default().fg(t.ink_primary()),
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(log_lines), rrows[2]);
}

// ---------------------------------------------------------------------------
// Modals
// ---------------------------------------------------------------------------

fn draw_palette_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let p = app.palette.as_ref().unwrap();
    let popup = centered_rect(82, 78, area);
    frame.render_widget(Clear, popup);
    let block = panel_block(
        "Command Palette  (type to filter · Enter select · Esc close)",
        app,
        true,
    );
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(3),
            Constraint::Length(2),
        ])
        .split(inner);

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                "> ",
                Style::default()
                    .fg(t.accent_bright())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(p.query.clone(), Style::default().fg(t.ink_primary())),
            Span::styled("_", Style::default().fg(t.accent_bright())),
            Span::styled(
                format!("   ({} matches)", p.matches.len()),
                Style::default().fg(t.ink_secondary()),
            ),
        ]))
        .block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(t.border_subtle())),
        ),
        rows[0],
    );

    let visible = rows[1].height as usize;
    let start = p.selected.saturating_sub(visible.saturating_sub(1));
    let mut items: Vec<Line> = Vec::new();
    for (i, spec) in p
        .matches
        .iter()
        .enumerate()
        .skip(start)
        .take(visible.max(1))
    {
        let selected = i == p.selected;
        let style = if selected {
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.ink_primary())
        };
        let tag: String = spec.id.group_label().chars().take(17).collect();
        items.push(
            Line::from(vec![
                Span::styled(
                    format!(" {:<18} ", tag),
                    Style::default().fg(if selected {
                        t.accent_ink()
                    } else {
                        t.ink_secondary()
                    }),
                ),
                Span::styled(spec.title.to_string(), style),
            ])
            .style(style),
        );
    }
    frame.render_widget(Paragraph::new(items), rows[1]);

    let desc = p
        .matches
        .get(p.selected)
        .map(|s| s.description)
        .unwrap_or("No matching commands. Try 'label', 'import', 'mcp', 'train', 'settings'.");
    frame.render_widget(
        Paragraph::new(desc)
            .style(Style::default().fg(t.ink_secondary()))
            .wrap(Wrap { trim: true }),
        rows[2],
    );
}

fn draw_form_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let f: &FormState = app.form.as_ref().unwrap();
    let popup = centered_rect(88, 90, area);
    frame.render_widget(Clear, popup);
    let title = f.title_override.as_deref().unwrap_or(f.spec.title);
    let block = panel_block(title, app, true);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.height < 5 {
        return;
    }

    let fixed_h: u16 = 1 + 4 + 2 + 2 + 2; // desc + min fields + hint + CLI + footer = 11
    let avail_for_note = inner.height.saturating_sub(fixed_h) as usize;
    let max_note_lines = f.note.len().min(12).min(avail_for_note);
    let note_h = if max_note_lines > 0 {
        max_note_lines as u16
    } else {
        0
    };
    let mut constraints = vec![Constraint::Length(1)];
    if note_h > 0 {
        constraints.push(Constraint::Length(note_h));
    }
    constraints.extend([
        Constraint::Min(4),
        Constraint::Length(2),
        Constraint::Length(2),
        Constraint::Length(2),
    ]);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(inner);

    frame.render_widget(
        Paragraph::new(f.spec.description)
            .style(Style::default().fg(t.ink_secondary()))
            .wrap(Wrap { trim: true }),
        rows[0],
    );

    let mut r_idx = 1;
    if note_h > 0 {
        let budget = note_h as usize;
        // Center note window on the active fault's note block when editing f{i}_ fields.
        let active_key = f
            .spec
            .fields
            .get(f.active_field)
            .map(|fl| fl.key.as_str())
            .unwrap_or("");
        let mut start = 0usize;
        if let Some(rest) = active_key.strip_prefix('f')
            && let Some(num_str) = rest.split('_').next()
            && let Ok(idx) = num_str.parse::<usize>()
        {
            let marker = format!("F{} [", idx + 1);
            if let Some(pos) = f.note.iter().position(|l| l.starts_with(&marker)) {
                start = pos.min(f.note.len().saturating_sub(budget));
            }
        } else if f.note.len() > budget {
            start = 0;
        }
        let end = (start + budget).min(f.note.len());
        let note_lines: Vec<Line> = f.note[start..end]
            .iter()
            .map(|s| Line::from(Span::styled(s.clone(), Style::default().fg(t.accent_ink()))))
            .collect();
        frame.render_widget(
            Paragraph::new(note_lines).wrap(Wrap { trim: false }),
            rows[r_idx],
        );
        r_idx += 1;
    }

    // Field list window around active field (supports long per-fault forms).
    let field_area = rows[r_idx];
    r_idx += 1;
    let vis_fields = (field_area.height as usize).max(1);
    let (fs, fe) = window_range(f.spec.fields.len(), f.active_field, vis_fields);
    let mut lines = Vec::new();
    for (i, field) in f
        .spec
        .fields
        .iter()
        .enumerate()
        .skip(fs)
        .take(fe.saturating_sub(fs).max(1))
    {
        let active = i == f.active_field;
        let val = f.values.get(&field.key).map(String::as_str).unwrap_or("");
        let display = match field.kind {
            FieldKind::Bool => {
                let on = matches!(val.to_ascii_lowercase().as_str(), "true" | "1" | "yes");
                if on {
                    "[x] true  (Space/←/→ toggle)".to_string()
                } else {
                    "[ ] false (Space/←/→ toggle)".to_string()
                }
            }
            FieldKind::Enum(_) => {
                let shown = if val.is_empty() {
                    "default / keep".to_string()
                } else {
                    val.to_string()
                };
                format!("< {shown} >  (←/→ or Space cycle)")
            }
            FieldKind::Text => {
                let max_w = (inner.width as usize).saturating_sub(32).max(10);
                if val.is_empty() && !field.placeholder.is_empty() {
                    if active {
                        "_".to_string()
                    } else {
                        format!(
                            "({})",
                            tail_chars(field.placeholder.as_str(), max_w.saturating_sub(2))
                        )
                    }
                } else if active {
                    format!("{}_", tail_chars(val, max_w.saturating_sub(1)))
                } else {
                    tail_chars(val, max_w)
                }
            }
        };
        let req_mark = if field.required { "*" } else { " " };
        let style = if active {
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD)
        } else if field.read_only {
            Style::default().fg(t.ink_secondary())
        } else {
            Style::default().fg(t.ink_primary())
        };
        let ro = if field.read_only { " [fixed]" } else { "" };
        let ptr = if active { "▸" } else { " " };
        lines.push(Line::from(Span::styled(
            format!(
                "{req_mark}{ptr} {:<25} {display}{ro}",
                tail_chars(&field.label, 25)
            ),
            style,
        )));
    }
    frame.render_widget(Paragraph::new(lines), field_area);

    // Active field hint (shows placeholder or all enum options).
    let hint_line = f
        .spec
        .fields
        .get(f.active_field)
        .map(|fl| {
            if fl.read_only {
                "Fixed field (auto-filled; leave as-is)".to_string()
            } else {
                match &fl.kind {
                    FieldKind::Enum(opts) => format!(
                        "Options: {}",
                        opts.iter()
                            .map(|o| if o.is_empty() {
                                "(default/blank)".to_string()
                            } else {
                                o.clone()
                            })
                            .collect::<Vec<_>>()
                            .join("  ·  ")
                    ),
                    FieldKind::Bool => "Toggle with Space, ←/→ or click-free keyboard".into(),
                    FieldKind::Text if !fl.placeholder.is_empty() => {
                        format!("Hint: {}", fl.placeholder)
                    }
                    FieldKind::Text => "Type value; Backspace deletes character".into(),
                }
            }
        })
        .unwrap_or_default();
    frame.render_widget(
        Paragraph::new(hint_line)
            .style(Style::default().fg(t.ink_secondary()))
            .wrap(Wrap { trim: true }),
        rows[r_idx],
    );
    r_idx += 1;

    frame.render_widget(
        Paragraph::new(format!("$ {}", f.current_cli()))
            .style(Style::default().fg(t.accent_bright()))
            .wrap(Wrap { trim: false }),
        rows[r_idx],
    );
    r_idx += 1;

    let footer_txt = f.error.as_deref().unwrap_or(
        "Tab/↑/↓ move · Space/←/→ toggle · Enter run · Esc cancel (releases leased review)",
    );
    let footer_fg = if f.error.is_some() {
        t.alert()
    } else {
        t.ink_secondary()
    };
    frame.render_widget(
        Paragraph::new(footer_txt)
            .style(Style::default().fg(footer_fg))
            .wrap(Wrap { trim: true }),
        rows[r_idx],
    );
}

fn draw_confirm_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let c = app.confirm.as_ref().unwrap();
    let popup = centered_rect(72, 46, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Confirm: {} ", c.spec.title),
            Style::default()
                .fg(t.caution())
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(t.caution()))
        .style(Style::default().bg(t.bg_panel()).fg(t.ink_primary()));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let cli = super::actions::build_cli_command(c.spec.id, &c.values);
    let text = vec![
        Line::from(Span::styled(
            c.message.clone(),
            Style::default().fg(t.ink_primary()),
        )),
        Line::from(""),
        Line::from(Span::styled(
            format!("$ {cli}"),
            Style::default().fg(t.accent_bright()),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Press y or Enter to confirm  ·  n or Esc to cancel",
            Style::default()
                .fg(t.caution())
                .add_modifier(Modifier::BOLD),
        )),
    ];
    frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: true }), inner);
}

fn draw_viewer_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let v: &ViewerState = app.viewer.as_ref().unwrap();
    let popup = centered_rect(86, 86, area);
    frame.render_widget(Clear, popup);
    let block = panel_block(&v.title, app, true);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(inner);
    let lines: Vec<Line> = v
        .lines
        .iter()
        .map(|s| {
            Line::from(Span::styled(
                s.clone(),
                Style::default().fg(t.ink_primary()),
            ))
        })
        .collect();
    frame.render_widget(
        Paragraph::new(lines)
            .scroll((v.scroll, 0))
            .wrap(Wrap { trim: false }),
        rows[0],
    );
    frame.render_widget(
        Paragraph::new(format!(
            "Line {} / {}   ·   ↑/↓/j/k scroll · PgUp/PgDn ±12 · Home top · Esc/q close",
            (v.scroll as usize)
                .saturating_add(1)
                .min(v.lines.len().max(1)),
            v.lines.len()
        ))
        .style(Style::default().fg(t.ink_secondary())),
        rows[1],
    );
}

fn draw_help_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let popup = centered_rect(90, 90, area);
    frame.render_widget(Clear, popup);
    let block = panel_block(
        &format!("Keyboard Shortcuts · {}", app.route().title()),
        app,
        true,
    );
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(inner);
    let lines: Vec<Line> = context_help_lines(app)
        .into_iter()
        .map(|s| {
            let is_head = !s.starts_with(' ') && !s.is_empty();
            Line::from(Span::styled(
                s,
                Style::default()
                    .fg(if is_head {
                        t.accent_ink()
                    } else {
                        t.ink_primary()
                    })
                    .add_modifier(if is_head {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).scroll((app.help_scroll, 0)), rows[0]);
    frame.render_widget(
        Paragraph::new("↑/↓ or j/k scroll help  ·  Esc or ? close")
            .style(Style::default().fg(t.ink_secondary())),
        rows[1],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::actions::{ActionId, default_values, get_action};
    use crate::tui::state::{ConfirmState, FormState, PaletteState, ViewerState};
    use crate::tui::theme::{ColorMode, Theme};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use serde_json::json;

    fn sample_app() -> AppState {
        let mut app = AppState::new(
            Theme::new(ColorMode::TrueColor),
            "http://127.0.0.1:8765".into(),
            "human:tui".into(),
            TuiRoute::Train(TrainView::Overview),
        );
        app.connected = true;
        app.connecting = false;
        app.active_model_id = Some("movenet_lightning".into());
        app.health = json!({
            "bundle_loaded": false,
            "version": "0.0.6-prototype",
            "environment": { "ffmpeg_available": true, "python_training_ready": true, "mcp_http_url": "http://127.0.0.1:8765/mcp" }
        });
        app.update_status = json!({ "update_available": true, "latest_tag": "v0.0.9-prototype" });
        app.pipeline = json!({
            "run": { "current_number": 2, "current_id": "run_0002", "phase": "in_progress" },
            "steps": [
                { "id": "seeing_model", "title": "Seeing Model", "done": true, "run_state": "reused" },
                { "id": "videos", "title": "Videos", "done": true, "run_state": "reused" },
                { "id": "dots", "title": "Body Dots", "done": false, "run_state": "working" }
            ],
            "next_action": { "step_id": "dots", "explanation": "Extract dots", "command": "motions extract", "mcp_tool": "extract_dots" }
        });
        app
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn renders_every_desktop_aligned_route_and_modal_at_wide_and_compact_sizes() {
        for (w, h) in [(140, 42), (120, 36), (80, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            let mut app = sample_app();
            let mut routes = vec![
                TuiRoute::Train(TrainView::Overview),
                TuiRoute::Testing,
                TuiRoute::Activity,
            ];
            for n in 1..=8 {
                routes.push(TuiRoute::Train(TrainView::Step(n)));
            }
            for sv in SettingsView::ALL {
                routes.push(TuiRoute::Settings(sv));
            }
            for r in routes {
                app.set_route(r);
                terminal.draw(|f| draw(f, &app)).unwrap();
                let text = buffer_text(&terminal);
                assert!(
                    text.contains("motions-lab"),
                    "missing brand on {r:?} ({w}x{h})"
                );
                assert!(text.contains("CLI"), "missing CLI bar on {r:?} ({w}x{h})");
                if w >= 120 {
                    assert!(
                        text.contains("↑ v0.0.9-prototype"),
                        "missing update pill on {r:?}"
                    );
                }
            }

            app.set_route(TuiRoute::Train(TrainView::Overview));
            app.palette = Some(PaletteState::new());
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Command Palette"));
            app.palette = None;

            let spec = get_action(ActionId::VideosImport);
            app.form = Some(FormState::new(spec, std::collections::BTreeMap::new()));
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Import video"));
            app.form = None;

            let lock = get_action(ActionId::SplitsLock);
            let lock_vals = default_values(&lock);
            app.confirm = Some(ConfirmState::new(lock, lock_vals));
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Confirm:"));
            app.confirm = None;

            app.viewer = Some(ViewerState::from_json(
                "Test Output".into(),
                &json!({"ok": true}),
            ));
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Test Output"));
            app.viewer = None;

            app.show_help = true;
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Keyboard Shortcuts"));
        }
    }

    #[test]
    fn review_and_models_tables_render_real_quality_and_selected_model_fields() {
        let mut app = sample_app();
        app.labels = vec![json!({
            "label_id": "lbl_1", "rep_id": "vid1_r0", "video_id": "vid1", "exercise_id": "squat",
            "status": "disputed", "quality": "needs_work"
        })];
        app.label_summary = json!({ "disputed": 1, "total": 1 });
        app.set_route(TuiRoute::Train(TrainView::Step(6)));
        let mut terminal = Terminal::new(TestBackend::new(130, 40)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt = buffer_text(&terminal);
        assert!(
            txt.contains("needs_work"),
            "Step 6 must display label quality, got:\n{txt}"
        );
        assert!(
            txt.contains("Disputed"),
            "Step 6 filter pills must render Disputed"
        );

        app.runs = vec![json!({
            "run_id": "run_0001", "created_at_ms": 100, "selected_model": "candidate_3a_jepa_sigreg",
            "metrics": { "combined_score": 2.123 }, "status": "promoted"
        })];
        app.active_run_id = Some("run_0001".into());
        app.set_route(TuiRoute::Train(TrainView::Step(7)));
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt7 = buffer_text(&terminal);
        assert!(
            txt7.contains("JEPA"),
            "Run history must display selected_model (formatted), not '-':\n{txt7}"
        );
        assert!(txt7.contains("2.123"));
    }

    #[test]
    fn step7_live_dock_and_testing_inspector_render_expected_sections() {
        let mut app = sample_app();
        app.jobs = vec![json!({
            "job_id": "job_t1", "kind": "train_benchmark", "status": "running", "progress": 0.3,
            "logs": ["Running 3-way + MAE benchmark", "[supervised_tcn budget=1] phase_acc=0.7"]
        })];
        app.set_route(TuiRoute::Train(TrainView::Step(7)));
        let mut terminal = Terminal::new(TestBackend::new(140, 42)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt = buffer_text(&terminal);
        assert!(
            txt.contains("Live Training"),
            "Step 7 shows live dock during training job:\n{txt}"
        );
        assert!(txt.contains("Evaluations logged"));

        app.set_route(TuiRoute::Testing);
        app.last_testing_eval = Some(json!({
            "video_id": "testvid_1", "engine": "baseline", "rep_count": 3, "avg_quality_score": 0.81,
            "not_sure_windows": 2, "evaluated_windows": 20, "joint_feedback_counts": { "left_knee": 5 }
        }));
        terminal.draw(|f| draw(f, &app)).unwrap();
        let tt = buffer_text(&terminal);
        assert!(tt.contains("left_knee"));
        assert!(tt.contains("Angle Rules"));
    }

    #[test]
    fn dynamic_label_form_modal_shows_notes_and_fault_fields() {
        let mut app = sample_app();
        let task = json!({"rep_id": "vid1_r0", "video_id": "vid1", "exercise_id": "squat", "person_id": "p1", "split": "train", "rep": {"start_ms": 0, "end_ms": 1200}});
        let rubric = json!({"exercise_id": "squat", "rubric_version": "1.0.0", "faults": [
            {"id": "knee_valgus", "title": "Knees cave inward", "description": "Knees collapse medially", "decided_by": "llm", "auto_label_enabled": true}
        ]});
        let nf = crate::tui::actions::build_label_submit_form(
            "vid1_r0",
            "human:tui",
            &task,
            None,
            &rubric,
            None,
        );
        app.form = Some(FormState::from_next(nf));
        let mut terminal = Terminal::new(TestBackend::new(140, 42)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt = buffer_text(&terminal);
        assert!(txt.contains("Label Rep vid1_r0"));
        assert!(txt.contains("knee_valgus"));
    }

    #[test]
    fn adr036_step7_and_settings_render_accelerator_status_and_run_device() {
        let mut app = sample_app();
        app.health = json!({
            "version": "0.0.9-prototype",
            "environment": { "ffmpeg_available": true, "python_training_ready": true },
            "accelerator": {
                "state": "detected_not_usable",
                "kind": "cuda",
                "name": "NVIDIA GeForce RTX 4070",
                "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
                "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
                "fix": { "action": "setup_python", "cuda": "cuda", "cuda_channel": "auto", "recreate": false },
                "selftest": "not_run"
            }
        });
        app.session_id = Some("session_0001".into());
        app.session_title = Some("Study A".into());
        app.experiment_lines = vec![json!({"line_id": "line_0002", "title": "Baseline tweaks"})];
        app.selected_line_id = "line_0002".into();
        app.runs = vec![json!({
            "run_id": "run_0001",
            "created_at_ms": 100,
            "selected_model": "baseline_2_supervised_tcn",
            "device": "cuda",
            "line_id": "line_0002",
            "strategy": "continue",
            "status": "promoted",
            "metrics": { "combined_score": 1.5 }
        })];
        app.active_run_id = Some("run_0001".into());
        app.set_route(TuiRoute::Train(TrainView::Step(7)));
        let mut terminal = Terminal::new(TestBackend::new(150, 44)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt = buffer_text(&terminal);
        assert!(
            txt.contains("Accelerator"),
            "Step 7 must show accelerator status:\n{txt}"
        );
        assert!(
            txt.contains("detected, not usable"),
            "Step 7 must render the server label:\n{txt}"
        );
        assert!(
            txt.contains("DEVICE"),
            "Run History must include a DEVICE column:\n{txt}"
        );
        assert!(
            txt.contains("cuda"),
            "Run History must render the run device:\n{txt}"
        );
        assert!(txt.contains("LINE"), "Run History must include a LINE column:\n{txt}");
        assert!(txt.contains("STRATEGY"), "Run History must include a STRATEGY column:\n{txt}");
        assert!(txt.contains("line_0002"), "Run History must render line_id:\n{txt}");
        assert!(txt.contains("continue"), "Run History must render strategy:\n{txt}");
        assert!(txt.contains("session_0001"), "Top bar must surface session_id:\n{txt}");

        app.health["accelerator"] = json!({
            "state": "usable",
            "kind": "mps",
            "name": "Apple M2 Pro",
            "label": "Apple M2 Pro · Metal ready",
            "detail": "Metal self-test passed",
            "fix": "none",
            "selftest": "pass"
        });
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt2 = buffer_text(&terminal);
        assert!(txt2.contains("Apple M2 Pro · Metal ready"), "{txt2}");

        app.set_route(TuiRoute::Settings(SettingsView::AiAgents));
        terminal.draw(|f| draw(f, &app)).unwrap();
        let settings = buffer_text(&terminal);
        assert!(
            settings.contains("Accelerator"),
            "Settings readiness must show accelerator:\n{settings}"
        );
        assert!(
            settings.contains("Apple M2 Pro · Metal ready"),
            "{settings}"
        );
        assert!(
            app.ai_agents_action_rows()
                .iter()
                .any(|r| r.id == ActionId::AcceleratorCheck),
            "Settings action list must expose AcceleratorCheck (Try again)"
        );
    }

    #[test]
    fn adr036_settings_fix_hint_includes_allow_downgrade_when_required() {
        let mut app = sample_app();
        app.health = json!({
            "version": "0.0.9-prototype",
            "environment": { "ffmpeg_available": true, "python_training_ready": true },
            "accelerator": {
                "state": "detected_not_usable",
                "kind": "cuda",
                "name": "NVIDIA GeForce RTX 4070",
                "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
                "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
                "fix": {
                    "action": "setup_python",
                    "cuda": "cuda",
                    "cuda_channel": "auto",
                    "recreate": false,
                    "allow_downgrade": true
                },
                "selftest": "not_run"
            }
        });
        app.set_route(TuiRoute::Settings(SettingsView::AiAgents));
        let mut terminal = Terminal::new(TestBackend::new(180, 44)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt = buffer_text(&terminal);
        assert!(txt.contains("--cuda cuda"), "{txt}");
        assert!(txt.contains("--cuda-channel auto"), "{txt}");
        assert!(
            txt.contains("--allow-downgrade"),
            "Settings fix hint must include --allow-downgrade when required:\n{txt}"
        );

        app.health["accelerator"]["fix"]["allow_downgrade"] = json!(false);
        terminal.draw(|f| draw(f, &app)).unwrap();
        let txt2 = buffer_text(&terminal);
        assert!(txt2.contains("--cuda cuda"), "{txt2}");
        assert!(
            !txt2.contains("--allow-downgrade"),
            "Settings fix hint must omit --allow-downgrade unless required:\n{txt2}"
        );
    }
}
