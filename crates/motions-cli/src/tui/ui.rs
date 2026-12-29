//! Ratatui rendering for the interactive `motions-lab` terminal workstation.

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Row, Table, Wrap,
};
use serde_json::Value;

use super::actions::{FieldKind, TuiTab};
use super::state::AppState;

const SPINNER: [&str; 4] = ["|", "/", "-", "\\"];

/// Draws the full TUI frame (header, tabs, active workspace, footer, and active modal).
pub fn draw(frame: &mut Frame, app: &AppState) {
    let area = frame.area();
    let t = app.theme;

    frame.render_widget(
        Block::default().style(Style::default().bg(t.bg_ground()).fg(t.ink_primary())),
        area,
    );

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top status bar
            Constraint::Length(1), // Tab strip
            Constraint::Min(8),    // Main workspace
            Constraint::Length(2), // CLI preview + key legend
        ])
        .split(area);

    draw_top_bar(frame, root[0], app);
    draw_tab_bar(frame, root[1], app);

    match app.active_tab {
        TuiTab::Overview => draw_overview(frame, root[2], app),
        TuiTab::Dataset => draw_dataset(frame, root[2], app),
        TuiTab::Review => draw_review(frame, root[2], app),
        TuiTab::Models => draw_models(frame, root[2], app),
        TuiTab::Testing => draw_testing(frame, root[2], app),
        TuiTab::Jobs => draw_jobs(frame, root[2], app),
        TuiTab::System => draw_system(frame, root[2], app),
    }

    draw_footer(frame, root[3], app);

    // Draw at most one top-level modal overlay.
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

fn draw_top_bar(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let ver = env!("CARGO_PKG_VERSION");
    let (conn_dot, conn_txt, conn_color) = if app.connecting {
        ("◐", "connecting...", t.caution())
    } else if app.connected {
        let port = app.server_url.rsplit(':').next().unwrap_or("8765");
        ("●", port, t.pass())
    } else {
        ("○", "offline", t.alert())
    };
    let model = app.active_model_id.as_deref().unwrap_or("none");
    let bundle_ok = app
        .health
        .get("bundle_loaded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let bundle_txt = if bundle_ok {
        app.active_run_id.as_deref().unwrap_or("Ready")
    } else {
        "None"
    };

    let mut spans = vec![
        Span::styled(
            format!(" motions-lab v{ver} "),
            Style::default()
                .bg(t.bg_shell())
                .fg(t.accent_bright())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {conn_dot} :{conn_txt} "),
            Style::default().bg(t.bg_shell()).fg(conn_color),
        ),
        Span::styled("  Model: ", Style::default().fg(t.ink_secondary())),
        Span::styled(model.to_string(), Style::default().fg(t.ink_primary())),
        Span::styled("  Bundle: ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            bundle_txt.to_string(),
            Style::default().fg(if bundle_ok { t.pass() } else { t.caution() }),
        ),
    ];

    if let Some(tag) = app.available_update_tag() {
        spans.push(Span::styled(
            format!("  ↑ {tag} (U) "),
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD),
        ));
    }

    if let Some(ref busy) = app.busy_label {
        let sp = SPINNER[(app.tick_count as usize) % SPINNER.len()];
        spans.push(Span::styled(
            format!("   {sp} {busy}"),
            Style::default().fg(t.accent_ink()),
        ));
    } else if let Some(job) = app.active_job() {
        let sp = SPINNER[(app.tick_count as usize) % SPINNER.len()];
        let pct = job.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
        let kind = job.get("kind").and_then(Value::as_str).unwrap_or("job");
        spans.push(Span::styled(
            format!("   {sp} {kind} {pct:.0}%"),
            Style::default().fg(t.accent_bright()),
        ));
    }

    frame.render_widget(
        Paragraph::new(Line::from(spans))
            .style(Style::default().bg(t.bg_shell()).fg(t.ink_primary())),
        area,
    );
}

fn draw_tab_bar(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let disputed = app.disputed_count();
    let has_job = app.has_active_job();
    let mut spans = vec![Span::raw(" ")];
    for (i, tab) in TuiTab::ALL.iter().enumerate() {
        let active = *tab == app.active_tab;
        let mut label = format!(" {} {} ", i + 1, tab.label());
        if *tab == TuiTab::Review && disputed > 0 {
            label = format!(" {} {} ({disputed}) ", i + 1, tab.label());
        } else if *tab == TuiTab::Jobs && has_job {
            label = format!(" {} {}* ", i + 1, tab.label());
        }
        let style = if active {
            Style::default()
                .bg(t.accent_primary())
                .fg(t.ink_on_accent())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().bg(t.bg_panel()).fg(t.ink_secondary())
        };
        spans.push(Span::styled(label, style));
        spans.push(Span::styled(" ", Style::default().bg(t.bg_panel())));
    }
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg_panel())),
        area,
    );
}

fn panel_block<'a>(title: &'a str, app: &AppState, focused: bool) -> Block<'a> {
    let t = app.theme;
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(if focused { t.accent_ink() } else { t.ink_secondary() })
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if focused {
            t.accent_bright()
        } else {
            t.border_subtle()
        }))
        .style(Style::default().bg(t.bg_panel()).fg(t.ink_primary()))
}

fn draw_overview(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let tall = area.height >= 20;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(if tall {
            vec![Constraint::Length(10), Constraint::Min(6)]
        } else {
            vec![Constraint::Length(7), Constraint::Min(5)]
        })
        .split(area);

    // Top Hero Panel: Brand Logo + 4-Stage Pipeline Strip
    let hero_block = panel_block("motions-lab · On-Device Movement Studio", app, false);
    let hero_inner = hero_block.inner(chunks[0]);
    frame.render_widget(hero_block, chunks[0]);

    let show_logo = hero_inner.width >= 60 && hero_inner.height >= 5;
    let right_area = if show_logo {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(24), Constraint::Min(20)])
            .split(hero_inner);
        let logo_p = Paragraph::new(app.hero_logo.clone())
            .alignment(Alignment::Center)
            .style(Style::default().bg(t.bg_panel()));
        frame.render_widget(logo_p, cols[0]);
        cols[1]
    } else {
        hero_inner
    };

    let hero_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(right_area);

    let env = app.health.get("environment").unwrap_or(&Value::Null);
    let ff = env.get("ffmpeg_available").and_then(Value::as_bool).unwrap_or(false);
    let py = env.get("python_training_ready").and_then(Value::as_bool).unwrap_or(false);
    let broken_mcp = app
        .mcp_clients
        .iter()
        .filter(|c| {
            c.get("installed").and_then(Value::as_bool) == Some(true)
                && c.get("healthy").and_then(Value::as_bool) == Some(false)
        })
        .count();
    let mcp_url = env
        .get("mcp_http_url")
        .and_then(Value::as_str)
        .unwrap_or("http://127.0.0.1:8765/mcp");

    let mut status_spans = vec![
        Span::styled("Video stays on this device  ·  ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            if ff { "ffmpeg ok" } else { "ffmpeg missing" },
            Style::default().fg(if ff { t.pass() } else { t.alert() }),
        ),
        Span::styled("  ·  ", Style::default().fg(t.ink_secondary())),
        Span::styled(
            if py { "python ok" } else { "python setup needed" },
            Style::default().fg(if py { t.pass() } else { t.caution() }),
        ),
    ];
    if broken_mcp > 0 {
        status_spans.push(Span::styled("  ·  ", Style::default().fg(t.ink_secondary())));
        status_spans.push(Span::styled(
            format!("{broken_mcp} MCP broken"),
            Style::default().fg(t.alert()),
        ));
    }
    status_spans.push(Span::styled(
        format!("  ·  MCP {mcp_url}"),
        Style::default().fg(t.ink_secondary()),
    ));
    frame.render_widget(Paragraph::new(Line::from(status_spans)), hero_rows[0]);

    let steps = app
        .pipeline
        .get("steps")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let done = steps
        .iter()
        .filter(|s| s.get("done").and_then(Value::as_bool) == Some(true))
        .count();
    let total = steps.len().max(1);
    let ratio = (done as f64 / total as f64).clamp(0.0, 1.0);

    let gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(t.accent_bright())
                .bg(t.bg_well()),
        )
        .ratio(ratio)
        .label(format!("Pipeline: {done}/{} steps ({:.0}%)", steps.len(), ratio * 100.0));
    frame.render_widget(gauge, hero_rows[1]);

    // 4-stage pipeline summary line
    let stage_done = |ids: &[&str]| -> (usize, usize) {
        let matched: Vec<_> = steps
            .iter()
            .filter(|s| s.get("id").and_then(Value::as_str).is_some_and(|id| ids.contains(&id)))
            .collect();
        let d = matched
            .iter()
            .filter(|s| s.get("done").and_then(Value::as_bool) == Some(true))
            .count();
        (d, matched.len())
    };
    let s1 = stage_done(&["seeing_model", "videos"]);
    let s2 = stage_done(&["dots", "splits", "reps"]);
    let s3 = stage_done(&["labels"]);
    let s4 = stage_done(&["trained", "bundle"]);
    let stage_span = |name: &str, (d, tot): (usize, usize)| {
        let color = if tot > 0 && d == tot {
            t.pass()
        } else if d > 0 {
            t.accent_bright()
        } else {
            t.ink_secondary()
        };
        Span::styled(format!("[{name} {d}/{tot}]"), Style::default().fg(color))
    };
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            stage_span("01 Inputs", s1),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            stage_span("02 Prep", s2),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            stage_span("03 Review", s3),
            Span::styled(" → ", Style::default().fg(t.border_strong())),
            stage_span("04 Model", s4),
        ])),
        hero_rows[2],
    );

    let next_reason = app
        .pipeline
        .pointer("/next_action/reason")
        .and_then(Value::as_str)
        .or(app.last_error.as_deref())
        .unwrap_or("Connect or press / to search all commands.");
    let next_cli = app
        .pipeline
        .pointer("/next_action/cli")
        .and_then(Value::as_str)
        .unwrap_or("");
    let next_text = if let Some(tag) = app.available_update_tag() {
        format!("Update {tag} available — press U to install  |  Next: {next_reason}")
    } else if next_cli.is_empty() {
        format!("Next: {next_reason}")
    } else {
        format!("Next: {next_reason}\n  $ {next_cli}")
    };
    frame.render_widget(
        Paragraph::new(next_text)
            .style(Style::default().fg(t.accent_ink()))
            .wrap(Wrap { trim: true }),
        hero_rows[3],
    );

    // Bottom split: Quick Actions Menu | Live Status & Recent Activity
    let bottom = if area.width >= 92 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
            .split(chunks[1])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(chunks[1])
    };

    let actions = app.overview_items();
    let sel = app.current_sel();
    let items: Vec<ListItem> = actions
        .iter()
        .enumerate()
        .map(|(i, (_, label))| {
            let prefix = if i == sel { "▸ " } else { "  " };
            let style = if i == sel {
                Style::default()
                    .bg(t.bg_accent_tint())
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t.ink_primary())
            };
            ListItem::new(Line::from(Span::styled(format!("{prefix}{label}"), style)))
        })
        .collect();
    frame.render_widget(
        List::new(items).block(panel_block("Quick Actions (Enter run · / search all)", app, true)),
        bottom[0],
    );

    let mut right_lines: Vec<Line> = Vec::new();
    right_lines.push(Line::from(vec![
        Span::styled("Videos: ", Style::default().fg(t.ink_secondary())),
        Span::styled(app.videos.len().to_string(), Style::default().fg(t.ink_primary())),
        Span::styled("   Labels: ", Style::default().fg(t.ink_secondary())),
        Span::styled(app.labels.len().to_string(), Style::default().fg(t.ink_primary())),
        Span::styled("   Runs: ", Style::default().fg(t.ink_secondary())),
        Span::styled(app.runs.len().to_string(), Style::default().fg(t.ink_primary())),
        Span::styled("   Testing: ", Style::default().fg(t.ink_secondary())),
        Span::styled(app.testing_videos.len().to_string(), Style::default().fg(t.ink_primary())),
    ]));
    right_lines.push(Line::from(""));

    if let Some(job) = app.active_job() {
        let kind = job.get("kind").and_then(Value::as_str).unwrap_or("job");
        let pct = job.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
        let msg = job.get("message").and_then(Value::as_str).unwrap_or("");
        right_lines.push(Line::from(Span::styled(
            format!("Active Job: {kind} ({pct:.0}%)"),
            Style::default().fg(t.accent_bright()).add_modifier(Modifier::BOLD),
        )));
        right_lines.push(Line::from(Span::styled(msg.to_string(), Style::default().fg(t.ink_primary()))));
        right_lines.push(Line::from(""));
    }

    right_lines.push(Line::from(Span::styled(
        "Recent Activity:",
        Style::default().fg(t.ink_secondary()).add_modifier(Modifier::BOLD),
    )));
    if app.agent_log.is_empty() {
        right_lines.push(Line::from(Span::styled(
            "  (no activity recorded yet)",
            Style::default().fg(t.ink_secondary()),
        )));
    } else {
        for entry in app.agent_log.iter().take(8) {
            let summary = entry
                .get("summary")
                .or_else(|| entry.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("-");
            right_lines.push(Line::from(Span::styled(
                format!("  • {summary}"),
                Style::default().fg(t.ink_primary()),
            )));
        }
    }

    frame.render_widget(
        Paragraph::new(right_lines)
            .block(panel_block("Live Status & Activity", app, false))
            .wrap(Wrap { trim: true }),
        bottom[1],
    );
}

fn draw_dataset(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .videos
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let dots = if v.get("dot_table_path").and_then(Value::as_str).is_some() { "yes" } else { "no" };
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(t.ink_primary())
            };
            Row::new(vec![
                field_s(v, "video_id"),
                field_s(v, "person_id"),
                field_s(v, "exercise_id"),
                field_s(v, "split"),
                dots.to_string(),
                field_s(v, "licence"),
            ])
            .style(style)
        })
        .collect();
    let table = Table::new(
        rows,
        [
            Constraint::Length(18),
            Constraint::Length(10),
            Constraint::Length(13),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Min(8),
        ],
    )
    .header(
        Row::new(["VIDEO ID", "PERSON", "EXERCISE", "SPLIT", "DOTS", "LICENCE"])
            .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
    )
    .block(panel_block("Training Videos (never mixes with Testing)", app, true));
    frame.render_widget(table, cols[0]);

    let mut lines = Vec::new();
    if let Some(v) = app.videos.get(sel) {
        lines.push(kv_line("File", &field_s(v, "filename"), t));
        lines.push(kv_line("Path", &field_s(v, "local_path"), t));
        lines.push(kv_line("Camera", &field_s(v, "camera_view"), t));
        lines.push(kv_line("Dataset", &field_s(v, "dataset"), t));
        lines.push(kv_line("Licence", &field_s(v, "licence"), t));
        lines.push(kv_line("Ref clip", &field_s(v, "is_reference"), t));
    } else {
        lines.push(Line::from(Span::styled("No videos imported yet.", Style::default().fg(t.ink_secondary()))));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Actions:", Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD))));
    for line in [
        "a  Import video        M  Import manifest",
        "e  Extract dots        s  Auto-assign splits",
        "p  Propose rep cards   L  Lock test split",
        "Enter Dots summary     u  Update metadata",
        "d  Delete selected     o  Open GUI",
    ] {
        lines.push(Line::from(Span::styled(line, Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Clip Details & Shortcuts", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_review(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let s = &app.label_summary;
    let bucket_spans: Vec<Span> = ["total", "pending", "leased", "proposed", "accepted", "disputed", "gold"]
        .iter()
        .flat_map(|k| {
            let val = s.get(*k).and_then(Value::as_u64).unwrap_or(0);
            let color = if *k == "disputed" && val > 0 {
                t.caution()
            } else if matches!(*k, "accepted" | "gold") && val > 0 {
                t.pass()
            } else {
                t.ink_primary()
            };
            vec![
                Span::styled(format!(" {k}: "), Style::default().fg(t.ink_secondary())),
                Span::styled(format!("{val} "), Style::default().fg(color).add_modifier(Modifier::BOLD)),
            ]
        })
        .collect();
    frame.render_widget(
        Paragraph::new(Line::from(bucket_spans)).block(panel_block("Label Queue Summary", app, false)),
        vchunks[0],
    );

    let cols = split_main_detail(vchunks[1]);
    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .labels
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let st = field_s(l, "status");
            let base_fg = if st == "disputed" { t.caution() } else { t.ink_primary() };
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(base_fg)
            };
            Row::new(vec![
                field_s(l, "label_id"),
                field_s(l, "rep_id"),
                field_s(l, "exercise_id"),
                st,
                field_s(l, "overall"),
            ])
            .style(style)
        })
        .collect();
    frame.render_widget(
        Table::new(
            rows,
            [
                Constraint::Length(14),
                Constraint::Length(16),
                Constraint::Length(12),
                Constraint::Length(10),
                Constraint::Min(10),
            ],
        )
        .header(
            Row::new(["LABEL ID", "REP ID", "EXERCISE", "STATUS", "OVERALL"])
                .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
        )
        .block(panel_block("Saved & Disputed Labels", app, true)),
        cols[0],
    );

    let mut lines = Vec::new();
    if let Some(l) = app.labels.get(sel) {
        lines.push(kv_line("Status", &field_s(l, "status"), t));
        lines.push(kv_line("Overall", &field_s(l, "overall"), t));
        lines.push(kv_line("Source", &field_s(l, "source"), t));
        lines.push(kv_line("Resolved by", &field_s(l, "resolved_by"), t));
        lines.push(kv_line("Notes", &field_s(l, "notes"), t));
    } else {
        lines.push(Line::from(Span::styled("No labels saved yet.", Style::default().fg(t.ink_secondary()))));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!("Rubrics loaded: {}  ·  Rep cards: {}", app.rubrics.len(), app.reps.len()),
        Style::default().fg(t.ink_secondary()),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Actions:", Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD))));
    for line in [
        "Enter Resolve label    A  Batch auto-label",
        "i     Inspect rep card x  Release lease",
        "g     Import gold      c  Calibrate vs gold",
        "f     Toggle fault     d  Delete label",
    ] {
        lines.push(Line::from(Span::styled(line, Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Label Details & Shortcuts", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_models(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let vchunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let bundle_ok = app.health.get("bundle_loaded").and_then(Value::as_bool).unwrap_or(false);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" Active Seeing Model: ", Style::default().fg(t.ink_secondary())),
            Span::styled(
                app.active_model_id.as_deref().unwrap_or("none"),
                Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   |   Live Bundle: ", Style::default().fg(t.ink_secondary())),
            Span::styled(
                if bundle_ok { "Loaded & Ready" } else { "Not Loaded" },
                Style::default().fg(if bundle_ok { t.pass() } else { t.caution() }),
            ),
            Span::styled(
                format!("   |   Installed Models: {}  Catalog: {}", app.models.len(), app.catalog.len()),
                Style::default().fg(t.ink_secondary()),
            ),
        ]))
        .block(panel_block("Seeing Model & Champion Bundle", app, false)),
        vchunks[0],
    );

    let cols = split_main_detail(vchunks[1]);
    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let rid = field_s(r, "run_id");
            let active = if app.active_run_id.as_deref() == Some(rid.as_str()) { "*" } else { "" };
            let score = r
                .pointer("/metrics/combined_score")
                .and_then(Value::as_f64)
                .map(|x| format!("{x:.3}"))
                .unwrap_or_else(|| "-".into());
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(t.ink_primary())
            };
            Row::new(vec![rid, active.to_string(), field_s(r, "winner"), score, field_s(r, "status")])
                .style(style)
        })
        .collect();
    frame.render_widget(
        Table::new(
            rows,
            [
                Constraint::Length(12),
                Constraint::Length(3),
                Constraint::Length(18),
                Constraint::Length(8),
                Constraint::Min(10),
            ],
        )
        .header(
            Row::new(["RUN ID", "*", "WINNER", "SCORE", "STATUS"])
                .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
        )
        .block(panel_block("Training Run History", app, true)),
        cols[0],
    );

    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled("Installed Seeing Models:", Style::default().fg(t.ink_secondary()).add_modifier(Modifier::BOLD))));
    if app.models.is_empty() {
        lines.push(Line::from(Span::styled("  (none installed yet — press D to download)", Style::default().fg(t.ink_secondary()))));
    } else {
        for m in &app.models {
            let id = field_s(m, "model_id");
            let star = if app.active_model_id.as_deref() == Some(id.as_str()) { "★ " } else { "  " };
            lines.push(Line::from(Span::styled(
                format!("{star}{id} ({})", field_s(m, "skeleton_id")),
                Style::default().fg(t.ink_primary()),
            )));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Actions:", Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD))));
    for line in [
        "D  Download catalog    R  Register local ONNX",
        "u  Use seeing model    t  Start training run",
        "P  Promote run         v  Verify bundle",
        "l  Load bundle         b  Bench bundle CPU",
        "B  Benchmark report    d  Delete archived run",
    ] {
        lines.push(Line::from(Span::styled(line, Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Models & Bundle Actions", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_testing(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .testing_videos
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let dur = v.get("duration_ms").and_then(Value::as_u64).unwrap_or(0) as f64 / 1000.0;
            let dots = if v.get("dot_table_path").and_then(Value::as_str).is_some() { "yes" } else { "no" };
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(t.ink_primary())
            };
            Row::new(vec![
                field_s(v, "video_id"),
                field_s(v, "filename"),
                field_s(v, "exercise_id"),
                format!("{dur:.1}s"),
                dots.to_string(),
            ])
            .style(style)
        })
        .collect();
    frame.render_widget(
        Table::new(
            rows,
            [
                Constraint::Length(18),
                Constraint::Min(14),
                Constraint::Length(12),
                Constraint::Length(7),
                Constraint::Length(5),
            ],
        )
        .header(
            Row::new(["CLIP ID", "FILE", "EXERCISE", "DUR", "DOTS"])
                .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
        )
        .block(panel_block("Isolated Testing Clips", app, true)),
        cols[0],
    );

    let mut lines = Vec::new();
    if let Some(ev) = app.last_testing_eval.as_ref() {
        lines.push(Line::from(Span::styled("Last Evaluation:", Style::default().fg(t.pass()).add_modifier(Modifier::BOLD))));
        lines.push(kv_line("Clip", &field_s(ev, "video_id"), t));
        lines.push(kv_line("Engine", &field_s(ev, "engine"), t));
        lines.push(kv_line("Reps", &field_s(ev, "rep_count"), t));
        let avg = ev.get("avg_quality_score").and_then(Value::as_f64).map(|x| format!("{x:.2}")).unwrap_or_else(|| "--".into());
        lines.push(kv_line("Avg Score", &avg, t));
        lines.push(kv_line("Not Sure", &field_s(ev, "not_sure_windows"), t));
        lines.push(kv_line("Last Phase", &field_s(ev, "last_phase"), t));
        lines.push(Line::from(""));
    } else {
        lines.push(Line::from(Span::styled(
            "Testing clips stay completely isolated from Training.",
            Style::default().fg(t.ink_secondary()),
        )));
        lines.push(Line::from(""));
    }
    lines.push(Line::from(Span::styled("Actions:", Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD))));
    for line in [
        "a     Import testing clip",
        "e     Extract body dots",
        "Enter Evaluate clip (ONNX or Baseline)",
        "d     Delete testing clip",
        "o     Open video player in GUI",
    ] {
        lines.push(Line::from(Span::styled(line, Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("Evaluation Summary & Shortcuts", app, false))
            .wrap(Wrap { trim: true }),
        cols[1],
    );
}

fn draw_jobs(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);
    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .jobs
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let pct = j.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
            let st = field_s(j, "status");
            let fg = match st.as_str() {
                "succeeded" => t.pass(),
                "failed" => t.alert(),
                "running" | "queued" => t.accent_bright(),
                _ => t.ink_secondary(),
            };
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(fg)
            };
            Row::new(vec![field_s(j, "job_id"), field_s(j, "kind"), st, format!("{pct:.0}%")])
                .style(style)
        })
        .collect();
    frame.render_widget(
        Table::new(
            rows,
            [
                Constraint::Length(18),
                Constraint::Length(16),
                Constraint::Length(11),
                Constraint::Min(5),
            ],
        )
        .header(
            Row::new(["JOB ID", "KIND", "STATUS", "PCT"])
                .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
        )
        .block(panel_block("Background Jobs (newest first)", app, true)),
        cols[0],
    );

    let mut log_lines: Vec<Line> = Vec::new();
    if let Some(j) = app.jobs.get(sel) {
        log_lines.push(Line::from(Span::styled(
            format!("{} · {} · {}", field_s(j, "job_id"), field_s(j, "status"), field_s(j, "message")),
            Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD),
        )));
        log_lines.push(Line::from(""));
        if let Some(logs) = j.get("logs").and_then(Value::as_array) {
            for line in logs {
                log_lines.push(Line::from(Span::styled(
                    line.as_str().unwrap_or("").to_string(),
                    Style::default().fg(t.ink_primary()),
                )));
            }
        }
    } else {
        log_lines.push(Line::from(Span::styled("No background jobs yet.", Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(log_lines)
            .scroll((app.job_log_scroll, 0))
            .block(panel_block("Job Logs (PgUp/PgDn scroll · c cancel)", app, false))
            .wrap(Wrap { trim: false }),
        cols[1],
    );
}

fn draw_system(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let cols = split_main_detail(area);

    let mut sys_lines = vec![
        Line::from(Span::styled("AI Agents (MCP Status):", Style::default().fg(t.accent_ink()).add_modifier(Modifier::BOLD))),
    ];
    for c in &app.mcp_clients {
        let id = field_s(c, "id");
        let det = c.get("detected").and_then(Value::as_bool).unwrap_or(false);
        let inst = c.get("installed").and_then(Value::as_bool).unwrap_or(false);
        let healthy = c.get("healthy").and_then(Value::as_bool).unwrap_or(true);
        let badge = if inst && !healthy {
            Span::styled("[broken!]  ", Style::default().fg(t.alert()))
        } else if inst {
            Span::styled("[installed]", Style::default().fg(t.pass()))
        } else if det {
            Span::styled("[detected] ", Style::default().fg(t.caution()))
        } else {
            Span::styled("[absent]   ", Style::default().fg(t.ink_secondary()))
        };
        sys_lines.push(Line::from(vec![badge, Span::raw(format!(" {id}"))]));
        if inst && !healthy && let Some(issue) = c.get("issue").and_then(Value::as_str) {
            sys_lines.push(Line::from(Span::styled(
                format!("            {issue}"),
                Style::default().fg(t.alert()),
            )));
        }
    }
    sys_lines.push(Line::from(""));
    let env = app.health.get("environment").unwrap_or(&Value::Null);
    let py_ready = env.get("python_training_ready").and_then(Value::as_bool).unwrap_or(false);
    let py_label = if py_ready {
        "ready".to_string()
    } else if let Some(missing) = env.get("python_missing_packages").and_then(Value::as_array)
        && !missing.is_empty()
    {
        let names: Vec<&str> = missing.iter().filter_map(Value::as_str).collect();
        format!("missing: {}", names.join(", "))
    } else {
        "not installed".to_string()
    };
    sys_lines.push(kv_line("Python training", &py_label, t));
    if let Some(gpu) = env.get("gpu_name").and_then(Value::as_str) {
        let gpu_ok = env.get("gpu_available").and_then(Value::as_bool).unwrap_or(false);
        let label = if gpu_ok {
            format!("{gpu} (CUDA/MPS ready)")
        } else {
            format!("{gpu} (detected)")
        };
        sys_lines.push(kv_line("GPU", &label, t));
    }
    let svc_inst = app.service_status.get("installed").and_then(Value::as_bool).unwrap_or(false);
    let path_ok = app.path_status.get("on_path").and_then(Value::as_bool).unwrap_or(false);
    sys_lines.push(kv_line("Login auto-start", if svc_inst { "installed" } else { "off" }, t));
    sys_lines.push(kv_line("CLI on PATH", if path_ok { "yes" } else { "no" }, t));
    let upd_label = if let Some(tag) = app.available_update_tag() {
        format!("Update {tag} available")
    } else if let Some(tag) = app.update_status.get("latest_tag").and_then(Value::as_str) {
        format!("Up to date ({tag})")
    } else {
        "Not checked yet".to_string()
    };
    sys_lines.push(kv_line("Updates", &upd_label, t));
    sys_lines.push(Line::from(""));
    for line in [
        "i Install MCP   X Uninstall MCP   m Config",
        "S Start/Restart K Stop Server     T Stress Test",
        "I Enable Service P Install PATH   R Reset Settings",
        "C Check Updates U Install Update  E Setup Python",
    ] {
        sys_lines.push(Line::from(Span::styled(line, Style::default().fg(t.ink_secondary()))));
    }
    frame.render_widget(
        Paragraph::new(sys_lines)
            .block(panel_block("Server, MCP & System", app, false))
            .wrap(Wrap { trim: true }),
        cols[0],
    );

    let sel = app.current_sel();
    let rows: Vec<Row> = app
        .settings_rows
        .iter()
        .enumerate()
        .map(|(i, (k, v))| {
            let style = if i == sel {
                Style::default().bg(t.bg_accent_tint()).fg(t.accent_ink())
            } else {
                Style::default().fg(t.ink_primary())
            };
            Row::new(vec![k.clone(), v.clone()]).style(style)
        })
        .collect();
    frame.render_widget(
        Table::new(rows, [Constraint::Percentage(62), Constraint::Percentage(38)])
            .header(
                Row::new(["SETTING KEY", "VALUE"])
                    .style(Style::default().bg(t.bg_well()).fg(t.ink_secondary()).add_modifier(Modifier::BOLD)),
            )
            .block(panel_block("Settings (Enter edit selected)", app, true)),
        cols[1],
    );
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    if let Some((msg, is_err)) = app.active_toast() {
        let fg = if is_err { t.alert() } else { t.pass() };
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    if is_err { " ERR " } else { " OK  " },
                    Style::default().bg(t.bg_well()).fg(fg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" {msg}"), Style::default().fg(fg)),
            ]))
            .style(Style::default().bg(t.bg_shell())),
            rows[0],
        );
    } else {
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
                Span::styled(format!(" $ {cli}"), Style::default().fg(t.accent_ink())),
            ]))
            .style(Style::default().bg(t.bg_shell())),
            rows[0],
        );
    }

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            " / Palette · 1-7/Tab Tabs · ↑/↓ Select · Enter Run · o GUI · r Refresh · ? Help · q Quit",
            Style::default().fg(t.ink_secondary()),
        )))
        .style(Style::default().bg(t.bg_ground())),
        rows[1],
    );
}

fn draw_palette_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let p = app.palette.as_ref().unwrap();
    let popup = centered_rect(76, 72, area);
    frame.render_widget(Clear, popup);
    let block = panel_block("Command Palette  (type to filter · Enter select · Esc close)", app, true);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(3), Constraint::Length(1)])
        .split(inner);

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("> ", Style::default().fg(t.accent_bright()).add_modifier(Modifier::BOLD)),
            Span::styled(p.query.clone(), Style::default().fg(t.ink_primary())),
            Span::styled("_", Style::default().fg(t.accent_bright())),
        ]))
        .block(Block::default().borders(Borders::BOTTOM).border_style(Style::default().fg(t.border_subtle()))),
        rows[0],
    );

    let visible = rows[1].height as usize;
    let start = p.selected.saturating_sub(visible.saturating_sub(1));
    let items: Vec<ListItem> = p
        .matches
        .iter()
        .enumerate()
        .skip(start)
        .take(visible.max(1))
        .map(|(i, spec)| {
            let style = if i == p.selected {
                Style::default()
                    .bg(t.bg_accent_tint())
                    .fg(t.accent_ink())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t.ink_primary())
            };
            ListItem::new(Line::from(vec![
                Span::styled(format!("[{:<8}] ", spec.tab.label()), Style::default().fg(t.ink_secondary())),
                Span::styled(spec.title, style),
            ]))
            .style(style)
        })
        .collect();
    frame.render_widget(List::new(items), rows[1]);

    let desc = p
        .matches
        .get(p.selected)
        .map(|s| s.description)
        .unwrap_or("No matching commands.");
    frame.render_widget(
        Paragraph::new(desc).style(Style::default().fg(t.ink_secondary())),
        rows[2],
    );
}

fn draw_form_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let f = app.form.as_ref().unwrap();
    let popup = centered_rect(72, 70, area);
    frame.render_widget(Clear, popup);
    let block = panel_block(f.spec.title, app, true);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(4),
            Constraint::Length(2),
            Constraint::Length(1),
        ])
        .split(inner);

    frame.render_widget(
        Paragraph::new(f.spec.description)
            .style(Style::default().fg(t.ink_secondary()))
            .wrap(Wrap { trim: true }),
        rows[0],
    );

    let mut lines = Vec::new();
    for (i, field) in f.spec.fields.iter().enumerate() {
        let active = i == f.active_field;
        let val = f.values.get(field.key).map(String::as_str).unwrap_or("");
        let display = match field.kind {
            FieldKind::Bool => {
                let on = matches!(val.to_ascii_lowercase().as_str(), "true" | "1" | "yes");
                if on { "[x] true  (Space toggle)".to_string() } else { "[ ] false (Space toggle)".to_string() }
            }
            FieldKind::Enum(_) => format!("< {val} >  (←/→ cycle)"),
            FieldKind::Text => {
                if val.is_empty() && !field.placeholder.is_empty() {
                    if active { "_".to_string() } else { format!("({})", field.placeholder) }
                } else if active {
                    format!("{val}_")
                } else {
                    val.to_string()
                }
            }
        };
        let req_mark = if field.required { "*" } else { " " };
        let style = if active {
            Style::default()
                .bg(t.bg_accent_tint())
                .fg(t.accent_ink())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.ink_primary())
        };
        lines.push(Line::from(Span::styled(
            format!("{req_mark} {:<26} {display}", field.label),
            style,
        )));
    }
    frame.render_widget(Paragraph::new(lines), rows[1]);

    frame.render_widget(
        Paragraph::new(format!("$ {}", f.current_cli()))
            .style(Style::default().fg(t.accent_bright()))
            .wrap(Wrap { trim: true }),
        rows[2],
    );

    let footer_txt = f
        .error
        .as_deref()
        .unwrap_or("Tab/↑/↓ move · Space/←/→ toggle · Enter run · Esc cancel");
    let footer_fg = if f.error.is_some() { t.alert() } else { t.ink_secondary() };
    frame.render_widget(
        Paragraph::new(footer_txt).style(Style::default().fg(footer_fg)),
        rows[3],
    );
}

fn draw_confirm_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let c = app.confirm.as_ref().unwrap();
    let popup = centered_rect(64, 38, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Confirm: {} ", c.spec.title),
            Style::default().fg(t.caution()).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(t.caution()))
        .style(Style::default().bg(t.bg_panel()).fg(t.ink_primary()));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let summary = c
        .spec
        .confirm_summary
        .unwrap_or("Proceed with this action?");
    let cli = super::actions::build_cli_command(c.spec.id, &c.values);
    let text = vec![
        Line::from(Span::styled(summary, Style::default().fg(t.ink_primary()))),
        Line::from(""),
        Line::from(Span::styled(format!("$ {cli}"), Style::default().fg(t.accent_bright()))),
        Line::from(""),
        Line::from(Span::styled(
            "Press y or Enter to confirm  ·  n or Esc to cancel",
            Style::default().fg(t.caution()).add_modifier(Modifier::BOLD),
        )),
    ];
    frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: true }), inner);
}

fn draw_viewer_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let v = app.viewer.as_ref().unwrap();
    let popup = centered_rect(82, 78, area);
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
        .map(|s| Line::from(Span::styled(s.clone(), Style::default().fg(t.ink_primary()))))
        .collect();
    frame.render_widget(
        Paragraph::new(lines)
            .scroll((v.scroll, 0))
            .wrap(Wrap { trim: false }),
        rows[0],
    );
    frame.render_widget(
        Paragraph::new("↑/↓/PgUp/PgDn scroll · Esc/q close")
            .style(Style::default().fg(t.ink_secondary())),
        rows[1],
    );
}

fn draw_help_modal(frame: &mut Frame, area: Rect, app: &AppState) {
    let t = app.theme;
    let popup = centered_rect(68, 62, area);
    frame.render_widget(Clear, popup);
    let block = panel_block("Keyboard Shortcuts", app, true);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    let lines = [
        "/ or Ctrl+P     Open command palette (search all actions)",
        "1–7 / Tab       Switch tabs (Shift+Tab previous)",
        "↑/↓ or j/k      Move selection",
        "Enter           Run action / inspect / resolve / edit",
        "o               Open motions-lab GUI (for video scrubbing)",
        "g               Open built-in guide / manual",
        "r               Refresh data from local server",
        "?               Toggle this help",
        "q or Ctrl+C     Quit (leaves running server untouched)",
        "",
        "Every highlighted item displays its exact one-command `motions ...`",
        "equivalent in the bottom CLI bar.",
        "",
        "Press Esc or ? to close.",
    ];
    let text: Vec<Line> = lines
        .iter()
        .map(|l| Line::from(Span::styled(*l, Style::default().fg(t.ink_primary()))))
        .collect();
    frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: true }), inner);
}

fn split_main_detail(area: Rect) -> std::rc::Rc<[Rect]> {
    if area.width >= 96 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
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

fn kv_line<'a>(k: &str, v: &str, t: super::theme::Theme) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("{k:<14}: "), Style::default().fg(t.ink_secondary())),
        Span::styled(v.to_string(), Style::default().fg(t.ink_primary())),
    ])
}

fn field_s(v: &Value, key: &str) -> String {
    v.get(key)
        .filter(|x| !x.is_null())
        .map(|x| match x {
            Value::String(s) => s.clone(),
            Value::Bool(b) => if *b { "yes" } else { "no" }.into(),
            other => other.to_string(),
        })
        .unwrap_or_else(|| "-".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::actions::{default_values, get_action};
    use crate::tui::state::{ConfirmState, FormState, PaletteState, ViewerState};
    use crate::tui::theme::{ColorMode, Theme};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use serde_json::json;

    fn sample_app() -> AppState {
        let mut app = AppState::new(
            Theme::new(ColorMode::TrueColor),
            "http://127.0.0.1:8765".into(),
            "agent:tui".into(),
            TuiTab::Overview,
        );
        app.connected = true;
        app.connecting = false;
        app.active_model_id = Some("movenet_lightning".into());
        app.health = json!({
            "bundle_loaded": false,
            "environment": { "ffmpeg_available": true, "python_training_ready": true }
        });
        app.update_status = json!({
            "update_available": true,
            "latest_tag": "v0.0.9-prototype"
        });
        app.pipeline = json!({
            "steps": [
                { "id": "seeing_model", "done": true },
                { "id": "videos", "done": false }
            ],
            "next_action": { "reason": "Import videos", "cli": "motions videos import" }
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
    fn renders_all_tabs_and_modals_without_panic_at_normal_and_compact_sizes() {
        for (w, h) in [(120, 36), (80, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            let mut app = sample_app();
            for tab in TuiTab::ALL {
                app.active_tab = tab;
                terminal.draw(|f| draw(f, &app)).unwrap();
                let text = buffer_text(&terminal);
                assert!(text.contains("motions-lab"), "missing brand header on {tab:?} ({w}x{h})");
                assert!(text.contains("CLI"), "missing CLI bar on {tab:?} ({w}x{h})");
                if w >= 120 {
                    assert!(text.contains("↑ v0.0.9-prototype"), "missing update pill on {tab:?}");
                }
            }
            app.active_tab = TuiTab::Overview;
            app.palette = Some(PaletteState::new());
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Command Palette"));
            app.palette = None;

            let spec = get_action(super::super::actions::ActionId::VideosImport);
            app.form = Some(FormState::new(spec, std::collections::BTreeMap::new()));
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Import video"));
            app.form = None;

            let lock = get_action(super::super::actions::ActionId::SplitsLock);
            app.confirm = Some(ConfirmState { values: default_values(&lock), spec: lock });
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Confirm:"));
            app.confirm = None;

            app.viewer = Some(ViewerState::from_json("Test Output".into(), &json!({"ok": true})));
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Test Output"));
            app.viewer = None;

            app.show_help = true;
            terminal.draw(|f| draw(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Keyboard Shortcuts"));
        }
    }
}
