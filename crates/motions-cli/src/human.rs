//! Human-readable terminal output formatter for `motions --human ...`.
//!
//! Default CLI stdout remains strict JSON for scripts and AI agents. Pass
//! `--human` on any one-shot command to render concise tables and summaries.

use serde_json::Value;

use crate::ExitClass;

/// Formats a command result for human readers.
pub fn format_human(
    command_hint: &str,
    class: ExitClass,
    value: &Value,
    use_color: bool,
) -> String {
    if class != ExitClass::Success {
        return format_error(value, use_color);
    }

    let c = Palette::new(use_color);
    match command_hint {
        "status" => format_status(value, &c),
        "health" => format_health(value, &c),
        "accelerator check" => format_accelerator_check(value, &c),
        "videos list" => format_videos(value, &c, false),
        "testing list" => format_videos(value, &c, true),
        "testing eval" => format_testing_eval(value, &c),
        "models list" => format_models(value, &c),
        "models catalog" => format_catalog(value, &c),
        "jobs list" => format_jobs_list(value, &c),
        "jobs get" | "extract" | "reps propose" | "train" | "models download"
        | "label autolabel" | "testing extract" | "setup python" | "dots import"
        | "runs combine" => format_job_or_started(value, &c),
        "sessions list" => format_sessions_list(value, &c),
        "sessions get" | "sessions create" => format_session_card(value, &c, command_hint),
        "sessions update" => format_session_update(value, &c),
        "sessions context" => format_session_context(value, &c),
        "sessions open" => format_session_open(value, &c),
        "lines list" => format_lines_list(value, &c),
        "lines get" | "lines create" | "lines update" | "lines delete" => {
            format_line_card(value, &c, command_hint)
        }
        "lines context" => format_line_context(value, &c),
        "runs list" => format_runs_list(value, &c),
        "runs evaluate" => format_runs_evaluate(value, &c),
        "methods list" => format_methods_list(value, &c),
        "methods save" => format_methods_save(value, &c),
        "labels list" | "label disputed" => format_labels(value, &c),
        "label summary" => format_label_summary(value, &c),
        "reps list" => format_reps(value, &c),
        "reps inspect" => format_reps_inspect(value, &c),
        "exercises list" => format_exercises_list(value, &c),
        "exercises get" | "exercises save" => format_exercise_profile(value, &c, command_hint),
        "signals compute" => format_signals_compute(value, &c),
        "rubrics list" => format_rubrics(value, &c),
        "mcp status" => format_mcp_status(value, &c),
        "server status" => format_kv_card("Server Status", value, &c),
        "service status" => format_kv_card("Login Auto-Start Service", value, &c),
        "path status" => format_kv_card("CLI PATH Status", value, &c),
        "bundle verify" => format_kv_card("Bundle Verification", value, &c),
        "update check" | "update status" | "update prefs" => format_update_check(value, &c),
        "labels create" => format_kv_card("Created Label", value, &c),
        "labels tag" => format_labels_tag(value, &c),
        "update install" => format_update_install(value, &c),
        "guide" => {
            let md = value.get("markdown").and_then(Value::as_str).unwrap_or("");
            format!(
                "{}\n\n{}\n",
                md.trim(),
                c.dim("Topics: motions guide <overview|quickstart|labeling|troubleshooting|all> --human")
            )
        }
        "benchmark" => format_kv_card("Benchmark Report", value, &c),
        _ => format_generic(value, &c, 0),
    }
}

struct Palette {
    color: bool,
}

impl Palette {
    fn new(color: bool) -> Self {
        Self { color }
    }
    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
    fn bold(&self, s: &str) -> String {
        self.paint("1", s)
    }
    fn dim(&self, s: &str) -> String {
        self.paint("2", s)
    }
    fn amber(&self, s: &str) -> String {
        self.paint("38;5;208", s)
    }
    fn green(&self, s: &str) -> String {
        self.paint("38;5;114", s)
    }
    fn yellow(&self, s: &str) -> String {
        self.paint("38;5;221", s)
    }
    fn red(&self, s: &str) -> String {
        self.paint("38;5;210", s)
    }
}

fn format_error(value: &Value, use_color: bool) -> String {
    let c = Palette::new(use_color);
    let mut lines = Vec::new();
    let msg = value
        .get("error")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| compact(value));
    let status = value
        .get("status")
        .and_then(Value::as_u64)
        .map(|s| format!(" (HTTP {s})"))
        .unwrap_or_default();
    lines.push(format!("{}{status} {msg}", c.red("Error:")));
    if let Some(errs) = value.get("validation_errors").and_then(Value::as_array) {
        for err in errs {
            lines.push(format!("  - {}", as_cell(err)));
        }
    }
    if let Some(reason) = value.get("reason_code").and_then(Value::as_str) {
        lines.push(format!("{} {reason}", c.dim("Reason:")));
    }
    if let Some(errs) = value.get("errors").and_then(Value::as_array) {
        for err in errs {
            lines.push(format!("  - {}", as_cell(err)));
        }
    }
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        lines.push(format!("{} {hint}", c.dim("Hint:")));
    }
    // Guard failures may carry the report on the error document itself or in `details`.
    let details = value.get("details").filter(|x| x.is_object());
    let maintenance_report = value
        .get("maintenance")
        .or_else(|| details.and_then(|d| d.get("maintenance")))
        .filter(|x| x.is_object())
        .or_else(|| {
            std::iter::once(value)
                .chain(details)
                .find(|candidate| looks_like_maintenance_report(candidate))
        });
    if let Some(m) = maintenance_report {
        lines.push(String::new());
        lines.push(format_maintenance_report(m, &c));
    }
    let purge_report = value
        .get("purge")
        .or_else(|| details.and_then(|d| d.get("purge")))
        .filter(|x| x.is_object())
        .or_else(|| {
            std::iter::once(value)
                .chain(details)
                .find(|candidate| looks_like_purge_report(candidate))
        });
    if let Some(p) = purge_report {
        lines.push(String::new());
        lines.push(format_purge_report(value, p, &c));
    }
    lines.join("\n")
}

fn looks_like_maintenance_report(v: &Value) -> bool {
    v.is_object()
        && (v.get("candidates").is_some_and(Value::is_array)
            || v.get("swept").is_some_and(Value::is_array)
            || v.get("media_marks").is_some_and(Value::is_array)
            || v.get("dot_marks").is_some_and(Value::is_array))
}

fn looks_like_purge_report(v: &Value) -> bool {
    v.is_object()
        && (v.get("test_split_locked").is_some()
            || v.get("purged").is_some()
            || (v.get("session_id").is_some() && v.get("blockers").is_some()))
}

fn format_status(v: &Value, c: &Palette) -> String {
    let mut out = Vec::new();
    let steps = v.get("steps").and_then(Value::as_array);
    let done_count = steps
        .map(|arr| {
            arr.iter()
                .filter(|s| {
                    let rs = s.get("run_state").and_then(Value::as_str);
                    matches!(rs, Some("done" | "reused"))
                        || (rs.is_none() && s.get("done").and_then(Value::as_bool) == Some(true))
                })
                .count()
        })
        .unwrap_or(0);
    let total = steps.map(Vec::len).unwrap_or(0);
    let run_suffix = if let Some(run) = v.get("run") {
        let num = run
            .get("current_number")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let id = run
            .get("current_id")
            .and_then(Value::as_str)
            .unwrap_or("run_0001");
        let phase = run
            .get("phase")
            .and_then(Value::as_str)
            .unwrap_or("in_progress");
        let live = run
            .get("active_run_id")
            .and_then(Value::as_str)
            .map(|a| format!(" · live: {a}"))
            .unwrap_or_default();
        format!("  ·  Run {num} ({id} · {phase}{live})")
    } else {
        String::new()
    };
    out.push(format!(
        "{}{run_suffix}  ({done_count}/{total} steps)",
        c.bold("motions Pipeline Status")
    ));
    // ADR-038: connected Training session / scoped experiment line (when present).
    let session_line = v
        .get("training_session")
        .or_else(|| v.get("session"))
        .and_then(|s| {
            let id = s.get("session_id").and_then(Value::as_str).unwrap_or("");
            let title = s.get("title").and_then(Value::as_str).unwrap_or("");
            match (id, title) {
                ("", "") => None,
                (i, "") => Some(i.to_string()),
                ("", t) => Some(t.to_string()),
                (i, t) => Some(format!("{i} ({t})")),
            }
        })
        .or_else(|| {
            v.get("session_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    if let Some(sl) = session_line.filter(|s| !s.trim().is_empty()) {
        out.push(format!("  Training session: {sl}"));
    }
    let experiment_line = v
        .get("experiment_line")
        .or_else(|| v.get("line"))
        .and_then(|s| {
            let id = s.get("line_id").and_then(Value::as_str).unwrap_or("");
            let title = s.get("title").and_then(Value::as_str).unwrap_or("");
            match (id, title) {
                ("", "") => None,
                (i, "") => Some(i.to_string()),
                ("", t) => Some(t.to_string()),
                (i, t) => Some(format!("{i} ({t})")),
            }
        })
        .or_else(|| v.get("line_id").and_then(Value::as_str).map(str::to_string));
    if let Some(el) = experiment_line.filter(|s| !s.trim().is_empty()) {
        out.push(format!("  Experiment line:  {el}"));
    }
    let acc = v
        .get("accelerator")
        .or_else(|| v.get("environment").and_then(|e| e.get("accelerator")));
    push_accelerator_lines(&mut out, acc, None, c);
    if let Some(budget) = v.get("test_budget") {
        out.push(format!(
            "  Locked-test budget: {} / {}",
            str_field(budget, "used"),
            str_field(budget, "limit")
        ));
    }
    if let Some(locked) = v.get("test_split_locked").and_then(Value::as_bool) {
        out.push(format!(
            "  Test split locked:  {}",
            if locked { "yes" } else { "no" }
        ));
    }
    if let Some(reasons) = v
        .get("run")
        .and_then(|r| r.get("change_reasons"))
        .and_then(Value::as_array)
        && !reasons.is_empty()
    {
        let joined: Vec<&str> = reasons.iter().filter_map(Value::as_str).collect();
        if !joined.is_empty() {
            out.push(format!(
                "  {} {}",
                c.dim("Changes:"),
                c.dim(&joined.join(", "))
            ));
        }
    }
    if let Some(arr) = steps {
        for step in arr {
            let done = step.get("done").and_then(Value::as_bool).unwrap_or(false);
            let run_state = step.get("run_state").and_then(Value::as_str);
            let title = step
                .get("label")
                .or_else(|| step.get("title"))
                .or_else(|| step.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("-");
            let detail = step
                .get("summary")
                .or_else(|| step.get("detail"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let mark = match run_state {
                Some("working") => c.amber("[~]"),
                Some("done") => c.green("[x]"),
                Some("reused") => c.dim("[=]"),
                Some("pending") => c.dim("[ ]"),
                _ => {
                    if done {
                        c.green("[x]")
                    } else {
                        c.dim("[ ]")
                    }
                }
            };
            if detail.is_empty() {
                out.push(format!("  {mark} {title}"));
            } else {
                out.push(format!("  {mark} {title:<22} {}", c.dim(detail)));
            }
        }
    }
    if let Some(by_ex) = v.get("by_exercise").and_then(Value::as_object)
        && !by_ex.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Dataset by Exercise & Split:").to_string());
        let headers = [
            "EXERCISE", "SPLIT", "PEOPLE", "CLIPS", "DOTS", "REPS", "ACC/GOLD", "DISPUTED",
        ];
        let mut owned: Vec<Vec<String>> = Vec::new();
        for (ex, splits_val) in by_ex {
            if let Some(splits_map) = splits_val.as_object() {
                for sp in ["train", "val", "test"] {
                    if let Some(cell) = splits_map.get(sp) {
                        let acc = cell.get("accepted").and_then(Value::as_u64).unwrap_or(0);
                        let gold = cell.get("gold").and_then(Value::as_u64).unwrap_or(0);
                        owned.push(vec![
                            ex.clone(),
                            sp.to_string(),
                            str_field(cell, "people"),
                            str_field(cell, "videos"),
                            str_field(cell, "with_dots"),
                            str_field(cell, "reps"),
                            format!("{acc}/{gold}"),
                            str_field(cell, "disputed"),
                        ]);
                    }
                }
            }
        }
        if !owned.is_empty() {
            out.push(render_table(&headers, &owned, c, None));
        }
    }
    if let Some(next) = v.get("next_action") {
        let cmd = next
            .get("cli")
            .or_else(|| next.get("command"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let reason = next
            .get("reason")
            .or_else(|| next.get("explanation"))
            .or_else(|| next.get("description"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !reason.is_empty() || !cmd.is_empty() {
            out.push(String::new());
            if !reason.is_empty() {
                out.push(format!("{} {reason}", c.amber("Next:")));
            }
            if !cmd.is_empty() {
                out.push(format!("  $ {cmd}"));
            }
            if let Some(mcp_tool) = next.get("mcp_tool").and_then(Value::as_str) {
                out.push(format!("  MCP: {mcp_tool}"));
            }
        }
    }
    out.join("\n")
}

fn format_health(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("motions Server Health")];
    let ver = v
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let pid = v.get("pid").map(as_cell).unwrap_or_else(|| "-".into());
    let bundle_ok = v
        .get("bundle_loaded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let model = v
        .get("active_pose_model_id")
        .and_then(Value::as_str)
        .unwrap_or("none");
    let locked = v
        .get("test_split_locked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(format!("  Version:       {ver} (pid {pid})"));
    out.push(format!("  Seeing model:  {model}"));
    out.push(format!(
        "  Bundle loaded: {}",
        if bundle_ok {
            c.green("yes")
        } else {
            c.yellow("no")
        }
    ));
    out.push(format!(
        "  Test locked:   {}",
        if locked { c.amber("yes") } else { c.dim("no") }
    ));
    if let Some(env) = v.get("environment") {
        let ff = env
            .get("ffmpeg_available")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let fp = env
            .get("ffprobe_available")
            .and_then(Value::as_bool)
            .unwrap_or(ff);
        let py = env
            .get("python_training_ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ui = env.get("ui_source").and_then(Value::as_str).unwrap_or("-");
        let mcp = env
            .get("mcp_http_url")
            .and_then(Value::as_str)
            .unwrap_or("-");
        out.push(format!(
            "  Environment:   ffmpeg={}  ffprobe={}  python={}  ui={ui}",
            if ff { c.green("ok") } else { c.red("missing") },
            if fp { c.green("ok") } else { c.red("missing") },
            if py {
                c.green("ok")
            } else {
                c.yellow("missing")
            }
        ));
        if !py && let Some(issue) = env.get("python_issue").and_then(Value::as_str) {
            out.push(format!("  Python issue:  {}", c.yellow(issue)));
        }
        push_accelerator_lines(
            &mut out,
            v.get("accelerator").or_else(|| env.get("accelerator")),
            Some(env),
            c,
        );
        out.push(format!("  HTTP MCP URL:  {mcp}"));
    }
    if let Some(counts) = v.get("counts").and_then(Value::as_object) {
        let pairs: Vec<String> = counts
            .iter()
            .map(|(k, val)| format!("{k}={}", as_cell(val)))
            .collect();
        out.push(format!("  Counts:        {}", pairs.join("  ")));
    }
    out.join("\n")
}

/// Renders the shared server-side `accelerator` status object (label, detail,
/// fix, Try again) using the same wording across every human CLI surface.
/// Falls back to the legacy `environment.gpu_name` line for older servers.
fn push_accelerator_lines(
    out: &mut Vec<String>,
    acc: Option<&Value>,
    legacy_env: Option<&Value>,
    c: &Palette,
) {
    if let Some(a) = acc.filter(|v| v.is_object()) {
        let state = a.get("state").and_then(Value::as_str).unwrap_or("none");
        let label = a
            .get("label")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("CPU only");
        let painted = match state {
            "usable" => c.green(label),
            "detected_not_usable" => c.yellow(label),
            _ => c.dim(label),
        };
        out.push(format!("  Accelerator:   {painted}"));
        if state != "usable"
            && let Some(detail) = a
                .get("detail")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            out.push(format!("  Accel detail:  {}", c.yellow(detail)));
        }
        if let Some(warning) = a
            .get("setup_warning")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push(format!("  Setup warn:    {}", c.amber(warning)));
        }
        if state != "usable" {
            if let Some(fix) = a.get("fix").filter(|f| f.is_object())
                && fix.get("action").and_then(Value::as_str) == Some("setup_python")
            {
                let cuda = fix.get("cuda").and_then(Value::as_str).unwrap_or("cuda");
                let channel = fix
                    .get("cuda_channel")
                    .and_then(Value::as_str)
                    .unwrap_or("auto");
                let mut hint =
                    format!("motions setup python --cuda {cuda} --cuda-channel {channel}");
                if fix.get("recreate").and_then(Value::as_bool) == Some(true) {
                    hint.push_str(" --recreate");
                }
                if fix.get("allow_downgrade").and_then(Value::as_bool) == Some(true) {
                    hint.push_str(" --allow-downgrade");
                }
                hint.push_str(" --wait");
                out.push(format!("  Fix:           {hint}"));
            }
            out.push(
                "  Try again:     motions setup check  (or MCP server_health refresh_accelerator=true)"
                    .to_string(),
            );
        }
        return;
    }
    if let Some(env) = legacy_env
        && let Some(gpu) = env.get("gpu_name").and_then(Value::as_str)
    {
        let gpu_ok = env
            .get("gpu_available")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let label = if gpu_ok {
            format!("{gpu} (ready)")
        } else {
            format!("{gpu} (detected; install CUDA PyTorch via `motions setup python`)")
        };
        out.push(format!("  GPU:           {label}"));
    }
}

fn format_accelerator_check(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Accelerator Check").to_string()];
    let acc = v.get("accelerator");
    push_accelerator_lines(&mut out, acc, v.get("environment"), c);
    if let Some(a) = acc.filter(|a| a.is_object()) {
        let selftest = a
            .get("selftest")
            .and_then(Value::as_str)
            .unwrap_or("not_run");
        let st_text = match selftest {
            "pass" => c.green("pass"),
            "fail" => c.red("fail"),
            _ => c.dim("not_run"),
        };
        let mut line = format!("  Self-test:     {st_text}");
        if let Some(err) = a
            .get("selftest_error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            line.push_str(&format!(" — {}", c.red(err)));
        }
        out.push(line);
        let torch = a.get("torch_version").and_then(Value::as_str).unwrap_or("");
        let build = a
            .get("torch_cuda_build")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !torch.is_empty() || !build.is_empty() {
            let mut bits = Vec::new();
            if !torch.is_empty() {
                bits.push(format!("torch {torch}"));
            }
            if !build.is_empty() {
                bits.push(format!("cuda build {build}"));
            }
            out.push(format!("  Torch:         {}", bits.join(" · ")));
        }
        if let Some(ch) = a
            .get("cuda_channel")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push(format!("  CUDA channel:  {ch}"));
        }
    }
    out.join("\n")
}

fn format_videos(v: &Value, c: &Palette, testing: bool) -> String {
    let rows = extract_array(v, "videos");
    if rows.is_empty() {
        return if testing {
            c.dim(
                "No testing clips in sandbox. Add one with: motions testing import --path <video>",
            )
            .to_string()
        } else {
            c.dim("No training videos imported yet. Add one with: motions videos import --path <video> --person-id p1 --exercise-id squat").to_string()
        };
    }
    let mut table = Vec::new();
    if testing {
        table.push(vec!["ID", "FILE", "EXERCISE", "DURATION", "DOTS"]);
        let owned: Vec<Vec<String>> = rows
            .iter()
            .map(|r| {
                let dur_ms = r.get("duration_ms").and_then(Value::as_u64).unwrap_or(0);
                let dots = if r.get("dot_table_path").and_then(Value::as_str).is_some() {
                    "yes"
                } else {
                    "no"
                };
                vec![
                    str_field(r, "video_id"),
                    str_field(r, "filename"),
                    str_field(r, "exercise_id"),
                    format!("{:.1}s", dur_ms as f64 / 1000.0),
                    dots.to_string(),
                ]
            })
            .collect();
        return render_table(&table[0], &owned, c, envelope_note(v));
    }
    table.push(vec![
        "ID", "FILE", "PERSON", "EXERCISE", "SPLIT", "DOTS", "LICENCE",
    ]);
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let dots = if r.get("dot_table_path").and_then(Value::as_str).is_some() {
                "yes"
            } else {
                "no"
            };
            vec![
                str_field(r, "video_id"),
                truncate(&str_field(r, "filename"), 28),
                str_field(r, "person_id"),
                str_field(r, "exercise_id"),
                str_field(r, "split"),
                dots.to_string(),
                str_field(r, "licence"),
            ]
        })
        .collect();
    render_table(&table[0], &owned, c, envelope_note(v))
}

fn format_testing_eval(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Testing Clip Evaluation")];
    let avg = v
        .get("avg_quality_score")
        .and_then(Value::as_f64)
        .map(|x| format!("{x:.2}"))
        .unwrap_or_else(|| "--".to_string());
    out.push(format!("  Clip:              {}", str_field(v, "video_id")));
    out.push(format!(
        "  Exercise / Engine: {} / {}",
        str_field(v, "exercise_id"),
        str_field(v, "engine")
    ));
    out.push(format!(
        "  Frames / Windows:  {} / {}",
        str_field(v, "total_frames"),
        str_field(v, "evaluated_windows")
    ));
    out.push(format!(
        "  Reps counted:      {}",
        str_field(v, "rep_count")
    ));
    out.push(format!("  Avg quality score: {avg}"));
    out.push(format!(
        "  Not-sure windows:  {}",
        str_field(v, "not_sure_windows")
    ));
    out.push(format!(
        "  Last phase:        {}",
        str_field(v, "last_phase")
    ));
    if let Some(reasons) = v.get("not_sure_reason_counts").and_then(Value::as_object)
        && !reasons.is_empty()
    {
        let txt: Vec<String> = reasons.iter().map(|(k, v)| format!("{k}={v}")).collect();
        out.push(format!("  Not-sure reasons:  {}", txt.join(", ")));
    }
    if let Some(jf) = v.get("joint_feedback_counts").and_then(Value::as_object)
        && !jf.is_empty()
    {
        let txt: Vec<String> = jf.iter().map(|(k, v)| format!("{k}={v}")).collect();
        out.push(format!("  Joint feedback:    {}", txt.join(", ")));
    }
    out.join("\n")
}

fn format_models(v: &Value, c: &Palette) -> String {
    let active = v.get("active_pose_model_id").and_then(Value::as_str);
    let rows = extract_array(v, "models");
    if rows.is_empty() {
        return c
            .dim("No seeing models registered. Run: motions models catalog")
            .to_string();
    }
    let headers = ["MODEL ID", "ACTIVE", "SKELETON", "LICENCE", "COMM_OK"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|m| {
            let id = str_field(m, "model_id");
            let is_active = active == Some(id.as_str());
            vec![
                id,
                if is_active { "*".into() } else { String::new() },
                str_field(m, "skeleton_id"),
                str_field(m, "licence"),
                str_field(m, "commercial_ok"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, None)
}

fn format_catalog(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "models");
    if rows.is_empty() {
        return c.dim("Catalog is empty.").to_string();
    }
    let headers = ["CATALOG ID", "NAME", "SKELETON", "LICENCE", "SIZE_MB"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|m| {
            let bytes = m.get("size_bytes").and_then(Value::as_f64).unwrap_or(0.0);
            vec![
                str_field(m, "model_id"),
                str_field(m, "name"),
                str_field(m, "skeleton_id"),
                str_field(m, "licence"),
                if bytes > 0.0 {
                    format!("{:.1}", bytes / (1024.0 * 1024.0))
                } else {
                    "-".into()
                },
            ]
        })
        .collect();
    render_table(&headers, &owned, c, None)
}

fn format_jobs_list(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "jobs");
    if rows.is_empty() {
        return c.dim("No background jobs recorded.").to_string();
    }
    let headers = ["JOB ID", "KIND", "STATUS", "PROGRESS", "MESSAGE"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|j| {
            let pct = j.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
            vec![
                str_field(j, "job_id"),
                str_field(j, "kind"),
                str_field(j, "status"),
                format!("{pct:.0}%"),
                truncate(&job_message(j).0, 42),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_job_or_started(v: &Value, c: &Palette) -> String {
    if v.get("status").is_none() && v.get("job_id").is_some() {
        return format!(
            "{} Started job {} (monitor with: motions jobs get {})",
            c.green("OK"),
            str_field(v, "job_id"),
            str_field(v, "job_id")
        );
    }
    let mut out = Vec::new();
    let pct = v.get("progress").and_then(Value::as_f64).unwrap_or(0.0) * 100.0;
    out.push(format!(
        "{} {}  [{}]  {:.0}%",
        c.bold(&str_field(v, "job_id")),
        str_field(v, "kind"),
        str_field(v, "status"),
        pct
    ));
    let (msg, from_logs) = job_message(v);
    if msg != "-" {
        out.push(format!("  {msg}"));
    }
    if let Some(logs) = v.get("logs").and_then(Value::as_array) {
        // Avoid printing the newest log line twice when it was used as `msg`.
        let end = logs.len().saturating_sub(usize::from(from_logs));
        let start = end.saturating_sub(10);
        for line in &logs[start..end] {
            out.push(format!("  {}", c.dim(&as_cell(line))));
        }
    }
    out.join("\n")
}

fn format_runs_list(v: &Value, c: &Palette) -> String {
    let active = v.get("active_run_id").and_then(Value::as_str);
    let rows = extract_array(v, "runs");
    if rows.is_empty() {
        return c
            .dim("No training runs yet. Start one with: motions train --wait")
            .to_string();
    }
    let headers = [
        "RUN ID", "ACTIVE", "WINNER", "SCORE", "DEVICE", "STATUS", "GIT", "LINE", "STRATEGY",
    ];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let id = str_field(r, "run_id");
            let is_active = active == Some(id.as_str());
            let score = r
                .pointer("/metrics/combined_score")
                .and_then(Value::as_f64)
                .map(|x| format!("{x:.3}"))
                .unwrap_or_else(|| "-".into());
            let device = r
                .get("device")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("-")
                .to_string();
            vec![
                id,
                if is_active { "*".into() } else { String::new() },
                str_field_any(r, &["selected_model", "winner"]),
                score,
                device,
                str_field(r, "status"),
                str_field(r, "git_commit"),
                str_field(r, "line_id"),
                str_field(r, "strategy"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_runs_evaluate(v: &Value, c: &Palette) -> String {
    if v.get("status").is_none() && v.get("job_id").is_some() {
        return format!(
            "{} Started evaluation job {} (run={} split={}; monitor with: motions jobs get {})",
            c.green("OK"),
            str_field(v, "job_id"),
            str_field(v, "run_id"),
            str_field(v, "split"),
            str_field(v, "job_id"),
        );
    }
    format_job_or_started(v, c)
}

fn format_methods_list(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "methods");
    if rows.is_empty() {
        return c.dim("No custom training methods saved yet.").to_string();
    }
    let headers = ["NAME", "CONTRACT", "SHA256", "UPDATED_MS", "DESCRIPTION"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|m| {
            vec![
                str_field(m, "name"),
                str_field(m, "method_contract"),
                truncate(&str_field(m, "method_sha256"), 16),
                str_field(m, "updated_at_ms"),
                truncate(&str_field(m, "description"), 40),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, None)
}

fn format_methods_save(v: &Value, c: &Palette) -> String {
    let meta = v.get("metadata").filter(|m| m.is_object()).unwrap_or(v);
    let mut out = vec![c.bold("Saved Training Method").to_string()];
    out.push(format!("  Name:      {}", str_field(meta, "name")));
    out.push(format!(
        "  Contract:  {}",
        str_field(meta, "method_contract")
    ));
    out.push(format!(
        "  SHA-256:   {}",
        truncate(&str_field(meta, "method_sha256"), 20)
    ));
    let desc = str_field(meta, "description");
    if desc != "-" && !desc.is_empty() {
        out.push(format!("  Details:   {desc}"));
    }
    out.join("\n")
}

fn format_labels(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "labels");
    if rows.is_empty() {
        return c.dim("No labels match this filter.").to_string();
    }
    let headers = [
        "LABEL ID", "REP", "EXERCISE", "STATUS", "OVERALL", "SOURCE", "TAGS",
    ];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|l| {
            let tags = l
                .get("tags")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            vec![
                str_field(l, "label_id"),
                str_field(l, "rep_id"),
                str_field(l, "exercise_id"),
                str_field(l, "status"),
                str_field_any(l, &["quality", "overall"]),
                str_field(l, "source"),
                if tags.is_empty() { "-".into() } else { tags },
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_labels_tag(v: &Value, c: &Palette) -> String {
    let updated = v
        .get("updated")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let errors = v
        .get("errors")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = vec![format!(
        "{}  {} updated, {} failed",
        c.bold("Label Tags"),
        updated,
        errors.len()
    )];
    for err in &errors {
        out.push(format!(
            "  {} {}: {}",
            c.red("!"),
            str_field(err, "label_id"),
            str_field(err, "error")
        ));
    }
    out.join("\n")
}

fn format_label_summary(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Label Queue Summary")];
    for k in [
        "total", "pending", "leased", "proposed", "accepted", "disputed", "gold",
    ] {
        if let Some(val) = v.get(k) {
            out.push(format!("  {k:<10} {}", as_cell(val)));
        }
    }
    out.join("\n")
}

fn format_reps(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "reps");
    if rows.is_empty() {
        return c
            .dim("No rep task cards found. Run: motions reps propose --wait")
            .to_string();
    }
    let headers = ["REP ID", "VIDEO", "EXERCISE", "SPLIT", "RANGE_MS"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let s = r
                .pointer("/rep/start_ms")
                .map(as_cell)
                .unwrap_or_else(|| "-".into());
            let e = r
                .pointer("/rep/end_ms")
                .map(as_cell)
                .unwrap_or_else(|| "-".into());
            vec![
                str_field(r, "rep_id"),
                str_field(r, "video_id"),
                str_field(r, "exercise_id"),
                str_field(r, "split"),
                format!("{s}-{e}"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_reps_inspect(v: &Value, c: &Palette) -> String {
    if v.get("start_ms").is_some() && v.get("end_ms").is_some() && v.get("task").is_none() {
        format_kv_card("Interval Inspection", v, c)
    } else {
        format_kv_card("Rep Card Inspection", v, c)
    }
}

fn format_exercises_list(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "exercises");
    if rows.is_empty() {
        return c.dim("No exercise profiles found.").to_string();
    }
    let headers = ["EXERCISE", "TITLE", "MODE", "SOURCE", "CLIPS", "VERSION"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|e| {
            vec![
                str_field(e, "exercise_id"),
                truncate(&str_field(e, "title"), 24),
                str_field(e, "segmentation_mode"),
                str_field(e, "profile_source"),
                str_field(e, "clip_count"),
                str_field(e, "rubric_version"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, None)
}

fn format_exercise_profile(v: &Value, c: &Palette, hint: &str) -> String {
    let profile = if v.get("profile").is_some_and(Value::is_object) {
        v.get("profile").unwrap()
    } else {
        v
    };
    let mode = profile
        .pointer("/segmentation/mode")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let faults = profile
        .get("faults")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let mut out = vec![
        c.bold(if hint == "exercises save" {
            "Saved Exercise Profile"
        } else {
            "Exercise Profile"
        })
        .to_string(),
    ];
    out.push(format!(
        "  Exercise:   {}",
        str_field(profile, "exercise_id")
    ));
    out.push(format!("  Title:      {}", str_field(profile, "title")));
    out.push(format!(
        "  Version:    {}",
        str_field(profile, "rubric_version")
    ));
    if let Some(contract) = profile.get("profile_contract").and_then(Value::as_u64) {
        out.push(format!("  Contract:   {contract}"));
    }
    out.push(format!("  Mode:       {mode}"));
    out.push(format!("  Source:     {}", str_field(profile, "source")));
    out.push(format!("  Faults:     {faults}"));
    if v.get("auto_bumped").and_then(Value::as_bool) == Some(true) {
        let old = str_field(v, "old_rubric_version");
        let new = str_field(v, "new_rubric_version");
        out.push(format!("  Auto-bump:  {old} → {new}"));
    }
    out.join("\n")
}

fn format_signals_compute(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "signals");
    if rows.is_empty() {
        return c.dim("No signal series returned.").to_string();
    }
    let mut out = vec![format!(
        "{}  {}",
        c.bold("Signal Curves"),
        c.dim(&format!("video={}", str_field(v, "video_id")))
    )];
    let headers = ["SIGNAL", "UNIT", "POINTS", "MIN", "MAX", "MEAN"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|s| {
            let points = s
                .get("timestamps_ms")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0)
                .to_string();
            let stat = |key: &str| {
                s.pointer(&format!("/stats/{key}"))
                    .and_then(Value::as_f64)
                    .map(|x| format!("{x:.2}"))
                    .unwrap_or_else(|| "-".into())
            };
            vec![
                str_field(s, "name"),
                str_field(s, "unit"),
                points,
                stat("min"),
                stat("max"),
                stat("mean"),
            ]
        })
        .collect();
    out.push(render_table(&headers, &owned, c, None));
    if let Some(cmp) = v.get("reference_comparison").filter(|x| x.is_object()) {
        let dev = cmp
            .get("deviation_pct")
            .and_then(Value::as_f64)
            .map(|x| format!("{x:.1}%"))
            .unwrap_or_else(|| "-".into());
        let n = cmp
            .get("comparable_features")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        out.push(format!(
            "  {} deviation={dev} across {n} comparable feature(s)",
            c.dim("Reference comparison:")
        ));
        if let Some(tops) = cmp.get("top_deviations").and_then(Value::as_array) {
            for d in tops {
                let pct = d.get("diff_pct").and_then(Value::as_f64).unwrap_or(0.0);
                out.push(format!("    - {} ({:.1}%)", str_field(d, "feature"), pct));
            }
        }
    }
    out.join("\n")
}

fn format_rubrics(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "rubrics");
    if rows.is_empty() {
        return c.dim("No rubrics found.").to_string();
    }
    let headers = ["EXERCISE", "VERSION", "FAULTS"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let fc = r
                .get("faults")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            vec![
                str_field(r, "exercise_id"),
                str_field(r, "rubric_version"),
                fc.to_string(),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, None)
}

fn format_mcp_status(v: &Value, c: &Palette) -> String {
    let unhealthy = v
        .get("unhealthy_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut header = format!(
        "{}  ({} detected, {} installed",
        c.bold("MCP Client Status"),
        str_field(v, "detected_count"),
        str_field(v, "installed_count")
    );
    if unhealthy > 0 {
        header.push_str(&format!(", {}", c.red(&format!("{unhealthy} need repair"))));
    }
    header.push(')');
    let mut out = vec![header];
    let rows = extract_array(v, "clients");
    if !rows.is_empty() {
        let headers = ["CLIENT", "STATUS", "TRANSPORT", "CONFIG"];
        let owned: Vec<Vec<String>> = rows
            .iter()
            .map(|r| {
                let installed = r.get("installed").and_then(Value::as_bool).unwrap_or(false);
                let healthy = r.get("healthy").and_then(Value::as_bool).unwrap_or(true);
                let detected = r.get("detected").and_then(Value::as_bool).unwrap_or(false);
                let st = if installed && !healthy {
                    "broken"
                } else if installed {
                    "connected"
                } else if detected {
                    "detected"
                } else {
                    "absent"
                };
                let tr = r
                    .get("configured_transport")
                    .and_then(Value::as_str)
                    .unwrap_or("-");
                vec![
                    str_field(r, "id"),
                    st.to_string(),
                    tr.to_string(),
                    truncate(&str_field(r, "config_path"), 44),
                ]
            })
            .collect();
        out.push(render_table(&headers, &owned, c, None));
        for r in rows {
            if let Some(issue) = r.get("issue").and_then(Value::as_str) {
                out.push(format!("  {} {}: {issue}", c.red("!"), str_field(r, "id")));
            }
        }
    }
    out.join("\n")
}

fn format_update_check(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Software Updates")];
    let cur = v
        .get("desktop_version")
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            v.get("current_version")
                .and_then(Value::as_str)
                .unwrap_or("-")
        });
    let latest = str_field(v, "latest_tag");
    let avail = v
        .get("update_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(format!("  Installed:  v{cur}"));
    out.push(format!(
        "  Latest:     {}",
        if avail {
            c.amber(&latest)
        } else {
            c.green(&latest)
        }
    ));
    out.push(format!(
        "  Status:     {}",
        if avail {
            c.amber("Update available (run: motions update install)")
        } else if let Some(err) = v.get("error").and_then(Value::as_str) {
            c.red(&format!("Check failed: {err}"))
        } else {
            c.green("Up to date")
        }
    ));
    if let Some(url) = v.get("release_url").and_then(Value::as_str) {
        out.push(format!("  Release:    {url}"));
    }
    if let Some(auto) = v.get("auto_check").and_then(Value::as_bool) {
        out.push(format!("  Auto-check: {}", if auto { "on" } else { "off" }));
    }
    let dismissed = str_field(v, "dismissed_version");
    if dismissed != "-" {
        out.push(format!("  Dismissed:  {dismissed}"));
    }
    out.join("\n")
}

fn format_update_install(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Update Install Result")];
    let dry = v.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let verified = v
        .get("verified_sha256")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(format!(
        "  Target:     {} ({})",
        str_field(v, "target"),
        str_field(v, "tag")
    ));
    out.push(format!("  Asset:      {}", str_field(v, "asset_name")));
    out.push(format!(
        "  SHA-256:    {} ({})",
        if verified {
            c.green("verified")
        } else if dry {
            c.dim("dry-run")
        } else {
            c.red("unverified")
        },
        truncate(&str_field(v, "sha256"), 20)
    ));
    out.push(format!("  Action:     {}", str_field(v, "action_taken")));
    out.push(format!("  Next step:  {}", str_field(v, "next_step")));
    out.join("\n")
}

// ---- ADR-038 Wave 3D: --human renderers for sessions / lines ----

fn session_record(v: &Value) -> &Value {
    for key in ["training_session", "session", "record"] {
        if let Some(rec) = v.get(key).filter(|x| x.is_object()) {
            return rec;
        }
    }
    v
}

fn format_sessions_list(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "sessions");
    if rows.is_empty() {
        return c
            .dim("No Training sessions yet. Create one with: motions sessions create --title \"My study\"")
            .to_string();
    }
    let connected = v.get("connected_session_id").and_then(Value::as_str);
    let headers = [
        "SESSION",
        "TITLE",
        "STATUS",
        "CONNECTED",
        "RUNS",
        "VIDEOS",
        "JOBS",
    ];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|s| {
            let id = str_field(s, "session_id");
            let is_conn = s
                .get("is_connected")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || connected == Some(id.as_str());
            vec![
                id,
                truncate(&str_field(s, "title"), 26),
                str_field(s, "status"),
                if is_conn { "*".into() } else { String::new() },
                str_field(s, "completed_runs"),
                str_field(s, "videos_total"),
                str_field(s, "active_jobs"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_session_card(v: &Value, c: &Palette, hint: &str) -> String {
    let rec = session_record(v);
    let title = match hint {
        "sessions create" => "Created Training Session",
        "sessions update" => "Updated Training Session",
        _ => "Training Session",
    };
    let mut out = vec![c.bold(title)];
    out.push(format!("  Session ID: {}", str_field(rec, "session_id")));
    out.push(format!(
        "  Title:      {}",
        truncate(&str_field(rec, "title"), 60)
    ));
    out.push(format!("  Status:     {}", str_field(rec, "status")));
    let dd = str_field(rec, "data_dir");
    if dd != "-" && !dd.is_empty() {
        out.push(format!("  Data dir:   {}", truncate(&dd, 60)));
    }
    let notes = rec.get("notes").and_then(Value::as_str).unwrap_or("");
    if !notes.trim().is_empty() {
        out.push(format!("  Notes:      {}", truncate(notes, 80)));
    }
    let conn = v
        .get("open_instructions")
        .and_then(|o| o.get("is_connected"))
        .or_else(|| v.get("is_connected"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if conn {
        out.push(format!("  Connected:  {}", c.green("yes")));
    }
    let last_url = str_field_any(v, &["last_url"]);
    if last_url != "-" {
        out.push(format!("  Last URL:   {last_url}"));
    }
    let serve = str_field_any(v, &["serve_cmd"]);
    if serve != "-" {
        out.push(format!("  Serve:      {serve}"));
    }
    out.join("\n")
}

fn format_session_update(v: &Value, c: &Palette) -> String {
    let nested = v.get("value").filter(|x| x.is_object());
    let root = if v.get("maintenance").is_some() || v.get("purge").is_some() {
        v
    } else {
        nested.unwrap_or(v)
    };
    if let Some(m) = root.get("maintenance").filter(|x| x.is_object()) {
        return format_maintenance_report(m, c);
    }
    if let Some(p) = root.get("purge").filter(|x| x.is_object()) {
        return format_purge_report(root, p, c);
    }
    format_session_card(v, c, "sessions update")
}

fn format_blocker_item(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    let kind = v.get("kind").and_then(Value::as_str).unwrap_or("");
    let message = v
        .get("message")
        .or_else(|| v.get("error"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut text = if kind.is_empty() {
        message.to_string()
    } else if message.is_empty() {
        format!("[{kind}]")
    } else {
        format!("[{kind}] {message}")
    };
    if text.trim().is_empty() {
        text = compact(v);
    }
    let session = v.get("session_id").and_then(Value::as_str);
    let path = v.get("path").and_then(Value::as_str);
    if let Some(session) = session.filter(|s| !s.is_empty()) {
        text.push_str(&format!(" (session={session})"));
    }
    if let Some(path) = path.filter(|s| !s.is_empty()) {
        text.push_str(&format!(" (path={path})"));
    }
    text
}

fn append_report_list(out: &mut Vec<String>, label: &str, items: &[Value], c: &Palette) {
    if items.is_empty() {
        return;
    }
    out.push(format!("  {} {}", label, items.len()));
    for item in items.iter().take(10) {
        out.push(format!("    - {}", format_blocker_item(item)));
    }
    if items.len() > 10 {
        out.push(format!(
            "    {}",
            c.dim(&format!("... and {} more", items.len() - 10))
        ));
    }
}

fn format_maintenance_report(m: &Value, c: &Palette) -> String {
    let dry_run = m.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let applied = m.get("applied").and_then(Value::as_bool).unwrap_or(!dry_run);
    let heading = if dry_run {
        "Catalog Maintenance (dry run — no changes applied)"
    } else if applied {
        "Catalog Maintenance (applied)"
    } else {
        "Catalog Maintenance"
    };
    let mut out = vec![c.bold(heading)];
    out.push(format!(
        "  Applied:      {}",
        if applied { c.green("yes") } else { c.yellow("no") }
    ));
    let candidates = m
        .get("candidates")
        .and_then(Value::as_array)
        .map(Vec::len)
        .or_else(|| m.get("candidate_count").and_then(Value::as_u64).map(|n| n as usize))
        .unwrap_or(0);
    let swept = m
        .get("swept")
        .and_then(Value::as_array)
        .map(Vec::len)
        .or_else(|| m.get("swept_count").and_then(Value::as_u64).map(|n| n as usize))
        .unwrap_or(0);
    out.push(format!("  Candidates:   {candidates} orphan cache file(s)"));
    out.push(format!("  Swept:        {swept} file(s)"));
    if let Some(marks) = m.get("media_marks").and_then(Value::as_array) {
        out.push(format!("  Media marks:  {}", marks.len()));
    }
    if let Some(marks) = m.get("dot_marks").and_then(Value::as_array) {
        out.push(format!("  Dot marks:    {}", marks.len()));
    }
    let blockers = m
        .get("blockers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    append_report_list(&mut out, "Blockers:", blockers, c);
    let errors = m
        .get("errors")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    append_report_list(&mut out, "Errors:", errors, c);
    if let Some(code) = m.get("reason_code").and_then(Value::as_str) {
        out.push(format!("  Reason code:  {}", c.amber(code)));
    }
    if let Some(q) = m.get("quarantine_dir").and_then(Value::as_str)
        && !q.is_empty()
    {
        out.push(format!("  Quarantine:   {q}"));
    }
    let warnings = m
        .get("warnings")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    append_report_list(&mut out, "Warnings:", warnings, c);
    out.join("\n")
}

fn format_purge_report(root: &Value, p: &Value, c: &Palette) -> String {
    let dry_run = p.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let purged = p
        .get("purged")
        .and_then(Value::as_bool)
        .or_else(|| root.get("purged").and_then(Value::as_bool))
        .unwrap_or(false);
    let heading = if dry_run {
        "Session Purge (dry run — no changes applied)"
    } else if purged {
        "Session Purge (purged)"
    } else {
        "Session Purge"
    };
    let mut out = vec![c.bold(heading)];
    let session_id = p
        .get("session_id")
        .and_then(Value::as_str)
        .or_else(|| root.get("session_id").and_then(Value::as_str))
        .unwrap_or("-");
    let title = p.get("title").and_then(Value::as_str).unwrap_or("");
    if title.is_empty() {
        out.push(format!("  Session:      {session_id}"));
    } else {
        out.push(format!(
            "  Session:      {session_id} ({})",
            truncate(title, 60)
        ));
    }
    if let Some(dir) = p.get("data_dir").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.push(format!("  Data dir:     {}", truncate(dir, 60)));
    }
    out.push(format!(
        "  Purged:       {}",
        if purged { c.green("yes") } else { c.yellow("no") }
    ));
    let locked = p
        .get("test_split_locked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push(format!(
        "  Test locked:  {}",
        if locked { c.amber("yes") } else { c.dim("no") }
    ));
    if locked {
        out.push(format!(
            "  {}",
            c.dim("Hint: locked test split present — review blockers and confirm with the exact session ID before applying purge.")
        ));
    }
    let blockers = p
        .get("blockers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    append_report_list(&mut out, "Blockers:", blockers, c);
    let errors = p
        .get("errors")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    append_report_list(&mut out, "Errors:", errors, c);
    if let Some(code) = p
        .get("reason_code")
        .and_then(Value::as_str)
        .or_else(|| root.get("reason_code").and_then(Value::as_str))
    {
        out.push(format!("  Reason code:  {}", c.amber(code)));
    }
    if let Some(q) = p.get("quarantine_path").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.push(format!("  Quarantine:   {q}"));
    }
    out.join("\n")
}

fn format_session_context(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Training Session Context")];
    if let Some(ts) = v.get("training_session").filter(|x| x.is_object()) {
        out.push(format!(
            "  Session:  {} ({})",
            str_field(ts, "session_id"),
            truncate(&str_field(ts, "title"), 40)
        ));
        out.push(format!("  Status:   {}", str_field(ts, "status")));
        let dd = str_field(ts, "data_dir");
        if dd != "-" && !dd.is_empty() {
            out.push(format!("  Data dir: {}", truncate(&dd, 60)));
        }
        if ts.get("is_connected").and_then(Value::as_bool) == Some(true) {
            out.push(format!("  Connected: {}", c.green("yes")));
        }
    }
    if let Some(cat) = v.get("catalog").filter(|x| x.is_object())
        && let Some(sessions) = cat.get("sessions").and_then(Value::as_array)
        && !sessions.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Catalog:").to_string());
        let headers = ["SESSION", "TITLE", "STATUS", "CONNECTED"];
        let owned: Vec<Vec<String>> = sessions
            .iter()
            .map(|s| {
                vec![
                    str_field(s, "session_id"),
                    truncate(&str_field(s, "title"), 26),
                    str_field(s, "status"),
                    if s.get("is_connected")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        "*".into()
                    } else {
                        String::new()
                    },
                ]
            })
            .collect();
        out.push(render_table(&headers, &owned, c, None));
    }
    for key in ["experiment_lines", "runs", "jobs"] {
        if let Some(arr) = v.get(key).and_then(Value::as_array) {
            out.push(format!("  {}: {}", key.replace('_', " "), arr.len()));
        }
    }
    if let Some(champ) = v.get("champion").filter(|x| x.is_object()) {
        let rid = champ.get("run_id").and_then(Value::as_str).unwrap_or("");
        if !rid.is_empty() {
            out.push(format!("  Champion: {rid}"));
        }
    }
    if let Some(tools) = v.get("suggested_tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Suggested next steps:").to_string());
        for t in tools.iter().take(5) {
            out.push(format!("  - {}", as_cell(t)));
        }
    }
    out.join("\n")
}

fn format_session_open(v: &Value, c: &Palette) -> String {
    let safe = v
        .get("safe_to_switch_away")
        .or_else(|| v.get("safe_to_restart"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut out = vec![c.bold("Open Training Session")];
    out.push(format!(
        "  Session:   {} ({})",
        str_field_any(v, &["session_id"]),
        truncate(&str_field_any(v, &["title"]), 40)
    ));
    if v.get("server_running")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out.push(format!("  Server:    {}", c.green("running")));
    }
    let last_url = str_field_any(v, &["last_url"]);
    if last_url != "-" && !last_url.is_empty() {
        out.push(format!("  URL:       {last_url}"));
    }
    let dd = str_field_any(v, &["data_dir"]);
    if dd != "-" && !dd.is_empty() {
        out.push(format!("  Data dir:  {}", truncate(&dd, 60)));
    }
    out.push(format!(
        "  Safe to switch away: {}",
        if safe { c.green("yes") } else { c.amber("no") }
    ));
    out.push(format!(
        "  Active jobs:       {}",
        str_field_any(v, &["active_jobs"])
    ));
    let serve = str_field_any(v, &["serve_cmd"]);
    if serve != "-" && !serve.is_empty() {
        out.push(format!("  Serve with:        {serve}"));
    }
    if let Some(note) = v
        .get("note")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.push(format!("  Note:              {}", truncate(note, 120)));
    }
    out.join("\n")
}

fn line_record(v: &Value) -> &Value {
    for key in ["deleted", "experiment_line", "line", "record"] {
        if let Some(rec) = v.get(key).filter(|x| x.is_object()) {
            return rec;
        }
    }
    v
}

fn format_lines_list(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "lines");
    let rows: &[Value] = if rows.is_empty() {
        extract_array(v, "experiment_lines")
    } else {
        rows
    };
    if rows.is_empty() {
        return c
            .dim("No experiment lines. Create one with: motions lines create --title \"First attempt\"")
            .to_string();
    }
    let headers = [
        "LINE",
        "TITLE",
        "STATUS",
        "OUTCOME",
        "DATA MODE",
        "BASE RUNS",
        "LATEST RUN",
    ];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|l| {
            let bases = l
                .get("base_run_ids")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            vec![
                str_field(l, "line_id"),
                truncate(&str_field(l, "title"), 24),
                str_field(l, "status"),
                str_field(l, "outcome"),
                str_field(l, "data_mode"),
                if bases.is_empty() {
                    "-".into()
                } else {
                    truncate(&bases, 24)
                },
                str_field(l, "latest_run_id"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_line_card(v: &Value, c: &Palette, hint: &str) -> String {
    let rec = line_record(v);
    let title = match hint {
        "lines create" => "Created Experiment Line",
        "lines update" => "Updated Experiment Line",
        "lines delete" => "Deleted Experiment Line",
        _ => "Experiment Line",
    };
    let mut out = vec![c.bold(title)];
    if hint == "lines delete" {
        out.push(format!("  Deleted:  {}", str_field_any(v, &["line_id"])));
        out.push(format!(
            "  Title:    {}",
            truncate(&str_field_any(v, &["title"]), 60)
        ));
        return out.join("\n");
    }
    out.push(format!("  Line ID:   {}", str_field(rec, "line_id")));
    out.push(format!(
        "  Title:     {}",
        truncate(&str_field(rec, "title"), 60)
    ));
    let goal = rec.get("goal").and_then(Value::as_str).unwrap_or("");
    if !goal.trim().is_empty() {
        out.push(format!("  Goal:      {}", truncate(goal, 80)));
    }
    out.push(format!("  Status:    {}", str_field(rec, "status")));
    let outcome = rec.get("outcome").and_then(Value::as_str).unwrap_or("");
    if !outcome.trim().is_empty() {
        out.push(format!("  Outcome:   {outcome}"));
    }
    out.push(format!("  Data mode: {}", str_field(rec, "data_mode")));
    if let Some(bases) = rec.get("base_run_ids").and_then(Value::as_array)
        && !bases.is_empty()
    {
        let joined: Vec<String> = bases.iter().map(as_cell).collect();
        out.push(format!("  Base runs: {}", joined.join(", ")));
    }
    let latest = rec
        .get("latest_run_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !latest.trim().is_empty() {
        out.push(format!("  Latest run: {latest}"));
    }
    if let Some(brief) = rec.get("working_brief").filter(|x| x.is_object()) {
        let summary = brief.get("summary").and_then(Value::as_str).unwrap_or("");
        if !summary.trim().is_empty() {
            out.push(format!("  Brief:     {}", truncate(summary, 80)));
        }
        let next = brief
            .get("next_action")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !next.trim().is_empty() {
            out.push(format!("  Next:      {}", truncate(next, 80)));
        }
    }
    out.join("\n")
}

fn format_line_context(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Experiment Line Context")];
    if let Some(ts) = v.get("training_session").filter(|x| x.is_object()) {
        out.push(format!(
            "  Session: {} ({})",
            str_field(ts, "session_id"),
            truncate(&str_field(ts, "title"), 40)
        ));
    }
    if let Some(el) = v.get("experiment_line").filter(|x| x.is_object()) {
        out.push(format!(
            "  Line:    {} ({})",
            str_field(el, "line_id"),
            truncate(&str_field(el, "title"), 40)
        ));
        out.push(format!("  Status:  {}", str_field(el, "status")));
        let goal = el.get("goal").and_then(Value::as_str).unwrap_or("");
        if !goal.trim().is_empty() {
            out.push(format!("  Goal:    {}", truncate(goal, 80)));
        }
    }
    if let Some(sp) = v.get("starting_point").filter(|x| x.is_object()) {
        if let Some(bases) = sp.get("base_run_ids").and_then(Value::as_array)
            && !bases.is_empty()
        {
            let joined: Vec<String> = bases.iter().map(as_cell).collect();
            out.push(format!("  Base runs: {}", joined.join(", ")));
        }
        out.push(format!("  Data mode: {}", str_field(sp, "data_mode")));
    }
    if let Some(brief) = v.get("working_brief").filter(|x| x.is_object()) {
        let summary = brief.get("summary").and_then(Value::as_str).unwrap_or("");
        if !summary.trim().is_empty() {
            out.push(format!("  Brief:     {}", truncate(summary, 100)));
        }
        let next = brief
            .get("next_action")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !next.trim().is_empty() {
            out.push(format!("  Next:      {}", truncate(next, 100)));
        }
    }
    if let Some(decisions) = v.get("recent_decisions").and_then(Value::as_array)
        && !decisions.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Recent decisions:").to_string());
        for d in decisions.iter().rev().take(3) {
            let rationale = d.get("rationale").and_then(Value::as_str).unwrap_or("");
            out.push(format!(
                "  - {} {}",
                str_field(d, "decision_id"),
                truncate(rationale, 80)
            ));
        }
    }
    if let Some(cons) = v.get("constraints").filter(|x| x.is_object())
        && let Some(warnings) = cons.get("warnings").and_then(Value::as_array)
        && !warnings.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Constraints / warnings:").to_string());
        for w in warnings.iter().take(5) {
            out.push(format!("  {} {}", c.amber("!"), truncate(&as_cell(w), 100)));
        }
    }
    if let Some(tools) = v.get("suggested_tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        out.push(String::new());
        out.push(c.bold("Suggested next steps:").to_string());
        for t in tools.iter().take(5) {
            out.push(format!("  - {}", as_cell(t)));
        }
    }
    out.join("\n")
}

fn format_kv_card(title: &str, v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold(title)];
    out.push(format_generic(v, c, 2));
    out.join("\n")
}

fn format_generic(v: &Value, c: &Palette, indent: usize) -> String {
    let pad = " ".repeat(indent);
    match v {
        Value::Object(map) => {
            if map.is_empty() {
                return format!("{pad}{}", c.dim("(empty)"));
            }
            let max_k = map.keys().map(String::len).max().unwrap_or(0).min(28);
            map.iter()
                .map(|(k, val)| match val {
                    Value::Object(_) | Value::Array(_) if indent < 4 => {
                        format!(
                            "{pad}{}\n{}",
                            c.amber(&format!("{k}:")),
                            format_generic(val, c, indent + 2)
                        )
                    }
                    _ => format!(
                        "{pad}{:<width$} {}",
                        format!("{k}:"),
                        as_cell(val),
                        width = max_k + 1
                    ),
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return format!("{pad}{}", c.dim("(none)"));
            }
            arr.iter()
                .map(|item| format!("{pad}- {}", as_cell(item)))
                .collect::<Vec<_>>()
                .join("\n")
        }
        other => format!("{pad}{}", as_cell(other)),
    }
}

fn render_table(
    headers: &[&str],
    rows: &[Vec<String>],
    c: &Palette,
    note: Option<String>,
) -> String {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.chars().count());
            }
        }
    }
    let header_line = headers
        .iter()
        .enumerate()
        .map(|(i, h)| format!("{h:<width$}", width = widths[i]))
        .collect::<Vec<_>>()
        .join("  ");
    let sep_line = widths
        .iter()
        .map(|w| "─".repeat(*w))
        .collect::<Vec<_>>()
        .join("──");
    let mut lines = vec![c.bold(&header_line), c.dim(&sep_line)];
    for row in rows {
        let line = row
            .iter()
            .enumerate()
            .map(|(i, cell)| format!("{cell:<width$}", width = widths[i]))
            .collect::<Vec<_>>()
            .join("  ");
        lines.push(line);
    }
    if let Some(n) = note {
        lines.push(c.dim(&n));
    }
    lines.join("\n")
}

fn extract_array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    if let Some(arr) = v.as_array() {
        arr.as_slice()
    } else if let Some(arr) = v.get(key).and_then(Value::as_array) {
        arr.as_slice()
    } else {
        &[]
    }
}

fn envelope_note(v: &Value) -> Option<String> {
    let total = v.get("total").and_then(Value::as_u64)?;
    let offset = v.get("offset").and_then(Value::as_u64).unwrap_or(0);
    let has_more = v.get("has_more").and_then(Value::as_bool).unwrap_or(false);
    if has_more {
        Some(format!(
            "Showing from offset {offset} of {total} total (more available)."
        ))
    } else {
        Some(format!("Total: {total}"))
    }
}

fn str_field(v: &Value, key: &str) -> String {
    v.get(key)
        .filter(|x| !x.is_null())
        .map(as_cell)
        .unwrap_or_else(|| "-".to_string())
}

/// First non-null field among `keys`, also looking inside `open_instructions` /
/// `deleted` wrappers that several session/line endpoints return.
fn str_field_any(v: &Value, keys: &[&str]) -> String {
    let nested = ["open_instructions", "deleted", "experiment_line", "line", "record"]
        .into_iter()
        .filter_map(|k| v.get(k).filter(|x| x.is_object()));
    for candidate in std::iter::once(v).chain(nested) {
        for key in keys {
            let val = str_field(candidate, key);
            if val != "-" {
                return val;
            }
        }
    }
    "-".to_string()
}

/// `JobRecord` serializes `logs` + `error` (never `message`); show the error or
/// newest log line so --human matches TUI/Desktop instead of a blank MESSAGE column.
fn job_message(j: &Value) -> (String, bool) {
    if let Some(err) = j.get("error").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        return (err.to_string(), false);
    }
    if let Some(last) = j
        .get("logs")
        .and_then(Value::as_array)
        .and_then(|a| a.last())
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return (last.to_string(), true);
    }
    (str_field(j, "message"), false)
}

fn as_cell(v: &Value) -> String {
    match v {
        Value::Null => "-".to_string(),
        Value::Bool(b) => if *b { "yes" } else { "no" }.to_string(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => compact(other),
    }
}

fn compact(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "?".to_string())
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let kept: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{kept}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_status_videos_models_and_errors() {
        let st = json!({
            "steps": [
                { "id": "seeing_model", "label": "Seeing Model", "done": true, "summary": "movenet" },
                { "id": "videos", "label": "Videos", "done": false, "summary": "0 clips" }
            ],
            "next_action": { "reason": "Import videos", "cli": "motions videos import" }
        });
        let text = format_human("status", ExitClass::Success, &st, false);
        assert!(text.contains("(1/2 steps)"));
        assert!(text.contains("[x] Seeing Model"));
        assert!(text.contains("motions videos import"));

        let run2 = json!({
            "run": {
                "current_number": 2,
                "current_id": "run_0002",
                "phase": "in_progress",
                "active_run_id": "run_0001",
                "change_reasons": ["1 new video"]
            },
            "steps": [
                { "id": "seeing_model", "title": "Seeing Model", "done": true, "run_state": "reused", "detail": "movenet" },
                { "id": "videos", "title": "Videos", "done": true, "run_state": "done", "detail": "3 clips" },
                { "id": "dots", "title": "Body Dots", "done": false, "run_state": "working", "detail": "2/3" },
                { "id": "trained", "title": "Train", "done": false, "run_state": "pending", "detail": "Ready for run_0002" }
            ],
            "next_action": { "explanation": "Finish extracting dots", "command": "motions extract --wait" }
        });
        let run2_text = format_human("status", ExitClass::Success, &run2, false);
        assert!(run2_text.contains("Run 2 (run_0002 · in_progress · live: run_0001)"));
        assert!(run2_text.contains("Changes: 1 new video"));
        assert!(run2_text.contains("[=] Seeing Model"));
        assert!(run2_text.contains("[x] Videos"));
        assert!(run2_text.contains("[~] Body Dots"));
        assert!(run2_text.contains("[ ] Train"));
        assert!(run2_text.contains("Finish extracting dots"));
        assert!(run2_text.contains("motions extract --wait"));

        let empty = format_human("videos list", ExitClass::Success, &json!([]), false);
        assert!(empty.contains("No training videos imported"));

        let models = format_human(
            "models list",
            ExitClass::Success,
            &json!({ "active_pose_model_id": "m1", "models": [{ "model_id": "m1", "skeleton_id": "coco17", "licence": "Apache-2.0", "commercial_ok": true }] }),
            false,
        );
        assert!(models.contains("m1"));
        assert!(models.contains("*"));

        let err = format_human(
            "videos delete",
            ExitClass::ApiError,
            &json!({ "error": "not found", "status": 404, "hint": "check ID" }),
            false,
        );
        assert!(err.contains("HTTP 404") && err.contains("not found") && err.contains("check ID"));

        let upd = format_human(
            "update check",
            ExitClass::Success,
            &json!({
                "current_version": "0.0.2-prototype",
                "latest_tag": "v0.0.3-prototype",
                "update_available": true,
                "release_url": "https://example.invalid/v0.0.3"
            }),
            false,
        );
        assert!(upd.contains("v0.0.3-prototype") && upd.contains("motions update install"));

        let inst = format_human(
            "update install",
            ExitClass::Success,
            &json!({
                "target": "cli",
                "tag": "v0.0.3",
                "asset_name": "motions-cli-linux-x86_64.tar.gz",
                "sha256": "a".repeat(64),
                "verified_sha256": true,
                "dry_run": false,
                "action_taken": "replaced_cli",
                "next_step": "Restart server."
            }),
            false,
        );
        assert!(inst.contains("verified") && inst.contains("replaced_cli"));
    }

    #[test]
    fn human_bindings_match_real_server_json_fields() {
        // JobRecord serializes logs + error, never `message`.
        let jobs = format_human(
            "jobs list",
            ExitClass::Success,
            &json!({
                "jobs": [
                    { "job_id": "job_1", "kind": "train_benchmark", "status": "failed",
                      "progress": 0.5, "error": "fault_supervision_guardrail", "logs": ["step 1"] }
                ]
            }),
            false,
        );
        assert!(jobs.contains("fault_supervision_guardrail"), "{jobs}");

        let job = format_human(
            "jobs get",
            ExitClass::Success,
            &json!({
                "job_id": "job_1", "kind": "extract", "status": "running", "progress": 0.5,
                "logs": ["older line", "newest line"]
            }),
            false,
        );
        assert!(job.contains("newest line"), "{job}");
        assert_eq!(job.matches("newest line").count(), 1, "must not duplicate newest log");

        // TrainingRunEntry selected_model, RepLabel quality.
        let runs = format_human(
            "runs list",
            ExitClass::Success,
            &json!({
                "runs": [{ "run_id": "run_0007", "selected_model": "baseline_2_supervised_tcn",
                           "combined_score": 1.86, "status": "promoted" }]
            }),
            false,
        );
        assert!(runs.contains("baseline_2_supervised_tcn"), "{runs}");
        let labels = format_human(
            "labels list",
            ExitClass::Success,
            &json!({
                "labels": [{ "label_id": "lbl_1", "rep_id": "rep_1", "exercise_id": "squat",
                             "status": "accepted", "quality": "needs_work", "source": "human" }]
            }),
            false,
        );
        assert!(labels.contains("needs_work"), "{labels}");

        // POST /api/training-sessions/{id}/open-info wraps details in open_instructions.
        let open = format_human(
            "sessions open",
            ExitClass::Success,
            &json!({
                "session": { "session_id": "session_0002", "title": "Study B" },
                "safe_to_switch_away": true,
                "open_instructions": {
                    "session_id": "session_0002", "title": "Study B",
                    "data_dir": "/tmp/study_b", "last_url": "http://127.0.0.1:8766",
                    "serve_cmd": "motions serve --data-dir \"/tmp/study_b\" --port-fallback",
                    "active_jobs": 2, "safe_to_restart": false
                }
            }),
            false,
        );
        assert!(open.contains("Study B"), "{open}");
        assert!(open.contains("http://127.0.0.1:8766"), "{open}");
        assert!(open.contains("Active jobs:       2"), "{open}");
        assert!(open.contains("Serve with:"), "{open}");

        // DELETE /api/experiment-lines/{id} returns {"deleted": <line>}.
        let deleted = format_human(
            "lines delete",
            ExitClass::Success,
            &json!({ "deleted": { "line_id": "line_0002", "title": "TCN tweaks" } }),
            false,
        );
        assert!(deleted.contains("line_0002") && deleted.contains("TCN tweaks"), "{deleted}");
    }

    fn detected_not_usable_accelerator() -> Value {
        json!({
            "state": "detected_not_usable",
            "kind": "cuda",
            "name": "NVIDIA GeForce RTX 4070",
            "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
            "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
            "fix": {
                "action": "setup_python",
                "cuda": "cuda",
                "cuda_channel": "auto",
                "recreate": false
            },
            "torch_version": "2.16.0+cpu",
            "torch_cuda_build": null,
            "cuda_channel": "auto",
            "selftest": "not_run",
            "selftest_error": null,
            "setup_warning": null
        })
    }

    #[test]
    fn adr036_accelerator_rendered_in_health_status_and_check() {
        let acc = detected_not_usable_accelerator();
        let health = json!({
            "version": "0.0.9",
            "environment": {
                "ffmpeg_available": true,
                "python_training_ready": true,
                "gpu_name": "NVIDIA GeForce RTX 4070",
                "gpu_available": false,
                "accelerator": acc
            },
            "accelerator": acc
        });
        let text = format_human("health", ExitClass::Success, &health, false);
        assert!(
            text.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"),
            "{text}"
        );
        assert!(text.contains("motions setup check"), "{text}");
        assert!(
            text.contains("motions setup python --cuda cuda --cuda-channel auto --wait"),
            "{text}"
        );
        assert!(!text.contains("CUDA/MPS ready"), "{text}");
        assert!(!text.contains("(ready)"), "{text}");

        let pipeline = json!({
            "steps": [],
            "accelerator": acc
        });
        let status_text = format_human("status", ExitClass::Success, &pipeline, false);
        assert!(
            status_text
                .contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"),
            "{status_text}"
        );
        assert!(status_text.contains("motions setup check"), "{status_text}");
        assert!(
            status_text.contains("PyTorch is CPU-only — run Set Up Python Env with CUDA"),
            "{status_text}"
        );

        let check = json!({
            "ok": true,
            "accelerator": acc,
            "python_training_ready": true,
            "gpu_available": false
        });
        let check_text = format_human("accelerator check", ExitClass::Success, &check, false);
        assert!(check_text.contains("Accelerator Check"), "{check_text}");
        assert!(
            check_text
                .contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"),
            "{check_text}"
        );
        assert!(check_text.contains("Self-test:"), "{check_text}");
        assert!(
            check_text.contains("Torch:") && check_text.contains("torch 2.16.0+cpu"),
            "{check_text}"
        );
        assert!(check_text.contains("motions setup check"), "{check_text}");

        // setup status uses the health hint too.
        let setup_status = format_human("health", ExitClass::Success, &health, false);
        assert!(
            setup_status.contains("motions setup python --cuda cuda"),
            "{setup_status}"
        );
    }

    #[test]
    fn formats_session_update_maintenance_and_purge_reports() {
        let dry = json!({
            "maintenance": {
                "dry_run": true,
                "applied": false,
                "candidates": [{"path": "a"}, {"path": "b"}],
                "swept": [],
                "blockers": [{
                    "kind": "missing_session_dir",
                    "message": "registered session data_dir is missing",
                    "session_id": "session_0002"
                }],
                "errors": []
            }
        });
        let text = format_human("sessions update", ExitClass::Success, &dry, false);
        assert!(text.contains("Catalog Maintenance (dry run"), "{text}");
        assert!(text.contains("Candidates:   2"), "{text}");
        assert!(text.contains("Blockers: 1"), "{text}");
        assert!(text.contains("missing_session_dir"), "{text}");
        assert!(text.contains("session=session_0002"), "{text}");

        let applied = json!({
            "maintenance": {
                "dry_run": false,
                "applied": true,
                "candidates": [{"path": "a"}],
                "swept": ["/tmp/a", "/tmp/b"]
            }
        });
        let text = format_human("sessions update", ExitClass::Success, &applied, false);
        assert!(text.contains("Catalog Maintenance (applied)"), "{text}");
        assert!(text.contains("Swept:        2"), "{text}");

        let purge_dry = json!({
            "purge": {
                "dry_run": true,
                "purged": false,
                "session_id": "session_0002",
                "title": "Old study",
                "test_split_locked": true,
                "blockers": [{"kind": "purge_unreadable_index", "message": "bad index"}],
                "errors": ["cannot read"],
                "reason_code": "purge_unreadable_index"
            }
        });
        let text = format_human("sessions update", ExitClass::Success, &purge_dry, false);
        assert!(text.contains("Session Purge (dry run"), "{text}");
        assert!(text.contains("Test locked:  yes"), "{text}");
        assert!(text.contains("purge_unreadable_index"), "{text}");
        assert!(text.contains("Errors: 1"), "{text}");
        assert!(text.contains("cannot read"), "{text}");

        let purge_apply = json!({
            "purged": true,
            "delete": true,
            "purge": {"purged": true, "session_id": "session_0002", "title": "Old study"}
        });
        let text = format_human("sessions update", ExitClass::Success, &purge_apply, false);
        assert!(text.contains("Session Purge (purged)"), "{text}");
        assert!(text.contains("session_0002 (Old study)"), "{text}");
        assert!(text.contains("Purged:       yes"), "{text}");

        let failure = format_human(
            "sessions update",
            ExitClass::ApiError,
            &json!({
                "error": "blocked by maintenance guard",
                "status": 409,
                "reason_code": "maintenance_blocked",
                "details": {
                    "test_split_locked": true,
                    "session_id": "session_0002",
                    "blockers": [{"kind": "x", "message": "y"}]
                }
            }),
            false,
        );
        assert!(failure.contains("HTTP 409"), "{failure}");
        assert!(failure.contains("Reason: maintenance_blocked"), "{failure}");
        assert!(failure.contains("Session Purge"), "{failure}");
        assert!(failure.contains("Test locked:  yes"), "{failure}");

        // Rename/archive output stays on the normal session card.
        let renamed = json!({
            "session": {
                "session_id": "session_0001",
                "title": "Renamed",
                "status": "active"
            }
        });
        let text = format_human("sessions update", ExitClass::Success, &renamed, false);
        assert!(text.contains("Updated Training Session"), "{text}");
        assert!(text.contains("Session ID: session_0001"), "{text}");
        assert!(text.contains("Title:      Renamed"), "{text}");
    }

    #[test]
    fn adr036_accelerator_usable_mps_and_runs_device_column() {
        let mps = json!({
            "state": "usable",
            "kind": "mps",
            "name": "Apple M2 Pro",
            "label": "Apple M2 Pro · Metal ready",
            "detail": "Metal self-test passed",
            "fix": "none",
            "selftest": "pass"
        });
        let health = json!({
            "version": "0.0.9",
            "environment": {
                "ffmpeg_available": true,
                "python_training_ready": true,
                "accelerator": mps
            },
            "accelerator": mps
        });
        let text = format_human("health", ExitClass::Success, &health, false);
        assert!(text.contains("Apple M2 Pro · Metal ready"), "{text}");
        assert!(!text.contains("Try again:"), "{text}");
        assert!(!text.contains("Fix:"), "{text}");

        let status_text = format_human(
            "status",
            ExitClass::Success,
            &json!({ "steps": [], "accelerator": mps }),
            false,
        );
        assert!(
            status_text.contains("Apple M2 Pro · Metal ready"),
            "{status_text}"
        );
        assert!(!status_text.contains("Try again:"), "{status_text}");

        let runs = json!({
            "runs": [
                { "run_id": "run_0001", "status": "promoted", "device": "cuda", "metrics": { "combined_score": 1.5 } },
                { "run_id": "run_0002", "status": "archived", "device": "cpu" },
                { "run_id": "run_0003", "status": "archived" }
            ]
        });
        let runs_text = format_human("runs list", ExitClass::Success, &runs, false);
        assert!(runs_text.contains("DEVICE"), "{runs_text}");
        assert!(runs_text.contains("cuda"), "{runs_text}");
        assert!(runs_text.contains("cpu"), "{runs_text}");
    }

    #[test]
    fn adr036_accelerator_fix_includes_recreate_and_allow_downgrade() {
        let acc = json!({
            "state": "detected_not_usable",
            "kind": "cuda",
            "label": "NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only",
            "detail": "PyTorch is CPU-only — run Set Up Python Env with CUDA",
            "fix": {
                "action": "setup_python",
                "cuda": "cuda",
                "cuda_channel": "cu128",
                "recreate": true,
                "allow_downgrade": true
            },
            "selftest": "fail",
            "selftest_error": "CUDA error: no kernel image"
        });
        let check = json!({ "ok": true, "accelerator": acc });
        let text = format_human("accelerator check", ExitClass::Success, &check, false);
        assert!(text.contains("--cuda-channel cu128"), "{text}");
        assert!(text.contains("--recreate"), "{text}");
        assert!(text.contains("--allow-downgrade"), "{text}");
        assert!(text.contains("no kernel image"), "{text}");
        assert!(
            !text.contains("ready"),
            "must not claim usable when state is detected_not_usable: {text}"
        );
    }
}
