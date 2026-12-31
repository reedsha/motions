//! Human-readable terminal output formatter for `motions --human ...`.
//!
//! Default CLI stdout remains strict JSON for scripts and AI agents. Pass
//! `--human` on any one-shot command to render concise tables and summaries.

use serde_json::Value;

use crate::ExitClass;

/// Formats a command result for human readers.
pub fn format_human(command_hint: &str, class: ExitClass, value: &Value, use_color: bool) -> String {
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
        | "label autolabel" | "testing extract" | "setup python" | "dots import" => {
            format_job_or_started(value, &c)
        }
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
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        lines.push(format!("{} {hint}", c.dim("Hint:")));
    }
    lines.join("\n")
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
        let num = run.get("current_number").and_then(Value::as_u64).unwrap_or(1);
        let id = run.get("current_id").and_then(Value::as_str).unwrap_or("run_0001");
        let phase = run.get("phase").and_then(Value::as_str).unwrap_or("in_progress");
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
    let acc = v
        .get("accelerator")
        .or_else(|| v.get("environment").and_then(|e| e.get("accelerator")));
    push_accelerator_lines(&mut out, acc, None, c);
    if let Some(reasons) = v
        .get("run")
        .and_then(|r| r.get("change_reasons"))
        .and_then(Value::as_array)
        && !reasons.is_empty()
    {
        let joined: Vec<&str> = reasons.iter().filter_map(Value::as_str).collect();
        if !joined.is_empty() {
            out.push(format!("  {} {}", c.dim("Changes:"), c.dim(&joined.join(", "))));
        }
    }
    if let Some(arr) = steps {
        for step in arr {
            let done = step.get("done").and_then(Value::as_bool).unwrap_or(false);
            let run_state = step.get("run_state").and_then(Value::as_str);
            let title = step.get("label").or_else(|| step.get("title")).or_else(|| step.get("id")).and_then(Value::as_str).unwrap_or("-");
            let detail = step.get("summary").or_else(|| step.get("detail")).and_then(Value::as_str).unwrap_or("");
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
        let headers = ["EXERCISE", "SPLIT", "PEOPLE", "CLIPS", "DOTS", "REPS", "ACC/GOLD", "DISPUTED"];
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
        let cmd = next.get("cli").or_else(|| next.get("command")).and_then(Value::as_str).unwrap_or("");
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
        }
    }
    out.join("\n")
}

fn format_health(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("motions Server Health")];
    let ver = v.get("version").and_then(Value::as_str).unwrap_or("unknown");
    let pid = v.get("pid").map(as_cell).unwrap_or_else(|| "-".into());
    let bundle_ok = v.get("bundle_loaded").and_then(Value::as_bool).unwrap_or(false);
    let model = v.get("active_pose_model_id").and_then(Value::as_str).unwrap_or("none");
    let locked = v.get("test_split_locked").and_then(Value::as_bool).unwrap_or(false);
    out.push(format!("  Version:       {ver} (pid {pid})"));
    out.push(format!(
        "  Seeing model:  {model}"
    ));
    out.push(format!(
        "  Bundle loaded: {}",
        if bundle_ok { c.green("yes") } else { c.yellow("no") }
    ));
    out.push(format!(
        "  Test locked:   {}",
        if locked { c.amber("yes") } else { c.dim("no") }
    ));
    if let Some(env) = v.get("environment") {
        let ff = env.get("ffmpeg_available").and_then(Value::as_bool).unwrap_or(false);
        let fp = env.get("ffprobe_available").and_then(Value::as_bool).unwrap_or(ff);
        let py = env.get("python_training_ready").and_then(Value::as_bool).unwrap_or(false);
        let ui = env.get("ui_source").and_then(Value::as_str).unwrap_or("-");
        let mcp = env.get("mcp_http_url").and_then(Value::as_str).unwrap_or("-");
        out.push(format!(
            "  Environment:   ffmpeg={}  ffprobe={}  python={}  ui={ui}",
            if ff { c.green("ok") } else { c.red("missing") },
            if fp { c.green("ok") } else { c.red("missing") },
            if py { c.green("ok") } else { c.yellow("missing") }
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
            && let Some(detail) = a.get("detail").and_then(Value::as_str).filter(|s| !s.is_empty())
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
                let mut hint = format!("motions setup python --cuda {cuda} --cuda-channel {channel}");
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
        let gpu_ok = env.get("gpu_available").and_then(Value::as_bool).unwrap_or(false);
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
        let selftest = a.get("selftest").and_then(Value::as_str).unwrap_or("not_run");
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
        let build = a.get("torch_cuda_build").and_then(Value::as_str).unwrap_or("");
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
            c.dim("No testing clips in sandbox. Add one with: motions testing import --path <video>").to_string()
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
                let dots = if r.get("dot_table_path").and_then(Value::as_str).is_some() { "yes" } else { "no" };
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
    table.push(vec!["ID", "FILE", "PERSON", "EXERCISE", "SPLIT", "DOTS", "LICENCE"]);
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let dots = if r.get("dot_table_path").and_then(Value::as_str).is_some() { "yes" } else { "no" };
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
    out.push(format!("  Exercise / Engine: {} / {}", str_field(v, "exercise_id"), str_field(v, "engine")));
    out.push(format!("  Frames / Windows:  {} / {}", str_field(v, "total_frames"), str_field(v, "evaluated_windows")));
    out.push(format!("  Reps counted:      {}", str_field(v, "rep_count")));
    out.push(format!("  Avg quality score: {avg}"));
    out.push(format!("  Not-sure windows:  {}", str_field(v, "not_sure_windows")));
    out.push(format!("  Last phase:        {}", str_field(v, "last_phase")));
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
        return c.dim("No seeing models registered. Run: motions models catalog").to_string();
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
                truncate(&str_field(j, "message"), 42),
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
    let msg = str_field(v, "message");
    if msg != "-" {
        out.push(format!("  {msg}"));
    }
    if let Some(logs) = v.get("logs").and_then(Value::as_array) {
        let start = logs.len().saturating_sub(10);
        for line in &logs[start..] {
            out.push(format!("  {}", c.dim(&as_cell(line))));
        }
    }
    out.join("\n")
}

fn format_runs_list(v: &Value, c: &Palette) -> String {
    let active = v.get("active_run_id").and_then(Value::as_str);
    let rows = extract_array(v, "runs");
    if rows.is_empty() {
        return c.dim("No training runs yet. Start one with: motions train --wait").to_string();
    }
    let headers = ["RUN ID", "ACTIVE", "WINNER", "SCORE", "DEVICE", "STATUS", "GIT"];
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
                str_field(r, "winner"),
                score,
                device,
                str_field(r, "status"),
                str_field(r, "git_commit"),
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
    out.push(format!("  Contract:  {}", str_field(meta, "method_contract")));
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
    let headers = ["LABEL ID", "REP", "EXERCISE", "STATUS", "OVERALL", "SOURCE", "TAGS"];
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
                str_field(l, "overall"),
                str_field(l, "source"),
                if tags.is_empty() { "-".into() } else { tags },
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_labels_tag(v: &Value, c: &Palette) -> String {
    let updated = v.get("updated").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
    let errors = v.get("errors").and_then(Value::as_array).cloned().unwrap_or_default();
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
    for k in ["total", "pending", "leased", "proposed", "accepted", "disputed", "gold"] {
        if let Some(val) = v.get(k) {
            out.push(format!("  {k:<10} {}", as_cell(val)));
        }
    }
    out.join("\n")
}

fn format_reps(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "reps");
    if rows.is_empty() {
        return c.dim("No rep task cards found. Run: motions reps propose --wait").to_string();
    }
    let headers = ["REP ID", "VIDEO", "EXERCISE", "SPLIT", "RANGE_MS"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let s = r.pointer("/rep/start_ms").map(as_cell).unwrap_or_else(|| "-".into());
            let e = r.pointer("/rep/end_ms").map(as_cell).unwrap_or_else(|| "-".into());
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
    out.push(format!("  Exercise:   {}", str_field(profile, "exercise_id")));
    out.push(format!("  Title:      {}", str_field(profile, "title")));
    out.push(format!("  Version:    {}", str_field(profile, "rubric_version")));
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
                out.push(format!(
                    "    - {} ({:.1}%)",
                    str_field(d, "feature"),
                    pct
                ));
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
            let fc = r.get("faults").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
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
    let unhealthy = v.get("unhealthy_count").and_then(Value::as_u64).unwrap_or(0);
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
        .unwrap_or_else(|| v.get("current_version").and_then(Value::as_str).unwrap_or("-"));
    let latest = str_field(v, "latest_tag");
    let avail = v.get("update_available").and_then(Value::as_bool).unwrap_or(false);
    out.push(format!("  Installed:  v{cur}"));
    out.push(format!(
        "  Latest:     {}",
        if avail { c.amber(&latest) } else { c.green(&latest) }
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
    out.join("\n")
}

fn format_update_install(v: &Value, c: &Palette) -> String {
    let mut out = vec![c.bold("Update Install Result")];
    let dry = v.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let verified = v.get("verified_sha256").and_then(Value::as_bool).unwrap_or(false);
    out.push(format!("  Target:     {} ({})", str_field(v, "target"), str_field(v, "tag")));
    out.push(format!("  Asset:      {}", str_field(v, "asset_name")));
    out.push(format!(
        "  SHA-256:    {} ({})",
        if verified { c.green("verified") } else if dry { c.dim("dry-run") } else { c.red("unverified") },
        truncate(&str_field(v, "sha256"), 20)
    ));
    out.push(format!("  Action:     {}", str_field(v, "action_taken")));
    out.push(format!("  Next step:  {}", str_field(v, "next_step")));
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
                        format!("{pad}{}\n{}", c.amber(&format!("{k}:")), format_generic(val, c, indent + 2))
                    }
                    _ => format!("{pad}{:<width$} {}", format!("{k}:"), as_cell(val), width = max_k + 1),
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

fn render_table(headers: &[&str], rows: &[Vec<String>], c: &Palette, note: Option<String>) -> String {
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
        Some(format!("Showing from offset {offset} of {total} total (more available)."))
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
        assert!(text.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"), "{text}");
        assert!(text.contains("motions setup check"), "{text}");
        assert!(text.contains("motions setup python --cuda cuda --cuda-channel auto --wait"), "{text}");
        assert!(!text.contains("CUDA/MPS ready"), "{text}");
        assert!(!text.contains("(ready)"), "{text}");

        let pipeline = json!({
            "steps": [],
            "accelerator": acc
        });
        let status_text = format_human("status", ExitClass::Success, &pipeline, false);
        assert!(status_text.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"), "{status_text}");
        assert!(status_text.contains("motions setup check"), "{status_text}");
        assert!(status_text.contains("PyTorch is CPU-only — run Set Up Python Env with CUDA"), "{status_text}");

        let check = json!({
            "ok": true,
            "accelerator": acc,
            "python_training_ready": true,
            "gpu_available": false
        });
        let check_text = format_human("accelerator check", ExitClass::Success, &check, false);
        assert!(check_text.contains("Accelerator Check"), "{check_text}");
        assert!(check_text.contains("NVIDIA GeForce RTX 4070 · detected, not usable — PyTorch is CPU-only"), "{check_text}");
        assert!(check_text.contains("Self-test:"), "{check_text}");
        assert!(check_text.contains("Torch:") && check_text.contains("torch 2.16.0+cpu"), "{check_text}");
        assert!(check_text.contains("motions setup check"), "{check_text}");

        // setup status uses the health hint too.
        let setup_status = format_human("health", ExitClass::Success, &health, false);
        assert!(setup_status.contains("motions setup python --cuda cuda"), "{setup_status}");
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

        let status_text = format_human("status", ExitClass::Success, &json!({ "steps": [], "accelerator": mps }), false);
        assert!(status_text.contains("Apple M2 Pro · Metal ready"), "{status_text}");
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
        assert!(!text.contains("ready"), "must not claim usable when state is detected_not_usable: {text}");
    }
}
