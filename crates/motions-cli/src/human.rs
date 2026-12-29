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
        "videos list" => format_videos(value, &c, false),
        "testing list" => format_videos(value, &c, true),
        "testing eval" => format_testing_eval(value, &c),
        "models list" => format_models(value, &c),
        "models catalog" => format_catalog(value, &c),
        "jobs list" => format_jobs_list(value, &c),
        "jobs get" | "extract" | "reps propose" | "train" | "models download"
        | "label autolabel" | "testing extract" | "setup python" => format_job_or_started(value, &c),
        "runs list" => format_runs_list(value, &c),
        "labels list" | "label disputed" => format_labels(value, &c),
        "label summary" => format_label_summary(value, &c),
        "reps list" => format_reps(value, &c),
        "rubrics list" => format_rubrics(value, &c),
        "mcp status" => format_mcp_status(value, &c),
        "server status" => format_kv_card("Server Status", value, &c),
        "service status" => format_kv_card("Login Auto-Start Service", value, &c),
        "path status" => format_kv_card("CLI PATH Status", value, &c),
        "bundle verify" => format_kv_card("Bundle Verification", value, &c),
        "update check" => format_update_check(value, &c),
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
                .filter(|s| s.get("done").and_then(Value::as_bool) == Some(true))
                .count()
        })
        .unwrap_or(0);
    let total = steps.map(Vec::len).unwrap_or(0);
    out.push(format!(
        "{}  ({done_count}/{total} steps done)",
        c.bold("motions Pipeline Status")
    ));
    if let Some(arr) = steps {
        for step in arr {
            let done = step.get("done").and_then(Value::as_bool).unwrap_or(false);
            let title = step.get("label").or_else(|| step.get("title")).or_else(|| step.get("id")).and_then(Value::as_str).unwrap_or("-");
            let detail = step.get("summary").or_else(|| step.get("detail")).and_then(Value::as_str).unwrap_or("");
            let mark = if done {
                c.green("[x]")
            } else {
                c.dim("[ ]")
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
        let reason = next.get("reason").or_else(|| next.get("description")).and_then(Value::as_str).unwrap_or("");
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
        if let Some(gpu) = env.get("gpu_name").and_then(Value::as_str) {
            let gpu_ok = env.get("gpu_available").and_then(Value::as_bool).unwrap_or(false);
            let label = if gpu_ok {
                format!("{gpu} (ready)")
            } else {
                format!("{gpu} (detected; install CUDA PyTorch via `motions setup python`)")
            };
            out.push(format!("  GPU:           {label}"));
        }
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
    let headers = ["RUN ID", "ACTIVE", "WINNER", "SCORE", "STATUS", "GIT"];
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
            vec![
                id,
                if is_active { "*".into() } else { String::new() },
                str_field(r, "winner"),
                score,
                str_field(r, "status"),
                str_field(r, "git_commit"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
}

fn format_labels(v: &Value, c: &Palette) -> String {
    let rows = extract_array(v, "labels");
    if rows.is_empty() {
        return c.dim("No labels match this filter.").to_string();
    }
    let headers = ["LABEL ID", "REP", "EXERCISE", "STATUS", "OVERALL", "SOURCE"];
    let owned: Vec<Vec<String>> = rows
        .iter()
        .map(|l| {
            vec![
                str_field(l, "label_id"),
                str_field(l, "rep_id"),
                str_field(l, "exercise_id"),
                str_field(l, "status"),
                str_field(l, "overall"),
                str_field(l, "source"),
            ]
        })
        .collect();
    render_table(&headers, &owned, c, envelope_note(v))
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
        assert!(text.contains("(1/2 steps done)"));
        assert!(text.contains("[x] Seeing Model"));
        assert!(text.contains("motions videos import"));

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
}
