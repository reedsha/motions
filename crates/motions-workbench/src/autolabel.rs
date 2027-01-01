//! Step 5 Driver B — Built-in batch auto-labeler (`POST /api/jobs/autolabel`).
//!
//! Provider-agnostic vision LLM client over `ureq` (`openai_compat` and `gemini`),
//! versioned prompt (`PROMPT_VERSION = "v1"`), retries on 429/5xx, and submission
//! through the exact same `validate_submission` + consensus + persistence path as
//! `POST /api/label-tasks/{rep_id}/submit`.
//!
//! API keys are read from the environment by variable name and never logged.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use crate::evidence::{self, RepCardMetrics};
use crate::labeling::{
    SubmitFaultAnswer, SubmitLabelRequest, load_card_files, load_rubric_for, submit_validated_answer,
};
use crate::rubrics::{Rubric, RubricFault};
use crate::state::{
    AppState, FaultDecider, JobCancelHandle, JobStatus, LabelStatus, RepLabel, TaskLease, Verdict,
    now_ms,
};

/// Version of the built-in auto-labeler prompt template.
pub const PROMPT_VERSION: &str = "v1";

pub const DEFAULT_OPENAI_COMPAT_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
pub const DEFAULT_AUTOLABEL_ACTOR: &str = "agent:autolabel";

fn default_max_tasks() -> usize {
    50
}
fn default_max_retries() -> usize {
    2
}
fn default_delay_ms() -> u64 {
    200
}

/// Supported vision LLM providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmProvider {
    /// OpenAI-compatible `/chat/completions` API (OpenAI, OpenRouter, vLLM, Ollama, etc.).
    OpenAiCompat,
    /// Google Gemini `:generateContent` API.
    Gemini,
}

impl LlmProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiCompat => "openai_compat",
            Self::Gemini => "gemini",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenAiCompat => DEFAULT_OPENAI_COMPAT_BASE_URL,
            Self::Gemini => DEFAULT_GEMINI_BASE_URL,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai_compat" => Some(Self::OpenAiCompat),
            "gemini" => Some(Self::Gemini),
            _ => None,
        }
    }
}

/// JSON body for `POST /api/jobs/autolabel`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AutolabelRequest {
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub api_key_env: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub exercise_id: Option<String>,
    #[serde(default = "default_max_tasks")]
    pub max_tasks: usize,
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,
    #[serde(default = "default_delay_ms")]
    pub delay_ms: u64,
    /// Reviewer actor name recorded on leases and submissions (defaults to `agent:autolabel`).
    #[serde(default)]
    pub actor: Option<String>,
    /// AND-match tag filter: only lease cards whose video has every listed tag.
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Validated configuration for one auto-label run. Never derive `Debug` (holds API key).
pub struct ValidatedAutolabel {
    pub provider: LlmProvider,
    pub model: String,
    pub api_key: String,
    pub base_url: String,
    pub exercise_id: Option<String>,
    pub max_tasks: usize,
    pub max_retries: usize,
    pub delay_ms: u64,
    pub actor: String,
    pub tags: Vec<String>,
}

impl ValidatedAutolabel {
    /// Validates request fields and resolves the API key from `api_key_env`.
    /// Never returns or formats the API key in error strings.
    pub fn from_request(req: &AutolabelRequest) -> Result<Self, String> {
        let provider = LlmProvider::parse(&req.provider).ok_or_else(|| {
            format!(
                "provider must be 'openai_compat' or 'gemini' (got '{}')",
                req.provider
            )
        })?;
        let model = req.model.trim().to_string();
        if model.is_empty() {
            return Err("model must not be empty".to_string());
        }
        let env_name = req.api_key_env.trim();
        if env_name.is_empty() {
            return Err("api_key_env must not be empty (name of the environment variable holding the API key)".to_string());
        }
        if req.max_tasks == 0 {
            return Err("max_tasks must be >= 1 (got 0)".to_string());
        }
        let api_key = std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                format!(
                    "environment variable '{env_name}' is unset or empty; set it to your API key before starting autolabel"
                )
            })?;
        let base_url = req
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(provider.default_base_url())
            .trim_end_matches('/')
            .to_string();
        let exercise_id = req
            .exercise_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let actor = req
            .actor
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_AUTOLABEL_ACTOR)
            .to_string();
        let tags = crate::profiles::normalize_and_validate_tags(&req.tags)?;

        Ok(Self {
            provider,
            model,
            api_key,
            base_url,
            exercise_id,
            max_tasks: req.max_tasks,
            max_retries: req.max_retries,
            delay_ms: req.delay_ms,
            actor,
            tags,
        })
    }
}

// ---------------------------------------------------------------------------
// Versioned prompt builder
// ---------------------------------------------------------------------------

/// Returns `(system_prompt, user_prompt)` deterministically for `task.json`.
pub fn build_label_prompt(
    task_json: &Value,
    rubric: Option<&Rubric>,
    card_metrics: Option<&RepCardMetrics>,
) -> (String, String) {
    let num_keyframes = card_metrics
        .map(|cm| cm.keyframes.len())
        .filter(|n| *n > 0)
        .unwrap_or(9);

    let system = format!(
        "You are a meticulous physiotherapy movement-form reviewer labeling one exercise repetition \
         from pre-rendered evidence images.\n\
         Image inputs (in order):\n\
         1. grid.png — keyframe montage; each tile is numbered 1..={num_keyframes} and shows phase, time, and angles.\n\
         2. chart.png — joint angle curves over the rep with keyframe tiles marked.\n\
         3. reference.png (if attached) — keyframe grid of a reference good repetition of the same exercise for side-by-side comparison.\n\
         Rules you MUST follow:\n\
         - REASON FIRST: inspect the keyframes and write a specific, concrete visual `reason` (at least 5 characters) \
         describing what you see and citing tile number(s) BEFORE choosing the verdict. Never use generic one-word reasons.\n\
         - Verdicts are only 'yes' (fault is present), 'no' (fault is absent), or 'cant_tell'.\n\
         - 'yes' REQUIRES `evidence_frame`: the integer tile number (1..={num_keyframes}) where the fault is clearest.\n\
         - EXPLICIT CANT_TELL RULE: use 'cant_tell' whenever the fault cannot be judged reliably from these images \
         (wrong camera view, person cropped out of frame, occlusion, poor lighting, or unclear motion). Prefer 'cant_tell' \
         over guessing. 'cant_tell' does NOT require evidence_frame (use null).\n\
         - `confidence` must be a number between 0.0 and 1.0.\n\
         - DO NOT vote on code-decided faults (decided_by = 'code'): Rust code already measured them. Only answer the \
         LLM fault IDs explicitly listed in `llm_faults_to_answer`, with exactly one entry per listed fault ID.\n\
         - `overall` must be 'good' or 'needs_work'. Never output 'overall': 'good' if any pre-computed code fault has \
         verdict 'yes' (that contradicts code measurements and gets flagged). If boundaries cut off part of the rep, \
         set `boundaries_ok` to false (otherwise true).\n\
         - Output ONLY a single JSON object matching the schema in the user message (no extra commentary)."
    );

    let exercise_id = task_json
        .get("exercise_id")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let rep_id = task_json.get("rep_id").and_then(Value::as_str).unwrap_or("");
    let camera_view = task_json
        .get("camera_view")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let card_sha = task_json
        .get("card_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");

    // Rubric header / version / code faults.
    let rubric_embed = task_json.get("rubric").filter(|v| !v.is_null());
    let rubric_version = rubric
        .map(|r| r.rubric_version.clone())
        .or_else(|| {
            rubric_embed
                .and_then(|r| r.get("rubric_version"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_default();

    let code_faults: Vec<Value> = rubric_embed
        .and_then(|r| r.get("code_faults"))
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            rubric.and_then(|r| {
                card_metrics.map(|cm| {
                    crate::rubrics::evaluate_code_faults(r, &cm.rep, &cm.metrics)
                        .into_iter()
                        .map(|cf| serde_json::to_value(cf).unwrap_or(Value::Null))
                        .collect()
                })
            })
        })
        .unwrap_or_default();

    // Collect LLM faults to answer (id, title, description, views, focus phases, cross-check).
    let camera_view_opt = task_json.get("camera_view").and_then(Value::as_str);
    let mut llm_fault_entries: Vec<Value> = Vec::new();
    let mut llm_ids: Vec<String> = Vec::new();
    if let Some(r) = rubric {
        for f in r.faults.iter().filter(|f| {
            f.decided_by == FaultDecider::Llm
                && f.auto_label_enabled
                && evidence::view_exclusion_for_fault(f, camera_view_opt).is_none()
        }) {
            llm_ids.push(f.id.clone());
            llm_fault_entries.push(rubric_fault_prompt_json(f));
        }
    } else if let Some(re) = rubric_embed {
        let allowed_ids: BTreeSet<String> = re
            .get("llm_faults_to_answer")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        for id in &allowed_ids {
            llm_ids.push(id.clone());
        }
        if let Some(faults) = re.get("faults").and_then(Value::as_array) {
            for fv in faults {
                let is_llm_active = fv.get("decided_by").and_then(Value::as_str) == Some("llm")
                    && fv.get("auto_label_enabled").and_then(Value::as_bool).unwrap_or(true);
                let fid = fv.get("id").or_else(|| fv.get("fault_id")).and_then(Value::as_str);
                if is_llm_active
                    && fid.is_some_and(|id| allowed_ids.contains(id))
                {
                    llm_fault_entries.push(fv.clone());
                }
            }
        }
    }

    // Keyframe tile table (tile number, phase, timestamp_ms).
    let keyframes_info: Vec<Value> = card_metrics
        .map(|cm| {
            cm.keyframes
                .iter()
                .map(|kf| {
                    json!({
                        "tile": kf.tile,
                        "phase": format!("{:?}", kf.phase).to_lowercase(),
                        "timestamp_ms": kf.timestamp_ms,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let example_faults: Vec<Value> = llm_ids
        .iter()
        .map(|id| {
            json!({
                "fault_id": id,
                "verdict": "no",
                "confidence": 0.85,
                "evidence_frame": Value::Null,
                "reason": "Specific visual observation citing tile numbers goes here"
            })
        })
        .collect();
    let example_answer = json!({
        "overall": "good",
        "boundaries_ok": true,
        "notes": "Short overall summary of rep quality",
        "faults": example_faults,
    });

    let rep_summary = task_json.get("rep").cloned().unwrap_or(Value::Null);
    let not_sure = task_json.get("not_sure").cloned().unwrap_or(Value::Null);
    let has_reference = task_json
        .pointer("/files/reference")
        .and_then(Value::as_str)
        .is_some();

    let mut user = String::new();
    user.push_str(&format!(
        "Label this repetition.\n\
         - prompt_version: {PROMPT_VERSION}\n\
         - rep_id: {rep_id}\n\
         - exercise_id: {exercise_id}\n\
         - camera_view: {camera_view}\n\
         - rubric_version: {rubric_version}\n\
         - card_sha256: {card_sha}\n\
         - images attached: grid.png, chart.png{}\n\n",
        if has_reference { ", reference.png" } else { "" }
    ));
    user.push_str("Rep boundaries & primary angles (measured by code):\n");
    user.push_str(&serde_json::to_string_pretty(&rep_summary).unwrap_or_default());
    user.push_str("\n\nDeterministic 'not sure' flags from bridge code:\n");
    user.push_str(&serde_json::to_string_pretty(&not_sure).unwrap_or_default());

    if !keyframes_info.is_empty() {
        user.push_str("\n\nKeyframe tile index (use `tile` as `evidence_frame`):\n");
        user.push_str(&serde_json::to_string_pretty(&keyframes_info).unwrap_or_default());
    }

    user.push_str(
        "\n\nCODE-DECIDED FAULTS (already measured by Rust code — do NOT include these fault_ids in `faults`):\n",
    );
    if code_faults.is_empty() {
        user.push_str("(none)\n");
    } else {
        for cf in &code_faults {
            user.push_str("- ");
            user.push_str(&serde_json::to_string(cf).unwrap_or_default());
            user.push('\n');
        }
    }

    if let Some(re) = rubric_embed
        && let Some(na) = re.get("not_applicable_faults").and_then(Value::as_array)
        && !na.is_empty()
    {
        user.push_str("\nFAULTS EXCLUDED FOR THIS CAMERA VIEW (do NOT include these fault_ids in `faults`):\n");
        user.push_str(&serde_json::to_string_pretty(na).unwrap_or_default());
        user.push('\n');
    }
    user.push_str("\nLLM FAULTS YOU MUST JUDGE (`llm_faults_to_answer` — one `faults` entry per ID below):\n");
    user.push_str(
        &serde_json::to_string_pretty(&llm_ids).unwrap_or_else(|_| "[]".to_string()),
    );
    user.push_str("\nRubric details for each LLM fault:\n");
    user.push_str(
        &serde_json::to_string_pretty(&llm_fault_entries).unwrap_or_else(|_| "[]".to_string()),
    );

    user.push_str(
        "\n\nREQUIRED JSON ANSWER SCHEMA (fill real values; `faults` must contain EVERY llm_faults_to_answer ID and no code fault IDs):\n",
    );
    user.push_str(&serde_json::to_string_pretty(&example_answer).unwrap_or_default());

    (system, user)
}

fn rubric_fault_prompt_json(f: &RubricFault) -> Value {
    let mut v = json!({
        "fault_id": f.id,
        "title": f.title,
        "description": f.description,
        "required_views": f.required_views,
        "focus_phases": f.focus_phases,
    });
    if let Some(rule) = &f.code_rule {
        v["cross_check_note"] = json!(format!(
            "Answers on this fault are cross-checked against code metric '{}' ({} threshold {}): avoid contradicting clear measurements.",
            rule.metric,
            rule.op.as_str(),
            rule.threshold
        ));
    }
    v
}

// ---------------------------------------------------------------------------
// JSON extractor
// ---------------------------------------------------------------------------

/// Strips optional markdown code fences (` ```json ... ``` `) and surrounding chatter.
pub fn strip_markdown_fences(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("```") {
        // Drop opening fence info line (e.g. ```json).
        s = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        s = s.trim_end();
        if let Some(without) = s.strip_suffix("```") {
            s = without.trim_end();
        }
    }
    s.trim().to_string()
}

/// Parses an LLM text response into a `SubmitLabelRequest` for `task_json` / `model`,
/// filling provenance defaults (`prompt_version`, `rubric_version`, `card_sha256`) and
/// preserving the untouched raw response text in `raw_response`.
pub fn extract_submit_request(
    raw_text: &str,
    task_json: &Value,
    model: &str,
    rubric: Option<&Rubric>,
) -> Result<SubmitLabelRequest, String> {
    let stripped = strip_markdown_fences(raw_text);
    let parsed: Value = match serde_json::from_str(&stripped) {
        Ok(v) => v,
        Err(first_err) => {
            // Fallback: extract outermost {...} span if the model added surrounding text.
            if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}'))
                && end > start
            {
                serde_json::from_str(&stripped[start..=end])
                    .map_err(|e| format!("no valid JSON object found in model response ({first_err}; {e})"))?
            } else {
                return Err(format!("model response is not valid JSON: {first_err}"));
            }
        }
    };
    if !parsed.is_object() {
        return Err("model JSON response must be an object".to_string());
    }

    let overall = parsed
        .get("overall")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let faults_arr = parsed
        .get("faults")
        .and_then(Value::as_array)
        .ok_or_else(|| "model JSON response is missing 'faults' array".to_string())?;

    let mut faults = Vec::with_capacity(faults_arr.len());
    for (i, fv) in faults_arr.iter().enumerate() {
        let fault_id = fv
            .get("fault_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if fault_id.is_empty() {
            return Err(format!("faults[{i}].fault_id is missing or empty"));
        }
        let vraw = fv
            .get("verdict")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let verdict = match vraw.as_str() {
            "yes" => Verdict::Yes,
            "no" => Verdict::No,
            "cant_tell" | "cant tell" => Verdict::CantTell,
            other => {
                return Err(format!(
                    "faults[{i}] ('{fault_id}') has invalid verdict '{other}' (expected yes, no, or cant_tell)"
                ));
            }
        };
        let confidence = fv
            .get("confidence")
            .and_then(Value::as_f64)
            .map(|f| f as f32)
            .unwrap_or(0.5);
        let evidence_frame = fv.get("evidence_frame").and_then(|v| {
            v.as_u64()
                .map(|n| n as usize)
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<usize>().ok()))
        });
        let reason = fv
            .get("reason")
            .or_else(|| fv.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        faults.push(SubmitFaultAnswer {
            fault_id,
            verdict,
            confidence,
            evidence_frame,
            reason,
        });
    }

    let rubric_version = parsed
        .get("rubric_version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            task_json
                .pointer("/rubric/rubric_version")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| rubric.map(|r| r.rubric_version.clone()))
        .unwrap_or_default();

    let card_sha256 = parsed
        .get("card_sha256")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            task_json
                .get("card_sha256")
                .and_then(Value::as_str)
                .map(str::to_string)
        });

    Ok(SubmitLabelRequest {
        actor: None,
        model: model.to_string(),
        prompt_version: PROMPT_VERSION.to_string(),
        rubric_version,
        card_sha256,
        boundaries_ok: parsed
            .get("boundaries_ok")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        overall,
        faults,
        notes: parsed
            .get("notes")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        raw_response: Some(Value::String(raw_text.to_string())),
    })
}

// ---------------------------------------------------------------------------
// Provider HTTP client (ureq, provider-agnostic)
// ---------------------------------------------------------------------------

struct ProviderCallConfig {
    provider: LlmProvider,
    model: String,
    base_url: String,
    api_key: String,
}

impl std::fmt::Debug for ProviderCallConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderCallConfig")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

struct ProviderError {
    retryable: bool,
    /// True for job-wide configuration errors (401/403/404) where continuing to the next
    /// task card would only burn repeated failing API calls.
    fatal_for_job: bool,
    message: String,
}

struct TaskFailure {
    message: String,
    abort_job: bool,
}

fn percent_encode_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Removes any occurrence of the secret (raw or URL-encoded) from log/error text.
pub fn redact_secret(text: &str, secret: &str) -> String {
    let mut out = text.to_string();
    if !secret.is_empty() {
        out = out.replace(secret, "***REDACTED***");
        let enc = percent_encode_component(secret);
        if enc != secret {
            out = out.replace(&enc, "***REDACTED***");
        }
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let cut: String = s.chars().take(max_chars).collect();
    format!("{cut}...")
}

fn build_provider_request_body(
    cfg: &ProviderCallConfig,
    system: &str,
    user: &str,
    images: &[(String, Vec<u8>)],
) -> (String, Value) {
    match cfg.provider {
        LlmProvider::OpenAiCompat => {
            let mut content = vec![json!({ "type": "text", "text": user })];
            for (_, bytes) in images {
                content.push(json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/png;base64,{}", STANDARD.encode(bytes)) }
                }));
            }
            let body = json!({
                "model": cfg.model,
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": content }
                ]
            });
            let url = format!("{}/chat/completions", cfg.base_url);
            (url, body)
        }
        LlmProvider::Gemini => {
            let mut parts = vec![json!({ "text": user })];
            for (_, bytes) in images {
                parts.push(json!({
                    "inline_data": { "mime_type": "image/png", "data": STANDARD.encode(bytes) }
                }));
            }
            let body = json!({
                "systemInstruction": { "parts": [ { "text": system } ] },
                "contents": [ { "role": "user", "parts": parts } ],
                "generationConfig": { "responseMimeType": "application/json" }
            });
            let url = format!(
                "{}/models/{}:generateContent",
                cfg.base_url,
                percent_encode_component(&cfg.model)
            );
            (url, body)
        }
    }
}

fn extract_text_from_provider_response(provider: LlmProvider, v: &Value) -> Option<String> {
    match provider {
        LlmProvider::OpenAiCompat => {
            let content = v.pointer("/choices/0/message/content")?;
            if let Some(s) = content.as_str() {
                return Some(s.to_string());
            }
            if let Some(arr) = content.as_array() {
                let parts: Vec<&str> = arr
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect();
                if !parts.is_empty() {
                    return Some(parts.join("\n"));
                }
            }
            None
        }
        LlmProvider::Gemini => {
            let parts = v.pointer("/candidates/0/content/parts")?.as_array()?;
            let texts: Vec<&str> = parts
                .iter()
                .filter(|p| p.get("thought").and_then(Value::as_bool) != Some(true))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n"))
            }
        }
    }
}

fn call_provider_once(
    agent: &ureq::Agent,
    cfg: &ProviderCallConfig,
    system: &str,
    user: &str,
    images: &[(String, Vec<u8>)],
) -> Result<String, ProviderError> {
    let (url, body) = build_provider_request_body(cfg, system, user, images);
    let payload = body.to_string();

    let result = match cfg.provider {
        LlmProvider::OpenAiCompat => agent
            .post(&url)
            .header("Authorization", &format!("Bearer {}", cfg.api_key))
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .send(payload.as_bytes()),
        LlmProvider::Gemini => agent
            .post(&url)
            .query("key", cfg.api_key.as_str())
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .send(payload.as_bytes()),
    };

    let mut resp = result.map_err(|e| ProviderError {
        retryable: true,
        fatal_for_job: false,
        message: truncate_chars(
            &redact_secret(&format!("provider transport error: {e}"), &cfg.api_key),
            600,
        ),
    })?;

    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .with_config()
        .limit(16 * 1024 * 1024)
        .read_to_string()
        .map_err(|e| ProviderError {
            retryable: true,
            fatal_for_job: false,
            message: truncate_chars(
                &redact_secret(&format!("failed reading provider response body: {e}"), &cfg.api_key),
                600,
            ),
        })?;

    if (200..300).contains(&status) {
        let val: Value = serde_json::from_str(&text).map_err(|e| ProviderError {
            retryable: true,
            fatal_for_job: false,
            message: truncate_chars(
                &format!("provider returned non-JSON body on HTTP {status}: {e}"),
                600,
            ),
        })?;
        extract_text_from_provider_response(cfg.provider, &val).ok_or_else(|| {
            let snippet = truncate_chars(&redact_secret(&text, &cfg.api_key), 400);
            ProviderError {
                retryable: true,
                fatal_for_job: false,
                message: format!("provider HTTP {status} missing expected completion text field: {snippet}"),
            }
        })
    } else {
        let retryable = status == 429 || (500..600).contains(&status);
        let fatal_for_job = matches!(status, 401 | 403 | 404);
        let snippet = truncate_chars(&redact_secret(&text, &cfg.api_key), 400);
        Err(ProviderError {
            retryable,
            fatal_for_job,
            message: format!("provider HTTP {status}: {snippet}"),
        })
    }
}

// ---------------------------------------------------------------------------
// Remaining-queue estimate
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn count_remaining_for_reviewer(
    cards: &[Value],
    labels: &[RepLabel],
    leases: &BTreeMap<String, TaskLease>,
    actor: &str,
    model: &str,
    exercise_id: Option<&str>,
    tags: &[String],
    video_tags: &BTreeMap<String, Vec<String>>,
    exclude: &BTreeSet<String>,
) -> usize {
    let now = now_ms();
    let mut count = 0usize;
    for card in cards {
        let Some(rep_id) = card.get("rep_id").and_then(Value::as_str) else {
            continue;
        };
        if exclude.contains(rep_id) {
            continue;
        }
        let Some(ex) = card.get("exercise_id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(want) = exercise_id.filter(|s| !s.trim().is_empty())
            && ex != want
        {
            continue;
        }
        let label = labels.iter().find(|l| l.rep_id.as_deref() == Some(rep_id));
        if !tags.is_empty() {
            let vid = card.get("video_id").and_then(Value::as_str).unwrap_or("");
            let mut present: BTreeSet<&str> = video_tags
                .get(vid)
                .map(|v| v.iter().map(String::as_str).collect())
                .unwrap_or_default();
            if let Some(label) = label {
                for tag in &label.tags {
                    present.insert(tag.as_str());
                }
            }
            if !tags.iter().all(|tag| present.contains(tag.as_str())) {
                continue;
            }
        }
        if matches!(
            label.map(|l| l.status),
            Some(LabelStatus::Accepted | LabelStatus::Disputed | LabelStatus::Gold)
        ) {
            continue;
        }
        let card_sha = card.get("card_sha256").and_then(Value::as_str).unwrap_or("");
        let already_voted = label.is_some_and(|l| {
            l.submissions
                .iter()
                .any(|s| s.actor == actor && s.model == model && s.card_sha256 == card_sha)
        });
        if already_voted {
            continue;
        }
        if leases
            .get(rep_id)
            .is_some_and(|l| l.expires_at_ms > now && !(l.actor == actor && l.model == model))
        {
            continue;
        }
        count += 1;
    }
    count
}

// ---------------------------------------------------------------------------
// Background job & HTTP handler
// ---------------------------------------------------------------------------

fn bad_request(msg: impl Into<String>) -> Response {
    let m = msg.into();
    (StatusCode::BAD_REQUEST, Json(json!({ "error": m }))).into_response()
}

/// `POST /api/jobs/autolabel` — validates config fast (400 on bad input) and spawns a
/// `kind: "autolabel"` background job.
pub async fn start_autolabel_job(State(state): State<AppState>, body: axum::body::Bytes) -> Response {
    let req: AutolabelRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        return bad_request("request body must be a JSON object with provider, model, api_key_env, max_tasks");
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return bad_request(format!("invalid autolabel request body: {e}")),
        }
    };

    let cfg = match ValidatedAutolabel::from_request(&req) {
        Ok(c) => c,
        Err(msg) => return bad_request(msg),
    };

    let scope = format!("autolabel:{}:{}", cfg.actor, cfg.model);
    let (job_id, scope_guard) = match state.try_create_exclusive_job("autolabel", scope).await {
        Ok(pair) => pair,
        Err(active_job_id) => {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": format!(
                        "An autolabel job for ({}, {}) is already running (job_id: {active_job_id})",
                        cfg.actor, cfg.model
                    ),
                    "active_job_id": active_job_id,
                })),
            )
                .into_response();
        }
    };
    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    tokio::spawn(async move {
        let cancel = scope_guard.cancel_handle();
        let _guard = scope_guard;
        run_autolabel_job(state_bg, job_id_bg, cfg, cancel).await;
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({ "job_id": job_id, "kind": "autolabel" })),
    )
        .into_response()
}

async fn run_autolabel_job(
    state: AppState,
    job_id: String,
    cfg: ValidatedAutolabel,
    cancel: JobCancelHandle,
) {
    state
        .push_job_log(
            &job_id,
            JobStatus::Running,
            0.0,
            format!(
                "Starting autolabel run: provider={}, model={}, max_tasks={}, max_retries={}, prompt_version={}",
                cfg.provider.as_str(),
                cfg.model,
                cfg.max_tasks,
                cfg.max_retries,
                PROMPT_VERSION
            ),
        )
        .await;

    let agent_config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(15)))
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_per_call(Some(Duration::from_secs(180)))
        .build();
    let agent = ureq::Agent::new_with_config(agent_config);
    let call_cfg = ProviderCallConfig {
        provider: cfg.provider,
        model: cfg.model.clone(),
        base_url: cfg.base_url.clone(),
        api_key: cfg.api_key.clone(),
    };

    let mut seen_rep_ids: BTreeSet<String> = BTreeSet::new();
    let mut labeled = 0usize;
    let mut failed = 0usize;
    let mut attempts = 0usize;
    let mut aborted_reason: Option<String> = None;
    let mut last_failure: Option<String> = None;

    while attempts < cfg.max_tasks {
        if cancel.is_cancelled() {
            break;
        }
        let leased = match crate::labeling::lease_one_task_excluding(
            &state,
            &cfg.actor,
            &cfg.model,
            cfg.exercise_id.clone(),
            &cfg.tags,
            &seen_rep_ids,
        )
        .await
        {
            Ok(Some(l)) => l,
            Ok(None) => {
                // Queue for this reviewer is empty — stop cleanly.
                break;
            }
            Err(e) => {
                state
                    .fail_job(&job_id, format!("failed to lease label task: {e}"))
                    .await;
                return;
            }
        };

        attempts += 1;
        let rep_id = leased.lease.rep_id.clone();
        seen_rep_ids.insert(rep_id.clone());

        let outcome: Result<String, TaskFailure> =
            process_one_task(&state, &agent, &call_cfg, &cfg, &rep_id, &leased.task_json).await;

        match outcome {
            Ok(status_str) => {
                labeled += 1;
                let remaining = remaining_for_job(&state, &cfg, &seen_rep_ids).await;
                state
                    .push_job_log(
                        &job_id,
                        JobStatus::Running,
                        (labeled + failed) as f32 / cfg.max_tasks as f32 * 0.98,
                        format!(
                            "rep {rep_id}: submitted vote -> status '{status_str}' | labeled {labeled}, failed {failed}, remaining {remaining}"
                        ),
                    )
                    .await;
            }
            Err(failure) => {
                failed += 1;
                // Release our lease so another reviewer can try this rep right away.
                {
                    let mut leases = state.label_leases.write().await;
                    leases.retain(|rid, l| !(rid == &rep_id && l.actor == cfg.actor));
                }
                let remaining = remaining_for_job(&state, &cfg, &seen_rep_ids).await;
                let safe_err = redact_secret(&failure.message, &cfg.api_key);
                last_failure = Some(safe_err.clone());
                state
                    .push_job_log(
                        &job_id,
                        JobStatus::Running,
                        (labeled + failed) as f32 / cfg.max_tasks as f32 * 0.98,
                        format!(
                            "rep {rep_id}: FAILED ({safe_err}) | labeled {labeled}, failed {failed}, remaining {remaining}"
                        ),
                    )
                    .await;
                if failure.abort_job {
                    aborted_reason = Some(format!(
                        "Aborting autolabel early after fatal provider error: {safe_err}"
                    ));
                    break;
                }
            }
        }

        if attempts < cfg.max_tasks && cfg.delay_ms > 0 {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(cfg.delay_ms)) => {}
                _ = cancel.cancelled() => { break; }
            }
        }
    }

    let remaining = remaining_for_job(&state, &cfg, &seen_rep_ids).await;
    let was_cancelled = cancel.is_cancelled();
    state
        .set_job_stats(
            &job_id,
            json!({
                "labeled": labeled,
                "failed": failed,
                "remaining": remaining,
                "aborted_early": aborted_reason.is_some(),
                "cancelled": was_cancelled,
            }),
        )
        .await;

    if was_cancelled {
        state
            .push_job_log(
                &job_id,
                JobStatus::Cancelled,
                1.0,
                format!(
                    "Autolabel cancelled after {labeled} labeled, {failed} failed, {remaining} remaining."
                ),
            )
            .await;
    } else if let Some(reason) = aborted_reason {
        state
            .fail_job(
                &job_id,
                format!(
                    "{reason} (labeled {labeled}, failed {failed}, remaining {remaining})"
                ),
            )
            .await;
    } else if labeled == 0 && failed > 0 {
        let detail = last_failure
            .map(|e| format!("; last error: {e}"))
            .unwrap_or_default();
        state
            .fail_job(
                &job_id,
                format!(
                    "autolabel labeled 0 tasks and failed {failed} (remaining {remaining}){detail}"
                ),
            )
            .await;
    } else {
        state
            .push_job_log(
                &job_id,
                JobStatus::Succeeded,
                1.0,
                format!("autolabel finished: labeled {labeled}, failed {failed}, remaining {remaining}"),
            )
            .await;
    }
}

async fn remaining_for_job(
    state: &AppState,
    cfg: &ValidatedAutolabel,
    seen: &BTreeSet<String>,
) -> usize {
    let (labels, video_tags, cards, leases) = {
        let idx = state.index.read().await;
        let labels = idx.labels.clone();
        let video_tags: BTreeMap<String, Vec<String>> = idx
            .videos
            .iter()
            .map(|v| (v.video_id.clone(), v.tags.clone()))
            .collect();
        drop(idx);
        let leases = state.label_leases.read().await.clone();
        let data_dir = state.data_dir.clone();
        let cards = tokio::task::spawn_blocking(move || {
            evidence::list_task_cards(&data_dir, None).unwrap_or_default()
        })
        .await
        .unwrap_or_default();
        (labels, video_tags, cards, leases)
    };
    count_remaining_for_reviewer(
        &cards,
        &labels,
        &leases,
        &cfg.actor,
        &cfg.model,
        cfg.exercise_id.as_deref(),
        &cfg.tags,
        &video_tags,
        seen,
    )
}

async fn process_one_task(
    state: &AppState,
    agent: &ureq::Agent,
    call_cfg: &ProviderCallConfig,
    cfg: &ValidatedAutolabel,
    rep_id: &str,
    leased_task_json: &Value,
) -> Result<String, TaskFailure> {
    let task_err = |message: String| TaskFailure {
        message,
        abort_job: false,
    };
    let (task_val, task, card_metrics) = load_card_files(state.data_dir.clone(), rep_id.to_string())
        .await
        .map_err(|e| task_err(format!("cannot load task card files: {e}")))?;
    let task_json = if task_val.is_object() { task_val } else { leased_task_json.clone() };

    let rubric = load_rubric_for(state, &task.exercise_id)
        .await
        .map_err(|e| task_err(format!("cannot load rubric: {e}")))?;

    // Read card images from disk (same files served at /api/label-tasks/{rep_id}/files/...).
    let card_dir = state.data_dir.join("label_tasks").join(rep_id);
    let grid_bytes = tokio::fs::read(card_dir.join("grid.png"))
        .await
        .map_err(|e| task_err(format!("cannot read grid.png for '{rep_id}': {e}")))?;
    let chart_bytes = tokio::fs::read(card_dir.join("chart.png"))
        .await
        .map_err(|e| task_err(format!("cannot read chart.png for '{rep_id}': {e}")))?;
    let mut images: Vec<(String, Vec<u8>)> = vec![
        ("grid.png".to_string(), grid_bytes),
        ("chart.png".to_string(), chart_bytes),
    ];
    if (task.files.reference.is_some() || card_dir.join("reference.png").is_file())
        && let Ok(ref_bytes) = tokio::fs::read(card_dir.join("reference.png")).await
    {
        images.push(("reference.png".to_string(), ref_bytes));
    }

    let (system, user) = build_label_prompt(&task_json, rubric.as_ref(), Some(&card_metrics));

    let mut last_err = "no attempts made".to_string();
    for attempt in 0..=cfg.max_retries {
        let sys_c = system.clone();
        let user_c = user.clone();
        let imgs_c = images.clone();
        let agent_c = agent.clone();
        let cfg_c = ProviderCallConfig {
            provider: call_cfg.provider,
            model: call_cfg.model.clone(),
            base_url: call_cfg.base_url.clone(),
            api_key: call_cfg.api_key.clone(),
        };

        let call_res =
            tokio::task::spawn_blocking(move || call_provider_once(&agent_c, &cfg_c, &sys_c, &user_c, &imgs_c))
                .await;

        let raw_text = match call_res {
            Ok(Ok(text)) => text,
            Ok(Err(perr)) => {
                last_err = perr.message;
                if !perr.retryable || attempt == cfg.max_retries {
                    return Err(TaskFailure {
                        message: format!("after {} attempt(s): {last_err}", attempt + 1),
                        abort_job: perr.fatal_for_job,
                    });
                }
                backoff_sleep(cfg.delay_ms, attempt).await;
                continue;
            }
            Err(e) => {
                last_err = format!("LLM request task panicked/join error: {e}");
                if attempt == cfg.max_retries {
                    return Err(task_err(last_err));
                }
                backoff_sleep(cfg.delay_ms, attempt).await;
                continue;
            }
        };

        let mut sub_req = match extract_submit_request(&raw_text, &task_json, &cfg.model, rubric.as_ref()) {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("failed to parse model JSON answer: {e}");
                if attempt == cfg.max_retries {
                    return Err(task_err(last_err));
                }
                backoff_sleep(cfg.delay_ms, attempt).await;
                continue;
            }
        };
        sub_req.actor = Some(cfg.actor.clone());
        sub_req.model = cfg.model.clone();
        sub_req.prompt_version = PROMPT_VERSION.to_string();

        match submit_validated_answer(state, rep_id, &sub_req, &cfg.actor).await {
            Ok(resp) => {
                let status = resp
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("submitted")
                    .to_string();
                return Ok(status);
            }
            Err((code, body)) => {
                let detail = body
                    .get("validation_errors")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .take(4)
                            .collect::<Vec<_>>()
                            .join("; ")
                    })
                    .filter(|s| !s.is_empty())
                    .or_else(|| body.get("error").and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_else(|| body.to_string());
                last_err = format!("submit rejected (HTTP {}): {detail}", code.as_u16());
                if attempt == cfg.max_retries {
                    return Err(task_err(last_err));
                }
                backoff_sleep(cfg.delay_ms, attempt).await;
            }
        }
    }

    Err(task_err(last_err))
}

async fn backoff_sleep(base_delay_ms: u64, attempt: usize) {
    let base = base_delay_ms.clamp(100, 2000);
    let mult = 1u64 << (attempt.min(4) as u32);
    tokio::time::sleep(Duration::from_millis(base * mult)).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use motions_core::{AngleRange, KeyframePhase, PeakLeftRightDiff, RepMetrics, RepSegment, RepSmoothness, Split};
    use crate::evidence::{CardFiles, NotSureFlags, RepTaskCard, TiledKeyframe};

    fn sample_task_and_metrics() -> (RepTaskCard, RepCardMetrics) {
        let rep = RepSegment {
            index: 0,
            start_ms: 100,
            peak_ms: 600,
            end_ms: 1100,
            start_frame: 3,
            peak_frame: 18,
            end_frame: 33,
            primary_signal: "mean_knee_deg".to_string(),
            primary_min_deg: 92.0,
            primary_max_deg: 172.0,
        };
        let mut per_angle = BTreeMap::new();
        per_angle.insert(
            "torso_tilt_deg".to_string(),
            AngleRange { min: 5.0, max: 20.0, range: 15.0 },
        );
        let cm = RepCardMetrics {
            rep: rep.clone(),
            metrics: RepMetrics {
                duration_ms: 1000,
                descent_ms: 500,
                ascent_ms: 500,
                per_angle,
                left_right_diff_deg: PeakLeftRightDiff {
                    knee_deg: Some(3.0),
                    hip_deg: Some(2.0),
                    shoulder_deg: None,
                    elbow_deg: None,
                },
                smoothness: RepSmoothness {
                    direction_reversals: 1,
                    normalized_mean_abs_jerk: 0.8,
                },
                low_confidence_fraction: 0.0,
            },
            keyframes: (1..=9)
                .map(|tile| TiledKeyframe {
                    tile,
                    frame_index: (tile as u64 - 1) * 3,
                    timestamp_ms: 100 + (tile as u64 - 1) * 120,
                    phase: if tile == 5 { KeyframePhase::Peak } else { KeyframePhase::Start },
                })
                .collect(),
        };
        let rubrics_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rubrics");
        let rubric_json = evidence::build_task_rubric_json(
            &rubrics_dir,
            "squat",
            &rep,
            &cm.metrics,
        )
        .unwrap();
        let task = RepTaskCard {
            task_version: 1,
            rep_id: "vid_t_r0".to_string(),
            video_id: "vid_t".to_string(),
            exercise_id: "squat".to_string(),
            segment_kind: motions_core::SegmentKind::Cycle,
            person_id: "p1".to_string(),
            split: Split::Train,
            camera_view: None,
            dataset: None,
            licence: None,
            rep,
            files: CardFiles {
                grid: "grid.png".to_string(),
                chart: "chart.png".to_string(),
                metrics: "metrics.json".to_string(),
                clip: None,
                reference: Some("reference.png".to_string()),
            },
            not_sure: NotSureFlags {
                low_confidence_fraction: 0.0,
                reasons: vec![],
                missing_required_joints: false,
            },
            rubric: rubric_json,
            warnings: vec![],
            card_sha256: "sha_task_123".to_string(),
            generation_fingerprint: None,
        };
        (task, cm)
    }

    #[test]
    fn prompt_builder_includes_rubric_code_faults_schema_and_cant_tell_rule() {
        let (task, cm) = sample_task_and_metrics();
        let task_val = serde_json::to_value(&task).unwrap();
        let rubric = crate::rubrics::load_rubric(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rubrics"),
            "squat",
        )
        .unwrap()
        .unwrap();

        let (sys, user) = build_label_prompt(&task_val, Some(&rubric), Some(&cm));
        assert_eq!(PROMPT_VERSION, "v1");
        assert!(sys.contains("REASON FIRST"));
        assert!(sys.contains("CANT_TELL"));
        assert!(sys.contains("evidence_frame"));
        assert!(user.contains("knee_valgus"));
        assert!(user.contains("heel_lift"));
        assert!(user.contains("shallow_depth"));
        assert!(user.contains("1.0.0"));
        assert!(user.contains("sha_task_123"));
        assert!(user.contains("reference.png"));

        // Deterministic across calls.
        let (sys2, user2) = build_label_prompt(&task_val, Some(&rubric), Some(&cm));
        assert_eq!(sys, sys2);
        assert_eq!(user, user2);
    }

    #[test]
    fn json_extractor_handles_fences_fills_defaults_and_preserves_raw() {
        let (task, _) = sample_task_and_metrics();
        let task_val = serde_json::to_value(&task).unwrap();
        let inner = json!({
            "overall": "needs_work",
            "faults": [
                {"fault_id": "knee_valgus", "verdict": "yes", "confidence": 0.91, "evidence_frame": 5, "reason": "Left knee caves inward on tile 5"},
                {"fault_id": "heel_lift", "verdict": "no", "confidence": 0.8, "reason": "Heels planted"},
                {"fault_id": "rounded_back", "verdict": "cant_tell", "reason": "Lumbar curve occluded"}
            ]
        })
        .to_string();
        let fenced = format!("Here is my judgment:\n```json\n{inner}\n```\n");
        let req = extract_submit_request(&fenced, &task_val, "test-model", None).expect("parse fenced");
        assert_eq!(req.model, "test-model");
        assert_eq!(req.prompt_version, "v1");
        assert_eq!(req.rubric_version, "1.0.0");
        assert_eq!(req.card_sha256.as_deref(), Some("sha_task_123"));
        assert_eq!(req.overall, "needs_work");
        assert_eq!(req.faults.len(), 3);
        assert_eq!(req.faults[0].verdict, Verdict::Yes);
        assert_eq!(req.faults[0].evidence_frame, Some(5));
        assert_eq!(req.faults[2].verdict, Verdict::CantTell);
        assert_eq!(req.raw_response.as_ref().and_then(Value::as_str), Some(fenced.as_str()));

        // Plain JSON without fences works too.
        let req2 = extract_submit_request(&inner, &task_val, "m2", None).expect("parse plain");
        assert_eq!(req2.faults.len(), 3);

        // Bad verdict string rejected cleanly.
        let bad = inner.replace("\"yes\"", "\"maybe\"");
        assert!(extract_submit_request(&bad, &task_val, "m3", None).is_err());
    }

    #[test]
    fn provider_request_bodies_and_urls_match_expected_shapes() {
        let images = vec![("grid.png".to_string(), vec![1u8, 2, 3])];
        let oa_cfg = ProviderCallConfig {
            provider: LlmProvider::OpenAiCompat,
            model: "gpt-test".to_string(),
            base_url: "http://127.0.0.1:9999/v1".to_string(),
            api_key: "sk-secret-xyz".to_string(),
        };
        let (url, body) = build_provider_request_body(&oa_cfg, "SYS", "USER", &images);
        assert_eq!(url, "http://127.0.0.1:9999/v1/chat/completions");
        assert_eq!(body["response_format"]["type"], json!("json_object"));
        assert_eq!(body["messages"][0]["role"], json!("system"));
        assert_eq!(
            body["messages"][1]["content"][1]["image_url"]["url"],
            json!(format!("data:image/png;base64,{}", STANDARD.encode([1u8, 2, 3])))
        );

        let gm_cfg = ProviderCallConfig {
            provider: LlmProvider::Gemini,
            model: "gemini-2.5-flash".to_string(),
            base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
            api_key: "gm-secret".to_string(),
        };
        let (gurl, gbody) = build_provider_request_body(&gm_cfg, "SYS", "USER", &images);
        assert_eq!(
            gurl,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        );
        assert_eq!(gbody["generationConfig"]["responseMimeType"], json!("application/json"));
        assert_eq!(
            gbody["contents"][0]["parts"][1]["inline_data"]["mime_type"],
            json!("image/png")
        );
        assert_eq!(
            gbody["contents"][0]["parts"][1]["inline_data"]["data"],
            json!(STANDARD.encode([1u8, 2, 3]))
        );
    }

    #[test]
    fn redaction_and_validation_never_expose_secrets() {
        let secret = "sk-live-abc123+/=";
        let text = format!("request to https://x/models/m:key={} failed with key {}", percent_encode_component(secret), secret);
        let red = redact_secret(&text, secret);
        assert!(!red.contains(secret));
        assert!(!red.contains(&percent_encode_component(secret)));
        assert!(red.contains("***REDACTED***"));

        // Fail fast cases that do not touch env:
        let base = AutolabelRequest {
            provider: "openai_compat".to_string(),
            model: "m".to_string(),
            api_key_env: "MOTIONS_DEFINITELY_UNSET_AUTOLABEL_ENV_9Z".to_string(),
            base_url: None,
            exercise_id: None,
            max_tasks: 1,
            max_retries: 0,
            delay_ms: 0,
            actor: None,
            tags: Vec::new(),
        };
        assert!(ValidatedAutolabel::from_request(&base).is_err());
        let mut bad_env = base.clone();
        bad_env.api_key_env = "".to_string();
        assert!(ValidatedAutolabel::from_request(&bad_env).is_err());
        let mut bad_model = base.clone();
        bad_model.model = "  ".to_string();
        assert!(ValidatedAutolabel::from_request(&bad_model).is_err());
        let mut bad_max = base.clone();
        bad_max.max_tasks = 0;
        assert!(ValidatedAutolabel::from_request(&bad_max).is_err());
        let mut bad_prov = base;
        bad_prov.provider = "anthropic".to_string();
        assert!(ValidatedAutolabel::from_request(&bad_prov).is_err());
    }

    #[test]
    fn count_remaining_helper_excludes_seen_and_voted() {
        let cards = vec![
            json!({"rep_id": "v_r0", "exercise_id": "squat", "card_sha256": "s0"}),
            json!({"rep_id": "v_r1", "exercise_id": "squat", "card_sha256": "s1"}),
            json!({"rep_id": "v_r2", "exercise_id": "squat", "card_sha256": "s2"}),
        ];
        let mut exclude = BTreeSet::new();
        exclude.insert("v_r0".to_string());
        let leases = BTreeMap::new();
        let n = count_remaining_for_reviewer(
            &cards,
            &[],
            &leases,
            "agent:autolabel",
            "m1",
            None,
            &[],
            &BTreeMap::new(),
            &exclude,
        );
        assert_eq!(n, 2);
    }
}
