//! Small blocking HTTP client for talking to a running `motions-workbench` server.

use std::io::Read as _;
use std::time::Duration;

use anyhow::bail;
use serde_json::{Map, Value, json};

use crate::autostart::{AutostartConfig, ensure_workbench_running};

/// Exit-code categories for the CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitClass {
    /// Command succeeded (HTTP 2xx or job succeeded).
    Success,
    /// Non-2xx API response, failed/timed-out job, or local input application error.
    ApiError,
    /// Invalid command-line usage (clap default exit code 2).
    Usage,
    /// Workbench server could not be reached over HTTP.
    Unreachable,
}

/// Maps an [`ExitClass`] to the process exit code.
pub fn exit_code(class: ExitClass) -> i32 {
    match class {
        ExitClass::Success => 0,
        ExitClass::ApiError => 1,
        ExitClass::Usage => 2,
        ExitClass::Unreachable => 3,
    }
}

/// Sets an existing dotted key (for example `bridge.window.duration_ms`) in a JSON object.
pub fn set_dotted_key(target: &mut Value, dotted: &str, value: Value) -> anyhow::Result<()> {
    let parts: Vec<&str> = dotted.split('.').collect();
    if dotted.trim().is_empty() || parts.iter().any(|p| p.trim().is_empty()) {
        bail!("invalid dotted setting key '{dotted}'");
    }
    set_dotted_inner(target, &parts, dotted, value)
}

fn set_dotted_inner(
    cur: &mut Value,
    parts: &[&str],
    full_key: &str,
    value: Value,
) -> anyhow::Result<()> {
    if parts.len() == 1 {
        let Some(obj) = cur.as_object_mut() else {
            bail!("unknown setting key '{full_key}': parent is not an object");
        };
        let leaf = parts[0];
        let Some(existing) = obj.get(leaf) else {
            bail!("unknown setting key '{full_key}'");
        };
        let actual_type = match &value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        match existing {
            Value::Object(_) => {
                bail!("setting key '{full_key}' refers to an object; set one of its leaf keys instead")
            }
            Value::Array(_) => {
                if !value.is_array() {
                    bail!("invalid type for setting '{full_key}': expected array, got {actual_type}");
                }
            }
            Value::Bool(_) => {
                if !value.is_boolean() {
                    bail!("invalid type for setting '{full_key}': expected boolean, got {actual_type}");
                }
            }
            Value::String(_) => {
                if !value.is_string() {
                    bail!("invalid type for setting '{full_key}': expected string, got {actual_type}");
                }
            }
            Value::Number(n) if n.is_i64() || n.is_u64() => {
                if !(value.is_i64() || value.is_u64()) {
                    bail!("invalid type for setting '{full_key}': expected integer, got {actual_type}");
                }
            }
            Value::Number(_) => {
                if !value.is_number() {
                    bail!("invalid type for setting '{full_key}': expected number, got {actual_type}");
                }
            }
            Value::Null => {}
        }
        obj.insert(leaf.to_string(), value);
        return Ok(());
    }
    let Some(next) = cur.get_mut(parts[0]) else {
        bail!(
            "unknown setting key '{full_key}': segment '{}' does not exist",
            parts[0]
        );
    };
    set_dotted_inner(next, &parts[1..], full_key, value)
}

/// HTTP methods used by the workbench API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Patch,
    Delete,
}

/// Error produced by an API call, already carrying the JSON document to print.
#[derive(Debug)]
pub enum ClientError {
    Api { status: u16, body: Value },
    Unreachable { message: String },
    Local { message: String },
}

impl ClientError {
    pub fn exit_class(&self) -> ExitClass {
        match self {
            Self::Api { .. } => ExitClass::ApiError,
            Self::Unreachable { .. } => ExitClass::Unreachable,
            Self::Local { .. } => ExitClass::ApiError,
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Self::Api { status, body } => api_error_json(*status, body),
            Self::Unreachable { message } => json!({
                "error": message,
                "status": Value::Null,
                "hint": "Run `motions ui` (opens the full browser UI), `motions serve --port 8765`, or set --server / MOTIONS_SERVER.",
            }),
            Self::Local { message } => json!({
                "error": message,
                "status": Value::Null,
            }),
        }
    }
}

/// Builds the standard `{"error": ..., "status": N}` document for a non-2xx response,
/// keeping any extra server-provided fields (such as a list of validation problems).
pub fn api_error_json(status: u16, body: &Value) -> Value {
    let mut obj = match body {
        Value::Object(map) => map.clone(),
        Value::String(text) if !text.trim().is_empty() => {
            let mut map = Map::new();
            map.insert("error".to_string(), Value::String(text.clone()));
            map
        }
        other => {
            let mut map = Map::new();
            map.insert("error".to_string(), other.clone());
            map
        }
    };
    obj.insert("status".to_string(), json!(status));
    Value::Object(obj)
}

/// Percent-encodes a single URL path segment.
pub fn encode_path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            _ => {
                out.push_str(&format!("%{byte:02X}"));
            }
        }
    }
    out
}

/// Blocking HTTP client that always attaches `X-Motions-Actor`.
pub struct Client {
    agent: ureq::Agent,
    server: std::sync::RwLock<String>,
    actor: String,
    autostart: Option<AutostartConfig>,
    dynamic_discovery: bool,
}

impl Client {
    pub fn new(server: &str, actor: &str) -> Self {
        Self::build(server, actor, None, false)
    }

    pub fn with_autostart(server: &str, actor: &str, autostart: AutostartConfig) -> Self {
        Self::build(server, actor, Some(autostart), false)
    }

    /// Creates a client that re-discovers `<data_dir>/server.json` (or starts a
    /// server on a free loopback port) whenever the current URL is unreachable.
    pub fn with_dynamic_autostart(server: &str, actor: &str, autostart: AutostartConfig) -> Self {
        Self::build(server, actor, Some(autostart), true)
    }

    fn build(
        server: &str,
        actor: &str,
        autostart: Option<AutostartConfig>,
        dynamic_discovery: bool,
    ) -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_resolve(Some(Duration::from_secs(10)))
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_per_call(Some(Duration::from_secs(120)))
            .build();
        Self {
            agent: ureq::Agent::new_with_config(config),
            server: std::sync::RwLock::new(server.trim().trim_end_matches('/').to_string()),
            actor: actor.to_string(),
            autostart,
            dynamic_discovery,
        }
    }

    pub fn autostart_enabled(&self) -> bool {
        self.autostart.as_ref().is_some_and(|c| c.enabled)
    }

    fn set_server(&self, url: &str) {
        if let Ok(mut guard) = self.server.write() {
            *guard = url.trim().trim_end_matches('/').to_string();
        }
    }

    fn try_autostart(&self) -> Result<bool, String> {
        match &self.autostart {
            Some(cfg) if self.dynamic_discovery => {
                if let Some((rec, _)) =
                    crate::autostart::discover_running_server(cfg.data_dir.as_deref())
                {
                    self.set_server(&rec.url);
                    return Ok(true);
                }
                if !cfg.enabled {
                    return Ok(false);
                }
                let (url, _started) = crate::autostart::ensure_default_server_running(8765, cfg)?;
                self.set_server(&url);
                Ok(true)
            }
            Some(cfg) if cfg.enabled => ensure_workbench_running(&self.server(), cfg),
            _ => Ok(false),
        }
    }

    pub fn get(&self, path: &str) -> Result<Value, ClientError> {
        self.request(HttpMethod::Get, path, &[], None)
    }

    pub fn get_with_query(&self, path: &str, query: &[(&str, &str)]) -> Result<Value, ClientError> {
        self.request(HttpMethod::Get, path, query, None)
    }

    pub fn delete(&self, path: &str) -> Result<Value, ClientError> {
        self.request(HttpMethod::Delete, path, &[], None)
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value, ClientError> {
        self.request(HttpMethod::Post, path, &[], Some(body))
    }

    pub fn put(&self, path: &str, body: &Value) -> Result<Value, ClientError> {
        self.request(HttpMethod::Put, path, &[], Some(body))
    }

    pub fn put_with_query(
        &self,
        path: &str,
        query: &[(&str, &str)],
        body: &Value,
    ) -> Result<Value, ClientError> {
        self.request(HttpMethod::Put, path, query, Some(body))
    }

    pub fn patch(&self, path: &str, body: &Value) -> Result<Value, ClientError> {
        self.request(HttpMethod::Patch, path, &[], Some(body))
    }

    /// Actor string sent in `X-Motions-Actor` on every request.
    pub fn actor(&self) -> &str {
        &self.actor
    }

    /// Configured (or dynamically discovered) workbench base URL.
    pub fn server(&self) -> String {
        self.server
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Downloads raw (binary) bytes from a GET endpoint. Non-2xx returns `ClientError::Api`.
    pub fn get_bytes(&self, path: &str) -> Result<Vec<u8>, ClientError> {
        self.get_bytes_with_query(path, &[])
    }

    /// Downloads raw (binary) bytes from a GET endpoint with query parameters.
    pub fn get_bytes_with_query(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<Vec<u8>, ClientError> {
        let send_once = |base: &str| {
            let url = format!("{base}{path}");
            let mut req = self
                .agent
                .get(&url)
                .header("X-Motions-Actor", self.actor.as_str());
            for &(k, v) in query {
                req = req.query(k, v);
            }
            (url, req.call())
        };
        let initial_server = self.server();
        let (url, first_res) = send_once(&initial_server);
        let resp = match first_res {
            Ok(r) => r,
            Err(err) => match self.try_autostart() {
                Ok(true) => {
                    let retry_server = self.server();
                    send_once(&retry_server).1.map_err(|retry_err| ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {retry_server}: {retry_err}"),
                    })?
                }
                Ok(false) => {
                    return Err(ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {initial_server}: {err}"),
                    });
                }
                Err(start_err) => {
                    return Err(ClientError::Unreachable {
                        message: format!(
                            "cannot reach workbench server at {initial_server}: {err}; auto-start failed: {start_err}"
                        ),
                    });
                }
            },
        };
        let status = resp.status().as_u16();
        if (200..300).contains(&status) {
            let mut buf = Vec::new();
            let mut body = resp.into_body();
            let mut reader = body.as_reader();
            reader.read_to_end(&mut buf).map_err(|err| ClientError::Local {
                message: format!("failed reading binary response from {url}: {err}"),
            })?;
            Ok(buf)
        } else {
            let mut resp = resp;
            let text = resp
                .body_mut()
                .read_to_string()
                .unwrap_or_else(|_| String::new());
            let body: Value = serde_json::from_str(&text).unwrap_or(Value::String(text));
            Err(ClientError::Api { status, body })
        }
    }

    /// Downloads raw (possibly binary) bytes from a GET endpoint into `out`.
    pub fn download_to_file(
        &self,
        path: &str,
        out: &std::path::Path,
    ) -> Result<Value, ClientError> {
        let send_once = |base: &str| {
            let url = format!("{base}{path}");
            let res = self
                .agent
                .get(&url)
                .header("X-Motions-Actor", self.actor.as_str())
                .call();
            (url, res)
        };
        let initial_server = self.server();
        let (url, first_res) = send_once(&initial_server);
        let resp = match first_res {
            Ok(r) => r,
            Err(err) => match self.try_autostart() {
                Ok(true) => {
                    let retry_server = self.server();
                    send_once(&retry_server).1.map_err(|retry_err| ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {retry_server}: {retry_err}"),
                    })?
                }
                Ok(false) => {
                    return Err(ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {initial_server}: {err}"),
                    });
                }
                Err(start_err) => {
                    return Err(ClientError::Unreachable {
                        message: format!(
                            "cannot reach workbench server at {initial_server}: {err}; auto-start failed: {start_err}"
                        ),
                    });
                }
            },
        };
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let text = resp
                .into_body()
                .read_to_string()
                .map_err(|err| ClientError::Unreachable {
                    message: format!("failed reading error response from {url}: {err}"),
                })?;
            let body: Value = serde_json::from_str(&text)
                .unwrap_or_else(|_| Value::String(text.clone()));
            return Err(ClientError::Api { status, body });
        }

        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| ClientError::Local {
                message: format!("cannot create output directory {}: {e}", parent.display()),
            })?;
        }
        let mut file = std::fs::File::create(out).map_err(|e| ClientError::Local {
            message: format!("cannot create output file {}: {e}", out.display()),
        })?;
        let mut reader = resp.into_body().into_reader();
        let bytes = std::io::copy(&mut reader, &mut file).map_err(|e| ClientError::Local {
            message: format!("failed writing download to {}: {e}", out.display()),
        })?;
        file.sync_all().ok();

        Ok(serde_json::json!({
            "ok": true,
            "out": out.display().to_string(),
            "bytes": bytes,
            "status": status,
        }))
    }

    fn request(
        &self,
        method: HttpMethod,
        path: &str,
        query: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<Value, ClientError> {
        let payload = match body {
            Some(v) => v.to_string(),
            None => "{}".to_string(),
        };
        let send_once = |base: &str| {
            let url = format!("{base}{path}");
            let res = match method {
                HttpMethod::Get => {
                    let mut req = self
                        .agent
                        .get(&url)
                        .header("X-Motions-Actor", self.actor.as_str())
                        .header("Accept", "application/json");
                    for &(k, v) in query {
                        req = req.query(k, v);
                    }
                    req.call()
                }
                HttpMethod::Delete => {
                    let mut req = self
                        .agent
                        .delete(&url)
                        .header("X-Motions-Actor", self.actor.as_str())
                        .header("Accept", "application/json");
                    for &(k, v) in query {
                        req = req.query(k, v);
                    }
                    req.call()
                }
                HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch => {
                    let bytes = payload.as_bytes();
                    match method {
                        HttpMethod::Post => {
                            let mut req = self
                                .agent
                                .post(&url)
                                .header("X-Motions-Actor", self.actor.as_str())
                                .header("Accept", "application/json")
                                .header("Content-Type", "application/json");
                            for &(k, v) in query {
                                req = req.query(k, v);
                            }
                            req.send(bytes)
                        }
                        HttpMethod::Put => {
                            let mut req = self
                                .agent
                                .put(&url)
                                .header("X-Motions-Actor", self.actor.as_str())
                                .header("Accept", "application/json")
                                .header("Content-Type", "application/json");
                            for &(k, v) in query {
                                req = req.query(k, v);
                            }
                            req.send(bytes)
                        }
                        _ => {
                            let mut req = self
                                .agent
                                .patch(&url)
                                .header("X-Motions-Actor", self.actor.as_str())
                                .header("Accept", "application/json")
                                .header("Content-Type", "application/json");
                            for &(k, v) in query {
                                req = req.query(k, v);
                            }
                            req.send(bytes)
                        }
                    }
                }
            };
            (url, res)
        };

        let initial_server = self.server();
        let (url, first_res) = send_once(&initial_server);
        let mut resp = match first_res {
            Ok(r) => r,
            Err(err) => match self.try_autostart() {
                Ok(true) => {
                    let retry_server = self.server();
                    send_once(&retry_server).1.map_err(|retry_err| ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {retry_server}: {retry_err}"),
                    })?
                }
                Ok(false) => {
                    return Err(ClientError::Unreachable {
                        message: format!("cannot reach workbench server at {initial_server}: {err}"),
                    });
                }
                Err(start_err) => {
                    return Err(ClientError::Unreachable {
                        message: format!(
                            "cannot reach workbench server at {initial_server}: {err}; auto-start failed: {start_err}"
                        ),
                    });
                }
            },
        };
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|err| ClientError::Unreachable {
                message: format!("failed reading response from {url}: {err}"),
            })?;
        let parsed = if text.trim().is_empty() {
            Value::Null
        } else {
            serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text))
        };

        if (200..300).contains(&status) {
            Ok(parsed)
        } else {
            Err(ClientError::Api {
                status,
                body: parsed,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_error_json_includes_status_and_keeps_details() {
        let body = json!({ "error": "bad manifest", "errors": ["missing file a.mp4"] });
        let out = api_error_json(400, &body);
        assert_eq!(out["status"], json!(400));
        assert_eq!(out["error"], json!("bad manifest"));
        assert_eq!(out["errors"][0], json!("missing file a.mp4"));

        let plain = api_error_json(404, &json!({ "error": "job not found" }));
        assert_eq!(plain, json!({ "error": "job not found", "status": 404 }));
    }

    #[test]
    fn client_error_maps_to_exit_classes() {
        let api = ClientError::Api {
            status: 400,
            body: json!({ "error": "invalid" }),
        };
        assert_eq!(api.exit_class(), ExitClass::ApiError);
        assert_eq!(crate::exit_code(api.exit_class()), 1);

        let down = ClientError::Unreachable {
            message: "connection refused".to_string(),
        };
        assert_eq!(down.exit_class(), ExitClass::Unreachable);
        assert_eq!(crate::exit_code(down.exit_class()), 3);
        assert_eq!(down.to_json()["error"], json!("connection refused"));
    }

    #[test]
    fn path_segments_are_percent_encoded() {
        assert_eq!(encode_path_segment("vid_123"), "vid_123");
        assert_eq!(encode_path_segment("a/b c"), "a%2Fb%20c");
    }
}
