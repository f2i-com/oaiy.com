//! Schema v5 API & Inference plugin host for `oaiy-studio` (std-only).
//!
//! Plugins extend OAIY without modifying core:
//!
//! 1. **Custom HTTP / streaming API routes** (`api.routes`): any plugin declaring
//!    `oaiy.api.route` can mount prefixes under `/v1/...` or `/ext/<plugin_id>`
//!    and stream SSE, MJPEG, fMP4, WebM, PCM audio, or JSON straight through
//!    OAIY's gateway with OAIY's auth, CORS, and `/v1/discovery` intact.
//! 2. **Pluggable LLM & media inference engines** (`inference`): a plugin
//!    declaring `oaiy.inference.<kind>` (e.g. `oaiy.inference.llm`,
//!    `oaiy.inference.video`, or any custom lowercase kind) registers its
//!    models into `/v1/models` and `/v1/discovery`, serves `/v1/chat/completions`
//!    & `/v1/completions` directly, merges downloadable cards via `modelCatalog`,
//!    and participates in OAIY's shared GPU lease & `/internal/unload` broker.
//!
//! Two plugin sources unify behind [`PluginManager`]:
//! - **Desktop-verified plugins** provided via [`Studio::provide_plugins`]:
//!   OAIY Desktop already checked Ed25519 signatures / trust permits and
//!   supervises the child process, passing only the verified metadata plus the
//!   live loopback HTTP address and per-launch bearer token.
//! - **Standalone Studio plugins** loaded from `<root>/<plugins.dir>/<id>/`:
//!   when running `oaiy-studio` standalone (CLI / headless / server), Studio
//!   validates `manifest.json`, spawns each enabled plugin with a scrubbed
//!   environment and a fresh `OAIY_PLUGIN_HTTP_TOKEN`, runs the JSON-RPC 2.0
//!   `plugin.init` handshake over stdio to discover `httpEndpoint.addr`, and
//!   shuts every child down cleanly on [`Studio::shutdown`].

pub mod zip_install;
pub use zip_install::InstalledZipPlugin;

use crate::util::{bool_or, now, random_key, str_or, LogRing};
use oaiy_engine::http::fetch;
use oaiy_engine::json::Json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write as _};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Desktop owns verification and launch. Never scan a second, unverified
/// directory alongside the plugins its supervisor provides.
pub(crate) fn require_standalone(studio: &crate::Studio) -> Result<(), &'static str> {
    if studio.host_pages.is_some() {
        Err("Manage plugins in OAIY Desktop.")
    } else {
        Ok(())
    }
}

/// Built-in inference kinds; any valid lowercase plugin-defined identifier is also accepted via
/// [`is_valid_inference_kind`] so plugins can introduce new model categories without modifying core.
pub const INFERENCE_KINDS: &[&str] = &[
    "llm",
    "image",
    "video",
    "speech",
    "music",
    "sound",
    "model3d",
    "embeddings",
];

/// Validate an `inference.kinds` entry (`1..=32` lowercase ASCII alphanumerics, `_` or `-`,
/// starting with a lowercase ASCII letter).
pub fn is_valid_inference_kind(kind: &str) -> bool {
    let b = kind.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}

/// Allowed HTTP methods on plugin `api.routes`.
const ALLOWED_METHODS: &[&str] = &["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"];

/// Core routes a plugin may NEVER shadow or hijack via `api.routes`.
/// (LLM plugins plug into `/v1/models`, `/v1/chat/completions`, and
/// `/v1/completions` via `inference`, never by hijacking the route.)
const RESERVED_ROUTE_PREFIXES: &[&str] = &[
    "/health",
    "/v1/discovery",
    "/.well-known",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/files",
    "/api",
];

/// Timeout for the JSON-RPC `plugin.init` handshake on standalone plugins.
const INIT_TIMEOUT: Duration = Duration::from_secs(15);
/// Grace period after `plugin.shutdown` before killing a standalone plugin.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);
/// Short cache TTL for `GET <plugin>/v1/models` queries.
const MODEL_CACHE_TTL: Duration = Duration::from_secs(3);
/// Max JSON-RPC line read from a plugin's stdout (matches Desktop's 1 MiB cap).
const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;
/// How long after it ended by itself a standalone plugin is started again, each time it does. After the last it is left
/// ended (OAIY Desktop's rule, `runner::restart_delay`): one that ends as it starts would be started for ever.
const RESTART_AFTER: [Duration; 3] = [Duration::from_secs(1), Duration::from_secs(4), Duration::from_secs(16)];
/// A plugin that ran this long before it ended has all its restarts again.
const STEADY: Duration = Duration::from_secs(60);
/// How many of the last lines of a plugin's log are kept to say why it ended.
const LAST_LINES: usize = 3;

/// Set for every plugin, for one written in Python. It writes no `__pycache__` into its folder, which is to stay as it
/// was installed (OAIY Desktop trusts exactly the files that were there). And it reads and writes its pipes as UTF-8,
/// which JSON-RPC is, not in Windows' code page.
const PYTHON_ENV: [(&str, &str); 2] = [("PYTHONDONTWRITEBYTECODE", "1"), ("PYTHONIOENCODING", "utf-8")];

#[cfg(windows)]
const OS_ENV_ALLOW_LIST: &[&str] = &[
    "PATH",
    "SystemRoot",
    "SystemDrive",
    "windir",
    "TEMP",
    "TMP",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LOCALAPPDATA",
    "APPDATA",
    "USERPROFILE",
    "ProgramData",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "CUDA_PATH",
    "CUDA_VISIBLE_DEVICES",
    "VULKAN_SDK",
    "WGPU_BACKEND",
    "VK_ICD_FILENAMES",
];

#[cfg(not(windows))]
const OS_ENV_ALLOW_LIST: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "TZ",
    "XDG_RUNTIME_DIR",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "WGPU_BACKEND",
];

const NEVER_FORWARD_ENV: &[&str] = &[
    "OAIY_HF_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "GITHUB_TOKEN",
];

// ── Public contract types (shared with OAIY Desktop) ─────────────────────────

/// One documented sub-operation under a plugin API route (surfaced in `/v1/discovery`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginRouteOp {
    pub method: String,
    pub path: String,
    pub description: String,
}

/// One custom HTTP / streaming route prefix mounted by a plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginRoute {
    /// Normalized prefix without trailing slash (e.g. `"/v1/custom"` or `"/ext/my-plugin"`).
    pub prefix: String,
    /// Uppercase HTTP verbs accepted on this prefix (e.g. `["GET", "POST", "DELETE"]`).
    pub methods: Vec<String>,
    /// True when the route may stream SSE, MJPEG, fMP4, WebM, or chunked PCM.
    pub streaming: bool,
    /// `"gateway"` (uses OAIY's bearer key & CORS gate) or `"open"` (skips bearer key).
    pub auth: String,
    /// Allow `?key=<gateway_api_key>` on `GET` requests (needed for browser `<video>`, `<img>`, `EventSource`).
    pub query_key_auth: bool,
    /// Human-readable description for `/v1/discovery`.
    pub description: String,
    /// Sub-operations documented in `/v1/discovery`.
    pub operations: Vec<PluginRouteOp>,
}

/// GPU coordination hints declared by an inference plugin.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginGpu {
    pub needs_lease: bool,
    pub default_vram_gb: f64,
    pub can_unload: bool,
    /// `"auto"` | `"pause_llm"` | `"coexist"`.
    pub device_policy: String,
}

impl Default for PluginGpu {
    fn default() -> Self {
        Self {
            needs_lease: false,
            default_vram_gb: 0.0,
            can_unload: false,
            device_policy: "auto".into(),
        }
    }
}

/// Loopback HTTP paths exposed by an inference plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginEndpoints {
    pub health: String,
    pub models: String,
    pub chat: String,
    pub completions: String,
    pub unload: String,
}

impl Default for PluginEndpoints {
    fn default() -> Self {
        Self {
            health: "/health".into(),
            models: "/v1/models".into(),
            chat: "/v1/chat/completions".into(),
            completions: "/v1/completions".into(),
            unload: "/internal/unload".into(),
        }
    }
}

/// Inference runtime metadata declared by a schemaVersion 5 plugin.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginInference {
    /// Model kinds served (`llm`, `image`, `video`, `speech`, `music`, `sound`, `model3d`, `embeddings`, or any plugin-defined lowercase kind).
    pub kinds: Vec<String>,
    /// Optional resolved path to the plugin's `catalog.json` inside its own folder.
    pub model_catalog: Option<PathBuf>,
    pub gpu: PluginGpu,
    pub endpoints: PluginEndpoints,
}

/// A live, verified plugin handed to `oaiy-studio` by an embedding host (OAIY Desktop).
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalPlugin {
    pub id: String,
    pub name: String,
    pub version: String,
    pub dir: PathBuf,
    /// Loopback `host:port` where the plugin's private HTTP server listens.
    pub addr: String,
    /// Per-launch random Bearer token sent on every proxied HTTP request.
    pub http_token: String,
    pub capabilities: Vec<String>,
    pub routes: Vec<PluginRoute>,
    pub inference: Option<PluginInference>,
    /// Optional static/initial models reported in `plugin.init`.
    pub initial_models: Vec<PluginModel>,
}

/// One model reported by a running inference plugin.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginModel {
    pub id: String,
    pub kind: String,
    pub plugin_id: String,
    pub owned_by: String,
    pub loaded: bool,
    pub raw: Json,
}

/// Result of matching an incoming gateway request against active plugin routes.
#[derive(Clone, Debug)]
pub struct MatchedPluginRoute {
    pub plugin_id: String,
    pub plugin_name: String,
    pub addr: String,
    pub http_token: String,
    pub route: PluginRoute,
}

/// Target resolved for a plugin-served inference call (`/v1/chat/completions`, `/v1/completions`, etc.).
#[derive(Clone, Debug)]
pub struct InferenceTarget {
    pub plugin_id: String,
    pub plugin_name: String,
    pub addr: String,
    pub http_token: String,
    pub model_id: String,
    pub inference: PluginInference,
}

/// Parsed & validated schemaVersion 5 manifest for standalone Studio supervision.
#[derive(Clone, Debug)]
pub struct ParsedManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub plugin_api_version: u32,
    pub entry_command: PathBuf,
    pub entry_args: Vec<String>,
    pub capabilities: Vec<String>,
    pub routes: Vec<PluginRoute>,
    pub inference: Option<PluginInference>,
}

// ── Strict validation helpers ────────────────────────────────────────────────

pub fn is_valid_plugin_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// Ensure `addr` is strictly a loopback `ip:port` with non-zero port (prevents SSRF).
pub fn validate_loopback_addr(addr: &str) -> Result<String, String> {
    let trimmed = addr.trim();
    let parsed: SocketAddr = trimmed
        .parse()
        .map_err(|_| format!("httpEndpoint.addr {trimmed:?} must be an IP:port socket address (e.g. 127.0.0.1:54321)"))?;
    if !parsed.ip().is_loopback() {
        return Err(format!("httpEndpoint.addr {trimmed:?} must bind a loopback address (127.0.0.1 or [::1])"));
    }
    if parsed.port() == 0 {
        return Err(format!("httpEndpoint.addr {trimmed:?} must specify a non-zero port"));
    }
    Ok(parsed.to_string())
}

/// Ensure a relative path stays strictly inside the plugin directory (no `..`, `:`, drive letters, or leading `/`).
pub fn validate_relative_path(raw: &str, field: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{field} is empty"));
    }
    if trimmed.contains(':') {
        return Err(format!("{field} {trimmed:?} must not contain ':'"));
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(format!("{field} {trimmed:?} must be relative to the plugin folder"));
    }
    if trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(format!("{field} {trimmed:?} must not traverse outside the plugin folder"));
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(format!("{field} {trimmed:?} must be relative"));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            other => return Err(format!("{field} {trimmed:?} contains disallowed path component {other:?}")),
        }
    }
    Ok(p.to_path_buf())
}

/// Validate a plugin HTTP route prefix.
pub fn validate_route_prefix(plugin_id: &str, raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.starts_with('/') {
        return Err(format!("api.routes prefix {trimmed:?} must start with '/'"));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '\\')) {
        return Err(format!("api.routes prefix {trimmed:?} contains disallowed characters"));
    }
    let normalized = trimmed.trim_end_matches('/');
    if normalized.is_empty() {
        return Err("api.routes prefix cannot be '/'".into());
    }
    if normalized.split('/').any(|seg| seg == ".." || seg == ".") {
        return Err(format!("api.routes prefix {normalized:?} must not contain '.' or '..' segments"));
    }
    let ext_own = format!("/ext/{plugin_id}");
    let allowed_namespace = normalized.starts_with("/v1/")
        || normalized == ext_own
        || normalized.starts_with(&format!("{ext_own}/"));
    if !allowed_namespace {
        return Err(format!(
            "api.routes prefix {normalized:?} must start with \"/v1/\" or \"{ext_own}\""
        ));
    }
    for reserved in RESERVED_ROUTE_PREFIXES {
        if normalized == *reserved
            || normalized.starts_with(&format!("{reserved}/"))
            || reserved.starts_with(&format!("{normalized}/"))
        {
            return Err(format!(
                "api.routes prefix {normalized:?} conflicts with reserved core route {reserved:?}"
            ));
        }
    }
    Ok(normalized.to_string())
}

fn validate_endpoint_path(raw: &str, field: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('/') {
        return Err(format!("{field} {trimmed:?} must start with '/'"));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '\\')) {
        return Err(format!("{field} {trimmed:?} contains disallowed characters"));
    }
    if trimmed.split('/').any(|seg| seg == "..") {
        return Err(format!("{field} {trimmed:?} must not contain '..'"));
    }
    Ok(trimmed.to_string())
}

/// Parse and validate `<dir>/manifest.json` for schemaVersion 5 API/Inference plugins.
pub fn parse_manifest_dir(dir: &Path) -> Result<ParsedManifest, String> {
    let path = dir.join("manifest.json");
    let raw = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    parse_manifest_bytes(&raw, dir)
}

pub fn parse_manifest_bytes(raw: &[u8], dir: &Path) -> Result<ParsedManifest, String> {
    let doc = Json::parse(raw).map_err(|e| format!("manifest.json is not valid JSON: {e}"))?;
    if doc.as_object().is_none() {
        return Err("manifest.json must be a JSON object".into());
    }
    let schema_version = doc.get("schemaVersion").and_then(Json::as_i64).unwrap_or(1);
    let has_v5 = doc.get("api").is_some_and(|v| !matches!(v, Json::Null))
        || doc.get("inference").is_some_and(|v| !matches!(v, Json::Null));
    if has_v5 && schema_version < 5 {
        return Err(format!(
            "manifest declares \"api\" or \"inference\" under schemaVersion {schema_version} (requires schemaVersion 5)"
        ));
    }
    if !(1..=5).contains(&schema_version) {
        return Err(format!("unsupported manifest schemaVersion {schema_version} (supported 1..=5)"));
    }
    let plugin_api_version = doc.get("pluginApiVersion").and_then(Json::as_i64).unwrap_or(0);
    if plugin_api_version != 1 {
        return Err(format!("unsupported pluginApiVersion {plugin_api_version} (expected 1)"));
    }
    let id = str_or(&doc, "id", "").trim().to_string();
    if !is_valid_plugin_id(&id) {
        return Err(format!("invalid plugin id {id:?}"));
    }
    let name = str_or(&doc, "name", "").trim().to_string();
    if name.is_empty() {
        return Err("manifest name is empty".into());
    }
    let version = str_or(&doc, "version", "0.0.0").trim().to_string();
    let description = str_or(&doc, "description", "").trim().to_string();

    let entry = doc.get("entry").ok_or("manifest is missing \"entry\"")?;
    let entry_kind = str_or(entry, "kind", "");
    if entry_kind != "process" {
        return Err(format!("unsupported entry.kind {entry_kind:?} (only \"process\" is supported)"));
    }
    let rel_cmd = validate_relative_path(str_or(entry, "command", ""), "entry.command")?;
    let entry_command = dir.join(rel_cmd);
    let entry_args: Vec<String> = entry
        .get("args")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(Json::as_str)
        .map(str::to_string)
        .collect();

    let capabilities: Vec<String> = doc
        .get("capabilities")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(Json::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let cap_set: HashSet<&str> = capabilities.iter().map(String::as_str).collect();

    // Parse optional `api` section (schemaVersion 5).
    let mut routes = Vec::new();
    if let Some(api) = doc.get("api").filter(|v| !matches!(v, Json::Null)) {
        if api.as_object().is_none() {
            return Err("manifest \"api\" must be a JSON object".into());
        }
        let transport = str_or(api, "transport", "loopback_http").trim();
        if transport != "loopback_http" {
            return Err(format!("unsupported api.transport {transport:?} (only \"loopback_http\" is supported)"));
        }
        let raw_routes = match api.get("routes") {
            Some(routes) => routes.as_array().ok_or("api.routes must be an array")?,
            None => &[],
        };
        if !raw_routes.is_empty() && !cap_set.contains("oaiy.api.route") {
            return Err("manifest declares api.routes without declaring capability \"oaiy.api.route\"".into());
        }
        let mut seen_prefixes = HashSet::new();
        for (idx, r) in raw_routes.iter().enumerate() {
            let prefix = validate_route_prefix(&id, str_or(r, "prefix", ""))
                .map_err(|e| format!("api.routes[{idx}]: {e}"))?;
            if !seen_prefixes.insert(prefix.clone()) {
                return Err(format!("api.routes[{idx}]: duplicate prefix {prefix:?}"));
            }
            let raw_methods = r.get("methods")
                .map(|v| v.as_array().ok_or_else(|| format!("api.routes[{idx}]: methods must be an array")))
                .transpose()?;
            let methods: Vec<String> = match raw_methods {
                Some(arr) if !arr.is_empty() => {
                    let mut out = Vec::new();
                    for m in arr {
                        let verb = m.as_str().unwrap_or("").trim().to_ascii_uppercase();
                        if !ALLOWED_METHODS.contains(&verb.as_str()) {
                            return Err(format!("api.routes[{idx}]: invalid HTTP method {verb:?}"));
                        }
                        if !out.contains(&verb) {
                            out.push(verb);
                        }
                    }
                    out
                }
                Some(_) => return Err(format!("api.routes[{idx}]: methods must not be empty")),
                None => vec!["GET".into(), "POST".into()],
            };
            let auth = str_or(r, "auth", "gateway").trim().to_ascii_lowercase();
            if auth != "gateway" && auth != "open" {
                return Err(format!("api.routes[{idx}]: auth must be \"gateway\" or \"open\""));
            }
            let streaming = bool_or(r, "streaming", false);
            let query_key_auth = bool_or(r, "queryKeyAuth", false);
            let route_desc = str_or(r, "description", "").trim().to_string();
            let mut operations = Vec::new();
            for op in r.get("operations").and_then(Json::as_array).unwrap_or(&[]) {
                let om = str_or(op, "method", "GET").trim().to_ascii_uppercase();
                let op_path = str_or(op, "path", "").trim().to_string();
                let op_desc = str_or(op, "description", "").trim().to_string();
                if !op_path.is_empty() {
                    operations.push(PluginRouteOp { method: om, path: op_path, description: op_desc });
                }
            }
            routes.push(PluginRoute {
                prefix,
                methods,
                streaming,
                auth,
                query_key_auth,
                description: route_desc,
                operations,
            });
        }
    }

    // Parse optional `inference` section (schemaVersion 5).
    let inference = if let Some(inf) = doc.get("inference").filter(|v| !matches!(v, Json::Null)) {
        if inf.as_object().is_none() {
            return Err("manifest \"inference\" must be a JSON object".into());
        }
        let raw_kinds = inf
            .get("kinds")
            .and_then(Json::as_array)
            .ok_or("manifest inference.kinds must be a non-empty array")?;
        if raw_kinds.is_empty() {
            return Err("manifest inference.kinds must not be empty".into());
        }
        let mut kinds = Vec::new();
        for k in raw_kinds {
            let kind = k.as_str().unwrap_or("").trim().to_ascii_lowercase();
            if !is_valid_inference_kind(&kind) {
                return Err(format!(
                    "manifest inference.kinds contains invalid kind {kind:?} (must be 1-32 lowercase ASCII letters, digits, '_' or '-')"
                ));
            }
            let req_cap = format!("oaiy.inference.{kind}");
            if !cap_set.contains(req_cap.as_str()) {
                return Err(format!(
                    "manifest declares inference kind {kind:?} without declaring capability {req_cap:?}"
                ));
            }
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        let model_catalog = match inf.get("modelCatalog").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            Some(rel) => Some(dir.join(validate_relative_path(rel, "inference.modelCatalog")?)),
            None => None,
        };
        let gpu = if let Some(g) = inf.get("gpu").filter(|v| v.as_object().is_some()) {
            if bool_or(g, "needsLease", false) && !cap_set.contains("oaiy.gpu.lease") {
                return Err("manifest inference.gpu.needsLease requires capability \"oaiy.gpu.lease\"".into());
            }
            let policy = str_or(g, "devicePolicy", "auto").trim().to_ascii_lowercase();
            if !matches!(policy.as_str(), "auto" | "pause_llm" | "coexist") {
                return Err(format!(
                    "inference.gpu.devicePolicy {policy:?} must be \"auto\", \"pause_llm\", or \"coexist\""
                ));
            }
            PluginGpu {
                needs_lease: bool_or(g, "needsLease", false),
                default_vram_gb: g.get("defaultVramGb").and_then(Json::as_f64).unwrap_or(0.0).max(0.0),
                can_unload: bool_or(g, "canUnload", false),
                device_policy: policy,
            }
        } else {
            PluginGpu::default()
        };
        let mut endpoints = PluginEndpoints::default();
        if let Some(ep) = inf.get("endpoints").filter(|v| v.as_object().is_some()) {
            if let Some(s) = ep.get("health").and_then(Json::as_str) {
                endpoints.health = validate_endpoint_path(s, "inference.endpoints.health")?;
            }
            if let Some(s) = ep.get("models").and_then(Json::as_str) {
                endpoints.models = validate_endpoint_path(s, "inference.endpoints.models")?;
            }
            if let Some(s) = ep.get("chat").and_then(Json::as_str) {
                endpoints.chat = validate_endpoint_path(s, "inference.endpoints.chat")?;
            }
            if let Some(s) = ep.get("completions").and_then(Json::as_str) {
                endpoints.completions = validate_endpoint_path(s, "inference.endpoints.completions")?;
            }
            if let Some(s) = ep.get("unload").and_then(Json::as_str) {
                endpoints.unload = validate_endpoint_path(s, "inference.endpoints.unload")?;
            }
        }
        Some(PluginInference {
            kinds,
            model_catalog,
            gpu,
            endpoints,
        })
    } else {
        None
    };

    Ok(ParsedManifest {
        id,
        name,
        version,
        description,
        plugin_api_version: plugin_api_version as u32,
        entry_command,
        entry_args,
        capabilities,
        routes,
        inference,
    })
}

/// Extract initial models from a `plugin.init` result object (or a `/v1/models` response).
pub fn parse_models_list(plugin_id: &str, default_kind: &str, list: &[Json]) -> Vec<PluginModel> {
    let mut out = Vec::new();
    for item in list {
        let id = str_or(item, "id", "").trim().to_string();
        if id.is_empty() {
            continue;
        }
        let kind = str_or(item, "type", default_kind).trim().to_ascii_lowercase();
        let kind = if kind.is_empty() { default_kind.to_string() } else { kind };
        let owned_by = str_or(item, "owned_by", "").trim().to_string();
        let owned_by = if owned_by.is_empty() { format!("plugin:{plugin_id}") } else { owned_by };
        let loaded = bool_or(item, "loaded", true);
        out.push(PluginModel {
            id,
            kind,
            plugin_id: plugin_id.to_string(),
            owned_by,
            loaded,
            raw: item.clone(),
        });
    }
    out
}

/// Convenience helper for embedding hosts (OAIY Desktop) that serialize JSON with `serde_json`.
pub fn parse_models_json_bytes(plugin_id: &str, default_kind: &str, raw_json_array: &[u8]) -> Vec<PluginModel> {
    let Ok(doc) = Json::parse(raw_json_array) else {
        return Vec::new();
    };
    let list = doc
        .as_array()
        .or_else(|| doc.get("data").and_then(Json::as_array))
        .unwrap_or(&[]);
    parse_models_list(plugin_id, default_kind, list)
}

// ── Standalone local plugin child supervisor ─────────────────────────────────

struct LocalRuntime {
    child: Child,
    stdin: Option<ChildStdin>,
    addr: String,
    http_token: String,
    initial_models: Vec<PluginModel>,
    /// What it writes to its log, read to its end.
    log: PluginLog,
    started: Instant,
}

impl LocalRuntime {
    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn shutdown(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let note = Json::obj([
                ("jsonrpc", Json::str("2.0")),
                ("method", Json::str("plugin.shutdown")),
                ("params", Json::Obj(Vec::new())),
            ]);
            let _ = writeln!(stdin, "{}", note.to_json());
            let _ = stdin.flush();
            drop(stdin);
        }
        let deadline = Instant::now() + SHUTDOWN_GRACE;
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        end_tree(&mut self.child);
    }
}

impl Drop for LocalRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// End a plugin's program and the programs it started. Its entry is often a launcher (`run.cmd` starts `python`), and the
/// launcher ended alone leaves the plugin itself: its memory, the GPU's, and on Windows its folder, which then can be
/// neither replaced nor removed.
fn end_tree(child: &mut Child) {
    // Only while the program itself still runs: its id is its own until it is waited for, and could be another program's
    // after.
    if matches!(child.try_wait(), Ok(None)) {
        let pid = child.id();
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from);
            let _ = Command::new(system.join("System32").join("taskkill.exe"))
                .args(["/T", "/F", "/PID", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
                .status();
        }
        // (it leads a process group of its own: `spawn_and_init_local`)
        #[cfg(unix)]
        let _ = oaiy_host_env::command("sh")
            .args(["-c", &format!("kill -KILL -{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = child.kill();
    }
    let _ = child.wait();
}

/// A plugin's log (its stderr) as it is read, with its last lines kept: they say why it ended, which its exit does not.
struct PluginLog {
    last: Arc<Mutex<VecDeque<String>>>,
    reader: Option<JoinHandle<()>>,
}

impl PluginLog {
    /// Read `pipe` to its end on a thread of its own, each line into `log`.
    fn read(pipe: Option<impl Read + Send + 'static>, id: &str, log: Arc<LogRing>) -> PluginLog {
        let last = Arc::new(Mutex::new(VecDeque::new()));
        let (kept, id) = (Arc::clone(&last), id.to_string());
        let reader = pipe.and_then(|pipe| {
            std::thread::Builder::new()
                .name(format!("plugin-err-{id}"))
                .spawn(move || {
                    each_line(pipe, |line| {
                        log.push(format!("[{id}] {line}"));
                        let mut last = kept.lock().unwrap_or_else(|p| p.into_inner());
                        last.push_back(line.chars().take(300).collect());
                        while last.len() > LAST_LINES {
                            last.pop_front();
                        }
                    })
                })
                .ok()
        });
        PluginLog { last, reader }
    }

    /// `why` a plugin ended, and what it wrote last, as sentences. Its program has ended, so its log is about to: waited
    /// for a moment (a program it left running keeps the log open).
    fn said(&self, why: &str) -> String {
        for _ in 0..20 {
            if self.reader.as_ref().is_none_or(JoinHandle::is_finished) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let last = self.last.lock().unwrap_or_else(|p| p.into_inner());
        if last.is_empty() {
            format!("{why}.")
        } else {
            format!("{why}. It wrote last: {}", last.iter().map(String::as_str).collect::<Vec<_>>().join(" "))
        }
    }
}

/// Each line of `pipe`, in whatever encoding it came, until the program at its other end closes it. It is never let go
/// before that: a program whose log is closed fails at its next write to it, and Python's HTTP server logs each request
/// before it answers.
fn each_line(pipe: impl Read, mut each: impl FnMut(&str)) {
    let mut reader = BufReader::new(pipe);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match read_line_limited(&mut reader, &mut buf, MAX_RPC_LINE_BYTES) {
            Ok(0) => return,
            // (a line far too long: its start is said, and the rest read on as lines of their own)
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {}
            Err(_) => return,
        }
        let line = String::from_utf8_lossy(&buf);
        if !line.trim().is_empty() {
            each(line.trim());
        }
    }
}

/// The starts a plugin was given after it ended by itself ([`RESTART_AFTER`]).
#[derive(Clone, Copy, Default)]
struct Restarts {
    given: usize,
    /// When the next is to be.
    due: Option<Instant>,
}

struct ManagedLocalPlugin {
    manifest: ParsedManifest,
    dir: PathBuf,
    /// `running`, `restarting`, `failed` (it did not start) or `exited` (it ended by itself, and is left ended).
    state: String,
    error: Option<String>,
    runtime: Option<LocalRuntime>,
    restarts: Restarts,
}

impl ManagedLocalPlugin {
    /// If its program ended by itself: say so, and have it started again. Whether it had.
    fn note_exit(&mut self, now: Instant) -> bool {
        let Some(rt) = self.runtime.as_mut() else { return false };
        let how = match rt.child.try_wait() {
            Ok(None) => return false,
            Ok(Some(status)) => format!(" ({status})"),
            Err(_) => String::new(),
        };
        let why = rt.log.said(&format!("It stopped by itself{how}"));
        if now.saturating_duration_since(rt.started) >= STEADY {
            self.restarts.given = 0;
        }
        self.runtime = None;
        self.start_again(now, why);
        true
    }

    /// Have it started again when its next restart is due, or leave it as it is once it was given them all.
    fn start_again(&mut self, now: Instant, why: String) {
        let why = if why.ends_with('.') { why } else { format!("{why}.") };
        match RESTART_AFTER.get(self.restarts.given) {
            Some(wait) => {
                self.restarts.given += 1;
                self.restarts.due = Some(now + *wait);
                self.state = "restarting".into();
                self.error = Some(format!("{why} It is started again after {} s (try {} of {}).", wait.as_secs(), self.restarts.given, RESTART_AFTER.len()));
            }
            None => {
                self.restarts.due = None;
                self.state = "exited".into();
                self.error = Some(format!("{why} It was started again {} times, and is left stopped now. Press Restart to try again.", RESTART_AFTER.len()));
            }
        }
    }
}

/// Active GPU lease acquired by a plugin through the GPU broker.
#[derive(Clone, Debug)]
pub struct GpuLeaseRecord {
    pub plugin_id: String,
    pub device: String,
    pub vram_gb: f64,
    /// Taken with the policy `pause_llm`: the language model is not loaded beside it.
    pub pauses_llm: bool,
    pub acquired_at: u64,
}

/// Snapshot of a live plugin (from either OAIY Desktop or standalone Studio).
#[derive(Clone)]
struct LivePlugin {
    id: String,
    name: String,
    version: String,
    source: &'static str, // "desktop" | "studio"
    addr: String,
    http_token: String,
    routes: Vec<PluginRoute>,
    inference: Option<PluginInference>,
    initial_models: Vec<PluginModel>,
}

/// A plugin at a request for work ([`PluginManager::work`]).
pub(crate) struct Working {
    plugins: Arc<PluginManager>,
    id: String,
}

impl Drop for Working {
    fn drop(&mut self) {
        let mut working = self.plugins.working.lock().unwrap_or_else(|p| p.into_inner());
        self.plugins.worked.lock().unwrap_or_else(|p| p.into_inner()).insert(self.id.clone(), Instant::now());
        if let Some(n) = working.get_mut(&self.id) {
            *n -= 1;
            if *n == 0 {
                working.remove(&self.id);
            }
        }
    }
}

// ── Unified PluginManager ────────────────────────────────────────────────────

pub struct PluginManager {
    /// Verified plugins supervised by an embedding host (OAIY Desktop).
    external: RwLock<Vec<ExternalPlugin>>,
    /// Standalone plugins supervised directly by `oaiy-studio`.
    local: Mutex<HashMap<String, ManagedLocalPlugin>>,
    /// Short-TTL cache for dynamic `GET <plugin>/v1/models` responses.
    model_cache: RwLock<HashMap<String, (Instant, String, Vec<PluginModel>)>>,
    /// Active GPU leases held by plugins.
    gpu_leases: Mutex<HashMap<String, GpuLeaseRecord>>,
    /// How many requests for work each plugin is at ([`PluginManager::work`]).
    working: Mutex<HashMap<String, usize>>,
    /// When each plugin's last request for work ended, until it says it has done with the GPU.
    worked: Mutex<HashMap<String, Instant>>,
    /// Held while local plugins are installed, removed or started: two at once (a restart that came due, and one
    /// pressed) would start a plugin twice.
    changing: Mutex<()>,
    /// Dedicated plugin supervisor logs (`GET /api/logs?source=plugins`).
    pub log: Arc<LogRing>,
}

impl PluginManager {
    pub fn new() -> Self {
        Self {
            external: RwLock::new(Vec::new()),
            local: Mutex::new(HashMap::new()),
            model_cache: RwLock::new(HashMap::new()),
            gpu_leases: Mutex::new(HashMap::new()),
            working: Mutex::new(HashMap::new()),
            worked: Mutex::new(HashMap::new()),
            changing: Mutex::new(()),
            log: Arc::new(LogRing::new(500)),
        }
    }

    /// Each broker credential is bound to the plugin and launch that received it.
    pub(crate) fn broker_authorized(&self, id: &str, token: &str) -> bool {
        let matches = |capabilities: &[String], expected: &str| {
            !token.is_empty()
                && capabilities.iter().any(|c| c == "oaiy.gpu.lease")
                && oaiy_engine::http::same_secret(token.as_bytes(), expected.as_bytes())
        };
        let external = self.external.read().unwrap_or_else(|p| p.into_inner());
        if let Some(plugin) = external.iter().find(|p| p.id == id) {
            return matches(&plugin.capabilities, &plugin.http_token);
        }
        drop(external);
        let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
        local.get_mut(id).is_some_and(|p| {
            p.runtime.as_mut().is_some_and(|rt| {
                matches(&p.manifest.capabilities, &rt.http_token) && rt.is_alive()
            })
        })
    }

    /// Replace the set of Desktop-provided verified plugins (mirrors `Studio::provide_egpu`).
    pub fn provide_external(&self, plugins: Vec<ExternalPlugin>) {
        let mut accepted = Vec::new();
        for mut p in plugins {
            if !is_valid_plugin_id(&p.id) {
                self.log.push(format!("plugins: rejected desktop plugin with invalid id {:?}", p.id));
                continue;
            }
            // Embedders register the same contract as standalone manifests.
            let has_cap = |cap: &str| p.capabilities.iter().any(|c| c == cap);
            if p.http_token.is_empty()
                || (!p.routes.is_empty() && !has_cap("oaiy.api.route"))
                || p.inference.as_ref().is_some_and(|inf| {
                    (inf.gpu.needs_lease && !has_cap("oaiy.gpu.lease"))
                    || inf.kinds.is_empty() || inf.kinds.iter().any(|k| {
                        !is_valid_inference_kind(k) || !has_cap(&format!("oaiy.inference.{k}"))
                    })
                })
            {
                self.log.push(format!("plugins: rejected desktop plugin {}: missing token or invalid capabilities", p.id));
                continue;
            }
            if p.routes.iter_mut().any(|r| {
                let Ok(prefix) = validate_route_prefix(&p.id, &r.prefix) else { return true };
                r.prefix = prefix;
                !matches!(r.auth.as_str(), "open" | "gateway")
                    || r.methods.is_empty() || r.methods.iter().any(|m| !ALLOWED_METHODS.contains(&m.as_str()))
            }) {
                self.log.push(format!("plugins: rejected desktop plugin {}: invalid route", p.id));
                continue;
            }
            match validate_loopback_addr(&p.addr) {
                Ok(addr) => {
                    p.addr = addr;
                    accepted.push(p);
                }
                Err(why) => {
                    self.log.push(format!("plugins: rejected desktop plugin {}: {why}", p.id));
                }
            }
        }
        let ids: Vec<String> = accepted.iter().map(|p| p.id.clone()).collect();
        let mut external = self.external.write().unwrap_or_else(|p| p.into_inner());
        for old in external.iter() {
            if !accepted.iter().any(|p| p.id == old.id && p.http_token == old.http_token) {
                self.release_gpu_lease(&old.id);
            }
        }
        *external = accepted;
        drop(external);
        self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
        if !ids.is_empty() {
            self.log.push(format!("plugins: desktop provided {} plugin(s): {}", ids.len(), ids.join(", ")));
        }
    }

    /// Configured local plugins folder (`<studio.root>/<plugins.dir>`).
    pub fn plugins_root(&self, studio: &crate::Studio) -> PathBuf {
        let cfg = studio.config();
        let plugins_cfg = cfg.get("plugins").cloned().unwrap_or(Json::Null);
        let dir_rel = str_or(&plugins_cfg, "dir", "plugins").trim().to_string();
        let dir_rel = if dir_rel.is_empty() { "plugins".to_string() } else { dir_rel };
        crate::config::resolve(&studio.root, &dir_rel)
    }

    /// Stop one running local plugin by id (releasing any OS file locks on Windows before upgrade/remove).
    pub fn stop_local(&self, id: &str) {
        // A plugin may call the broker during shutdown. Never wait for it under the registry lock.
        let removed = self.local.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
        if let Some(mut managed) = removed {
            if let Some(mut rt) = managed.runtime.take() {
                self.log.push(format!("plugins: stopping local plugin {id}"));
                rt.shutdown();
            }
            self.release_gpu_lease(id);
        }
        self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// Install a plugin `.zip` archive dynamically into `<plugins_root>/<id>/` and start it live
    /// with zero Studio restart!
    pub fn install_zip_bytes(
        &self,
        studio: &crate::Studio,
        bytes: &[u8],
    ) -> Result<InstalledZipPlugin, String> {
        require_standalone(studio)?;
        let _changing = self.one_change();
        let plugins_root = self.plugins_root(studio);
        let mut stopped = false;
        let installed = zip_install::install_zip_into(bytes, &plugins_root, |id| {
            stopped = true;
            self.stop_local(id);
        });
        // (the version it was to replace was stopped for it, and is still there: started again, not lost from the list)
        if installed.is_err() && stopped {
            self.sync_changed(studio);
        }
        let installed = installed?;
        self.log.push(format!(
            "plugins: {} plugin {} v{} from ZIP into {}",
            if installed.replaced { "upgraded" } else { "installed" },
            installed.id,
            installed.version,
            installed.dir.display()
        ));
        self.sync_changed(studio);
        Ok(installed)
    }

    /// Uninstall a local plugin by id: stops its process, deletes its directory, and clears caches.
    pub fn uninstall_local(&self, studio: &crate::Studio, id: &str) -> Result<(), String> {
        require_standalone(studio)?;
        if !is_valid_plugin_id(id) {
            return Err(format!("invalid plugin id {id:?}"));
        }
        let _changing = self.one_change();
        self.stop_local(id);
        let dir = self.plugins_root(studio).join(id);
        if !dir.is_dir() {
            return Err(format!("no installed local plugin named {id:?}"));
        }
        let mut removed = false;
        let mut last_err = String::new();
        for attempt in 0..10 {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => {
                    removed = true;
                    break;
                }
                Err(e) => {
                    last_err = e.to_string();
                    if attempt < 9 {
                        std::thread::sleep(Duration::from_millis(120));
                    }
                }
            }
        }
        if !removed {
            // (still there, so still in the list, to be removed from)
            self.sync_changed(studio);
            return Err(format!("cannot remove plugin {id}: {last_err}"));
        }
        self.log.push(format!("plugins: uninstalled local plugin {id}"));
        self.sync_changed(studio);
        Ok(())
    }

    /// The one change to the local plugins at a time ([`PluginManager::changing`]).
    fn one_change(&self) -> MutexGuard<'_, ()> {
        self.changing.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Scan `<studio.root>/<plugins.dir>` (auto-extracting any dropped `.zip` plugin packages)
    /// and start/stop standalone schemaVersion 5 plugins.
    pub fn sync_local(&self, studio: &crate::Studio) {
        let _changing = self.one_change();
        self.sync_changed(studio);
    }

    /// [`PluginManager::sync_local`], by one that holds [`PluginManager::changing`].
    fn sync_changed(&self, studio: &crate::Studio) {
        if studio.closed() || require_standalone(studio).is_err() {
            return;
        }
        let cfg = studio.config();
        let plugins_cfg = cfg.get("plugins").cloned().unwrap_or(Json::Null);
        let enabled_global = bool_or(&plugins_cfg, "enabled", true);
        if !enabled_global {
            self.stop_all_local();
            return;
        }
        let plugins_root = self.plugins_root(studio);
        if !plugins_root.is_dir() {
            self.stop_all_local();
            return;
        }

        // Auto-install any `.zip` plugin archives dropped directly into `plugins/`.
        let mut dropped_zips: Vec<PathBuf> = std::fs::read_dir(&plugins_root)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"))
                    && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
            })
            .collect();
        dropped_zips.sort();
        for zip_path in dropped_zips {
            match std::fs::read(&zip_path).map_err(|e| e.to_string()).and_then(|b| {
                zip_install::install_zip_into(&b, &plugins_root, |id| self.stop_local(id))
            }) {
                Ok(inst) => {
                    self.log.push(format!(
                        "plugins: auto-installed {} v{} from {}",
                        inst.id,
                        inst.version,
                        zip_path.display()
                    ));
                    let archive_dir = plugins_root.join(".installed");
                    if std::fs::create_dir_all(&archive_dir).is_ok() {
                        if let Some(fname) = zip_path.file_name() {
                            let target = archive_dir.join(fname);
                            let _ = std::fs::remove_file(&target);
                            let _ = std::fs::rename(&zip_path, &target);
                        }
                    }
                }
                Err(why) => {
                    self.log.push(format!(
                        "plugins: failed to auto-install {}: {why}",
                        zip_path.display()
                    ));
                }
            }
        }

        let disabled_set: HashSet<String> = plugins_cfg
            .get("disabled")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(Json::as_str)
            .map(str::to_string)
            .collect();
        let external_ids: HashSet<String> = self
            .external
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|p| p.id.clone())
            .collect();

        let mut discovered: Vec<(PathBuf, ParsedManifest)> = Vec::new();
        for entry in std::fs::read_dir(&plugins_root).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
                continue;
            }
            if !path.is_dir() || !path.join("manifest.json").is_file() {
                continue;
            }
            match parse_manifest_dir(&path) {
                Ok(manifest) => {
                    // Standalone studio only supervises plugins that actually declare v5 `api` or `inference`.
                    if manifest.routes.is_empty() && manifest.inference.is_none() {
                        continue;
                    }
                    discovered.push((path, manifest));
                }
                Err(why) => {
                    self.log.push(format!("plugins: skipped {}: {why}", path.display()));
                }
            }
        }
        discovered.sort_by(|a, b| a.1.id.cmp(&b.1.id));

        let discovered_ids: HashSet<String> = discovered.iter().map(|(_, m)| m.id.clone()).collect();
        // Stop removed or disabled or Desktop-superseded local plugins.
        let to_remove: Vec<String> = self.local.lock().unwrap_or_else(|p| p.into_inner())
            .keys()
            .filter(|id| !discovered_ids.contains(*id) || disabled_set.contains(*id) || external_ids.contains(*id))
            .cloned()
            .collect();
        for id in to_remove {
            self.stop_local(&id);
        }

        // Start newly discovered enabled local plugins (outside lock during spawn+handshake).
        for (dir, manifest) in discovered {
            if disabled_set.contains(&manifest.id) || external_ids.contains(&manifest.id) {
                continue;
            }
            let already_running = {
                let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
                local
                    .get_mut(&manifest.id)
                    .and_then(|m| m.runtime.as_mut())
                    .is_some_and(LocalRuntime::is_alive)
            };
            if already_running {
                continue;
            }
            self.start_local_one(studio, dir, manifest, Restarts::default());
        }
        self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// Restart one local plugin by id.
    pub fn restart_local(&self, studio: &crate::Studio, id: &str) -> Result<(), String> {
        require_standalone(studio)?;
        let _changing = self.one_change();
        let (info, runtime) = {
            let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
            let Some(managed) = local.get_mut(id) else {
                return Err(format!("no local plugin named {id:?}"));
            };
            managed.state = "restarting".into();
            managed.error = None;
            managed.restarts = Restarts::default();
            (managed.dir.clone(), managed.runtime.take())
        };
        drop(runtime);
        self.release_gpu_lease(id);
        let manifest = parse_manifest_dir(&info).inspect_err(|why| self.cannot_start(id, why))?;
        self.start_local_one(studio, info, manifest, Restarts::default());
        self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
        let local = self.local.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = local.get(id) {
            if m.state == "running" {
                return Ok(());
            }
            return Err(m.error.clone().unwrap_or_else(|| format!("plugin {id} failed to start")));
        }
        Err(format!("plugin {id} disappeared during restart"))
    }

    /// Look for local plugins that ended by themselves, and start those again whose time has come ([`RESTART_AFTER`]).
    /// Asked every second by a studio that runs its own plugins (`launch_hosted`).
    pub(crate) fn look_after(&self, studio: &crate::Studio, now: Instant) {
        let due: Vec<String> = {
            let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
            local.values_mut().filter_map(|m| {
                self.note_exit(m, now);
                m.restarts.due.filter(|at| *at <= now).map(|_| m.manifest.id.clone())
            }).collect()
        };
        for id in due {
            let _changing = self.one_change();
            if studio.closed() {
                return;
            }
            // (removed, or started by hand, while another change was made)
            let (dir, mut restarts) = {
                let local = self.local.lock().unwrap_or_else(|p| p.into_inner());
                match local.get(&id).filter(|m| m.runtime.is_none() && m.restarts.due.is_some()) {
                    Some(m) => (m.dir.clone(), m.restarts),
                    None => continue,
                }
            };
            restarts.due = None;
            match parse_manifest_dir(&dir) {
                Ok(manifest) => self.start_local_one(studio, dir, manifest, restarts),
                Err(why) => self.cannot_start(&id, &why),
            }
            self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
        }
    }

    /// Plugin `id`, which is not running, cannot be started again: its page says why, and nothing tries until it is asked.
    fn cannot_start(&self, id: &str, why: &str) {
        if let Some(m) = self.local.lock().unwrap_or_else(|p| p.into_inner()).get_mut(id) {
            m.restarts.due = None;
            m.state = "failed".into();
            m.error = Some(why.into());
        }
    }

    /// `m`, if its program ended by itself, said to have, and its GPU lease with it ([`ManagedLocalPlugin::note_exit`]).
    fn note_exit(&self, m: &mut ManagedLocalPlugin, now: Instant) {
        if m.note_exit(now) {
            self.release_gpu_lease(&m.manifest.id);
            self.log.push(format!("plugins: {}: {}", m.manifest.id, m.error.as_deref().unwrap_or("it stopped")));
        }
    }

    fn start_local_one(&self, studio: &crate::Studio, dir: PathBuf, manifest: ParsedManifest, restarts: Restarts) {
        let id = manifest.id.clone();
        self.log.push(format!("plugins: starting {} ({})", id, manifest.entry_command.display()));
        match self.spawn_and_init_local(studio, &dir, &manifest) {
            Ok(rt) => {
                self.log.push(format!(
                    "plugins: {} ready at http://{} ({} route(s), {} initial model(s))",
                    id,
                    rt.addr,
                    manifest.routes.len(),
                    rt.initial_models.len()
                ));
                let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
                // (the studio stopped meanwhile: `shutdown` looked at what runs after it said so, under this lock)
                if studio.closed() {
                    drop(local);
                    drop(rt);
                    return;
                }
                local.insert(
                    id,
                    ManagedLocalPlugin {
                        manifest,
                        dir,
                        state: "running".into(),
                        error: None,
                        runtime: Some(rt),
                        restarts,
                    },
                );
            }
            Err(why) => {
                self.log.push(format!("plugins: {} failed to start: {why}", id));
                let mut managed = ManagedLocalPlugin {
                    manifest,
                    dir,
                    state: "failed".into(),
                    error: Some(why.clone()),
                    runtime: None,
                    restarts,
                };
                // (one that never ran is not tried again: a program it needs is missing, or it is not ready)
                if restarts.given > 0 {
                    managed.start_again(Instant::now(), why);
                }
                self.local.lock().unwrap_or_else(|p| p.into_inner()).insert(id, managed);
            }
        }
    }

    fn spawn_and_init_local(
        &self,
        studio: &crate::Studio,
        dir: &Path,
        manifest: &ParsedManifest,
    ) -> Result<LocalRuntime, String> {
        if !manifest.entry_command.is_file() {
            return Err(format!("plugin executable not found at {}", manifest.entry_command.display()));
        }
        let data_dir = studio.root.join("plugin-data").join(&manifest.id);
        std::fs::create_dir_all(&data_dir)
            .map_err(|e| format!("cannot create plugin data dir {}: {e}", data_dir.display()))?;

        let http_token = random_key("oaiy_plg_");
        let cfg = studio.config();
        let gw_url = studio.gateway_url_string();
        let ui_url = studio.ui_url_string();
        let gw_key = cfg.get("gateway").map_or("", |g| str_or(g, "api_key", "")).to_string();
        let models_dir = {
            let dl_dir = cfg.get("downloads").map_or("", |d| str_or(d, "dir", "")).trim();
            let top_dir = str_or(&cfg, "models_dir", "").trim();
            if !dl_dir.is_empty() {
                crate::config::resolve(&studio.root, dl_dir)
            } else if !top_dir.is_empty() {
                crate::config::resolve(&studio.root, top_dir)
            } else {
                crate::models::downloads::default_dir(studio)
            }
        };
        let engines_dir = engines_dir_for(studio, &cfg);

        // Allow-listed child environment (never leaks HF tokens / cloud API keys).
        let mut env: Vec<(String, String)> = Vec::new();
        for (k, v) in oaiy_host_env::vars() {
            if NEVER_FORWARD_ENV.iter().any(|deny| deny.eq_ignore_ascii_case(&k)) {
                continue;
            }
            if OS_ENV_ALLOW_LIST.iter().any(|allow| allow.eq_ignore_ascii_case(&k)) {
                env.push((k, v));
            }
        }
        env.extend(PYTHON_ENV.map(|(k, v)| (k.into(), v.into())));
        env.push(("OAIY_PLUGIN_ID".into(), manifest.id.clone()));
        env.push(("OAIY_PLUGIN_DATA_DIR".into(), data_dir.to_string_lossy().into_owned()));
        env.push(("OAIY_PLUGIN_API_VERSION".into(), manifest.plugin_api_version.to_string()));
        env.push(("OAIY_STUDIO_VERSION".into(), env!("CARGO_PKG_VERSION").into()));
        env.push(("OAIY_PLUGIN_HTTP_TOKEN".into(), http_token.clone()));
        env.push(("OAIY_CONFIG_ROOT".into(), studio.root.to_string_lossy().into_owned()));
        let config_path = std::path::absolute(&studio.config_path).map_err(|e| e.to_string())?;
        env.push(("OAIY_CONFIG_PATH".into(), config_path.to_string_lossy().into_owned()));
        env.push(("OAIY_MODELS_DIR".into(), models_dir.to_string_lossy().into_owned()));
        if let Some(edir) = &engines_dir {
            env.push(("OAIY_ENGINES_DIR".into(), edir.to_string_lossy().into_owned()));
        }
        if !ui_url.is_empty() && manifest.capabilities.iter().any(|c| c == "oaiy.gpu.lease") {
            env.push(("OAIY_PLUGIN_BROKER_URL".into(), format!("{ui_url}/api/plugins/gpu")));
            env.push(("OAIY_PLUGIN_BROKER_TOKEN".into(), http_token.clone()));
        }
        // Only plugins that explicitly declared `oaiy.gateway.call` receive gateway credentials.
        let can_call_gateway = manifest.capabilities.iter().any(|c| c == "oaiy.gateway.call");
        if can_call_gateway && !gw_url.is_empty() {
            env.push(("OAIY_GATEWAY_URL".into(), gw_url.clone()));
            if !gw_key.is_empty() {
                env.push(("OAIY_GATEWAY_KEY".into(), gw_key.clone()));
            }
        }

        let mut cmd = Command::new(&manifest.entry_command);
        cmd.args(&manifest.entry_args)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env_clear()
            .envs(env);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        // (a group of its own, with the programs it starts: `end_tree` ends them together)
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", manifest.entry_command.display()))?;
        let mut stdin = child.stdin.take().ok_or("plugin stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("plugin stdout unavailable")?;
        let said = PluginLog::read(child.stderr.take(), &manifest.id, Arc::clone(&self.log));

        let pending: Arc<Mutex<HashMap<i64, Sender<Result<Json, String>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // Read stdout JSON-RPC responses & log non-protocol lines.
        {
            let log = Arc::clone(&self.log);
            let pid = manifest.id.clone();
            let pending_ref = Arc::clone(&pending);
            let _ = std::thread::Builder::new()
                .name(format!("plugin-out-{pid}"))
                .spawn(move || {
                    let mut reader = BufReader::new(stdout);
                    let mut buf = Vec::new();
                    loop {
                        buf.clear();
                        let Ok(n) = read_line_limited(&mut reader, &mut buf, MAX_RPC_LINE_BYTES) else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        let line = String::from_utf8_lossy(&buf);
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(msg) = Json::parse(trimmed.as_bytes()) {
                            if let Some(id) = msg.get("id").and_then(Json::as_i64) {
                                let tx = pending_ref
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .remove(&id);
                                if let Some(tx) = tx {
                                    if let Some(err) = msg.get("error") {
                                        let m = str_or(err, "message", "plugin returned RPC error");
                                        let _ = tx.send(Err(m.to_string()));
                                    } else {
                                        let res = msg.get("result").cloned().unwrap_or(Json::Null);
                                        let _ = tx.send(Ok(res));
                                    }
                                    continue;
                                }
                            }
                            if msg.get("method").and_then(Json::as_str) == Some("log.emit") {
                                if let Some(m) = msg.get("params").and_then(|p| p.get("message")).and_then(Json::as_str) {
                                    log.push(format!("[{pid}] {m}"));
                                    continue;
                                }
                            }
                        }
                        log.push(format!("[{pid}:out] {trimmed}"));
                    }
                    // Wake any pending waiter if stdout closed early.
                    let waiters: Vec<_> = pending_ref
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .drain()
                        .collect();
                    for (_, tx) in waiters {
                        let _ = tx.send(Err("plugin exited before answering".into()));
                    }
                });
        }

        // Send JSON-RPC 2.0 `plugin.init`.
        let (tx, rx) = mpsc::channel();
        pending.lock().unwrap_or_else(|p| p.into_inner()).insert(1, tx);
        let mut init_params = vec![
            ("desktopVersion".to_string(), Json::str(env!("CARGO_PKG_VERSION"))),
            ("pluginApiVersion".into(), Json::Int(manifest.plugin_api_version as i64)),
            ("dataDir".into(), Json::str(data_dir.to_string_lossy())),
            ("devMode".into(), Json::Bool(false)),
            (
                "features".into(),
                Json::Arr(vec![Json::str("eventAck"), Json::str("ringPlan"), Json::str("loopbackHttp")]),
            ),
            ("hostCalls".into(), Json::Arr(Vec::new())),
            ("httpToken".into(), Json::str(&http_token)),
            ("configRoot".into(), Json::str(studio.root.to_string_lossy())),
            ("modelsDir".into(), Json::str(models_dir.to_string_lossy())),
        ];
        if let Some(edir) = &engines_dir {
            init_params.push(("enginesDir".into(), Json::str(edir.to_string_lossy())));
        }
        if can_call_gateway && !gw_url.is_empty() {
            init_params.push(("gatewayUrl".into(), Json::str(&gw_url)));
        }
        let req = Json::obj([
            ("jsonrpc", Json::str("2.0")),
            ("id", Json::Int(1)),
            ("method", Json::str("plugin.init")),
            ("params", Json::Obj(init_params)),
        ]);
        if let Err(e) = writeln!(stdin, "{}", req.to_json()).and_then(|_| stdin.flush()) {
            end_tree(&mut child);
            return Err(said.said(&format!("failed writing plugin.init: {e}")));
        }

        // (a studio that stops does not wait for a plugin that is starting)
        let until = Instant::now() + INIT_TIMEOUT;
        let answer = loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Err(mpsc::RecvTimeoutError::Timeout) if studio.closed() => break Err("the studio is stopping".to_string()),
                Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() < until => {}
                Err(_) => break Err(format!("plugin.init timed out after {}s", INIT_TIMEOUT.as_secs())),
                Ok(answer) => break answer.map_err(|e| format!("plugin.init failed: {e}")),
            }
        };
        let init_result = match answer {
            Ok(res) => res,
            Err(why) => {
                end_tree(&mut child);
                return Err(said.said(&why));
            }
        };

        let raw_addr = init_result
            .get("httpEndpoint")
            .and_then(|ep| ep.get("addr"))
            .and_then(Json::as_str)
            .or_else(|| init_result.get("httpAddr").and_then(Json::as_str))
            .unwrap_or("");
        let addr = match validate_loopback_addr(raw_addr) {
            Ok(a) => a,
            Err(why) => {
                end_tree(&mut child);
                return Err(format!("plugin.init returned invalid HTTP endpoint: {why}"));
            }
        };

        let default_kind = manifest
            .inference
            .as_ref()
            .and_then(|i| i.kinds.first())
            .map(String::as_str)
            .unwrap_or("llm");
        let initial_models = init_result
            .get("models")
            .and_then(Json::as_array)
            .map(|arr| parse_models_list(&manifest.id, default_kind, arr))
            .unwrap_or_default();

        Ok(LocalRuntime {
            child,
            stdin: Some(stdin),
            addr,
            http_token,
            initial_models,
            log: said,
            started: Instant::now(),
        })
    }

    pub fn stop_all_local(&self) {
        let ids: Vec<_> = self.local.lock().unwrap_or_else(|p| p.into_inner()).keys().cloned().collect();
        for id in ids {
            self.stop_local(&id);
        }
    }

    pub fn shutdown(&self) {
        self.stop_all_local();
        // One being started as the studio stops ends itself, and is waited for a moment, not left behind.
        for _ in 0..80 {
            if !matches!(self.changing.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Snapshot all currently live plugins (Desktop-provided first, then alive local Studio plugins).
    fn live_plugins(&self) -> Vec<LivePlugin> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for p in self.external.read().unwrap_or_else(|p| p.into_inner()).iter() {
            if seen.insert(p.id.clone()) {
                out.push(LivePlugin {
                    id: p.id.clone(),
                    name: p.name.clone(),
                    version: p.version.clone(),
                    source: "desktop",
                    addr: p.addr.clone(),
                    http_token: p.http_token.clone(),
                    routes: p.routes.clone(),
                    inference: p.inference.clone(),
                    initial_models: p.initial_models.clone(),
                });
            }
        }
        let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
        for m in local.values_mut() {
            if seen.contains(&m.manifest.id) {
                continue;
            }
            self.note_exit(m, Instant::now());
            if let Some(rt) = &m.runtime {
                seen.insert(m.manifest.id.clone());
                out.push(LivePlugin {
                    id: m.manifest.id.clone(),
                    name: m.manifest.name.clone(),
                    version: m.manifest.version.clone(),
                    source: "studio",
                    addr: rt.addr.clone(),
                    http_token: rt.http_token.clone(),
                    routes: m.manifest.routes.clone(),
                    inference: m.manifest.inference.clone(),
                    initial_models: rt.initial_models.clone(),
                });
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// Longest-prefix match for an incoming gateway request (`method`, `route_path`).
    pub fn match_route(&self, method: &str, route_path: &str) -> Option<MatchedPluginRoute> {
        let norm = route_path.trim_end_matches('/');
        let norm = if norm.is_empty() { "/" } else { norm };
        let method_up = method.to_ascii_uppercase();
        let mut best: Option<MatchedPluginRoute> = None;
        let mut longest = 0;
        for plugin in self.live_plugins() {
            for r in &plugin.routes {
                let prefix_match = norm == r.prefix
                    || (norm.starts_with(&r.prefix) && norm.as_bytes().get(r.prefix.len()) == Some(&b'/'));
                if !prefix_match || r.prefix.len() < longest {
                    continue;
                }
                // A nested route owns its subtree even if it disallows this
                // method. Never fall through to a broader permission there.
                if r.prefix.len() > longest {
                    longest = r.prefix.len();
                    best = None;
                }
                if method_up != "OPTIONS" && !r.methods.iter().any(|m| m == &method_up) {
                    continue;
                }
                if best.is_none() {
                    best = Some(MatchedPluginRoute {
                        plugin_id: plugin.id.clone(),
                        plugin_name: plugin.name.clone(),
                        addr: plugin.addr.clone(),
                        http_token: plugin.http_token.clone(),
                        route: r.clone(),
                    });
                }
            }
        }
        best
    }

    /// Use the launch's initial list only when the model endpoint is unavailable.
    /// A successful empty list means every model has actually been removed.
    fn models_for(&self, plugin: &LivePlugin, inf: &PluginInference) -> Vec<PluginModel> {
        if let Some((at, token, models)) = self.model_cache.read().unwrap_or_else(|p| p.into_inner()).get(&plugin.id) {
            if at.elapsed() < MODEL_CACHE_TTL && token == &plugin.http_token {
                return models.clone();
            }
        }
        let mut models = fetch_plugin_models(plugin, inf).unwrap_or_else(|| plugin.initial_models.clone());
        let mut seen = HashSet::new();
        models.retain(|m| {
            m.plugin_id == plugin.id && inf.kinds.contains(&m.kind)
                && !m.id.is_empty() && !m.id.starts_with("plugin:")
                && seen.insert((m.kind.clone(), m.id.clone()))
        });
        // The Playground, discovery and default routing use the same order.
        models.sort_by_key(|m| !bool_or(&m.raw, "default", false));
        self.model_cache.write().unwrap_or_else(|p| p.into_inner())
            .insert(plugin.id.clone(), (Instant::now(), plugin.http_token.clone(), models.clone()));
        models
    }

    /// Aggregate all models served by live inference plugins.
    pub fn list_models(&self) -> Vec<PluginModel> {
        let mut out = Vec::new();
        for plugin in self.live_plugins() {
            if let Some(inf) = &plugin.inference {
                out.extend(self.models_for(&plugin, inf));
            }
        }
        out
    }

    /// Keep gateway routing and discovery in agreement when different engines
    /// advertise the same LLM name. Only the first may use the short form.
    pub(crate) fn public_models(&self, cfg: &Json) -> Vec<PluginModel> {
        let mut taken: HashSet<String> = cfg.get("llm").and_then(|l| l.get("models"))
            .and_then(Json::as_array).unwrap_or(&[]).iter()
            .filter(|m| bool_or(m, "enabled", true))
            .map(|m| str_or(m, "name", "").to_owned()).collect();
        let mut models = self.list_models();
        for m in &mut models {
            if m.kind == "llm" && !taken.insert(m.id.clone()) {
                m.id = format!("plugin:{}/{}", m.plugin_id, m.id);
            }
        }
        models
    }

    pub fn find_inference_plugin(&self, kind: &str, model_id: &str) -> Option<InferenceTarget> {
        let id = model_id.trim();
        if id.is_empty() {
            return None;
        }
        self.inference_target(kind, Some(id))
    }

    pub fn find_default_inference_plugin(&self, kind: &str) -> Option<InferenceTarget> {
        self.inference_target(kind, None)
    }

    fn inference_target(&self, kind: &str, requested: Option<&str>) -> Option<InferenceTarget> {
        let kind = kind.to_ascii_lowercase();
        let explicit = match requested.and_then(|id| id.strip_prefix("plugin:")) {
            Some(rest) => {
                let (owner, model) = rest.split_once('/')?;
                if model.trim().is_empty() {
                    return None;
                }
                Some((owner, model))
            }
            None => None,
        };
        for plugin in self.live_plugins() {
            let Some(inf) = &plugin.inference else { continue };
            if !inf.kinds.contains(&kind) {
                continue;
            }
            // A qualified request never probes unrelated plugins or falls
            // through to an engine advertising the literal qualified name.
            let model_id = if let Some((owner, model)) = explicit {
                if owner != plugin.id {
                    continue;
                }
                model.to_string()
            } else {
                let models = self.models_for(&plugin, inf);
                let mut candidates = models.iter().filter(|m| m.kind == kind);
                let selected = match requested {
                    Some(id) => candidates.find(|m| m.id == id),
                    None => candidates.next(),
                };
                let Some(model) = selected else { continue };
                model.id.clone()
            };
            return Some(InferenceTarget {
                plugin_id: plugin.id,
                plugin_name: plugin.name,
                addr: plugin.addr,
                http_token: plugin.http_token,
                model_id,
                inference: inf.clone(),
            });
        }
        None
    }

    /// Ask one plugin (or all `can_unload` plugins) to free GPU VRAM via `POST <endpoints.unload>`.
    pub fn unload_plugin(&self, plugin_id: &str, reason: &str) -> Result<Json, String> {
        let live = self.live_plugins();
        let plugin = live
            .into_iter()
            .find(|p| p.id == plugin_id)
            .ok_or_else(|| format!("plugin {plugin_id:?} is not running"))?;
        let inf = plugin
            .inference
            .as_ref()
            .ok_or_else(|| format!("plugin {plugin_id:?} does not declare inference"))?;
        if !inf.gpu.can_unload {
            return Err(format!("plugin {plugin_id:?} does not support GPU unload"));
        }
        let auth = format!("Bearer {}", plugin.http_token);
        let body = Json::obj([("reason", Json::str(reason))]).to_json();
        let resp = fetch(
            &plugin.addr,
            "POST",
            &inf.endpoints.unload,
            &[("Authorization", auth.as_str()), ("Content-Type", "application/json")],
            body.as_bytes(),
            Duration::from_secs(10),
        )
        .map_err(|e| format!("unload call to {plugin_id} failed: {e}"))?;
        let status = resp.status;
        if !(200..300).contains(&status) {
            return Err(format!("plugin {plugin_id} refused GPU unload (HTTP {status})"));
        }
        let bytes = resp.body(256 * 1024).map_err(|e| format!("unload response from {plugin_id}: {e}"))?;
        let result = Json::parse(&bytes).unwrap_or_else(|_| Json::obj([("ok", Json::Bool(true))]));
        if !bool_or(&result, "ok", true)
            || (!bool_or(&result, "unloaded", true) && self.active_gpu_leases().iter().any(|l| l.plugin_id == plugin_id))
        {
            // (what the plugin says is using the GPU, when it says)
            let why = str_or(&result, "error", "");
            let why = if why.is_empty() { String::new() } else { format!(": {}", why.chars().take(300).collect::<String>()) };
            return Err(format!("plugin {plugin_id} did not release its GPU worker{why}"));
        }
        self.release_gpu_lease(plugin_id);
        self.model_cache
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(plugin_id);
        Ok(result)
    }

    /// Say that plugin `id` is at a request for work (a reply being written, a clip being made) until what this returns
    /// is dropped.
    pub(crate) fn work(self: &Arc<Self>, id: &str) -> Working {
        *self.working.lock().unwrap_or_else(|p| p.into_inner()).entry(id.to_string()).or_default() += 1;
        Working { plugins: Arc::clone(self), id: id.to_string() }
    }

    /// Best-effort unload of every idle `can_unload` inference plugin before a core engine takes VRAM. One whose
    /// `devicePolicy` is `coexist` says that both fit, and one at a request would lose its model in the middle of it.
    pub fn unload_all_unloadable(&self, reason: &str) {
        for plugin in self.live_plugins() {
            if plugin.inference.as_ref().is_some_and(|i| i.gpu.can_unload && i.gpu.device_policy != "coexist") {
                if self.working.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&plugin.id) {
                    self.log.push(format!("plugins: {} is at work, so it keeps its GPU memory ({reason})", plugin.id));
                    continue;
                }
                if let Err(e) = self.unload_plugin(&plugin.id, reason) {
                    self.log.push(format!("plugins: could not unload {}: {e}", plugin.id));
                } else {
                    self.log.push(format!("plugins: asked {} to release GPU ({reason})", plugin.id));
                    crate::resources::event("unload", &plugin.name, "plugin", reason);
                }
            }
        }
    }

    /// Whether the language model stopped for plugin `id` may come back: no plugin holds a GPU lease that stops it, and
    /// `id` is at no request, nor was in the last `keep` (it may keep its model for the next), unless it has let its
    /// lease or its model go since.
    pub(crate) fn done_with_the_gpu(&self, id: &str, keep: Duration) -> bool {
        if self.active_gpu_leases().iter().any(|l| l.pauses_llm) || self.working.lock().unwrap_or_else(|p| p.into_inner()).contains_key(id) {
            return false;
        }
        let waits = self.worked.lock().unwrap_or_else(|p| p.into_inner()).get(id).is_some_and(|at| at.elapsed() < keep);
        !waits || !self.live_plugins().iter().any(|p| p.id == id)
    }

    /// Record a GPU lease acquired by a plugin via the internal GPU broker (`pauses_llm`: with the policy `pause_llm`).
    pub fn acquire_gpu_lease(&self, plugin_id: &str, device: &str, vram_gb: f64, pauses_llm: bool) -> GpuLeaseRecord {
        let rec = GpuLeaseRecord {
            plugin_id: plugin_id.to_string(),
            device: device.to_string(),
            vram_gb: vram_gb.max(0.0),
            pauses_llm,
            acquired_at: now(),
        };
        self.gpu_leases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(plugin_id.to_string(), rec.clone());
        crate::resources::event("load", plugin_id, device, &format!("plugin GPU lease ({vram_gb:.1} GB)"));
        rec
    }

    /// Release a GPU lease held by a plugin.
    pub fn release_gpu_lease(&self, plugin_id: &str) -> bool {
        self.worked.lock().unwrap_or_else(|p| p.into_inner()).remove(plugin_id);
        let removed = self
            .gpu_leases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(plugin_id);
        if let Some(rec) = removed {
            crate::resources::event("unload", plugin_id, &rec.device, "plugin released GPU lease");
            true
        } else {
            false
        }
    }

    /// Active GPU leases held by plugins (for `resources::snapshot`).
    pub fn active_gpu_leases(&self) -> Vec<GpuLeaseRecord> {
        self.gpu_leases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Collect downloadable catalog model cards from all live plugins declaring `inference.modelCatalog`.
    pub fn catalog_entries(&self) -> Vec<Json> {
        let mut out = Vec::new();
        for plugin in self.live_plugins() {
            let Some(path) = plugin.inference.as_ref().and_then(|i| i.model_catalog.as_ref()) else {
                continue;
            };
            let Ok(raw) = std::fs::read(path) else { continue };
            let Ok(doc) = Json::parse(&raw) else { continue };
            let models = doc
                .get("models")
                .and_then(Json::as_array)
                .or_else(|| doc.as_array())
                .unwrap_or(&[]);
            for m in models {
                if let Json::Obj(mut fields) = m.clone() {
                    if !fields.iter().any(|(k, _)| k == "plugin") {
                        fields.push(("plugin".into(), Json::str(&plugin.id)));
                    }
                    out.push(Json::Obj(fields));
                }
            }
        }
        out
    }

    /// Collect optional catalog group descriptors from live plugins declaring `inference.modelCatalog`.
    pub fn catalog_groups(&self) -> Vec<Json> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for plugin in self.live_plugins() {
            let Some(path) = plugin.inference.as_ref().and_then(|i| i.model_catalog.as_ref()) else {
                continue;
            };
            let Ok(raw) = std::fs::read(path) else { continue };
            let Ok(doc) = Json::parse(&raw) else { continue };
            for g in doc.get("groups").and_then(Json::as_array).unwrap_or(&[]) {
                let id = str_or(g, "id", "").trim().to_string();
                if !id.is_empty() && seen.insert(id) {
                    out.push(g.clone());
                }
            }
        }
        out
    }

    /// Discovery endpoint entries for all active plugins' `api.routes`.
    pub fn discovery_endpoints(&self, base: &str) -> Vec<(String, Json)> {
        let base = base.trim_end_matches('/');
        let mut out = Vec::new();
        for plugin in self.live_plugins() {
            for r in &plugin.routes {
                let ops: Vec<Json> = r
                    .operations
                    .iter()
                    .map(|op| {
                        Json::obj([
                            ("method", Json::str(&op.method)),
                            ("path", Json::str(&op.path)),
                            ("description", Json::str(&op.description)),
                        ])
                    })
                    .collect();
                let mut fields = vec![
                    ("target".to_string(), Json::str(format!("plugin:{}", plugin.id))),
                    ("provider".into(), Json::str(format!("plugin:{}", plugin.id))),
                    ("plugin_id".into(), Json::str(&plugin.id)),
                    ("plugin_name".into(), Json::str(&plugin.name)),
                    ("method".into(), Json::str(r.methods.first().map(String::as_str).unwrap_or("POST"))),
                    ("methods".into(), Json::Arr(r.methods.iter().map(Json::str).collect())),
                    ("path".into(), Json::str(&r.prefix)),
                    ("url".into(), Json::str(format!("{base}{}", r.prefix))),
                    ("spec".into(), Json::str("plugin")),
                    ("streaming".into(), Json::Bool(r.streaming)),
                    ("auth".into(), Json::str(&r.auth)),
                    ("description".into(), Json::str(&r.description)),
                ];
                if !ops.is_empty() {
                    fields.push(("operations".into(), Json::Arr(ops)));
                }
                out.push((r.prefix.clone(), Json::Obj(fields)));
            }
        }
        out
    }

    /// Status summary JSON for `/api/plugins`, `/api/state`, and `/v1/discovery`.
    pub fn status_json(&self) -> Json {
        let live = self.live_plugins();
        let live_ids: HashSet<String> = live.iter().map(|p| p.id.clone()).collect();
        let models = self.list_models();
        let leases = self.active_gpu_leases();

        let mut items = Vec::new();
        for p in &live {
            let p_models: Vec<Json> = models
                .iter()
                .filter(|m| m.plugin_id == p.id)
                .map(|m| {
                    Json::obj([
                        ("id", Json::str(&m.id)),
                        ("type", Json::str(&m.kind)),
                        ("loaded", Json::Bool(m.loaded)),
                    ])
                })
                .collect();
            let lease = leases.iter().find(|l| l.plugin_id == p.id).map(|l| {
                Json::obj([
                    ("device", Json::str(&l.device)),
                    ("vram_gb", Json::Num(l.vram_gb)),
                    ("acquired_at", Json::Int(l.acquired_at as i64)),
                ])
            });
            let ui_path: Option<String> = p
                .routes
                .iter()
                .find_map(|r| {
                    let pref = r.prefix.trim_end_matches('/');
                    if pref.ends_with("/ui") {
                        return Some(format!("{pref}/"));
                    }
                    r.operations.iter().find_map(|op| {
                        let op_p = op.path.trim_end_matches('/');
                        if op.method == "GET" && op_p.ends_with("/ui") {
                            Some(format!("{op_p}/"))
                        } else {
                            None
                        }
                    })
                });
            items.push(Json::obj([
                ("id", Json::str(&p.id)),
                ("name", Json::str(&p.name)),
                ("version", Json::str(&p.version)),
                ("source", Json::str(p.source)),
                ("state", Json::str("running")),
                ("routes", Json::Arr(p.routes.iter().map(|r| Json::str(&r.prefix)).collect())),
                ("ui_path", ui_path.map(Json::str).unwrap_or(Json::Null)),
                (
                    "inference_kinds",
                    Json::Arr(
                        p.inference
                            .as_ref()
                            .map(|i| i.kinds.iter().map(Json::str).collect())
                            .unwrap_or_default(),
                    ),
                ),
                ("can_unload", Json::Bool(p.inference.as_ref().is_some_and(|i| i.gpu.can_unload))),
                ("models", Json::Arr(p_models)),
                ("gpu_lease", lease.unwrap_or(Json::Null)),
            ]));
        }

        // Include failed / stopped local plugins so problems are never silent.
        let local = self.local.lock().unwrap_or_else(|p| p.into_inner());
        for m in local.values() {
            if live_ids.contains(&m.manifest.id) {
                continue;
            }
            items.push(Json::obj([
                ("id", Json::str(&m.manifest.id)),
                ("name", Json::str(&m.manifest.name)),
                ("version", Json::str(&m.manifest.version)),
                ("source", Json::str("studio")),
                ("state", Json::str(&m.state)),
                ("error", m.error.as_deref().map(Json::str).unwrap_or(Json::Null)),
                ("routes", Json::Arr(m.manifest.routes.iter().map(|r| Json::str(&r.prefix)).collect())),
                (
                    "inference_kinds",
                    Json::Arr(
                        m.manifest
                            .inference
                            .as_ref()
                            .map(|i| i.kinds.iter().map(Json::str).collect())
                            .unwrap_or_default(),
                    ),
                ),
                ("models", Json::Arr(Vec::new())),
                ("gpu_lease", Json::Null),
            ]));
        }
        Json::Arr(items)
    }
}

fn fetch_plugin_models(plugin: &LivePlugin, inf: &PluginInference) -> Option<Vec<PluginModel>> {
    let auth = format!("Bearer {}", plugin.http_token);
    let resp = fetch(
        &plugin.addr,
        "GET",
        &inf.endpoints.models,
        &[("Authorization", auth.as_str())],
        b"",
        Duration::from_secs(3),
    ).ok()?;
    if !(200..300).contains(&resp.status) {
        return None;
    }
    let bytes = resp.body(4 << 20).ok()?;
    let doc = Json::parse(&bytes).ok()?;
    let list = doc
        .get("data")
        .and_then(Json::as_array)
        .or_else(|| doc.as_array())?;
    let default_kind = inf.kinds.first().map(String::as_str).unwrap_or("llm");
    Some(parse_models_list(&plugin.id, default_kind, list))
}

fn read_line_limited<R: BufRead>(reader: &mut R, out: &mut Vec<u8>, limit: usize) -> std::io::Result<usize> {
    let mut total = 0usize;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            let allowed = limit.saturating_sub(out.len());
            out.extend_from_slice(&chunk[..take.min(allowed)]);
            reader.consume(take);
            total += take;
            return Ok(total);
        }
        let len = chunk.len();
        let allowed = limit.saturating_sub(out.len());
        if allowed > 0 {
            out.extend_from_slice(&chunk[..len.min(allowed)]);
        }
        reader.consume(len);
        total += len;
        if total > limit * 4 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "RPC line exceeds limit"));
        }
    }
}

/// Locate the folder containing OAIY engine executables (`oaiy-media`, `oaiy-llm-server`)
/// so plugins can find bundled/configured worker binaries without hardcoding paths.
fn engines_dir_for(studio: &crate::Studio, cfg: &Json) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("OAIY_ENGINES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let worker = cfg
        .get("media")
        .map_or("", |m| str_or(m, "worker", ""))
        .trim();
    if !worker.is_empty() && worker.contains(['/', '\\']) {
        let resolved = crate::config::resolve(&studio.root, worker);
        if let Some(parent) = resolved.parent().filter(|p| p.is_dir()) {
            return Some(parent.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            return Some(parent.to_path_buf());
        }
    }
    None
}

// ── Unit tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_hosted_studio_ignores_dropped_archives_and_keeps_plugin_files() {
        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-hosted-plugins-"));
        let plugins = root.join("plugins");
        std::fs::create_dir_all(plugins.join("demo")).unwrap();
        std::fs::write(plugins.join("invalid.zip"), b"invalid").unwrap();
        let studio = crate::Studio::for_test(&root, crate::config::default_json())
            .hosted_by(crate::HostPages { key: String::new(), serves: Arc::new(|_| false), control_key: None });
        let manager = &studio.plugins;
        manager.sync_local(&studio);
        assert_eq!(manager.log.latest(), 0, "a scan would report the invalid archive");
        assert!(manager.install_zip_bytes(&studio, b"invalid").err().unwrap().contains("Desktop"));
        assert!(manager.restart_local(&studio, "demo").unwrap_err().contains("Desktop"));
        assert!(manager.uninstall_local(&studio, "demo").is_err());
        assert!(plugins.join("demo").is_dir());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// What a [`script_plugin`]'s script does: it reads `plugin.init` and answers it, naming an address nothing asks.
    const ANSWERS: &str = if cfg!(windows) {
        "set /p init=\r\necho {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"httpEndpoint\":{\"addr\":\"127.0.0.1:9\"}}}\r\n"
    } else {
        "read -r init\necho '{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"httpEndpoint\":{\"addr\":\"127.0.0.1:9\"}}}'\n"
    };
    /// It runs until it is told to stop (its stdin closes).
    const WAITS: &str = if cfg!(windows) { "findstr x >nul\r\n" } else { "cat >/dev/null\n" };

    /// A plugin that is a script (`run.cmd` on Windows, `run.sh` elsewhere), as the ZIP it is installed from.
    fn script_plugin(id: &str, version: &str, script: &str, files: &[(&str, &[u8])]) -> Vec<u8> {
        let command = if cfg!(windows) { "run.cmd" } else { "run.sh" };
        let manifest = format!(
            r#"{{"schemaVersion":5,"id":"{id}","name":"{id}","version":"{version}","pluginApiVersion":1,
                "entry":{{"kind":"process","command":"{command}"}},"capabilities":["oaiy.api.route"],
                "api":{{"routes":[{{"prefix":"/ext/{id}"}}]}}}}"#
        );
        let script = format!("{}{script}", if cfg!(windows) { "@echo off\r\n" } else { "#!/bin/sh\n" });
        let mut entries: Vec<(&str, &[u8])> = vec![("manifest.json", manifest.as_bytes()), (command, script.as_bytes())];
        entries.extend_from_slice(files);
        zip_install::build_test_zip_stored(&entries)
    }

    fn plugin_studio(name: &str) -> (PathBuf, crate::Studio) {
        let root = std::env::temp_dir().join(crate::util::random_id(&format!("oaiy-plugins-{name}-")));
        std::fs::create_dir_all(&root).unwrap();
        let studio = crate::Studio::for_test(&root, crate::config::default_json());
        (root, studio)
    }

    /// `field` of plugin `id` as the control UI is told it.
    fn told(manager: &PluginManager, id: &str, field: &str) -> String {
        manager.status_json().as_array().unwrap().iter().find(|p| str_or(p, "id", "") == id)
            .map_or(String::new(), |p| str_or(p, field, "").to_string())
    }

    /// Whether `done` came true within `seconds`.
    fn within(seconds: u64, done: impl Fn() -> bool) -> bool {
        let until = Instant::now() + Duration::from_secs(seconds);
        while !done() {
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        true
    }

    /// A Windows program writes a name with an accent in its code page: that line ended the log's reader, and every
    /// later write of the plugin to its log failed (Python's HTTP server logs each request before it answers it).
    #[test]
    fn a_log_line_that_is_not_utf8_does_not_end_a_plugins_log() {
        let (root, studio) = plugin_studio("log");
        let says = if cfg!(windows) { "type said.bin 1>&2\r\n" } else { "cat said.bin >&2\n" };
        let zip = script_plugin("talker", "1.0.0", &format!("{says}{ANSWERS}{WAITS}"), &[("said.bin", b"first\nC:/Users/\xc1ngel/model.gguf\nthird\n")]);
        studio.plugins.install_zip_bytes(&studio, &zip).unwrap();
        let log = &studio.plugins.log;
        assert!(within(5, || log.said_since(0, "[talker] third")), "{}", log.tail(20));
        assert!(log.said_since(0, "ngel/model.gguf"), "{}", log.tail(20));
        studio.plugins.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Python writes `__pycache__` into the folder of what it runs, and a plugin's folder is held to what was installed.
    #[test]
    fn a_python_plugin_is_told_to_write_nothing_into_its_folder_and_to_speak_utf8() {
        let (root, studio) = plugin_studio("env");
        let says = if cfg!(windows) {
            "echo bytecode=%PYTHONDONTWRITEBYTECODE% speaks=%PYTHONIOENCODING% 1>&2\r\n"
        } else {
            "echo \"bytecode=$PYTHONDONTWRITEBYTECODE speaks=$PYTHONIOENCODING\" >&2\n"
        };
        studio.plugins.install_zip_bytes(&studio, &script_plugin("teller", "1.0.0", &format!("{says}{ANSWERS}{WAITS}"), &[])).unwrap();
        let log = &studio.plugins.log;
        assert!(within(5, || log.said_since(0, "[teller] bytecode=1 speaks=utf-8")), "{}", log.tail(20));
        studio.plugins.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A plugin's entry is often a launcher (`run.cmd` starts `python`): ending it alone left the program it started,
    /// with its memory and a hold on its folder. (`ping`, like a plugin that is busy, does not see its stdin close.)
    #[test]
    fn stopping_a_plugin_ends_what_its_launcher_started_too() {
        let (root, studio) = plugin_studio("tree");
        let busy = if cfg!(windows) { "ping -n 25 127.0.0.1 >nul\r\n" } else { "sleep 25 &\necho $! >\"$OAIY_PLUGIN_DATA_DIR/pid\"\nwait\n" };
        studio.plugins.install_zip_bytes(&studio, &script_plugin("busy", "1.0.0", &format!("{ANSWERS}{busy}"), &[])).unwrap();
        assert_eq!(told(&studio.plugins, "busy", "state"), "running");
        std::thread::sleep(Duration::from_millis(500));
        studio.plugins.stop_local("busy");
        if cfg!(windows) {
            // (a program running in a folder holds it: Windows does not rename it)
            let (dir, moved) = (root.join("plugins/busy"), root.join("plugins/moved"));
            assert!(within(2, || std::fs::rename(&dir, &moved).is_ok()), "the program the launcher started still holds its folder");
        } else {
            let pid = std::fs::read_to_string(root.join("plugin-data/busy/pid")).unwrap();
            let gone = || !Command::new("kill").args(["-0", pid.trim()]).stderr(Stdio::null()).status().unwrap().success();
            assert!(within(2, gone), "the program the launcher started still runs");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The running version was stopped for its replacement, which then could not be put in its place: it was gone from
    /// the list, though its files were all there.
    #[cfg(windows)]
    #[test]
    fn a_replacement_that_cannot_be_installed_leaves_the_old_version_running() {
        use std::os::windows::fs::OpenOptionsExt;
        let (root, studio) = plugin_studio("replace");
        let version = |v: &str| script_plugin("steady", v, &format!("{ANSWERS}{WAITS}"), &[("notes.txt", b"kept")]);
        studio.plugins.install_zip_bytes(&studio, &version("1.0.0")).unwrap();
        // (a file of it open in another program, which shares it with no one)
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(root.join("plugins/steady/notes.txt"));
        let open = held.unwrap();
        let refused = studio.plugins.install_zip_bytes(&studio, &version("2.0.0")).err();
        drop(open);
        assert!(refused.as_deref().is_some_and(|e| e.contains("cannot replace")), "{refused:?}");
        assert_eq!((told(&studio.plugins, "steady", "state"), told(&studio.plugins, "steady", "version")), ("running".into(), "1.0.0".into()));
        studio.plugins.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// "plugin exited before answering" says nothing to do: what the plugin wrote last does.
    #[test]
    fn a_plugin_that_ends_before_it_answers_says_what_it_wrote_last() {
        let (root, studio) = plugin_studio("why");
        let says = if cfg!(windows) { "echo pyhton is not a command 1>&2\r\nexit /b 1\r\n" } else { "echo pyhton is not a command >&2\nexit 1\n" };
        let installed = studio.plugins.install_zip_bytes(&studio, &script_plugin("broken", "1.0.0", says, &[])).unwrap();
        assert_eq!((installed.id.as_str(), told(&studio.plugins, "broken", "state").as_str()), ("broken", "failed"));
        let why = told(&studio.plugins, "broken", "error");
        assert!(why.contains("pyhton is not a command"), "{why}");
        // A client of the gateway is told that it does not run; its log is for the person at this computer.
        let shared = crate::api::discovery::document(&studio, "http://127.0.0.1:8080", true).get("plugins").unwrap().to_json();
        assert!(shared.contains("\"failed\"") && !shared.contains("pyhton"), "{shared}");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A plugin whose program ends by itself is started again, with nobody at the control UI.
    #[test]
    fn a_plugin_that_crashes_is_started_again() {
        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-plugins-crash-"));
        let crashes_once = if cfg!(windows) {
            "if exist \"%OAIY_PLUGIN_DATA_DIR%\\ran\" goto again\r\necho x>\"%OAIY_PLUGIN_DATA_DIR%\\ran\"\r\nexit /b 3\r\n:again\r\n"
        } else {
            "if [ ! -e \"$OAIY_PLUGIN_DATA_DIR/ran\" ]; then echo x >\"$OAIY_PLUGIN_DATA_DIR/ran\"; exit 3; fi\n"
        };
        std::fs::create_dir_all(root.join("plugins")).unwrap();
        let zip = script_plugin("fragile", "1.0.0", &format!("{ANSWERS}{crashes_once}{WAITS}"), &[]);
        std::fs::write(root.join("plugins/fragile.zip"), zip).unwrap();
        let config = root.join("oaiy-studio.json");
        crate::config::save(&config, &crate::config::default_json()).unwrap();
        let args = crate::Args { config, open: Some("none".into()), ui_port: Some(0), port: Some(0), start_llm: false };
        let running = crate::launch(&args, true).unwrap();
        let (plugins, ran) = (&running.studio.plugins, root.join("plugin-data/fragile/ran"));
        assert!(within(5, || ran.exists() && told(plugins, "fragile", "state") != "running"), "it ends once: {}", plugins.log.tail(20));
        assert!(within(10, || told(plugins, "fragile", "state") == "running"), "{}", plugins.log.tail(20));
        running.studio.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Restarted by hand with a manifest that cannot be read (being edited, say), it was "restarting" for ever: nothing
    /// was starting it, and nothing said why.
    #[test]
    fn a_plugin_whose_manifest_cannot_be_read_says_so_when_it_is_restarted() {
        let (root, studio) = plugin_studio("unreadable");
        studio.plugins.install_zip_bytes(&studio, &script_plugin("steady", "1.0.0", &format!("{ANSWERS}{WAITS}"), &[])).unwrap();
        let manifest = root.join("plugins").join("steady").join("manifest.json");
        let as_it_was = std::fs::read(&manifest).unwrap();
        std::fs::write(&manifest, b"{ half an edit").unwrap();
        let why = studio.plugins.restart_local(&studio, "steady").unwrap_err();
        assert_eq!((told(&studio.plugins, "steady", "state"), told(&studio.plugins, "steady", "error")), ("failed".to_string(), why));
        // Put right, it is started again.
        std::fs::write(&manifest, as_it_was).unwrap();
        studio.plugins.restart_local(&studio, "steady").unwrap();
        assert_eq!(told(&studio.plugins, "steady", "state"), "running");
        studio.plugins.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The example in `examples/plugins/template-llm`, which a new plugin is copied from, does what `docs/PLUGINS.md`
    /// and its README say, installed as a person installs it and asked through the gateway. (Where Python is.)
    #[test]
    fn the_example_plugin_works_through_the_gateway() {
        let python = if cfg!(windows) { "python" } else { "python3" };
        if !std::process::Command::new(python).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return;
        }
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/plugins/template-llm");
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&example).unwrap().flatten().filter(|f| f.path().is_file())
            .map(|f| (f.file_name().into_string().unwrap(), std::fs::read(f.path()).unwrap())).collect();
        if !cfg!(windows) {
            let manifest = files.iter_mut().find(|(name, _)| name == "manifest.json").unwrap();
            manifest.1 = String::from_utf8(manifest.1.clone()).unwrap().replace("run.cmd", "run.sh").into_bytes();
        }
        let entries: Vec<(&str, &[u8])> = files.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();

        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-example-plugin-"));
        std::fs::create_dir_all(&root).unwrap();
        let config = root.join("oaiy-studio.json");
        crate::config::save(&config, &crate::config::default_json()).unwrap();
        let running = crate::launch(&crate::Args { config, open: Some("none".into()), ui_port: Some(0), port: Some(0), start_llm: false }, true).unwrap();
        let plugins = &running.studio.plugins;
        plugins.install_zip_bytes(&running.studio, &zip_install::build_test_zip_stored(&entries)).unwrap();
        let gateway = running.gateway_url.strip_prefix("http://").unwrap().to_string();
        let ask = |method: &str, path: &str, body: &str| {
            let answer = fetch(&gateway, method, path, &[("Content-Type", "application/json")], body.as_bytes(), Duration::from_secs(20)).unwrap();
            let (status, kind) = (answer.status, answer.header("content-type").unwrap_or("").to_string());
            (status, kind, String::from_utf8(answer.body(1 << 20).unwrap()).unwrap())
        };

        assert!(ask("GET", "/v1/models", "").2.contains("template-echo-llm"));
        assert!(ask("GET", "/ext/template-llm/ping", "").2.contains("\"ok\": true"));
        let ticks = ask("GET", "/ext/template-llm/stream", "");
        assert!(ticks.1.starts_with("text/event-stream") && ticks.2.matches("data: ").count() == 3, "{ticks:?}");
        let chat = r#""messages":[{"role":"user","content":[{"type":"text","text":"hello there"}]}]"#;
        for (path, asks) in [("/v1/chat/completions", chat), ("/v1/completions", r#""prompt":"hello there""#)] {
            for model in ["template-echo-llm", "plugin:template-llm/template-echo-llm"] {
                let whole = ask("POST", path, &format!(r#"{{"model":"{model}",{asks}}}"#));
                assert!(whole.0 == 200 && whole.2.contains("You said: hello there"), "{path}: {whole:?}");
            }
            let streamed = ask("POST", path, &format!(r#"{{"model":"template-echo-llm","stream":true,{asks}}}"#));
            assert!(streamed.0 == 200 && streamed.1.starts_with("text/event-stream"), "{path}: {streamed:?}");
            assert!(streamed.2.contains("\"there \"") && streamed.2.ends_with("data: [DONE]\n\n"), "{path}: {streamed:?}");
        }
        // Its model is let go when OAIY asks, which it says, and is back with the next request.
        plugins.unload_plugin("template-llm", "a test").unwrap();
        assert!(ask("GET", "/ext/template-llm/ping", "").2.contains("\"unload_count\": 1"));
        assert!(plugins.list_models().iter().all(|m| !m.loaded));
        assert_eq!(ask("POST", "/v1/completions", r#"{"model":"template-echo-llm","prompt":"x"}"#).0, 200);

        // Nothing was written beside its files, which is what the desktop checks before it starts it again.
        let mut left: Vec<String> = std::fs::read_dir(root.join("plugins").join("template-llm")).unwrap().flatten().map(|f| f.file_name().into_string().unwrap()).collect();
        let mut came: Vec<String> = files.iter().map(|(name, _)| name.clone()).collect();
        left.sort();
        came.sort();
        assert_eq!(left, came);
        running.studio.shutdown();
        let _ = std::fs::remove_dir_all(root);
    }

    /// One that ends each time it is started is left ended after three more tries, with why; Restart, or a long run, gives
    /// it its tries back.
    #[test]
    fn a_plugin_that_keeps_crashing_is_left_after_three_restarts() {
        let (root, studio) = plugin_studio("gives-up");
        let plugins = &studio.plugins;
        let ends = if cfg!(windows) {
            "echo x>>\"%OAIY_PLUGIN_DATA_DIR%\\starts\"\r\necho out of memory 1>&2\r\nexit /b 3\r\n"
        } else {
            "echo x >>\"$OAIY_PLUGIN_DATA_DIR/starts\"\necho out of memory >&2\nexit 3\n"
        };
        plugins.install_zip_bytes(&studio, &script_plugin("doomed", "1.0.0", &format!("{ANSWERS}{ends}"), &[])).unwrap();
        let ended = || within(5, || told(plugins, "doomed", "state") != "running");
        // (the plugins are looked after as if the waits, 16 seconds at the most, had gone by)
        let later = |seconds: u64| Instant::now() + Duration::from_secs(seconds);
        for wait in ["after 1 s (try 1 of 3)", "after 4 s (try 2 of 3)", "after 16 s (try 3 of 3)"] {
            assert!(ended());
            let why = told(plugins, "doomed", "error");
            assert!(why.contains(wait) && why.contains("out of memory"), "{wait}: {why}");
            assert_eq!(told(plugins, "doomed", "state"), "restarting");
            plugins.look_after(&studio, Instant::now());
            assert_eq!(told(plugins, "doomed", "state"), "restarting", "not before its time");
            plugins.look_after(&studio, later(17));
        }
        assert!(ended());
        assert_eq!(told(plugins, "doomed", "state"), "exited");
        assert!(told(plugins, "doomed", "error").contains("out of memory. It was started again 3 times"), "{}", told(plugins, "doomed", "error"));
        plugins.look_after(&studio, later(3600));
        let starts = || std::fs::read_to_string(root.join("plugin-data/doomed/starts")).unwrap().lines().count();
        assert_eq!((told(plugins, "doomed", "state"), starts()), ("exited".into(), 4));
        // Started by hand it is a plugin like another.
        let _ = plugins.restart_local(&studio, "doomed");
        assert!(ended() && told(plugins, "doomed", "error").contains("(try 1 of 3)"), "{}", told(plugins, "doomed", "error"));
        // And so is one that ran for a minute before it ended: no try counts against it.
        plugins.look_after(&studio, later(2));
        assert!(within(5, || starts() == 6));
        std::thread::sleep(Duration::from_millis(500));
        plugins.look_after(&studio, later(61));
        assert!(told(plugins, "doomed", "error").contains("(try 1 of 3)"), "{}", told(plugins, "doomed", "error"));
        plugins.shutdown();
        std::fs::remove_dir_all(root).unwrap();
    }

    fn sample_v5_manifest() -> &'static str {
        r#"{
            "schemaVersion": 5,
            "id": "custom-realtime-engine",
            "name": "Custom Realtime Engine",
            "version": "1.0.0",
            "pluginApiVersion": 1,
            "entry": { "kind": "process", "command": "custom-engine-plugin.exe", "args": [] },
            "capabilities": ["oaiy.api.route", "oaiy.inference.realtime", "oaiy.gateway.call", "oaiy.gpu.lease"],
            "api": {
                "transport": "loopback_http",
                "routes": [
                    {
                        "prefix": "/v1/realtime",
                        "methods": ["GET", "POST", "DELETE"],
                        "streaming": true,
                        "auth": "gateway",
                        "queryKeyAuth": true,
                        "description": "Custom streaming endpoints"
                    }
                ]
            },
            "inference": {
                "kinds": ["realtime"],
                "modelCatalog": "catalog.json",
                "gpu": {
                    "needsLease": true,
                    "defaultVramGb": 8.0,
                    "canUnload": true,
                    "devicePolicy": "auto"
                }
            }
        }"#
    }

    #[test]
    fn parses_valid_v5_manifest() {
        let dir = Path::new("plugins/custom-realtime-engine");
        let parsed = parse_manifest_bytes(sample_v5_manifest().as_bytes(), dir).expect("valid v5");
        assert_eq!(parsed.id, "custom-realtime-engine");
        assert_eq!(parsed.routes.len(), 1);
        assert_eq!(parsed.routes[0].prefix, "/v1/realtime");
        assert!(parsed.routes[0].streaming);
        assert!(parsed.routes[0].query_key_auth);
        let inf = parsed.inference.expect("inference present");
        assert_eq!(inf.kinds, vec!["realtime"]);
        assert!(inf.gpu.can_unload);
        assert_eq!(inf.model_catalog, Some(dir.join("catalog.json")));
    }

    #[test]
    fn refuses_v5_sections_under_v4() {
        let raw = sample_v5_manifest().replace("\"schemaVersion\": 5", "\"schemaVersion\": 4");
        let err = parse_manifest_bytes(raw.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("schemaVersion 5"), "got: {err}");
    }

    #[test]
    fn refuses_reserved_core_route_hijack() {
        for bad in [
            "/v1/chat",
            "/v1/chat/completions",
            "/v1/models",
            "/v1/discovery",
            "/health",
            "/files/secret",
            "/api/config",
            "/ext/other-plugin/foo",
        ] {
            let err = validate_route_prefix("my-plugin", bad).unwrap_err();
            assert!(!err.is_empty(), "expected error for {bad}");
        }
        assert_eq!(validate_route_prefix("my-plugin", "/v1/rerank/").unwrap(), "/v1/rerank");
        assert_eq!(validate_route_prefix("my-plugin", "/ext/my-plugin/ping").unwrap(), "/ext/my-plugin/ping");
    }

    #[test]
    fn refuses_non_loopback_http_endpoint_ssrf() {
        assert!(validate_loopback_addr("127.0.0.1:43210").is_ok());
        assert!(validate_loopback_addr("[::1]:43210").is_ok());
        assert!(validate_loopback_addr("169.254.169.254:80").is_err());
        assert!(validate_loopback_addr("0.0.0.0:8080").is_err());
        assert!(validate_loopback_addr("192.168.1.5:8080").is_err());
        assert!(validate_loopback_addr("127.0.0.1:0").is_err());
    }

    #[test]
    fn enforces_capabilities_for_routes_and_inference() {
        let missing_route_cap = sample_v5_manifest().replace("\"oaiy.api.route\", ", "");
        let err = parse_manifest_bytes(missing_route_cap.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("oaiy.api.route"), "got: {err}");

        let missing_inf_cap = sample_v5_manifest().replace("\"oaiy.inference.realtime\", ", "");
        let err = parse_manifest_bytes(missing_inf_cap.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("oaiy.inference.realtime"), "got: {err}");

        let missing_gpu_cap = sample_v5_manifest().replace(", \"oaiy.gpu.lease\"", "");
        let err = parse_manifest_bytes(missing_gpu_cap.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("oaiy.gpu.lease"), "got: {err}");

        let bad_methods = sample_v5_manifest().replace(r#"["GET", "POST", "DELETE"]"#, r#""GET""#);
        let err = parse_manifest_bytes(bad_methods.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("methods must be an array"), "got: {err}");
    }

    #[test]
    fn refuses_catalog_path_traversal() {
        let bad = sample_v5_manifest().replace("\"catalog.json\"", "\"../../etc/passwd\"");
        let err = parse_manifest_bytes(bad.as_bytes(), Path::new(".")).unwrap_err();
        assert!(err.contains("traverse"), "got: {err}");
    }

    #[test]
    fn route_matching_prefers_longest_prefix_and_checks_method() {
        let mgr = PluginManager::new();
        mgr.provide_external(vec![ExternalPlugin {
            id: "ext-a".into(),
            name: "Ext A".into(),
            version: "1.0.0".into(),
            dir: PathBuf::from("."),
            addr: "127.0.0.1:49001".into(),
            http_token: "tok-a".into(),
            capabilities: vec!["oaiy.api.route".into()],
            routes: vec![
                PluginRoute {
                    prefix: "/v1/custom".into(),
                    methods: vec!["GET".into(), "DELETE".into()],
                    streaming: false,
                    auth: "gateway".into(),
                    query_key_auth: false,
                    description: "Base".into(),
                    operations: vec![],
                },
                PluginRoute {
                    prefix: "/v1/custom/stream".into(),
                    methods: vec!["GET".into(), "POST".into()],
                    streaming: true,
                    auth: "gateway".into(),
                    query_key_auth: true,
                    description: "Stream".into(),
                    operations: vec![],
                },
            ],
            inference: None,
            initial_models: vec![],
        }]);

        let m = mgr.match_route("POST", "/v1/custom/stream/123").expect("matches longer prefix");
        assert_eq!(m.route.prefix, "/v1/custom/stream");
        assert!(mgr.match_route("DELETE", "/v1/custom/stream/123").is_none());
        assert!(mgr.match_route("DELETE", "/v1/custom/other").is_some());
        assert!(mgr.match_route("POST", "/v1/custom/other").is_none(), "POST disallowed on /v1/custom");
        let m2 = mgr.match_route("GET", "/v1/custom/other").expect("GET allowed");
        assert_eq!(m2.route.prefix, "/v1/custom");
        assert!(!mgr.broker_authorized("ext-a", "tok-a"), "route permission does not grant GPU access");
    }

    #[test]
    fn end_to_end_llm_inference_streaming_api_auth_catalog_and_gpu_broker() {
        use oaiy_engine::http::{respond, serve, Stream};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Start a live mock schemaVersion 5 plugin loopback HTTP server.
        let token = "oaiy_plg_test_secret_token".to_string();
        let unloads = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock plugin");
        let plugin_addr = listener.local_addr().unwrap().to_string();
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let tok = token.clone();
            let unloads = Arc::clone(&unloads);
            let stop_flag = Arc::clone(&stop_flag);
            std::thread::spawn(move || {
                let _ = listener.set_nonblocking(false);
                for stream in listener.incoming().flatten() {
                    if stop_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let tok = tok.clone();
                    let unloads = Arc::clone(&unloads);
                    std::thread::spawn(move || {
                        serve(stream, |req, w| {
                            if req.header("authorization") != Some(&format!("Bearer {tok}")) {
                                respond(w, 401, "application/json", br#"{"error":"unauthorized"}"#, true)?;
                                return Ok(true);
                            }
                            match (req.method.as_str(), req.route()) {
                                ("GET", "/v1/models") => {
                                    if unloads.load(Ordering::SeqCst) > 0 {
                                        respond(w, 200, "application/json", br#"{"data":[]}"#, true)?;
                                        return Ok(true);
                                    }
                                    respond(
                                        w,
                                        200,
                                        "application/json",
                                        br#"{"object":"list","data":[
                                            {"id":"other-llm","type":"llm","default":false},
                                            {"id":"test-plugin-llm","type":"llm","default":true,"owned_by":"plugin:test-llm","loaded":true},
                                            {"id":"custom-motion","type":"motion","generator":"demo","fps":25,"plugin":"other"},
                                            {"id":"undeclared","type":"image"},
                                            {"id":"plugin:other/name","type":"llm"}
                                        ]}"#,
                                        true,
                                    )?;
                                }
                                ("POST", "/v1/chat/completions") => {
                                    let body = Json::parse(&req.body).unwrap_or(Json::Null);
                                    let stream_mode = bool_or(&body, "stream", false);
                                    let model = str_or(&body, "model", "test-plugin-llm");
                                    if stream_mode {
                                        let mut s = Stream::start(w, "text/event-stream")?;
                                        s.send(b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n")?;
                                        s.send(b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"plugin!\"}}]}\n\n")?;
                                        s.send(b"data: [DONE]\n\n")?;
                                        s.finish()?;
                                    } else {
                                        let reply = Json::obj([
                                            ("id", Json::str("c-buf")),
                                            ("model", Json::str(model)),
                                            (
                                                "choices",
                                                Json::Arr(vec![Json::obj([(
                                                    "message",
                                                    Json::obj([
                                                        ("role", Json::str("assistant")),
                                                        ("content", Json::str("Buffered plugin reply")),
                                                    ]),
                                                )])]),
                                            ),
                                        ]);
                                        respond(w, 200, "application/json", reply.to_json().as_bytes(), true)?;
                                    }
                                }
                                ("POST", "/internal/unload") => {
                                    let n = unloads.fetch_add(1, Ordering::SeqCst) + 1;
                                    let reply = Json::obj([("ok", Json::Bool(true)), ("unloads", Json::Int(n as i64))]);
                                    respond(w, 200, "application/json", reply.to_json().as_bytes(), true)?;
                                }
                                ("GET", "/ext/test-llm/ping") => {
                                    let q = req.query("echo").unwrap_or_default();
                                    let reply = Json::obj([
                                        ("pong", Json::Bool(true)),
                                        ("echo", Json::str(q)),
                                        ("saw_key", Json::Bool(req.query("key").is_some())),
                                    ]);
                                    respond(w, 200, "application/json", reply.to_json().as_bytes(), true)?;
                                }
                                ("GET", "/ext/test-llm/stream") => {
                                    let mut s = Stream::start(w, "text/event-stream")?;
                                    s.send(b"data: {\"tick\":1}\n\n")?;
                                    s.send(b"data: {\"tick\":2}\n\n")?;
                                    s.finish()?;
                                }
                                _ => {
                                    respond(w, 404, "application/json", br#"{"error":"not_found"}"#, true)?;
                                }
                            }
                            Ok(true)
                        });
                    });
                }
            });
        }

        // 2. Launch a real Studio instance on ephemeral ports with a gateway API key & plugin catalog.
        let dir = std::env::temp_dir().join(format!("oaiy-plugin-e2e-{}", crate::util::random_id("")));
        std::fs::create_dir_all(&dir).unwrap();
        let catalog_path = dir.join("plugin-catalog.json");
        std::fs::write(
            &catalog_path,
            br#"{"models":[{"id":"test-plugin-card","name":"Plugin Model Card","group":"llm","size_gb":1.5,"parts":[]}]}"#,
        )
        .unwrap();
        let cfg_path = dir.join("oaiy-studio.json");
        let mut cfg = crate::config::default_json();
        if let Some(mut gw) = cfg.get("gateway").cloned() {
            crate::util::set(&mut gw, "api_key", Json::str("sk-gw-test-123"));
            crate::util::set(&mut cfg, "gateway", gw);
        }
        crate::config::save(&cfg_path, &cfg).unwrap();

        let running = crate::launch(
            &crate::Args {
                config: cfg_path,
                open: Some("none".into()),
                ui_port: Some(0),
                port: Some(0),
                start_llm: false,
            },
            true,
        )
        .expect("launch studio");

        // 3. Register the plugin via Studio::provide_plugins (same path OAIY Desktop uses).
        running.studio.provide_plugins(vec![ExternalPlugin {
            id: "test-llm".into(),
            name: "Test LLM Plugin".into(),
            version: "1.0.0".into(),
            dir: dir.clone(),
            addr: plugin_addr.clone(),
            http_token: token.clone(),
            capabilities: vec!["oaiy.api.route".into(), "oaiy.inference.llm".into(), "oaiy.inference.motion".into(), "oaiy.gpu.lease".into()],
            routes: vec![PluginRoute {
                prefix: "/ext/test-llm".into(),
                methods: vec!["GET".into(), "POST".into()],
                streaming: true,
                auth: "gateway".into(),
                query_key_auth: true,
                description: "Custom plugin API".into(),
                operations: vec![PluginRouteOp {
                    method: "GET".into(),
                    path: "/ext/test-llm/ping".into(),
                    description: "Ping".into(),
                }],
            }],
            inference: Some(PluginInference {
                kinds: vec!["llm".into(), "motion".into()],
                model_catalog: Some(catalog_path),
                gpu: PluginGpu {
                    needs_lease: false,
                    default_vram_gb: 2.0,
                    can_unload: true,
                    device_policy: "coexist".into(),
                },
                endpoints: PluginEndpoints::default(),
            }),
            initial_models: parse_models_json_bytes("test-llm", "llm", br#"[{"id":"stale-launch-model"}]"#),
        }]);

        let gw_addr = running.gateway_url.strip_prefix("http://").unwrap().to_string();
        let ui_addr = running.ui_url.strip_prefix("http://").unwrap().to_string();
        let gw_auth = [("Authorization", "Bearer sk-gw-test-123")];

        // 4. Verify custom API route enforces gateway auth (401 without key, 200 with Bearer or ?key=).
        let unauth = fetch(&gw_addr, "GET", "/ext/test-llm/ping?echo=hi", &[], b"", Duration::from_secs(5)).unwrap();
        assert_eq!(unauth.status, 401, "gateway key must guard plugin routes");

        let ping = fetch(&gw_addr, "GET", "/ext/test-llm/ping?echo=hello", &gw_auth, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(ping.status, 200);
        let ping_json = Json::parse(&ping.body(65536).unwrap()).unwrap();
        assert_eq!(str_or(&ping_json, "echo", ""), "hello");
        let ping = fetch(&gw_addr, "GET", "/ext/test-llm/ping?k%65y=sk-gw-test-123&echo=a%26b&key=again", &[], b"", Duration::from_secs(5)).unwrap();
        let ping_json = Json::parse(&ping.body(65536).unwrap()).unwrap();
        assert_eq!(str_or(&ping_json, "echo", ""), "a&b");
        assert!(!bool_or(&ping_json, "saw_key", true), "the host consumes every gateway credential");

        let qstream = fetch(&gw_addr, "GET", "/ext/test-llm/stream?key=sk-gw-test-123", &[], b"", Duration::from_secs(5)).unwrap();
        assert_eq!(qstream.status, 200);
        let sbody = String::from_utf8(qstream.body(65536).unwrap()).unwrap();
        assert!(sbody.contains("\"tick\":1") && sbody.contains("\"tick\":2"), "SSE stream: {sbody}");

        // 5. Verify /v1/models and /v1/discovery expose the plugin's LLM & custom route.
        let models_resp = fetch(&gw_addr, "GET", "/v1/models", &gw_auth, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(models_resp.status, 200);
        let models_doc = Json::parse(&models_resp.body(262144).unwrap()).unwrap();
        assert!(
            models_doc
                .get("data")
                .and_then(Json::as_array)
                .unwrap()
                .iter()
                .any(|m| str_or(m, "id", "") == "test-plugin-llm" && str_or(m, "plugin", "") == "test-llm"),
            "plugin model missing from /v1/models"
        );
        let listed = models_doc.get("data").unwrap().as_array().unwrap();
        assert_eq!(listed.len(), 3, "undeclared kinds and reserved names must be ignored");
        let custom = listed.iter().find(|m| str_or(m, "type", "") == "motion").unwrap();
        assert_eq!(str_or(custom, "plugin", ""), "test-llm");
        assert_eq!(str_or(custom, "generator", ""), "demo");
        assert_eq!(custom.get("fps"), Some(&Json::Int(25)));

        let disc_resp = fetch(&gw_addr, "GET", "/v1/discovery", &gw_auth, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(disc_resp.status, 200);
        let disc_doc = Json::parse(&disc_resp.body(524288).unwrap()).unwrap();
        assert!(disc_doc.get("endpoints").and_then(Json::as_array).unwrap().iter().any(|e| str_or(e, "path", "") == "/ext/test-llm"));
        assert!(disc_doc.get("plugins").and_then(Json::as_array).unwrap().iter().any(|p| str_or(p, "id", "") == "test-llm"));
        assert_eq!(disc_doc.get("defaults").unwrap().get("llm"), Some(&Json::str("test-plugin-llm")));
        let custom = disc_doc.get("models").unwrap().get("motion").unwrap().at(0).unwrap();
        assert_eq!(str_or(custom, "plugin", ""), "test-llm");
        assert_eq!(str_or(custom, "generator", ""), "demo");
        assert_eq!(custom.get("fps"), Some(&Json::Int(25)));

        // 6. Verify /v1/chat/completions routes buffered & streaming SSE straight to the plugin (NO oaiy-llm-server needed!).
        let chat_headers = [("Authorization", "Bearer sk-gw-test-123"), ("Content-Type", "application/json")];
        let no_model = fetch(&gw_addr, "POST", "/v1/chat/completions", &chat_headers, br#"{"messages":[]}"#, Duration::from_secs(5)).unwrap();
        let default_reply = Json::parse(&no_model.body(65536).unwrap()).unwrap();
        assert_eq!(str_or(&default_reply, "model", ""), "test-plugin-llm");
        let collision_cfg = Json::parse(br#"{"llm":{"models":[{"name":"test-plugin-llm"}]}}"#).unwrap();
        let listed = running.studio.plugins.public_models(&collision_cfg);
        assert_eq!(listed[0].id, "plugin:test-llm/test-plugin-llm");
        let target = running.studio.plugins.find_inference_plugin("llm", &listed[0].id).unwrap();
        assert_eq!(target.model_id, "test-plugin-llm");
        assert!(running.studio.plugins.find_inference_plugin("image", &listed[0].id).is_none());
        let unavailable = fetch(&gw_addr, "POST", "/v1/chat/completions", &chat_headers,
            br#"{"model":"plugin:other/name","messages":[]}"#, Duration::from_secs(5)).unwrap();
        assert_eq!(unavailable.status, 404);
        let chat_buf = fetch(
            &gw_addr,
            "POST",
            "/v1/chat/completions",
            &chat_headers,
            br#"{"model":"test-plugin-llm","stream":false,"messages":[{"role":"user","content":"hi"}]}"#,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(chat_buf.status, 200);
        let chat_buf_text = String::from_utf8(chat_buf.body(65536).unwrap()).unwrap();
        assert!(chat_buf_text.contains("Buffered plugin reply"), "got: {chat_buf_text}");
        let playground = fetch(
            &ui_addr, "POST", "/api/play/chat", &[("Content-Type", "application/json")],
            br#"{"model":"plugin:test-llm/test-plugin-llm","messages":[]}"#, Duration::from_secs(5),
        ).unwrap();
        let reply = Json::parse(&playground.body(65536).unwrap()).unwrap();
        assert_eq!(str_or(&reply, "model", ""), "test-plugin-llm");

        let chat_sse = fetch(
            &gw_addr,
            "POST",
            "/v1/chat/completions",
            &chat_headers,
            br#"{"model":"plugin:test-llm/test-plugin-llm","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(chat_sse.status, 200);
        let sse_text = String::from_utf8(chat_sse.body(65536).unwrap()).unwrap();
        assert!(sse_text.contains("Hello ") && sse_text.contains("plugin!") && sse_text.contains("[DONE]"), "SSE: {sse_text}");

        // 7. Verify modelCatalog merged into /api/downloads.
        let dl_resp = fetch(&ui_addr, "GET", "/api/downloads", &[], b"", Duration::from_secs(5)).unwrap();
        assert_eq!(dl_resp.status, 200);
        let dl_doc = Json::parse(&dl_resp.body(1 << 20).unwrap()).unwrap();
        assert!(
            dl_doc
                .get("models")
                .and_then(Json::as_array)
                .unwrap()
                .iter()
                .any(|m| str_or(m, "id", "") == "test-plugin-card" && str_or(m, "plugin", "") == "test-llm"),
            "plugin modelCatalog missing from /api/downloads"
        );

        // 8. Verify GPU lease broker + /api/resources + /api/plugins/:id/unload.
        let brk_bad = fetch(
            &ui_addr,
            "POST",
            "/api/plugins/gpu/acquire",
            &[("Content-Type", "application/json"), ("X-OAIY-Broker-Token", "wrong")],
            br#"{"plugin_id":"test-llm","device":"gpu1","vram_gb":4.0}"#,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(brk_bad.status, 401);

        assert!(!running.studio.plugins.broker_authorized("other", &token));
        let brk_ok = fetch(
            &ui_addr,
            "POST",
            "/api/plugins/gpu/acquire",
            &[("Content-Type", "application/json"), ("X-OAIY-Broker-Token", token.as_str())],
            br#"{"plugin_id":"test-llm","device":"gpu1","vram_gb":4.0,"device_policy":"coexist"}"#,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(brk_ok.status, 200);

        let res_resp = fetch(&ui_addr, "GET", "/api/resources", &[], b"", Duration::from_secs(5)).unwrap();
        let res_text = String::from_utf8(res_resp.body(262144).unwrap()).unwrap();
        assert!(res_text.contains("\"test-llm\"") && res_text.contains("\"gpu1\""), "resources: {res_text}");

        let unload_resp = fetch(&ui_addr, "POST", "/api/plugins/test-llm/unload", &[], b"{}", Duration::from_secs(5)).unwrap();
        assert_eq!(unload_resp.status, 200);
        assert_eq!(unloads.load(Ordering::SeqCst), 1, "plugin /internal/unload must be invoked");
        assert!(running.studio.plugins.active_gpu_leases().is_empty());
        assert!(running.studio.plugins.list_models().is_empty(), "empty model list supersedes the handshake");

        // Clean shutdown.
        stop_flag.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(&plugin_addr);
        running.studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
