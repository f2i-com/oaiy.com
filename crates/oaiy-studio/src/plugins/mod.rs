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
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write as _};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, RwLock};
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
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LocalRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ManagedLocalPlugin {
    manifest: ParsedManifest,
    dir: PathBuf,
    state: String,
    error: Option<String>,
    runtime: Option<LocalRuntime>,
}

/// Active GPU lease acquired by a plugin through the GPU broker.
#[derive(Clone, Debug)]
pub struct GpuLeaseRecord {
    pub plugin_id: String,
    pub device: String,
    pub vram_gb: f64,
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
        let plugins_root = self.plugins_root(studio);
        let installed = zip_install::install_zip_into(bytes, &plugins_root, |id| {
            self.stop_local(id);
        })?;
        self.log.push(format!(
            "plugins: {} plugin {} v{} from ZIP into {}",
            if installed.replaced { "upgraded" } else { "installed" },
            installed.id,
            installed.version,
            installed.dir.display()
        ));
        self.sync_local(studio);
        Ok(installed)
    }

    /// Uninstall a local plugin by id: stops its process, deletes its directory, and clears caches.
    pub fn uninstall_local(&self, studio: &crate::Studio, id: &str) -> Result<(), String> {
        require_standalone(studio)?;
        if !is_valid_plugin_id(id) {
            return Err(format!("invalid plugin id {id:?}"));
        }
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
            return Err(format!("cannot remove plugin {id}: {last_err}"));
        }
        self.log.push(format!("plugins: uninstalled local plugin {id}"));
        self.sync_local(studio);
        Ok(())
    }

    /// Scan `<studio.root>/<plugins.dir>` (auto-extracting any dropped `.zip` plugin packages)
    /// and start/stop standalone schemaVersion 5 plugins.
    pub fn sync_local(&self, studio: &crate::Studio) {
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
            self.start_local_one(studio, dir, manifest);
        }
        self.model_cache.write().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// Restart one local plugin by id.
    pub fn restart_local(&self, studio: &crate::Studio, id: &str) -> Result<(), String> {
        require_standalone(studio)?;
        let (info, runtime) = {
            let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
            let Some(managed) = local.get_mut(id) else {
                return Err(format!("no local plugin named {id:?}"));
            };
            managed.state = "restarting".into();
            managed.error = None;
            (managed.dir.clone(), managed.runtime.take())
        };
        drop(runtime);
        self.release_gpu_lease(id);
        let manifest = parse_manifest_dir(&info)?;
        self.start_local_one(studio, info, manifest);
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

    fn start_local_one(&self, studio: &crate::Studio, dir: PathBuf, manifest: ParsedManifest) {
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
                local.insert(
                    id,
                    ManagedLocalPlugin {
                        manifest,
                        dir,
                        state: "running".into(),
                        error: None,
                        runtime: Some(rt),
                    },
                );
            }
            Err(why) => {
                self.log.push(format!("plugins: {} failed to start: {why}", id));
                let mut local = self.local.lock().unwrap_or_else(|p| p.into_inner());
                local.insert(
                    id,
                    ManagedLocalPlugin {
                        manifest,
                        dir,
                        state: "failed".into(),
                        error: Some(why),
                        runtime: None,
                    },
                );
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

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", manifest.entry_command.display()))?;
        let mut stdin = child.stdin.take().ok_or("plugin stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("plugin stdout unavailable")?;
        let stderr = child.stderr.take();

        let pending: Arc<Mutex<HashMap<i64, Sender<Result<Json, String>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // Drain stderr into plugin logs.
        if let Some(err_pipe) = stderr {
            let log = Arc::clone(&self.log);
            let pid = manifest.id.clone();
            let _ = std::thread::Builder::new()
                .name(format!("plugin-err-{pid}"))
                .spawn(move || {
                    let reader = BufReader::new(err_pipe);
                    for line in reader.lines().map_while(Result::ok) {
                        let t = line.trim();
                        if !t.is_empty() {
                            log.push(format!("[{pid}] {t}"));
                        }
                    }
                });
        }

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
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("failed writing plugin.init: {e}"));
        }

        let init_result = match rx.recv_timeout(INIT_TIMEOUT) {
            Ok(Ok(res)) => res,
            Ok(Err(e)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("plugin.init failed: {e}"));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("plugin.init timed out after {}s", INIT_TIMEOUT.as_secs()));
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
                let _ = child.kill();
                let _ = child.wait();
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
            let alive = m.runtime.as_mut().is_some_and(LocalRuntime::is_alive);
            if !alive {
                if m.runtime.is_some() {
                    m.runtime = None;
                    self.release_gpu_lease(&m.manifest.id);
                    m.state = "exited".into();
                    m.error = Some("plugin process exited unexpectedly".into());
                }
                continue;
            }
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
            return Err(format!("plugin {plugin_id} did not release its GPU worker"));
        }
        self.release_gpu_lease(plugin_id);
        self.model_cache
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(plugin_id);
        Ok(result)
    }

    /// Best-effort unload of every idle `can_unload` inference plugin before a core engine takes VRAM.
    pub fn unload_all_unloadable(&self, reason: &str) {
        for plugin in self.live_plugins() {
            if plugin.inference.as_ref().is_some_and(|i| i.gpu.can_unload) {
                if let Err(e) = self.unload_plugin(&plugin.id, reason) {
                    self.log.push(format!("plugins: could not unload {}: {e}", plugin.id));
                } else {
                    self.log.push(format!("plugins: asked {} to release GPU ({reason})", plugin.id));
                    crate::resources::event("unload", &plugin.name, "plugin", reason);
                }
            }
        }
    }

    /// Record a GPU lease acquired by a plugin via the internal GPU broker.
    pub fn acquire_gpu_lease(&self, plugin_id: &str, device: &str, vram_gb: f64) -> GpuLeaseRecord {
        let rec = GpuLeaseRecord {
            plugin_id: plugin_id.to_string(),
            device: device.to_string(),
            vram_gb: vram_gb.max(0.0),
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
            .hosted_by(crate::HostPages { key: String::new(), serves: Arc::new(|_| false) });
        let manager = &studio.plugins;
        manager.sync_local(&studio);
        assert_eq!(manager.log.latest(), 0, "a scan would report the invalid archive");
        assert!(manager.install_zip_bytes(&studio, b"invalid").err().unwrap().contains("Desktop"));
        assert!(manager.restart_local(&studio, "demo").unwrap_err().contains("Desktop"));
        assert!(manager.uninstall_local(&studio, "demo").is_err());
        assert!(plugins.join("demo").is_dir());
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
