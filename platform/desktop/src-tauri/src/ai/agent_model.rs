//! The Agent's model: which AI the Agent app answers with, and what this
//! computer can run it on.
//!
//! - `GET`/`PUT /api/agent/preferences`: the person's choice, stored in
//!   `<data>/agent.json`.
//!   ```json
//!   { "model": { "source": "engine" } }
//!   { "model": { "source": "chatgpt", "model": "gpt-5.5" } }
//!   { "model": { "source": "provider", "provider": "lm-studio", "model": "qwen3.5-9b" } }
//!   ```
//!   `engine` (the default) is OAIY's own engine, answering with the model
//!   chosen in Engines, or with a paired worker's language model where `model`
//!   names one (`engine:llm:node.<nodeId>/<model>`, OAIY Network: the worker
//!   answers through this desktop, docs/NETWORK.md). `chatgpt` is the Codex connector's generic route; with
//!   no `model` it runs Codex's own default (its catalogue's `isDefault`).
//!   `provider` is one of the AI providers (LM Studio, Ollama, an API key),
//!   reached through the desktop's gateway, with the model named or the one
//!   the provider was set up with. The Agent's work is tool calls, which the
//!   gateway relays to OpenAI-compatible providers only, so an Anthropic one
//!   is refused here. A `GET` answers the provider's name beside the choice.
//! - `GET /api/engines/recommendation`: whether the engine or ChatGPT suits
//!   this computer, from what Engines already reports (its GPUs, the model
//!   chosen there, its catalog's recommended language model) and whether
//!   ChatGPT is signed in. Nothing here names a model of its own.
//!
//! Both are restricted routes, gated in `http.rs` like the other `/api/agent/`
//! and `/api/engines/` routes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Map, Value};

use super::routes::{ai_error, AiState};

/// The file, in the data folder.
pub const FILE: &str = "agent.json";

/// Where the Agent's model comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Engine,
    Chatgpt,
    /// One of the AI providers, by id.
    Provider,
}

impl Source {
    fn as_str(self) -> &'static str {
        match self {
            Source::Engine => "engine",
            Source::Chatgpt => "chatgpt",
            Source::Provider => "provider",
        }
    }
}

/// The person's choice of model for the Agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelChoice {
    pub source: Source,
    /// ChatGPT's model, `None` being Codex's own default; or the provider's.
    /// Always `None` for the engine, which answers with the model chosen in
    /// Engines.
    pub model: Option<String>,
    /// The AI provider's id, for `provider`; `None` for the others.
    pub provider: Option<String>,
}

impl Default for ModelChoice {
    fn default() -> Self {
        Self { source: Source::Engine, model: None, provider: None }
    }
}

/// An AI provider's id as the provider store keeps them: lowercase letters, digits or dash, 1-64.
fn provider_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

impl ModelChoice {
    pub fn to_json(&self) -> Value {
        let mut m = json!({ "source": self.source.as_str() });
        if let Some(provider) = &self.provider {
            m["provider"] = json!(provider);
        }
        if let Some(model) = &self.model {
            m["model"] = json!(model);
        }
        m
    }

    /// Read `{source, provider?, model?}`, refusing anything else with a
    /// message that names the fix (an MCP tool relays it to a model, which
    /// acts on it).
    pub fn parse(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("`model` must be an object: { \"source\": \"engine\" | \"chatgpt\" | \"provider\", \"provider\"?: string, \"model\"?: string }")?;
        if let Some(key) = obj.keys().find(|k| !matches!(k.as_str(), "source" | "model" | "provider")) {
            return Err(format!("`model.{key}` is not a setting: only `source`, `provider` and `model` are"));
        }
        let source = match obj.get("source").and_then(Value::as_str) {
            Some("engine") => Source::Engine,
            Some("chatgpt") => Source::Chatgpt,
            Some("provider") => Source::Provider,
            _ => return Err("`model.source` must be \"engine\", \"chatgpt\" or \"provider\"".into()),
        };
        let provider = match obj.get("provider") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if provider_id(s.trim()) => Some(s.trim().to_string()),
            Some(_) => return Err("`model.provider` must be an AI provider's id (lowercase letters, digits or dash)".into()),
        };
        match (source, &provider) {
            (Source::Provider, None) => return Err("`model.provider` is missing: name the AI provider (its id in AI providers)".into()),
            (Source::Engine | Source::Chatgpt, Some(_)) => return Err("`model.provider` goes with \"provider\" only".into()),
            _ => {}
        }
        let model = match obj.get("model") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let s = s.trim();
                if s.is_empty() {
                    return Err("`model.model` must not be empty: leave it out for ChatGPT's own default".into());
                }
                if s.len() > 256 || s.chars().any(char::is_control) {
                    return Err("`model.model` is not a model name".into());
                }
                Some(s.to_string())
            }
            Some(_) => return Err("`model.model` must be a string".into()),
        };
        if source == Source::Engine && model.as_deref().is_some_and(|m| worker_llm(m).is_none()) {
            return Err("the engine answers with the model chosen in Engines: choose it there (model_set_default for the llm group), and send no `model` with \"engine\" (or a paired worker's language model, engine:llm:node.<nodeId>/<model>)".into());
        }
        Ok(Self { source, model, provider })
    }

    /// A `provider` choice checked against the AI providers: there, on, able to
    /// chat, and OpenAI-compatible (the Agent's tool calls are relayed to those
    /// only). With no model named, the one the provider was set up with. Other
    /// choices are as they are.
    pub fn against(self, providers: &super::providers::ProviderStore) -> Result<Self, String> {
        let Some(id) = self.provider.clone().filter(|_| self.source == Source::Provider) else { return Ok(self) };
        let p = providers.get_full(&id).ok_or_else(|| format!("there is no AI provider {id}: add it in AI providers first"))?;
        if !p.enabled {
            return Err(format!("the AI provider {} is turned off: turn it on in AI providers", p.name));
        }
        if !p.supports(super::providers::Capability::Chat) {
            return Err(format!("the AI provider {} is not set up for chat", p.name));
        }
        if p.protocol != super::providers::Protocol::OpenAi {
            return Err(format!(
                "the Agent works with tool calls, which OAIY relays to OpenAI-compatible providers only (LM Studio, Ollama, OpenAI, OpenRouter and the like); {} speaks Anthropic's API, which flows can use but the Agent cannot yet",
                p.name
            ));
        }
        let model = self.model.or_else(|| p.model.clone().map(|m| m.trim().to_string()).filter(|m| !m.is_empty()));
        if model.is_none() {
            return Err(format!("name the model for the Agent to use on {}: one its model list offers", p.name));
        }
        Ok(Self { model, ..self })
    }
}

/// The preferences file.
pub struct Store {
    path: PathBuf,
    /// One write at a time: a read-modify-write that raced another would
    /// drop its change.
    write: Mutex<()>,
}

impl Store {
    pub fn open(data_dir: &Path) -> Self {
        Self { path: data_dir.join(FILE), write: Mutex::new(()) }
    }

    /// The whole document as stored: an object, or an empty one when there is
    /// no file (or one that is not an object).
    fn document(&self) -> Map<String, Value> {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return Map::new();
        };
        // (A byte-order mark, as some editors write one, is not a reason to lose the choice.)
        match serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
            Ok(Value::Object(doc)) => doc,
            _ => {
                log::warn!("{} is not a JSON object: the Agent's model is the engine until it is chosen again", self.path.display());
                Map::new()
            }
        }
    }

    /// The Agent's model: the engine unless something valid was chosen.
    pub fn model(&self) -> ModelChoice {
        match self.document().get("model") {
            None => ModelChoice::default(),
            Some(v) => ModelChoice::parse(v).unwrap_or_else(|e| {
                log::warn!("{}: {e}; the Agent's model is the engine until it is chosen again", self.path.display());
                ModelChoice::default()
            }),
        }
    }

    /// Store `choice`, keeping anything else the file holds. Written whole to
    /// a temporary file and renamed over, so a crash leaves the old choice or
    /// the new one, never half of one.
    pub fn set_model(&self, choice: &ModelChoice) -> Result<(), String> {
        let _guard = self.write.lock().unwrap_or_else(|e| e.into_inner());
        let mut doc = self.document();
        doc.insert("model".into(), choice.to_json());
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("could not make {}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(&Value::Object(doc)).map_err(|e| e.to_string())?;
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, text.as_bytes())
            .and_then(|()| std::fs::rename(&tmp, &self.path))
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                format!("could not save {}: {e}", self.path.display())
            })
    }
}

/// `{ "model": {…} }`, as both routes answer; on a provider, its name beside it
/// (`providerName`, for what the Agent shows), when it is still there.
/// A paired worker's language model as the Agent's `engine` choice names it (`engine:llm:node.<nodeId>/<model>`): its
/// node and its name there.
pub fn worker_llm(id: &str) -> Option<(&str, &str)> {
    let (node, model) = id.strip_prefix("engine:llm:node.")?.split_once('/')?;
    (!node.is_empty() && node.len() <= 64 && node.chars().all(|c| c.is_ascii_alphanumeric()) && !model.is_empty()).then_some((node, model))
}

fn preferences(prefs: &Prefs) -> Value {
    let model = prefs.store.model();
    let mut answer = json!({ "model": model.to_json() });
    // (a paired worker's language model: the worker's name, as a provider's is)
    if let Some((node, _)) = model.model.as_deref().filter(|_| model.source == Source::Engine).and_then(worker_llm) {
        if let Some(name) = crate::network::paired_worker(node) {
            answer["providerName"] = json!(name);
        }
    }
    if let Some(id) = model.provider.as_deref() {
        if let Some(p) = prefs.providers.lock().unwrap_or_else(|e| e.into_inner()).get_full(id) {
            answer["providerName"] = json!(p.name);
        }
    }
    answer
}

/// The routes: the preference, and the recommendation.
pub fn router(state: AiState) -> Router {
    let data_dir = state.registry.lock().unwrap_or_else(|e| e.into_inner()).data_dir().to_path_buf();
    let store = Arc::new(Store::open(&data_dir));
    preferences_router(Prefs { store, providers: state.providers.clone(), ai: Some(state.clone()) }).merge(
        Router::new()
            .route("/api/engines/recommendation", get(recommendation))
            .with_state(Recommend { codex: state.codex, data_dir }),
    )
}

/// The preference and the AI providers a `provider` choice names.
#[derive(Clone)]
struct Prefs {
    store: Arc<Store>,
    providers: super::providers::ProviderStoreHandle,
    /// This computer's engines, for the model chosen in Engines now (none in some tests).
    ai: Option<AiState>,
}

fn preferences_router(prefs: Prefs) -> Router {
    Router::new()
        .route("/api/agent/preferences", get(get_preferences).put(put_preferences))
        .with_state(prefs)
}

async fn get_preferences(State(prefs): State<Prefs>) -> Response {
    let mut answer = preferences(&prefs);
    // On the engine with no model named: where a paired worker's language model is this computer's default (OAIY
    // Network), that one (`engineDefault`, the Agent runs on it as the engine's chats do), and its worker's name.
    let model = prefs.store.model();
    if model.source == Source::Engine && model.model.is_none() {
        let local = match &prefs.ai {
            Some(ai) => super::routes::engine_now(ai).await.ok().map(|(_, m)| m).filter(|m| !m.is_empty()),
            None => None,
        };
        if let Some(entry) = crate::network::default_chat_entry(local.as_deref()) {
            answer["engineDefault"] = entry["id"].clone();
            answer["engineDefaultName"] = entry["nodeName"].clone();
        }
    }
    Json(answer).into_response()
}

async fn put_preferences(State(prefs): State<Prefs>, body: Option<Json<Value>>) -> Response {
    let bad = |m: String| ai_error(StatusCode::BAD_REQUEST, "invalid_request", m);
    let Some(Json(body)) = body else {
        return bad("send JSON: { \"model\": { \"source\": \"engine\" | \"chatgpt\" | \"provider\", \"provider\"?: string, \"model\"?: string } }".into());
    };
    let Some(obj) = body.as_object() else {
        return bad("send an object: { \"model\": { … } }".into());
    };
    if let Some(key) = obj.keys().find(|k| *k != "model") {
        return bad(format!("`{key}` is not a preference: only `model` is"));
    }
    let Some(model) = obj.get("model") else {
        return bad("`model` is missing: { \"model\": { \"source\": \"engine\" | \"chatgpt\" } }".into());
    };
    let choice = match ModelChoice::parse(model).and_then(|c| c.against(&prefs.providers.lock().unwrap_or_else(|e| e.into_inner()))) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    // (a worker's language model: one of a worker paired here, never a computer named at random)
    if let Some((node, _)) = choice.model.as_deref().filter(|_| choice.source == Source::Engine).and_then(worker_llm) {
        if crate::network::paired_worker(node).is_none() {
            return bad(format!("node {node} is not a computer this one uses: pair it in Setup → Networking (OAIY Network)"));
        }
    }
    let saving = prefs.store.clone();
    match tokio::task::spawn_blocking(move || saving.set_model(&choice)).await {
        Ok(Ok(())) => Json(preferences(&prefs)).into_response(),
        Ok(Err(e)) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// The recommendation
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Recommend {
    codex: super::codex::CodexHandle,
    data_dir: PathBuf,
}

/// How long the recommendation waits to learn whether ChatGPT is signed in.
/// Asking starts the Codex child the first time, which can take a while; the
/// wizard showing this should not wait for it. (A ChatGPT turn in progress no
/// longer holds the question up: status is answered beside it.)
const SIGN_IN_BUDGET: Duration = Duration::from_secs(5);

/// The last answers, for when the budget runs out: whether ChatGPT is signed
/// in, and whether the Codex app is there at all (taken as there until it is
/// found not to be: a Codex slow to start is there).
static LAST_SIGNED_IN: AtomicBool = AtomicBool::new(false);
static LAST_AVAILABLE: AtomicBool = AtomicBool::new(true);

async fn recommendation(State(st): State<Recommend>) -> Response {
    let codex = st.codex.clone();
    let asking = tokio::task::spawn_blocking(move || {
        let status = codex.status();
        LAST_SIGNED_IN.store(status.connected, Ordering::Release);
        LAST_AVAILABLE.store(status.available, Ordering::Release);
        (status.available, status.connected)
    });
    let codex_now = async move {
        match tokio::time::timeout(SIGN_IN_BUDGET, asking).await {
            Ok(Ok(now)) => now,
            // Still asking (it finishes on its own and is remembered): the last answer.
            _ => (LAST_AVAILABLE.load(Ordering::Acquire), LAST_SIGNED_IN.load(Ordering::Acquire)),
        }
    };
    let (answer, (available, signed_in)) = tokio::join!(recommendation_at(crate::http::engines_ui(), &st.data_dir), codex_now);
    Json(with_codex(answer, available, signed_in)).into_response()
}

/// The recommendation with what Codex said: whether ChatGPT is signed in, and
/// whether the Codex app it signs in through is installed at all. Where it is
/// not, ChatGPT is not what to recommend (a first-timer was handed a sign-in
/// that could not work): the engine is, its `local.ok` saying whether it fits.
fn with_codex(mut answer: Value, available: bool, signed_in: bool) -> Value {
    answer["chatgpt"] = json!({ "signedIn": signed_in, "available": available });
    if !available && answer["recommend"] == "chatgpt" {
        answer["recommend"] = json!("engine");
    }
    answer
}

/// What this computer can run the Agent on, from the engines at `ui` (none:
/// they are not running) and the engines' configuration in `data_dir`.
///
/// Local is ok when a language model is already chosen in Engines, or when the
/// catalog's recommended language model states a memory need the largest GPU's
/// total memory meets. Otherwise ChatGPT is recommended; the engine stays a
/// choice. The `chatgpt` part is the caller's to fill in.
pub(crate) async fn recommendation_at(ui: Option<String>, data_dir: &Path) -> Value {
    let (catalog, system) = match ui.as_deref() {
        Some(ui) => {
            let (catalog, system) = tokio::join!(
                crate::http::engines_catalog_at(Some(ui.to_string())),
                crate::http::studio_json(ui, reqwest::Method::GET, "/api/system", None)
            );
            (catalog, system.ok())
        }
        None => (json!({ "running": false }), None),
    };
    let running = catalog.get("running").and_then(Value::as_bool) == Some(true);
    let gpus = system.as_ref().map(gpus_of).unwrap_or_default();

    // The model chosen in Engines: the running engines' discovery document
    // when it answered (its `defaults.llm`), else their configuration as it
    // would report it.
    let chosen = match catalog.pointer("/defaults/llm") {
        Some(v) if running => v.as_str().map(str::to_string),
        _ => chosen_in_config(data_dir),
    };
    // The catalog's recommended language model, as the catalog relay shows it.
    let suggested = catalog
        .get("models")
        .and_then(Value::as_array)
        .and_then(|models| {
            models.iter().find(|m| {
                m.get("group").and_then(Value::as_str) == Some("llm")
                    && m.get("recommended").and_then(Value::as_bool) == Some(true)
                    && m.get("unsupported").and_then(Value::as_str).is_none()
            })
        })
        .cloned();

    let largest = gpus
        .iter()
        .filter_map(|g| Some((g.get("name").and_then(Value::as_str).unwrap_or("GPU").to_string(), g.get("totalGb")?.as_f64()?)))
        .fold(None::<(String, f64)>, |best, g| match best {
            Some(b) if b.1 >= g.1 => Some(b),
            _ => Some(g),
        });

    let (ok, reason) = judge(running, chosen.as_deref(), suggested.as_ref(), largest.as_ref());
    json!({
        "recommend": if ok { "engine" } else { "chatgpt" },
        "local": {
            "ok": ok,
            "reason": reason,
            "gpus": gpus,
            "chosen": chosen,
            "suggested": suggested,
        },
        "chatgpt": { "signedIn": false },
    })
}

/// The rule, and the sentence that says why.
fn judge(running: bool, chosen: Option<&str>, suggested: Option<&Value>, largest: Option<&(String, f64)>) -> (bool, String) {
    if let Some(model) = chosen {
        let later = if running { "" } else { " (the engines are not running now; it runs when they start)" };
        return (true, format!("A language model is chosen in Engines: {model}{later}."));
    }
    if !running {
        return (
            false,
            "The engines are not running, so this computer's GPUs and the catalog cannot be checked, and no language model is chosen in Engines.".into(),
        );
    }
    let Some(s) = suggested else {
        return (false, "The engines' catalog recommends no language model, and none is chosen in Engines.".into());
    };
    let name = s.get("name").and_then(Value::as_str).or_else(|| s.get("id").and_then(Value::as_str)).unwrap_or("the recommended language model");
    let Some(need) = s.get("vramGb").and_then(Value::as_f64).filter(|n| *n > 0.0) else {
        return (false, format!("The catalog's recommended language model, {name}, states no memory need, so it cannot be matched to this computer's GPUs."));
    };
    match largest {
        None => (false, format!("No GPU was found, and the catalog's recommended language model, {name}, needs {} GB of GPU memory.", gb_text(need))),
        Some((gpu, total)) if *total >= need => (
            true,
            format!("The largest GPU, {gpu}, has {} GB: enough for the catalog's recommended language model, {name}, which needs {} GB.", gb_text(*total), gb_text(need)),
        ),
        Some((gpu, total)) => (
            false,
            format!("The catalog's recommended language model, {name}, needs {} GB of GPU memory; the largest GPU, {gpu}, has {} GB.", gb_text(need), gb_text(*total)),
        ),
    }
}

/// The GPUs as Engines reports them (`/api/system`: nvidia-smi's MiB), in GB
/// to one place as its overview page shows them. The comparison with a
/// model's need uses these shown figures: an "8 GB" card reports 8188 MiB,
/// 7.996 GB, which the page shows as 8.0 — and which meets an 8 GB need.
fn gpus_of(system: &Value) -> Vec<Value> {
    system
        .get("gpus")
        .and_then(Value::as_array)
        .map(|gpus| {
            gpus.iter()
                .filter_map(|g| {
                    let total = g.get("memory_total_mb").and_then(Value::as_f64).filter(|t| *t > 0.0)?;
                    let used = g.get("memory_used_mb").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0, total);
                    Some(json!({
                        "name": g.get("name").and_then(Value::as_str).unwrap_or("GPU"),
                        "totalGb": gb(total),
                        "freeGb": gb(total - used),
                    }))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn gb(mb: f64) -> f64 {
    (mb / 1024.0 * 10.0).round() / 10.0
}

fn gb_text(gb: f64) -> String {
    if gb.fract() == 0.0 {
        format!("{gb:.0}")
    } else {
        format!("{gb:.1}")
    }
}

/// The language model the engines' configuration chooses, as their discovery
/// document would report it: `llm.default_model`, else the first language
/// model not switched off.
fn chosen_in_config(data_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(data_dir.join("engines").join("oaiy-studio.json")).ok()?;
    let cfg: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let llm = cfg.get("llm")?;
    let named = llm.get("default_model").and_then(Value::as_str).map(str::trim).filter(|m| !m.is_empty());
    let first = || {
        llm.get("models")
            .and_then(Value::as_array)?
            .iter()
            .find(|m| m.get("enabled").and_then(Value::as_bool).unwrap_or(true))
            .and_then(|m| m.get("name").and_then(Value::as_str))
            .map(str::trim)
            .filter(|m| !m.is_empty())
    };
    named.or_else(first).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!("oaiy-agent-model-{tag}-{}-{}", std::process::id(), uuid::Uuid::new_v4().simple()));
            std::fs::create_dir_all(&d).unwrap();
            Scratch(d)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // ---- the preference ----

    #[test]
    fn a_choice_is_engine_or_chatgpt_with_an_optional_model() {
        assert_eq!(ModelChoice::parse(&json!({ "source": "engine" })).unwrap(), ModelChoice::default());
        assert_eq!(
            ModelChoice::parse(&json!({ "source": "chatgpt", "model": " gpt-5.5 " })).unwrap(),
            ModelChoice { source: Source::Chatgpt, model: Some("gpt-5.5".into()), provider: None }
        );
        // No model is ChatGPT's own default; null says the same.
        for v in [json!({ "source": "chatgpt" }), json!({ "source": "chatgpt", "model": null })] {
            assert_eq!(ModelChoice::parse(&v).unwrap().model, None);
        }
        for bad in [
            json!("chatgpt"),
            json!({}),
            json!({ "source": "openai" }),
            json!({ "source": "ChatGPT" }),
            json!({ "source": "chatgpt", "model": "" }),
            json!({ "source": "chatgpt", "model": "   " }),
            json!({ "source": "chatgpt", "model": 5 }),
            json!({ "source": "chatgpt", "model": "a\nb" }),
            json!({ "source": "chatgpt", "model": "x".repeat(257) }),
            json!({ "source": "chatgpt", "effort": "high" }),
            // The engine's model is the one chosen in Engines, never one named here.
            json!({ "source": "engine", "model": "qwen3.5-9b" }),
            // A provider is named by its id, and only with "provider".
            json!({ "source": "provider" }),
            json!({ "source": "provider", "provider": "LM Studio" }),
            json!({ "source": "provider", "provider": 3 }),
            json!({ "source": "chatgpt", "provider": "lm-studio" }),
            json!({ "source": "engine", "provider": "lm-studio" }),
        ] {
            assert!(ModelChoice::parse(&bad).is_err(), "{bad}");
        }
        let why = ModelChoice::parse(&json!({ "source": "engine", "model": "m" })).unwrap_err();
        assert!(why.contains("model_set_default"), "the refusal names the fix: {why}");
        // A paired worker's language model (OAIY Network), by its id here; nothing else that looks like one.
        let remote = ModelChoice::parse(&json!({ "source": "engine", "model": "engine:llm:node.abc123/qwen3.5-9b" })).unwrap();
        assert_eq!(remote.to_json(), json!({ "source": "engine", "model": "engine:llm:node.abc123/qwen3.5-9b" }));
        assert_eq!(worker_llm("engine:llm:node.abc123/qwen3.5-9b"), Some(("abc123", "qwen3.5-9b")));
        for bad in ["engine:llm:node./x", "engine:llm:node.a b/x", "engine:llm:node.abc123/", "engine:image:node.abc123/x", "engine:llm:node.../x"] {
            assert!(ModelChoice::parse(&json!({ "source": "engine", "model": bad })).is_err(), "{bad}");
        }
        // A provider, with its model or (until it is checked against the providers) without one.
        let lm = ModelChoice::parse(&json!({ "source": "provider", "provider": "lm-studio", "model": "qwen3.5-9b" })).unwrap();
        assert_eq!(lm, ModelChoice { source: Source::Provider, model: Some("qwen3.5-9b".into()), provider: Some("lm-studio".into()) });
        assert_eq!(lm.to_json(), json!({ "source": "provider", "provider": "lm-studio", "model": "qwen3.5-9b" }));
        assert_eq!(ModelChoice::parse(&json!({ "source": "provider", "provider": "ollama" })).unwrap().model, None);
    }

    fn provider(id: &str, protocol: super::super::providers::Protocol, model: Option<&str>, enabled: bool) -> super::super::providers::AiProviderInput {
        serde_json::from_value(json!({
            "id": id, "name": format!("{id} server"), "protocol": protocol, "baseUrl": "http://localhost:1234/v1",
            "model": model, "enabled": enabled, "allowLocal": true,
        }))
        .unwrap()
    }

    #[test]
    fn a_provider_choice_is_checked_against_the_ai_providers() {
        use super::super::providers::{ProviderStore, Protocol};
        let mut store = ProviderStore::new();
        store.upsert(provider("lm-studio", Protocol::OpenAi, Some("qwen3.5-9b"), true)).unwrap();
        store.upsert(provider("bare", Protocol::OpenAi, None, true)).unwrap();
        store.upsert(provider("off", Protocol::OpenAi, Some("m"), false)).unwrap();
        store.upsert(provider("claude", Protocol::Anthropic, Some("claude-sonnet"), true)).unwrap();
        let choose = |id: &str, model: Option<&str>| {
            let mut v = json!({ "source": "provider", "provider": id });
            if let Some(m) = model {
                v["model"] = json!(m);
            }
            ModelChoice::parse(&v).unwrap().against(&store)
        };
        // The model named, or the provider's own.
        assert_eq!(choose("lm-studio", Some("gemma-4")).unwrap().model.as_deref(), Some("gemma-4"));
        assert_eq!(choose("lm-studio", None).unwrap().model.as_deref(), Some("qwen3.5-9b"));
        assert!(choose("bare", None).unwrap_err().contains("name the model"));
        assert!(choose("gone", Some("m")).unwrap_err().contains("there is no AI provider gone"));
        assert!(choose("off", None).unwrap_err().contains("turned off"));
        let anthropic = choose("claude", None).unwrap_err();
        assert!(anthropic.contains("OpenAI-compatible") && anthropic.contains("tool calls"), "{anthropic}");
        // The others need no provider.
        assert_eq!(ModelChoice::default().against(&store).unwrap(), ModelChoice::default());
    }

    #[test]
    fn the_store_defaults_to_the_engine_and_keeps_a_choice() {
        let dir = Scratch::new("store");
        let store = Store::open(&dir.0);
        assert_eq!(store.model(), ModelChoice::default(), "no file: the engine");
        let chatgpt = ModelChoice { source: Source::Chatgpt, model: Some("gpt-5.5".into()), provider: None };
        store.set_model(&chatgpt).unwrap();
        assert_eq!(Store::open(&dir.0).model(), chatgpt, "kept across a restart");
        let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(dir.0.join(FILE)).unwrap()).unwrap();
        assert_eq!(on_disk, json!({ "model": { "source": "chatgpt", "model": "gpt-5.5" } }));
        assert!(!dir.0.join("agent.json.tmp").exists(), "no temporary file is left");

        // Whatever else the file holds is kept.
        std::fs::write(dir.0.join(FILE), "\u{feff}{\"later\":{\"x\":1},\"model\":{\"source\":\"chatgpt\"}}").unwrap();
        assert_eq!(store.model(), ModelChoice { source: Source::Chatgpt, model: None, provider: None }, "a byte-order mark is read through");
        store.set_model(&ModelChoice::default()).unwrap();
        let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(dir.0.join(FILE)).unwrap()).unwrap();
        assert_eq!(on_disk, json!({ "later": { "x": 1 }, "model": { "source": "engine" } }));

        // A file that is not a choice is the engine, not an error.
        for junk in ["not json", "[1,2]", "{\"model\":{\"source\":\"llama\"}}"] {
            std::fs::write(dir.0.join(FILE), junk).unwrap();
            assert_eq!(store.model(), ModelChoice::default(), "{junk}");
        }
    }

    async fn serve(router: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        (base, tokio::spawn(async move { axum::serve(listener, router).await.unwrap() }))
    }

    #[tokio::test]
    async fn the_preference_round_trips_over_http() {
        let dir = Scratch::new("http");
        let providers = super::super::providers::new_handle();
        providers.lock().unwrap().upsert(provider("lm-studio", super::super::providers::Protocol::OpenAi, Some("qwen3.5-9b"), true)).unwrap();
        let (base, server) = serve(preferences_router(Prefs { store: Arc::new(Store::open(&dir.0)), providers, ai: None })).await;
        let url = format!("{base}/api/agent/preferences");
        let http = reqwest::Client::new();

        let v: Value = http.get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(v, json!({ "model": { "source": "engine" } }));

        let put = http.put(&url).json(&json!({ "model": { "source": "chatgpt", "model": "gpt-5.5" } })).send().await.unwrap();
        assert_eq!(put.status(), 200);
        assert_eq!(put.json::<Value>().await.unwrap(), json!({ "model": { "source": "chatgpt", "model": "gpt-5.5" } }));
        let v: Value = http.get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(v["model"]["model"], "gpt-5.5");

        // A worker's language model is one of a worker paired here (none is, in this test): refused, saying so.
        let put = http.put(&url).json(&json!({ "model": { "source": "engine", "model": "engine:llm:node.abc123/qwen" } })).send().await.unwrap();
        assert_eq!(put.status(), 400);
        assert!(put.text().await.unwrap().contains("is not a computer this one uses"));

        for bad in [
            json!({ "model": { "source": "nope" } }),
            json!({ "model": { "source": "chatgpt", "model": "" } }),
            json!({ "source": "chatgpt" }),
            json!({ "model": { "source": "engine" }, "extra": true }),
            json!([]),
        ] {
            let r = http.put(&url).json(&bad).send().await.unwrap();
            assert_eq!(r.status(), 400, "{bad}");
            let e: Value = r.json().await.unwrap();
            assert_eq!(e["error"]["code"], "invalid_request", "{bad}");
        }
        let r = http.put(&url).header("content-type", "application/json").body("{").send().await.unwrap();
        assert!(r.status().is_client_error());
        // A refused change changes nothing.
        let v: Value = http.get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(v, json!({ "model": { "source": "chatgpt", "model": "gpt-5.5" } }));

        // A provider: kept with the model it was set up with, and answered with its name.
        let lm = http.put(&url).json(&json!({ "model": { "source": "provider", "provider": "lm-studio" } })).send().await.unwrap();
        assert_eq!(lm.status(), 200);
        let lm = json!({ "model": { "source": "provider", "provider": "lm-studio", "model": "qwen3.5-9b" }, "providerName": "lm-studio server" });
        assert_eq!(http.get(&url).send().await.unwrap().json::<Value>().await.unwrap(), lm);
        let gone = http.put(&url).json(&json!({ "model": { "source": "provider", "provider": "gone", "model": "m" } })).send().await.unwrap();
        assert_eq!(gone.status(), 400);
        assert_eq!(http.get(&url).send().await.unwrap().json::<Value>().await.unwrap(), lm, "a refused provider changes nothing");

        let back = http.put(&url).json(&json!({ "model": { "source": "engine" } })).send().await.unwrap();
        assert_eq!(back.json::<Value>().await.unwrap(), json!({ "model": { "source": "engine" } }));
        server.abort();
    }

    // ---- the recommendation, against a fake studio ----

    /// A stand-in for the engines' control port: `/api/system`'s GPUs, the
    /// catalog (`/api/downloads`) and the discovery document's defaults.
    async fn fake_studio(gpus: Value, models: Value, chosen: &'static str) -> (String, tokio::task::JoinHandle<()>) {
        let app = Router::new()
            .route("/api/system", get(move || { let gpus = gpus.clone(); async move { Json(json!({ "gpus": gpus, "ram": { "total_mb": 65536, "available_mb": 30000 } })) } }))
            .route("/api/downloads", get(move || { let models = models.clone(); async move { Json(json!({ "dir": "D:/models", "free": 1, "groups": [], "models": models })) } }))
            .route("/api/discovery", get(move || async move { Json(json!({ "defaults": { "llm": chosen, "image": "" } })) }));
        serve(app).await
    }

    fn catalog(vram: Value) -> Value {
        json!([
            { "id": "small-image", "group": "image", "name": "Small image", "vram_gb": 4, "recommended": true },
            { "id": "big-chat", "group": "llm", "name": "Big Chat", "size_gb": 9.5, "vram_gb": vram, "recommended": true, "installed": false },
            { "id": "tiny-chat", "group": "llm", "name": "Tiny Chat", "vram_gb": 2, "recommended": false },
        ])
    }

    fn rtx(name: &str, total_mb: i64, used_mb: i64) -> Value {
        json!({ "index": 0, "name": name, "memory_used_mb": used_mb, "memory_total_mb": total_mb, "utilization": 3, "temperature": 41 })
    }

    #[tokio::test]
    async fn a_large_gpu_does_not_override_an_unsupported_runtime() {
        let dir = Scratch::new("unsupported-runtime");
        let models = json!([{"id":"neutrino-2", "group":"llm", "vram_gb":11, "recommended":true, "unsupported":"Requires NVIDIA"}]);
        let (ui, server) = fake_studio(json!([rtx("Radeon", 24576, 0)]), models, "").await;
        let result = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(result["local"]["suggested"], Value::Null);
        assert_eq!(result["local"]["ok"], false);
        server.abort();
    }

    #[tokio::test]
    async fn a_gpu_that_meets_the_recommended_models_need_recommends_the_engine() {
        let dir = Scratch::new("fits");
        let (ui, server) = fake_studio(json!([rtx("RTX 3060", 12288, 1024), rtx("RTX 5090", 32607, 25849)]), catalog(json!(16)), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["recommend"], "engine");
        assert_eq!(v["local"]["ok"], true);
        // The GPUs as the overview page shows them: GB to one place, from MiB.
        assert_eq!(v["local"]["gpus"][1], json!({ "name": "RTX 5090", "totalGb": 31.8, "freeGb": 6.6 }));
        assert_eq!(v["local"]["gpus"][0], json!({ "name": "RTX 3060", "totalGb": 12.0, "freeGb": 11.0 }));
        assert_eq!(v["local"]["chosen"], Value::Null);
        // The catalog's own entry, with its stated need: never a model of ours.
        assert_eq!(v["local"]["suggested"]["id"], "big-chat");
        assert_eq!(v["local"]["suggested"]["vramGb"], 16);
        let reason = v["local"]["reason"].as_str().unwrap();
        assert!(reason.contains("RTX 5090") && reason.contains("31.8 GB") && reason.contains("16 GB"), "{reason}");
        assert_eq!(v["chatgpt"], json!({ "signedIn": false }), "the route fills it in");
        server.abort();
    }

    #[tokio::test]
    async fn a_gpu_too_small_recommends_chatgpt_and_says_why() {
        let dir = Scratch::new("small");
        let (ui, server) = fake_studio(json!([rtx("RTX 3060", 12288, 0)]), catalog(json!(16)), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["recommend"], "chatgpt");
        assert_eq!(v["local"]["ok"], false);
        assert_eq!(v["local"]["suggested"]["id"], "big-chat", "the engine stays a choice, with what it would take");
        let reason = v["local"]["reason"].as_str().unwrap();
        assert!(reason.contains("needs 16 GB") && reason.contains("RTX 3060") && reason.contains("12 GB"), "{reason}");
        server.abort();
    }

    #[test]
    fn chatgpt_is_not_recommended_where_codex_is_not_installed() {
        let small = json!({ "recommend": "chatgpt", "local": { "ok": false } });
        let v = with_codex(small.clone(), false, false);
        assert_eq!(v["recommend"], "engine", "{v}");
        assert_eq!(v["local"]["ok"], false, "the engine is first, and still said not to fit");
        assert_eq!(v["chatgpt"], json!({ "signedIn": false, "available": false }));
        // Codex there: as the hardware says.
        let v = with_codex(small, true, true);
        assert_eq!((v["recommend"].as_str(), &v["chatgpt"]), (Some("chatgpt"), &json!({ "signedIn": true, "available": true })));
        // The engine recommended stays so either way.
        assert_eq!(with_codex(json!({ "recommend": "engine", "local": { "ok": true } }), false, false)["recommend"], "engine");
    }

    #[tokio::test]
    async fn an_8_gb_card_meets_an_8_gb_need() {
        // nvidia-smi reports an "8 GB" card as 8188 MiB, 7.996 GB: shown as 8.0,
        // and compared as shown.
        let dir = Scratch::new("eight");
        let (ui, server) = fake_studio(json!([rtx("RTX 4060", 8188, 500)]), catalog(json!(8)), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["local"]["gpus"][0]["totalGb"], 8.0);
        assert_eq!(v["recommend"], "engine", "{v}");
        server.abort();
    }

    #[tokio::test]
    async fn a_model_chosen_in_engines_is_enough_whatever_the_gpu() {
        let dir = Scratch::new("chosen");
        let (ui, server) = fake_studio(json!([]), catalog(json!(16)), "Qwen3.8-Flash-Next").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["recommend"], "engine");
        assert_eq!(v["local"]["chosen"], "Qwen3.8-Flash-Next");
        assert_eq!(v["local"]["gpus"], json!([]));
        assert!(v["local"]["reason"].as_str().unwrap().contains("Qwen3.8-Flash-Next"));
        server.abort();
    }

    #[tokio::test]
    async fn no_gpu_or_no_stated_need_or_no_recommended_model_is_chatgpt() {
        let dir = Scratch::new("none");
        let (ui, server) = fake_studio(json!([]), catalog(json!(16)), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["recommend"], "chatgpt");
        assert!(v["local"]["reason"].as_str().unwrap().starts_with("No GPU was found"), "{v}");
        server.abort();

        let (ui, server) = fake_studio(json!([rtx("RTX 5090", 32607, 0)]), catalog(Value::Null), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["recommend"], "chatgpt");
        assert!(v["local"]["reason"].as_str().unwrap().contains("states no memory need"), "{v}");
        server.abort();

        let only_image = json!([{ "id": "small-image", "group": "image", "vram_gb": 4, "recommended": true }]);
        let (ui, server) = fake_studio(json!([rtx("RTX 5090", 32607, 0)]), only_image, "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!((v["recommend"].as_str(), &v["local"]["suggested"]), (Some("chatgpt"), &Value::Null));
        assert!(v["local"]["reason"].as_str().unwrap().contains("recommends no language model"), "{v}");
        server.abort();
    }

    #[tokio::test]
    async fn with_the_engines_down_it_still_answers_and_says_why() {
        let dir = Scratch::new("down");
        for ui in [None, Some("http://127.0.0.1:9".to_string())] {
            let v = recommendation_at(ui.clone(), &dir.0).await;
            assert_eq!(v["recommend"], "chatgpt", "{ui:?}");
            assert_eq!(v["local"]["ok"], false);
            assert_eq!(v["local"]["gpus"], json!([]));
            assert_eq!(v["local"]["chosen"], Value::Null);
            assert_eq!(v["local"]["suggested"], Value::Null);
            assert!(v["local"]["reason"].as_str().unwrap().contains("engines are not running"), "{v}");
        }
        // …but a model chosen in their configuration still counts, as their
        // discovery would report it: the default, else the first one switched on.
        std::fs::create_dir_all(dir.0.join("engines")).unwrap();
        let config = dir.0.join("engines").join("oaiy-studio.json");
        std::fs::write(&config, "\u{feff}{\"llm\":{\"default_model\":\"\",\"models\":[{\"name\":\"Off\",\"enabled\":false},{\"name\":\"On\"}]}}").unwrap();
        let v = recommendation_at(None, &dir.0).await;
        assert_eq!((v["recommend"].as_str(), v["local"]["chosen"].as_str()), (Some("engine"), Some("On")));
        assert!(v["local"]["reason"].as_str().unwrap().contains("not running now"), "{v}");
        std::fs::write(&config, "{\"llm\":{\"default_model\":\"Named\",\"models\":[{\"name\":\"On\"}]}}").unwrap();
        assert_eq!(recommendation_at(None, &dir.0).await["local"]["chosen"], "Named");
        // A fresh install's configuration chooses nothing.
        std::fs::write(&config, "{\"llm\":{\"default_model\":\"\",\"models\":[]}}").unwrap();
        assert_eq!(recommendation_at(None, &dir.0).await["local"]["chosen"], Value::Null);
    }

    #[tokio::test]
    async fn running_engines_are_believed_over_their_configuration_file() {
        // The engines in use may keep their configuration elsewhere (a studio
        // beside a headless server): what they report wins.
        let dir = Scratch::new("believe");
        std::fs::create_dir_all(dir.0.join("engines")).unwrap();
        std::fs::write(dir.0.join("engines").join("oaiy-studio.json"), "{\"llm\":{\"default_model\":\"Stale\"}}").unwrap();
        let (ui, server) = fake_studio(json!([rtx("RTX 3060", 12288, 0)]), catalog(json!(16)), "").await;
        let v = recommendation_at(Some(ui), &dir.0).await;
        assert_eq!(v["local"]["chosen"], Value::Null, "{v}");
        assert_eq!(v["recommend"], "chatgpt");
        server.abort();
    }
}
