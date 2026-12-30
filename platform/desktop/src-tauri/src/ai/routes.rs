//! HTTP surface for the AI gateway — `/api/ai/*`.
//!
//! Mounted as its own axum `Router` with its own [`AiState`] (mirroring the
//! bridge), so `http.rs` only merges it. Provider config/credential routes are
//! management-plane; the chat/models gateway is credential-hidden — the browser
//! sends only its pairing token and OAIY attaches the provider key server-side.
//!
//! FormLogic's client sends an `X-FormLogic-Capability` header on `ai.*` calls;
//! OAIY has no such guard and simply IGNORES it — auth is the bearer/pairing
//! token checked in `http.rs`'s `origin_guard`.

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::gateway::{self, GatewayError};
use super::providers::{AiProvider, AiProviderInput, AiProviderPublic, Capability, Protocol, ProviderStoreHandle};
use crate::services::registry::{RegistryHandle, ServiceStatus};

/// Shared state for the AI router (mirrors `BridgeState`): the provider store
/// plus an Arc clone of the services registry (the services half of the sources
/// union — the registry itself lives in `AppState`).
#[derive(Clone)]
pub struct AiState {
    pub providers: ProviderStoreHandle,
    pub registry: RegistryHandle,
    /// The ChatGPT connector: a managed `codex` CLI child that owns its own
    /// OAuth. Not in the provider store — it has no API key to hold.
    pub codex: super::codex::CodexHandle,
    /// Where the engines are, when a test says (the outer `Option`); otherwise
    /// `http::engines_ui`, as everywhere else. Same seam as the control API's.
    engines: Option<Option<String>>,
}

impl AiState {
    pub fn new(providers: ProviderStoreHandle, registry: RegistryHandle, codex: super::codex::CodexHandle) -> Self {
        Self { providers, registry, codex, engines: None }
    }

    /// Where the engines' control pages are (none: not running). What
    /// `http::set_engines_ui` recorded, which is set where the engines are
    /// found or started: the window's own (`engines::start`) or, on a headless
    /// server, `OAIY_ENGINES_UI`. The gateway asks the same place `/api/engines*`,
    /// the control API's tools and the Agent's model recommendation do.
    pub(super) fn engines_ui(&self) -> Option<String> {
        match &self.engines {
            Some(own) => own.clone(),
            None => crate::http::engines_ui(),
        }
    }

    /// For tests: the engines are here (none: nowhere), whatever `http` says.
    #[cfg(test)]
    pub(crate) fn with_engines_at(mut self, ui: Option<String>) -> Self {
        self.engines = Some(ui);
        self
    }
}

/// A provider's chat and model list, for the voice gateway on 17872 (behind its token):
/// where Aokie's own speech lanes ask for a reply when they pick one of OAIY's
/// providers (`provider:<id>`), as FormLogic's receptionist set them up.
pub fn provider_chat_router(state: AiState) -> Router {
    Router::new()
        .route("/api/ai/providers/:id/v1/models", get(models_for))
        .route("/api/ai/providers/:id/v1/chat/completions", post(chat_for))
        .with_state(state)
}

/// OAIY's own engine, as a provider: its gateway, answering with the model chosen in
/// Engines. Not in the store: it is there whenever the engines are, and follows them.
pub const ENGINE_PROVIDER_ID: &str = "oaiy-engine";

/// The engines' gateway and the model chosen in Engines, asked of the engines now
/// (their control page's state gives the gateway, the gateway's discovery the model).
pub(super) async fn engine_now(st: &AiState) -> Result<(String, String), String> {
    engine_now_at(st.engines_ui()).await
}

/// [`engine_now`], for a caller that holds no `AiState` (the FormLogic relay's tunnel): the
/// engines whose control pages are at `ui` (none: not running), asked exactly as the routes ask.
pub(crate) async fn engine_now_at(ui: Option<String>) -> Result<(String, String), String> {
    let (gateway, discovery, _) = engine_discovery_snapshot_at(ui, false).await?;
    Ok((gateway, chosen_model(&discovery)))
}

/// The engines' gateway and discovery document, for a caller that holds no `AiState` and needs no language model
/// (the relay's pictures, `tunnel_pictures`): the engines whose control pages are at `ui` (none: not running), asked
/// exactly as [`engine_now_at`] asks them. Nothing is started.
pub(crate) async fn engine_discovery_at(ui: Option<String>) -> Result<(String, Value), String> {
    let (gateway, discovery, _) = engine_discovery_snapshot_at(ui, false).await?;
    Ok((gateway, discovery))
}

/// The engines' gateway and its discovery document, where OAIY itself asks (`crate::voice::call::converse`).
pub(crate) async fn engines_now() -> Result<(String, Value), String> {
    engine_discovery_snapshot_at(crate::http::engines_ui(), false).await.map(|(gateway, discovery, _)| (gateway, discovery))
}

/// The same, with what the engines are doing now (their `/api/state`).
pub(crate) async fn engines_and_state_now() -> Result<(String, Value, Value), String> {
    engine_discovery_snapshot_at(crate::http::engines_ui(), false).await
}

/// The engines' gateway and its discovery document, asked of the engines now. Only
/// asks: nothing is started (the gateway answers discovery from its configuration).
pub(super) async fn engine_discovery(st: &AiState) -> Result<(String, Value), String> {
    engine_discovery_impl(st, false).await
}

pub(super) async fn resident_engine_provider(st: &AiState) -> Result<AiProvider, String> {
    let (gateway, discovery, state) = engine_discovery_snapshot(st, true).await?;
    let source = plugin_engine_source_snapshot(&discovery, &state)?;
    if !source.completion_available
        || serving_llm(&state).get("paused_for_media").and_then(Value::as_bool) == Some(true) {
        return Err("The chosen engine model is not already ready and resident.".into());
    }
    Ok(engine_provider(gateway, source.model))
}

async fn engine_discovery_impl(st: &AiState, require_resident: bool) -> Result<(String, Value), String> {
    let (gateway, discovery, state) = engine_discovery_snapshot(st, require_resident).await?;
    if require_resident && !engine_model_resident(&state, &chosen_model(&discovery)) {
        return Err("The chosen engine model is not already ready and resident.".into());
    }
    Ok((gateway, discovery))
}

fn engine_model_resident(state: &Value, model: &str) -> bool {
    let llm = serving_llm(state);
    !model.is_empty()
        && llm.get("state").and_then(Value::as_str) == Some("ready")
        && llm.get("resident").and_then(Value::as_str) == Some(model)
}

/// The engines' language model as their gateway serves it now: the Mac's (`llm`), or the card's when the eGPU serves one
/// (enabled, ready, with a model, not lent to a picture job) and the Mac's is not ready. The engines report the two apart,
/// and reading `llm` alone said "stopped" (and refused plugins' completions) while the card answered every chat.
pub fn serving_llm(state: &Value) -> Value {
    let llm = state.get("llm").cloned().unwrap_or(Value::Null);
    if llm.get("state").and_then(Value::as_str) == Some("ready") {
        return llm;
    }
    let Some(card) = state.get("egpu") else { return llm };
    let serving = card.get("enabled").and_then(Value::as_bool) == Some(true)
        && card.get("state").and_then(Value::as_str) == Some("ready")
        && card.get("lent").and_then(Value::as_bool) != Some(true);
    let Some(model) = card.get("model").and_then(Value::as_str).filter(|m| serving && !m.is_empty()) else { return llm };
    let mut out = if llm.is_object() { llm } else { serde_json::json!({}) };
    out["state"] = serde_json::json!("ready");
    out["resident"] = serde_json::json!(model);
    out["paused_for_media"] = serde_json::json!(false);
    out["runs_on"] = serde_json::json!("eGPU");
    for key in ["load_seconds", "context_tokens"] {
        if let Some(v) = card.get(key) {
            out[key] = v.clone();
        }
    }
    out
}

/// Metadata for the selected local engine model. Reading this never loads it;
/// completion still independently requires the exact model to be resident.
pub(super) struct PluginEngineSource {
    pub model: String,
    pub completion_available: bool,
    pub unavailable_reason: Option<&'static str>,
}

pub(super) async fn plugin_engine_source(st: &AiState) -> Result<PluginEngineSource, String> {
    let (_, discovery, state) = engine_discovery_snapshot(st, true).await?;
    plugin_engine_source_snapshot(&discovery, &state)
}

fn plugin_engine_source_snapshot(discovery: &Value, state: &Value) -> Result<PluginEngineSource, String> {
    let model = chosen_model(&discovery);
    if model.trim().is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
        return Err("the engines have no bounded selected language model".into());
    }
    let selected = discovery.pointer("/models/llm").and_then(Value::as_array)
        .and_then(|models| models.iter().find(|entry| entry.get("id").and_then(Value::as_str) == Some(model.as_str())))
        .ok_or("the selected language model is not in the engine catalogue")?;
    let files_present = selected.get("files_present");
    // (the model the gateway serves now: the Mac's, or the card's while it serves one)
    let llm = serving_llm(state);
    // Studio 0.1.0 omits this field. Only that absence may use its explicit
    // loaded/unpaused evidence; false, null and malformed flags remain denied.
    let legacy_ready = selected.get("loaded").and_then(Value::as_bool) == Some(true)
        && llm.get("paused_for_media").and_then(Value::as_bool) == Some(false);
    let files_available = match files_present {
        Some(Value::Bool(true)) => true,
        None => legacy_ready,
        _ => false,
    };
    let paused = llm.get("paused_for_media").and_then(Value::as_bool) == Some(true);
    let completion_available = files_available && !paused && engine_model_resident(&state, &model);
    let unavailable_reason = if completion_available {
        None
    } else if files_present.is_some() && files_present != Some(&Value::Bool(true)) {
        Some("The selected local model's files are missing. Check its files in OAIY Engines before starting it.")
    } else if paused {
        Some("The local language model is paused for media work. Wait for that work to finish, then read host models again.")
    } else if files_present.is_none() && !legacy_ready {
        Some("The legacy engine catalogue did not confirm that the selected model is loaded and unpaused. Check OAIY Engines before trying again.")
    } else {
        Some(match llm.get("state").and_then(Value::as_str) {
            Some("starting") => "The selected local model is loading. Wait until OAIY Engines shows it is ready, then read host models again.",
            Some("ready") => "A different local model is resident. Check the selected default in OAIY Engines before changing or restarting models.",
            Some("failed") => "The selected local model failed to start. Check OAIY Engines for the error before trying again.",
            _ => "The selected local model is not loaded. In OAIY Engines, check the selected default and start it when other work is idle, then read host models again.",
        })
    };
    Ok(PluginEngineSource { model, completion_available, unavailable_reason })
}

async fn engine_discovery_snapshot(st: &AiState, bounded: bool) -> Result<(String, Value, Value), String> {
    engine_discovery_snapshot_at(st.engines_ui(), bounded).await
}

async fn engine_discovery_snapshot_at(ui: Option<String>, bounded: bool) -> Result<(String, Value, Value), String> {
    let ui = ui.ok_or("OAIY's engines are not running")?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(4))
        .build()
        .map_err(|e| e.to_string())?;
    let state = engine_json(&client, format!("{}/api/state", ui.trim_end_matches('/')), bounded).await?;
    let gateway = state.get("gateway_url").and_then(Value::as_str).filter(|g| !g.is_empty()).ok_or("the engines have no gateway yet")?.trim_end_matches('/').to_string();
    let discovery = engine_json(&client, format!("{gateway}/v1/discovery"), bounded).await?;
    Ok((gateway, discovery, state))
}

async fn engine_json(client: &reqwest::Client, url: String, bounded: bool) -> Result<Value, String> {
    let response = client.get(url).send().await.map_err(|e| format!("the engines did not answer: {e}"))?;
    if !bounded { return response.json().await.map_err(|e| e.to_string()); }
    if !response.status().is_success() { return Err("the engines did not return a successful discovery response".into()); }
    let bytes = gateway::read_capped_with_limit(response, 64 * 1024).await.map_err(|_| "the engine discovery response exceeded its bounded transport".to_string())?;
    serde_json::from_slice(&bytes).map_err(|_| "the engines returned invalid discovery JSON".into())
}

/// The model chosen in Engines, from the gateway's discovery: `defaults.llm`, else
/// the language model marked default ("" when there is none).
pub(super) fn chosen_model(discovery: &Value) -> String {
    discovery
        .pointer("/defaults/llm")
        .and_then(Value::as_str)
        .or_else(|| discovery.pointer("/models/llm").and_then(Value::as_array).and_then(|m| m.iter().find(|m| m.get("default").and_then(Value::as_bool) == Some(true))).and_then(|m| m.get("id")).and_then(Value::as_str))
        .unwrap_or("")
        .to_string()
}

/// The engine as a provider record the gateway code can forward to.
pub(crate) fn engine_provider(gateway: String, model: String) -> AiProvider {
    AiProvider {
        id: ENGINE_PROVIDER_ID.into(),
        name: "OAIY engine".into(),
        category: Some("LLM".into()),
        protocol: Protocol::OpenAi,
        base_url: gateway,
        model: (!model.is_empty()).then_some(model),
        capabilities: vec![Capability::Chat],
        enabled: true,
        allow_local: true,
        api_key: None,
    }
}

pub fn router(state: AiState) -> Router {
    // OAIY's engine's models as flow services, and the calls to them.
    let engine = super::engine_services::router(state.clone());
    // The Agent's model (engine or ChatGPT), and what this computer can run.
    let agent_model = super::agent_model::router(state.clone());
    Router::new()
        // union of local services + configured providers, for the flow pickers
        .route("/api/ai/sources", get(list_ai_sources))
        // provider CRUD + credential + reachability probe (management-plane)
        .route("/api/ai/providers", get(list_ai_providers).post(upsert_ai_provider))
        .route("/api/ai/providers/:id", delete(delete_ai_provider))
        .route("/api/ai/providers/:id/key", post(set_ai_provider_key))
        .route("/api/ai/providers/:id/test", post(test_ai_provider))
        // gateway — default provider
        .route("/api/ai/v1/models", get(models_default))
        .route("/api/ai/v1/chat/completions", post(chat_default))
        // gateway — named provider (key injected server-side by id)
        .route("/api/ai/providers/:id/v1/models", get(models_for))
        .route("/api/ai/providers/:id/v1/chat/completions", post(chat_for))
        // ChatGPT connector (the managed codex agent): sign-in lifecycle. The
        // chat/models paths reuse the provider routes above via its provider id.
        .route("/api/ai/codex/status", get(codex_status))
        .route("/api/ai/codex/login", post(codex_login_start).delete(codex_login_cancel))
        .route("/api/ai/codex/logout", post(codex_logout))
        .with_state(state)
        .merge(engine)
        .merge(agent_model)
    // OUT OF SCOPE v1 (hook here later, same shape as the reference):
    //   POST /api/ai/v1/audio/transcriptions      -> Capability::Transcription
    //   POST /api/ai/v1/audio/chat/completions     -> buffered audio-chat
    //   POST /api/ai/v1/realtime/sessions          -> Capability::Realtime (WebRTC SDP)
    //   ...and the /api/ai/providers/:id/v1/... twins of each.
}

/// `{ "error": { "code", "message" } }` — identical taxonomy shape to the bridge.
pub(super) fn ai_error(status: StatusCode, code: &str, message: String) -> Response {
    (status, Json(json!({ "error": { "code": code, "message": message } }))).into_response()
}

fn gateway_err(e: GatewayError) -> Response {
    let status = match e {
        GatewayError::NoProvider(_) => StatusCode::NOT_FOUND,
        GatewayError::BadRequest(_) => StatusCode::BAD_REQUEST,
        GatewayError::Upstream(_) => StatusCode::BAD_GATEWAY,
    };
    ai_error(status, e.code(), e.message().to_string())
}

// ---------------------------------------------------------------------------
// Provider CRUD
// ---------------------------------------------------------------------------

async fn list_ai_providers(State(st): State<AiState>) -> Response {
    let store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
    let mut answer = json!({ "providers": store.list() });
    if let Some(problem) = store.problem() {
        answer["problem"] = json!(problem);
    }
    (StatusCode::OK, Json(answer)).into_response()
}

async fn upsert_ai_provider(State(st): State<AiState>, Json(input): Json<AiProviderInput>) -> Response {
    let mut store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
    match store.upsert(input) {
        Ok(id) => (StatusCode::OK, Json(json!({ "id": id }))).into_response(),
        Err(e) => ai_error(StatusCode::BAD_REQUEST, "invalid_request", e),
    }
}

async fn delete_ai_provider(State(st): State<AiState>, Path(id): Path<String>) -> Response {
    let mut store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
    match store.delete(&id) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => ai_error(StatusCode::NOT_FOUND, "invalid_request", e),
    }
}

#[derive(Deserialize)]
struct SetKeyBody {
    #[serde(default)]
    key: Option<String>,
}

async fn set_ai_provider_key(
    State(st): State<AiState>,
    Path(id): Path<String>,
    Json(body): Json<SetKeyBody>,
) -> Response {
    let mut store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
    match store.set_key(&id, body.key.as_deref()) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => ai_error(StatusCode::NOT_FOUND, "invalid_request", e),
    }
}

async fn test_ai_provider(State(st): State<AiState>, Path(id): Path<String>) -> Response {
    // Clone the FULL record out UNDER the lock and drop the guard before await:
    // a std MutexGuard held across `.await` makes the future !Send.
    let provider = { st.providers.lock().unwrap_or_else(|e| e.into_inner()).get_full(&id) };
    let Some(p) = provider else {
        return ai_error(StatusCode::NOT_FOUND, "invalid_request", format!("unknown provider {id:?}"));
    };
    match gateway::test(&p).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "ok": true }))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": { "code": e.code(), "message": e.message() } })),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// ChatGPT connector (managed codex agent)
// ---------------------------------------------------------------------------

fn codex_err(e: super::codex::CodexError) -> Response {
    let status = match e {
        // Signed out is a precondition, not an auth failure of OUR API — a 401
        // would make a paired client drop its perfectly good pairing token.
        super::codex::CodexError::NotAuthenticated => StatusCode::PRECONDITION_REQUIRED,
        super::codex::CodexError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        super::codex::CodexError::Rpc(_) => StatusCode::BAD_GATEWAY,
    };
    ai_error(status, e.code(), e.message())
}

async fn codex_status(State(st): State<AiState>) -> Response {
    let codex = st.codex.clone();
    // Spawning and talking to the child blocks; keep it off the async worker.
    match tokio::task::spawn_blocking(move || codex.status()).await {
        Ok(s) => (StatusCode::OK, Json(s)).into_response(),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CodexLoginBody {
    /// Device-code flow (show a code to type) vs. a browser redirect.
    #[serde(default)]
    device_code: bool,
}

async fn codex_login_start(State(st): State<AiState>, body: Option<Json<CodexLoginBody>>) -> Response {
    let device = body.map(|b| b.device_code).unwrap_or(false);
    let codex = st.codex.clone();
    match tokio::task::spawn_blocking(move || codex.start_login(device)).await {
        Ok(Ok(v)) => (StatusCode::OK, Json(v)).into_response(),
        Ok(Err(e)) => codex_err(e),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

async fn codex_login_cancel(State(st): State<AiState>) -> Response {
    let codex = st.codex.clone();
    match tokio::task::spawn_blocking(move || codex.cancel_login(None)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => codex_err(e),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

async fn codex_logout(State(st): State<AiState>) -> Response {
    let codex = st.codex.clone();
    match tokio::task::spawn_blocking(move || codex.logout()).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => codex_err(e),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Gateway — chat + models
// ---------------------------------------------------------------------------

async fn chat_default(State(st): State<AiState>, Json(body): Json<Value>) -> Response {
    chat_impl(&st, None, body).await
}
async fn chat_for(State(st): State<AiState>, Path(id): Path<String>, Json(body): Json<Value>) -> Response {
    chat_impl(&st, Some(&id), body).await
}

async fn chat_impl(st: &AiState, provider_id: Option<&str>, mut body: Value) -> Response {
    // The ChatGPT connector is a managed agent, not a stored provider: it has no
    // key to inject, so it never goes through the egress/key path below.
    // The generic route, plus the four fixed live-call aliases. All of them are
    // the same managed agent — the alias only pins the turn's model and effort.
    let codex_alias = provider_id.and_then(super::codex::LiveCallAlias::from_id);
    if provider_id == Some(super::codex::CODEX_PROVIDER_ID) || codex_alias.is_some() {
        if let Some(o) = body.as_object_mut() {
            o.remove("provider");
        }
        let codex = st.codex.clone();
        return codex_answer(body, codex_alias, move |body, alias, emit| codex.chat_streaming(body, alias, emit)).await;
    }
    let resolved = resolve_chat_provider(st, provider_id).await;
    // A paired worker's language model chosen as this computer's default (OAIY Network): the engine's chats go there,
    // this computer's own engine running or not.
    let for_engine = match &resolved {
        Ok((_, engine)) => *engine,
        Err(_) => provider_id.is_none_or(|id| id == ENGINE_PROVIDER_ID),
    };
    if for_engine {
        let local = resolved.as_ref().ok().and_then(|(p, _)| p.model.clone());
        if let Some(entry) = crate::network::default_chat_entry(local.as_deref()) {
            return crate::network::chat_on_worker(entry["nodeId"].as_str().unwrap_or(""), body).await;
        }
    }
    let (p, engine) = match resolved {
        Ok(found) => found,
        Err((status, code, message)) => return ai_error(status, code, message),
    };
    // The engine answers with the model chosen in Engines, whatever the caller named: a
    // flow's chat node may still carry the name of a model on a server it used before.
    if engine {
        if let Some(obj) = body.as_object_mut() { obj.remove("model"); }
    }
    if let Some(obj) = body.as_object_mut() {
        obj.remove("provider"); // OAIY is flat — drop any routing hint
    }

    let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if wants_stream {
        if !gateway::streamable(&p) {
            return ai_error(
                StatusCode::BAD_REQUEST,
                "streaming_unsupported",
                format!(
                    "provider {:?} ({:?}) cannot stream — retry without \"stream\": true",
                    p.id, p.protocol
                ),
            );
        }
        return match gateway::chat_stream(&p, body).await {
            Ok(upstream) => stream_passthrough(upstream),
            Err(e) => gateway_err(e),
        };
    }
    match gateway::chat(&p, body).await {
        Ok(v) => (StatusCode::OK, Json(v)).into_response(),
        Err(e) => gateway_err(e),
    }
}

/// Resolve only the host's named provider records or its chosen engine. A
/// caller's catalogue metadata is never used as a provider configuration.
///
/// A chat that names no provider (a flow's chat node, by default) goes to the first AI
/// provider that is switched on, and with none switched on to OAIY's own engine, as
/// `oaiy-engine` names it. Without that a computer whose only AI is its engine answered
/// every such chat "no provider", and one left with a provider for a server that no
/// longer runs could not be pointed at the engine at all: switching the provider off
/// left nothing. A provider named outright is never swapped for the engine.
///
/// The `bool` says the engine is the one answering.
pub(super) async fn resolve_chat_provider(st: &AiState, provider_id: Option<&str>) -> Result<(AiProvider, bool), (StatusCode, &'static str, String)> {
    if provider_id == Some(ENGINE_PROVIDER_ID) {
        let (gateway, model) = engine_now(st).await.map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, "engine_unavailable", e))?;
        return Ok((engine_provider(gateway, model), true));
    }
    // The lock is let go before the engines are asked anything.
    let stored = {
        let store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
        match provider_id {
            Some(id) => store.get_full(id).filter(|p| p.supports(Capability::Chat)),
            None => store.default_for(Capability::Chat),
        }
    };
    let p = match (stored, provider_id) {
        (Some(p), _) => p,
        (None, Some(_)) => return Err((StatusCode::NOT_FOUND, "no_provider", "No enabled AI chat provider is configured for this source.".into())),
        (None, None) => {
            return match engine_now(st).await {
                Ok((gateway, model)) => Ok((engine_provider(gateway, model), true)),
                Err(why) => Err((
                    StatusCode::NOT_FOUND,
                    "no_provider",
                    format!("No AI chat provider is switched on, and OAIY's own engine cannot answer in its place: {why}."),
                )),
            };
        }
    };
    if !p.enabled {
        return Err((StatusCode::BAD_REQUEST, "invalid_request", "The configured provider is disabled.".into()));
    }
    if !p.has_key() && !p.allow_local {
        return Err((StatusCode::BAD_REQUEST, "invalid_request", "The configured provider has no API key.".into()));
    }
    Ok((p, false))
}

async fn models_default(State(st): State<AiState>) -> Response {
    let provider = { st.providers.lock().unwrap_or_else(|e| e.into_inner()).default_for(Capability::Chat) };
    // With no provider switched on, the engine's: it is what a chat with no provider is
    // answered by (see `resolve_chat_provider`).
    let provider = match provider {
        Some(p) => Some(p),
        None => engine_now(&st).await.ok().map(|(gateway, model)| engine_provider(gateway, model)),
    };
    match provider {
        // No provider configured and no engine: an empty list (not a 404), so a discovery
        // probe reads "endpoint present, no models yet".
        None => (StatusCode::OK, Json(json!({ "object": "list", "data": [] }))).into_response(),
        Some(p) => match gateway::models(&p).await {
            Ok(v) => (StatusCode::OK, Json(v)).into_response(),
            Err(e) => gateway_err(e),
        },
    }
}

async fn models_for(State(st): State<AiState>, Path(id): Path<String>) -> Response {
    // An alias pins one model, so listing is the agent's own catalogue either
    // way — a caller asking what a fixed route can run deserves an answer, not
    // a 404 that reads like the route does not exist.
    if id == super::codex::CODEX_PROVIDER_ID || super::codex::LiveCallAlias::from_id(&id).is_some() {
        let codex = st.codex.clone();
        return match tokio::task::spawn_blocking(move || codex.models()).await {
            Ok(Ok(v)) => (StatusCode::OK, Json(v)).into_response(),
            Ok(Err(e)) => codex_err(e),
            Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
        };
    }
    let provider = if id == ENGINE_PROVIDER_ID {
        match engine_now(&st).await {
            Ok((gateway, model)) => Some(engine_provider(gateway, model)),
            Err(e) => return ai_error(StatusCode::SERVICE_UNAVAILABLE, "engine_unavailable", e),
        }
    } else {
        st.providers.lock().unwrap_or_else(|e| e.into_inner()).get_full(&id)
    };
    let Some(p) = provider else {
        return ai_error(StatusCode::NOT_FOUND, "no_provider", format!("unknown provider {id:?}"));
    };
    match gateway::models(&p).await {
        Ok(v) => (StatusCode::OK, Json(v)).into_response(),
        Err(e) => gateway_err(e),
    }
}

/// Whether a ChatGPT request is answered as a stream.
///
/// The generic route streams when asked, as an agent loop asks. A live-call
/// alias streams only when the request also brings tools — an agent loop
/// taking a call. Aokie never sends tools to the aliases, and gets the one
/// buffered completion it has always had, even when it asks for a stream.
fn codex_streams(body: &Value, alias: Option<super::codex::LiveCallAlias>) -> bool {
    body.get("stream").and_then(Value::as_bool) == Some(true)
        && (alias.is_none() || super::codex::brings_tools(body))
}

/// A ChatGPT request answered: streamed or buffered (see [`codex_streams`]),
/// with `turn` running the whole completion — the Codex child in production,
/// a fake in the tests.
async fn codex_answer<F>(body: Value, alias: Option<super::codex::LiveCallAlias>, turn: F) -> Response
where
    F: FnOnce(&Value, Option<super::codex::LiveCallAlias>, &mut dyn FnMut(&str)) -> Result<Value, super::codex::CodexError>
        + Send
        + 'static,
{
    if codex_streams(&body, alias) {
        // What the chunks name: the model the turn runs on.
        let model = match alias {
            Some(a) => a.model().to_string(),
            None => body.get("model").and_then(Value::as_str).unwrap_or(super::codex::CODEX_PROVIDER_ID).to_string(),
        };
        return codex_stream(model, move |emit| turn(&body, alias, emit)).await;
    }
    match tokio::task::spawn_blocking(move || turn(&body, alias, &mut |_| {})).await {
        Ok(Ok(v)) => (StatusCode::OK, Json(v)).into_response(),
        Ok(Err(e)) => codex_err(e),
        Err(e) => ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

/// What a ChatGPT turn running on its blocking thread hands back.
enum CodexEvent {
    Delta(String),
    Done(Result<Value, super::codex::CodexError>),
}

/// How long a streamed ChatGPT turn may stay silent before the stream opens
/// anyway: long enough for a refusal (signed out, no CLI) to come back as an
/// ordinary error, short of any reader's patience.
const CODEX_FIRST_EVENT_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
/// While the turn is silent — a tool call is written whole before any of it
/// can be shown — a comment line this often, so a reader's idle clock (the
/// Agent app's gives up after two minutes of nothing) does not expire.
const CODEX_KEEPALIVE: std::time::Duration = std::time::Duration::from_secs(15);

/// The generic ChatGPT route's answer as OpenAI chat-completion chunks, for a
/// caller that asked for `stream: true` (the Agent app always does).
///
/// The turn runs on a blocking thread and its fragments come back through a
/// channel. The response waits for the FIRST thing to arrive, briefly: a
/// failure before any text is an ordinary error with its own status — a
/// refusal the caller can act on, not a 200 stream carrying an error. Anything
/// else, or a turn still thinking, opens the stream, which stays alive with
/// comment lines while the model is silent. The buffered completion closes it
/// and is the authority: a tool call goes out as a `tool_calls` chunk, and text
/// the stream held back (a reply that began like a tool call and was not one)
/// as a last content chunk.
async fn codex_stream<F>(model: String, turn: F) -> Response
where
    F: FnOnce(&mut dyn FnMut(&str)) -> Result<Value, super::codex::CodexError> + Send + 'static,
{
    codex_stream_paced(model, turn, CODEX_FIRST_EVENT_WAIT, CODEX_KEEPALIVE).await
}

async fn codex_stream_paced<F>(
    model: String,
    turn: F,
    first_wait: std::time::Duration,
    keepalive: std::time::Duration,
) -> Response
where
    F: FnOnce(&mut dyn FnMut(&str)) -> Result<Value, super::codex::CodexError> + Send + 'static,
{
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<CodexEvent>();
    tokio::task::spawn_blocking(move || {
        let deltas = tx.clone();
        let done = turn(&mut |d: &str| {
            let _ = deltas.send(CodexEvent::Delta(d.to_string()));
        });
        let _ = tx.send(CodexEvent::Done(done));
    });
    let first = match tokio::time::timeout(first_wait, rx.recv()).await {
        Ok(Some(CodexEvent::Done(Err(e)))) => return codex_err(e),
        Ok(Some(event)) => Some(event),
        Ok(None) => {
            return ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "the ChatGPT turn stopped without an answer".into())
        }
        // Still thinking: open the stream and keep it alive.
        Err(_) => None,
    };

    let head = ChunkHead {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        model,
    };
    let (out, out_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        // A reader that went away makes these sends fail; the turn still ends on its own.
        let _ = out.send(head.data(json!({ "role": "assistant", "content": "" }), None));
        let mut streamed = String::new();
        let mut next = first;
        loop {
            let event = match next.take() {
                Some(e) => e,
                None => match tokio::time::timeout(keepalive, rx.recv()).await {
                    Ok(Some(e)) => e,
                    Ok(None) => break,
                    Err(_) => {
                        let _ = out.send(": keep-alive\n\n".to_string());
                        continue;
                    }
                },
            };
            match event {
                CodexEvent::Delta(d) => {
                    streamed.push_str(&d);
                    let _ = out.send(head.data(json!({ "content": d }), None));
                }
                CodexEvent::Done(Ok(completion)) => {
                    for chunk in closing_chunks(&head, &completion, &streamed) {
                        let _ = out.send(chunk);
                    }
                    break;
                }
                CodexEvent::Done(Err(e)) => {
                    let error = json!({ "error": { "code": e.code(), "message": e.message() } });
                    let _ = out.send(format!("data: {error}\n\n"));
                    break;
                }
            }
        }
        let _ = out.send("data: [DONE]\n\n".to_string());
    });

    let body = axum::body::Body::from_stream(futures_util::stream::unfold(out_rx, |mut rx| async move {
        rx.recv().await.map(|chunk| (Ok::<_, std::convert::Infallible>(chunk), rx))
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(body)
        .unwrap_or_else(|_| ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "stream build failed".into()))
}

/// What every chunk of one streamed completion repeats.
struct ChunkHead {
    id: String,
    created: u64,
    model: String,
}

impl ChunkHead {
    /// One `chat.completion.chunk` event.
    fn data(&self, delta: Value, finish_reason: Option<&str>) -> String {
        let chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
        });
        format!("data: {chunk}\n\n")
    }
}

/// The chunks that close a streamed turn, from its buffered completion and the
/// text already streamed (always a prefix of the completion's text: the held
/// fragments were released whole, or not at all).
fn closing_chunks(head: &ChunkHead, completion: &Value, streamed: &str) -> Vec<String> {
    let choice = completion.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let finish = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop");
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let mut out = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array).filter(|c| !c.is_empty()) {
        // A streamed tool call carries its position in the reply's list.
        let calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut c = c.clone();
                c["index"] = json!(i);
                c
            })
            .collect();
        out.push(head.data(json!({ "tool_calls": calls }), None));
    } else {
        let content = message.get("content").and_then(Value::as_str).unwrap_or_default();
        let rest = content.strip_prefix(streamed).unwrap_or_default();
        if !rest.is_empty() {
            out.push(head.data(json!({ "content": rest }), None));
        }
    }
    out.push(head.data(json!({}), Some(finish)));
    out
}

/// Pipe an upstream streaming response straight through as `text/event-stream`.
fn stream_passthrough(upstream: reqwest::Response) -> Response {
    let ct = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("text/event-stream")
        .to_string();
    let body = axum::body::Body::from_stream(upstream.bytes_stream());
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, ct)
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(body)
        .unwrap_or_else(|_| ai_error(StatusCode::BAD_GATEWAY, "upstream_error", "stream build failed".into()))
}

// ---------------------------------------------------------------------------
// Sources union (services + providers) — the shape FormLogic's picker consumes
// ---------------------------------------------------------------------------

/// Capability tags inferred from a service's category (OAIY's ServiceSnapshot has
/// no declared capabilities). A service with no AI capability is omitted.
fn capabilities_for_category(category: &str) -> Vec<&'static str> {
    let c = category.to_ascii_lowercase();
    if c.contains("llm") {
        vec!["chat"]
    } else if c.contains("speech") || c.contains("voice") {
        vec!["transcription", "speech"]
    } else if c.contains("image") {
        vec!["image"]
    } else {
        Vec::new()
    }
}

fn cap_str(cap: Capability) -> &'static str {
    match cap {
        Capability::Chat => "chat",
        Capability::Transcription => "transcription",
        Capability::Speech => "speech",
        Capability::Embeddings => "embeddings",
        Capability::Realtime => "realtime",
    }
}

fn protocol_str(p: Protocol) -> &'static str {
    match p {
        Protocol::OpenAi => "openai",
        Protocol::Anthropic => "anthropic",
    }
}

fn configured_provider_source(p: &AiProviderPublic) -> Value {
    // Provider capabilities describe the upstream. Gateway capabilities name
    // the routes THIS desktop implements, so a realtime-capable provider does
    // not cause a plugin to offer a websocket path that does not exist here.
    let capabilities: Vec<&str> = if p.capabilities.is_empty() {
        vec!["chat"]
    } else {
        p.capabilities.iter().map(|c| cap_str(*c)).collect()
    };
    json!({
        "id": format!("provider:{}", p.id),
        "kind": "provider",
        "providerId": p.id,
        "name": p.name,
        "category": p.category,
        "status": "provider",
        "protocol": protocol_str(p.protocol),
        "capabilities": capabilities,
        "gatewayCapabilities": ["chat"],
        "hasKey": p.has_key,
        "enabled": p.enabled,
        "model": p.model,
        "useCases": ["flows"],
    })
}

async fn list_ai_sources(State(st): State<AiState>) -> Response {
    let mut sources: Vec<Value> = Vec::new();

    // ---- local SERVICES ----
    {
        let snap = match st.registry.lock() {
            Ok(reg) => reg.snapshot(),
            Err(_) => return ai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "registry mutex poisoned".into()),
        };
        for s in &snap.services {
            let caps = capabilities_for_category(&s.category);
            if caps.is_empty() {
                continue; // non-AI services (browser automation, …) are not sources
            }
            let running = matches!(s.status, ServiceStatus::Running);
            sources.push(json!({
                "id": format!("service:{}", s.id),
                "kind": "service",
                "serviceId": s.id,
                "name": s.name,
                "category": s.category,
                "status": s.status,                 // serde → "running" / "stopped" / …
                "installed": s.installed,
                "port": s.port,
                "url": running.then(|| format!("http://127.0.0.1:{}", s.port)),
                "model": Value::Null,               // OAIY ServiceSnapshot has no per-service model
                "capabilities": caps,
                "useCases": ["background", "forms", "flows", "live-call"],
            }));
        }
    }

    // ---- OAIY's own engine: the model chosen in Engines ----
    if let Ok((gateway, model)) = engine_now(&st).await {
        sources.push(json!({
            "id": format!("provider:{ENGINE_PROVIDER_ID}"),
            "kind": "provider",
            "providerId": ENGINE_PROVIDER_ID,
            "name": if model.is_empty() { "OAIY engine".to_string() } else { format!("OAIY engine ({model})") },
            "category": "LLM",
            "status": "running",
            "installed": true,
            "url": format!("{gateway}/v1"),
            "model": if model.is_empty() { Value::Null } else { json!(model) },
            "capabilities": ["chat"],
            "useCases": ["background", "forms", "flows", "live-call"],
        }));
    }

    // ---- configured PROVIDERS (public view — never the key) ----
    {
        let store = st.providers.lock().unwrap_or_else(|e| e.into_inner());
        for p in store.list() {
            sources.push(configured_provider_source(&p));
        }
    }

    // ---- the ChatGPT connector, as a virtual provider ----
    // Advertised only when it's actually signed in: a source a flow cannot use
    // is worse than one that isn't offered.
    {
        let codex = st.codex.clone();
        if let Ok(status) = tokio::task::spawn_blocking(move || codex.status()).await {
            if status.available && status.connected {
                sources.push(json!({
                    "id": format!("provider:{}", super::codex::CODEX_PROVIDER_ID),
                    "kind": "provider",
                    "providerId": super::codex::CODEX_PROVIDER_ID,
                    "name": "ChatGPT (Codex)",
                    "category": "chatgpt",
                    "status": "provider",
                    "protocol": "codex",
                    "capabilities": ["chat"],
                    // No key to hold — the agent owns its own OAuth.
                    "hasKey": true,
                    "enabled": true,
                    "model": Value::Null,
                    "useCases": ["flows"],
                    "account": status.email,
                    "planType": status.plan_type,
                }));

                // The fixed live-call routes, so a phone agent can be pointed
                // at one from the same picker as everything else. Listed only
                // alongside a connected account, for the same reason as above.
                for alias in super::codex::LiveCallAlias::all() {
                    sources.push(json!({
                        "id": format!("provider:{}", alias.id()),
                        "kind": "provider",
                        "providerId": alias.id(),
                        "name": alias.display_name(),
                        "category": "chatgpt",
                        "status": "provider",
                        "protocol": "codex",
                        "capabilities": ["chat"],
                        "hasKey": true,
                        "enabled": true,
                        "model": alias.model(),
                        // Not offered for flows: these pin a low/no reasoning
                        // effort for latency, which is the wrong trade for
                        // background work. `liveCall` is what the phone agent
                        // filters on.
                        "useCases": ["liveCall"],
                        "account": status.email,
                        "planType": status.plan_type,
                    }));
                }
            }
        }
    }

    (StatusCode::OK, Json(json!({ "sources": sources }))).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_engine_answers_with_the_model_chosen_in_engines() {
        assert_eq!(chosen_model(&json!({"defaults": {"llm": "Qwen3.8-Flash-Next"}})), "Qwen3.8-Flash-Next");
        let listed = json!({"models": {"llm": [{"id": "a", "default": false}, {"id": "b", "default": true}]}});
        assert_eq!(chosen_model(&listed), "b");
        assert_eq!(chosen_model(&json!({})), "");
        let p = engine_provider("http://127.0.0.1:8080".into(), "b".into());
        assert_eq!((p.id.as_str(), p.model.as_deref(), p.allow_local), (ENGINE_PROVIDER_ID, Some("b"), true));
    }

    /// The card serving the chosen model is the serving one beside a stopped Mac model (the engines report the two apart):
    /// the window's status and plugins' completions saw "stopped" while the card answered every chat.
    #[test]
    fn the_cards_model_serves_while_the_macs_is_stopped() {
        let discovery = json!({"defaults": {"llm": "big"}, "models": {"llm": [{"id": "big", "files_present": true}]}});
        let state = json!({"llm": {"state": "stopped", "resident": null, "paused_for_media": false},
            "egpu": {"enabled": true, "state": "ready", "model": "big", "lent": false, "load_seconds": 37.1}});
        assert_eq!(serving_llm(&state)["resident"], json!("big"));
        assert_eq!(serving_llm(&state)["runs_on"], json!("eGPU"));
        assert!(plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
        // Lent to a picture, still loading, or turned off: the Mac's model (stopped) is what serves.
        for card in [
            json!({"enabled": true, "state": "ready", "model": "big", "lent": true}),
            json!({"enabled": true, "state": "starting", "model": "big"}),
            json!({"enabled": false, "state": "ready", "model": "big"}),
        ] {
            let mut s = state.clone();
            s["egpu"] = card;
            assert_eq!(serving_llm(&s)["state"], json!("stopped"), "{s}");
            assert!(!plugin_engine_source_snapshot(&discovery, &s).unwrap().completion_available, "{s}");
        }
        // A ready Mac model is the one serving, whatever the card holds.
        let mut s = state;
        s["llm"] = json!({"state": "ready", "resident": "small", "paused_for_media": false});
        assert_eq!(serving_llm(&s)["resident"], json!("small"));
    }

    fn legacy_catalogue() -> (Value, Value) {
        (
            json!({"defaults": {"llm": "selected"}, "models": {"llm": [{"id": "selected", "loaded": true}]}}),
            json!({"llm": {"state": "ready", "resident": "selected", "paused_for_media": false}}),
        )
    }

    #[test]
    fn plugin_engine_catalogue_accepts_only_confirmed_legacy_residency() {
        let (discovery, state) = legacy_catalogue();
        let source = plugin_engine_source_snapshot(&discovery, &state).unwrap();
        assert_eq!(source.model, "selected");
        assert!(source.completion_available);
        assert_eq!(source.unavailable_reason, None);
        // The existing default-entry fallback selects the same known model.
        let mut fallback = discovery.clone();
        fallback.as_object_mut().unwrap().remove("defaults");
        fallback["models"]["llm"][0]["default"] = json!(true);
        assert!(plugin_engine_source_snapshot(&fallback, &state).unwrap().completion_available);
    }

    #[test]
    fn plugin_engine_catalogue_rejects_legacy_unconfirmed_loaded_flag() {
        let (discovery, state) = legacy_catalogue();
        for loaded in [json!(false), Value::Null, json!("true"), json!(1), json!({})] {
            let mut changed = discovery.clone();
            changed["models"]["llm"][0]["loaded"] = loaded;
            let source = plugin_engine_source_snapshot(&changed, &state).unwrap();
            assert!(!source.completion_available, "{changed}");
            assert!(source.unavailable_reason.is_some());
        }
        let mut missing = discovery;
        missing["models"]["llm"][0].as_object_mut().unwrap().remove("loaded");
        assert!(!plugin_engine_source_snapshot(&missing, &state).unwrap().completion_available);
    }

    #[test]
    fn plugin_engine_catalogue_rejects_legacy_unconfirmed_unpaused_flag() {
        let (discovery, state) = legacy_catalogue();
        for paused in [json!(true), Value::Null, json!("false"), json!(0), json!({})] {
            let mut changed = state.clone();
            changed["llm"]["paused_for_media"] = paused;
            assert!(!plugin_engine_source_snapshot(&discovery, &changed).unwrap().completion_available, "{changed}");
        }
        let mut missing = state;
        missing["llm"].as_object_mut().unwrap().remove("paused_for_media");
        assert!(!plugin_engine_source_snapshot(&discovery, &missing).unwrap().completion_available);
    }

    #[test]
    fn plugin_engine_catalogue_rejects_nonresident_or_malformed_state() {
        let (discovery, state) = legacy_catalogue();
        for status in [json!("stopped"), json!("starting"), json!("failed"), Value::Null, json!(true)] {
            let mut changed = state.clone();
            changed["llm"]["state"] = status;
            assert!(!plugin_engine_source_snapshot(&discovery, &changed).unwrap().completion_available, "{changed}");
        }
        for resident in [json!("other"), json!(""), Value::Null, json!(true)] {
            let mut changed = state.clone();
            changed["llm"]["resident"] = resident;
            assert!(!plugin_engine_source_snapshot(&discovery, &changed).unwrap().completion_available, "{changed}");
        }
        assert!(!plugin_engine_source_snapshot(&discovery, &json!({})).unwrap().completion_available);
    }

    #[test]
    fn plugin_engine_catalogue_never_treats_present_invalid_files_flag_as_legacy() {
        let (discovery, state) = legacy_catalogue();
        for files in [json!(false), Value::Null, json!("true"), json!(1), json!({}), json!([])] {
            let mut changed = discovery.clone();
            changed["models"]["llm"][0]["files_present"] = files;
            assert!(!plugin_engine_source_snapshot(&changed, &state).unwrap().completion_available, "{changed}");
        }
    }

    #[test]
    fn plugin_engine_catalogue_modern_true_requires_residency_and_refuses_explicit_pause() {
        let (mut discovery, mut state) = legacy_catalogue();
        discovery["models"]["llm"][0]["files_present"] = json!(true);
        discovery["models"]["llm"][0].as_object_mut().unwrap().remove("loaded");
        state["llm"].as_object_mut().unwrap().remove("paused_for_media");
        assert!(plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
        state["llm"]["paused_for_media"] = json!(true);
        let paused = plugin_engine_source_snapshot(&discovery, &state).unwrap();
        assert!(!paused.completion_available);
        assert!(paused.unavailable_reason.unwrap().contains("paused for media"));
        state["llm"]["paused_for_media"] = json!(false);
        assert!(plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
        state["llm"]["resident"] = json!("other");
        assert!(!plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
        state["llm"]["resident"] = json!("selected");
        state["llm"]["state"] = json!("stopped");
        assert!(!plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
    }

    #[test]
    fn plugin_engine_catalogue_requires_a_bounded_default_in_the_catalogue() {
        let (mut discovery, state) = legacy_catalogue();
        discovery["models"]["llm"].as_array_mut().unwrap().push(json!({"id": "other", "loaded": true}));
        discovery["defaults"]["llm"] = json!("other");
        assert!(!plugin_engine_source_snapshot(&discovery, &state).unwrap().completion_available);
        for selected in ["unknown".to_string(), "".to_string(), "x".repeat(257), "bad\nmodel".to_string()] {
            discovery["defaults"]["llm"] = json!(selected);
            assert!(plugin_engine_source_snapshot(&discovery, &state).is_err());
        }
    }

    // ---- ChatGPT's streamed answer, against a fake codex ----

    use crate::ai::codex::CodexError;

    /// A turn as the route runs it, with a fake codex answering `reply` in
    /// small fragments: the real completion code around a fake child.
    fn fake_turn(body: Value, reply: &'static str) -> impl FnOnce(&mut dyn FnMut(&str)) -> Result<Value, CodexError> + Send + 'static {
        move |emit| fake_codex(&body, None, emit, reply, &Default::default())
    }

    /// The fake codex itself: the real completion code around a child that
    /// answers `reply` in small fragments, recording the turn it was sent.
    fn fake_codex(
        body: &Value,
        alias: Option<LiveCallAlias>,
        emit: &mut dyn FnMut(&str),
        reply: &str,
        sent: &std::sync::Mutex<Vec<(Value, Value)>>,
    ) -> Result<Value, CodexError> {
        crate::ai::codex::complete_with(body, alias, emit, |request, fragment| {
            sent.lock().unwrap().push((request.thread.clone(), request.turn.clone()));
            let chars: Vec<char> = reply.chars().collect();
            for piece in chars.chunks(4) {
                fragment(&piece.iter().collect::<String>());
            }
            Ok(reply.to_string())
        })
    }

    use crate::ai::codex::LiveCallAlias;

    /// The route's answer to `body` on `alias`, from a fake codex, and the
    /// turns the fake was sent.
    async fn route_answer(body: Value, alias: Option<LiveCallAlias>, reply: &'static str) -> (Response, Vec<(Value, Value)>) {
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = sent.clone();
        let resp = codex_answer(body, alias, move |b, a, emit| fake_codex(b, a, emit, reply, &seen)).await;
        let turns = sent.lock().unwrap().clone();
        (resp, turns)
    }

    #[tokio::test]
    async fn a_live_call_alias_sent_tools_streams_its_tool_call_on_its_pinned_model_and_effort() {
        let call = "```tool_call\n{\"tool\":\"get_weather\",\"input\":{\"city\":\"Perth\"}}\n```";
        for alias in LiveCallAlias::all() {
            let mut body = with_tools();
            body["model"] = json!("a-reasoning-model");
            let (resp, turns) = route_answer(body, Some(alias), call).await;
            let (events, done) = events_of(resp).await;
            assert!(done, "{alias:?}");
            assert!(events.iter().all(|e| e["model"] == alias.model()), "{alias:?}: {events:?}");
            assert_eq!(streamed_text(&events), "", "{alias:?}: the call is not shown");
            let calls: Vec<&Value> = events.iter().filter_map(|e| e.pointer("/choices/0/delta/tool_calls")).collect();
            assert_eq!(calls.len(), 1, "{alias:?}");
            assert_eq!(calls[0][0]["function"]["name"], "get_weather");
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
            // The turn the child was sent: the alias's model and effort, not the request's.
            let (thread, turn) = &turns[0];
            assert_eq!(thread["model"], alias.model(), "{alias:?}");
            assert_eq!(turn["model"], alias.model(), "{alias:?}");
            assert_eq!(turn["effort"], alias.reasoning_effort(), "{alias:?}");
            assert_eq!(turn.get("serviceTier").and_then(Value::as_str), alias.service_tier(), "{alias:?}");
            assert!(turn["input"][0]["text"].as_str().unwrap().contains("Available tools:"), "{alias:?}");
        }
    }

    #[tokio::test]
    async fn a_live_call_alias_sent_no_tools_answers_buffered_json_even_when_asked_to_stream() {
        // Aokie's agent path asks these routes for `stream: true` without
        // tools, and relies on one JSON completion coming back.
        let body = json!({
            "model": "ignored",
            "stream": true,
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": [{ "type": "text", "text": "Hi there" }] },
            ],
        });
        let before = "[instructions]\nBe brief.\n\nHi there";
        for alias in LiveCallAlias::all() {
            for body in [body.clone(), { let mut b = body.clone(); b["tools"] = json!([]); b }] {
                assert!(!codex_streams(&body, Some(alias)));
                let (resp, turns) = route_answer(body, Some(alias), "Hello!").await;
                assert_eq!(resp.status(), StatusCode::OK);
                assert_eq!(resp.headers()[axum::http::header::CONTENT_TYPE], "application/json", "{alias:?}");
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
                let v: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(v["object"], "chat.completion");
                assert_eq!(v["model"], alias.model());
                assert_eq!(v["choices"], json!([{ "index": 0, "message": { "role": "assistant", "content": "Hello!" }, "finish_reason": "stop" }]));
                let (thread, turn) = &turns[0];
                assert_eq!(turn["input"][0]["text"], before, "{alias:?}: the prompt it always sent");
                assert_eq!((thread["model"].as_str(), turn["effort"].as_str()), (Some(alias.model()), Some(alias.reasoning_effort())));
            }
        }
        // The generic route streams when asked, tools or not.
        assert!(codex_streams(&body, None));
        assert!(!codex_streams(&json!({ "stream": false, "tools": [{}] }), None));
        assert!(!codex_streams(&json!({ "tools": [{}] }), Some(LiveCallAlias::ReasoningNone)), "tools alone do not ask for a stream");
    }

    fn with_tools() -> Value {
        json!({
            "stream": true,
            "messages": [{ "role": "user", "content": "Weather in Perth?" }],
            "tools": [{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object" } } }],
        })
    }

    /// The events of a streamed answer, and whether it ended with `[DONE]`.
    async fn events_of(resp: Response) -> (Vec<Value>, bool) {
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[axum::http::header::CONTENT_TYPE], "text/event-stream");
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let data: Vec<&str> = text.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
        let done = data.last() == Some(&"[DONE]");
        (data.iter().filter(|d| **d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).collect(), done)
    }

    fn streamed_text(events: &[Value]) -> String {
        events.iter().filter_map(|e| e.pointer("/choices/0/delta/content").and_then(Value::as_str)).collect()
    }

    #[tokio::test]
    async fn a_streamed_answer_arrives_as_openai_chunks() {
        let reply = "Sunny, 24 degrees.";
        let (events, done) = events_of(codex_stream("gpt-5.5".into(), fake_turn(with_tools(), reply)).await).await;
        assert!(done, "the stream ends with [DONE]");
        assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
        for e in &events {
            assert_eq!(e["object"], "chat.completion.chunk");
            assert_eq!(e["model"], "gpt-5.5");
            assert_eq!(e["id"], events[0]["id"], "one id for the whole answer");
        }
        assert!(events.len() > 3, "it arrives in pieces, not at once: {events:?}");
        assert_eq!(streamed_text(&events), reply);
        let last = events.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(last["choices"][0]["delta"], json!({}));
    }

    #[tokio::test]
    async fn a_streamed_tool_call_arrives_as_a_tool_calls_chunk() {
        let reply = "```tool_call\n{\"tool\":\"get_weather\",\"input\":{\"city\":\"Perth\"}}\n```";
        let (events, done) = events_of(codex_stream("x".into(), fake_turn(with_tools(), reply)).await).await;
        assert!(done);
        assert_eq!(streamed_text(&events), "", "no text of the call is shown");
        let calls: Vec<&Value> = events.iter().filter_map(|e| e.pointer("/choices/0/delta/tool_calls")).collect();
        assert_eq!(calls.len(), 1, "{events:?}");
        let call = &calls[0][0];
        assert_eq!(call["index"], 0);
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), json!({ "city": "Perth" }));
        assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn a_streamed_reply_that_only_looked_like_a_call_still_arrives_whole() {
        let reply = "```tool_call\n{\"tool\":\"not_offered\",\"input\":{}}\n```";
        let (events, _) = events_of(codex_stream("x".into(), fake_turn(with_tools(), reply)).await).await;
        assert_eq!(streamed_text(&events), reply, "held back, then given as the answer");
        assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "stop");
        assert!(events.iter().all(|e| e.pointer("/choices/0/delta/tool_calls").is_none()));
    }

    #[tokio::test]
    async fn a_failure_before_any_text_keeps_its_status() {
        // Signed out stays a 428 the caller can act on, not a 200 stream holding an error.
        let resp = codex_stream("x".into(), |_emit: &mut dyn FnMut(&str)| Err(CodexError::NotAuthenticated)).await;
        assert_eq!(resp.status(), StatusCode::PRECONDITION_REQUIRED);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["code"], "codex_not_authenticated");

        // A failure after text has streamed can only be said in the stream.
        let resp = codex_stream("x".into(), |emit: &mut dyn FnMut(&str)| {
            emit("Half an ans");
            Err(CodexError::Rpc("turn/start timed out".into()))
        })
        .await;
        let (events, done) = events_of(resp).await;
        assert!(done);
        assert_eq!(streamed_text(&events), "Half an ans");
        assert_eq!(events.last().unwrap()["error"]["message"], "turn/start timed out");
    }

    #[tokio::test]
    async fn a_turn_that_thinks_a_while_keeps_the_stream_alive() {
        // A tool call streams nothing until it is whole; a reader with an idle
        // clock must still hear something in the meantime.
        let ms = std::time::Duration::from_millis;
        let slow = |then: Result<&'static str, &'static str>| {
            move |emit: &mut dyn FnMut(&str)| {
                std::thread::sleep(std::time::Duration::from_millis(400));
                match then {
                    Ok(reply) => fake_turn(with_tools(), reply)(emit),
                    Err(e) => Err(CodexError::Rpc(e.into())),
                }
            }
        };
        let call = "```tool_call\n{\"tool\":\"get_weather\",\"input\":{}}\n```";
        let resp = codex_stream_paced("x".into(), slow(Ok(call)), ms(50), ms(60)).await;
        assert_eq!(resp.status(), StatusCode::OK, "opened while the turn thought");
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains(": keep-alive\n\n"), "{text}");
        assert!(text.contains("\"finish_reason\":\"tool_calls\""), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"));

        // A failure after the stream opened is said in it.
        let resp = codex_stream_paced("x".into(), slow(Err("turn/start timed out")), ms(50), ms(60)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let (events, done) = events_of(resp).await;
        assert!(done);
        assert_eq!(events.last().unwrap()["error"]["message"], "turn/start timed out");
    }

    #[test]
    fn a_realtime_upstream_does_not_advertise_a_realtime_gateway_that_is_not_implemented() {
        let source = configured_provider_source(&AiProviderPublic {
            id: "voice-provider".into(),
            name: "Voice provider".into(),
            category: None,
            protocol: Protocol::OpenAi,
            base_url: "https://provider.invalid/v1".into(),
            model: Some("voice-model".into()),
            capabilities: vec![Capability::Chat, Capability::Realtime],
            enabled: true,
            allow_local: false,
            has_key: true,
        });
        // Keep upstream metadata intact for clients that use it directly, but
        // let the Aokie picker explain why it cannot use Desktop for realtime.
        assert_eq!(source["capabilities"], json!(["chat", "realtime"]));
        assert_eq!(source["gatewayCapabilities"], json!(["chat"]));
        assert_eq!(source["useCases"], json!(["flows"]));
        assert_eq!(source["providerId"], "voice-provider");
        assert!(source.get("destinationOrigin").is_none());
        assert!(source.get("baseUrl").is_none());
        assert!(source.get("apiKey").is_none());
    }

    // ---- the engines' routes where there is no window: a headless server told OAIY_ENGINES_UI ----
    //
    // These are not gated on the `gui` feature, so `cargo test --no-default-features` runs them
    // against exactly the build that used to answer 503 whatever it was told.

    use std::sync::{Arc, Mutex};

    /// A stand-in for the engines: their control page (`/api/state`, which names the gateway) and
    /// a gateway behind it (discovery, models, chat and one media route) that records what it is asked.
    /// The relay's tunnel tests use it too.
    pub(crate) struct FakeEngines {
        pub(crate) ui: String,
        pub(crate) asked: Arc<Mutex<Vec<(&'static str, Value)>>>,
        server: tokio::task::JoinHandle<()>,
    }

    impl Drop for FakeEngines {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    pub(crate) async fn fake_engines() -> FakeEngines {
        use axum::routing::{get, post};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ui = format!("http://{}", listener.local_addr().unwrap());
        let gateway = format!("{ui}/gw");
        let asked: Arc<Mutex<Vec<(&'static str, Value)>>> = Arc::default();
        let (chat_log, image_log) = (asked.clone(), asked.clone());
        let app = Router::new()
            .route("/api/state", get(move || async move { Json(json!({ "gateway_url": gateway })) }))
            .route(
                "/gw/v1/discovery",
                get(|| async {
                    Json(json!({
                        "endpoints": [
                            { "name": "chat", "path": "/v1/chat/completions", "spec": "openai" },
                            { "name": "images", "path": "/v1/images/generations", "spec": "openai" },
                        ],
                        "models": {
                            "llm": [{ "id": "flash", "default": true, "files_present": true }],
                            "image": [{ "id": "qwen", "default": true, "files_present": true }],
                        },
                        "defaults": { "llm": "flash", "image": "qwen" },
                    }))
                }),
            )
            .route("/gw/v1/models", get(|| async { Json(json!({ "object": "list", "data": [{ "id": "flash", "object": "model" }] })) }))
            .route(
                "/gw/v1/chat/completions",
                post(move |Json(body): Json<Value>| async move {
                    chat_log.lock().unwrap().push(("chat", body));
                    Json(json!({
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": "hello from the engine" }, "finish_reason": "stop" }],
                    }))
                }),
            )
            .route(
                "/gw/v1/images/generations",
                post(move |Json(body): Json<Value>| async move {
                    image_log.lock().unwrap().push(("images", body));
                    Json(json!({ "data": [{ "b64_json": "aGk=" }] }))
                }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        FakeEngines { ui, asked, server }
    }

    /// The AI routes with nothing else around them, told where the engines are (none: nowhere).
    fn engine_routes(engines: Option<&FakeEngines>) -> (Router, crate::secret_file::testing::TempDir) {
        engine_routes_with(engines, &[])
    }

    /// The same, with these AI providers set up (as the providers' own route takes them).
    fn engine_routes_with(engines: Option<&FakeEngines>, providers: &[Value]) -> (Router, crate::secret_file::testing::TempDir) {
        let dir = crate::secret_file::testing::TempDir::new("engine-routes");
        let registry = Arc::new(Mutex::new(crate::services::registry::Registry::empty(dir.0.join("data"), dir.0.join("models"))));
        let store = crate::ai::providers::new_handle();
        for provider in providers {
            store.lock().unwrap().upsert(serde_json::from_value(provider.clone()).unwrap()).unwrap();
        }
        let state = AiState::new(store, registry, crate::ai::codex::absent_for_tests()).with_engines_at(engines.map(|e| e.ui.clone()));
        (router(state), dir)
    }

    async fn ask(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        use tower::ServiceExt as _;
        let mut req = axum::http::Request::builder().method(method).uri(path);
        let body = match body {
            Some(b) => {
                req = req.header("content-type", "application/json");
                axum::body::Body::from(b.to_string())
            }
            None => axum::body::Body::empty(),
        };
        let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 24).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn chat_through_the_engine_provider_reaches_the_engines_and_answers_with_the_chosen_model() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        let request = json!({ "model": "a-model-nobody-chose", "messages": [{ "role": "user", "content": "hi" }] });
        let (status, answer) = ask(&app, "POST", "/api/ai/providers/oaiy-engine/v1/chat/completions", Some(request)).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(answer["choices"][0]["message"]["content"], "hello from the engine");

        let asked = engines.asked.lock().unwrap();
        assert_eq!(asked.len(), 1, "one call reached the engines' gateway");
        assert_eq!(asked[0].1["model"], "flash", "the model chosen in Engines, not the one the caller named");
        assert_eq!(asked[0].1["messages"][0]["content"], "hi");
    }

    #[tokio::test]
    async fn the_engine_provider_lists_the_engines_models() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        let (status, models) = ask(&app, "GET", "/api/ai/providers/oaiy-engine/v1/models", None).await;
        assert_eq!(status, StatusCode::OK, "{models}");
        assert_eq!(models["data"][0]["id"], "flash");
    }

    #[tokio::test]
    async fn a_chat_that_names_no_provider_is_answered_by_the_engine_when_none_is_set_up() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        // As a flow's chat node sends it: no provider, and a model its author named for another server.
        let request = json!({ "model": "a-model-of-another-server", "messages": [{ "role": "user", "content": "hi" }], "stream": false });
        let (status, answer) = ask(&app, "POST", "/api/ai/v1/chat/completions", Some(request)).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(answer["choices"][0]["message"]["content"], "hello from the engine");
        {
            let asked = engines.asked.lock().unwrap();
            assert_eq!(asked.len(), 1, "one call reached the engines' gateway");
            assert_eq!(asked[0].1["model"], "flash", "the model chosen in Engines, not the one the node named");
            assert_eq!(asked[0].1["messages"][0]["content"], "hi");
        }
        // And what such a chat can run is the engine's.
        let (status, models) = ask(&app, "GET", "/api/ai/v1/models", None).await;
        assert_eq!(status, StatusCode::OK, "{models}");
        assert_eq!(models["data"][0]["id"], "flash");
    }

    #[tokio::test]
    async fn a_provider_that_is_switched_on_still_answers_and_one_switched_off_is_passed_over_for_the_engine() {
        let engines = fake_engines().await;
        // A server of the person's own, OpenAI-compatible, on this computer.
        let theirs = fake_engines().await;
        let provider = |enabled: bool| {
            json!({ "id": "their-server", "name": "Their server", "protocol": "openai", "baseUrl": format!("{}/gw", theirs.ui), "model": "theirs", "enabled": enabled, "allowLocal": true })
        };
        let request = || json!({ "messages": [{ "role": "user", "content": "hi" }] });

        // Switched on: it is the one asked, for its own model, and the engine is left alone.
        let (app, _dir) = engine_routes_with(Some(&engines), &[provider(true)]);
        let (status, answer) = ask(&app, "POST", "/api/ai/v1/chat/completions", Some(request())).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(theirs.asked.lock().unwrap().len(), 1);
        assert_eq!(theirs.asked.lock().unwrap()[0].1["model"], "theirs");
        assert!(engines.asked.lock().unwrap().is_empty(), "the engine was not asked");

        // Switched off: the engine answers, with its own model.
        let (app, _dir) = engine_routes_with(Some(&engines), &[provider(false)]);
        let (status, answer) = ask(&app, "POST", "/api/ai/v1/chat/completions", Some(request())).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(engines.asked.lock().unwrap().len(), 1);
        assert_eq!(engines.asked.lock().unwrap()[0].1["model"], "flash");
        assert_eq!(theirs.asked.lock().unwrap().len(), 1, "nothing more went to the one switched off");
        // Named outright it is refused as switched off, not swapped for the engine.
        let (status, refused) = ask(&app, "POST", "/api/ai/providers/their-server/v1/chat/completions", Some(request())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        assert_eq!(engines.asked.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn with_no_provider_and_no_engines_a_chat_that_names_none_is_told_so() {
        let (app, _dir) = engine_routes(None);
        let request = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        let (status, refused) = ask(&app, "POST", "/api/ai/v1/chat/completions", Some(request)).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("no_provider")), "{refused}");
        let why = refused["error"]["message"].as_str().unwrap_or_default();
        assert!(why.contains("No AI chat provider is switched on") && why.contains("engine"), "{why}");
        // The list is still an empty one, not an error: the endpoint is there, with nothing to run yet.
        let (status, models) = ask(&app, "GET", "/api/ai/v1/models", None).await;
        assert_eq!((status, models["data"].as_array().map(Vec::len)), (StatusCode::OK, Some(0)), "{models}");
    }

    #[tokio::test]
    async fn the_engines_models_are_listed_as_flow_services_when_they_run() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        let (status, listed) = ask(&app, "GET", "/api/ai/engine/services", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["running"], true, "{listed}");
        let ids: Vec<&str> = listed["services"].as_array().unwrap().iter().map(|s| s["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["engine:llm:flash", "engine:image:qwen"]);
    }

    #[tokio::test]
    async fn a_media_call_is_forwarded_to_the_engines_gateway_and_a_chat_call_is_not() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        let (status, made) = ask(&app, "POST", "/api/ai/engine/gateway/v1/images/generations", Some(json!({ "prompt": "a cat" }))).await;
        assert_eq!(status, StatusCode::OK, "{made}");
        assert_eq!(made["data"][0]["b64_json"], "aGk=");
        assert_eq!(engines.asked.lock().unwrap()[0], ("images", json!({ "prompt": "a cat" })));

        // The language model is reached as the `oaiy-engine` provider, never through this route.
        let (status, refused) = ask(&app, "POST", "/api/ai/engine/gateway/v1/chat/completions", Some(json!({ "messages": [] }))).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("not_forwarded")), "{refused}");
        assert_eq!(engines.asked.lock().unwrap().len(), 1, "the chat call went nowhere");
    }

    #[tokio::test]
    async fn the_engine_is_one_of_the_sources_a_flow_can_pick() {
        let engines = fake_engines().await;
        let (app, _dir) = engine_routes(Some(&engines));
        let (status, sources) = ask(&app, "GET", "/api/ai/sources", None).await;
        assert_eq!(status, StatusCode::OK);
        let engine = sources["sources"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["providerId"] == ENGINE_PROVIDER_ID)
            .unwrap_or_else(|| panic!("the engine is not listed: {sources}"));
        assert_eq!(engine["name"], "OAIY engine (flash)");
        assert_eq!(engine["status"], "running");
        assert_eq!(engine["url"], format!("{}/gw/v1", engines.ui));
    }

    #[tokio::test]
    async fn with_no_engines_running_every_engine_route_says_so() {
        let (app, _dir) = engine_routes(None);
        let request = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        let (status, refused) = ask(&app, "POST", "/api/ai/providers/oaiy-engine/v1/chat/completions", Some(request)).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, Some("engine_unavailable")), "{refused}");
        let (status, refused) = ask(&app, "GET", "/api/ai/providers/oaiy-engine/v1/models", None).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, Some("engine_unavailable")), "{refused}");
        let (status, refused) = ask(&app, "POST", "/api/ai/engine/gateway/v1/images/generations", Some(json!({}))).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, Some("engine_unavailable")), "{refused}");

        let (_, listed) = ask(&app, "GET", "/api/ai/engine/services", None).await;
        assert_eq!(listed["running"], false, "{listed}");
        let (_, sources) = ask(&app, "GET", "/api/ai/sources", None).await;
        assert!(sources["sources"].as_array().unwrap().iter().all(|s| s["providerId"] != ENGINE_PROVIDER_ID), "{sources}");
    }

    /// The seam the tests above use is not what production goes through. On a headless server
    /// `oaiy-server` records `OAIY_ENGINES_UI` with `http::set_engines_ui`, and the window
    /// records its own engines the same way: the gateway asks that, and nothing else.
    #[test]
    fn by_default_the_gateway_asks_where_http_recorded_the_engines() {
        let dir = crate::secret_file::testing::TempDir::new("engines-recorded");
        let state = AiState::new(
            crate::ai::providers::new_handle(),
            Arc::new(Mutex::new(crate::services::registry::Registry::empty(dir.0.join("data"), dir.0.join("models")))),
            crate::ai::codex::absent_for_tests(),
        );
        crate::http::set_engines_ui("http://127.0.0.1:9");
        let recorded = state.engines_ui();
        crate::http::clear_engines_ui();
        assert_eq!(recorded.as_deref(), Some("http://127.0.0.1:9"));
    }
}
