//! The AI proxy: forward an OpenAI-shaped chat/model request to a configured
//! provider, injecting the stored credential SERVER-SIDE (the browser never sees
//! the key). Adapted from the FormLogic reference gateway, trimmed to `openai`
//! and `anthropic`. Anthropic requests/responses are translated to/from the
//! OpenAI chat shape so every consumer sees one dialect.
//!
//! Credentials only ever travel in request HEADERS (never a URL or body). All
//! outbound URLs pass [`crate::ai::egress::validate`] first, and the client has
//! redirects disabled.

use super::egress;
use super::providers::{AiProvider, Protocol};
use futures_util::StreamExt;
use serde_json::{json, Value};

/// Anthropic API version pin (matches the FormLogic reference).
const ANTHROPIC_VERSION: &str = "2023-06-01";
/// What an engine of OAIY's is told by whoever has another model to go to, or counts the time: a chat that finds the GPU
/// taken by a picture or a video is to be turned down as `busy` at once. Without it an engine keeps the chat waiting for
/// fifteen minutes, as an older one does all the same.
pub(crate) const NO_WAIT: (&str, &str) = ("x-oaiy-wait", "0");
/// Cap on a buffered (non-streaming) upstream response.
pub const MAX_RESPONSE_BYTES: u64 = 32 * 1024 * 1024;
/// Anthropic requires max_tokens; default when the OpenAI request omits it. (This
/// is a protocol constant, not a model id — safe to hardcode.) Claude's current
/// models think before they answer and that counts towards it: with 1,024 an
/// answer could be cut off, or never begin.
const ANTHROPIC_DEFAULT_MAX_TOKENS: u64 = 16_000;

/// Closed error taxonomy for the gateway. Mapped to `{error:{code,message}}` by
/// the route layer.
#[derive(Debug)]
pub enum GatewayError {
    /// No provider is configured / the named one can't serve the capability.
    NoProvider(String),
    /// The request or provider config is invalid (bad URL, missing key, …).
    BadRequest(String),
    /// The upstream provider failed or returned something unusable.
    Upstream(String),
}

impl GatewayError {
    pub fn code(&self) -> &'static str {
        match self {
            GatewayError::NoProvider(_) => "no_provider",
            GatewayError::BadRequest(_) => "invalid_request",
            GatewayError::Upstream(_) => "upstream_error",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            GatewayError::NoProvider(m) | GatewayError::BadRequest(m) | GatewayError::Upstream(m) => m,
        }
    }
}

/// The path appended to a provider's base URL for a chat call.
fn chat_path(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::OpenAi => "/v1/chat/completions",
        Protocol::Anthropic => "/v1/messages",
    }
}

/// Only OpenAI-dialect providers can stream — bytes pass through unaltered.
/// Anthropic uses a different SSE event schema that would need per-chunk
/// translation, so it is refused (the handler falls back to a non-stream error).
pub fn streamable(provider: &AiProvider) -> bool {
    matches!(provider.protocol, Protocol::OpenAi)
}

/// Inject auth into a request builder, server-side, per protocol. A keyless
/// provider (e.g. a local model server) gets no auth header.
pub(super) fn apply_auth(
    rb: reqwest::RequestBuilder,
    provider: &AiProvider,
    key: Option<&str>,
) -> reqwest::RequestBuilder {
    match (provider.protocol, key) {
        (Protocol::OpenAi, Some(k)) => rb.header(reqwest::header::AUTHORIZATION, format!("Bearer {k}")),
        (Protocol::Anthropic, Some(k)) => rb
            .header("x-api-key", k)
            .header("anthropic-version", ANTHROPIC_VERSION),
        (_, None) => rb, // local / keyless
    }
}

/// Attach a JSON body without reqwest's `json` feature (OAIY builds reqwest
/// without it — see lib.rs). Serializes with serde_json and sets Content-Type.
pub(super) fn with_json_body(rb: reqwest::RequestBuilder, value: &Value) -> Result<reqwest::RequestBuilder, GatewayError> {
    let bytes = serde_json::to_vec(value).map_err(|e| GatewayError::BadRequest(format!("invalid request body: {e}")))?;
    Ok(rb.header(reqwest::header::CONTENT_TYPE, "application/json").body(bytes))
}

/// Read an upstream response body with a hard size cap.
async fn read_capped(resp: reqwest::Response) -> Result<Vec<u8>, GatewayError> {
    read_capped_with_limit(resp, MAX_RESPONSE_BYTES).await
}

pub(crate) async fn read_capped_with_limit(resp: reqwest::Response, limit: u64) -> Result<Vec<u8>, GatewayError> {
    let mut stream = resp.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| GatewayError::Upstream(format!("read failed: {e}")))?;
        if out.len() as u64 + chunk.len() as u64 > limit {
            return Err(GatewayError::Upstream("upstream response exceeded the size cap".into()));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// The client for `provider`: OAIY's own engine's waits while it loads its model (see `egress::engine_client`),
/// every other provider's the usual limits.
fn client_for(provider: &AiProvider, streaming: bool, direct: bool, target: &egress::Target) -> Result<reqwest::Client, GatewayError> {
    if provider.id == super::routes::ENGINE_PROVIDER_ID {
        egress::engine_client(streaming, target)
    } else {
        egress::provider_client(streaming, direct || provider.allow_local, target)
    }
    .map_err(GatewayError::Upstream)
}

/// Non-streaming chat. Returns an OpenAI `chat.completion` JSON regardless of the
/// provider's protocol.
pub async fn chat(provider: &AiProvider, body: Value) -> Result<Value, GatewayError> {
    chat_buffered(provider, body, MAX_RESPONSE_BYTES, false, false).await
}

/// The same credential/egress/translation path with a smaller buffered body cap.
/// Its caller owns the deadline and can cancel by dropping this async future.
pub(super) async fn chat_bounded(provider: &AiProvider, body: Value, max_response_bytes: u64, direct: bool) -> Result<Value, GatewayError> {
    chat_buffered(provider, body, max_response_bytes, direct, true).await
}

async fn chat_buffered(provider: &AiProvider, body: Value, max_response_bytes: u64, direct: bool, text_only: bool) -> Result<Value, GatewayError> {
    chat_told(provider, body, max_response_bytes, direct, text_only, false).await.map(|told| told.answer).map_err(ChatFailure::into_gateway)
}

/// What a buffered chat came to, with what its provider itself said of it: the translation of an Anthropic answer
/// writes a count that was not given as 0, which a caller that pays by the token must not read as "nothing".
#[derive(Debug)]
pub(crate) struct Told {
    /// The answer as an OpenAI `chat.completion`.
    pub answer: Value,
    /// The tokens the provider counted (in, out), when it gave both.
    pub usage: Option<(u64, u64)>,
}

/// How a buffered chat came to nothing, for a caller that pays for it: whether the provider can have done the work.
#[derive(Debug)]
pub(crate) enum ChatFailure {
    /// It never left this computer: nothing was asked, so nothing is owed.
    NotSent(GatewayError),
    /// The provider answered with an error (`status`, and what it said). `busy` is an engine of OAIY's saying that something
    /// else has it for now: asked later, it answers.
    Refused { status: u16, detail: String, busy: bool },
    /// It was sent, and what came of it is not known (the connection broke, or the answer made no sense).
    Unknown(String),
}

impl ChatFailure {
    /// The same failure as every other caller of the gateway has always been told it.
    fn into_gateway(self) -> GatewayError {
        match self {
            ChatFailure::NotSent(e) => e,
            ChatFailure::Refused { detail, .. } => GatewayError::Upstream(detail),
            ChatFailure::Unknown(m) => GatewayError::Upstream(m),
        }
    }
}

/// A request that failed on its way.
pub(crate) fn unsent(e: reqwest::Error) -> ChatFailure {
    let said = format!("request failed: {e}");
    // (no connection was made, so no request was)
    if e.is_connect() || e.is_builder() { ChatFailure::NotSent(GatewayError::Upstream(said)) } else { ChatFailure::Unknown(said) }
}

/// The tokens an answer says it used (in, out), before any translation; `None` unless it gives both.
fn told_usage(protocol: Protocol, value: &Value) -> Option<(u64, u64)> {
    let count = |name: &str| value.pointer(&format!("/usage/{name}")).and_then(Value::as_u64);
    match protocol {
        // (a total larger than its two parts holds what one provider leaves out of the second: the thinking)
        Protocol::OpenAi => {
            let (input, output) = (count("prompt_tokens")?, count("completion_tokens")?);
            Some((input, output.max(count("total_tokens").unwrap_or(0).saturating_sub(input))))
        }
        // (what was read from or written to its cache is input too, counted apart)
        Protocol::Anthropic => {
            let cached = count("cache_read_input_tokens").unwrap_or(0).saturating_add(count("cache_creation_input_tokens").unwrap_or(0));
            Some((count("input_tokens")?.saturating_add(cached), count("output_tokens")?))
        }
    }
}

/// [`chat_buffered`], saying what the provider counted and how a failure stands. Dropping the future drops the request:
/// with `patient`, that is how its caller ends one that takes too long, and the usual two minutes do not. The caller counts
/// the model's time then, and an engine is not to spend it waiting for the GPU ([`NO_WAIT`]).
pub(crate) async fn chat_told(
    provider: &AiProvider,
    mut body: Value,
    max_response_bytes: u64,
    direct: bool,
    text_only: bool,
    patient: bool,
) -> Result<Told, ChatFailure> {
    ensure_model(provider, &mut body).map_err(ChatFailure::NotSent)?;
    if let Some(obj) = body.as_object_mut() {
        obj.remove("provider"); // non-OpenAI routing hint — never forward it
        obj.remove("stream"); // this path is buffered
    }

    let key = provider.api_key.clone();
    let target = egress::target(&provider.base_url, chat_path(provider.protocol), provider.allow_local).await
        .map_err(|e| ChatFailure::NotSent(GatewayError::BadRequest(e)))?;
    let out_body = match provider.protocol {
        Protocol::OpenAi => body,
        Protocol::Anthropic => openai_chat_to_anthropic(&body),
    };

    let client = match patient {
        true => egress::patient_client(direct || provider.allow_local, &target).map_err(GatewayError::Upstream),
        false => client_for(provider, false, direct, &target),
    };
    let client = client.map_err(ChatFailure::NotSent)?;
    let rb = apply_auth(with_json_body(client.post(target.url.clone()), &out_body).map_err(ChatFailure::NotSent)?, provider, key.as_deref());
    let rb = if patient && provider.id == super::routes::ENGINE_PROVIDER_ID { rb.header(NO_WAIT.0, NO_WAIT.1) } else { rb };
    read_told(rb.send().await.map_err(unsent)?, provider.protocol, max_response_bytes, text_only).await
}

/// Whether an error an engine of OAIY's answered with is that it is taken for now.
pub(super) fn says_busy(said: &Value) -> bool {
    said.pointer("/error/code").and_then(Value::as_str) == Some("busy")
}

/// The whole of a buffered chat's answer, as [`chat_told`] gives it back.
pub(crate) async fn read_told(resp: reqwest::Response, protocol: Protocol, max_response_bytes: u64, text_only: bool) -> Result<Told, ChatFailure> {
    let status = resp.status();
    // (an error's own body is only its words: one that cannot be read is still that error)
    let unread = |said: String| match status.is_success() {
        true => ChatFailure::Unknown(said),
        false => ChatFailure::Refused { status: status.as_u16(), detail: said, busy: false },
    };
    let bytes = read_capped_with_limit(resp, max_response_bytes).await.map_err(|e| unread(e.message().to_string()))?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|e| unread(format!("non-JSON upstream ({status}): {e}")))?;
    if !status.is_success() {
        let detail = value
            .get("error")
            .map(|e| e.to_string())
            .unwrap_or_else(|| status.to_string());
        return Err(ChatFailure::Refused { status: status.as_u16(), detail: format!("upstream {status}: {detail}"), busy: says_busy(&value) });
    }
    let usage = told_usage(protocol, &value);
    let answer = match protocol {
        Protocol::OpenAi => value,
        Protocol::Anthropic => {
            // Ordinary chat preserves the existing normalization contract.
            // Scoped text completion must not flatten tool/thinking/refusal
            // blocks or synthesize "stop" from a missing/unknown stop reason.
            if text_only { validate_text_only_anthropic(&value).map_err(|e| ChatFailure::Unknown(e.message().to_string()))?; }
            anthropic_response_to_openai(&value)
        }
    };
    Ok(Told { answer, usage })
}

fn validate_text_only_anthropic(value: &Value) -> Result<(), GatewayError> {
    if value.get("role").and_then(Value::as_str) != Some("assistant")
        || !matches!(value.get("stop_reason").and_then(Value::as_str), Some("end_turn" | "stop_sequence"))
        || !value.get("content").and_then(Value::as_array).is_some_and(|content|
            !content.is_empty() && content.iter().all(|block|
                block.get("type").and_then(Value::as_str) == Some("text")
                && block.get("text").is_some_and(Value::is_string))) {
        return Err(GatewayError::Upstream("upstream did not return a complete text-only assistant response".into()));
    }
    Ok(())
}

/// Streaming chat — OpenAI dialect only. Returns the raw upstream `Response` so
/// the handler can pipe `bytes_stream()` straight through as `text/event-stream`.
/// A non-2xx upstream is buffered (capped) and surfaced as an error so an error
/// page never masquerades as an event stream.
pub async fn chat_stream(provider: &AiProvider, mut body: Value) -> Result<reqwest::Response, GatewayError> {
    ensure_model(provider, &mut body)?;
    if let Some(obj) = body.as_object_mut() {
        obj.remove("provider");
        obj.insert("stream".into(), Value::Bool(true));
    }
    let key = provider.api_key.clone();
    let target = egress::target(&provider.base_url, "/v1/chat/completions", provider.allow_local)
        .await
        .map_err(GatewayError::BadRequest)?;
    let client = client_for(provider, true, false, &target)?;
    let rb = apply_auth(with_json_body(client.post(target.url.clone()), &body)?, provider, key.as_deref());
    let resp = rb
        .send()
        .await
        .map_err(|e| GatewayError::Upstream(format!("request failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        let bytes = read_capped(resp).await.unwrap_or_default();
        let detail: String = String::from_utf8_lossy(&bytes).chars().take(500).collect();
        return Err(GatewayError::Upstream(format!("upstream {status}: {detail}")));
    }
    Ok(resp)
}

/// Models list: the provider's own, `GET base/v1/models`. Of a server that speaks Anthropic's protocol and has no such
/// list, the one model it was set up with.
pub async fn models(provider: &AiProvider) -> Result<Value, GatewayError> {
    models_told(provider).await.map_err(ChatFailure::into_gateway)
}

/// [`models`], saying how a failure stands.
pub(crate) async fn models_told(provider: &AiProvider) -> Result<Value, ChatFailure> {
    let anthropic = provider.protocol == Protocol::Anthropic;
    let listed = |models: &[Value]| json!({ "object": "list", "data": models });
    let own = || listed(&provider.model.iter().map(|m| json!({ "id": m, "object": "model" })).collect::<Vec<_>>());
    let key = provider.api_key.clone();
    if anthropic && key.is_none() {
        return Ok(own());
    }
    let mut target = egress::target(&provider.base_url, "/v1/models", provider.allow_local)
        .await
        .map_err(|e| ChatFailure::NotSent(GatewayError::BadRequest(e)))?;
    if anthropic {
        // (it gives twenty at a time unless asked for more)
        target.url.set_query(Some("limit=1000"));
    }
    let client = client_for(provider, false, provider.allow_local, &target).map_err(ChatFailure::NotSent)?;
    let rb = apply_auth(client.get(target.url.clone()), provider, key.as_deref());
    let resp = rb.send().await.map_err(unsent)?;
    let status = resp.status();
    if anthropic && matches!(status.as_u16(), 404 | 405) {
        return Ok(own());
    }
    let bytes = read_capped(resp).await.map_err(|e| ChatFailure::Unknown(e.message().to_string()))?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|e| ChatFailure::Unknown(format!("non-JSON upstream ({status}): {e}")))?;
    if !status.is_success() {
        return Err(ChatFailure::Refused { status: status.as_u16(), detail: format!("upstream {status}"), busy: false });
    }
    if anthropic {
        // (as every other provider's list is written, without what each of its models can do)
        let models = value.get("data").and_then(Value::as_array).into_iter().flatten();
        return Ok(listed(&models.filter_map(|m| m.get("id")?.as_str()).map(|id| json!({ "id": id, "object": "model" })).collect::<Vec<_>>()));
    }
    Ok(value)
}

/// Test = a real, cheap AUTHENTICATED round trip. `Ok` ⇒ reachable and, if a key
/// is set, authorized. OpenAI uses `GET /v1/models`; Anthropic's protocol is also spoken
/// by servers with no such list, so it does a minimal `POST /v1/messages` — a bad key or
/// unreachable host is caught at Test time, not on the first real chat.
pub async fn test(provider: &AiProvider) -> Result<(), GatewayError> {
    match provider.protocol {
        Protocol::OpenAi => models(provider).await.map(|_| ()),
        Protocol::Anthropic => anthropic_probe(provider).await,
    }
}

/// A minimal authenticated Anthropic call for the reachability/auth probe.
async fn anthropic_probe(provider: &AiProvider) -> Result<(), GatewayError> {
    let key = provider.api_key.clone();
    let target = egress::target(&provider.base_url, "/v1/messages", provider.allow_local)
        .await
        .map_err(GatewayError::BadRequest)?;
    let model = provider
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| {
            GatewayError::BadRequest("set a default model for this Anthropic provider before testing".into())
        })?;
    let body = json!({
        "model": model,
        "max_tokens": 1,
        "messages": [{ "role": "user", "content": "ping" }],
    });
    let client = client_for(provider, false, provider.allow_local, &target)?;
    let rb = apply_auth(with_json_body(client.post(target.url.clone()), &body)?, provider, key.as_deref());
    let resp = rb
        .send()
        .await
        .map_err(|e| GatewayError::Upstream(format!("request failed: {e}")))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(());
    }
    let bytes = read_capped(resp).await.unwrap_or_default();
    let detail: String = String::from_utf8_lossy(&bytes).chars().take(300).collect();
    Err(GatewayError::Upstream(format!("upstream {status}: {detail}")))
}

/// Ensure the request carries a model: the caller's takes precedence, else the
/// provider's configured default. There is NO hardcoded fallback — model ids
/// change too often to bake one in — so if neither is set this is a clear,
/// actionable error rather than a silently-stale guess.
fn ensure_model(provider: &AiProvider, body: &mut Value) -> Result<(), GatewayError> {
    if body.get("model").and_then(Value::as_str).is_some_and(|m| !m.is_empty()) {
        return Ok(());
    }
    match provider.model.as_deref().filter(|m| !m.is_empty()) {
        Some(m) => {
            if let Some(obj) = body.as_object_mut() {
                obj.insert("model".into(), Value::String(m.to_string()));
            }
            Ok(())
        }
        None => Err(GatewayError::BadRequest(
            "no model specified — set a default model for this provider or include a \"model\" in the request".into(),
        )),
    }
}

/// OpenAI message `content` may be a plain string OR an array of content parts
/// (`[{ "type":"text", "text":"…" }]` — the SDK-emitted form). Flatten to text so
/// the Anthropic proxy (which sends a string body) never silently drops the
/// message. A `null` content (an assistant tool-call turn) flattens to empty.
fn message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// The pictures among a message's parts, in Anthropic's words. They were left out without a word, and the model answered
/// about a picture it had not seen.
fn pictures_in(content: Option<&Value>) -> Vec<Value> {
    let urls = content.and_then(Value::as_array).into_iter().flatten().filter_map(|p| p.pointer("/image_url/url").and_then(Value::as_str));
    urls.map(|url| match url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")) {
        Some((kind, data)) => json!({ "type": "image", "source": { "type": "base64", "media_type": kind, "data": data } }),
        None => json!({ "type": "image", "source": { "type": "url", "url": url } }),
    }).collect()
}

/// Whether a model takes `temperature` and `top_p`. Claude has not from 4.7 on:
/// Anthropic answers 400 to one that is not the default, and its newest models
/// to any, so a client that always sends one (a flow's AI step did) could not
/// use them. Told by the versions that do take them, so that a model released
/// after this is asked as its line is today; a name that is not Claude's is left
/// alone.
fn takes_sampling(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let Some((_, name)) = model.split_once("claude-") else { return true };
    let mut parts = name.split(['-', '.']);
    // A version has one or two digits: `claude-opus-4-20250514` is 4, of that date.
    let version = |part: Option<&str>| part.filter(|p| p.len() <= 2).and_then(|p| p.parse::<u32>().ok());
    let first = parts.next();
    // `claude-3-5-sonnet-…` and `claude-2.1` have the version first, `claude-opus-4-6` its family.
    if first == Some("instant") || version(first).is_some() {
        return true;
    }
    match version(parts.next()) {
        Some(4) => version(parts.next()).is_none_or(|minor| minor < 7),
        Some(major) => major < 4,
        None => false,
    }
}

/// OpenAI chat-completions body → Anthropic `/v1/messages` body.
fn openai_chat_to_anthropic(body: &Value) -> Value {
    // The model is guaranteed present by ensure_model() before this runs; empty
    // only in a direct unit call (Anthropic would then reject it, as it should).
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    let max = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(ANTHROPIC_DEFAULT_MAX_TOKENS);
    let mut system = String::new();
    let mut messages = Vec::new();
    if let Some(arr) = body.get("messages").and_then(Value::as_array) {
        for m in arr {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = message_text(m.get("content"));
            if role == "system" {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&content);
            } else {
                // Anthropic accepts only user/assistant roles.
                let role = if role == "assistant" { "assistant" } else { "user" };
                let pictures = pictures_in(m.get("content"));
                let content = match pictures.is_empty() {
                    true => json!(content),
                    // (its models read a picture best before what is asked about it)
                    false => pictures.into_iter().chain((!content.is_empty()).then(|| json!({ "type": "text", "text": content }))).collect(),
                };
                messages.push(json!({ "role": role, "content": content }));
            }
        }
    }
    let mut out = json!({ "model": model, "max_tokens": max, "messages": messages });
    if !system.is_empty() {
        out["system"] = Value::String(system);
    }
    if takes_sampling(model) {
        for field in ["temperature", "top_p"] {
            if let Some(value) = body.get(field) {
                out[field] = value.clone();
            }
        }
    }
    match body.get("stop") {
        Some(Value::String(s)) => out["stop_sequences"] = json!([s]),
        Some(Value::Array(a)) => out["stop_sequences"] = Value::Array(a.clone()),
        _ => {}
    }
    out
}

/// Anthropic `/v1/messages` response → OpenAI `chat.completion`.
fn anthropic_response_to_openai(resp: &Value) -> Value {
    let text = resp
        .get("content")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<String>()
        })
        .unwrap_or_default();
    let finish = match resp.get("stop_reason").and_then(Value::as_str) {
        Some("max_tokens") => "length",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        _ => "stop", // end_turn / stop_sequence / null
    };
    let input_tokens = resp.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = resp.pointer("/usage/output_tokens").and_then(Value::as_u64).unwrap_or(0);
    // `created` is a required field on the OpenAI chat.completion object (strict
    // SDK consumers reject its absence); the OpenAI passthrough path carries the
    // upstream's, so synthesize one here for parity. Saturating add so hostile
    // upstream token counts can't overflow.
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut out = json!({
        "object": "chat.completion",
        "created": created,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens.saturating_add(output_tokens),
        },
    });
    if let Some(id) = resp.get("id") {
        out["id"] = id.clone();
    }
    if let Some(m) = resp.get("model") {
        out["model"] = m.clone();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::providers::AiProvider;

    fn anthropic_provider() -> AiProvider {
        AiProvider {
            id: "claude".into(),
            name: "Claude".into(),
            category: None,
            protocol: Protocol::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: Some("example-model".into()),
            capabilities: vec![],
            enabled: true,
            allow_local: false,
            api_key: Some("sk-ant".into()),
        }
    }

    /// The Agent on an AI provider, against a real local one: a streamed request with tools, relayed as the Agent's
    /// is (`chat_stream`), to the Ollama on this computer (`OAIY_OLLAMA_MODEL`, default llama3.1:8b). It must stream a
    /// tool call back. Run with `--ignored --nocapture` where Ollama is serving.
    #[tokio::test]
    #[ignore = "needs Ollama serving on localhost:11434"]
    async fn a_streamed_tool_call_is_relayed_from_a_local_openai_compatible_server() {
        let model = std::env::var("OAIY_OLLAMA_MODEL").unwrap_or_else(|_| "llama3.1:8b".into());
        let ollama = AiProvider {
            id: "ollama".into(),
            name: "Ollama".into(),
            category: None,
            protocol: Protocol::OpenAi,
            base_url: "http://localhost:11434/v1".into(),
            model: Some(model.clone()),
            capabilities: vec![],
            enabled: true,
            allow_local: true,
            api_key: None,
        };
        let body = json!({
            "model": model,
            "messages": [{ "role": "user", "content": "What is the weather in Paris right now? Use the tool." }],
            "tools": [{ "type": "function", "function": { "name": "get_weather", "description": "The current weather in a city.",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }],
        });
        let resp = chat_stream(&ollama, body).await.expect("Ollama answers");
        let text = resp.text().await.unwrap();
        eprintln!("{}", text.lines().filter(|l| l.contains("tool_calls")).take(3).collect::<Vec<_>>().join("
"));
        assert!(text.contains("data:"), "an event stream: {text:.300}");
        assert!(text.contains("\"tool_calls\"") && text.contains("get_weather"), "a tool call came back: {text:.600}");
    }

    /// The Agent's thinking fields reach the provider as it sent them, through both of the gateway's paths (buffered and
    /// streamed): OAIY Desktop hands an OpenAI-protocol request on as it is, its routing hint aside. (The Agent sends
    /// them by what the desktop's list says of the provider: app/src/desktop/agentModel.ts providerThinksAs.)
    #[tokio::test]
    async fn the_agents_thinking_fields_reach_the_provider_unchanged() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let kept = seen.clone();
        // A provider on this computer: it keeps each request's body, and answers the buffered one with a reply and the
        // streamed one with an event stream.
        std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut stream = stream.unwrap();
                let (mut buf, mut chunk) = (Vec::new(), [0u8; 4096]);
                let (head_end, length) = loop {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..at]).to_lowercase();
                        let length = head.lines().find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                        break (at + 4, length);
                    }
                };
                while buf.len() < head_end + length {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let body: Value = serde_json::from_slice(&buf[head_end..head_end + length]).unwrap();
                let streamed = body.get("stream") == Some(&Value::Bool(true));
                kept.lock().unwrap().push(body);
                let answer = if streamed {
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n".to_string()
                } else {
                    let json = r#"{"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
                    format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{json}", json.len())
                };
                stream.write_all(answer.as_bytes()).unwrap();
            }
        });
        let local = AiProvider {
            id: "lan-box".into(),
            name: "LAN box".into(),
            category: None,
            protocol: Protocol::OpenAi,
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model: Some("some-model".into()),
            capabilities: vec![],
            enabled: true,
            allow_local: true,
            api_key: None,
        };
        let fields = json!({ "reasoning_effort": 25, "thinking": { "type": "enabled", "budget_tokens": 2048 }, "chat_template_kwargs": { "enable_thinking": false } });
        let mut body = json!({ "model": "some-model", "messages": [{ "role": "user", "content": "hi" }], "provider": "lan-box" });
        for (k, v) in fields.as_object().unwrap() {
            body[k] = v.clone();
        }
        chat(&local, body.clone()).await.expect("the buffered request is answered");
        let resp = chat_stream(&local, body).await.expect("the streamed request is answered");
        let _ = resp.text().await;
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2, "both requests reached the provider");
        for sent in seen.iter() {
            for (k, v) in fields.as_object().unwrap() {
                assert_eq!(sent.get(k), Some(v), "{k} reached the provider as the Agent sent it: {sent}");
            }
            assert!(sent.get("provider").is_none(), "the routing hint is not handed on: {sent}");
        }
    }

    #[test]
    fn anthropic_is_not_streamable_but_openai_is() {
        assert!(!streamable(&anthropic_provider()));
        let mut p = anthropic_provider();
        p.protocol = Protocol::OpenAi;
        assert!(streamable(&p));
    }

    #[test]
    fn openai_to_anthropic_pulls_system_out_and_defaults_max_tokens() {
        let body = json!({
            "model": "example-model",
            "messages": [
                { "role": "system", "content": "be terse" },
                { "role": "user", "content": "hi" }
            ]
        });
        let a = openai_chat_to_anthropic(&body);
        assert_eq!(a["system"], "be terse");
        assert_eq!(a["max_tokens"], 16_000);
        assert_eq!(a["messages"].as_array().unwrap().len(), 1);
        assert_eq!(a["messages"][0]["role"], "user");
        // The model is passed through as-is (no hardcoded fallback).
        assert_eq!(a["model"], "example-model");
    }

    /// A flow's AI step names a temperature in every request, and Anthropic refuses one outright on Claude 4.7 and
    /// later: no such step could be answered through the gateway.
    #[test]
    fn claude_is_sent_a_temperature_only_where_it_takes_one() {
        let sent = |model: &str| {
            let a = openai_chat_to_anthropic(&json!({ "model": model, "temperature": 0.7, "top_p": 0.9, "messages": [] }));
            (a.get("temperature").is_some(), a.get("top_p").is_some())
        };
        for model in [
            "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5-20251001", "claude-opus-4-20250514", "claude-opus-4-1-20250805",
            "claude-3-5-sonnet-20241022", "claude-2.1", "claude-instant-1.2", "anthropic.claude-opus-4-6-v1:0", "some-other-model", "",
        ] {
            assert_eq!(sent(model), (true, true), "{model:?} takes one");
        }
        for model in [
            "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5",
            "claude-fable-5-2", "claude-mythos-preview", "claude-opus-4-10", "claude-opus-6", "global.anthropic.claude-opus-5-6", "Claude-Opus-5-6",
        ] {
            assert_eq!(sent(model), (false, false), "{model:?} takes none");
        }
    }

    #[test]
    fn ensure_model_uses_request_then_provider_then_errors() {
        let mut p = anthropic_provider();
        // A model on the request wins.
        let mut body = json!({ "model": "req-model", "messages": [] });
        ensure_model(&p, &mut body).unwrap();
        assert_eq!(body["model"], "req-model");
        // Else the provider's configured default fills in.
        let mut body = json!({ "messages": [] });
        ensure_model(&p, &mut body).unwrap();
        assert_eq!(body["model"], "example-model");
        // Neither set → a clear error, NOT a stale hardcoded guess.
        p.model = None;
        let mut body = json!({ "messages": [] });
        let err = ensure_model(&p, &mut body).unwrap_err();
        assert!(matches!(err, GatewayError::BadRequest(_)));
        assert!(err.message().contains("no model"));
    }

    #[test]
    fn anthropic_response_maps_to_openai_chat_shape() {
        let resp = json!({
            "id": "msg_1",
            "model": "example-model",
            "content": [{ "type": "text", "text": "hello" }, { "type": "text", "text": " world" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 5, "output_tokens": 2 }
        });
        let o = anthropic_response_to_openai(&resp);
        assert_eq!(o["object"], "chat.completion");
        assert_eq!(o["choices"][0]["message"]["content"], "hello world");
        assert_eq!(o["choices"][0]["message"]["role"], "assistant");
        assert_eq!(o["choices"][0]["finish_reason"], "stop");
        assert_eq!(o["usage"]["prompt_tokens"], 5);
        assert_eq!(o["usage"]["completion_tokens"], 2);
        assert_eq!(o["usage"]["total_tokens"], 7);
        assert_eq!(o["id"], "msg_1");
    }

    #[test]
    fn max_tokens_stop_reason_maps_to_length() {
        let resp = json!({ "content": [{"text":"x"}], "stop_reason": "max_tokens" });
        assert_eq!(anthropic_response_to_openai(&resp)["choices"][0]["finish_reason"], "length");
        // One the model declined is said to be, not an answer that is empty.
        let refused = json!({ "content": [], "stop_reason": "refusal" });
        assert_eq!(anthropic_response_to_openai(&refused)["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn openai_to_anthropic_flattens_array_form_content() {
        // OpenAI SDKs emit content as an array of parts; it must NOT be dropped.
        let body = json!({
            "messages": [
                { "role": "system", "content": [{ "type": "text", "text": "be terse" }] },
                { "role": "user", "content": [{ "type": "text", "text": "What is " }, { "type": "text", "text": "2+2?" }] }
            ]
        });
        let a = openai_chat_to_anthropic(&body);
        assert_eq!(a["system"], "be terse");
        assert_eq!(a["messages"][0]["content"], "What is 2+2?", "array parts must be flattened, not dropped");
    }

    #[test]
    fn openai_to_anthropic_keeps_the_pictures() {
        let body = json!({ "model": "m", "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "What is it?" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAEC" } },
            { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } },
        ] }] });
        assert_eq!(openai_chat_to_anthropic(&body)["messages"][0]["content"], json!([
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAEC" } },
            { "type": "image", "source": { "type": "url", "url": "https://example.com/a.png" } },
            { "type": "text", "text": "What is it?" },
        ]));
    }

    #[test]
    fn anthropic_response_carries_created_and_saturates_tokens() {
        let resp = json!({
            "content": [{ "text": "x" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": u64::MAX, "output_tokens": 5 }
        });
        let o = anthropic_response_to_openai(&resp);
        assert!(o["created"].as_u64().is_some(), "created is a required chat.completion field");
        assert_eq!(o["usage"]["total_tokens"], u64::MAX, "total_tokens must saturate, not overflow");
    }

    #[tokio::test]
    async fn anthropic_models_are_its_own_list_or_the_one_it_was_set_up_with() {
        use axum::http::{HeaderMap, StatusCode, Uri};
        let ids = |list: &Value| list["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        // Without a key it is not asked: the list is the model it was set up with.
        let mut provider = AiProvider { api_key: None, allow_local: true, ..anthropic_provider() };
        assert_eq!(ids(&models(&provider).await.unwrap()), ["example-model"]);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        provider.base_url = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().route("/v1/models", axum::routing::get(|headers: HeaderMap, uri: Uri| async move {
            let key = headers.get("x-api-key").and_then(|k| k.to_str().ok()).unwrap_or("").to_string();
            let known = headers.contains_key("anthropic-version") && uri.query() == Some("limit=1000");
            match key.as_str() {
                "sk-ant" if known => (StatusCode::OK, axum::Json(json!({ "data": [{ "type": "model", "id": "one", "capabilities": { "batch": {} } }, { "type": "model", "id": "two" }], "has_more": false }))),
                "none" => (StatusCode::NOT_FOUND, axum::Json(json!({}))),
                _ => (StatusCode::UNAUTHORIZED, axum::Json(json!({ "type": "error" }))),
            }
        }));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        provider.api_key = Some("sk-ant".into());
        let list = models(&provider).await.unwrap();
        assert_eq!(ids(&list), ["one", "two"]);
        assert!(!list.to_string().contains("capabilities"));
        // A server that speaks the protocol and has no list, and a key that is not taken.
        provider.api_key = Some("none".into());
        assert_eq!(ids(&models(&provider).await.unwrap()), ["example-model"]);
        provider.api_key = Some("wrong".into());
        assert!(matches!(models_told(&provider).await, Err(ChatFailure::Refused { status: 401, .. })));
    }

    #[test]
    fn scoped_anthropic_text_validation_does_not_change_ordinary_normalization() {
        let valid = json!({"role":"assistant","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn"});
        assert!(validate_text_only_anthropic(&valid).is_ok());
        let mut stopped = valid.clone(); stopped["stop_reason"] = json!("stop_sequence");
        assert!(validate_text_only_anthropic(&stopped).is_ok());
        for reason in [json!("max_tokens"),json!("tool_use"),json!("refusal"),json!("unknown"),Value::Null] {
            let mut result = valid.clone(); result["stop_reason"] = reason;
            assert!(validate_text_only_anthropic(&result).is_err());
        }
        let mut tool = valid.clone(); tool["content"].as_array_mut().unwrap().push(json!({"type":"tool_use","name":"unsafe","input":{}}));
        assert!(validate_text_only_anthropic(&tool).is_err());
        // The ordinary gateway still offers its original normalization.
        assert_eq!(anthropic_response_to_openai(&tool)["choices"][0]["message"]["content"], "hello");
        let mut malformed = valid; malformed["content"][0]["text"] = json!({"nested":"text"});
        assert!(validate_text_only_anthropic(&malformed).is_err());
    }
}
