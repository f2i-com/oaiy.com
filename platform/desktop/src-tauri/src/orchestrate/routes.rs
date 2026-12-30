//! The API. The owner's side is under `/api/ai/orchestration`, behind the guard that keeps OAIY's own routes to OAIY's own
//! windows; letting an app in is held to the dashboard's window besides, so that no page or Agent can do it for them. The
//! app's side is under `/api/orchestration`: open to call, as asking to pair is, and answered only to a session's own token
//! from the place it was given to.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Extension, Json, Router};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};

use super::asks::{Approval, AskBody, From};
use super::decision::{Question, MAX_ASKED};
use super::run::{Commit, Outcome};
use super::routing::{OrderBody, Routing};
use super::work::{OpenBody, MAX_WAIT};
use super::{money, Answer, Core, Refusal, Session};
use crate::ai::AiState;
use crate::auth::principal::{Principal, PrincipalKind};
use crate::bridge::pairing::asking_origin;
use crate::http::OwnWindow;

#[derive(Clone)]
struct Api {
    core: Arc<Core>,
    ai: AiState,
    /// This desktop has a window of its own, where an app is let in.
    window: bool,
}

/// Every route, over what is kept in `data_dir`.
pub fn router(data_dir: &std::path::Path, ai: AiState, window: bool) -> Router {
    router_over(Core::open(data_dir), ai, window)
}

pub(super) fn router_over(core: Arc<Core>, ai: AiState, window: bool) -> Router {
    Router::new()
        // The owner's.
        .route("/api/ai/orchestration", get(overview))
        .route("/api/ai/orchestration/requests", post(ask_for_preview))
        .route("/api/ai/orchestration/requests/:id/approve", post(approve))
        .route("/api/ai/orchestration/requests/:id/deny", post(deny))
        .route("/api/ai/orchestration/sessions/:id", delete(end_session))
        .route("/api/ai/orchestration/prices", post(set_price))
        .route("/api/ai/orchestration/routes", post(set_order))
        .route("/api/ai/orchestration/sessions/:id/routes", post(reroute))
        .route("/api/ai/orchestration/trial", post(trial))
        .route("/api/ai/orchestration/charges/settle", post(settle))
        .route("/api/ai/orchestration/runs/:id", get(owner_run).delete(delete_run))
        // An app's.
        .route("/api/orchestration/requests", post(ask))
        .route("/api/orchestration/requests/:id", get(answer))
        .route("/api/orchestration/session", get(session))
        .route("/api/orchestration/session/end", post(end_own_session))
        .route("/api/orchestration/runs", post(open_run))
        .route("/api/orchestration/runs/:id", get(run))
        .route("/api/orchestration/runs/:id/resume", post(resume_run))
        .route("/api/orchestration/runs/:id/cancel", post(cancel_run))
        .route("/api/orchestration/runs/:id/decisions", post(decide))
        .route("/api/orchestration/runs/:id/decisions/:request", get(decision))
        .route("/api/orchestration/runs/:id/commits", post(commit))
        .route("/api/orchestration/runs/:id/replay", get(replay))
        // The same models for a program that already speaks OpenAI's: `model` names one of the session's agents.
        .route("/api/orchestration/v1/models", get(models))
        .route("/api/orchestration/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(MAX_ASKED))
        .with_state(Api { core, ai, window })
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let mut error = json!({ "code": self.code, "message": self.message });
        if let (Some(into), Some(more)) = (error.as_object_mut(), self.more.as_ref().and_then(Value::as_object)) {
            into.extend(more.clone());
        }
        (self.status, Json(json!({ "error": error }))).into_response()
    }
}

/// `body` as a `T`, or what is wrong with it in the API's own words.
fn read<T: DeserializeOwned>(body: Value) -> Answer<T> {
    serde_json::from_value(body).map_err(|e| Refusal::invalid(e.to_string()))
}

fn done(what: Answer<()>) -> Response {
    match what {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => e.into_response(),
    }
}

fn told(what: Answer<Value>) -> Response {
    match what {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

// ------- the owner's side -------

#[derive(Default, Deserialize)]
#[serde(default)]
struct Looks {
    /// With the models that can be given to an agent.
    choices: bool,
}

async fn overview(State(api): State<Api>, Query(looks): Query<Looks>) -> Response {
    let mut all = api.core.overview(&api.ai);
    // (without being asked for, they come only while a question waits: every page looks here every few seconds)
    if looks.choices || all["requests"].as_array().is_some_and(|r| !r.is_empty()) {
        all["choices"] = json!(api.core.choices(&api.ai).await);
    }
    Json(all).into_response()
}

/// An app in the Agent's preview, which cannot ask for itself: its frame has no address of its own.
async fn ask_for_preview(State(api): State<Api>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let origin = headers.get(header::ORIGIN).and_then(|o| o.to_str().ok()).unwrap_or("").to_string();
    told(read::<AskBody>(body).and_then(|mut body| {
        let project = body.project.take().and_then(|p| crate::bridge::pairing::shown_label(Some(p))).unwrap_or_else(|| "a project".into());
        api.core.ask(body, From::Preview { origin, project: project.chars().take(80).collect() })
    }))
}

/// Whether it is the owner who answers: in the dashboard's own window, or (where OAIY has no window, or its access model is
/// switched on) with a credential that holds the scope of letting others in, which no paired page and no Agent does.
fn is_the_owner(api: &Api, own: Option<&OwnWindow>, principal: Option<&Principal>) -> Answer<()> {
    match own.is_some() || !api.window || principal.is_some_and(|p| p.kind != PrincipalKind::Legacy) {
        true => Ok(()),
        false => Err(Refusal::new(StatusCode::FORBIDDEN, "owner_only", "an app is let in from OAIY's own window")),
    }
}

async fn approve(
    State(api): State<Api>,
    own: Option<Extension<OwnWindow>>,
    principal: Option<Extension<Principal>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let approval = is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read::<Approval>(body));
    done(match approval {
        Ok(approval) => api.core.approve(&api.ai, &id, approval).await,
        Err(e) => Err(e),
    })
}

async fn deny(State(api): State<Api>, Path(id): Path<String>) -> Response {
    done(api.core.deny(&id))
}

async fn end_session(State(api): State<Api>, Path(id): Path<String>) -> Response {
    done(api.core.end_session(&id))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PriceBody {
    provider: String,
    model: String,
    /// Dollars for a million tokens; both left out forgets the price.
    #[serde(default)]
    input_usd: Option<f64>,
    #[serde(default)]
    output_usd: Option<f64>,
}

async fn set_price(
    State(api): State<Api>,
    own: Option<Extension<OwnWindow>>,
    principal: Option<Extension<Principal>>,
    Json(body): Json<Value>,
) -> Response {
    done(is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read::<PriceBody>(body)).and_then(|p| {
        if p.provider.is_empty() || p.model.trim().is_empty() || p.provider.len() > 64 || p.model.len() > 256 {
            return Err(Refusal::invalid("say which provider's model"));
        }
        let price = match (p.input_usd, p.output_usd) {
            (None, None) => None,
            (Some(input), Some(output)) => Some(money::Price::per_million(input).zip(money::Price::per_million(output))
                .ok_or_else(|| Refusal::invalid(format!("a price is from 0 to {} dollars for a million tokens", money::MAX_PRICE_USD)))?),
            _ => return Err(Refusal::invalid("a price is for the tokens in and the tokens out")),
        };
        api.core.set_price(&api.ai, &p.provider, &p.model, price)
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SettleBody {
    run_id: String,
    request_id: String,
    charged: bool,
}

async fn settle(
    State(api): State<Api>,
    own: Option<Extension<OwnWindow>>,
    principal: Option<Extension<Principal>>,
    Json(body): Json<Value>,
) -> Response {
    done(is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read::<SettleBody>(body)).and_then(|s| api.core.settle(&s.run_id, &s.request_id, s.charged)))
}

/// The owner's order of models for one kind of work.
async fn set_order(State(api): State<Api>, own: Option<Extension<OwnWindow>>, principal: Option<Extension<Principal>>, Json(body): Json<Value>) -> Response {
    done(is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read::<OrderBody>(body)).and_then(|body| api.core.set_order(&api.ai, body)))
}

/// How the agents of an app that is let in are routed from here on.
async fn reroute(
    State(api): State<Api>,
    own: Option<Extension<OwnWindow>>,
    principal: Option<Extension<Principal>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    done(match is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read::<Routing>(body)) {
        Ok(routing) => api.core.reroute(&api.ai, &id, routing).await,
        Err(e) => Err(e),
    })
}

/// The owner's own question to a few models at once (trial.rs).
async fn trial(
    State(api): State<Api>,
    own: Option<Extension<OwnWindow>>,
    principal: Option<Extension<Principal>>,
    Json(body): Json<Value>,
) -> Response {
    match is_the_owner(&api, own.as_deref(), principal.as_deref()).and_then(|()| read(body)) {
        Ok(body) => told(api.core.trial(&api.ai, body).await),
        Err(e) => e.into_response(),
    }
}

async fn owner_run(State(api): State<Api>, Path(id): Path<String>) -> Response {
    told(api.core.owner_run(&id))
}

async fn delete_run(State(api): State<Api>, Path(id): Path<String>) -> Response {
    done(api.core.delete_run(&id))
}

// ------- an app's side -------

/// The page a request comes from, as its browser says; `None` for a program.
fn origin_of(headers: &HeaderMap) -> Result<Option<String>, &'static str> {
    match headers.get(header::ORIGIN) {
        None => Ok(None),
        Some(sent) => sent.to_str().map_err(|_| "the Origin of the request is not a page's address").and_then(|sent| asking_origin(Some(sent))),
    }
}

async fn ask(State(api): State<Api>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let from = match origin_of(&headers) {
        Ok(None) => From::Program,
        // (a name any program on this computer's port 80 can have: the question would read as OAIY's own)
        Ok(Some(origin)) if crate::http::is_name_only_origin(&origin) => return Refusal::invalid("nothing asks under the name of one of OAIY's own windows").into_response(),
        Ok(Some(origin)) => From::Page { origin },
        Err(why) => return Refusal::invalid(why).into_response(),
    };
    match read::<AskBody>(body).and_then(|mut body| {
        body.project = None;
        api.core.ask(body, from)
    }) {
        Ok(v) => (StatusCode::CREATED, Json(v)).into_response(),
        Err(e) => e.into_response(),
    }
}

async fn answer(State(api): State<Api>, Path(id): Path<String>) -> Response {
    told(api.core.answer_to(&id))
}

impl Api {
    /// The session a request's token is of.
    fn session(&self, headers: &HeaderMap) -> Answer<Session> {
        let token = headers.get(header::AUTHORIZATION).and_then(|h| h.to_str().ok()).and_then(|h| h.strip_prefix("Bearer ")).map(str::trim);
        let origin = headers.get(header::ORIGIN).map(|o| o.to_str().unwrap_or("?"));
        self.core.session_of(token, origin)
    }
}

async fn session(State(api): State<Api>, headers: HeaderMap) -> Response {
    told(api.session(&headers).map(|s| api.core.session_view(&s)))
}

async fn end_own_session(State(api): State<Api>, headers: HeaderMap) -> Response {
    done(api.session(&headers).and_then(|s| api.core.end_session(&s.id)))
}

async fn open_run(State(api): State<Api>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let (session, body) = match api.session(&headers).and_then(|s| Ok((s, read::<OpenBody>(body)?))) {
        Ok(both) => both,
        Err(e) => return e.into_response(),
    };
    told(api.core.open_run(&api.ai, &session, body).await)
}

async fn run(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    told(api.session(&headers).and_then(|s| api.core.with_run(&s, &id, |r| r.whole())))
}

async fn resume_run(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    match api.session(&headers) {
        Ok(session) => told(api.core.resume_run(&api.ai, &session, &id).await),
        Err(e) => e.into_response(),
    }
}

async fn cancel_run(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    told(api.session(&headers).and_then(|s| api.core.cancel_run(&s, &id)))
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Waits {
    /// How long to hold the answer open for the decision, in seconds (at most 25).
    wait_seconds: Option<f64>,
    /// `app` for a replay with what is private between the app's agents.
    audience: Option<String>,
}

impl Waits {
    fn time(&self) -> Duration {
        Duration::from_secs_f64(self.wait_seconds.filter(|s| s.is_finite()).unwrap_or(0.0).clamp(0.0, MAX_WAIT.as_secs_f64()))
    }
}

/// Ask an agent. Answered at once with where it stands, or held open for the decision as long as `waitSeconds` says. The
/// question goes on whether or not anyone waits for it.
async fn decide(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>, Query(waits): Query<Waits>, Json(mut body): Json<Value>) -> Response {
    let attempt = body.as_object_mut().and_then(|b| b.remove("attempt")).map_or(Some(1), |a| a.as_u64().and_then(|a| u32::try_from(a).ok()));
    let asked = api.session(&headers).and_then(|session| {
        let attempt = attempt.ok_or_else(|| Refusal::invalid("attempt is a number from 1"))?;
        let question = read::<Question>(body)?;
        let request = question.request_id.clone();
        api.core.decide(&api.ai, &session, &id, question, attempt)?;
        Ok((session, request))
    });
    match asked {
        Ok((session, request)) => told(api.core.told_of(&session, &id, &request, waits.time()).await),
        Err(e) => e.into_response(),
    }
}

async fn decision(State(api): State<Api>, headers: HeaderMap, Path((id, request)): Path<(String, String)>, Query(waits): Query<Waits>) -> Response {
    match api.session(&headers) {
        Ok(session) => told(api.core.told_of(&session, &id, &request, waits.time()).await),
        Err(e) => e.into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CommitBody {
    request_id: String,
    outcome: Outcome,
    /// The version of the app's state after it (left out where it was turned down: nothing changed).
    #[serde(default)]
    state_version: u64,
    #[serde(default)]
    state_hash: Option<String>,
}

async fn commit(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>, Json(body): Json<Value>) -> Response {
    told(api.session(&headers).and_then(|session| {
        let body = read::<CommitBody>(body)?;
        if body.state_hash.as_ref().is_some_and(|h| h.is_empty() || h.len() > 128 || !h.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_:+/=".contains(&b))) {
            return Err(Refusal::invalid("stateHash is a hash as text, at most 128 characters"));
        }
        let commit = match body.outcome {
            Outcome::Committed => Commit { outcome: body.outcome, state_version: body.state_version, state_hash: body.state_hash },
            Outcome::Rejected => Commit { outcome: body.outcome, state_version: 0, state_hash: None },
        };
        api.core.commit(&session, &id, &body.request_id, commit)
    }))
}

async fn replay(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>, Query(waits): Query<Waits>) -> Response {
    let all = waits.audience.as_deref() == Some("app");
    told(api.session(&headers).and_then(|s| api.core.with_run(&s, &id, |r| r.replay(all))))
}

async fn models(State(api): State<Api>, headers: HeaderMap) -> Response {
    told(api.session(&headers).map(|s| {
        let data: Vec<Value> = s.agents.iter().map(|a| json!({ "id": a.agent, "object": "model", "owned_by": "oaiy" })).collect();
        json!({ "object": "list", "data": data })
    }))
}

/// OpenAI's own chat, buffered: held open until it is answered (at most two minutes), since that is what its callers wait
/// for. `Idempotency-Key` names it, so that one whose answer was lost on the way is not paid for twice.
async fn chat(State(api): State<Api>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let session = match api.session(&parts.headers) {
        Ok(session) => session,
        Err(e) => return e.into_response(),
    };
    let body: Value = match axum::body::to_bytes(body, MAX_ASKED).await.ok().and_then(|b| serde_json::from_slice(&b).ok()) {
        Some(body) => body,
        None => return Refusal::invalid(format!("the body is JSON of at most {MAX_ASKED} bytes")).into_response(),
    };
    let named = parts.headers.get("idempotency-key").and_then(|k| k.to_str().ok()).map(str::to_string);
    let request = named.unwrap_or_else(|| super::new_id("chat_"));
    let agent = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let run = match api.core.chat(&api.ai, &session, &agent, &request, &body) {
        Ok(run) => run,
        Err(e) => return e.into_response(),
    };
    loop {
        let d = match api.core.told_of(&session, &run, &request, MAX_WAIT).await {
            Ok(d) => d,
            Err(e) => return e.into_response(),
        };
        match d["status"].as_str() {
            Some("queued" | "running") => {}
            Some("decided") => {
                let count = |name: &str| d["usage"][name].as_u64().unwrap_or(0);
                let (input, output) = (count("inputTokens"), count("outputTokens"));
                return Json(json!({
                    "id": request, "object": "chat.completion", "created": super::now_ms() / 1000, "model": d["model"]["answered"],
                    "choices": [{ "index": 0, "message": { "role": "assistant", "content": d["arguments"]["text"] }, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": input, "completion_tokens": output, "total_tokens": input + output },
                    "oaiy": { "costUsd": d["costUsd"], "heldUsd": d["heldUsd"], "settlement": d["settlement"] },
                })).into_response();
            }
            _ => {
                let mut error = d["error"].clone();
                error["settlement"] = d["settlement"].clone();
                return (StatusCode::BAD_GATEWAY, Json(json!({ "error": error }))).into_response();
            }
        }
    }
}
