//! The API. The owner's side is under `/api/ai/orchestration`, behind the guard that keeps OAIY's own routes to OAIY's own
//! windows; letting an app in is held to the dashboard's window besides, so that no page or Agent can do it for them. The
//! app's side is under `/api/orchestration`: open to call, as asking to pair is, and answered only to a session's own token
//! from the place it was given to.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, FromRequest, Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Extension, Json, Router};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};

use super::asks::{Approval, AskBody, From};
use super::decision::{Question, MAX_ASKED};
use super::pictures::{as_url, in_base64, Picture, MAX_BODY};
use super::routing::{OrderBody, Routing};
use super::run::{Commit, Outcome};
use super::work::{OpenBody, PictureBody, MAX_WAIT};
use super::money::{self, Rate};
use super::{Answer, Core, Refusal, Session};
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
    let core = Core::open_alone(data_dir, super::HOLD_WAIT);
    core.go_on(&ai);
    router_over(core, ai, window)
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
        .route("/api/ai/orchestration/trial", post(trial).layer(DefaultBodyLimit::max(MAX_BODY)))
        .route("/api/ai/orchestration/queue/:run/:request", delete(cancel_one))
        .route("/api/ai/orchestration/charges/settle", post(settle))
        .route("/api/ai/orchestration/runs/:id", get(owner_run).delete(delete_run))
        .route("/api/ai/orchestration/runs/:id/pictures/:picture", get(owners_picture))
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
        .route("/api/orchestration/runs/:id/decisions/:request/cancel", post(cancel_asked))
        .route("/api/orchestration/runs/:id/pictures", post(make_pictures))
        .route("/api/orchestration/runs/:id/pictures/:picture", get(picture))
        .route("/api/orchestration/runs/:id/commits", post(commit))
        .route("/api/orchestration/runs/:id/replay", get(replay))
        // The same models for a program that already speaks OpenAI's: `model` names one of the session's agents.
        .route("/api/orchestration/v1/models", get(models))
        .route("/api/orchestration/v1/chat/completions", post(chat))
        .route("/api/orchestration/v1/images/generations", post(images))
        .route("/api/orchestration/v1/images/edits", post(edits))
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

/// The JSON an app sends. Where there is none to read, the app is told why as of anything else it is refused, with a code:
/// `Json` alone would answer in plain text.
struct Sent(Value);

#[axum::async_trait]
impl<S: Send + Sync> FromRequest<S> for Sent {
    type Rejection = Refusal;
    async fn from_request(request: Request, state: &S) -> Result<Sent, Refusal> {
        Json::from_request(request, state).await.map(|Json(body)| Sent(body)).map_err(|e| match e.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Refusal::new(StatusCode::PAYLOAD_TOO_LARGE, "too_large", format!("this request holds at most {} KB", MAX_ASKED >> 10)),
            status => Refusal::new(status, "invalid_request", e.body_text()),
        })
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
async fn ask_for_preview(State(api): State<Api>, headers: HeaderMap, Sent(body): Sent) -> Response {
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
    /// Dollars for a million tokens, or for a picture; all left out forgets what is known of it.
    #[serde(default)]
    input_usd: Option<f64>,
    #[serde(default)]
    output_usd: Option<f64>,
    #[serde(default)]
    picture_usd: Option<f64>,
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
        let rate = match (p.input_usd, p.output_usd, p.picture_usd) {
            (None, None, None) => None,
            (Some(input), Some(output), None) => {
                Some(Rate::tokens(input, output).ok_or_else(|| Refusal::invalid(format!("a price is from 0 to {} dollars for a million tokens", money::MAX_PRICE_USD)))?)
            }
            (None, None, Some(usd)) => Some(Rate::picture(usd).ok_or_else(|| Refusal::invalid(format!("a price is from 0 to {} dollars for a picture", money::MAX_PICTURE_USD)))?),
            _ => return Err(Refusal::invalid("a price is for the tokens in and the tokens out, or for a picture")),
        };
        api.core.set_price(&api.ai, &p.provider, &p.model, rate)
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

/// Take one question out of the queue, or stop its answer.
async fn cancel_one(State(api): State<Api>, Path((run, request)): Path<(String, String)>) -> Response {
    done(api.core.cancel_one(&run, &request))
}

async fn owners_picture(State(api): State<Api>, Path((run, id)): Path<(String, String)>, Query(waits): Query<As>) -> Response {
    shown(api.core.owners_picture(&run, &id), &waits)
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

async fn ask(State(api): State<Api>, headers: HeaderMap, Sent(body): Sent) -> Response {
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

async fn open_run(State(api): State<Api>, headers: HeaderMap, Sent(body): Sent) -> Response {
    let (session, body) = match api.session(&headers).and_then(|s| Ok((s, read::<OpenBody>(body)?))) {
        Ok(both) => both,
        Err(e) => return e.into_response(),
    };
    told(api.core.open_run(&api.ai, &session, body).await)
}

async fn run(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    told(api.session(&headers).and_then(|s| api.core.whole_run(&s, &id)))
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

/// A picture as it is, or (`as=url`) as JSON with a `data:` URL, for a page that can take only that.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct As {
    r#as: Option<String>,
}

fn shown(what: Answer<(Picture, Vec<u8>)>, how: &As) -> Response {
    match what {
        Ok((picture, bytes)) if how.r#as.as_deref() == Some("url") => {
            let mut told = json!(picture);
            told["url"] = json!(as_url(&picture.kind, &bytes));
            ([(header::CACHE_CONTROL, "private, no-store")], Json(told)).into_response()
        }
        Ok((picture, bytes)) => {
            let kind = header::HeaderValue::from_str(&picture.kind).unwrap_or(header::HeaderValue::from_static("application/octet-stream"));
            let own = [(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, header::HeaderValue::from_static("private, no-store")), (header::X_CONTENT_TYPE_OPTIONS, header::HeaderValue::from_static("nosniff"))];
            (own, bytes).into_response()
        }
        Err(e) => e.into_response(),
    }
}

/// The session and the JSON of a request that may hold pictures: a body that large is read for nobody but an app that was let
/// in.
async fn large(api: &Api, request: Request) -> Answer<(Session, HeaderMap, Value)> {
    let (parts, body) = request.into_parts();
    let session = api.session(&parts.headers)?;
    let bytes = axum::body::to_bytes(body, MAX_BODY).await.map_err(|_| Refusal::new(StatusCode::PAYLOAD_TOO_LARGE, "too_large", format!("a request holds at most {} MB, pictures and all", MAX_BODY >> 20)))?;
    let body = serde_json::from_slice(&bytes).map_err(|e| Refusal::invalid(format!("the body is JSON: {e}")))?;
    Ok((session, parts.headers, body))
}

/// Which attempt at its request a body says it is, taken out of it.
fn attempt_of(body: &mut Value) -> Answer<u32> {
    let attempt = body.as_object_mut().and_then(|b| b.remove("attempt")).map_or(Some(1), |a| a.as_u64().and_then(|a| u32::try_from(a).ok()));
    attempt.ok_or_else(|| Refusal::invalid("attempt is a number from 1"))
}

/// Ask an agent. Answered at once with where it stands, or held open for the decision as long as `waitSeconds` says. The
/// question goes on whether or not anyone waits for it.
async fn decide(State(api): State<Api>, Path(id): Path<String>, Query(waits): Query<Waits>, request: Request) -> Response {
    let asked = large(&api, request).await.and_then(|(session, _, mut body)| {
        let attempt = attempt_of(&mut body)?;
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

/// Have an agent make pictures, or change some: answered as a decision is, and asked after at the same route.
async fn make_pictures(State(api): State<Api>, Path(id): Path<String>, Query(waits): Query<Waits>, request: Request) -> Response {
    let asked = large(&api, request).await.and_then(|(session, _, mut body)| {
        let attempt = attempt_of(&mut body)?;
        let wanted = read::<PictureBody>(body)?;
        let request = wanted.request_id.clone();
        api.core.make(&api.ai, &session, &id, wanted, attempt)?;
        Ok((session, request))
    });
    match asked {
        Ok((session, request)) => told(api.core.told_of(&session, &id, &request, waits.time()).await),
        Err(e) => e.into_response(),
    }
}

async fn picture(State(api): State<Api>, headers: HeaderMap, Path((run, id)): Path<(String, String)>, Query(how): Query<As>) -> Response {
    shown(api.session(&headers).and_then(|s| api.core.picture(&s, &run, &id)), &how)
}

async fn cancel_asked(State(api): State<Api>, headers: HeaderMap, Path((id, request)): Path<(String, String)>) -> Response {
    match api.session(&headers) {
        Ok(session) => told(api.core.cancel_asked(&session, &id, &request).await),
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

async fn commit(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>, Sent(body): Sent) -> Response {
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

/// A plain call that gave itself no name: nobody can ask for its answer again. Its caller gone, it is taken back, unless it has
/// left for a model that is paid for, which is paid for either way.
struct Unnamed {
    core: Arc<Core>,
    run: String,
    request: String,
}

impl Drop for Unnamed {
    fn drop(&mut self) {
        if self.core.is_free_to_stop(&self.run, &self.request) {
            if let Err(e) = self.core.cancel_one(&self.run, &self.request) {
                log::warn!("orchestration: {}: {}", self.request, e.message);
            }
        }
    }
}

/// Wait for a plain call to be over, since that is what its callers do, and tell of it as `told` says.
async fn held_open(api: &Api, session: &Session, run: &str, asked: &Named, told: impl FnOnce(Value) -> Answer<Value>) -> Response {
    let request = asked.request.as_str();
    let _gone = (!asked.by_its_caller).then(|| Unnamed { core: api.core.clone(), run: run.into(), request: request.into() });
    loop {
        let d = match api.core.told_of(session, run, request, MAX_WAIT).await {
            Ok(d) => d,
            Err(e) => return e.into_response(),
        };
        match d["status"].as_str() {
            Some("queued" | "running") => {}
            Some("decided") => {
                let paid = json!({ "costUsd": d["costUsd"], "heldUsd": d["heldUsd"], "settlement": d["settlement"] });
                return self::told(told(d).map(|mut answer| {
                    answer["oaiy"] = paid;
                    answer
                }));
            }
            _ => {
                let mut error = d["error"].clone();
                error["settlement"] = d["settlement"].clone();
                return (StatusCode::BAD_GATEWAY, Json(json!({ "error": error }))).into_response();
            }
        }
    }
}

/// What a plain call is known by: its `Idempotency-Key`, so that one whose answer was lost on the way is not paid for twice, or
/// a name of its own.
struct Named {
    request: String,
    by_its_caller: bool,
}

/// What a program that speaks OpenAI's sent: whose it is, its name, the agent it names as its model, and the rest.
async fn plain(api: &Api, request: Request, prefix: &str) -> Answer<(Session, Named, String, Value)> {
    let (session, headers, body) = large(api, request).await?;
    let named = headers.get("idempotency-key").and_then(|k| k.to_str().ok()).map(str::to_string);
    let agent = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let name = Named { by_its_caller: named.is_some(), request: named.unwrap_or_else(|| super::new_id(prefix)) };
    Ok((session, name, agent, body))
}

/// OpenAI's own chat, buffered: held open until it is answered.
async fn chat(State(api): State<Api>, request: Request) -> Response {
    let asked = plain(&api, request, "chat_").await.and_then(|(session, request, agent, body)| Ok((api.core.chat(&api.ai, &session, &agent, &request.request, &body)?, session, request)));
    let (run, session, request) = match asked {
        Ok(asked) => asked,
        Err(e) => return e.into_response(),
    };
    held_open(&api, &session, &run, &request, |d| {
        let count = |name: &str| d["usage"][name].as_u64().unwrap_or(0);
        let (input, output) = (count("inputTokens"), count("outputTokens"));
        Ok(json!({
            "id": request.request, "object": "chat.completion", "created": super::now_ms() / 1000, "model": d["model"]["answered"],
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": d["arguments"]["text"] }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": input, "completion_tokens": output, "total_tokens": input + output },
        }))
    }).await
}

async fn images(State(api): State<Api>, request: Request) -> Response {
    pictures_told(api, request, false).await
}

async fn edits(State(api): State<Api>, request: Request) -> Response {
    let form = request.headers().get(header::CONTENT_TYPE).and_then(|t| t.to_str().ok()).is_some_and(|t| t.starts_with("multipart/"));
    match form {
        true => Refusal::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_request", "send it as JSON, the pictures under images: [{\"image_url\": \"data:…\"}]").into_response(),
        false => pictures_told(api, request, true).await,
    }
}

/// OpenAI's own pictures: held open until they are made, and answered with them in base64.
async fn pictures_told(api: Api, request: Request, edits: bool) -> Response {
    let asked = plain(&api, request, "picture_").await.and_then(|(session, request, agent, body)| Ok((api.core.plain_pictures(&api.ai, &session, &agent, &request.request, &body, edits)?, session, request)));
    let (run, session, request) = match asked {
        Ok(asked) => asked,
        Err(e) => return e.into_response(),
    };
    held_open(&api, &session, &run, &request, |d| {
        let made = d["pictures"].as_array().into_iter().flatten().filter_map(|p| p["id"].as_str());
        let data = made.map(|id| api.core.picture(&session, &run, id).map(|(_, bytes)| json!({ "b64_json": in_base64(&bytes) }))).collect::<Answer<Vec<_>>>()?;
        Ok(json!({ "created": super::now_ms() / 1000, "model": d["model"]["answered"], "data": data }))
    }).await
}
