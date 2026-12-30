//! The whole of it as an app and its owner meet it: through the listener's own guard, with stand-ins for the engine and for
//! a company's servers that answer over HTTP, count what they are asked, and can be made to stall, fail or lie.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tower::ServiceExt;

use super::routes::router_over;
use super::*;
use crate::ai::AiState;
use crate::secret_file::testing::TempDir;

/// Ports the tests' stand-ins for a company's servers listen on.
static CLOUD: Mutex<Vec<u16>> = Mutex::new(Vec::new());
pub(super) fn stands_for_the_cloud(port: Option<u16>) -> bool {
    port.is_some_and(|p| CLOUD.lock().unwrap().contains(&p))
}

thread_local! {
    /// The Network of the test on this thread, in place of the desktop's.
    static NETWORK: std::cell::RefCell<Option<crate::network::Network>> = const { std::cell::RefCell::new(None) };
}
pub(super) fn network() -> Option<crate::network::Network> {
    NETWORK.with(|n| n.borrow().clone())
}

const OWNER: &str = "the-owners-token";
const WINDOW: &str = if cfg!(windows) { "http://tauri.localhost" } else { "tauri://localhost" };
const PAGE: &str = "https://game.example";

type Script = Box<dyn FnMut(&Value) -> Reply + Send>;

/// How a stand-in answers one request.
struct Reply {
    status: u16,
    body: Value,
    after: Duration,
}

fn says(model: &str, content: &str) -> Reply {
    let body = json!({
        "model": model, "choices": [{ "message": { "role": "assistant", "content": content, "reasoning_content": "SECRET-THOUGHTS" }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110 },
    });
    Reply { status: 200, body, after: Duration::ZERO }
}

impl Reply {
    fn after(self, after: Duration) -> Reply {
        Reply { after, ..self }
    }
    fn with(mut self, pointer: &str, value: Value) -> Reply {
        *self.body.pointer_mut(pointer).unwrap() = value;
        self
    }
}

/// A server that answers chats, and (as the engines do) says where it is and which model it has chosen.
struct Model {
    base: String,
    port: u16,
    asked: Arc<Mutex<Vec<Value>>>,
    script: Arc<Mutex<Script>>,
    /// The most requests it had at once.
    at_once: Arc<Mutex<(usize, usize)>>,
    /// The models it says it has; `None` where it has no such list.
    lists: Arc<Mutex<Option<Vec<&'static str>>>>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Model {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Model {
    async fn new(model: &'static str, script: impl FnMut(&Value) -> Reply + Send + 'static) -> Model {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        let asked: Arc<Mutex<Vec<Value>>> = Arc::default();
        let script: Arc<Mutex<Script>> = Arc::new(Mutex::new(Box::new(script)));
        let at_once: Arc<Mutex<(usize, usize)>> = Arc::default();
        let (log, answers, now, gateway) = (asked.clone(), script.clone(), at_once.clone(), base.clone());
        let chat = move |Json(body): Json<Value>| {
            let (log, answers, now) = (log.clone(), answers.clone(), now.clone());
            async move {
                log.lock().unwrap().push(body.clone());
                {
                    let mut n = now.lock().unwrap();
                    n.0 += 1;
                    n.1 = n.1.max(n.0);
                }
                let reply = (answers.lock().unwrap())(&body);
                tokio::time::sleep(reply.after).await;
                now.lock().unwrap().0 -= 1;
                (StatusCode::from_u16(reply.status).unwrap(), Json(reply.body))
            }
        };
        let lists: Arc<Mutex<Option<Vec<&'static str>>>> = Arc::default();
        let listed = lists.clone();
        let app = Router::new()
            .route("/v1/models", get(move || async move {
                match listed.lock().unwrap().as_ref() {
                    Some(names) => Json(json!({ "data": names.iter().map(|n| json!({ "id": n })).collect::<Vec<_>>() })).into_response(),
                    None => StatusCode::NOT_FOUND.into_response(),
                }
            }))
            .route("/api/state", get(move || async move { Json(json!({ "gateway_url": gateway })) }))
            .route("/v1/discovery", get(move || async move {
                Json(json!({ "defaults": { "llm": model }, "models": { "llm": [{ "id": model, "files_present": true }] } }))
            }))
            .route("/v1/chat/completions", post(chat));
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Model { base, port, asked, script, at_once, lists, server }
    }

    fn answers(&self, script: impl FnMut(&Value) -> Reply + Send + 'static) {
        *self.script.lock().unwrap() = Box::new(script);
    }
    fn count(&self) -> usize {
        self.asked.lock().unwrap().len()
    }
    /// Everything it was ever sent, as one text.
    fn heard(&self) -> String {
        json!(*self.asked.lock().unwrap()).to_string()
    }
}

/// A desktop with an engine and one company's model set up, and its owner.
struct World {
    app: Router,
    core: Arc<Core>,
    ai: AiState,
    engine: Model,
    cloud: Model,
    dir: TempDir,
}

const LOCAL: &str = "small-local";
const HOSTED: &str = "big-hosted";

async fn world() -> World {
    let engine = Model::new(LOCAL, |_| says(LOCAL, r#"{"action":"wait"}"#)).await;
    let cloud = Model::new(HOSTED, |_| says(HOSTED, r#"{"action":"wait","arguments":{}}"#)).await;
    CLOUD.lock().unwrap().push(cloud.port);
    let dir = TempDir::new("orchestrate");
    let registry = Arc::new(Mutex::new(crate::services::registry::Registry::empty(dir.0.join("data"), dir.0.join("models"))));
    let ai = AiState::new(crate::ai::providers::new_handle(), registry, crate::ai::codex::absent_for_tests()).with_engines_at(Some(engine.base.clone()));
    ai.providers.lock().unwrap().upsert(serde_json::from_value(json!({
        "id": "company", "name": "A company", "baseUrl": cloud.base, "allowLocal": true, "model": HOSTED,
    })).unwrap()).unwrap();
    let core = Core::open(&dir.0);
    let app = crate::http::listener_for_tests(router_over(core.clone(), ai.clone(), true), OWNER, None);
    World { app, core, ai, engine, cloud, dir }
}

/// An app that was let in.
#[derive(Clone)]
struct Client {
    app: Router,
    token: String,
    origin: Option<&'static str>,
}

async fn send(app: &Router, method: &str, path: &str, token: Option<&str>, origin: Option<&str>, body: Value) -> (u16, Value) {
    let mut request = Request::builder().method(method).uri(path).header("content-type", "application/json");
    if let Some(token) = token {
        request = request.header("authorization", format!("Bearer {token}"));
    }
    if let Some(origin) = origin {
        request = request.header("origin", origin);
    }
    let body = if body.is_null() { Body::empty() } else { Body::from(body.to_string()) };
    let response = app.clone().oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 22).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn two_agents() -> Value {
    json!({
        "schemaVersion": 1, "app": { "id": "duel", "name": "Duel" }, "purpose": "Two models play each other.",
        "agents": [{ "id": "red", "label": "Red" }, { "id": "blue", "label": "Blue" }], "budgetUsd": 1.0,
    })
}

impl World {
    /// The owner, at the dashboard.
    async fn owner(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        send(&self.app, method, path, Some(OWNER), Some(WINDOW), body).await
    }

    async fn price(&self, model: &str, input: f64, output: f64) {
        let (status, said) = self.owner("POST", "/api/ai/orchestration/prices", json!({ "provider": "company", "model": model, "inputUsd": input, "outputUsd": output })).await;
        assert_eq!(status, 204, "{said}");
    }

    async fn asks(&self, body: Value) -> String {
        let (status, said) = send(&self.app, "POST", "/api/orchestration/requests", None, Some(PAGE), body).await;
        assert_eq!(status, 201, "{said}");
        said["requestId"].as_str().unwrap().to_string()
    }

    async fn let_in(&self, ask: &str, agents: Value, ceiling: f64) -> Client {
        let (status, said) = self.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(agents, false, ceiling)).await;
        assert_eq!(status, 204, "{said}");
        let (_, said) = send(&self.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
        assert_eq!(said["status"], "approved");
        Client { app: self.app.clone(), token: said["token"].as_str().unwrap().to_string(), origin: Some(PAGE) }
    }

    /// The game of the brief: Red on this computer's model, Blue on the company's, at a dollar for a million tokens in and
    /// two out, with `ceiling` dollars to spend.
    async fn duel(&self, ceiling: f64) -> Client {
        self.price(HOSTED, 1.0, 2.0).await;
        let ask = self.asks(two_agents()).await;
        self.let_in(&ask, json!({ "red": engine_agent(), "blue": company_agent() }), ceiling).await
    }

    /// OAIY closed and opened again on the same data, its models as they were.
    fn restarted(&self) -> (Router, Arc<Core>) {
        let core = Core::open(&self.dir.0);
        (crate::http::listener_for_tests(router_over(core.clone(), self.ai.clone(), true), OWNER, None), core)
    }
}

/// The owner's yes: `agents` fixed to a model each, the others OAIY's to route, to a company too where `cloud` says so.
fn approval(agents: Value, cloud: bool, ceiling: f64) -> Value {
    json!({ "routing": { "agents": agents, "cloud": cloud }, "ceilingUsd": ceiling, "hours": 1 })
}

fn engine_agent() -> Value {
    json!({ "provider": "oaiy-engine", "model": LOCAL })
}
fn company_agent() -> Value {
    json!({ "provider": "company", "model": HOSTED })
}

impl Client {
    async fn call(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        send(&self.app, method, &format!("/api/orchestration{path}"), Some(&self.token), self.origin, body).await
    }
    async fn open(&self, body: Value) -> String {
        let (status, said) = self.call("POST", "/runs", body).await;
        assert_eq!(status, 200, "{said}");
        said["runId"].as_str().unwrap().to_string()
    }
    async fn opens(&self) -> String {
        self.open(json!({ "requestId": "game-1", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red", "instructions": "You are red." }, { "id": "blue", "instructions": "You are blue." }] })).await
    }
    async fn decide(&self, run: &str, question: Value) -> (u16, Value) {
        self.call("POST", &format!("/runs/{run}/decisions?waitSeconds=20"), question).await
    }
    async fn commit(&self, run: &str, request: &str, version: u64, hash: &str) -> (u16, Value) {
        self.call("POST", &format!("/runs/{run}/commits"), json!({ "requestId": request, "outcome": "committed", "stateVersion": version, "stateHash": hash })).await
    }
    async fn is(&self, run: &str) -> Value {
        self.call("GET", &format!("/runs/{run}"), Value::Null).await.1
    }
}

/// `agent` is asked at `step`, as `<step>-<agent>`, whether to wait or to hit one of two.
fn question(step: &str, agent: &str, version: u64) -> Value {
    json!({
        "requestId": format!("{step}-{agent}"), "stepId": step, "agentId": agent, "stateVersion": version,
        "allowedActions": [{ "name": "wait" }, { "name": "hit", "arguments": { "target": { "type": "string", "enum": ["left", "right"] }, "force": { "type": "integer", "minimum": 1, "maximum": 3, "optional": true } } }],
    })
}
fn with(mut question: Value, more: Value) -> Value {
    question.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    question
}
fn code(said: &Value) -> &str {
    said.pointer("/error/code").and_then(Value::as_str).unwrap_or("")
}

/// What the app of these tests does with an action, on both sides of a replay: its rules and its hash.
fn play(state: &mut Vec<String>, agent: &str, action: &str, arguments: &Value) -> String {
    state.push(format!("{agent} {action} {arguments}"));
    sha256(state.join("\n"))
}

#[tokio::test]
async fn two_agents_decide_at_once_on_two_models_and_the_game_replays_with_both_switched_off() {
    let w = world().await;
    let slow = Duration::from_millis(300);
    let came: Arc<Mutex<Vec<Instant>>> = Arc::default();
    let (to_engine, to_cloud) = (came.clone(), came.clone());
    w.engine.answers(move |_| {
        to_engine.lock().unwrap().push(Instant::now());
        says(LOCAL, r#"{"action":"hit","arguments":{"target":"left","force":2}}"#).after(slow)
    });
    w.cloud.answers(move |_| {
        to_cloud.lock().unwrap().push(Instant::now());
        says("big-hosted-2026-08-01", "```json\n{\"action\":\"hit\",\"arguments\":{\"target\":\"right\"}}\n```").after(slow)
    });
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let (mut state, mut version) = (Vec::new(), 0);
    for step in ["one", "two"] {
        came.lock().unwrap().clear();
        let ((_, red), (_, blue)) = tokio::join!(app.decide(&run, question(step, "red", version)), app.decide(&run, question(step, "blue", version)));
        // (one after the other, the second comes no sooner than the first is answered)
        let came = came.lock().unwrap().clone();
        assert!(came.len() == 2 && came[1] - came[0] < slow, "the two were not asked at once: {came:?}");
        // Each was answered by the model it has, and says so.
        assert_eq!((red["status"].as_str(), red["model"]["answered"].as_str(), red["settlement"].as_str()), (Some("decided"), Some(LOCAL), Some("free")), "{red}");
        assert_eq!((blue["status"].as_str(), blue["model"]["answered"].as_str(), blue["settlement"].as_str()), (Some("decided"), Some("big-hosted-2026-08-01"), Some("settled")), "{blue}");
        assert_eq!(blue["usage"], json!({ "inputTokens": 100, "outputTokens": 10 }));
        assert_eq!(blue["costUsd"], json!(0.00012), "100 tokens in at $1 a million and 10 out at $2");
        for d in [&red, &blue] {
            version += 1;
            let hash = play(&mut state, d["agentId"].as_str().unwrap(), d["action"].as_str().unwrap(), &d["arguments"]);
            let (status, said) = app.commit(&run, d["requestId"].as_str().unwrap(), version, &hash).await;
            assert_eq!((status, said["stateVersion"].as_u64()), (200, Some(version)), "{said}");
        }
    }
    assert!(w.engine.asked.lock().unwrap().iter().all(|b| b["model"] == LOCAL) && w.cloud.asked.lock().unwrap().iter().all(|b| b["model"] == HOSTED));
    let asked = (w.engine.count(), w.cloud.count());
    assert_eq!(asked, (2, 2));

    // Both models are gone, and OAIY was started again: the game is played from what was kept.
    w.engine.server.abort();
    w.cloud.server.abort();
    let (router, _) = w.restarted();
    let app = Client { app: router, ..app };
    let (status, replay) = app.call("GET", &format!("/runs/{run}/replay"), Value::Null).await;
    assert_eq!(status, 200, "{replay}");
    let (mut again, mut last) = (Vec::new(), String::new());
    for step in replay["steps"].as_array().unwrap() {
        last = play(&mut again, step["agentId"].as_str().unwrap(), step["action"].as_str().unwrap(), &step["arguments"]);
        assert_eq!(step["after"]["stateHash"], json!(last), "{step}");
    }
    assert_eq!((again, replay["final"]["stateHash"].as_str()), (state, Some(last.as_str())));
    assert_eq!((w.engine.count(), w.cloud.count()), asked);
    let text = replay.to_string();
    for never in ["You are red", "SECRET-THOUGHTS", app.token.as_str(), w.cloud.base.as_str()] {
        assert!(!text.contains(never), "{never} is in the replay: {text}");
    }
}

#[tokio::test]
async fn what_one_agent_is_told_in_private_reaches_no_other_agent_and_no_public_replay() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    const PHRASE: &str = "the-password-is-heron";
    let night = with(question("night", "red", 0), json!({
        "visibleEvents": [{ "id": "e1", "data": { "text": "Night falls." } }, { "id": "e2", "to": ["red"], "data": { "text": PHRASE } }],
        "observation": { "hand": PHRASE },
        "allowedActions": [{ "name": "whisper", "private": true, "arguments": { "text": { "type": "string", "maxLength": 80 } } }],
    }));
    w.engine.answers(move |_| says(LOCAL, &json!({ "action": "whisper", "arguments": { "text": PHRASE } }).to_string()));
    let (_, red) = app.decide(&run, night).await;
    assert_eq!(red["arguments"]["text"], PHRASE, "{red}");
    app.commit(&run, "night-red", 1, "h1").await;
    let (_, blue) = app.decide(&run, with(question("day", "blue", 1), json!({ "visibleEvents": [{ "id": "e1", "data": { "text": "Night falls." } }] }))).await;
    assert_eq!(blue["status"], "decided", "{blue}");
    app.commit(&run, "day-blue", 2, "h2").await;
    // Handing it to the other agent is refused, as it is under another recipient's name.
    for (event, why) in [
        (json!({ "id": "e2", "to": ["red"], "data": { "text": PHRASE } }), "event_not_for_agent"),
        (json!({ "id": "e2", "data": { "text": PHRASE } }), "event_changed"),
        (json!({ "id": "e2", "to": ["red", "blue"], "data": { "text": PHRASE } }), "event_changed"),
    ] {
        let (status, said) = app.decide(&run, with(question("dusk", "blue", 2), json!({ "visibleEvents": [event] }))).await;
        assert_eq!((status, code(&said)), (409, why), "{said}");
    }
    assert!(w.engine.heard().contains(PHRASE) && !w.cloud.heard().contains(PHRASE));
    assert!(w.cloud.heard().contains("Night falls."));
    // Red goes on knowing it, and is not told of it (or of the night) twice.
    let (_, red) = app.decide(&run, with(question("next", "red", 2), json!({ "visibleEvents": [{ "id": "e1", "data": { "text": "Night falls." } }], "allowedActions": [{ "name": "whisper", "arguments": { "text": { "type": "string" } } }] }))).await;
    assert_eq!(red["status"], "decided", "{red}");
    let sent = w.engine.asked.lock().unwrap().last().unwrap()["messages"].clone();
    assert_eq!(sent.to_string().matches("Night falls.").count(), 1, "{sent}");
    assert_eq!(sent.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect::<Vec<_>>(), ["system", "user", "assistant", "user"], "{sent}");

    let (_, public) = app.call("GET", &format!("/runs/{run}/replay"), Value::Null).await;
    assert!(!public.to_string().contains(PHRASE), "{public}");
    assert_eq!((public["withheld"].as_u64(), public["steps"][0]["withheld"].as_bool()), (Some(2), Some(true)), "{public}");
    let (_, own) = app.call("GET", &format!("/runs/{run}/replay?audience=app"), Value::Null).await;
    assert_eq!((own["steps"][0]["arguments"]["text"].as_str(), own["withheld"].as_u64()), (Some(PHRASE), Some(0)), "{own}");
    // Nor does the owner's page show it (it may be the owner's own game).
    let (_, owner) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    assert!(owner["decisions"].as_array().is_some_and(|d| d.len() == 3) && !owner.to_string().contains(PHRASE), "{owner}");
}

#[tokio::test]
async fn a_question_asked_twice_is_answered_and_paid_for_once_and_put_into_effect_once() {
    let w = world().await;
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#).after(Duration::from_millis(150)));
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    assert_eq!(app.opens().await, run, "opened twice under one name, it is one run");
    let q = question("one", "blue", 0);
    let (a, b) = tokio::join!(app.decide(&run, q.clone()), app.decide(&run, q.clone()));
    let (_, c) = app.decide(&run, q.clone()).await;
    assert_eq!((a.1.clone(), b.1), (c.clone(), c), "all three are one answer");
    assert_eq!(w.cloud.count(), 1);
    assert_eq!(app.is(&run).await["budget"]["spentUsd"], json!(0.00012));
    let (status, said) = app.decide(&run, with(q.clone(), json!({ "observation": 1 }))).await;
    assert_eq!((status, code(&said)), (409, "request_reused"), "{said}");
    let (status, said) = app.decide(&run, with(q, json!({ "attempt": 2 }))).await;
    assert_eq!((status, code(&said)), (409, "not_retried"), "a request that was answered is not asked again: {said}");

    let first = app.commit(&run, "one-blue", 1, "h1").await;
    assert_eq!(first, app.commit(&run, "one-blue", 1, "h1").await);
    assert_eq!(code(&app.commit(&run, "one-blue", 2, "h2").await.1), "already_committed");
    let (_, replay) = app.call("GET", &format!("/runs/{run}/replay"), Value::Null).await;
    assert_eq!(replay["steps"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn calls_made_at_once_never_reach_past_what_may_be_spent() {
    let w = world().await;
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#).after(Duration::from_millis(200)));
    let app = w.duel(1.0).await;
    // What one question may cost at most here, from a run that has room for it.
    let run = app.opens().await;
    let (_, d) = app.call("POST", &format!("/runs/{run}/decisions"), question("a0", "blue", 0)).await;
    let most = d["heldUsd"].as_f64().unwrap();
    assert!(d["status"] != "decided" && most > 0.00012, "{d}");
    app.call("GET", &format!("/runs/{run}/decisions/a0-blue?waitSeconds=20"), Value::Null).await;
    // Room for three of them, and ten asked at the same moment.
    let run = app.open(json!({ "requestId": "game-2", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "blue", "instructions": "You are blue." }], "budgetUsd": most * 3.5 })).await;
    let before = w.cloud.count();
    let asked = (0..10).map(|i| {
        let (app, run) = (app.clone(), run.clone());
        tokio::spawn(async move { app.decide(&run, question(&format!("s{i}"), "blue", 0)).await })
    }).collect::<Vec<_>>();
    let mut said = Vec::new();
    for one in asked {
        said.push(one.await.unwrap());
    }
    let taken = said.iter().filter(|(status, d)| *status == 200 && d["status"] == "decided").count();
    let turned_away = said.iter().filter(|(status, d)| *status == 402 && code(d) == "over_budget").count();
    assert_eq!((taken, turned_away), (3, 7), "{said:?}");
    assert_eq!(w.cloud.count() - before, 3, "what was turned away was never sent");
    // What was held and not used is there again, down to the last call that fits.
    let budget = app.is(&run).await["budget"].clone();
    assert_eq!((budget["heldUsd"].as_f64(), budget["spentUsd"].as_f64()), (Some(0.0), Some(0.00036)), "{budget}");
    let (status, _) = app.decide(&run, question("later", "blue", 0)).await;
    assert_eq!(status, 200);

    // The session's own limit holds over all of its runs, whatever each was opened with.
    let poor = w.duel(most * 1.5).await;
    let runs = [("r1", 1.0), ("r2", 1.0)].map(|(id, usd)| json!({ "requestId": id, "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "blue", "instructions": "You are blue." }], "budgetUsd": usd }));
    let (one, two) = (poor.open(runs[0].clone()).await, poor.open(runs[1].clone()).await);
    let (a, b) = tokio::join!(poor.decide(&one, question("x0", "blue", 0)), poor.decide(&two, question("x0", "blue", 0)));
    assert_eq!([a.0, b.0].iter().filter(|s| **s == 402).count(), 1, "{a:?} {b:?}");
}

/// The Agent open in a browser and paired with this OAIY asks for the app it previews, as the one in OAIY's window does.
/// Whoever is paired, the answer is the owner's.
#[tokio::test]
async fn the_agent_in_a_paired_page_asks_for_its_app_and_lets_nobody_in() {
    use crate::bridge::pairing::PairingAccess;
    let w = world().await;
    let pairing = crate::bridge::pairing::new_handle();
    let paired = |access| {
        let mut m = pairing.lock().unwrap();
        let id = m.request_for("app", None, Some(PAGE.into()), access).unwrap().pairing_id;
        m.approve(&id).unwrap().token.unwrap()
    };
    let (agent, other) = (paired(PairingAccess::Agent), paired(PairingAccess::Apps));
    let app = crate::http::listener_for_tests(router_over(w.core.clone(), w.ai.clone(), true), OWNER, Some(pairing));
    let asked = with(two_agents(), json!({ "project": "My game" }));
    let (status, said) = send(&app, "POST", "/api/ai/orchestration/requests", Some(&agent), Some(PAGE), asked.clone()).await;
    assert_eq!(status, 200, "{said}");
    let id = said["requestId"].as_str().unwrap();
    assert_eq!(w.core.overview(&w.ai)["requests"][0]["from"], json!({ "kind": "preview", "origin": PAGE, "project": "My game" }));
    for token in [&agent, &other] {
        let yes = approval(json!({ "red": engine_agent(), "blue": engine_agent() }), false, 0.0);
        assert_eq!(send(&app, "POST", &format!("/api/ai/orchestration/requests/{id}/approve"), Some(token), Some(PAGE), yes).await.0, 403);
        assert_eq!(send(&app, "POST", "/api/ai/orchestration/prices", Some(token), Some(PAGE), json!({ "provider": "company", "model": HOSTED, "inputUsd": 0, "outputUsd": 0 })).await.0, 403);
    }
    assert_eq!(send(&app, "POST", "/api/ai/orchestration/requests", Some(&other), Some(PAGE), asked).await.0, 403, "an app that is paired asks for itself, as any other");
}

/// What a session spent is summed over its runs: one forgotten while the session goes on would give the money back.
#[tokio::test]
async fn a_run_is_kept_as_long_as_its_session_counts_it_and_a_session_opens_only_so_many() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let first = app.opens().await;
    assert_eq!(app.decide(&first, question("a", "blue", 0)).await.0, 200);
    let spent = app.call("GET", "/session", Value::Null).await.1["spentUsd"].clone();
    assert_eq!(spent, 0.00012);
    app.call("POST", &format!("/runs/{first}/cancel"), json!({})).await;
    let fill = |app: Client| async move {
        for n in 0..=MAX_RUNS_EACH {
            let (status, said) = app.call("POST", "/runs", json!({ "requestId": format!("r{n}"), "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red" }] })).await;
            if status != 200 {
                return (n, code(&said).to_string());
            }
            app.call("POST", &format!("/runs/{}/cancel", said["runId"].as_str().unwrap()), json!({})).await;
        }
        (usize::MAX, String::new())
    };
    assert_eq!(fill(app.clone()).await, (MAX_RUNS_EACH - 1, "too_many_runs".to_string()));
    for _ in 0..2 {
        assert_eq!(fill(w.duel(1.0).await).await.0, MAX_RUNS_EACH);
    }
    assert!(w.core.lock().runs.len() > KEEP_RUNS);
    assert_eq!(app.call("GET", "/session", Value::Null).await.1["spentUsd"], spent);
    let (status, said) = w.owner("DELETE", &format!("/api/ai/orchestration/runs/{first}"), Value::Null).await;
    assert_eq!((status, code(&said)), (409, "run_open"), "{said}");
    // Once the app is out, its runs are the first to go.
    app.call("POST", "/session/end", json!({})).await;
    w.duel(1.0).await.opens().await;
    let inner = w.core.lock();
    assert!(inner.runs.len() == 2 * MAX_RUNS_EACH + 1 && !inner.runs.contains_key(&first));
}

#[tokio::test]
async fn a_session_that_was_ended_is_worth_nothing_and_what_it_had_under_way_stops() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    for m in [&w.engine, &w.cloud] {
        m.answers(|_| says(LOCAL, r#"{"action":"wait"}"#).after(Duration::from_secs(20)));
    }
    let going = [question("one", "red", 0), question("one", "blue", 0), question("two", "red", 0)];
    for q in going {
        assert_eq!(app.call("POST", &format!("/runs/{run}/decisions"), q).await.0, 200);
    }
    for _ in 0..100 {
        if w.engine.count() + w.cloud.count() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Somebody else with the token (another page, a program) has nothing of it even while it lives.
    for origin in [None, Some("https://other.example"), Some("null")] {
        let (status, said) = send(&w.app, "GET", "/api/orchestration/session", Some(&app.token), origin, Value::Null).await;
        assert_eq!((status, code(&said)), (403, "origin_mismatch"), "{said}");
    }
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    let session = all["sessions"][0]["id"].as_str().unwrap().to_string();
    let began = Instant::now();
    assert_eq!(w.owner("DELETE", &format!("/api/ai/orchestration/sessions/{session}"), Value::Null).await.0, 204);
    for (method, path) in [("GET", "/session".to_string()), ("GET", format!("/runs/{run}")), ("POST", format!("/runs/{run}/decisions")), ("GET", format!("/runs/{run}/replay"))] {
        let (status, said) = app.call(method, &path, question("three", "red", 0)).await;
        assert_eq!((status, code(&said)), (401, "session_ended"), "{method} {path}: {said}");
    }
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    let settled = |request: &str| {
        let d = seen["decisions"].as_array().unwrap().iter().find(|d| d["requestId"] == request).unwrap().clone();
        (d["status"].as_str().unwrap().to_string(), d["settlement"].as_str().unwrap().to_string())
    };
    assert_eq!(settled("one-red"), ("cancelled".into(), "free".into()));
    assert_eq!(settled("one-blue"), ("cancelled".into(), "uncertain".into()), "the company may charge for what it had done");
    assert_eq!(settled("two-red"), ("cancelled".into(), "free".into()));
    assert!(began.elapsed() < Duration::from_secs(5) && seen["status"] == "ended", "{seen}");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(w.engine.count(), 1, "what was waiting its turn was never sent");
}

#[tokio::test]
async fn a_run_that_was_cut_off_goes_on_without_paying_twice() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    app.decide(&run, question("one", "blue", 0)).await;
    app.commit(&run, "one-blue", 1, "h1").await;
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#).after(Duration::from_secs(20)));
    app.call("POST", &format!("/runs/{run}/decisions"), question("two", "blue", 1)).await;
    for _ in 0..100 {
        if w.cloud.count() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // The power goes: the file ends in the middle of a line, and OAIY starts again.
    let path = w.core.run_path(&run).unwrap();
    let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, br#"{"seq":99,"atMs":1,"type":"deci"#).unwrap();
    drop(file);
    let (router, core) = w.restarted();
    let app = Client { app: router.clone(), ..app };
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"hit","arguments":{"target":"left"}}"#));
    let (_, one) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!((one["action"].as_str(), w.cloud.count()), (Some("wait"), 2), "what was answered is answered from what was kept: {one}");
    // The one that was under way may have been charged: it is not sent again until the owner has said.
    let (_, two) = app.decide(&run, question("two", "blue", 1)).await;
    assert_eq!((two["status"].as_str(), two["settlement"].as_str(), code(&two)), (Some("failed"), Some("uncertain"), "interrupted"), "{two}");
    let again = with(question("two", "blue", 1), json!({ "attempt": 2 }));
    let other = with(question("two", "blue", 1), json!({ "requestId": "two-blue-b" }));
    for q in [&again, &other] {
        assert_eq!(code(&app.decide(&run, q.clone()).await.1), "reconcile_first");
    }
    let held = app.is(&run).await["budget"]["heldUsd"].as_f64().unwrap();
    assert!(held > 0.0);
    let settle = json!({ "runId": run, "requestId": "two-blue", "charged": true });
    let (status, said) = send(&router, "POST", "/api/ai/orchestration/charges/settle", Some(OWNER), Some(WINDOW), settle.clone()).await;
    assert_eq!(status, 204, "{said}");
    assert_eq!(send(&router, "POST", "/api/ai/orchestration/charges/settle", Some(OWNER), Some(WINDOW), settle).await.0, 404, "once");
    let (_, two) = app.decide(&run, again).await;
    assert_eq!((two["action"].as_str(), two["attempt"].as_u64()), (Some("hit"), Some(2)), "{two}");
    assert_eq!(w.cloud.count(), 3);
    let budget = app.is(&run).await["budget"].clone();
    assert_eq!(budget["spentUsd"].as_f64().unwrap(), money::to_usd(money::from_usd(held + 0.00012 * 2.0, 1.0).unwrap()), "{budget}");
    // Closed and opened once more: what was written after the cut is read as well.
    drop(core);
    let (router, _core) = w.restarted();
    let app = Client { app: router, ..app };
    let whole = app.is(&run).await;
    assert_eq!((&whole["budget"], whole["decisions"].as_array().unwrap().len()), (&budget, 2), "{whole}");
    assert_eq!(app.decide(&run, question("one", "blue", 0)).await.1["action"], "wait");
}

/// A file that cannot be read may hold what an app spent, so nobody goes on with the limit they had.
#[tokio::test]
async fn a_run_that_cannot_be_read_is_set_aside_and_every_app_asks_again() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    app.decide(&run, question("one", "blue", 0)).await;
    let path = w.core.run_path(&run).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replacen("\"type\":\"sent\"", "\"type\":", 1)).unwrap();
    for _ in 0..2 {
        let (router, core) = w.restarted();
        let (status, said) = Client { app: router, ..app.clone() }.call("GET", "/session", Value::Null).await;
        assert_eq!((status, code(&said)), (401, "session_ended"), "{said}");
        assert!(core.lock().runs.is_empty() && !path.exists() && path.with_extension("jsonl.unreadable").exists());
    }
}

#[test]
fn a_number_is_the_same_when_it_is_read_again() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..20_000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let n = (seed >> 11) as f64 / (1u64 << 53) as f64 * 1e6;
        assert_eq!(serde_json::from_str::<f64>(&json!(n).to_string()).unwrap(), n);
    }
}

#[tokio::test]
async fn a_newer_session_goes_on_with_the_run_its_owner_let_it_have_and_no_other() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    app.decide(&run, question("one", "red", 0)).await;
    app.commit(&run, "one-red", 1, "h1").await;
    let mine = w.duel(1.0).await;
    for path in [format!("/runs/{run}"), format!("/runs/{run}/replay")] {
        assert_eq!(mine.call("GET", &path, Value::Null).await.0, 404, "a session has its own runs alone");
    }
    assert_eq!(mine.call("POST", &format!("/runs/{run}/resume"), Value::Null).await.0, 404);
    let ask = w.asks(with(two_agents(), json!({ "resumeRun": run }))).await;
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!(all["requests"][0]["resumes"]["runId"], json!(run), "the owner is told which: {all}");
    let next = w.let_in(&ask, json!({ "red": engine_agent(), "blue": engine_agent() }), 0.0).await;
    let (status, whole) = next.call("POST", &format!("/runs/{run}/resume"), Value::Null).await;
    assert_eq!((status, whole["stateVersion"].as_u64()), (200, Some(1)), "{whole}");
    let (_, two) = next.decide(&run, question("two", "blue", 1)).await;
    assert_eq!((two["status"].as_str(), two["model"]["answered"].as_str()), (Some("decided"), Some(LOCAL)), "{two}");
    assert_eq!(app.call("GET", &format!("/runs/{run}"), Value::Null).await.0, 404, "it is the newer session's now");
}

/// What each session spent stays its own, and the run has what the newer one may spend.
#[tokio::test]
async fn a_question_asked_again_under_a_newer_session_leaves_what_it_cost_where_it_was() {
    let w = world().await;
    let app = w.duel(0.01).await;
    let run = app.open(json!({ "requestId": "game-1", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "blue" }], "budgetUsd": 0.0045 })).await;
    w.cloud.answers(|_| says(HOSTED, "I would rather not."));
    assert_eq!(code(&app.decide(&run, question("one", "blue", 0)).await.1), "invalid_reply");
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#));
    let ask = w.asks(with(two_agents(), json!({ "resumeRun": run }))).await;
    let next = w.let_in(&ask, json!({ "red": engine_agent(), "blue": company_agent() }), 0.02).await;
    let (_, whole) = next.call("POST", &format!("/runs/{run}/resume"), Value::Null).await;
    assert_eq!((whole["budget"]["spentUsd"].as_f64(), whole["budget"]["leftUsd"].as_f64()), (Some(0.00012), Some(0.02)), "{whole}");
    let (_, d) = next.decide(&run, with(question("one", "blue", 0), json!({ "attempt": 2 }))).await;
    assert_eq!((d["status"].as_str(), d["costUsd"].as_f64()), (Some("decided"), Some(0.00024)), "{d}");
    for client in [&app, &next] {
        assert_eq!(client.call("GET", "/session", Value::Null).await.1["spentUsd"], json!(0.00012));
    }
}

/// A model that is not there is found before anything begins: by its provider's list, or by its provider's silence.
#[tokio::test]
async fn a_model_its_provider_does_not_have_is_given_to_no_agent() {
    let w = world().await;
    w.price(HOSTED, 1.0, 2.0).await;
    let both = approval(json!({ "red": engine_agent(), "blue": company_agent() }), false, 1.0);
    let approve = |ask: String| w.owner("POST", Box::leak(format!("/api/ai/orchestration/requests/{ask}/approve").into_boxed_str()), both.clone());
    let ask = w.asks(two_agents()).await;
    *w.cloud.lists.lock().unwrap() = Some(vec!["big", "big-hosted-mini", "other/small"]);
    let (status, said) = approve(ask.clone()).await;
    assert_eq!((status, code(&said)), (409, "model_unavailable"), "{said}");
    // (listed with its maker's name, or by its dated release, it is there)
    for listed in ["maker/Big-Hosted", "big-hosted-2026-08-01"] {
        *w.cloud.lists.lock().unwrap() = Some(vec!["other", listed]);
        assert_eq!(approve(w.asks(two_agents()).await).await.0, 204, "{listed}");
    }
    let app = w.duel(1.0).await;
    w.cloud.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (status, said) = app.call("POST", "/runs", json!({ "requestId": "g", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red" }, { "id": "blue" }] })).await;
    assert_eq!((status, code(&said)), (409, "model_unavailable"), "{said}");
    assert_eq!(w.engine.count() + w.cloud.count(), 0);
}

/// What a provider answers an error with can repeat the question, the key or its address.
#[tokio::test]
async fn a_providers_own_words_for_a_failure_are_neither_told_nor_kept() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let secret = json!([{ "id": "tip", "to": ["blue"], "data": "the-private-phrase" }]);
    for (i, status) in [400, 401, 429, 500].into_iter().enumerate() {
        w.cloud.answers(move |body| Reply { status, body: json!({ "error": { "message": format!("sk-12...89 may not ask {body}") } }), after: Duration::ZERO });
        let (_, d) = app.decide(&run, with(question(&format!("s{i}"), "blue", 0), json!({ "visibleEvents": secret }))).await;
        let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
        let why = seen["decisions"][i]["error"]["message"].as_str().unwrap();
        assert!(why.contains("A company") && why.contains(&status.to_string()), "{seen}");
        assert!(!d.to_string().contains("A company"), "whose model it was is its owner's to know: {d}");
        for told in [&d, &seen] {
            assert!(!told.to_string().contains("private-phrase") && !told.to_string().contains("sk-12"), "{told}");
        }
    }
    w.cloud.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, d) = app.decide(&run, question("gone", "blue", 0)).await;
    assert!(!d.to_string().contains("127.0.0.1"), "{d}");
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    assert!(!seen.to_string().contains("private-phrase"), "{seen}");
    assert!(!std::fs::read_to_string(w.core.run_path(&run).unwrap()).unwrap().contains("sk-12"));
}

#[tokio::test]
async fn an_app_has_only_so_many_questions_under_way() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    w.engine.answers(|_| says(LOCAL, r#"{"action":"wait"}"#).after(Duration::from_secs(20)));
    let mut said = Vec::new();
    for i in 0..70 {
        said.push(app.call("POST", &format!("/runs/{run}/decisions"), question(&format!("s{i}"), "red", 0)).await);
    }
    assert_eq!(said.iter().filter(|(status, _)| *status == 200).count(), 64);
    assert!(said[64..].iter().all(|(status, d)| *status == 429 && code(d) == "too_many_at_once"));
    app.call("POST", &format!("/runs/{run}/cancel"), json!({})).await;
    let other = app.open(json!({ "requestId": "game-2", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red" }] })).await;
    w.engine.answers(|_| says(LOCAL, r#"{"action":"wait"}"#));
    assert_eq!(app.decide(&other, question("a", "red", 0)).await.1["status"], "decided", "what was stopped is under way no more");
}

#[tokio::test]
async fn only_an_action_that_was_allowed_comes_back_and_only_from_the_model_that_was_asked() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let hit = |arguments: Value| json!({ "action": "hit", "arguments": arguments }).to_string();
    let bad: Vec<(&str, Reply)> = vec![
        ("invalid_reply", says(HOSTED, "I would rather wait.")),
        ("invalid_reply", says(HOSTED, r#"{"action":"fly"}"#)),
        ("invalid_reply", says(HOSTED, &hit(json!({ "target": "up" })))),
        ("invalid_reply", says(HOSTED, &hit(json!({})))),
        ("invalid_reply", says(HOSTED, &hit(json!({ "target": "left", "force": 9 })))),
        ("invalid_reply", says(HOSTED, &hit(json!({ "target": "left", "why": "because" })))),
        ("invalid_reply", says(HOSTED, r#"{"action":"wait"} {"action":"hit","arguments":{"target":"left"}}"#)),
        ("output_too_large", says(HOSTED, r#"{"action":"wait"}"#).with("/choices/0/finish_reason", json!("length"))),
        ("refused_by_model", says(HOSTED, "").with("/choices/0/finish_reason", json!("content_filter"))),
        ("model_mismatch", says("cheap-hosted", r#"{"action":"wait"}"#)),
        ("model_mismatch", says("big-hosted-mini", r#"{"action":"wait"}"#)),
        ("model_unreported", says(HOSTED, r#"{"action":"wait"}"#).with("/model", Value::Null)),
    ];
    let count = bad.len();
    for (i, (why, reply)) in bad.into_iter().enumerate() {
        let mut reply = Some(reply);
        w.cloud.answers(move |_| reply.take().unwrap());
        let (_, d) = app.decide(&run, question(&format!("s{i}"), "blue", 0)).await;
        assert_eq!((code(&d), d["status"].as_str(), d["action"].as_str()), (why, Some("failed"), None), "{i}: {d}");
        assert_eq!(d["settlement"], "settled", "it was answered, so it is paid for: {d}");
        assert!(!d.to_string().contains("rather wait"), "the model's own words are not passed on: {d}");
    }
    assert_eq!(app.is(&run).await["budget"]["spentUsd"], json!(0.00012 * count as f64));
    // The engine is asked for the approved model alone: another one chosen since is not used in its place.
    w.engine.answers(|_| says("other-local", r#"{"action":"wait"}"#));
    assert_eq!(code(&app.decide(&run, question("e", "red", 0)).await.1), "model_mismatch");
}

#[tokio::test]
async fn what_a_call_cost_is_known_or_stays_held() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let cases: Vec<(&str, &str, Reply, Value)> = vec![
        ("nothing is said of its tokens", "uncertain", says(HOSTED, r#"{"action":"wait"}"#).with("/usage", Value::Null), json!({})),
        ("it is not answered in time", "uncertain", says(HOSTED, "").after(Duration::from_secs(5)), json!({ "timeoutSeconds": 1 })),
        ("the company's server falls over", "uncertain", Reply { status: 502, body: json!({ "error": "bad gateway" }), after: Duration::ZERO }, json!({})),
        ("the company turns it down", "settled", Reply { status: 429, body: json!({ "error": "slow down" }), after: Duration::ZERO }, json!({})),
    ];
    for (i, (what, settlement, reply, more)) in cases.into_iter().enumerate() {
        let mut reply = Some(reply);
        w.cloud.answers(move |_| reply.take().unwrap());
        let before = app.is(&run).await["budget"]["heldUsd"].as_f64().unwrap();
        let (_, d) = app.decide(&run, with(question(&format!("s{i}"), "blue", 0), more)).await;
        assert_eq!(d["settlement"], settlement, "{what}: {d}");
        assert_eq!(d["costUsd"], json!(0.0), "{what}");
        let after = app.is(&run).await["budget"]["heldUsd"].as_f64().unwrap();
        assert_eq!(after > before, settlement == "uncertain", "{what}: {before} {after}");
    }
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!(all["sessions"][0]["uncertain"].as_array().unwrap().len(), 3, "{all}");
    // Turned down, it may be asked again under its own name.
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#));
    let (_, d) = app.decide(&run, with(question("s3", "blue", 0), json!({ "attempt": 2 }))).await;
    assert_eq!((d["status"].as_str(), d["attempt"].as_u64()), (Some("decided"), Some(2)), "{d}");
    // Its server gone altogether: nothing was asked, nothing is held.
    w.cloud.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, d) = app.decide(&run, question("gone", "blue", 0)).await;
    assert_eq!((code(&d), d["heldUsd"].as_f64()), ("provider_unreachable", Some(0.0)), "{d}");
}

#[tokio::test]
async fn a_step_is_decided_on_one_state_and_a_late_answer_changes_nothing() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    for agent in ["red", "blue"] {
        assert_eq!(app.decide(&run, question("one", agent, 5)).await.0, 200);
    }
    app.commit(&run, "one-red", 6, "h6").await;
    // Blue decided on the same state as Red: its answer still holds after Red's was put into effect.
    assert_eq!(app.commit(&run, "one-blue", 6, "h").await.0, 409, "the state is at 6 already");
    assert_eq!(app.commit(&run, "one-blue", 7, "h7").await.0, 200);
    let refused = [(question("two", "red", 6), "stale_state"), (question("one", "red", 5), ""), (with(question("one", "red", 7), json!({ "requestId": "x" })), "already_committed")];
    for (q, why) in refused {
        let (_, said) = app.decide(&run, q).await;
        assert_eq!(code(&said), why, "{said}");
    }
    app.decide(&run, question("two", "red", 7)).await;
    app.decide(&run, question("three", "blue", 8)).await;
    let (status, said) = app.commit(&run, "two-red", 9, "h9").await;
    assert_eq!((status, code(&said), said["error"]["stateVersion"].as_u64()), (409, "stale_state", Some(8)), "the app went on to another step: {said}");
    // Turned down by the app's rules, the turn is free to be asked for again.
    let reject = json!({ "requestId": "three-blue", "outcome": "rejected" });
    assert_eq!(app.call("POST", &format!("/runs/{run}/commits"), reject).await.0, 200);
    let (_, d) = app.decide(&run, with(question("three", "blue", 8), json!({ "requestId": "three-blue-b" }))).await;
    assert_eq!(d["status"], "decided", "{d}");
}

#[tokio::test]
async fn a_run_on_this_computers_models_never_calls_a_company() {
    let w = world().await;
    let ask = w.asks(with(two_agents(), json!({ "agents": [{ "id": "red", "wants": { "where": "local" } }, { "id": "blue" }] }))).await;
    w.price(HOSTED, 1.0, 2.0).await;
    let approve = format!("/api/ai/orchestration/requests/{ask}/approve");
    let (status, said) = w.owner("POST", &approve, approval(json!({ "red": company_agent(), "blue": engine_agent() }), true, 1.0)).await;
    assert_eq!((status, code(&said)), (409, "not_local"), "{said}");
    let app = w.let_in(&ask, json!({ "red": engine_agent(), "blue": engine_agent() }), 1.0).await;
    let run = app.opens().await;
    let (_, d) = app.decide(&run, question("one", "red", 0)).await;
    assert_eq!((d["status"].as_str(), d["costUsd"].as_f64()), (Some("decided"), Some(0.0)), "{d}");
    // The engine is gone: the run stops there. Nothing takes its place.
    w.engine.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, d) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!(code(&d), "model_unavailable", "{d}");
    assert_eq!(w.cloud.count(), 0);
}

/// The owner's order for `work`.
async fn order(w: &World, work: &str, models: Value) -> (u16, Value) {
    w.owner("POST", "/api/ai/orchestration/routes", json!({ "work": work, "models": models })).await
}

/// The app says what the work is; which model does it is OAIY's to say, question by question.
#[tokio::test]
async fn a_question_goes_to_the_first_model_in_the_owners_order_that_takes_it() {
    let w = world().await;
    let (status, said) = order(&w, "everyday", json!([company_agent(), engine_agent()])).await;
    assert_eq!((status, code(&said)), (409, "price_missing"), "{said}");
    w.price(HOSTED, 1.0, 2.0).await;
    assert_eq!(order(&w, "everyday", json!([company_agent(), engine_agent()])).await.0, 204);
    let ask = w.asks(two_agents()).await;
    assert_eq!(w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(json!({}), true, 1.0)).await.0, 204);
    let (_, said) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
    let app = Client { app: w.app.clone(), token: said["token"].as_str().unwrap().into(), origin: Some(PAGE) };
    let run = app.opens().await;
    let answered = |d: &Value| (d["status"].as_str().unwrap().to_string(), d["model"]["answered"].as_str().unwrap_or("").to_string(), d["model"]["where"].as_str().unwrap_or("").to_string());
    let by = |status: &str, model: &str, place: &str| (status.to_string(), model.to_string(), place.to_string());
    let (_, d) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!(answered(&d), by("decided", HOSTED, "cloud"), "{d}");
    // Turned down there, which costs nothing, it goes to the next; and the owner is told why.
    w.cloud.answers(|_| Reply { status: 429, body: json!({ "error": "slow down" }), after: Duration::ZERO });
    let (_, d) = app.decide(&run, question("two", "blue", 0)).await;
    assert_eq!((answered(&d), d["settlement"].as_str(), d["heldUsd"].as_f64()), (by("decided", LOCAL, "local"), Some("free"), Some(0.0)), "{d}");
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    assert_eq!((seen["decisions"][1]["passed"][0]["model"].as_str(), seen["decisions"][1]["provider"].as_str()), (Some(HOSTED), Some("OAIY engine")), "{seen}");
    // One it may have been charged for is not put to another model behind the owner's back.
    w.cloud.answers(|_| Reply { status: 502, body: json!({}), after: Duration::ZERO });
    let (_, d) = app.decide(&run, question("three", "blue", 0)).await;
    assert_eq!((code(&d), d["settlement"].as_str(), w.engine.count()), ("provider_failed", Some("uncertain"), 1), "{d}");
    // The order is changed: the next question goes by it, with nothing asked of the app or its owner again.
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait"}"#));
    assert_eq!(order(&w, "everyday", json!([engine_agent(), company_agent()])).await.0, 204);
    let (_, d) = app.decide(&run, question("four", "blue", 0)).await;
    assert_eq!(answered(&d), by("decided", LOCAL, "local"), "{d}");
    // A call has the engine: the company takes the question rather than leaving it to wait.
    w.engine.answers(|_| Reply { status: 503, body: json!({ "error": { "code": "busy" } }), after: Duration::ZERO });
    let (_, d) = app.decide(&run, question("five", "blue", 0)).await;
    assert_eq!((answered(&d), d["costUsd"].as_f64()), (by("decided", HOSTED, "cloud"), Some(0.00012)), "{d}");
    // Neither takes it: its owner sees what each of them said, and the app only that nothing could.
    w.cloud.server.abort();
    w.engine.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, d) = app.decide(&run, question("six", "blue", 0)).await;
    assert!(d["heldUsd"] == json!(0.0) && d["error"]["message"].as_str().unwrap().starts_with("OAIY has no model that can take this now"), "{d}");
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    let why = seen["decisions"][5]["error"]["message"].as_str().unwrap();
    assert!(why.contains("A company could not be reached") && why.contains("; "), "{seen}");
    // Neither the owner's providers, nor where anything is, nor a model that did not answer is in anything the app can see.
    let all = app.is(&run).await.to_string();
    assert!(!all.contains("A company") && !all.contains("127.0.0.1") && !all.contains("OAIY engine"), "{all}");
    // Kept as it was: read again, the record says the same.
    let (router, core) = w.restarted();
    assert_eq!(core.overview(&w.ai)["routes"], w.core.overview(&w.ai)["routes"]);
    let again = Client { app: router, ..app.clone() }.is(&run).await;
    assert_eq!(again["decisions"], app.is(&run).await["decisions"]);
}

/// The owner's other computer with OAIY, paired with this one: its engine is one of the models to choose, answers with the
/// model it has whichever that is, costs nothing, and is passed over while it is busy or away.
#[tokio::test]
async fn a_paired_computers_engine_takes_questions_like_this_ones() {
    use crate::network::store::Role;
    use crate::network::tests::{gone, node, pair};
    const NEAR: &str = "the-other-ones-model";
    let w = world().await;
    let near = Model::new(NEAR, |_| says(NEAR, r#"{"action":"wait"}"#)).await;
    let (here, other) = (node("primary", Role::Primary, None).await, node("worker", Role::Worker, Some(near.base.clone())).await);
    let id = pair(&here, &other).await;
    let provider = format!("oaiy-network:{id}");
    let way = json!({ "provider": provider });
    // Not switched on here, there is no such computer to choose.
    assert_eq!(code(&order(&w, "everyday", json!([way])).await.1), "model_unavailable");
    NETWORK.with(|n| *n.borrow_mut() = Some(here.clone()));

    let choice = |all: Value| all["choices"].as_array().unwrap().iter().find(|c| c["provider"] == json!(provider)).cloned().unwrap();
    let shown = choice(w.owner("GET", "/api/ai/orchestration?choices=true", Value::Null).await.1);
    assert_eq!((&shown["name"], &shown["model"], &shown["available"]), (&json!("the worker"), &json!(NEAR), &json!(true)), "{shown}");
    assert_eq!(shown["destination"], json!({ "kind": "network", "host": "the worker" }));

    // It needs no price, and stands before this computer's engine.
    let (status, said) = order(&w, "everyday", json!([way, { "provider": "oaiy-engine" }])).await;
    assert_eq!(status, 204, "{said}");
    let ask = w.asks(json!({
        "schemaVersion": 1, "app": { "id": "duel", "name": "Duel" }, "purpose": "Two models play each other.",
        "agents": [{ "id": "red", "wants": { "where": "local" } }, { "id": "blue" }],
    })).await;
    let app = w.let_in(&ask, json!({}), 0.0).await;
    let run = app.opens().await;
    let (_, said) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!((&said["status"], &said["model"]), (&json!("decided"), &json!({ "asked": NEAR, "answered": NEAR, "where": "network" })), "{said}");
    assert_eq!(said["costUsd"], json!(0.0));
    assert!(near.heard().contains(r#""reasoning_effort":"none""#), "{}", near.heard());
    // What was asked to stay on this computer does, whatever the order says.
    let (_, said) = app.decide(&run, question("one", "red", 0)).await;
    assert_eq!(said["model"]["answered"], LOCAL, "{said}");
    assert_eq!((near.count(), w.engine.count()), (1, 1));
    let (status, said) = w.owner("POST", &format!("/api/ai/orchestration/sessions/{}/routes", w.core.lock().sessions[0].id), json!({ "agents": { "red": way } })).await;
    assert_eq!((status, code(&said)), (409, "not_local"));

    // A call has its engine: the next model takes the question.
    near.answers(|_| Reply { status: 503, body: json!({ "error": "busy" }), after: Duration::ZERO });
    let (_, said) = app.decide(&run, question("two", "blue", 0)).await;
    assert_eq!(said["model"]["answered"], LOCAL, "{said}");
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    assert!(seen.to_string().contains("the worker's engine is taken by something that comes first"), "{seen}");

    // Switched off, it is passed over too, and the page says why.
    near.answers(|_| says(NEAR, r#"{"action":"wait"}"#));
    gone(&here, &other, &id).await;
    let (_, said) = app.decide(&run, question("three", "blue", 0)).await;
    assert_eq!(said["model"]["answered"], LOCAL, "{said}");
    let shown = choice(w.owner("GET", "/api/ai/orchestration?choices=true", Value::Null).await.1);
    assert_eq!((&shown["available"], &shown["why"], near.count()), (&json!(false), &json!("the worker does not answer"), 2), "{shown}");
    NETWORK.with(|n| *n.borrow_mut() = None);
}

/// Two agents asked at once are answered by two of the owner's computers at once, unless the owner said to wait for the
/// first; and a company is not paid to save a wait.
#[tokio::test]
async fn questions_asked_at_once_are_shared_out_among_the_owners_computers() {
    use crate::network::store::Role;
    use crate::network::tests::{node, pair};
    const NEAR: &str = "the-other-ones-model";
    let slow = |model: &'static str| move |_: &Value| says(model, r#"{"action":"wait"}"#).after(Duration::from_millis(400));
    let w = world().await;
    let near = Model::new(NEAR, slow(NEAR)).await;
    w.engine.answers(slow(LOCAL));
    w.price(HOSTED, 1.0, 2.0).await;
    let (here, other) = (node("primary-shares", Role::Primary, None).await, node("worker-shares", Role::Worker, Some(near.base.clone())).await);
    let id = pair(&here, &other).await;
    NETWORK.with(|n| *n.borrow_mut() = Some(here.clone()));
    let models = json!([engine_agent(), company_agent(), { "provider": format!("oaiy-network:{id}") }]);
    assert_eq!(order(&w, "everyday", models.clone()).await.0, 204);
    let ask = w.asks(json!({
        "schemaVersion": 1, "app": { "id": "duel", "name": "Duel" }, "purpose": "Two models play each other.",
        "agents": [{ "id": "red" }, { "id": "blue" }, { "id": "home", "wants": { "where": "local" } }, { "id": "den", "wants": { "where": "local" } }],
    })).await;
    assert_eq!(w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(json!({}), true, 1.0)).await.0, 204);
    let (_, said) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
    let app = Client { app: w.app.clone(), token: said["token"].as_str().unwrap().into(), origin: Some(PAGE) };
    let run = app.open(json!({ "requestId": "game-1", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red" }, { "id": "blue" }, { "id": "home" }, { "id": "den" }] })).await;
    let both = |step: &'static str, agents: [&'static str; 2]| {
        let (app, run) = (app.clone(), run.clone());
        async move {
            let began = std::time::Instant::now();
            let (a, b) = tokio::join!(app.decide(&run, question(step, agents[0], 0)), app.decide(&run, question(step, agents[1], 0)));
            let mut by = [a, b].map(|(_, d)| d["model"]["answered"].as_str().unwrap_or("nobody").to_string());
            by.sort();
            (by, began.elapsed())
        }
    };
    let (by, took) = both("one", ["red", "blue"]).await;
    assert_eq!(by, [LOCAL, NEAR]);
    assert!(took < Duration::from_millis(750), "both at once: {took:?}");
    // The other one is slow this time: it gives the question back while there is time for the first to answer it.
    near.answers(move |_: &Value| says(NEAR, r#"{"action":"wait"}"#).after(Duration::from_secs(20)));
    let short = |agent| with(question("slow", agent, 0), json!({ "timeoutSeconds": 4 }));
    let (a, b) = tokio::join!(app.decide(&run, short("red")), app.decide(&run, short("blue")));
    assert_eq!([&a.1["model"]["answered"], &b.1["model"]["answered"]], [&json!(LOCAL), &json!(LOCAL)], "{} {}", a.1, b.1);
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    assert_eq!(seen.to_string().matches("took too long").count(), 1, "{seen}");
    // Two that must stay here wait for this computer.
    let (by, _) = both("two", ["home", "den"]).await;
    assert_eq!(by, [LOCAL, LOCAL]);
    // The owner would rather wait for the first.
    let (status, said) = w.owner("POST", "/api/ai/orchestration/routes", json!({ "work": "everyday", "models": models, "waits": true })).await;
    assert_eq!(status, 204, "{said}");
    let (by, _) = both("three", ["red", "blue"]).await;
    assert_eq!((by, w.cloud.count()), ([LOCAL.to_string(), LOCAL.to_string()], 0));
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!((&all["routes"][0]["waits"], w.core.overview(&w.ai)["routes"] == w.restarted().1.overview(&w.ai)["routes"]), (&json!(true), true));
    NETWORK.with(|n| *n.borrow_mut() = None);
}

/// A program of the owner's that is not running is said to be, before any question goes to it.
#[tokio::test]
async fn a_server_that_is_not_running_is_no_choice() {
    let w = world().await;
    let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap();
    w.ai.providers.lock().unwrap().upsert(serde_json::from_value(json!({ "id": "mine", "name": "My server", "baseUrl": format!("http://{gone}"), "allowLocal": true, "model": "mine" })).unwrap()).unwrap();
    let (_, all) = w.owner("GET", "/api/ai/orchestration?choices=true", Value::Null).await;
    let of = |id: &str| all["choices"].as_array().unwrap().iter().find(|c| c["provider"] == id).cloned().unwrap();
    assert_eq!((&of("mine")["available"], &of("company")["available"]), (&json!(false), &json!(true)), "{all}");
    assert!(of("mine")["why"].as_str().unwrap().contains("is it running?"), "{all}");
}

/// `localhost` has two addresses, and a program such as Ollama listens at the second alone.
#[tokio::test]
async fn a_server_is_found_at_whichever_address_of_its_name_it_listens() {
    let there = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    assert!(super::binding::is_there(&format!("http://localhost:{}/v1", there.local_addr().unwrap().port())).await);
}

/// One computer's models share its memory, whichever program runs them: they take turns.
#[tokio::test]
async fn what_runs_on_one_computer_takes_turns() {
    use crate::network::store::Role;
    use crate::network::tests::{node, pair};
    let at = |base: &str| super::work::lane_of(&super::binding::Way { provider: "mine".into(), provider_name: "Mine".into(), model: "m".into(), base_url: base.into(), destination: super::binding::Destination::Network { host: "x".into() } }).0;
    assert_eq!(at("http://192.168.77.5:11434/v1"), at("http://192.168.77.5:1234/v1"));
    assert_ne!(at("http://192.168.77.5:11434/v1"), at("http://192.168.77.6:11434/v1"));
    // This computer by its address on the network, and (as these two "computers" are one) a paired one by its own.
    assert_eq!(at("http://127.0.0.1:11434/v1"), "this computer");
    let (here, other) = (node("primary-turns", Role::Primary, None).await, node("worker-turns", Role::Worker, None).await);
    let id = pair(&here, &other).await;
    NETWORK.with(|n| *n.borrow_mut() = Some(here));
    assert_eq!(at("http://127.0.0.1:11434/v1"), format!("oaiy-network:{id}"));
}

#[tokio::test]
async fn an_order_never_reaches_past_what_the_app_was_approved_for() {
    let w = world().await;
    w.price(HOSTED, 1.0, 2.0).await;
    // Careful work goes to a company first, everyday work stays here, and quick work goes the way everyday work does.
    assert_eq!(order(&w, "careful", json!([company_agent(), engine_agent()])).await.0, 204);
    let agents = json!([{ "id": "red", "wants": { "work": "careful", "where": "local" } }, { "id": "blue", "wants": { "work": "careful" } }, { "id": "green", "wants": { "work": "quick" } }]);
    let asks = || w.asks(with(two_agents(), json!({ "agents": agents })));
    let enter = |ask: String, cloud: bool, ceiling: f64| {
        let w = &w;
        async move {
            let (status, said) = w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(json!({}), cloud, ceiling)).await;
            assert_eq!(status, 204, "{said}");
            let (_, said) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
            Client { app: w.app.clone(), token: said["token"].as_str().unwrap().into(), origin: Some(PAGE) }
        }
    };
    let models = |app: Client| async move {
        let run = app.open(json!({ "requestId": "g", "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "red" }, { "id": "blue" }, { "id": "green" }] })).await;
        let mut by = Vec::new();
        for agent in ["red", "blue", "green"] {
            let (_, d) = app.decide(&run, question("one", agent, 0)).await;
            by.push(d["model"]["answered"].as_str().unwrap_or("none").to_string());
        }
        by
    };
    assert_eq!(models(enter(asks().await, true, 1.0).await).await, [LOCAL, HOSTED, LOCAL]);
    assert_eq!(models(enter(asks().await, false, 1.0).await).await, [LOCAL, LOCAL, LOCAL], "not let out of this computer");
    assert_eq!(models(enter(asks().await, true, 0.0001).await).await, [LOCAL, LOCAL, LOCAL], "what is left would not pay for it");
    assert_eq!(w.cloud.count(), 1);
    // A company alone in the order: an app that may not be sent there is not let in on a promise nobody can keep.
    assert_eq!(order(&w, "careful", json!([company_agent()])).await.0, 204);
    let ask = asks().await;
    let (status, said) = w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(json!({}), true, 1.0)).await;
    assert_eq!((status, code(&said)), (409, "model_unavailable"), "red has to stay here: {said}");

    // The app has no say in it: it cannot name a model, nor is it told which it would get.
    for wish in [json!({ "model": HOSTED }), json!({ "provider": "company" }), json!({ "where": "cloud" })] {
        let named = with(two_agents(), json!({ "agents": [{ "id": "red", "wants": wish }] }));
        assert_eq!(send(&w.app, "POST", "/api/orchestration/requests", None, Some(PAGE), named).await.0, 400);
    }
    assert_eq!(order(&w, "careful", json!([])).await.0, 204);
    let app = enter(asks().await, false, 1.0).await;
    let (_, session) = app.call("GET", "/session", Value::Null).await;
    assert_eq!(session["agents"][0], json!({ "id": "red", "label": "red", "work": "careful", "where": "local" }));
    assert!(!session.to_string().contains(LOCAL) && !session.to_string().contains(HOSTED), "{session}");
}

#[tokio::test]
async fn the_owner_routes_an_app_that_is_let_in_another_way_without_its_asking_again() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let (_, all) = w.owner("GET", "/api/ai/orchestration?choices=true", Value::Null).await;
    assert_eq!(all["choices"].as_array().map(Vec::len), Some(2), "{all}");
    let id = all["sessions"][0]["id"].as_str().unwrap();
    let path = format!("/api/ai/orchestration/sessions/{id}/routes");
    let (_, d) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!(d["model"]["answered"], HOSTED);
    assert_eq!(w.owner("POST", &path, json!({ "agents": { "red": company_agent() } })).await.0, 204);
    for (agent, model) in [("red", HOSTED), ("blue", LOCAL)] {
        let (_, d) = app.decide(&run, question("two", agent, 0)).await;
        assert_eq!(d["model"]["answered"], model, "{d}");
    }
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    let agents = &all["sessions"][0]["agents"];
    assert_eq!((agents[0]["pinned"]["model"].as_str(), agents[1]["pinned"].is_null(), agents[1]["last"]["model"].as_str()), (Some(HOSTED), true, Some(LOCAL)), "{all}");
    assert_eq!(code(&w.owner("POST", &path, json!({ "agents": { "green": engine_agent() } })).await.1), "invalid_request");

    // Taken away from the company while five questions wait for it: the four that have left are answered, the fifth stays.
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait","arguments":{}}"#).after(Duration::from_millis(300)));
    let before = w.cloud.count();
    let asked = (0..5).map(|n| question(&format!("late-{n}"), "red", 0));
    let asking = futures_util::future::join_all(asked.map(|q| app.decide(&run, q)));
    let taken = async {
        for _ in 0..200 {
            if w.cloud.count() == before + 4 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!((w.owner("POST", &path, json!({})).await.0, w.cloud.count()), (204, before + 4));
    };
    let (said, _) = tokio::join!(asking, taken);
    let why = said.iter().filter(|(_, d)| d["status"] == "failed").map(|(_, d)| code(d)).collect::<Vec<_>>();
    assert_eq!((why, w.cloud.count()), (vec!["model_unavailable"], before + 4), "{said:?}");
    app.call("POST", "/session/end", json!({})).await;
    assert_eq!(w.owner("POST", &path, json!({})).await.0, 404, "an app that is out is not routed");
}

/// To stop using a model, none has to be there to take its place.
#[tokio::test]
async fn what_the_owner_takes_away_counts_whether_or_not_another_model_can_take_over() {
    let w = world().await;
    w.price(HOSTED, 1.0, 2.0).await;
    assert_eq!(order(&w, "everyday", json!([company_agent()])).await.0, 204);
    let ask = w.asks(two_agents()).await;
    assert_eq!(w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/approve"), approval(json!({ "red": engine_agent() }), true, 1.0)).await.0, 204);
    let (_, said) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
    let app = Client { app: w.app.clone(), token: said["token"].as_str().unwrap().into(), origin: Some(PAGE) };
    let run = app.opens().await;
    assert_eq!(app.decide(&run, question("one", "blue", 0)).await.1["status"], "decided");
    // Red's own model is off too, which is no reason to go on sending Blue's questions out.
    w.engine.server.abort();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    let path = format!("/api/ai/orchestration/sessions/{}/routes", all["sessions"][0]["id"].as_str().unwrap());
    let (status, said) = w.owner("POST", &path, json!({ "agents": { "red": engine_agent() }, "cloud": false })).await;
    assert_eq!(status, 204, "{said}");
    assert_eq!(code(&app.decide(&run, question("two", "blue", 0)).await.1), "model_unavailable");
    assert_eq!(w.cloud.count(), 1);
    // A model that is not there is not given to an agent anew; what was taken away in the same change is gone all the same.
    assert_eq!(w.owner("POST", &path, json!({ "agents": { "blue": company_agent() }, "cloud": true })).await.0, 204);
    let (status, said) = w.owner("POST", &path, json!({ "agents": { "red": engine_agent() } })).await;
    assert_eq!((status, code(&said)), (409, "model_unavailable"));
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!((&all["sessions"][0]["cloud"], &all["sessions"][0]["agents"][1]["pinned"]), (&json!(false), &Value::Null), "{all}");
}

/// A call that is stopped can be about to leave at that very moment, waiting for the lock the stopping holds. Its question
/// stays stopped, and nothing stays held for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_that_is_stopped_as_it_leaves_never_comes_back() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let session = w.core.lock().sessions[0].clone();
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait","arguments":{}}"#).after(Duration::from_secs(5)));
    for round in 0..20 {
        let run = app.open(json!({ "requestId": format!("game-{round}"), "appId": "duel", "schemaVersion": 1, "agents": [{ "id": "blue" }] })).await;
        w.core.decide(&w.ai, &session, &run, serde_json::from_value(question("one", "blue", 0)).unwrap(), 1).unwrap();
        {
            let mut inner = w.core.lock();
            std::thread::sleep(Duration::from_millis(20));
            w.core.stop_run(&mut inner, &run, super::run::Why::Cancelled).unwrap();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        let after = app.is(&run).await;
        assert_eq!(after["decisions"][0]["status"], "cancelled", "round {round}: {after}");
    }
}

/// A run can be gone on with by a newer session while the older one is still let in, with questions waiting.
#[tokio::test]
async fn an_app_that_is_put_out_asks_nothing_more_in_a_run_another_session_goes_on_with() {
    let w = world().await;
    let old = w.duel(1.0).await;
    let run = old.opens().await;
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait","arguments":{}}"#).after(Duration::from_millis(300)));
    for i in 0..6 {
        assert_eq!(old.call("POST", &format!("/runs/{run}/decisions"), question(&format!("s{i}"), "blue", 0)).await.0, 200);
    }
    let ask = w.asks(with(two_agents(), json!({ "resumeRun": run }))).await;
    let new = w.let_in(&ask, json!({ "red": engine_agent(), "blue": company_agent() }), 1.0).await;
    assert_eq!(new.call("POST", &format!("/runs/{run}/resume"), json!({})).await.0, 200);
    let left = w.cloud.count();
    assert_eq!(old.call("POST", "/session/end", json!({})).await.0, 204);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let after = new.is(&run).await;
    assert_eq!((w.cloud.count(), after["status"].as_str()), (left, Some("open")), "{after}");
    assert!(after["decisions"].as_array().unwrap().iter().all(|d| d["status"] == "cancelled"), "{after}");
    // What had left may have been charged for: the owner's page has it, under the app that asked.
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!((all["sessions"][1]["uncertain"].as_array().map(Vec::len), all["sessions"][0]["uncertain"].as_array().map(Vec::len)), (Some(left), Some(0)), "{all}");
}

/// A model can say it used more than was asked of it. What waits then finds nothing left, whatever was held for it.
#[tokio::test]
async fn nothing_leaves_once_the_limit_was_passed() {
    let w = world().await;
    let app = w.duel(0.1).await;
    let run = app.opens().await;
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"wait","arguments":{}}"#).with("/usage", json!({ "prompt_tokens": 100_000, "completion_tokens": 10 })).after(Duration::from_millis(200)));
    let asked = futures_util::future::join_all((0..5).map(|i| app.decide(&run, question(&format!("s{i}"), "blue", 0)))).await;
    let refused = asked.iter().filter(|(_, d)| d["status"] == "failed").map(|(_, d)| code(d)).collect::<Vec<_>>();
    assert_eq!((refused, w.cloud.count()), (vec!["over_budget"], 4), "{asked:?}");
}

/// Only so many sessions are kept, but never at the price of a charge the owner has yet to settle.
#[tokio::test]
async fn a_session_with_an_unsettled_charge_is_kept_until_it_is_settled() {
    let w = world().await;
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    w.cloud.answers(|_| Reply { status: 408, body: json!({}), after: Duration::ZERO });
    let (_, d) = app.decide(&run, question("one", "blue", 0)).await;
    assert_eq!((code(&d), d["settlement"].as_str()), ("provider_failed", Some("uncertain")), "one it gave up on half way may be charged for: {d}");
    app.call("POST", "/session/end", json!({})).await;
    let many = |round: u32| {
        let mut inner = w.core.lock();
        for i in 0..120 {
            let more = Session { id: format!("more-{round}-{i}"), ..inner.sessions[0].clone() };
            inner.sessions.push(more);
        }
        w.core.save_sessions(&mut inner).unwrap();
        (inner.sessions.len(), inner.sessions[0].id.starts_with("more-"))
    };
    assert_eq!(many(1), (super::KEEP_SESSIONS, false));
    assert_eq!(w.owner("POST", "/api/ai/orchestration/charges/settle", json!({ "runId": run, "requestId": "one-blue", "charged": false })).await.0, 204);
    assert_eq!(many(2), (super::KEEP_SESSIONS, true));
}

#[test]
fn an_agent_kept_by_an_older_oaiy_stays_on_this_computer() {
    let kept: super::binding::Binding = serde_json::from_value(json!({ "agent": "red", "label": "Red", "provider": "company", "model": HOSTED })).unwrap();
    assert!(kept.local && kept.pinned.is_none());
}

/// The owner's question goes the way an app's does, and what it was let in for ends with the last answer.
#[tokio::test]
async fn the_owner_puts_one_question_to_two_models_at_once() {
    let w = world().await;
    w.price(HOSTED, 1.0, 2.0).await;
    w.engine.answers(|_| says(LOCAL, r#"{"action":"answer","arguments":{"choice":"tea"}}"#));
    w.cloud.answers(|_| says(HOSTED, r#"{"action":"answer","arguments":{"choice":"coffee","reason":"It wakes you."}}"#).after(Duration::from_millis(100)));
    let ask = |body: Value| w.owner("POST", "/api/ai/orchestration/trial", body);
    let (status, said) = ask(json!({ "question": "Tea or coffee?", "answers": ["tea", " coffee", "tea"], "models": [null, company_agent()], "ceilingUsd": 0.5 })).await;
    assert_eq!(status, 200, "{said}");
    let run = said["runId"].as_str().unwrap();
    let mut all = Value::Null;
    for _ in 0..100 {
        all = w.owner("GET", "/api/ai/orchestration", Value::Null).await.1;
        if all["sessions"][0]["live"] == false {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!((all["sessions"][0]["live"].as_bool(), all["sessions"][0]["from"]["kind"].as_str()), (Some(false), Some("own")), "{all}");
    let (_, seen) = w.owner("GET", &format!("/api/ai/orchestration/runs/{run}"), Value::Null).await;
    let said = seen["decisions"].as_array().unwrap().iter().map(|d| (d["model"]["answered"].as_str().unwrap(), d["arguments"]["choice"].as_str().unwrap())).collect::<Vec<_>>();
    assert_eq!(said, [(LOCAL, "tea"), (HOSTED, "coffee")], "{seen}");
    // Where the limit has no room for all of them, none is asked.
    let asked = w.engine.count() + w.cloud.count();
    let (status, said) = ask(json!({ "question": "Tea or coffee?", "models": [company_agent(), company_agent()], "ceilingUsd": 0.005 })).await;
    assert_eq!((status, code(&said), w.engine.count() + w.cloud.count()), (402, "over_budget", asked), "{said}");
    assert_eq!(ask(json!({ "question": "Tea or coffee?", "models": [company_agent()], "ceilingUsd": 0.005 })).await.0, 200, "it has room for one");
    // In their own words, where there is nothing to choose from.
    w.engine.answers(|_| says(LOCAL, r#"{"action":"answer","arguments":{"text":"Tea."}}"#));
    assert_eq!(ask(json!({ "question": "Tea or coffee?", "models": [engine_agent()] })).await.0, 200);
    for wrong in [json!({ "question": " ", "models": [null] }), json!({ "question": "Hi", "models": [] }), json!({ "question": "Hi", "answers": ["one"], "models": [null] })] {
        assert_eq!(ask(wrong).await.0, 400);
    }
}

#[tokio::test]
async fn this_computers_model_takes_one_question_at_a_time_and_waits_out_a_call() {
    let w = world().await;
    let mut first = true;
    w.engine.answers(move |_| match std::mem::take(&mut first) {
        true => Reply { status: 503, body: json!({ "error": { "code": "busy" } }), after: Duration::ZERO },
        false => says(LOCAL, r#"{"action":"wait"}"#).after(Duration::from_millis(80)),
    });
    let app = w.duel(1.0).await;
    let run = app.opens().await;
    let asked = (0..4).map(|i| {
        let (app, run) = (app.clone(), run.clone());
        tokio::spawn(async move { app.decide(&run, question(&format!("s{i}"), "red", 0)).await.1 })
    }).collect::<Vec<_>>();
    for one in asked {
        let d = one.await.unwrap();
        assert_eq!(d["status"], "decided", "{d}");
    }
    assert_eq!((w.engine.at_once.lock().unwrap().1, w.engine.count()), (1, 5));
}

#[tokio::test]
async fn an_app_is_let_in_from_the_dashboard_alone_with_a_price_for_what_costs_something() {
    let w = world().await;
    let ask = w.asks(two_agents()).await;
    let approve = format!("/api/ai/orchestration/requests/{ask}/approve");
    let body = approval(json!({ "red": engine_agent(), "blue": company_agent() }), false, 1.0);
    // The app itself, a page of OAIY's other windows with the owner's token (the Agent's), a program with it, another site.
    let agent = if cfg!(windows) { "http://oaiy.localhost" } else { "oaiy://localhost" };
    for (token, origin) in [(None, Some(PAGE)), (Some(OWNER), Some(agent)), (Some(OWNER), None), (None, Some("https://oaiy.com")), (None, Some(WINDOW))] {
        if token.is_none() && origin == Some(WINDOW) && !cfg!(windows) {
            continue; // (no page can have that origin there)
        }
        let (status, said) = send(&w.app, "POST", &approve, token, origin, body.clone()).await;
        assert_eq!(status, 403, "{token:?} {origin:?}: {said}");
        let price = json!({ "provider": "company", "model": HOSTED, "inputUsd": 0.0, "outputUsd": 0.0 });
        assert_eq!(send(&w.app, "POST", "/api/ai/orchestration/prices", token, origin, price).await.0, 403, "{token:?} {origin:?}");
        for (path, body) in [("routes", json!({ "work": "everyday", "models": [] })), ("sessions/any/routes", json!({})), ("trial", json!({ "question": "Hi", "models": [null] }))] {
            assert_eq!(send(&w.app, "POST", &format!("/api/ai/orchestration/{path}"), token, origin, body).await.0, 403, "{path} {token:?} {origin:?}");
        }
    }
    assert_eq!(send(&w.app, "GET", "/api/ai/orchestration", None, Some(PAGE), Value::Null).await.0, 403, "who asks is the owner's to see");
    let (_, said) = w.owner("POST", &approve, body.clone()).await;
    assert_eq!(code(&said), "price_missing", "{said}");
    // The question tells its asker nothing of this computer.
    let (_, waits) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
    assert_eq!(waits, json!({ "status": "pending" }));
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    let company = all["choices"].as_array().unwrap().iter().find(|c| c["provider"] == "company").unwrap().clone();
    assert_eq!((company["destination"]["kind"].as_str(), company["available"].as_bool()), (Some("cloud"), Some(true)), "{all}");
    assert_eq!(all["requests"][0]["from"], json!({ "kind": "page", "origin": PAGE }));
    w.price(HOSTED, 1.0, 2.0).await;
    let app = w.let_in(&ask, json!({ "red": engine_agent(), "blue": company_agent() }), 1.0).await;
    let run = app.opens().await;
    // Its price forgotten, or its address changed, the company's model is not asked.
    assert_eq!(w.owner("POST", "/api/ai/orchestration/prices", json!({ "provider": "company", "model": HOSTED })).await.0, 204);
    assert_eq!(code(&app.decide(&run, question("one", "blue", 0)).await.1), "price_missing");
    w.price(HOSTED, 1.0, 2.0).await;
    w.ai.providers.lock().unwrap().upsert(serde_json::from_value(json!({ "id": "company", "name": "A company", "baseUrl": w.engine.base, "allowLocal": true, "model": HOSTED })).unwrap()).unwrap();
    let (_, d) = app.decide(&run, question("two", "blue", 0)).await;
    assert_eq!((code(&d), d["heldUsd"].as_f64()), ("model_unavailable", Some(0.0)), "{d}");
    assert_eq!((w.cloud.count(), w.engine.count()), (0, 0));
    // The price was for the address it had: at the other one the model has none, for the page or for an order.
    let (_, all) = w.owner("GET", "/api/ai/orchestration", Value::Null).await;
    assert_eq!(all["prices"], json!([]));
    let order = json!({ "work": "careful", "models": [{ "provider": "company", "model": HOSTED }] });
    let (status, said) = w.owner("POST", "/api/ai/orchestration/routes", order.clone()).await;
    assert_eq!((status, code(&said)), (409, "price_missing"), "{said}");
    w.price(HOSTED, 0.0, 0.0).await;
    assert_eq!(w.owner("POST", "/api/ai/orchestration/routes", order).await.0, 204);

    // Turned away, it has nothing; and nothing asks under the name of OAIY's own windows.
    let ask = w.asks(two_agents()).await;
    assert_eq!(w.owner("POST", &format!("/api/ai/orchestration/requests/{ask}/deny"), Value::Null).await.0, 204);
    let (_, said) = send(&w.app, "GET", &format!("/api/orchestration/requests/{ask}"), None, Some(PAGE), Value::Null).await;
    assert_eq!(said, json!({ "status": "denied" }));
    for origin in ["null", "http://tauri.localhost", "http://oaiy.localhost"] {
        assert_eq!(send(&w.app, "POST", "/api/orchestration/requests", None, Some(origin), two_agents()).await.0, 400, "{origin}");
    }
}

#[tokio::test]
async fn a_program_that_speaks_openais_chat_is_answered_by_the_agents_model_within_the_limit() {
    let w = world().await;
    w.cloud.answers(|_| says(HOSTED, "Hello there."));
    let app = w.duel(1.0).await;
    let (_, models) = app.call("GET", "/v1/models", Value::Null).await;
    assert_eq!(models["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect::<HashSet<_>>(), HashSet::from(["red", "blue"]));
    let body = json!({ "model": "blue", "messages": [{ "role": "user", "content": "Hi" }], "max_tokens": 50 });
    let keyed = |key: &'static str, body: Value| {
        let request = Request::builder().method("POST").uri("/api/orchestration/v1/chat/completions").header("authorization", format!("Bearer {}", app.token)).header("origin", PAGE).header("idempotency-key", key).body(Body::from(body.to_string())).unwrap();
        let router = w.app.clone();
        async move {
            let r = router.oneshot(request).await.unwrap();
            (r.status().as_u16(), serde_json::from_slice::<Value>(&axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap()).unwrap())
        }
    };
    let (status, said) = keyed("k1", body.clone()).await;
    assert_eq!((status, said["choices"][0]["message"]["content"].as_str(), said["model"].as_str()), (200, Some("Hello there."), Some(HOSTED)), "{said}");
    assert_eq!((keyed("k1", body.clone()).await.1["usage"].clone(), w.cloud.count()), (said["usage"].clone(), 1), "asked again, it is not paid for again");
    assert_eq!(keyed("k1", with(body.clone(), json!({ "max_tokens": 60 }))).await.0, 409);
    assert_eq!(keyed("k2", with(body.clone(), json!({ "tools": [{}] }))).await.0, 400);
    assert_eq!(keyed("k3", with(body.clone(), json!({ "model": HOSTED }))).await.0, 404, "a model that was not approved under that name");
    let (_, session) = app.call("GET", "/session", Value::Null).await;
    assert_eq!((session["spentUsd"].as_f64(), session["runs"].as_array().map(Vec::len)), (Some(0.00012), Some(0)), "{session}");
}

#[test]
fn money_is_exact_and_rounds_against_the_app() {
    let price = |input, output| money::Price { provider: String::new(), base_url: String::new(), model: String::new(), input: money::Price::per_million(input).unwrap(), output: money::Price::per_million(output).unwrap(), version: 1, set_ms: 0 };
    assert_eq!(price(3.0, 15.0).cost(1_000_000, 1_000_000), 18 * money::DOLLAR);
    assert_eq!(price(0.0375, 0.15).cost(1, 0), 38, "37.5 billionths, rounded up");
    assert_eq!(price(10_000.0, 10_000.0).cost(u64::MAX, u64::MAX), u64::MAX);
    for odd in [f64::NAN, f64::INFINITY, -1.0, 1e9] {
        assert!(money::from_usd(odd, money::MAX_CEILING_USD).is_none() && money::Price::per_million(odd).is_none(), "{odd}");
    }
    assert!(money::most_tokens(&[json!({ "role": "user", "content": "日本語" })]) >= 9);
}

#[test]
fn a_model_is_the_one_asked_for_or_a_dated_release_of_it() {
    use binding::is_same_model;
    for (asked, answered) in [("m", "m"), ("m-4", "m-4-2026-08-01"), ("m-4", "m-4-20260801"), ("m-4", "m-4@20260801"), ("llama", "llama:latest")] {
        assert!(is_same_model(asked, answered), "{asked} {answered}");
    }
    for (asked, answered) in [("m-4", "m-4-mini"), ("m-4", "m-4.1"), ("m-4", "m"), ("m-4", "m-4-2026"), ("m-4", ""), ("m", "M"), ("llama", "llama:70b"), ("m-4", "m-4-2-026-0801")] {
        assert!(!is_same_model(asked, answered), "{asked} {answered}");
    }
}

#[test]
fn where_a_model_is_is_read_from_its_address() {
    use binding::Destination::{self, *};
    let host = |h: &str| h.to_string();
    for (url, place) in [
        ("http://127.0.0.1:11434", ThisComputer { host: host("127.0.0.1:11434") }), ("http://localhost:1234/v1", ThisComputer { host: host("localhost:1234") }), ("http://[::1]:80", ThisComputer { host: host("[::1]") }),
        ("http://192.168.2.4:8000", Network { host: host("192.168.2.4:8000") }), ("http://studio.local", Network { host: host("studio.local") }), ("http://nas:80", Network { host: host("nas") }),
        ("https://api.example.com", Cloud { host: host("api.example.com") }), ("https://localhost.example.com", Cloud { host: host("localhost.example.com") }), ("https://8.8.8.8", Cloud { host: host("8.8.8.8") }), ("nonsense", Cloud { host: host("nonsense") }),
    ] {
        assert_eq!(Destination::of(url), place, "{url}");
    }
}

#[tokio::test]
async fn runs_take_turns_and_a_turn_nobody_waits_for_is_passed_on() {
    let lanes = lanes::Lanes::default();
    let first = lanes.enter("engine", 1, "busy").await;
    let order: Arc<Mutex<Vec<&str>>> = Arc::default();
    let mut waiting = Vec::new();
    for run in ["busy", "busy", "gone", "quiet"] {
        let (lanes, order) = (lanes.clone(), order.clone());
        waiting.push(tokio::spawn(async move {
            let _turn = lanes.enter("engine", 1, run).await;
            order.lock().unwrap().push(run);
        }));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    waiting.remove(2).abort();
    tokio::time::sleep(Duration::from_millis(10)).await;
    drop(first);
    for one in waiting {
        tokio::time::timeout(Duration::from_secs(2), one).await.unwrap().unwrap();
    }
    assert_eq!(*order.lock().unwrap(), ["quiet", "busy", "busy"]);
    let last = tokio::time::timeout(Duration::from_secs(1), lanes.enter("engine", 1, "after")).await.expect("the lane is free again");
    // However many gave up waiting, the turn passes them all at once.
    for _ in 0..50_000 {
        let mut gone = Box::pin(lanes.enter("engine", 1, "gone"));
        assert!(futures_util::FutureExt::now_or_never(gone.as_mut()).is_none());
    }
    drop(last);
    tokio::time::timeout(Duration::from_secs(1), lanes.enter("engine", 1, "after")).await.expect("free, and still standing");
}

/// A model that plays along: the first action it is allowed, with the values it may have in turn.
fn plays_along(model: &'static str, mut turn: usize, by: usize) -> impl FnMut(&Value) -> Reply + Send + 'static {
    move |body| {
        turn += by;
        let asked = body.pointer("/messages").and_then(Value::as_array).and_then(|m| m.last()).and_then(|m| m["content"].as_str()).unwrap_or("");
        let now: Value = asked.lines().last().and_then(|l| serde_json::from_str(l).ok()).unwrap_or(Value::Null);
        let Some(action) = now.pointer("/allowedActions/0") else { return says(model, "Hello.") };
        let arguments = action["arguments"].as_object().into_iter().flatten().map(|(name, a)| {
            let value = match a["enum"].as_array() {
                Some(all) => all[turn % all.len()].clone(),
                None if a["type"] == "string" => json!(format!("{name} {turn}")),
                None if a["type"] == "boolean" => json!(true),
                None => a.get("minimum").cloned().unwrap_or(json!(0)),
            };
            (name.clone(), value)
        }).collect::<serde_json::Map<_, _>>();
        says(model, &json!({ "action": action["name"], "arguments": arguments }).to_string()).after(Duration::from_millis(60))
    }
}

/// Not a check of its own: a desktop with stand-in models, for those that need one to talk to over HTTP (the client's
/// `live.test.mjs` and the Agent's `tests/e2e/agents.mjs`). It says where it is and the owner's token on one line, and
/// ends by itself. `POST /stand-in/stop-models` switches both models off, `GET /stand-in/asked` says how often each was asked.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "serves a stand-in desktop until it is stopped, for the checks in Node and in a browser"]
async fn a_desktop_to_try_it_on() {
    let seconds = std::env::var("OAIY_STAND_IN_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(120);
    let w = world().await;
    w.engine.answers(plays_along(LOCAL, 0, 1));
    w.cloud.answers(plays_along(HOSTED, 1, 2));
    let (stops, counts) = ([w.engine.server.abort_handle(), w.cloud.server.abort_handle()], [w.engine.asked.clone(), w.cloud.asked.clone()]);
    let app = w.app.clone()
        .merge(Router::new()
            .route("/stand-in/stop-models", post(move || async move { stops.iter().for_each(|s| s.abort()) }))
            .route("/stand-in/asked", get(move || async move { Json(json!(counts.iter().map(|c| c.lock().unwrap().len()).collect::<Vec<_>>())) })))
        .layer(crate::http::cors_layer());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    println!("STAND-IN {}", json!({ "origin": format!("http://{}", listener.local_addr().unwrap()), "owner": OWNER, "window": WINDOW, "local": LOCAL, "hosted": HOSTED, "company": "company" }));
    let _ = tokio::time::timeout(Duration::from_secs(seconds), async { axum::serve(listener, app).await }).await;
}
