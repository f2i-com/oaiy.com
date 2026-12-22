//! Flows hand work to the agent: an "Ask the agent" node gives the agent in
//! OAIY's window a task and waits for its reply.
//!
//! - `POST /api/agent/tasks` `{task, from?, waitSeconds?}`: the task goes to the
//!   agent's page (`agent.task` on `GET /api/agent/events`), which answers it in
//!   a session of its own and posts the reply back; the request waits for it
//!   (up to `waitSeconds`, 600 by default) and answers `{id, status: "done",
//!   reply}`, `{id, status: "failed", error}`, or `{id, status: "pending"}` when
//!   the wait ran out (`GET /api/agent/tasks/{id}` then tells how it went).
//! - `POST /api/agent/tasks/{id}/reply` `{reply}` or `{error}`: the page's answer.
//!
//! A task lives as long as somebody waits for it. When its request is dropped (the flow was stopped, its program is
//! gone), or its wait ran out and nobody asks after it for two minutes, it is over: no page is given it any more, and
//! the page that has it is told to stop (`{type: "agent.task.ended", id}` on the events).
//!
//! It is given to one page only, the one that held the lease ([`Task::given`]): a page that opens later is never given
//! what another may have half done already (a customer answered twice). The page that has it closing or reloading fails
//! it at once, in words, rather than leave the flow waiting for nobody; one that went without a word (its window
//! crashed) fails it after a few minutes of not asking for the lease.
//!
//! No page answering (the lease [`ANSWER_TASKS`] unheld) is a clear 503, so a
//! flow is not left waiting on nobody.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{broadcast, watch};

/// The lease the agent's page holds while it answers flows' tasks.
pub const ANSWER_TASKS: &str = "answer-tasks";
/// How long a request waits for the reply, unless it says.
const DEFAULT_WAIT: u64 = 600;
const MAX_WAIT: u64 = 3_600;
/// How often a task whose request answered `pending` is looked at for somebody still asking after it, and after how many
/// looks in a row without one it is over (two minutes: the flows' own programs ask every two seconds). Counted in looks
/// rather than by the clock, so a computer that slept does not wake to a task given up on while its flow slept too.
const LOOK_EVERY: Duration = Duration::from_secs(10);
const QUIET_LOOKS: u32 = 12;
/// After how many looks in a row without its page asking for the lease a task's page is gone: three minutes, twice what
/// the page's lease lasts. (Every open page asks each ten seconds, whether or not it is the one that has the lease.)
const GONE_LOOKS: u32 = 18;

/// What a flow is told of a task whose page went away with it, and one that asks after a task that is over.
const PAGE_CLOSED: &str = "The Agent's page was closed or reloaded while it worked on this. Some of it may be done already: check before you run the flow again.";
const NOBODY_ASKED: &str = "Nobody asked after this task for a while, so the Agent was told to stop. Run the flow again if you still need it.";
/// Tasks kept (done ones are dropped oldest first past this).
const KEEP: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Pending,
    Done(String),
    Failed(String),
}

struct Task {
    from: String,
    task: String,
    state: watch::Sender<State>,
    order: u64,
    /// When it was given to the agent.
    since: std::time::Instant,
    at: String,
    /// The page it was given to: who held the lease as it went out on the events. `None` when no page was listening, so
    /// the next one to listen is given it.
    given: Option<String>,
    /// How many times it was asked after.
    asked: u64,
    /// Nobody waits for it any more ([`Hub::end`]).
    ended: bool,
}

impl Task {
    fn is_open(&self) -> bool {
        !self.ended && *self.state.borrow() == State::Pending
    }

    fn told(&self, id: &str) -> Value {
        json!({"type": "agent.task", "id": id, "from": self.from, "task": self.task, "holder": self.given, "at": self.at})
    }
}

struct Hub {
    tasks: Mutex<HashMap<String, Task>>,
    events: broadcast::Sender<Value>,
    next: Mutex<u64>,
    /// How many times each page asked for the lease.
    pages: Mutex<HashMap<String, u64>>,
}

fn hub() -> &'static Arc<Hub> {
    static HUB: OnceLock<Arc<Hub>> = OnceLock::new();
    HUB.get_or_init(|| Arc::new(Hub { tasks: Mutex::new(HashMap::new()), events: broadcast::channel(256).0, next: Mutex::new(0), pages: Mutex::default() }))
}

impl Hub {
    /// A new task, told to the page, which `holder` is (it holds the lease). Returns its id and how it goes.
    fn add(&self, from: &str, task: &str, holder: &str) -> (String, watch::Receiver<State>) {
        let order = {
            let mut n = self.next.lock().unwrap_or_else(|e| e.into_inner());
            *n += 1;
            *n
        };
        let id = format!("task_{order}_{}", chrono::Utc::now().timestamp_millis());
        let (tx, rx) = watch::channel(State::Pending);
        let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        if tasks.len() >= KEEP {
            let mut done: Vec<(u64, String)> = tasks.iter().filter(|(_, t)| !t.is_open()).map(|(k, t)| (t.order, k.clone())).collect();
            done.sort();
            for (_, k) in done.into_iter().take(tasks.len() + 1 - KEEP) {
                tasks.remove(&k);
            }
        }
        let given = (self.events.receiver_count() > 0).then(|| holder.to_string());
        let task = Task {
            from: from.to_string(),
            task: task.to_string(),
            state: tx,
            order,
            since: std::time::Instant::now(),
            at: chrono::Utc::now().to_rfc3339(),
            given,
            asked: 0,
            ended: false,
        };
        // (told with the tasks still locked, as [`Hub::follow`] reads them: a page that begins to listen now is told once)
        let _ = self.events.send(task.told(&id));
        tasks.insert(id.clone(), task);
        (id, rx)
    }

    /// Nobody waits for the task any more: it is not given out again, and the page that has it is told to stop. An answer
    /// that still comes is kept.
    fn end(&self, id: &str) {
        let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = tasks.get_mut(id).filter(|t| t.is_open()) {
            t.ended = true;
            log::info!("[tasks] {id} ({}) is over: nobody waits for it any more", t.from);
            let _ = self.events.send(json!({"type": "agent.task.ended", "id": id}));
        }
    }

    /// The page `holder` gave the lease up (it was closed or reloaded): what it was given and had not answered fails, as
    /// nobody is left to answer it. A page that was only quiet (a tab the browser froze) is told to stop when it is back:
    /// its flow was told the task failed, and may have been run again.
    fn page_closed(&self, holder: &str) {
        let tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        for (id, t) in tasks.iter().filter(|(_, t)| t.given.as_deref() == Some(holder) && *t.state.borrow() == State::Pending) {
            t.state.send_replace(State::Failed(PAGE_CLOSED.into()));
            let _ = self.events.send(json!({"type": "agent.task.ended", "id": id}));
        }
    }

    /// The page `page` asked for the lease: it is there.
    fn page_asked(&self, page: &str) {
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        // (a page's name is new each time it loads: not kept for ever)
        if pages.len() >= KEEP && !pages.contains_key(page) {
            pages.clear();
        }
        *pages.entry(page.to_string()).or_default() += 1;
    }

    /// Fail the task once the page that has it has not asked for the lease for [`GONE_LOOKS`] looks; return when it is
    /// answered or over. (Of a page that never asked nothing can be told.)
    async fn fail_when_its_page_is_gone(&self, id: &str, look_every: Duration) {
        let (mut seen, mut quiet) = (None, 0);
        loop {
            tokio::time::sleep(look_every).await;
            let page = match self.tasks.lock().unwrap_or_else(|e| e.into_inner()).get(id) {
                Some(t) if t.is_open() => t.given.clone(),
                _ => return,
            };
            let asked = page.and_then(|page| {
                let times = self.pages.lock().unwrap_or_else(|e| e.into_inner()).get(&page).copied()?;
                Some((page, times))
            });
            quiet = if asked.is_some() && asked == seen { quiet + 1 } else { 0 };
            if let Some((page, _)) = asked.as_ref().filter(|_| quiet >= GONE_LOOKS) {
                log::warn!("[tasks] {id}: the page that had it is gone");
                return self.page_closed(page);
            }
            seen = asked;
        }
    }

    /// End the task once nobody has asked after it for [`QUIET_LOOKS`] looks; return when it is answered or over.
    async fn end_when_nobody_asks(&self, id: &str, look_every: Duration) {
        let (mut asked, mut quiet) = (0, 0);
        while quiet < QUIET_LOOKS {
            tokio::time::sleep(look_every).await;
            let now = match self.tasks.lock().unwrap_or_else(|e| e.into_inner()).get(id) {
                Some(t) if t.is_open() => t.asked,
                _ => return,
            };
            quiet = if now == asked { quiet + 1 } else { 0 };
            asked = now;
        }
        self.end(id);
    }

    /// The page's answer. False when there is no such task, or it was answered already.
    fn answer(&self, id: &str, state: State) -> bool {
        let tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        match tasks.get(id) {
            Some(t) if *t.state.borrow() == State::Pending => {
                // Kept even with no one waiting (the asker's wait ran out and it asks after).
                t.state.send_replace(state);
                true
            }
            _ => false,
        }
    }

    /// How the task goes, for somebody asking after it.
    fn state(&self, id: &str) -> Option<State> {
        let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        let t = tasks.get_mut(id)?;
        t.asked += 1;
        let state = t.state.borrow().clone();
        Some(if t.ended && state == State::Pending { State::Failed(NOBODY_ASKED.into()) } else { state })
    }

    /// Tasks given to the agent and not answered, that a flow can still be waiting for: not over, and not older than the
    /// longest a request waits ([`MAX_WAIT`]). (Older ones are kept for `GET /api/agent/tasks/{id}` but no one is waiting on them.)
    fn open_at(&self, now: std::time::Instant) -> usize {
        let tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        tasks.values().filter(|t| t.is_open() && now.saturating_duration_since(t.since) < Duration::from_secs(MAX_WAIT)).count()
    }

    /// The events from now on, and the tasks a page that begins to listen while `holder` holds the lease is given first:
    /// those no page was given (it is, now), and `holder`'s own again (its stream dropped; it knows what it took).
    fn follow(&self, holder: Option<&str>) -> (Vec<Value>, broadcast::Receiver<Value>) {
        let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        let mut open: Vec<(u64, Value)> = Vec::new();
        for (id, t) in tasks.iter_mut().filter(|(_, t)| t.is_open()) {
            if t.given.is_none() {
                t.given = holder.map(str::to_string);
            }
            if t.given.as_deref() == holder {
                open.push((t.order, t.told(id)));
            }
        }
        open.sort_by_key(|(o, _)| *o);
        (open.into_iter().map(|(_, v)| v).collect(), self.events.subscribe())
    }
}

/// The page that held the lease on flows' tasks gave it up (`bridge::leases`).
pub(crate) fn page_closed(holder: &str) {
    hub().page_closed(holder);
}

/// The page `page` asked for that lease, given it or not (`bridge::leases`).
pub(crate) fn page_asked(page: &str) {
    hub().page_asked(page);
}

/// How many times `page` was heard to ask for it.
#[cfg(test)]
pub(crate) fn times_asked(page: &str) -> u64 {
    hub().pages.lock().unwrap().get(page).copied().unwrap_or(0)
}

/// The request that waits for a task. Dropped before it answers (its client went away, and was never told the task's id
/// to ask after it), the task is over.
struct Asker {
    hub: Arc<Hub>,
    id: Option<String>,
}

impl Drop for Asker {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            self.hub.end(&id);
        }
    }
}

/// Give the page the task and wait up to `wait` for its answer.
async fn ask_and_wait(hub: Arc<Hub>, from: &str, task: &str, holder: &str, wait: Duration, look_every: Duration) -> Value {
    let (id, mut rx) = hub.add(from, task, holder);
    let mut asker = Asker { hub: hub.clone(), id: Some(id.clone()) };
    let (watched, its_id) = (hub.clone(), id.clone());
    tokio::spawn(async move { watched.fail_when_its_page_is_gone(&its_id, look_every).await });
    let state = match tokio::time::timeout(wait, rx.wait_for(|s| *s != State::Pending)).await {
        Ok(Ok(s)) => s.clone(),
        _ => State::Pending,
    };
    asker.id = None;
    let answer = outcome(&id, &state);
    if state == State::Pending {
        tokio::spawn(async move { hub.end_when_nobody_asks(&id, look_every).await });
    }
    answer
}

/// How many flows' tasks the agent is working on now: an update does not restart the app under them.
pub fn pending_count() -> usize {
    hub().open_at(std::time::Instant::now())
}

fn outcome(id: &str, state: &State) -> Value {
    match state {
        State::Pending => json!({"id": id, "status": "pending"}),
        State::Done(reply) => json!({"id": id, "status": "done", "reply": reply}),
        State::Failed(error) => json!({"id": id, "status": "failed", "error": error}),
    }
}

fn error(status: StatusCode, code: &str, message: impl Into<String>) -> axum::response::Response {
    (status, Json(json!({"error": {"code": code, "message": message.into()}}))).into_response()
}

pub fn router() -> Router {
    Router::new()
        .route("/api/agent/tasks", post(ask))
        .route("/api/agent/tasks/:id", get(status))
        .route("/api/agent/tasks/:id/reply", post(reply))
        .route("/api/agent/events", get(events))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Ask {
    task: String,
    from: Option<String>,
    wait_seconds: Option<u64>,
}

async fn ask(Json(body): Json<Ask>) -> axum::response::Response {
    let task = body.task.trim();
    if task.is_empty() {
        return error(StatusCode::BAD_REQUEST, "no_task", "the task is empty: say what the agent should do");
    }
    if task.chars().count() > 20_000 {
        return error(StatusCode::BAD_REQUEST, "too_long", "a task is at most 20,000 characters");
    }
    let Some(holder) = crate::bridge::leases::holder(ANSWER_TASKS) else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "agent_not_open", "the agent is not open in OAIY to take the task (open OAIY, whose agent answers flows' tasks)");
    };
    let from = body.from.as_deref().map(str::trim).filter(|f| !f.is_empty()).unwrap_or("a flow");
    let wait = Duration::from_secs(body.wait_seconds.unwrap_or(DEFAULT_WAIT).clamp(1, MAX_WAIT));
    Json(ask_and_wait(hub().clone(), from, task, &holder, wait, LOOK_EVERY).await).into_response()
}

async fn status(Path(id): Path<String>) -> axum::response::Response {
    match hub().state(&id) {
        Some(s) => Json(outcome(&id, &s)).into_response(),
        None => error(StatusCode::NOT_FOUND, "no_task", format!("no task {id}")),
    }
}

#[derive(Deserialize)]
struct Reply {
    reply: Option<String>,
    error: Option<String>,
}

async fn reply(Path(id): Path<String>, Json(body): Json<Reply>) -> axum::response::Response {
    let state = match (body.reply, body.error) {
        (_, Some(e)) if !e.trim().is_empty() => State::Failed(e),
        (Some(r), _) => State::Done(r),
        _ => return error(StatusCode::BAD_REQUEST, "no_reply", "send reply or error"),
    };
    if hub().answer(&id, state) {
        Json(json!({"ok": true})).into_response()
    } else {
        error(StatusCode::CONFLICT, "not_pending", format!("task {id} is not waiting for a reply"))
    }
}

/// `agent.task` events, the tasks still waiting first; and `agent.task.ended`, for the page to stop.
async fn events() -> impl IntoResponse {
    let (first, rx) = hub().follow(crate::bridge::leases::holder(ANSWER_TASKS).as_deref());
    let stream = futures_util::stream::unfold((first, rx), |(mut first, mut rx)| async move {
        if !first.is_empty() {
            let v = first.remove(0);
            return Some((Ok::<Event, Infallible>(Event::default().data(v.to_string())), (first, rx)));
        }
        loop {
            match rx.recv().await {
                Ok(v) => return Some((Ok(Event::default().data(v.to_string())), (first, rx))),
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_hub() -> Arc<Hub> {
        Arc::new(Hub { tasks: Mutex::new(HashMap::new()), events: broadcast::channel(8).0, next: Mutex::new(0), pages: Mutex::default() })
    }

    /// The ids a page that begins to listen while `holder` holds the lease is given.
    fn given(h: &Hub, holder: Option<&str>) -> Vec<String> {
        h.follow(holder).0.iter().map(|t| t["id"].as_str().unwrap().to_string()).collect()
    }

    #[tokio::test]
    async fn a_task_whose_flow_went_away_is_over_and_no_page_is_given_it() {
        // It stayed pending: a page opened (or reloaded) later did it, a customer's text for one, for a flow long gone.
        let h = a_hub();
        let mut seen = h.events.subscribe();
        let (hub, waits) = (h.clone(), Duration::from_secs(600));
        let flow = tokio::spawn(async move { ask_and_wait(hub, "Welcome flow", "Text Sam", "page", waits, LOOK_EVERY).await });
        let id = seen.recv().await.unwrap()["id"].as_str().unwrap().to_string();
        flow.abort();
        let told = tokio::time::timeout(Duration::from_secs(5), seen.recv()).await.expect("the page is told").unwrap();
        assert_eq!(told, json!({"type": "agent.task.ended", "id": id}));
        assert!(given(&h, Some("page")).is_empty() && given(&h, Some("another")).is_empty());
        assert_eq!(h.open_at(std::time::Instant::now()), 0, "an update does not wait for it");
        // An answer that comes all the same is kept.
        assert!(h.answer(&id, State::Done("Texted.".into())));
        assert_eq!(h.state(&id), Some(State::Done("Texted.".into())));
    }

    #[tokio::test]
    async fn a_task_asked_after_goes_on_and_one_nobody_asks_after_ends() {
        let h = a_hub();
        let mut seen = h.events.subscribe();
        let look = Duration::from_millis(50);
        let pending = ask_and_wait(h.clone(), "Nightly report", "Summarise the day", "page", Duration::from_millis(20), look).await;
        assert_eq!(pending["status"], "pending");
        let id = pending["id"].as_str().unwrap().to_string();
        assert_eq!(seen.recv().await.unwrap()["type"], "agent.task");
        // Past the request's wait, its flow asks after it: twice as long as it takes to be given up on, and it is still
        // the agent's to do.
        for _ in 0..2 * QUIET_LOOKS {
            tokio::time::sleep(look).await;
            assert_eq!(h.state(&id), Some(State::Pending));
        }
        assert!(seen.try_recv().is_err(), "the page is not told to stop");
        // The flow ended: nobody asks any more.
        let told = tokio::time::timeout(Duration::from_secs(20), seen.recv()).await.expect("the page is told to stop").unwrap();
        assert_eq!(told, json!({"type": "agent.task.ended", "id": id}));
        assert!(given(&h, Some("page")).is_empty());
        assert_eq!(h.state(&id), Some(State::Failed(NOBODY_ASKED.into())), "who asks after all this time is told, not kept waiting");
    }

    #[test]
    fn a_task_given_to_one_page_is_never_given_to_another() {
        let h = a_hub();
        let _listening = h.events.subscribe();
        let (id, rx) = h.add("Front desk", "Ring Sam back", "window");
        // Its own stream dropped and came back: given again (it knows the ones it took).
        assert_eq!(given(&h, Some("window")), [id.clone()]);
        // A page that took the lease over, and one that opens before it has any lease: neither may do it a second time.
        assert!(given(&h, Some("tab")).is_empty());
        assert!(given(&h, None).is_empty());
        // The window is closed: the flow is told now, and that part of it may be done.
        h.page_closed("tab");
        assert_eq!(*rx.borrow(), State::Pending, "another page closing is nothing to it");
        h.page_closed("window");
        assert_eq!(*rx.borrow(), State::Failed(PAGE_CLOSED.into()));
        assert!(!h.answer(&id, State::Done("late".into())), "the flow was told already");
    }

    #[tokio::test]
    async fn a_task_whose_page_is_gone_without_a_word_fails_in_time() {
        // A window that crashes does not give its lease up. Its task was nobody's: no other page is given it, and its flow
        // (with the worker's lane it ran in) waited out its whole time limit.
        let h = a_hub();
        let _listening = h.events.subscribe();
        let look = Duration::from_millis(20);
        h.page_asked("window");
        let hub = h.clone();
        let flow = tokio::spawn(async move { ask_and_wait(hub, "Front desk", "Ring Sam back", "window", Duration::from_secs(600), look).await });
        // As long as the page is there it asks for the lease, given it or not, and the task is its own however long it takes.
        for _ in 0..50 {
            tokio::time::sleep(look).await;
            h.page_asked("window");
        }
        assert!(!flow.is_finished());
        // Another page's asking is nothing to it.
        h.page_asked("tab");
        let told = tokio::time::timeout(Duration::from_secs(20), flow).await.expect("the flow is told").unwrap();
        assert_eq!((told["status"].as_str(), told["error"].as_str()), (Some("failed"), Some(PAGE_CLOSED)), "{told}");
    }

    #[tokio::test]
    async fn a_page_that_was_only_quiet_is_told_that_its_task_is_over() {
        // A tab the browser froze comes back and goes on where it was: its flow was told the task failed, and a person who
        // runs it again has it done twice.
        let h = a_hub();
        let mut seen = h.events.subscribe();
        h.page_asked("tab");
        let look = Duration::from_millis(20);
        let failed = ask_and_wait(h.clone(), "Front desk", "Ring Sam back", "tab", Duration::from_secs(600), look).await;
        assert_eq!(failed["status"], "failed", "{failed}");
        assert_eq!(seen.recv().await.unwrap()["type"], "agent.task");
        let told = tokio::time::timeout(Duration::from_secs(5), seen.recv()).await.expect("the page is told").unwrap();
        assert_eq!(told, json!({"type": "agent.task.ended", "id": failed["id"]}));
    }

    #[tokio::test]
    async fn a_page_in_a_background_tab_keeps_its_task() {
        // A browser runs the timers of a tab nobody looks at once a minute: one ask in six looks. One that is late now and
        // then is there too.
        let h = a_hub();
        let _listening = h.events.subscribe();
        let look = Duration::from_millis(20);
        h.page_asked("tab");
        let hub = h.clone();
        let flow = tokio::spawn(async move { ask_and_wait(hub, "Front desk", "Ring Sam back", "tab", Duration::from_secs(600), look).await });
        for minute in 0..12 {
            tokio::time::sleep(look * if minute % 4 == 3 { 12 } else { 6 }).await;
            h.page_asked("tab");
        }
        assert!(!flow.is_finished());
        flow.abort();
    }

    #[test]
    fn a_task_no_page_was_listening_for_is_given_to_the_first_that_does() {
        let h = a_hub();
        let (id, _rx) = h.add("Front desk", "Ring Sam back", "window");
        assert_eq!(given(&h, Some("tab")), [id]);
        assert!(given(&h, Some("window")).is_empty(), "and to it alone");
    }

    #[tokio::test]
    async fn a_task_is_told_to_the_page_and_its_answer_settles_it() {
        let h = a_hub();
        let mut seen = h.events.subscribe();
        let (id, mut rx) = h.add("Welcome flow", "Write a welcome note for Sam", "page");
        let told = seen.recv().await.unwrap();
        assert_eq!((told["id"].as_str(), told["task"].as_str(), told["from"].as_str()), (Some(id.as_str()), Some("Write a welcome note for Sam"), Some("Welcome flow")));
        assert_eq!(told["holder"], "page", "and which page it is for");
        assert_eq!(given(&h, Some("page")).len(), 1, "its page picks it up again when its stream drops");
        assert!(h.answer(&id, State::Done("Dear Sam, welcome!".into())));
        assert!(!h.answer(&id, State::Failed("again".into())), "answered once");
        let s = rx.wait_for(|s| *s != State::Pending).await.unwrap().clone();
        assert_eq!(outcome(&id, &s), json!({"id": id, "status": "done", "reply": "Dear Sam, welcome!"}));
        assert!(given(&h, Some("page")).is_empty());
        assert!(!h.answer("task_nope", State::Done(String::new())));
    }

    #[test]
    fn an_answer_after_the_wait_ran_out_is_kept_for_the_asker_to_ask_after() {
        let h = a_hub();
        let (id, rx) = h.add("Nightly report", "Summarise the day", "page");
        drop(rx);
        assert!(h.answer(&id, State::Done("A quiet day.".into())));
        assert_eq!(h.state(&id), Some(State::Done("A quiet day.".into())));
    }

    #[test]
    fn a_task_the_agent_has_not_answered_is_open_until_it_is_answered_or_no_flow_can_still_be_waiting() {
        let h = a_hub();
        let now = std::time::Instant::now();
        assert_eq!(h.open_at(now), 0);
        let (first, _rx1) = h.add("Welcome flow", "Write a welcome note", "page");
        let (_second, _rx2) = h.add("Nightly report", "Summarise the day", "page");
        assert_eq!(h.open_at(now), 2);
        assert!(h.answer(&first, State::Done("done".into())));
        assert_eq!(h.open_at(now), 1, "an answered task is not work in progress");
        // A request waits an hour at most: an unanswered task older than that has no one waiting on it.
        assert_eq!(h.open_at(now + Duration::from_secs(MAX_WAIT - 60)), 1);
        assert_eq!(h.open_at(now + Duration::from_secs(MAX_WAIT + 60)), 0);
    }
}
