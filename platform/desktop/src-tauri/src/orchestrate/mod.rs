//! Apps that ask several AI models for decisions: one way for a SoftN app, a FormLogic page or a program on this
//! computer to put questions to AI models, here or in the cloud, without ever holding a key or naming a model.
//!
//! OAIY owns the models and the money; the app owns its rules and its state. An app asks to be let in (`session`), the
//! owner approves it in OAIY's own window and says how much may be spent and whether a company's models may be asked, and
//! the app is given a token of its own that ends within a day. With it the app opens a run, asks for decisions (OAIY sends
//! each to a model), and tells OAIY which of them it put into effect. The token reaches nothing else of OAIY's: no tools,
//! files, settings or phone.
//!
//! - `money`    what a call may cost at most, what it did cost, and the prices the owner entered.
//! - `binding`  a model a question can go to, where it really is, and whether it can be asked now.
//! - `routing`  which of them a question goes to: the owner's order for each kind of work, and the agents fixed to one.
//! - `asks`     what an app asks for, and the owner's answer.
//! - `decision` what an app may ask in one go, what a model is told, and whether its reply is one of the allowed actions.
//! - `run`      a run: its steps, each agent's own history, what was decided and put into effect. A file of records
//!   (one line each, written before anything relies on it) is the run; what is in memory is read from it.
//! - `pictures` the pictures an app sends, and those that were made for it.
//! - `work`     what an app does: opens a run, asks its agents for decisions and pictures.
//! - `queue`    what waits, what is being done, and stopping one of them; kept for when OAIY is closed in between.
//! - `lanes`    whose turn it is: one call at a time on this computer's own models, runs in turn.
//! - `call`     asking the model, and what is owed when that goes wrong.
//! - `owner`    the owner's page: who is let in, what was spent, the prices and the models to choose from.
//! - `trial`    the owner's own question to a few models at once.
//! - `routes`   the API: the owner's side (`/api/ai/orchestration`), and the app's (`/api/orchestration`).
//!
//! The contract is docs/ORCHESTRATION.md.

mod asks;
mod binding;
mod call;
mod decision;
mod lanes;
mod money;
mod owner;
mod pictures;
mod queue;
mod routes;
mod routing;
mod run;
mod trial;
mod work;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Notify;

pub use routes::router;

/// The folder everything here is kept in, under the data folder.
pub const DIR: &str = "orchestration";
const SESSIONS_FILE: &str = "sessions.json";
const PRICES_FILE: &str = "prices.json";
const ROUTES_FILE: &str = "routes.json";
const RUNS_DIR: &str = "runs";
/// Runs kept once they are over; the oldest go first.
const KEEP_RUNS: usize = 200;
/// The runs one session may open: more than an app needs in a day, and few enough to keep until the session is over.
const MAX_RUNS_EACH: usize = 100;
/// Sessions kept once they are over (what they spent is theirs to show).
const KEEP_SESSIONS: usize = 100;

/// Why something was not done, as the API says it.
#[derive(Clone, Debug)]
pub(crate) struct Refusal {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    /// More the caller can act on (what is left to spend, the version the run is at).
    pub more: Option<Value>,
}

impl Refusal {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Refusal {
        Refusal { status, code, message: message.into(), more: None }
    }
    fn with(mut self, more: Value) -> Refusal {
        self.more = Some(more);
        self
    }
    fn invalid(message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }
    fn conflict(code: &'static str, message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::CONFLICT, code, message)
    }
    fn missing(what: &str) -> Refusal {
        Refusal::new(StatusCode::NOT_FOUND, "not_found", format!("there is no such {what}"))
    }
    fn not_kept(e: impl std::fmt::Display) -> Refusal {
        Refusal::new(StatusCode::INTERNAL_SERVER_ERROR, "not_kept", format!("OAIY could not write its record of this, so nothing was sent: {e}"))
    }
}

type Answer<T> = Result<T, Refusal>;

/// What is kept of an app the owner let in. Its token is kept as a hash.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Session {
    pub id: String,
    token_hash: String,
    pub app: asks::App,
    pub from: asks::From,
    pub agents: Vec<binding::Binding>,
    /// Whether OAIY may send its questions to a company's model, where the order has one.
    #[serde(default)]
    pub cloud: bool,
    /// The most all of its runs may cost together, in billionths of a dollar.
    pub ceiling: u64,
    pub created_ms: i64,
    pub expires_ms: i64,
    /// When it was ended before its time, by the owner or by the app itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_ms: Option<i64>,
    /// A run of an earlier session the owner let this one go on with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumes: Option<String>,
}

impl Session {
    pub fn live(&self, now: i64) -> bool {
        self.ended_ms.is_none() && now < self.expires_ms
    }
    fn agent(&self, id: &str) -> Option<&binding::Binding> {
        self.agents.iter().find(|a| a.agent == id)
    }
}

#[derive(Default)]
struct Inner {
    asks: Vec<asks::Ask>,
    sessions: Vec<Session>,
    prices: Vec<money::Price>,
    routes: Vec<routing::Order>,
    runs: HashMap<String, run::Run>,
    queue: queue::Queue,
}

impl Inner {
    /// What a session's runs have cost, and what is held for calls whose cost is not known (yet).
    fn spent_by(&self, session: &str) -> money::Spent {
        self.runs.values().fold(money::Spent::default(), |sum, run| sum.and(run.spent_by(Some(session))))
    }
    /// Whether `session` may open one more.
    fn room_for_a_run(&self, session: &Session) -> Answer<()> {
        if self.runs.values().filter(|r| r.session == session.id).count() >= MAX_RUNS_EACH {
            return Err(Refusal::conflict("too_many_runs", format!("a session opens at most {MAX_RUNS_EACH} runs")));
        }
        Ok(())
    }
    /// Whether `run` still counts towards what an app that is let in may spend: forgotten, its cost would be too.
    fn is_counted(&self, run: &run::Run) -> bool {
        let now = now_ms();
        self.sessions.iter().any(|s| s.live(now) && (run.session == s.id || run.has_cost(&s.id)))
    }
    /// What `model` costs from `provider` at `base_url`, for a token or for a picture.
    fn price(&self, provider: &str, base_url: &str, model: &str, per: money::Per) -> Option<&money::Price> {
        self.prices.iter().find(|p| p.provider == provider && p.base_url == base_url && p.model == model && p.rate.per() == per)
    }
}

/// Everything here, shared by the routes and the calls under way.
pub(crate) struct Core {
    inner: Mutex<Inner>,
    /// Where it is kept; `None` keeps it in memory alone (the tests').
    dir: Option<PathBuf>,
    lanes: lanes::Lanes,
    /// Held while a plain call is taken in: one at a time, so that two of one name do not end up in two runs.
    plain: Mutex<()>,
    /// Said whenever a decision changes: what a caller that waits listens for.
    changed: Notify,
    /// The hold on the folder, for as long as this lives.
    holds: std::sync::OnceLock<std::fs::File>,
}

/// How long a second OAIY on the same folder waits for the first to be gone: one that is started again overlaps with itself.
const HOLD_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

impl Core {
    /// `open`, for as long as no other program has the folder open: two of them would send what waits there twice, and write
    /// over each other's records of what was paid. The second keeps what it is asked in memory alone.
    pub fn open_alone(data_dir: &Path, wait: std::time::Duration) -> Arc<Core> {
        match hold(&data_dir.join(DIR), wait) {
            Ok(held) => {
                let core = Self::open(data_dir);
                let _ = core.holds.set(held);
                core
            }
            Err(e) => {
                log::error!("orchestration: another OAIY has {} open ({e}): this one begins without what is there and keeps nothing", data_dir.display());
                Self::with(Inner::default(), None)
            }
        }
    }

    /// Open what is kept under `data_dir`. A call that was under way when OAIY stopped is settled now: it waits still
    /// (`go_on`), it was never sent, or what became of it is not known.
    pub fn open(data_dir: &Path) -> Arc<Core> {
        let dir = data_dir.join(DIR);
        let mut inner = Inner { sessions: read_list(&dir.join(SESSIONS_FILE)), prices: read_list(&dir.join(PRICES_FILE)), routes: read_list(&dir.join(ROUTES_FILE)), ..Inner::default() };
        // (a try of the owner's own ended with the window it was asked in: nobody waits for its answers any more)
        let mut ended = false;
        for s in inner.sessions.iter_mut().filter(|s| s.from == asks::From::Own && s.ended_ms.is_none()) {
            s.ended_ms = Some(now_ms());
            ended = true;
        }
        for path in std::fs::read_dir(dir.join(RUNS_DIR)).into_iter().flatten().flatten().map(|e| e.path()) {
            if path.extension().is_none_or(|e| e != "jsonl") {
                continue;
            }
            match run::Run::read(&path) {
                Ok(run) => {
                    inner.runs.insert(run.id.clone(), run);
                }
                Err(e) => {
                    // What it cost is not known, and so not what the apps that are let in have left: they ask again.
                    let aside = path.with_extension("jsonl.unreadable");
                    let moved = std::fs::rename(&path, &aside).is_ok();
                    log::error!("orchestration: {} was not read ({e}), and every app is to ask again", if moved { &aside } else { &path }.display());
                    let now = now_ms();
                    inner.sessions.iter_mut().filter(|s| s.live(now)).for_each(|s| s.ended_ms = Some(now));
                    ended = true;
                }
            }
        }
        let now = now_ms();
        let mut waited = queue::read_jobs(&dir, |call| {
            let d = inner.runs.get(&call.run)?.decision(&call.request).filter(|d| d.attempt == call.attempt && d.under_way() && d.may_go_on())?;
            inner.sessions.iter().any(|s| s.id == d.session && s.live(now)).then_some(d.asked_ms)
        });
        for run in inner.runs.values_mut() {
            let id = run.id.clone();
            run.settle_interrupted(|request| waited.iter().any(|call| call.run == id && call.request == request));
        }
        waited.retain(|call| inner.runs.get(&call.run).is_some_and(|run| run.wants(&call.request, call.attempt)));
        inner.queue.waited = waited;
        let core = Self::with(inner, Some(dir));
        core.clear_pictures();
        if ended {
            if let Err(e) = core.save_sessions(&mut core.lock()) {
                log::error!("orchestration: {e}");
            }
        }
        core
    }

    fn with(inner: Inner, dir: Option<PathBuf>) -> Arc<Core> {
        Arc::new(Core { inner: Mutex::new(inner), dir, lanes: lanes::Lanes::default(), plain: Mutex::default(), changed: Notify::new(), holds: std::sync::OnceLock::new() })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run_path(&self, run: &str) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(RUNS_DIR).join(format!("{run}.jsonl")))
    }

    /// Write the sessions as they are now. Called with the lock held, so two writers cannot cross. One whose charge the owner
    /// has yet to settle is kept, as their page lists it by its session.
    fn save_sessions(&self, inner: &mut Inner) -> std::io::Result<()> {
        let over = inner.sessions.len().saturating_sub(KEEP_SESSIONS);
        if over > 0 {
            let now = now_ms();
            let done: Vec<String> = inner.sessions.iter().filter(|s| !s.live(now) && inner.spent_by(&s.id).held == 0).take(over).map(|s| s.id.clone()).collect();
            inner.sessions.retain(|s| !done.contains(&s.id));
        }
        self.save(SESSIONS_FILE, &inner.sessions)
    }

    fn save<T: Serialize>(&self, name: &str, list: &[T]) -> std::io::Result<()> {
        let Some(dir) = &self.dir else { return Ok(()) };
        crate::secret_file::write(&dir.join(name), serde_json::to_vec_pretty(list)?)
    }

    /// Let go of the oldest runs that are over, past [`KEEP_RUNS`]. One that still holds money is kept.
    fn prune(&self, inner: &mut Inner) {
        let over = inner.runs.len().saturating_sub(KEEP_RUNS);
        if over == 0 {
            return;
        }
        let mut done: Vec<(i64, String)> =
            inner.runs.values().filter(|r| !r.open(now_ms()) && r.spent().held == 0 && !inner.is_counted(r)).map(|r| (r.opened_ms, r.id.clone())).collect();
        done.sort();
        for (_, id) in done.into_iter().take(over) {
            self.forget_run(inner, &id);
        }
    }

    fn forget_run(&self, inner: &mut Inner, id: &str) {
        if let Some(run) = inner.runs.remove(id) {
            self.drop_pictures(&run.pictures());
        }
        if let Some(path) = self.run_path(id) {
            let _ = std::fs::remove_file(path);
        }
    }

    /// End a session now: its token is worth nothing from here on, and what it had under way stops.
    fn end_session(&self, id: &str) -> Answer<()> {
        let mut inner = self.lock();
        let at = inner.sessions.iter().position(|s| s.id == id).ok_or_else(|| Refusal::missing("session"))?;
        if inner.sessions[at].ended_ms.is_none() {
            inner.sessions[at].ended_ms = Some(now_ms());
        }
        let now = now_ms();
        let runs: Vec<(String, bool)> = inner.runs.values().map(|r| (r, r.session == id && r.open(now))).filter(|(r, own)| *own || r.under_way(id) > 0).map(|(r, own)| (r.id.clone(), own)).collect();
        for (run, own) in runs {
            // (a newer session may have gone on with the run: there only what this one had asked stops)
            let stopped = if own { self.stop_run(&mut inner, &run, run::Why::SessionEnded) } else { self.stop_asked(&mut inner, &run, id) };
            // (the calls are stopped whether or not the record of it could be written)
            if let Err(e) = stopped {
                log::warn!("orchestration: run {run}: {}", e.message);
            }
        }
        self.save_sessions(&mut inner).map_err(Refusal::not_kept)?;
        drop(inner);
        self.changed.notify_waiters();
        Ok(())
    }

    /// Stop a run: what waits is dropped, what is under way is stopped (a model may charge for what it had done).
    fn stop_run(&self, inner: &mut Inner, id: &str, why: run::Why) -> Answer<()> {
        self.ground(inner, id, |_| true);
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        run.stop(why).map_err(Refusal::not_kept)
    }

    /// Stop what `session` has under way in a run that another session goes on with.
    fn stop_asked(&self, inner: &mut Inner, id: &str, session: &str) -> Answer<()> {
        let asked = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?.asked_by(session);
        self.ground(inner, id, |request| asked.iter().any(|a| a == request));
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        run.cancel(Some(session)).map_err(Refusal::not_kept)
    }
}

fn hold(dir: &Path, wait: std::time::Duration) -> std::io::Result<std::fs::File> {
    crate::secret_file::create_private_dir(dir)?;
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join(".lock"))?;
    let until = std::time::Instant::now() + wait;
    loop {
        match fs2::FileExt::try_lock_exclusive(&file) {
            Ok(()) => return Ok(file),
            Err(e) if std::time::Instant::now() >= until => return Err(e),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    }
}

/// A list kept as JSON: empty when there is no file, and when it cannot be read, which is said and kept aside (a list
/// written over it would be the end of it).
fn read_list<T: for<'a> Deserialize<'a>>(path: &Path) -> Vec<T> {
    let text = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            log::warn!("orchestration: {} was not read: {e}", path.display());
            return Vec::new();
        }
    };
    serde_json::from_slice(&text).unwrap_or_else(|e| {
        let aside = crate::secret_file::keep_aside(path);
        log::warn!("orchestration: {} is not one of ours: {e} (kept aside: {aside:?})", path.display());
        Vec::new()
    })
}

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// `<prefix><32 hex digits>`: a name nobody can guess.
fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", uuid::Uuid::new_v4().simple())
}

fn sha256(bytes: impl AsRef<[u8]>) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes.as_ref()).iter().map(|b| format!("{b:02x}")).collect()
}

/// Whether `id` is a name an app may give something of its own (a request, a step, an event, an agent).
fn is_name(id: &str) -> bool {
    !id.is_empty() && id.len() <= 96 && id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b':'))
}

/// An amount as the API says it.
fn usd(nano: u64) -> Value {
    json!(money::to_usd(nano))
}
