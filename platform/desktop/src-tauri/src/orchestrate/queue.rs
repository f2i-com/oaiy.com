//! The queue: what is asked waits for its turn, and is done one after another (`lanes` says whose turn it is) until all of
//! it is done. What waits is kept on the disk beside its run, so that it goes on when OAIY was closed in between. The
//! owner sees all of it, and can take one out.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use tokio::task::AbortHandle;

use super::call::{lane_of, Call, Line, What};
use super::run::{Decision, Status};
use super::{now_ms, sha256, Answer, Core, Inner, Refusal};
use crate::ai::AiState;

const JOBS_DIR: &str = "jobs";
/// How many of those that are over the owner is shown, the newest first.
const LATELY: usize = 12;

/// A question, by its run and its request.
pub(super) type Key = (String, String);

/// A call that waits or is being made: what stopping it stops, and its place.
pub(super) struct Flying {
    call: AbortHandle,
    attempt: u32,
    session: String,
    /// Whose turns it waits for: its first choice's.
    lane: String,
    since: u64,
    /// The engine has it, but does something else first (a phone call): it waits all the same.
    paused: bool,
    /// What its pictures take of the memory.
    weight: usize,
}

#[derive(Default)]
pub(super) struct Queue {
    flying: HashMap<Key, Flying>,
    count: u64,
    /// What waited when OAIY was closed, until there are models to ask again.
    pub waited: Vec<Call>,
}

impl Queue {
    /// How many that came before it are waiting or being answered.
    fn ahead(&self, key: &Key) -> usize {
        self.flying.get(key).map_or(0, |own| self.flying.values().filter(|f| f.lane == own.lane && f.since < own.since).count())
    }
    fn place(&self, key: &Key) -> u64 {
        self.flying.get(key).map_or(u64::MAX, |f| f.since)
    }
    fn is_paused(&self, key: &Key) -> bool {
        self.flying.get(key).is_some_and(|f| f.paused)
    }
    /// End every call as closing OAIY does: nothing of it is written down.
    #[cfg(test)]
    pub fn close(&self) {
        self.flying.values().for_each(|f| f.call.abort());
    }
    /// What the pictures that wait take of the memory: those of `session`, and of all together.
    pub fn weights(&self, session: &str) -> (usize, usize) {
        self.flying.values().fold((0, 0), |(own, all), f| (own + if f.session == session { f.weight } else { 0 }, all + f.weight))
    }
}

impl Inner {
    /// Add to `told`, a question of `run` as it is told of, how it stands in the queue.
    pub(super) fn placed(&self, run: &str, mut told: Value) -> Value {
        let key = (run.to_string(), told["requestId"].as_str().unwrap_or_default().to_string());
        let paused = self.queue.is_paused(&key);
        if paused {
            told["status"] = json!(Status::Queued);
        }
        if told["status"] == json!(Status::Queued) {
            told["queue"] = json!({ "ahead": self.queue.ahead(&key), "paused": paused });
        }
        told
    }

    /// The same for each of the `decisions` in `whole`, which tells of `run`.
    pub(super) fn placed_all(&self, run: &str, mut whole: Value) -> Value {
        for told in whole["decisions"].as_array_mut().into_iter().flatten() {
            *told = self.placed(run, told.take());
        }
        whole
    }
    pub(super) fn whole(&self, run: &super::run::Run) -> Value {
        self.placed_all(&run.id, run.whole())
    }

    /// What waits and what is being answered, in the order it came; and what was done lately, the last first.
    pub(super) fn under_way(&self) -> (Vec<Value>, Vec<Value>) {
        let told = |run: &super::run::Run, d: &Decision| {
            let app = self.sessions.iter().find(|s| s.id == d.session).map(|s| json!({ "name": s.app.name, "from": s.from }));
            let mut told = self.placed(&run.id, run.in_queue(d));
            told["app"] = app.unwrap_or_else(|| json!({ "name": run.app, "from": null }));
            told
        };
        let (mut now, mut over) = (Vec::new(), Vec::new());
        for run in self.runs.values() {
            now.extend(run.decisions.iter().filter(|d| d.under_way()).map(|d| (self.queue.place(&(run.id.clone(), d.request.clone())), run, d)));
            over.extend(run.decisions.iter().rev().take(LATELY).filter(|d| !d.under_way()).map(|d| (std::cmp::Reverse(d.ended_ms), run, d)));
        }
        now.sort_by_key(|(at, ..)| *at);
        over.sort_by_key(|(at, ..)| *at);
        (now.into_iter().map(|(_, run, d)| told(run, d)).collect(), over.into_iter().take(LATELY).map(|(_, run, d)| told(run, d)).collect())
    }
}

impl Core {
    /// Send a call on its way: it waits for its turn, and is made.
    pub(super) fn fly(self: &Arc<Self>, ai: &AiState, inner: &mut Inner, call: Call, again: bool) {
        let key = call.key();
        let lane = call.ways.first().map(|way| lane_of(way).0).unwrap_or_default();
        // (one that is answered at once needs no place to be found at later)
        let waits = matches!(call.what, What::Pictures { .. }) || inner.queue.flying.values().any(|f| f.lane == lane);
        let (core, ai) = (self.clone(), ai.clone());
        let (attempt, session, weight) = (call.attempt, call.session.id.clone(), call.weight());
        inner.queue.count += 1;
        let since = inner.queue.count;
        // (its place is taken here and now: the tasks of those that come together begin in any order. One that waited while OAIY
        // was closed keeps nobody waiting until its model is up.)
        let places = if again { Vec::new() } else { self.stand(inner, &call, &call.ways.iter().collect::<Vec<_>>(), since, false) };
        let line = Line { came: since, places };
        let task = tokio::spawn(async move {
            if waits && !again {
                core.keep_job(&call);
            }
            core.work(&ai, call, line, again).await
        });
        inner.queue.flying.insert(key, Flying { call: task.abort_handle(), attempt, session, lane, since, paused: false, weight });
    }

    /// The call is over, or is to be: it is under way no more. `attempt` is which one of it, where another may have taken its
    /// place by now.
    pub(super) fn land(&self, inner: &mut Inner, key: &Key, attempt: Option<u32>) -> Option<AbortHandle> {
        let own = inner.queue.flying.get(key).map(|f| f.attempt).filter(|own| attempt.is_none_or(|a| a == *own))?;
        self.drop_job(key, own);
        inner.queue.flying.remove(key).map(|f| f.call)
    }

    /// Stop the calls of `run` that `which` names.
    pub(super) fn ground(&self, inner: &mut Inner, run: &str, which: impl Fn(&str) -> bool) {
        let keys: Vec<Key> = inner.queue.flying.keys().filter(|(r, request)| r == run && which(request)).cloned().collect();
        for key in keys {
            if let Some(call) = self.land(inner, &key, None) {
                call.abort();
            }
        }
    }

    /// Whether `call` waits for a model that does something else first. That can take long: it is kept from then on.
    pub(super) fn pause(&self, call: &Call, paused: bool) {
        if paused {
            self.keep_job(call);
        }
        if let Some(f) = self.lock().queue.flying.get_mut(&call.key()) {
            f.paused = paused;
        }
        self.changed.notify_waiters();
    }

    /// Take one question out of the queue, or stop its answer: the others go on. What had left may still be charged for.
    pub(super) fn cancel_one(&self, run: &str, request: &str) -> Answer<()> {
        let mut inner = self.lock();
        let found = inner.runs.get(run).and_then(|r| r.decision(request)).map(|d| (d.under_way(), if d.status == Status::Running { d.held } else { 0 }));
        let (under_way, held) = found.ok_or_else(|| Refusal::missing("question"))?;
        if under_way {
            self.ground(&mut inner, run, |r| r == request);
            let run = inner.runs.get_mut(run).ok_or_else(|| Refusal::missing("run"))?;
            let kept = run.cancelled(request, held);
            drop(inner);
            self.changed.notify_waiters();
            kept.map_err(Refusal::not_kept)?;
        }
        Ok(())
    }

    /// Whether a question can be stopped without a charge: it waits, or a model has it that costs nothing.
    pub(super) fn is_free_to_stop(&self, run: &str, request: &str) -> bool {
        self.lock().runs.get(run).and_then(|r| r.decision(request)).is_some_and(|d| d.under_way() && d.may_go_on())
    }

    /// Go on with what waited when OAIY was closed, by the owner's orders as they are now.
    pub(super) fn go_on(self: &Arc<Self>, ai: &AiState) {
        let mut inner = self.lock();
        for mut call in std::mem::take(&mut inner.queue.waited) {
            let session = inner.sessions.iter().find(|s| s.id == call.session.id).cloned();
            let Some((session, binding)) = session.and_then(|s| s.agent(&call.binding.agent).cloned().map(|b| (s, b))) else { continue };
            call.ways = inner.ways(session.cloud, &binding, call.what.work(binding.work));
            (call.session, call.binding) = (session, binding);
            self.fly(ai, &mut inner, call, true);
        }
    }

    fn job_path(&self, key: &Key, attempt: u32) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(JOBS_DIR).join(format!("{}.json", &sha256(format!("{} {attempt} {}", key.0, key.1))[..32])))
    }
    fn drop_job(&self, key: &Key, attempt: u32) {
        if let Some(path) = self.job_path(key, attempt) {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Keep `call` on the disk while it waits, so that it can be gone on with.
    fn keep_job(&self, call: &Call) {
        let Some(path) = self.job_path(&call.key(), call.attempt).filter(|p| !p.exists()) else { return };
        let kept = serde_json::to_vec(call).map_err(std::io::Error::from).and_then(|text| crate::secret_file::write(&path, text));
        if let Err(e) = kept {
            log::warn!("orchestration: {} is not kept while it waits: {e}", call.request);
        }
        // (stopped as it was written: whoever stopped it found nothing to take away)
        if !self.lock().runs.get(&call.run).is_some_and(|run| run.wants(&call.request, call.attempt)) {
            self.drop_job(&call.key(), call.attempt);
        }
    }
}

/// The calls that waited when OAIY was closed, the first that came first, and only those `goes_on` still knows. The rest is let go.
pub(super) fn read_jobs(dir: &Path, goes_on: impl Fn(&Call) -> Option<i64>) -> Vec<Call> {
    let mut found: Vec<(i64, Call)> = Vec::new();
    for path in std::fs::read_dir(dir.join(JOBS_DIR)).into_iter().flatten().flatten().map(|e| e.path()) {
        let call = std::fs::read(&path).ok().and_then(|bytes| serde_json::from_slice::<Call>(&bytes).ok());
        match call.and_then(|call| Some((goes_on(&call)?, call))) {
            Some(one) if one.1.waits_until_ms > now_ms() => found.push(one),
            _ => drop(std::fs::remove_file(&path)),
        }
    }
    found.sort_by_key(|(asked, _)| *asked);
    found.into_iter().map(|(_, call)| call).collect()
}
