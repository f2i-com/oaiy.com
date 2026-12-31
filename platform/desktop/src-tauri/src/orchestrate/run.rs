//! A run: one play of a game, one job. Its file is the run: every change is a record written (and on the disk) before
//! anything relies on it, and what is held in memory is only ever what the records say, so a run that OAIY or its
//! computer stopped in the middle of goes on from where its records end, without asking a model twice.

use std::collections::BTreeMap;
use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::binding::{Binding, Way};
use super::call::PICTURES;
use super::decision::{Event, Question, Told, Turn};
use super::money::Spent;
use super::pictures::Picture;
use super::routing::Work;
use super::{now_ms, sha256, usd, Answer, Refusal};

/// The version of the contract an app says it is written for.
pub(super) const SCHEMA_VERSION: u32 = 1;
/// The step the plain chats of a session are kept under (`/api/orchestration/v1/chat/completions`): each its own.
pub(super) const CHAT_STEP: &str = "chat:";

/// One of a run's agents: what the app told it to be, and how it is to answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
pub(super) struct Agent {
    pub id: String,
    /// The app's own words to the model: who the agent is and what it is after. Never in a replay.
    pub instructions: String,
    pub output_limit: Option<u32>,
    /// How much of its history the model is shown, in bytes (the oldest is left out first).
    pub history_limit: Option<usize>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// `none`, `low`, `medium` or `high`, for a model that thinks before it answers.
    pub reasoning: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Why {
    /// The app ended it.
    Cancelled,
    /// The session it ran under was ended, by the owner or the app.
    SessionEnded,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Outcome {
    Committed,
    /// The app's rules did not allow it after all: nothing changed.
    Rejected,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Commit {
    pub outcome: Outcome,
    /// The version the app's state has after it.
    pub state_version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_hash: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// What came of asking a model, and what it cost.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct Ended {
    /// The model that says it answered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// What it cost, when that is known; what stays held for it, when it is not.
    pub charged: u64,
    pub held: u64,
    pub latency_ms: u64,
}

/// A line of a run's file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub(super) enum Record {
    Opened { run: String, open_id: String, session: String, app: String, origin: Option<String>, budget: u64, deadline_ms: i64, agents: Vec<Agent>, bindings: Vec<Binding> },
    /// Gone on with under a newer session, which the owner approved for it.
    Resumed { session: String, bindings: Vec<Binding>, deadline_ms: i64, budget: u64 },
    Asked { request: String, attempt: u32, step: String, agent: String, session: String, state_version: u64, hash: String, held: u64, #[serde(default)] private: Vec<String>, #[serde(default)] events: Vec<Event>, #[serde(default)] told: Option<Told>, #[serde(default)] work: Option<Work> },
    /// It left for this model: from here on it may cost what is held.
    Sent { request: String, way: Way, held: u64, price_version: Option<u32> },
    /// That model did not take it, which cost nothing: the next in the order is asked.
    Passed { request: String, model: String, why: String },
    Decided { request: String, action: String, arguments: Map<String, Value>, #[serde(flatten)] ended: Ended },
    Failed { request: String, code: String, message: String, #[serde(flatten)] ended: Ended },
    Cancelled { request: String, held: u64 },
    /// The owner looked at their provider's account and says what an unconfirmed call came to.
    Settled { request: String, charged: u64 },
    Applied { request: String, #[serde(flatten)] commit: Commit },
    Stopped { why: Why },
}

#[derive(Serialize, Deserialize)]
struct Line {
    seq: u64,
    at_ms: i64,
    #[serde(flatten)]
    record: Record,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Status {
    Queued,
    Running,
    Decided,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug)]
pub(super) struct Decision {
    pub request: String,
    pub step: String,
    pub agent: String,
    pub session: String,
    /// The kind of work it is, where it is said (an older record does not).
    work: Option<Work>,
    state_version: u64,
    hash: String,
    pub attempt: u32,
    pub status: Status,
    /// What this attempt may still cost.
    pub held: u64,
    /// What its attempts did cost, by the session that asked: one that goes on with the run takes over none of it.
    paid: BTreeMap<String, u64>,
    /// The model it was sent to last, and what the price it is charged at is.
    way: Option<Way>,
    price_version: Option<u32>,
    /// The models that did not take it before that one, and why.
    pub passed: Vec<(String, String)>,
    pub action: Option<String>,
    pub arguments: Map<String, Value>,
    /// The actions whose arguments are for this agent and the app alone.
    private: Vec<String>,
    model: Option<String>,
    usage: Option<Usage>,
    latency_ms: u64,
    pub failure: Option<(String, String)>,
    pub commit: Option<Commit>,
    pub asked_ms: i64,
    sent_ms: i64,
    pub ended_ms: i64,
    told: Option<Told>,
}

impl Decision {
    pub fn under_way(&self) -> bool {
        matches!(self.status, Status::Queued | Status::Running)
    }
    /// Whether it can go on where OAIY was closed: it never left, or left for a model that costs nothing.
    pub fn may_go_on(&self) -> bool {
        self.status == Status::Queued || (self.status == Status::Running && self.held == 0)
    }
    /// The pictures that were made for it.
    fn pictures(&self) -> Vec<Picture> {
        let made = self.arguments.get(PICTURES).filter(|_| self.told.is_none() && self.action.as_deref() == Some(PICTURES));
        made.and_then(|all| serde_json::from_value(all.clone()).ok()).unwrap_or_default()
    }
    pub fn charged(&self) -> u64 {
        self.paid.values().fold(0, |sum, c| sum.saturating_add(*c))
    }
    fn pay(&mut self, charged: u64) {
        if charged > 0 {
            let paid = self.paid.entry(self.session.clone()).or_default();
            *paid = paid.saturating_add(charged);
        }
    }
    pub fn is_same(&self, hash: &str) -> bool {
        self.hash == hash
    }
    /// It may have cost something, and nobody has said what.
    pub fn uncertain(&self) -> bool {
        self.held > 0 && !self.under_way()
    }
    fn is_private(&self) -> bool {
        self.action.as_ref().is_some_and(|a| self.private.contains(a))
    }
    fn settlement(&self) -> &'static str {
        match (self.under_way(), self.held, self.price_version) {
            (true, 1.., _) => "pending",
            (_, _, None) => "free",
            (false, 0, _) => "settled",
            _ => "uncertain",
        }
    }
}

pub(crate) struct Run {
    pub id: String,
    pub open_id: String,
    pub session: String,
    pub app: String,
    pub origin: Option<String>,
    pub opened_ms: i64,
    pub budget: u64,
    pub deadline_ms: i64,
    pub agents: Vec<Agent>,
    pub bindings: Vec<Binding>,
    /// The version the app's state is at, as far as it has said.
    pub version: u64,
    /// The version each step is asked at: everyone who decides in a step decides on the same state.
    steps: BTreeMap<String, u64>,
    /// Which step took the state to which version.
    raised: Vec<(u64, String)>,
    /// Every event told, by its id: what it said, and who may know of it.
    events: Vec<(String, Event)>,
    pub decisions: Vec<Decision>,
    /// The requests put into effect or turned down, in that order.
    applied: Vec<String>,
    stopped: Option<Why>,
    seq: u64,
    path: Option<PathBuf>,
    /// How much of the file is whole records: what is past it was being written when that was cut short, and the next record
    /// is written over it.
    whole: u64,
}

/// How a question stands with a run.
pub(super) enum Standing {
    /// It was asked before: what is kept is the answer.
    Known,
    /// It is to be asked, telling the agent this.
    New(Told),
}

impl Run {
    pub fn open_new(record: Record, path: Option<PathBuf>) -> std::io::Result<Run> {
        let mut run = Run::blank(path);
        run.add(record)?;
        Ok(run)
    }

    fn blank(path: Option<PathBuf>) -> Run {
        Run {
            id: String::new(), open_id: String::new(), session: String::new(), app: String::new(), origin: None, opened_ms: 0,
            budget: 0, deadline_ms: 0, agents: Vec::new(), bindings: Vec::new(), version: 0, steps: BTreeMap::new(), raised: Vec::new(),
            events: Vec::new(), decisions: Vec::new(), applied: Vec::new(), stopped: None, seq: 0, path, whole: 0,
        }
    }

    /// The run a file holds.
    pub fn read(path: &Path) -> Result<Run, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let mut run = Run::blank(Some(path.to_path_buf()));
        // (what follows the last whole line was being written when the computer stopped: nothing had relied on it)
        let whole = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |at| at + 1);
        run.whole = whole as u64;
        for (i, line) in bytes[..whole].split(|b| *b == b'\n').enumerate().filter(|(_, l)| !l.is_empty()) {
            run.apply(serde_json::from_slice::<Line>(line).map_err(|e| format!("line {}: {e}", i + 1))?);
        }
        if run.id.is_empty() { Err("it does not begin with the run".into()) } else { Ok(run) }
    }

    /// Write `record` and take it up. It is on the disk when this returns.
    pub fn add(&mut self, record: Record) -> std::io::Result<()> {
        let line = Line { seq: self.seq + 1, at_ms: now_ms(), record };
        if let Some(path) = &self.path {
            if let Some(dir) = path.parent().filter(|d| !d.is_dir()) {
                crate::secret_file::create_private_dir(dir)?;
            }
            let mut text = serde_json::to_vec(&line)?;
            text.push(b'\n');
            let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
            match file.metadata()?.len() {
                there if there < self.whole => return Err(std::io::Error::other("the run's file is not as it was left")),
                there if there > self.whole => file.set_len(self.whole)?,
                _ => {}
            }
            file.seek(SeekFrom::Start(self.whole))?;
            file.write_all(&text)?;
            file.sync_data()?;
            self.whole += text.len() as u64;
        }
        self.apply(line);
        Ok(())
    }

    fn apply(&mut self, line: Line) {
        self.seq = line.seq;
        let at = line.at_ms;
        match line.record {
            Record::Opened { run, open_id, session, app, origin, budget, deadline_ms, agents, bindings } => {
                (self.id, self.open_id, self.session, self.app, self.origin) = (run, open_id, session, app, origin);
                (self.budget, self.deadline_ms, self.agents, self.bindings, self.opened_ms) = (budget, deadline_ms, agents, bindings, line.at_ms);
            }
            Record::Resumed { session, bindings, deadline_ms, budget } => {
                (self.session, self.bindings, self.deadline_ms, self.budget, self.stopped) = (session, bindings, deadline_ms, budget, None);
            }
            Record::Asked { request, attempt, step, agent, session, state_version, hash, held, private, events, told, work } => {
                if state_version > self.version {
                    self.version = state_version;
                    self.raised.push((state_version, step.clone()));
                }
                if told.is_some() {
                    self.steps.entry(step.clone()).or_insert(state_version);
                }
                for event in events {
                    if !self.events.iter().any(|(_, e)| e.id == event.id) {
                        self.events.push((step.clone(), event));
                    }
                }
                let before = self.decisions.iter().position(|d| d.request == request).map(|i| self.decisions.remove(i));
                self.decisions.push(Decision {
                    request, step, agent, session, work, state_version, hash, attempt, status: Status::Queued, held, private,
                    way: None, price_version: None, passed: Vec::new(),
                    paid: before.as_ref().map(|d| d.paid.clone()).unwrap_or_default(), told: before.and_then(|d| d.told).or(told),
                    action: None, arguments: Map::new(), model: None, usage: None, latency_ms: 0, failure: None, commit: None, asked_ms: at, sent_ms: 0, ended_ms: 0,
                });
            }
            Record::Sent { request, way, held, price_version } => self.change(&request, |d| {
                (d.status, d.way, d.held, d.price_version, d.sent_ms) = (Status::Running, Some(way), held, price_version, at);
            }),
            Record::Passed { request, model, why } => self.change(&request, |d| {
                (d.status, d.way, d.held, d.price_version) = (Status::Queued, None, 0, None);
                // (one that is busy is gone back to, and found busy again)
                if !d.passed.contains(&(model.clone(), why.clone())) {
                    d.passed.push((model, why));
                }
            }),
            Record::Decided { request, action, arguments, ended } => self.change(&request, |d| {
                d.end(ended, at);
                (d.status, d.action, d.arguments) = (Status::Decided, Some(action), arguments);
            }),
            Record::Failed { request, code, message, ended } => self.change(&request, |d| {
                d.end(ended, at);
                (d.status, d.failure) = (Status::Failed, Some((code, message)));
            }),
            Record::Cancelled { request, held } => self.change(&request, |d| {
                (d.status, d.held, d.ended_ms, d.failure) = (Status::Cancelled, held, at, Some(("cancelled".into(), "it was stopped before it had answered".into())));
            }),
            Record::Settled { request, charged } => self.change(&request, |d| {
                d.held = 0;
                d.pay(charged);
            }),
            Record::Applied { request, commit } => {
                if commit.outcome == Outcome::Committed {
                    let step = self.decision(&request).map(|d| d.step.clone()).unwrap_or_default();
                    self.version = commit.state_version;
                    self.raised.push((commit.state_version, step));
                }
                self.applied.push(request.clone());
                self.change(&request, |d| d.commit = Some(commit));
            }
            Record::Stopped { why } => self.stopped = Some(why),
        }
    }

    fn change(&mut self, request: &str, with: impl FnOnce(&mut Decision)) {
        if let Some(d) = self.decisions.iter_mut().find(|d| d.request == request) {
            with(d);
        }
    }

    pub fn decision(&self, request: &str) -> Option<&Decision> {
        self.decisions.iter().find(|d| d.request == request)
    }

    /// A picture that was made in it.
    pub fn picture(&self, id: &str) -> Option<Picture> {
        self.decisions.iter().flat_map(Decision::pictures).find(|p| p.id == id)
    }
    pub fn pictures(&self) -> Vec<Picture> {
        self.decisions.iter().flat_map(Decision::pictures).collect()
    }

    pub fn open(&self, now: i64) -> bool {
        self.stopped.is_none() && now < self.deadline_ms
    }

    pub fn agent(&self, id: &str) -> Option<&Agent> {
        self.agents.iter().find(|a| a.id == id)
    }

    pub fn spent(&self) -> Spent {
        self.spent_by(None)
    }
    /// What it cost, or what the part of it under `session` did.
    pub fn spent_by(&self, session: Option<&str>) -> Spent {
        self.decisions.iter().fold(Spent::default(), |sum, d| sum.and(match session {
            None => Spent { charged: d.charged(), held: d.held },
            Some(s) => Spent { charged: d.paid.get(s).copied().unwrap_or(0), held: if d.session == s { d.held } else { 0 } },
        }))
    }

    /// Whether `session` asked anything of it: what that cost is the session's to count.
    pub fn has_cost(&self, session: &str) -> bool {
        self.decisions.iter().any(|d| d.session == session || d.paid.contains_key(session))
    }

    /// How many of `session`'s questions are under way in it.
    pub fn under_way(&self, session: &str) -> usize {
        self.decisions.iter().filter(|d| d.session == session && d.under_way()).count()
    }

    /// The questions of `session`'s that are under way in it.
    pub fn asked_by(&self, session: &str) -> Vec<String> {
        self.decisions.iter().filter(|d| d.session == session && d.under_way()).map(|d| d.request.clone()).collect()
    }

    /// What `session` asked of it that may have been charged for, which nobody has confirmed.
    pub fn uncertain<'a>(&'a self, session: &'a str) -> impl Iterator<Item = &'a Decision> {
        self.decisions.iter().filter(move |d| d.session == session && d.uncertain())
    }

    /// Whether this attempt is still wanted. A call that was stopped may be running yet for a moment, and must write nothing:
    /// its question is settled, and would be under way again with nobody to end it.
    pub fn wants(&self, request: &str, attempt: u32) -> bool {
        self.decision(request).is_some_and(|d| d.attempt == attempt && d.under_way())
    }

    /// Whether anything new may be asked of it.
    pub fn must_be_open(&self) -> Answer<()> {
        match self.stopped {
            _ if self.open(now_ms()) => Ok(()),
            Some(Why::Cancelled) => Err(Refusal::conflict("run_over", "this run was cancelled")),
            Some(Why::SessionEnded) => Err(Refusal::conflict("run_over", "the session this run was opened in has ended")),
            None => Err(Refusal::conflict("run_over", "this run is past its deadline")),
        }
    }

    /// Whether `request` was asked before, as this same question (`hash`) at this `attempt`; or why it may not be asked now.
    pub fn knows(&self, request: &str, hash: &str, attempt: u32) -> Answer<bool> {
        if let Some(d) = self.decision(request) {
            if d.hash != hash {
                return Err(Refusal::conflict("request_reused", "this requestId was used for another question"));
            }
            if attempt == d.attempt {
                return Ok(true);
            }
            if attempt != d.attempt + 1 || d.under_way() || d.status == Status::Decided {
                return Err(Refusal::conflict("not_retried", format!("this request is at attempt {} and is {}", d.attempt, json!(d.status).as_str().unwrap_or(""))));
            }
            if d.uncertain() {
                return Err(Refusal::conflict("reconcile_first", "whether the last attempt cost anything is not known: its owner settles that in OAIY before it is asked again"));
            }
        } else if attempt != 1 {
            return Err(Refusal::invalid("attempt begins at 1"));
        }
        self.must_be_open().map(|()| false)
    }

    /// How `q` stands with what the run holds: known already, to be asked, or refused (the state has moved on, an event is
    /// not this agent's to know, another question about the same turn is open).
    pub fn standing(&self, q: &Question, hash: &str, attempt: u32) -> Answer<Standing> {
        if self.knows(&q.request_id, hash, attempt)? {
            return Ok(Standing::Known);
        }
        if self.agent(&q.agent_id).is_none() {
            return Err(Refusal::invalid(format!("{} is not one of this run's agents", q.agent_id)));
        }
        for d in self.decisions.iter().filter(|d| d.step == q.step_id && d.agent == q.agent_id && d.request != q.request_id) {
            if d.under_way() {
                return Err(Refusal::conflict("being_decided", format!("{} is being asked about this step already, as {}", q.agent_id, d.request)));
            }
            if d.commit.as_ref().is_some_and(|c| c.outcome == Outcome::Committed) {
                return Err(Refusal::conflict("already_committed", format!("{} has decided this step, as {}", q.agent_id, d.request)));
            }
            if d.uncertain() && d.status != Status::Decided {
                return Err(Refusal::conflict("reconcile_first", format!("whether {} cost anything is not known: its owner settles that in OAIY before this step is asked again", d.request)));
            }
        }
        // Everyone who decides in a step decides on one state, whatever the first of them has changed since.
        match self.steps.get(&q.step_id) {
            Some(at) if *at != q.state_version => {
                return Err(Refusal::conflict("step_version", format!("the step {} is asked at version {at}", q.step_id)).with(json!({ "stateVersion": at })));
            }
            None if q.state_version < self.version => return Err(self.stale()),
            _ => {}
        }
        if self.moved_on(q.state_version, &q.step_id) {
            return Err(self.stale());
        }
        Ok(Standing::New(self.tell(q)?))
    }

    fn stale(&self) -> Refusal {
        Refusal::conflict("stale_state", format!("the app's state is at version {}", self.version)).with(json!({ "stateVersion": self.version }))
    }

    /// Whether another step took the state past `version`.
    fn moved_on(&self, version: u64, step: &str) -> bool {
        self.raised.iter().any(|(to, by)| *to > version && by != step)
    }

    /// What `q` tells its agent: what is new to it, each event only where it may know of it, and never one that changed.
    fn tell(&self, q: &Question) -> Answer<Told> {
        let mut told = Told { step: q.step_id.clone(), events: Vec::new(), observation: q.observation.clone(), pictures: q.images.len() };
        for event in &q.visible_events {
            if let Some((_, before)) = self.events.iter().find(|(_, e)| e.id == event.id) {
                if before != event {
                    return Err(Refusal::conflict("event_changed", format!("the event {} was told before, with other words or to others", event.id)));
                }
            }
            if let Some(to) = &event.to {
                if to.iter().any(|a| self.agent(a).is_none()) {
                    return Err(Refusal::invalid(format!("the event {} is for an agent this run does not have", event.id)));
                }
                if !to.contains(&q.agent_id) {
                    return Err(Refusal::conflict("event_not_for_agent", format!("the event {} is not for {}", event.id, q.agent_id)));
                }
            }
            let known = |t: &Told| t.events.iter().any(|e| e.id == event.id);
            if !known(&told) && !self.told_to(&q.agent_id, &q.request_id).any(|(t, _)| known(t)) {
                told.events.push(Event { to: None, ..event.clone() });
            }
        }
        Ok(told)
    }

    /// What `agent` was told before `request`, the oldest first, and what it answered. Its own history, and nobody else's.
    fn told_to<'a>(&'a self, agent: &'a str, request: &'a str) -> impl Iterator<Item = (&'a Told, &'a Decision)> {
        self.decisions.iter().filter(move |d| d.agent == agent && d.request != request).filter_map(|d| d.told.as_ref().map(|t| (t, d)))
    }

    pub fn turns<'a>(&'a self, agent: &'a str, request: &'a str) -> Vec<Turn<'a>> {
        self.told_to(agent, request)
            .map(|(told, d)| Turn { told, answered: d.action.as_ref().map(|action| json!({ "action": action, "arguments": d.arguments })) })
            .collect()
    }

    /// An answer that could not be written down: it is not given out (nothing would remember it), and what it may have
    /// cost stays held. The file says the same once it is read again (it was sent, and never answered).
    pub fn lose(&mut self, request: &str) {
        self.change(request, |d| {
            // (what had not left cost nothing)
            if d.status == Status::Queued {
                d.held = 0;
            }
            (d.status, d.ended_ms, d.failure) = (Status::Failed, now_ms(), Some(("not_kept".into(), "OAIY could not write the answer down".into())));
        });
    }

    /// The app put a decision into effect, or its rules turned it down. Once: said again it is the same answer.
    pub fn commit(&mut self, request: &str, commit: Commit) -> Answer<()> {
        let d = self.decision(request).ok_or_else(|| Refusal::missing("decision"))?;
        if let Some(before) = &d.commit {
            return match *before == commit {
                true => Ok(()),
                false => Err(Refusal::conflict("already_committed", "this decision was put into effect (or turned down) before, otherwise")
                    .with(json!({ "commit": before }))),
            };
        }
        if d.status != Status::Decided || d.told.is_none() {
            return Err(Refusal::conflict("not_decided", "there is no decision to put into effect"));
        }
        if commit.outcome == Outcome::Committed {
            self.must_be_open()?;
            let twice = self.decisions.iter().any(|o| o.step == d.step && o.agent == d.agent && o.commit.as_ref().is_some_and(|c| c.outcome == Outcome::Committed));
            if twice {
                return Err(Refusal::conflict("already_committed", format!("{} has decided this step already", d.agent)));
            }
            if self.moved_on(d.state_version, &d.step) {
                return Err(self.stale());
            }
            if commit.state_version <= self.version {
                return Err(Refusal::conflict("stale_state", format!("stateVersion must be past {}", self.version)).with(json!({ "stateVersion": self.version })));
            }
        }
        self.add(Record::Applied { request: request.to_string(), commit }).map_err(Refusal::not_kept)
    }

    /// Over, and what was under way with it.
    pub fn stop(&mut self, why: Why) -> std::io::Result<()> {
        let stopped = if self.stopped.is_none() { self.add(Record::Stopped { why }) } else { Ok(()) };
        self.cancel(None).and(stopped)
    }

    /// `request` was stopped: `held` of what it could cost may still be charged for. Its call has ended whether or not that
    /// could be written down.
    pub fn cancelled(&mut self, request: &str, held: u64) -> std::io::Result<()> {
        self.add(Record::Cancelled { request: request.into(), held }).inspect_err(|_| self.lose(request))
    }

    /// Cancel what is under way, or the part of it that `session` asked. What had left may still be charged for.
    pub fn cancel(&mut self, session: Option<&str>) -> std::io::Result<()> {
        let going: Vec<(String, u64)> = self.decisions.iter().filter(|d| d.under_way() && session.is_none_or(|s| d.session == s))
            .map(|d| (d.request.clone(), if d.status == Status::Running { d.held } else { 0 })).collect();
        going.into_iter().map(|(request, held)| self.cancelled(&request, held)).fold(Ok(()), |all, one| all.and(one))
    }

    /// What was under way when OAIY stopped: what waits still (`goes_on`) keeps its place in the queue; what had not left is
    /// free to be asked again; what had may have been charged.
    pub fn settle_interrupted(&mut self, goes_on: impl Fn(&str) -> bool) {
        for d in self.decisions.clone().into_iter().filter(Decision::under_way) {
            if goes_on(&d.request) && d.may_go_on() {
                let model = d.way.as_ref().map(|w| w.name().to_string());
                let waits = model.map_or(Ok(()), |model| self.add(Record::Passed { request: d.request.clone(), model, why: "OAIY was closed before it had answered".into() }));
                if waits.is_ok() {
                    continue;
                }
            }
            let held = if d.status == Status::Running { d.held } else { 0 };
            let message = match held {
                0 => "OAIY was stopped before it was answered: ask again with the next attempt",
                _ => "OAIY was stopped after it was sent, and whether it was answered (and charged) is not known",
            };
            let failed = Record::Failed { request: d.request, code: "interrupted".into(), message: message.into(), ended: Ended { held, ..Ended::default() } };
            if let Err(e) = self.add(failed) {
                log::warn!("orchestration: run {}: {e}", self.id);
            }
        }
    }

    /// A decision as the app is told of it: the model once it has answered, and of a failure what it means to the app. Which
    /// models were tried, from whom, and what each said is the owner's to know.
    pub fn view(&self, d: &Decision) -> Value {
        let answered = d.way.as_ref().filter(|_| d.status == Status::Decided);
        let mut v = json!({
            "requestId": d.request, "stepId": d.step, "agentId": d.agent, "attempt": d.attempt, "status": d.status, "stateVersion": d.state_version,
            "model": { "asked": answered.map(|w| &w.model), "answered": answered.and(d.model.as_ref()), "where": answered.map(|w| w.destination.place()) }, "usage": d.usage, "latencyMs": d.latency_ms,
            "settlement": d.settlement(), "costUsd": usd(d.charged()), "heldUsd": usd(d.held), "priceVersion": d.price_version,
        });
        let pictures = d.pictures();
        if !pictures.is_empty() {
            v[PICTURES] = json!(pictures);
        } else if let Some(action) = &d.action {
            v["action"] = json!(action);
            v["arguments"] = json!(d.arguments);
        }
        if let Some((code, message)) = &d.failure {
            v["error"] = json!({ "code": code, "message": to_app(code, d.held > 0).unwrap_or(message) });
        }
        if let Some(commit) = &d.commit {
            v["commit"] = json!(commit);
        }
        v
    }

    fn state(&self) -> &'static str {
        match self.stopped {
            Some(Why::Cancelled) => "cancelled",
            Some(Why::SessionEnded) => "ended",
            None if now_ms() >= self.deadline_ms => "expired",
            None => "open",
        }
    }

    /// The run as its app is told of it: everything it needs to go on after it was closed.
    pub fn whole(&self) -> Value {
        json!({
            "runId": self.id, "appId": self.app, "schemaVersion": SCHEMA_VERSION, "status": self.state(), "stateVersion": self.version,
            "deadlineMs": self.deadline_ms, "openedAtMs": self.opened_ms,
            "agents": self.bindings.iter().map(shown_binding).collect::<Vec<_>>(),
            "decisions": self.decisions.iter().map(|d| self.view(d)).collect::<Vec<_>>(),
            "budget": self.budget(),
        })
    }

    pub fn budget(&self) -> Value {
        let spent = self.spent();
        json!({ "limitUsd": usd(self.budget), "spentUsd": usd(spent.charged), "heldUsd": usd(spent.held), "leftUsd": usd(self.budget.saturating_sub(spent.total())) })
    }

    /// The run as the owner looks at it: who was asked what kind of thing, which model answered, and what it cost. What an
    /// app and its agents tell each other is not shown (it may be the owner's own game), but for the owner's `own` question.
    pub fn for_owner(&self, own: bool) -> Value {
        let decisions: Vec<Value> = self.decisions.iter().map(|d| {
            let mut v = self.view(d);
            v["askedAtMs"] = json!(d.asked_ms);
            v["provider"] = json!(d.way.as_ref().map(|w| &w.provider_name));
            v["model"] = json!({ "asked": d.way.as_ref().map(|w| &w.model), "answered": d.model, "where": d.way.as_ref().map(|w| w.destination.place()) });
            if let Some((_, message)) = &d.failure {
                v["error"]["message"] = json!(message);
            }
            v["passed"] = d.passed.iter().map(|(model, why)| json!({ "model": model, "why": why })).collect();
            if let Some(o) = v.as_object_mut().filter(|_| !own) {
                o.remove("arguments");
            }
            v
        }).collect();
        json!({ "runId": self.id, "appId": self.app, "status": self.state(), "openedAtMs": self.opened_ms, "deadlineMs": self.deadline_ms,
            "agents": self.bindings.iter().map(shown_binding).collect::<Vec<_>>(), "budget": self.budget(), "decisions": decisions })
    }

    /// A question as the owner's queue shows it: what kind of work it is, for whom, and which model has it or did it.
    pub fn in_queue(&self, d: &Decision) -> Value {
        let binding = self.bindings.iter().find(|b| b.agent == d.agent);
        let way = d.way.as_ref();
        json!({
            "runId": self.id, "requestId": d.request, "agent": binding.map_or(&d.agent, |b| &b.label), "work": d.work.or(binding.map(|b| b.work)).unwrap_or_default(), "status": d.status,
            "askedAtMs": d.asked_ms, "sentAtMs": (d.sent_ms > 0).then_some(d.sent_ms), "endedAtMs": (d.ended_ms > 0).then_some(d.ended_ms),
            "model": d.model.as_deref().or(way.map(Way::name)), "provider": way.map(|w| &w.provider_name), "latencyMs": d.latency_ms,
            "costUsd": usd(d.charged()), "settlement": d.settlement(), "error": d.failure.as_ref().map(|(_, message)| message),
        })
    }

    /// What it takes to play the run again without asking a model: the actions put into effect, in order, with the state
    /// after each. Made of named parts alone, so nothing else can be in it: no instructions, no observations, no words of a
    /// model's but the action it chose. For others (`all` false) what was private is left out, and said to be.
    pub fn replay(&self, all: bool) -> Value {
        let mut withheld = 0;
        let steps: Vec<Value> = self.applied.iter().filter_map(|r| self.decision(r)).filter_map(|d| {
            let commit = d.commit.as_ref().filter(|c| c.outcome == Outcome::Committed)?;
            let mut step = json!({
                "requestId": d.request, "stepId": d.step, "agentId": d.agent, "stateVersion": d.state_version, "action": d.action,
                "model": d.model, "usage": d.usage, "costUsd": usd(d.charged()), "latencyMs": d.latency_ms,
                "after": { "stateVersion": commit.state_version, "stateHash": commit.state_hash },
            });
            if all || !d.is_private() {
                step["arguments"] = json!(d.arguments);
            } else {
                withheld += 1;
                step["withheld"] = json!(true);
            }
            Some(step)
        }).collect();
        let events: Vec<Value> = self.events.iter().filter_map(|(step, e)| {
            if !all && e.to.is_some() {
                withheld += 1;
                return None;
            }
            let mut event = json!({ "id": e.id, "stepId": step, "data": e.data });
            if let Some(to) = &e.to {
                event["to"] = json!(to);
            }
            Some(event)
        }).collect();
        let last = steps.last().map(|s| s["after"].clone());
        let mut replay = json!({
            "format": "oaiy-replay/1", "appId": self.app, "runId": self.id, "openedAtMs": self.opened_ms, "audience": if all { "app" } else { "public" },
            "agents": self.bindings.iter().map(|b| json!({ "id": b.agent, "label": b.label })).collect::<Vec<_>>(),
            "events": events, "steps": steps, "final": last, "withheld": withheld,
        });
        // (so that a replay that was changed on its way can be told from the one OAIY made)
        replay["sha256"] = json!(sha256(replay.to_string()));
        replay
    }

    /// What `request` may cost at most against what the run and its session have left, or why it may not be asked. `session`
    /// is the session's limit and what it has spent. What the question holds already is left to it, and taken out before
    /// anything is subtracted: where others came to more than the limit, there is nothing left for this one either.
    pub fn has_room(&self, most: u64, request: &str, session: (u64, u64)) -> Answer<()> {
        let own = self.decision(request).filter(|d| d.under_way()).map_or(0, |d| d.held);
        let left = |(limit, spent): (u64, u64)| limit.saturating_sub(spent.saturating_sub(own));
        let left = left((self.budget, self.spent().total())).min(left(session));
        if most > left {
            return Err(Refusal::new(StatusCode::PAYMENT_REQUIRED, "over_budget", "this could cost more than is left to spend")
                .with(json!({ "couldCostUsd": usd(most), "leftUsd": usd(left) })));
        }
        Ok(())
    }
}

/// What an app is told of a failure whose own words name the owner's models and providers; none where the words are fit for it.
/// `held` is whether it may have been charged for.
pub(super) fn to_app(code: &str, held: bool) -> Option<&'static str> {
    Some(match code {
        "provider_failed" | "answer_lost" if held => "no whole answer came, and it may have been charged for: what it could cost stays held until OAIY's owner settles it",
        "busy" | "model_unavailable" | "not_local" | "provider_unreachable" | "provider_refused" | "provider_failed" | "answer_lost" | "price_missing" =>
            "OAIY has no model that can take this now: its owner sees why on Connections, Orchestration",
        "over_budget" => "this could cost more than is left to spend",
        "model_unreported" | "model_mismatch" => "it is not certain which model answered, so its answer was not taken",
        "not_kept" if held => "OAIY could not write down what came of this, and it may have been charged for: what it could cost stays held until OAIY's owner settles it",
        "not_kept" => "OAIY could not write its record of this, so nothing was sent",
        _ => return None,
    })
}

/// An agent as its app is told of it. Which model it has is OAIY's to choose for each question, and said with each answer.
pub(super) fn shown_binding(b: &Binding) -> Value {
    json!({ "id": b.agent, "label": b.label, "work": b.work, "where": if b.local { "local" } else { "any" } })
}

impl Decision {
    /// The model that answered it, and when it was asked: what its owner sees of an agent at a glance.
    pub fn answered_by(&self) -> Option<Value> {
        let way = self.way.as_ref().filter(|_| self.status == Status::Decided)?;
        Some(json!({ "model": self.model, "provider": way.provider_name, "destination": way.destination, "atMs": self.asked_ms }))
    }
}

impl Decision {
    fn end(&mut self, ended: Ended, at: i64) {
        self.pay(ended.charged);
        self.ended_ms = at;
        (self.held, self.model, self.usage, self.latency_ms) = (ended.held, ended.model, ended.usage, ended.latency_ms);
    }
}
