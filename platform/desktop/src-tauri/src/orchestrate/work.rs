//! What an app does: it opens a run, asks its agents for decisions or for pictures, and says what it put into effect. What is
//! asked is settled here (who, what, by which models it may go, what it may cost at most) and handed to the queue (`queue`),
//! which has it done (`call`).

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::binding::Binding;
use super::call::{Call, What};
use super::decision::{in_time, messages, Question, MAX_ASKED, MAX_OUTPUT_TOKENS};
use super::pictures::{url_of, urls_of, Shown, MAX_SHOWN};
use super::routing::Work;
use super::run::{shown_binding, to_app, Agent, Record, Run, Standing, Status, CHAT_STEP, SCHEMA_VERSION};
use super::{is_name, money, new_id, now_ms, sha256, usd, Answer, Core, Inner, Refusal, Session};
use crate::ai::AiState;

/// How long a model may take for an answer, and for pictures, in seconds. Waiting for a turn is not counted.
pub(super) const MAX_SECONDS: u32 = 600;
const USUAL_SECONDS: u32 = 120;
const MAX_PICTURE_SECONDS: u32 = 3_600;
const USUAL_PICTURE_SECONDS: u32 = 900;
/// How long a program that speaks OpenAI's may wait for its turn: it holds its connection open meanwhile.
const HELD_OPEN_SECONDS: u32 = 600;
/// How long a caller may have an answer held open for it.
pub(super) const MAX_WAIT: Duration = Duration::from_secs(25);
const USUAL_OUTPUT_TOKENS: u32 = 1_024;
const USUAL_HISTORY: usize = 48_000;
const MAX_HISTORY: usize = 400_000;
const MAX_INSTRUCTIONS: usize = 16_000;
/// What a picture's description may be long, and how many pictures may be asked for in one go.
const MAX_PROMPT: usize = 32_000;
pub(super) const MAX_PICTURES: u32 = 4;
/// The decisions one run may hold: what an app that never stops asking comes to.
pub(super) const MAX_DECISIONS: usize = 5_000;
/// The most questions of one session under way at once, those waiting for their turn among them; and the most the pictures
/// of all that wait may take of the memory.
const MAX_UNDER_WAY: usize = 64;
const MAX_WAITING_BYTES: usize = 256 << 20;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct OpenBody {
    /// The app's own name for this run: opened again, it is the same run.
    request_id: String,
    app_id: String,
    schema_version: u32,
    agents: Vec<Agent>,
    #[serde(default)]
    deadline_seconds: Option<u32>,
    #[serde(default)]
    budget_usd: Option<f64>,
}

impl Core {
    /// Open a run of the app's: its agents, and what it may spend and until when.
    pub(super) async fn open_run(&self, ai: &AiState, session: &Session, body: OpenBody) -> Answer<Value> {
        if body.schema_version != SCHEMA_VERSION {
            return Err(Refusal::invalid(format!("schemaVersion must be {SCHEMA_VERSION}")));
        }
        if body.app_id != session.app.id {
            return Err(Refusal::new(StatusCode::FORBIDDEN, "wrong_app", "this session was approved for another app"));
        }
        if !is_name(&body.request_id) {
            return Err(Refusal::invalid("requestId is letters, digits, '.', '_', '-' and ':', at most 96"));
        }
        if let Some(run) = self.lock().runs.values().find(|r| r.session == session.id && r.open_id == body.request_id) {
            return Ok(opened(run));
        }
        let mut agents: Vec<Agent> = Vec::new();
        let mut bindings = Vec::new();
        for agent in body.agents {
            let binding = session.agent(&agent.id).ok_or_else(|| Refusal::conflict("agent_not_approved", format!("the owner did not approve an agent {:?}", agent.id)))?;
            let odd = agents.iter().any(|a| a.id == agent.id)
                || agent.instructions.len() > MAX_INSTRUCTIONS
                || agent.output_limit.is_some_and(|n| n == 0 || n > MAX_OUTPUT_TOKENS)
                || agent.history_limit.is_some_and(|n| n > MAX_HISTORY)
                || agent.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t))
                || agent.top_p.is_some_and(|t| !(0.0..=1.0).contains(&t))
                || agent.reasoning.as_deref().is_some_and(|r| !matches!(r, "none" | "low" | "medium" | "high"));
            if odd {
                return Err(Refusal::invalid(format!("the agent {:?} is there twice, or one of its settings is out of range", agent.id)));
            }
            bindings.push(binding.clone());
            agents.push(agent);
        }
        if agents.is_empty() {
            return Err(Refusal::invalid("agents holds at least one agent"));
        }
        let budget = match body.budget_usd {
            None => session.ceiling,
            Some(usd) => money::from_usd(usd, money::MAX_CEILING_USD).ok_or_else(|| Refusal::invalid("budgetUsd is no amount"))?.min(session.ceiling),
        };
        self.ready(ai, session.cloud, &bindings, None).await.map_err(for_app)?;
        let now = now_ms();
        let deadline_ms = body.deadline_seconds.map_or(session.expires_ms, |s| (now + s as i64 * 1_000).min(session.expires_ms));
        let mut inner = self.lock();
        // (asked twice at once: the second is told of the first's)
        if let Some(run) = inner.runs.values().find(|r| r.session == session.id && r.open_id == body.request_id) {
            return Ok(opened(run));
        }
        self.live(&inner, &session.id)?;
        inner.room_for_a_run(session)?;
        let id = new_id("run_");
        let record = Record::Opened {
            run: id.clone(), open_id: body.request_id, session: session.id.clone(), app: session.app.id.clone(),
            origin: session.from.origin().map(str::to_string), budget, deadline_ms, agents, bindings,
        };
        let run = Run::open_new(record, self.run_path(&id)).map_err(Refusal::not_kept)?;
        let told = opened(&run);
        inner.runs.insert(id, run);
        self.prune(&mut inner);
        drop(inner);
        self.clear_pictures();
        Ok(told)
    }

    /// Go on, under this session, with a run of an earlier one of the same app from the same place. The owner approved
    /// that when they approved the session.
    pub(super) async fn resume_run(&self, ai: &AiState, session: &Session, id: &str) -> Answer<Value> {
        let agents: Vec<String> = {
            let inner = self.lock();
            let run = self.run_of(&inner, session, id, true)?;
            if run.session == session.id {
                return Ok(inner.whole(run));
            }
            run.agents.iter().map(|a| a.id.clone()).collect()
        };
        let mut bindings = Vec::new();
        for agent in agents {
            let binding = session.agent(&agent).ok_or_else(|| Refusal::conflict("agent_not_approved", format!("the owner did not approve an agent {agent:?}")))?;
            bindings.push(binding.clone());
        }
        self.ready(ai, session.cloud, &bindings, None).await.map_err(for_app)?;
        let mut inner = self.lock();
        self.live(&inner, &session.id)?;
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        // (what the owner lets the new session spend is for this run beside what it has cost)
        let budget = run.spent().total().saturating_add(session.ceiling);
        run.add(Record::Resumed { session: session.id.clone(), bindings, deadline_ms: session.expires_ms, budget }).map_err(Refusal::not_kept)?;
        Ok(run.whole())
    }

    pub(super) fn live(&self, inner: &Inner, session: &str) -> Answer<()> {
        match inner.sessions.iter().find(|s| s.id == session) {
            Some(s) if s.live(now_ms()) => Ok(()),
            _ => Err(Refusal::new(StatusCode::UNAUTHORIZED, "session_ended", "this app is not let in (any more): ask OAIY again")),
        }
    }

    /// The run `id` where `session` may use it: its own, or (to go on with, `resuming`) the one it was approved for.
    fn run_of<'a>(&self, inner: &'a Inner, session: &Session, id: &str, resuming: bool) -> Answer<&'a Run> {
        let run = inner.runs.get(id).filter(|r| r.app == session.app.id && r.origin.as_deref() == session.from.origin()).ok_or_else(|| Refusal::missing("run"))?;
        let own = run.session == session.id;
        match own || (resuming && session.resumes.as_deref() == Some(id)) {
            true => Ok(run),
            false => Err(Refusal::missing("run")),
        }
    }

    /// `with` the run `id` of `session`.
    pub(super) fn with_run<T>(&self, session: &Session, id: &str, with: impl FnOnce(&Run) -> T) -> Answer<T> {
        let inner = self.lock();
        self.run_of(&inner, session, id, false).map(with)
    }

    pub(super) fn cancel_run(&self, session: &Session, id: &str) -> Answer<Value> {
        let mut inner = self.lock();
        self.run_of(&inner, session, id, false)?;
        self.stop_run(&mut inner, id, super::run::Why::Cancelled)?;
        let told = inner.runs.get(id).map(|run| inner.whole(run)).unwrap_or_default();
        drop(inner);
        self.changed.notify_waiters();
        Ok(told)
    }

    /// The run as its app is told of it, and where each of its questions stands in the queue.
    pub(super) fn whole_run(&self, session: &Session, id: &str) -> Answer<Value> {
        let inner = self.lock();
        self.run_of(&inner, session, id, false).map(|run| inner.whole(run))
    }

    pub(super) fn commit(&self, session: &Session, id: &str, request: &str, commit: super::run::Commit) -> Answer<Value> {
        let mut inner = self.lock();
        self.run_of(&inner, session, id, false)?;
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        run.commit(request, commit)?;
        Ok(json!({ "requestId": request, "commit": run.decision(request).and_then(|d| d.commit.clone()), "stateVersion": run.version }))
    }

    /// Ask one of a run's agents for a decision. It is under way when this returns, or was known already.
    pub(super) fn decide(self: &Arc<Self>, ai: &AiState, session: &Session, id: &str, q: Question, attempt: u32) -> Answer<()> {
        q.check()?;
        let hash = q.hash();
        if self.with_run(session, id, |run| run.knows(&q.request_id, &hash, attempt))?? {
            return Ok(());
        }
        let shown = self.shown(session, id, &q.images)?;
        let mut inner = self.lock();
        let run = self.run_of(&inner, session, id, false)?;
        let told = match run.standing(&q, &hash, attempt)? {
            Standing::Known => return Ok(()),
            Standing::New(told) => told,
        };
        self.live(&inner, &session.id)?;
        let (agent, binding) = run.agent(&q.agent_id).zip(session.agent(&q.agent_id)).ok_or_else(|| Refusal::missing("agent"))?;
        if binding.work.is_pictures() {
            return Err(Refusal::conflict("agent_not_approved", format!("{} was let in to make pictures: ask it for one (…/pictures)", binding.agent)));
        }
        let what = framed(session, run, agent, binding, &q, &told, shown);
        let asked = Asked {
            request: q.request_id,
            attempt,
            step: q.step_id,
            state_version: q.state_version,
            hash,
            private: q.allowed_actions.into_iter().filter(|a| a.private).map(|a| a.name).collect(),
            events: q.visible_events,
            told: Some(told),
            seconds: q.timeout_seconds.unwrap_or(USUAL_SECONDS),
            waits: q.queue_seconds,
        };
        let agent = agent.clone();
        self.send(ai, &mut inner, session, id, &agent, binding, what, asked)
    }

    /// Have one of a run's agents make pictures, or change some. They are under way when this returns, or were known already.
    pub(super) fn make(self: &Arc<Self>, ai: &AiState, session: &Session, id: &str, body: PictureBody, attempt: u32) -> Answer<()> {
        body.check()?;
        let hash = body.hash();
        let stands = |run: &Run| run.knows(&body.request_id, &hash, attempt);
        let (known, agent) = self.with_run(session, id, |run| {
            // (a session's plain calls name its agents without a run that has them)
            let agent = run.agent(&body.agent_id).cloned().or_else(|| (run.open_id == CHAT_STEP).then(|| Agent { id: body.agent_id.clone(), ..Agent::default() }));
            stands(run).map(|known| (known, agent))
        })??;
        if known {
            return Ok(());
        }
        let (agent, binding) = agent.zip(session.agent(&body.agent_id)).ok_or_else(|| Refusal::missing("agent"))?;
        body.is_for(binding)?;
        let images = self.shown(session, id, &body.images)?.urls;
        let mut inner = self.lock();
        if stands(self.run_of(&inner, session, id, false)?)? {
            return Ok(());
        }
        self.live(&inner, &session.id)?;
        let prompt = [agent.instructions.trim(), body.prompt.trim()].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n\n");
        let what = What::Pictures { prompt, images, size: body.size.clone().filter(|s| s != AUTO), count: body.count.unwrap_or(1) };
        let asked = Asked {
            request: body.request_id.clone(), attempt, step: format!("{PICTURE_STEP}{}", body.request_id), state_version: 0, hash: hash.clone(), private: Vec::new(), events: Vec::new(),
            told: None, seconds: body.timeout_seconds.unwrap_or(USUAL_PICTURE_SECONDS), waits: body.queue_seconds,
        };
        self.send(ai, &mut inner, session, id, &agent, binding, what, asked)
    }

    /// The run that the plain call named `request` is kept (and paid for) under, a call of a program that speaks OpenAI's: the
    /// one that has it, or one with room. The program knows nothing of runs, so a full one is followed by another.
    fn plain_run(&self, session: &Session, request: &str) -> Answer<String> {
        let mut inner = self.lock();
        self.live(&inner, &session.id)?;
        let plain = || inner.runs.values().filter(|r| r.session == session.id && r.open_id == CHAT_STEP);
        if let Some(run) = plain().find(|r| r.decision(request).is_some()).or_else(|| plain().find(|r| r.decisions.len() < MAX_DECISIONS)) {
            return Ok(run.id.clone());
        }
        // (the first is there for every session, however many runs it opened)
        if plain().next().is_some() {
            inner.room_for_a_run(session)?;
        }
        let id = new_id("run_");
        let record = Record::Opened {
            run: id.clone(), open_id: CHAT_STEP.into(), session: session.id.clone(), app: session.app.id.clone(), origin: session.from.origin().map(str::to_string),
            budget: session.ceiling, deadline_ms: session.expires_ms, agents: Vec::new(), bindings: session.agents.clone(),
        };
        let run = Run::open_new(record, self.run_path(&id)).map_err(Refusal::not_kept)?;
        inner.runs.insert(id.clone(), run);
        self.prune(&mut inner);
        Ok(id)
    }

    /// Which attempt a plain call named `request` is; none where it is under way or was answered, and that is its answer.
    fn next_attempt(&self, session: &Session, id: &str, request: &str, hash: &str) -> Answer<Option<u32>> {
        self.with_run(session, id, |run| match run.decision(request) {
            Some(d) if !d.is_same(hash) => Err(Refusal::conflict("request_reused", "this Idempotency-Key was used for something else")),
            Some(d) if d.under_way() || d.status == Status::Decided || d.uncertain() || d.charged() > 0 => Ok(None),
            Some(d) => Ok(Some(d.attempt + 1)),
            None => Ok(Some(1)),
        })?
    }

    /// A plain chat with one of the session's agents: the app's own messages, answered by the model OAIY sends it to.
    /// Kept under a run of the session's own, and answered once for each `request`.
    pub(super) fn chat(self: &Arc<Self>, ai: &AiState, session: &Session, agent: &str, request: &str, body: &Value) -> Answer<String> {
        let binding = plain_agent(session, agent, request)?;
        if binding.work.is_pictures() {
            return Err(Refusal::conflict("agent_not_approved", format!("{agent} was let in to make pictures: ask it at …/images/generations")));
        }
        let mut messages = plain_messages(body)?;
        let count = |name: &str| body.get(name).and_then(Value::as_u64);
        let output = count("max_completion_tokens").or(count("max_tokens")).unwrap_or(USUAL_OUTPUT_TOKENS as u64);
        if output == 0 || output > MAX_OUTPUT_TOKENS as u64 {
            return Err(Refusal::invalid(format!("max_tokens is from 1 to {MAX_OUTPUT_TOKENS}")));
        }
        let number = |name: &str| body.get(name).and_then(Value::as_f64);
        let settings = Agent {
            id: agent.to_string(),
            temperature: number("temperature"),
            top_p: number("top_p"),
            reasoning: body.get("reasoning_effort").and_then(Value::as_str).map(str::to_string),
            ..Agent::default()
        };
        let hash = sha256(json!([agent, messages, output, settings]).to_string());
        let _one = self.plain.lock().unwrap_or_else(|e| e.into_inner());
        let id = self.plain_run(session, request)?;
        let Some(attempt) = self.next_attempt(session, &id, request, &hash)? else { return Ok(id) };
        let given: Vec<String> = urls_of(&messages).map(str::to_string).collect();
        let shown = self.shown(session, &id, &given)?;
        let mut urls = shown.urls.into_iter();
        for part in messages.iter_mut().filter_map(|m| m.get_mut("content")?.as_array_mut()).flatten().filter(|p| url_of(p).is_some()) {
            part["image_url"] = json!({ "url": urls.next() });
        }
        let mut inner = self.lock();
        self.live(&inner, &session.id)?;
        // (one that is over takes nothing more)
        self.run_of(&inner, session, &id, false)?.knows(request, &hash, attempt)?;
        let asked = Asked {
            request: request.to_string(), attempt, step: format!("{CHAT_STEP}{request}"), state_version: 0, hash, private: Vec::new(), events: Vec::new(),
            told: None, seconds: MAX_SECONDS, waits: Some(HELD_OPEN_SECONDS),
        };
        self.send(ai, &mut inner, session, &id, &settings, &binding, What::Words { messages, output: output as u32, sizes: shown.sizes, actions: None }, asked)?;
        Ok(id)
    }

    /// Pictures asked for the way a program that speaks OpenAI's does, by one of the session's agents. `edits` is whether it
    /// asked for pictures to be changed.
    pub(super) fn plain_pictures(self: &Arc<Self>, ai: &AiState, session: &Session, agent: &str, request: &str, body: &Value, edits: bool) -> Answer<String> {
        plain_agent(session, agent, request)?;
        let text = |name: &str| body.get(name).and_then(Value::as_str).map(str::to_string);
        let listed = |of: &Value| of.as_array().cloned().unwrap_or_else(|| vec![of.clone()]);
        let given = body.get("images").or_else(|| body.get("image")).map(listed).unwrap_or_default();
        let images = given.iter().map(|one| one.as_str().or_else(|| one.get("image_url")?.as_str()).or_else(|| url_of(one)).map(str::to_string)).collect::<Option<Vec<_>>>();
        let images = images.ok_or_else(|| Refusal::invalid("images holds {\"image_url\": \"data:…\"} for each picture"))?;
        if edits == images.is_empty() {
            return Err(Refusal::invalid(if edits { "images holds the pictures to change" } else { "pictures are changed at …/images/edits" }));
        }
        let body = PictureBody {
            request_id: request.into(), agent_id: agent.into(), prompt: text("prompt").unwrap_or_default(), images, size: text("size"),
            count: match body.get("n") {
                None | Some(Value::Null) => None,
                Some(n) => Some(n.as_u64().and_then(|n| u32::try_from(n).ok()).unwrap_or(0)),
            },
            timeout_seconds: None, queue_seconds: Some(HELD_OPEN_SECONDS),
        };
        let _one = self.plain.lock().unwrap_or_else(|e| e.into_inner());
        let id = self.plain_run(session, request)?;
        match self.next_attempt(session, &id, request, &body.hash())? {
            Some(attempt) => self.make(ai, session, &id, body, attempt).map(|()| id),
            None => Ok(id),
        }
    }

    /// Take what the call may cost, write that it is asked, and put it in the queue.
    #[allow(clippy::too_many_arguments)]
    fn send(self: &Arc<Self>, ai: &AiState, inner: &mut Inner, session: &Session, id: &str, agent: &Agent, binding: &Binding, what: What, asked: Asked) -> Answer<()> {
        let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
        // (one that is asked again takes its own place)
        if run.decisions.len() >= MAX_DECISIONS && run.decision(&asked.request).is_none() {
            return Err(Refusal::conflict("run_full", format!("a run holds at most {MAX_DECISIONS} questions")));
        }
        let over_ms = run.deadline_ms.min(session.expires_ms);
        let work = what.work(binding.work);
        let call = Call {
            session: session.clone(),
            run: id.to_string(),
            request: asked.request.clone(),
            attempt: asked.attempt,
            ways: inner.ways(session.cloud, binding, work),
            binding: binding.clone(),
            agent: agent.clone(),
            what,
            seconds: asked.seconds,
            waits_until_ms: asked.waits.map_or(over_ms, |s| over_ms.min(now_ms() + i64::from(s) * 1_000)),
            over_ms,
        };
        let too_many = |message: String| Refusal::new(StatusCode::TOO_MANY_REQUESTS, "too_many_at_once", message);
        if inner.runs.values().map(|r| r.under_way(&session.id)).sum::<usize>() >= MAX_UNDER_WAY {
            return Err(too_many(format!("at most {MAX_UNDER_WAY} questions are under way at once: ask this one when others are done")));
        }
        let (own, all) = inner.queue.weights(&session.id);
        if call.weight() > 0 && (all + call.weight() > MAX_WAITING_BYTES || own + call.weight() > MAX_WAITING_BYTES / 2) {
            return Err(too_many("the pictures that wait take all the room there is for them: ask this one when others are done".into()));
        }
        // What the first model there is room for could cost is held from now on; where there is room for none, it is not asked.
        let mut why = None;
        let held = call.ways.iter().find_map(|way| inner.room_for(way, session, id, &call.request, call.what.most()).map_err(|e| why.get_or_insert(e).clone()).ok());
        let (_, held) = held.ok_or_else(|| for_app(why.unwrap_or_else(|| Refusal::conflict("model_unavailable", ""))))?;
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        run.add(Record::Asked {
            request: asked.request, attempt: asked.attempt, step: asked.step, agent: agent.id.clone(), session: session.id.clone(), state_version: asked.state_version,
            hash: asked.hash, held, private: asked.private, events: asked.events, told: asked.told, work: Some(work),
        }).map_err(Refusal::not_kept)?;
        self.fly(ai, inner, call, false);
        Ok(())
    }

    /// The decision as it stands once it is no longer under way, or after `wait`.
    pub(super) async fn told_of(&self, session: &Session, id: &str, request: &str, wait: Duration) -> Answer<Value> {
        let until = tokio::time::Instant::now() + wait.min(MAX_WAIT);
        loop {
            // (listening before looking, so that what changes in between is heard)
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let (view, under_way) = {
                let inner = self.lock();
                let run = self.run_of(&inner, session, id, false)?;
                let d = run.decision(request).ok_or_else(|| Refusal::missing("decision"))?;
                (inner.placed(&run.id, run.view(d)), d.under_way())
            };
            if !under_way || tokio::time::timeout_at(until, changed).await.is_err() {
                return Ok(view);
            }
        }
    }

    /// Take one of a run's questions back: the others go on.
    pub(super) async fn cancel_asked(&self, session: &Session, id: &str, request: &str) -> Answer<Value> {
        self.with_run(session, id, |_| ())?;
        self.cancel_one(id, request)?;
        self.told_of(session, id, request, Duration::ZERO).await
    }

    /// What this session is and has left, for its app.
    pub(super) fn session_view(&self, session: &Session) -> Value {
        let inner = self.lock();
        let spent = inner.spent_by(&session.id);
        json!({
            "app": session.app, "agents": session.agents.iter().map(shown_binding).collect::<Vec<_>>(), "expiresAtMs": session.expires_ms,
            "ceilingUsd": usd(session.ceiling), "spentUsd": usd(spent.charged), "heldUsd": usd(spent.held), "leftUsd": usd(session.ceiling.saturating_sub(spent.total())),
            "resumes": session.resumes,
            "runs": inner.runs.values().filter(|r| r.session == session.id && r.open_id != CHAT_STEP).map(|r| r.id.clone()).collect::<Vec<_>>(),
            "capabilities": { "cancel": true, "usage": true, "replay": true, "streaming": false, "images": true, "pictures": true, "queue": true, "schemaVersion": SCHEMA_VERSION },
        })
    }
}

/// The step pictures are kept under: each its own.
const PICTURE_STEP: &str = "picture:";
/// The size that leaves it to the model.
const AUTO: &str = "auto";

/// Pictures an app asks for.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PictureBody {
    /// The app's own name for this request: asked again, it is answered from what is kept.
    pub request_id: String,
    pub agent_id: String,
    pub prompt: String,
    /// The pictures to make them out of: `data:` URLs, or ids of pictures that were made in the same run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// `<width>x<height>`, or `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_seconds: Option<u32>,
}

impl PictureBody {
    pub fn check(&self) -> Answer<()> {
        if !is_name(&self.request_id) {
            return Err(Refusal::invalid("requestId is letters, digits, '.', '_', '-' and ':', at most 96"));
        }
        if self.prompt.trim().is_empty() || self.prompt.len() > MAX_PROMPT {
            return Err(Refusal::invalid(format!("prompt says what the picture is of, in {MAX_PROMPT} bytes at most")));
        }
        if self.images.len() > MAX_SHOWN {
            return Err(Refusal::invalid(format!("images holds at most {MAX_SHOWN} pictures")));
        }
        let side = |s: &str| s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u32>().is_ok_and(|n| (64..=8_192).contains(&n));
        if self.size.as_deref().is_some_and(|s| s != AUTO && !s.split_once('x').is_some_and(|(w, h)| side(w) && side(h))) {
            return Err(Refusal::invalid("size is <width>x<height> in points, such as 1024x1024, or auto"));
        }
        if self.count.is_some_and(|n| !(1..=MAX_PICTURES).contains(&n)) {
            return Err(Refusal::invalid(format!("count is from 1 to {MAX_PICTURES} pictures")));
        }
        in_time(self.timeout_seconds, MAX_PICTURE_SECONDS, self.queue_seconds)
    }

    pub fn hash(&self) -> String {
        sha256(serde_json::to_vec(self).unwrap_or_default())
    }

    /// Whether `agent` may be asked for this: it was let in to make pictures, and has what it is to change.
    fn is_for(&self, agent: &Binding) -> Answer<()> {
        match agent.work {
            Work::Picture => Ok(()),
            Work::Edit if !self.images.is_empty() => Ok(()),
            Work::Edit => Err(Refusal::invalid(format!("{} changes pictures: images holds the ones to change", agent.agent))),
            _ => Err(Refusal::conflict("agent_not_approved", format!("{} was let in to answer questions, not to make pictures", agent.agent))),
        }
    }
}

/// What a question comes to as it is written down.
struct Asked {
    request: String,
    attempt: u32,
    step: String,
    state_version: u64,
    hash: String,
    private: Vec<String>,
    events: Vec<super::decision::Event>,
    told: Option<super::decision::Told>,
    seconds: u32,
    waits: Option<u32>,
}

fn opened(run: &Run) -> Value {
    json!({ "runId": run.id, "agents": run.bindings.iter().map(shown_binding).collect::<Vec<_>>(), "deadlineMs": run.deadline_ms, "budget": run.budget(), "stateVersion": run.version })
}

/// A refusal as an app is told of it: without the owner's models and providers.
fn for_app(e: Refusal) -> Refusal {
    Refusal { message: to_app(e.code, false).map_or(e.message, String::from), ..e }
}

/// What `q` puts to its agent, with the pictures it is `shown`.
pub(super) fn framed(session: &Session, run: &Run, agent: &Agent, binding: &Binding, q: &Question, told: &super::decision::Told, shown: Shown) -> What {
    let mut messages = messages(&session.app.name, &binding.label, &agent.instructions, &run.turns(&q.agent_id, &q.request_id), told, &q.allowed_actions, agent.history_limit.unwrap_or(USUAL_HISTORY));
    if let Some(last) = messages.last_mut().filter(|_| !shown.urls.is_empty()) {
        let text = json!({ "type": "text", "text": last["content"].take() });
        last["content"] = std::iter::once(text).chain(shown.urls.iter().map(|url| json!({ "type": "image_url", "image_url": { "url": url } }))).collect();
    }
    What::Words { messages, output: q.output_limit.or(agent.output_limit).unwrap_or(USUAL_OUTPUT_TOKENS), sizes: shown.sizes, actions: Some(q.allowed_actions.clone()) }
}

/// The agent a plain call names as its model.
fn plain_agent(session: &Session, agent: &str, request: &str) -> Answer<Binding> {
    if !is_name(request) {
        return Err(Refusal::invalid("Idempotency-Key is letters, digits, '.', '_', '-' and ':', at most 96"));
    }
    session.agent(agent).cloned().ok_or_else(|| Refusal::new(StatusCode::NOT_FOUND, "model_unavailable", format!("model names one of this session's agents, and {agent:?} is none")))
}

/// The messages of a plain chat: who speaks, what they say and the pictures a user shows, and nothing else an app may have
/// put with them.
fn plain_messages(body: &Value) -> Answer<Vec<Value>> {
    let listed = body.get("messages").and_then(Value::as_array).filter(|m| !m.is_empty() && m.len() <= 1_000).ok_or_else(|| Refusal::invalid("messages holds 1 to 1000 messages"))?;
    for unasked in ["tools", "functions", "stream"] {
        if body.get(unasked).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v.as_array().is_none_or(|a| !a.is_empty())) {
            return Err(Refusal::invalid(format!("{unasked} is not taken here")));
        }
    }
    let mut words = 0;
    let mut text_of = |part: &Value| part.as_str().inspect(|t| words += t.len()).map(str::to_string);
    let read = listed.iter().map(|m| {
        let role = m.get("role").and_then(Value::as_str).filter(|r| matches!(*r, "system" | "user" | "assistant"))?;
        let content = match m.get("content")? {
            Value::Array(parts) if role == "user" && parts.iter().any(|p| url_of(p).is_some()) => parts.iter().map(|p| match url_of(p) {
                Some(url) => Some(json!({ "type": "image_url", "image_url": { "url": url } })),
                None => Some(json!({ "type": "text", "text": text_of(p.get("text")?)? })),
            }).collect::<Option<Vec<_>>>().map(Value::from)?,
            Value::Array(parts) => json!(parts.iter().map(|p| text_of(p.get("text")?)).collect::<Option<Vec<_>>>()?.concat()),
            said => json!(text_of(said)?),
        };
        Some(json!({ "role": role, "content": content }))
    }).collect::<Option<Vec<_>>>();
    let read = read.ok_or_else(|| Refusal::invalid("a message has a role (system, user or assistant) and text; a user's may hold pictures, as image_url parts"))?;
    match words > MAX_ASKED {
        true => Err(Refusal::invalid(format!("the messages hold more than {MAX_ASKED} bytes of text"))),
        false => Ok(read),
    }
}
