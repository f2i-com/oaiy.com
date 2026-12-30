//! Asking the model. Before a call leaves, the most it can cost is taken from what is left (all calls under way counted),
//! and written down; when it comes back, what it did cost takes that place. Where that is not known (the answer was lost,
//! or says nothing of its tokens) the most stays taken, and the same request is not sent again until the owner has said
//! what it came to.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::binding::{is_same_model, look_up, ready, still_bound, Binding};
use super::decision::{messages, read_reply, Action, Question, MAX_OUTPUT_TOKENS};
use super::money::{most_tokens, Price};
use super::run::{shown_binding, Agent, Ended, Record, Run, Standing, Status, Usage, CHAT_STEP, SCHEMA_VERSION};
use super::{is_name, money, new_id, now_ms, sha256, usd, Answer, Core, Inner, Refusal, Session, MAX_RUNS_EACH};
use crate::ai::gateway::{chat_told, ChatFailure};
use crate::ai::AiState;

/// How long an answer may take, waiting its turn included: as long as OAIY waits for a provider.
pub(super) const MAX_SECONDS: u32 = 120;
const USUAL_SECONDS: u32 = 60;
/// How long a caller may have an answer held open for it.
pub(super) const MAX_WAIT: Duration = Duration::from_secs(25);
const USUAL_OUTPUT_TOKENS: u32 = 1_024;
const USUAL_HISTORY: usize = 48_000;
const MAX_HISTORY: usize = 400_000;
const MAX_INSTRUCTIONS: usize = 16_000;
/// The decisions one run may hold: what an app that never stops asking comes to.
const MAX_DECISIONS: usize = 5_000;
/// The most questions of one session under way at once, those waiting for their turn among them.
const MAX_UNDER_WAY: usize = 64;
const MAX_RESPONSE_BYTES: u64 = 2 * 1024 * 1024;
/// A provider's calls at once, over all runs. This computer's own models, and anyone's on the owner's network, take one.
const CLOUD_AT_ONCE: usize = 4;
/// How long the engine is left alone when it says it is busy (a call it is holding comes first).
const BUSY_PAUSE: Duration = Duration::from_secs(2);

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

/// A call to make: everything the model is sent is settled here, so that a run that changes meanwhile changes nothing of it.
struct Call {
    run: String,
    request: String,
    attempt: u32,
    binding: Binding,
    price: Option<Price>,
    /// What is held for it.
    held: u64,
    body: Value,
    /// The actions it may answer with; none for a plain chat, whose answer is its text.
    actions: Option<Vec<Action>>,
    until: Instant,
}

/// What came of a call, before it is written down.
struct Came {
    what: Result<(String, Map<String, Value>), (&'static str, String)>,
    ended: Ended,
}

impl Core {
    /// Open a run of the app's: its agents, each with the model the owner gave it, and what it may spend and until when.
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
        // Every model is looked for before the run begins: an app is not left with half of its agents.
        ready(ai, &bindings).await?;
        let now = now_ms();
        let deadline_ms = body.deadline_seconds.map_or(session.expires_ms, |s| (now + s as i64 * 1_000).min(session.expires_ms));
        let mut inner = self.lock();
        // (asked twice at once: the second is told of the first's)
        if let Some(run) = inner.runs.values().find(|r| r.session == session.id && r.open_id == body.request_id) {
            return Ok(opened(run));
        }
        self.live(&inner, &session.id)?;
        if inner.runs.values().filter(|r| r.session == session.id).count() >= MAX_RUNS_EACH {
            return Err(Refusal::conflict("too_many_runs", format!("a session opens at most {MAX_RUNS_EACH} runs")));
        }
        let id = new_id("run_");
        let record = Record::Opened {
            run: id.clone(), open_id: body.request_id, session: session.id.clone(), app: session.app.id.clone(),
            origin: session.from.origin().map(str::to_string), budget, deadline_ms, agents, bindings,
        };
        let run = Run::open_new(record, self.run_path(&id)).map_err(Refusal::not_kept)?;
        let told = opened(&run);
        inner.runs.insert(id, run);
        self.prune(&mut inner);
        Ok(told)
    }

    /// Go on, under this session, with a run of an earlier one of the same app from the same place. The owner approved
    /// that when they approved the session.
    pub(super) async fn resume_run(&self, ai: &AiState, session: &Session, id: &str) -> Answer<Value> {
        let agents: Vec<String> = {
            let inner = self.lock();
            let run = self.run_of(&inner, session, id, true)?;
            if run.session == session.id {
                return Ok(run.whole());
            }
            run.agents.iter().map(|a| a.id.clone()).collect()
        };
        let mut bindings = Vec::new();
        for agent in agents {
            let binding = session.agent(&agent).ok_or_else(|| Refusal::conflict("agent_not_approved", format!("the owner did not approve an agent {agent:?}")))?;
            bindings.push(binding.clone());
        }
        ready(ai, &bindings).await?;
        let mut inner = self.lock();
        self.live(&inner, &session.id)?;
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        // (what the owner lets the new session spend is for this run beside what it has cost)
        let budget = run.spent().total().saturating_add(session.ceiling);
        run.add(Record::Resumed { session: session.id.clone(), bindings, deadline_ms: session.expires_ms, budget }).map_err(Refusal::not_kept)?;
        Ok(run.whole())
    }

    fn live(&self, inner: &Inner, session: &str) -> Answer<()> {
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
        let told = inner.runs.get(id).map(Run::whole).unwrap_or_default();
        drop(inner);
        self.changed.notify_waiters();
        Ok(told)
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
        let mut inner = self.lock();
        let run = self.run_of(&inner, session, id, false)?;
        let told = match run.standing(&q, &hash, attempt)? {
            Standing::Known => return Ok(()),
            Standing::New(told) => told,
        };
        self.live(&inner, &session.id)?;
        let (agent, binding) = run.agent(&q.agent_id).ok_or_else(|| Refusal::missing("agent"))?;
        let messages = messages(&session.app.name, &binding.label, &agent.instructions, &run.turns(&q.agent_id, &q.request_id), &told,
            &q.allowed_actions, agent.history_limit.unwrap_or(USUAL_HISTORY));
        let output = q.output_limit.or(agent.output_limit).unwrap_or(USUAL_OUTPUT_TOKENS);
        let asked = Asked {
            request: q.request_id.clone(),
            attempt,
            step: q.step_id.clone(),
            state_version: q.state_version,
            hash,
            private: q.allowed_actions.iter().filter(|a| a.private).map(|a| a.name.clone()).collect(),
            events: q.visible_events.clone(),
            told: Some(told),
            seconds: q.timeout_seconds.unwrap_or(USUAL_SECONDS),
            actions: Some(q.allowed_actions),
        };
        let (agent, binding) = (agent.clone(), binding.clone());
        self.send(ai, &mut inner, session, id, &agent, &binding, messages, output, asked)
    }

    /// A plain chat with one of the session's agents: the app's own messages, answered by the model the owner gave it.
    /// Kept (and paid for) under a run of the session's own, and answered once for each `request`.
    pub(super) fn chat(self: &Arc<Self>, ai: &AiState, session: &Session, agent: &str, request: &str, body: &Value) -> Answer<String> {
        let binding = session.agent(agent).cloned().ok_or_else(|| Refusal::new(StatusCode::NOT_FOUND, "model_unavailable", format!("model names one of this session's agents, and {agent:?} is none")))?;
        if !is_name(request) {
            return Err(Refusal::invalid("Idempotency-Key is letters, digits, '.', '_', '-' and ':', at most 96"));
        }
        let messages = plain_messages(body)?;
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
        let mut inner = self.lock();
        self.live(&inner, &session.id)?;
        let id = match inner.runs.values().find(|r| r.session == session.id && r.open_id == CHAT_STEP) {
            Some(run) => run.id.clone(),
            None => {
                let id = new_id("run_");
                let record = Record::Opened {
                    run: id.clone(), open_id: CHAT_STEP.into(), session: session.id.clone(), app: session.app.id.clone(), origin: session.from.origin().map(str::to_string),
                    budget: session.ceiling, deadline_ms: session.expires_ms, agents: Vec::new(), bindings: session.agents.clone(),
                };
                let run = Run::open_new(record, self.run_path(&id)).map_err(Refusal::not_kept)?;
                inner.runs.insert(id.clone(), run);
                id
            }
        };
        let run = inner.runs.get(&id).ok_or_else(|| Refusal::missing("run"))?;
        let attempt = match run.decision(request) {
            Some(d) if !d.is_same(&hash) => return Err(Refusal::conflict("request_reused", "this Idempotency-Key was used for another chat")),
            Some(d) if d.under_way() || d.status == Status::Decided || d.uncertain() || d.charged() > 0 => return Ok(id),
            Some(d) => d.attempt + 1,
            None => 1,
        };
        run.must_be_open()?;
        let asked = Asked {
            request: request.to_string(), attempt, step: format!("{CHAT_STEP}{request}"), state_version: 0, hash, private: Vec::new(), events: Vec::new(),
            told: None, seconds: MAX_SECONDS, actions: None,
        };
        self.send(ai, &mut inner, session, &id, &settings, &binding, messages, output as u32, asked)?;
        Ok(id)
    }

    /// Take what the call may cost, write that it is asked, and send it on its way.
    #[allow(clippy::too_many_arguments)]
    fn send(self: &Arc<Self>, ai: &AiState, inner: &mut Inner, session: &Session, id: &str, agent: &Agent, binding: &Binding, messages: Vec<Value>, output: u32, asked: Asked) -> Answer<()> {
        // (the engine is the owner's own; anything else has a price they entered, if only "nothing")
        let price = match binding.is_engine() {
            true => None,
            false => Some(inner.price(&binding.provider, &binding.model).cloned()
                .ok_or_else(|| Refusal::conflict("price_missing", format!("what {} costs is not known any more: its owner enters it in OAIY", binding.model)))?),
        };
        let price = price.filter(|p| !p.is_free());
        let held = price.as_ref().map_or(0, |p| p.cost(most_tokens(&messages), output as u64));
        if inner.runs.values().map(|r| r.under_way(&session.id)).sum::<usize>() >= MAX_UNDER_WAY {
            return Err(Refusal::new(StatusCode::TOO_MANY_REQUESTS, "too_many_at_once", format!("at most {MAX_UNDER_WAY} questions are under way at once: ask this one when others are done")));
        }
        let session_left = session.ceiling.saturating_sub(inner.spent_by(&session.id).total());
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        if run.decisions.len() >= MAX_DECISIONS {
            return Err(Refusal::conflict("run_full", format!("a run holds at most {MAX_DECISIONS} questions")));
        }
        if held > 0 {
            run.has_room(held, session_left)?;
        }
        let call = Call {
            run: id.to_string(),
            request: asked.request.clone(),
            attempt: asked.attempt,
            body: body_for(binding, agent, messages, output),
            binding: binding.clone(),
            held,
            actions: asked.actions,
            until: Instant::now() + Duration::from_secs(asked.seconds as u64).min(until(run.deadline_ms.min(session.expires_ms))),
            price: price.clone(),
        };
        run.add(Record::Asked {
            request: asked.request.clone(), attempt: asked.attempt, step: asked.step, agent: agent.id.clone(), session: session.id.clone(), state_version: asked.state_version,
            hash: asked.hash, held, price_version: price.map(|p| p.version), private: asked.private, events: asked.events, told: asked.told,
        }).map_err(Refusal::not_kept)?;
        let (core, ai) = (self.clone(), ai.clone());
        let task = tokio::spawn(async move { core.work(&ai, call).await });
        inner.flying.insert((id.to_string(), asked.request), task.abort_handle());
        Ok(())
    }

    async fn work(self: Arc<Self>, ai: &AiState, call: Call) {
        let began = Instant::now();
        let came = tokio::time::timeout_at(call.until.into(), self.ask_model(ai, &call)).await;
        let mut came = came.unwrap_or_else(|_| {
            let sent = self.lock().runs.get(&call.run).and_then(|r| r.decision(&call.request)).is_some_and(|d| d.status == Status::Running);
            let held = if sent { call.held } else { 0 };
            Came { what: Err(("timeout", "it was not answered in time".into())), ended: Ended { held, ..Ended::default() } }
        });
        came.ended.latency_ms = began.elapsed().as_millis() as u64;
        let request = call.request.clone();
        let record = match came.what {
            Ok((action, arguments)) => Record::Decided { request, action, arguments, ended: came.ended },
            Err((code, message)) => Record::Failed { request, code: code.into(), message, ended: came.ended },
        };
        {
            let mut inner = self.lock();
            inner.flying.remove(&(call.run.clone(), call.request.clone()));
            if let Some(run) = inner.runs.get_mut(&call.run) {
                // (cancelled as its answer came in: what that said of it stands)
                if run.decision(&call.request).is_some_and(|d| d.attempt == call.attempt && d.under_way()) {
                    if let Err(e) = run.add(record) {
                        log::error!("orchestration: the answer to {} was not written down: {e}", call.request);
                        run.lose(&call.request);
                    }
                }
            }
        }
        self.changed.notify_waiters();
    }

    async fn ask_model(&self, ai: &AiState, call: &Call) -> Came {
        let free = |code, message: String| Came { what: Err((code, message)), ended: Ended::default() };
        let (lane, at_once) = match call.binding.destination.is_cloud() {
            true => (call.binding.provider.as_str(), CLOUD_AT_ONCE),
            // (one computer's models share its memory, whichever program runs them)
            false if call.binding.destination.is_here() => ("this computer", 1),
            false => (call.binding.base_url.as_str(), 1),
        };
        let _turn = self.lanes.enter(lane, at_once, &call.run).await;
        let told = loop {
            let provider = match still_bound(ai, &call.binding).await {
                Ok(provider) => provider,
                Err(why) => return free("model_unavailable", why),
            };
            {
                let mut inner = self.lock();
                let Some(run) = inner.runs.get_mut(&call.run) else { return free("cancelled", "the run is gone".into()) };
                if run.decision(&call.request).is_some_and(|d| d.status == Status::Queued) {
                    if let Err(e) = run.add(Record::Sent { request: call.request.clone() }) {
                        return free("not_kept", format!("OAIY could not write its record of this, so nothing was sent: {e}"));
                    }
                }
            }
            // (a company is reached as OAIY reaches it for everything else, through the computer's proxy where it has one)
            match chat_told(&provider, call.body.clone(), MAX_RESPONSE_BYTES, !call.binding.destination.is_cloud(), false).await {
                // A live call has the engine: this waits for it, as long as it has.
                Err(ChatFailure::Refused { status: 503, .. }) if call.binding.is_engine() => tokio::time::sleep(BUSY_PAUSE).await,
                other => break other,
            }
        };
        let held = Ended { held: call.held, ..Ended::default() };
        match told {
            // What a provider says of a failure stays out of what is told and kept: it can hold its address, part of its key,
            // or the question itself, private events and all.
            Err(ChatFailure::NotSent(_)) => free("provider_unreachable", format!("{} could not be reached", call.binding.provider_name)),
            // (a request a provider turns down costs nothing; one it fell over may have)
            Err(ChatFailure::Refused { status, .. }) if status < 500 => free("provider_refused", turned_down(&call.binding, status)),
            Err(ChatFailure::Refused { status, .. }) => Came { what: Err(("provider_failed", format!("{} failed to answer (HTTP {status})", call.binding.provider_name))), ended: held },
            Err(ChatFailure::Unknown(_)) => Came { what: Err(("answer_lost", format!("no whole answer came from {}", call.binding.provider_name))), ended: held },
            Ok(told) => {
                let model = told.answer.get("model").and_then(Value::as_str).map(|m| m.chars().take(256).collect::<String>());
                let charged = call.price.as_ref().zip(told.usage).map(|(p, (input, output))| p.cost(input, output));
                let ended = Ended {
                    model: model.clone(),
                    usage: told.usage.map(|(input_tokens, output_tokens)| Usage { input_tokens, output_tokens }),
                    charged: charged.unwrap_or(0),
                    held: if charged.is_some() { 0 } else { call.held },
                    latency_ms: 0,
                };
                Came { what: self.read(call, &told.answer, model.as_deref()), ended }
            }
        }
    }

    /// The decision in an answer: from the model that was asked, whole, and one of the actions it could choose.
    fn read(&self, call: &Call, answer: &Value, model: Option<&str>) -> Result<(String, Map<String, Value>), (&'static str, String)> {
        match model {
            None => return Err(("model_unreported", format!("{} does not say which model answered, so it cannot be told from another", call.binding.provider_name))),
            Some(m) if !is_same_model(&call.binding.model, m) => return Err(("model_mismatch", format!("{} was asked and {m} answered", call.binding.model))),
            _ => {}
        }
        let choice = answer.pointer("/choices/0").unwrap_or(&Value::Null);
        let text = choice.pointer("/message/content").and_then(Value::as_str).unwrap_or("");
        match choice.get("finish_reason").and_then(Value::as_str) {
            Some("length") => return Err(("output_too_large", "the answer was cut off at its outputLimit (a model's thinking counts towards it)".into())),
            Some("content_filter") => return Err(("refused_by_model", "the model would not answer this".into())),
            _ => {}
        }
        match &call.actions {
            Some(actions) => read_reply(text, actions).map_err(|why| ("invalid_reply", why)),
            None if text.is_empty() => Err(("invalid_reply", "the answer holds no text".into())),
            None => Ok(("reply".into(), Map::from_iter([("text".to_string(), json!(text))]))),
        }
    }

    /// The decision as it stands once it is no longer under way, or after `wait`.
    pub(super) async fn told_of(&self, session: &Session, id: &str, request: &str, wait: Duration) -> Answer<Value> {
        let until = tokio::time::Instant::now() + wait.min(MAX_WAIT);
        loop {
            // (listening before looking, so that what changes in between is heard)
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let (view, under_way) = self.with_run(session, id, |run| run.decision(request).map(|d| (run.view(d), d.under_way())))?
                .ok_or_else(|| Refusal::missing("decision"))?;
            if !under_way || tokio::time::timeout_at(until, changed).await.is_err() {
                return Ok(view);
            }
        }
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
            "capabilities": { "cancel": true, "usage": true, "replay": true, "streaming": false, "schemaVersion": SCHEMA_VERSION },
        })
    }

    /// The owner's page: who waits, who is let in, what each spent, and the calls whose cost nobody has confirmed.
    pub(super) fn overview(&self) -> Value {
        let requests = self.waiting();
        let inner = self.lock();
        let now = now_ms();
        let sessions: Vec<Value> = inner.sessions.iter().rev().map(|s| {
            let spent = inner.spent_by(&s.id);
            let mut runs: Vec<&Run> = inner.runs.values().filter(|r| r.session == s.id).collect();
            runs.sort_by_key(|r| std::cmp::Reverse(r.opened_ms));
            let uncertain: Vec<Value> = runs.iter().flat_map(|r| r.decisions.iter().filter(|d| d.uncertain()).map(|d| json!({ "runId": r.id, "requestId": d.request, "agentId": d.agent, "heldUsd": usd(d.held) }))).collect();
            json!({
                "id": s.id, "app": s.app, "from": s.from, "agents": s.agents, "live": s.live(now), "createdAtMs": s.created_ms, "expiresAtMs": s.expires_ms, "endedAtMs": s.ended_ms,
                "ceilingUsd": usd(s.ceiling), "spentUsd": usd(spent.charged), "heldUsd": usd(spent.held), "uncertain": uncertain,
                "runs": runs.iter().map(|r| json!({ "id": r.id, "chat": r.open_id == CHAT_STEP, "open": r.open(now), "openedAtMs": r.opened_ms, "decisions": r.decisions.len() })).collect::<Vec<_>>(),
            })
        }).collect();
        let prices: Vec<Value> = inner.prices.iter().map(|p| json!({
            "provider": p.provider, "model": p.model, "inputUsd": p.input as f64 / 1e6, "outputUsd": p.output as f64 / 1e6, "version": p.version, "setAtMs": p.set_ms,
        })).collect();
        json!({ "requests": requests, "sessions": sessions, "prices": prices })
    }

    pub(super) fn owner_run(&self, id: &str) -> Answer<Value> {
        self.lock().runs.get(id).map(Run::for_owner).ok_or_else(|| Refusal::missing("run"))
    }

    pub(super) fn delete_run(&self, id: &str) -> Answer<()> {
        let mut inner = self.lock();
        let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
        if run.open(now_ms()) || inner.is_counted(run) {
            return Err(Refusal::conflict("run_open", "the app this run belongs to is still let in: stop it first"));
        }
        self.forget_run(&mut inner, id);
        Ok(())
    }

    /// What a model costs, from here on; `None` forgets it, and what is not known is not asked.
    pub(super) fn set_price(&self, provider: &str, model: &str, price: Option<(u64, u64)>) -> Answer<()> {
        let mut inner = self.lock();
        let before = inner.prices.clone();
        let version = inner.price(provider, model).map_or(0, |p| p.version);
        inner.prices.retain(|p| p.provider != provider || p.model != model);
        if let Some((input, output)) = price {
            inner.prices.push(Price { provider: provider.into(), model: model.into(), input, output, version: version + 1, set_ms: now_ms() });
        }
        self.save(super::PRICES_FILE, &inner.prices).map_err(|e| {
            inner.prices = before;
            Refusal::not_kept(e)
        })
    }

    /// The owner looked: the call was charged (what was held for it is taken for its cost), or it was not.
    pub(super) fn settle(&self, run: &str, request: &str, charged: bool) -> Answer<()> {
        let mut inner = self.lock();
        let run = inner.runs.get_mut(run).ok_or_else(|| Refusal::missing("run"))?;
        let held = run.decision(request).filter(|d| d.uncertain()).map(|d| d.held).ok_or_else(|| Refusal::missing("unconfirmed charge"))?;
        run.add(Record::Settled { request: request.into(), charged: if charged { held } else { 0 } }).map_err(Refusal::not_kept)
    }

    /// Which models may be given to an agent now, for the approval: the engine's, and each provider that can take part.
    pub(super) async fn choices(&self, ai: &AiState) -> Vec<Value> {
        use super::binding::Destination;
        let mut choices = Vec::new();
        match crate::ai::routes::engine_discovery(ai).await {
            Ok((_, discovery)) => {
                let model = crate::ai::routes::chosen_model(&discovery);
                let why = look_up(ai, crate::ai::routes::ENGINE_PROVIDER_ID, &model).await.err();
                choices.push(json!({ "provider": crate::ai::routes::ENGINE_PROVIDER_ID, "name": "OAIY engine", "model": model, "destination": Destination::Engine, "available": why.is_none(), "why": why }));
            }
            Err(why) => choices.push(json!({ "provider": crate::ai::routes::ENGINE_PROVIDER_ID, "name": "OAIY engine", "model": null, "destination": Destination::Engine, "available": false, "why": why })),
        }
        let stored = ai.providers.lock().unwrap_or_else(|e| e.into_inner()).list();
        for p in stored.into_iter().filter(|p| p.capabilities.is_empty() || p.capabilities.contains(&crate::ai::providers::Capability::Chat)) {
            let why = look_up(ai, &p.id, p.model.as_deref().unwrap_or("")).await.err();
            choices.push(json!({ "provider": p.id, "name": p.name, "model": p.model, "destination": Destination::of(&p.base_url), "available": why.is_none(), "why": why }));
        }
        choices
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
    actions: Option<Vec<Action>>,
}

fn opened(run: &Run) -> Value {
    json!({ "runId": run.id, "agents": run.bindings.iter().map(shown_binding).collect::<Vec<_>>(), "deadlineMs": run.deadline_ms, "budget": run.budget(), "stateVersion": run.version })
}

fn until(ms: i64) -> Duration {
    Duration::from_millis(u64::try_from(ms - now_ms()).unwrap_or(0))
}

/// What a provider said of a failure, short enough to pass on.
/// Why a provider would not take a question, by its status alone.
fn turned_down(binding: &Binding, status: u16) -> String {
    let why = match status {
        401 | 403 => "its key was not accepted, or may not use this model",
        402 => "its account has no credit",
        404 => "it knows no such model",
        413 => "the question is too large for it",
        429 => "too many requests, or its account is out of credit",
        _ => "it did not accept the question",
    };
    format!("{} turned {} down (HTTP {status}): {why}", binding.provider_name, binding.model)
}

/// What is sent: the model by its exact name, the messages, and the most it may answer. No tools, no search, nothing that is
/// charged beside the tokens.
fn body_for(binding: &Binding, agent: &Agent, messages: Vec<Value>, output: u32) -> Value {
    // (OpenAI's own service refuses the older name of the limit for the models that think)
    let limit = match binding.base_url.contains("://api.openai.com") {
        true => "max_completion_tokens",
        false => "max_tokens",
    };
    let mut body = json!({ "model": binding.model, "messages": messages, limit: output });
    if let Some(t) = agent.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(p) = agent.top_p {
        body["top_p"] = json!(p);
    }
    // (the engine's models think at length unless told not to, and a decision's limit is short)
    if let Some(reasoning) = agent.reasoning.as_deref().or(binding.is_engine().then_some("none")) {
        body["reasoning_effort"] = json!(reasoning);
    }
    body
}

/// The messages of a plain chat: who speaks and what they say, as text, and nothing else an app may have put with them.
fn plain_messages(body: &Value) -> Answer<Vec<Value>> {
    let listed = body.get("messages").and_then(Value::as_array).filter(|m| !m.is_empty() && m.len() <= 1_000).ok_or_else(|| Refusal::invalid("messages holds 1 to 1000 messages"))?;
    for unasked in ["tools", "functions", "stream"] {
        if body.get(unasked).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v.as_array().is_none_or(|a| !a.is_empty())) {
            return Err(Refusal::invalid(format!("{unasked} is not taken here")));
        }
    }
    listed.iter().map(|m| {
        let role = m.get("role").and_then(Value::as_str).filter(|r| matches!(*r, "system" | "user" | "assistant"));
        let content = match m.get("content") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Array(parts)) => parts.iter().map(|p| p.get("text").and_then(Value::as_str)).collect::<Option<Vec<_>>>().map(|t| t.concat()),
            _ => None,
        };
        role.zip(content).map(|(role, content)| json!({ "role": role, "content": content })).ok_or_else(|| Refusal::invalid("a message has a role (system, user or assistant) and text"))
    }).collect()
}
