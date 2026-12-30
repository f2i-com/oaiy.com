//! Asking a model: the first in the agent's order that takes the question (`routing`). Before a call leaves, the most it
//! can cost is taken from what is left (all calls under way counted),
//! and written down; when it comes back, what it did cost takes that place. Where that is not known (the answer was lost,
//! or says nothing of its tokens) the most stays taken, and the same request is not sent again until the owner has said
//! what it came to.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::binding::{computer_at, engine_way, is_same_model, is_there, lent, lent_way, look_up, set_up, Binding, Destination, Way, HERE};
use super::decision::{messages, read_reply, Action, Question, MAX_OUTPUT_TOKENS};
use super::lanes::Turn;
use super::money::{most_tokens, Price};
use super::routing::shown_to_owner;
use super::run::{shown_binding, to_app, Agent, Ended, Record, Run, Standing, Status, Usage, CHAT_STEP, SCHEMA_VERSION};
use super::{is_name, money, new_id, now_ms, sha256, usd, Answer, Core, Inner, Refusal, Session, MAX_RUNS_EACH};
use crate::ai::gateway::ChatFailure;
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
/// How long an engine is left alone when it says it is busy (a call it is holding comes first).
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

/// A call to make: everything a model is sent is settled here, so that a run that changes meanwhile changes nothing of it.
struct Call {
    session: Session,
    run: String,
    request: String,
    attempt: u32,
    /// The models it may go to, the first choice first.
    ways: Vec<Way>,
    binding: Binding,
    agent: Agent,
    messages: Vec<Value>,
    output: u32,
    /// The actions it may answer with; none for a plain chat, whose answer is its text.
    actions: Option<Vec<Action>>,
    until: Instant,
}

impl Call {
    /// The most tokens it can be, in and out.
    fn tokens(&self) -> (u64, u64) {
        (most_tokens(&self.messages), u64::from(self.output))
    }
}

/// Whose turns a model's calls take, and how many it takes at once.
pub(super) fn lane_of(way: &Way) -> (String, usize) {
    match &way.destination {
        Destination::Cloud { .. } => (way.provider.clone(), CLOUD_AT_ONCE),
        place if place.is_here() => (HERE.into(), 1),
        _ if way.is_oaiy() => (way.provider.clone(), 1),
        _ => (computer_at(&way.base_url), 1),
    }
}

/// What a question that went no further with one model may be put to the next for: nothing answered it, and nothing is owed.
const NOT_TAKEN: [&str; 8] = ["busy", "model_unavailable", "provider_unreachable", "provider_refused", "provider_failed", "answer_lost", "price_missing", "over_budget"];

/// What came of a call, before it is written down.
struct Came {
    what: Result<(String, Map<String, Value>), (&'static str, String)>,
    ended: Ended,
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
        self.ready(ai, session.cloud, &bindings).await.map_err(for_app)?;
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
        self.ready(ai, session.cloud, &bindings).await.map_err(for_app)?;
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
        let (agent, binding) = run.agent(&q.agent_id).zip(session.agent(&q.agent_id)).ok_or_else(|| Refusal::missing("agent"))?;
        let (messages, output) = framed(session, run, agent, binding, &q, &told);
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
        let agent = agent.clone();
        self.send(ai, &mut inner, session, id, &agent, binding, messages, output, asked)
    }

    /// A plain chat with one of the session's agents: the app's own messages, answered by the model OAIY sends it to.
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
        let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
        if run.decisions.len() >= MAX_DECISIONS {
            return Err(Refusal::conflict("run_full", format!("a run holds at most {MAX_DECISIONS} questions")));
        }
        if inner.runs.values().map(|r| r.under_way(&session.id)).sum::<usize>() >= MAX_UNDER_WAY {
            return Err(Refusal::new(StatusCode::TOO_MANY_REQUESTS, "too_many_at_once", format!("at most {MAX_UNDER_WAY} questions are under way at once: ask this one when others are done")));
        }
        let call = Call {
            session: session.clone(),
            run: id.to_string(),
            request: asked.request.clone(),
            attempt: asked.attempt,
            ways: inner.ways(session.cloud, binding),
            binding: binding.clone(),
            agent: agent.clone(),
            messages,
            output,
            actions: asked.actions,
            until: Instant::now() + Duration::from_secs(asked.seconds as u64).min(until(run.deadline_ms.min(session.expires_ms))),
        };
        // What the first model there is room for could cost is held from now on; where there is room for none, it is not asked.
        let mut why = None;
        let held = call.ways.iter().find_map(|way| inner.room_for(way, session, id, &call.request, call.tokens()).map_err(|e| why.get_or_insert(e).clone()).ok());
        let (_, held) = held.ok_or_else(|| for_app(why.unwrap_or_else(|| Refusal::conflict("model_unavailable", ""))))?;
        let run = inner.runs.get_mut(id).ok_or_else(|| Refusal::missing("run"))?;
        run.add(Record::Asked {
            request: asked.request.clone(), attempt: asked.attempt, step: asked.step, agent: agent.id.clone(), session: session.id.clone(), state_version: asked.state_version,
            hash: asked.hash, held, private: asked.private, events: asked.events, told: asked.told,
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
            Came { what: Err(("timeout", "it was not answered in time".into())), ended: Ended { held: self.held_by(&call), ..Ended::default() } }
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

    /// What the question of `call` holds of the money while a model has it.
    fn held_by(&self, call: &Call) -> u64 {
        self.lock().runs.get(&call.run).and_then(|r| r.decision(&call.request)).filter(|d| d.status == Status::Running).map_or(0, |d| d.held)
    }

    /// Put the question to the models it may go to, one after another, until one takes it.
    async fn ask_model(&self, ai: &AiState, call: &Call) -> Came {
        let mut passed: Vec<String> = Vec::new();
        let mut left: Vec<&Way> = call.ways.iter().collect();
        while !left.is_empty() {
            let (turn, at) = self.turn(call, &left).await;
            let way = left.remove(at);
            let last = left.is_empty();
            let asked = self.ask_one(ai, call, way, last, turn);
            let mut came = match at {
                0 => asked.await,
                // (shared out, to one that costs nothing: a slow computer gives it back while the first can still answer)
                _ => {
                    let half = call.until.saturating_duration_since(Instant::now()) / 2;
                    tokio::time::timeout(half, asked).await.unwrap_or_else(|_| Came { what: Err(("busy", format!("{} took too long", way.provider_name))), ended: Ended { held: self.held_by(call), ..Ended::default() } })
                }
            };
            match &mut came.what {
                Err((code, why)) if NOT_TAKEN.contains(code) && came.ended.held == 0 && came.ended.charged == 0 => {
                    passed.push(why.clone());
                    if last {
                        *why = passed.join("; ");
                        return came;
                    }
                    let record = Record::Passed { request: call.request.clone(), model: way.name().to_string(), why: why.clone() };
                    match self.lock().runs.get_mut(&call.run).filter(|run| run.wants(&call.request, call.attempt)).map(|run| run.add(record)) {
                        Some(Ok(())) => {}
                        Some(Err(e)) => return not_written(e),
                        None => return stopped(),
                    }
                }
                _ => return came,
            }
        }
        free("model_unavailable", "OAIY has no model for this".into())
    }

    /// Wait for a turn with the first of `left`, or with whichever of those it shares its work with is free before it.
    async fn turn(&self, call: &Call, left: &[&Way]) -> (Turn, usize) {
        let among = self.lock().shared(&call.binding, left);
        // (looked at in their order: of several that are free, the first is taken)
        let waits = among.iter().map(|&i| {
            let (lane, at_once) = lane_of(left[i]);
            Box::pin(async move { self.lanes.enter(&lane, at_once, &call.run).await })
        });
        let (turn, at, _) = futures_util::future::select_all(waits).await;
        (turn, among[at])
    }

    /// Put it to one model, in its `_turn`. `last` is whether there is no other after it.
    async fn ask_one(&self, ai: &AiState, call: &Call, way: &Way, last: bool, _turn: Turn) -> Came {
        let mut sent: Option<(Way, Option<Price>, u64)> = None;
        let (told, (way, price, held)) = loop {
            let (provider, model) = match look_up(ai, way).await {
                Ok(found) => found,
                Err(why) => return free("model_unavailable", why),
            };
            // (asked again after a call had an engine, it is the model that engine has by now)
            let to = match &sent {
                Some(to) if to.0.model == model => to.clone(),
                _ => match self.leaves(call, Way { model, ..way.clone() }) {
                    Ok(to) => sent.insert(to).clone(),
                    Err(came) => return came,
                },
            };
            let body = body_for(&to.0, &call.agent, &call.messages, call.output);
            // (a company is reached as OAIY reaches it for everything else, through the computer's proxy where it has one)
            match provider.chat(body, MAX_RESPONSE_BYTES, !way.destination.is_cloud()).await {
                // A live call has the engine, or a paired computer was given another model this moment: the next model takes
                // this, or it waits for the engine as long as it has.
                Err(ChatFailure::Refused { status: 503 | 409, .. }) if way.is_oaiy() => match last {
                    true => tokio::time::sleep(BUSY_PAUSE).await,
                    false => return free("busy", format!("{} is taken by something that comes first, such as a call", engine_of(way))),
                },
                other => break (other, to),
            }
        };
        let kept = Ended { held, ..Ended::default() };
        match told {
            // What a provider says of a failure stays out of what is told and kept: it can hold its address, part of its key,
            // or the question itself, private events and all.
            Err(ChatFailure::NotSent(_)) => free("provider_unreachable", format!("{} could not be reached", way.provider_name)),
            // (a request a provider turns down costs nothing; one it fell over, or gave up on half way, may have)
            Err(ChatFailure::Refused { status, .. }) if status < 500 && status != 408 => free("provider_refused", turned_down(&way, status)),
            Err(ChatFailure::Refused { status, .. }) => Came { what: Err(("provider_failed", format!("{} failed to answer (HTTP {status})", way.provider_name))), ended: kept },
            Err(ChatFailure::Unknown(_)) => Came { what: Err(("answer_lost", format!("no whole answer came from {}", way.provider_name))), ended: kept },
            Ok(told) => {
                let model = told.answer.get("model").and_then(Value::as_str).map(|m| m.chars().take(256).collect::<String>());
                let charged = price.as_ref().zip(told.usage).map(|(p, (input, output))| p.cost(input, output));
                let ended = Ended {
                    model: model.clone(),
                    usage: told.usage.map(|(input_tokens, output_tokens)| Usage { input_tokens, output_tokens }),
                    charged: charged.unwrap_or(0),
                    held: if charged.is_some() { 0 } else { held },
                    latency_ms: 0,
                };
                Came { what: read(call, &way, &told.answer, model.as_deref()), ended }
            }
        }
    }

    /// The question leaves for `way`, if there is still room for what that may cost: written down before it goes.
    fn leaves(&self, call: &Call, way: Way) -> Result<(Way, Option<Price>, u64), Came> {
        let mut inner = self.lock();
        // It may have waited its turn while it was stopped, its app was put out, or the owner took that company's model away.
        let session = inner.sessions.iter().find(|s| s.id == call.session.id && s.live(now_ms()));
        let Some(session) = session.filter(|_| inner.runs.get(&call.run).is_some_and(|r| r.wants(&call.request, call.attempt))) else { return Err(stopped()) };
        let given = |a: &Binding| inner.ways(session.cloud, a).iter().any(|w| w.provider == way.provider && w.model == way.model);
        if way.destination.is_cloud() && !session.agent(&call.agent.id).is_some_and(given) {
            return Err(free("model_unavailable", format!("{} may not be asked for this app any more", way.name())));
        }
        let (price, held) = inner.room_for(&way, &call.session, &call.run, &call.request, call.tokens()).map_err(|e| free(e.code, e.message))?;
        let run = inner.runs.get_mut(&call.run).ok_or_else(stopped)?;
        run.add(Record::Sent { request: call.request.clone(), way: way.clone(), held, price_version: price.as_ref().map(|p| p.version) }).map_err(not_written)?;
        Ok((way, price, held))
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
    pub(super) fn overview(&self, ai: &AiState) -> Value {
        let requests = self.waiting();
        let inner = self.lock();
        let now = now_ms();
        let sessions: Vec<Value> = inner.sessions.iter().rev().map(|s| {
            let spent = inner.spent_by(&s.id);
            let mut runs: Vec<&Run> = inner.runs.values().filter(|r| r.session == s.id).collect();
            runs.sort_by_key(|r| std::cmp::Reverse(r.opened_ms));
            let uncertain: Vec<Value> = inner.runs.values().flat_map(|r| r.uncertain(&s.id).map(move |d| json!({ "runId": r.id, "requestId": d.request, "agentId": d.agent, "heldUsd": usd(d.held) }))).collect();
            let last = |agent: &str| runs.iter().flat_map(|r| r.decisions.iter().rev()).filter(|d| d.agent == agent).find_map(|d| d.answered_by());
            let agents: Vec<Value> = s.agents.iter().map(|a| shown_to_owner(a, last(&a.agent))).collect();
            json!({
                "id": s.id, "app": s.app, "from": s.from, "agents": agents, "cloud": s.cloud, "live": s.live(now), "createdAtMs": s.created_ms, "expiresAtMs": s.expires_ms, "endedAtMs": s.ended_ms,
                "ceilingUsd": usd(s.ceiling), "spentUsd": usd(spent.charged), "heldUsd": usd(spent.held), "uncertain": uncertain,
                "runs": runs.iter().map(|r| json!({ "id": r.id, "chat": r.open_id == CHAT_STEP, "open": r.open(now), "openedAtMs": r.opened_ms, "decisions": r.decisions.len() })).collect::<Vec<_>>(),
            })
        }).collect();
        // (a price that was entered for the provider at another address is no price now)
        let prices: Vec<Value> = inner.prices.iter().filter(|p| set_up(ai, &p.provider).is_ok_and(|now| now.base_url == p.base_url)).map(|p| json!({
            "provider": p.provider, "model": p.model, "inputUsd": p.input as f64 / 1e6, "outputUsd": p.output as f64 / 1e6, "version": p.version, "setAtMs": p.set_ms,
        })).collect();
        json!({ "requests": requests, "sessions": sessions, "prices": prices, "routes": inner.orders() })
    }

    pub(super) fn owner_run(&self, id: &str) -> Answer<Value> {
        let inner = self.lock();
        let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
        let own = inner.sessions.iter().any(|s| s.id == run.session && s.from == super::asks::From::Own);
        Ok(run.for_owner(own))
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

    /// What a model costs, from here on, where its provider is now; `None` forgets it, and what is not known is not asked.
    pub(super) fn set_price(&self, ai: &AiState, provider: &str, model: &str, price: Option<(u64, u64)>) -> Answer<()> {
        let base_url = match (set_up(ai, provider), price) {
            (Ok(now), _) => now.base_url,
            (Err(_), None) => String::new(),
            (Err(why), Some(_)) => return Err(Refusal::conflict("model_unavailable", why)),
        };
        let mut inner = self.lock();
        let before = inner.prices.clone();
        let version = inner.prices.iter().find(|p| p.provider == provider && p.model == model).map_or(0, |p| p.version);
        inner.prices.retain(|p| p.provider != provider || p.model != model);
        if let Some((input, output)) = price {
            inner.prices.push(Price { provider: provider.into(), base_url, model: model.into(), input, output, version: version + 1, set_ms: now_ms() });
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

    /// The models that can be put in an order or given to an agent: the engine's, each provider's that can take part, and those
    /// of the computers paired with this one.
    pub(super) async fn choices(&self, ai: &AiState) -> Vec<Value> {
        let engine = engine_way();
        let (model, why) = match look_up(ai, &engine).await {
            Ok((_, model)) => (Some(model), None),
            Err(why) => (None, Some(why)),
        };
        let mut choices = vec![json!({ "provider": engine.provider, "name": engine.provider_name, "model": model, "destination": engine.destination, "available": why.is_none(), "why": why })];
        let stored = ai.providers.lock().unwrap_or_else(|e| e.into_inner()).list();
        let mut theirs: Vec<Way> = Vec::new();
        for p in stored.into_iter().filter(|p| p.capabilities.is_empty() || p.capabilities.contains(&crate::ai::providers::Capability::Chat)) {
            let destination = Destination::of(&p.base_url);
            let way = Way { provider: p.id, provider_name: p.name, model: p.model.unwrap_or_default(), base_url: p.base_url, destination };
            theirs.push(way);
        }
        // (a program that is not running is found out here, not by the first question that goes to it)
        let whys = futures_util::future::join_all(theirs.iter().map(|way| async {
            if let Err(why) = look_up(ai, way).await {
                return Some(why);
            }
            match way.destination.is_cloud() || is_there(&way.base_url).await {
                true => None,
                false => Some(format!("nothing answers at its address ({}): is it running?", way.base_url)),
            }
        })).await;
        for (way, why) in theirs.into_iter().zip(whys) {
            choices.push(json!({ "provider": way.provider, "name": way.provider_name, "model": way.model, "destination": way.destination, "available": why.is_none(), "why": why }));
        }
        for l in lent() {
            let way = lent_way(&l);
            let model = Some(l.model).filter(|m: &String| !m.is_empty());
            choices.push(json!({ "provider": way.provider, "name": way.provider_name, "model": model, "destination": way.destination, "available": l.why.is_none(), "why": l.why }));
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

/// An engine by whose it is.
fn engine_of(way: &Way) -> String {
    if way.is_engine() { "OAIY's engine".into() } else { format!("{}'s engine", way.provider_name) }
}

fn until(ms: i64) -> Duration {
    Duration::from_millis(u64::try_from(ms - now_ms()).unwrap_or(0))
}

fn free(code: &'static str, message: String) -> Came {
    Came { what: Err((code, message)), ended: Ended::default() }
}
fn stopped() -> Came {
    free("cancelled", "it was stopped before it was sent".into())
}
/// A refusal as an app is told of it: without the owner's models and providers.
fn for_app(e: Refusal) -> Refusal {
    Refusal { message: to_app(e.code, false).map_or(e.message, String::from), ..e }
}
/// What `q` puts to its agent, and the most that may answer.
pub(super) fn framed(session: &Session, run: &Run, agent: &Agent, binding: &Binding, q: &Question, told: &super::decision::Told) -> (Vec<Value>, u32) {
    let messages = messages(&session.app.name, &binding.label, &agent.instructions, &run.turns(&q.agent_id, &q.request_id), told, &q.allowed_actions, agent.history_limit.unwrap_or(USUAL_HISTORY));
    (messages, q.output_limit.or(agent.output_limit).unwrap_or(USUAL_OUTPUT_TOKENS))
}
fn not_written(e: std::io::Error) -> Came {
    free("not_kept", format!("OAIY could not write its record of this, so nothing was sent: {e}"))
}

/// The decision in an answer: from the model that was asked, whole, and one of the actions it could choose.
fn read(call: &Call, way: &Way, answer: &Value, model: Option<&str>) -> Result<(String, Map<String, Value>), (&'static str, String)> {
    match model {
        None => return Err(("model_unreported", format!("{} does not say which model answered, so it cannot be told from another", way.provider_name))),
        Some(m) if !is_same_model(&way.model, m) => return Err(("model_mismatch", format!("{} was asked and {m} answered", way.model))),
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

/// Why a provider would not take a question, by its status alone.
fn turned_down(way: &Way, status: u16) -> String {
    let why = match status {
        401 | 403 => "its key was not accepted, or may not use this model",
        402 => "its account has no credit",
        404 => "it knows no such model",
        413 => "the question is too large for it",
        429 => "too many requests, or its account is out of credit",
        _ => "it did not accept the question",
    };
    format!("{} turned {} down (HTTP {status}): {why}", way.provider_name, way.model)
}

/// What is sent: the model by its exact name, the messages, and the most it may answer. No tools, no search, nothing that is
/// charged beside the tokens.
fn body_for(way: &Way, agent: &Agent, messages: &[Value], output: u32) -> Value {
    // (OpenAI's own service refuses the older name of the limit for the models that think)
    let limit = match way.base_url.contains("://api.openai.com") {
        true => "max_completion_tokens",
        false => "max_tokens",
    };
    let mut body = json!({ "model": way.model, "messages": messages, limit: output });
    if let Some(t) = agent.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(p) = agent.top_p {
        body["top_p"] = json!(p);
    }
    // (an engine's models think at length unless told not to, and a decision's limit is short)
    if let Some(reasoning) = agent.reasoning.as_deref().or(way.is_oaiy().then_some("none")) {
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
