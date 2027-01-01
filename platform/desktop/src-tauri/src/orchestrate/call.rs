//! One call to a model: what it is asked, and the asking. It waits for its turn as long as it may, and goes to the first
//! model in its agent's order that takes it (`routing`). Before it leaves, the most it can cost is taken from what is left
//! (all calls under way counted), and written down; when it comes back, what it did cost takes that place. Where that is not
//! known (the answer was lost, or says nothing of its tokens) the most stays taken, and the same request is not sent again
//! until the owner has said what it came to.

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::binding::{computer_at, is_same_model, look_up, Binding, Destination, Way, HERE};
use super::decision::{read_reply, Action};
use super::lanes::{Place, Seeker, Turn, Word};
use super::money::{most_tokens, picture_tokens, Amount, Price};
use super::pictures::Picture;
use super::routing::Work;
use super::run::{Agent, Ended, Record, Status, Usage};
use super::{now_ms, Core, Inner, Session};
use crate::ai::gateway::{ChatFailure, Told};
use crate::ai::pictures::{Made, Wanted};
use crate::ai::AiState;

const MAX_RESPONSE_BYTES: u64 = 2 * 1024 * 1024;
/// A provider's calls at once, over all runs. This computer's own models, and anyone's on the owner's network, take one.
const CLOUD_AT_ONCE: usize = 4;
/// How long an engine is left alone when it says it is busy (a call it is holding comes first).
const BUSY_PAUSE: Duration = Duration::from_millis(if cfg!(test) { 20 } else { 2_000 });
const BUSY_AT_MOST: Duration = Duration::from_secs(20);
/// How often an engine is asked again that turns a question down without saying it is only taken for now (an older OAIY on a
/// paired computer does not): what is wrong there may stay wrong, and each try may load a model.
const TRIES: u32 = 5;
/// How long a call that waited while OAIY was closed gives the engines to come up again.
const COMES_UP: Duration = Duration::from_secs(180);
/// The action an app is told a plain chat was answered with, and pictures were made with: neither is one it offered.
pub(super) const REPLY: &str = "reply";
pub(super) const PICTURES: &str = "pictures";

/// What a model is asked for.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum What {
    /// An answer: one of the `actions`, or (without any) its words.
    Words {
        messages: Vec<Value>,
        /// The most tokens it may answer with.
        output: u32,
        /// The sizes of the pictures among the messages.
        #[serde(default)]
        sizes: Vec<(u32, u32)>,
        actions: Option<Vec<Action>>,
    },
    /// Pictures, made from the words alone or out of the `images`.
    Pictures { prompt: String, images: Vec<String>, size: Option<String>, count: u32 },
}

impl What {
    /// The kind of work it is, for an agent that does `agent`'s.
    pub fn work(&self, agent: Work) -> Work {
        match self {
            What::Words { sizes, .. } if sizes.is_empty() => agent,
            What::Words { .. } => Work::Look,
            What::Pictures { images, .. } if images.is_empty() => Work::Picture,
            What::Pictures { .. } => Work::Edit,
        }
    }
    /// The most it can come to.
    pub fn most(&self) -> Amount {
        match self {
            What::Words { messages, output, sizes, .. } => Amount::Tokens(most_tokens(messages) + sizes.iter().copied().map(picture_tokens).sum::<u64>(), u64::from(*output)),
            What::Pictures { count, .. } => Amount::Pictures(u64::from(*count)),
        }
    }
}

/// A call to make: everything a model is sent is settled here, so that a run that changes meanwhile changes nothing of it.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Call {
    pub session: Session,
    pub run: String,
    pub request: String,
    pub attempt: u32,
    /// The models it may go to, the first choice first.
    pub ways: Vec<Way>,
    pub binding: Binding,
    pub agent: Agent,
    pub what: What,
    /// How long a model may take for it, once it is its turn.
    pub seconds: u32,
    /// When it is given up if its turn has not come.
    pub waits_until_ms: i64,
    /// When its run is over, whoever has it then.
    pub over_ms: i64,
}

impl Call {
    pub fn work(&self) -> Work {
        self.what.work(self.binding.work)
    }
    pub fn key(&self) -> (String, String) {
        (self.run.clone(), self.request.clone())
    }
    fn waits(&self) -> Duration {
        until(self.waits_until_ms)
    }
    /// What its pictures take of the memory while it waits.
    pub fn weight(&self) -> usize {
        match &self.what {
            What::Words { sizes, .. } if sizes.is_empty() => 0,
            What::Words { messages, .. } => super::pictures::urls_of(messages).map(str::len).sum(),
            What::Pictures { images, .. } => images.iter().map(String::len).sum(),
        }
    }
}

fn until(ms: i64) -> Duration {
    Duration::from_millis(u64::try_from(ms - now_ms()).unwrap_or(0))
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

/// How long models may still take for a call, all of them together, and since when they have had it.
struct Clock {
    left: Duration,
    began: Option<Instant>,
}

/// Where a call stands: when it came, which it keeps to its end, and its places with the models it waits for, by where they
/// are among those it may still go to.
pub(super) struct Line {
    pub came: u64,
    pub places: Vec<(usize, Place)>,
}

/// What a model gave.
enum Given {
    Words(Told),
    Pictures(Made),
}

impl Core {
    /// Make the call, and write down what came of it. `again`: it waited while OAIY was closed.
    pub(super) async fn work(self: Arc<Self>, ai: &AiState, call: Call, mut line: Line, again: bool) {
        if again {
            self.comes_up(ai, &call).await;
        }
        let mut clock = Clock { left: Duration::from_secs(call.seconds.into()), began: None };
        let mut came = self.ask_model(ai, &call, &mut line, &mut clock).await;
        came.ended.latency_ms = clock.began.map_or(0, |b| b.elapsed().as_millis() as u64);
        let request = call.request.clone();
        let made: Vec<Picture> = came.what.as_ref().ok().and_then(|(_, given)| serde_json::from_value(given.get(PICTURES)?.clone()).ok()).unwrap_or_default();
        let record = match came.what {
            Ok((action, arguments)) => Record::Decided { request, action, arguments, ended: came.ended },
            Err((code, message)) => Record::Failed { request, code: code.into(), message, ended: came.ended },
        };
        let kept = {
            let mut inner = self.lock();
            self.land(&mut inner, &call.key(), Some(call.attempt));
            // (cancelled as its answer came in: what that said of it stands)
            let run = inner.runs.get_mut(&call.run).filter(|run| run.wants(&call.request, call.attempt));
            run.is_some_and(|run| match run.add(record) {
                Ok(()) => true,
                Err(e) => {
                    log::error!("orchestration: the answer to {} was not written down: {e}", call.request);
                    run.lose(&call.request);
                    false
                }
            })
        };
        if !kept {
            self.drop_pictures(&made);
        }
        self.changed.notify_waiters();
    }

    /// Wait for one of its models to be there, where OAIY has only just begun again.
    async fn comes_up(&self, ai: &AiState, call: &Call) {
        let until = tokio::time::Instant::now() + COMES_UP.min(call.waits());
        while self.ready(ai, call.session.cloud, std::slice::from_ref(&call.binding), Some(call.work())).await.is_err() && tokio::time::Instant::now() < until {
            tokio::time::sleep(BUSY_PAUSE).await;
        }
    }

    /// What the question of `call` holds of the money while a model has it.
    fn held_by(&self, call: &Call) -> u64 {
        self.lock().runs.get(&call.run).and_then(|r| r.decision(&call.request)).filter(|d| d.status == Status::Running).map_or(0, |d| d.held)
    }

    /// Put the question to the models it may go to, one after another, until one takes it. Those that were only taken by
    /// something else are gone back to.
    async fn ask_model(&self, ai: &AiState, call: &Call, line: &mut Line, clock: &mut Clock) -> Came {
        let mut passed: Vec<String> = Vec::new();
        let mut left: Vec<&Way> = call.ways.iter().collect();
        let mut taken: Vec<&Way> = Vec::new();
        let mut pause = BUSY_PAUSE;
        while !left.is_empty() {
            if clock.left.is_zero() {
                return late();
            }
            let Ok((turn, at)) = tokio::time::timeout(call.waits(), self.turn(call, &left, line, !taken.is_empty())).await else {
                return free("timeout", "its turn did not come in the time it could wait".into());
            };
            let way = left.remove(at);
            let last = left.is_empty() && taken.is_empty();
            // (shared out, to one that costs nothing: a slow computer gives it back while the first can still answer)
            let mut came = match turn {
                Some(turn) => self.ask_one(ai, call, way, last, at > 0, clock, turn).await,
                // (the one before it found that out, and waits for it)
                None => is_taken(way),
            };
            match &mut came.what {
                Err((code, why)) if NOT_TAKEN.contains(code) && came.ended.held == 0 && came.ended.charged == 0 => {
                    if !passed.contains(why) {
                        passed.push(why.clone());
                    }
                    if *code == "busy" && !last {
                        taken.push(way);
                    }
                    // (those that are taken are gone back to for as long as it may wait)
                    if left.is_empty() && (last || taken.is_empty() || call.waits().is_zero()) {
                        *why = passed.join("; ");
                        return came;
                    }
                    let record = Record::Passed { request: call.request.clone(), model: way.name().to_string(), why: why.clone() };
                    match self.lock().runs.get_mut(&call.run).filter(|run| run.wants(&call.request, call.attempt)).map(|run| run.add(record)) {
                        Some(Ok(())) => {}
                        Some(Err(e)) => return not_written(e),
                        None => return stopped(),
                    }
                    if left.is_empty() {
                        self.pause(call, true);
                        tokio::time::sleep(pause.min(call.waits())).await;
                        self.pause(call, false);
                        pause = (pause * 2).min(BUSY_AT_MOST);
                        left = std::mem::take(&mut taken);
                    }
                }
                _ => return came,
            }
        }
        free("model_unavailable", "OAIY has no model for this".into())
    }

    /// Take a place with the first of `left`, or with each of those it shares its work with: the first that is free will do.
    /// `others` is whether there are more it can go to than `left`.
    pub(super) fn stand(&self, inner: &Inner, call: &Call, left: &[&Way], came: u64, others: bool) -> Vec<(usize, Place)> {
        let mut places = Vec::new();
        for i in if left.is_empty() { Vec::new() } else { inner.shared(&call.binding, call.work(), left) } {
            let (lane, at_once) = lane_of(left[i]);
            let who = Seeker { run: call.run.clone(), came, of: left[i].provider.clone(), other: others || left.len() > 1 };
            match self.lanes.stand(&lane, at_once, who) {
                Place::Has(turn) => return vec![(i, Place::Has(turn))],
                waits => places.push((i, waits)),
            }
        }
        places
    }

    /// Wait for a turn with one of `left`, in the places it has or takes now. None: that one is taken, and it can go to another.
    async fn turn(&self, call: &Call, left: &[&Way], line: &mut Line, others: bool) -> (Option<Turn>, usize) {
        loop {
            let mut places = std::mem::take(&mut line.places);
            if places.is_empty() {
                places = self.stand(&self.lock(), call, left, line.came, others);
            }
            // (of several whose turn came, the first in their order is taken)
            let waits = places.into_iter().map(|(at, place)| Box::pin(async move { (place.word().await, at) }));
            // (a turn is never lost, but one that was is asked for again rather than waited for)
            match futures_util::future::select_all(waits).await.0 {
                (Some(Word::Turn(turn)), at) => return (Some(turn), at),
                (Some(Word::Taken), at) => return (None, at),
                (None, _) => {}
            }
        }
    }

    /// Put it to one model, in its `turn`. `last` is whether there is no other after it, and `shared` whether it is here
    /// only because the first was taken: it then has half of the time.
    #[allow(clippy::too_many_arguments)]
    async fn ask_one(&self, ai: &AiState, call: &Call, way: &Way, last: bool, shared: bool, clock: &mut Clock, mut turn: Turn) -> Came {
        let mut sent: Option<(Way, Option<Price>, u64)> = None;
        let (mut pause, mut tries) = (BUSY_PAUSE, 0);
        let (given, (way, price, held), stands_in) = loop {
            let (provider, model, stands_in) = match look_up(ai, way, call.work()).await {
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
            // (a company is reached as OAIY reaches it for everything else, through the computer's proxy where it has one)
            let direct = !way.destination.is_cloud();
            let asked = async {
                match &call.what {
                    What::Words { messages, output, .. } => provider.chat(body_for(&to.0, &call.agent, messages, *output), MAX_RESPONSE_BYTES, direct).await.map(Given::Words),
                    What::Pictures { prompt, images, size, count } => {
                        let wanted = Wanted { model: &to.0.model, prompt, images, size: size.as_deref(), count: *count };
                        provider.pictures(&wanted, direct).await.map(Given::Pictures)
                    }
                }
            };
            let now = Instant::now();
            clock.began.get_or_insert(now);
            let time = clock.left.min(until(call.over_ms));
            let given = tokio::time::timeout(if shared { time / 2 } else { time }, asked).await;
            match given {
                // A live call has the engine, or a paired computer was given another model this moment: the next model takes
                // this, or it waits for the engine as long as it may.
                Ok(Err(ChatFailure::Refused { status: 503 | 409, busy, detail })) if way.is_oaiy() => {
                    tries += 1;
                    if !busy && (!last || tries >= TRIES) {
                        return free("model_unavailable", format!("{} did not take it: {}", engine_of(way), short(&detail)));
                    }
                    if !last || call.waits() < pause {
                        return is_taken(way);
                    }
                    self.pause(call, true);
                    let sleep = tokio::time::sleep(pause);
                    pause = (pause * 2).min(BUSY_AT_MOST);
                    if busy {
                        // (that can take long: whoever is behind it and has another model to go to goes there meanwhile)
                        let aside = turn.step_aside(&way.provider);
                        sleep.await;
                        let Ok(Some(again)) = tokio::time::timeout(call.waits(), aside.back()).await else { return is_taken(way) };
                        turn = again;
                    } else {
                        sleep.await;
                    }
                    self.pause(call, false);
                }
                Ok(given) => {
                    clock.left = clock.left.saturating_sub(now.elapsed());
                    break (given, to, stands_in);
                }
                Err(_) => {
                    clock.left = clock.left.saturating_sub(now.elapsed());
                    let came = if shared { free("busy", format!("{} took too long", way.provider_name)) } else { late() };
                    return Came { ended: Ended { held: self.held_by(call), ..Ended::default() }, ..came };
                }
            }
        };
        let kept = Ended { held, ..Ended::default() };
        match given {
            // What a provider says of a failure stays out of what is told and kept: it can hold its address, part of its key,
            // or the question itself, private events and all.
            Err(ChatFailure::NotSent(_)) => free("provider_unreachable", format!("{} could not be reached", way.provider_name)),
            // (the owner's own engines say in words why they made no picture: a size they do not take, no room on the card)
            Err(ChatFailure::Refused { detail, .. }) if way.is_oaiy() && call.work().is_pictures() && !detail.is_empty() => {
                free("provider_failed", format!("{} made no picture: {}", engine_of(&way), short(&detail)))
            }
            // (a request a provider turns down costs nothing; one it fell over, or gave up on half way, may have)
            Err(ChatFailure::Refused { status, .. }) if status < 500 && status != 408 => free("provider_refused", turned_down(&way, status)),
            Err(ChatFailure::Refused { status, .. }) => Came { what: Err(("provider_failed", format!("{} failed to answer (HTTP {status})", way.provider_name))), ended: kept },
            Err(ChatFailure::Unknown(_)) => Came { what: Err(("answer_lost", format!("no whole answer came from {}", way.provider_name))), ended: kept },
            Ok(Given::Words(told)) => {
                let model = told.answer.get("model").and_then(Value::as_str).map(|m| m.chars().take(256).collect::<String>());
                let charged = price.as_ref().zip(told.usage).map(|(p, (input, output))| p.cost(Amount::Tokens(input, output)));
                let ended = Ended {
                    model: model.clone(),
                    usage: told.usage.map(|(input_tokens, output_tokens)| Usage { input_tokens, output_tokens }),
                    charged: charged.unwrap_or(0),
                    held: if charged.is_some() { 0 } else { held },
                    latency_ms: 0,
                };
                Came { what: read(call, &way, stands_in.as_deref(), &told.answer, model.as_deref()), ended }
            }
            Ok(Given::Pictures(made)) => {
                // (every one that came is paid for, whether or not it can be read)
                let charged = price.as_ref().map_or(0, |p| p.cost(Amount::Pictures(made.pictures.len() as u64)));
                let ended = Ended { model: Some(made.model.unwrap_or_else(|| way.model.clone())), charged, ..Ended::default() };
                let what = self.keep_pictures(&made.pictures).map(|kept| (PICTURES.to_string(), Map::from_iter([(PICTURES.to_string(), json!(kept))])));
                Came { what: what.map_err(|why| ("invalid_reply", format!("what the model made could not be kept: {why}"))), ended }
            }
        }
    }

    /// The question leaves for `way`, if there is still room for what that may cost: written down before it goes.
    fn leaves(&self, call: &Call, way: Way) -> Result<(Way, Option<Price>, u64), Came> {
        let mut inner = self.lock();
        // It may have waited its turn while it was stopped, its app was put out, or the owner took that company's model away.
        let session = inner.sessions.iter().find(|s| s.id == call.session.id && s.live(now_ms()));
        let Some(session) = session.filter(|_| inner.runs.get(&call.run).is_some_and(|r| r.wants(&call.request, call.attempt))) else { return Err(stopped()) };
        let given = |a: &Binding| inner.ways(session.cloud, a, call.work()).iter().any(|w| w.provider == way.provider && w.model == way.model);
        if way.destination.is_cloud() && !session.agent(&call.agent.id).is_some_and(given) {
            return Err(free("model_unavailable", format!("{} may not be asked for this app any more", way.name())));
        }
        let (price, held) = inner.room_for(&way, &call.session, &call.run, &call.request, call.what.most()).map_err(|e| free(e.code, e.message))?;
        let run = inner.runs.get_mut(&call.run).ok_or_else(stopped)?;
        run.add(Record::Sent { request: call.request.clone(), way: way.clone(), held, price_version: price.as_ref().map(|p| p.version) }).map_err(not_written)?;
        drop(inner);
        self.changed.notify_waiters();
        Ok((way, price, held))
    }
}

/// An engine by whose it is.
fn engine_of(way: &Way) -> String {
    if way.is_engine() { "OAIY's engine".into() } else { format!("{}'s engine", way.provider_name) }
}

fn is_taken(way: &Way) -> Came {
    free("busy", format!("{} is taken by something that comes first, such as a call", engine_of(way)))
}

/// As much of what an engine said as fits in a line.
fn short(said: &str) -> String {
    said.chars().take(300).collect()
}

fn late() -> Came {
    free("timeout", "it was not answered in time".into())
}
fn free(code: &'static str, message: String) -> Came {
    Came { what: Err((code, message)), ended: Ended::default() }
}
fn stopped() -> Came {
    free("cancelled", "it was stopped before it was sent".into())
}
fn not_written(e: std::io::Error) -> Came {
    free("not_kept", format!("OAIY could not write its record of this, so nothing was sent: {e}"))
}

/// The decision in an answer: from the model that was asked (or the one its engine says `stands_in` for it), whole, and one of
/// the actions it could choose.
fn read(call: &Call, way: &Way, stands_in: Option<&str>, answer: &Value, model: Option<&str>) -> Result<(String, Map<String, Value>), (&'static str, String)> {
    match model {
        None => return Err(("model_unreported", format!("{} does not say which model answered, so it cannot be told from another", way.provider_name))),
        Some(m) if !is_same_model(&way.model, m) && stands_in != Some(m) => return Err(("model_mismatch", format!("{} was asked and {m} answered", way.model))),
        _ => {}
    }
    let choice = answer.pointer("/choices/0").unwrap_or(&Value::Null);
    let text = choice.pointer("/message/content").and_then(Value::as_str).unwrap_or("");
    match choice.get("finish_reason").and_then(Value::as_str) {
        Some("length") => return Err(("output_too_large", "the answer was cut off at its outputLimit (a model's thinking counts towards it)".into())),
        Some("content_filter") => return Err(("refused_by_model", "the model would not answer this".into())),
        _ => {}
    }
    match &call.what {
        What::Words { actions: Some(actions), .. } => read_reply(text, actions).map_err(|why| ("invalid_reply", why)),
        _ if text.is_empty() => Err(("invalid_reply", "the answer holds no text".into())),
        _ => Ok((REPLY.into(), Map::from_iter([("text".to_string(), json!(text))]))),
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
