//! What an app asks for, and the owner's answer. Asking does nothing but put a question in front of the owner, so anyone
//! may; the app is told nothing of what this computer has until it is let in.

use std::collections::HashMap;

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::binding::{look_up, Binding, Destination};
use super::{is_name, money, new_id, now_ms, sha256, usd, Answer, Core, Refusal, Session};
use crate::ai::routes::ENGINE_PROVIDER_ID;
use crate::ai::AiState;
use crate::bridge::pairing::shown_label;

/// How long a question waits for the owner, and an approved one for its app to collect the token.
const WAITS_MS: i64 = 5 * 60 * 1000;
const MAX_WAITING: usize = 8;
const MAX_WAITING_EACH: usize = 3;
const MAX_AGENTS: usize = 16;
const MAX_WORDS: usize = 300;
/// How long an approval may last, in hours, and does unless the app or the owner says otherwise.
const MAX_HOURS: u32 = 24;
const USUAL_HOURS: u32 = 4;

/// The app, in its own words.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct App {
    pub id: String,
    pub name: String,
}

/// Where the app really asks from: the one part of it the app does not write.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub(crate) enum From {
    /// A web page, by the address its browser gives.
    Page { origin: String },
    /// A program on this computer (it sends no `Origin`).
    Program,
    /// An app shown in the Agent's preview, which asks for it.
    Preview { origin: String, project: String },
}

impl From {
    /// The `Origin` its requests come with.
    pub fn origin(&self) -> Option<&str> {
        match self {
            From::Page { origin } | From::Preview { origin, .. } => Some(origin),
            From::Program => None,
        }
    }
}

/// Which model an agent should have, as far as the app cares.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
pub(super) struct Wants {
    #[serde(rename = "where")]
    pub place: Place,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Place {
    #[default]
    Any,
    /// On this computer: the owner cannot give it a company's model by mistake.
    Local,
    Cloud,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct AskedAgent {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub wants: Wants,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct AskBody {
    #[serde(default)]
    schema_version: Option<u32>,
    app: AskedApp,
    #[serde(default)]
    purpose: Option<String>,
    agents: Vec<AskedAgent>,
    #[serde(default)]
    budget_usd: f64,
    #[serde(default)]
    hours: Option<u32>,
    /// A run of an earlier session of this app's, to go on with.
    #[serde(default)]
    resume_run: Option<String>,
    /// Said by OAIY's own Agent page alone, of the app in its preview: which project it is.
    #[serde(default)]
    pub project: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AskedApp {
    id: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Status {
    Pending,
    Approved,
    Denied,
}

pub(super) struct Ask {
    id: String,
    /// What the app shows, for the owner to see that it is the one that asks.
    code: String,
    app: App,
    from: From,
    purpose: Option<String>,
    agents: Vec<AskedAgent>,
    budget: u64,
    hours: u32,
    resume_run: Option<String>,
    status: Status,
    since_ms: i64,
    /// Handed to whoever holds `id`, once approved, until the question ages out.
    token: Option<String>,
}

/// The owner's answer: a model for each agent, the most it may all cost, and for how long.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Approval {
    agents: HashMap<String, Given>,
    #[serde(default)]
    ceiling_usd: f64,
    hours: u32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Given {
    provider: String,
    model: String,
}

/// Words an app wrote, as they may be shown: no characters a person cannot see, and not too many.
fn words(text: Option<String>, most: usize) -> Option<String> {
    shown_label(text).map(|t| t.chars().take(most).collect())
}

impl AskBody {
    fn read(self, from: From) -> Answer<Ask> {
        if self.schema_version.is_some_and(|v| v != super::run::SCHEMA_VERSION) {
            return Err(Refusal::invalid(format!("schemaVersion must be {}", super::run::SCHEMA_VERSION)));
        }
        if !is_name(&self.app.id) {
            return Err(Refusal::invalid("app.id is letters, digits, '.', '_', '-' and ':', at most 96"));
        }
        if self.agents.is_empty() || self.agents.len() > MAX_AGENTS {
            return Err(Refusal::invalid(format!("agents holds 1 to {MAX_AGENTS} agents")));
        }
        let mut agents = Vec::new();
        for mut agent in self.agents {
            if !is_name(&agent.id) || agents.iter().any(|a: &AskedAgent| a.id == agent.id) {
                return Err(Refusal::invalid(format!("agent id {:?} is not a name, or is there twice", agent.id)));
            }
            agent.label = words(Some(std::mem::take(&mut agent.label)), 60).unwrap_or_else(|| agent.id.clone());
            agent.wants.provider = words(agent.wants.provider, 64);
            agent.wants.model = words(agent.wants.model, 256);
            agents.push(agent);
        }
        let budget = money::from_usd(self.budget_usd, money::MAX_CEILING_USD)
            .ok_or_else(|| Refusal::invalid(format!("budgetUsd is an amount from 0 to {}", money::MAX_CEILING_USD)))?;
        let now = now_ms();
        Ok(Ask {
            id: new_id("ask_"),
            code: crate::bridge::pairing::human_code(),
            app: App { name: words(self.app.name, 60).unwrap_or_else(|| self.app.id.clone()), id: self.app.id },
            from,
            purpose: words(self.purpose, MAX_WORDS),
            agents,
            budget,
            hours: self.hours.unwrap_or(USUAL_HOURS).clamp(1, MAX_HOURS),
            resume_run: self.resume_run,
            status: Status::Pending,
            since_ms: now,
            token: None,
        })
    }
}

impl Core {
    /// Put `body`'s question to the owner: its id (for the app to ask after it) and the code both sides show.
    pub(super) fn ask(&self, body: AskBody, from: From) -> Answer<Value> {
        let ask = body.read(from)?;
        let mut inner = self.lock();
        let now = now_ms();
        inner.asks.retain(|a| now - a.since_ms < WAITS_MS);
        let waiting = |mine: bool| inner.asks.iter().filter(|a| a.status == Status::Pending && (!mine || a.from == ask.from)).count();
        if waiting(false) >= MAX_WAITING || waiting(true) >= MAX_WAITING_EACH {
            return Err(Refusal::new(StatusCode::TOO_MANY_REQUESTS, "rate_limited", "too many apps are waiting for an answer in OAIY: answer those first"));
        }
        let told = json!({ "requestId": ask.id, "code": ask.code, "status": "pending" });
        inner.asks.push(ask);
        Ok(told)
    }

    /// Where the question `id` stands, and once it is approved the token, to whoever holds the id.
    pub(super) fn answer_to(&self, id: &str) -> Answer<Value> {
        let mut inner = self.lock();
        let now = now_ms();
        inner.asks.retain(|a| now - a.since_ms < WAITS_MS);
        let ask = inner.asks.iter().find(|a| a.id == id).ok_or_else(|| Refusal::missing("request (or it was not answered in time)"))?;
        Ok(match ask.status {
            Status::Pending => json!({ "status": "pending" }),
            Status::Denied => json!({ "status": "denied" }),
            Status::Approved => json!({ "status": "approved", "token": ask.token }),
        })
    }

    pub(super) fn deny(&self, id: &str) -> Answer<()> {
        let mut inner = self.lock();
        let ask = inner.asks.iter_mut().find(|a| a.id == id && a.status == Status::Pending).ok_or_else(|| Refusal::missing("waiting request"))?;
        ask.status = Status::Denied;
        Ok(())
    }

    /// Let the app in, with the models and the limit the owner chose. Nothing is approved in part: an agent whose model
    /// is not there, or that could spend without a price, stops the whole of it with the reason.
    pub(super) async fn approve(&self, ai: &AiState, id: &str, approval: Approval) -> Answer<()> {
        let agents = {
            let inner = self.lock();
            let ask = inner.asks.iter().find(|a| a.id == id && a.status == Status::Pending && now_ms() - a.since_ms < WAITS_MS);
            ask.ok_or_else(|| Refusal::missing("waiting request"))?.agents.clone()
        };
        let ceiling = money::from_usd(approval.ceiling_usd, money::MAX_CEILING_USD)
            .ok_or_else(|| Refusal::invalid(format!("ceilingUsd is an amount from 0 to {}", money::MAX_CEILING_USD)))?;
        if !(1..=MAX_HOURS).contains(&approval.hours) {
            return Err(Refusal::invalid(format!("hours is from 1 to {MAX_HOURS}")));
        }
        let mut bound = Vec::new();
        for agent in &agents {
            let given = approval.agents.get(&agent.id).ok_or_else(|| Refusal::invalid(format!("choose a model for {}", agent.label)))?;
            let provider = look_up(ai, &given.provider, &given.model).await
                .map_err(|why| Refusal::conflict("model_unavailable", format!("{} cannot have {}: {why}", agent.label, given.model)))?;
            if given.model.trim().is_empty() || given.model.len() > 256 {
                return Err(Refusal::invalid(format!("choose a model for {}", agent.label)));
            }
            let destination = if given.provider == ENGINE_PROVIDER_ID { Destination::Engine } else { Destination::of(&provider.base_url) };
            if agent.wants.place == Place::Local && destination.is_cloud() {
                return Err(Refusal::conflict("not_local", format!("{} was asked for on this computer only, and {} is not", agent.label, provider.name)));
            }
            if destination != Destination::Engine && self.lock().price(&given.provider, &given.model).is_none() {
                return Err(Refusal::conflict("price_missing", format!("say what {} costs first (or that it costs nothing)", given.model)));
            }
            bound.push(Binding {
                agent: agent.id.clone(),
                label: agent.label.clone(),
                substituted: agent.wants.model.as_ref().is_some_and(|m| *m != given.model) || agent.wants.provider.as_ref().is_some_and(|p| *p != given.provider),
                provider: given.provider.clone(),
                provider_name: provider.name,
                model: given.model.clone(),
                base_url: provider.base_url,
                destination,
            });
        }
        super::binding::ready(ai, &bound).await?;
        let token = format!("oaiyorc_{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
        let now = now_ms();
        let mut inner = self.lock();
        let at = inner.asks.iter().position(|a| a.id == id && a.status == Status::Pending).ok_or_else(|| Refusal::missing("waiting request"))?;
        let session = Session {
            id: new_id("ses_"),
            token_hash: sha256(&token),
            app: inner.asks[at].app.clone(),
            from: inner.asks[at].from.clone(),
            agents: bound,
            ceiling,
            created_ms: now,
            expires_ms: now + approval.hours as i64 * 3_600_000,
            ended_ms: None,
            resumes: inner.asks[at].resume_run.clone(),
        };
        inner.sessions.push(session);
        if let Err(e) = self.save_sessions(&mut inner) {
            inner.sessions.pop();
            return Err(Refusal::not_kept(e));
        }
        let ask = &mut inner.asks[at];
        (ask.status, ask.token, ask.since_ms) = (Status::Approved, Some(token), now);
        Ok(())
    }

    /// The session whose token `token` is, asked from `origin`: its own origin, or it is somebody else's token.
    pub(super) fn session_of(&self, token: Option<&str>, origin: Option<&str>) -> Answer<Session> {
        let ended = || Refusal::new(StatusCode::UNAUTHORIZED, "session_ended", "this app is not let in (any more): ask OAIY again");
        let hash = sha256(token.filter(|t| t.starts_with("oaiyorc_")).ok_or_else(ended)?);
        let inner = self.lock();
        let session = inner.sessions.iter().find(|s| s.token_hash == hash).ok_or_else(ended)?;
        if session.from.origin() != origin {
            return Err(Refusal::new(StatusCode::FORBIDDEN, "origin_mismatch", "this token was given to another page or program"));
        }
        if !session.live(now_ms()) {
            return Err(ended());
        }
        Ok(session.clone())
    }

    /// The questions waiting, for the owner: what each app says of itself, and where it really asks from.
    pub(super) fn waiting(&self) -> Vec<Value> {
        let mut inner = self.lock();
        let now = now_ms();
        inner.asks.retain(|a| now - a.since_ms < WAITS_MS);
        let resumed = |ask: &Ask| {
            let run = inner.runs.get(ask.resume_run.as_deref()?)?;
            (run.app == ask.app.id && run.origin.as_deref() == ask.from.origin())
                .then(|| json!({ "runId": run.id, "openedAtMs": run.opened_ms, "spentUsd": usd(run.spent().total()) }))
        };
        inner.asks.iter().filter(|a| a.status == Status::Pending).map(|a| json!({
            "id": a.id, "code": a.code, "app": a.app, "from": a.from, "purpose": a.purpose, "agents": a.agents,
            "budgetUsd": usd(a.budget), "hours": a.hours, "resumes": resumed(a), "createdAtMs": a.since_ms,
        })).collect()
    }
}
