//! The owner's own try on the Orchestration page: one question, or one picture to make or change, put to a few models at once,
//! and as often as they say. It goes the way an app's
//! questions go (a session with a limit, a run, a decision from each agent, each with a history of its own), so that what
//! it shows is what an app would get. Only the asking to be let in is left out: the person who presses the button is the
//! one who would be asked.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};

use super::asks::{App, Approval, From};
use super::binding::Binding;
use super::decision::Question;
use super::money::Amount;
use super::pictures::Shown;
use super::routing::{Given, Routing, Work};
use super::run::Standing;
use super::work::{framed, OpenBody, PictureBody, MAX_WAIT};
use super::{Answer, Core, Refusal, Session};
use crate::ai::AiState;

const MAX_MODELS: usize = 4;
/// The most that is asked in one try, all models and times together.
const MAX_ASKED: usize = 8;
/// How long a model has for an answer: it may be loaded for this.
const SECONDS: u32 = 300;
const MAX_QUESTION: usize = 4_000;
const MAX_ANSWERS: usize = 12;
const APP: &str = "oaiy-trial";
const ASK: &str = "ask";

fn once() -> usize {
    1
}

/// What is tried, the same for every model.
struct Tried {
    work: Work,
    question: String,
    answers: Vec<String>,
    images: Vec<String>,
    size: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct TrialBody {
    /// The kind of work it is.
    #[serde(default)]
    work: Work,
    /// The question, or what the picture is to be.
    question: String,
    /// What they choose from; none, and each answers in its own words.
    #[serde(default)]
    answers: Vec<String>,
    /// The pictures it is about, or that are to be changed, as `data:` URLs.
    #[serde(default)]
    images: Vec<String>,
    /// The size of a picture to make.
    #[serde(default)]
    size: Option<String>,
    /// Who is asked; one that is `null` goes the way OAIY sends this kind of work.
    models: Vec<Option<Given>>,
    /// How often each is asked: more than once, and they queue.
    #[serde(default = "once")]
    times: usize,
    #[serde(default)]
    ceiling_usd: f64,
}

impl Core {
    /// Put the question to every model. It is under way when this returns: the run says how each does.
    pub(super) async fn trial(self: &Arc<Self>, ai: &AiState, body: TrialBody) -> Answer<Value> {
        let question = body.question.trim();
        if question.is_empty() || question.len() > MAX_QUESTION {
            return Err(Refusal::invalid(format!("write a question, of {MAX_QUESTION} characters at most")));
        }
        if body.models.is_empty() || body.models.len() > MAX_MODELS {
            return Err(Refusal::invalid(format!("choose 1 to {MAX_MODELS} models")));
        }
        if body.times == 0 || body.times > MAX_ASKED || body.times * body.models.len() > MAX_ASKED {
            return Err(Refusal::invalid(format!("at most {MAX_ASKED} are asked in one go, all models together")));
        }
        if matches!(body.work, Work::Look | Work::Edit) && body.images.is_empty() {
            return Err(Refusal::invalid("add a picture first"));
        }
        let mut answers: Vec<&str> = body.answers.iter().map(|a| a.trim()).filter(|a| !a.is_empty()).collect();
        let mut seen = std::collections::HashSet::new();
        answers.retain(|a| seen.insert(*a));
        if answers.len() == 1 || answers.len() > MAX_ANSWERS || answers.iter().any(|a| a.len() > 120) {
            return Err(Refusal::invalid(format!("give 2 to {MAX_ANSWERS} answers to choose from, or none")));
        }
        // (each time is an agent of its own: one that was asked before would see what it answered)
        let models: Vec<Option<Given>> = body.models.iter().flat_map(|m| std::iter::repeat_n(m.clone(), body.times)).collect();
        let names: Vec<String> = (1..=models.len()).map(|n| format!("model-{n}")).collect();
        let agents = names.iter().map(|id| Binding { agent: id.clone(), label: "A model".into(), work: body.work, local: false, pinned: None }).collect();
        let fixed = names.iter().cloned().zip(models).filter_map(|(id, given)| Some((id, given?))).collect();
        let approval = Approval { routing: Routing { agents: fixed, cloud: true }, ceiling_usd: body.ceiling_usd, hours: 1 };
        let app = App { id: APP.into(), name: "Try it".into() };
        let (core, ai) = (self.clone(), ai.clone());
        let tried = Tried { work: body.work, question: question.to_string(), answers: answers.iter().map(|a| a.to_string()).collect(), images: body.images, size: body.size };
        // (a task of its own: a window that is closed meanwhile would leave the session behind)
        let put = tokio::spawn(async move {
            let session = core.let_in(&ai, app, From::Own, agents, &approval).await?;
            let asked = core.put(&ai, &session, &names, &tried).await;
            match &asked {
                Ok(_) => drop(tokio::spawn(async move { core.when_all_have_answered(session).await })),
                Err(_) => core.end_session(&session.id)?,
            }
            asked
        });
        put.await.map_err(|e| Refusal::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, "not_kept", format!("the question was not put: {e}")))?
    }

    async fn put(self: &Arc<Self>, ai: &AiState, session: &Session, names: &[String], tried: &Tried) -> Answer<Value> {
        // (what a picture is to be is the owner's words alone)
        let instructions = if tried.work.is_pictures() { "" } else { "Decide for yourself, by what you are told alone. Keep your reason to one short sentence." };
        let open: OpenBody = of(json!({
            "requestId": ASK, "appId": APP, "schemaVersion": super::run::SCHEMA_VERSION,
            "agents": names.iter().map(|id| json!({ "id": id, "instructions": instructions })).collect::<Vec<_>>(),
        }))?;
        let run = self.open_run(ai, session, open).await?;
        let id = run["runId"].as_str().unwrap_or_default();
        if tried.work.is_pictures() {
            return self.put_pictures(ai, session, id, names, tried);
        }
        let arguments: BTreeMap<&str, Value> = match tried.answers.as_slice() {
            [] => [("text", json!({ "type": "string", "maxLength": 2_000 }))].into(),
            all => [("choice", json!({ "type": "string", "enum": all })), ("reason", json!({ "type": "string", "maxLength": 400, "optional": true }))].into(),
        };
        let mut questions: Vec<Question> = Vec::new();
        for name in names {
            questions.push(of(json!({
                "requestId": name, "stepId": ASK, "agentId": name, "stateVersion": 0, "observation": { "question": tried.question }, "images": tried.images,
                "allowedActions": [{ "name": "answer", "description": "Answer the question.", "arguments": arguments }], "timeoutSeconds": SECONDS,
            }))?);
        }
        let sizes = self.shown(session, id, &tried.images)?.sizes;
        let most = {
            let inner = self.lock();
            let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
            questions.iter().map(|q| {
                let (Standing::New(told), Some((agent, binding))) = (run.standing(q, &q.hash(), 1)?, run.agent(&q.agent_id).zip(session.agent(&q.agent_id))) else { return Err(Refusal::missing("agent")) };
                let what = framed(session, run, agent, binding, q, &told, Shown { urls: Vec::new(), sizes: sizes.clone() });
                Ok((q.agent_id.clone(), what.most()))
            }).collect::<Answer<Vec<_>>>()?
        };
        self.all_fit(session, id, if tried.images.is_empty() { tried.work } else { Work::Look }, &most)?;
        for q in questions {
            self.decide(ai, session, id, q, 1)?;
        }
        Ok(json!({ "runId": id, "sessionId": session.id }))
    }

    fn put_pictures(self: &Arc<Self>, ai: &AiState, session: &Session, id: &str, names: &[String], tried: &Tried) -> Answer<Value> {
        let most: Vec<_> = names.iter().map(|name| (name.clone(), Amount::Pictures(1))).collect();
        self.all_fit(session, id, tried.work, &most)?;
        for name in names {
            let body = PictureBody {
                request_id: name.clone(), agent_id: name.clone(), prompt: tried.question.clone(), images: tried.images.clone(), size: tried.size.clone(),
                count: None, timeout_seconds: None, queue_seconds: None,
            };
            self.make(ai, session, id, body, 1)?;
        }
        Ok(json!({ "runId": id, "sessionId": session.id }))
    }

    /// Whether the limit has room for all of them together: `most` is what each agent's could come to. Found out half way, one
    /// would have been asked, and perhaps charged for, in a try that failed.
    fn all_fit(&self, session: &Session, id: &str, work: Work, most: &[(String, Amount)]) -> Answer<()> {
        let inner = self.lock();
        let mut taken = 0u64;
        for (name, amount) in most {
            let binding = session.agent(name).ok_or_else(|| Refusal::missing("agent"))?;
            let mut why = None;
            let most = inner.ways(session.cloud, binding, work).iter().find_map(|way| {
                let (_, most) = inner.room_for(way, session, id, name, *amount).map_err(|e| why.get_or_insert(e).clone()).ok()?;
                (most == 0 || taken.saturating_add(most) <= session.ceiling).then_some(most)
            });
            let short = || Refusal::new(axum::http::StatusCode::PAYMENT_REQUIRED, "over_budget", "asking them all could cost more than that limit: raise it, or ask fewer");
            taken = taken.saturating_add(most.ok_or_else(|| why.unwrap_or_else(short))?);
        }
        Ok(())
    }

    /// The try is over with its last answer: what it was let in for is given up.
    async fn when_all_have_answered(&self, session: Session) {
        let runs: Vec<(String, Vec<String>)> = self.lock().runs.values().filter(|r| r.session == session.id)
            .map(|r| (r.id.clone(), r.decisions.iter().map(|d| d.request.clone()).collect())).collect();
        for (run, requests) in runs {
            for request in requests {
                while let Ok(d) = self.told_of(&session, &run, &request, MAX_WAIT).await {
                    if !matches!(d["status"].as_str(), Some("queued" | "running")) {
                        break;
                    }
                }
            }
        }
        if let Err(e) = self.end_session(&session.id) {
            log::warn!("orchestration: the try {}: {}", session.id, e.message);
        }
    }
}

fn of<T: serde::de::DeserializeOwned>(value: Value) -> Answer<T> {
    serde_json::from_value(value).map_err(|e| Refusal::invalid(e.to_string()))
}
