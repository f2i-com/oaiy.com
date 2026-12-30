//! The owner's page: who waits, who is let in, what is in the queue and what was spent; the prices they enter, the calls whose
//! cost they settle, and the models they can choose from.

use serde_json::{json, Value};

use super::binding::{chosen_for, engine_way, is_there, lends, lent, lent_way, look_up, makes_pictures, set_up, Destination, Way};
use super::money::{Price, Rate};
use super::routing::{shown_to_owner, Work};
use super::run::{Record, Run, CHAT_STEP};
use super::{now_ms, usd, Answer, Core, Refusal};
use crate::ai::AiState;

impl Core {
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
            "provider": p.provider, "model": p.model, "version": p.version, "setAtMs": p.set_ms,
            "inputUsd": match p.rate { Rate::Tokens { input, .. } => json!(input as f64 / 1e6), _ => Value::Null },
            "outputUsd": match p.rate { Rate::Tokens { output, .. } => json!(output as f64 / 1e6), _ => Value::Null },
            "pictureUsd": match p.rate { Rate::Picture { picture } => usd(picture), _ => Value::Null },
        })).collect();
        let (queue, recent) = inner.under_way();
        json!({ "requests": requests, "sessions": sessions, "prices": prices, "routes": inner.orders(), "queue": queue, "recent": recent })
    }

    pub(super) fn owner_run(&self, id: &str) -> Answer<Value> {
        let inner = self.lock();
        let run = inner.runs.get(id).ok_or_else(|| Refusal::missing("run"))?;
        let own = inner.sessions.iter().any(|s| s.id == run.session && s.from == super::asks::From::Own);
        Ok(inner.placed_all(&run.id, run.for_owner(own)))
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
    pub(super) fn set_price(&self, ai: &AiState, provider: &str, model: &str, rate: Option<Rate>) -> Answer<()> {
        let base_url = match (set_up(ai, provider), rate) {
            (Ok(now), _) => now.base_url,
            (Err(_), None) => String::new(),
            (Err(why), Some(_)) => return Err(Refusal::conflict("model_unavailable", why)),
        };
        let mut inner = self.lock();
        let before = inner.prices.clone();
        // (what it costs for a picture and for its tokens are two prices, and one is entered at a time)
        let same = |p: &Price| p.provider == provider && p.model == model && rate.is_none_or(|r| r.per() == p.rate.per());
        let version = inner.prices.iter().find(|p| same(p)).map_or(0, |p| p.version);
        inner.prices.retain(|p| !same(p));
        if let Some(rate) = rate {
            inner.prices.push(Price { provider: provider.into(), base_url, model: model.into(), rate, version: version + 1, set_ms: now_ms() });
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
    /// of the computers paired with this one. `works` says how each stands for the work that not every model does.
    pub(super) async fn choices(&self, ai: &AiState) -> Vec<Value> {
        let engine = engine_way();
        let has = crate::ai::routes::engine_discovery(ai).await.map(|(_, has)| has);
        let mut choices = vec![oaiys(&engine, |work| has.as_ref().map_err(String::clone).and_then(|has| chosen_for(work, has, "OAIY's")))];
        let stored = ai.providers.lock().unwrap_or_else(|e| e.into_inner()).list();
        let mut theirs: Vec<(Way, Result<(), String>)> = Vec::new();
        for p in stored.into_iter().filter(|p| p.capabilities.is_empty() || p.capabilities.contains(&crate::ai::providers::Capability::Chat)) {
            let pictures = set_up(ai, &p.id).and_then(|p| makes_pictures(&p));
            let destination = Destination::of(&p.base_url);
            theirs.push((Way { provider: p.id, provider_name: p.name, model: p.model.unwrap_or_default(), base_url: p.base_url, destination }, pictures));
        }
        // (a program that is not running is found out here, not by the first question that goes to it)
        let whys = futures_util::future::join_all(theirs.iter().map(|(way, _)| async {
            if let Err(why) = look_up(ai, way, Work::Everyday).await {
                return Some(why);
            }
            match way.destination.is_cloud() || is_there(&way.base_url).await {
                true => None,
                false => Some(format!("nothing answers at its address ({}): is it running?", way.base_url)),
            }
        })).await;
        for ((way, pictures), why) in theirs.into_iter().zip(whys) {
            // (which of its models see or make pictures is for the owner to know: the one it was set up with is for words)
            let makes = match (&why, pictures) {
                (Some(why), _) => stands(Err(why.clone())),
                (None, can) => stands(can.map(|()| String::new())),
            };
            choices.push(json!({
                "provider": way.provider, "name": way.provider_name, "model": way.model, "destination": way.destination, "available": why.is_none(), "why": why,
                "works": { "look": { "model": way.model, "available": why.is_none(), "why": why }, "picture": makes, "edit": makes },
            }));
        }
        for l in lent() {
            choices.push(oaiys(&lent_way(&l), |work| lends(&l, work)));
        }
        choices
    }
}

/// An OAIY's engine as a choice, by the model it `has` for each kind of work.
fn oaiys(way: &Way, has: impl Fn(Work) -> Result<String, String>) -> Value {
    let mut choice = stands(has(Work::Everyday));
    choice["provider"] = json!(way.provider);
    choice["name"] = json!(way.provider_name);
    choice["destination"] = json!(way.destination);
    choice["works"] = json!({ "look": stands(has(Work::Look)), "picture": stands(has(Work::Picture)), "edit": stands(has(Work::Edit)) });
    choice
}

fn stands(model: Result<String, String>) -> Value {
    match model {
        Ok(model) => json!({ "model": Some(model).filter(|m| !m.is_empty()), "available": true, "why": null }),
        Err(why) => json!({ "model": null, "available": false, "why": why }),
    }
}
