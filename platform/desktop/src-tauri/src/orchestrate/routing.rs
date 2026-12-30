//! Which model a question goes to. The app never says: it names its agents, what kind of work each does, and which of them
//! must stay on this computer. OAIY has an order of models for each kind of work, kept by its owner, and sends a question
//! to the first in it that can take it: one that is switched off, cannot be reached, is taken by a call, or costs more than
//! is left is passed over. The owner may change the order at any time, and may fix one agent of an app to one model.
//! While the first is answering another question, the next of the owner's own computers that is free takes this one, unless
//! they said to wait: two agents asked at once are answered by two computers.
//!
//! An order never reaches past what an app was approved for: a company's model is passed over for an app that was not let
//! out of this house, and anything that is not on this computer for an agent that must stay on it.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::binding::{engine_way, lent_by, lent_way, look_up, makes_pictures, set_up, Binding, Destination, Way};
use super::money::{Amount, Per, Price};
use super::{now_ms, Answer, Core, Inner, Refusal, Session};
use crate::ai::routes::ENGINE_PROVIDER_ID;
use crate::ai::AiState;

/// The most models in one order.
const MAX_WAYS: usize = 8;

/// The kind of work an agent does, as its app says it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum Work {
    #[default]
    Everyday,
    /// Many small decisions, where a fast answer matters more than a clever one.
    Quick,
    /// Few decisions that are hard to get right.
    Careful,
    /// Questions about pictures. One that comes with a picture is this, whatever its agent does otherwise.
    Look,
    /// Making pictures from words.
    Picture,
    /// Making pictures out of others.
    Edit,
}

const ALL: [Work; 6] = [Work::Everyday, Work::Quick, Work::Careful, Work::Look, Work::Picture, Work::Edit];

impl Work {
    /// Whether what comes of it is pictures, and not an answer.
    pub fn is_pictures(self) -> bool {
        matches!(self, Work::Picture | Work::Edit)
    }
    /// What its models are paid for.
    pub fn per(self) -> Per {
        if self.is_pictures() { Per::Picture } else { Per::Token }
    }
    /// The work whose order it goes by when it has none of its own.
    fn follows(self) -> Option<Work> {
        match self {
            Work::Everyday | Work::Picture => None,
            Work::Edit => Some(Work::Picture),
            _ => Some(Work::Everyday),
        }
    }
}

/// The models for one kind of work, the first choice first.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Order {
    work: Work,
    ways: Vec<Way>,
    /// Whether a question waits for its first choice while another of these computers is free.
    #[serde(default)]
    waits: bool,
}

/// A model, as the owner's page names it. An OAIY's engine answers with whichever it has: its name is not looked at.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Given {
    provider: String,
    #[serde(default)]
    model: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct OrderBody {
    work: Work,
    /// None: everyday work goes to the engine again, and the others go the way everyday work does.
    models: Vec<Given>,
    #[serde(default)]
    waits: bool,
}

/// How an app's agents are routed: the ones fixed to a model of their own, and whether a company's may be asked at all.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Routing {
    #[serde(default)]
    pub agents: HashMap<String, Given>,
    #[serde(default)]
    pub cloud: bool,
}

fn missing_price(model: &str) -> Refusal {
    Refusal::conflict("price_missing", format!("say what {model} costs first (or that it costs nothing)"))
}

impl Inner {
    /// The order for `work`: its own, else that of the work it follows, else the engine alone.
    fn order(&self, work: Work) -> Order {
        let own = |work| self.routes.iter().find(|o| o.work == work && !o.ways.is_empty()).cloned();
        own(work).or_else(|| own(work.follows()?)).unwrap_or_else(|| Order { work, ways: vec![engine_way()], waits: false })
    }

    /// The order a question of `agent`'s goes by, being `work`: one that comes with a picture goes by its own order, and
    /// without one by its agent's.
    fn order_of(&self, agent: &Binding, work: Work) -> Order {
        let own = self.routes.iter().any(|o| o.work == work && !o.ways.is_empty());
        self.order(if work == Work::Look && !own { agent.work } else { work })
    }

    /// Which of `ways` a question to `agent` may be shared out among: where the first is on one of the owner's computers, all
    /// that are and cost nothing. A company's model is not asked to save a wait.
    pub(super) fn shared(&self, agent: &Binding, work: Work, ways: &[&Way]) -> Vec<usize> {
        let costs_nothing = |w: &Way| w.is_oaiy() || self.price(&w.provider, &w.base_url, &w.model, work.per()).is_some_and(Price::is_free);
        let own = |w: &Way| !w.destination.is_cloud() && costs_nothing(w);
        match agent.pinned.is_none() && ways.first().is_some_and(|w| own(w)) && !self.order_of(agent, work).waits {
            true => (0..ways.len()).filter(|&i| own(ways[i])).collect(),
            false => vec![0],
        }
    }

    /// The models a question to `agent` may go to, the first choice first, for the kind of `work` the question is. `cloud` is
    /// whether its app may be sent out to a company. One the owner fixed the agent to is their word on that agent.
    pub(super) fn ways(&self, cloud: bool, agent: &Binding, work: Work) -> Vec<Way> {
        match &agent.pinned {
            Some(way) => vec![way.clone()],
            None => self.order_of(agent, work).ways.into_iter().filter(|w| match agent.local {
                true => w.destination.is_here(),
                false => cloud || !w.destination.is_cloud(),
            }).collect(),
        }
    }

    /// What `way` would hold of the money for a question that comes to `most` in `run`, or why it cannot be asked: its price
    /// is not known, or there is not that much left. What the question holds already is counted as left.
    pub(super) fn room_for(&self, way: &Way, session: &Session, run: &str, request: &str, most: Amount) -> Answer<(Option<Price>, u64)> {
        // (an OAIY's engine is the owner's own; anything else has a price they entered, if only "nothing")
        if way.is_oaiy() {
            return Ok((None, 0));
        }
        let price = self.price(&way.provider, &way.base_url, &way.model, most.per()).ok_or_else(|| missing_price(&way.model))?;
        if price.is_free() {
            return Ok((None, 0));
        }
        let most = price.cost(most);
        self.runs.get(run).ok_or_else(|| Refusal::missing("run"))?.has_room(most, request, (session.ceiling, self.spent_by(&session.id).total()))?;
        Ok((Some(price.clone()), most))
    }

    pub(super) fn orders(&self) -> Vec<Value> {
        ALL.iter().map(|&work| {
            let order = self.order(work);
            json!({ "work": work, "own": self.routes.iter().any(|o| o.work == work && !o.ways.is_empty()), "models": order.ways, "waits": order.waits })
        }).collect()
    }
}

impl Core {
    /// The owner's order of models for one kind of work. Every app that is let in goes by it from its next question on.
    pub(super) fn set_order(&self, ai: &AiState, body: OrderBody) -> Answer<()> {
        if body.models.len() > MAX_WAYS {
            return Err(Refusal::invalid(format!("an order holds at most {MAX_WAYS} models")));
        }
        let mut ways: Vec<Way> = Vec::new();
        for given in &body.models {
            // (one that is switched off for now keeps its place)
            let way = self.way(ai, given, body.work)?;
            if ways.iter().any(|w| w.provider == way.provider && w.model == way.model) {
                return Err(Refusal::invalid(format!("{} is there twice", way.name())));
            }
            ways.push(way);
        }
        let mut inner = self.lock();
        let before = inner.routes.clone();
        inner.routes.retain(|o| o.work != body.work);
        inner.routes.push(Order { work: body.work, ways, waits: body.waits });
        self.save(super::ROUTES_FILE, &inner.routes).map_err(|e| {
            inner.routes = before;
            Refusal::not_kept(e)
        })
    }

    /// The model `given` names for `work`, where it is now. It has a price, unless it is an OAIY's own.
    fn way(&self, ai: &AiState, given: &Given, work: Work) -> Answer<Way> {
        if given.provider == ENGINE_PROVIDER_ID {
            return Ok(engine_way());
        }
        if let Some(node) = given.provider.strip_prefix(super::binding::LENT) {
            return lent_by(node, "that computer").map(|l| lent_way(&l)).map_err(|why| Refusal::conflict("model_unavailable", why));
        }
        let provider = set_up(ai, &given.provider).and_then(|p| if work.is_pictures() { makes_pictures(&p).map(|()| p) } else { Ok(p) }).map_err(|why| Refusal::conflict("model_unavailable", why))?;
        if given.model.trim().is_empty() || given.model.len() > 256 {
            return Err(Refusal::invalid(format!("say which model of {}", provider.name)));
        }
        if self.lock().price(&given.provider, &provider.base_url, &given.model, work.per()).is_none() {
            return Err(missing_price(&given.model));
        }
        let destination = Destination::of(&provider.base_url);
        Ok(Way { provider: provider.id, provider_name: provider.name, model: given.model.clone(), base_url: provider.base_url, destination })
    }

    /// `agents` as the owner routes them for an app that is to be let in: each has a model that can be asked now.
    pub(super) async fn routed(&self, ai: &AiState, agents: Vec<Binding>, routing: &Routing) -> Answer<Vec<Binding>> {
        known(&agents, routing)?;
        let agents = self.fixed(ai, agents, routing).await?;
        self.ready(ai, routing.cloud, &agents, None).await?;
        Ok(agents)
    }

    /// `agents` with the models the owner fixed some of them to. One that an agent did not have has to be there now; one it
    /// had is left to it, so that a model that is off for now does not stand in the way of another change.
    async fn fixed(&self, ai: &AiState, mut agents: Vec<Binding>, routing: &Routing) -> Answer<Vec<Binding>> {
        for agent in &mut agents {
            let had = agent.pinned.take();
            let Some(given) = routing.agents.get(&agent.agent) else { continue };
            let had = had.filter(|w| w.provider == given.provider && (w.is_oaiy() || w.model == given.model));
            let way = match (self.way(ai, given, agent.work), had) {
                (Ok(way), Some(had)) if way == had => had,
                (Err(_), Some(had)) => had,
                (way, _) => {
                    let way = way?;
                    if agent.local && !way.destination.is_here() {
                        return Err(Refusal::conflict("not_local", format!("{} was asked for on this computer only, and {} is not on it", agent.label, way.provider_name)));
                    }
                    look_up(ai, &way, agent.work).await.map_err(|why| Refusal::conflict("model_unavailable", format!("{} cannot have {}: {why}", agent.label, way.name())))?;
                    way
                }
            };
            agent.pinned = Some(way);
        }
        Ok(agents)
    }

    /// Whether each of these agents has a model that can be asked now, looked at before an app is let in and before a run
    /// begins, so that an app is not left with half of its agents. It is for the work each does, or for `as_work`.
    pub(super) async fn ready(&self, ai: &AiState, cloud: bool, agents: &[Binding], as_work: Option<Work>) -> Answer<()> {
        let mut there: Vec<(Way, Work, Result<(), String>)> = Vec::new();
        for agent in agents {
            let work = as_work.unwrap_or(agent.work);
            let ways = self.lock().ways(cloud, agent, work);
            if ways.is_empty() {
                let bound = if agent.local { "on this computer" } else { "without going to a company" };
                return Err(Refusal::conflict("model_unavailable", format!("OAIY has no model for {} {bound}: its owner sets the order on Connections, Orchestration", agent.label)));
            }
            let mut whys = Vec::new();
            for way in &ways {
                let known = there.iter().find(|(w, for_work, _)| w == way && *for_work == work).map(|(_, _, said)| said.clone());
                let said = match known {
                    Some(said) => said,
                    None => {
                        let said = super::binding::offered(ai, way, work).await;
                        there.push((way.clone(), work, said.clone()));
                        said
                    }
                };
                match said {
                    Ok(()) => break,
                    Err(why) => whys.push(why),
                }
            }
            if whys.len() == ways.len() {
                return Err(Refusal::conflict("model_unavailable", format!("{} cannot be asked: {}", agent.label, whys.join("; "))));
            }
        }
        Ok(())
    }

    /// Route the agents of an app that is let in another way, from its next question on. What the owner takes away counts at
    /// once, whatever comes of the rest: no model has to be looked for to stop using one.
    pub(super) async fn reroute(&self, ai: &AiState, id: &str, routing: Routing) -> Answer<()> {
        let agents = self.lock().sessions.iter().find(|s| s.id == id && s.live(now_ms())).map(|s| s.agents.clone()).ok_or_else(|| Refusal::missing("app that is let in"))?;
        known(&agents, &routing)?;
        let left = self.route_session(id, None, |session| {
            session.cloud &= routing.cloud;
            session.agents.iter_mut().filter(|a| !routing.agents.contains_key(&a.agent)).for_each(|a| a.pinned = None);
        })?;
        let agents = self.fixed(ai, left.1.clone(), &routing).await?;
        // (looked for meanwhile, it may have been routed yet another way: that is the owner's later word)
        self.route_session(id, Some(&left), |session| (session.cloud, session.agents) = (routing.cloud, agents.clone())).map(|_| ())
    }

    /// Change how a session that is let in is routed, where it still is as `was`, and say how it is now.
    fn route_session(&self, id: &str, was: Option<&(bool, Vec<Binding>)>, change: impl FnOnce(&mut Session)) -> Answer<(bool, Vec<Binding>)> {
        let mut inner = self.lock();
        let at = inner.sessions.iter().position(|s| s.id == id && s.live(now_ms())).ok_or_else(|| Refusal::missing("app that is let in"))?;
        let before = inner.sessions[at].clone();
        if was.is_some_and(|(cloud, agents)| *cloud != before.cloud || *agents != before.agents) {
            return Err(Refusal::conflict("routed_meanwhile", "this app was routed another way in the meantime: look at it again"));
        }
        change(&mut inner.sessions[at]);
        let now = (inner.sessions[at].cloud, inner.sessions[at].agents.clone());
        if now.0 == before.cloud && now.1 == before.agents {
            return Ok(now);
        }
        self.save(super::SESSIONS_FILE, &inner.sessions).map_err(|e| {
            inner.sessions[at] = before;
            Refusal::not_kept(e)
        })?;
        Ok(now)
    }
}

/// Every agent `routing` names is one of `agents`.
fn known(agents: &[Binding], routing: &Routing) -> Answer<()> {
    match routing.agents.keys().find(|id| !agents.iter().any(|a| a.agent == **id)) {
        Some(unknown) => Err(Refusal::invalid(format!("the app has no agent {unknown:?}"))),
        None => Ok(()),
    }
}

/// An agent as the owner sees it: how it is routed, and the model that answered it last.
pub(super) fn shown_to_owner(agent: &Binding, last: Option<Value>) -> Value {
    json!({ "id": agent.agent, "label": agent.label, "work": agent.work, "local": agent.local, "pinned": agent.pinned, "last": last })
}
