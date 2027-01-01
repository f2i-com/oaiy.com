//! A model a question can go to: the provider, the model's exact name, and where that provider really is. The owner chose
//! those three together, so a provider that was pointed somewhere else since is no longer the one chosen. An OAIY's own
//! engine, this computer's or that of one paired with it (docs/NETWORK.md), is chosen as such, with whichever model it has.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::routing::Work;
use crate::ai::gateway::{chat_told, models_told, ChatFailure, GatewayError, Told};
use crate::ai::pictures::{for_engines, pictures_told, Made, Wanted};
use crate::ai::providers::{AiProvider, Capability, Protocol};
use crate::ai::routes::ENGINE_PROVIDER_ID;
use crate::ai::AiState;
use crate::network::{chat_told_by, lent_models, pictures_told_by, Lent, Network};

/// How a paired computer's engine is named among the providers, before its node id. (No stored provider's id has a colon.)
pub(super) const LENT: &str = "oaiy-network:";
/// How long a provider's list of models is waited for.
const LIST_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
/// How long a program on this computer or its network has to take a connection.
const LOOK_WAIT: std::time::Duration = std::time::Duration::from_millis(800);

/// This computer, as its turns are named.
pub(super) const HERE: &str = "this computer";

/// Where what an agent is told goes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub(crate) enum Destination {
    /// OAIY's own engine: it stays on this computer.
    Engine,
    /// Another program on this computer, which may send it on: OAIY cannot see that.
    ThisComputer { host: String },
    /// A computer on the owner's network.
    Network { host: String },
    /// A company's servers.
    Cloud { host: String },
}

impl Destination {
    /// Where `base_url` is, by its address as it is written: a name is taken for the internet's unless it can only be
    /// this computer's or a home network's.
    pub fn of(base_url: &str) -> Destination {
        let Some(url) = reqwest::Url::parse(base_url).ok() else { return Destination::Cloud { host: base_url.to_string() } };
        let host = url.host_str().unwrap_or("").to_string();
        let shown = url.port().map_or_else(|| host.clone(), |p| format!("{host}:{p}"));
        #[cfg(test)]
        if super::tests::stands_for_the_cloud(url.port()) {
            return Destination::Cloud { host: shown };
        }
        let address = host.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().ok();
        let (own, near) = match address {
            Some(std::net::IpAddr::V4(ip)) => (ip.is_loopback(), ip.is_private()),
            Some(std::net::IpAddr::V6(ip)) => (ip.is_loopback(), (ip.segments()[0] & 0xfe00) == 0xfc00),
            None => (host == "localhost" || host.ends_with(".localhost"), host.ends_with(".local") || !host.contains('.')),
        };
        match (own, near) {
            (true, _) => Destination::ThisComputer { host: shown },
            (_, true) => Destination::Network { host: shown },
            _ => Destination::Cloud { host: shown },
        }
    }
    pub fn is_cloud(&self) -> bool {
        matches!(self, Destination::Cloud { .. })
    }
    /// As an app is told of it: not where that is, only how far away.
    pub fn place(&self) -> &'static str {
        match self {
            Destination::Engine | Destination::ThisComputer { .. } => "local",
            Destination::Network { .. } => "network",
            Destination::Cloud { .. } => "cloud",
        }
    }
    pub fn is_here(&self) -> bool {
        matches!(self, Destination::Engine | Destination::ThisComputer { .. })
    }
}

/// A model OAIY can send a question to: the provider, the model's exact name, and where that provider is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Way {
    pub provider: String,
    pub provider_name: String,
    /// Empty for an OAIY's engine until a question goes there: it is whichever model the engine has then.
    pub model: String,
    pub base_url: String,
    pub destination: Destination,
}

impl Way {
    pub fn is_engine(&self) -> bool {
        self.destination == Destination::Engine
    }
    /// The paired computer whose engine this is, by its node id.
    pub fn lender(&self) -> Option<&str> {
        self.provider.strip_prefix(LENT)
    }
    /// An OAIY's engine, here or on a paired computer: the owner's own, so it costs nothing, and it answers with whichever
    /// model it has.
    pub fn is_oaiy(&self) -> bool {
        self.is_engine() || self.lender().is_some()
    }
    /// What to call it: the model, or the engine whose model is not known yet.
    pub fn name(&self) -> &str {
        if self.model.is_empty() { &self.provider_name } else { &self.model }
    }
}

/// OAIY's own engine, whatever model it has. One language model is in memory at a time, and which is chosen in Engines.
pub(super) fn engine_way() -> Way {
    Way { provider: ENGINE_PROVIDER_ID.into(), provider_name: "OAIY engine".into(), model: String::new(), base_url: String::new(), destination: Destination::Engine }
}

/// The engine of a paired computer.
pub(super) fn lent_way(lent: &Lent) -> Way {
    Way {
        provider: format!("{LENT}{}", lent.node_id), provider_name: lent.name.clone(), model: String::new(), base_url: String::new(),
        destination: Destination::Network { host: lent.name.clone() },
    }
}

/// OAIY Network, where it has been opened.
fn network() -> Option<Network> {
    #[cfg(test)]
    if let Some(net) = super::tests::network() {
        return Some(net);
    }
    crate::network::shared().cloned()
}

/// The engines of the computers paired with this one, as they were last heard of.
pub(super) fn lent() -> Vec<Lent> {
    network().map(|net| lent_models(&net)).unwrap_or_default()
}

/// The paired computer `node_id`, or why there is none.
pub(super) fn lent_by(node_id: &str, name: &str) -> Result<Lent, String> {
    lent().into_iter().find(|l| l.node_id == node_id).ok_or_else(|| format!("{name} is not a computer this one uses any more (Setup, Networking)"))
}

/// Who a question is put to.
pub(super) enum Provider {
    /// OAIY's engine, or one of the owner's AI providers.
    Known(AiProvider),
    /// A paired computer, by its node id.
    Lent(String),
}

impl Provider {
    /// Put a chat to it and wait for the whole answer, for as long as the caller does. `direct`: not through the computer's
    /// proxy.
    pub async fn chat(&self, body: Value, most: u64, direct: bool) -> Result<Told, ChatFailure> {
        match self {
            Provider::Known(provider) => chat_told(provider, body, most, direct, false, true).await,
            Provider::Lent(node) => match network() {
                Some(net) => chat_told_by(&net, node, &body, most).await,
                None => Err(no_network()),
            },
        }
    }

    /// Have it make pictures, and wait for all of them.
    pub async fn pictures(&self, wanted: &Wanted<'_>, direct: bool) -> Result<Made, ChatFailure> {
        match self {
            Provider::Known(provider) => pictures_told(provider, wanted, direct).await,
            Provider::Lent(node) => match network() {
                Some(net) => {
                    let (path, body) = for_engines(wanted);
                    pictures_told_by(&net, node, path, &body).await
                }
                None => Err(no_network()),
            },
        }
    }
}

fn no_network() -> ChatFailure {
    ChatFailure::NotSent(GatewayError::Upstream("OAIY Network is not on".into()))
}

fn yes() -> bool {
    true
}

/// One of a session's agents, and what decides which model it is given (`routing`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Binding {
    pub agent: String,
    pub label: String,
    #[serde(default)]
    pub work: super::routing::Work,
    /// Its app asked that it stays on this computer. (A record that does not say so is an older one, whose app may have.)
    #[serde(default = "yes")]
    pub local: bool,
    /// The one model the owner gave it; without, it goes by OAIY's order for its kind of work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned: Option<Way>,
}

/// The provider `id` as it was set up, whether or not it can be asked now; or why it never can be.
pub(super) fn set_up(ai: &AiState, id: &str) -> Result<AiProvider, String> {
    // A managed agent brings tools of its own, does not say what it used, and cannot be stopped.
    if id == crate::ai::CODEX_PROVIDER_ID || crate::ai::codex::LiveCallAlias::from_id(id).is_some() {
        return Err("ChatGPT's connector is an agent with tools of its own and does not say what a call used, so it cannot take part".into());
    }
    let stored = ai.providers.lock().unwrap_or_else(|e| e.into_inner()).get_full(id);
    stored.filter(|p| p.supports(Capability::Chat)).ok_or_else(|| format!("there is no AI provider {id:?} for text"))
}

/// The model an OAIY's engines have chosen for `work`, by what they say they have (`has`, their discovery document), or why
/// there is none. `whose` is what they are called.
pub(super) fn chosen_for(work: Work, has: &Value, whose: &str) -> Result<String, String> {
    let (kind, default, what) = match work {
        Work::Picture => ("image", "image", "picture model"),
        Work::Edit => ("image", "image_edit", "model that changes pictures"),
        _ => ("llm", "llm", "language model"),
    };
    // (only ever the one that was chosen: which other one an app may have is for the owner to say)
    let chosen = match kind {
        "llm" => crate::ai::routes::chosen_model(has),
        _ => has.pointer(&format!("/defaults/{default}")).and_then(Value::as_str).unwrap_or("").to_string(),
    };
    if chosen.is_empty() {
        return Err(format!("no {what} is chosen in {whose} Engines"));
    }
    let model = has.pointer(&format!("/models/{kind}")).and_then(Value::as_array).into_iter().flatten().find(|m| m.get("id").and_then(Value::as_str) == Some(chosen.as_str()));
    let says = |what: &str| model.and_then(|m| m.get(what)).and_then(Value::as_bool);
    if says("files_present") == Some(false) {
        let gone = model.and_then(|m| m.get("missing_files")).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
        let gone = if gone.is_empty() { String::new() } else { format!(" ({gone})") };
        return Err(format!("a file of {chosen} is missing{gone}: say where it is in {whose} Engines, download it again, or choose another model there"));
    }
    if work == Work::Look && says("vision") == Some(false) {
        return Err(format!("{chosen} cannot look at pictures"));
    }
    Ok(chosen)
}

/// The model that may answer for `model`, as the engines themselves say (`has`): the one their owner chose for when the eGPU's
/// card does not answer. No other is taken for it.
pub(super) fn stand_in(has: &Value, model: &str) -> Option<String> {
    let models = has.pointer("/models/llm").and_then(Value::as_array)?;
    models.iter().find(|m| m["id"] == model)?["stands_in"].as_str().map(str::to_string)
}

/// The model a paired computer has for `work`, or why it cannot be asked.
pub(super) fn lends(lent: &Lent, work: Work) -> Result<String, String> {
    lent.off.clone().map_or_else(|| chosen_for(work, &lent.has, &format!("{}'s", lent.name)), Err)
}

/// The provider of `way`, the model to ask it for now for `work` and the one that may answer in its place ([`stand_in`]); or why
/// it cannot be asked.
pub(super) async fn look_up(ai: &AiState, way: &Way, work: Work) -> Result<(Provider, String, Option<String>), String> {
    if let Some(node) = way.lender() {
        let lent = lent_by(node, &way.provider_name)?;
        let model = lends(&lent, work)?;
        let stands_in = stand_in(&lent.has, &model);
        return Ok((Provider::Lent(lent.node_id), model, stands_in));
    }
    if way.is_engine() {
        let (gateway, discovery) = crate::ai::routes::engine_discovery(ai).await?;
        let chosen = chosen_for(work, &discovery, "OAIY's")?;
        let stands_in = stand_in(&discovery, &chosen);
        return Ok((Provider::Known(crate::ai::routes::engine_provider(gateway, chosen.clone())), chosen, stands_in));
    }
    let provider = set_up(ai, &way.provider)?;
    if work.is_pictures() {
        makes_pictures(&provider)?;
    }
    if !provider.enabled {
        return Err(format!("{} is switched off", provider.name));
    }
    if !provider.has_key() && !provider.allow_local {
        return Err(format!("{} has no key", provider.name));
    }
    // (where a question goes is part of what the owner chose)
    if provider.base_url != way.base_url {
        return Err(format!("{} was pointed at another address since it was put here: its owner chooses it again", provider.name));
    }
    Ok((Provider::Known(provider), way.model.clone(), None))
}

/// Whether `provider` has a way to be asked for pictures at all.
pub(super) fn makes_pictures(provider: &AiProvider) -> Result<(), String> {
    match provider.protocol {
        Protocol::OpenAi => Ok(()),
        Protocol::Anthropic => Err(format!("{} makes no pictures", provider.name)),
    }
}

/// Whether `way` can be asked now for `work`, as far as can be told without asking it anything.
pub(super) async fn offered(ai: &AiState, way: &Way, work: Work) -> Result<(), String> {
    match look_up(ai, way, work).await? {
        // (a company's list of models often leaves out those that make pictures: only whether it answers is looked at)
        (Provider::Known(provider), ..) if !way.is_engine() && work.is_pictures() => match tokio::time::timeout(LIST_WAIT, models_told(&provider)).await {
            Ok(Err(ChatFailure::NotSent(_))) => Err(format!("{} could not be reached", provider.name)),
            _ => Ok(()),
        },
        (Provider::Known(provider), model, _) if !way.is_engine() => offers(&provider, &model).await,
        _ => Ok(()),
    }
}

/// Whether `provider` answers, and has `model` as far as it says. One that gives no list of its models, or gives it late,
/// is believed to: the first question will show it.
async fn offers(provider: &AiProvider, model: &str) -> Result<(), String> {
    let list = match tokio::time::timeout(LIST_WAIT, models_told(provider)).await {
        Ok(Ok(list)) => list,
        Ok(Err(ChatFailure::NotSent(_))) => return Err(format!("{} could not be reached", provider.name)),
        _ => return Ok(()),
    };
    let names: Vec<&str> = list.get("data").and_then(Value::as_array).into_iter().flatten().filter_map(|m| m.get("id")?.as_str()).collect();
    // (a server that only speaks Anthropic's protocol may have no list: `models_told` then has the one name it was set up with)
    match names.is_empty() || provider.protocol == Protocol::Anthropic || names.iter().any(|name| names_it(name, model)) {
        true => Ok(()),
        false => Err(format!("{} has no model {model} in its list", provider.name)),
    }
}

/// Whether a program listens at `base_url`, on this computer or its network. Nothing is asked of it.
pub(super) async fn is_there(base_url: &str) -> bool {
    let Some((host, port)) = reqwest::Url::parse(base_url).ok().and_then(|u| Some((u.host_str()?.trim_matches(['[', ']']).to_string(), u.port_or_known_default()?))) else { return true };
    // (every address of a name at once: `localhost` is ::1 first, which Windows takes two seconds to find nobody at)
    let look = async {
        let all: Vec<_> = tokio::net::lookup_host((host, port)).await.ok()?.map(|at| Box::pin(tokio::net::TcpStream::connect(at))).collect();
        match all.is_empty() {
            true => None,
            false => futures_util::future::select_ok(all).await.ok(),
        }
    };
    matches!(tokio::time::timeout(LOOK_WAIT, look).await, Ok(Some(_)))
}

/// Which computer of the owner's network runs what is at `base_url`, as its turns are named: this one, a paired one, or
/// another by its address. One computer's models share its memory, whichever program runs them.
pub(super) fn computer_at(base_url: &str) -> String {
    let host = reqwest::Url::parse(base_url).ok().and_then(|u| Some(u.host_str()?.trim_matches(['[', ']']).to_string())).unwrap_or_else(|| base_url.to_string());
    let Ok(ip) = host.parse::<std::net::IpAddr>() else { return host };
    let paired = network().and_then(|net| crate::network::worker_at(&net, ip));
    match paired {
        Some(node) => format!("{LENT}{node}"),
        None if crate::network::is_own(ip) => HERE.into(),
        None => host,
    }
}

/// Whether `listed` stands for `model`, however the provider writes it: with who made it in front, with a date or a tag,
/// or without the variant that was asked for (`:free`).
fn names_it(listed: &str, model: &str) -> bool {
    let last = |name: &str| name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    let (listed, model) = (last(listed), last(model));
    is_same_model(&listed, &model) || is_same_model(&model, &listed) || model.strip_prefix(&listed).is_some_and(|rest| rest.starts_with(':'))
}

/// Whether a provider that was asked for `asked` and says `answered` ran that model: the same name, or the dated release
/// or tag of it that a provider's short name stands for (`some-model` answered as `some-model-2026-08-01`).
pub(super) fn is_same_model(asked: &str, answered: &str) -> bool {
    if asked == answered {
        return true;
    }
    let Some(rest) = answered.strip_prefix(asked) else { return false };
    if rest == ":latest" {
        return true;
    }
    let Some(date) = rest.strip_prefix(['-', '@']) else { return false };
    let parts: Vec<usize> = date.split('-').map(str::len).collect();
    matches!(parts[..], [8] | [4, 2, 2]) && date.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}
