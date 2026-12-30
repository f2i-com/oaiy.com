//! Which model an agent has: the provider, the model's exact name, and where that provider really is. The owner approved
//! those three together, so a provider that was pointed somewhere else since is no longer the one approved.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Answer, Refusal};
use crate::ai::gateway::{models_told, ChatFailure};
use crate::ai::providers::{AiProvider, Capability, Protocol};
use crate::ai::routes::ENGINE_PROVIDER_ID;
use crate::ai::AiState;

/// How long a provider's list of models is waited for.
const LIST_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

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
    pub fn is_here(&self) -> bool {
        matches!(self, Destination::Engine | Destination::ThisComputer { .. })
    }
}

/// One of a session's agents and the model the owner gave it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Binding {
    pub agent: String,
    pub label: String,
    pub provider: String,
    pub provider_name: String,
    pub model: String,
    pub base_url: String,
    pub destination: Destination,
    /// It is not the model the app named: the owner chose another when approving.
    pub substituted: bool,
}

impl Binding {
    pub fn is_engine(&self) -> bool {
        self.destination == Destination::Engine
    }
}

/// A provider `id` as it can be bound to `model` now, or why it cannot be.
pub(super) async fn look_up(ai: &AiState, id: &str, model: &str) -> Result<AiProvider, String> {
    if id == ENGINE_PROVIDER_ID {
        let (gateway, discovery) = crate::ai::routes::engine_discovery(ai).await?;
        let chosen = crate::ai::routes::chosen_model(&discovery);
        if chosen != model {
            // (one language model is in memory at a time: asking for another would put it out for everyone else)
            return Err(match chosen.is_empty() {
                true => "no language model is chosen in OAIY's Engines".into(),
                false => format!("OAIY's engine has {chosen} chosen, not {model}"),
            });
        }
        let missing = discovery.pointer("/models/llm").and_then(Value::as_array).into_iter().flatten()
            .any(|m| m.get("id").and_then(Value::as_str) == Some(model) && m.get("files_present") == Some(&Value::Bool(false)));
        if missing {
            return Err(format!("the files of {model} are missing"));
        }
        return Ok(crate::ai::routes::engine_provider(gateway, chosen));
    }
    // A managed agent brings tools of its own, does not say what it used, and cannot be stopped.
    if id == crate::ai::CODEX_PROVIDER_ID || crate::ai::codex::LiveCallAlias::from_id(id).is_some() {
        return Err("ChatGPT's connector is an agent with tools of its own and does not say what a call used, so it cannot take part".into());
    }
    let stored = ai.providers.lock().unwrap_or_else(|e| e.into_inner()).get_full(id);
    let provider = stored.filter(|p| p.supports(Capability::Chat)).ok_or_else(|| format!("there is no AI provider {id:?} for text"))?;
    if !provider.enabled {
        return Err(format!("{} is switched off", provider.name));
    }
    if !provider.has_key() && !provider.allow_local {
        return Err(format!("{} has no key", provider.name));
    }
    Ok(provider)
}

/// The provider of `binding` as it is now, when it is still what the owner approved.
pub(super) async fn still_bound(ai: &AiState, binding: &Binding) -> Result<AiProvider, String> {
    let provider = look_up(ai, &binding.provider, &binding.model).await?;
    // (the engine's gateway may come back on another port of this computer's)
    if !binding.is_engine() && provider.base_url != binding.base_url {
        return Err(format!("{} was pointed at another address since this was approved: the app has to ask again", provider.name));
    }
    Ok(provider)
}

/// Whether every one of these can be asked now, looked at before an app is let in and before a run begins, so that it is not
/// left with half of its agents.
pub(super) async fn ready(ai: &AiState, bindings: &[Binding]) -> Answer<()> {
    let mut looked: Vec<(&str, &str)> = Vec::new();
    for binding in bindings {
        let there = match still_bound(ai, binding).await {
            Ok(_) if binding.is_engine() || looked.contains(&(&binding.provider, &binding.model)) => Ok(()),
            Ok(provider) => offers(&provider, &binding.model).await,
            Err(why) => Err(why),
        };
        there.map_err(|why| Refusal::conflict("model_unavailable", format!("{} cannot be asked: {why}", binding.label)))?;
        looked.push((&binding.provider, &binding.model));
    }
    Ok(())
}

/// Whether `provider` answers, and has `model` as far as it says. One that gives no list of its models, or gives it late,
/// is believed to: the first question will show it.
async fn offers(provider: &AiProvider, model: &str) -> Result<(), String> {
    // (no list is asked of these: `models` gives back the one name they were set up with)
    if provider.protocol == Protocol::Anthropic {
        return Ok(());
    }
    let list = match tokio::time::timeout(LIST_WAIT, models_told(provider)).await {
        Ok(Ok(list)) => list,
        Ok(Err(ChatFailure::NotSent(_))) => return Err(format!("{} could not be reached", provider.name)),
        _ => return Ok(()),
    };
    let names: Vec<&str> = list.get("data").and_then(Value::as_array).into_iter().flatten().filter_map(|m| m.get("id")?.as_str()).collect();
    match names.is_empty() || names.iter().any(|name| names_it(name, model)) {
        true => Ok(()),
        false => Err(format!("{} has no model {model} in its list", provider.name)),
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
