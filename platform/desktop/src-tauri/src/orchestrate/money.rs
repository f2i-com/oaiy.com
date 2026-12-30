//! Money. Amounts are whole billionths of a US dollar, and prices whole millionths of a dollar for a million tokens (the
//! unit providers publish, times a million): sums are exact, and a rounding is always up.

use serde::{Deserialize, Serialize};

/// One dollar.
pub(super) const DOLLAR: u64 = 1_000_000_000;
/// The most a session may be given, and the highest price that is read as one (dollars; dollars for a million tokens).
pub(super) const MAX_CEILING_USD: f64 = 1_000.0;
pub(super) const MAX_PRICE_USD: f64 = 10_000.0;

/// `usd` dollars, rounded up; `None` when it is no amount from 0 to `max`.
pub(super) fn from_usd(usd: f64, max: f64) -> Option<u64> {
    (usd.is_finite() && (0.0..=max).contains(&usd)).then(|| (usd * DOLLAR as f64).round() as u64)
}

pub(super) fn to_usd(nano: u64) -> f64 {
    nano as f64 / DOLLAR as f64
}

/// What a model costs, as the owner entered it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Price {
    pub provider: String,
    /// Where that provider was when the price was entered: another one that took its name since has prices of its own.
    #[serde(default)]
    pub base_url: String,
    pub model: String,
    /// Millionths of a dollar for a million tokens, in and out.
    pub input: u64,
    pub output: u64,
    /// Counts up each time it is changed: a charge says which one it was worked out with.
    pub version: u32,
    pub set_ms: i64,
}

impl Price {
    /// A price in dollars for a million tokens as it is kept, rounded up.
    pub fn per_million(usd: f64) -> Option<u64> {
        (usd.is_finite() && (0.0..=MAX_PRICE_USD).contains(&usd)).then(|| (usd * 1_000_000.0).ceil() as u64)
    }
    pub fn is_free(&self) -> bool {
        self.input == 0 && self.output == 0
    }
    /// What `input` and `output` tokens cost.
    pub fn cost(&self, input: u64, output: u64) -> u64 {
        let millionths = input as u128 * self.input as u128 + output as u128 * self.output as u128;
        u64::try_from(millionths.div_ceil(1_000)).unwrap_or(u64::MAX)
    }
}

/// The most tokens `messages` can be: no tokenizer makes more tokens than there are bytes of text, and what a provider
/// writes around each message is a few tokens. Three or four times the real count for English, and never under it.
pub(super) fn most_tokens(messages: &[serde_json::Value]) -> u64 {
    let text: usize = messages.iter().filter_map(|m| m.get("content").and_then(|c| c.as_str())).map(str::len).sum();
    text as u64 + 32 * messages.len() as u64 + 256
}

/// What was spent, and what is held for calls whose cost is not known: under way, or never confirmed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Spent {
    pub charged: u64,
    pub held: u64,
}

impl Spent {
    pub fn and(self, other: Spent) -> Spent {
        Spent { charged: self.charged.saturating_add(other.charged), held: self.held.saturating_add(other.held) }
    }
    pub fn total(self) -> u64 {
        self.charged.saturating_add(self.held)
    }
}
