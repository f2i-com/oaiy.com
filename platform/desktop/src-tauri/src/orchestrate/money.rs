//! Money. Amounts are whole billionths of a US dollar, and prices for tokens whole millionths of a dollar for a million of
//! them (the unit providers publish, times a million): sums are exact, and a rounding is always up.

use serde::{Deserialize, Serialize};

/// One dollar.
pub(super) const DOLLAR: u64 = 1_000_000_000;
/// The most a session may be given, and the highest price that is read as one (dollars; dollars for a million tokens).
pub(super) const MAX_CEILING_USD: f64 = 1_000.0;
pub(super) const MAX_PRICE_USD: f64 = 10_000.0;
/// The most one picture may be said to cost, in dollars.
pub(super) const MAX_PICTURE_USD: f64 = 100.0;

/// `usd` dollars, rounded up; `None` when it is no amount from 0 to `max`.
pub(super) fn from_usd(usd: f64, max: f64) -> Option<u64> {
    (usd.is_finite() && (0.0..=max).contains(&usd)).then(|| (usd * DOLLAR as f64).round() as u64)
}

pub(super) fn to_usd(nano: u64) -> f64 {
    nano as f64 / DOLLAR as f64
}

/// What a model is paid for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Per {
    Token,
    Picture,
}

/// The most a call can come to, or what it did come to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Amount {
    /// Tokens in and out.
    Tokens(u64, u64),
    Pictures(u64),
}

impl Amount {
    pub fn per(self) -> Per {
        match self {
            Amount::Tokens(..) => Per::Token,
            Amount::Pictures(_) => Per::Picture,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum Rate {
    /// Millionths of a dollar for a million tokens, in and out.
    Tokens { input: u64, output: u64 },
    /// Billionths of a dollar for a picture.
    Picture { picture: u64 },
}

impl Rate {
    /// A price in dollars for a million tokens as it is kept, rounded up.
    pub fn tokens(input_usd: f64, output_usd: f64) -> Option<Rate> {
        let kept = |usd: f64| (usd.is_finite() && (0.0..=MAX_PRICE_USD).contains(&usd)).then(|| (usd * 1_000_000.0).ceil() as u64);
        Some(Rate::Tokens { input: kept(input_usd)?, output: kept(output_usd)? })
    }
    pub fn picture(usd: f64) -> Option<Rate> {
        from_usd(usd, MAX_PICTURE_USD).map(|picture| Rate::Picture { picture })
    }
    pub fn per(self) -> Per {
        match self {
            Rate::Tokens { .. } => Per::Token,
            Rate::Picture { .. } => Per::Picture,
        }
    }
}

/// What a model costs, as the owner entered it. One that both answers and makes pictures has a price for each.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Price {
    pub provider: String,
    /// Where that provider was when the price was entered: another one that took its name since has prices of its own.
    #[serde(default)]
    pub base_url: String,
    pub model: String,
    #[serde(flatten)]
    pub rate: Rate,
    /// Counts up each time it is changed: a charge says which one it was worked out with.
    pub version: u32,
    pub set_ms: i64,
}

impl Price {
    pub fn is_free(&self) -> bool {
        matches!(self.rate, Rate::Tokens { input: 0, output: 0 } | Rate::Picture { picture: 0 })
    }
    /// What `amount` costs. (A price is only ever looked up for what it is a price of.)
    pub fn cost(&self, amount: Amount) -> u64 {
        match (self.rate, amount) {
            (Rate::Tokens { input, output }, Amount::Tokens(tokens_in, tokens_out)) => {
                let millionths = tokens_in as u128 * input as u128 + tokens_out as u128 * output as u128;
                u64::try_from(millionths.div_ceil(1_000)).unwrap_or(u64::MAX)
            }
            (Rate::Picture { picture }, Amount::Pictures(count)) => picture.saturating_mul(count),
            _ => u64::MAX,
        }
    }
}

/// The most tokens `messages` can be: no tokenizer makes more tokens than there are bytes of text, and what a provider
/// writes around each message is a few tokens. Three or four times the real count for English, and never under it.
pub(super) fn most_tokens(messages: &[serde_json::Value]) -> u64 {
    let words = |part: &serde_json::Value| part.get("text").and_then(|t| t.as_str()).map_or(0, str::len);
    let text: usize = messages.iter().filter_map(|m| m.get("content")).map(|c| match c {
        serde_json::Value::Array(parts) => parts.iter().map(words).sum(),
        said => said.as_str().map_or(0, str::len),
    }).sum();
    text as u64 + 32 * messages.len() as u64 + 256
}

/// The most tokens a picture of `width` by `height` that a model looks at is taken for. The companies count about one for
/// 400 to 1,000 points, up to a few thousand a picture. (A few older small models count a picture as many more, at a price
/// far lower: what one did use is what is charged.)
pub(super) fn picture_tokens((width, height): (u32, u32)) -> u64 {
    (u64::from(width) * u64::from(height)).div_ceil(256) + 1_500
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
