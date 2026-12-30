//! What a lightweight voice does besides say words: "[laugh]", "[sigh]", "[whisper] It is a surprise." Written in a line
//! as tags, which its speech service performs (`resources/scripts/voice-effects.mjs`, which also keeps each within
//! limits). Any other engine would read them out, so they are taken from what it is given.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Deserialize, Serialize)]
struct Sound {
    name: String,
    label: String,
    group: String,
    #[serde(skip_serializing)]
    also: Vec<String>,
}

#[derive(Deserialize)]
struct Delivery {
    name: String,
    also: Vec<String>,
}

#[derive(Deserialize)]
struct Effects {
    sounds: Vec<Sound>,
    deliveries: Vec<Delivery>,
}

static EFFECTS: LazyLock<Effects> =
    LazyLock::new(|| serde_json::from_str(include_str!("../../resources/scripts/voice-effects.json")).expect("the voice's effects"));

/// A name without its hyphens ("uh-oh"), as the service compares it.
fn bare(name: &str) -> String {
    name.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

/// What a tag may begin with.
static KNOWN: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let sounds = EFFECTS.sounds.iter().flat_map(|s| std::iter::once(&s.name).chain(&s.also));
    let deliveries = EFFECTS.deliveries.iter().flat_map(|d| std::iter::once(&d.name).chain(&d.also));
    let others = ["reset", "normal", "default", "pause", "break", "wait", "silence", "speed", "rate", "tempo", "pitch", "expr", "expressiveness",
        "laughter", "vibrato", "creak", "breathiness", "roughness", "warmth", "pauses", "sing", "voice"];
    sounds.chain(deliveries).map(|n| bare(n)).chain(others.map(str::to_string)).collect()
});

/// All of them, to show and to tell the Agent: `{sounds: [{name, label, group}], deliveries: [name]}`.
pub fn shown() -> Value {
    json!({ "sounds": EFFECTS.sounds, "deliveries": EFFECTS.deliveries.iter().map(|d| &d.name).collect::<Vec<_>>() })
}

/// `text` for an engine that performs none of them: without their tags, and without its songs. Other words in brackets
/// stay as they were.
pub fn without(text: &str) -> Cow<'_, str> {
    static SONG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\s*\[sing\b[^\]]*\][^\[]*(?:\[/sing\]|$)").expect("a song"));
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*\[\s*/?([A-Za-z][A-Za-z_-]*)([^\]]*)\]").expect("a tag"));
    if !text.contains('[') {
        return Cow::Borrowed(text);
    }
    let text = SONG.replace_all(text, "").into_owned();
    let text = TAG.replace_all(&text, |tag: &regex::Captures<'_>| {
        let (first, whole) = (bare(&tag[1]), bare(&format!("{}{}", &tag[1], &tag[2])));
        if KNOWN.contains(&first) || KNOWN.contains(&whole) { String::new() } else { tag[0].to_string() }
    });
    Cow::Owned(text.trim_start().to_string())
}

/// Whether there is a word in `text`: a line that was only a laugh has none for an engine that does not laugh.
pub fn has_words(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_engine_without_effects_is_given_the_words_alone() {
        for (line, words) in [
            ("That's funny! [laugh] Okay.", "That's funny! Okay."),
            ("[Whisper] It is a surprise.", "It is a surprise."),
            ("[belly laugh] Oh [uh huh], [sigh=2s] yes [/laughing].", "Oh, yes."),
            ("One [pause=300ms] two [speed=1.2] three.", "One two three."),
            ("Ready? [sing bpm=100] C4:1=Hap- C4:1=py [/sing] There.", "Ready? There."),
            ("Room [12] is [the big one].", "Room [12] is [the big one]."),
            ("No tags at all.", "No tags at all."),
        ] {
            assert_eq!(without(line), words, "{line}");
        }
        assert!(!has_words(&without("[laugh]")) && !has_words(&without("[giggle]!")) && has_words(&without("[laugh] Yes")));
    }

    #[test]
    fn what_is_told_of_them_is_their_names() {
        let shown = shown();
        assert_eq!(shown["sounds"][0], json!({"name": "laugh", "label": "Laugh", "group": "laughter"}));
        assert_eq!((shown["sounds"].as_array().unwrap().len(), shown["deliveries"].as_array().unwrap().len()), (53, 25));
        assert_eq!(shown["deliveries"][0], "whisper");
    }
}
