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

/// Whether `inner`, what stands between square brackets, is a tag: every word of it is one a tag has ("laughs softly",
/// "sigh 2s", "voice=x"), or it is a sound made somehow ("sighs deeply"). "Happy Paws" and "voice message" are words like
/// any other.
fn is_tag(inner: &str) -> bool {
    static MANNER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^(?:[+-]?x?\d*\.?\d+(?:%|x|ms|s|sec|st|hz)?|seconds?|for|a|moment|very|verylong|short|brief|briefly|quick|long|faint|tiny|small|medium|strong|big|hard|max|full|huge|light|soft|(?:soft|quiet|light|gent|loud|nervous)ly)$").expect("a manner")
    });
    let inner = inner.trim().trim_start_matches('/').trim_start();
    if KNOWN.contains(&bare(inner)) {
        return true;
    }
    let mut words = inner.split(|c: char| c.is_whitespace() || ",;:=".contains(c)).filter(|w| !w.is_empty());
    let first = bare(words.next().unwrap_or(""));
    let sound = EFFECTS.sounds.iter().any(|s| std::iter::once(&s.name).chain(&s.also).any(|n| bare(n) == first));
    KNOWN.contains(&first) && (inner.contains('=') || words.all(|w| KNOWN.contains(&bare(w)) || MANNER.is_match(w) || (sound && w.ends_with("ly"))))
}

/// How much of `text` is the tags it begins with ("[excited] Hi!"). A song is not one of them: its notes are to follow it.
pub fn tags_before(text: &str) -> usize {
    let mut end = 0;
    loop {
        let rest = text[end..].trim_start();
        match rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
            Some((inner, after)) if is_tag(inner) && !bare(inner).starts_with("sing") => end = text.len() - after.len(),
            _ => return end,
        }
    }
}

/// All of them, to show and to tell the Agent: `{sounds: [{name, label, group}], deliveries: [name]}`.
pub fn shown() -> Value {
    json!({ "sounds": EFFECTS.sounds, "deliveries": EFFECTS.deliveries.iter().map(|d| &d.name).collect::<Vec<_>>() })
}

/// `text` for an engine that performs none of them: without their tags, and without the notes of its songs. Other words
/// in brackets, and words where a song was to be, stay as they were.
pub fn without(text: &str) -> Cow<'_, str> {
    static SINGING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\s*\[\s*sing(?:[\s,;]+[a-z]+\s*[=:]\s*[^\s,;\]]+)*\s*\]").expect("a song's start"));
    // (as the service that sings reads them; "A" alone is a word)
    static NOTE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Ga-gR][#b]?-?\d?:?(?:\d*\.?\d+)?(?:=\S*)?$").expect("a note"));
    static PIECE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[^\]]*\]|[^\s\[]+|\s+|\[").expect("a piece"));
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*\[([^\[\]]*)\]").expect("a tag"));
    if !text.contains('[') {
        return Cow::Borrowed(text);
    }
    let mut songs = SINGING.split(text);
    let mut words = songs.next().unwrap_or("").to_string();
    for song in songs {
        let mut singing = true;
        let mut at = 0;
        for piece in PIECE.find_iter(song) {
            let word = piece.as_str().replace(['"', '“', '”', '*', '_', '`', '|'], "");
            if word.starts_with('[') && bare(&word) == "sing" {
                break;
            }
            let digit = word.contains(|c: char| c.is_ascii_digit());
            let note = NOTE.is_match(&word) && (word.contains('=') || (digit && (singing || word.contains(':'))) || (singing && word == "R"));
            // (a tag, a bar "|" or a dash among the notes does not end them)
            let between = !word.contains(char::is_alphanumeric) || word.starts_with('[');
            if singing && !note && !between {
                singing = false;
                words.push(' ');
            }
            if !note && !singing {
                words.push_str(piece.as_str());
            }
            at = piece.end();
        }
        words.push_str(&song[at..]);
    }
    let words = TAG.replace_all(&words, |tag: &regex::Captures<'_>| if is_tag(&tag[1]) { String::new() } else { tag[0].to_string() });
    Cow::Owned(words.trim_start().to_string())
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
            ("[Laughs softly] Oh [sigh 2 seconds] well [pause=300ms] now [voice=x].", "Oh well now."),
            // Words in brackets that only begin like a tag.
            ("Welcome to [Happy Paws], leave a [voice message]. [Sing along]!", "Welcome to [Happy Paws], leave a [voice message]. [Sing along]!"),
            // A song with a tag in it, one that never ends, and one that is only words.
            ("[sing] C4:1=Hap- [laugh] C4:1=py [/sing] What day?", "What day?"),
            ("[sing] C4:1=Hap- R C4=py That was fun. I take B12.", "That was fun. I take B12."),
            ("Oh [sing] C4:1=Hap- | \"C4:1=py;\" - C4:1=day[/sing] There.", "Oh There."),
            ("[sing] C4:1=la [/sing] So plan A: mowing, or plan B: trimming.", "So plan A: mowing, or plan B: trimming."),
            ("[sing] C4:1=la oh dear D4:2=la [/sing] There.", "oh dear There."),
            // Directions as a model writes them.
            ("[sighs deeply] Well. [laughs warmly] Now [pause for a moment] then, [Happy Family].", "Well. Now then, [Happy Family]."),
            ("Well. [sing] A happy day to you! [/sing] Bye.", "Well. A happy day to you! Bye."),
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
