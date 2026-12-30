//! The voices a model that hears and speaks itself can have on calls (MiniCPM-o 5.5: `call::converse`): its own, and seven
//! OAIY has for it, each at five pitches.
//!
//! The model speaks in any voice it is given a short recording of. The recordings here were designed from a written
//! description (Qwen3-TTS VoiceDesign): no real person speaks in them. `NAME.wav` is the recording, which the model hears
//! in its instructions, and `NAME+2.voice` what its voice is made from (`omni/voice/made.rs` in `oaiy-llm-server`). A pitch
//! is a file of its own: the model takes a voice's pitch from what it is made from, and has no setting for it. Beside each
//! is `NAME+2.mp3`, the model itself saying a line so: it is heard at once, with the model loaded or not, and with a call
//! going on.
//!
//! What is chosen is kept in the voices' settings (`speakerVoice`), and goes with each conversation that is begun.

use std::path::Path;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// How far the recording is moved for each pitch, in semitones: lowest first. (What is heard moves by less, a deep voice's
/// least of all: the page has words for them, and no numbers.)
pub const PITCHES: [i64; 5] = [-4, -2, 0, 2, 4];

/// A voice at a pitch: what it is made from (none: it is the model's own, which it has), and how it sounds.
struct Made {
    voice: Option<&'static [u8]>,
    heard: &'static [u8],
}

struct Preset {
    name: &'static str,
    about: &'static str,
    gender: &'static str,
    /// The recording; the model's own is among its files.
    sample: Option<&'static [u8]>,
    /// As [`PITCHES`].
    made: [Made; 5],
}

macro_rules! resource {
    ($($part:literal),+) => {
        include_bytes!(concat!("../../resources/voices/minicpm-o/", $($part),+))
    };
}

macro_rules! made {
    ($file:literal, $pitch:literal) => {
        Made { voice: Some(resource!($file, $pitch, ".voice")), heard: resource!($file, $pitch, ".mp3") }
    };
}

macro_rules! preset {
    ($name:literal, $file:literal, $gender:literal, $about:literal) => {
        Preset {
            name: $name,
            about: $about,
            gender: $gender,
            sample: Some(resource!($file, ".wav")),
            made: [made!($file, "-4"), made!($file, "-2"), made!($file, "+0"), made!($file, "+2"), made!($file, "+4")],
        }
    };
}

/// The first is the model's own voice, which it has until another is chosen.
static PRESETS: [Preset; 8] = [
    Preset {
        name: "Original",
        about: "Its own voice",
        gender: "female",
        sample: None,
        made: [made!("own", "-4"), made!("own", "-2"), Made { voice: None, heard: resource!("own+0.mp3") }, made!("own", "+2"), made!("own", "+4")],
    },
    preset!("Clara", "clara", "female", "Warm"),
    preset!("Ivy", "ivy", "female", "Bright, young"),
    preset!("Ruth", "ruth", "female", "Calm, mature"),
    preset!("Daniel", "daniel", "male", "Friendly"),
    preset!("Marcus", "marcus", "male", "Deep, steady"),
    preset!("Leo", "leo", "male", "Easygoing"),
    preset!("Arthur", "arthur", "male", "Older, gentle"),
];

/// A voice, and how far its pitch is from how it comes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chosen {
    pub name: String,
    #[serde(default)]
    pub pitch: i64,
}

impl Default for Chosen {
    fn default() -> Self {
        Self { name: PRESETS[0].name.into(), pitch: 0 }
    }
}

impl Chosen {
    fn found(&self) -> Option<(&'static Preset, &'static Made)> {
        let preset = PRESETS.iter().find(|p| p.name.eq_ignore_ascii_case(self.name.trim()))?;
        Some((preset, &preset.made[PITCHES.iter().position(|p| *p == self.pitch)?]))
    }

    /// As it is listed; `Err` where there is no such voice, or not at that pitch.
    pub fn listed(self) -> Result<Self, String> {
        match self.found() {
            Some((preset, _)) => Ok(Self { name: preset.name.into(), pitch: self.pitch }),
            None if PRESETS.iter().any(|p| p.name.eq_ignore_ascii_case(self.name.trim())) => Err(format!("a voice's pitch is one of {PITCHES:?} semitones from how it comes")),
            None => Err(format!("no voice called {:?}", self.name)),
        }
    }

    /// The `voice` a conversation in it is begun with (none: the model's own).
    pub fn asked(&self) -> Option<Value> {
        let (preset, made) = self.found()?;
        let text = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let mut voice = json!({"made": text(made.voice?)});
        if let Some(sample) = preset.sample {
            voice["sample"] = json!(text(sample));
        }
        Some(voice)
    }

    /// The model saying a line in it (MP3).
    pub fn heard(&self) -> Option<&'static [u8]> {
        self.found().map(|(_, made)| made.heard)
    }
}

/// Every voice there is, for the page.
pub fn list() -> Value {
    PRESETS.iter().map(|p| json!({"name": p.name, "about": p.about, "gender": p.gender})).collect()
}

/// The voice chosen: the model's own until one is, or where the one that was is no more.
pub fn chosen() -> Chosen {
    super::voices::dir().map(chosen_in).unwrap_or_default()
}

fn chosen_in(dir: &Path) -> Chosen {
    super::voices::setting_in(dir, KEPT).and_then(|kept| serde_json::from_value::<Chosen>(kept).ok()).and_then(|c| c.listed().ok()).unwrap_or_default()
}

/// Choose one, from the next call on. Answers with it as it is listed.
pub fn choose(voice: Chosen) -> Result<Chosen, String> {
    let voice = voice.listed()?;
    super::voices::set_in(super::voices::dir().ok_or("the voices folder is not set up")?, KEPT, json!(voice))?;
    Ok(voice)
}

const KEPT: &str = "speakerVoice";

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str, pitch: i64) -> Chosen {
        Chosen { name: name.into(), pitch }
    }

    #[test]
    fn every_voice_is_whole_at_every_pitch() {
        let mut seen = std::collections::HashSet::new();
        for preset in &PRESETS {
            if let Some(sample) = preset.sample {
                assert_eq!(crate::voice::audio::wav_format(sample), Some((16_000, 1, 16)), "{}", preset.name);
                let seconds = sample.len() as f64 / 32_000.0;
                assert!((1.0..=10.0).contains(&seconds), "{} is {seconds} s: the engine takes 1 to 10", preset.name);
            }
            for (made, pitch) in preset.made.iter().zip(PITCHES) {
                let name = format!("{}{pitch:+}", preset.name);
                assert!(seen.insert(made.heard) && made.heard.len() > 8_000, "{name} is heard");
                let Some(voice) = made.voice else {
                    assert_eq!((preset.name, pitch), ("Original", 0));
                    continue;
                };
                assert!(seen.insert(voice), "{name} is another's file");
                // (what the engine reads: `omni/voice/made.rs`)
                let count = |i: usize| usize::from(u16::from_le_bytes([voice[8 + 2 * i], voice[9 + 2 * i]]));
                let (tokens, mels, speaker) = (count(0), count(1), count(2));
                assert_eq!((&voice[..8], mels, speaker), (&b"OAIYVOX1"[..], 80, 192), "{name}");
                assert!((25..=250).contains(&tokens), "{name} has {tokens} tokens");
                assert_eq!(voice.len(), 16 + 4 * speaker + 2 * tokens + 2 * 2 * tokens * mels, "{name}");
            }
        }
    }

    #[test]
    fn a_conversation_is_begun_in_the_voice_chosen() {
        assert_eq!(Chosen::default().asked(), None, "the model has its own");
        let voice = at("clara", -2).listed().unwrap();
        assert_eq!(voice, at("Clara", -2), "as it is listed");
        let asked = voice.asked().unwrap();
        let bytes = |key: &str| base64::engine::general_purpose::STANDARD.decode(asked[key].as_str().unwrap()).unwrap();
        assert_eq!((&bytes("made")[..8], &bytes("sample")[..4]), (&b"OAIYVOX1"[..], &b"RIFF"[..]));
        // Its own at another pitch: it has the recording itself.
        let asked = at("Original", 2).asked().unwrap();
        assert!(asked["made"].is_string() && asked.get("sample").is_none());
        assert!(at("Nobody", 0).listed().unwrap_err().contains("no voice called"));
        assert!(at("Clara", 1).listed().unwrap_err().contains("semitones"));
        assert_eq!(at("Clara", 1).asked(), None);
    }

    #[test]
    fn what_is_chosen_is_kept_beside_the_other_settings() {
        let dir = std::env::temp_dir().join(format!("oaiy-desktop-speaker-voices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(chosen_in(&dir), Chosen::default());
        super::super::voices::set_in(&dir, "speaker", json!("minicpm-o-5.5")).unwrap();
        super::super::voices::set_in(&dir, KEPT, json!(at("Marcus", 4))).unwrap();
        assert_eq!(chosen_in(&dir), at("Marcus", 4));
        assert_eq!(super::super::voices::setting_in(&dir, "speaker"), Some(json!("minicpm-o-5.5")));
        // One that is no more, or was written wrong by hand, is the model's own.
        for wrong in [json!(at("Nobody", 0)), json!({"name": "Clara", "pitch": 1}), json!("Clara"), json!(null)] {
            super::super::voices::set_in(&dir, KEPT, wrong).unwrap();
            assert_eq!(chosen_in(&dir), Chosen::default());
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
