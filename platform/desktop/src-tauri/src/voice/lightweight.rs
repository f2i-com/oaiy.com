//! The voices of the lightweight speech engines: tts.computer's, whose settings OAIY ships (the speech service reads the
//! same file), each as it comes or changed by the person (its pitch, its speed and so on), and the ones they keep under
//! names of their own.
//!
//! What is chosen and kept is in `<data>/voices/lightweight.json`, beside the clips Standard speaks from: choosing a
//! voice here leaves the clip chosen for Standard as it is. A line goes to the speech service with a voice's name and the
//! settings that were changed (`voice`, `voice_settings`), so a paired computer's service speaks in it as this one's does.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

const FILE: &str = "lightweight.json";
/// The most voices kept under names of one's own, and the longest such a name.
const MAX_OWN: usize = 24;
const MAX_NAME: usize = 40;
/// The lowest pitch the engine can be set to. (Not what is heard: its neural male voice speaks some 1.4 times higher than
/// it is set to, so a pitch is shown as a change, in semitones, and never in Hz.)
const LOWEST_HZ: f64 = 60.0;
/// The most expression it speaks with.
const MOST_EXPRESSIVE: f64 = 3.0;

/// One of tts.computer's voices.
#[derive(Deserialize)]
struct Preset {
    name: String,
    about: String,
    gender: String,
    settings: Settings,
}

/// The settings of a preset that can be changed (it has others, which the speech service reads).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Settings {
    pitch_hz: f64,
    tract_length_cm: f64,
    speed: f64,
    expressiveness: f64,
    pauses: f64,
    neural_weight: f64,
}

/// The first is the voice spoken in until another is chosen.
static PRESETS: LazyLock<Vec<Preset>> =
    LazyLock::new(|| serde_json::from_str(include_str!("../../resources/scripts/voice-presets.json")).expect("OAIY's own voices"));

/// What can be changed of a voice, with its least, its most and the step of its slider. 0 is the voice as it comes. Pitch
/// is in semitones, brightness in decibels, the others in percent. Every one of them is heard in the neural voice (most of
/// the engine's other settings are not), and speech is understood as well at either end.
const CHANGES: [(&str, f64, f64, f64); 7] = [
    ("pitch", -6.0, 6.0, 0.5),
    ("speed", -25.0, 50.0, 5.0),
    ("expression", -80.0, 80.0, 10.0),
    ("size", -10.0, 10.0, 1.0),
    ("fullness", -100.0, 100.0, 10.0),
    ("brightness", -9.0, 9.0, 1.0),
    ("pauses", -50.0, 100.0, 10.0),
];

pub type Changes = BTreeMap<String, f64>;

/// A voice as it was changed: one of the presets, under its own name, or one kept under a name of one's own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Kept {
    name: String,
    base: String,
    #[serde(default)]
    changes: Changes,
}

/// Who hears callers in lightweight speech: TinyASR (with stt.computer for the short words it misses), or stt.computer
/// alone, whose recogniser runs on WebGPU too. Where TinyASR is not installed, stt.computer hears whatever is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Hears {
    #[default]
    TinyAsr,
    Stt,
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Store {
    chosen: String,
    kept: Vec<Kept>,
    hears: Hears,
}

/// A voice as a line is spoken in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    pub name: String,
    base: &'static str,
    settings: Map<String, Value>,
}

impl Spoken {
    /// Ask for this voice in a request to the speech service.
    pub fn ask_for(&self, body: &mut Value) {
        body["voice"] = json!(self.base);
        if !self.settings.is_empty() {
            body["voice_settings"] = Value::Object(self.settings.clone());
        }
    }
}

fn same(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

fn preset(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| same(&p.name, name))
}

/// The voice an engine speaks in that knows no other (an older OAIY's, on a paired computer).
pub fn first() -> &'static str {
    &PRESETS[0].name
}

/// How far down `base` goes, in semitones: to the slider's end, or to its last step above the engine's lowest pitch.
fn lowest_pitch(base: &Preset) -> f64 {
    let (_, least, _, step) = CHANGES[0];
    least.max((12.0 * (LOWEST_HZ / base.settings.pitch_hz).log2() / step).ceil() * step)
}

/// `changes` as they are kept: what can be changed, within its limits, and nothing that changes nothing.
fn clean(base: &Preset, changes: &Changes) -> Changes {
    CHANGES
        .iter()
        .filter_map(|(key, least, most, _)| {
            let least = if *key == "pitch" { lowest_pitch(base) } else { *least };
            let by = changes.get(*key).filter(|v| v.is_finite())?.clamp(least, *most);
            let by = (by * 100.0).round() / 100.0;
            (by != 0.0).then(|| (key.to_string(), by))
        })
        .collect()
}

fn spoken(name: &str, base: &'static Preset, changes: &Changes) -> Spoken {
    let s = &base.settings;
    let more = |of: f64, percent: f64| of * (1.0 + percent / 100.0);
    let settings = clean(base, changes)
        .into_iter()
        .map(|(key, by)| {
            let (setting, value) = match key.as_str() {
                "pitch" => ("pitchHz", s.pitch_hz * (by / 12.0).exp2()),
                "speed" => ("speed", more(s.speed, by)),
                "expression" => ("expressiveness", more(s.expressiveness, by).min(MOST_EXPRESSIVE)),
                "size" => ("tractLengthCm", more(s.tract_length_cm, by)),
                "brightness" => ("brightness", by),
                "pauses" => ("pauses", more(s.pauses, by)),
                // (from where the voice is to the engine's own end, -1 or 1: the whole slider is heard)
                _ => ("neuralWeight", s.neural_weight + by / 100.0 * (1.0 - by.signum() * s.neural_weight)),
            };
            (setting.to_string(), json!((value * 1000.0).round() / 1000.0))
        })
        .collect();
    Spoken { name: name.to_string(), base: &base.name, settings }
}

impl Store {
    /// (a file that cannot be read, or was edited into something else, is as none: the first voice speaks)
    fn read(dir: &Path) -> Self {
        std::fs::read(dir.join(FILE)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    fn write(&self, dir: &Path) -> Result<(), String> {
        let text = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        crate::secret_file::write(&dir.join(FILE), text).map_err(|e| format!("the voice could not be saved: {e}"))
    }

    fn kept(&self, name: &str) -> Option<&Kept> {
        self.kept.iter().find(|k| same(&k.name, name))
    }

    /// The voice called `name`: kept, or a preset as it comes; spoken with `changes` in place of its own where given.
    fn voice(&self, name: &str, changes: Option<&Changes>) -> Option<Spoken> {
        if let Some((kept, base)) = self.kept(name).and_then(|k| Some((k, preset(&k.base)?))) {
            return Some(spoken(&kept.name, base, changes.unwrap_or(&kept.changes)));
        }
        let base = preset(name)?;
        Some(spoken(&base.name, base, changes.unwrap_or(&Changes::new())))
    }

    fn chosen(&self) -> Spoken {
        self.voice(&self.chosen, None).unwrap_or_else(|| spoken(first(), &PRESETS[0], &Changes::new()))
    }

    /// As the dashboard shows them.
    fn shown(&self) -> Value {
        let presets: Vec<Value> = PRESETS
            .iter()
            .map(|p| json!({ "name": p.name, "about": p.about, "gender": p.gender, "lowestPitch": lowest_pitch(p), "changes": self.kept(&p.name).map(|k| k.changes.clone()).unwrap_or_default() }))
            .collect();
        let own: Vec<Value> = self
            .kept
            .iter()
            .filter(|k| preset(&k.name).is_none())
            .filter_map(|k| preset(&k.base).map(|p| json!({ "name": k.name, "base": p.name, "gender": p.gender, "lowestPitch": lowest_pitch(p), "changes": k.changes })))
            .collect();
        let changes: Vec<Value> = CHANGES.iter().map(|(key, min, max, step)| json!({ "key": key, "min": min, "max": max, "step": step })).collect();
        json!({ "chosen": self.chosen().name, "presets": presets, "own": own, "changes": changes })
    }

    fn choose(&mut self, name: &str) -> Result<(), String> {
        self.chosen = self.voice(name, None).ok_or_else(|| format!("no voice called {name:?}"))?.name;
        Ok(())
    }

    /// Keep `changes` to the voice `name`, or a new voice of one's own by that name, made from `base`.
    fn keep(&mut self, name: &str, base: Option<&str>, changes: &Changes) -> Result<(), String> {
        let name = name.trim();
        if let Some(of) = base {
            if name.is_empty() || name.chars().count() > MAX_NAME || name.chars().any(char::is_control) {
                return Err(format!("give the voice a name of {MAX_NAME} characters at most"));
            }
            if self.voice(name, None).is_some() {
                return Err(format!("there is a voice called {name} already: choose another name"));
            }
            if self.kept.iter().filter(|k| preset(&k.name).is_none()).count() >= MAX_OWN {
                return Err(format!("{MAX_OWN} voices of your own are kept at most: remove one first"));
            }
            let from = preset(of).ok_or_else(|| format!("no voice called {of:?}"))?;
            self.kept.push(Kept { name: name.to_string(), base: from.name.clone(), changes: clean(from, changes) });
            return Ok(());
        }
        let voice = self.voice(name, None).ok_or_else(|| format!("no voice called {name:?}"))?;
        let changes = clean(preset(voice.base).ok_or("no such voice")?, changes);
        match self.kept.iter_mut().find(|k| k.name == voice.name) {
            Some(kept) => kept.changes = changes,
            None => self.kept.push(Kept { name: voice.name, base: voice.base.to_string(), changes }),
        }
        // (a preset with nothing changed is not kept: it is as it comes)
        self.kept.retain(|k| !k.changes.is_empty() || preset(&k.name).is_none());
        Ok(())
    }

    /// Take a voice of one's own away (calls go on in the voice it was made from), or a preset's changes.
    fn forget(&mut self, name: &str) -> Result<(), String> {
        let voice = self.voice(name, None).ok_or_else(|| format!("no voice called {name:?}"))?;
        if self.chosen == voice.name {
            self.chosen = voice.base.to_string();
        }
        self.kept.retain(|k| k.name != voice.name);
        Ok(())
    }
}

/// The voice calls are answered in.
pub fn chosen() -> Spoken {
    super::voices::dir().map(Store::read).unwrap_or_default().chosen()
}

/// The voice called `name`, with `changes` tried in place of the ones kept.
pub fn named(name: &str, changes: Option<&Changes>) -> Option<Spoken> {
    super::voices::dir().map(Store::read).unwrap_or_default().voice(name, changes)
}

/// Who was chosen to hear callers.
pub fn hears() -> Hears {
    super::voices::dir().map(hears_in).unwrap_or_default()
}

/// ...as the voices folder `dir` has it.
pub fn hears_in(dir: &Path) -> Hears {
    Store::read(dir).hears
}

pub fn set_hears(hears: Hears) -> Result<(), String> {
    change(|s| {
        s.hears = hears;
        Ok(())
    })
    .map(|_| ())
}

/// The voices there are, the one chosen, and what can be changed of one.
pub fn shown() -> Value {
    super::voices::dir().map(Store::read).unwrap_or_default().shown()
}

/// Change what is kept, one change at a time, and show it as it is then.
fn change(with: impl FnOnce(&mut Store) -> Result<(), String>) -> Result<Value, String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = super::voices::dir().ok_or("the voices folder is not set up")?;
    let mut store = Store::read(dir);
    with(&mut store)?;
    store.write(dir)?;
    Ok(store.shown())
}

pub fn choose(name: &str) -> Result<Value, String> {
    change(|s| s.choose(name))
}

/// Keep `changes` to a voice; with `base`, as a new voice made from that one, and chosen.
pub fn keep(name: &str, base: Option<&str>, changes: &Changes) -> Result<Value, String> {
    change(|s| {
        s.keep(name, base, changes)?;
        if base.is_some() {
            s.choose(name)?;
        }
        Ok(())
    })
}

pub fn forget(name: &str) -> Result<Value, String> {
    change(|s| s.forget(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn by(changes: &[(&str, f64)]) -> Changes {
        changes.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    fn asked(voice: &Spoken) -> Value {
        let mut body = json!({ "input": "Hi" });
        voice.ask_for(&mut body);
        body
    }

    #[test]
    fn every_voice_can_be_chosen_and_until_then_the_first_speaks_as_it_always_has() {
        let mut store = Store::default();
        assert_eq!(first(), "Serena");
        assert_eq!(asked(&store.chosen()), json!({ "input": "Hi", "voice": "Serena" }));
        assert_eq!(PRESETS.len(), 13);
        for p in PRESETS.iter() {
            store.choose(&format!(" {} ", p.name.to_uppercase())).unwrap();
            assert_eq!(asked(&store.chosen()), json!({ "input": "Hi", "voice": p.name }));
        }
        assert!(store.choose("receptionist").is_err());
        assert_eq!(store.chosen().name, "Rowan", "a voice that is not there leaves the one chosen");
        store.chosen = "gone".into();
        assert_eq!(store.chosen().name, "Serena");
    }

    #[test]
    fn a_change_is_kept_within_what_the_engine_speaks_and_sent_as_its_settings() {
        let mut store = Store::default();
        store.keep("cedar", None, &by(&[("pitch", 12.0), ("speed", 10.0), ("size", 0.0), ("volume", 9.0), ("pauses", f64::NAN)])).unwrap();
        assert_eq!(store.kept, [Kept { name: "Cedar".into(), base: "Cedar".into(), changes: by(&[("pitch", 6.0), ("speed", 10.0)]) }]);
        store.choose("Cedar").unwrap();
        // (117 Hz up six semitones, 0.925 and a tenth)
        assert_eq!(asked(&store.chosen())["voice_settings"], json!({ "pitchHz": 165.463, "speed": 1.018 }));
        // The deepest voice goes down as far as the engine does, where its slider ends too (74 Hz down three and a half).
        let low = store.voice("Rowan", Some(&by(&[("pitch", -6.0)]))).unwrap();
        assert_eq!(asked(&low)["voice_settings"], json!({ "pitchHz": 60.455 }));
        let shown = store.shown();
        let lowest: Vec<f64> = shown["presets"].as_array().unwrap().iter().map(|p| p["lowestPitch"].as_f64().unwrap()).collect();
        assert_eq!((lowest.iter().filter(|l| **l == -6.0).count(), lowest[12]), (12, -3.5));
        // Fullness reaches both of the engine's ends, from wherever the voice is.
        for (name, percent, to) in [("Rowan", 100.0, 1.0), ("Rowan", -100.0, -1.0), ("Nell", 100.0, 1.0), ("Nell", -100.0, -1.0), ("Serena", 50.0, 0.5)] {
            assert_eq!(asked(&store.voice(name, Some(&by(&[("fullness", percent)]))).unwrap())["voice_settings"], json!({ "neuralWeight": to }), "{name} {percent}");
        }
        // Every one of them, at both ends and for every voice, is within the engine's own limits.
        let limits = [("pitchHz", LOWEST_HZ, 350.0), ("tractLengthCm", 12.2, 21.5), ("speed", 0.55, 1.75), ("expressiveness", 0.0, 3.0), ("pauses", 0.3, 3.0), ("brightness", -12.0, 12.0), ("neuralWeight", -1.0, 1.0)];
        for p in PRESETS.iter() {
            for end in [-1000.0, 1000.0] {
                let sent = spoken(&p.name, p, &CHANGES.iter().map(|(k, ..)| (k.to_string(), end)).collect()).settings;
                assert_eq!(sent.len(), CHANGES.len());
                for (key, least, most) in limits {
                    let v = sent[key].as_f64().unwrap();
                    assert!((least..=most).contains(&v), "{} {key} {v}", p.name);
                }
            }
        }
        // Set back to nothing, it is the preset again, and nothing is kept of it.
        store.keep("Cedar", None, &by(&[("pitch", 0.0)])).unwrap();
        assert!(store.kept.is_empty());
        assert!(store.keep("nobody", None, &Changes::new()).is_err());
    }

    #[test]
    fn a_voice_of_ones_own_is_named_changed_and_taken_away() {
        let mut store = Store::default();
        store.keep(" Front desk ", Some("mara"), &by(&[("pitch", -2.0)])).unwrap();
        store.choose("front desk").unwrap();
        assert_eq!((store.chosen().name.as_str(), &asked(&store.chosen())["voice"]), ("Front desk", &json!("Mara")));
        for taken in ["FRONT DESK", "Serena", " ryan", "", "  ", &"x".repeat(41), "a\nb"] {
            assert!(store.keep(taken, Some("Mara"), &Changes::new()).is_err(), "{taken:?}");
        }
        assert!(store.keep("Other", Some("receptionist"), &Changes::new()).is_err());
        // Changed again it keeps what it was made from, and with nothing changed it is still there.
        store.keep("Front desk", None, &Changes::new()).unwrap();
        assert_eq!(store.kept, [Kept { name: "Front desk".into(), base: "Mara".into(), changes: Changes::new() }]);
        let shown = store.shown();
        assert_eq!((&shown["chosen"], &shown["own"][0]["base"], shown["presets"].as_array().unwrap().len()), (&json!("Front desk"), &json!("Mara"), 13));
        assert_eq!(shown["changes"][0], json!({ "key": "pitch", "min": -6.0, "max": 6.0, "step": 0.5 }));
        // Taken away, calls go on in the voice it was made from.
        store.forget("front desk").unwrap();
        assert_eq!((store.chosen().name.as_str(), store.kept.len()), ("Mara", 0));
        for i in 0..MAX_OWN {
            store.keep(&format!("Voice {i}"), Some("Kit"), &Changes::new()).unwrap();
        }
        assert!(store.keep("One more", Some("Kit"), &Changes::new()).unwrap_err().contains("remove one"));
        store.keep("Kit", None, &by(&[("speed", 5.0)])).unwrap();
    }

    #[test]
    fn what_is_kept_is_read_again_and_a_damaged_file_is_as_none() {
        let dir = std::env::temp_dir().join(format!("oaiy-lightweight-voices-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(Store::read(&dir), Store::default());
        let mut store = Store::default();
        store.keep("Night line", Some("Basil"), &by(&[("speed", -10.0), ("brightness", 3.0)])).unwrap();
        store.choose("Night line").unwrap();
        store.hears = Hears::Stt;
        store.write(&dir).unwrap();
        assert_eq!((Store::read(&dir), hears_in(&dir)), (store, Hears::Stt));
        // (one written before there was a choice of who hears)
        std::fs::write(dir.join(FILE), r#"{"chosen":"Mara","kept":[]}"#).unwrap();
        assert_eq!((Store::read(&dir).chosen().name.as_str(), hears_in(&dir)), ("Mara", Hears::TinyAsr));
        // (one made from a voice a later OAIY has, say: not shown, and the first speaks)
        std::fs::write(dir.join(FILE), r#"{"chosen":"X","kept":[{"name":"X","base":"Zed"}]}"#).unwrap();
        assert_eq!((Store::read(&dir).chosen().name.as_str(), &Store::read(&dir).shown()["own"]), ("Serena", &json!([])));
        std::fs::write(dir.join(FILE), "{").unwrap();
        assert_eq!(Store::read(&dir).chosen().name, "Serena");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
