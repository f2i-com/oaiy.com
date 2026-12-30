//! The voice calls are answered in.
//!
//! A voice is a clip of someone speaking (WAV, MP3, ...) in `<data>/voices`,
//! named by its file name; the one chosen is in `<data>/voices/chosen`. OAIY's
//! speech server (the `oaiy-voice` service, which reads this folder) makes a
//! voice from a clip the first time it speaks in it, hearing what the clip
//! says itself when nothing is written beside it (`NAME.txt`). A folder with
//! no clips is given OAIY's own receptionist voice.
//!
//! How long a call's greeting waits after the call connects is kept beside
//! them, in `<data>/voices/settings.json` (`greetingDelayMs`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{json, Value};

/// The audio a clip may be.
pub const CLIP_EXTENSIONS: [&str; 8] = ["wav", "mp3", "m4a", "ogg", "flac", "webm", "opus", "aac"];
/// The largest clip taken (a clip is cut to 30 seconds anyway).
pub const MAX_CLIP_BYTES: usize = 20 * 1024 * 1024;

/// OAIY's own voice: a warm receptionist, made with Qwen3-TTS VoiceDesign.
const RECEPTIONIST: (&str, &[u8], &str) = (
    "receptionist",
    include_bytes!("../../resources/voices/receptionist.wav"),
    include_str!("../../resources/voices/receptionist.txt"),
);

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where the voices are: `<data>/voices`, made (with OAIY's own voice) if it has none.
pub fn init(data_dir: &Path) {
    let dir = data_dir.join("voices");
    if let Err(e) = seed(&dir) {
        log::warn!("the voices folder {}: {e}", dir.display());
    }
    let _ = DIR.set(dir);
}

fn seed(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    if list_in(dir).is_empty() {
        let (name, clip, words) = RECEPTIONIST;
        std::fs::write(dir.join(format!("{name}.wav")), clip)?;
        std::fs::write(dir.join(format!("{name}.txt")), words.trim())?;
    }
    Ok(())
}

pub fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

/// A voice in the folder.
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
pub struct VoiceClip {
    pub name: String,
    pub file: String,
    pub bytes: u64,
    /// What it says is written beside it (else the speech server hears it).
    pub written: bool,
}

fn is_clip(p: &Path) -> bool {
    p.is_file() && p.extension().is_some_and(|e| CLIP_EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

fn list_in(dir: &Path) -> Vec<VoiceClip> {
    let mut clips: Vec<VoiceClip> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_clip(p))
        .filter_map(|p| {
            let name = p.file_stem()?.to_string_lossy().into_owned();
            Some(VoiceClip { written: p.with_extension("txt").is_file(), bytes: std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0), file: p.file_name()?.to_string_lossy().into_owned(), name })
        })
        .collect();
    clips.sort_by_key(|c| c.name.to_lowercase());
    clips
}

/// Whether `name` is a copy of another computer's voice, kept here for its calls (OAIY Network: `from-<id>-<name>`,
/// the id sixteen hex digits of that computer's certificate, or six of its node id as copies were first named):
/// spoken in when that computer asks, never this computer's own. Hex digits only: any six letters were read as an id,
/// and a voice named "from london office" was taken for a copy and hidden. (A name of one's own that begins so is
/// refused: [`add_own`].)
pub fn is_copy(name: &str) -> bool {
    name.strip_prefix("from-").and_then(|rest| rest.split_once('-')).is_some_and(|(id, voice)| matches!(id.len(), 6 | 16) && id.chars().all(|c| c.is_ascii_hexdigit()) && !voice.is_empty())
}

/// The voices, by name (this computer's own: not the copies kept for another computer's calls).
pub fn list() -> Vec<VoiceClip> {
    dir().map(list_in).unwrap_or_default().into_iter().filter(|c| !is_copy(&c.name)).collect()
}

/// The copies kept for one computer's calls (`from-<id>-…`), oldest first.
pub fn copies(prefix: &str) -> Vec<VoiceClip> {
    let Some(dir) = dir() else { return Vec::new() };
    let mut found: Vec<(std::time::SystemTime, VoiceClip)> = list_in(dir)
        .into_iter()
        .filter(|c| is_copy(&c.name) && c.name.starts_with(prefix))
        .map(|c| (std::fs::metadata(dir.join(&c.file)).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), c))
        .collect();
    found.sort_by_key(|(at, _)| *at);
    found.into_iter().map(|(_, c)| c).collect()
}


/// The voice calls are answered in: the one chosen while its clip is there,
/// else the first there is.
pub fn chosen() -> Option<String> {
    let dir = dir()?;
    chosen_in(dir)
}

fn chosen_in(dir: &Path) -> Option<String> {
    let clips: Vec<VoiceClip> = list_in(dir).into_iter().filter(|c| !is_copy(&c.name)).collect();
    let picked = std::fs::read_to_string(dir.join("chosen")).ok().map(|s| s.trim().to_string());
    picked
        .and_then(|p| clips.iter().find(|c| c.name.eq_ignore_ascii_case(&p)).map(|c| c.name.clone()))
        .or_else(|| clips.first().map(|c| c.name.clone()))
}

/// A name a clip can be kept under: letters, digits, `-` and `_` (spaces become `-`).
pub fn clean_name(name: &str) -> Result<String, String> {
    let cleaned: String = name.trim().chars().map(|c| if c.is_whitespace() { '-' } else { c }).filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).take(48).collect();
    let cleaned = cleaned.trim_matches('-').to_string();
    if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("chosen") {
        return Err("give the voice a name (letters, digits, - or _)".into());
    }
    Ok(cleaned)
}

/// Choose the voice calls are answered in.
pub fn choose(name: &str) -> Result<String, String> {
    let dir = dir().ok_or("the voices folder is not set up")?;
    let clip = list_in(dir).into_iter().find(|c| c.name.eq_ignore_ascii_case(name.trim())).ok_or_else(|| format!("no voice called {name:?}"))?;
    std::fs::write(dir.join("chosen"), &clip.name).map_err(|e| e.to_string())?;
    Ok(clip.name)
}

/// [`add`], for a voice of this computer's own (the Voices page): not one whose name begins with `from-`, as the copies
/// of another computer's voices do, nor one kept under a name that reads as a copy's ("from a1b2c3 desk", kept as
/// `from-a1b2c3-desk`), which would be hidden among them, or take one's place. "From Mum" is a name of one's own.
pub fn add_own(name: &str, extension: &str, clip: &[u8], words: Option<&str>) -> Result<VoiceClip, String> {
    let dir = dir().ok_or("the voices folder is not set up")?;
    add_own_in(dir, name, extension, clip, words)
}

fn add_own_in(dir: &Path, name: &str, extension: &str, clip: &[u8], words: Option<&str>) -> Result<VoiceClip, String> {
    let kept = clean_name(name)?;
    // (the prefix as it was typed, in any case: a space after "from" is kept as a `-`, and "From Mum" is no copy's name)
    if name.trim().get(..5).is_some_and(|p| p.eq_ignore_ascii_case("from-")) {
        return Err("a voice's name cannot begin with \"from-\": that is how the copies of another computer's voices are named here".into());
    }
    // (a copy's name in any case: on a Mac's disk "From-A1B2C3-desk" is the copy's file)
    if is_copy(&kept.to_ascii_lowercase()) {
        return Err(format!("a voice kept as {kept} would be taken for a copy of another computer's voice (from-<computer>-<name>): choose another name"));
    }
    add_in(dir, name, extension, clip, words)
}

/// Keep a clip as the voice `name` (replacing one of that name), and what it says when given.
pub fn add(name: &str, extension: &str, clip: &[u8], words: Option<&str>) -> Result<VoiceClip, String> {
    let dir = dir().ok_or("the voices folder is not set up")?;
    add_in(dir, name, extension, clip, words)
}

fn add_in(dir: &Path, name: &str, extension: &str, clip: &[u8], words: Option<&str>) -> Result<VoiceClip, String> {
    let name = clean_name(name)?;
    let extension = extension.trim().trim_start_matches('.').to_ascii_lowercase();
    if !CLIP_EXTENSIONS.contains(&extension.as_str()) {
        return Err(format!("a voice clip is {} audio, not .{extension}", CLIP_EXTENSIONS.join(", ")));
    }
    if clip.len() < 1024 {
        return Err("that clip is empty".into());
    }
    if clip.len() > MAX_CLIP_BYTES {
        return Err(format!("that clip is over {} MB: 5 to 30 seconds of speech is best", MAX_CLIP_BYTES / (1024 * 1024)));
    }
    remove_in(dir, &name);
    let file = dir.join(format!("{name}.{extension}"));
    std::fs::write(&file, clip).map_err(|e| e.to_string())?;
    if let Some(words) = words.map(str::trim).filter(|w| !w.is_empty()) {
        std::fs::write(dir.join(format!("{name}.txt")), words).map_err(|e| e.to_string())?;
    }
    list_in(dir).into_iter().find(|c| c.name == name).ok_or_else(|| "the clip was not kept".to_string())
}

/// Remove a voice (its clip, and what was written beside it).
pub fn remove(name: &str) -> Result<(), String> {
    let dir = dir().ok_or("the voices folder is not set up")?;
    remove_named(dir, name)
}

/// Remove the voice `name` in `dir`: as listed (a clip put in the folder by hand keeps its own name, "Front desk"),
/// else as a name given to [`add`] is kept ("Front-desk"). Only a clip the folder lists is removed.
fn remove_named(dir: &Path, name: &str) -> Result<(), String> {
    let listed = list_in(dir);
    let name = match listed.iter().find(|c| c.name.eq_ignore_ascii_case(name.trim())) {
        Some(c) => c.name.clone(),
        None => clean_name(name)?,
    };
    if !listed.iter().any(|c| c.name.eq_ignore_ascii_case(&name)) {
        return Err(format!("no voice called {name:?}"));
    }
    remove_in(dir, &name);
    Ok(())
}

fn remove_in(dir: &Path, name: &str) {
    for c in list_in(dir).into_iter().filter(|c| c.name.eq_ignore_ascii_case(name)) {
        let _ = std::fs::remove_file(dir.join(&c.file));
        let _ = std::fs::remove_file(dir.join(format!("{}.txt", c.name)));
    }
}

/// The file the phone's settings are kept in, in the voices folder (not a clip).
const SETTINGS: &str = "settings.json";
/// How long a call's greeting waits after the call connects, unless set
/// otherwise: the phone has answered, but the caller's handset hears the
/// line a second or two later.
pub const GREETING_DELAY_MS: u64 = 1_500;
/// The longest a greeting may be set to wait.
pub const MAX_GREETING_DELAY_MS: u64 = 5_000;

/// A greeting delay asked for, in milliseconds, kept to 0 to 5 s.
pub fn clamp_greeting_delay(ms: f64) -> u64 {
    if ms.is_nan() {
        return GREETING_DELAY_MS;
    }
    ms.round().clamp(0.0, MAX_GREETING_DELAY_MS as f64) as u64
}

/// How long a call's greeting waits after the call connects (it is said
/// sooner when the caller speaks first): as set, else 1.5 s.
pub fn greeting_delay_ms() -> u64 {
    dir().map_or(GREETING_DELAY_MS, greeting_delay_in)
}

fn settings_in(dir: &Path) -> Value {
    std::fs::read_to_string(dir.join(SETTINGS)).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).filter(Value::is_object).unwrap_or_else(|| json!({}))
}

/// The model that hears and speaks itself chosen to hold calls (its name in the engines); none: OAIY Voice answers them.
pub fn speaker() -> Option<String> {
    speaker_in(dir()?)
}

fn speaker_in(dir: &Path) -> Option<String> {
    setting_in(dir, "speaker")?.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}

/// Choose it ("" for OAIY Voice), from the next call on.
pub fn set_speaker(name: &str) -> Result<(), String> {
    set_in(dir().ok_or("the voices folder is not set up")?, "speaker", json!(name.trim()))
}

/// One of the settings, as it is kept.
pub(super) fn setting_in(dir: &Path, key: &str) -> Option<Value> {
    settings_in(dir).get(key).cloned()
}

pub(super) fn set_in(dir: &Path, key: &str, value: Value) -> Result<(), String> {
    let mut settings = settings_in(dir);
    settings[key] = value;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(SETTINGS), text).map_err(|e| e.to_string())
}

fn greeting_delay_in(dir: &Path) -> u64 {
    settings_in(dir).get("greetingDelayMs").and_then(Value::as_f64).map_or(GREETING_DELAY_MS, clamp_greeting_delay)
}

/// Set how long a call's greeting waits (kept to 0 to 5 s). Answers with the delay kept.
pub fn set_greeting_delay_ms(ms: f64) -> Result<u64, String> {
    let dir = dir().ok_or("the voices folder is not set up")?;
    set_greeting_delay_in(dir, ms)
}

fn set_greeting_delay_in(dir: &Path, ms: f64) -> Result<u64, String> {
    if !ms.is_finite() {
        return Err(format!("greetingDelayMs is a number of milliseconds, 0 to {MAX_GREETING_DELAY_MS}"));
    }
    let ms = clamp_greeting_delay(ms);
    set_in(dir, "greetingDelayMs", json!(ms))?;
    Ok(ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oaiy-desktop-voices-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_new_folder_gets_oaiy_s_own_voice_and_it_is_chosen() {
        let dir = folder("seed");
        seed(&dir).unwrap();
        let clips = list_in(&dir);
        assert_eq!(clips.len(), 1);
        assert_eq!((clips[0].name.as_str(), clips[0].written), ("receptionist", true));
        assert_eq!(chosen_in(&dir).as_deref(), Some("receptionist"));
        // Seeded once: a folder with a voice is left as it is.
        std::fs::remove_file(dir.join("receptionist.txt")).unwrap();
        seed(&dir).unwrap();
        assert!(!list_in(&dir)[0].written);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_clip_is_kept_by_name_replacing_one_of_that_name_and_can_be_chosen() {
        let dir = folder("add");
        std::fs::create_dir_all(&dir).unwrap();
        let clip = vec![1u8; 4096];
        let v = add_in(&dir, "  Front desk ", "MP3", &clip, Some("Hi there.")).unwrap();
        assert_eq!((v.name.as_str(), v.file.as_str(), v.written), ("Front-desk", "Front-desk.mp3", true));
        let again = add_in(&dir, "Front-desk", ".wav", &clip, None).unwrap();
        assert_eq!((again.file.as_str(), again.written), ("Front-desk.wav", false), "the new clip's words are heard anew");
        assert_eq!(list_in(&dir).len(), 1);
        std::fs::write(dir.join("chosen"), "front-desk").unwrap();
        assert_eq!(chosen_in(&dir).as_deref(), Some("Front-desk"));
        std::fs::write(dir.join("chosen"), "gone").unwrap();
        assert_eq!(chosen_in(&dir).as_deref(), Some("Front-desk"), "a chosen voice that went falls back to one there is");
        assert!(add_in(&dir, "x", "exe", &clip, None).is_err());
        assert!(add_in(&dir, "x", "wav", &[0; 10], None).is_err());
        assert!(add_in(&dir, "../..", "wav", &clip, None).is_err());
        assert!(add_in(&dir, "chosen", "wav", &clip, None).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A clip put in the voices folder by hand, its name with a space in it, can be removed by that name.
    #[test]
    fn a_voice_named_by_hand_with_a_space_can_be_removed() {
        let dir = folder("remove-spaced");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Front desk.wav"), vec![1u8; 4096]).unwrap();
        assert!(remove_named(&dir, "Front desk").is_ok());
        assert!(list_in(&dir).is_empty());
        assert!(remove_named(&dir, "Front desk").is_err(), "gone");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Another computer's voice copied here for its calls is never this computer's own: not the one its calls fall
    /// back to (it sorts first: `from-…` before `receptionist`), not one it lists.
    #[test]
    fn a_copy_of_another_computers_voice_is_not_this_computers_own() {
        let dir = folder("copies");
        seed(&dir).unwrap();
        let clip = vec![1u8; 4096];
        add_in(&dir, "from-a1b2c3-front-desk", "wav", &clip, None).unwrap();
        assert_eq!(list_in(&dir).len(), 2);
        assert_eq!(chosen_in(&dir).as_deref(), Some("receptionist"));
        assert!(is_copy("from-a1b2c3-front-desk") && !is_copy("from-mum") && !is_copy("from-a1b2c-x") && !is_copy("receptionist"));
        // (named by sixteen hex digits of that computer's certificate, as OAIY Network copies them now)
        assert!(is_copy("from-a1b2c3d4e5f60718-front-desk") && !is_copy("from-a1b2c3d4e5f6071-x"));
        // A voice of one's own whose name begins with "from" and a six-letter word is not a copy.
        assert!(!is_copy("from-london-office") && !is_copy("from-sydney-desk1"));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A voice of one's own is not named as the copies are: one beginning with `from-` would be hidden among them, and
    /// a name kept like a copy's would take a copy's place. A name that begins with the word "from" is one's own.
    #[test]
    fn a_voice_of_ones_own_may_not_be_named_as_a_copy_is() {
        let dir = folder("own-names");
        seed(&dir).unwrap();
        let clip = vec![1u8; 4096];
        for name in ["From-a1b2c3-front-desk", " from-x ", "FROM-mum"] {
            let err = add_own_in(&dir, name, "wav", &clip, None).unwrap_err();
            assert!(err.contains("cannot begin with \"from-\""), "{name}: {err}");
        }
        for name in ["from a1b2c3 front desk", "From A1B2C3 desk"] {
            let err = add_own_in(&dir, name, "wav", &clip, None).unwrap_err();
            assert!(err.contains("taken for a copy"), "{name}: {err}");
        }
        assert_eq!(list_in(&dir).len(), 1, "nothing was kept");
        // "From Mum", and another name with "from" in it, are kept and listed as one's own.
        for (name, kept_as) in [("From Mum", "From-Mum"), ("from london office", "from-london-office"), ("calls from london", "calls-from-london")] {
            let kept = add_own_in(&dir, name, "wav", &clip, None).unwrap();
            assert_eq!(kept.name, kept_as);
            assert!(!is_copy(&kept.name) && list_in(&dir).iter().any(|c| c.name == kept_as), "{name}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_greeting_delay_is_kept_beside_the_voices_and_kept_to_five_seconds() {
        let dir = folder("delay");
        // Not set: 1.5 s.
        assert_eq!(greeting_delay_in(&dir), GREETING_DELAY_MS);
        assert_eq!(set_greeting_delay_in(&dir, 800.0).unwrap(), 800);
        assert_eq!(greeting_delay_in(&dir), 800);
        // Kept to 0 to 5 s, and whole milliseconds.
        assert_eq!(set_greeting_delay_in(&dir, 9_000.0).unwrap(), MAX_GREETING_DELAY_MS);
        assert_eq!(greeting_delay_in(&dir), 5_000);
        assert_eq!(set_greeting_delay_in(&dir, -20.0).unwrap(), 0);
        assert_eq!(set_greeting_delay_in(&dir, 1234.6).unwrap(), 1235);
        assert!(set_greeting_delay_in(&dir, f64::INFINITY).is_err());
        assert_eq!(greeting_delay_in(&dir), 1235, "a refused delay changes nothing");
        // It is not a voice, and a file set by hand is kept to the same bounds.
        assert!(list_in(&dir).is_empty());
        std::fs::write(dir.join(SETTINGS), r#"{"greetingDelayMs": 60000, "other": true}"#).unwrap();
        assert_eq!(greeting_delay_in(&dir), 5_000);
        set_greeting_delay_in(&dir, 1_000.0).unwrap();
        assert_eq!(settings_in(&dir)["other"], true, "the rest of the file is kept");
        std::fs::write(dir.join(SETTINGS), "not json").unwrap();
        assert_eq!(greeting_delay_in(&dir), GREETING_DELAY_MS);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn names_are_cleaned() {
        assert_eq!(clean_name("My voice (2)").unwrap(), "My-voice-2");
        assert_eq!(clean_name("..\\evil/../x").unwrap(), "evilx");
        assert!(clean_name("   ").is_err());
    }
}
