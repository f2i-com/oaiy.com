//! Speech: OpenAI-style text to speech (`/v1/audio/speech`) and saved voices
//! (`/v1/audio/voices`), run by the worker's Qwen3-TTS or Breeze TTS 2.
//!
//! A Qwen3-TTS speech model entry (`media.speech.models.<name>`) names the
//! VoiceDesign folder (`design`: speaks in a voice described in words) and the
//! Base folder (`base`: speaks in a saved voice). A Breeze TTS 2 entry names its
//! folder (`breeze`), which does both. A saved voice is made from a description
//! once, and is then used by name wherever a voice is asked for (a voice Qwen3-TTS
//! made, Breeze speaks too; one Breeze made, only Breeze speaks).
use crate::config;
use crate::util::{bool_or, str_or};
use oaiy_engine::json::Json;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout};
use std::sync::{Arc, Mutex};

/// OpenAI's built-in voice names, as descriptions VoiceDesign can speak in.
pub const STOCK_VOICES: [(&str, &str); 13] = [
    ("alloy", "A neutral, balanced adult voice, clear and even, with a calm conversational tone."),
    ("ash", "A warm, mature male voice, relaxed and confident."),
    ("ballad", "A gentle, expressive male voice with a soft, melodic delivery."),
    ("cedar", "A deep, grounded male voice, steady and reassuring."),
    ("coral", "A bright, friendly female voice, upbeat and approachable."),
    ("echo", "A clear, resonant male voice with a measured, steady pace."),
    ("fable", "A lively, expressive storyteller's voice with a light British accent."),
    ("marin", "A clear, warm female voice, natural and professional."),
    ("nova", "A young, energetic female voice, crisp and cheerful."),
    ("onyx", "A deep, rich male voice, calm and authoritative."),
    ("sage", "A calm, thoughtful female voice, soft-spoken and wise."),
    ("shimmer", "A soft, airy female voice, warm and soothing."),
    ("verse", "A versatile, expressive male voice with natural warmth."),
];

/// Output formats and their content types (OpenAI's list). `pcm` is raw
/// 16-bit little-endian mono at 24 kHz.
pub const FORMATS: [(&str, &str); 6] = [
    ("mp3", "audio/mpeg"),
    ("opus", "audio/ogg"),
    ("aac", "audio/aac"),
    ("flac", "audio/flac"),
    ("wav", "audio/wav"),
    ("pcm", "audio/pcm"),
];

/// Where saved voices live (`media.speech.voices_dir`, beside the studio).
pub fn voices_dir(cfg: &Json, root: &Path) -> PathBuf {
    let dir = cfg.get("media").and_then(|m| m.get("speech")).map_or("voices", |s| str_or(s, "voices_dir", "voices"));
    config::resolve(root, if dir.trim().is_empty() { "voices" } else { dir })
}

/// A voice name: letters, digits, spaces, `-` and `_`, up to 64 characters.
pub fn valid_name(name: &str) -> bool {
    let n = name.trim();
    !n.is_empty() && n.len() <= 64 && n.chars().all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_')) && !n.starts_with(['-', ' '])
}

/// The file stem for a voice: lower-case, spaces as `-`.
fn stem(name: &str) -> String {
    name.trim().to_lowercase().replace(' ', "-")
}

pub fn voice_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.json", stem(name)))
}

pub fn sample_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.wav", stem(name)))
}

/// A saved voice's public description (never the embedding or codes).
fn summary(v: &Json) -> Json {
    let name = str_or(v, "name", "");
    Json::obj([
        ("id", Json::str(name)),
        ("object", Json::str("voice")),
        ("name", Json::str(name)),
        ("description", Json::str(str_or(v, "description", ""))),
        ("language", Json::str(str_or(v, "language", "auto"))),
        ("created_at", v.get("created_at").cloned().unwrap_or(Json::Null)),
        ("sample_text", Json::str(str_or(v, "ref_text", ""))),
    ])
}

/// Every saved voice, sorted by name.
pub fn list(dir: &Path) -> Vec<Json> {
    let mut out: Vec<Json> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter_map(|p| Json::parse(&std::fs::read(&p).ok()?).ok())
        .filter(|v| v.get("oaiy_voice").and_then(Json::as_i64) == Some(1))
        .map(|v| summary(&v))
        .collect();
    out.sort_by_key(|a| str_or(a, "name", "").to_lowercase());
    out
}

pub fn get(dir: &Path, name: &str) -> Option<Json> {
    if !valid_name(name) {
        return None;
    }
    let v = Json::parse(&std::fs::read(voice_file(dir, name)).ok()?).ok()?;
    Some(summary(&v))
}

pub fn remove(dir: &Path, name: &str) -> bool {
    if !valid_name(name) {
        return false;
    }
    let existed = std::fs::remove_file(voice_file(dir, name)).is_ok();
    let _ = std::fs::remove_file(sample_file(dir, name));
    existed
}

/// Keep a voice the worker made: its file (with name and time) and its sample
/// clip move into the voices folder.
pub fn keep(dir: &Path, name: &str, worker_voice: &Path, clip: &Path) -> Result<Json, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut v = Json::parse(&std::fs::read(worker_voice).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    crate::util::set(&mut v, "name", Json::str(name.trim()));
    crate::util::set(&mut v, "created_at", Json::Int(crate::util::now() as i64));
    std::fs::write(voice_file(dir, name), v.to_json()).map_err(|e| e.to_string())?;
    let _ = std::fs::copy(clip, sample_file(dir, name));
    let _ = std::fs::remove_file(worker_voice);
    let _ = std::fs::remove_file(clip);
    Ok(summary(&v))
}

/// A voice the worker made, handed back rather than kept: the voice (for
/// `voice` in later requests) with its sample clip inside it as base64 WAV
/// (`sample`). The worker's files are removed.
pub fn hand_back(name: &str, worker_voice: &Path, clip: &Path) -> Result<Json, String> {
    let mut v = Json::parse(&std::fs::read(worker_voice).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    crate::util::set(&mut v, "name", Json::str(name.trim()));
    let sample = std::fs::read(clip).map_err(|e| e.to_string())?;
    let mut out = summary(&v);
    crate::util::set(&mut out, "voice", v);
    crate::util::set(&mut out, "sample", Json::obj([("format", Json::str("wav")), ("data", Json::str(crate::util::base64_encode(&sample)))]));
    let _ = std::fs::remove_file(worker_voice);
    let _ = std::fs::remove_file(clip);
    Ok(out)
}

/// A voice sent with the request (`voice` as the object a voice design handed
/// back, with its `ref_codes` and `speaker`), rather than named.
pub fn inline_voice(body: &Json) -> Option<&Json> {
    body.get("voice").filter(|v| v.get("ref_codes").is_some() && v.get("speaker").is_some())
}

/// An inline voice's sample clip (base64 WAV), written into `dir` for the worker.
pub fn inline_sample(voice: &Json, dir: &Path) -> Result<Option<PathBuf>, String> {
    let Some(data) = voice.get("sample").and_then(|s| s.get("data")).and_then(Json::as_str) else { return Ok(None) };
    let bytes = crate::util::base64_decode(data)?;
    if bytes.len() > 16 << 20 {
        return Err("a voice sample is limited to 16 MiB".into());
    }
    let bytes = crate::media::sound_or_video(bytes)?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{}.wav", crate::util::random_id("voice_sample_")));
    std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
    Ok(Some(path))
}

fn section(cfg: &Json) -> Result<&Json, String> {
    let s = cfg.get("media").and_then(|m| m.get("speech")).ok_or("no speech section")?;
    if !bool_or(s, "enabled", true) {
        return Err("speech is disabled".into());
    }
    Ok(s)
}

fn folder(root: &Path, model: &Json, key: &str) -> Option<String> {
    let v = str_or(model, key, "").trim();
    (!v.is_empty()).then(|| config::resolve(root, v).to_string_lossy().into_owned())
}

/// The voice a request names: `"alloy"`, `"my voice"`, or `{"id": ...}`.
fn voice_name(body: &Json) -> Option<String> {
    match body.get("voice") {
        Some(Json::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(v @ Json::Obj(_)) => v.get("id").or_else(|| v.get("name")).and_then(Json::as_str).map(|s| s.trim().to_string()),
        _ => None,
    }
}

fn language(body: &Json, fallback: &str) -> Result<String, String> {
    let l = body.get("language").and_then(Json::as_str).unwrap_or(fallback).trim().to_lowercase();
    if l.is_empty() || l.len() > 32 || !l.chars().all(|c| c.is_ascii_alphabetic()) {
        return Err("language must be auto or a language name (english, chinese, ...)".into());
    }
    Ok(l)
}

fn seed(body: &Json) -> Result<i64, String> {
    match body.get("seed") {
        None | Some(Json::Null) => Ok((crate::util::now_millis() % 2_147_483_647) as i64),
        Some(v) => v.as_i64().filter(|n| *n >= 0).ok_or_else(|| "seed must be a nonnegative integer".into()),
    }
}

/// A voice sent as a recording to clone (a data URL, or its base64), which only a line streamed as it is spoken can be
/// in ([`TtsStreamManager`]).
fn recording(body: &Json) -> Option<&str> {
    body.get("voice_audio").or_else(|| body.get("clone_audio")).and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty())
}

/// `body` with the names a streamed line's fields also go by (`text`, `voice_prompt`, `speech_model`) as the ones read
/// here, so a line is the same whichever way it is spoken.
fn as_asked(body: &Json) -> Json {
    let mut asked = body.clone();
    for (name, also) in [("input", "text"), ("instructions", "voice_prompt")] {
        if body.get(name).is_none_or(|v| matches!(v, Json::Null)) {
            if let Some(v) = body.get(also) {
                crate::util::set(&mut asked, name, v.clone());
            }
        }
    }
    if let Some(model) = body.get("speech_model").filter(|m| m.as_str().is_some_and(|m| !m.trim().is_empty())) {
        crate::util::set(&mut asked, "model", model.clone());
    }
    asked
}

/// What the worker is told of a line whatever its voice: its words, seed, GPU and length.
fn line_fields(cfg: &Json, output_dir: &Path, body: &Json) -> Result<Vec<(String, Json)>, String> {
    let input = body.get("input").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()).ok_or("input must be the text to speak")?;
    if input.len() > 20_000 {
        return Err("input is limited to 20000 bytes".into());
    }
    let media = cfg.get("media").ok_or("no media section")?;
    let mut f: Vec<(String, Json)> = vec![
        ("kind".into(), Json::str("speech")),
        ("text".into(), Json::str(input)),
        // For the job list (the worker ignores it).
        ("prompt".into(), Json::str(input)),
        ("seed".into(), Json::Int(seed(body)?)),
        ("device".into(), Json::Int(crate::util::int_or(media, "device", 0))),
        ("output_dir".into(), Json::str(output_dir.to_string_lossy())),
    ];
    if let Some(s) = body.get("max_seconds").and_then(Json::as_f64) {
        f.push(("max_seconds".into(), Json::Num(s.clamp(1.0, 600.0))));
    }
    Ok(f)
}

/// A speech request as the worker's, with the model name, what the voice is
/// (for the job list), and roughly how many 80 ms frames it will take.
pub fn speech_request(cfg: &Json, root: &Path, output_dir: &Path, body: &Json) -> Result<(Json, String, String, usize), String> {
    let body = &as_asked(body);
    if recording(body).is_some() {
        return Err("a voice from a recording (voice_audio) is spoken by a Qwen3-TTS model with response_format pcm at speed 1; design and save a voice for other formats".into());
    }
    let section = section(cfg)?;
    let (name, model) = crate::media::pick_model(section, body, "speech")?;
    let mut f = line_fields(cfg, output_dir, body)?;
    let input = str_or(body, "input", "").trim();
    let asked = voice_name(body);
    let dir = voices_dir(cfg, root);
    // A voice sent inline is written beside the job's output for the worker,
    // without its sample (which only a talking video uses).
    let inline = match inline_voice(body) {
        Some(v) => {
            let mut v = v.clone();
            if let Json::Obj(fields) = &mut v {
                fields.retain(|(k, _)| k != "sample");
            }
            std::fs::create_dir_all(output_dir).map_err(|e| e.to_string())?;
            let path = output_dir.join(format!("{}.json", crate::util::random_id("voice_")));
            std::fs::write(&path, v.to_json()).map_err(|e| e.to_string())?;
            Some(path)
        }
        None => None,
    };
    let saved = inline.or_else(|| asked.as_deref().filter(|n| valid_name(n)).map(|n| voice_file(&dir, n)).filter(|p| p.is_file()));
    // Breeze TTS 2: one folder speaks saved and described voices.
    if let Some(breeze) = folder(root, model, "breeze") {
        f.push(("model_dir".into(), Json::str(breeze)));
        let label = match saved {
            Some(path) => {
                f.push(("voice_file".into(), Json::str(path.to_string_lossy())));
                asked.unwrap_or_default()
            }
            None => {
                let instructions = body.get("instructions").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty());
                let stock = asked.as_deref().map(str::to_lowercase).and_then(|n| STOCK_VOICES.iter().find(|(k, _)| *k == n).map(|(_, d)| *d));
                if instructions.is_none() && stock.is_none() {
                    if let Some(n) = &asked {
                        return Err(format!("unknown voice {n:?}: not a saved voice or an OpenAI voice name; describe one in `instructions`"));
                    }
                }
                let description = instructions.or(stock).unwrap_or(STOCK_VOICES[0].1);
                if description.len() > 4000 {
                    return Err("instructions are limited to 4000 bytes".into());
                }
                f.push(("instructions".into(), Json::str(description)));
                // Guidance makes Breeze follow a description closely (its authors use 4).
                let scale = body.get("cfg_scale").and_then(Json::as_f64).or_else(|| model.get("cfg_scale").and_then(Json::as_f64)).unwrap_or(4.0);
                if !(0.0..=20.0).contains(&scale) {
                    return Err("cfg_scale must be 0 to 20".into());
                }
                f.push(("cfg_scale".into(), Json::Num(scale)));
                asked.filter(|_| instructions.is_none()).unwrap_or_else(|| "described".into())
            }
        };
        let frames = (input.chars().count() as f64 / 14.0 * 12.5).ceil().max(12.0) as usize;
        return Ok((Json::Obj(f), name, label, frames));
    }
    let label = match saved {
        Some(path) => {
            // A saved voice: the Base model, prompted with the voice.
            let base = folder(root, model, "base").ok_or_else(|| format!("speech model {name} has no Base model folder, which saved voices need"))?;
            let voice = Json::parse(&std::fs::read(&path).map_err(|e| e.to_string())?).ok();
            // A voice Breeze TTS 2 made has no speaker embedding, which Qwen3-TTS needs.
            if voice.as_ref().and_then(|v| v.get("speaker")).and_then(Json::as_array).is_some_and(|s| s.is_empty()) {
                return Err(format!("this voice was made with Breeze TTS 2, and speech model {name} is Qwen3-TTS; speak it with a Breeze TTS 2 model"));
            }
            let saved_language = voice.map(|v| str_or(&v, "language", "auto").to_string()).unwrap_or_else(|| "auto".into());
            f.push(("model_dir".into(), Json::str(base)));
            f.push(("voice_file".into(), Json::str(path.to_string_lossy())));
            f.push(("language".into(), Json::str(language(body, &saved_language)?)));
            asked.unwrap_or_default()
        }
        None => {
            // A voice in words: `instructions`, or a stock voice's description.
            let design = folder(root, model, "design").ok_or_else(|| format!("speech model {name} has no VoiceDesign folder, which described voices need"))?;
            let instructions = body.get("instructions").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty());
            let stock = asked.as_deref().map(str::to_lowercase).and_then(|n| STOCK_VOICES.iter().find(|(k, _)| *k == n).map(|(_, d)| *d));
            if instructions.is_none() && stock.is_none() {
                if let Some(n) = &asked {
                    return Err(format!("unknown voice {n:?}: not a saved voice or an OpenAI voice name; describe one in `instructions`"));
                }
            }
            let description = instructions.or(stock).unwrap_or(STOCK_VOICES[0].1);
            if description.len() > 4000 {
                return Err("instructions are limited to 4000 bytes".into());
            }
            f.push(("model_dir".into(), Json::str(design)));
            f.push(("instructions".into(), Json::str(description)));
            f.push(("language".into(), Json::str(language(body, "auto")?)));
            asked.filter(|_| instructions.is_none()).unwrap_or_else(|| "described".into())
        }
    };
    // About 14 characters a second of speech, 12.5 frames a second.
    let frames = (input.chars().count() as f64 / 14.0 * 12.5).ceil().max(12.0) as usize;
    Ok((Json::Obj(f), name, label, frames))
}

/// A request to design and save a voice: `name`, `description`, and
/// optionally `sample_text` (what the voice reads to capture itself),
/// `language`, `seed`.
pub fn voice_request(cfg: &Json, root: &Path, output_dir: &Path, body: &Json) -> Result<(Json, String, String), String> {
    let section = section(cfg)?;
    let (name, model) = crate::media::pick_model(section, body, "speech")?;
    let voice = body.get("name").and_then(Json::as_str).map(str::trim).unwrap_or("");
    if !valid_name(voice) {
        return Err("name must be 1-64 letters, digits, spaces, - or _".into());
    }
    let description = body.get("description").or_else(|| body.get("instructions")).and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()).ok_or("description must say what the voice sounds like")?;
    // Breeze TTS 2 designs and keeps a voice by itself.
    let (design, base) = match folder(root, model, "breeze") {
        Some(b) => (b.clone(), b),
        None => (
            folder(root, model, "design").ok_or_else(|| format!("speech model {name} has no VoiceDesign folder"))?,
            folder(root, model, "base").ok_or_else(|| format!("speech model {name} has no Base model folder, which saving a voice needs"))?,
        ),
    };
    let media = cfg.get("media").ok_or("no media section")?;
    let mut f: Vec<(String, Json)> = vec![
        ("kind".into(), Json::str("voice")),
        ("prompt".into(), Json::str(description)),
        ("design_model_dir".into(), Json::str(design)),
        ("base_model_dir".into(), Json::str(base)),
        ("name".into(), Json::str(voice)),
        ("description".into(), Json::str(description)),
        ("language".into(), Json::str(language(body, "auto")?)),
        ("seed".into(), Json::Int(seed(body)?)),
        ("device".into(), Json::Int(crate::util::int_or(media, "device", 0))),
        ("output_dir".into(), Json::str(output_dir.to_string_lossy())),
    ];
    if let Some(t) = body.get("sample_text").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        f.push(("sample_text".into(), Json::str(t)));
    }
    Ok((Json::Obj(f), name, voice.to_string()))
}

/// FFmpeg arguments turning the worker's 24 kHz WAV into `format`, at `speed`
/// (OpenAI allows 0.25-4; atempo takes 0.5-2 per stage, so it is chained).
pub fn convert_args(format: &str, speed: f64) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if (speed - 1.0).abs() > 1e-6 {
        let mut stages = Vec::new();
        let mut s = speed;
        while s > 2.0 {
            stages.push("atempo=2.0".to_string());
            s /= 2.0;
        }
        while s < 0.5 {
            stages.push("atempo=0.5".to_string());
            s /= 0.5;
        }
        stages.push(format!("atempo={s:.6}"));
        args.extend(["-filter:a".into(), stages.join(",")]);
    }
    let codec: &[&str] = match format {
        "mp3" => &["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
        "opus" => &["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"],
        "aac" => &["-c:a", "aac", "-b:a", "128k", "-f", "adts"],
        "flac" => &["-c:a", "flac", "-f", "flac"],
        "pcm" => &["-f", "s16le", "-ar", "24000", "-ac", "1"],
        _ => &["-f", "wav"],
    };
    args.extend(codec.iter().map(|s| s.to_string()));
    args
}

enum TtsWorkerErr {
    /// The worker is gone, or does not answer as one.
    Fatal(String),
    /// The request was refused.
    Logic(String),
    /// Its model did not load, or the GPU ran out of memory or faulted: not the request's fault.
    Gpu(String),
}

impl TtsWorkerErr {
    /// What an `error` event says.
    fn said(event: &Json) -> Self {
        let why = str_or(event, "error", "streaming TTS failed").to_string();
        if str_or(event, "stage", "") == "load" || crate::media::out_of_memory(&why) || crate::media::gpu_fault(&why) {
            return Self::Gpu(why);
        }
        Self::Logic(why)
    }
}

/// Persistent streaming Qwen3-TTS worker (`oaiy-media --serve-tts`) kept warm across
/// `POST /v1/audio/speech` PCM streams so VoiceDesign prompts, saved voices, and cloned audio
/// start streaming 24 kHz mono PCM in ~120-200 ms without stopping or reloading the LLM.
struct TtsWorkerProc {
    child: Arc<Mutex<Child>>,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout: std::io::BufReader<ChildStdout>,
    worker_bin: PathBuf,
    device: usize,
}

impl TtsWorkerProc {
    fn spawn(bin: &Path, device: usize, log: &std::sync::Arc<crate::util::LogRing>) -> Result<Self, String> {
        use std::io::BufRead as _;
        use std::process::Stdio;
        let mut cmd = oaiy_host_env::command(bin);
        cmd.arg("--serve-tts")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("could not launch streaming TTS worker ({}): {e}", bin.display()))?;
        let stdin = std::sync::Arc::new(std::sync::Mutex::new(
            child.stdin.take().ok_or("streaming TTS worker stdin unavailable")?,
        ));
        let stdout = std::io::BufReader::new(
            child.stdout.take().ok_or("streaming TTS worker stdout unavailable")?,
        );
        if let Some(stderr) = child.stderr.take() {
            let log = std::sync::Arc::clone(log);
            let _ = std::thread::Builder::new()
                .name("speech-tts-stderr".into())
                .spawn(move || {
                    for line in std::io::BufReader::new(stderr).lines().map_while(Result::ok) {
                        let t = line.trim();
                        if !t.is_empty() {
                            log.push(format!("speech tts: {t}"));
                        }
                    }
                });
        }
        Ok(Self {
            child: Arc::new(Mutex::new(child)),
            stdin,
            stdout,
            worker_bin: bin.to_path_buf(),
            device,
        })
    }

    fn write_cmd(&self, cmd: &Json) -> Result<(), TtsWorkerErr> {
        use std::io::Write as _;
        let line = cmd.to_json() + "\n";
        let mut stdin = self.stdin.lock().unwrap_or_else(|p| p.into_inner());
        stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.flush())
            .map_err(|e| TtsWorkerErr::Fatal(format!("streaming TTS worker write failed: {e}")))
    }

    fn send_cancel(&self, req_id: u64) {
        let cmd = if req_id != 0 {
            Json::obj([("op", Json::str("cancel")), ("req_id", Json::Int(req_id as i64))])
        } else {
            Json::obj([("op", Json::str("cancel"))])
        };
        let _ = self.write_cmd(&cmd);
    }

    fn stream_speak(
        &mut self,
        cmd: &Json,
        req_id: u64,
        mut on_pcm_24k_mono: impl FnMut(&[u8]) -> bool,
    ) -> Result<Json, TtsWorkerErr> {
        use std::io::BufRead as _;
        self.write_cmd(cmd)?;
        let mut cancelled = false;
        loop {
            let mut resp = String::new();
            let n = self
                .stdout
                .read_line(&mut resp)
                .map_err(|e| TtsWorkerErr::Fatal(format!("streaming TTS worker read failed: {e}")))?;
            if n == 0 {
                return Err(TtsWorkerErr::Fatal("streaming TTS worker exited unexpectedly".into()));
            }
            let j = Json::parse(resp.as_bytes())
                .map_err(|e| TtsWorkerErr::Fatal(format!("streaming TTS worker invalid JSON: {e}")))?;
            match str_or(&j, "event", "") {
                "chunk" => {
                    if !cancelled {
                        if let Some(b64) = j.get("pcm_i16_24k_mono_b64").and_then(Json::as_str) {
                            if let Ok(bytes) = crate::util::base64_decode(b64) {
                                if !on_pcm_24k_mono(&bytes) {
                                    cancelled = true;
                                    self.send_cancel(req_id);
                                }
                            }
                        }
                    }
                }
                "done" => return Ok(j),
                "error" => return Err(TtsWorkerErr::said(&j)),
                _ => {
                    if j.get("ok").and_then(Json::as_bool) == Some(true) {
                        return Ok(j);
                    }
                    if j.get("error").and_then(Json::as_str).is_some() {
                        return Err(TtsWorkerErr::said(&j));
                    }
                }
            }
        }
    }

    fn kill(self) {
        use std::io::Write as _;
        if let Ok(mut stdin) = self.stdin.lock() {
            let _ = stdin.write_all(b"{\"op\":\"cancel\"}\n{\"op\":\"unload\"}\n");
            let _ = stdin.flush();
        }
        end_child(&self.child);
    }
}

fn end_child(child: &Mutex<Child>) {
    let mut child = child.lock().unwrap_or_else(|p| p.into_inner());
    let _ = child.kill();
    let _ = child.wait();
}

/// Extract raw base64 and file extension from a `data:audio/...;base64,...` URI (or raw base64).
fn split_audio_data_url(raw: &str) -> (&str, &'static str) {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some((head, b64)) = rest.split_once(";base64,") {
            let h = head.to_ascii_lowercase();
            let ext = if h.contains("mpeg") || h.contains("mp3") {
                "mp3"
            } else if h.contains("ogg") || h.contains("opus") {
                "ogg"
            } else if h.contains("flac") {
                "flac"
            } else if h.contains("mp4") || h.contains("m4a") || h.contains("aac") {
                "m4a"
            } else if h.contains("webm") {
                "webm"
            } else {
                "wav"
            };
            return (b64.trim(), ext);
        }
    }
    (trimmed, "wav")
}

/// A line to stream, as the worker's ([`stream_line`]).
struct StreamLine {
    /// Its command, but for its number (`req_id`).
    command: Vec<(String, Json)>,
    device: usize,
    voice_mode: &'static str,
}

/// `body`'s `text` as the streaming worker's line: what [`speech_request`] makes of it, so it is spoken as the same
/// request is as a file (its voice, language, seed and limits, and what it is refused for), or in the voice of the
/// recording sent with it, which only this worker clones. `None` where its model is not Qwen3-TTS, or there is none to
/// tell: a queued job's to speak, or to refuse. A voice sent with the request is written to `scratch`.
fn stream_line(cfg: &Json, root: &Path, scratch: &Path, body: &Json, text: &str) -> Option<Result<StreamLine, String>> {
    let mut asked = as_asked(body);
    crate::util::set(&mut asked, "input", Json::str(text));
    let speech = section(cfg).ok()?;
    let (name, model) = crate::media::pick_model(speech, &asked, "speech").ok()?;
    let (design, base) = (folder(root, model, "design"), folder(root, model, "base"));
    // Breeze TTS 2 (`breeze`) has no streaming worker.
    if folder(root, model, "breeze").is_some() || (design.is_none() && base.is_none()) {
        return None;
    }
    let media = cfg.get("media")?;
    let own_device = model.get("device").and_then(Json::as_i64).or_else(|| speech.get("device").and_then(Json::as_i64));
    let device = own_device.unwrap_or_else(|| crate::util::int_or(media, "device", 0)).max(0) as usize;
    let ffmpeg = config::program(root, media.get("video").map_or("ffmpeg", |v| str_or(v, "ffmpeg", "ffmpeg")));
    let line = || -> Result<StreamLine, String> {
        let (fields, voice_mode) = match recording(&asked) {
            Some(audio) => {
                let base = base.ok_or_else(|| format!("speech model {name} has no Base model folder, which a voice from a recording needs"))?;
                let (data, ext) = split_audio_data_url(audio);
                crate::media::sound_or_video(crate::util::base64_decode(data)?)?;
                let said = asked.get("voice_ref_text").or_else(|| asked.get("clone_transcript")).and_then(Json::as_str).map_or("", str::trim);
                let mut f = line_fields(cfg, scratch, &asked)?;
                f.push(("model_dir".into(), Json::str(base)));
                f.push(("language".into(), Json::str(language(&asked, "auto")?)));
                f.push(("voice_audio_b64".into(), Json::str(data)));
                f.push(("voice_audio_ext".into(), Json::str(ext)));
                if !said.is_empty() {
                    f.push(("voice_ref_text".into(), Json::str(said)));
                }
                (f, if said.is_empty() { "clone_xvector" } else { "clone_icl" })
            }
            None => {
                let (request, ..) = speech_request(cfg, root, scratch, &asked)?;
                let mode = if request.get("voice_file").is_some() {
                    "saved_voice"
                } else if asked.get("instructions").and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty()) {
                    "prompt_design"
                } else {
                    "stock_voice"
                };
                let Json::Obj(f) = request else { return Err("the speech request is not an object".into()) };
                (f, mode)
            }
        };
        let mut command: Vec<(String, Json)> = vec![
            ("op".into(), Json::str("speak")),
            ("device".into(), Json::Int(device as i64)),
            ("ffmpeg".into(), Json::str(ffmpeg.to_string_lossy())),
        ];
        // (a job's own: what it is, its words for the list, and its folder)
        command.extend(fields.into_iter().filter(|(k, _)| !matches!(k.as_str(), "kind" | "prompt" | "output_dir" | "device")));
        Ok(StreamLine { command, device, voice_mode })
    };
    Some(line())
}

/// Supervises the warm persistent `oaiy-media --serve-tts` subprocess for real-time streaming
/// 24 kHz PCM speech synthesis on `POST /v1/audio/speech`.
///
/// On the GPU media jobs use, it takes turns there as they do: a line is spoken where no job, chat or language model has
/// that GPU ([`crate::media::Media::speech_turn`]), and the worker is let go as a job or a language model starts
/// there, and where no line has come for the keep time ([`crate::media::keep_for`]).
pub struct TtsStreamManager {
    worker: std::sync::Mutex<Option<TtsWorkerProc>>,
    /// When the worker's last line ended (`None`: there is no worker, or it speaks). Beside the worker, not in it:
    /// [`Self::leave`] takes a worker that is locked for one that speaks, and the runner reads this all the time.
    idle_since: Mutex<Option<std::time::Instant>>,
    cancel_stdin: std::sync::Mutex<Option<std::sync::Arc<std::sync::Mutex<ChildStdin>>>>,
    /// The worker's process, for the studio's stop, which does not wait for the line it speaks.
    child: Mutex<Option<Arc<Mutex<Child>>>>,
    /// The studio stopped: no worker is started again.
    stopped: std::sync::atomic::AtomicBool,
    req_seq: std::sync::atomic::AtomicU64,
    /// The worker is on the GPU media jobs use, not one the settings give speech for itself.
    on_media_gpu: std::sync::atomic::AtomicBool,
    /// The worker is to go as soon as the line it speaks is done ([`Self::let_go`]).
    leaving: std::sync::atomic::AtomicBool,
    log: std::sync::Arc<crate::util::LogRing>,
}

impl TtsStreamManager {
    pub fn new(log: std::sync::Arc<crate::util::LogRing>) -> Self {
        Self {
            worker: std::sync::Mutex::new(None),
            idle_since: Mutex::new(None),
            cancel_stdin: std::sync::Mutex::new(None),
            child: Mutex::new(None),
            stopped: std::sync::atomic::AtomicBool::new(false),
            req_seq: std::sync::atomic::AtomicU64::new(0),
            on_media_gpu: std::sync::atomic::AtomicBool::new(false),
            leaving: std::sync::atomic::AtomicBool::new(false),
            log,
        }
    }

    /// Out-of-band cancel signal for any active streaming utterance. Not waited for: a line still being written to a
    /// worker that does not read yet has its input.
    pub fn cancel_active(&self) {
        use std::io::Write as _;
        if let Some(stdin) = self.cancel_stdin.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            if let Ok(mut s) = stdin.try_lock() {
                let _ = s.write_all(b"{\"op\":\"cancel\"}\n");
                let _ = s.flush();
            }
        }
    }

    /// Stop the warm streaming TTS worker and release its GPU memory, for good. One that speaks is told to stop, and is
    /// killed past a few seconds: it hears nothing while its model loads.
    pub fn shutdown(&self) {
        use std::sync::TryLockError;
        self.stopped.store(true, std::sync::atomic::Ordering::SeqCst);
        self.cancel_active();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            match self.worker.try_lock() {
                Ok(mut slot) => return self.end(&mut slot),
                Err(TryLockError::Poisoned(p)) => return self.end(&mut p.into_inner()),
                Err(TryLockError::WouldBlock) if std::time::Instant::now() >= deadline => break,
                Err(TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        }
        self.leaving.store(true, std::sync::atomic::Ordering::SeqCst);
        let child = self.child.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(child) = child {
            self.log.push("speech tts: ending the speech worker in the middle of a line");
            end_child(&child);
        }
    }

    /// The worker in `slot` ended, its GPU memory given back.
    fn end(&self, slot: &mut Option<TtsWorkerProc>) {
        *self.cancel_stdin.lock().unwrap_or_else(|p| p.into_inner()) = None;
        *self.child.lock().unwrap_or_else(|p| p.into_inner()) = None;
        *self.idle_since.lock().unwrap_or_else(|p| p.into_inner()) = None;
        if let Some(w) = slot.take() {
            w.kill();
        }
    }

    /// Release an idle warm streaming TTS worker if it shares `device` with a starting media job.
    pub fn release_if_idle_on_device(&self, device: usize) -> bool {
        if let Ok(mut guard) = self.worker.try_lock() {
            if guard.as_ref().is_some_and(|w| w.device == device) {
                self.log.push(format!("speech tts: releasing idle worker on GPU {device} to free VRAM for a media job"));
                self.end(&mut guard);
                return true;
            }
        }
        false
    }

    /// Let the worker go: now where it waits for a line, else once the line it speaks is done.
    pub(crate) fn let_go(&self, why: &str) {
        self.leaving.store(true, std::sync::atomic::Ordering::SeqCst);
        self.leave(why);
    }

    /// The worker ended where it was told to go ([`Self::let_go`]) and speaks nothing. Asked by who tells it to and
    /// again by each line as it ends, so it is missed by neither.
    fn leave(&self, why: &str) {
        use std::sync::atomic::Ordering;
        if !self.leaving.load(Ordering::SeqCst) {
            return;
        }
        if let Ok(mut guard) = self.worker.try_lock() {
            self.leaving.store(false, Ordering::SeqCst);
            if guard.is_some() {
                self.log.push(format!("speech tts: letting the speech worker go: {why}"));
                self.end(&mut guard);
            }
        }
    }

    /// Whether the worker is on the GPU media jobs use.
    pub(crate) fn on_media_gpu(&self) -> bool {
        self.on_media_gpu.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// How long the worker has waited for a line (`None`: there is none, or it speaks).
    pub(crate) fn idle_for(&self) -> Option<std::time::Duration> {
        self.idle_since.lock().unwrap_or_else(|p| p.into_inner()).map(|since| since.elapsed())
    }

    /// Stream real-time 24 kHz mono signed-16-bit LE PCM from `oaiy-media --serve-tts`, calling
    /// `on_pcm_24k_mono(&bytes)` as each codec chunk arrives (~120-200 ms first audio). Returning
    /// `false` from the callback sends an out-of-band `{"op":"cancel"}`.
    ///
    /// The sound is taken from the worker as it is made, and kept for a caller who takes it slower (a player, an avatar
    /// with much left to say): the GPU is given back once the line is made, not once it was heard.
    ///
    /// Returns `None` where a queued job is to speak it: the configured speech model is not Qwen3-TTS (e.g. Breeze
    /// TTS 2), or something else has the GPU, which a job waits for or pauses.
    pub fn stream_qwen_tts_pcm(
        &self,
        studio: &std::sync::Arc<crate::Studio>,
        body: &Json,
        text: &str,
        mut on_pcm_24k_mono: impl FnMut(&[u8]) -> bool,
    ) -> Option<Result<Json, (u16, String)>> {
        std::thread::scope(|s| {
            let (made, sound) = std::sync::mpsc::channel::<Vec<u8>>();
            let line = s.spawn(move || self.make_line(studio, body, text, |pcm| made.send(pcm.to_vec()).is_ok()));
            for pcm in sound {
                if !on_pcm_24k_mono(&pcm) {
                    // (nobody takes the next, which cancels the line)
                    break;
                }
            }
            line.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
        })
    }

    /// [`Self::stream_qwen_tts_pcm`]'s line made, its sound handed on as it comes.
    fn make_line(
        &self,
        studio: &std::sync::Arc<crate::Studio>,
        body: &Json,
        text: &str,
        on_pcm: impl FnMut(&[u8]) -> bool,
    ) -> Option<Result<Json, (u16, String)>> {
        let cfg = studio.config();
        let scratch = studio.output_root().join(".incognito").join(crate::util::random_id(""));
        let said = match stream_line(&cfg, &studio.root, &scratch, body, text) {
            Some(Ok(line)) => self.speak(studio, &cfg, &line, on_pcm),
            Some(Err(e)) => Some(Err((400, e))),
            None => None,
        };
        // (a voice sent with the request, written for the worker)
        let _ = std::fs::remove_dir_all(&scratch);
        self.leave("it was asked to go as it spoke");
        // (the runner looks after the worker's keep time, and a language model held back meanwhile)
        studio.media.wake();
        said
    }

    /// [`Self::make_line`] for the line it comes to.
    fn speak(
        &self,
        studio: &std::sync::Arc<crate::Studio>,
        cfg: &Json,
        line: &StreamLine,
        mut on_pcm: impl FnMut(&[u8]) -> bool,
    ) -> Option<Result<Json, (u16, String)>> {
        use std::sync::atomic::Ordering;
        let media = cfg.get("media")?;
        let shared = line.device == crate::util::int_or(media, "device", 0).max(0) as usize;
        // Taken before the worker and so let go after it. (On a GPU the settings give speech for itself, nothing takes turns.)
        let _turn = match shared.then(|| studio.media.speech_turn(studio, cfg)) {
            // (its voice is this worker's alone: a job would speak it in another)
            Some(None) if line.voice_mode.starts_with("clone") => {
                return Some(Err((503, "the GPU is in use, and a voice from a recording is spoken only while it is free; try again when it finishes".into())));
            }
            Some(None) => return None,
            turn => turn,
        };
        let worker_bin = config::program(&studio.root, str_or(media, "worker", "oaiy-media"));
        let req_id = self.req_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let mut command = line.command.clone();
        command.push(("req_id".into(), Json::Int(req_id as i64)));
        let command = Json::Obj(command);

        let mut slot = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        // (asked once the worker is this line's: the studio's stop ends the worker under the same lock)
        if studio.media.closed() {
            return Some(Err((503, "the studio is stopping".into())));
        }
        *self.idle_since.lock().unwrap_or_else(|p| p.into_inner()) = None;
        let was_reused = slot.as_ref().is_some_and(|w| w.worker_bin == worker_bin && w.device == line.device);
        if !was_reused {
            self.end(&mut slot);
            if shared {
                // (as a job on it has: the GPU's memory is not left to a picture worker or a plugin that waits)
                studio.media.let_go_kept("a line is spoken on this GPU");
                studio.plugins.unload_all_unloadable("speech starting on shared GPU");
            }
            if let Err(e) = self.start(&mut slot, &worker_bin, line.device, shared) {
                return Some(Err((500, e)));
            }
        }

        let mut received_any = false;
        let mut result = slot.as_mut().expect("started above").stream_speak(&command, req_id, |pcm| {
            received_any = true;
            on_pcm(pcm)
        });
        // If a cached persistent TTS worker pipe died before emitting any audio, transparently
        // respawn and retry once so real-time PCM streams never silently fail.
        if was_reused && !received_any && matches!(result, Err(TtsWorkerErr::Fatal(_))) {
            self.end(&mut slot);
            if self.start(&mut slot, &worker_bin, line.device, shared).is_ok() {
                result = slot.as_mut().expect("started above").stream_speak(&command, req_id, &mut on_pcm);
            }
        }
        *self.idle_since.lock().unwrap_or_else(|p| p.into_inner()) = slot.as_ref().map(|_| std::time::Instant::now());
        let done = match result {
            Ok(j) => j,
            Err(TtsWorkerErr::Logic(msg)) => return Some(Err((400, msg))),
            // (its worker is not kept: what it holds of the GPU is not known)
            Err(TtsWorkerErr::Gpu(msg)) => {
                self.end(&mut slot);
                return Some(Err((503, format!("the speech model could not run on GPU {}: {msg}", line.device))));
            }
            Err(TtsWorkerErr::Fatal(msg)) => {
                self.end(&mut slot);
                return Some(Err((500, msg)));
            }
        };

        Some(Ok(Json::obj([
            ("voice_mode", Json::str(line.voice_mode)),
            ("cancelled", Json::Bool(bool_or(&done, "cancelled", false))),
            ("audio_seconds", done.get("audio_seconds").cloned().unwrap_or(Json::Num(0.0))),
            ("first_chunk_ms", Json::Int(crate::util::int_or(&done, "first_chunk_ms", 0))),
            ("tts_ms", Json::Int(crate::util::int_or(&done, "total_ms", 0))),
        ])))
    }

    /// A worker started into `slot`.
    fn start(&self, slot: &mut Option<TtsWorkerProc>, bin: &Path, device: usize, on_media_gpu: bool) -> Result<(), String> {
        let w = TtsWorkerProc::spawn(bin, device, &self.log)?;
        *self.child.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&w.child));
        *self.cancel_stdin.lock().unwrap_or_else(|p| p.into_inner()) = Some(std::sync::Arc::clone(&w.stdin));
        // (asked once the stop can find it: one of the two ends it)
        if self.stopped.load(std::sync::atomic::Ordering::SeqCst) {
            self.end(&mut Some(w));
            return Err("the studio is stopping".into());
        }
        self.on_media_gpu.store(on_media_gpu, std::sync::atomic::Ordering::SeqCst);
        *slot = Some(w);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_names_speed_and_formats() {
        assert!(valid_name("Narrator 2") && valid_name("my_voice-1"));
        assert!(!valid_name("") && !valid_name("../x") && !valid_name("a/b") && !valid_name(&"x".repeat(65)));
        assert_eq!(stem("Narrator 2"), "narrator-2");
        assert_eq!(convert_args("wav", 1.0), vec!["-f", "wav"]);
        let fast = convert_args("mp3", 4.0).join(" ");
        assert!(fast.contains("atempo=2.0,atempo=2.000000") && fast.contains("libmp3lame"));
        assert!(convert_args("pcm", 0.25).join(" ").contains("atempo=0.5,atempo=0.500000"));
        assert!(FORMATS.iter().all(|(f, _)| !convert_args(f, 1.0).is_empty()));
    }

    #[test]
    fn a_breeze_model_speaks_described_and_saved_voices_and_designs_them() {
        let dir = std::env::temp_dir().join(format!("oaiy-voices-breeze-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("breeze")).unwrap();
        std::fs::create_dir_all(dir.join("voices")).unwrap();
        std::fs::write(dir.join("voices").join("chloe.json"), r#"{"oaiy_voice":1,"name":"Chloe","ref_text":"hi","ref_codes":[[1]],"speaker":[]}"#).unwrap();
        let cfg = Json::parse(format!(r#"{{"media":{{"speech":{{"models":{{"breeze":{{"breeze":"{0}/breeze"}}}},"voices_dir":"{0}/voices"}}}}}}"#, dir.to_string_lossy().replace('\\', "/")).as_bytes()).unwrap();
        let out = dir.join("out");
        // Described: the Breeze folder, its instruction, guided at 4 unless asked otherwise.
        let body = Json::obj([("input", Json::str("Hello.")), ("instructions", Json::str("a sly old fox"))]);
        let (request, name, label, _) = speech_request(&cfg, &dir, &out, &body).unwrap();
        assert_eq!((name.as_str(), label.as_str()), ("breeze", "described"));
        assert!(str_or(&request, "model_dir", "").ends_with("breeze"));
        assert_eq!(str_or(&request, "instructions", ""), "a sly old fox");
        assert_eq!(request.get("cfg_scale").and_then(Json::as_f64), Some(4.0));
        // A saved voice by name.
        let body = Json::obj([("input", Json::str("Hello.")), ("voice", Json::str("Chloe"))]);
        let (request, _, label, _) = speech_request(&cfg, &dir, &out, &body).unwrap();
        assert_eq!(label, "Chloe");
        assert!(str_or(&request, "voice_file", "").ends_with("chloe.json"));
        assert!(request.get("cfg_scale").is_none());
        // Qwen3-TTS can't speak a voice Breeze made (it has no speaker embedding).
        let qwen = Json::parse(format!(r#"{{"media":{{"speech":{{"models":{{"qwen":{{"design":"{0}/breeze","base":"{0}/breeze"}}}},"voices_dir":"{0}/voices"}}}}}}"#, dir.to_string_lossy().replace('\\', "/")).as_bytes()).unwrap();
        let body = Json::obj([("input", Json::str("Hello.")), ("voice", Json::str("Chloe"))]);
        assert!(speech_request(&qwen, &dir, &out, &body).unwrap_err().contains("Breeze"));
        // Designing a voice: Breeze on its own.
        let body = Json::obj([("name", Json::str("Fox")), ("description", Json::str("a sly old fox"))]);
        let (request, _, _) = voice_request(&cfg, &dir, &out, &body).unwrap();
        assert!(str_or(&request, "design_model_dir", "").ends_with("breeze") && str_or(&request, "base_model_dir", "").ends_with("breeze"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn voices_are_kept_listed_and_removed() {
        let dir = std::env::temp_dir().join(format!("oaiy-voices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let worker = dir.join("w.voice.json");
        std::fs::write(&worker, r#"{"oaiy_voice":1,"name":"x","description":"bright","language":"english","ref_text":"hi","ref_codes":[],"speaker":[]}"#).unwrap();
        let clip = dir.join("w.wav");
        std::fs::write(&clip, b"RIFF").unwrap();
        let kept = keep(&dir, "Narrator 2", &worker, &clip).unwrap();
        assert_eq!(str_or(&kept, "name", ""), "Narrator 2");
        assert!(voice_file(&dir, "narrator 2").is_file() && sample_file(&dir, "Narrator 2").is_file());
        assert_eq!(list(&dir).len(), 1);
        assert!(get(&dir, "Narrator 2").is_some());
        assert!(remove(&dir, "Narrator 2"));
        assert!(list(&dir).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_voice_handed_back_is_spoken_inline_and_nothing_is_kept() {
        let dir = std::env::temp_dir().join(format!("oaiy-voices-inline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("base")).unwrap();
        std::fs::create_dir_all(dir.join("design")).unwrap();
        let worker = dir.join("w.voice.json");
        std::fs::write(&worker, r#"{"oaiy_voice":1,"name":"x","language":"english","ref_text":"hi","ref_codes":[[1,2]],"speaker":[0.5]}"#).unwrap();
        let clip = dir.join("w.wav");
        std::fs::write(&clip, b"RIFFdata").unwrap();
        // Handed back: the voice with its sample inside, and the worker's files gone.
        let handed = hand_back("Gary", &worker, &clip).unwrap();
        assert!(!worker.exists() && !clip.exists() && list(&dir).is_empty());
        let voice = handed.get("voice").unwrap().clone();
        assert_eq!(str_or(&voice, "name", ""), "Gary");
        assert_eq!(handed.get("sample").and_then(|s| s.get("data")).and_then(Json::as_str), Some(crate::util::base64_encode(b"RIFFdata").as_str()));
        // Spoken inline: the Base model, prompted with the voice written for the worker (without its sample).
        let cfg = Json::parse(format!(r#"{{"media":{{"speech":{{"models":{{"tts":{{"base":"{0}/base","design":"{0}/design"}}}},"voices_dir":"{0}/voices"}}}}}}"#, dir.to_string_lossy().replace('\\', "/")).as_bytes()).unwrap();
        let mut with_sample = voice.clone();
        crate::util::set(&mut with_sample, "sample", handed.get("sample").unwrap().clone());
        let out = dir.join("out");
        let body = Json::obj([("input", Json::str("We are closing.")), ("voice", with_sample.clone())]);
        let (request, _, label, _) = speech_request(&cfg, &dir, &out, &body).unwrap();
        assert!(str_or(&request, "model_dir", "").ends_with("base"));
        let written = Json::parse(&std::fs::read(str_or(&request, "voice_file", "")).unwrap()).unwrap();
        assert!(written.get("ref_codes").is_some() && written.get("sample").is_none());
        assert_eq!(label, "Gary");
        // Its sample is a talking video's reference voice.
        let sample = inline_sample(&with_sample, &out).unwrap().unwrap();
        assert_eq!(std::fs::read(sample).unwrap(), b"RIFFdata");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// What a caller sends as a sound or a video is opened by FFmpeg, which takes a playlist (DASH, ffconcat) for what it is
    /// whatever it is called and opens the files and network shares written in it: another computer's caller, who may name no
    /// file here, could have a video of this one upscaled and sent back.
    #[test]
    fn a_playlist_sent_as_a_sound_or_a_video_is_refused() {
        use crate::media::{reference_audio, reference_video};
        let dir = std::env::temp_dir().join(format!("oaiy-media-playlist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let refused = |bytes: &[u8]| {
            let data = crate::util::base64_encode(bytes);
            let url = |kind: &str| Json::str(format!("data:{kind};base64,{data}"));
            let object = Json::obj([("data", Json::str(&data))]);
            let voice = Json::obj([("sample", object.clone())]);
            let tried = [
                reference_audio(&url("audio/wav"), &dir, false),
                reference_audio(&object, &dir, false),
                reference_video(&url("video/mp4"), &dir, false),
                reference_video(&object, &dir, false),
                inline_sample(&voice, &dir).map(|p| p.map(|p| p.to_string_lossy().into_owned())),
            ];
            let said = tried.iter().filter(|r| r.as_ref().is_err_and(|e| e.contains("not a sound or a video"))).count();
            assert!(said == 0 || said == tried.len(), "{tried:?}");
            said > 0
        };
        let tag = |len: u8| [&b"ID3\x03\0\0\0\0\0"[..], &[len], &vec![0; usize::from(len)][..]].concat();
        let playlists = [
            &b"ffconcat version 1.0\nfile private.wav\n"[..],
            b"<?xml version=\"1.0\"?><MPD><BaseURL>file://server/share/a.mp4</BaseURL></MPD>",
            b"<!--ftyp--><MPD></MPD>",
            b"\xFF\xFE<\0M\0P\0D\0>\0",
            b"\0<\0?ftyp\0?\0>\0<\0M\0P\0D\0>",
            b"#EXTM3U\n#EXTINF:2,\nprivate.ts\n",
            b"",
        ];
        for playlist in playlists {
            assert!(refused(playlist) && refused(&[&tag(0)[..], playlist].concat()) && refused(&[&tag(9)[..], &tag(20)[..], playlist].concat()), "{}", String::from_utf8_lossy(playlist));
        }
        assert!(!dir.exists(), "nothing of them is written");
        for sound in [
            &b"RIFF\x24\0\0\0WAVEfmt "[..], b"\xFF\xFB\x90\x64", b"\xFF\xF1\x50\x80", b"OggS\0", b"fLaC\0", b"\0\0\0\x20ftypM4A ", b"FORM\0\0\0\0AIFF",
            b"\x1A\x45\xDF\xA3", b"\0\0\0\x08wide", b"\x01\x20\0\0mdat",
        ] {
            assert!(!refused(sound), "{sound:?}");
        }
        // (an MP3's tag, with zeros a writer left before the sound)
        assert!(!refused(&[&tag(40)[..], b"\0\0\0\xFF\xFB\x90\x64"].concat()));
        // What else FFmpeg reads goes through, as it did before playlists were refused: a phone's AMR recording, a camera's
        // MTS and MPG, the other kinds of WAV, an MP3 cut out of a longer one or with zeros before it.
        let packets = |before: &[u8]| [before, b"G\x40\x11\x10", &[0xFF; 184], before, b"G\x40\x00\x11", &[0xFF; 184]].concat();
        for file in [
            &b"#!AMR\n\x3C\x24\x03"[..], b"#!AMR-WB\n\x44", &packets(b""), &packets(b"\x0E\xBF\x46\x22"), &packets(b"\x20\x01\x02\x03"), b"\0\0\x01\xBA\x44\0", b"\0\0\x01\xB3\x0B\0",
            b"RIFX\0\x02\xB1\x34WAVE", b"BW64\xFF\xFF\xFF\xFFWAVE", b"riff\x2E\x91\xCF\x11", b".snd\0\0\0\x20", b"FLV\x01\x05\0", b"GIF89a\xB0\0", b"\x0B\x77\x78\x62",
            b"\x38\xA2\x66\x25\x84\xC6", b"\0\0\0\0\0\xFF\xFB\x90\x64",
        ] {
            assert!(!refused(file), "{file:?}");
        }
        // ... and a playlist made to look like one of them does not.
        for playlist in [
            [&b"<!--G"[..], &[b'x'; 191], b"G--><MPD></MPD>"].concat(), [&b" \n<?G"[..], &[b'x'; 191], b"G?><MPD></MPD>"].concat(), b"\r\n<MPD></MPD>".to_vec(),
            b"\xEF\xBB\xBF<MPD></MPD>".to_vec(), b"\0\0ffconcat version 1.0\n".to_vec(), b"#EXTM3U\n".to_vec(), b"\x4C\x6F\xA7\x94\x93\x40".to_vec(),
            [&b"\x4C\x6F\xA7\x94G"[..], &[0x40; 191], b"G\x6F\x6E"].concat(),
        ] {
            assert!(refused(&playlist), "{}", String::from_utf8_lossy(&playlist));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A studio in `dir` whose speech is Qwen3-TTS, its worker a script that stands in for `oaiy-media --serve-tts`: a
    /// sample of sound and "done" for each line it is given, which it writes to `said.txt`; where a file `no-room` is,
    /// the model does not load, where `hold` is, a line goes on after its sound, and where `deaf` is, it reads nothing.
    fn streaming_studio(dir: &Path, with: impl FnOnce(&mut Json)) -> Arc<crate::Studio> {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir.join("voices")).unwrap();
        let worker = dir.join(if cfg!(windows) { "worker.cmd" } else { "worker.sh" });
        std::fs::write(&worker, if cfg!(windows) {
            concat!(
                "@echo off\r\n:next\r\nif exist \"%~dp0deaf\" goto next\r\nset \"line=\"\r\nset /p \"line=\"\r\nif not defined line exit /b 0\r\n>>\"%~dp0said.txt\" echo %line%\r\n",
                "if exist \"%~dp0no-room\" (\r\necho {\"event\":\"error\",\"stage\":\"load\",\"error\":\"it does not fit\"}\r\ngoto next\r\n)\r\n",
                "echo {\"event\":\"chunk\",\"pcm_i16_24k_mono_b64\":\"AQACAA==\"}\r\n:held\r\nif exist \"%~dp0hold\" goto held\r\necho {\"event\":\"done\",\"ok\":true,\"audio_seconds\":0.1}\r\ngoto next\r\n",
            )
        } else {
            concat!(
                "#!/bin/sh\nhere=$(dirname \"$0\")\nwhile [ -e \"$here/deaf\" ]; do sleep 0.05; done\nwhile IFS= read -r line; do\nprintf '%s\\n' \"$line\" >> \"$here/said.txt\"\n",
                "if [ -e \"$here/no-room\" ]; then echo '{\"event\":\"error\",\"stage\":\"load\",\"error\":\"it does not fit\"}'; continue; fi\n",
                "echo '{\"event\":\"chunk\",\"pcm_i16_24k_mono_b64\":\"AQACAA==\"}'\nwhile [ -e \"$here/hold\" ]; do sleep 0.05; done\necho '{\"event\":\"done\",\"ok\":true,\"audio_seconds\":0.1}'\ndone\n",
            )
        }).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut c = config::default_json();
        let media = crate::models::registry::obj_mut(&mut c, &["media"]).unwrap();
        crate::util::set(media, "worker", Json::str(worker.to_string_lossy()));
        crate::util::set(media, "output_dir", Json::str(dir.join("out").to_string_lossy()));
        let at = dir.to_string_lossy().replace('\\', "/");
        crate::util::set(media, "speech", Json::parse(format!(r#"{{"enabled":true,"models":{{"tts":{{"base":"{at}/base","design":"{at}/design"}}}},"voices_dir":"{at}/voices"}}"#).as_bytes()).unwrap());
        let llm = crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap();
        for key in ["server", "server_webgpu"] {
            crate::util::set(llm, key, Json::str(dir.join("no-such-llm-server").to_string_lossy()));
        }
        with(&mut c);
        config::validate(&c).unwrap();
        Arc::new(crate::Studio::for_test(dir, c))
    }

    /// `body`'s line streamed: how it came out, and the sound's bytes.
    fn stream(studio: &Arc<crate::Studio>, body: &str) -> (Option<Result<Json, (u16, String)>>, usize) {
        let body = Json::parse(body.as_bytes()).unwrap();
        let mut heard = 0;
        let said = studio.tts_stream.stream_qwen_tts_pcm(studio, &body, str_or(&body, "input", ""), |pcm| {
            heard += pcm.len();
            true
        });
        (said, heard)
    }

    /// The stand-in worker's line held up (`hold`) until this is dropped.
    struct Held(PathBuf);

    impl Held {
        fn new(dir: &Path) -> Self {
            std::fs::write(dir.join("hold"), "").unwrap();
            Self(dir.join("hold"))
        }
    }

    impl Drop for Held {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The last line the stand-in worker was given.
    fn last_said(dir: &Path) -> Json {
        let said = std::fs::read_to_string(dir.join("said.txt")).unwrap();
        Json::parse(said.lines().rfind(|l| l.contains("\"speak\"")).expect("a line was spoken").trim().as_bytes()).unwrap()
    }

    fn has_worker(studio: &crate::Studio) -> bool {
        studio.tts_stream.worker.lock().unwrap().is_some()
    }

    /// A line streamed as it is spoken is in the voice, the language and the length the same request gives as a file.
    #[test]
    fn a_streamed_line_is_spoken_as_the_same_request_is_as_a_file() {
        let dir = std::env::temp_dir().join(format!("oaiy-speech-same-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let voice = r#"{"oaiy_voice":1,"name":"Marie","language":"french","ref_text":"hi","ref_codes":[[1]],"speaker":[0.5]}"#;
        std::fs::write(voice_file(&dir.join("voices"), "Marie"), voice).unwrap();
        for body in [
            r#"{"input":"Hello.","seed":7}"#.to_string(),
            r#"{"input":"Hello.","seed":7,"voice":"onyx","max_seconds":9}"#.to_string(),
            r#"{"input":"Hello.","seed":7,"instructions":"a sly old fox","language":"English"}"#.to_string(),
            r#"{"input":"Hello.","seed":7,"voice_prompt":"a sly old fox"}"#.to_string(),
            r#"{"input":"Hello.","seed":7,"voice":"Marie"}"#.to_string(),
            format!(r#"{{"input":"Hello.","seed":7,"voice":{voice}}}"#),
        ] {
            let asked = Json::parse(body.as_bytes()).unwrap();
            let (file, ..) = speech_request(&studio.config(), &studio.root, &dir.join("file"), &asked).unwrap();
            let (said, heard) = stream(&studio, &body);
            assert!(said.unwrap().is_ok() && heard == 4, "{body}");
            let streamed = last_said(&dir);
            for key in ["text", "seed", "device", "model_dir", "language", "instructions", "max_seconds"] {
                assert_eq!(streamed.get(key).map(Json::to_json), file.get(key).map(Json::to_json), "{key} of {body}");
            }
            assert_eq!(streamed.get("voice_file").is_some(), file.get("voice_file").is_some(), "{body}");
            if body.contains("ref_codes") {
                let given = PathBuf::from(str_or(&streamed, "voice_file", ""));
                assert!(!given.exists(), "a voice sent with the request is not kept: {}", given.display());
            }
        }
        // What the file is refused for, the stream is too, in the same words, and nothing is spoken.
        let before = std::fs::read_to_string(dir.join("said.txt")).unwrap();
        for body in [
            r#"{"input":"Hello.","voice":"Mary"}"#.to_string(),
            r#"{"input":"Hello.","language":"no such-language"}"#.to_string(),
            format!(r#"{{"input":"Hello.","instructions":"{}"}}"#, "x".repeat(4001)),
            format!(r#"{{"input":"{}"}}"#, "x".repeat(20_001)),
        ] {
            let why = speech_request(&studio.config(), &studio.root, &dir.join("file"), &Json::parse(body.as_bytes()).unwrap()).unwrap_err();
            let (said, _) = stream(&studio, &body);
            assert_eq!(said.unwrap().unwrap_err(), (400, why));
        }
        // (nor is a playlist sent as a voice's recording, which FFmpeg would open the files of)
        let playlist = crate::util::base64_encode(b"ffconcat version 1.0\nfile private.wav\n");
        let (said, _) = stream(&studio, &format!(r#"{{"input":"Hello.","voice_audio":"data:audio/wav;base64,{playlist}"}}"#));
        assert!(said.unwrap().is_err_and(|(status, why)| status == 400 && why.contains("not a sound or a video")));
        assert_eq!(std::fs::read_to_string(dir.join("said.txt")).unwrap(), before);
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A line is streamed only where the media GPU is free: a job on it, one waiting for it, a chat on it or a language
    /// model there has it queued as any speech is, which waits for the chats and pauses the language model.
    #[test]
    fn a_line_streams_only_while_the_gpu_is_free() {
        let dir = std::env::temp_dir().join(format!("oaiy-speech-turn-{}", std::process::id()));
        // (the language model takes turns with media whichever GPU it is on: the default settings name none)
        let studio = streaming_studio(&dir, |c| crate::util::set(crate::models::registry::obj_mut(c, &["media"]).unwrap(), "llm_policy", Json::str("pause_llm")));
        let line = r#"{"input":"Hello.","voice":"alloy"}"#;
        let queued = |why: &str| assert!(stream(&studio, line).0.is_none() && !has_worker(&studio), "{why}");
        studio.media.broker.lock().unwrap().media = true;
        queued("a media job holds the GPU");
        // (a voice from a recording is the streaming worker's alone: said to be busy, not spoken in another voice)
        let (said, heard) = stream(&studio, r#"{"input":"Hello.","voice_audio":"data:audio/wav;base64,UklGRg=="}"#);
        assert!(matches!(said, Some(Err((503, _)))) && heard == 0);
        studio.media.broker.lock().unwrap().media = false;
        studio.media.broker.lock().unwrap().waiting_media = true;
        queued("a media job waits for the GPU");
        studio.media.broker.lock().unwrap().waiting_media = false;
        let chat = studio.media.chat_lease(true, std::time::Duration::ZERO).unwrap();
        queued("a chat's model shares the GPU");
        drop(chat);
        studio.llm.set_paused(true);
        queued("the language model waits to come back to the GPU");
        studio.llm.set_paused(false);
        assert!(stream(&studio, line).0.unwrap().is_ok() && has_worker(&studio));
        studio.shutdown();
        assert!(!has_worker(&studio));
        assert!(stream(&studio, line).0.is_none_or(|said| said.is_err()) && !has_worker(&studio), "nothing is started once the studio stopped");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// While a line is spoken, a chat whose model shares the GPU waits for it and a media job does not start; the speech
    /// worker is let go as a language model starts there, one that starts meanwhile once the line is done.
    #[test]
    fn a_language_model_and_a_job_wait_for_a_line_and_have_the_worker_let_go() {
        use std::time::Duration;
        let dir = std::env::temp_dir().join(format!("oaiy-speech-lets-go-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let line = Json::parse(br#"{"input":"Hello.","voice":"alloy"}"#).unwrap();
        assert!(stream(&studio, &line.to_json()).0.unwrap().is_ok() && has_worker(&studio));
        studio.media.let_go_local();
        assert!(!has_worker(&studio), "the language model starts with the speech model's memory free");
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || Arc::clone(&runner.media).run(&runner));
        let mut asked = 0;
        let mut speaking = Some(Held::new(&dir));
        let said = studio.tts_stream.stream_qwen_tts_pcm(&studio, &line, "Hello.", |_| {
            let _done = speaking.take();
            asked += 1;
            assert!(studio.media.chat_lease(true, Duration::from_millis(20)).is_err(), "the chat waits for the line");
            assert!(studio.media.chat_lease(false, Duration::ZERO).is_ok(), "one on another GPU does not");
            let picture = Json::parse(br#"{"prompt":"a","architecture":"sdxl"}"#).unwrap();
            let job = studio.media.submit(crate::media::Kind::Image, picture, "anime".into(), "1x1".into(), 1, 0.0, 8, None);
            std::thread::sleep(Duration::from_millis(300));
            let (waits, runs) = { let b = studio.media.broker.lock().unwrap(); (b.waiting_media, b.media) };
            assert!(waits && !runs, "the job waits for the line");
            assert!(studio.media.cancel(&job.id));
            studio.media.let_go_local();
            true
        });
        assert!(said.unwrap().is_ok() && asked == 1, "the line was spoken to its end");
        assert!(!has_worker(&studio), "asked to go as it spoke, it goes once the line is done");
        assert!(studio.media.chat_lease(true, Duration::from_secs(5)).is_ok());
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The studio stops within seconds while a line waits for a caller who stopped reading, or for its model to load: the
    /// worker is killed then, and none is started in its place.
    #[test]
    fn the_studio_stops_without_waiting_for_a_line_that_is_held_up() {
        use std::time::{Duration, Instant};
        let dir = std::env::temp_dir().join(format!("oaiy-speech-held-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let line = Json::parse(br#"{"input":"Hello.","voice":"alloy"}"#).unwrap();
        let (told, heard) = std::sync::mpsc::channel();
        let (read_on, held) = std::sync::mpsc::channel::<()>();
        // (and the worker hears nothing meanwhile)
        let _loading = Held::new(&dir);
        std::thread::scope(|s| {
            let (studio, line) = (&studio, &line);
            let speaking = s.spawn(move || {
                studio.tts_stream.stream_qwen_tts_pcm(studio, line, "Hello.", |_| {
                    told.send(()).unwrap();
                    let _ = held.recv_timeout(Duration::from_secs(9));
                    true
                })
            });
            heard.recv_timeout(Duration::from_secs(10)).unwrap();
            let asked = Instant::now();
            studio.shutdown();
            assert!(asked.elapsed() < Duration::from_secs(6), "the stop waited {:?} for the caller", asked.elapsed());
            drop(read_on);
            let _ = speaking.join().unwrap();
        });
        assert!(!has_worker(&studio));
        let mut slot = studio.tts_stream.worker.lock().unwrap();
        let program = PathBuf::from(str_or(studio.config().get("media").unwrap(), "worker", ""));
        assert!(studio.tts_stream.start(&mut slot, &program, 0, true).is_err() && slot.is_none(), "no worker outlives the studio");
        drop(slot);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stop is not held up by a worker that does not read what it is given yet (its program is still being loaded): a
    /// line with a recording in it is more than its pipe holds.
    #[test]
    fn the_studio_stops_while_a_worker_has_not_read_its_line() {
        use std::time::{Duration, Instant};
        let dir = std::env::temp_dir().join(format!("oaiy-speech-deaf-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        std::fs::write(dir.join("deaf"), "").unwrap();
        let recording = crate::util::base64_encode(&[&b"RIFF"[..], &[0; 400_000]].concat());
        let line = format!(r#"{{"input":"Hello.","voice_audio":"data:audio/wav;base64,{recording}"}}"#);
        std::thread::scope(|s| {
            let speaking = s.spawn(|| stream(&studio, &line).0);
            while studio.tts_stream.child.lock().unwrap().is_none() {
                std::thread::sleep(Duration::from_millis(10));
            }
            std::thread::sleep(Duration::from_millis(300));
            let asked = Instant::now();
            let stop = s.spawn(|| studio.shutdown());
            while !stop.is_finished() && asked.elapsed() < Duration::from_secs(6) {
                std::thread::sleep(Duration::from_millis(20));
            }
            let stopped = stop.is_finished();
            let _ = std::fs::remove_file(dir.join("deaf"));
            assert!(stopped, "the stop waited for the worker to read");
            assert!(speaking.join().unwrap().unwrap().is_err());
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The GPU is a line's while it is made, not while it is listened to: a chat for the GPU does not wait for a caller
    /// who plays the sound as it comes.
    #[test]
    fn a_line_heard_slowly_does_not_hold_the_gpu() {
        use std::time::Duration;
        let dir = std::env::temp_dir().join(format!("oaiy-speech-slow-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let line = Json::parse(br#"{"input":"Hello.","voice":"alloy"}"#).unwrap();
        let mut heard = 0;
        let said = studio.tts_stream.stream_qwen_tts_pcm(&studio, &line, "Hello.", |pcm| {
            assert!(studio.media.chat_lease(true, Duration::from_secs(3)).is_ok(), "the chat waits for the listener");
            heard += pcm.len();
            true
        });
        assert!(said.unwrap().is_ok() && heard == 4, "all of it is heard");
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A chat that waits for the line being spoken goes before the next one: callers whose lines overlap do not hold it
    /// back for as long as they speak.
    #[test]
    fn lines_that_overlap_do_not_hold_a_chat_back() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;
        let dir = std::env::temp_dir().join(format!("oaiy-speech-overlap-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let (over, lines) = (AtomicBool::new(false), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| while !over.load(Ordering::SeqCst) {
                    match stream(&studio, r#"{"input":"Hello.","voice":"alloy"}"#).0 {
                        Some(said) => { said.unwrap(); lines.fetch_add(1, Ordering::SeqCst); }
                        // (a queued job's to speak, once the chat is done)
                        None => std::thread::sleep(Duration::from_millis(5)),
                    }
                });
            }
            while lines.load(Ordering::SeqCst) < 6 {
                std::thread::sleep(Duration::from_millis(5));
            }
            let chat = studio.media.chat_lease(true, Duration::from_secs(4)).map(drop);
            // (and they speak on after it)
            let before = lines.load(Ordering::SeqCst);
            let until = std::time::Instant::now() + Duration::from_secs(5);
            while lines.load(Ordering::SeqCst) == before && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(5));
            }
            let after = lines.load(Ordering::SeqCst);
            over.store(true, Ordering::SeqCst);
            assert_eq!(chat, Ok(()));
            assert!(after > before);
        });
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A worker that is waiting is let go though the runner looks at how long it has waited at that moment: a language
    /// model would load beside it.
    #[test]
    fn a_waiting_worker_told_to_go_is_never_missed() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = std::env::temp_dir().join(format!("oaiy-speech-missed-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        let over = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| while !over.load(Ordering::SeqCst) {
                std::hint::black_box(studio.tts_stream.idle_for());
                std::thread::yield_now();
            });
            let mut missed = 0;
            for _ in 0..15 {
                assert!(stream(&studio, r#"{"input":"Hello.","voice":"alloy"}"#).0.unwrap().is_ok());
                studio.tts_stream.let_go("asked");
                missed += usize::from(has_worker(&studio));
            }
            over.store(true, Ordering::SeqCst);
            assert_eq!(missed, 0, "of 15");
        });
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A speech worker no line has come to for the keep time (`media.keep_minutes`) gives its memory back.
    #[test]
    fn a_speech_worker_waiting_past_the_keep_time_is_let_go() {
        let dir = std::env::temp_dir().join(format!("oaiy-speech-idle-{}", std::process::id()));
        let studio = streaming_studio(&dir, |c| crate::util::set(crate::models::registry::obj_mut(c, &["media"]).unwrap(), "keep_minutes", Json::Num(0.02)));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || Arc::clone(&runner.media).run(&runner));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(stream(&studio, r#"{"input":"Hello.","voice":"alloy"}"#).0.unwrap().is_ok());
        assert!(has_worker(&studio), "kept for the next line");
        let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
        while has_worker(&studio) {
            assert!(std::time::Instant::now() < until, "the speech worker kept its memory");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A model that does not load is not the request's fault: 503, and its worker is not kept.
    #[test]
    fn a_speech_model_that_does_not_load_is_a_503_and_leaves_no_worker() {
        let dir = std::env::temp_dir().join(format!("oaiy-speech-load-{}", std::process::id()));
        let studio = streaming_studio(&dir, |_| {});
        std::fs::write(dir.join("no-room"), "").unwrap();
        let line = r#"{"input":"Hello.","voice":"alloy"}"#;
        let (status, why) = stream(&studio, line).0.unwrap().unwrap_err();
        assert!(status == 503 && why.contains("it does not fit"), "{status}: {why}");
        assert!(!has_worker(&studio));
        std::fs::remove_file(dir.join("no-room")).unwrap();
        assert!(stream(&studio, line).0.unwrap().is_ok(), "the next line has a worker of its own");
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
