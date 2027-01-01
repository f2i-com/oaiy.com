//! Image and video jobs: validated into worker requests when submitted, run one
//! at a time by `oaiy-media` (a subprocess, so its exit returns every byte of
//! VRAM), with progress read from the worker's event lines.
//!
//! Weight residency is the worker's: each job carries `memory`
//! (auto|gpu|ram|ssd), `ram_gb` and `vram_gb`, and the worker places every block
//! of the model on the GPU, in RAM or on the SSD accordingly. The studio decides
//! only what a job may use and whether the LLM must leave the GPU first.
//!
//! On a Mac whose eGPU runs OAIY's engine, a Qwen Image picture is made on the
//! card instead ([`on_card`]): the card is lent to the worker (`crate::llm::egpu`),
//! its language model paused, until the queue is empty. This computer's GPU and
//! language model are left alone; a picture the card fails is made here.


// The jobs other than pictures and video, each made into the worker's request: picture tools, songs, sound effects,
// speech, 3D models.
pub(crate) mod model3d;
pub(crate) mod music;
pub(crate) mod picture;
pub(crate) mod sound;
pub(crate) mod speech;

pub mod pins;

use crate::config::{self, VIDEO_FAMILIES};
use crate::util::{base64_decode, bool_or, int_or, now, num_or, random_id, str_or, LogRing};
use oaiy_engine::json::Json;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    /// Text to speech, and designing a voice to save.
    Speech,
    /// Songs, and making the music model's smaller copy.
    Music,
    /// Sound effects from a description.
    Sound,
    /// A 3D model from a picture.
    Model3d,
    /// A picture's background removed, or the picture made larger.
    Picture,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::Video => "video",
            Kind::Speech => "speech",
            Kind::Music => "music",
            Kind::Sound => "sound",
            Kind::Model3d => "model3d",
            Kind::Picture => "picture",
        }
    }
}

/// A stage a job went through: its name, when it began (seconds after the job started) and the memory its device had
/// in use then (MB), where that could be read.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub name: String,
    pub at: f64,
    pub memory_mb: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: String,
    pub kind: Kind,
    /// queued | in_progress | completed | failed | cancelled
    pub status: String,
    pub progress: f64,
    pub stage: String,
    pub created_at: u64,
    pub completed_at: Option<u64>,
    pub prompt: String,
    pub model: String,
    pub size: String,
    /// Clip length in seconds, for videos.
    pub seconds: f64,
    pub n: usize,
    pub request: Json,
    pub result: Json,
    pub files: Vec<PathBuf>,
    pub preview: Option<PathBuf>,
    pub error: Option<String>,
    cancel: Arc<AtomicBool>,
    /// Incognito: hidden from lists and logs; its folder is deleted after
    /// delivery or at `expires_at`.
    pub incognito: bool,
    /// The job's private folder (incognito only), removed with the job.
    pub scratch: Option<PathBuf>,
    pub expires_at: Option<u64>,
    /// Deleted while running: forget it as soon as it stops.
    forget: bool,
    /// When it was queued and when it started; the stages it went through ([`Stage`]), each as it began.
    queued: std::time::Instant,
    started: Option<std::time::Instant>,
    pub stages: Vec<Stage>,
    /// Where it ran: `egpu` (a Mac's eGPU), or this computer's GPU `gpu{n}`.
    pub device: Option<String>,
    /// Its models let go as soon as it is done, not kept for the next (`release`: a flow's last picture).
    pub release: bool,
}

impl Job {
    /// A video's length: the clip made, once there is one. A soundtrack sets
    /// the length only as the worker reads it, so the planned one is an estimate.
    pub fn clip_seconds(&self) -> f64 {
        match (self.result.get("frames").and_then(Json::as_f64), self.result.get("fps").and_then(Json::as_f64)) {
            (Some(frames), Some(fps)) if fps > 0.0 => frames / fps,
            _ => self.seconds,
        }
    }

    pub fn finished(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }

    /// Its stage as it is now, noted as the next it went through (from when it started; a stage before it starts is
    /// its waiting in the queue, not noted).
    fn note_stage(&mut self) {
        let Some(started) = self.started else { return };
        self.stages.push(Stage { name: self.stage.clone(), at: started.elapsed().as_secs_f64(), memory_mb: None });
    }

    /// How long it waited and each stage took, its device, and the most memory that device had in use at a stage's
    /// start: `{queue_seconds, stages: [{stage, seconds, memory_mb}], total_seconds, device, peak_memory_mb}`. A stage
    /// still running counts to now.
    pub fn timings(&self) -> Json {
        let Some(started) = self.started else { return Json::Null };
        let queue = started.saturating_duration_since(self.queued).as_secs_f64();
        let ends: Vec<f64> = self.stages.iter().skip(1).map(|s| s.at).chain(std::iter::once(if self.finished() { self.stages.last().map_or(0., |s| s.at) } else { started.elapsed().as_secs_f64() })).collect();
        let round = |v: f64| Json::Num((v * 1000.).round() / 1000.);
        let stages: Vec<Json> = self.stages.iter().zip(&ends).filter(|(s, _)| !(self.finished() && std::ptr::eq(*s, self.stages.last().unwrap_or(s)))).map(|(s, end)| {
            Json::obj([("stage", Json::str(&s.name)), ("seconds", round((end - s.at).max(0.))), ("memory_mb", s.memory_mb.map_or(Json::Null, Json::Int))])
        }).collect();
        let total = ends.last().copied().unwrap_or(0.);
        let peak = self.stages.iter().filter_map(|s| s.memory_mb).max();
        Json::obj([
            ("queue_seconds", round(queue)),
            ("stages", Json::Arr(stages)),
            ("total_seconds", round(total)),
            ("device", self.device.as_deref().map_or(Json::Null, Json::str)),
            ("peak_memory_mb", peak.map_or(Json::Null, Json::Int)),
        ])
    }

    pub fn to_json(&self, output_root: &Path) -> Json {
        let urls = |files: &[PathBuf]| Json::Arr(files.iter().filter_map(|f| file_url(output_root, f)).map(Json::str).collect());
        Json::obj([
            ("id", Json::str(&self.id)),
            ("kind", Json::str(self.kind.name())),
            ("status", Json::str(&self.status)),
            ("progress", Json::Num((self.progress * 10.0).round() / 10.0)),
            ("stage", Json::str(&self.stage)),
            ("created_at", Json::Int(self.created_at as i64)),
            ("completed_at", self.completed_at.map_or(Json::Null, |t| Json::Int(t as i64))),
            ("prompt", Json::str(&self.prompt)),
            ("model", Json::str(&self.model)),
            ("size", Json::str(&self.size)),
            ("n", Json::Int(self.n as i64)),
            ("files", urls(&self.files)),
            ("preview", self.preview.as_ref().and_then(|p| file_url(output_root, p)).map_or(Json::Null, Json::str)),
            ("error", self.error.as_ref().map_or(Json::Null, Json::str)),
            ("residency", self.result.get("residency").cloned().unwrap_or(Json::Null)),
            ("seconds_taken", self.result.get("seconds").cloned().unwrap_or(Json::Null)),
            ("timings", self.timings()),
            ("seconds", match self.kind {
                Kind::Video => Json::Num(self.clip_seconds()),
                Kind::Speech | Kind::Music | Kind::Sound => self.result.get("duration").cloned().unwrap_or(Json::Null),
                Kind::Image | Kind::Model3d | Kind::Picture => Json::Null,
            }),
            // What a viewer needs to reproduce it; never paths or references.
            ("settings", Json::obj(["seed", "steps", "memory", "cfg", "negative_prompt", "fps", "frames", "lyrics"].map(|k| (k, self.request.get(k).cloned().unwrap_or(Json::Null))))),
        ])
    }
}

/// `/files/...` for a file under the output root (forward slashes, no escape).
pub fn file_url(root: &Path, file: &Path) -> Option<String> {
    let rel = file.strip_prefix(root).ok()?;
    let parts: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    if parts.iter().any(|p| p == ".." || p.contains(['?', '#'])) {
        return None;
    }
    Some(format!("/files/{}", parts.join("/")))
}

/// The file a `/files/...` path names, if it stays under `root` (links included).
pub fn resolve_file(root: &Path, rel: &str) -> Option<PathBuf> {
    let rel = oaiy_engine::http::percent_decode(rel);
    // Plain names separated by `/` only. A backslash, drive or UNC prefix would
    // make `join` replace the root (on Windows `\\\\host\\share` then opens over
    // SMB and hands the machine's NTLM hash to that host) before any check runs.
    let parts: Vec<&str> = rel.split('/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() || parts.iter().any(|p| matches!(*p, "." | "..") || p.contains(['\\', ':', '\0'])) {
        return None;
    }
    let root = root.canonicalize().ok()?;
    let mut joined = root.clone();
    for p in &parts {
        joined.push(p);
    }
    let path = joined.canonicalize().ok()?;
    (path.starts_with(&root) && path.is_file()).then_some(path)
}

/// How media shares the GPU with chat: while a media job holds a device the LLM
/// also uses, the LLM is stopped, so new chat requests wait (bounded) and a job
/// waits for chats already running to end. A line streamed as it is spoken
/// ([`Media::speech_turn`]) starts beside neither, and both wait for it to end.
struct Broker {
    chats: usize,
    media: bool,
    waiting_media: bool,
    speaking: usize,
    /// Those of `chats` that are live conversations ([`ChatLease::conversation`]): a job waits for one however long it
    /// is, and holds no other chat back meanwhile.
    live: usize,
    /// The chats held back by any of these: the next line waits for them.
    waiting_chats: usize,
}

/// The image worker kept between pictures (`oaiy-media --serve`), on the eGPU's card or on this computer's GPU: it keeps
/// the models a job loaded for the next that names the same files (a Qwen Image picture's 5 s of loading on the card;
/// on an NVIDIA A2 in a Thunderbolt enclosure, 12 s of a 1024x1024 picture's 118; a 4-bit MOSS-Image distillation's
/// picture 7.6 s on the card where it took 24). On the card it is let go when no picture has come for the keep time
/// ([`keep_for`]), when a chat waits for the card, or when the card is not lent any more; on this computer's GPU when no
/// picture has come for as long, at once where a language model there runs or waits to come back, and whenever one
/// starts ([`Media::let_go_local`]).
struct Serving {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    /// Its answers (standard output's lines) and its events (standard error's), as they come. Taken by the job it is
    /// doing for as long as it does it ([`Media::serve_job`]), which holds none of this meanwhile: the view of what is
    /// loaded, and a pin or an unpin, do not wait for a picture to be made.
    said: Option<std::sync::mpsc::Receiver<Said>>,
    /// Doing a job: one making a picture is let go after it ([`Media::let_go_local`]), and is the job's to see end.
    busy: bool,
    /// The program and the card's socket it was started for (`local` for this computer's GPU).
    key: String,
    /// It is on this computer's GPU, not the eGPU's card.
    local: bool,
    /// When its last job ended.
    idle_since: std::time::Instant,
    /// The models it keeps loaded, with their families (a job's `architecture`): MOSS-Image's and FLUX 3 Image Klein's
    /// side by side, Qwen Image's alone. Its device: `egpu`, `gpu{n}`.
    models: Vec<(String, String)>,
    device: String,
}

enum Said {
    Answer(String),
    Event(String),
    Gone,
}

/// The longest answer a worker gives (a line of standard output, or a worker's whole output): past it, it is read on
/// and let go.
const ANSWER_LIMIT: u64 = 8 << 20;
/// The longest event line (standard error's) passed on whole: a longer one, a progress bar redrawn in place, comes in
/// pieces.
const EVENT_LIMIT: u64 = 64 << 10;

/// Each line of a worker's pipe to `each`, as it comes, until the pipe ends. Read as bytes, a line that is not UTF-8 (a
/// driver's, a progress bar's) passed on as near as it can be: read as text, the first such line ended the reading,
/// the pipe filled, and the worker waited on its next word for ever. A line longer than `longest` comes in pieces; once
/// `each` wants no more (its listener gone) the rest is read and let go, for the same reason.
fn each_line(pipe: impl Read, longest: u64, mut each: impl FnMut(String) -> bool) {
    let (mut reader, mut line, mut listening) = (BufReader::new(pipe), Vec::new(), true);
    while reader.by_ref().take(longest).read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
        if listening {
            listening = each(String::from_utf8_lossy(&line).trim_end_matches(['\r', '\n']).to_string());
        }
        line.clear();
    }
}

/// What a kept worker said since it was last heard, let go: whether its answers still come (false once its standard
/// output has ended, or where they are not to be had).
fn drain(said: Option<&std::sync::mpsc::Receiver<Said>>) -> bool {
    let Some(said) = said else { return false };
    loop {
        match said.try_recv() {
            Ok(Said::Gone) | Err(std::sync::mpsc::TryRecvError::Disconnected) => return false,
            Ok(_) => {}
            Err(std::sync::mpsc::TryRecvError::Empty) => return true,
        }
    }
}

/// The media jobs that may wait in the queue: past it a request is refused (`503`, try again), not queued.
pub const MAX_QUEUED: usize = 32;

/// The picture worker kept between pictures, as `crate::resources` shows it.
pub struct KeptWorker {
    /// The models it keeps loaded.
    pub models: Vec<String>,
    pub device: String,
    pub idle_seconds: f64,
    pub pid: u32,
}

/// How long the kept image worker (and the lent card) waits for another picture, unless the settings say
/// (`media.keep_minutes`).
const KEEP_CARD: Duration = Duration::from_secs(120);

/// How long the kept image worker (and the lent card) waits for another picture: `media.keep_minutes` (0: it is let go
/// after each), else [`KEEP_CARD`].
pub fn keep_for(cfg: &Json) -> Duration {
    cfg.get("media").and_then(|m| m.get("keep_minutes")).and_then(Json::as_f64).filter(|m| m.is_finite() && *m >= 0.).map_or(KEEP_CARD, |m| Duration::from_secs_f64(m * 60.))
}

/// How long a media job waits for the chats on its GPU ([`Media::take_gpu`]), and what it says it waits for meanwhile.
const CHATS_WAIT: Duration = Duration::from_secs(10 * 60);
const WAITS_FOR_A_CALL: &str = "waiting for a live call to end";
const WAITS_FOR_A_REPLY: &str = "waiting for a reply to end";
const WAITS_FOR_SPEECH: &str = "waiting for speech to end";

pub struct Media {
    serving: Mutex<Option<Serving>>,
    jobs: Mutex<VecDeque<Job>>,
    changed: Condvar,
    broker: Mutex<Broker>,
    broker_changed: Condvar,
    queue_signal: Condvar,
    pub log: Arc<LogRing>,
    /// When a job of a worker of its own (not the kept one's) last ended on the card: the card is kept for another
    /// for the keep time ([`keep_for`]), as the kept worker keeps it for a picture (each lending's end loads the language
    /// model again).
    card_used: Mutex<Option<std::time::Instant>>,
    /// Reads a device's memory in use for the jobs' stages ([`Media::set_memory_probe`]).
    memory_probe: Mutex<Option<Arc<dyn Fn(&str) -> Option<i64> + Send + Sync>>>,
    /// The picture worker and the lent card let go as soon as the queue is empty, not kept for the keep time: a job
    /// asked (`release`), or someone did (`POST /api/resources/release`). Cleared as the next job starts.
    releasing: AtomicBool,
    /// Where each pinned picture model stands ([`pins`]).
    pins: Mutex<pins::States>,
    /// Stopped for good, as the studio stops ([`Media::close`]): no job is started or queued after it, no worker is
    /// started, and nothing media stopped is brought back (the language model it paused, the card it was lent). The
    /// runner ends, and the pins' keeper with it: each held the studio, and an update found the engines' programs still
    /// running after OAIY had stopped them (on Windows the installer cannot replace them).
    closed: AtomicBool,
    /// Why the pinned picture models are not loaded again by themselves: a GPU fault ([`Media::hold_pins`]). Until a
    /// person pins or unpins one ([`Media::pins_asked`]), or the studio starts again: a driver that reset is given no
    /// more work that boot but by a person.
    pins_held: Mutex<Option<String>>,
    /// The times the kept picture worker was found to have ended by itself (it crashed) since a person last pinned or
    /// unpinned a model: past one, what it kept is not loaded again by itself ([`pins::tend`]). A worker that crashes
    /// as it waits was loaded again within 3 s, for ever.
    ended_by_itself: std::sync::atomic::AtomicU32,
    /// The worker that speaks lines as they are streamed (the studio's `tts_stream`): let go with the kept picture
    /// worker as a language model starts, and by the runner where no line has come for the keep time.
    pub(crate) speech_stream: Arc<speech::TtsStreamManager>,
}

/// The media GPU for a line streamed as it is spoken ([`Media::speech_turn`]); released on drop.
pub(crate) struct SpeechTurn<'a>(&'a Media);

impl Drop for SpeechTurn<'_> {
    fn drop(&mut self) {
        self.0.broker.lock().unwrap_or_else(|p| p.into_inner()).speaking -= 1;
        self.0.broker_changed.notify_all();
    }
}

/// A chat request's hold on the LLM; released on drop.
pub struct ChatLease<'a> {
    media: &'a Media,
    /// Its model shares the media GPU.
    exclusive: bool,
    /// A live conversation's, counted in [`Broker::live`].
    live: bool,
}

impl ChatLease<'_> {
    /// A live conversation's hold (a call answered by the model that hears and speaks): it lasts as long as the call
    /// does, and a media job waits for its end with no limit. The limit for chats, which is for a reply whose reader has
    /// gone, stopped the model under a caller ten minutes into a call.
    pub fn conversation(mut self) -> Self {
        if self.exclusive && !self.live {
            self.live = true;
            self.media.broker.lock().unwrap_or_else(|p| p.into_inner()).live += 1;
            // (the job that waits says so, and the chats it held back go on)
            self.media.broker_changed.notify_all();
        }
        self
    }
}

impl Drop for ChatLease<'_> {
    fn drop(&mut self) {
        let mut b = self.media.broker.lock().unwrap_or_else(|p| p.into_inner());
        if self.exclusive {
            b.chats -= 1;
        }
        if self.live {
            b.live -= 1;
        }
        self.media.broker_changed.notify_all();
    }
}

fn gib_field(request: Option<&Json>, section: &Json, model: &Json, key: &str, max: i64) -> Result<Option<i64>, String> {
    // The section value is the cap; the model may lower it; a request may ask for less.
    let cap = section.get(key).and_then(Json::as_i64).map(|n| n.clamp(0, max));
    let base = model.get(key).and_then(Json::as_i64).map(|n| n.clamp(0, cap.unwrap_or(max))).or(cap);
    match request.and_then(|r| r.get(key)) {
        None | Some(Json::Null) => Ok(base),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| format!("{key} must be an integer"))?;
            let limit = cap.unwrap_or(max);
            if !(0..=limit).contains(&n) {
                return Err(format!("{key} must be between 0 and {limit}"));
            }
            Ok(Some(n))
        }
    }
}

/// `memory`, `ram_gb`, `vram_gb` for the worker: request, then model, then section.
pub(crate) fn residency(body: &Json, section: &Json, model: &Json) -> Result<Vec<(String, Json)>, String> {
    let memory = body.get("memory").or_else(|| model.get("memory")).or_else(|| section.get("memory"));
    let memory = match memory {
        None | Some(Json::Null) => "auto",
        Some(v) => v.as_str().ok_or("memory must be a string")?,
    };
    if !config::MEMORY.contains(&memory) {
        return Err("memory must be auto, gpu, ram or ssd".into());
    }
    let mut out = vec![("memory".to_string(), Json::str(memory))];
    if let Some(n) = gib_field(Some(body), section, model, "ram_gb", 512)? {
        out.push(("ram_gb".into(), Json::Int(n)));
    }
    if let Some(n) = gib_field(Some(body), section, model, "vram_gb", 192)? {
        out.push(("vram_gb".into(), Json::Int(n)));
    }
    Ok(out)
}

/// Whether an image model architecture supports editing / reference images.
pub(crate) fn image_arch_supports_edits(arch: &str) -> bool {
    matches!(arch, "qwen-image" | "flux3-klein" | "ming-image" | "minimax-h3-image" | "ideogram-4.6")
}

/// The image model used automatically when a request passes reference images
/// without specifying `model`: `default_edit_model` when enabled and editable,
/// else `default_model` when enabled and editable, else the first enabled
/// editable image model.
pub(crate) fn effective_image_edit_default(section: Option<&Json>) -> String {
    let Some(section) = section else { return String::new() };
    let Some(models) = section.get("models") else { return String::new() };
    let editable = |(_, m): &(&str, &Json)| {
        bool_or(m, "enabled", true) && image_arch_supports_edits(str_or(m, "architecture", "qwen-image"))
    };
    for key in ["default_edit_model", "default_model"] {
        let d = str_or(section, key, "");
        if !d.is_empty() && models.members().any(|pair| pair.0 == d && editable(&pair)) {
            return d.to_string();
        }
    }
    models.members().find(editable).map(|(k, _)| k.to_string()).unwrap_or_default()
}

fn has_reference_images(body: &Json) -> bool {
    for key in ["images", "image"] {
        match body.get(key) {
            None | Some(Json::Null) => {}
            Some(Json::Arr(items)) => {
                if items.iter().any(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty())) {
                    return true;
                }
            }
            Some(Json::Str(s)) => {
                if !s.trim().is_empty() {
                    return true;
                }
            }
            Some(_) => return true,
        }
    }
    false
}

fn pick_image_model<'a>(section: &'a Json, body: &Json, editing: bool) -> Result<(String, &'a Json), String> {
    if !editing {
        return pick_model(section, body, "image");
    }
    let models = section.get("models").filter(|m| m.as_object().is_some_and(|o| !o.is_empty()))
        .ok_or_else(|| "no image model is configured; add one under Models".to_string())?;
    let asked = body.get("model").and_then(Json::as_str).filter(|s| !s.is_empty());
    let use_edit_default = match asked {
        None => true,
        Some(n) => models.members().all(|(k, _)| k != n) && (n.starts_with("dall-e") || n.starts_with("gpt-image")),
    };
    if use_edit_default {
        let edit_name = effective_image_edit_default(Some(section));
        if !edit_name.is_empty() {
            if let Some((k, m)) = models.members().find(|(k, _)| *k == edit_name) {
                return Ok((k.to_string(), m));
            }
        }
    }
    pick_model(section, body, "image")
}

pub(crate) fn pick_model<'a>(section: &'a Json, body: &Json, kind: &str) -> Result<(String, &'a Json), String> {
    let models = section.get("models").filter(|m| m.as_object().is_some_and(|o| !o.is_empty()))
        .ok_or_else(|| format!("no {kind} model is configured; add one under Models"))?;
    let is_enabled = |(_, m): &(&str, &Json)| bool_or(m, "enabled", true);
    let default_name = section.get("default_model").and_then(Json::as_str).filter(|s| !s.is_empty());
    let default_enabled = || {
        default_name
            .and_then(|d| models.members().find(|(k, m)| *k == d && bool_or(m, "enabled", true)))
            .or_else(|| models.members().find(is_enabled))
    };
    let asked = body.get("model").and_then(Json::as_str).filter(|s| !s.is_empty());
    let found = match asked {
        Some(n) => models.members().find(|(k, _)| *k == n).or_else(|| {
            // An OpenAI client names OpenAI's models ("dall-e-3", "sora-2"): use the enabled default.
            (n.starts_with("dall-e") || n.starts_with("gpt-image") || n.starts_with("sora") || n.starts_with("tts-") || n.ends_with("-tts"))
                .then(default_enabled)
                .flatten()
        }),
        None => default_enabled().or_else(|| default_name.and_then(|d| models.members().find(|(k, _)| *k == d))),
    };
    let (name, model) = match found {
        Some(pair) => pair,
        None if asked.is_none() => return Err(format!("no {kind} model is enabled; enable one under Models")),
        None => return Err(format!("unknown {kind} model {:?}", asked.unwrap_or(""))),
    };
    if !bool_or(model, "enabled", true) {
        return Err(format!("{kind} model {name} is disabled"));
    }
    Ok((name.to_string(), model))
}

/// `WxH` (or `auto`) into a size, or the model's default.
fn size(body: &Json, model: &Json, default: (i64, i64)) -> Result<(i64, i64), String> {
    let (mut w, mut h) = (int_or(model, "width", default.0), int_or(model, "height", default.1));
    match body.get("size").and_then(Json::as_str) {
        None | Some("auto") | Some("") => {}
        Some(s) => {
            let (a, b) = s.split_once(['x', 'X']).ok_or("size must look like 1024x1024")?;
            w = a.trim().parse().map_err(|_| "size width is not a number")?;
            h = b.trim().parse().map_err(|_| "size height is not a number")?;
        }
    }
    if let Some(v) = body.get("width").and_then(Json::as_i64) {
        w = v;
    }
    if let Some(v) = body.get("height").and_then(Json::as_i64) {
        h = v;
    }
    Ok((w, h))
}

/// Whether the request explicitly sets the size (else a start frame drives aspect ratio).
fn body_size_given(body: &Json) -> bool {
    let set = |j: &Json, k: &str| j.get(k).is_some_and(|v| !matches!(v, Json::Null));
    let asked = body.get("size").and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty() && s.trim() != "auto");
    asked || set(body, "width") || set(body, "height")
}

/// Whether the request or the model sets the size (else a start frame may).
fn size_given(body: &Json, model: &Json) -> bool {
    let set = |j: &Json, k: &str| j.get(k).is_some_and(|v| !matches!(v, Json::Null));
    body_size_given(body) || set(model, "width") || set(model, "height")
}

/// A size with the picture's aspect and about `area` pixels.
fn shaped(w: u32, h: u32, area: i64) -> (i64, i64) {
    let aspect = w as f64 / h as f64;
    ((area as f64 * aspect).sqrt().round() as i64, (area as f64 / aspect).sqrt().round() as i64)
}

/// A PNG, JPEG or WebP image's width and height, from its header.
fn image_dims(path: &Path) -> Option<(u32, u32)> {
    let b = std::fs::read(path).ok()?;
    let be16 = |i: usize| Some(u16::from_be_bytes([*b.get(i)?, *b.get(i + 1)?]) as u32);
    let le = |i: usize, n: usize| Some((0..n).try_fold(0u32, |v, j| Some(v | (*b.get(i + j)? as u32) << (8 * j)))?);
    let dims = if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some((u32::from_be_bytes(b.get(16..20)?.try_into().ok()?), u32::from_be_bytes(b.get(20..24)?.try_into().ok()?)))
    } else if b.starts_with(&[0xff, 0xd8]) {
        // Walk the markers to the frame header (SOF0-SOF15, not DHT/JPG/DAC).
        let mut i = 2;
        loop {
            if *b.get(i)? != 0xff {
                return None;
            }
            let marker = *b.get(i + 1)?;
            if (0xc0..=0xcf).contains(&marker) && ![0xc4, 0xc8, 0xcc].contains(&marker) {
                break Some((be16(i + 7)?, be16(i + 5)?));
            }
            i += 2 + be16(i + 2)? as usize;
        }
    } else if b.starts_with(b"RIFF") && b.get(8..12) == Some(b"WEBP") {
        match b.get(12..16)? {
            b"VP8X" => Some((le(24, 3)? + 1, le(27, 3)? + 1)),
            b"VP8L" => {
                let bits = le(21, 4)?;
                Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
            }
            b"VP8 " => Some((le(26, 2)? & 0x3fff, le(28, 2)? & 0x3fff)),
            _ => None,
        }
    } else {
        None
    };
    dims.filter(|&(w, h)| w > 0 && h > 0)
}

/// Scale into `max` on the longer side (keeping the aspect), then round to `step`.
pub fn fit(w: i64, h: i64, max: i64, min: i64, step: i64) -> (i64, i64) {
    let scale = (max as f64 / w.max(h) as f64).min(1.0);
    let round = |v: i64| (((v as f64 * scale) / step as f64).round() as i64 * step).clamp(min, max);
    (round(w), round(h))
}

fn seed(body: &Json) -> Result<i64, String> {
    match body.get("seed") {
        None | Some(Json::Null) => Ok((crate::util::now_millis() % 2_147_483_647) as i64),
        Some(v) => v.as_i64().filter(|n| (0..i64::MAX / 2).contains(n)).ok_or_else(|| "seed must be a nonnegative integer".into()),
    }
}

fn prompt(body: &Json) -> Result<String, String> {
    body.get("prompt").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty() && s.len() <= 16384)
        .map(str::to_owned).ok_or_else(|| "prompt must be a nonempty string of at most 16384 bytes".into())
}

/// A day folder under the output root: `images/2026-09-26`.
fn output_dir(root: &Path, kind: &str) -> PathBuf {
    day_dir(root, &format!("{kind}s"))
}

/// `folder/2026-09-26` under the output root, today's date where the computer is.
pub(crate) fn day_dir(root: &Path, folder: &str) -> PathBuf {
    let (y, m, d) = crate::util::local_date();
    root.join(folder).join(format!("{y:04}-{m:02}-{d:02}"))
}

fn path_field(root: &Path, model: &Json, key: &str) -> Option<String> {
    let v = str_or(model, key, "").trim();
    (!v.is_empty()).then(|| config::resolve(root, v).to_string_lossy().into_owned())
}

/// Reference images for editing: `images` (an array) or `image` (one or an
/// array), each a `data:` URL, `{image_url}`, or (from the local UI) a path; at
/// most `max` of them.
fn references(body: &Json, output_root: &Path, allow_local: bool, max: usize) -> Result<Vec<String>, String> {
    let mut values: Vec<&Json> = Vec::new();
    for key in ["images", "image"] {
        match body.get(key) {
            None | Some(Json::Null) => {}
            Some(Json::Arr(items)) => values.extend(items.iter()),
            Some(one) => values.push(one),
        }
    }
    if values.len() > max {
        return Err(if max == 3 { "at most three reference images".into() } else { format!("at most {max} reference images") });
    }
    let mut paths = Vec::new();
    for v in values {
        if let Some(p) = reference_image(v, output_root, allow_local)? {
            paths.push(p);
        }
    }
    Ok(paths)
}

/// The worker request for an image job, and a summary for the job list. With
/// reference images (`images`/`image`) the job edits them: Qwen Image conditions
/// on up to three, FLUX 3 Image Klein on up to ten.
pub fn image_request(cfg: &Json, root: &Path, output_root: &Path, body: &Json, allow_local: bool) -> Result<(Json, String, String, usize), String> {
    let media = cfg.get("media").ok_or("no media section")?;
    let section = media.get("image").ok_or("no image section")?;
    if !bool_or(section, "enabled", true) {
        return Err("image generation is disabled".into());
    }
    let editing = has_reference_images(body);
    let (name, model) = pick_image_model(section, body, editing)?;
    let prompt = prompt(body)?;
    let n = match body.get("n") {
        None | Some(Json::Null) => 1,
        Some(v) => v.as_i64().filter(|n| (1..=16).contains(n)).ok_or("n must be between 1 and 16")?,
    };
    let arch = str_or(model, "architecture", "qwen-image");
    let step = if arch == "sdxl" { 64 } else if matches!(arch, "flux2-klein-4b" | "flux3-klein" | "moss-image" | "ming-image" | "ideogram-4.6") { 16 } else { 32 };
    let flux3 = arch == "flux3-klein";
    let moss = arch == "moss-image";
    let ming = arch == "ming-image";
    let h3_image = arch == "minimax-h3-image";
    let ideogram46 = arch == "ideogram-4.6";
    if arch == "flux2-klein-4b" {
        if body.get("turbo").is_some_and(|v|v.as_bool()!=Some(false)) { return Err("Klein does not use Qwen turbo".into()); }
        for key in ["image", "images", "input_image", "input_reference", "adapter"] {
            if body.get(key).is_some_and(|v| !matches!(v, Json::Null) && !v.as_array().is_some_and(|a| a.is_empty())) {
                return Err("native Klein currently supports text-to-image without reference images or negative prompts".into());
            }
        }
        if body.get("negative_prompt").is_some_and(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty())) {
            return Err("native Klein does not support negative prompt conditioning".into());
        }
    }
    let refs = references(body, output_root, allow_local, if h3_image || ideogram46 { 16 } else if flux3 { 10 } else if ming { 4 } else { 3 })?;
    if !refs.is_empty() && arch == "sdxl" {
        return Err(format!("{name} is an SDXL model, which cannot edit images; pick a Qwen Image, FLUX 3, Ming-Image, MiniMax-H3-Image or Ideogram 4.6 model"));
    }
    if !refs.is_empty() && moss {
        return Err(format!("{name} is a MOSS-Image model, which makes pictures from text alone; pick a Qwen Image, FLUX 3, Ming-Image, MiniMax-H3-Image or Ideogram 4.6 model to edit"));
    }
    // Editing with `size: auto` keeps the first reference's shape at about a megapixel.
    let auto = matches!(body.get("size").and_then(Json::as_str), None | Some("auto" | ""));
    let no_dims = body.get("width").is_none_or(|v| matches!(v, Json::Null))
        && body.get("height").is_none_or(|v| matches!(v, Json::Null));
    let first = refs.first().and_then(|p| std::fs::read(p).ok()).and_then(|b| crate::api::multipart::image_info(&b));
    let match_reference = (flux3 || ming || ideogram46) && !refs.is_empty() && auto && no_dims;
    let (w, h) = match (auto && no_dims, first) {
        (true, Some((_, iw, ih))) => crate::api::multipart::size_like(iw, ih, step),
        _ => size(body, model, (1024, 1024))?,
    };
    let max_side = if ming || ideogram46 { 4096 } else { 2048 };
    if !match_reference && (!(256..=max_side).contains(&w) || !(256..=max_side).contains(&h)) {
        return Err(format!("width and height must be between 256 and {max_side}"));
    }
    // OpenAI's fixed sizes (1536x1024, 1792x1024) round to the model's grid before ratio validation.
    let (w, h) = ((w / step).max(1) * step, (h / step).max(1) * step);
    if ming && !match_reference && ((w as usize) * (h as usize) > 4_500_000 || !(0.25..=4.0).contains(&(w as f64 / h as f64))) {
        return Err("Ming-Image output area must be at most 4500000 pixels with aspect ratio between 1:4 and 4:1".into());
    }
    if ideogram46 && !match_reference && ((w as usize) * (h as usize) > 4096 * 4096 || (w.max(h) as f64) > 6.0 * (w.min(h) as f64)) {
        return Err("Ideogram 4.6 output area must be at most 4096x4096 pixels with aspect ratio at most 6:1".into());
    }
    let out = output_dir(output_root, "image");
    let mut f: Vec<(String, Json)> = vec![
        ("prompt".into(), Json::str(&prompt)),
        ("n".into(), Json::Int(n)),
        ("seed".into(), Json::Int(seed(body)?)),
        ("device".into(), Json::Int(int_or(media, "device", 0))),
        ("output_dir".into(), Json::str(out.to_string_lossy())),
        ("model".into(), Json::str(&name)),
    ];
    if !match_reference {
        f.extend([("width".into(), Json::Int(w)), ("height".into(), Json::Int(h))]);
    }
    let steps = |default: i64, lo: i64, hi: i64| -> Result<i64, String> {
        let n = body.get("steps").and_then(Json::as_i64).unwrap_or(int_or(model, "steps", default));
        if !(lo..=hi).contains(&n) {
            return Err(format!("steps must be between {lo} and {hi}"));
        }
        Ok(n)
    };
    if arch == "sdxl" {
        f.push(("architecture".into(), Json::str("sdxl")));
        f.push(("checkpoint".into(), Json::str(path_field(root, model, "checkpoint").ok_or("SDXL model needs a checkpoint")?)));
        f.push(("tokenizer".into(), Json::str(path_field(root, model, "tokenizer").ok_or("SDXL model needs the CLIP tokenizer.json")?)));
        f.push(("steps".into(), Json::Int(steps(20, 2, 100)?)));
        let cfg_scale = body.get("cfg").and_then(Json::as_f64).unwrap_or(num_or(model, "cfg", 4.0));
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        let negative = body.get("negative_prompt").and_then(Json::as_str).unwrap_or(str_or(model, "negative_prompt", ""));
        f.push(("negative_prompt".into(), Json::str(negative)));
        f.push(("clip_skip".into(), Json::Int(int_or(model, "clip_skip", 1))));
    } else if arch == "flux2-klein-4b" {
        f.push(("architecture".into(), Json::str(arch)));
        for key in ["transformer", "text_encoder", "vae", "tokenizer"] {
            f.push((key.into(), Json::str(path_field(root, model, key).ok_or_else(|| format!("Klein model needs {key}"))?)));
        }
        let variant = str_or(model, "variant", "distilled");
        if !["distilled", "base"].contains(&variant) { return Err("Klein variant must be distilled or base".into()); }
        let distilled = variant == "distilled";
        if body.get("steps").is_some_and(|v|v.as_i64().is_none()) { return Err("steps must be an integer".into()); }
        let count = steps(if distilled { 4 } else { 50 }, 1, 100)?;
        let cfg_scale = match body.get("cfg").or_else(|| model.get("cfg")) {
            None => if distilled { 1.0 } else { 4.0 },
            Some(v) => v.as_f64().ok_or("cfg must be numeric")?,
        };
        if !cfg_scale.is_finite() || !(1.0..=10.0).contains(&cfg_scale) || (distilled && (count != 4 || cfg_scale != 1.0)) {
            return Err("distilled Klein requires four steps and cfg 1; base cfg must be between 1 and 10".into());
        }
        f.push(("variant".into(), Json::str(variant)));
        f.push(("steps".into(), Json::Int(count)));
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        if let Some(loras) = model_loras(root, model, body)? {
            f.push(("loras".into(), loras));
        }
    } else if flux3 {
        f.push(("architecture".into(), Json::str(arch)));
        for key in ["transformer", "text_encoder", "vae"] {
            f.push((key.into(), Json::str(path_field(root, model, key).ok_or_else(|| format!("FLUX 3 Image Klein model needs {key}"))?)));
        }
        if let Some(t) = path_field(root, model, "tokenizer") {
            f.push(("tokenizer".into(), Json::str(t)));
        }
        if body.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("FLUX 3 Image Klein does not use Qwen turbo".into());
        }
        if body.get("negative_prompt").is_some_and(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty())) {
            return Err("FLUX 3 Image Klein has no negative prompt: describe what the picture is instead".into());
        }
        // (the checkpoint's own steps and guidance unless the request or the model sets them: the worker knows which)
        if body.get("steps").is_some_and(|v| v.as_i64().is_none()) { return Err("steps must be an integer".into()); }
        if let Some(n) = body.get("steps").and_then(Json::as_i64).or_else(|| model.get("steps").and_then(Json::as_i64)) {
            if !(1..=100).contains(&n) { return Err("steps must be between 1 and 100".into()); }
            f.push(("steps".into(), Json::Int(n)));
        }
        if let Some(v) = body.get("cfg").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("cfg").filter(|v| !matches!(v, Json::Null))) {
            let cfg_scale = v.as_f64().filter(|c| c.is_finite() && (1.0..=10.0).contains(c)).ok_or("cfg must be a number from 1 to 10")?;
            f.push(("cfg".into(), Json::Num(cfg_scale)));
        }
        if !refs.is_empty() {
            f.push(("images".into(), Json::Arr(refs.iter().map(Json::str).collect())));
            // a single reference's canvas: about a megapixel (BFL's own go to 4), or the model's
            f.push(("reference_pixels".into(), Json::Int(int_or(model, "reference_pixels", 1 << 20))));
        }
        if let Some(loras) = model_loras(root, model, body)? {
            f.push(("loras".into(), loras));
        }
    } else if moss {
        f.push(("architecture".into(), Json::str(arch)));
        for key in ["transformer", "text_encoder", "vae"] {
            f.push((key.into(), Json::str(path_field(root, model, key).ok_or_else(|| format!("MOSS-Image model needs {key}"))?)));
        }
        if let Some(t) = path_field(root, model, "tokenizer") {
            f.push(("tokenizer".into(), Json::str(t)));
        }
        if body.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("MOSS-Image does not use Qwen turbo".into());
        }
        if model_loras(root, model, body)?.is_some_and(|l| l.as_array().is_some_and(|a| !a.is_empty())) {
            return Err("MOSS-Image takes no LoRAs yet".into());
        }
        // a distillation's: its passes (8, or fewer where the model or the request says), one forward each, with no
        // guidance, shift, negative prompt or skipped block
        if let Some(distill) = path_field(root, model, "distill") {
            f.push(("distill".into(), Json::str(distill)));
            f.push(("steps".into(), Json::Int(steps(8, 1, 100)?)));
        } else {
            // (the pipeline's own: 50 steps, cfg 3, shift 5, its negative branch skipping block 22; a model's or the
            // request's where they set them)
            f.push(("steps".into(), Json::Int(steps(50, 1, 100)?)));
            let number = |key: &str, default: f64, lo: f64, hi: f64| -> Result<f64, String> {
                match body.get(key).filter(|v| !matches!(v, Json::Null)).or_else(|| model.get(key).filter(|v| !matches!(v, Json::Null))) {
                    None => Ok(default),
                    Some(v) => v.as_f64().filter(|c| c.is_finite() && (lo..=hi).contains(c)).ok_or_else(|| format!("{key} must be a number from {lo} to {hi}")),
                }
            };
            f.push(("cfg".into(), Json::Num(number("cfg", 3., 1., 10.)?)));
            f.push(("shift".into(), Json::Num(number("shift", 5., 0.1, 20.)?)));
            let negative = body.get("negative_prompt").and_then(Json::as_str).unwrap_or(str_or(model, "negative_prompt", ""));
            f.push(("negative_prompt".into(), Json::str(negative)));
            if let Some(layers) = body.get("uncond_skip_layers").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("uncond_skip_layers").filter(|v| !matches!(v, Json::Null))) {
                f.push(("uncond_skip_layers".into(), layers.clone()));
            }
        }
    } else if ming {
        f.push(("architecture".into(), Json::str(arch)));
        f.push(("base".into(), Json::str(path_field(root, model, "base").ok_or("Ming-Image model needs its base folder")?)));
        if let Some(tr) = path_field(root, model, "transformer") {
            f.push(("transformer".into(), Json::str(tr)));
        }
        if body.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("Ming-Image does not use Qwen turbo".into());
        }
        if body.get("negative_prompt").is_some_and(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty())) {
            return Err("Ming-Image does not use negative_prompt".into());
        }
        if model_loras(root, model, body)?.is_some_and(|l| l.as_array().is_some_and(|a| !a.is_empty())) {
            return Err("Ming-Image does not support LoRAs".into());
        }
        if body.get("steps").is_some_and(|v| !matches!(v, Json::Null) && v.as_i64().is_none()) {
            return Err("steps must be an integer".into());
        }
        f.push(("steps".into(), Json::Int(steps(12, 1, 100)?)));
        let cfg_scale = match body.get("cfg").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("cfg").filter(|v| !matches!(v, Json::Null))) {
            None => 1.0,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..=20.0).contains(c)).ok_or("cfg must be a number from 0 to 20")?,
        };
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        if !refs.is_empty() {
            f.push(("images".into(), Json::Arr(refs.iter().map(Json::str).collect())));
        }
    } else if h3_image {
        f.push(("architecture".into(), Json::str(arch)));
        let base = path_field(root, model, "base");
        if let Some(b) = &base {
            f.push(("base".into(), Json::str(b)));
        }
        for key in ["transformer", "text_encoder", "vae"] {
            match path_field(root, model, key) {
                Some(p) => f.push((key.into(), Json::str(p))),
                None if base.is_some() => {}
                None => return Err(format!("MiniMax-H3-Image model needs {key} (or base folder)")),
            }
        }
        for key in ["tokenizer", "connector", "pdd_heads"] {
            if let Some(p) = path_field(root, model, key) {
                f.push((key.into(), Json::str(p)));
            }
        }
        if let Some(p) = path_field(root, model, "mmproj").or_else(|| path_field(root, model, "vision")) {
            f.push(("mmproj".into(), Json::str(p)));
        }
        if body.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("MiniMax-H3-Image does not use Qwen turbo".into());
        }
        if body.get("negative_prompt").is_some_and(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty())) {
            return Err("MiniMax-H3-Image does not use negative_prompt".into());
        }
        if let Some(loras) = model_loras(root, model, body)? {
            if loras.as_array().is_some_and(|a| !a.is_empty()) {
                f.push(("loras".into(), loras));
            }
        }
        if body.get("steps").is_some_and(|v| !matches!(v, Json::Null) && v.as_i64().is_none()) {
            return Err("steps must be an integer".into());
        }
        f.push(("steps".into(), Json::Int(steps(6, 1, 50)?)));
        let cfg_scale = match body.get("cfg").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("cfg").filter(|v| !matches!(v, Json::Null))) {
            None => 1.0,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..=20.0).contains(c)).ok_or("cfg must be a number from 0 to 20")?,
        };
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        if !refs.is_empty() {
            f.push(("images".into(), Json::Arr(refs.iter().map(Json::str).collect())));
        }
    } else if ideogram46 {
        f.push(("architecture".into(), Json::str(arch)));
        for key in ["transformer", "text_encoder", "vae"] {
            f.push((key.into(), Json::str(path_field(root, model, key).ok_or_else(|| format!("Ideogram 4.6 model needs {key}"))?)));
        }
        if let Some(p) = path_field(root, model, "tokenizer") {
            f.push(("tokenizer".into(), Json::str(p)));
        }
        if body.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("Ideogram 4.6 does not use Qwen turbo".into());
        }
        if body.get("steps").is_some_and(|v| !matches!(v, Json::Null) && v.as_i64().is_none()) {
            return Err("steps must be an integer".into());
        }
        f.push(("steps".into(), Json::Int(steps(12, 1, 100)?)));
        let cfg_scale = match body.get("cfg").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("cfg").filter(|v| !matches!(v, Json::Null))) {
            None => 1.0,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (1.0..=15.0).contains(c)).ok_or("cfg must be a number from 1 to 15")?,
        };
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        if let Some(neg) = body.get("negative_prompt").and_then(Json::as_str).or_else(|| model.get("negative_prompt").and_then(Json::as_str)) {
            if !neg.trim().is_empty() {
                f.push(("negative_prompt".into(), Json::str(neg)));
            }
        }
        for key in ["mu", "std", "alpha"] {
            if let Some(v) = body.get(key).filter(|v| !matches!(v, Json::Null)).or_else(|| model.get(key).filter(|v| !matches!(v, Json::Null))) {
                if let Some(n) = v.as_f64().filter(|n| n.is_finite()) {
                    f.push((key.into(), Json::Num(n)));
                }
            }
        }
        if let Some(sb) = body.get("snapback").and_then(Json::as_bool).or_else(|| model.get("snapback").and_then(Json::as_bool)) {
            f.push(("snapback".into(), Json::Bool(sb)));
        }
        if !refs.is_empty() {
            f.push(("images".into(), Json::Arr(refs.iter().map(Json::str).collect())));
        }
    } else {
        f.push(("base".into(), Json::str(path_field(root, model, "base").ok_or("Qwen Image model needs its base folder")?)));
        let gguf = path_field(root, model, "transformer");
        let safetensors = path_field(root, model, "safetensors_transformer");
        let weights = body.get("weights").and_then(Json::as_str).or(model.get("weights").and_then(Json::as_str));
        let transformer = match (weights, &gguf, &safetensors) {
            (Some("safetensors"), _, Some(s)) | (None, None, Some(s)) => s.clone(),
            (_, Some(g), _) => g.clone(),
            (_, None, Some(s)) => s.clone(),
            _ => return Err("Qwen Image model needs a transformer".into()),
        };
        f.push(("transformer".into(), Json::str(transformer)));
        // Qwen Image 2.1 Turbo, the distilled checkpoint: its own 8 steps at CFG 1, and no adapter.
        let distilled = bool_or(model, "distilled", false);
        let turbo = body.get("turbo").and_then(Json::as_bool).unwrap_or(true);
        let adapter = path_field(root, model, "adapter").filter(|_| turbo && !distilled);
        let default_steps = if distilled { 8 } else if adapter.is_some() { 6 } else { 40 };
        let steps = steps(default_steps, 2, 100)?;
        if adapter.is_some() && !matches!(steps, 4 | 5 | 6 | 7 | 9) {
            return Err("turbo (adapter) models take 4, 5, 6, 7, or 9 steps".into());
        }
        if distilled && steps != 8 {
            return Err(format!("{name} is Qwen Image Turbo, distilled to 8 steps: it takes no other number"));
        }
        f.push(("steps".into(), Json::Int(steps)));
        if distilled {
            f.push(("distilled".into(), Json::Bool(true)));
        } else if adapter.is_none() {
            let cfg_scale = body.get("cfg").and_then(Json::as_f64).unwrap_or(num_or(model, "cfg", 4.0));
            f.push(("cfg".into(), Json::Num(cfg_scale)));
        }
        f.push(("adapter".into(), adapter.map_or(Json::Null, Json::str)));
        // More LoRAs, each with its strength, applied with the turbo adapter (or without it); omitted when `use_loras: false`.
        if let Some(Json::Arr(loras)) = model_loras(root, model, body)? {
            if !loras.is_empty() {
                f.push(("loras".into(), Json::Arr(loras)));
            }
        }
        if let Some(te) = path_field(root, model, "text_encoder") {
            f.push(("text_encoder".into(), Json::str(te)));
        }
        // (Qwen3-VL's vision tower for reference images, where the text encoder is a GGUF of the language model alone;
        // else the worker looks for an mmproj beside it)
        if let Some(v) = path_field(root, model, "vision") {
            f.push(("vision".into(), Json::str(v)));
        }
        if !refs.is_empty() {
            f.push(("images".into(), Json::Arr(refs.iter().map(Json::str).collect())));
            if let Some(n) = body.get("reference_size").and_then(Json::as_i64) {
                f.push(("reference_size".into(), Json::Int(n)));
            }
        }
    }
    f.extend(residency(body, section, model)?);
    Ok((Json::Obj(f), name, format!("{w}x{h}"), n as usize))
}

/// A FLUX model's `loras` (paths, or `{path, strength}`: strength 1 where left out, from -4 to 4) for its worker, each
/// path resolved beside the studio; None where the request asks for none (`use_loras: false`).
fn model_loras(root: &Path, model: &Json, body: &Json) -> Result<Option<Json>, String> {
    let enabled = match body.get("use_loras") { None => true, Some(v) => v.as_bool().ok_or("use_loras must be boolean")? };
    if !enabled {
        return Ok(None);
    }
    let mut loras = Vec::new();
    if let Some(list) = model.get("loras") {
        for l in list.as_array().ok_or("loras must be an array")? {
            let p = l.as_str().or_else(|| l.get("path").and_then(Json::as_str)).filter(|s| !s.trim().is_empty()).ok_or("LoRA needs a path")?;
            let strength = match l.get("strength") { None => 1.0, Some(v) => v.as_f64().ok_or("LoRA strength must be numeric")? };
            if !strength.is_finite() || !(-4.0..=4.0).contains(&strength) { return Err("LoRA strength must be between -4 and 4".into()); }
            loras.push(Json::obj([("path", Json::str(config::resolve(root, p).to_string_lossy())), ("strength", Json::Num(strength))]));
        }
    }
    Ok(Some(Json::Arr(loras)))
}

/// Decode an `input_reference` / `image` value (a `data:` URL, or a local path
/// when `allow_local`) into a file the worker can read.
pub(crate) fn reference_image(value: &Json, output_root: &Path, allow_local: bool) -> Result<Option<String>, String> {
    let text = match value {
        Json::Null => return Ok(None),
        Json::Str(s) => s.clone(),
        other => match other.get("image_url").or_else(|| other.get("url")) {
            Some(Json::Str(s)) => s.clone(),
            Some(inner) => inner.get("url").and_then(Json::as_str).ok_or("input_reference needs image_url")?.to_string(),
            None if other.get("file_id").is_some() => return Err("file_id references need the Files API, which the studio does not host; send image_url as a data: URL".into()),
            None => return Err("input_reference needs image_url".into()),
        },
    };
    if let Some(rest) = text.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or("bad data URL")?;
        let ext = if head.contains("png") { "png" } else if head.contains("webp") { "webp" } else { "jpg" };
        let bytes = base64_decode(data)?;
        if bytes.len() > 32 << 20 {
            return Err("reference images are limited to 32 MiB".into());
        }
        let dir = output_root.join("inputs");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{}.{ext}", random_id("ref_")));
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        return Ok(Some(path.to_string_lossy().into_owned()));
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        return Err("remote image URLs are not fetched; send a data: URL".into());
    }
    if !allow_local {
        return Err("local image paths are only accepted from this machine; send a data: URL".into());
    }
    let p = PathBuf::from(text.strip_prefix("file://").unwrap_or(&text));
    let meta = std::fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !p.is_absolute() || !meta.is_file() || meta.len() > 32 << 20 {
        return Err("reference images must be absolute paths to files of at most 32 MiB".into());
    }
    Ok(Some(p.to_string_lossy().into_owned()))
}

/// `bytes` a caller sent as a sound or a video, refused where they begin as a playlist does. FFmpeg opens them, and goes
/// by what a file holds, whatever its name: a playlist (DASH, HLS, ffconcat) opens the files and network shares written in
/// it, which only this machine may name. One is text, and FFmpeg takes it for one by its first characters only. What
/// begins otherwise is FFmpeg's to read: it knows many more kinds than could be named here, and reads an MP3 cut out of a
/// longer one, which begins in the middle of a frame.
pub(crate) fn sound_or_video(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut start = &bytes[..];
    // (an MP3's tags, behind which FFmpeg finds a playlist too, and the zeros some writers leave after them)
    while let [b'I', b'D', b'3', _, _, flags, a, b, c, d, rest @ ..] = start {
        let len = [a, b, c, d].iter().fold(0, |n, v| n << 7 | usize::from(**v & 0x7F)) + if flags & 0x10 != 0 { 10 } else { 0 };
        start = rest.get(len..).unwrap_or_default();
        start = &start[start.iter().take_while(|b| **b == 0).count()..];
    }
    // Two that begin with a length or a time, whose bytes can be any character's. MP4, M4A and MOV: a box's length, then its
    // name (a `<` in the length is UTF-16 text). A camera's MTS: the time in four bytes, then a packet, which begins with G.
    let a_box = matches!(start, [0..=2, b, _, _, name @ ..] if *b != b'<' && [b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"].iter().any(|n| name.starts_with(*n)));
    // (nor `<` and what follows it in EBCDIC, which libxml2 reads)
    let ebcdic = start.starts_with(&[0x4C, 0x6F, 0xA7, 0x94]);
    let packets = start.get(4) == Some(&b'G') && start.get(196) == Some(&b'G') && !start[..4].contains(&b'<') && !ebcdic;
    // (zeros are UTF-16's, or were left before a sound)
    let begins = &start[start.iter().take_while(|b| **b == 0).count()..];
    let playlist = match begins {
        [] => true,
        // MP3 and AAC (not layer I: it has the mark UTF-16 text begins with)
        [0xFF, b, ..] => b & 0xE0 != 0xE0 || b & 0x06 == 0x06,
        // XML, which DASH is, after spaces or the mark of its encoding, and the same in EBCDIC
        [b'<' | b' ' | b'\t' | b'\r' | b'\n' | 0xEF | 0xFE, ..] => true,
        _ if begins.starts_with(&[0x4C, 0x6F, 0xA7, 0x94]) => true,
        // `#EXTM3U` and `ffconcat`, and not AMR or FLAC
        [b'#' | b'f', ..] => !begins.starts_with(b"#!AMR") && !begins.starts_with(b"fLaC"),
        _ => false,
    };
    if playlist && !a_box && !packets {
        return Err("the data sent is not a sound or a video file (WAV, MP3, AAC, OGG, FLAC, M4A, MP4, MOV, WebM or MKV), but a text or a playlist".into());
    }
    Ok(bytes)
}

/// Decode an `input_audio` value into a file the worker can read: a `data:`
/// URL, `{"data": base64, "format": "wav"}` (OpenAI's audio input), `{"url"}`
/// / `{"audio_url"}`, or a local path when `allow_local`.
fn reference_audio(value: &Json, output_root: &Path, allow_local: bool) -> Result<Option<String>, String> {
    const FORMATS: [&str; 8] = ["wav", "mp3", "ogg", "opus", "flac", "m4a", "aac", "webm"];
    let save = |bytes: Vec<u8>, ext: &str| -> Result<Option<String>, String> {
        // A request is at most 64 MiB, and base64 grows it by a third.
        if bytes.len() > 45 << 20 {
            return Err("uploaded soundtracks are limited to 45 MiB".into());
        }
        let bytes = sound_or_video(bytes)?;
        let dir = output_root.join("inputs");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{}.{ext}", random_id("audio_")));
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        Ok(Some(path.to_string_lossy().into_owned()))
    };
    let text = match value {
        Json::Null => return Ok(None),
        Json::Str(s) => s.clone(),
        other => {
            if let Some(data) = other.get("data").and_then(Json::as_str) {
                let format = other.get("format").and_then(Json::as_str).unwrap_or("wav").to_lowercase();
                if !FORMATS.contains(&format.as_str()) {
                    return Err(format!("input_audio format must be one of {}", FORMATS.join(", ")));
                }
                return save(base64_decode(data)?, &format);
            }
            match other.get("audio_url").or_else(|| other.get("url")) {
                Some(Json::Str(s)) => s.clone(),
                Some(inner) => inner.get("url").and_then(Json::as_str).ok_or("input_audio needs data or url")?.to_string(),
                None => return Err("input_audio needs data (base64) or url".into()),
            }
        }
    };
    if let Some(rest) = text.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or("bad data URL")?;
        let ext = FORMATS.iter().find(|f| head.contains(*f)).copied().unwrap_or(if head.contains("mpeg") { "mp3" } else { "wav" });
        return save(base64_decode(data)?, ext);
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        return Err("remote audio URLs are not fetched; send a data: URL".into());
    }
    if !allow_local {
        return Err("local audio paths are only accepted from this machine; send a data: URL".into());
    }
    let p = PathBuf::from(text.strip_prefix("file://").unwrap_or(&text));
    let meta = std::fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !p.is_absolute() || !meta.is_file() || meta.len() > 256 << 20 {
        return Err("soundtracks must be absolute paths to files of at most 256 MiB".into());
    }
    Ok(Some(p.to_string_lossy().into_owned()))
}

/// Save or resolve an input video for `/v1/videos/upscale`: a `data:` URL, `{"data","format"}`,
/// `{"video_url"}`, or an absolute local path when `allow_local`.
fn reference_video(value: &Json, output_root: &Path, allow_local: bool) -> Result<Option<String>, String> {
    const FORMATS: [&str; 5] = ["mp4", "webm", "mov", "mkv", "m4v"];
    let save = |bytes: Vec<u8>, ext: &str| -> Result<Option<String>, String> {
        if bytes.len() > 45 << 20 {
            return Err("uploaded videos are limited to 45 MiB (pass video_id or a local path for larger files)".into());
        }
        let bytes = sound_or_video(bytes)?;
        let dir = output_root.join("inputs");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{}.{ext}", random_id("video_")));
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        Ok(Some(path.to_string_lossy().into_owned()))
    };
    let text = match value {
        Json::Null => return Ok(None),
        Json::Str(s) => s.clone(),
        other => {
            if let Some(data) = other.get("data").and_then(Json::as_str) {
                let format = other.get("format").and_then(Json::as_str).unwrap_or("mp4").to_lowercase();
                if !FORMATS.contains(&format.as_str()) {
                    return Err(format!("video format must be one of {}", FORMATS.join(", ")));
                }
                return save(base64_decode(data)?, &format);
            }
            match other.get("video_url").or_else(|| other.get("url")) {
                Some(Json::Str(s)) => s.clone(),
                Some(inner) => inner.get("url").and_then(Json::as_str).ok_or("video needs data or url")?.to_string(),
                None => return Err("video needs data (base64) or url".into()),
            }
        }
    };
    if let Some(rest) = text.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or("bad data URL")?;
        let ext = FORMATS.iter().find(|f| head.contains(*f)).copied().unwrap_or("mp4");
        return save(base64_decode(data)?, ext);
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        return Err("remote video URLs are not fetched; send a data: URL or video_id".into());
    }
    if !allow_local {
        return Err("local video paths are only accepted from this machine; send a data: URL or video_id".into());
    }
    let p = PathBuf::from(text.strip_prefix("file://").unwrap_or(&text));
    let meta = std::fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !p.is_absolute() || !meta.is_file() || meta.len() > 2 << 30 {
        return Err("local videos must be absolute paths to files of at most 2 GiB".into());
    }
    Ok(Some(p.to_string_lossy().into_owned()))
}

/// Worker request for Real-ESRGAN video upscaling (`POST /v1/videos/upscale`).
/// Takes either `video` (data URL, `{data, format}`, or local path when `allow_local`) or `video_id`
/// referencing a completed video job's MP4, plus `scale` (2 or 4, default 2) and optional `crf` (0..=51, default 16).
pub fn video_upscale_request(
    cfg: &Json,
    root: &Path,
    output_root: &Path,
    body: &Json,
    allow_local: bool,
    job_file: Option<PathBuf>,
) -> Result<(Json, String, String, f64), String> {
    let media = cfg.get("media").ok_or("no media section")?;
    let pic = media.get("picture").ok_or("no picture tools section")?;
    if !bool_or(pic, "enabled", true) {
        return Err("picture upscaling is disabled".into());
    }
    let weights = str_or(pic, "upscaler", "").trim().to_string();
    if weights.is_empty() {
        return Err("video upscaling needs Real-ESRGAN: add RealESRGAN_x4plus.pth under media.picture.upscaler".into());
    }
    let video_path = if let Some(p) = job_file {
        if !p.is_file() {
            return Err("the referenced video job's file is gone".into());
        }
        p.to_string_lossy().into_owned()
    } else if let Some(v) = body.get("video").or_else(|| body.get("input_video")) {
        reference_video(v, output_root, allow_local)?.ok_or("video or video_id is required")?
    } else {
        return Err("video or video_id is required".into());
    };
    let scale = match body.get("scale") {
        None | Some(Json::Null) => 2,
        Some(v) => v.as_i64().filter(|s| *s == 2 || *s == 4).ok_or("scale must be 2 or 4")?,
    };
    let crf = match body.get("crf") {
        None | Some(Json::Null) => 16,
        Some(v) => v.as_i64().filter(|c| (0..=51).contains(c)).ok_or("crf must be an integer between 0 and 51")?,
    };
    let ffmpeg = media
        .get("video")
        .map(|v| str_or(v, "ffmpeg", "ffmpeg"))
        .unwrap_or("ffmpeg");
    let req = Json::obj([
        ("kind", Json::str("video_upscale")),
        ("video", Json::str(&video_path)),
        ("model", Json::str(config::resolve(root, &weights).to_string_lossy())),
        ("output_dir", Json::str(output_dir(output_root, "video").to_string_lossy())),
        ("ffmpeg", Json::str(config::program(root, ffmpeg).to_string_lossy())),
        ("scale", Json::Int(scale)),
        ("crf", Json::Int(crf)),
        ("device", Json::Int(int_or(media, "device", 0))),
        ("prompt", Json::str(format!("upscale {scale}× (Real-ESRGAN)"))),
    ]);
    Ok((req, "real-esrgan-x4plus".into(), format!("x{scale}"), 0.0))
}

/// The worker request for a video job. `seconds` (OpenAI) or `frames` sets the
/// length; LTX takes 8k+1 frames, at most 121. With a soundtrack to follow
/// (`input_audio`, or `speech` to make first) and no length, the clip is as
/// long as the soundtrack.
/// How long media jobs wait after a worker hit a GPU fault.
const GPU_FAULT_PAUSE: Duration = Duration::from_secs(30);

/// A worker error that means the GPU or its driver faulted (not a bad request): WebGPU's loss of its device (a
/// driver reset: the next job must not follow at once), a result that is not a number, and what the CUDA worker that
/// was said of the same.
fn gpu_fault(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    ["device lost", "device is lost", "devicelost", "device was lost", "nonfinite", "cuda_error", "drivererror", "illegal memory access", "launch failure", "device-side assert"]
        .iter()
        .any(|m| lower.contains(m))
}

pub fn video_request(cfg: &Json, root: &Path, output_root: &Path, body: &Json, allow_local: bool) -> Result<(Json, String, String, f64), String> {
    let media = cfg.get("media").ok_or("no media section")?;
    let section = media.get("video").ok_or("no video section")?;
    if !bool_or(section, "enabled", true) {
        return Err("video generation is disabled".into());
    }
    let (name, model) = pick_model(section, body, "video")?;
    let family = str_or(model, "family", &name).to_string();
    if !VIDEO_FAMILIES.contains(&family.as_str()) {
        return Err(format!("video model {name} has unsupported family {family}"));
    }
    let prompt = prompt(body)?;
    if family == "minimax-h3" {
        if let Some(req_fps) = body.get("fps").filter(|v| !matches!(v, Json::Null)) {
            if req_fps.as_i64() != Some(24) {
                return Err("MiniMax-H3 runs at a fixed 24 fps".into());
            }
        }
        let fps = 24i64;
        let has_input_audio = body.get("input_audio").is_some_and(|v| !matches!(v, Json::Null));
        let has_speech = body.get("speech").is_some_and(|v| !matches!(v, Json::Null));
        let follows_audio = has_input_audio || has_speech;
        if has_input_audio && has_speech {
            return Err("send input_audio or speech, not both".into());
        }
        match body.get("lip_sync").and_then(Json::as_str).unwrap_or("auto") {
            "auto" | "off" => {}
            "voice" => return Err("MiniMax-H3 follows supplied input_audio or speech directly and does not use LTX ID-LoRA voice cloning".into()),
            _ => return Err("lip_sync must be auto, voice or off".into()),
        }
        let soundtrack_mode = match body.get("soundtrack_mode").and_then(Json::as_str) {
            None => None,
            Some(m @ ("frozen" | "inpaint" | "guide")) => Some(m),
            Some(_) => return Err("soundtrack_mode must be frozen, inpaint, or guide".into()),
        };
        let audio_offset = match body.get("audio_offset").filter(|v| !matches!(v, Json::Null)) {
            None => None,
            Some(v) => {
                let s = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|t| t.trim().parse().ok()))
                    .filter(|c| c.is_finite() && (0.0..=15.0).contains(c))
                    .ok_or("audio_offset must be a number between 0 and 15 seconds")?;
                (s > 0.0).then_some(s)
            }
        };
        match body.get("pipeline").and_then(Json::as_str).unwrap_or("auto") {
            "auto" | "fast" => {}
            "two_stage" => return Err("MiniMax-H3 renders in a single pass and does not use two_stage".into()),
            _ => return Err("pipeline must be auto, fast or two_stage".into()),
        }
        let align_h3 = |n: i64| -> i64 {
            if n <= 5 { 5 } else { (((n - 5) + 16) / 17 * 17 + 5).min(379) }
        };
        let explicit_length = body.get("frames").is_some_and(|v| !matches!(v, Json::Null))
            || body.get("seconds").is_some_and(|v| !matches!(v, Json::Null));
        let raw_frames = match (body.get("frames").filter(|v| !matches!(v, Json::Null)), body.get("seconds").filter(|v| !matches!(v, Json::Null))) {
            (Some(v), _) => {
                let n = v.as_i64().filter(|n| (1..=379).contains(n)).ok_or("frames must be an integer between 1 and 379")?;
                n
            }
            (None, Some(s)) => {
                let secs = s.as_f64().or_else(|| s.as_str().and_then(|t| t.trim().parse().ok())).filter(|v| v.is_finite()).ok_or("seconds must be a number")?;
                if !(0.0..=60.0).contains(&secs) || secs <= 0.0 {
                    return Err("seconds must be greater than 0 and at most 60".into());
                }
                (secs * fps as f64).round() as i64
            }
            (None, None) => int_or(model, "frames", 124),
        };
        let frames = align_h3(raw_frames.clamp(1, 379));
        let first_field = |keys: &[&str]| keys.iter().find_map(|k| body.get(k).filter(|v| !matches!(v, Json::Null)));
        let start_image = match first_field(&["input_reference", "image", "start_image", "first_frame"]) {
            Some(v) => reference_image(v, output_root, allow_local)?,
            None => None,
        };
        let end_image = match first_field(&["end_image", "last_frame"]) {
            Some(v) => reference_image(v, output_root, allow_local)?,
            None => None,
        };
        let ref_images = if body.get("images").is_some_and(|v| !matches!(v, Json::Null)) {
            let arr = body.get("images").and_then(Json::as_array).ok_or("images must be an array")?;
            if arr.len() > 16 {
                return Err("MiniMax-H3 takes at most 16 reference images".into());
            }
            let mut out_refs = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(p) = reference_image(item, output_root, allow_local)? {
                    out_refs.push(p);
                }
            }
            out_refs
        } else {
            Vec::new()
        };
        if !ref_images.is_empty() && (start_image.is_some() || end_image.is_some()) {
            return Err("MiniMax-H3 reference images and start/end keyframes cannot be combined".into());
        }
        // Model width/height sets the target pixel budget while preserving a start/end image's aspect
        // ratio unless the request itself overrides `size`/`width`/`height`.
        let (def_w, def_h) = (int_or(model, "width", 832).max(128), int_or(model, "height", 480).max(128));
        let (w, h) = match (start_image.as_ref().or(end_image.as_ref()), body_size_given(body)) {
            (Some(p), false) => image_dims(Path::new(p)).map_or((def_w, def_h), |(iw, ih)| shaped(iw, ih, def_w * def_h)),
            _ => size(body, model, (def_w, def_h))?,
        };
        if w <= 0 || h <= 0 {
            return Err("size must be positive".into());
        }
        let (mut w, mut h) = fit(w, h, 1920, 128, 32);
        let max_area = 1920.0 * 1088.0;
        if (w as f64) * (h as f64) > max_area {
            let scale = (max_area / ((w as f64) * (h as f64))).sqrt();
            w = (((w as f64 * scale) / 32.0).floor() as i64 * 32).max(128);
            h = (((h as f64 * scale) / 32.0).floor() as i64 * 32).max(128);
        }
        let mut f: Vec<(String, Json)> = vec![
            ("kind".into(), Json::str("video")),
            ("model".into(), Json::str("minimax-h3")),
            ("family".into(), Json::str("minimax-h3")),
            ("prompt".into(), Json::str(&prompt)),
            ("width".into(), Json::Int(w)),
            ("height".into(), Json::Int(h)),
            ("fps".into(), Json::Int(fps)),
            ("seed".into(), Json::Int(seed(body)?)),
            ("device".into(), Json::Int(int_or(media, "device", 0))),
            ("output_dir".into(), Json::str(output_dir(output_root, "video").to_string_lossy())),
            ("ffmpeg".into(), Json::str(config::program(root, str_or(section, "ffmpeg", "ffmpeg")).to_string_lossy())),
        ];
        let base = path_field(root, model, "base");
        if let Some(b) = &base {
            f.push(("base".into(), Json::str(b)));
        }
        for key in ["transformer", "text_encoder", "vae"] {
            match path_field(root, model, key) {
                Some(p) => f.push((key.into(), Json::str(p))),
                None if base.is_some() => {}
                None => return Err(format!("video model {name} needs {key} (or base folder)")),
            }
        }
        for key in ["tokenizer", "connector"] {
            if let Some(p) = path_field(root, model, key) {
                f.push((key.into(), Json::str(p)));
            }
        }
        if let Some(p) = path_field(root, model, "mmproj").or_else(|| path_field(root, model, "vision")) {
            f.push(("mmproj".into(), Json::str(p)));
        }
        let steps_n = match body.get("steps").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("steps").filter(|v| !matches!(v, Json::Null))) {
            None => 8,
            Some(v) => v.as_i64().filter(|n| (1..=50).contains(n)).ok_or("steps must be an integer between 1 and 50")?,
        };
        f.push(("steps".into(), Json::Int(steps_n)));
        let cfg_scale = match body.get("cfg").filter(|v| !matches!(v, Json::Null)).or_else(|| model.get("cfg").filter(|v| !matches!(v, Json::Null))) {
            None => 1.0,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..=20.0).contains(c)).ok_or("cfg must be a number from 0 to 20")?,
        };
        f.push(("cfg".into(), Json::Num(cfg_scale)));
        let shift_num = |key: &str, default: f64| -> Result<f64, String> {
            match body.get(key).filter(|v| !matches!(v, Json::Null)).or_else(|| model.get(key).filter(|v| !matches!(v, Json::Null))) {
                None => Ok(default),
                Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.1..=50.0).contains(c)).ok_or_else(|| format!("{key} must be a number from 0.1 to 50")),
            }
        };
        f.push(("video_shift".into(), Json::Num(shift_num("video_shift", 12.0)?)));
        f.push(("audio_shift".into(), Json::Num(shift_num("audio_shift", 3.0)?)));
        let audio_vae = path_field(root, model, "audio_vae");
        let base_has_audio = base.as_ref().is_some_and(|b| Path::new(b).join("audio_vae").exists());
        let audio_off = match body.get("audio") {
            None | Some(Json::Null) => false,
            Some(Json::Bool(false)) => {
                f.push(("audio".into(), Json::Bool(false)));
                true
            }
            Some(Json::Bool(true)) if audio_vae.is_some() || base_has_audio => {
                f.push(("audio".into(), Json::Bool(true)));
                false
            }
            Some(Json::Bool(true)) => return Err(format!("video model {name} has no audio VAE, so it cannot make sound")),
            Some(_) => return Err("audio must be true or false".into()),
        };
        if follows_audio {
            if audio_vae.is_none() && !base_has_audio {
                return Err(format!("video model {name} has no audio VAE, so it cannot follow a soundtrack"));
            }
            if audio_off {
                return Err("the soundtrack is the clip's audio; leave audio on".into());
            }
        }
        if !audio_off {
            if let Some(p) = audio_vae {
                f.push(("audio_vae".into(), Json::str(p)));
            }
        }
        if let Some(m) = soundtrack_mode {
            f.push(("soundtrack_mode".into(), Json::str(m)));
        }
        if let Some(off) = audio_offset {
            f.push(("audio_offset".into(), Json::Num(off)));
        }
        if let Some(t) = body.get("transcript").and_then(Json::as_str).map(str::trim).filter(|t| !t.is_empty()) {
            if t.len() > 4000 {
                return Err("transcript is limited to 4000 bytes".into());
            }
            f.push(("transcript".into(), Json::str(t)));
        }
        let mut seconds = frames as f64 / fps as f64;
        if !follows_audio || explicit_length {
            f.push(("frames".into(), Json::Int(frames)));
        }
        if let Some(v) = body.get("input_audio") {
            if let Some(p) = reference_audio(v, output_root, allow_local)? {
                f.push(("audio_file".into(), Json::str(p)));
            }
        }
        if let Some(s) = body.get("speech").filter(|v| !matches!(v, Json::Null)) {
            let mut sb = s.clone();
            if sb.get("input").is_none() {
                if let Some(t) = s.get("text").cloned() {
                    crate::util::set(&mut sb, "input", t);
                }
            }
            let (request, _, _, speech_frames) = crate::media::speech::speech_request(cfg, root, &day_dir(output_root, "speech"), &sb)
                .map_err(|e| format!("speech: {e}"))?;
            f.push(("speech".into(), request));
            if !explicit_length {
                let raw = ((speech_frames as f64 / 12.5) * fps as f64).ceil().max(5.0) as i64;
                seconds = align_h3(raw.clamp(5, 379)) as f64 / fps as f64;
            }
        }
        if let Some(p) = start_image {
            f.push(("image".into(), Json::str(p)));
        }
        if let Some(p) = end_image {
            f.push(("end_image".into(), Json::str(p)));
        }
        if !ref_images.is_empty() {
            f.push(("images".into(), Json::Arr(ref_images.iter().map(Json::str).collect())));
        }
        if let Some(loras) = model_loras(root, model, body)? {
            if loras.as_array().is_some_and(|a| !a.is_empty()) {
                f.push(("loras".into(), loras));
            }
        }
        let mut memory = residency(body, section, model)?;
        if !memory.iter().any(|(k, _)| k == "vram_gb") {
            memory.push(("vram_gb".into(), Json::Int(192)));
        }
        f.extend(memory);
        return Ok((Json::Obj(f), name, format!("{w}x{h}"), seconds));
    }
    let fps = body.get("fps").and_then(Json::as_i64).unwrap_or(int_or(section, "fps", 24));
    if !(1..=60).contains(&fps) {
        return Err("fps must be between 1 and 60".into());
    }
    let follows_audio = body.get("input_audio").is_some_and(|v| !matches!(v, Json::Null)) || body.get("speech").is_some_and(|v| !matches!(v, Json::Null));
    let explicit_length = body.get("frames").and_then(Json::as_i64).is_some() || body.get("seconds").is_some_and(|v| !matches!(v, Json::Null));
    let frames = match (body.get("frames").and_then(Json::as_i64), body.get("seconds")) {
        (Some(f), _) => f,
        (None, Some(s)) => {
            let secs = s.as_f64().or_else(|| s.as_str().and_then(|t| t.trim().parse().ok())).ok_or("seconds must be a number")?;
            if !(0.0..=60.0).contains(&secs) {
                return Err("seconds must be between 0 and 60".into());
            }
            ((secs * fps as f64 - 1.0) / 8.0).round() as i64 * 8 + 1
        }
        (None, None) => int_or(model, "frames", 49),
    }
    .clamp(9, 121);
    let frames = (frames - 1) / 8 * 8 + 1;
    // The start frame, read first: with no size asked for, the clip takes its
    // shape (at the default's pixel count), so a portrait or square frame is
    // not cropped to landscape.
    let first_field = |keys: &[&str]| keys.iter().find_map(|k| body.get(k).filter(|v| !matches!(v, Json::Null)));
    let start_image = match first_field(&["input_reference", "image", "start_image", "first_frame"]) {
        Some(v) => reference_image(v, output_root, allow_local)?,
        None => None,
    };
    let end_image = match first_field(&["end_image", "last_frame"]) {
        Some(v) => reference_image(v, output_root, allow_local)?,
        None => None,
    };
    let (w, h) = match (start_image.as_ref().or(end_image.as_ref()), size_given(body, model)) {
        (Some(p), false) => image_dims(Path::new(p)).map_or((768, 512), |(iw, ih)| shaped(iw, ih, 768 * 512)),
        _ => size(body, model, (768, 512))?,
    };
    if w <= 0 || h <= 0 {
        return Err("size must be positive".into());
    }
    // The reference's two-stage pipeline (a non-distilled first stage with
    // guidance at half size, upsampled and refined by the distilled model)
    // needs the dev weights and the latent upsampler. It did not make mouths
    // follow a soundtrack measurably better and takes four times as long, so
    // it is asked for: `pipeline` is auto or fast (one distilled pass), or two_stage.
    let dev_transformer = path_field(root, model, "dev_transformer");
    let upscaler = path_field(root, model, "spatial_upscaler");
    // Lip-synced speech (ID-LoRA): with words to say (`speech`) and the
    // model's `id_lora`, the clip's speech is generated with the picture, in
    // the speaker's voice. A supplied file (`input_audio`) is kept exactly and
    // followed as a soundtrack, unless `lip_sync` is voice (then the file is
    // the voice and its `transcript` the words, spoken again). `lip_sync`:
    // auto, voice, or off (follow any audio as a soundtrack).
    let id_lora = path_field(root, model, "id_lora");
    let has_speech = body.get("speech").is_some_and(|v| !matches!(v, Json::Null));
    let has_file_words = body.get("input_audio").is_some_and(|v| !matches!(v, Json::Null))
        && body.get("transcript").and_then(Json::as_str).is_some_and(|t| !t.trim().is_empty());
    let identity = match body.get("lip_sync").and_then(Json::as_str).unwrap_or("auto") {
        "auto" => id_lora.is_some() && has_speech,
        "voice" if id_lora.is_some() && (has_speech || has_file_words) => true,
        "voice" => return Err(format!("video model {name} needs an id_lora, and words to say, for lip_sync voice")),
        "off" => false,
        _ => return Err("lip_sync must be auto, voice or off".into()),
    };
    let two_stage = match body.get("pipeline").and_then(Json::as_str).unwrap_or("auto") {
        "auto" | "fast" => false,
        // Lip-synced speech is its own single pass.
        "two_stage" if identity => false,
        "two_stage" if upscaler.is_some() => true,
        "two_stage" => return Err(format!("video model {name} needs a spatial_upscaler for the two-stage pipeline")),
        _ => return Err("pipeline must be auto, fast or two_stage".into()),
    };
    // OpenAI sizes (1280x720, 1792x1024) exceed LTX's 1024 cap: scale, keep aspect.
    // Two stages render at half the size first, so the sides go in steps of 64.
    let (w, h) = fit(w, h, 1024, 128, if two_stage { 64 } else { 32 });
    let mut f: Vec<(String, Json)> = vec![
        ("kind".into(), Json::str("video")),
        ("model".into(), Json::str(&family)),
        ("prompt".into(), Json::str(&prompt)),
        ("width".into(), Json::Int(w)),
        ("height".into(), Json::Int(h)),
        ("fps".into(), Json::Int(fps)),
        ("seed".into(), Json::Int(seed(body)?)),
        ("device".into(), Json::Int(int_or(media, "device", 0))),
        ("output_dir".into(), Json::str(output_dir(output_root, "video").to_string_lossy())),
        ("ffmpeg".into(), Json::str(config::program(root, str_or(section, "ffmpeg", "ffmpeg")).to_string_lossy())),
    ];
    // (LTX 2.5's tokenizer is in its Gemma 4 file, and a GGUF of Gemma 3 carries its own)
    let gguf_text = path_field(root, model, "text_encoder").is_some_and(|p| p.to_ascii_lowercase().ends_with(".gguf"));
    for key in ["transformer", "text_encoder", "vae", "tokenizer"] {
        match path_field(root, model, key) {
            Some(p) => f.push((key.into(), Json::str(p))),
            None if key == "tokenizer" && (family == "ltx-2.5" || gguf_text) => {}
            None => return Err(format!("video model {name} needs {key}")),
        }
    }
    // A dev (not distilled) transformer: the reference's guided sampling (its 30 steps, CFG and STG), in one pass
    // where there are not two stages (whose first stage is guided already).
    if model.get("distilled").and_then(Json::as_bool) == Some(false) {
        match (two_stage, &dev_transformer) {
            (false, _) => f.push(("guidance".into(), Json::obj::<&str>([]))),
            // (its two stages guide the dev weights already, below)
            (true, Some(_)) => {}
            (true, None) => return Err(format!("video model {name} is a dev model: its two stages need the distilled transformer (set this as dev_transformer and the distilled one as transformer)")),
        }
    }
    // How a followed soundtrack is held: inpaint (the worker's default) or frozen.
    if let Some(m) = body.get("soundtrack_mode").and_then(Json::as_str) {
        if !matches!(m, "inpaint" | "frozen") {
            return Err("soundtrack_mode must be inpaint or frozen".into());
        }
        f.push(("soundtrack_mode".into(), Json::str(m)));
    }
    if let (true, Some(lora)) = (identity, &id_lora) {
        f.push(("identity".into(), Json::Bool(true)));
        f.push(("lora".into(), Json::obj([("path", Json::str(lora)), ("strength", Json::Num(num_or(model, "id_lora_strength", 1.0)))])));
    }
    if let (true, Some(upscaler)) = (two_stage, &upscaler) {
        // With the dev weights, stage one runs them with the reference's
        // guidance; the configured (distilled) transformer refines. Without,
        // the distilled transformer does both (the reference's distilled pipeline).
        let distilled = f.iter().find(|(k, _)| k == "transformer").map(|(_, v)| v.clone()).unwrap_or(Json::Null);
        if let Some(dev) = &dev_transformer {
            f.retain(|(k, _)| k != "transformer");
            f.push(("transformer".into(), Json::str(dev)));
            f.push(("guidance".into(), Json::obj::<&str>([])));
        }
        f.push(("refine".into(), Json::obj([("transformer", distilled), ("upsampler", Json::str(upscaler))])));
    }
    // How each step moves the latent (the worker's auto: Euler ancestral for LTX 2.5's distilled sampling).
    match body.get("sampler") {
        None | Some(Json::Null) => {}
        Some(Json::Str(s)) if ["auto", "euler", "ancestral"].contains(&s.as_str()) => f.push(("sampler".into(), Json::str(s))),
        Some(_) => return Err("sampler must be auto, euler or ancestral".into()),
    }
    // A soundtrack comes with models that have their audio VAE (LTX 2.3
    // checkpoints are their own), unless the request says `"audio": false`.
    let audio_vae = path_field(root, model, "audio_vae");
    match body.get("audio") {
        None | Some(Json::Null) => {}
        Some(Json::Bool(false)) => f.push(("audio".into(), Json::Bool(false))),
        Some(Json::Bool(true)) if audio_vae.is_some() => f.push(("audio".into(), Json::Bool(true))),
        Some(Json::Bool(true)) => return Err(format!("video model {name} has no audio VAE, so it cannot make sound")),
        Some(_) => return Err("audio must be true or false".into()),
    }
    if follows_audio {
        if audio_vae.is_none() {
            return Err(format!("video model {name} has no audio VAE, so it cannot follow a soundtrack"));
        }
        if body.get("audio") == Some(&Json::Bool(false)) {
            return Err("the soundtrack is the clip's audio; leave audio on".into());
        }
        if body.get("input_audio").is_some_and(|v| !matches!(v, Json::Null)) && body.get("speech").is_some_and(|v| !matches!(v, Json::Null)) {
            return Err("send input_audio or speech, not both".into());
        }
    }
    if let Some(p) = audio_vae {
        f.push(("audio_vae".into(), Json::str(p)));
    }
    if let Some(t) = body.get("transcript").and_then(Json::as_str).map(str::trim).filter(|t| !t.is_empty()) {
        if t.len() > 4000 {
            return Err("transcript is limited to 4000 bytes".into());
        }
        f.push(("transcript".into(), Json::str(t)));
    }
    if let Some(g) = body.get("a2v_guidance").filter(|v| !matches!(v, Json::Null)) {
        let g = g.as_f64().filter(|g| (1.0..=10.0).contains(g)).ok_or("a2v_guidance must be a number from 1 to 10")?;
        f.push(("a2v_guidance".into(), Json::Num(g)));
    }
    // Without a length, the worker makes the clip as long as the soundtrack.
    let mut seconds = (frames - 1) as f64 / fps as f64;
    if !follows_audio || explicit_length {
        f.push(("frames".into(), Json::Int(frames)));
    }
    if let Some(v) = body.get("input_audio") {
        if let Some(p) = reference_audio(v, output_root, allow_local)? {
            f.push(("audio_file".into(), Json::str(p)));
            if !explicit_length {
                seconds = 120.0 / fps as f64;
            }
        }
    }
    if let Some(s) = body.get("speech").filter(|v| !matches!(v, Json::Null)) {
        // What to say and in which voice: `input` (or `text`), `voice` (a saved
        // voice or an OpenAI name), `instructions`, `language`, `seed`, `model`.
        let mut sb = s.clone();
        if sb.get("input").is_none() {
            if let Some(t) = s.get("text").cloned() {
                crate::util::set(&mut sb, "input", t);
            }
        }
        let (request, _, _, speech_frames) = crate::media::speech::speech_request(cfg, root, &day_dir(output_root, "speech"), &sb).map_err(|e| format!("speech: {e}"))?;
        f.push(("speech".into(), request));
        // A saved voice's sample is the ID-LoRA reference (the line itself otherwise).
        if identity {
            let dir = crate::media::speech::voices_dir(cfg, root);
            let saved = match crate::media::speech::inline_voice(s) {
                Some(v) => crate::media::speech::inline_sample(v, &output_dir(output_root, "video")).map_err(|e| format!("speech: {e}"))?,
                None => s.get("voice").and_then(Json::as_str).filter(|n| crate::media::speech::valid_name(n)).map(|n| crate::media::speech::sample_file(&dir, n)).filter(|p| p.is_file()),
            };
            if let Some(sample) = saved {
                f.push(("reference_voice".into(), Json::str(sample.to_string_lossy())));
            }
        }
        if !explicit_length {
            // Speech runs at 12.5 frames a second; the clip stops at 121 video frames.
            seconds = (speech_frames as f64 / 12.5).min(120.0 / fps as f64);
        }
    }
    if let Some(p) = start_image {
        f.push(("image".into(), Json::str(p)));
    }
    // What the video should not show (watermarks, text…): the model's, and the
    // request's added to it. Distilled models steer by it with NAG; `nag` tunes that.
    let negative: Vec<&str> = [model.get("negative_prompt"), body.get("negative_prompt")]
        .into_iter()
        .filter_map(|v| v.and_then(Json::as_str).map(str::trim))
        .filter(|s| !s.is_empty())
        .collect();
    if !negative.is_empty() {
        f.push(("negative_prompt".into(), Json::str(negative.join(", "))));
    }
    if let Some(nag @ Json::Obj(_)) = body.get("nag").or_else(|| model.get("nag")) {
        f.push(("nag".into(), nag.clone()));
    }
    if let Some(p) = end_image {
        f.push(("end_image".into(), Json::str(p)));
    }
    if body.get("prompt_cache").and_then(Json::as_bool).unwrap_or(true) {
        // Incognito jobs build under `.incognito/`: no prompt cache for them.
        if !output_root.components().any(|c| c.as_os_str() == ".incognito") {
            f.push(("cache_dir".into(), Json::str(output_root.join(".ltx-prompt-cache").to_string_lossy())));
        }
    }
    let mut memory = residency(body, section, model)?;
    // The video worker reads vram_gb as a cap it lowers to what is free.
    if !memory.iter().any(|(k, _)| k == "vram_gb") {
        memory.push(("vram_gb".into(), Json::Int(192)));
    }
    f.extend(memory);
    Ok((Json::Obj(f), name, format!("{w}x{h}"), seconds))
}

/// The enabled language model `requested` names, else the default one.
pub fn resolve_model(cfg: &Json, requested: Option<&str>) -> Option<String> {
    let llm = cfg.get("llm")?;
    let enabled: Vec<&Json> = llm.get("models").and_then(Json::as_array).unwrap_or(&[]).iter().filter(|m| bool_or(m, "enabled", true)).collect();
    let named = |n: &str| enabled.iter().find(|m| str_or(m, "name", "") == n).map(|m| str_or(m, "name", "").to_string());
    requested.and_then(named).or_else(|| named(str_or(llm, "default_model", ""))).or_else(|| enabled.first().map(|m| str_or(m, "name", "").to_string()))
}

/// The GPUs a language model runs on: its own `devices`, else the LLM's
/// `devices`, else the first two (oaiy-llm-server's default).
pub fn model_devices(cfg: &Json, name: &str) -> Vec<i64> {
    let llm = cfg.get("llm");
    let ints = |v: Option<&Json>| -> Vec<i64> { v.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect() };
    let model = llm.and_then(|l| l.get("models")).and_then(Json::as_array).unwrap_or(&[]).iter()
        .find(|m| str_or(m, "name", "") == name);
    let own = model.map(|m| ints(m.get("devices"))).unwrap_or_default();
    if model.is_some_and(crate::llm::is_neutrino) {
        // Fermion binds exactly one card, so unrelated media on another card can keep running.
        return vec![own.first().copied().or_else(|| ints(llm.and_then(|l| l.get("devices"))).first().copied()).unwrap_or(0)];
    }
    if !own.is_empty() {
        return own;
    }
    let all = ints(llm.and_then(|l| l.get("devices")));
    if all.is_empty() { vec![0, 1] } else { all }
}

/// Whether language model `model` (None: the default) and media jobs take turns:
/// `llm_policy` `pause_llm` always, `coexist` never, `auto` when the model runs on
/// the media GPU. A model elsewhere keeps answering while media runs.
pub fn needs_media_gpu(cfg: &Json, model: Option<&str>) -> bool {
    let media = cfg.get("media").cloned().unwrap_or(Json::Null);
    // (a pinned language model is never stopped for media: they run beside it)
    if pinned(cfg) {
        return false;
    }
    match str_or(&media, "llm_policy", "auto") {
        "coexist" => false,
        "pause_llm" => true,
        _ => resolve_model(cfg, model).is_some_and(|m| model_devices(cfg, &m).contains(&int_or(&media, "device", 0))),
    }
}

/// Whether a job of `kind` with `request` is made on the eGPU's card (a Mac's, `crate::llm::egpu`): a job on WebGPU (every
/// one of the worker's: pictures, video, music, sound effects, speech, 3D models, picture tools), where the eGPU is
/// switched on and answers with OAIY's own engine; pictures where it makes them (`llm.egpu.images`), the others where
/// it makes media (`llm.egpu.media`), each on unless switched off.
pub fn on_card(cfg: &Json, kind: Kind, request: &Json) -> bool {
    // (a pinned language model the card holds is never let go for media)
    let held = cfg.get("llm").is_some_and(|llm| pinned(cfg) && !crate::llm::holds_a_model(llm));
    for_card(cfg, kind, request) && !held
}

/// Whether a job of `kind` is the eGPU's card's to make, the card's language model aside: the eGPU switched on with
/// OAIY's own engine, and the job's kind (pictures, or the other media) not switched off for it.
fn for_card(cfg: &Json, kind: Kind, request: &Json) -> bool {
    let Some(llm) = cfg.get("llm") else { return false };
    let egpu = llm.get("egpu").unwrap_or(&Json::Null);
    let wanted = if kind == Kind::Image { bool_or(egpu, "images", true) } else { bool_or(egpu, "media", true) };
    wanted && crate::llm::egpu::enabled(llm) && crate::llm::egpu::webgpu(llm) && request.get("backend").is_none_or(|b| b.as_str() == Some("webgpu"))
}

/// Whether a job the card is for, which the card's pinned language model keeps from it, is refused rather than made on
/// this computer's GPU: so unless `media.fallback_here` says otherwise (speech aside, which a call speaks on this
/// computer's GPU by design). A Mac's GPU is its language model's; a picture there is slow and heats it.
fn refused_here(cfg: &Json, kind: Kind, request: &Json) -> bool {
    kind != Kind::Speech && for_card(cfg, kind, request) && !on_card(cfg, kind, request) && !falls_back_here(cfg)
}

/// Whether the language model is pinned (`llm.pinned`): never let go for media, nor when it is idle.
pub fn pinned(cfg: &Json) -> bool {
    cfg.get("llm").is_some_and(|l| bool_or(l, "pinned", false))
}

/// Whether a job the card could make takes it now: speech only where the card is lent already, or its language model
/// is not loaded there. A line is spoken about as fast on the Mac's GPU as on the card (its talker's steps are small
/// kernels, each a launch across the link), and lending the card for it would put the language model away for a
/// reload of a minute or more (the 27B from an external drive); a picture, a song or a sound effect is made 8 to 17
/// times as fast there, and takes it.
fn takes_card(kind: Kind, lent: bool, llm_loaded: bool) -> bool {
    kind != Kind::Speech || lent || !llm_loaded
}

/// Whether a job on the card is the kept worker's (`oaiy-media --serve`, which takes Qwen Image and MOSS-Image pictures):
/// the others are a worker's of their own, as on this computer.
fn kept_on_card(kind: Kind, request: &Json) -> bool {
    kind == Kind::Image && request.get("architecture").is_none_or(|a| matches!(a.as_str(), Some("qwen-image" | "moss-image" | "flux3-klein" | "ming-image" | "minimax-h3-image" | "ideogram-4.6")))
}

/// Where a worker making pictures on a Mac's eGPU runs their text encoders: on the card, every one
/// (`OAIY_TEXT_ENCODER_GPU=card`), and read from their files as they encode rather than kept there
/// (`OAIY_TEXT_ENCODER_KEEP=0`). The Mac's GPU is its language model's, and the pictures' models stay warm side by side:
/// MOSS-Image's 8-step Q8_0 and FLUX 3 Klein with both encoders kept had the card full (an allocation failed); without
/// them the card's peak is 16.5 GB. A new prompt's encoding takes 2.4 s for MOSS-Image's 9B (0.2 s kept), 1 s for
/// Klein's 4B. Where the studio's own environment says otherwise, that is passed on instead.
fn text_encoders_beside_card(command: &mut std::process::Command) {
    for (name, value) in [("OAIY_TEXT_ENCODER_GPU", "card"), ("OAIY_TEXT_ENCODER_KEEP", "0")] {
        if std::env::var_os(name).is_none() {
            command.env(name, value);
        }
    }
}

/// Whether media the eGPU's card was to make are made on this computer's GPU when the card cannot
/// (`media.fallback_here`, off unless set): off, the job fails with the card's reason, a job out of memory having been
/// tried on the card once more with everything idle let go. On a Mac the GPU is its language model's: a picture model
/// there is several times slower, heats it, and can take the memory the language model needs.
fn falls_back_here(cfg: &Json) -> bool {
    cfg.get("media").is_some_and(|m| bool_or(m, "fallback_here", false))
}

/// Whether the kept worker holds a model of family `kept` beside one of family `new` that it loads (as `oaiy-media
/// --serve` keeps them): MOSS-Image's and FLUX 3 Image Klein's side by side, a family's one model at a time, Qwen
/// Image's alone.
fn kept_beside(kept: &str, new: &str) -> bool {
    kept != new && matches!((kept, new), ("moss-image", "flux3-klein") | ("flux3-klein", "moss-image"))
}

/// Whether a job on this computer's GPU is the kept worker's: a Qwen Image or MOSS-Image picture on WebGPU (the models
/// the worker keeps are WebGPU's alone).
fn kept_here(kind: Kind, request: &Json) -> bool {
    kept_on_card(kind, request) && request.get("backend").is_none_or(|b| b.as_str() == Some("webgpu"))
}

/// How long a picture waits for the eGPU's language model to finish the requests it is answering, before it is made
/// on this computer instead.
const CARD_WAIT: Duration = Duration::from_secs(5 * 60);

/// Whether a media job can stop the LLM at all: `llm_policy` `pause_llm`
/// always, `coexist` never, `auto` when the media device is one the LLM uses
/// (its `devices`, or those of an enabled model with GPUs of its own).
pub fn pauses_llm(cfg: &Json) -> bool {
    if pinned(cfg) {
        return false;
    }
    let media = cfg.get("media").cloned().unwrap_or(Json::Null);
    let device = int_or(&media, "device", 0);
    let llm = cfg.get("llm");
    let ints = |v: Option<&Json>| -> Vec<i64> { v.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect() };
    let mut devices = ints(llm.and_then(|l| l.get("devices")));
    let own: Vec<i64> = llm.and_then(|l| l.get("models")).and_then(Json::as_array).unwrap_or(&[]).iter()
        .filter(|m| bool_or(m, "enabled", true))
        .flat_map(|m| ints(m.get("devices")))
        .collect();
    if !devices.is_empty() || own.is_empty() {
        devices.extend(own);
    } else {
        // No global list: oaiy-llm-server takes the first two GPUs for the others.
        devices = own.into_iter().chain([0, 1]).collect();
    }
    match str_or(&media, "llm_policy", "auto") {
        "coexist" => false,
        "pause_llm" => true,
        // Without explicit devices oaiy-llm-server takes the first two GPUs.
        _ => if devices.is_empty() { device < 2 } else { devices.contains(&device) },
    }
}

/// Whether a job's error says it ran out of memory (the GPU's or the computer's): such a job is tried once more.
fn out_of_memory(error: &str) -> bool {
    let e = error.to_ascii_lowercase();
    // (the eGPU's card says "tinygpu: MemoryError: Allocation of 512.00 MB failed on NV")
    ["out of memory", "outofmemory", "out-of-memory", "no room on the gpu", "failed to allocate", "allocation failed", "insufficient memory", "memoryerror", "(oom)", " oom "].iter().any(|w| e.contains(w))
}

/// Progress (0-100) and a stage label from one worker event line.
fn progress_of(kind: Kind, n: usize, e: &Json) -> Option<(f64, String)> {
    let stage = e.get("stage").and_then(Json::as_str)?.to_string();
    let i = |k: &str| e.get(k).and_then(Json::as_i64).unwrap_or(0) as f64;
    let n = n.max(1) as f64;
    let p = match (kind, stage.as_str()) {
        (Kind::Image, "encoding_text") if i("layers") > 0.0 => {
            let frac = (i("layer") / i("layers")).clamp(0.0, 1.0);
            match e.get("component").and_then(Json::as_str) {
                Some("mllm") => 1.0 + 3.0 * frac,
                Some("connector") => 4.0 + 1.0 * frac,
                _ => 2.0 + 3.0 * frac,
            }
        }
        (Kind::Image, "encoding_text") => 1.0,
        (Kind::Image, "encoding_prompt") if i("total") > 0.0 => 1.0 + 7.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Image, "encoding_reference") => 5.0,
        (Kind::Image, "encoding_references") => 8.0 + if i("total") > 0.0 { 3.0 * (i("step") / i("total")).clamp(0.0, 1.0) } else { 0.0 },
        (Kind::Image, "loading_transformer") if i("blocks") > 0.0 => 5.0 + 9.0 * i("block") / i("blocks"),
        (Kind::Image, "loading_transformer") if i("total") > 0.0 => 11.0 + 7.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Image, "denoising") if i("total") > 0.0 => 18.0 + 72.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Image, "loading_vae") if i("total") > 0.0 => 90.0 + 2.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Image, "loading_vae") => 14.5,
        (Kind::Image, "sampling") if i("steps") > 0.0 => 15.0 + 80.0 * ((i("image") - 1.0) + i("step") / i("steps")) / n,
        (Kind::Image, "image_saved") => 15.0 + 80.0 * i("image") / n,
        (Kind::Image, "decoding") if i("total") > 0.0 => 92.0 + 7.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Image, "decoding") => 15.0 + 80.0 * i("image") / n - 1.0,
        (Kind::Image, "loading_unet" | "encoding_prompt") => 5.0 + 80.0 * (i("image") - 1.0).max(0.0) / n,
        (Kind::Image, _) => 3.0,
        // MiniMax-H3 joint video + stereo audio stages (`step`/`total`).
        (Kind::Video, "encoding_references") => 1.0 + if i("total") > 0.0 { 4.0 * (i("step") / i("total")).clamp(0.0, 1.0) } else { 0.0 },
        (Kind::Video, "encoding_prompt") if i("total") > 0.0 => 5.0 + 10.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "loading_transformer") if i("total") > 0.0 => 15.0 + 8.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "denoising") if i("total") > 0.0 => 23.0 + 57.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "loading_vae") if i("total") > 0.0 => 80.0 + 2.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "decoding") if i("total") > 0.0 => 82.0 + 10.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "decoding_audio") if i("total") > 0.0 => 92.0 + 4.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "encoding_video") if i("total") > 0.0 => 96.0 + 3.0 * (i("step") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "loading") => 5.0,
        (Kind::Video, "loaded") => 15.0,
        (Kind::Video, "generating") if i("chunks") > 0.0 => 15.0 + 82.0 * (i("chunk") / i("chunks")).clamp(0.0, 1.0),
        // Speech to follow comes first, then its reading.
        (Kind::Video, "speaking") if i("total") > 0.0 => 1.0 + 3.0 * (1.0 - (-3.0 * i("current") / i("total")).exp()),
        (Kind::Video, "decoding_speech" | "reading_soundtrack") => 4.0,
        (Kind::Video, "encoding_soundtrack") => 5.0,
        (Kind::Video, "encoding_video_prompt") if i("total") > 0.0 => 3.0 + 12.0 * i("current") / i("total"),
        (Kind::Video, "video_text_connector") => 16.0,
        (Kind::Video, "video_denoising") if i("total") > 0.0 => 18.0 + 67.0 * i("current") / i("total"),
        (Kind::Video, "encoding_negative_prompt") => 16.0,
        (Kind::Video, "upsampling_latent" | "loading_refine_model") => 85.0,
        (Kind::Video, "refining_video") if i("total") > 0.0 => 85.0 + 2.0 * i("current") / i("total"),
        (Kind::Video, "decoding_video") => 87.0,
        (Kind::Video, "upscaling") if i("total") > 0.0 => 5.0 + 90.0 * (i("current") / i("total")).clamp(0.0, 1.0),
        (Kind::Video, "encoding_mp4") => 95.0,
        (Kind::Video, _) => 2.0,
        // `n` holds the expected frame count; the curve never quite reaches it.
        (Kind::Speech, "speaking") => 8.0 + 84.0 * (1.0 - (-i("current") / n).exp()),
        (Kind::Speech, "designing_voice") => 5.0 + 30.0 * i("current"),
        (Kind::Speech, "decoding_speech") => 95.0,
        (Kind::Speech, _) => 3.0,
        // `n` holds the most frames the song may have; it may end sooner.
        (Kind::Music, "loading_music_model") if i("total") > 0.0 => 2.0 + 6.0 * i("current") / i("total"),
        (Kind::Music, "composing") => 8.0 + 52.0 * i("current") / n,
        (Kind::Music, "loading_renderer") if i("total") > 0.0 => 60.0 + 4.0 * i("current") / i("total"),
        (Kind::Music, "rendering") if i("total") > 0.0 => 64.0 + 34.0 * i("current") / i("total"),
        (Kind::Music, "quantizing") if i("total") > 0.0 => 2.0 + 96.0 * i("current") / i("total"),
        (Kind::Music, _) => 2.0,
        (Kind::Sound, "encoding_prompt") => 3.0,
        (Kind::Sound, "loading_sound_model") => 8.0,
        (Kind::Sound, "generating_sound") if i("total") > 0.0 => 10.0 + 85.0 * i("current") / i("total"),
        (Kind::Sound, "decoding_sound") => 96.0,
        (Kind::Sound, _) => 2.0,
        (Kind::Model3d, "preparing_image") => 1.0,
        (Kind::Model3d, "encoding_image") => 3.0 + 3.0 * i("current"),
        (Kind::Model3d, "making_structure") if i("total") > 0.0 => 10.0 + 12.0 * i("current") / i("total"),
        (Kind::Model3d, "making_shape") if i("total") > 0.0 => 22.0 + 40.0 * i("current") / i("total"),
        (Kind::Model3d, "making_texture") if i("total") > 0.0 => 62.0 + 20.0 * i("current") / i("total"),
        (Kind::Model3d, "decoding") => 80.0 + 5.0 * i("current"),
        // Remeshing, simplifying, then unwrapping and baking the textures: about 40 s on the CPU.
        (Kind::Model3d, "meshing") if i("total") > 0.0 => 85.0 + 14.0 * i("current") / i("total"),
        (Kind::Model3d, _) => 1.0,
        (Kind::Picture, "removing_background") => 10.0 + 85.0 * i("current"),
        (Kind::Picture, "upscaling") if i("total") > 0.0 => 5.0 + 90.0 * i("current") / i("total"),
        (Kind::Picture, _) => 2.0,
    };
    Some((p, stage))
}

impl Media {
    pub fn new() -> Media {
        let log = Arc::new(LogRing::new(2000));
        Media {
            speech_stream: Arc::new(speech::TtsStreamManager::new(Arc::clone(&log))),
            jobs: Mutex::new(VecDeque::new()),
            changed: Condvar::new(),
            broker: Mutex::new(Broker { chats: 0, media: false, waiting_media: false, speaking: 0, live: 0, waiting_chats: 0 }),
            broker_changed: Condvar::new(),
            queue_signal: Condvar::new(),
            serving: Mutex::new(None),
            log,
            card_used: Mutex::new(None),
            memory_probe: Mutex::new(None),
            releasing: AtomicBool::new(false),
            pins: Mutex::new(pins::States::new()),
            closed: AtomicBool::new(false),
            pins_held: Mutex::new(None),
            ended_by_itself: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Stopped for good ([`Media::closed`]), as the studio stops (`crate::Studio::shutdown`). Set under the queue's
    /// lock and the runner told: waiting for a job with none queued it waits with no end, and would never see it.
    pub fn close(&self) {
        let _jobs = self.lock();
        self.closed.store(true, Ordering::SeqCst);
        self.queue_signal.notify_all();
        self.changed.notify_all();
    }

    /// Whether media has stopped for good ([`Media::close`]).
    pub fn closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Every job not finished cancelled, incognito ones too (a pin's loading is one: [`Media::list`] shows none of
    /// them). Whether any was.
    pub fn cancel_all(&self) -> bool {
        let ids: Vec<String> = self.lock().iter().filter(|j| !j.finished()).map(|j| j.id.clone()).collect();
        // (each one, not up to the first: a loop, not `any`)
        let mut any = false;
        for id in &ids {
            any |= self.cancel(id);
        }
        any
    }

    /// The pinned picture models not loaded again by themselves after a GPU fault, `why` (`pins::FAULT_HELD`): what
    /// has one loaded stays so, what has not is shown held ([`pins::State::Held`]), until a person pins or unpins
    /// one ([`Media::pins_asked`]) or the studio starts again. The runner waits a while after a fault before the next
    /// job, and the warm job the pins' keeper queued meanwhile loaded the model on the card that had just reset.
    pub(crate) fn hold_pins(&self, why: &str) {
        *self.pins_held.lock().unwrap_or_else(|p| p.into_inner()) = Some(why.to_string());
    }

    /// Why the pinned picture models are not loaded again by themselves, where they are not: a GPU fault
    /// ([`Media::hold_pins`]), or the kept worker found ended by itself more than once (`pins::WORKER_ENDED`).
    pub(crate) fn pins_hold(&self) -> Option<String> {
        let fault = self.pins_held.lock().unwrap_or_else(|p| p.into_inner()).clone();
        fault.or_else(|| (self.ended_by_itself.load(Ordering::SeqCst) > 1).then(|| pins::WORKER_ENDED.to_string()))
    }

    /// A person pinned `model` (again: `pin`) or unpinned it, with `POST /api/resources/pins` or `/unpin`: the pins are
    /// loaded by themselves again (a hold after a GPU fault lifted, the worker's endings forgotten), and a pin of
    /// `model` that was held, or had failed, is loaded at the keeper's next look. An unpinned one is forgotten there.
    pub(crate) fn pins_asked(&self, model: &str, pin: bool) {
        *self.pins_held.lock().unwrap_or_else(|p| p.into_inner()) = None;
        self.ended_by_itself.store(0, Ordering::SeqCst);
        let mut states = self.pin_states();
        if pin && matches!(states.get(model), Some(pins::State::Held(_) | pins::State::Failed(..))) {
            states.remove(model);
        }
    }

    /// Where each pinned picture model stands ([`pins::tend`] keeps it).
    pub fn pin_states(&self) -> std::sync::MutexGuard<'_, pins::States> {
        self.pins.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The pinned model the kept picture worker holds, where it holds one (`media.pinned`): it is kept whatever the keep
    /// time, and a job that would let it go is refused.
    fn holds_pinned(&self, cfg: &Json) -> Option<String> {
        self.holds_pinned_where(cfg, None)
    }

    /// As [`Self::holds_pinned`], for the kept worker on the eGPU's card (`Some(true)`) or on this computer's GPU
    /// (`Some(false)`) alone.
    fn holds_pinned_where(&self, cfg: &Json, on_card: Option<bool>) -> Option<String> {
        let wanted = pins::pinned(cfg);
        if wanted.is_empty() {
            return None;
        }
        let slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
        slot.as_ref()
            .filter(|s| on_card.is_none_or(|card| s.local != card))
            .and_then(|s| s.models.iter().map(|(_, m)| m).find(|m| wanted.contains(m)).cloned())
    }

    /// The kept worker forgotten where it ended by itself while it waited (it crashed): what it kept is not loaded any
    /// more, so a pin of it is loaded again and the card is not kept for it. One doing a job is the job's to see (the
    /// job holds it, so it is not waited for here). Counted ([`Media::pins_hold`]): it is loaded again once by itself.
    pub(crate) fn reap_ended(&self) {
        // (taken from its place under the same lock it was found idle and ended under: the lock let go between the two,
        // the runner could give it a job meanwhile, and the worker then killed was that job's)
        let ended = match self.serving.try_lock() {
            Ok(mut slot) => {
                let gone = slot.as_mut().is_some_and(|s| !s.busy && !matches!(s.child.try_wait(), Ok(None)));
                if gone { slot.take() } else { None }
            }
            Err(_) => None,
        };
        if let Some(s) = ended {
            self.log.push("the kept image worker had ended by itself");
            self.ended_by_itself.fetch_add(1, Ordering::SeqCst);
            self.end_worker(s, true, "it had ended by itself");
        }
    }

    /// Why `job` is not run while the kept worker holds pinned `held` on the GPU it needs.
    fn held_by_pin(held: &str, job: &Job) -> String {
        format!("the GPU keeps the pinned picture model {held} loaded, and {} would let it go: unpin it (OAIY Network, or POST /api/resources/unpin) to run this here", job.model)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<Job>> {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Queue a prepared job; returns its id.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(&self, kind: Kind, request: Json, model: String, size: String, n: usize, seconds: f64, keep: usize, scratch: Option<PathBuf>) -> Job {
        self.submit_with_release(kind, request, model, size, n, seconds, keep, scratch, false)
    }

    /// Queue a prepared job with its initial `release` flag set atomically before waking the runner.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_with_release(&self, kind: Kind, request: Json, model: String, size: String, n: usize, seconds: f64, keep: usize, scratch: Option<PathBuf>, release: bool) -> Job {
        let prompt = str_or(&request, "prompt", "").to_string();
        // (once media has stopped, a job that comes, from a request answered as the studio stopped, is cancelled as it
        // comes: no runner is left to run it, and its caller would wait for it to its end)
        let closed = self.closed();
        let job = Job {
            id: random_id(match kind {
                Kind::Image => "img_",
                Kind::Video => "video_",
                Kind::Speech => "speech_",
                Kind::Music => "music_",
                Kind::Sound => "sfx_",
                Kind::Model3d => "m3d_",
                Kind::Picture => "pic_",
            }),
            kind,
            status: if closed { "cancelled" } else { "queued" }.into(),
            progress: 0.0,
            stage: if closed { "cancelled" } else { "queued" }.into(),
            created_at: now(),
            completed_at: closed.then(now),
            prompt,
            model,
            size,
            seconds,
            n,
            request,
            result: Json::Null,
            files: Vec::new(),
            preview: None,
            error: closed.then(|| "the studio is stopping".to_string()),
            cancel: Arc::new(AtomicBool::new(closed)),
            incognito: scratch.is_some(),
            scratch,
            expires_at: None,
            forget: false,
            queued: std::time::Instant::now(),
            started: None,
            stages: Vec::new(),
            device: None,
            release,
        };
        let mut jobs = self.lock();
        // Forget the oldest finished jobs beyond `keep` (their files stay on disk).
        // Not ones that just finished: a synchronous request may still be about
        // to read its result. Incognito jobs expire on their own.
        let settled = |j: &Job| j.finished() && !j.incognito && j.completed_at.is_some_and(|t| now().saturating_sub(t) > 120);
        while jobs.len() >= keep.max(1) {
            match jobs.iter().position(settled) {
                Some(i) => {
                    jobs.remove(i);
                }
                None => break,
            }
        }
        jobs.push_back(job.clone());
        self.queue_signal.notify_all();
        self.changed.notify_all();
        job
    }

    pub fn get(&self, id: &str) -> Option<Job> {
        self.lock().iter().find(|j| j.id == id).cloned()
    }

    /// Jobs for lists and the gallery: incognito ones never appear.
    pub fn list(&self) -> Vec<Job> {
        self.lock().iter().rev().filter(|j| !j.incognito).cloned().collect()
    }

    /// Unfinished incognito jobs as progress only: no prompt, model or files,
    /// so the UI can show that the GPU is busy (and offer Cancel) without
    /// listing what the job is.
    pub fn private_activity(&self) -> Json {
        Json::Arr(
            self.lock()
                .iter()
                .filter(|j| j.incognito && !j.finished())
                .map(|j| {
                    Json::obj([
                        ("id", Json::str(&j.id)),
                        ("kind", Json::str(j.kind.name())),
                        ("status", Json::str(&j.status)),
                        ("progress", Json::Num(j.progress)),
                        ("stage", Json::str(&j.stage)),
                    ])
                })
                .collect(),
        )
    }

    /// The job on the GPU now, if any (incognito included): kind and progress.
    pub fn running(&self) -> Option<(Kind, f64)> {
        self.lock().iter().find(|j| j.status == "in_progress").map(|j| (j.kind, j.progress))
    }

    /// Chat requests holding the LLM right now.
    pub fn chats_active(&self) -> usize {
        self.broker.lock().unwrap_or_else(|p| p.into_inner()).chats
    }

    /// Remove a job and, for incognito ones, everything it wrote.
    pub fn purge(&self, id: &str) {
        let gone: Vec<Job> = {
            let mut jobs = self.lock();
            let (gone, keep): (Vec<Job>, Vec<Job>) = jobs.drain(..).partition(|j| j.id == id);
            jobs.extend(keep);
            gone
        };
        for job in gone {
            if let Some(dir) = &job.scratch {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    /// Delete incognito jobs past their expiry, and `forget`-marked ones that
    /// have finished. Call periodically.
    pub fn sweep(&self) {
        let due: Vec<String> = self
            .lock()
            .iter()
            // An incognito job cancelled while queued never reached the runner
            // that stamps `expires_at`: nothing is left to deliver, so it goes.
            .filter(|j| j.finished() && (j.forget || j.expires_at.map_or(j.incognito, |t| now() >= t)))
            .map(|j| j.id.clone())
            .collect();
        for id in due {
            self.purge(&id);
        }
    }

    pub fn busy(&self) -> bool {
        self.lock().iter().any(|j| !j.finished())
    }

    /// Forget a job (its files stay, unless incognito). A running one is
    /// cancelled and forgotten once it stops.
    pub fn remove(&self, id: &str) -> bool {
        self.cancel(id);
        let finished = {
            let mut jobs = self.lock();
            let Some(j) = jobs.iter_mut().find(|j| j.id == id) else { return false };
            j.forget = true;
            j.finished()
        };
        if finished {
            self.purge(id);
        }
        true
    }

    pub fn cancel(&self, id: &str) -> bool {
        let mut jobs = self.lock();
        let Some(j) = jobs.iter_mut().find(|j| j.id == id) else { return false };
        if j.finished() {
            return false;
        }
        j.cancel.store(true, Ordering::Relaxed);
        if j.status == "queued" {
            j.status = "cancelled".into();
            j.stage = "cancelled".into();
            j.completed_at = Some(now());
        }
        self.changed.notify_all();
        // The runner re-checks the queue: if this was the last job, the LLM it
        // paused comes back.
        self.queue_signal.notify_all();
        true
    }

    /// Wait until the job finishes (or `timeout`); the latest state either way.
    pub fn wait(&self, id: &str, timeout: Duration) -> Option<Job> {
        let deadline = std::time::Instant::now() + timeout;
        let mut jobs = self.lock();
        loop {
            let job = jobs.iter().find(|j| j.id == id)?.clone();
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if job.finished() || left.is_zero() {
                return Some(job);
            }
            jobs = self.changed.wait_timeout(jobs, left.min(Duration::from_secs(1))).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut Job)) {
        let noted = {
            let mut jobs = self.lock();
            jobs.iter_mut().find(|j| j.id == id).and_then(|j| {
                let before = j.stage.clone();
                f(j);
                (j.stage != before && j.started.is_some()).then(|| {
                    j.note_stage();
                    (j.stages.len() - 1, j.device.clone())
                })
            })
        };
        // (a new stage's memory, read outside the jobs' lock: the card's word, or this computer's GPU)
        if let Some((i, device)) = noted {
            let probe = self.memory_probe.lock().unwrap_or_else(|p| p.into_inner()).clone();
            if let Some(mb) = device.as_deref().and_then(|d| probe.as_ref().and_then(|probe| probe(d))) {
                if let Some(j) = self.lock().iter_mut().find(|j| j.id == id) {
                    if let Some(s) = j.stages.get_mut(i) {
                        s.memory_mb = Some(mb);
                    }
                }
            }
        }
        self.changed.notify_all();
    }

    /// The picture worker kept between pictures, where there is one.
    pub fn kept_worker(&self) -> Option<KeptWorker> {
        let slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
        slot.as_ref().map(|s| KeptWorker { models: s.models.iter().map(|(_, m)| m.clone()).collect(), device: s.device.clone(), idle_seconds: s.idle_since.elapsed().as_secs_f64(), pid: s.child.id() })
    }

    /// The job running, where one is: `{id, kind, model, device, stage, seconds}`.
    pub fn running_job(&self) -> Option<Json> {
        let jobs = self.lock();
        jobs.iter().find(|j| j.status == "in_progress").map(|j| {
            Json::obj([
                ("id", Json::str(if j.incognito { "incognito" } else { &j.id })),
                ("kind", Json::str(j.kind.name())),
                ("model", Json::str(&j.model)),
                ("device", j.device.as_deref().map_or(Json::Null, Json::str)),
                ("stage", Json::str(&j.stage)),
                ("seconds", Json::Num(j.started.map_or(0., |s| (s.elapsed().as_secs_f64() * 10.).round() / 10.))),
            ])
        })
    }

    /// Let `id`'s models go as soon as it is done (a flow's last picture: the next node wants another model).
    pub fn release_after(&self, id: &str) {
        let mut jobs = self.lock();
        if let Some(j) = jobs.iter_mut().find(|j| j.id == id) {
            j.release = true;
        }
    }

    /// Let the picture worker and the lent card go as soon as no job is running or waiting (`POST
    /// /api/resources/release`), whatever the keep time.
    pub fn release_now(&self) {
        self.releasing.store(true, Ordering::Relaxed);
        self.speech_stream.let_go("asked");
        crate::resources::event("release", "", "", "asked: the picture worker and the lent card let go once the queue is empty");
        self.queue_signal.notify_all();
    }

    /// The jobs waiting in the queue.
    pub fn queued(&self) -> usize {
        self.lock().iter().filter(|j| j.status == "queued").count()
    }

    /// The chat requests being answered now (each a lease on its model).
    pub fn chats(&self) -> usize {
        self.broker.lock().unwrap_or_else(|p| p.into_inner()).chats
    }

    /// What reads a device's memory in use (MB) for the jobs' stages: `egpu` the card's, `gpu{n}` this computer's.
    pub fn set_memory_probe(&self, probe: Arc<dyn Fn(&str) -> Option<i64> + Send + Sync>) {
        *self.memory_probe.lock().unwrap_or_else(|p| p.into_inner()) = Some(probe);
    }

    /// The runner told to look again at what is kept and what waits to come back.
    pub(crate) fn wake(&self) {
        // (under the queue's lock, so a runner about to wait does not miss it)
        let _jobs = self.lock();
        self.queue_signal.notify_all();
    }

    /// The media GPU for a line streamed as it is spoken, where nothing else has it: no media job on it or waiting for
    /// it, no chat on it, no language model there (one running, or one a job paused) and no pinned picture model. `None`
    /// otherwise: the line is a queued job's, which waits for the chats and pauses the language model. A job, and a chat
    /// whose model shares the GPU, wait until it is dropped; a chat that waits so goes before the next line, or callers
    /// whose lines overlap held it back for as long as they spoke.
    pub(crate) fn speech_turn(&self, studio: &crate::Studio, cfg: &Json) -> Option<SpeechTurn<'_>> {
        {
            let mut b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
            while b.waiting_chats > 0 && !b.media && !b.waiting_media {
                b = self.broker_changed.wait(b).unwrap_or_else(|p| p.into_inner());
            }
        }
        let llm_here = (studio.llm.is_running() || studio.llm.paused_for_media()) && needs_media_gpu(cfg, studio.llm.resident().as_deref());
        if self.closed() || llm_here || self.holds_pinned_where(cfg, Some(false)).is_some() {
            return None;
        }
        // (a language model started since: the chat it is for holds its lease)
        let mut b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
        if b.media || b.waiting_media || b.chats > 0 {
            return None;
        }
        b.speaking += 1;
        Some(SpeechTurn(self))
    }

    /// Hold the LLM for one chat request. With `exclusive` (its model shares the
    /// media GPU), waits (up to `timeout`) while a media job is queued to start or
    /// running, or a line is streamed there, and a media job waits for it. (Not for a
    /// job that itself waits for a live conversation's end: that can be an hour.)
    pub fn chat_lease(&self, exclusive: bool, timeout: Duration) -> Result<ChatLease<'_>, String> {
        let mut b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
        let deadline = std::time::Instant::now() + timeout;
        let mut waited = false;
        while exclusive && (b.media || (b.waiting_media && b.live == 0) || b.speaking > 0) {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                if waited {
                    b.waiting_chats -= 1;
                    self.broker_changed.notify_all();
                }
                return Err(format!("{} is using the GPU the language model needs; try again when it finishes", if b.media || b.waiting_media { "a media job" } else { "speech" }));
            }
            if !waited {
                waited = true;
                b.waiting_chats += 1;
            }
            b = self.broker_changed.wait_timeout(b, left).unwrap_or_else(|p| p.into_inner()).0;
        }
        if exclusive {
            b.chats += 1;
        }
        if waited {
            b.waiting_chats -= 1;
            // (the lines that waited for it)
            self.broker_changed.notify_all();
        }
        Ok(ChatLease { media: self, exclusive, live: false })
    }

    /// The runner: one job at a time, forever. `studio` supplies configuration
    /// and the LLM supervisor.
    pub fn run(self: &Arc<Self>, studio: &crate::Studio) {
        loop {
            let next = {
                let mut jobs = self.lock();
                loop {
                    // (media stopped for good, as the studio stops: no job is started, and nothing this stopped comes
                    // back, the language model it paused nor the card; asked under the queue's lock, which `close` sets
                    // it under, so it is never missed while this waits)
                    if self.closed() {
                        return;
                    }
                    if let Some(j) = jobs.iter_mut().find(|j| j.status == "queued") {
                        j.status = "in_progress".into();
                        j.stage = "starting".into();
                        j.started = Some(std::time::Instant::now());
                        j.note_stage();
                        self.releasing.store(false, Ordering::Relaxed);
                        break j.clone();
                    }
                    // (the speech worker, once no line has come for it for the keep time)
                    if self.speech_stream.idle_for().is_some_and(|idle| idle >= keep_for(&studio.config())) {
                        drop(jobs);
                        self.speech_stream.let_go("no line came for the keep time");
                        jobs = self.lock();
                        continue;
                    }
                    // Nothing queued: bring back an LLM that media paused. Here
                    // rather than after each job, so a batch does not reload it
                    // between jobs, and a cancelled last job still resumes it.
                    // (The eGPU's card likewise, once its kept worker has waited for another picture for long enough,
                    // or at once where a chat waits for the card.)
                    if studio.egpu.is_lent() {
                        // (a pinned model's worker keeps the card, whatever the keep time, a release or a chat for the
                        // card's language model, which is told so at once)
                        let held = self.holds_pinned_where(&studio.config(), Some(true));
                        studio.egpu.set_pin_holder(held.clone());
                        if held.is_some() || self.lingers(keep_for(&studio.config())) && !studio.egpu.wanted() {
                            // (a language model of this computer's that a job here paused comes back meanwhile: the
                            // card is not its GPU, and a pinned model's worker keeps the card for as long as it is
                            // pinned, which left it stopped all that time. Not beside a picture worker kept here, which
                            // is let go first once the card is given back)
                            if studio.llm.paused_for_media() && !self.serving.lock().unwrap_or_else(|p| p.into_inner()).as_ref().is_some_and(|s| s.local) {
                                drop(jobs);
                                self.resume_llm(studio);
                                jobs = self.lock();
                                continue;
                            }
                            jobs = self.queue_signal.wait_timeout(jobs, Duration::from_secs(1)).unwrap_or_else(|p| p.into_inner()).0;
                            continue;
                        }
                        drop(jobs);
                        let ended = std::time::Instant::now();
                        self.end_serving(false, "no picture came for the keep time, or a chat wants the eGPU");
                        // (and its memory let go on the card before the language model loads there again)
                        studio.egpu.await_freed(ended, Duration::from_secs(30));
                        self.log.push("giving the eGPU back to its language model");
                        studio.egpu.give_back();
                        jobs = self.lock();
                        continue;
                    }
                    // (a picture worker kept on this computer's GPU waits for another picture as the card's does, where no
                    // language model there runs or waits to come back)
                    if self.serving.lock().unwrap_or_else(|p| p.into_inner()).is_some() {
                        let pinned_here = self.holds_pinned_where(&studio.config(), Some(false)).is_some();
                        // (a pin kept here: the language model media paused comes back beside it, as one starting does)
                        if pinned_here && studio.llm.paused_for_media() {
                            drop(jobs);
                            self.resume_llm(studio);
                            jobs = self.lock();
                            continue;
                        }
                        if pinned_here || self.lingers_here(studio, keep_for(&studio.config())) {
                            jobs = self.queue_signal.wait_timeout(jobs, Duration::from_secs(1)).unwrap_or_else(|p| p.into_inner()).0;
                            continue;
                        }
                        drop(jobs);
                        self.end_serving(false, "no picture came for the keep time, or a language model wants this GPU");
                        jobs = self.lock();
                        continue;
                    }
                    // (once a line being spoken on its GPU is done, which wakes this)
                    let speaking = self.broker.lock().unwrap_or_else(|p| p.into_inner()).speaking > 0;
                    if studio.llm.paused_for_media() && !speaking {
                        drop(jobs);
                        self.resume_llm(studio);
                        jobs = self.lock();
                        continue;
                    }
                    if self.speech_stream.idle_for().is_some() {
                        jobs = self.queue_signal.wait_timeout(jobs, Duration::from_secs(1)).unwrap_or_else(|p| p.into_inner()).0;
                        continue;
                    }
                    jobs = self.queue_signal.wait(jobs).unwrap_or_else(|p| p.into_inner());
                }
            };
            self.changed.notify_all();
            let mut outcome = self.run_one(studio, &next);
            let cancelled = next.cancel.load(Ordering::Relaxed);
            // (not where a pinned model is kept, unless it is the job's own: a job does not let a pin go)
            let pin_kept = self.holds_pinned(&studio.config()).filter(|held| *held != next.model);
            if let Some(e) = outcome.as_ref().err().filter(|e| !cancelled && out_of_memory(e) && pin_kept.is_none()) {
                // (once: the kept picture worker and the GPU's cache let go, as nothing else here holds a lease)
                self.log.push(format!("{}: out of memory ({}); trying it once more with the kept picture worker let go", if next.incognito { "incognito job" } else { next.id.as_str() }, e.lines().next().unwrap_or("")));
                crate::resources::event("retry", &next.model, "", "out of memory: tried once more with everything idle let go");
                self.end_serving(false, "a job ran out of memory");
                self.update(&next.id, |j| j.stage = "retrying".into());
                outcome = self.run_one(studio, &next);
            }
            if self.lock().iter().any(|j| j.id == next.id && j.release) {
                self.releasing.store(true, Ordering::Relaxed);
            }
            let fault = outcome.as_ref().err().is_some_and(|e| gpu_fault(e));
            if fault {
                // (before the job is said to be done: from then the queue is empty to the pins' keeper, which would load
                // a pin again on the card that faulted, the warm job run as soon as the pause below ends)
                self.hold_pins(pins::FAULT_HELD);
            }
            self.update(&next.id, |j| {
                j.completed_at = Some(now());
                if j.incognito {
                    // Delivered and deleted on read, or deleted when this passes.
                    j.expires_at = Some(now() + if j.kind == Kind::Video { 30 * 60 } else { 10 * 60 });
                }
                match outcome {
                    Ok(result) => {
                        j.status = "completed".into();
                        j.progress = 100.0;
                        j.stage = "completed".into();
                        j.files = match j.kind {
                            Kind::Image => result.get("data").and_then(Json::as_array).unwrap_or(&[]).iter()
                                .filter_map(|d| d.get("path").and_then(Json::as_str)).map(PathBuf::from).collect(),
                            Kind::Video | Kind::Speech | Kind::Sound | Kind::Model3d | Kind::Picture => result.get("path").and_then(Json::as_str).map(PathBuf::from).into_iter().collect(),
                            // A song; a smaller copy of the model is not a file to show.
                            Kind::Music => result.get("path").and_then(Json::as_str).map(PathBuf::from).filter(|p| p.extension().is_some_and(|e| e == "wav")).into_iter().collect(),
                        };
                        j.preview = match j.kind {
                            Kind::Image | Kind::Picture => j.files.first().cloned(),
                            Kind::Video => result.get("preview").and_then(Json::as_str).map(PathBuf::from),
                            Kind::Speech | Kind::Music | Kind::Sound => None,
                            // The picture as it was cut out.
                            Kind::Model3d => result.get("input").and_then(Json::as_str).map(PathBuf::from),
                        };
                        if j.kind == Kind::Video {
                            if let (Some(w), Some(h)) = (result.get("width").and_then(Json::as_i64), result.get("height").and_then(Json::as_i64)) {
                                if w > 0 && h > 0 {
                                    j.size = format!("{w}x{h}");
                                }
                            }
                        }
                        j.result = result;
                    }
                    Err(e) => {
                        j.status = if cancelled { "cancelled" } else { "failed" }.into();
                        j.stage = j.status.clone();
                        j.error = Some(if fault { format!("{e} (the GPU driver reported a fault; media jobs wait {}s for it to recover)", GPU_FAULT_PAUSE.as_secs()) } else { e });
                    }
                }
            });
            self.sweep();
            if fault {
                // Starting the next job on a card whose driver is still
                // recovering is how one fault became a system crash.
                self.log.push(format!("GPU fault: waiting {}s before the next media job", GPU_FAULT_PAUSE.as_secs()));
                // (in steps, the studio's stopping heard: it would wait out the pause first, holding the studio)
                let until = std::time::Instant::now() + GPU_FAULT_PAUSE;
                while std::time::Instant::now() < until && !self.closed() {
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        }
    }

    fn resume_llm(&self, studio: &crate::Studio) {
        // (not once the studio stops: its language model's server started again after it was stopped outlived OAIY, and
        // an update could not replace its program. The server refuses a start then too: `crate::llm::Llm::close`)
        if self.closed() {
            return;
        }
        let cfg = studio.config();
        if !crate::llm::holds_a_model(cfg.get("llm").unwrap_or(&Json::Null)) {
            studio.llm.set_paused(false);
            self.log.push(crate::llm::ALL_ON_EGPU);
        } else if studio.llm.start_asked() || cfg.get("media").is_none_or(|m| bool_or(m, "resume_llm", true)) {
            self.log.push("restarting the LLM after media jobs");
            if let Err(e) = studio.llm.start_again(&cfg, &studio.root) {
                self.log.push(format!("LLM restart failed: {e}"));
            }
        } else {
            studio.llm.set_paused(false);
        }
    }

    /// This computer's GPU taken for `job`, once nothing else is on it. Chats whose model shares it finish first (and no
    /// new ones start), or their streams time out on a client that stopped reading; either way, not for more than
    /// `limit`. A line being streamed the same. A live conversation is waited for until it ends, and the limit counts
    /// from then. Chats on other GPUs carry on. The job says what it waits for.
    fn take_gpu(&self, job: &Job, limit: Duration) -> Result<(), String> {
        let mut b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
        b.waiting_media = true;
        let mut deadline = std::time::Instant::now() + limit;
        let mut said = "";
        // (and the job's cancel heard meanwhile, each half second: a job cancelled as it waited went on to stop
        // the language model once the chats were done, and only then was told)
        while (b.chats > 0 || b.speaking > 0) && !job.cancel.load(Ordering::Relaxed) {
            let waits = if b.live > 0 { WAITS_FOR_A_CALL } else if b.chats > 0 { WAITS_FOR_A_REPLY } else { WAITS_FOR_SPEECH };
            if said != waits {
                said = waits;
                // (not under the broker's lock: the runner takes the queue's first and then the broker's)
                drop(b);
                self.update(&job.id, |j| j.stage = waits.into());
                b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
                continue;
            }
            if b.live > 0 {
                deadline = std::time::Instant::now() + limit;
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                self.log.push(format!("chat or speech requests still running after {} minutes; starting the media job anyway", limit.as_secs().div_ceil(60)));
                break;
            }
            b = self.broker_changed.wait_timeout(b, left.min(Duration::from_millis(500))).unwrap_or_else(|p| p.into_inner()).0;
        }
        b.waiting_media = false;
        if job.cancel.load(Ordering::Relaxed) {
            // (nothing stopped for it, and the chats held back by its wait let go)
            self.broker_changed.notify_all();
            return Err("cancelled".into());
        }
        b.media = true;
        drop(b);
        if !said.is_empty() {
            self.update(&job.id, |j| j.stage = "starting".into());
        }
        Ok(())
    }

    fn run_one(&self, studio: &crate::Studio, job: &Job) -> Result<Json, String> {
        let cfg = studio.config();
        let media = cfg.get("media").cloned().unwrap_or(Json::Null);
        let device = int_or(&media, "device", 0);
        if refused_here(&cfg, job.kind, &job.request) {
            return Err("the eGPU keeps its language model loaded, so nothing else is made on it: untick Keep it loaded, in Engines, to allow it".into());
        }
        if on_card(&cfg, job.kind, &job.request) && takes_card(job.kind, studio.egpu.is_lent(), studio.egpu.is_running()) && !job.cancel.load(Ordering::Relaxed) {
            let label = if job.incognito { "incognito job" } else { job.id.as_str() };
            match studio.egpu.lend_unless(&cfg, &studio.root, CARD_WAIT, &job.cancel) {
                Ok(socket) => {
                    self.update(&job.id, |j| {
                        j.device = Some("egpu".into());
                        j.stage = "on the eGPU".into();
                    });
                    let made = if kept_on_card(job.kind, &job.request) {
                        self.serve_job(studio, &cfg, job, Some(&socket))
                    } else if let Some(held) = self.holds_pinned(&cfg) {
                        Err(Self::held_by_pin(&held, job))
                    } else {
                        // (the kept picture worker let go first: the card's memory the job's)
                        self.end_serving(false, "another media job's worker needs the eGPU");
                        let made = self.worker(studio, &cfg, job, Some(&socket));
                        *self.card_used.lock().unwrap_or_else(|p| p.into_inner()) = Some(std::time::Instant::now());
                        made
                    };
                    match made {
                        Ok(done) => return Ok(done),
                        Err(e) if job.cancel.load(Ordering::Relaxed) => return Err(e),
                        // (out of memory: tried on the card once more by the caller, with everything idle let go)
                        // (the card kept lent while a pinned model's worker holds it, a job refused for it among them:
                        // its language model would load beside the pinned worker)
                        Err(e) if out_of_memory(&e) || !falls_back_here(&cfg) => {
                            self.log.push(format!("{label}: the eGPU did not make it ({})", e.lines().next().unwrap_or("")));
                            if self.holds_pinned_where(&cfg, Some(true)).is_none() {
                                studio.egpu.give_back();
                            }
                            return Err(e);
                        }
                        // (the card's language model comes back while this computer makes it)
                        Err(e) => {
                            self.log.push(format!("{label}: the eGPU did not make it ({}); this computer makes it", e.lines().next().unwrap_or("")));
                            if self.holds_pinned_where(&cfg, Some(true)).is_none() {
                                studio.egpu.give_back();
                            }
                        }
                    }
                }
                // (cancelled while it waited for the card: not made here instead)
                Err(e) if job.cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) if !falls_back_here(&cfg) => return Err(format!("the eGPU is not free for it: {e}")),
                Err(e) => self.log.push(format!("{label}: the eGPU is not free for it ({e}); this computer makes it")),
            }
        }
        self.take_gpu(job, CHATS_WAIT)?;
        // The LLM stops only when the model it holds shares the media GPU.
        let pause = needs_media_gpu(&cfg, studio.llm.resident().as_deref());
        let paused_llm = pause && studio.llm.is_running();
        if paused_llm {
            self.log.push(format!("stopping the LLM to free GPU {device} for a media job"));
            if cfg.get("media").is_none_or(|m| bool_or(m, "resume_llm", true)) {
                studio.llm.pause_for_media();
            } else {
                studio.llm.stop();
            }
        }
        // Release idle unloadable inference plugins and idle streaming TTS worker if sharing this GPU.
        studio.plugins.unload_all_unloadable("media job starting on shared GPU");
        studio.tts_stream.release_if_idle_on_device(device.max(0) as usize);
        self.update(&job.id, |j| j.device = Some(format!("gpu{device}")));
        let result = if job.cancel.load(Ordering::Relaxed) {
            Err("cancelled".into())
        } else if kept_here(job.kind, &job.request) {
            self.serve_job(studio, &cfg, job, None)
        } else if let Some(held) = self.holds_pinned(&cfg).filter(|_| self.serving.lock().unwrap_or_else(|p| p.into_inner()).as_ref().is_some_and(|s| s.local)) {
            Err(Self::held_by_pin(&held, job))
        } else {
            // (the kept picture worker let go first: the GPU's memory the job's)
            self.end_serving(false, "another media job's worker needs this GPU");
            self.worker(studio, &cfg, job, None)
        };
        {
            let mut b = self.broker.lock().unwrap_or_else(|p| p.into_inner());
            b.media = false;
            self.broker_changed.notify_all();
        }
        result
    }

    /// Whether the card is kept for another job: the kept worker has waited less than `keep` for another picture, or a
    /// job of a worker of its own ended on the card less than that ago. Neither once a release is asked for: `!releasing`
    /// was read with the first alone (`&&` binds before `||`), so a release after a video, music or a sound effect
    /// kept the card for the keep time all the same.
    fn lingers(&self, keep: Duration) -> bool {
        !self.releasing.load(Ordering::Relaxed)
            && (self.serving.lock().unwrap_or_else(|p| p.into_inner()).as_ref().is_some_and(|s| s.idle_since.elapsed() < keep)
                || self.card_used.lock().unwrap_or_else(|p| p.into_inner()).is_some_and(|t| t.elapsed() < keep))
    }

    /// Whether the picture worker kept on this computer's GPU waits for another picture: it has waited less than
    /// `keep`, and no language model that actually uses this GPU is running or paused waiting to come back.
    /// (Unloaded multi-GPU models configured elsewhere in `llm.models` do not evict a warm worker on a free GPU;
    /// when a chat asks for one of them, the gateway calls [`Self::let_go_local`] before switching.)
    fn lingers_here(&self, studio: &crate::Studio, keep: Duration) -> bool {
        let idle = !self.releasing.load(Ordering::Relaxed)
            && self.serving.lock().unwrap_or_else(|p| p.into_inner()).as_ref().is_some_and(|s| s.local && s.idle_since.elapsed() < keep);
        if !idle {
            return false;
        }
        let cfg = studio.config();
        let llm_needs_gpu = needs_media_gpu(&cfg, studio.llm.resident().as_deref());
        !(studio.llm.paused_for_media() || (studio.llm.is_running() && llm_needs_gpu))
    }

    /// The picture worker kept on this computer's GPU let go, where it is waiting for a picture (one making a picture
    /// is let go after it), and the speech worker there (one speaking, after its line): what the language model calls as
    /// it starts ([`crate::llm::Llm::before_start`]).
    pub fn let_go_local(&self) {
        self.let_go_kept("the language model is starting");
        if self.speech_stream.on_media_gpu() {
            self.speech_stream.let_go("the language model is starting");
        }
    }

    /// The kept picture worker of [`Self::let_go_local`] alone, for `why`.
    pub(crate) fn let_go_kept(&self, why: &str) {
        // (a pinned model's worker stays: the language model starts beside it. The pins are read before the kept worker
        // is locked: `pins::tend` locks the pins and then the jobs, and the runner the jobs and then the kept worker)
        let pinned: Vec<String> = self.pins.lock().unwrap_or_else(|p| p.into_inner()).keys().cloned().collect();
        let taken = {
            let mut slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
            let should_drop = slot.as_ref().is_some_and(|s| s.local && !s.busy && !s.models.iter().any(|(_, m)| pinned.contains(m)));
            if should_drop { slot.take() } else { None }
        };
        if let Some(s) = taken {
            self.log.push(format!("letting the kept image worker go: {why}"));
            self.end_worker(s, false, why);
        }
    }

    /// The kept worker let go: its standard input closed (it ends, its memory on the card freed), and killed past a wait
    /// (`now`: killed at once, a job it is doing cancelled).
    pub(crate) fn end_serving(&self, now: bool, why: &str) {
        let Some(s) = self.serving.lock().unwrap_or_else(|p| p.into_inner()).take() else { return };
        self.end_worker(s, now, why);
    }

    /// [`Self::end_serving`] for a kept worker already taken from its place.
    fn end_worker(&self, mut s: Serving, now: bool, why: &str) {
        for (_, model) in &s.models {
            crate::resources::event("unload", model, &s.device, why);
        }
        drop(s.stdin);
        let deadline = std::time::Instant::now() + if now { Duration::ZERO } else { Duration::from_secs(10) };
        while std::time::Instant::now() < deadline {
            if s.child.try_wait().is_ok_and(|done| done.is_some()) {
                self.log.push("the kept image worker ended");
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = s.child.kill();
        let _ = s.child.wait();
        self.log.push("the kept image worker was killed (it had not ended)");
    }

    /// `job` done by the worker kept for pictures on the eGPU's card (at `card`, its socket) or, with none, on this
    /// computer's GPU, started for it where there is none for this program and card: its request a line in, its answer
    /// a line out, its events read as a worker's are.
    fn serve_job(&self, studio: &crate::Studio, cfg: &Json, job: &Job, card: Option<&str>) -> Result<Json, String> {
        let media = cfg.get("media").ok_or("no media section")?;
        let program = config::program(&studio.root, str_or(media, "worker", "oaiy-media"));
        std::fs::create_dir_all(studio.output_root()).map_err(|e| e.to_string())?;
        let key = format!("{}|{}", program.display(), card.unwrap_or("local"));
        let place = if card.is_some() { "the eGPU".to_string() } else { format!("GPU {}", int_or(&job.request, "device", 0)) };
        let label = if job.incognito { "incognito job".to_string() } else { job.id.clone() };
        let wanted = pins::pinned(cfg);
        let mut slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
        let held = match slot.as_mut() {
            Some(s) if s.key != key => {
                let alive = matches!(s.child.try_wait(), Ok(None));
                s.models.iter().map(|(_, m)| m.clone()).find(|m| alive && wanted.contains(m))
            }
            _ => None,
        };
        if let Some(held) = held {
            return Err(Self::held_by_pin(&held, job));
        }
        // (what the worker said since its last answer let go unread: its last job's events after the answer, or its own
        // while it waited. Read as this job's, they set its progress or its error, and an incognito job's words came
        // into the log under this one's name. Its answers ended: it has gone, and another is started)
        let why = slot.as_mut().and_then(|s| {
            if !drain(s.said.as_ref()) || !matches!(s.child.try_wait(), Ok(None)) {
                Some("it had ended by itself")
            } else {
                (s.key != key).then_some("a worker for another program or GPU is needed")
            }
        });
        if let Some(why) = why {
            // (one that crashed as it waited, found by a job rather than by the pins' keeper: counted the same,
            // `Media::reap_ended`)
            if why == "it had ended by itself" {
                self.ended_by_itself.fetch_add(1, Ordering::SeqCst);
            }
            drop(slot);
            self.end_serving(false, why);
            slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
        }
        if slot.is_none() {
            // (none started once the studio stops: a job given to it just before, held up past the stop's wait for it,
            // started a worker after the stop had ended the kept one, and nothing ended that)
            if self.closed() {
                return Err("the studio is stopping".into());
            }
            let mut command = oaiy_host_env::command(&program);
            command.arg("--serve");
            if let Some(card) = card {
                command.env("OAIY_WEBGPU_ADAPTER", format!("tinygpu:{card}"));
                text_encoders_beside_card(&mut command);
                // (the full attention's rows kernel: a picture's steps 5% faster on the card, its answers the f32
                // kernel's there; elsewhere it is still to be tried, docs/TINYGPU.md)
                if std::env::var_os("OAIY_ATTENTION_KERNEL").is_none() {
                    command.env("OAIY_ATTENTION_KERNEL", "rows");
                }
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x0800_0000);
            }
            command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            let mut child = command.spawn().map_err(|e| format!("could not start {}: {e}", program.display()))?;
            let (tx, said) = std::sync::mpsc::channel();
            let (out, err) = (child.stdout.take().ok_or("worker stdout missing")?, child.stderr.take().ok_or("worker stderr missing")?);
            let (to_out, to_err) = (tx.clone(), tx);
            std::thread::spawn(move || {
                each_line(out, ANSWER_LIMIT, |line| to_out.send(Said::Answer(line)).is_ok());
                let _ = to_out.send(Said::Gone);
            });
            std::thread::spawn(move || each_line(err, EVENT_LIMIT, |line| to_err.send(Said::Event(line)).is_ok()));
            let stdin = child.stdin.take().ok_or("worker stdin missing")?;
            self.log.push(format!("{label}: an image worker kept for {place} started ({})", program.display()));
            let device = if card.is_some() { "egpu".to_string() } else { format!("gpu{}", int_or(&job.request, "device", 0)) };
            *slot = Some(Serving { child, stdin, said: Some(said), busy: false, key, local: card.is_none(), idle_since: std::time::Instant::now(), models: Vec::new(), device });
        }
        let s = slot.as_mut().expect("a kept worker");
        // Snapshot resident models so a rejected BadRequest (where `oaiy-media --serve` keeps its loaded weights)
        // restores the true worker state instead of dropping tracking or inventing an unloaded model.
        let prev_models = s.models.clone();
        // (what the worker keeps once this job has loaded its model: see `kept_beside`)
        let family = str_or(&job.request, "architecture", "qwen-image").to_string();
        if !s.models.iter().any(|(f, m)| *f == family && *m == job.model) {
            if let Some((_, held)) = s.models.iter().find(|(f, m)| wanted.contains(m) && !kept_beside(f, &family)) {
                return Err(Self::held_by_pin(held, job));
            }
            let (stay, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut s.models).into_iter().partition(|(f, _)| kept_beside(f, &family));
            for (_, model) in &gone {
                crate::resources::event("unload", model, &s.device, &format!("let go in the kept worker for {}", job.model));
            }
            crate::resources::event("load", &job.model, &s.device, if stay.is_empty() { "a picture, in the worker kept between pictures" } else { "a picture, in the kept worker beside the models it has" });
            s.models = stay;
            s.models.push((family.clone(), job.model.clone()));
        }
        if job.incognito {
            self.log.push(format!("incognito {} job on {place} (kept worker)", job.kind.name()));
        } else {
            self.log.push(format!("{}: {} job on {place}, kept worker ({} {})", job.id, job.kind.name(), job.model, str_or(&job.request, "memory", "auto")));
        }
        let sent = writeln!(s.stdin, "{}", job.request.to_json()).and_then(|_| s.stdin.flush());
        let said = match (sent, s.said.take()) {
            (Ok(()), Some(said)) => said,
            (sent, _) => {
                drop(slot);
                self.end_serving(true, "the request could not be sent to it");
                return Err(format!("sending the request to the kept worker: {}", sent.err().map_or("its answers were not to be had".to_string(), |e| e.to_string())));
            }
        };
        // The job's answer awaited without the kept worker's lock: it is still the kept one, busy, for the view of what
        // is loaded and the pins to see, and let go by none but the studio stopping. Its pid tells it apart from a
        // worker started in its place meanwhile (none is: the runner starts them, and is here).
        s.busy = true;
        let pid = s.child.id();
        drop(slot);
        let (id, kind, n, incognito) = (job.id.clone(), job.kind, job.n, job.incognito);
        let mut last_error = None;
        let outcome = loop {
            if job.cancel.load(Ordering::Relaxed) {
                break Err("cancelled".to_string());
            }
            match said.recv_timeout(Duration::from_millis(200)) {
                Ok(Said::Answer(line)) => break Ok(line),
                Ok(Said::Event(line)) => {
                    if let Ok(e) = Json::parse(line.as_bytes()) {
                        if let Some(msg) = e.get("error").and_then(Json::as_str) {
                            last_error = Some(msg.to_string());
                        }
                        if let Some((p, stage)) = progress_of(kind, n, &e) {
                            self.update(&id, |j| {
                                j.progress = j.progress.max(p.min(99.0));
                                j.stage = stage;
                            });
                        }
                    } else if !incognito {
                        self.log.push(format!("{id}: {line}"));
                    }
                }
                Ok(Said::Gone) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break Err(last_error.clone().unwrap_or_else(|| "the kept image worker ended".into())),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
        };
        let mut slot = self.serving.lock().unwrap_or_else(|p| p.into_inner());
        let mine = slot.as_ref().is_some_and(|s| s.child.id() == pid);
        let line = match outcome {
            Ok(line) => line,
            Err(e) => {
                // (a cancelled job, or a worker gone: it is let go at once, its memory with it)
                let taken = if mine { slot.take() } else { None };
                drop(slot);
                if let Some(s) = taken {
                    self.end_worker(s, true, "it failed a job");
                }
                if !incognito && e != "cancelled" {
                    self.log.push(format!("{label}: the kept worker failed: {e}"));
                }
                return Err(e);
            }
        };
        if let Some(s) = slot.as_mut().filter(|_| mine) {
            s.said = Some(said);
            s.busy = false;
            s.idle_since = std::time::Instant::now();
        }
        let result = Json::parse(line.as_bytes()).map_err(|e| format!("invalid worker result: {e}"))?;
        if let Some(e) = result.get("error").and_then(Json::as_str) {
            if !incognito {
                self.log.push(format!("{label}: worker failed: {e}"));
            }
            if gpu_fault(e) {
                // (its device is lost or its results are not numbers: the next picture is given a new worker, as
                // each job was before workers were kept)
                let taken = if mine { slot.take() } else { None };
                drop(slot);
                if let Some(s) = taken {
                    self.end_worker(s, true, "it ended or failed");
                }
            } else if let Some(s) = slot.as_mut().filter(|_| mine) {
                if result.get("kept").and_then(Json::as_bool) == Some(true) {
                    s.models = prev_models;
                } else {
                    // (none is said to be kept any more: the worker lets go of every model it kept when a job fails, `oaiy-media
                    // --serve`, a failed job may have left one half made. Only this job's was forgotten here before, and only
                    // where it was loading it: the others were shown loaded when they were not, a pin of one counted as loaded
                    // and never loaded again, and a job refused for a pin the worker no longer held)
                    for (_, model) in std::mem::take(&mut s.models) {
                        crate::resources::event("unload", &model, &s.device, "its worker let it go: a picture failed");
                    }
                }
            }
            return Err(e.to_string());
        }
        drop(slot);
        self.log.push(format!("{label}: done in {:.1}s", num_or(&result, "seconds", 0.0)));
        Ok(result)
    }

    /// The worker run for `job`; `card`: the eGPU card's socket, its WebGPU adapter (`crate::llm::egpu`), else this
    /// computer's GPU.
    fn worker(&self, studio: &crate::Studio, cfg: &Json, job: &Job, card: Option<&str>) -> Result<Json, String> {
        // (none started once the studio stops, as `serve_job` starts none)
        if self.closed() {
            return Err("the studio is stopping".into());
        }
        let media = cfg.get("media").ok_or("no media section")?;
        let program = config::program(&studio.root, str_or(media, "worker", "oaiy-media"));
        let output_root = studio.output_root();
        std::fs::create_dir_all(&output_root).map_err(|e| e.to_string())?;
        let mut command = oaiy_host_env::command(&program);
        command.arg("--stdin").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(socket) = card {
            command.env("OAIY_WEBGPU_ADAPTER", format!("tinygpu:{socket}"));
            text_encoders_beside_card(&mut command);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        let label = if job.incognito { "incognito job".to_string() } else { job.id.clone() };
        let gpu = if card.is_some() { "the eGPU".to_string() } else { format!("GPU {}", int_or(&job.request, "device", 0)) };
        if job.incognito {
            self.log.push(format!("incognito {} job on {gpu}", job.kind.name()));
        } else {
            self.log.push(format!("{}: {} job on {gpu} ({} {})", job.id, job.kind.name(), job.model, str_or(&job.request, "memory", "auto")));
        }
        let mut child = command.spawn().map_err(|e| format!("could not start {}: {e} (is oaiy-media built with --features flash-attn? set media.worker)", program.display()))?;
        let payload = job.request.to_json();
        let sent = child.stdin.take().ok_or("worker stdin missing".to_string()).and_then(|mut s| s.write_all(payload.as_bytes()).map_err(|e| e.to_string()));
        if let Err(e) = sent {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("sending the request to the worker: {e}"));
        }
        let stdout = child.stdout.take().ok_or("worker stdout missing")?;
        let stderr = child.stderr.take().ok_or("worker stderr missing")?;
        // (an answer past the limit read on and let go, not left in the pipe: a worker writing into a full one waits
        // for ever, and so would its job)
        let output = std::thread::spawn(move || {
            let (mut stdout, mut b) = (stdout, Vec::new());
            (&mut stdout).take(ANSWER_LIMIT).read_to_end(&mut b)?;
            let over = std::io::copy(&mut stdout, &mut std::io::sink())?;
            Ok::<_, std::io::Error>((b, over))
        });
        let (id, kind, n, incognito) = (job.id.clone(), job.kind, job.n, job.incognito);
        let errors = std::thread::scope(|s| {
            let events = s.spawn(|| {
                let mut last_error = None;
                let mut tail = String::new();
                each_line(stderr, EVENT_LIMIT, |line| {
                    if let Ok(e) = Json::parse(line.as_bytes()) {
                        if let Some(msg) = e.get("error").and_then(Json::as_str) {
                            last_error = Some(msg.to_string());
                        }
                        if let Some((p, stage)) = progress_of(kind, n, &e) {
                            self.update(&id, |j| {
                                j.progress = j.progress.max(p.min(99.0));
                                j.stage = stage;
                            });
                        }
                    } else if !incognito { self.log.push(format!("{id}: {line}")); }
                    tail = line.chars().take(4096).collect();
                    true
                });
                last_error.unwrap_or(tail)
            });
            let status = loop {
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err("cancelled".to_string());
                }
                match child.try_wait() {
                    Ok(Some(s)) => break Ok(s),
                    Ok(None) => std::thread::sleep(Duration::from_millis(200)),
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break Err(e.to_string());
                    }
                }
            };
            (status, events.join().unwrap_or_default())
        });
        let (status, tail) = errors;
        let status = status?;
        let (bytes, over) = output.join().map_err(|_| "worker output reader failed")?.map_err(|e| e.to_string())?;
        if over > 0 && status.success() {
            return Err(format!("the worker's answer was larger than {} MiB", ANSWER_LIMIT >> 20));
        }
        if !status.success() {
            self.log.push(format!("{label}: worker failed{}", if job.incognito { String::new() } else { format!(": {tail}") }));
            return Err(if tail.is_empty() { format!("worker exited {status}") } else { tail });
        }
        let result = Json::parse(&bytes).map_err(|e| format!("invalid worker result: {e}"))?;
        self.log.push(format!("{label}: done in {:.1}s", num_or(&result, "seconds", 0.0)));
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
