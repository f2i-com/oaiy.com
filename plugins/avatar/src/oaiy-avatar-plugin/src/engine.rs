//! Standalone Live streaming Avatar session manager (`Vidu-S3` & `LongCat-Video-Avatar`),
//! Zero-GPU Avatar Pack manager, offline clip runner, and real-time gateway TTS streaming client.
//!
//! Supervises the co-packaged `oaiy-avatar-worker` binary (`--serve-avatar` for live sessions &
//! pack baking, one-shot stdin JSON for offline clips), keeps weights warm in VRAM when active,
//! streams real-time 24 kHz PCM TTS over `OAIY_GATEWAY_URL/v1/audio/speech`, coordinates VRAM with
//! OAIY's GPU broker (`OAIY_PLUGIN_BROKER_URL`), and fans out synced video+audio via fMP4, WebM,
//! MJPEG, and SSE (including 0-video-byte `?client_pack=1` mode for browser-rendered `OAIYAVP4`).

use crate::detect::{self, Generator, PluginEnv, ResolvedAvatarModel};
use crate::pack::{
    self as avatar_pack, CachedIdlePlayer, LoadedPack, PackMeta, PackPlaybackDriver, RenderMode,
};
use crate::util::{base64_decode, base64_encode, bool_or, int_or, now, random_id, str_or, LogRing};
use oaiy_engine::http::{fetch, Stream};
use oaiy_engine::json::Json;
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

/// Exact byte length of one 0.5-second chunk at 48 kHz, stereo, signed 16-bit LE PCM
/// (`24,000 frames * 2 channels * 2 bytes = 96,000 bytes`).
pub const CHUNK_PCM_BYTES: usize = 24_000 * 2 * 2;
pub const AVATAR_FPS: usize = 24;
pub const AVATAR_SAMPLE_RATE: usize = 48_000;
const MAX_REFERENCES: usize = 3;
const MAX_QUEUED_CHUNKS: usize = 240; // up to 120 seconds of queued speech
const CALIBRATION_TEXT: &str = "Mama father red bed see easy five thin shop go home cool blue.";

// Existing gateway clients pass a stock voice, prompt, or clone alongside the transcript.
// A plain text or chat turn needs no gateway speech model.
fn use_tts_computer(body: &Json) -> bool {
    let engine = str_or(body, "tts_engine", "").trim();
    if !engine.is_empty() {
        return engine.eq_ignore_ascii_case("tts_computer");
    }
    !["speech_model", "voice", "instructions", "voice_prompt", "voice_audio",
        "clone_audio", "voice_ref_text", "clone_transcript", "language"]
        .iter()
        .any(|key| !str_or(body, key, "").trim().is_empty())
}

/// Keep the offline soundtrack and live CPU voice on the same TTS.computer settings.
/// An explicit overlay must load successfully. Only the default voice can fall back
/// to built-in synthesis when this is a development installation without UI assets.
fn synthesize_cpu_voice(env: &PluginEnv, body: &Json, text: &str) -> Result<tts::Speech, String> {
    let gender = str_or(body, "voice_gender", str_or(body, "gender", str_or(body, "voice", "female")))
        .trim().to_ascii_lowercase();
    let mut config = match gender.as_str() {
        "male" => tts::VoiceConfig::male(),
        "female" | "" => tts::VoiceConfig::female(),
        _ => return Err("TTS.computer voice_gender must be male or female".into()),
    };
    if let Some(speed) = body.get("speed").and_then(Json::as_f64) {
        config.speed = speed.clamp(0.65, 1.6);
    }
    if let Some(expression) = body.get("expressiveness").and_then(Json::as_f64) {
        config.expressiveness = expression.clamp(0.0, 2.0);
    }
    let mode = str_or(body, "voice_mode", str_or(body, "mode", "")).trim().to_ascii_lowercase();
    let overlay = match mode.as_str() {
        "" | "neural" => Some("neural.ttsn"),
        "polish" if gender == "male" => Some("male.ttso"),
        "polish" => Some("female.ttso"),
        "dsp" => None,
        _ => return Err("TTS.computer voice_mode must be neural, polish, or dsp".into()),
    };
    let mut engine = tts::TTS::new(config);
    if let Some(file) = overlay {
        let bytes = ["ui/tts/overlays", "tts/overlays"].iter()
            .find_map(|folder| std::fs::read(env.plugin_dir.join(folder).join(file)).ok());
        if let Some(bytes) = bytes {
            engine.load_overlay(&bytes).map_err(|e| format!("cannot load TTS.computer {file}: {e}"))?;
        } else if !mode.is_empty() {
            return Err(format!("TTS.computer {file} is missing from the Avatar plugin"));
        }
    }
    let speech = if text.contains('[') {
        engine.speak_script(text).speech
    } else {
        engine.speak(text)
    };
    if speech.samples.is_empty() {
        return Err("TTS.computer produced no audio".into());
    }
    Ok(speech)
}

/// Build an offline `oaiy-avatar-worker` job request (for `POST /v1/avatars/generations`).
pub fn avatar_clip_request(
    env: &PluginEnv,
    output_dir: &Path,
    body: &Json,
    allow_local: bool,
) -> Result<(PathBuf, Json, String, String, f64), String> {
    let resolved = detect::resolve_avatar_model(env, body)?;

    let portrait = body
        .get("portrait")
        .or_else(|| body.get("image"))
        .or_else(|| body.get("input_reference"))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("portrait (or image / input_reference) is required")?;
    let portrait = media_ref(portrait, allow_local, "portrait")?;

    let prompt = body
        .get("prompt")
        .and_then(Json::as_str)
        .unwrap_or("The person looks naturally into the camera, speaks warmly with expressive facial movements, gentle blinking, and subtle head motion. Keep the camera completely stationary and the background completely static and unchanged.");

    let (w, h) = parse_size_or_default(body, resolved.width, resolved.height)?;
    let requested_duration = body
        .get("seconds")
        .or_else(|| body.get("duration"))
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.5, 300.0));
    let mut duration = requested_duration.unwrap_or(5.0);
    let seed = body.get("seed").and_then(Json::as_i64).unwrap_or(42);
    let mut req_fields: Vec<(String, Json)> = match resolved.load_payload.clone() {
        Json::Obj(mut f) => {
            f.retain(|(k, _)| k != "op");
            f
        }
        _ => Vec::new(),
    };
    req_fields.push(("kind".into(), Json::str("avatar")));
    req_fields.push(("model".into(), Json::str(&resolved.name)));
    req_fields.push(("portrait".into(), Json::str(&portrait)));
    req_fields.push(("prompt".into(), Json::str(prompt)));
    req_fields.push(("output_dir".into(), Json::str(output_dir.to_string_lossy().into_owned())));
    req_fields.push(("width".into(), Json::Int(w as i64)));
    req_fields.push(("height".into(), Json::Int(h as i64)));
    req_fields.push(("seed".into(), Json::Int(seed)));
    if let Some(audio) = body
        .get("audio")
        .or_else(|| body.get("input_audio"))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        req_fields.push(("audio".into(), Json::str(media_ref(audio, allow_local, "audio")?)));
    } else if let Some(text) = body.get("text").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        let engine = str_or(body, "tts_engine", "").trim();
        if !engine.is_empty() && !engine.eq_ignore_ascii_case("tts_computer") {
            return Err("offline text requires tts_engine=tts_computer or an explicit WAV audio input".into());
        }
        let mut speech = synthesize_cpu_voice(env, body, text)?;
        // Both generators use the WAV length as the render clock. Apply explicit
        // durations here so the soundtrack and advertised job duration agree.
        if let Some(seconds) = requested_duration {
            speech.samples.resize((seconds * speech.sample_rate as f64).round() as usize, 0.0);
        }
        duration = speech.duration();
        let wav = base64_encode(&speech.to_wav());
        req_fields.push(("audio".into(), Json::str(format!("data:audio/wav;base64,{wav}"))));
    }
    req_fields.push(("duration".into(), Json::Num(duration)));
    if let Some(prompts) = body.get("prompts").and_then(Json::as_array) {
        req_fields.push(("prompts".into(), Json::Arr(prompts.to_vec())));
    }
    if let Some(refs) = body
        .get("references")
        .or_else(|| body.get("images"))
        .and_then(Json::as_array)
    {
        let clean = reference_refs(refs.iter().filter_map(Json::as_str), allow_local)?;
        if !clean.is_empty() {
            req_fields.push(("references".into(), Json::Arr(clean.iter().map(Json::str).collect())));
        }
    }

    let size_label = format!("{w}x{h}");
    Ok((resolved.worker_bin, Json::Obj(req_fields), resolved.name, size_label, duration))
}

/// What the worker may be handed for the picture or sound `s`. The worker opens any text that names a file, so a
/// caller who may not name files only gets through what carries its own bytes, and always as a data: URL.
fn media_ref(s: &str, allow_local: bool, field: &str) -> Result<String, String> {
    if allow_local {
        return Ok(s.to_string());
    }
    let inline = match s.strip_prefix("data:") {
        Some(rest) => rest.split_once(";base64,").map(|(_, b64)| b64),
        None => Some(s),
    };
    let bytes = inline
        .and_then(|b64| base64_decode(b64).ok())
        .filter(|b| !b.is_empty())
        .ok_or_else(|| format!("{field}: send a data: URL with base64 (local file paths are allowed only from the Studio UI)"))?;
    if s.starts_with("data:") {
        return Ok(s.to_string());
    }
    let mime = match bytes.as_slice() {
        [0x89, b'P', b'N', b'G', ..] => "image/png",
        [0xff, 0xd8, ..] => "image/jpeg",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "image/webp",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..] => "audio/wav",
        _ => "application/octet-stream",
    };
    Ok(format!("data:{mime};base64,{}", base64_encode(&bytes)))
}

fn reference_refs<'a>(refs: impl Iterator<Item = &'a str>, allow_local: bool) -> Result<Vec<String>, String> {
    refs.take(MAX_REFERENCES)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| media_ref(s, allow_local, "reference"))
        .collect()
}

fn parse_size_or_default(body: &Json, def_w: usize, def_h: usize) -> Result<(usize, usize), String> {
    if let Some(sz) = body.get("size").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        let (ws, hs) = sz
            .split_once('x')
            .or_else(|| sz.split_once('X'))
            .ok_or("size must be WxH (for example 480x288)")?;
        let w: usize = ws.parse().map_err(|_| "invalid size width")?;
        let h: usize = hs.parse().map_err(|_| "invalid size height")?;
        if !(160..=1280).contains(&w) || !(160..=1280).contains(&h) {
            return Err("avatar width and height must be in 160..1280".into());
        }
        return Ok(((w + 8) / 16 * 16, (h + 8) / 16 * 16));
    }
    let w = body
        .get("width")
        .and_then(Json::as_i64)
        .map(|v| v as usize)
        .unwrap_or(def_w);
    let h = body
        .get("height")
        .and_then(Json::as_i64)
        .map(|v| v as usize)
        .unwrap_or(def_h);
    if !(160..=1280).contains(&w) || !(160..=1280).contains(&h) {
        return Err("avatar width and height must be in 160..1280".into());
    }
    Ok(((w + 8) / 16 * 16, (h + 8) / 16 * 16))
}

// ---------- Live Session Streaming State ----------

#[derive(Clone, Debug)]
pub struct SessionMeta {
    pub id: String,
    pub model: String,
    pub generator: Option<Generator>,
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub refined: bool,
    pub prompt: String,
    pub render_mode: RenderMode,
    pub pack_id: Option<String>,
}

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Chunk {
        chunk_index: u64,
        width: usize,
        height: usize,
        fps: usize,
        frames_jpeg: Vec<Vec<u8>>,
        pcm_48k_stereo: Vec<u8>,
        speaking: bool,
        queue_remaining: usize,
        backbone_ms: i64,
        refiner_ms: i64,
        vae_ms: i64,
        total_ms: i64,
        render_mode: RenderMode,
        render_source: &'static str,
        gpu_active: bool,
        idle_loops_ready: usize,
        idle_loops_target: usize,
        viseme_timeline: Vec<(u8, u8)>,
    },
    ModeChanged {
        render_mode: RenderMode,
        gpu_active: bool,
        pack_id: Option<String>,
    },
    PromptChanged(String),
    ChatDelta { text: String },
    ChatDone { text: String, model: String },
    Ended(String),
}

/// How long a worker that was asked to stop gets to free its GPU memory in order before it is ended.
const WORKER_GRACE: Duration = Duration::from_secs(3);
/// The same when the plugin itself closes. OAIY gives the whole plugin three seconds, then ends it and only it:
/// a worker still running then would be left behind with the model on the card.
const CLOSING_GRACE: Duration = Duration::from_millis(1000);

/// Waits up to `grace` for `child` to leave on its own, then ends it.
fn stop_process(child: &Mutex<Child>, grace: Duration) {
    let deadline = Instant::now() + grace;
    loop {
        {
            let mut c = child.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(c.try_wait(), Ok(Some(_))) {
                return;
            }
            if Instant::now() >= deadline {
                let _ = c.kill();
                let _ = c.wait();
                return;
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
}

struct WorkerProc {
    /// Shared with [`ManagerInner::process`], so the process can be ended while a command is waiting for its reply.
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    load_key: String,
    model: String,
    quant: String,
    vram_mb: i64,
    has_refiner: bool,
    device: usize,
}

enum WorkerErr {
    /// Clean application error returned by the worker over a healthy IPC pipe (keep worker warm!).
    Logic(String),
    /// Pipe I/O, JSON framing, or process exit error (kill and respawn worker).
    Fatal(String),
}

impl WorkerErr {
    fn into_message(self) -> String {
        match self {
            Self::Logic(s) | Self::Fatal(s) => s,
        }
    }
}

impl WorkerProc {
    fn spawn(bin: &Path, log: &Arc<LogRing>) -> Result<Self, String> {
        let mut cmd = oaiy_host_env::command(bin);
        cmd.arg("--serve-avatar")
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
            .map_err(|e| format!("could not start {} --serve-avatar: {e}", bin.display()))?;
        let stdin = child.stdin.take().ok_or("avatar worker stdin unavailable")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("avatar worker stdout unavailable")?);
        if let Some(stderr) = child.stderr.take() {
            let log = Arc::clone(log);
            let _ = thread::Builder::new().name("avatar-stderr".into()).spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        log.push(format!("avatar: {line}"));
                    }
                }
            });
        }
        Ok(Self {
            child: Arc::new(Mutex::new(child)),
            stdin,
            stdout,
            load_key: String::new(),
            model: String::new(),
            quant: String::new(),
            vram_mb: 0,
            has_refiner: false,
            device: 0,
        })
    }

    fn call(&mut self, req: &Json) -> Result<Json, WorkerErr> {
        let line = req.to_json();
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| WorkerErr::Fatal(format!("avatar worker write failed: {e}")))?;
        let mut resp = String::new();
        let n = self
            .stdout
            .read_line(&mut resp)
            .map_err(|e| WorkerErr::Fatal(format!("avatar worker read failed: {e}")))?;
        if n == 0 {
            return Err(WorkerErr::Fatal("avatar worker exited unexpectedly".into()));
        }
        let j = Json::parse(resp.as_bytes())
            .map_err(|e| WorkerErr::Fatal(format!("avatar worker invalid JSON: {e}")))?;
        if j.get("ok").and_then(Json::as_bool) != Some(true) {
            let msg = str_or(&j, "error", "avatar worker command failed");
            return Err(WorkerErr::Logic(msg.to_string()));
        }
        Ok(j)
    }

    /// Asks the worker to stop, and ends it if it has not after `grace`. Its reply is not waited for: a worker
    /// that hangs never sends one.
    fn kill(mut self, grace: Duration) {
        let _ = self.stdin.write_all(b"{\"op\":\"shutdown\"}\n").and_then(|()| self.stdin.flush());
        stop_process(&self.child, grace);
    }
}

#[derive(Clone, Debug)]
pub struct OfflineClipJob {
    pub id: String,
    pub model: String,
    pub generator: Generator,
    pub prompt: String,
    pub size: String,
    pub seconds: f64,
    pub status: String,
    pub progress: i64,
    pub created_at: u64,
    pub completed_at: Option<u64>,
    pub file: Option<PathBuf>,
    pub preview: Option<PathBuf>,
    pub error: Option<String>,
}

impl OfflineClipJob {
    pub fn to_video_json(&self) -> Json {
        let mut f = vec![
            ("id".to_string(), Json::str(&self.id)),
            ("object".into(), Json::str("video")),
            ("model".into(), Json::str(&self.model)),
            ("generator".into(), Json::str(self.generator.as_str())),
            ("status".into(), Json::str(&self.status)),
            ("progress".into(), Json::Int(self.progress)),
            ("created_at".into(), Json::Int(self.created_at as i64)),
            ("size".into(), Json::str(&self.size)),
            ("seconds".into(), Json::str(format!("{:.1}", self.seconds))),
            ("prompt".into(), Json::str(&self.prompt)),
        ];
        if let Some(c) = self.completed_at {
            f.push(("completed_at".into(), Json::Int(c as i64)));
        }
        if let Some(e) = &self.error {
            f.push(("error".into(), Json::obj([("message", Json::str(e)), ("code", Json::str("generation_failed"))])));
        }
        Json::Obj(f)
    }
}

struct LiveSession {
    meta: SessionMeta,
    jpeg_quality: u8,
    created_at: u64,
    last_activity: Instant,
    idle_timeout: Duration,
    status: String,
    error: Option<String>,
    references_count: usize,
    latest_jpeg: Vec<u8>,
    chunks_generated: u64,
    speaking: bool,
    gpu_active: bool,
    render_source: &'static str,
    has_gpu_session: bool,
    pack: Option<Arc<LoadedPack>>,
    pack_driver: PackPlaybackDriver,
    idle_loops: Vec<Vec<Vec<u8>>>,
    idle_loops_target: usize,
    idle_player: CachedIdlePlayer,
    needs_settle_chunk: bool,
    tts_in_flight: usize,
    last_timings: Json,
    audio_queue: VecDeque<Vec<u8>>, // each exact CHUNK_PCM_BYTES (0.5 s @ 48 kHz stereo i16)
    pending_prompt: Option<String>,
    pending_refs: Option<Vec<String>>,
    speech_gen: u64,
    interrupt_requested: bool,
    stop_requested: bool,
    subscribers: Vec<Sender<StreamEvent>>,
}

impl LiveSession {
    fn to_json(&self, base_url: &str) -> Json {
        let base = base_url.trim_end_matches('/');
        let id = &self.meta.id;
        let stream_base = format!("{base}/v1/avatars/sessions/{id}/stream");
        Json::obj([
            ("id", Json::str(id)),
            ("object", Json::str("avatar.session")),
            ("model", Json::str(&self.meta.model)),
            ("generator", self.meta.generator.map_or(Json::Null, |g| Json::str(g.as_str()))),
            ("status", Json::str(&self.status)),
            ("render_mode", Json::str(self.meta.render_mode.as_str())),
            ("render_source", Json::str(self.render_source)),
            ("gpu_active", Json::Bool(self.gpu_active)),
            ("has_gpu_session", Json::Bool(self.has_gpu_session)),
            (
                "pack_id",
                self.meta.pack_id.as_deref().map_or(Json::Null, Json::str),
            ),
            (
                "pack_format_version",
                self.pack.as_ref().map_or(Json::Null, |p| Json::Int(p.meta.format_version())),
            ),
            (
                "pack_bundle_url",
                self.meta
                    .pack_id
                    .as_deref()
                    .map_or(Json::Null, |pid| Json::str(format!("{base}/v1/avatars/packs/{pid}/bundle"))),
            ),
            (
                "idle_loops_ready",
                Json::Int(self.pack.as_ref().map_or(self.idle_loops.len(), |p| p.idle_loops.len()) as i64),
            ),
            ("idle_loops_target", Json::Int(self.idle_loops_target as i64)),
            ("width", Json::Int(self.meta.width as i64)),
            ("height", Json::Int(self.meta.height as i64)),
            ("fps", Json::Int(self.meta.fps as i64)),
            ("refined", Json::Bool(self.meta.refined)),
            ("prompt", Json::str(&self.meta.prompt)),
            ("references", Json::Int(self.references_count as i64)),
            ("speaking", Json::Bool(self.speaking)),
            ("queued_chunks", Json::Int(self.audio_queue.len() as i64)),
            ("chunks_generated", Json::Int(self.chunks_generated as i64)),
            ("viewers", Json::Int(self.subscribers.len() as i64)),
            ("created_at", Json::Int(self.created_at as i64)),
            ("timings", self.last_timings.clone()),
            ("error", self.error.as_deref().map_or(Json::Null, Json::str)),
            ("snapshot_url", Json::str(format!("{base}/v1/avatars/sessions/{id}/snapshot"))),
            (
                "streams",
                Json::obj([
                    ("mp4", Json::str(format!("{stream_base}?format=mp4"))),
                    ("webm", Json::str(format!("{stream_base}?format=webm"))),
                    ("mjpeg", Json::str(format!("{stream_base}?format=mjpeg"))),
                    ("sse", Json::str(format!("{stream_base}?format=sse"))),
                ]),
            ),
        ])
    }

    fn broadcast(&mut self, ev: StreamEvent) {
        self.subscribers.retain(|tx| tx.send(ev.clone()).is_ok());
    }
}

/// What the worker is doing while its pipes are in use.
#[derive(Clone, Debug)]
enum WorkerTask {
    /// An Avatar Pack, with the flag that cancels its job.
    Pack(Arc<AtomicBool>),
    Clip,
    Session,
}

impl WorkerTask {
    /// Why the worker cannot be let go, in words for the person who asked.
    fn busy(&self) -> &'static str {
        match self {
            Self::Pack(_) => "An avatar pack is being created. Wait for it to finish or cancel it, then try again.",
            Self::Clip => "An avatar clip is being created. Wait for it to finish, then try again.",
            Self::Session => LIVE_SESSION_BUSY,
        }
    }
}

const LIVE_SESSION_BUSY: &str = "A live avatar session is using the GPU. End it, then try again.";

struct ManagerInner {
    /// The loaded worker between two commands. Whoever holds `worker_io` takes it out for a command.
    worker: Option<WorkerProc>,
    /// The worker process that is running, between commands or in the middle of one, warm or for a single clip.
    process: Option<Arc<Mutex<Child>>>,
    session: Option<Arc<Mutex<LiveSession>>>,
    /// Live GPU sessions the worker has begun and that are not in `session` yet.
    starting: usize,
    task: Option<WorkerTask>,
    last_worker_use: Instant,
}

impl ManagerInner {
    /// Whether a live session holds state on the worker, or is about to. Not one that was told to end: it may be in
    /// its last step still, which `worker_io` waits for.
    fn live_session(&self) -> bool {
        self.starting > 0
            || self.session.as_ref().is_some_and(|s| {
                let s = s.lock().unwrap_or_else(|p| p.into_inner());
                s.has_gpu_session && !s.stop_requested
            })
    }
}

/// Background Avatar Pack creation job (`POST /v1/avatars/packs?async=1`) with live stages.
#[derive(Clone, Debug)]
pub struct BakePackJob {
    pub id: String,
    pub name: String,
    pub generator: Generator,
    pub status: String,
    pub stage: String,
    pub progress: i64,
    pub created_at: u64,
    pub completed_at: Option<u64>,
    pub pack: Option<PackMeta>,
    pub error: Option<String>,
    cancelled: Arc<AtomicBool>,
}

impl BakePackJob {
    fn finished(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }

    pub fn to_json(&self, base_url: &str) -> Json {
        let elapsed = self
            .completed_at
            .unwrap_or_else(now)
            .saturating_sub(self.created_at);
        Json::obj([
            ("id", Json::str(&self.id)),
            ("object", Json::str("avatar.pack.job")),
            ("name", Json::str(&self.name)),
            ("generator", Json::str(self.generator.as_str())),
            ("status", Json::str(&self.status)),
            ("stage", Json::str(&self.stage)),
            ("progress", Json::Int(self.progress)),
            ("elapsed_secs", Json::Int(elapsed as i64)),
            ("created_at", Json::Int(self.created_at as i64)),
            (
                "completed_at",
                self.completed_at.map_or(Json::Null, |t| Json::Int(t as i64)),
            ),
            (
                "pack",
                self.pack
                    .as_ref()
                    .map_or(Json::Null, |m| m.to_api_json(base_url)),
            ),
            (
                "error",
                self.error.as_deref().map_or(Json::Null, Json::str),
            ),
        ])
    }
}

const PACK_CANCELLED: &str = "Avatar Pack creation was cancelled";

/// Supervises the co-packaged `oaiy-avatar-worker` subprocess, active streaming session,
/// saved Zero-GPU Avatar Packs, and offline clip jobs.
pub struct AvatarManager {
    pub env: PluginEnv,
    inner: Mutex<ManagerInner>,
    /// Held for each use of the worker, so `start_session`, `end_session`, a bake, a clip and the
    /// background chunk pump never interleave lines on its pipes. The GPU lease changes hands under it.
    worker_io: Mutex<()>,
    /// Whether OAIY was told that this plugin uses the GPU.
    leased: AtomicBool,
    jobs: Mutex<Vec<OfflineClipJob>>,
    pack_jobs: Mutex<Vec<BakePackJob>>,
    wake: Condvar,
    pub log: Arc<LogRing>,
    closed: AtomicBool,
}

impl AvatarManager {
    pub fn new(env: PluginEnv, log: Arc<LogRing>) -> Self {
        Self {
            env,
            inner: Mutex::new(ManagerInner {
                worker: None,
                process: None,
                session: None,
                starting: 0,
                task: None,
                last_worker_use: Instant::now(),
            }),
            worker_io: Mutex::new(()),
            leased: AtomicBool::new(false),
            jobs: Mutex::new(Vec::new()),
            pack_jobs: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            log,
            closed: AtomicBool::new(false),
        }
    }

    fn acquire_gpu(&self, device: usize) {
        let Some((addr, prefix, token)) = &self.env.gpu_broker else {
            return;
        };
        let policy = self.gpu_lease_policy(device);
        // Before the call: an answer that never arrives may still have taken the lease.
        self.leased.store(true, Ordering::SeqCst);
        let path = format!("{}/acquire", prefix.trim_end_matches('/'));
        let body = Json::obj([
            ("plugin_id", Json::str("avatar")),
            ("device", Json::str(format!("gpu{device}"))),
            ("vram_gb", Json::Num(8.0)),
            ("device_policy", Json::str(policy)),
        ])
        .to_json();
        let _ = fetch(
            addr,
            "POST",
            &path,
            &[("Content-Type", "application/json"), ("X-OAIY-Broker-Token", token.as_str())],
            body.as_bytes(),
            Duration::from_secs(10),
        );
    }

    /// Tell OAIY the GPU is free again. Call it whenever no worker is left, however the worker ended.
    fn release_gpu(&self) {
        if !self.leased.swap(false, Ordering::SeqCst) {
            return;
        }
        let Some((addr, prefix, token)) = &self.env.gpu_broker else {
            return;
        };
        let path = format!("{}/release", prefix.trim_end_matches('/'));
        let body = Json::obj([("plugin_id", Json::str("avatar"))]).to_json();
        let _ = fetch(
            addr,
            "POST",
            &path,
            &[("Content-Type", "application/json"), ("X-OAIY-Broker-Token", token.as_str())],
            body.as_bytes(),
            Duration::from_secs(5),
        );
    }

    /// Ends the session and the worker, also a worker that is in the middle of a bake: OAIY does not wait for one.
    pub fn shutdown(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let (sess, worker, process) = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            (g.session.take(), g.worker.take(), g.process.take())
        };
        if let Some(s) = sess {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.stop_requested = true;
            sg.status = "ended".into();
            sg.broadcast(StreamEvent::Ended("avatar plugin shutting down".into()));
        }
        self.wake.notify_all();
        match (worker, process) {
            (Some(w), _) => w.kill(CLOSING_GRACE),
            // It is busy with a command and would not read another one.
            (None, Some(p)) => stop_process(&p, Duration::ZERO),
            (None, None) => {}
        }
        self.release_gpu();
    }

    /// The worker's pipes, or `None` when something else still uses them after `wait`.
    fn worker_io_within(&self, wait: Duration) -> Option<MutexGuard<'_, ()>> {
        let deadline = Instant::now() + wait;
        loop {
            match self.worker_io.try_lock() {
                Ok(guard) => return Some(guard),
                Err(TryLockError::Poisoned(p)) => return Some(p.into_inner()),
                Err(TryLockError::WouldBlock) if Instant::now() >= deadline => return None,
                Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(10)),
            }
        }
    }

    /// End the Avatar GPU worker and give the GPU back to OAIY. Says why not when a pack, a clip or a live
    /// session is using it, and does so within `wait`: OAIY asks this before it starts something else.
    pub fn unload_gpu_worker(&self, wait: Duration) -> Result<(), String> {
        let io_guard = self.worker_io_within(wait);
        let worker = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if io_guard.is_none() {
                return Err(g.task.as_ref().map_or("The avatar worker is busy. Try again in a moment.", WorkerTask::busy).into());
            }
            if g.live_session() {
                return Err(LIVE_SESSION_BUSY.into());
            }
            g.worker.take()
        };
        if let Some(w) = worker {
            self.log.push(format!(
                "avatar: unloaded GPU worker on GPU {} (0 MB VRAM)",
                w.device
            ));
            self.retire_worker(w);
        } else {
            // Nothing is loaded. OAIY may still think so, for example after the plugin was restarted.
            self.leased.store(true, Ordering::SeqCst);
            self.release_gpu();
        }
        Ok(())
    }

    /// End `w` and give the GPU back. Call with `worker_io` held and `inner` free.
    fn retire_worker(&self, w: WorkerProc) {
        w.kill(WORKER_GRACE);
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).process = None;
        self.release_gpu();
    }

    /// Make `child` the process that shutdown and cancel end. An error when it is already too late to start one.
    fn watch_process(&self, child: &Arc<Mutex<Child>>) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        // Under the lock that `shutdown` and `cancel_bake_pack_job` take, so one of the two sees the other.
        if self.closed.load(Ordering::SeqCst) {
            return Err("avatar plugin is shutting down".into());
        }
        if matches!(&g.task, Some(WorkerTask::Pack(cancelled)) if cancelled.load(Ordering::SeqCst)) {
            return Err(PACK_CANCELLED.into());
        }
        g.process = Some(Arc::clone(child));
        Ok(())
    }

    /// How long a loaded worker may sit unused (`worker_idle_unload_secs`), or `None` to keep it.
    fn worker_idle_limit(&self) -> Option<Duration> {
        let secs = self
            .env
            .read_plugin_config()
            .and_then(|c| c.get("worker_idle_unload_secs").and_then(Json::as_i64))
            .or_else(|| {
                let host = self.env.read_host_config()?;
                host.get("media")?.get("avatar")?.get("worker_idle_unload_secs")?.as_i64()
            })
            .unwrap_or(300)
            .clamp(0, 86_400) as u64;
        (secs > 0).then(|| Duration::from_secs(secs))
    }

    /// Let a worker go that nobody has used for a while, so the models OAIY keeps on that card get it back.
    fn unload_if_idle(&self) {
        let Some(_io_guard) = self.worker_io_within(Duration::ZERO) else { return };
        let idle = {
            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if g.worker.is_none() || g.live_session() {
                return;
            }
            g.last_worker_use.elapsed()
        };
        if self.worker_idle_limit().is_none_or(|limit| idle < limit) {
            return;
        }
        // Nothing else takes the worker or begins a session on it while `worker_io` is held.
        let worker = self.inner.lock().unwrap_or_else(|p| p.into_inner()).worker.take();
        if let Some(w) = worker {
            self.log.push(format!("avatar: unloaded the GPU worker after {} s without use", idle.as_secs()));
            self.retire_worker(w);
        }
    }

    /// Look every `every` for a worker nobody uses, for as long as the manager lives.
    pub fn watch_idle_worker(self: &Arc<Self>, every: Duration) {
        let mgr = Arc::downgrade(self);
        let _ = thread::Builder::new().name("avatar-idle".into()).spawn(move || loop {
            thread::sleep(every);
            let Some(mgr) = mgr.upgrade() else { return };
            if mgr.closed.load(Ordering::SeqCst) {
                return;
            }
            mgr.unload_if_idle();
        });
    }

    /// Submit an offline avatar MP4 clip job (`POST /v1/avatars/generations`) executed on a
    /// background thread using the co-packaged `oaiy-avatar-worker` binary.
    pub fn submit_offline_clip(
        self: &Arc<Self>,
        body: &Json,
        allow_local: bool,
    ) -> Result<OfflineClipJob, (u16, String)> {
        let out_dir = self.env.generations_dir();
        let _ = std::fs::create_dir_all(&out_dir);
        let (worker_bin, req_json, model, size, seconds) =
            avatar_clip_request(&self.env, &out_dir, body, allow_local).map_err(|e| (400, e))?;
        if self.inner.lock().unwrap_or_else(|p| p.into_inner()).live_session() {
            return Err((409, LIVE_SESSION_BUSY.into()));
        }
        let prompt = str_or(&req_json, "prompt", "").to_string();
        let device = int_or(&req_json, "device", 0).max(0) as usize;
        let id = random_id("avclip_");
        let job = OfflineClipJob {
            id: id.clone(),
            model,
            generator: Generator::parse(str_or(&req_json, "family", ""))
                .ok_or_else(|| (500, "missing avatar generator".to_string()))?,
            prompt,
            size,
            seconds,
            status: "queued".into(),
            progress: 0,
            created_at: now(),
            completed_at: None,
            file: None,
            preview: None,
            error: None,
        };
        {
            let mut g = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
            g.insert(0, job.clone());
            if g.len() > 32 {
                g.truncate(32);
            }
        }
        let mgr = Arc::clone(self);
        let jid = id.clone();
        let _ = thread::Builder::new()
            .name(format!("avatar-clip-{jid}"))
            .spawn(move || {
                let _io_guard = mgr.worker_io.lock().unwrap_or_else(|p| p.into_inner());
                match mgr.run_clip(&jid, &worker_bin, &req_json, device) {
                    Ok(done) => {
                        let path = str_or(&done, "path", "");
                        let preview = str_or(&done, "preview", "");
                        let file = (!path.is_empty()).then(|| PathBuf::from(path));
                        let prev = (!preview.is_empty()).then(|| PathBuf::from(preview));
                        mgr.set_job_status(&jid, "completed", 100, file, prev, None);
                    }
                    Err(err) => {
                        mgr.set_job_status(&jid, "failed", 0, None, None, Some(err));
                    }
                }
            });
        Ok(job)
    }

    /// Render one clip in a worker of its own. Call with `worker_io` held.
    fn run_clip(&self, id: &str, bin: &Path, req: &Json, device: usize) -> Result<Json, String> {
        let warm = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if g.live_session() {
                return Err(LIVE_SESSION_BUSY.into());
            }
            g.task = Some(WorkerTask::Clip);
            g.worker.take()
        };
        self.set_job_status(id, "in_progress", 5, None, None, None);
        // The clip's process loads the model itself, and two copies do not fit on a card.
        if let Some(w) = warm {
            w.kill(WORKER_GRACE);
        }
        self.acquire_gpu(device);
        let res = run_oneshot_worker(bin, req, &self.log, |child| self.watch_process(child), |pct| {
            self.set_job_status(id, "in_progress", pct, None, None, None);
        });
        {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.process = None;
            g.task = None;
        }
        self.release_gpu();
        res
    }

    fn set_job_status(
        &self,
        id: &str,
        status: &str,
        progress: i64,
        file: Option<PathBuf>,
        preview: Option<PathBuf>,
        error: Option<String>,
    ) {
        let mut g = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(j) = g.iter_mut().find(|j| j.id == id) {
            j.status = status.to_string();
            j.progress = progress;
            if file.is_some() {
                j.file = file;
            }
            if preview.is_some() {
                j.preview = preview;
            }
            if error.is_some() {
                j.error = error;
            }
            if status == "completed" || status == "failed" {
                j.completed_at = Some(now());
            }
        }
    }

    pub fn list_offline_clips(&self) -> Vec<OfflineClipJob> {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn get_offline_clip(&self, id: &str) -> Option<OfflineClipJob> {
        self.jobs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|j| j.id == id)
            .cloned()
    }

    fn gpu_lease_policy(&self, avatar_device: usize) -> &'static str {
        if let Some(cfg) = self.env.read_host_config() {
            if avatar_conflicts_with_llm(&cfg, avatar_device) {
                return "pause_llm";
            }
            return "coexist";
        }
        "auto"
    }

    pub fn status(&self) -> Json {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let worker_info = match &g.worker {
            Some(w) => Json::obj([
                ("loaded", Json::Bool(true)),
                ("model", Json::str(&w.model)),
                ("quant", Json::str(&w.quant)),
                ("vram_mb", Json::Int(w.vram_mb)),
                ("has_refiner", Json::Bool(w.has_refiner)),
                ("device", Json::Int(w.device as i64)),
            ]),
            None => Json::obj([
                ("loaded", Json::Bool(false)),
                ("busy", g.task.as_ref().map_or(Json::Null, |t| Json::str(t.busy()))),
            ]),
        };
        let active = g.session.as_ref().map(|s| {
            let sg = s.lock().unwrap_or_else(|p| p.into_inner());
            Json::obj([
                ("id", Json::str(&sg.meta.id)),
                ("model", Json::str(&sg.meta.model)),
                ("generator", sg.meta.generator.map_or(Json::Null, |g| Json::str(g.as_str()))),
                ("status", Json::str(&sg.status)),
                ("render_mode", Json::str(sg.meta.render_mode.as_str())),
                ("render_source", Json::str(sg.render_source)),
                ("gpu_active", Json::Bool(sg.gpu_active)),
                ("pack_id", sg.meta.pack_id.as_deref().map_or(Json::Null, Json::str)),
                (
                    "idle_loops_ready",
                    Json::Int(sg.pack.as_ref().map_or(sg.idle_loops.len(), |p| p.idle_loops.len()) as i64),
                ),
                ("idle_loops_target", Json::Int(sg.idle_loops_target as i64)),
                ("width", Json::Int(sg.meta.width as i64)),
                ("height", Json::Int(sg.meta.height as i64)),
                ("viewers", Json::Int(sg.subscribers.len() as i64)),
                ("chunks_generated", Json::Int(sg.chunks_generated as i64)),
                ("speaking", Json::Bool(sg.speaking)),
            ])
        });
        Json::obj([
            ("worker", worker_info),
            ("active_session", active.unwrap_or(Json::Null)),
        ])
    }

    /// Ensure the persistent `oaiy-avatar-worker --serve-avatar` worker is spawned and loaded for `resolved`,
    /// then run `f` on it. The GPU lease is taken here and given back when no worker is left afterwards.
    fn run_on_worker<F>(&self, resolved: &ResolvedAvatarModel, task: WorkerTask, f: F) -> Result<Json, (u16, String)>
    where
        F: FnOnce(&mut WorkerProc) -> Result<Json, WorkerErr>,
    {
        let _io_guard = self.worker_io.lock().unwrap_or_else(|p| p.into_inner());
        let is_cancelled = || matches!(&task, WorkerTask::Pack(c) if c.load(Ordering::SeqCst));
        // Cancelled or closed while it waited its turn: leave the worker as it is.
        if self.closed.load(Ordering::SeqCst) {
            return Err((503, "avatar plugin is shutting down".into()));
        }
        let worker = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if is_cancelled() {
                return Err((409, PACK_CANCELLED.into()));
            }
            g.task = Some(task.clone());
            g.worker.take()
        };
        self.acquire_gpu(resolved.device);
        let (kept, res) = self.use_worker(worker, resolved, f);
        let cancelled = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.task = None;
            g.last_worker_use = Instant::now();
            is_cancelled()
        };
        match kept {
            // A cancel may have ended the process right after its last reply.
            Some(w) if !cancelled && !self.closed.load(Ordering::SeqCst) => {
                self.inner.lock().unwrap_or_else(|p| p.into_inner()).worker = Some(w);
            }
            Some(w) => self.retire_worker(w),
            None => {
                self.inner.lock().unwrap_or_else(|p| p.into_inner()).process = None;
                self.release_gpu();
            }
        }
        if cancelled {
            return Err((409, PACK_CANCELLED.into()));
        }
        res.map_err(|e| (500, e))
    }

    /// Load `resolved` on `worker`, or on a new one, and run `f`. Returns the worker if it can go on being used.
    fn use_worker<F>(&self, worker: Option<WorkerProc>, resolved: &ResolvedAvatarModel, f: F) -> (Option<WorkerProc>, Result<Json, String>)
    where
        F: FnOnce(&mut WorkerProc) -> Result<Json, WorkerErr>,
    {
        let mut w = match worker {
            Some(w) if w.load_key == resolved.load_key => w,
            old => {
                if let Some(old) = old {
                    old.kill(WORKER_GRACE);
                }
                let mut w = match WorkerProc::spawn(&resolved.worker_bin, &self.log) {
                    Ok(w) => w,
                    Err(e) => return (None, Err(e)),
                };
                if let Err(e) = self.watch_process(&w.child) {
                    w.kill(Duration::ZERO);
                    return (None, Err(e));
                }
                self.log.push(format!(
                    "avatar: loading {} on GPU {} (refiner={})",
                    resolved.name, resolved.device, resolved.use_refiner
                ));
                let loaded = match w.call(&resolved.load_payload) {
                    Ok(v) => v,
                    Err(e) => {
                        w.kill(WORKER_GRACE);
                        return (None, Err(e.into_message()));
                    }
                };
                w.load_key = resolved.load_key.clone();
                w.model = resolved.name.clone();
                w.quant = str_or(&loaded, "quant", "quantized").to_string();
                w.vram_mb = int_or(&loaded, "vram_mb", 0);
                w.has_refiner = bool_or(&loaded, "has_refiner", false);
                w.device = resolved.device;
                w
            }
        };
        match f(&mut w) {
            Ok(reply) => (Some(w), Ok(reply)),
            Err(WorkerErr::Logic(msg)) => (Some(w), Err(msg)),
            Err(WorkerErr::Fatal(msg)) => {
                w.kill(WORKER_GRACE);
                (None, Err(msg))
            }
        }
    }

    /// Request a hair-strand-accurate RGBA cutout PNG of `portrait` from OAIY's built-in BiRefNet
    /// `/v1/images/background_removal` gateway route (when configured). Returns `None` gracefully
    /// if BiRefNet is not installed so the worker falls back to its pure-Rust studio matte extractor.
    fn try_fetch_birefnet_matte(&self, portrait: &str) -> Option<String> {
        let (addr, gw_key) = self.env.gateway.as_ref()?;
        let req_body = Json::obj([
            ("image", Json::str(portrait)),
            ("response_format", Json::str("b64_json")),
        ])
        .to_json();
        let auth = if gw_key.is_empty() {
            String::new()
        } else {
            format!("Bearer {gw_key}")
        };
        let mut hdrs: Vec<(&str, &str)> = vec![("Content-Type", "application/json")];
        if !auth.is_empty() {
            hdrs.push(("Authorization", auth.as_str()));
        }
        let resp = oaiy_engine::http::fetch(
            addr,
            "POST",
            "/v1/images/background_removal",
            &hdrs,
            req_body.as_bytes(),
            Duration::from_secs(90),
        )
        .ok()?;
        if !(200..300).contains(&resp.status) {
            return None;
        }
        let raw = resp.body(32 << 20).ok()?;
        let doc = Json::parse(&raw).ok()?;
        let b64 = doc
            .get("data")
            .and_then(Json::as_array)
            .and_then(|a| a.first())
            .and_then(|item| item.get("b64_json"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        Some(b64.to_string())
    }

    /// Map a `tts.computer` 200 Hz articulation frame (`Ph` + smoothed `jaw/lip_r/lip_s/lip_c/rms`)
    /// directly onto our canonical 12-viseme schema (`0=sil, 1=PP, 2=FF, 3=TH, 4=DD, 5=SS, 6=CH,
    /// 7=IY, 8=EH, 9=AA, 10=OH, 11=OO`).
    fn tts_frame_to_viseme_12(f: &tts::Frame) -> u8 {
        use tts::phone::Ph;
        if f.rms < 0.015 && f.jaw < 0.10 && f.phone == Ph::SIL {
            return 0;
        }
        match f.phone {
            Ph::SIL => {
                if f.rms > 0.035 && f.jaw > 0.28 {
                    if f.lip_r > 0.45 { 10 } else if f.lip_s > 0.42 { 7 } else { 9 }
                } else {
                    0
                }
            }
            Ph::P | Ph::B | Ph::M => 1,
            Ph::F | Ph::V => 2,
            Ph::TH | Ph::DH | Ph::L => 3,
            Ph::T | Ph::D | Ph::N | Ph::K | Ph::G | Ph::NG => 4,
            Ph::S | Ph::Z => 5,
            Ph::SH | Ph::CH | Ph::JH | Ph::ZH => 6,
            Ph::IY | Ph::IH | Ph::Y => 7,
            Ph::EH | Ph::AE | Ph::AH | Ph::AX | Ph::ER | Ph::HH => 8,
            Ph::EY => if f.lip_s > 0.52 { 7 } else { 8 },
            Ph::AA => 9,
            Ph::AY => if f.lip_s > 0.48 && f.jaw < 0.42 { 7 } else { 9 },
            Ph::AW => if f.lip_r > 0.52 && f.jaw < 0.45 { 11 } else { 9 },
            Ph::AO => 10,
            Ph::OW => if f.lip_r > 0.62 && f.jaw < 0.36 { 11 } else { 10 },
            Ph::OY => if f.lip_s > 0.48 { 7 } else { 10 },
            Ph::UW | Ph::UH | Ph::W | Ph::R => 11,
        }
    }

    /// Each live worker step consumes half a second of PCM and yields twelve frames.
    /// Padding after the end of an utterance is silence, never a held final vowel.
    fn speech_visemes(speech: &tts::Speech, n_chunks: usize, lead: f64) -> Vec<u8> {
        let frames = avatar_pack::CHUNK_VIDEO_FRAMES;
        (0..n_chunks * frames)
            .map(|i| {
                let sec = (i as f64 + 0.5) * (0.5 / frames as f64) + lead;
                let sample = (sec * tts::FRAME_RATE as f64).round() as usize;
                speech.frames.get(sample).map_or(0, Self::tts_frame_to_viseme_12)
            })
            .collect()
    }

    /// Synthesize a phoneme-balanced calibration clip and frame labels using
    /// the bundled `tts.computer` `v1.6.0` and `neural.ttsn`,
    /// falling back to OAIY's `/v1/audio/speech` gateway if needed.
    fn try_synthesize_pack_calibration_pcm(&self, body: &Json) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        if !bool_or(body, "use_tts_calibration", true) {
            return None;
        }

        // The neural overlay supplies the same timed phones as the browser voice.
        let voice_str = str_or(body, "voice_gender", str_or(body, "gender", str_or(body, "voice", "female"))).to_ascii_lowercase();
        let cfg = if voice_str.contains("male") && !voice_str.contains("female") {
            tts::VoiceConfig::male()
        } else {
            tts::VoiceConfig::female()
        };
        let mut engine = tts::TTS::new(cfg);
        let overlay_candidates = [
            self.env.plugin_dir.join("ui").join("tts").join("overlays").join("neural.ttsn"),
            self.env.plugin_dir.join("tts").join("overlays").join("neural.ttsn"),
        ];
        let mut loaded_neural = false;
        for cand in &overlay_candidates {
            if let Ok(bytes) = std::fs::read(cand) {
                if engine.load_overlay(&bytes).is_ok() {
                    loaded_neural = true;
                    break;
                }
            }
        }
        // Crisp, zero-pause (~3.5 s, 7-8 chunks) pure-context calibration script hitting ALL 11 active
        // visemes with zero truncation: sustained bilabial `Mama` (PP+AA), `father` (FF+AA+TH),
        // `red bed` (EH+DD), `see easy` (SS+IY), `five thin shop` (FF+TH+CH+AA), `go home` (OH), `cool blue` (OO)!
        let speech = engine.speak(CALIBRATION_TEXT);
        if speech.samples.len() >= 24_000 * 2 {
            let mut pcm_24k_i16 = Vec::with_capacity(speech.samples.len() * 2);
            for &s in &speech.samples {
                let v = (s * 0.90 * 32767.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                pcm_24k_i16.extend_from_slice(&v.to_le_bytes());
            }
            let mut prev_sample: Option<i16> = None;
            let mut pcm_48k = upsample_24k_mono_to_48k_stereo(&pcm_24k_i16, &mut prev_sample);
            // Pad cleanly to whole 0.5 s chunks (`CHUNK_PCM_BYTES`), capped at 10 chunks (5.0 s)
            // so the trailing `go home, cool blue` (OH/OO) syllables are NEVER truncated!
            let n_chunks = ((pcm_48k.len() + CHUNK_PCM_BYTES - 1) / CHUNK_PCM_BYTES).clamp(2, 10);
            pcm_48k.resize(n_chunks * CHUNK_PCM_BYTES, 0);

            let gt_visemes = Self::speech_visemes(&speech, n_chunks, 0.0);
            self.log.push(format!(
                "avatar: synthesized ground-truth tts.computer calibration ({:.2}s, {} frames, neural={loaded_neural})",
                speech.duration(),
                gt_visemes.len()
            ));
            return Some((pcm_48k, Some(gt_visemes)));
        }

        // Priority 2 fallback: OAIY `/v1/audio/speech` gateway
        let text = "Maybe five soft things see easy teeth; calm modern art, go slowly home, choose cool blue.";
        let mut tts_pcm_48k = Vec::with_capacity(CHUNK_PCM_BYTES * 14);
        let mut prev_sample: Option<i16> = None;
        let tts_body = Json::obj([
            ("voice", Json::str(str_or(body, "voice", "alloy"))),
            ("language", Json::str(str_or(body, "language", "english"))),
            ("instructions", Json::str("Clear, warm, natural everyday conversational voice.")),
        ]);
        let res = self.stream_gateway_tts_pcm(&tts_body, text, |pcm_24k| {
            let mut up = upsample_24k_mono_to_48k_stereo(pcm_24k, &mut prev_sample);
            for ch in up.chunks_exact_mut(2) {
                let s = i16::from_le_bytes([ch[0], ch[1]]) as f32 * 0.90;
                let clamped = s.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                let b = clamped.to_le_bytes();
                ch[0] = b[0];
                ch[1] = b[1];
            }
            tts_pcm_48k.extend_from_slice(&up);
            tts_pcm_48k.len() < CHUNK_PCM_BYTES * 14
        });
        match res {
            Some(Ok(_)) if tts_pcm_48k.len() >= CHUNK_PCM_BYTES * 4 => Some((tts_pcm_48k, None)),
            _ => None,
        }
    }

    /// Bake a reusable disk-saved Zero-GPU Avatar Pack (`OAIYAVP4` full-frame pose-graph WebP mini-GIFs)
    /// once, then optionally unload the Avatar GPU worker so VRAM drops to 0 MB.
    pub fn bake_pack(
        self: &Arc<Self>,
        body: &Json,
        base_url: &str,
        allow_local: bool,
    ) -> Result<Json, (u16, String)> {
        let resolved = detect::resolve_avatar_model(&self.env, body).map_err(|e| (400, e))?;
        let (meta, _) = self.bake_pack_internal(&resolved, body, allow_local, true, &Arc::default(), None)?;
        Ok(meta.to_api_json(base_url))
    }

    /// Launch an asynchronous background Avatar Pack creation job with live stage progress
    /// (`POST /v1/avatars/packs?async=1`) so long GPU bakes never hit HTTP gateway timeouts.
    pub fn submit_bake_pack_job(
        self: &Arc<Self>,
        body: &Json,
        base_url: &str,
        allow_local: bool,
    ) -> Result<Json, (u16, String)> {
        if self.closed.load(Ordering::SeqCst) {
            return Err((503, "avatar plugin is shutting down".into()));
        }
        // Fail fast on missing portrait or missing avatar model before spawning background job.
        let resolved = detect::resolve_avatar_model(&self.env, body).map_err(|e| (400, e))?;
        let portrait = body
            .get("portrait")
            .or_else(|| body.get("image"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (400, "portrait (image data URL or path) is required to bake an Avatar Pack".into()))?;
        media_ref(portrait, allow_local, "portrait").map_err(|e| (400, e))?;

        let job_id = random_id("pjob_");
        let name = body
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("New Avatar Pack")
            .to_string();
        let job = BakePackJob {
            id: job_id.clone(),
            generator: resolved.generator,
            name,
            status: "queued".into(),
            stage: "Queued for pack creation".into(),
            progress: 2,
            created_at: now(),
            completed_at: None,
            pack: None,
            error: None,
            cancelled: Arc::default(),
        };
        {
            let mut g = self.pack_jobs.lock().unwrap_or_else(|p| p.into_inner());
            g.insert(0, job.clone());
            if g.len() > 24 {
                g.truncate(24);
            }
        }
        let mgr = Arc::clone(self);
        let body_owned = body.clone();
        let jid = job_id.clone();
        let cancelled = Arc::clone(&job.cancelled);
        let _ = thread::Builder::new()
            .name(format!("avatar-pack-bake-{jid}"))
            .spawn(move || {
                mgr.update_pack_job(&jid, "running", "Preparing portrait & model", 5, None, None);
                let cb_mgr = Arc::clone(&mgr);
                let cb_jid = jid.clone();
                let progress_cb = move |stage: &str, pct: i64| {
                    cb_mgr.update_pack_job(&cb_jid, "running", stage, pct, None, None);
                };
                match mgr.bake_pack_internal(&resolved, &body_owned, allow_local, true, &cancelled, Some(&progress_cb)) {
                    Ok((meta, _)) => {
                        let id = meta.id.clone();
                        mgr.update_pack_job(&jid, "completed", "Avatar Pack ready!", 100, Some(meta), None);
                        // Cancelled in the last moment: the person was told it is gone.
                        if cancelled.load(Ordering::SeqCst) {
                            let _ = mgr.delete_pack(&id);
                        }
                    }
                    Err((_, err)) => {
                        mgr.update_pack_job(&jid, "failed", "Pack creation failed", 0, None, Some(err));
                    }
                }
            });
        Ok(job.to_json(base_url))
    }

    fn update_pack_job(
        &self,
        id: &str,
        status: &str,
        stage: &str,
        progress: i64,
        pack: Option<PackMeta>,
        error: Option<String>,
    ) {
        let mut g = self.pack_jobs.lock().unwrap_or_else(|p| p.into_inner());
        // A cancelled job stays cancelled, whatever its thread still reports.
        if let Some(j) = g.iter_mut().find(|j| j.id == id && !j.finished()) {
            j.status = status.to_string();
            j.stage = stage.to_string();
            j.progress = progress;
            if pack.is_some() {
                j.pack = pack;
            }
            if error.is_some() {
                j.error = error;
            }
            if status == "completed" || status == "failed" {
                j.completed_at = Some(now());
            }
        }
    }

    pub fn list_bake_pack_jobs(&self, base_url: &str) -> Json {
        let g = self.pack_jobs.lock().unwrap_or_else(|p| p.into_inner());
        let data: Vec<Json> = g.iter().take(16).map(|j| j.to_json(base_url)).collect();
        Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))])
    }

    pub fn get_bake_pack_job(&self, id: &str, base_url: &str) -> Option<Json> {
        let g = self.pack_jobs.lock().unwrap_or_else(|p| p.into_inner());
        g.iter().find(|j| j.id == id).map(|j| j.to_json(base_url))
    }

    /// Cancel a queued or running pack job (`DELETE /v1/avatars/packs/jobs/{id}`). A worker in the middle of
    /// it cannot be interrupted, so its process is ended; the next job starts a new one.
    pub fn cancel_bake_pack_job(&self, id: &str, base_url: &str) -> Result<Json, (u16, String)> {
        let (flag, reply) = {
            let mut g = self.pack_jobs.lock().unwrap_or_else(|p| p.into_inner());
            let job = g.iter_mut().find(|j| j.id == id).ok_or_else(|| (404, format!("no avatar pack job {id}")))?;
            if job.finished() {
                return Err((409, format!("this avatar pack job is already {}", job.status)));
            }
            job.cancelled.store(true, Ordering::SeqCst);
            job.status = "cancelled".into();
            job.stage = "Cancelled".into();
            job.completed_at = Some(now());
            (Arc::clone(&job.cancelled), job.to_json(base_url))
        };
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(&g.task, Some(WorkerTask::Pack(running)) if Arc::ptr_eq(running, &flag)) {
            if let Some(process) = &g.process {
                let _ = process.lock().unwrap_or_else(|p| p.into_inner()).kill();
            }
        }
        Ok(reply)
    }

    fn bake_pack_internal(
        self: &Arc<Self>,
        resolved: &ResolvedAvatarModel,
        body: &Json,
        allow_local: bool,
        persist: bool,
        cancelled: &Arc<AtomicBool>,
        progress_cb: Option<&dyn Fn(&str, i64)>,
    ) -> Result<(PackMeta, LoadedPack), (u16, String)> {
        if self.closed.load(Ordering::SeqCst) {
            return Err((503, "avatar plugin is shutting down".into()));
        }

        let portrait = body
            .get("portrait")
            .or_else(|| body.get("image"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (400, "portrait (image data URL or path) is required to bake an Avatar Pack".into()))?;
        let portrait = media_ref(portrait, allow_local, "portrait").map_err(|e| (400, e))?;

        let prompt = body
            .get("prompt")
            .and_then(Json::as_str)
            .unwrap_or("The person looks naturally into the camera, talking calmly and conversationally with subtle realistic lip movements, gentle blinking, and minimal relaxed head motion. Keep the camera completely stationary and the background completely static and unchanged.")
            .to_string();
        let (width, height) = parse_size_or_default(body, resolved.width, resolved.height).map_err(|e| (400, e))?;
        let seed = body.get("seed").and_then(Json::as_i64).unwrap_or(42);
        let req_steps = resolved.steps;
        let jpeg_quality = body
            .get("jpeg_quality")
            .and_then(Json::as_i64)
            .map(|v| v.clamp(10, 100) as u8)
            .unwrap_or(resolved.jpeg_quality.min(90));
        let pack_format = body
            .get("pack_format")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("v4")
            .to_string();
        let default_idle = if pack_format == "v3" { 6 } else { 4 };
        let default_lc = if pack_format == "v3" { 4 } else { 2 };
        let idle_loops = body.get("idle_loops").and_then(Json::as_i64).unwrap_or(default_idle).clamp(1, 6);
        let loop_chunks = body.get("loop_chunks").and_then(Json::as_i64).unwrap_or(default_lc).clamp(2, 6);
        let poses = body.get("poses").and_then(Json::as_i64).unwrap_or(4).clamp(1, idle_loops);
        let webp_quality = body.get("webp_quality").and_then(Json::as_i64).unwrap_or(86).clamp(60, 96);
        let speak_bursts = body.get("speak_bursts").and_then(Json::as_i64).unwrap_or(5).clamp(2, 6);
        let transparent = body.get("transparent").and_then(Json::as_bool).unwrap_or(pack_format != "v3");
        let unload_after = body.get("unload_gpu_after_bake").and_then(Json::as_bool).unwrap_or(true);

        let references = body.get("references").or_else(|| body.get("images")).and_then(Json::as_array).unwrap_or(&[]);
        let references = reference_refs(references.iter().filter_map(Json::as_str), allow_local).map_err(|e| (400, e))?;

        // Stop any active GPU-pinned session so the avatar worker has clean exclusive state during baking.
        // (Zero-GPU Avatar Pack sessions stay completely undisturbed!)
        let gpu_sess_to_stop = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if g.session
                .as_ref()
                .is_some_and(|s| s.lock().unwrap_or_else(|p| p.into_inner()).has_gpu_session)
            {
                g.session.take()
            } else {
                None
            }
        };
        if let Some(prev) = gpu_sess_to_stop {
            let mut pg = prev.lock().unwrap_or_else(|p| p.into_inner());
            pg.stop_requested = true;
            pg.status = "ended".into();
            pg.broadcast(StreamEvent::Ended("ended to bake new Avatar Pack".into()));
            self.wake.notify_all();
        }

        let pack_id = random_id("pack_");
        let name = body
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("Avatar Pack {}", &pack_id[pack_id.len().saturating_sub(6)..]));

        let root_packs = self.env.packs_dir();
        let out_dir = if persist {
            root_packs.join(&pack_id)
        } else {
            std::env::temp_dir().join(format!("oaiy-avp-tmp-{pack_id}"))
        };

        // Optional BiRefNet neural RGBA cutout via OAIY's `/v1/images/background_removal` so
        // transparent packs get studio hair-strand mattes on ANY uploaded photo!
        if let Some(cb) = progress_cb {
            if transparent && pack_format != "v3" {
                cb("Cutting out transparent background (BiRefNet)…", 12);
            } else {
                cb("Preparing portrait & ground-truth speech…", 12);
            }
        }
        let matte_png_b64 = if transparent && pack_format != "v3" {
            self.try_fetch_birefnet_matte(&portrait)
        } else {
            None
        };

        // Optional real-speech calibration PCM + exact ground-truth viseme timeline from bundled
        // `tts.computer` v1.6.0 (`neural.ttsn`) so every baked viseme clip matches real phonemes!
        if let Some(cb) = progress_cb {
            cb("Synthesizing ground-truth phoneme calibration (tts.computer CPU)…", 22);
        }
        let calib_res = self.try_synthesize_pack_calibration_pcm(body);
        let calib_pcm = calib_res.as_ref().map(|(p, _)| p);
        let calib_gt_visemes = calib_res.as_ref().and_then(|(_, gt)| gt.as_ref());
        let mut cmd_fields: Vec<(String, Json)> = vec![
            ("op".into(), Json::str("bake_pack")),
            ("portrait".into(), Json::str(&portrait)),
            ("prompt".into(), Json::str(&prompt)),
            ("width".into(), Json::Int(width as i64)),
            ("height".into(), Json::Int(height as i64)),
            ("seed".into(), Json::Int(seed)),
            ("use_refiner".into(), Json::Bool(resolved.use_refiner)),
            ("pack_format".into(), Json::str(&pack_format)),
            ("transparent".into(), Json::Bool(transparent)),
            ("poses".into(), Json::Int(poses)),
            ("webp_quality".into(), Json::Int(webp_quality)),
            ("jpeg_quality".into(), Json::Int(jpeg_quality as i64)),
            ("idle_loops".into(), Json::Int(idle_loops)),
            ("loop_chunks".into(), Json::Int(loop_chunks)),
            ("speak_bursts".into(), Json::Int(speak_bursts)),
            ("out_dir".into(), Json::str(out_dir.to_string_lossy().into_owned())),
            ("keep_session".into(), Json::Bool(false)),
            ("references".into(), Json::Arr(references.iter().map(Json::str).collect())),
        ];
        if let Some(ref m) = matte_png_b64 {
            cmd_fields.push(("portrait_matte_png_b64".into(), Json::str(m)));
        }
        if let Some(st) = req_steps {
            cmd_fields.push(("steps".into(), Json::Int(st as i64)));
        }
        if let Some(pcm) = calib_pcm {
            cmd_fields.push(("calibration_pcm_b64".into(), Json::str(base64_encode(pcm))));
        }
        if let Some(gt) = calib_gt_visemes {
            cmd_fields.push((
                "calibration_gt_visemes".into(),
                Json::Arr(gt.iter().map(|&v| Json::Int(v as i64)).collect()),
            ));
        }
        let bake_cmd = Json::Obj(cmd_fields);

        self.log.push(format!(
            "avatar: baking Zero-GPU pack {pack_id} ({name:?}, {width}x{height}, {idle_loops} idle loops, transparent={transparent}, birefnet={}, tts_calib={})",
            matte_png_b64.is_some(),
            calib_pcm.is_some()
        ));
        if let Some(cb) = progress_cb {
            cb("Waiting for the GPU and loading the avatar model…", 30);
        }
        let reply = self.run_on_worker(resolved, WorkerTask::Pack(Arc::clone(cancelled)), |w| {
            if let Some(cb) = progress_cb {
                cb(&format!("Baking {idle_loops} idle loops and viseme clips with {}…", resolved.generator.as_str()), 35);
            }
            w.call(&bake_cmd)
        });
        // Also after a failure. When the next bake already has the worker, that one lets it go.
        if unload_after {
            let _ = self.unload_gpu_worker(Duration::from_millis(300));
        }
        let saved = reply.and_then(|reply| {
            if let Some(cb) = progress_cb {
                cb("Saving pack & compiling tiny client-CPU micro-model…", 90);
            }
            let reply_codec = str_or(&reply, "codec", "jpeg").to_string();
            let reply_transparent = bool_or(&reply, "transparent", reply_codec == "webp_alpha");
            let meta = PackMeta {
                id: pack_id.clone(),
                name,
                model: resolved.name.clone(),
                generator: Some(resolved.generator),
                prompt,
                width: int_or(&reply, "width", width as i64).max(16) as usize,
                height: int_or(&reply, "height", height as i64).max(16) as usize,
                fps: int_or(&reply, "fps", resolved.fps as i64).max(1) as usize,
                idle_loops: int_or(&reply, "idle_loops", idle_loops).max(1) as usize,
                loop_frames: int_or(&reply, "loop_frames", loop_chunks * 12).max(12) as usize,
                viseme_count: int_or(&reply, "viseme_count", 12).max(1) as usize,
                variants_per_viseme: int_or(&reply, "variants_per_viseme", 1).max(1) as usize,
                pose_count: int_or(&reply, "pose_count", 0).max(0) as usize,
                pool_frame_count: int_or(&reply, "pool_frame_count", 0).max(0) as usize,
                codec: reply_codec,
                transparent: reply_transparent,
                speaking_frames: int_or(&reply, "speaking_frames", loop_chunks * 12).max(12) as usize,
                speaking_loop_count: int_or(&reply, "speaking_loop_count", idle_loops.min(3)).max(1) as usize,
                size_bytes: int_or(&reply, "size_bytes", 0).max(0) as u64,
                bake_ms: int_or(&reply, "bake_ms", 0).max(0) as u64,
                created_at: now(),
                used_tts_calibration: reply.get("used_tts_calibration").and_then(Json::as_bool),
                frame_matching: reply.get("frame_matching").and_then(Json::as_str).map(str::to_owned),
            };
            if persist {
                avatar_pack::save_pack_meta(&out_dir, &meta).map_err(|e| (500, e))?;
                // Pre-compile the ultra-compact `OAIYAVM1` client-CPU micro-model (~220 KB) in < 0.5 s!
                let _ = self.ensure_micro_model(&pack_id);
            }
            let loaded = avatar_pack::load_pack_from_dir(&out_dir, &pack_id).map_err(|e| (500, e))?;
            if cancelled.load(Ordering::SeqCst) {
                return Err((409, PACK_CANCELLED.into()));
            }
            Ok((meta, loaded))
        });
        if saved.is_err() || !persist {
            let _ = std::fs::remove_dir_all(&out_dir);
        }
        let (meta, loaded) = saved?;
        self.log.push(format!(
            "avatar: baked pack {pack_id} ({}x{}, {} idle loops, {} visemes, {:.2} MB in {} ms)",
            meta.width,
            meta.height,
            meta.idle_loops,
            meta.viseme_count,
            meta.size_bytes as f64 / (1024.0 * 1024.0),
            meta.bake_ms
        ));
        Ok((meta, loaded))
    }

    /// Compile (or return cached) ultra-compact `OAIYAVM1` (~220 KB) continuous articulatory
    /// micro-model for `pack_id` using the co-packaged `oaiy-avatar-worker --compile-micro-model`
    /// binary on pure CPU (0% GPU, < 0.5 s).
    pub fn ensure_micro_model(&self, pack_id: &str) -> Result<(Vec<u8>, Option<Json>), (u16, String)> {
        if !avatar_pack::valid_pack_id(pack_id) {
            return Err((400, format!("invalid avatar pack id {pack_id:?}")));
        }
        let dir = self.env.packs_dir().join(pack_id);
        let in_bin = dir.join("frames.bin");
        if !in_bin.is_file() {
            return Err((404, format!("avatar pack {pack_id:?} not found")));
        }
        let out_avm = dir.join("micro_model.avm");
        let report_path = dir.join("micro_model.json");
        if out_avm.is_file() {
            if let Ok(bytes) = std::fs::read(&out_avm) {
                let flags = if bytes.len() >= 24 {
                    u32::from_le_bytes(bytes[20..24].try_into().unwrap_or([0; 4]))
                } else {
                    0
                };
                // Recompile legacy micro-models automatically to RGB444 + Optical-Flow (`(flags & 6) == 6`).
                if bytes.len() >= 48 && &bytes[..8] == b"OAIYAVM1" && (flags & 6) == 6 {
                    let rep = std::fs::read(&report_path)
                        .ok()
                        .and_then(|b| Json::parse(&b).ok());
                    return Ok((bytes, rep));
                }
            }
        }
        let worker_bin = self.env.worker_bin();
        let mut cmd = oaiy_host_env::command(&worker_bin);
        cmd.arg("--compile-micro-model")
            .arg(&in_bin)
            .arg(&out_avm)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let out = cmd.output().map_err(|e| {
            (
                500,
                format!("could not run {} --compile-micro-model: {e}", worker_bin.display()),
            )
        })?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err((
                500,
                if err_txt.is_empty() {
                    "micro-model compilation failed".into()
                } else {
                    err_txt
                },
            ));
        }
        let report = Json::parse(&out.stdout).ok();
        if let Some(ref rep) = report {
            let _ = std::fs::write(&report_path, rep.to_json());
        }
        let bytes = std::fs::read(&out_avm)
            .map_err(|e| (500, format!("could not read compiled micro_model.avm: {e}")))?;
        self.log.push(format!(
            "avatar: compiled OAIYAVM1 micro-model for {pack_id} ({:.1} KB, 0% GPU)",
            bytes.len() as f64 / 1024.0
        ));
        Ok((bytes, report))
    }

    /// Import an uploaded `.avpack` (`OAIYAVP4`) binary into the Studio pack library so the user
    /// can launch, reuse, or generate website embed bundles for it right away.
    pub fn import_pack(&self, body: &Json, base_url: &str) -> Result<Json, (u16, String)> {
        let raw_b64 = body
            .get("data_b64")
            .or_else(|| body.get("bundle_b64"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (400, "data_b64 (base64-encoded .avpack) is required".into()))?;
        let clean_b64 = raw_b64.split_once(";base64,").map_or(raw_b64, |(_, r)| r);
        let bytes = base64_decode(clean_b64).map_err(|e| (400, format!("invalid base64 pack: {e}")))?;
        if bytes.len() > 64 * 1024 * 1024 {
            return Err((400, "avatar pack exceeds 64 MB import limit".into()));
        }
        let thumb_bytes = body
            .get("thumbnail_b64")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|s| base64_decode(s.split_once(";base64,").map_or(s, |(_, r)| r)).ok());

        let pack_id = random_id("pack_");
        let name = body
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Imported Avatar Pack")
            .to_string();
        let meta = avatar_pack::import_avp4_pack(
            &self.env.packs_dir(),
            &pack_id,
            &name,
            &bytes,
            thumb_bytes.as_deref(),
            now(),
        )
        .map_err(|e| (400, e))?;
        let _ = self.ensure_micro_model(&pack_id);
        Ok(meta.to_api_json(base_url))
    }

    /// Build a 100% self-contained static website embed `.zip` for `pack_id` powered by
    /// `tts.computer` (`tts.wasm` + selected voice overlay) + `<oaiy-avatar>` Web Component.
    /// Zero server, zero GPU, zero CORS issues — extract onto any static host or CDN!
    pub fn build_embed_bundle_zip(
        &self,
        pack_id: &str,
        format: &str,
        voice_mode: &str,
        gender: &str,
        bg: &str,
        greeting: &str,
    ) -> Result<(String, Vec<u8>), (u16, String)> {
        let meta = avatar_pack::load_pack_meta(&self.env.packs_dir(), pack_id).map_err(|e| {
            let code = if e.contains("not found") { 404 } else { 400 };
            (code, e)
        })?;
        let fmt = match format.to_ascii_lowercase().as_str() {
            "avm" | "micro" | "micro-model" => "avm",
            "both" => "both",
            _ => "avpack",
        };
        let vmode = match voice_mode.to_ascii_lowercase().as_str() {
            "polish" | "ttso" => "polish",
            "dsp" | "formant" => "dsp",
            _ => "neural",
        };
        let vgender = if gender.eq_ignore_ascii_case("male") {
            "male"
        } else {
            "female"
        };
        let clean_bg = if bg.trim().is_empty() {
            if meta.transparent { "transparent" } else { "original" }
        } else {
            bg.trim()
        };
        let clean_greeting = if greeting.trim().is_empty() {
            "Hi! Welcome to our website. Click speak or call avatar.speak() anytime! [laugh]"
        } else {
            greeting.trim()
        };

        let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
        let ui_dir = self.env.plugin_dir.join("ui");

        // 1. Avatar binary asset(s)
        let primary_attr = if fmt == "avm" {
            let (avm_bytes, _) = self.ensure_micro_model(pack_id)?;
            entries.push(("avatar.avm".into(), avm_bytes));
            r#"micro-model="./avatar.avm""#.to_string()
        } else if fmt == "both" {
            let pack_bytes = self
                .read_pack_asset(pack_id, "frames.bin")
                .ok_or_else(|| (404, format!("no frames.bin for pack {pack_id}")))?;
            entries.push(("avatar.avpack".into(), pack_bytes));
            if let Ok((avm_bytes, _)) = self.ensure_micro_model(pack_id) {
                entries.push(("avatar.avm".into(), avm_bytes));
            }
            r#"pack="./avatar.avpack""#.to_string()
        } else {
            let pack_bytes = self
                .read_pack_asset(pack_id, "frames.bin")
                .ok_or_else(|| (404, format!("no frames.bin for pack {pack_id}")))?;
            entries.push(("avatar.avpack".into(), pack_bytes));
            r#"pack="./avatar.avpack""#.to_string()
        };

        // 2. Embed SDK + players + tts.computer WASM & selected voice overlay
        let js_files: &[(&str, &str)] = &[
            ("embed/oaiy-avatar-embed.js", "oaiy-avatar-embed.js"),
            ("pack-player.js", "pack-player.js"),
            ("speech-motion.js", "speech-motion.js"),
            ("speech-blink.js", "speech-blink.js"),
            ("avatar-micro-player.js", "avatar-micro-player.js"),
            ("tts-engine.js", "tts-engine.js"),
            ("tts/LICENSE", "tts/LICENSE"),
            ("tts/tts.js", "tts/tts.js"),
            ("tts/tts.wasm", "tts/tts.wasm"),
        ];
        for &(src_rel, dst_rel) in js_files {
            let p = ui_dir.join(src_rel);
            let mut bytes = std::fs::read(&p).map_err(|e| {
                (500, format!("embed asset {src_rel} missing in plugin bundle: {e}"))
            })?;
            // Rewrite relative imports inside oaiy-avatar-embed.js from `../` to `./` for flat static bundle!
            if src_rel == "embed/oaiy-avatar-embed.js" {
                if let Ok(text) = String::from_utf8(bytes.clone()) {
                    let flat = text
                        .replace("\"../pack-player.js\"", "\"./pack-player.js\"")
                        .replace("\"../avatar-micro-player.js\"", "\"./avatar-micro-player.js\"")
                        .replace("\"../tts-engine.js\"", "\"./tts-engine.js\"");
                    bytes = flat.into_bytes();
                }
            }
            entries.push((dst_rel.into(), bytes));
        }

        // A successful export must be able to speak on a static host without calling OAIY.
        let overlays: &[&str] = match vmode {
            "neural" => &["tts/overlays/neural.ttsn"],
            "polish" => &["tts/overlays/female.ttso", "tts/overlays/male.ttso"],
            _ => &[],
        };
        for &name in overlays {
            let bytes = std::fs::read(ui_dir.join(name))
                .map_err(|e| (500, format!("missing TTS.computer asset {name}: {e}")))?;
            entries.push((name.into(), bytes));
        }

        let esc = |s: &str| {
            s.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
        };

        let demo_html = format!(
            r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{name} · Embedded OAIY Talking Avatar</title>
  <script type="module" src="./oaiy-avatar-embed.js"></script>
  <style>
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
      background: radial-gradient(circle at 25% 20%, #1e293b, #090d16 70%);
      color: #f1f5f9; font-family: system-ui, -apple-system, sans-serif;
    }}
    .card {{
      width: min(560px, 100%); background: rgba(15, 23, 42, 0.78);
      border: 1px solid #26334a; border-radius: 16px; padding: 18px;
      display: flex; flex-direction: column; gap: 14px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5);
    }}
    h1 {{ margin: 0; font-size: 18px; }}
    p {{ margin: 0; font-size: 13px; color: #94a3b8; }}
    oaiy-avatar {{ width: 100%; aspect-ratio: {w} / {h}; border-radius: 12px; display: block; }}
    .row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    input {{
      flex: 1; min-width: 180px; background: #162033; color: #f8fafc;
      border: 1px solid #334155; border-radius: 8px; padding: 9px 12px; font: inherit;
    }}
    button {{
      background: #0ea5e9; color: #04131e; border: 0; border-radius: 8px;
      padding: 9px 14px; font: 700 13px/1 inherit; cursor: pointer;
    }}
    button.ghost {{ background: transparent; color: #cbd5e1; border: 1px solid #334155; }}
  </style>
</head>
<body>
  <div class="card">
    <div>
      <h1>{name}</h1>
      <p>100% client-CPU talking avatar powered by OAIY Avatar + tts.computer (0% server GPU, zero backend).</p>
    </div>

    <oaiy-avatar
      id="avatar"
      {primary_attr}
      tts-base="./tts"
      background="{bg}"
      voice-gender="{gender}"
      voice-mode="{vmode}"
      greeting="{greeting}"
      controls="false">
    </oaiy-avatar>

    <div class="row">
      <input id="line" value="{greeting}">
      <button id="say-btn" type="button">Speak</button>
      <button id="stop-btn" class="ghost" type="button">Stop</button>
    </div>
  </div>
  <script type="module">
    const av = document.getElementById("avatar");
    const inp = document.getElementById("line");
    document.getElementById("say-btn").addEventListener("click", () => av.speak(inp.value));
    document.getElementById("stop-btn").addEventListener("click", () => av.stop());
    inp.addEventListener("keydown", (e) => {{ if (e.key === "Enter") av.speak(inp.value); }});
  </script>
</body>
</html>
"#,
            name = esc(&meta.name),
            w = meta.width,
            h = meta.height,
            primary_attr = primary_attr,
            bg = esc(clean_bg),
            gender = esc(vgender),
            vmode = esc(vmode),
            greeting = esc(clean_greeting),
        );
        entries.push(("index.html".into(), demo_html.into_bytes()));

        let readme = format!(
            "OAIY Static Talking Avatar Website Bundle\n\
             =========================================\n\
             Avatar: {name} ({w}x{h})\n\
             Asset format: {fmt}\n\
             Voice: tts.computer ({vmode}, {vgender})\n\n\
             Quick Test Locally:\n\
               npx serve .\n\
               (or: python -m http.server 8000)\n\
             Then open http://localhost:3000 (or :8000) in your browser!\n\n\
             Deploy Anywhere (0% GPU, zero backend required):\n\
               Upload this entire folder to Cloudflare Pages, Netlify, Vercel, GitHub Pages,\n\
               or your own web server, and drop <oaiy-avatar> onto any page:\n\n\
               <script type=\"module\" src=\"/avatar/oaiy-avatar-embed.js\"></script>\n\
               <oaiy-avatar {primary_attr} tts-base=\"/avatar/tts\" background=\"{bg}\" voice-gender=\"{vgender}\" voice-mode=\"{vmode}\"></oaiy-avatar>\n\n\
             JavaScript API:\n\
               const el = document.querySelector('oaiy-avatar');\n\
               await el.speak('Hello from my website! [laugh]');\n\
               el.setBackground('transparent'); // or 'midnight-glow', '#112233', 'url(...)'\n\
               el.stop();\n",
            name = meta.name,
            w = meta.width,
            h = meta.height,
            fmt = fmt,
            vmode = vmode,
            vgender = vgender,
            primary_attr = primary_attr,
            bg = clean_bg,
        );
        entries.push(("README.txt".into(), readme.into_bytes()));

        let slug: String = meta
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
            .collect::<String>()
            .trim_matches('-')
            .chars()
            .take(36)
            .collect();
        let filename = format!(
            "{}-avatar-embed.zip",
            if slug.is_empty() { pack_id } else { slug.as_str() }
        );
        let zip_bytes = crate::api::build_stored_zip_owned(&entries);
        Ok((filename, zip_bytes))
    }

    pub fn list_packs(&self, base_url: &str) -> Json {
        let dir = self.env.packs_dir();
        let data = avatar_pack::list_packs(&dir, base_url);
        Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))])
    }

    pub fn delete_pack(&self, id: &str) -> Result<Json, (u16, String)> {
        let dir = self.env.packs_dir();
        avatar_pack::delete_pack(&dir, id).map_err(|e| {
            let code = if e.contains("not found") { 404 } else { 400 };
            (code, e)
        })?;
        Ok(Json::obj([
            ("id", Json::str(id)),
            ("object", Json::str("avatar.pack.deleted")),
            ("deleted", Json::Bool(true)),
        ]))
    }

    pub fn read_pack_asset(&self, id: &str, filename: &str) -> Option<Vec<u8>> {
        let dir = self.env.packs_dir();
        avatar_pack::read_pack_asset(&dir, id, filename)
    }

    /// Start a new live streaming Avatar session in one of 3 render modes:
    /// - `smart_idle` *(default)*: Pre-renders seamless ambient idle loops, runs at 0% GPU
    ///   while silent, wakes GPU only for speaking chunks, then drops right back to 0% GPU.
    /// - `avatar_pack`: Instant Zero-GPU launch from a saved `pack_id` (or one-time bake from `portrait`),
    ///   streaming both idle and audio-driven speaking at **0% GPU** forever.
    /// - `live`: Continuous live GPU streaming (supports continuous live direction steering).
    pub fn start_session(
        self: &Arc<Self>,
        body: &Json,
        base_url: &str,
        allow_local: bool,
    ) -> Result<Json, (u16, String)> {
        if self.closed.load(Ordering::SeqCst) {
            return Err((503, "avatar plugin is shutting down".into()));
        }
        let host_cfg = self.env.read_host_config();
        let plugin_cfg = self.env.read_plugin_config();
        let cfg_mode = plugin_cfg
            .as_ref()
            .and_then(|c| c.get("render_mode"))
            .or_else(|| {
                host_cfg
                    .as_ref()
                    .and_then(|c| c.get("media").and_then(|m| m.get("avatar")).and_then(|a| a.get("render_mode")))
            })
            .and_then(Json::as_str)
            .and_then(RenderMode::parse)
            .unwrap_or(RenderMode::SmartIdle);

        let pack_id_req = body
            .get("pack_id")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        let render_mode = match body.get("render_mode").and_then(Json::as_str) {
            Some(s) if !s.trim().is_empty() => RenderMode::parse(s).ok_or_else(|| {
                (400, format!("unknown render_mode {s:?}; expected smart_idle, avatar_pack, or live"))
            })?,
            _ if pack_id_req.is_some() => RenderMode::AvatarPack,
            _ => cfg_mode,
        };

        // ---- Mode 2: Zero-GPU Avatar Pack (instant launch from saved pack OR bake-and-start) ----
        if render_mode == RenderMode::AvatarPack {
            let idle_secs = plugin_cfg
                .as_ref()
                .and_then(|c| c.get("idle_timeout_secs").and_then(Json::as_i64))
                .or_else(|| {
                    host_cfg
                        .as_ref()
                        .and_then(|c| c.get("media").and_then(|m| m.get("avatar")).map(|a| int_or(a, "idle_timeout_secs", 300)))
                })
                .unwrap_or(300)
                .clamp(10, 86_400) as u64;

            let unload_gpu = body.get("unload_gpu").and_then(Json::as_bool).unwrap_or(true);
            let (loaded_pack, used_pack_id, bake_ms) = if let Some(pid) = pack_id_req {
                let dir = self.env.packs_dir();
                let pack = avatar_pack::load_pack(&dir, &pid).map_err(|e| {
                    let code = if e.contains("not found") { 404 } else { 400 };
                    (code, e)
                })?;
                (pack, Some(pid), 0i64)
            } else {
                let save_pack = body.get("save_pack").and_then(Json::as_bool).unwrap_or(true);
                let resolved = detect::resolve_avatar_model(&self.env, body).map_err(|e| (400, e))?;
                let (meta, pack) = self.bake_pack_internal(&resolved, body, allow_local, save_pack, &Arc::default(), None)?;
                let pid = if save_pack { Some(meta.id.clone()) } else { None };
                let bms = meta.bake_ms as i64;
                (pack, pid, bms)
            };

            // End any previous active session cleanly before launching the Zero-GPU session.
            let prev = {
                let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                g.session.take()
            };
            let ended_gpu = self.end_replaced(prev);
            if unload_gpu {
                // The session that was just told to stop may be in the middle of a step. A bake or a clip is not
                // this session's to wait for: playing a pack needs no GPU.
                let wait = if ended_gpu { Duration::from_secs(10) } else { Duration::ZERO };
                let _ = self.unload_gpu_worker(wait);
            }

            let id = random_id("avt_");
            let w = loaded_pack.meta.width;
            let h = loaded_pack.meta.height;
            let fps = loaded_pack.meta.fps;
            let n_idle = loaded_pack.idle_loops.len();
            let head_jpeg = loaded_pack.head_jpeg.clone();
            let pack_arc = Arc::new(loaded_pack);

            let live = Arc::new(Mutex::new(LiveSession {
                meta: SessionMeta {
                    id: id.clone(),
                    model: pack_arc.meta.model.clone(),
                    generator: pack_arc.meta.generator,
                    width: w,
                    height: h,
                    fps,
                    refined: false,
                    prompt: pack_arc.meta.prompt.clone(),
                    render_mode: RenderMode::AvatarPack,
                    pack_id: used_pack_id.clone(),
                },
                jpeg_quality: 90,
                created_at: now(),
                last_activity: Instant::now(),
                idle_timeout: Duration::from_secs(idle_secs),
                status: "running".into(),
                error: None,
                references_count: 0,
                latest_jpeg: head_jpeg,
                chunks_generated: 0,
                speaking: false,
                gpu_active: false,
                render_source: "avatar_pack",
                has_gpu_session: false,
                pack: Some(Arc::clone(&pack_arc)),
                pack_driver: PackPlaybackDriver::default(),
                idle_loops: Vec::new(),
                idle_loops_target: n_idle,
                idle_player: CachedIdlePlayer::default(),
                needs_settle_chunk: false,
                tts_in_flight: 0,
                last_timings: Json::obj([("bake_ms", Json::Int(bake_ms)), ("total_ms", Json::Int(0))]),
                audio_queue: VecDeque::new(),
                pending_prompt: None,
                pending_refs: None,
                speech_gen: 0,
                interrupt_requested: false,
                stop_requested: false,
                subscribers: Vec::new(),
            }));

            let json_out = live.lock().unwrap_or_else(|p| p.into_inner()).to_json(base_url);
            let meanwhile = self.inner.lock().unwrap_or_else(|p| p.into_inner()).session.replace(Arc::clone(&live));
            self.end_replaced(meanwhile);
            self.log.push(format!(
                "avatar: Zero-GPU pack session {id} started ({w}x{h}@{fps}fps, pack={:?}, 0% GPU)",
                used_pack_id
            ));

            let mgr = Arc::clone(self);
            let sess_ref = Arc::clone(&live);
            let _ = thread::Builder::new()
                .name(format!("avatar-pump-{id}"))
                .spawn(move || mgr.pump_loop(sess_ref));

            return Ok(json_out);
        }

        // ---- Mode 1 (`smart_idle`) & Mode 3 (`live`): GPU-backed session ----
        let resolved = detect::resolve_avatar_model(&self.env, body).map_err(|e| (400, e))?;

        let portrait = body
            .get("portrait")
            .or_else(|| body.get("image"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (400, "portrait (image data URL or path) is required".into()))?;
        let portrait = media_ref(portrait, allow_local, "portrait").map_err(|e| (400, e))?;

        let prompt = body
            .get("prompt")
            .and_then(Json::as_str)
            .unwrap_or("The person looks naturally into the camera, talking calmly and conversationally with subtle realistic lip movements, gentle blinking, and minimal relaxed head motion. Keep the camera completely stationary and the background completely static and unchanged.")
            .to_string();

        let (width, height) = parse_size_or_default(body, resolved.width, resolved.height).map_err(|e| (400, e))?;
        let seed = body.get("seed").and_then(Json::as_i64).unwrap_or(42);
        let req_steps = resolved.steps;
        let jpeg_quality = body
            .get("jpeg_quality")
            .and_then(Json::as_i64)
            .map(|v| v.clamp(10, 100) as u8)
            .unwrap_or(resolved.jpeg_quality);
        let idle_loops_target = if render_mode == RenderMode::SmartIdle {
            body.get("idle_loops").and_then(Json::as_i64).unwrap_or(6).clamp(1, 6) as usize
        } else {
            0
        };

        let references = body.get("references").or_else(|| body.get("images")).and_then(Json::as_array).unwrap_or(&[]);
        let references = reference_refs(references.iter().filter_map(Json::as_str), allow_local).map_err(|e| (400, e))?;

        // End any previous active session cleanly before starting the new one.
        let prev = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.starting += 1;
            g.session.take()
        };
        self.end_replaced(prev);

        let mut start_fields: Vec<(String, Json)> = vec![
            ("op".into(), Json::str("start_session")),
            ("portrait".into(), Json::str(&portrait)),
            ("prompt".into(), Json::str(&prompt)),
            ("width".into(), Json::Int(width as i64)),
            ("height".into(), Json::Int(height as i64)),
            ("seed".into(), Json::Int(seed)),
            ("use_refiner".into(), Json::Bool(resolved.use_refiner)),
            ("jpeg_quality".into(), Json::Int(jpeg_quality as i64)),
            ("references".into(), Json::Arr(references.iter().map(Json::str).collect())),
        ];
        if let Some(st) = req_steps {
            start_fields.push(("steps".into(), Json::Int(st as i64)));
        }
        let start_cmd = Json::Obj(start_fields);
        let start_reply = match self.run_on_worker(&resolved, WorkerTask::Session, |w| w.call(&start_cmd)) {
            Ok(reply) => reply,
            Err(e) => {
                self.inner.lock().unwrap_or_else(|p| p.into_inner()).starting -= 1;
                return Err(e);
            }
        };

        let out_w = int_or(&start_reply, "width", width as i64).max(16) as usize;
        let out_h = int_or(&start_reply, "height", height as i64).max(16) as usize;
        let fps = int_or(&start_reply, "fps", resolved.fps as i64).max(1) as usize;
        let refined = bool_or(&start_reply, "refined", false);
        let head_jpeg = base64_decode(str_or(&start_reply, "head_jpeg", "")).unwrap_or_default();
        let prefill_ms = int_or(&start_reply, "prefill_ms", 0);

        let id = random_id("avt_");
        let live = Arc::new(Mutex::new(LiveSession {
            meta: SessionMeta {
                id: id.clone(),
                model: resolved.name.clone(),
                generator: Some(resolved.generator),
                width: out_w,
                height: out_h,
                fps,
                refined,
                prompt,
                render_mode,
                pack_id: None,
            },
            jpeg_quality,
            created_at: now(),
            last_activity: Instant::now(),
            idle_timeout: resolved.idle_timeout,
            status: "running".into(),
            error: None,
            references_count: references.len(),
            latest_jpeg: head_jpeg,
            chunks_generated: 0,
            speaking: false,
            gpu_active: true,
            render_source: "gpu",
            has_gpu_session: true,
            pack: None,
            pack_driver: PackPlaybackDriver::default(),
            idle_loops: Vec::new(),
            idle_loops_target,
            idle_player: CachedIdlePlayer::default(),
            needs_settle_chunk: false,
            tts_in_flight: 0,
            last_timings: Json::obj([("prefill_ms", Json::Int(prefill_ms))]),
            audio_queue: VecDeque::new(),
            pending_prompt: None,
            pending_refs: None,
            speech_gen: 0,
            interrupt_requested: false,
            stop_requested: false,
            subscribers: Vec::new(),
        }));

        let json_out = live.lock().unwrap_or_else(|p| p.into_inner()).to_json(base_url);
        let meanwhile = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.starting -= 1;
            g.session.replace(Arc::clone(&live))
        };
        // (one started while this one loaded: nobody could end it any more)
        self.end_replaced(meanwhile);
        self.log.push(format!(
            "avatar: session {id} started ({out_w}x{out_h}@{fps}fps, mode={}, refined={refined}, prefill={prefill_ms}ms)",
            render_mode.as_str()
        ));

        // Spawn dedicated background pump thread for this session.
        let mgr = Arc::clone(self);
        let sess_ref = Arc::clone(&live);
        let _ = thread::Builder::new()
            .name(format!("avatar-pump-{id}"))
            .spawn(move || mgr.pump_loop(sess_ref));

        Ok(json_out)
    }

    /// End `prev`, whose place another session takes. Whether it was a live one on the GPU.
    fn end_replaced(&self, prev: Option<Arc<Mutex<LiveSession>>>) -> bool {
        let Some(prev) = prev else { return false };
        let on_gpu = {
            let mut pg = prev.lock().unwrap_or_else(|p| p.into_inner());
            pg.stop_requested = true;
            pg.status = "ended".into();
            pg.broadcast(StreamEvent::Ended("replaced by new session".into()));
            pg.has_gpu_session
        };
        self.wake.notify_all();
        on_gpu
    }

    /// Switch an active session's `render_mode` live (e.g. toggle `smart_idle` <-> `live` without
    /// restarting the stream).
    pub fn set_mode(&self, id: &str, mode: RenderMode) -> Result<Json, (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        let (gpu_active, pack_id) = {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            if sg.stop_requested {
                return Err((409, "avatar session has ended".into()));
            }
            match mode {
                RenderMode::AvatarPack if sg.pack.is_none() => {
                    return Err((
                        400,
                        "this session does not have a baked Avatar Pack; start a session in avatar_pack mode or bake a pack first".into(),
                    ));
                }
                RenderMode::SmartIdle | RenderMode::Live if !sg.has_gpu_session => {
                    return Err((
                        400,
                        "this Zero-GPU pack session has no live GPU worker attached; start a new session in smart_idle or live mode".into(),
                    ));
                }
                _ => {}
            }
            sg.meta.render_mode = mode;
            if mode == RenderMode::SmartIdle && sg.idle_loops_target == 0 {
                sg.idle_loops_target = 6;
            }
            sg.gpu_active = match mode {
                RenderMode::AvatarPack => false,
                RenderMode::SmartIdle => sg.speaking || sg.idle_loops.len() < sg.idle_loops_target,
                RenderMode::Live => true,
            };
            sg.render_source = match mode {
                RenderMode::AvatarPack => "avatar_pack",
                RenderMode::SmartIdle if !sg.gpu_active => "cached_idle",
                _ => "gpu",
            };
            sg.last_activity = Instant::now();
            let ga = sg.gpu_active;
            let pid = sg.meta.pack_id.clone();
            sg.broadcast(StreamEvent::ModeChanged {
                render_mode: mode,
                gpu_active: ga,
                pack_id: pid.clone(),
            });
            (ga, pid)
        };
        self.wake.notify_all();
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("render_mode", Json::str(mode.as_str())),
            ("gpu_active", Json::Bool(gpu_active)),
            ("pack_id", pack_id.as_deref().map_or(Json::Null, Json::str)),
        ]))
    }

    fn pump_loop(self: Arc<Self>, session: Arc<Mutex<LiveSession>>) {
        let mut pack_speech_streak: usize = 0;
        let mut pack_next_speak_at: Option<Instant> = None;
        loop {
            if self.closed.load(Ordering::SeqCst) {
                break;
            }
            // Pull next work item or wait until a viewer connects / audio arrives.
            enum Work {
                Stop,
                Sleep { keep_speech_streak: bool },
                Interrupt { has_gpu: bool },
                SetPrompt { prompt: String, has_gpu: bool, reset_idle_cache: bool },
                SetRefs { refs: Vec<String>, has_gpu: bool, reset_idle_cache: bool },
                PackChunk { pcm: Option<Vec<u8>> },
                BakeIdleLoop { loop_idx: usize, jpeg_q: u8 },
                CachedIdleChunk,
                GpuStep { pcm: Option<Vec<u8>>, next_pcm: Option<Vec<u8>>, jpeg_q: u8, settle_after: bool },
            }
            let work = {
                let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                let mode = sg.meta.render_mode;
                if sg.stop_requested {
                    Work::Stop
                } else if sg.subscribers.is_empty()
                    && sg.audio_queue.is_empty()
                    && sg.last_activity.elapsed() >= sg.idle_timeout
                {
                    sg.stop_requested = true;
                    sg.status = "ended".into();
                    sg.broadcast(StreamEvent::Ended("session idle timeout".into()));
                    Work::Stop
                } else if sg.interrupt_requested {
                    sg.interrupt_requested = false;
                    sg.audio_queue.clear();
                    sg.speaking = false;
                    sg.needs_settle_chunk = false;
                    sg.last_activity = Instant::now();
                    if mode == RenderMode::AvatarPack {
                        sg.pack_driver.reset();
                    }
                    Work::Interrupt { has_gpu: sg.has_gpu_session }
                } else if let Some(p) = sg.pending_prompt.take() {
                    sg.meta.prompt = p.clone();
                    sg.last_activity = Instant::now();
                    Work::SetPrompt {
                        prompt: p,
                        has_gpu: sg.has_gpu_session,
                        reset_idle_cache: mode == RenderMode::SmartIdle,
                    }
                } else if let Some(r) = sg.pending_refs.take() {
                    sg.references_count = r.len();
                    sg.last_activity = Instant::now();
                    Work::SetRefs {
                        refs: r,
                        has_gpu: sg.has_gpu_session,
                        reset_idle_cache: mode == RenderMode::SmartIdle,
                    }
                } else if mode == RenderMode::AvatarPack {
                    sg.gpu_active = false;
                    sg.render_source = "avatar_pack";
                    if let Some(pcm) = sg.audio_queue.pop_front() {
                        sg.speaking = true;
                        sg.last_activity = Instant::now();
                        Work::PackChunk { pcm: Some(pcm) }
                    } else if pack_speech_streak > 0 && sg.tts_in_flight > 0 {
                        // Wait briefly for the next streaming TTS chunk without injecting a
                        // spurious mid-utterance idle chunk or resetting the speech pacer!
                        Work::Sleep { keep_speech_streak: true }
                    } else if !sg.subscribers.is_empty() {
                        sg.speaking = false;
                        sg.last_activity = Instant::now();
                        Work::PackChunk { pcm: None }
                    } else {
                        sg.speaking = false;
                        Work::Sleep { keep_speech_streak: false }
                    }
                } else if let Some(pcm) = sg.audio_queue.pop_front() {
                    let next_pcm = sg.audio_queue.front().cloned();
                    sg.speaking = true;
                    sg.gpu_active = true;
                    sg.render_source = "gpu";
                    if mode == RenderMode::SmartIdle {
                        sg.needs_settle_chunk = true;
                    }
                    sg.last_activity = Instant::now();
                    Work::GpuStep {
                        pcm: Some(pcm),
                        next_pcm,
                        jpeg_q: sg.jpeg_quality,
                        settle_after: false,
                    }
                } else if mode == RenderMode::SmartIdle && sg.needs_settle_chunk && sg.tts_in_flight == 0 {
                    sg.needs_settle_chunk = false;
                    sg.speaking = false;
                    sg.gpu_active = true;
                    sg.render_source = "gpu";
                    sg.last_activity = Instant::now();
                    Work::GpuStep {
                        pcm: None,
                        next_pcm: None,
                        jpeg_q: sg.jpeg_quality,
                        settle_after: true,
                    }
                } else if mode == RenderMode::SmartIdle
                    && sg.has_gpu_session
                    && sg.idle_loops.len() < sg.idle_loops_target
                {
                    sg.speaking = false;
                    sg.gpu_active = true;
                    sg.render_source = "gpu";
                    sg.last_activity = Instant::now();
                    Work::BakeIdleLoop {
                        loop_idx: sg.idle_loops.len(),
                        jpeg_q: sg.jpeg_quality,
                    }
                } else if mode == RenderMode::SmartIdle && !sg.idle_loops.is_empty() {
                    sg.speaking = false;
                    sg.gpu_active = false;
                    sg.render_source = "cached_idle";
                    if !sg.subscribers.is_empty() {
                        sg.last_activity = Instant::now();
                        Work::CachedIdleChunk
                    } else {
                        Work::Sleep { keep_speech_streak: false }
                    }
                } else if !sg.subscribers.is_empty() {
                    sg.speaking = false;
                    sg.gpu_active = true;
                    sg.render_source = "gpu";
                    sg.last_activity = Instant::now();
                    Work::GpuStep {
                        pcm: None,
                        next_pcm: None,
                        jpeg_q: sg.jpeg_quality,
                        settle_after: false,
                    }
                } else {
                    sg.speaking = false;
                    if mode == RenderMode::SmartIdle && !sg.idle_loops.is_empty() {
                        sg.gpu_active = false;
                        sg.render_source = "cached_idle";
                    }
                    Work::Sleep { keep_speech_streak: false }
                }
            };

            match work {
                Work::Stop => break,
                Work::Sleep { keep_speech_streak } => {
                    if !keep_speech_streak {
                        pack_speech_streak = 0;
                        pack_next_speak_at = None;
                    }
                    let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                    let _ = self.wake.wait_timeout(g, Duration::from_millis(40));
                    continue;
                }
                Work::Interrupt { has_gpu } => {
                    pack_speech_streak = 0;
                    pack_next_speak_at = None;
                    if has_gpu {
                        let _ = self.call_worker(&Json::obj([("op", Json::str("interrupt"))]));
                        let _ = self.call_worker(&Json::obj([("op", Json::str("reset_to_anchor"))]));
                    }
                    let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                    if sg.meta.render_mode == RenderMode::SmartIdle && !sg.idle_loops.is_empty() {
                        sg.idle_player.reset();
                        sg.gpu_active = false;
                        sg.render_source = "cached_idle";
                    }
                }
                Work::SetPrompt { prompt, has_gpu, reset_idle_cache } => {
                    if !has_gpu {
                        let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                        sg.broadcast(StreamEvent::PromptChanged(prompt));
                        continue;
                    }
                    match self.call_worker(&Json::obj([
                        ("op", Json::str("set_prompt")),
                        ("prompt", Json::str(&prompt)),
                    ])) {
                        Ok(_) => {
                            if reset_idle_cache {
                                let _ = self.call_worker(&Json::obj([("op", Json::str("reset_to_anchor"))]));
                            }
                            let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                            if reset_idle_cache {
                                sg.idle_loops.clear();
                                sg.idle_player.reset();
                            }
                            sg.broadcast(StreamEvent::PromptChanged(prompt));
                        }
                        Err(e) => self.log.push(format!("avatar: set_prompt error: {e}")),
                    }
                }
                Work::SetRefs { refs, has_gpu, reset_idle_cache } => {
                    if !has_gpu {
                        continue;
                    }
                    if let Err(e) = self.call_worker(&Json::obj([
                        ("op", Json::str("set_references")),
                        ("references", Json::Arr(refs.iter().map(Json::str).collect())),
                    ])) {
                        self.log.push(format!("avatar: set_references error: {e}"));
                    } else if reset_idle_cache {
                        let _ = self.call_worker(&Json::obj([("op", Json::str("reset_to_anchor"))]));
                        let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                        sg.idle_loops.clear();
                        sg.idle_player.reset();
                    }
                }
                Work::PackChunk { pcm } => {
                    let t0 = Instant::now();
                    let speaking = pcm.is_some();
                    let pcm_bytes = pcm.unwrap_or_else(|| vec![0u8; CHUNK_PCM_BYTES]);
                    let deadline_opt: Option<Instant> = {
                        let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                        let Some(pack) = sg.pack.clone() else {
                            continue;
                        };
                        let (frames_jpeg, viseme_timeline) = if speaking {
                            sg.pack_driver.next_speaking_chunk_with_timeline(&pack, &pcm_bytes)
                        } else {
                            (sg.pack_driver.next_idle_chunk(&pack), Vec::new())
                        };
                        if let Some(last) = frames_jpeg.last() {
                            if !pack.is_v4() || pack.meta.codec == "jpeg" {
                                sg.latest_jpeg = last.clone();
                            }
                        }
                        let chunk_index = sg.chunks_generated;
                        sg.chunks_generated += 1;
                        let total_ms = t0.elapsed().as_millis() as i64;
                        sg.last_timings = Json::obj([
                            ("backbone_ms", Json::Int(0)),
                            ("refiner_ms", Json::Int(0)),
                            ("vae_ms", Json::Int(0)),
                            ("total_ms", Json::Int(total_ms)),
                        ]);
                        let queue_remaining = sg
                            .audio_queue
                            .len()
                            .max(usize::from(sg.tts_in_flight > 0));
                        let (w, h, fps) = (sg.meta.width, sg.meta.height, sg.meta.fps);
                        let n_idle = pack.idle_loops.len();
                        sg.broadcast(StreamEvent::Chunk {
                            chunk_index,
                            width: w,
                            height: h,
                            fps,
                            frames_jpeg,
                            pcm_48k_stereo: pcm_bytes,
                            speaking,
                            queue_remaining,
                            backbone_ms: 0,
                            refiner_ms: 0,
                            vae_ms: 0,
                            total_ms,
                            render_mode: RenderMode::AvatarPack,
                            render_source: "avatar_pack",
                            gpu_active: false,
                            idle_loops_ready: n_idle,
                            idle_loops_target: n_idle,
                            viseme_timeline,
                        });
                        if sg.stop_requested || sg.interrupt_requested {
                            None
                        } else if speaking {
                            pack_speech_streak += 1;
                            // Burst the first 2 speech chunks immediately for instant < 5 ms audio start,
                            // then pace on a steady 475 ms monotonic clock so `/interrupt` stays instant!
                            if pack_speech_streak == 1 {
                                None
                            } else {
                                let base = pack_next_speak_at.unwrap_or(t0).max(t0);
                                let next = base + Duration::from_millis(475);
                                pack_next_speak_at = Some(next);
                                Some(next)
                            }
                        } else {
                            pack_speech_streak = 0;
                            pack_next_speak_at = None;
                            if sg.audio_queue.is_empty() {
                                Some(t0 + Duration::from_millis(490))
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(deadline) = deadline_opt {
                        loop {
                            let now_i = Instant::now();
                            if now_i >= deadline || self.closed.load(Ordering::SeqCst) {
                                break;
                            }
                            let should_wake_early = {
                                let sg = session.lock().unwrap_or_else(|p| p.into_inner());
                                sg.stop_requested
                                    || sg.interrupt_requested
                                    || (!speaking && !sg.audio_queue.is_empty())
                                    || sg.meta.render_mode != RenderMode::AvatarPack
                            };
                            if should_wake_early {
                                break;
                            }
                            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                            let _ = self.wake.wait_timeout(g, deadline - now_i);
                        }
                    }
                }
                Work::BakeIdleLoop { loop_idx, jpeg_q } => {
                    let cmd = Json::obj([
                        ("op", Json::str("bake_idle_loop")),
                        ("loop_idx", Json::Int(loop_idx as i64)),
                        ("chunks", Json::Int(4)),
                        ("seed_offset", Json::Int((loop_idx as i64) * 131 + 17)),
                        ("blend_tail_frames", Json::Int(12)),
                        ("jpeg_quality", Json::Int(jpeg_q as i64)),
                    ]);
                    match self.call_worker(&cmd) {
                        Ok(reply) => {
                            let bake_ms = int_or(&reply, "bake_ms", 0);
                            let loop_frames: Vec<Vec<u8>> = reply
                                .get("frames_jpeg")
                                .and_then(Json::as_array)
                                .unwrap_or(&[])
                                .iter()
                                .filter_map(|v| v.as_str().and_then(|s| base64_decode(s).ok()))
                                .collect();
                            if !loop_frames.is_empty() {
                                let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                                let first_chunk: Vec<Vec<u8>> = loop_frames.iter().take(12).cloned().collect();
                                sg.idle_loops.push(loop_frames);
                                let ready = sg.idle_loops.len();
                                let target = sg.idle_loops_target;
                                let finished_baking = ready >= target;
                                if finished_baking {
                                    sg.gpu_active = false;
                                    sg.render_source = "cached_idle";
                                    self.log.push(format!(
                                        "avatar: session {} cached {ready} seamless idle loops — GPU now idle (0%)",
                                        sg.meta.id
                                    ));
                                }
                                if !first_chunk.is_empty() {
                                    if let Some(last) = first_chunk.last() {
                                        sg.latest_jpeg = last.clone();
                                    }
                                    if !sg.subscribers.is_empty() {
                                        let chunk_index = sg.chunks_generated;
                                        sg.chunks_generated += 1;
                                        let (w, h, fps) = (sg.meta.width, sg.meta.height, sg.meta.fps);
                                        let ga = sg.gpu_active;
                                        let rs = sg.render_source;
                                        let rm = sg.meta.render_mode;
                                        sg.last_timings = Json::obj([
                                            ("backbone_ms", Json::Int(0)),
                                            ("refiner_ms", Json::Int(0)),
                                            ("vae_ms", Json::Int(0)),
                                            ("bake_loop_ms", Json::Int(bake_ms)),
                                            ("total_ms", Json::Int(0)),
                                        ]);
                                        sg.broadcast(StreamEvent::Chunk {
                                            chunk_index,
                                            width: w,
                                            height: h,
                                            fps,
                                            frames_jpeg: first_chunk,
                                            pcm_48k_stereo: vec![0u8; CHUNK_PCM_BYTES],
                                            speaking: false,
                                            queue_remaining: 0,
                                            backbone_ms: 0,
                                            refiner_ms: 0,
                                            vae_ms: 0,
                                            total_ms: 0,
                                            render_mode: rm,
                                            render_source: rs,
                                            gpu_active: ga,
                                            idle_loops_ready: ready,
                                            idle_loops_target: target,
                                            viseme_timeline: Vec::new(),
                                        });
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            self.log.push(format!("avatar: bake_idle_loop error: {e}"));
                            let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                            sg.status = "failed".into();
                            sg.error = Some(e.clone());
                            sg.stop_requested = true;
                            sg.broadcast(StreamEvent::Ended(format!("worker error: {e}")));
                            break;
                        }
                    }
                }
                Work::CachedIdleChunk => {
                    let t0 = Instant::now();
                    let should_pace = {
                        let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                        let s = &mut *sg;
                        let frames_jpeg = s.idle_player.next_chunk(&s.idle_loops);
                        if frames_jpeg.is_empty() {
                            false
                        } else {
                            if let Some(last) = frames_jpeg.last() {
                                sg.latest_jpeg = last.clone();
                            }
                            let chunk_index = sg.chunks_generated;
                            sg.chunks_generated += 1;
                            sg.last_timings = Json::obj([
                                ("backbone_ms", Json::Int(0)),
                                ("refiner_ms", Json::Int(0)),
                                ("vae_ms", Json::Int(0)),
                                ("total_ms", Json::Int(0)),
                            ]);
                            let (w, h, fps) = (sg.meta.width, sg.meta.height, sg.meta.fps);
                            let ready = sg.idle_loops.len();
                            let target = sg.idle_loops_target;
                            let rm = sg.meta.render_mode;
                            sg.broadcast(StreamEvent::Chunk {
                                chunk_index,
                                width: w,
                                height: h,
                                fps,
                                frames_jpeg,
                                pcm_48k_stereo: vec![0u8; CHUNK_PCM_BYTES],
                                speaking: false,
                                queue_remaining: 0,
                                backbone_ms: 0,
                                refiner_ms: 0,
                                vae_ms: 0,
                                total_ms: 0,
                                render_mode: rm,
                                render_source: "cached_idle",
                                gpu_active: false,
                                idle_loops_ready: ready,
                                idle_loops_target: target,
                                viseme_timeline: Vec::new(),
                            });
                            sg.audio_queue.is_empty()
                                && !sg.stop_requested
                                && !sg.interrupt_requested
                                && sg.pending_prompt.is_none()
                                && sg.pending_refs.is_none()
                                && sg.meta.render_mode == RenderMode::SmartIdle
                        }
                    };
                    if should_pace {
                        let deadline = t0 + Duration::from_millis(490);
                        loop {
                            let now_i = Instant::now();
                            if now_i >= deadline || self.closed.load(Ordering::SeqCst) {
                                break;
                            }
                            let should_wake_early = {
                                let sg = session.lock().unwrap_or_else(|p| p.into_inner());
                                !sg.audio_queue.is_empty()
                                    || sg.stop_requested
                                    || sg.interrupt_requested
                                    || sg.pending_prompt.is_some()
                                    || sg.pending_refs.is_some()
                                    || sg.meta.render_mode != RenderMode::SmartIdle
                            };
                            if should_wake_early {
                                break;
                            }
                            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                            let _ = self.wake.wait_timeout(g, deadline - now_i);
                        }
                    }
                }
                Work::GpuStep { pcm, next_pcm, jpeg_q, settle_after } => {
                    let step_t0 = Instant::now();
                    let speaking = pcm.is_some();
                    let cmd = if let Some(ref bytes) = pcm {
                        let mut fields = vec![
                            ("op".to_string(), Json::str("step")),
                            ("idle".into(), Json::Bool(false)),
                            ("pcm_i16_b64".into(), Json::str(base64_encode(bytes))),
                            ("sample_rate".into(), Json::Int(AVATAR_SAMPLE_RATE as i64)),
                            ("channels".into(), Json::Int(2)),
                            ("jpeg_quality".into(), Json::Int(jpeg_q as i64)),
                        ];
                        if let Some(ref next_bytes) = next_pcm {
                            fields.push(("next_pcm_i16_b64".into(), Json::str(base64_encode(next_bytes))));
                        }
                        Json::Obj(fields)
                    } else {
                        Json::obj([
                            ("op", Json::str("step")),
                            ("idle", Json::Bool(true)),
                            ("jpeg_quality", Json::Int(jpeg_q as i64)),
                        ])
                    };

                    match self.call_worker(&cmd) {
                        Ok(reply) => {
                            let width = int_or(&reply, "width", 480).max(16) as usize;
                            let height = int_or(&reply, "height", 288).max(16) as usize;
                            let fps = int_or(&reply, "fps", AVATAR_FPS as i64).max(1) as usize;
                            let bb_ms = int_or(&reply, "backbone_ms", 0);
                            let ref_ms = int_or(&reply, "refiner_ms", 0);
                            let vae_ms = int_or(&reply, "vae_ms", 0);
                            let total_ms = int_or(&reply, "total_ms", 0);

                            let frames_jpeg: Vec<Vec<u8>> = reply
                                .get("frames_jpeg")
                                .and_then(Json::as_array)
                                .unwrap_or(&[])
                                .iter()
                                .filter_map(|v| v.as_str().and_then(|s| base64_decode(s).ok()))
                                .collect();
                            let pcm_48k_stereo = base64_decode(str_or(&reply, "pcm_i16_48k_stereo_b64", ""))
                                .unwrap_or_else(|_| vec![0u8; CHUNK_PCM_BYTES]);

                            let idle_can_pace = {
                                let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                                if let Some(last) = frames_jpeg.last() {
                                    sg.latest_jpeg = last.clone();
                                }
                                let chunk_index = sg.chunks_generated;
                                sg.chunks_generated += 1;
                                sg.last_timings = Json::obj([
                                    ("backbone_ms", Json::Int(bb_ms)),
                                    ("refiner_ms", Json::Int(ref_ms)),
                                    ("vae_ms", Json::Int(vae_ms)),
                                    ("total_ms", Json::Int(total_ms)),
                                ]);
                                let queue_remaining = sg
                                    .audio_queue
                                    .len()
                                    .max(usize::from(sg.tts_in_flight > 0));
                                let rm = sg.meta.render_mode;
                                let ready = sg.idle_loops.len();
                                let target = sg.idle_loops_target;
                                sg.broadcast(StreamEvent::Chunk {
                                    chunk_index,
                                    width,
                                    height,
                                    fps,
                                    frames_jpeg,
                                    pcm_48k_stereo,
                                    speaking,
                                    queue_remaining,
                                    backbone_ms: bb_ms,
                                    refiner_ms: ref_ms,
                                    vae_ms,
                                    total_ms,
                                    render_mode: rm,
                                    render_source: "gpu",
                                    gpu_active: true,
                                    idle_loops_ready: ready,
                                    idle_loops_target: target,
                                    viseme_timeline: Vec::new(),
                                });
                                !speaking
                                    && !settle_after
                                    && sg.audio_queue.is_empty()
                                    && sg.tts_in_flight == 0
                                    && !sg.stop_requested
                                    && !sg.interrupt_requested
                                    && sg.pending_prompt.is_none()
                                    && sg.pending_refs.is_none()
                            };

                            if settle_after {
                                // Re-anchor Vidu-S3 back to `head_rgb` (~100 ms) so next speech wakes
                                // up drift-free, then immediately drop GPU back to 0% cached idle!
                                let _ = self.call_worker(&Json::obj([("op", Json::str("reset_to_anchor"))]));
                                let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                                sg.idle_player.reset();
                                if sg.meta.render_mode == RenderMode::SmartIdle
                                    && !sg.idle_loops.is_empty()
                                    && sg.audio_queue.is_empty()
                                {
                                    sg.gpu_active = false;
                                    sg.render_source = "cached_idle";
                                }
                            } else if idle_can_pace {
                                // Pace idle chunks to real-time (~0.5 s) so MJPEG/fMP4/SSE viewers
                                // never accumulate multi-second idle latency, while waking instantly
                                // the millisecond speech arrives (speaking chunks always run full speed).
                                let spent = step_t0.elapsed();
                                let target = Duration::from_millis(485);
                                if spent < target {
                                    let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                                    let _ = self.wake.wait_timeout(g, target - spent);
                                }
                            }
                        }
                        Err(e) => {
                            self.log.push(format!("avatar: step error: {e}"));
                            let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                            sg.status = "failed".into();
                            sg.error = Some(e.clone());
                            sg.stop_requested = true;
                            sg.broadcast(StreamEvent::Ended(format!("worker error: {e}")));
                            break;
                        }
                    }
                }
            }
        }
        // Clean up worker session state ONLY if this session is still the active one AND used GPU!
        // (If `start_session` already replaced `g.session` with a newer session, sending
        // `end_session` here would wipe the newer session's live state on the worker.)
        let used_gpu = session.lock().unwrap_or_else(|p| p.into_inner()).has_gpu_session;
        let _io_guard = self.worker_io.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if !g.session.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &session)) {
                return;
            }
            g.session = None;
        }
        if used_gpu {
            let _ = self.call_loaded_worker(&Json::obj([("op", Json::str("end_session"))]));
        }
    }

    fn call_worker(&self, cmd: &Json) -> Result<Json, String> {
        let _io_guard = self.worker_io.lock().unwrap_or_else(|p| p.into_inner());
        self.call_loaded_worker(cmd)
    }

    /// Run one command of a live session on the worker that is loaded. Call with `worker_io` held.
    fn call_loaded_worker(&self, cmd: &Json) -> Result<Json, String> {
        let mut w = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let w = g.worker.take().ok_or("avatar worker is not running")?;
            g.task = Some(WorkerTask::Session);
            w
        };
        let res = w.call(cmd);
        let dead = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.task = None;
            g.last_worker_use = Instant::now();
            if matches!(res, Err(WorkerErr::Fatal(_))) || self.closed.load(Ordering::SeqCst) {
                Some(w)
            } else {
                g.worker = Some(w);
                None
            }
        };
        if let Some(w) = dead {
            self.retire_worker(w);
        }
        res.map_err(WorkerErr::into_message)
    }

    fn find_session(&self, id: &str) -> Option<Arc<Mutex<LiveSession>>> {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let s = g.session.as_ref()?;
        let sg = s.lock().unwrap_or_else(|p| p.into_inner());
        (sg.meta.id == id).then(|| Arc::clone(s))
    }

    pub fn get_session(&self, id: &str, base_url: &str) -> Option<Json> {
        let s = self.find_session(id)?;
        let sg = s.lock().unwrap_or_else(|p| p.into_inner());
        Some(sg.to_json(base_url))
    }

    pub fn list_sessions(&self, base_url: &str) -> Json {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut data = Vec::new();
        if let Some(s) = &g.session {
            let sg = s.lock().unwrap_or_else(|p| p.into_inner());
            data.push(sg.to_json(base_url));
        }
        Json::obj([
            ("object", Json::str("list")),
            ("data", Json::Arr(data)),
        ])
    }

    pub fn snapshot(&self, id: &str) -> Option<Vec<u8>> {
        let s = self.find_session(id)?;
        let sg = s.lock().unwrap_or_else(|p| p.into_inner());
        (!sg.latest_jpeg.is_empty()).then(|| sg.latest_jpeg.clone())
    }

    /// Slice `pcm_48k_stereo` (signed 16-bit LE, 48 kHz stereo) into exact 0.5-second (`96,000`-byte)
    /// chunks and enqueue them onto the active session.
    pub fn enqueue_pcm_48k_stereo(&self, id: &str, pcm_48k_stereo: &[u8]) -> Result<Json, (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        let chunks = slice_pcm_chunks(pcm_48k_stereo);
        let n_chunks = chunks.len();
        let duration_secs = (pcm_48k_stereo.len() as f64) / (AVATAR_SAMPLE_RATE as f64 * 4.0);
        let queue_depth = {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            if sg.stop_requested {
                return Err((409, "avatar session has ended".into()));
            }
            if sg.audio_queue.len() + n_chunks > MAX_QUEUED_CHUNKS {
                return Err((429, "avatar speech queue is full; interrupt or wait for playback".into()));
            }
            for c in chunks {
                sg.audio_queue.push_back(c);
            }
            sg.last_activity = Instant::now();
            sg.audio_queue.len()
        };
        self.wake.notify_all();
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("chunks_queued", Json::Int(n_chunks as i64)),
            ("duration_seconds", Json::Num((duration_secs * 1000.0).round() / 1000.0)),
            ("queue_depth", Json::Int(queue_depth as i64)),
        ]))
    }

    /// Current speech generation counter for session `id` (incremented on every `interrupt` /
    /// `end_session` so in-flight streaming LLM-to-TTS turns abort immediately with zero races).
    pub fn speech_generation(&self, id: &str) -> Option<u64> {
        let s = self.find_session(id)?;
        let sg = s.lock().unwrap_or_else(|p| p.into_inner());
        (!sg.stop_requested).then_some(sg.speech_gen)
    }

    /// Queue G2P articulatory text hints onto an active session's `PackPlaybackDriver` so
    /// 12-viseme Zero-GPU Avatar Packs lock exact phoneme mouth shapes onto incoming speech audio.
    pub fn queue_speech_text_hint(&self, id: &str, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        if let Some(s) = self.find_session(id) {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            if !sg.stop_requested {
                sg.pack_driver.push_text_hints(text);
            }
        }
    }

    pub fn broadcast_chat_delta(&self, id: &str, text: String) {
        if let Some(s) = self.find_session(id) {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.last_activity = Instant::now();
            sg.broadcast(StreamEvent::ChatDelta { text });
        }
    }

    pub fn broadcast_chat_done(&self, id: &str, text: String, model: String) {
        if let Some(s) = self.find_session(id) {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.last_activity = Instant::now();
            sg.broadcast(StreamEvent::ChatDone { text, model });
        }
    }

    /// Stream real-time 24 kHz mono signed-16-bit LE PCM from OAIY's gateway
    /// (`POST {OAIY_GATEWAY_URL}/v1/audio/speech` with `response_format: "pcm"`, `speed: 1.0`).
    ///
    /// - When OAIY's active speech engine is Qwen3-TTS, chunks stream over HTTP/1.1 chunked
    ///   encoding in ~110-160 ms TTFB; returning `false` from `on_pcm_24k_mono` immediately closes
    ///   the socket so OAIY cancels `--serve-tts` on the very next codec frame!
    /// - When OAIY's active speech engine returns WAV/MP3/non-chunked audio (e.g. Breeze TTS 2),
    ///   it seamlessly converts to 24 kHz mono PCM via FFmpeg.
    pub fn stream_gateway_tts_pcm(
        &self,
        body: &Json,
        text: &str,
        mut on_pcm_24k_mono: impl FnMut(&[u8]) -> bool,
    ) -> Option<Result<Json, (u16, String)>> {
        let (gw_addr, gw_key) = self.env.gateway.as_ref()?;
        let started = Instant::now();
        let mut fields: Vec<(String, Json)> = vec![
            ("input".into(), Json::str(text)),
            ("response_format".into(), Json::str("pcm")),
            ("speed".into(), Json::Num(1.0)),
        ];
        if let Some(sm) = body
            .get("speech_model")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            fields.push(("model".into(), Json::str(sm)));
        }
        for k in [
            "voice",
            "instructions",
            "voice_prompt",
            "voice_audio",
            "clone_audio",
            "voice_ref_text",
            "clone_transcript",
            "language",
            "seed",
        ] {
            if let Some(v) = body.get(k) {
                if !matches!(v, Json::Null) {
                    fields.push((k.into(), v.clone()));
                }
            }
        }
        let voice_mode = if body.get("voice_audio").or_else(|| body.get("clone_audio")).and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty()) {
            if body.get("voice_ref_text").or_else(|| body.get("clone_transcript")).and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty()) {
                "clone_icl"
            } else {
                "clone_xvector"
            }
        } else if body.get("instructions").or_else(|| body.get("voice_prompt")).and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty()) {
            "prompt_design"
        } else {
            "stock_voice"
        };

        let payload = Json::Obj(fields).to_json();
        let auth = format!("Bearer {gw_key}");
        let mut hdrs = vec![("Content-Type", "application/json")];
        if !gw_key.is_empty() {
            hdrs.push(("Authorization", auth.as_str()));
        }
        let resp = match fetch(
            gw_addr,
            "POST",
            "/v1/audio/speech",
            &hdrs,
            payload.as_bytes(),
            Duration::from_secs(180),
        ) {
            Ok(r) => r,
            Err(e) => return Some(Err((502, format!("gateway /v1/audio/speech unreachable: {e}")))),
        };
        if resp.status >= 400 {
            let status = resp.status;
            let err_bytes = resp.body(65_536).unwrap_or_default();
            let msg = Json::parse(&err_bytes)
                .ok()
                .and_then(|j| j.get("error").and_then(|e| e.get("message")).and_then(Json::as_str).map(String::from))
                .unwrap_or_else(|| format!("gateway /v1/audio/speech returned HTTP {status}"));
            return Some(Err((status, msg)));
        }

        let ctype = resp.header("content-type").unwrap_or("audio/pcm").to_ascii_lowercase();
        let mut first_chunk_ms: i64 = 0;
        let mut total_pcm_bytes: usize = 0;
        let mut cancelled = false;

        if ctype.contains("audio/pcm") || ctype.contains("application/octet-stream") {
            // Stream live 24 kHz mono s16le PCM chunk-by-chunk, aligning any split 2-byte sample.
            let mut leftover: Option<u8> = None;
            let mut aligned = Vec::new();
            let stream_res = resp.for_each_chunk(|chunk| {
                if chunk.is_empty() {
                    return Ok(());
                }
                if first_chunk_ms == 0 {
                    first_chunk_ms = started.elapsed().as_millis() as i64;
                }
                aligned.clear();
                if let Some(b) = leftover.take() {
                    aligned.push(b);
                }
                aligned.extend_from_slice(chunk);
                if aligned.len() % 2 == 1 {
                    leftover = aligned.pop();
                }
                if !aligned.is_empty() {
                    total_pcm_bytes += aligned.len();
                    if !on_pcm_24k_mono(&aligned) {
                        cancelled = true;
                        return Err(io::Error::new(io::ErrorKind::BrokenPipe, "cancelled"));
                    }
                }
                Ok(())
            });
            if let Err(e) = stream_res {
                if !cancelled {
                    return Some(Err((502, format!("gateway TTS stream read error: {e}"))));
                }
            }
        } else {
            // Non-PCM response (e.g. WAV/MP3 from Breeze TTS 2): convert to 24 kHz mono PCM once.
            let bytes = match resp.body(64 << 20) {
                Ok(b) => b,
                Err(e) => return Some(Err((502, format!("failed reading TTS audio body: {e}")))),
            };
            first_chunk_ms = started.elapsed().as_millis() as i64;
            let ffmpeg = self.env.ffmpeg_bin();
            let pcm_48k = match audio_to_pcm_48k_stereo(&ffmpeg, &bytes) {
                Ok(p) => p,
                Err(e) => return Some(Err((500, format!("failed decoding TTS audio: {e}")))),
            };
            // Downsample 48 kHz stereo -> 24 kHz mono (every 2nd stereo frame, average L+R).
            let mut pcm_24k = Vec::with_capacity(pcm_48k.len() / 4);
            for pair in pcm_48k.chunks_exact(8) {
                let l = i16::from_le_bytes([pair[0], pair[1]]) as i32;
                let r = i16::from_le_bytes([pair[2], pair[3]]) as i32;
                let mono = ((l + r) / 2) as i16;
                pcm_24k.extend_from_slice(&mono.to_le_bytes());
            }
            total_pcm_bytes = pcm_24k.len();
            if !pcm_24k.is_empty() && !on_pcm_24k_mono(&pcm_24k) {
                cancelled = true;
            }
        }

        let audio_secs = total_pcm_bytes as f64 / (24_000.0 * 2.0);
        Some(Ok(Json::obj([
            ("voice_mode", Json::str(voice_mode)),
            ("cancelled", Json::Bool(cancelled)),
            ("audio_seconds", Json::Num(audio_secs)),
            ("first_chunk_ms", Json::Int(first_chunk_ms)),
            ("tts_ms", Json::Int(started.elapsed().as_millis() as i64)),
        ])))
    }

    /// Synthesize speech in real time via OAIY's `/v1/audio/speech` streaming PCM endpoint,
    /// feeding each 0.5-second upsampled 48 kHz stereo chunk straight into the active avatar
    /// session's audio queue as soon as it arrives (~120-200 ms first audio).
    pub fn speak_streaming_tts(
        &self,
        id: &str,
        body: &Json,
        text: &str,
    ) -> Option<Result<Json, (u16, String)>> {
        let Some(session) = self.find_session(id) else {
            return Some(Err((404, format!("no active avatar session {id}"))));
        };
        let start_gen = {
            let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
            if sg.stop_requested {
                return Some(Err((409, "avatar session has ended".into())));
            }
            sg.tts_in_flight += 1;
            if !use_tts_computer(body) {
                sg.pack_driver.push_text_hints(text);
            }
            sg.last_activity = Instant::now();
            sg.speech_gen
        };
        struct InFlightGuard(Arc<Mutex<LiveSession>>);
        impl Drop for InFlightGuard {
            fn drop(&mut self) {
                let mut sg = self.0.lock().unwrap_or_else(|p| p.into_inner());
                sg.tts_in_flight = sg.tts_in_flight.saturating_sub(1);
            }
        }
        let _guard = InFlightGuard(Arc::clone(&session));

        // Fast 0%-GPU pure-Rust `tts.computer` v1.6.0 (`neural.ttsn`) host-CPU path!
        // Used automatically by SoftN v2 sandboxed JS workers (which have no `WebAssembly` global)
        // and any caller passing `tts_engine: "tts_computer"`.
        if use_tts_computer(body) {
            let t0 = Instant::now();
            let speech = match synthesize_cpu_voice(&self.env, body, text) {
                Ok(speech) => speech,
                Err(reason) => return Some(Err((400, reason))),
            };
            let synth_ms = t0.elapsed().as_millis() as i64;
            let mut pcm_24k_i16 = Vec::with_capacity(speech.samples.len() * 2);
            for &s in &speech.samples {
                let v = (s * 0.92 * 32767.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                pcm_24k_i16.extend_from_slice(&v.to_le_bytes());
            }
            let mut prev_s: Option<i16> = None;
            let pcm_48k = upsample_24k_mono_to_48k_stereo(&pcm_24k_i16, &mut prev_s);
            let duration_secs = pcm_48k.len() as f64 / (AVATAR_SAMPLE_RATE * 2 * 2) as f64;
            let chunks = slice_pcm_chunks(&pcm_48k);
            let n_chunks = chunks.len();
            // The client already accounts for display latency when scheduling
            // these 12 frames per half-second of audio.
            let gt_visemes = Self::speech_visemes(&speech, n_chunks, 0.0);
            {
                let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                if sg.speech_gen != start_gen || sg.stop_requested {
                    return Some(Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("id", Json::str(id)),
                        ("chunks_queued", Json::Int(0)),
                        ("duration_seconds", Json::Num(0.0)),
                        ("cancelled", Json::Bool(true)),
                    ])));
                }
                if sg.audio_queue.len() + n_chunks > MAX_QUEUED_CHUNKS {
                    return Some(Err((429, "avatar speech queue is full".into())));
                }
                if sg.meta.render_mode == RenderMode::AvatarPack {
                    sg.pack_driver.push_planned_visemes(&gt_visemes);
                }
                sg.audio_queue.extend(chunks);
                sg.last_activity = Instant::now();
            }
            self.wake.notify_all();
            return Some(Ok(Json::obj([
                ("ok", Json::Bool(true)),
                ("id", Json::str(id)),
                ("chunks_queued", Json::Int(n_chunks as i64)),
                ("duration_seconds", Json::Num((duration_secs * 1000.0).round() / 1000.0)),
                ("voice_mode", Json::str("tts_computer")),
                ("first_chunk_ms", Json::Int(synth_ms)),
                ("synth_ms", Json::Int(synth_ms)),
                ("cancelled", Json::Bool(false)),
            ])));
        }

        let mut pending_48k: Vec<u8> = Vec::with_capacity(CHUNK_PCM_BYTES * 2);
        let mut prev_sample: Option<i16> = None;
        let mut total_bytes_48k: usize = 0;
        let mut chunks_queued: usize = 0;
        let mut aborted = false;

        // Queue one chunk, waiting for room: the gateway makes speech faster than it is spoken, so a long text
        // runs ahead of playback by more than the queue holds. `false` once the speech was interrupted.
        let queue_chunk = |chunk: Vec<u8>| -> bool {
            loop {
                {
                    let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
                    if sg.stop_requested || sg.interrupt_requested || sg.speech_gen != start_gen {
                        return false;
                    }
                    if sg.audio_queue.len() < MAX_QUEUED_CHUNKS {
                        sg.audio_queue.push_back(chunk);
                        sg.last_activity = Instant::now();
                        break;
                    }
                }
                if self.closed.load(Ordering::SeqCst) {
                    return false;
                }
                let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                let _ = self.wake.wait_timeout(g, Duration::from_millis(50));
            }
            self.wake.notify_all();
            true
        };

        let meta_res = self.stream_gateway_tts_pcm(body, text, |pcm_24k_mono| {
            if aborted {
                return false;
            }
            let up = upsample_24k_mono_to_48k_stereo(pcm_24k_mono, &mut prev_sample);
            total_bytes_48k += up.len();
            pending_48k.extend_from_slice(&up);
            while pending_48k.len() >= CHUNK_PCM_BYTES {
                if !queue_chunk(pending_48k.drain(..CHUNK_PCM_BYTES).collect()) {
                    aborted = true;
                    break;
                }
                chunks_queued += 1;
            }
            !aborted
        })?;
        let done_json = match meta_res {
            Ok(j) => j,
            Err(e) => return Some(Err(e)),
        };

        // Flush final partial chunk (< 0.5 s) right-padded with silence so the end of the utterance
        // plays cleanly without clipping the last syllable, then immediately run exact Global
        // Utterance Viterbi Forced Alignment across all remaining queued chunks of this utterance!
        if !aborted && !pending_48k.is_empty() {
            pending_48k.resize(CHUNK_PCM_BYTES, 0);
            aborted = !queue_chunk(pending_48k);
            chunks_queued += usize::from(!aborted);
        }
        if !aborted {
            let mut sg = session.lock().unwrap_or_else(|p| p.into_inner());
            let still_active =
                !sg.stop_requested && !sg.interrupt_requested && sg.speech_gen == start_gen;
            if still_active {
                if sg.meta.render_mode == RenderMode::AvatarPack && chunks_queued > 0 && !sg.audio_queue.is_empty() {
                    let queued_refs: Vec<Vec<u8>> = sg.audio_queue.iter().cloned().collect();
                    let slices: Vec<&[u8]> = queued_refs.iter().map(Vec::as_slice).collect();
                    sg.pack_driver.align_queued_chunks_globally(&slices, text, chunks_queued);
                }
            }
            drop(sg);
            self.wake.notify_all();
        }

        let duration_secs = (total_bytes_48k as f64) / (AVATAR_SAMPLE_RATE as f64 * 4.0);
        let queue_depth = session
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .audio_queue
            .len();
        Some(Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("chunks_queued", Json::Int(chunks_queued as i64)),
            ("duration_seconds", Json::Num((duration_secs * 1000.0).round() / 1000.0)),
            ("queue_depth", Json::Int(queue_depth as i64)),
            ("streaming", Json::Bool(true)),
            ("cancelled", Json::Bool(aborted || bool_or(&done_json, "cancelled", false))),
            ("voice_mode", Json::str(str_or(&done_json, "voice_mode", "prompt_design"))),
            ("first_chunk_ms", Json::Int(int_or(&done_json, "first_chunk_ms", 0))),
            ("tts_ms", Json::Int(int_or(&done_json, "tts_ms", 0))),
        ])))
    }

    pub fn set_prompt(&self, id: &str, prompt: String) -> Result<Json, (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        let changed = {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.last_activity = Instant::now();
            if sg.meta.prompt == prompt && sg.pending_prompt.is_none() {
                false
            } else {
                sg.pending_prompt = Some(prompt.clone());
                true
            }
        };
        if changed {
            self.wake.notify_all();
        }
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("prompt", Json::str(prompt)),
            ("changed", Json::Bool(changed)),
        ]))
    }

    pub fn set_references(&self, id: &str, refs: Vec<String>, allow_local: bool) -> Result<Json, (u16, String)> {
        let refs = reference_refs(refs.iter().map(String::as_str), allow_local).map_err(|e| (400, e))?;
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        let count = refs.len();
        {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            if sg.meta.generator == Some(Generator::LongCat) && !refs.is_empty() {
                return Err((400, "additional reference images require the Vidu generator".into()));
            }
            sg.pending_refs = Some(refs);
            sg.last_activity = Instant::now();
        }
        self.wake.notify_all();
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("count", Json::Int(count as i64)),
        ]))
    }

    pub fn interrupt(&self, id: &str) -> Result<Json, (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.audio_queue.clear();
            sg.pack_driver.clear_text_hints();
            sg.speech_gen = sg.speech_gen.wrapping_add(1);
            sg.interrupt_requested = true;
            sg.speaking = false;
            sg.last_activity = Instant::now();
        }
        // Interrupting bumps `speech_gen`, causing any in-flight `/v1/audio/speech` PCM stream to
        // close its TCP connection on the next chunk and cancel TTS immediately!
        self.wake.notify_all();
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("id", Json::str(id)),
            ("interrupted", Json::Bool(true)),
        ]))
    }

    pub fn end_session(&self, id: &str) -> Result<Json, (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            sg.speech_gen = sg.speech_gen.wrapping_add(1);
            sg.stop_requested = true;
            sg.status = "ended".into();
            sg.broadcast(StreamEvent::Ended("session deleted by client".into()));
        }
        self.wake.notify_all();
        Ok(Json::obj([
            ("id", Json::str(id)),
            ("object", Json::str("avatar.session.deleted")),
            ("deleted", Json::Bool(true)),
        ]))
    }

    pub fn subscribe(&self, id: &str) -> Result<(SessionMeta, Vec<u8>, Receiver<StreamEvent>), (u16, String)> {
        let Some(s) = self.find_session(id) else {
            return Err((404, format!("no active avatar session {id}")));
        };
        let (tx, rx) = mpsc::channel();
        let (meta, head) = {
            let mut sg = s.lock().unwrap_or_else(|p| p.into_inner());
            if sg.stop_requested {
                return Err((409, "avatar session has ended".into()));
            }
            sg.subscribers.push(tx);
            sg.last_activity = Instant::now();
            (sg.meta.clone(), sg.latest_jpeg.clone())
        };
        self.wake.notify_all();
        Ok((meta, head, rx))
    }

    /// Stream live JPEG frames over HTTP `multipart/x-mixed-replace` (`<img>` ready!).
    pub fn stream_mjpeg(&self, id: &str, w: &mut TcpStream) -> io::Result<bool> {
        let Ok((meta, head, rx)) = self.subscribe(id) else {
            oaiy_engine::http::respond(
                w,
                404,
                "application/json",
                br#"{"error":{"message":"no active avatar session","type":"invalid_request_error"}}"#,
                true,
            )?;
            return Ok(true);
        };
        let mut out = Stream::start_status(w, 200, "multipart/x-mixed-replace; boundary=frame")?;
        let send_frame = |out: &mut Stream<'_>, jpg: &[u8]| -> io::Result<()> {
            if jpg.is_empty() {
                return Ok(());
            }
            let hdr = format!(
                "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                jpg.len()
            );
            out.send(hdr.as_bytes())?;
            out.send(jpg)?;
            out.send(b"\r\n")
        };
        if !head.is_empty() && send_frame(&mut out, &head).is_err() {
            return Ok(false);
        }
        let frame_interval = Duration::from_micros(1_000_000 / meta.fps.max(1) as u64);
        loop {
            match rx.recv_timeout(Duration::from_secs(15)) {
                Ok(StreamEvent::Chunk { frames_jpeg, .. }) => {
                    for (idx, jpg) in frames_jpeg.iter().enumerate() {
                        let t0 = Instant::now();
                        if send_frame(&mut out, jpg).is_err() {
                            return Ok(false);
                        }
                        if idx + 1 < frames_jpeg.len() {
                            let spent = t0.elapsed();
                            if spent < frame_interval {
                                thread::sleep(frame_interval - spent);
                            }
                        }
                    }
                }
                Ok(StreamEvent::PromptChanged(_))
                | Ok(StreamEvent::ModeChanged { .. })
                | Ok(StreamEvent::ChatDelta { .. })
                | Ok(StreamEvent::ChatDone { .. }) => {}
                Ok(StreamEvent::Ended(_)) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Re-send latest snapshot as keepalive if idle/slow.
                    if let Some(snap) = self.snapshot(id) {
                        if send_frame(&mut out, &snap).is_err() {
                            return Ok(false);
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let _ = out.finish();
        Ok(false)
    }

    /// Stream live chunk events (48 kHz stereo PCM base64 + timings + optional inline JPEG frames
    /// or zero-video-bandwidth `viseme_timeline` when `client_pack == true`) over `text/event-stream`.
    pub fn stream_sse(
        &self,
        id: &str,
        include_frames: bool,
        client_pack: bool,
        w: &mut TcpStream,
    ) -> io::Result<bool> {
        let Ok((meta, head, rx)) = self.subscribe(id) else {
            oaiy_engine::http::respond(
                w,
                404,
                "application/json",
                br#"{"error":{"message":"no active avatar session","type":"invalid_request_error"}}"#,
                true,
            )?;
            return Ok(true);
        };
        let mut out = Stream::start_status(w, 200, "text/event-stream")?;
        let ready = Json::obj([
            ("id", Json::str(&meta.id)),
            ("model", Json::str(&meta.model)),
            ("generator", meta.generator.map_or(Json::Null, |g| Json::str(g.as_str()))),
            ("render_mode", Json::str(meta.render_mode.as_str())),
            ("pack_id", meta.pack_id.as_deref().map_or(Json::Null, Json::str)),
            ("client_pack", Json::Bool(client_pack)),
            ("width", Json::Int(meta.width as i64)),
            ("height", Json::Int(meta.height as i64)),
            ("fps", Json::Int(meta.fps as i64)),
            ("sample_rate", Json::Int(AVATAR_SAMPLE_RATE as i64)),
            ("channels", Json::Int(2)),
            (
                "head_jpeg",
                if include_frames && !client_pack && !head.is_empty() {
                    Json::str(base64_encode(&head))
                } else {
                    Json::Null
                },
            ),
        ]);
        if out.send(format!("event: ready\ndata: {}\n\n", ready.to_json()).as_bytes()).is_err() {
            return Ok(false);
        }
        loop {
            match rx.recv_timeout(Duration::from_secs(10)) {
                Ok(StreamEvent::Chunk {
                    chunk_index,
                    width,
                    height,
                    fps,
                    frames_jpeg,
                    pcm_48k_stereo,
                    speaking,
                    queue_remaining,
                    backbone_ms,
                    refiner_ms,
                    vae_ms,
                    total_ms,
                    render_mode,
                    render_source,
                    gpu_active,
                    idle_loops_ready,
                    idle_loops_target,
                    viseme_timeline,
                }) => {
                    let mut fields = vec![
                        ("chunk_index".to_string(), Json::Int(chunk_index as i64)),
                        ("width".into(), Json::Int(width as i64)),
                        ("height".into(), Json::Int(height as i64)),
                        ("fps".into(), Json::Int(fps as i64)),
                        ("speaking".into(), Json::Bool(speaking)),
                        ("render_mode".into(), Json::str(render_mode.as_str())),
                        ("render_source".into(), Json::str(render_source)),
                        ("gpu_active".into(), Json::Bool(gpu_active)),
                        ("idle_loops_ready".into(), Json::Int(idle_loops_ready as i64)),
                        ("idle_loops_target".into(), Json::Int(idle_loops_target as i64)),
                        ("queue_remaining".into(), Json::Int(queue_remaining as i64)),
                        ("sample_rate".into(), Json::Int(AVATAR_SAMPLE_RATE as i64)),
                        ("channels".into(), Json::Int(2)),
                        ("backbone_ms".into(), Json::Int(backbone_ms)),
                        ("refiner_ms".into(), Json::Int(refiner_ms)),
                        ("vae_ms".into(), Json::Int(vae_ms)),
                        ("total_ms".into(), Json::Int(total_ms)),
                    ];
                    // In client-side browser pack mode, omit silent idle PCM and omit ALL video
                    // frames — only send live speech audio + tiny 12-frame `(viseme, variant)` timeline!
                    if !client_pack || speaking {
                        fields.push((
                            "pcm_i16_48k_stereo_b64".into(),
                            Json::str(base64_encode(&pcm_48k_stereo)),
                        ));
                    }
                    if !viseme_timeline.is_empty() {
                        fields.push((
                            "viseme_timeline".into(),
                            Json::Arr(
                                viseme_timeline
                                    .iter()
                                    .map(|&(v, var)| Json::Arr(vec![Json::Int(v as i64), Json::Int(var as i64)]))
                                    .collect(),
                            ),
                        ));
                    }
                    if include_frames && !client_pack {
                        fields.push((
                            "frames_jpeg".into(),
                            Json::Arr(frames_jpeg.iter().map(|f| Json::str(base64_encode(f))).collect()),
                        ));
                    }
                    let msg = format!("event: chunk\ndata: {}\n\n", Json::Obj(fields).to_json());
                    if out.send(msg.as_bytes()).is_err() {
                        return Ok(false);
                    }
                }
                Ok(StreamEvent::ModeChanged {
                    render_mode,
                    gpu_active,
                    pack_id,
                }) => {
                    let msg = format!(
                        "event: mode\ndata: {}\n\n",
                        Json::obj([
                            ("render_mode", Json::str(render_mode.as_str())),
                            ("gpu_active", Json::Bool(gpu_active)),
                            ("pack_id", pack_id.as_deref().map_or(Json::Null, Json::str)),
                        ])
                        .to_json()
                    );
                    if out.send(msg.as_bytes()).is_err() {
                        return Ok(false);
                    }
                }
                Ok(StreamEvent::PromptChanged(p)) => {
                    let msg = format!(
                        "event: prompt\ndata: {}\n\n",
                        Json::obj([("prompt", Json::str(p))]).to_json()
                    );
                    if out.send(msg.as_bytes()).is_err() {
                        return Ok(false);
                    }
                }
                Ok(StreamEvent::ChatDelta { text }) => {
                    let msg = format!(
                        "event: chat_delta\ndata: {}\n\n",
                        Json::obj([("text", Json::str(text))]).to_json()
                    );
                    if out.send(msg.as_bytes()).is_err() {
                        return Ok(false);
                    }
                }
                Ok(StreamEvent::ChatDone { text, model }) => {
                    let msg = format!(
                        "event: chat_done\ndata: {}\n\n",
                        Json::obj([("text", Json::str(text)), ("model", Json::str(model))]).to_json()
                    );
                    if out.send(msg.as_bytes()).is_err() {
                        return Ok(false);
                    }
                }
                Ok(StreamEvent::Ended(reason)) => {
                    let _ = out.send(
                        format!(
                            "event: ended\ndata: {}\n\n",
                            Json::obj([("reason", Json::str(reason))]).to_json()
                        )
                        .as_bytes(),
                    );
                    break;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if out.send(b": keepalive\n\n").is_err() {
                        return Ok(false);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let _ = out.finish();
        Ok(false)
    }

    /// Stream live lip-synced video + audio (`format = "mp4"` fragmented H.264+AAC or `"webm"`
    /// VP8+Opus) directly to `<video src="...">` via FFmpeg using an ephemeral loopback TCP socket
    /// for the synchronized 48 kHz stereo PCM audio track.
    pub fn stream_muxed(&self, id: &str, format: &str, ffmpeg: &Path, w: &mut TcpStream) -> io::Result<bool> {
        let Ok((meta, head, rx)) = self.subscribe(id) else {
            oaiy_engine::http::respond(
                w,
                404,
                "application/json",
                br#"{"error":{"message":"no active avatar session","type":"invalid_request_error"}}"#,
                true,
            )?;
            return Ok(true);
        };
        let is_webm = format.eq_ignore_ascii_case("webm");
        let content_type = if is_webm { "video/webm" } else { "video/mp4" };

        // Bind an ephemeral loopback listener so FFmpeg can read the second raw PCM stream cleanly
        // on every OS (Windows/macOS/Linux) with zero unsafe FFI.
        let audio_listener = TcpListener::bind("127.0.0.1:0")?;
        let audio_port = audio_listener.local_addr()?.port();
        let (audio_tx, audio_rx) = mpsc::sync_channel::<Vec<u8>>(32);

        let audio_feeder = thread::Builder::new()
            .name("avatar-mux-audio".into())
            .spawn(move || {
                let _ = audio_listener.set_nonblocking(false);
                if let Ok((mut sock, _)) = audio_listener.accept() {
                    let _ = sock.set_nodelay(true);
                    while let Ok(pcm) = audio_rx.recv() {
                        if sock.write_all(&pcm).is_err() {
                            break;
                        }
                    }
                }
            })
            .ok();

        let mut cmd = oaiy_host_env::command(ffmpeg);
        let gop = (meta.fps / 2).max(12).to_string();
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "+nobuffer+flush_packets",
            "-flags",
            "low_delay",
            "-probesize",
            "65536",
            "-analyzeduration",
            "0",
            "-thread_queue_size",
            "64",
            "-f",
            "mjpeg",
            "-framerate",
            &meta.fps.to_string(),
            "-i",
            "pipe:0",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-thread_queue_size",
            "64",
            "-f",
            "s16le",
            "-ar",
            &AVATAR_SAMPLE_RATE.to_string(),
            "-ac",
            "2",
            "-i",
            &format!("tcp://127.0.0.1:{audio_port}"),
        ]);
        if is_webm {
            cmd.args([
                "-c:v",
                "libvpx",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
                "-g",
                &gop,
                "-b:v",
                "1500k",
                "-c:a",
                "libopus",
                "-b:a",
                "128k",
                "-flush_packets",
                "1",
                "-f",
                "webm",
                "pipe:1",
            ]);
        } else {
            cmd.args([
                "-c:v",
                "libx264",
                "-profile:v",
                "baseline",
                "-level",
                "3.1",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-g",
                &gop,
                "-keyint_min",
                &gop,
                "-sc_threshold",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-flush_packets",
                "1",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof+omit_tfhd_offset",
                "-f",
                "mp4",
                "pipe:1",
            ]);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                drop(audio_tx);
                let _ = TcpStream::connect(("127.0.0.1", audio_port));
                oaiy_engine::http::respond(
                    w,
                    500,
                    "application/json",
                    format!(r#"{{"error":{{"message":"FFmpeg ({}) required for {format} streaming: {e}"}}}}"#, ffmpeg.display()).as_bytes(),
                    true,
                )?;
                return Ok(true);
            }
        };

        let mut ff_in = child.stdin.take().ok_or_else(|| io::Error::other("ffmpeg stdin unavailable"))?;
        let mut ff_out = child.stdout.take().ok_or_else(|| io::Error::other("ffmpeg stdout unavailable"))?;
        if let Some(ff_err) = child.stderr.take() {
            let log = Arc::clone(&self.log);
            let _ = thread::Builder::new()
                .name("avatar-mux-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(ff_err).lines().map_while(Result::ok) {
                        let t = line.trim();
                        if !t.is_empty() {
                            log.push(format!("avatar ffmpeg: {t}"));
                        }
                    }
                });
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_feed = Arc::clone(&stop);
        let feeder = thread::Builder::new()
            .name("avatar-mux-video".into())
            .spawn(move || {
                // Prime FFmpeg immediately with the latest snapshot + 0.5 s silence so players get
                // SPS/PPS + first keyframe right away instead of waiting for the next generated chunk.
                if !head.is_empty() {
                    let prime_frames = (meta.fps / 2).max(12);
                    if audio_tx.send(vec![0u8; CHUNK_PCM_BYTES]).is_ok() {
                        for _ in 0..prime_frames {
                            if ff_in.write_all(&head).is_err() {
                                return;
                            }
                        }
                        let _ = ff_in.flush();
                    }
                }
                while !stop_feed.load(Ordering::Relaxed) {
                    match rx.recv_timeout(Duration::from_millis(500)) {
                        Ok(StreamEvent::Chunk { frames_jpeg, pcm_48k_stereo, .. }) => {
                            if audio_tx.send(pcm_48k_stereo).is_err() {
                                break;
                            }
                            for jpg in frames_jpeg {
                                if ff_in.write_all(&jpg).is_err() {
                                    return;
                                }
                            }
                            if ff_in.flush().is_err() {
                                break;
                            }
                        }
                        Ok(StreamEvent::PromptChanged(_))
                | Ok(StreamEvent::ModeChanged { .. })
                | Ok(StreamEvent::ChatDelta { .. })
                | Ok(StreamEvent::ChatDone { .. }) => {}
                        Ok(StreamEvent::Ended(_)) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .ok();

        let mut out = Stream::start_status(w, 200, content_type)?;
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            match ff_out.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.send(&buf[..n]).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        stop.store(true, Ordering::Relaxed);
        let _ = child.kill();
        let _ = child.wait();
        let _ = TcpStream::connect(("127.0.0.1", audio_port));
        if let Some(h) = feeder {
            let _ = h.join();
        }
        if let Some(h) = audio_feeder {
            let _ = h.join();
        }
        let _ = out.finish();
        Ok(false)
    }
}

/// Check if an avatar GPU conflicts with the local LLM's configured GPUs.
fn avatar_conflicts_with_llm(cfg: &Json, avatar_device: usize) -> bool {
    let media = cfg.get("media");
    let policy = media.map_or("auto", |m| str_or(m, "llm_policy", "auto"));
    match policy {
        "coexist" => false,
        "pause_llm" => true,
        _ => {
            let devs: Vec<usize> = cfg
                .get("llm")
                .and_then(|l| l.get("devices"))
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Json::as_i64)
                        .filter(|&d| d >= 0)
                        .map(|d| d as usize)
                        .collect()
                })
                .unwrap_or_default();
            // Empty `llm.devices` means LLM uses GPU 0 (or all GPUs), so only conflict when avatar_device == 0 or explicitly listed.
            devs.is_empty() && avatar_device == 0 || devs.contains(&avatar_device)
        }
    }
}

/// Seam-free pure-Rust 24 kHz mono i16 LE → 48 kHz stereo i16 LE linear upsampler
/// (carries the previous sample across streaming chunk boundaries to prevent clicks).
fn upsample_24k_mono_to_48k_stereo(pcm_24k_mono: &[u8], prev_sample: &mut Option<i16>) -> Vec<u8> {
    let n = pcm_24k_mono.len() / 2;
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n * 8);
    for i in 0..n {
        let cur = i16::from_le_bytes([pcm_24k_mono[i * 2], pcm_24k_mono[i * 2 + 1]]);
        let mid = match *prev_sample {
            Some(p) => ((p as i32 + cur as i32) / 2) as i16,
            None => cur,
        };
        let mb = mid.to_le_bytes();
        let cb = cur.to_le_bytes();
        out.extend_from_slice(&mb);
        out.extend_from_slice(&mb);
        out.extend_from_slice(&cb);
        out.extend_from_slice(&cb);
        *prev_sample = Some(cur);
    }
    out
}

/// Execute one offline `oaiy-avatar-worker` clip generation job (stdin JSON -> stdout NDJSON).
fn run_oneshot_worker(
    bin: &Path,
    req: &Json,
    log: &Arc<LogRing>,
    on_start: impl FnOnce(&Arc<Mutex<Child>>) -> Result<(), String>,
    mut on_progress: impl FnMut(i64),
) -> Result<Json, String> {
    let mut cmd = oaiy_host_env::command(bin);
    cmd.arg("--stdin").stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("could not spawn {}: {e}", bin.display()))?;
    let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let child = Arc::new(Mutex::new(child));
    if let Err(e) = on_start(&child) {
        stop_process(&child, Duration::ZERO);
        return Err(e);
    }
    if let Some(stderr) = stderr {
        let log = Arc::clone(log);
        let _ = thread::Builder::new().name("avatar-clip-err".into()).spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if !line.trim().is_empty() {
                    log.push(format!("avatar clip: {line}"));
                }
            }
        });
    }
    let mut final_res: Result<Json, String> = Err("avatar worker exited without result".into());
    if let Some(mut stdin) = stdin {
        let sent = stdin.write_all(req.to_json().as_bytes()).and_then(|()| stdin.write_all(b"\n"));
        if let Err(e) = sent {
            final_res = Err(format!("failed writing clip job to worker: {e}"));
        }
    }
    for line in stdout.into_iter().flat_map(|out| BufReader::new(out).lines().map_while(Result::ok)) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(j) = Json::parse(t.as_bytes()) {
            match str_or(&j, "event", "") {
                "progress" => {
                    let cur = int_or(&j, "current", 0);
                    let tot = int_or(&j, "total", 1).max(1);
                    on_progress(((cur * 95) / tot).clamp(5, 95));
                }
                "done" => {
                    final_res = Ok(j.get("result").cloned().unwrap_or(j));
                }
                "error" => {
                    final_res = Err(str_or(&j, "message", str_or(&j, "error", "clip generation failed")).to_string());
                }
                _ => {
                    if j.get("path").is_some() {
                        final_res = Ok(j);
                    }
                }
            }
        }
    }
    stop_process(&child, WORKER_GRACE);
    final_res
}

/// Extract raw base64 and file extension from a `data:audio/...;base64,...` URI (or raw base64).
#[allow(dead_code)]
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

/// Slice raw 48 kHz stereo i16 LE PCM into exact `CHUNK_PCM_BYTES` (`96,000`-byte = 0.5 s) chunks,
/// right-padding the final partial chunk with silence.
pub fn slice_pcm_chunks(pcm: &[u8]) -> Vec<Vec<u8>> {
    if pcm.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pcm.len().div_ceil(CHUNK_PCM_BYTES));
    for piece in pcm.chunks(CHUNK_PCM_BYTES) {
        let mut buf = vec![0u8; CHUNK_PCM_BYTES];
        buf[..piece.len()].copy_from_slice(piece);
        out.push(buf);
    }
    out
}

/// Convert any WAV/MP3/OGG/PCM audio bytes to 48 kHz stereo signed-16-bit LE PCM.
/// Uses a zero-overhead pure-Rust fast path for 48 kHz PCM16 WAVs, falling back to FFmpeg for
/// resampling (e.g. OAIY Qwen3-TTS 24 kHz WAV -> 48 kHz stereo PCM16).
pub fn audio_to_pcm_48k_stereo(ffmpeg: &Path, bytes: &[u8]) -> Result<Vec<u8>, String> {
    if let Some(fast) = try_fast_wav_to_48k_stereo(bytes) {
        return Ok(fast);
    }
    let mut cmd = oaiy_host_env::command(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ar",
        &AVATAR_SAMPLE_RATE.to_string(),
        "-ac",
        "2",
        "pipe:1",
    ])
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
        .map_err(|e| format!("FFmpeg ({}) is required to resample speech audio: {e}", ffmpeg.display()))?;
    // Write stdin on a helper thread so large audio buffers never deadlock against a full stdout pipe.
    let writer = child.stdin.take().map(|mut stdin| {
        let data = bytes.to_vec();
        thread::spawn(move || {
            let _ = stdin.write_all(&data);
        })
    });
    let out = child.wait_with_output().map_err(|e| format!("FFmpeg resample failed: {e}"))?;
    if let Some(h) = writer {
        let _ = h.join();
    }
    if !out.status.success() {
        return Err(format!(
            "FFmpeg audio decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

/// Convert raw i16 LE PCM at arbitrary `(sample_rate, channels)` to 48 kHz stereo i16 LE PCM.
pub fn raw_pcm_to_48k_stereo(
    ffmpeg: &Path,
    bytes: &[u8],
    sample_rate: usize,
    channels: usize,
) -> Result<Vec<u8>, String> {
    if sample_rate == AVATAR_SAMPLE_RATE && channels == 2 {
        return Ok(bytes.to_vec());
    }
    if sample_rate == AVATAR_SAMPLE_RATE && channels == 1 {
        let mut stereo = Vec::with_capacity(bytes.len() * 2);
        for s in bytes.chunks_exact(2) {
            stereo.extend_from_slice(s);
            stereo.extend_from_slice(s);
        }
        return Ok(stereo);
    }
    let mut cmd = oaiy_host_env::command(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        &sample_rate.to_string(),
        "-ac",
        &channels.clamp(1, 2).to_string(),
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ar",
        &AVATAR_SAMPLE_RATE.to_string(),
        "-ac",
        "2",
        "pipe:1",
    ])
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
        .map_err(|e| format!("FFmpeg ({}) is required to resample PCM: {e}", ffmpeg.display()))?;
    let writer = child.stdin.take().map(|mut stdin| {
        let data = bytes.to_vec();
        thread::spawn(move || {
            let _ = stdin.write_all(&data);
        })
    });
    let out = child.wait_with_output().map_err(|e| format!("FFmpeg PCM resample failed: {e}"))?;
    if let Some(h) = writer {
        let _ = h.join();
    }
    if !out.status.success() {
        return Err(format!(
            "FFmpeg PCM resample failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

/// Fast pure-Rust WAV decoder for PCM 16-bit WAV at 48 kHz (or 24 kHz 2x linear upsample fallback
/// when FFmpeg isn't needed).
fn try_fast_wav_to_48k_stereo(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut fmt = 0u16;
    let mut ch = 0u16;
    let mut sr = 0u32;
    let mut bps = 0u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        let end = pos.saturating_add(sz).min(bytes.len());
        if id == b"fmt " && end - pos >= 16 {
            fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            ch = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sr = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bps = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data = Some(&bytes[pos..end]);
            break;
        }
        pos = end + (sz & 1);
    }
    let raw = data?;
    if fmt != 1 || bps != 16 || !matches!(ch, 1 | 2) {
        return None;
    }
    if sr == AVATAR_SAMPLE_RATE as u32 {
        return match ch {
            2 => Some(raw.to_vec()),
            1 => {
                let mut stereo = Vec::with_capacity(raw.len() * 2);
                for s in raw.chunks_exact(2) {
                    stereo.extend_from_slice(s);
                    stereo.extend_from_slice(s);
                }
                Some(stereo)
            }
            _ => None,
        };
    }
    // Exact integer upsample fast path for 24 kHz (Qwen3-TTS) and 16 kHz PCM16 WAVs.
    let factor = match sr {
        24_000 => 2usize,
        16_000 => 3usize,
        _ => return None,
    };
    let stride = (ch as usize) * 2;
    let frames = raw.len() / stride;
    if frames == 0 {
        return Some(Vec::new());
    }
    let read_lr = |idx: usize| -> (i32, i32) {
        let off = idx * stride;
        let l = i16::from_le_bytes([raw[off], raw[off + 1]]) as i32;
        let r = if ch == 2 {
            i16::from_le_bytes([raw[off + 2], raw[off + 3]]) as i32
        } else {
            l
        };
        (l, r)
    };
    let mut stereo = Vec::with_capacity(frames * factor * 4);
    for i in 0..frames {
        let (l0, r0) = read_lr(i);
        let (l1, r1) = read_lr((i + 1).min(frames - 1));
        for k in 0..factor {
            let l = ((l0 * (factor - k) as i32 + l1 * k as i32) / factor as i32) as i16;
            let r = ((r0 * (factor - k) as i32 + r1 * k as i32) / factor as i32) as i16;
            stereo.extend_from_slice(&l.to_le_bytes());
            stereo.extend_from_slice(&r.to_le_bytes());
        }
    }
    Some(stereo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_pcm_chunks_pads_tail_to_half_second() {
        assert!(slice_pcm_chunks(&[]).is_empty());
        let one_and_half = vec![7u8; CHUNK_PCM_BYTES + 1234];
        let chunks = slice_pcm_chunks(&one_and_half);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), CHUNK_PCM_BYTES);
        assert_eq!(chunks[1].len(), CHUNK_PCM_BYTES);
        assert_eq!(chunks[1][1233], 7);
        assert_eq!(chunks[1][1234], 0);
    }

    #[test]
    fn fast_wav_decoder_handles_48k_mono_and_stereo() {
        let mut wav = Vec::new();
        let samples = 100usize;
        let data_len = (samples * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&(48_000u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..samples {
            wav.extend_from_slice(&(i as i16).to_le_bytes());
        }
        let stereo = try_fast_wav_to_48k_stereo(&wav).unwrap();
        assert_eq!(stereo.len(), samples * 4);
        assert_eq!(&stereo[4..6], &1i16.to_le_bytes());
        assert_eq!(&stereo[6..8], &1i16.to_le_bytes());
    }

    #[test]
    fn fast_wav_decoder_upsamples_24k_tts_wav_to_48k_stereo() {
        let mut wav = Vec::new();
        let samples = 4usize;
        let data_len = (samples * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&(24_000u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in [0i16, 1000, 2000, 2000] {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let stereo = try_fast_wav_to_48k_stereo(&wav).unwrap();
        assert_eq!(stereo.len(), samples * 2 * 4);
        let at = |f: usize| i16::from_le_bytes([stereo[f * 4], stereo[f * 4 + 1]]);
        assert_eq!([at(0), at(1), at(2), at(3), at(4)], [0, 500, 1000, 1500, 2000]);
    }

    #[test]
    fn dual_gpu_coexistence_does_not_pause_llm_on_other_gpu() {
        let cfg = Json::obj([
            ("llm", Json::obj([("devices", Json::Arr(vec![Json::Int(0)]))])),
            ("media", Json::obj([("llm_policy", Json::str("auto"))])),
        ]);
        assert!(avatar_conflicts_with_llm(&cfg, 0));
        assert!(!avatar_conflicts_with_llm(&cfg, 1));
    }

    #[test]
    fn streaming_24k_upsampler_interpolates_seamlessly_across_chunks() {
        let mut prev = None;
        let c1: Vec<u8> = [0i16, 1000].into_iter().flat_map(i16::to_le_bytes).collect();
        let c2: Vec<u8> = [2000i16, 2000].into_iter().flat_map(i16::to_le_bytes).collect();
        let mut out = upsample_24k_mono_to_48k_stereo(&c1, &mut prev);
        out.extend(upsample_24k_mono_to_48k_stereo(&c2, &mut prev));
        assert_eq!(out.len(), 4 * 2 * 4);
        let at = |f: usize| i16::from_le_bytes([out[f * 4], out[f * 4 + 1]]);
        assert_eq!([at(0), at(1), at(2), at(3), at(4), at(5)], [0, 0, 500, 1000, 1500, 2000]);
        assert_eq!(split_audio_data_url("data:audio/mpeg;base64,QUJD"), ("QUJD", "mp3"));
        assert_eq!(split_audio_data_url("data:audio/wav;base64,QUJD"), ("QUJD", "wav"));
        assert_eq!(split_audio_data_url("data:audio/ogg;base64,QUJD"), ("QUJD", "ogg"));
    }

    #[test]
    fn plain_text_uses_cpu_but_gateway_voice_controls_still_work() {
        let request = |s: &str| Json::parse(s.as_bytes()).unwrap();
        assert!(use_tts_computer(&request(r#"{"text":"Hi."}"#)));
        assert!(use_tts_computer(&request(r#"{"voice_gender":"male","voice_mode":"neural"}"#)));
        assert!(!use_tts_computer(&request(r#"{"voice":"alloy"}"#)));
        assert!(!use_tts_computer(&request(r#"{"voice_audio":"clone"}"#)));
        assert!(!use_tts_computer(&request(r#"{"tts_engine":"qwen3_tts"}"#)));
        assert!(use_tts_computer(&request(r#"{"tts_engine":"tts_computer","voice":"male"}"#)));
    }

    #[test]
    fn calibration_script_covers_all_11_visemes_without_truncation() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let asset = "tts/overlays/neural.ttsn";
        let overlay = std::fs::read(root.join("../../../../examples/avatar-studio").join(asset))
            .or_else(|_| std::fs::read(root.join("../../ui").join(asset)))
            .unwrap();
        for voice in [tts::VoiceConfig::female(), tts::VoiceConfig::male()] {
            let mut engine = tts::TTS::new(voice);
            engine.load_overlay(&overlay).unwrap();
            let speech = engine.speak(CALIBRATION_TEXT);
            let chunks = speech.samples.len().div_ceil(12_000);
            assert!((4..=10).contains(&chunks), "calibration needs {chunks} half-second chunks");
            let labels = AvatarManager::speech_visemes(&speech, chunks, 0.0);
            let mut counts = [0usize; 12];
            for label in labels {
                counts[label as usize] += 1;
            }
            assert!(counts[1..].iter().all(|&n| n >= 2), "viseme counts {counts:?}");
        }
    }

    /// A plugin folder of its own with one model of each generator and no weights.
    fn quiet_env(name: &str) -> PluginEnv {
        let root = std::env::temp_dir().join(random_id(&format!("oaiy-avatar-{name}-")));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), br#"{"default_model":"right","models":{"left":{"generator":"vidu"},"right":{"generator":"longcat"}}}"#).unwrap();
        PluginEnv {
            plugin_dir: root.clone(),
            data_dir: root.clone(),
            config_root: root,
            config_path: None,
            models_dir: None,
            engines_dir: None,
            gateway: None,
            gpu_broker: None,
        }
    }

    #[test]
    fn an_untrusted_caller_cannot_name_a_file_on_this_computer() {
        let env = quiet_env("paths");
        let photo = env.plugin_dir.join("portrait.png");
        std::fs::write(&photo, b"private").unwrap();
        let long = format!("C:/{}/portrait.png", "x".repeat(600));
        let paths = ["portrait.png", "private", "x/../../a.png", "x\\..\\a.png", "\\\\server\\share\\a.png", "//server/share/a.png",
            "file:///C:/a.png", "data:x", "data:C:/a.png", "data:image/png;base64,", "data:image/png;base64,C:/a.png", "DATA:image/png;base64,AA==", long.as_str()];
        let good = "data:image/png;base64,iVBORw0KGgo=";
        let mgr = Arc::new(AvatarManager::new(env, Arc::new(LogRing::new(16))));
        let clip = |portrait: &str, audio: &str, reference: &str, trusted: bool| {
            let body = Json::obj([
                ("model", Json::str("left")),
                ("portrait", Json::str(portrait)),
                ("audio", Json::str(audio)),
                ("references", Json::Arr(vec![Json::str(reference)])),
            ]);
            avatar_clip_request(&mgr.env, &mgr.env.data_dir, &body, trusted)
        };
        for path in paths {
            // What reaches the worker never names a file: refused, or bytes in a data: URL.
            for (field, res) in [
                ("portrait", clip(path, good, good, false)),
                ("audio", clip(good, path, good, false)),
                ("references", clip(good, good, path, false)),
            ] {
                match res {
                    Err(e) => assert!(e.contains("data: URL"), "{field} {path}: {e}"),
                    Ok((_, req, ..)) => {
                        let sent = req.get(field).unwrap();
                        let sent = sent.as_array().map_or(sent, |a| &a[0]).as_str().unwrap();
                        assert!(sent.starts_with("data:") && sent.contains(";base64,") && !sent.contains(path), "{field} {path}: {sent}");
                    }
                }
            }
            let ask = Json::obj([("model", Json::str("left")), ("portrait", Json::str(path)), ("render_mode", Json::str("live"))]);
            if path != "private" {
                assert_eq!(mgr.submit_bake_pack_job(&ask, "", false).unwrap_err().0, 400, "pack {path}");
                assert_eq!(mgr.start_session(&ask, "", false).unwrap_err().0, 400, "session {path}");
            }
        }
        // Raw base64 is still a picture, and Studio's own page may still name a file.
        let (_, req, ..) = clip("iVBORw0KGgo=", good, good, false).unwrap();
        assert_eq!(str_or(&req, "portrait", ""), good);
        let (_, req, ..) = clip(&photo.to_string_lossy(), good, "portrait.png", true).unwrap();
        assert_eq!(str_or(&req, "portrait", ""), photo.to_string_lossy());
        let _ = std::fs::remove_dir_all(&mgr.env.plugin_dir);
    }

    #[test]
    fn speech_longer_than_the_queue_waits_for_room_and_loses_nothing() {
        // The gateway makes 130 seconds of speech at once, ten more than the queue holds.
        let seconds = 130;
        let pcm: Vec<u8> = (0..24_000 * seconds).flat_map(|i| ((i % 30_011) as i16).to_le_bytes()).collect();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = listener.local_addr().unwrap().to_string();
        let body = pcm.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                oaiy_engine::http::serve(stream, |_, w| {
                    oaiy_engine::http::respond(w, 200, "audio/pcm", &body, true)?;
                    Ok(true)
                });
            }
        });
        let mut env = quiet_env("speech");
        env.gateway = Some((gateway, String::new()));
        let pack = env.plugin_dir.join("packs/pack_a");
        std::fs::create_dir_all(&pack).unwrap();
        let mut frames = avatar_pack::PACK_MAGIC_V1.to_vec();
        for v in [448u32, 256, 24, 2, 12, 6, 12] {
            frames.extend_from_slice(&v.to_le_bytes());
        }
        for i in 0..(2 * 12 + 5 * 12) {
            frames.extend_from_slice(&5u32.to_le_bytes());
            frames.extend_from_slice(&[0xFF, 0xD8, i, 0xFF, 0xD9]);
        }
        std::fs::write(pack.join("frames.bin"), &frames).unwrap();
        let mgr = Arc::new(AvatarManager::new(env, Arc::new(LogRing::new(16))));
        let started = mgr.start_session(&Json::parse(br#"{"pack_id":"pack_a"}"#).unwrap(), "", false).unwrap();
        let id = str_or(&started, "id", "").to_string();
        // End the playback thread and play here, so the test need not take 130 seconds.
        let session = mgr.find_session(&id).unwrap();
        mgr.end_session(&id).unwrap();
        while mgr.find_session(&id).is_some() {
            thread::sleep(Duration::from_millis(5));
        }
        session.lock().unwrap().stop_requested = false;
        mgr.inner.lock().unwrap().session = Some(Arc::clone(&session));

        let speaker = Arc::clone(&mgr);
        let sid = id.clone();
        let speech = thread::spawn(move || {
            speaker.speak_streaming_tts(&sid, &Json::parse(br#"{"voice":"alloy"}"#).unwrap(), "A long text.").unwrap().unwrap()
        });
        let mut played: Vec<u8> = Vec::new();
        let mut seen_full = false;
        while !speech.is_finished() || !session.lock().unwrap().audio_queue.is_empty() {
            let mut sg = session.lock().unwrap();
            assert!(sg.audio_queue.len() <= MAX_QUEUED_CHUNKS);
            // Play only once the queue has filled up or everything is in it.
            seen_full |= sg.audio_queue.len() == MAX_QUEUED_CHUNKS;
            if seen_full || speech.is_finished() {
                played.extend(sg.audio_queue.pop_front().unwrap_or_default());
            }
            drop(sg);
            if !speech.is_finished() {
                thread::sleep(Duration::from_millis(2));
            }
        }
        let reply = speech.join().unwrap();
        let mut whole = upsample_24k_mono_to_48k_stereo(&pcm, &mut None);
        whole.resize(whole.len().div_ceil(CHUNK_PCM_BYTES) * CHUNK_PCM_BYTES, 0);
        assert!(seen_full);
        assert_eq!(played.len(), whole.len());
        assert!(played == whole, "every sample, in order");
        assert_eq!(int_or(&reply, "chunks_queued", 0) as usize, whole.len() / CHUNK_PCM_BYTES);

        // Interrupting ends a speech that waits for room.
        let speaker = Arc::clone(&mgr);
        let sid = id.clone();
        let speech = thread::spawn(move || {
            speaker.speak_streaming_tts(&sid, &Json::parse(br#"{"voice":"alloy"}"#).unwrap(), "A long text.").unwrap().unwrap()
        });
        while session.lock().unwrap().audio_queue.len() < MAX_QUEUED_CHUNKS {
            thread::sleep(Duration::from_millis(2));
        }
        mgr.interrupt(&id).unwrap();
        assert!(bool_or(&speech.join().unwrap(), "cancelled", false));
        mgr.shutdown();
        let _ = std::fs::remove_dir_all(&mgr.env.plugin_dir);
    }
}
