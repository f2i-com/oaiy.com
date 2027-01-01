//! Supervision of the language model: OAIY or Fermion as a child process on a
//! private loopback port with a random key. The gateway proxies to it; nothing
//! else can reach it.
//!
//! A separate process rather than a linked library: oaiy-llm-server holds GPU
//! memory that only process exit reliably returns, so stopping it (for a media
//! job that needs its GPU, or after idling) is a kill, and a crash takes down
//! the model, not the studio.


// A graphics card OAIY's own engine cannot reach, through tinygrad's LLM server (macOS only).
pub(crate) mod egpu;
mod fermion;

use crate::config;
use crate::util::{bool_or, int_or, num_or, random_key, str_or, LogRing};
use oaiy_engine::json::Json;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The context oaiy-llm-server last said it opened a model with, in its log ("… loaded in 35.3s (81920 token context)"):
/// the setting, or less where the model's own maximum is less, or where the card holds its cache for fewer positions.
pub(crate) fn context_said(log: &str) -> Option<i64> {
    log.lines().rev().find_map(|l| l.strip_suffix(" token context)")?.rsplit_once('(')?.1.parse().ok())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Stopped,
    Starting,
    Ready,
    Failed,
}

impl State {
    pub(crate) fn name(self) -> &'static str {
        match self {
            State::Stopped => "stopped",
            State::Starting => "starting",
            State::Ready => "ready",
            State::Failed => "failed",
        }
    }
}

struct Inner {
    state: State,
    /// A Fermion child serves one model. A native child can swap GGUF/checkpoint models in-process.
    fermion: bool,
    error: Option<String>,
    child: Option<Child>,
    /// Held open for `--watch-stdin`: when the studio exits, however it exits,
    /// the pipe closes and oaiy-llm-server stops, returning its GPU memory.
    lifeline: Option<std::process::ChildStdin>,
    addr: String,
    key: String,
    /// Bumped on every start and stop, so threads of an older process stand down.
    generation: u64,
    started: Option<Instant>,
    ready_after: Option<f64>,
    /// Stopped by the broker for a media job (and so restarted after it).
    paused: bool,
    /// The model media stopped, which is the one to bring back: not always the default one (a call's, a chat's).
    comes_back: Option<String>,
    /// The plugin it was stopped for, where it was not a media job: it comes back once that one has done with the GPU.
    paused_for: Option<String>,
    /// Asked to start while a media job had its GPU ([`Llm::start_after_media`]): it does after it, also where
    /// `media.resume_llm` has media bring back nothing of its own.
    start_asked: bool,
    last_used: Instant,
    /// When a request was last let in or answered (none since it started): see [`BETWEEN`].
    last_asked: Option<Instant>,
    /// A change of settings that waits until it has answered ([`Llm::stop_for_change`]).
    change: Option<Change>,
    /// Stopped for a change of settings, which starts it again at once: a request waits for that.
    restarting: bool,
    /// Model names served by the running process, default first.
    models: Vec<String>,
    /// The model it holds now: the default when it starts, then the last one asked for.
    resident: Option<String>,
    /// The context the loaded model was opened with, as oaiy-llm-server reported it.
    context: Option<i64>,
    command: String,
    /// The log's last line before this start ([`LogRing::latest`]): what the process says after it is its own.
    log_from: u64,
    /// Requests being answered now ([`Llm::hold`]): never stopped for being idle under one.
    held: usize,
    /// Failures one after another (none since it was last ready), and when the last was: a request does not start a
    /// server that failed again at once ([`retry_after`]).
    failures: u32,
    failed_at: Option<Instant>,
    /// Stopped for good, as the studio stops ([`Llm::close`]): nothing starts it again.
    closed: bool,
}

/// A change of settings the running server was not started with.
struct Change {
    /// The settings before it: what the server runs with.
    from: Json,
    /// It left the default model, and where that runs, as they were: the model in use is the one to start again with.
    same_default: bool,
}

/// How long after a request the server still counts as answering: one is let in ([`Llm::ensure_ready`]) a moment before
/// it holds the server ([`Llm::hold_endpoint`]).
const BETWEEN: Duration = Duration::from_secs(1);

/// How long after a failure a request starts a server again: 5 s, doubled with each failure after it, at most 2 min.
/// A model that cannot load (a missing file, too little memory) was loaded again for every request, each one holding
/// the GPU and the request for the length of a load. A start asked for by name (the page's Start, a change of
/// settings) is not held back.
fn retry_after(failures: u32) -> Duration {
    Duration::from_secs(5u64.saturating_mul(1 << failures.saturating_sub(1).min(5))).min(Duration::from_secs(120))
}

/// What oaiy-llm-server says once it serves, at the address it was given ("serving m at http://127.0.0.1:PORT/v1"):
/// heard from its own output, it is that process that holds the port. The port is chosen by binding one and letting
/// it go, and a program that took it meanwhile could answer `/health` in its place, and be sent the key and the
/// prompts.
fn serving_line(addr: &str) -> String {
    format!(" at http://{addr}/v1")
}

/// One way to start the server: the program and its `--backend`.
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    pub program: PathBuf,
    pub backend: &'static str,
}

/// What `llm.backend` asks of the server: `webgpu`, `cpu`, else `auto` (a GPU through WebGPU when there is one,
/// else the CPU). `cuda`, which a configuration from the CUDA build may still say, is `auto`: the GPU it meant.
pub fn backend(llm: &Json) -> &'static str {
    match str_or(llm, "backend", "auto") {
        "webgpu" => "webgpu",
        "cpu" => "cpu",
        _ => "auto",
    }
}

/// The server programs to try, in order: `llm.server` (`oaiy-llm-server`), then `llm.server_webgpu`
/// (`oaiy-llm-server-webgpu`: the same server, under the name it had while a CUDA build stood beside it, which older
/// configurations and installs still name). The one that is a file comes first; the other is tried only when the
/// first cannot be started.
pub fn launches(llm: &Json, root: &Path) -> Vec<Launch> {
    let backend = backend(llm);
    let server = config::program(root, str_or(llm, "server", "oaiy-llm-server"));
    let other = config::program(root, str_or(llm, "server_webgpu", "oaiy-llm-server-webgpu"));
    let mut programs = vec![server];
    if other != programs[0] {
        if other.is_file() && !programs[0].is_file() {
            programs.insert(0, other);
        } else {
            programs.push(other);
        }
    }
    programs.into_iter().map(|program| Launch { program, backend }).collect()
}

/// The weights the engine may put on the GPU when the configuration does not say (`llm.webgpu_gb`): the
/// largest GPU's memory, less `llm.vram_headroom_gb` and 2 GB for the cache and the work buffers. WebGPU cannot report
/// free memory, so the engine otherwise assumes 8 GiB of any discrete card, and a 27B model ran mostly on the CPU of a
/// 32 GB card. None (the engine's own default) when no GPU says, or the result would be under 4 GB (an integrated GPU,
/// whose memory is the computer's). A GPU whose memory is all of the computer's (`unified`: an Apple-silicon Mac's) is
/// not a card to fill: the engine picks its share of that memory itself.
pub fn auto_webgpu_gb(gpus: &Json, llm: &Json) -> Option<i64> {
    let card = |g: &&Json| g.get("unified").and_then(Json::as_bool) != Some(true);
    let largest_mb = gpus.as_array()?.iter().filter(card).filter_map(|g| g.get("memory_total_mb").and_then(Json::as_i64)).max()?;
    let headroom = int_or(llm, "vram_headroom_gb", 2).max(0);
    let gb = largest_mb / 1024 - headroom - 2;
    (gb >= 4).then_some(gb)
}

pub struct Llm {
    inner: Mutex<Inner>,
    /// Held while a stopped server is killed and waited for, and by a start: a server is not started while the one it
    /// replaces still holds its memory, and the state is not held meanwhile (the page's status, a request asking).
    reap: Mutex<()>,
    changed: Condvar,
    pub log: Arc<LogRing>,
    /// Called before the server starts, whatever starts it ([`Llm::before_start`]).
    before_start: Mutex<Option<Arc<dyn Fn(&Json, Option<&str>) + Send + Sync>>>,
}

/// A request's hold on the server ([`Llm::hold`]).
pub struct Held<'a>(&'a Llm);

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut g = self.0.lock();
        g.held = g.held.saturating_sub(1);
        g.last_used = Instant::now();
        g.last_asked = Some(g.last_used);
    }
}

/// The server stopped for a change of settings ([`Llm::stop_for_change`]): requests wait until this is dropped, by when
/// whoever has it has started the server again, or chosen not to.
pub(crate) struct Restarting<'a> {
    llm: &'a Llm,
    /// The model to start again with: the one it held, or none (the default) where the change was of the default.
    pub model: Option<String>,
}

impl Drop for Restarting<'_> {
    fn drop(&mut self) {
        self.llm.lock().restarting = false;
        self.llm.changed.notify_all();
    }
}

/// Where a running server can be reached.
#[derive(Clone, Debug)]
pub struct Endpoint {
    pub addr: String,
    pub key: String,
}

fn free_port() -> Result<u16, String> {
    // Bind port 0, read the port the OS picked, release it for the child. The
    // window between is small, and a clash shows up as a failed start.
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    l.local_addr().map(|a| a.port()).map_err(|e| e.to_string())
}

/// The oaiy-llm-server command line for the `llm` section. `root` resolves relative paths.
/// The language model chosen in Engines (`default_model`), or the first enabled one where none is.
pub fn default_model(llm: &Json) -> String {
    let d = str_or(llm, "default_model", "").trim();
    if !d.is_empty() {
        return d.to_string();
    }
    llm.get("models").and_then(Json::as_array).and_then(|m| m.iter().find(|m| bool_or(m, "enabled", true))).map(|m| str_or(m, "name", "").to_string()).unwrap_or_default()
}

pub(crate) fn is_neutrino(model: &Json) -> bool {
    crate::models::neutrino::is_model(Path::new(str_or(model, "path", "")))
}

fn enabled_model<'a>(llm: &'a Json, name: &str) -> Option<&'a Json> {
    llm.get("models")?.as_array()?.iter().find(|m| bool_or(m, "enabled", true) && str_or(m, "name", "") == name)
}

/// The native Fermion runtime uses one device, with a model's own choice taking priority.
fn fermion_settings(llm: &Json, m: &Json) -> (u32, Option<u32>) {
    let first = |j: &Json| j.get("devices")?.as_array()?.first()?.as_i64().and_then(|n| u32::try_from(n).ok());
    let ctx = match int_or(llm, "ctx", 0) {
        0 => 32768,
        n => n.clamp(2048, 131072) as u32,
    };
    (ctx, first(m).or_else(|| first(llm)))
}

/// Whether this computer's engine holds a model ahead of time: the default model ([`default_model`]), where it runs
/// here. Not where it is set to run on the eGPU (and that is switched on), whose server holds it: one model is loaded
/// at a time, on the card or here, never one on each (a 24 GB Mac held a model of its own in its memory beside the
/// card's for nothing). Then nothing starts this engine ahead of time (at launch, after a change of settings, after
/// media jobs); a request for a model of its own, or one the eGPU cannot answer, still does ([`Llm::ensure_ready`]).
pub fn holds_a_model(llm: &Json) -> bool {
    !crate::llm::egpu::enabled(llm) || !crate::llm::egpu::assigned(llm, &default_model(llm))
}

/// What a start, or a request, is told where no language model is set up (none, or none switched on).
pub const NO_MODEL: &str = "There is no language model yet: get one under Get models, or add a model file under Models.";

/// What the log says when [`holds_a_model`] is false and the engine is left stopped.
pub const ALL_ON_EGPU: &str = "the language model runs on the eGPU: this computer's engine starts only for a request for a model of its own, or one the eGPU cannot answer";

/// What a request for `name` is told by a running server that was started without it, which runs `models`
/// ([`Llm::ensure_ready`]).
fn not_started_with(name: &str, models: &[String]) -> String {
    format!(
        "{name} is not loaded on this computer: its engine runs {} and was started without {name}, and it is not restarted for one request (one model is loaded at a time, and that would unload the one it holds)",
        models.join(", ")
    )
}

/// What a request for `name` is told by a server that answers somebody, and starts with the settings that have `name`
/// once it has ([`Llm::stop_for_change`]).
fn starts_with_it_later(name: &str) -> String {
    format!("{name} is not loaded yet: the language model is answering, and starts again with the changed settings once it is done. Try again then, or press Restart in Engines to do it now")
}

/// What a start of the language model is told once the studio has stopped ([`Llm::close`]).
const CLOSED: &str = "the studio is stopping: the language model is not started again";

/// Inputs which require a restart. Check both the default and the running model as they can
/// belong to different processes. A runtime never receives arguments intended for the other.
#[derive(PartialEq)]
pub(crate) enum LaunchSettings {
    Native(Vec<String>),
    Fermion { name: String, path: PathBuf, ctx: u32, gpu: Option<u32>, draft: bool },
}

pub(crate) fn launch_settings(llm: &Json, root: &Path, first: Option<&str>) -> Option<LaunchSettings> {
    let models = ordered_models(llm, first).ok()?;
    let m = models[0];
    if is_neutrino(m) {
        let (ctx, gpu) = fermion_settings(llm, m);
        return Some(LaunchSettings::Fermion {
            name: str_or(m, "name", "").to_string(),
            path: config::resolve(root, str_or(m, "path", "")),
            ctx, gpu, draft: bool_or(m, "speculative", true),
        });
    }
    Some(LaunchSettings::Native(native_arguments(llm, root, 0, true, models).0))
}

#[cfg(test)]
pub fn arguments(llm: &Json, root: &Path, port: u16, local_images: bool) -> Result<(Vec<String>, Vec<String>), String> {
    arguments_for(llm, root, port, local_images, None)
}

/// The command line for an OAIY server, including one run on an eGPU.
pub fn arguments_for(llm: &Json, root: &Path, port: u16, local_images: bool, first: Option<&str>) -> Result<(Vec<String>, Vec<String>), String> {
    let ordered = ordered_models(llm, first)?;
    if is_neutrino(ordered[0]) {
        return Err("Neutrino-2 requires the Fermion runtime.".into());
    }
    Ok(native_arguments(llm, root, port, local_images, ordered))
}

/// Choose the runtime from the file, independent of the model's user-editable name or GGUF backend.
///
/// The server loads its first model at once and the others when they are asked for. That first one is `first` where
/// it names an enabled model, else the default. A default that is set to run on the eGPU (macOS, `crate::llm::egpu`) is
/// tinygrad's server's to hold, so the first model that is not is loaded here instead: a 24 GB Mac has no room to
/// load a 27B beside the card for nothing.
fn ordered_models<'a>(llm: &'a Json, first: Option<&str>) -> Result<Vec<&'a Json>, String> {
    let models: Vec<&Json> = llm
        .get("models")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|m| bool_or(m, "enabled", true))
        .collect();
    if models.is_empty() {
        return Err(NO_MODEL.into());
    }
    let default = str_or(llm, "default_model", "");
    let named = |name: &str| models.iter().position(|m| str_or(m, "name", "") == name);
    let here = |i: &usize| !crate::llm::egpu::assigned(llm, str_or(models[*i], "name", ""));
    let primary = first.and_then(named).or_else(|| named(default).filter(here)).or_else(|| (0..models.len()).find(here)).or_else(|| named(default)).unwrap_or(0);
    // (the models set to the eGPU are its server's: offered here too, a request naming one would load it on this
    // computer beside the card's copy, 21 GB of a 24 GB Mac for a 35B. Only a model asked for first, where the card
    // does not answer, is loaded here)
    let mut ordered = vec![models[primary]];
    if !is_neutrino(models[primary]) {
        ordered.extend(models.iter().enumerate().filter(|(i, m)| *i != primary && here(i) && !is_neutrino(m)).map(|(_, m)| *m));
    }
    Ok(ordered)
}

fn native_arguments(llm: &Json, root: &Path, port: u16, local_images: bool, ordered: Vec<&Json>) -> (Vec<String>, Vec<String>) {
    let path = |m: &Json, key: &str| config::resolve(root, str_or(m, key, "")).to_string_lossy().into_owned();
    let mut a: Vec<String> = Vec::new();
    let mut push = |k: &str, v: String| {
        a.push(k.into());
        a.push(v);
    };
    push("--model", path(ordered[0], "path"));
    push("--name", str_or(ordered[0], "name", "model").into());
    for m in &ordered[1..] {
        push("--also", format!("{}={}", str_or(m, "name", ""), path(m, "path")));
    }
    for m in &ordered {
        let name = str_or(m, "name", "");
        if !str_or(m, "vision_projector", "").trim().is_empty() {
            push("--vision-projector", format!("{name}={}", path(m, "vision_projector")));
        }
        // Drafting with its multi-token-prediction layer (a Qwen3.5 GGUF with one), where ticked.
        if bool_or(m, "mtp", false) {
            push("--mtp", name.into());
        }
        // Its own GPUs (a model too big for one), instead of the LLM's `devices`.
        let own: Vec<String> = m.get("devices").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|d| d.to_string()).collect();
        if !own.is_empty() {
            push("--devices-for", format!("{name}={}", own.join(",")));
        }
        if !str_or(m, "lora", "").trim().is_empty() {
            push("--lora", format!("{name}={}", path(m, "lora")));
            // How strongly it applies: 1 (as trained) unless set.
            let strength = m.get("lora_strength").and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())));
            if let Some(s) = strength.filter(|s| s.is_finite() && *s != 1.0) {
                push("--lora-strength", format!("{name}={s}"));
            }
        }
        // More LoRAs (`loras`: [{path, strength}] or paths), stacked with it, each at its own strength.
        for l in m.get("loras").and_then(Json::as_array).into_iter().flatten() {
            let (file, strength) = match l {
                Json::Str(p) => (Some(p.as_str()), None),
                _ => (l.get("path").and_then(Json::as_str), l.get("strength").and_then(Json::as_f64)),
            };
            let Some(file) = file.map(str::trim).filter(|p| !p.is_empty()) else { continue };
            let file = config::resolve(root, file).to_string_lossy().into_owned();
            push("--lora", match strength.filter(|s| s.is_finite() && *s != 1.0) {
                Some(s) => format!("{name}={file}@{s}"),
                None => format!("{name}={file}"),
            });
        }
    }
    push("--host", "127.0.0.1".into());
    push("--port", port.to_string());
    push("--ctx", match int_or(llm, "ctx", 0) { 0 => "auto".into(), n => n.to_string() });
    push("--max-tokens", int_or(llm, "max_tokens", 8192).to_string());
    push("--temperature", num_or(llm, "temperature", 0.6).to_string());
    push("--top-p", num_or(llm, "top_p", 0.95).to_string());
    // Against a reply that loops on a phrase (prose only; not thinking or tool calls).
    let repeat = num_or(llm, "repeat_penalty", 1.0);
    if repeat > 1.0 {
        push("--repeat-penalty", repeat.clamp(1.0, 2.0).to_string());
    }
    // Unset: every core the machine has (oaiy-llm-server's 24 suits one machine only).
    let cores = std::thread::available_parallelism().map_or(8, |n| n.get()) as i64;
    push("--cpu-threads", llm.get("cpu_threads").and_then(Json::as_i64).unwrap_or(cores).to_string());
    push("--vram-headroom-gb", num_or(llm, "vram_headroom_gb", 2.0).to_string());
    // Off whatever the host: anything that can reach the gateway (a web page
    // included) could otherwise have the vision model read this machine's files.
    let _ = local_images;
    push("--local-images", "off".into());
    if int_or(llm, "ram_gb", 0) > 0 {
        push("--ram-gb", int_or(llm, "ram_gb", 0).to_string());
    }
    let devices: Vec<String> = llm.get("devices").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|d| d.to_string()).collect();
    if !devices.is_empty() {
        push("--devices", devices.join(","));
    }
    if bool_or(llm, "prompt_cache", true) {
        push("--prompt-cache", root.join("cache").join("prompt-states").to_string_lossy().into_owned());
        push("--prompt-cache-gb", num_or(llm, "prompt_cache_gb", 4.0).to_string());
        // DeepSeek-V4.1's experts' counts of uses, kept with what else the server keeps between runs: its next start
        // reads the most used first, onto the GPUs and then into RAM (no other model reads it).
        push("--usage", root.join("cache").join("expert-usage.bin").to_string_lossy().into_owned());
    }
    // Host RAM where Qwen3.8-Flash-Next sets aside the conversation another displaces (it keeps one
    // on the GPUs and nothing on disk); 0 = off. Passed only when `park_gb` is set: otherwise the
    // server's own default (8 GB) applies, and a server from before the option, which refuses the
    // flag, still starts.
    if let Some(gb) = llm.get("park_gb").and_then(Json::as_f64).filter(|gb| gb.is_finite()) {
        push("--park-gb", gb.max(0.0).to_string());
    }
    a.push("--watch-stdin".into());
    if bool_or(llm, "thinking", false) {
        a.push("--thinking".into());
    }
    if !bool_or(llm, "vision", true) {
        a.push("--no-vision".into());
    }
    for extra in llm.get("extra_args").and_then(Json::as_array).unwrap_or(&[]) {
        if let Some(s) = extra.as_str() {
            a.push(s.into());
        }
    }
    let names = ordered.iter().map(|m| str_or(m, "name", "").to_string()).collect();
    (a, names)
}

impl Llm {
    pub fn new() -> Llm {
        Llm {
            inner: Mutex::new(Inner {
                state: State::Stopped,
                fermion: false,
                error: None,
                child: None,
                lifeline: None,
                addr: String::new(),
                key: String::new(),
                generation: 0,
                started: None,
                ready_after: None,
                paused: false,
                comes_back: None,
                paused_for: None,
                start_asked: false,
                last_used: Instant::now(),
                last_asked: None,
                change: None,
                restarting: false,
                models: Vec::new(),
                resident: None,
                context: None,
                command: String::new(),
                log_from: 0,
                held: 0,
                failures: 0,
                failed_at: None,
                closed: false,
            }),
            reap: Mutex::new(()),
            changed: Condvar::new(),
            log: Arc::new(LogRing::new(2000)),
            before_start: Mutex::new(None),
        }
    }

    /// `f` called before the server starts, whatever starts it (a chat, the page, a configuration's change, media's
    /// end): what holds the GPU it will want let go first (a picture worker kept between pictures, `media`).
    pub fn before_start(&self, f: impl Fn(&Json, Option<&str>) + Send + Sync + 'static) {
        *self.before_start.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(f));
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn state(&self) -> State {
        self.lock().state
    }

    pub fn is_running(&self) -> bool {
        matches!(self.lock().state, State::Starting | State::Ready)
    }

    pub fn touch(&self) {
        self.lock().last_used = Instant::now();
    }

    /// A request being answered: the server is not stopped for being idle while it is (a long reply updates nothing
    /// until it ends), and is used as of when it ends.
    pub fn hold(&self) -> Held<'_> {
        self.lock().held += 1;
        Held(self)
    }

    /// Hold exactly the process we waited for. A simultaneous model switch may have replaced it.
    pub(crate) fn hold_endpoint(&self, ep: &Endpoint) -> Option<(Held<'_>, bool)> {
        let mut g = self.lock();
        if g.state != State::Ready || g.addr != ep.addr || g.key != ep.key {
            return None;
        }
        g.held += 1;
        Some((Held(self), g.fermion))
    }

    /// Switching between native and Fermion requires a new process. Never kill a load or another
    /// caller's reply to do this. Same-runtime GGUF switches remain oaiy-llm-server's responsibility.
    pub(crate) fn prepare_runtime(&self, llm: &Json, name: &str) -> Result<(), String> {
        let Some(model) = enabled_model(llm, name) else { return Ok(()) };
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let child = {
            let mut g = self.lock();
            if g.state == State::Failed && g.fermion != is_neutrino(model) {
                // A failed install must not block the other runtime's next start.
                g.failures = 0;
                g.failed_at = None;
            }
            if !matches!(g.state, State::Starting | State::Ready)
                || g.models.iter().any(|n| n == name)
                || (!g.fermion && !is_neutrino(model))
            {
                return Ok(());
            }
            if g.held > 0 || g.state == State::Starting {
                return Err(format!("Wait for the current model to finish loading or answering before switching to {name}."));
            }
            Self::halt(&mut g)
        };
        self.changed.notify_all();
        self.end(child);
        Ok(())
    }

    pub fn idle_for(&self) -> Duration {
        self.lock().last_used.elapsed()
    }

    /// Stopped for a media job or a plugin, and to be brought back.
    pub fn paused(&self) -> bool {
        self.lock().paused
    }

    /// [`Llm::paused`] for a media job, which brings it back.
    pub fn paused_for_media(&self) -> bool {
        let g = self.lock();
        g.paused && g.paused_for.is_none()
    }

    /// The plugin it was stopped for, and waits for.
    pub fn paused_for(&self) -> Option<String> {
        let g = self.lock();
        g.paused_for.clone().filter(|_| g.paused)
    }

    /// Whether it was asked to start while a media job had its GPU ([`Llm::start_after_media`]).
    pub fn start_asked(&self) -> bool {
        self.lock().start_asked
    }

    /// (which model comes back is forgotten with it: the default one does, unless `pause_for_media` says otherwise)
    pub fn set_paused(&self, paused: bool) {
        Self::pause(&mut self.lock(), paused, None, None);
    }

    fn pause(g: &mut Inner, paused: bool, comes_back: Option<String>, paused_for: Option<String>) {
        g.paused = paused;
        g.comes_back = comes_back;
        g.paused_for = paused_for;
        g.start_asked = false;
    }

    /// Stopped for a media job on its GPU, to be brought back by [`Llm::start_again`] with the model it holds now.
    pub fn pause_for_media(&self) {
        self.stop_to_return(None);
    }

    /// Stopped for `plugin`, which needs its GPU, to be brought back the same way once that one has done with it.
    pub fn pause_for_plugin(&self, plugin: &str) {
        self.stop_to_return(Some(plugin.to_string()));
    }

    fn stop_to_return(&self, plugin: Option<String>) {
        // (another default chosen in settings that wait to be taken is the one that comes back)
        let held = self.resident().filter(|_| self.lock().change.as_ref().is_none_or(|c| c.same_default));
        self.stop();
        Self::pause(&mut self.lock(), true, held, plugin);
    }

    /// Left to media, whose job has the GPU it would load on: started once the queue is empty, with `held` or the
    /// default model.
    pub fn start_after_media(&self, held: Option<String>) {
        let mut g = self.lock();
        Self::pause(&mut g, true, held, None);
        g.start_asked = true;
    }

    /// The model that comes back once what it was stopped for is done, where it is not the default one.
    pub fn comes_back(&self) -> Option<String> {
        self.lock().comes_back.clone()
    }

    /// `held`, or the default model, is what comes back instead, after what it was stopped for.
    pub(crate) fn set_comes_back(&self, held: Option<String>) {
        self.lock().comes_back = held;
    }

    /// Paused no more, and started as it was when media stopped it, or with the default model where that one is there no
    /// more or another was chosen meanwhile.
    pub fn start_again(self: &Arc<Self>, cfg: &Json, root: &Path) -> Result<(), String> {
        let held = self.comes_back();
        self.set_paused(false);
        self.start_with(cfg, root, held.as_deref())
    }

    /// [`Llm::start`] with the model it had, `held`, or with the default one where there is none or that one is gone.
    pub fn start_with(self: &Arc<Self>, cfg: &Json, root: &Path, held: Option<&str>) -> Result<(), String> {
        // (one given to the eGPU meanwhile is not loaded beside the card's copy)
        let held = held.filter(|name| !cfg.get("llm").is_some_and(|llm| egpu::assigned(llm, name)));
        self.start_for(cfg, root, held)
    }

    pub fn endpoint(&self) -> Option<Endpoint> {
        let g = self.lock();
        (g.state == State::Ready).then(|| Endpoint { addr: g.addr.clone(), key: g.key.clone() })
    }

    pub fn models(&self) -> Vec<String> {
        self.lock().models.clone()
    }

    /// A server that is already there (a test's stand-in), taken as this one's, ready.
    #[cfg(test)]
    pub(crate) fn adopt(&self, addr: &str, key: &str) {
        let mut g = self.lock();
        g.addr = addr.into();
        g.key = key.into();
        g.state = State::Ready;
    }

    /// [`Llm::adopt`], started with `models` (the first one held), as a real start records them.
    #[cfg(test)]
    pub(crate) fn adopt_serving(&self, addr: &str, key: &str, models: &[&str]) {
        self.adopt(addr, key);
        let mut g = self.lock();
        g.models = models.iter().map(|m| m.to_string()).collect();
        g.resident = g.models.first().cloned();
    }

    /// Start the server for `cfg` (the whole configuration) unless it runs.
    pub fn start(self: &Arc<Self>, cfg: &Json, root: &Path) -> Result<(), String> {
        self.start_for(cfg, root, None)
    }

    /// [`Llm::start`], loading `first` (the model a request is waiting for) as it starts.
    fn start_for(self: &Arc<Self>, cfg: &Json, root: &Path, first: Option<&str>) -> Result<(), String> {
        let llm = cfg.get("llm").ok_or("no llm section")?;
        if !bool_or(llm, "enabled", true) {
            return Err("the LLM is disabled in the configuration".into());
        }
        if self.lock().closed {
            return Err(CLOSED.into());
        }
        if self.is_running() {
            return Ok(());
        }
        let hook = self.before_start.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(f) = hook {
            f(cfg, first);
        }
        let ordered = ordered_models(llm, first)?;
        let fermion = Some(ordered[0]).filter(|m| is_neutrino(m));
        // (the GPUs asked before the lock is taken: nvidia-smi can take seconds, and the page's status waited on it)
        let webgpu_gb = if fermion.is_some() { None } else {
            llm.get("webgpu_gb").and_then(Json::as_i64).filter(|n| *n > 0).or_else(|| auto_webgpu_gb(&crate::system::System::new().gpus(), llm))
        };
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let mut g = self.lock();
        // (asked again under the locks `close` takes: a start that began as the studio stopped starts nothing after it)
        if g.closed {
            return Err(CLOSED.into());
        }
        if matches!(g.state, State::Starting | State::Ready) {
            return Ok(());
        }
        let port = free_port()?;
        let key = random_key("sk-studio-");
        let gateway_host = cfg.get("gateway").map_or("127.0.0.1", |g| str_or(g, "host", "127.0.0.1"));
        let loopback = gateway_host == "localhost" || gateway_host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
        let private = cfg.get("privacy").is_some_and(|p| bool_or(p, "incognito", false));
        g.log_from = self.log.latest();
        g.fermion = fermion.is_some();
        let names;
        let started = if let Some(m) = fermion {
            names = vec![str_or(m, "name", "").to_string()];
            let weights = config::resolve(root, str_or(m, "path", ""));
            let (ctx, gpu) = fermion_settings(llm, m);
            let shown = format!("Fermion Neutrino-2 · {} · {ctx} tokens · {}", weights.display(),
                gpu.map_or_else(|| "default device".to_string(), |d| format!("GPU {d}")));
            crate::models::neutrino::validate(&weights)
                .and_then(|()| fermion::command(&weights, port, &key, ctx, gpu, private))
                .and_then(|mut cmd| {
                    if !bool_or(m, "speculative", true) {
                        cmd.env("OAIY_FERMION_DRAFT", "off");
                    }
                    self.spawn(cmd, shown)
                })
        } else {
            let (mut args, native_names) = native_arguments(llm, root, port, loopback, ordered);
            names = native_names;
            if let Some(gb) = webgpu_gb {
                args.push("--webgpu-gb".into());
                args.push(gb.to_string());
            }
            if private {
                args.push("--incognito".into());
            }
            let mut errors = Vec::new();
            launches(llm, root).into_iter().find_map(|launch| {
                let command = server_command(&launch, &args, &key, root);
                let shown = format!("{} {} --backend {}", launch.program.display(), args.join(" "), launch.backend);
                self.spawn(command, shown).map_err(|e| errors.push(e)).ok()
            }).ok_or_else(|| format!("could not start the LLM server: {} (build oaiy-llm-server or oaiy-llm-server-webgpu, or set llm.server)", errors.join("; ")))
        };
        let (mut child, shown) = match started {
            Ok(pair) => pair,
            Err(msg) => {
                g.state = State::Failed;
                g.command.clear();
                g.error = Some(msg.clone());
                g.failures += 1;
                g.failed_at = Some(Instant::now());
                self.changed.notify_all();
                return Err(msg);
            }
        };
        g.command = shown;
        g.generation += 1;
        let generation = g.generation;
        g.lifeline = child.stdin.take();
        g.child = Some(child);
        g.addr = format!("127.0.0.1:{port}");
        g.key = key;
        g.state = State::Starting;
        g.error = None;
        g.started = Some(Instant::now());
        g.ready_after = None;
        g.context = None;
        // oaiy-llm-server loads its default model as it starts.
        g.resident = names.first().cloned();
        g.models = names;
        g.last_used = Instant::now();
        g.last_asked = None;
        // (it runs again, whatever started it: nothing is left to bring back)
        Self::pause(&mut g, false, None, None);
        drop(g);
        self.changed.notify_all();
        let this = Arc::clone(self);
        std::thread::Builder::new()
            .name("llm-watch".into())
            .spawn(move || Arc::clone(&this).watch(generation))
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Start one launch: the process with piped output (read into the log) and
    /// the stdin lifeline. Returns the child and the command line shown in logs.
    fn spawn(&self, mut command: std::process::Command, shown: String) -> Result<(Child, String), String> {
        self.log.push(format!("studio: starting {shown}"));
        let mut child = command.spawn().map_err(|e| format!("{}: {e}", command.get_program().to_string_lossy()))?;
        for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn Read + Send>), child.stderr.take().map(|p| Box::new(p) as Box<dyn Read + Send>)].into_iter().flatten() {
            let log = Arc::clone(&self.log);
            std::thread::spawn(move || {
                // Bytes, not text: a line that is not UTF-8 (a driver's, a path's) must not end the reading, or the
                // pipe fills and the server blocks on its next word. A line with no end is passed on in pieces.
                let (mut reader, mut line) = (BufReader::new(pipe), Vec::new());
                while reader.by_ref().take(16 << 10).read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                    let text = String::from_utf8_lossy(&line);
                    // The private server disables Fermion's browser UI. Its stock banner
                    // otherwise points users at a dead page and a protected backend port.
                    if !text.starts_with("[fermion] Studio UI") && !text.starts_with("[fermion] OpenAI API") {
                        log.push(text.trim_end_matches(['\r', '\n']).to_string());
                    }
                    line.clear();
                }
            });
        }
        Ok((child, shown))
    }

    /// Wait for the process to answer `/health` (which it does once its model has
    /// loaded), then keep watching for an exit nobody asked for.
    fn watch(self: Arc<Self>, generation: u64) {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let (addr, ready, from) = {
                let mut g = self.lock();
                if g.generation != generation {
                    return;
                }
                let exited = g.child.as_mut().and_then(|c| c.try_wait().ok().flatten());
                if let Some(status) = exited {
                    g.child = None;
                    g.lifeline = None;
                    g.state = State::Failed;
                    g.failures += 1;
                    g.failed_at = Some(Instant::now());
                    // (the next start is with the settings as they are by then)
                    g.change = None;
                    let tail = self.log.tail(12);
                    let runtime = if g.fermion { "Fermion Neutrino-2" } else { "oaiy-llm-server" };
                    g.error = Some(format!("{runtime} exited ({status}):\n{tail}"));
                    self.log.push(format!("studio: {runtime} exited ({status})"));
                    self.changed.notify_all();
                    return;
                }
                (g.addr.clone(), g.state == State::Ready, g.log_from)
            };
            if ready {
                continue;
            }
            // (its own word that it serves at this address first, then `/health`: see `serving_line`)
            let ok = self.log.said_since(from, &serving_line(&addr)) && oaiy_engine::http::fetch(&addr, "GET", "/health", &[], b"", Duration::from_secs(2)).is_ok_and(|r| r.status == 200);
            if ok {
                let mut g = self.lock();
                if g.generation == generation && g.state == State::Starting {
                    g.state = State::Ready;
                    g.failures = 0;
                    g.ready_after = g.started.map(|s| s.elapsed().as_secs_f64());
                    g.context = self.loaded_context();
                    let runtime = if g.fermion { "Fermion Neutrino-2" } else { "oaiy-llm-server" };
                    self.log.push(format!("studio: {runtime} ready in {:.1}s", g.ready_after.unwrap_or(0.0)));
                    self.changed.notify_all();
                }
            }
        }
    }

    pub fn stop(&self) {
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let child = Self::halt(&mut self.lock());
        self.changed.notify_all();
        self.end(child);
    }

    /// Stopped by a person: a media job or a plugin that had stopped it does not bring it back either. The next request
    /// loads it.
    pub fn stop_by_hand(&self) {
        self.stop();
        self.set_paused(false);
    }

    fn answering(g: &Inner) -> bool {
        g.held > 0 || g.last_asked.is_some_and(|at| at.elapsed() < BETWEEN)
    }

    /// Stop the server for settings it was not started with, to be started again with them by the caller. Not under a
    /// request, a live conversation's among them: `None` then, and the change waits ([`Llm::changed_from`]) for the
    /// caller to ask again. Both under the state's lock, as in [`Llm::stop_if_idle`]. `from`: the settings it runs with.
    pub(crate) fn stop_for_change(&self, from: &Json, same_default: bool) -> Option<Restarting<'_>> {
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let (child, model) = {
            let mut g = self.lock();
            if Self::answering(&g) {
                g.change = Some(Change { from: from.clone(), same_default });
                return None;
            }
            let model = g.resident.clone().filter(|_| same_default);
            g.restarting = true;
            (Self::halt(&mut g), model)
        };
        self.changed.notify_all();
        self.end(child);
        Some(Restarting { llm: self, model })
    }

    /// The settings the server runs with, where a change of them waits until it has answered.
    pub(crate) fn changed_from(&self) -> Option<Json> {
        self.lock().change.as_ref().map(|c| c.from.clone())
    }

    /// Whether a change of settings waits, and nothing is being answered now.
    pub(crate) fn change_due(&self) -> bool {
        let g = self.lock();
        g.change.is_some() && !Self::answering(&g)
    }

    /// The settings are again the ones it runs with: nothing waits.
    pub(crate) fn forget_change(&self) {
        self.lock().change = None;
    }

    /// Stopped for good, as the studio stops (`crate::Studio::shutdown`): nothing starts it again, a media job's end
    /// (which brings back the language model it paused), a request still being answered, a change of settings. Its
    /// server started again after the studio had stopped outlived OAIY, and an update found its program running.
    pub fn close(&self) {
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let child = {
            let mut g = self.lock();
            g.closed = true;
            Self::halt(&mut g)
        };
        self.changed.notify_all();
        self.end(child);
    }

    /// Stop the server where it has answered nothing for `idle` and `busy` says nothing holds it (a chat's lease):
    /// both asked under the state's lock, so a request that takes it meanwhile finds the server stopped and starts it
    /// again, rather than having it killed under its reply. Whether it was stopped.
    pub fn stop_if_idle(&self, idle: Duration, busy: impl FnOnce() -> bool) -> bool {
        let _reap = self.reap.lock().unwrap_or_else(|p| p.into_inner());
        let child = {
            let mut g = self.lock();
            if g.state != State::Ready || g.held > 0 || g.last_used.elapsed() <= idle || busy() {
                return false;
            }
            Self::halt(&mut g)
        };
        self.changed.notify_all();
        self.end(child);
        true
    }

    /// Stopped, as the state says: its process handed back to be ended ([`Self::end`]) without the lock held.
    fn halt(g: &mut Inner) -> Option<Child> {
        g.generation += 1;
        g.lifeline = None;
        g.state = State::Stopped;
        g.error = None;
        g.ready_after = None;
        g.context = None;
        g.resident = None;
        // (the next start is with the settings as they are by then)
        g.change = None;
        g.child.take()
    }

    /// A stopped server's process killed and waited for, the reaping lock held (no start meanwhile) but not the
    /// state's: a process slow to die (a driver letting go of a card) held every status and request with it.
    fn end(&self, child: Option<Child>) {
        if let Some(mut child) = child {
            if self.lock().fermion {
                // EOF lets the bootstrap terminate an installer before we reap the supervisor.
                for _ in 0..10 {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
            let _ = child.kill();
            let _ = child.wait();
            self.log.push("studio: language model stopped");
        }
    }

    /// The model the running server holds (None when it is not running).
    pub fn resident(&self) -> Option<String> {
        let g = self.lock();
        matches!(g.state, State::Starting | State::Ready).then(|| g.resident.clone()).flatten()
    }

    /// A request is about to switch the server to `name`. Not one the server was started without: it does not load
    /// that, and the status said the eGPU's model was loaded here while this computer's own answered.
    pub fn set_resident(&self, name: String) {
        let mut g = self.lock();
        if g.models.is_empty() || g.models.contains(&name) {
            g.resident = Some(name);
        }
    }

    /// Whether the server runs, started without `name` ([`Llm::ensure_ready`] refuses a request that names it).
    pub fn lacks(&self, name: &str) -> bool {
        let g = self.lock();
        matches!(g.state, State::Starting | State::Ready) && !g.models.is_empty() && !g.models.iter().any(|m| m == name)
    }

    /// Start if needed and wait until it serves (or fails, or `timeout` passes). A server started here loads
    /// `first`, the model the request names, as it starts.
    ///
    /// A server already running that was started without `first` is not restarted for it: it answers an error
    /// instead ([`not_started_with`]). Such a model is one set to run on the eGPU, whose server holds it, asked for
    /// while the card does not answer (gone, or lent to a pin) and this computer's engine runs a model of its own. Sent
    /// on, the request had a 400 from the engine for a model it does not know, and the status said that model was the
    /// one loaded here. Restarting with it would unload the model this engine holds, under whatever it is answering,
    /// for one request: one model is loaded at a time, and the one here is the one chosen to be here.
    pub fn ensure_ready(self: &Arc<Self>, cfg: &Json, root: &Path, first: Option<&str>, timeout: Duration) -> Result<Endpoint, String> {
        let held_back = {
            let g = self.lock();
            let wait = retry_after(g.failures);
            (g.state == State::Failed).then_some(g.failed_at).flatten().map(|at| at.elapsed()).filter(|&since| since < wait).map(|since| (wait - since, g.error.clone()))
        };
        if let Some((left, error)) = held_back {
            let error = error.unwrap_or_else(|| "oaiy-llm-server failed".into());
            return Err(format!("the language model failed just now, and is started again in {} s at the next request: {error}", left.as_millis().div_ceil(1000).max(1)));
        }
        let deadline = Instant::now() + timeout;
        {
            // (stopped for a change of settings, which starts it again: not started here with the settings before it)
            let mut g = self.lock();
            while g.restarting && Instant::now() < deadline {
                g = self.changed.wait_timeout(g, Duration::from_millis(500)).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
        if matches!(self.state(), State::Stopped | State::Failed) {
            self.start_for(cfg, root, first)?;
        }
        let mut g = self.lock();
        loop {
            let lacking = first.filter(|n| matches!(g.state, State::Starting | State::Ready) && !g.models.is_empty() && !g.models.iter().any(|m| m == *n));
            if let Some(name) = lacking {
                match &g.change {
                    None => return Err(not_started_with(name, &g.models)),
                    Some(_) if g.held > 0 => return Err(starts_with_it_later(name)),
                    // (it starts again with the settings that have it in a moment)
                    Some(_) => {}
                }
            }
            match g.state {
                _ if lacking.is_some() => {}
                State::Ready => {
                    // (used as of now, under the lock an idle stop asks under: it is not stopped before the request is
                    // sent, nor while it is answered, which holds it: `hold`)
                    g.last_used = Instant::now();
                    g.last_asked = Some(g.last_used);
                    return Ok(Endpoint { addr: g.addr.clone(), key: g.key.clone() });
                }
                State::Failed => return Err(g.error.clone().unwrap_or_else(|| "oaiy-llm-server failed".into())),
                // (a change of settings starts it again: a request that waited for its load waits for that one)
                State::Stopped if g.restarting => {}
                State::Stopped => return Err("the language model was stopped".into()),
                State::Starting => {}
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("the language model is still loading; try again shortly".into());
            }
            g = self.changed.wait_timeout(g, left.min(Duration::from_millis(500))).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// "… loaded in 8.1s (262144 token context)", as oaiy-llm-server reported it.
    fn loaded_context(&self) -> Option<i64> {
        context_said(&self.log.tail(400))
    }

    /// "WebGPU on …" or "the CPU", as oaiy-llm-server reported it.
    fn runs_on(&self) -> Option<String> {
        let tail = self.log.tail(400);
        tail.lines().rev().find_map(|l| l.split_once(" runs on ").map(|(_, on)| on.trim().to_string()))
    }

    pub fn status(&self) -> Json {
        let g = self.lock();
        Json::obj([
            ("state", Json::str(g.state.name())),
            ("runtime", Json::str(if g.fermion { "fermion" } else { "oaiy" })),
            ("error", g.error.as_ref().map_or(Json::Null, Json::str)),
            ("models", Json::Arr(g.models.iter().map(Json::str).collect())),
            ("resident", g.resident.as_ref().filter(|_| matches!(g.state, State::Starting | State::Ready)).map_or(Json::Null, Json::str)),
            ("paused_for_media", Json::Bool(g.paused && g.paused_for.is_none())),
            // the plugin it was stopped for, and comes back after
            ("paused_for", g.paused_for.as_ref().filter(|_| g.paused).map_or(Json::Null, Json::str)),
            // settings were changed that it starts again with once it has answered
            ("restart_waits", Json::Bool(g.change.is_some())),
            ("uptime_seconds", g.started.filter(|_| g.state != State::Stopped).map_or(Json::Null, |s| Json::Int(s.elapsed().as_secs() as i64))),
            ("load_seconds", g.ready_after.map_or(Json::Null, Json::Num)),
            ("idle_seconds", Json::Int(g.last_used.elapsed().as_secs() as i64)),
            ("command", Json::str(&g.command)),
            ("runs_on", if g.state == State::Ready && self.log.said_since(g.log_from, " runs on ") {
                self.runs_on().map_or(Json::Null, Json::str)
            } else { Json::Null }),
            ("context_tokens", g.context.map_or(Json::Null, Json::Int)),
        ])
    }
}

impl Drop for Llm {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The server's command: its key in its environment (`OAIY_LLM_API_KEY`, which oaiy-llm-server reads where no
/// `--api-key` gives one), not on its command line, where any user of this computer could read it with `ps`.
fn server_command(launch: &Launch, args: &[String], key: &str, root: &Path) -> std::process::Command {
    let mut command = oaiy_host_env::command(&launch.program);
    command.args(args).args(["--backend", launch.backend]).env("OAIY_LLM_API_KEY", key);
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).current_dir(root);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_libraries_use_the_selected_files_runtime_and_devices() {
        let root = Path::new("/install");
        let llm = Json::parse(br#"{
            "default_model":"n2","backend":"webgpu","devices":[0,2],"ctx":0,
            "models":[{"name":"neutrino-2","path":"ordinary.gguf"},
                      {"name":"n2","path":"neutrino-2-server.weights","devices":[1]},
                      {"name":"mac","path":"neutrino-2-mac.weights","speculative":false},
                      {"name":"other","path":"other.gguf"}]
        }"#).unwrap();
        assert!(matches!(launch_settings(&llm, root, None),
            Some(LaunchSettings::Fermion { ctx: 32768, gpu: Some(1), draft: true, .. })));
        assert!(matches!(launch_settings(&llm, root, Some("mac")),
            Some(LaunchSettings::Fermion { gpu: Some(0), draft: false, .. })));
        assert!(arguments(&llm, root, 9000, true).is_err());
        let (args, names) = arguments_for(&llm, root, 9000, true, Some("neutrino-2")).unwrap();
        assert_eq!(names, ["neutrino-2", "other"]);
        assert!(!args.join(" ").contains(".weights"));
        let cfg = Json::obj([("llm", llm)]);
        assert_eq!(crate::media::model_devices(&cfg, "n2"), [1]);
        assert_eq!(crate::media::model_devices(&cfg, "mac"), [0]);
        assert_eq!(crate::media::model_devices(&cfg, "other"), [0, 2]);
    }

    #[test]
    fn runtime_switch_protects_an_active_reply_and_rejects_a_stale_endpoint() {
        let config = Json::parse(br#"{"models":[{"name":"a","path":"a.gguf"},{"name":"n","path":"neutrino-2-server.weights"}]}"#).unwrap();
        let llm = Llm::new();
        llm.adopt_serving("127.0.0.1:1001", "private", &["a"]);
        let ep = llm.endpoint().unwrap();
        let (lease, fermion) = llm.hold_endpoint(&ep).unwrap();
        assert!(!fermion);
        assert!(llm.prepare_runtime(&config, "n").is_err());
        assert_eq!(llm.state(), State::Ready);
        drop(lease);
        llm.prepare_runtime(&config, "n").unwrap();
        assert_eq!(llm.state(), State::Stopped);
        llm.adopt_serving(&ep.addr, "replaced", &["n"]);
        llm.lock().fermion = true;
        assert!(llm.hold_endpoint(&ep).is_none());
        llm.prepare_runtime(&config, "n").unwrap();
        assert_eq!(llm.state(), State::Ready);
        llm.prepare_runtime(&config, "a").unwrap();
        assert_eq!(llm.state(), State::Stopped);
    }

    #[test]
    fn the_portable_engines_gpu_budget_follows_the_largest_gpu_unless_configured() {
        let gpus = |mbs: &[i64]| Json::Arr(mbs.iter().map(|m| Json::obj([("memory_total_mb", Json::Int(*m))])).collect());
        let llm = |headroom: Option<i64>| match headroom {
            Some(h) => Json::obj([("vram_headroom_gb", Json::Int(h))]),
            None => Json::Obj(Vec::new()),
        };
        // A 32 GB RTX 5090 beside a 2 GB Radeon: the 5090's 31 GiB, less 2 of headroom and 2 for the cache.
        assert_eq!(auto_webgpu_gb(&gpus(&[2048, 32607]), &llm(None)), Some(27));
        assert_eq!(auto_webgpu_gb(&gpus(&[16288]), &llm(Some(1))), Some(12));
        assert_eq!(auto_webgpu_gb(&gpus(&[8192]), &llm(None)), Some(4));
        // An integrated GPU, or none that says: the engine's own default.
        assert_eq!(auto_webgpu_gb(&gpus(&[2048]), &llm(None)), None);
        assert_eq!(auto_webgpu_gb(&gpus(&[]), &llm(None)), None);
        assert_eq!(auto_webgpu_gb(&Json::Arr(vec![Json::obj([("memory_total_mb", Json::Null)])]), &llm(None)), None);
        // A Mac's GPU, whose 48 GB are the computer's: the engine's own share of them, not 44 of them.
        assert_eq!(auto_webgpu_gb(&Json::Arr(vec![Json::obj([("memory_total_mb", Json::Int(49152)), ("unified", Json::Bool(true))])]), &llm(None)), None);
    }

    #[test]
    fn a_model_ticked_to_draft_is_named_for_mtp() {
        let llm = Json::parse(br#"{"models": [{"name": "q", "path": "q.gguf", "mtp": true}, {"name": "p", "path": "p.gguf"}, {"name": "r", "path": "r.gguf", "mtp": false}]}"#).unwrap();
        let args = arguments(&llm, Path::new("/install"), 1, true).unwrap().0;
        let mtp: Vec<&str> = args.windows(2).filter(|w| w[0] == "--mtp").map(|w| w[1].as_str()).collect();
        assert_eq!(mtp, ["q"]);
    }

    #[test]
    fn the_key_goes_in_the_environment_not_on_the_command_line() {
        let launch = Launch { program: PathBuf::from("oaiy-llm-server"), backend: "auto" };
        let key = crate::util::random_key("sk-studio-");
        let args = vec!["--port".to_string(), "9000".to_string()];
        let command = server_command(&launch, &args, &key, Path::new("/install"));
        assert!(command.get_args().all(|a| a.to_str() != Some(key.as_str())), "the key is not an argument");
        let env: Vec<_> = command.get_envs().filter(|(k, _)| *k == "OAIY_LLM_API_KEY").collect();
        assert_eq!(env.len(), 1);
        assert_eq!(env[0].1.and_then(|v| v.to_str()), Some(key.as_str()));
    }

    #[test]
    fn the_default_model_leads_and_extras_follow() {
        // (a whole path as this computer writes one: `C:/abs` is a folder's name anywhere but on Windows)
        let whole = if cfg!(windows) { "C:/abs/b.gguf" } else { "/abs/b.gguf" };
        let llm = Json::parse(format!(r#"{{
            "default_model": "b", "ctx": 4096, "devices": [1], "thinking": true, "vision": false, "prompt_cache": false,
            "extra_args": ["--quiet"],
            "models": [
                {{"name": "a", "path": "models/a.gguf"}},
                {{"name": "b", "path": "{whole}", "vision_projector": "mmproj.gguf"}},
                {{"name": "off", "path": "x.gguf", "enabled": false}}
            ]}}"#).as_bytes()).unwrap();
        let root = Path::new("/install");
        let (args, names) = arguments(&llm, root, 9000, true).unwrap();
        assert_eq!(names, ["b", "a"]);
        let joined = args.join(" ");
        assert!(joined.starts_with(&format!("--model {whole} --name b --also a=")), "{joined}");
        assert!(joined.contains(&format!("a={}", root.join("models/a.gguf").display())));
        assert!(joined.contains("--vision-projector b="));
        assert!(!joined.contains("--api-key"), "the key is not on the command line: {joined}");
        for flag in ["--port 9000", "--ctx 4096", "--devices 1", "--thinking", "--no-vision", "--local-images off", "--quiet"] {
            assert!(joined.contains(flag), "{flag} missing from {joined}");
        }
        assert!(!joined.contains("--prompt-cache"));
        assert!(!joined.contains("--usage"), "nothing kept between runs where the prompt states are not");
        let none = Json::parse(br#"{"models": []}"#).unwrap();
        assert!(arguments(&none, root, 1, true).is_err());
        let auto = Json::parse(br#"{"models": [{"name": "a", "path": "a.gguf"}]}"#).unwrap();
        let joined = arguments(&auto, root, 1, true).unwrap().0.join(" ");
        assert!(joined.contains("--ctx auto"), "{joined}");
        // LoRAs stack: the adapter folder, then each of `loras` at its own strength.
        let at = if cfg!(windows) { "C:" } else { "" };
        let stacked = Json::parse(format!(r#"{{"models": [{{"name": "q", "path": "{at}/q", "lora": "{at}/one", "loras": [{{"path": "{at}/two", "strength": 0.5}}, "{at}/three"]}}]}}"#).as_bytes()).unwrap();
        let args = arguments(&stacked, root, 1, true).unwrap().0;
        let loras: Vec<&str> = args.windows(2).filter(|w| w[0] == "--lora").map(|w| w[1].as_str()).collect();
        assert_eq!(loras, [format!("q={at}/one"), format!("q={at}/two@0.5"), format!("q={at}/three")]);
    }

    #[test]
    fn park_gb_is_passed_only_when_it_is_configured() {
        let root = Path::new("/install");
        let park = |llm: &Json| {
            let args = arguments(llm, root, 1, true).unwrap().0;
            args.windows(2).find(|w| w[0] == "--park-gb").map(|w| w[1].clone())
        };
        let parse = |llm: &str| Json::parse(llm.as_bytes()).unwrap();
        let model = r#""models": [{"name": "a", "path": "a.gguf"}]"#;
        // Not configured: no flag, so the server's own default of 8 GB applies and a server from before the
        // option (which refuses the flag) still starts. A section without the key, a null, and a
        // configuration file written before the option, once the defaults have filled it in.
        assert_eq!(park(&parse(&format!("{{{model}}}"))), None);
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": null, {model}}}"#))), None);
        let mut old = parse(&format!("{{\"llm\": {{{model}}}}}"));
        config::merge_defaults(&mut old, &config::default_json());
        assert_eq!(old.get("llm").and_then(|l| l.get("park_gb")), Some(&Json::Null));
        assert_eq!(park(old.get("llm").unwrap()), None);
        // Configured: it is passed, 0 (off) included, whatever the disk cache does.
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": 2.5, {model}}}"#))).as_deref(), Some("2.5"));
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": 8, {model}}}"#))).as_deref(), Some("8"));
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": 0, {model}}}"#))).as_deref(), Some("0"));
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": 4, "prompt_cache": false, {model}}}"#))).as_deref(), Some("4"));
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": -3, {model}}}"#))).as_deref(), Some("0"), "never negative");
        // A value that is not a number leaves it out (the configuration check refuses it before it gets here).
        assert_eq!(park(&parse(&format!(r#"{{"park_gb": "8", {model}}}"#))), None);
    }

    #[test]
    fn the_server_is_the_one_program_that_is_there_under_either_name() {
        let dir = std::env::temp_dir().join(format!("oaiy-studio-launch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = |n: &str| dir.join(if cfg!(windows) { format!("{n}.exe") } else { n.to_string() });
        let llm = |backend: &str| Json::parse(format!(r#"{{"backend":"{backend}","server":"srv","server_webgpu":"srv-webgpu"}}"#).as_bytes()).unwrap();
        let names = |plan: Vec<Launch>| plan.into_iter().map(|l| (l.program.file_stem().unwrap().to_string_lossy().into_owned(), l.backend)).collect::<Vec<_>>();
        // Neither is a file: both by name, llm.server first (the OS search path may find one).
        assert_eq!(names(launches(&llm("auto"), &dir)), [("srv".into(), "auto"), ("srv-webgpu".into(), "auto")]);
        // Only the name the WebGPU build had is there (an install that staged that one): it is the server.
        std::fs::write(exe("srv-webgpu"), b"x").unwrap();
        assert_eq!(names(launches(&llm("auto"), &dir)), [("srv-webgpu".into(), "auto"), ("srv".into(), "auto")]);
        // Both there: llm.server, whatever the backend, and no NVIDIA card is asked about.
        std::fs::write(exe("srv"), b"x").unwrap();
        assert_eq!(names(launches(&llm("auto"), &dir)), [("srv".into(), "auto"), ("srv-webgpu".into(), "auto")]);
        assert_eq!(names(launches(&llm("webgpu"), &dir))[0], ("srv".into(), "webgpu"));
        assert_eq!(names(launches(&llm("cpu"), &dir))[0], ("srv".into(), "cpu"));
        // A configuration from the CUDA build: the GPU it meant, which is WebGPU's now.
        assert_eq!(names(launches(&llm("cuda"), &dir))[0], ("srv".into(), "auto"));
        // One program named twice is tried once.
        let same = Json::parse(br#"{"server":"srv","server_webgpu":"srv"}"#).unwrap();
        assert_eq!(names(launches(&same, &dir)), [("srv".into(), "auto")]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_missing_server_fails_clearly_instead_of_hanging() {
        let llm = Arc::new(Llm::new());
        let cfg = Json::parse(br#"{"gateway":{"host":"127.0.0.1"},"llm":{"backend":"auto","server":"definitely-missing/oaiy-llm-server-x","server_webgpu":"definitely-missing/oaiy-llm-server-y","models":[{"name":"m","path":"m.gguf"}]}}"#).unwrap();
        let err = llm.ensure_ready(&cfg, &std::env::temp_dir(), None, Duration::from_secs(5)).unwrap_err();
        assert!(err.contains("could not start the LLM server"), "{err}");
        assert_eq!(llm.state(), State::Failed);
        // asked again at once: not started again for each request, but said when it will be
        let again = llm.ensure_ready(&cfg, &std::env::temp_dir(), None, Duration::from_secs(5)).unwrap_err();
        assert!(again.contains("started again in 5 s") && again.contains("could not start the LLM server"), "{again}");
        assert_eq!(llm.lock().failures, 1, "no second start");
        // a start asked for by name is not held back
        assert!(llm.start(&cfg, &std::env::temp_dir()).is_err());
        assert_eq!(llm.lock().failures, 2);
    }

    /// A running server started without the model a request names (the eGPU's, the card gone or lent) answers an
    /// error, and is not said to hold that model: it went to the engine, which answered 400, and the status said the
    /// model was loaded here.
    #[test]
    fn a_running_server_without_the_model_asked_for_says_so() {
        let llm = Arc::new(Llm::new());
        llm.adopt_serving("127.0.0.1:9", "k", &["small", "tiny"]);
        let cfg = Json::parse(br#"{"llm": {"models": [{"name": "big", "path": "big.gguf", "egpu": true}, {"name": "small", "path": "small.gguf"}]}}"#).unwrap();
        let err = llm.ensure_ready(&cfg, &std::env::temp_dir(), Some("big"), Duration::from_secs(1)).unwrap_err();
        assert!(err.contains("big is not loaded on this computer") && err.contains("small, tiny"), "{err}");
        assert_eq!(llm.state(), State::Ready, "the engine is left running its own model");
        assert_eq!(llm.resident().as_deref(), Some("small"));
        // A model it was started with, or none named, is answered as ever.
        assert!(llm.ensure_ready(&cfg, &std::env::temp_dir(), Some("tiny"), Duration::from_secs(1)).is_ok());
        assert!(llm.ensure_ready(&cfg, &std::env::temp_dir(), None, Duration::from_secs(1)).is_ok());
    }

    #[test]
    fn a_failed_server_is_tried_again_later_each_time_up_to_two_minutes() {
        assert_eq!([1, 2, 3, 4, 6, 7, 40].map(|n| retry_after(n).as_secs()), [5, 10, 20, 40, 120, 120, 120]);
    }

    /// An idle server is stopped only where nothing holds it: a request being answered, or one the caller says (a
    /// chat's lease), asked under the lock with the stop.
    #[test]
    fn an_idle_server_is_not_stopped_under_a_request() {
        let llm = Llm::new();
        llm.adopt("127.0.0.1:9", "k");
        llm.lock().last_used = Instant::now() - Duration::from_secs(600);
        let held = llm.hold();
        assert!(!llm.stop_if_idle(Duration::from_secs(60), || false), "held by a request");
        drop(held);
        assert!(!llm.stop_if_idle(Duration::from_secs(60), || false), "used as of the request's end");
        llm.lock().last_used = Instant::now() - Duration::from_secs(600);
        assert!(!llm.stop_if_idle(Duration::from_secs(60), || true), "a chat's lease");
        assert!(llm.stop_if_idle(Duration::from_secs(60), || false));
        assert_eq!(llm.state(), State::Stopped);
    }

    /// A server is taken as ready only once its own output says it serves at its address: another program on the port
    /// chosen for it, answering `/health`, is not it.
    #[test]
    fn readiness_is_heard_from_the_servers_own_output() {
        let log = LogRing::new(10);
        log.push("oaiy-llm-server: serving m at http://127.0.0.1:4100/v1");
        let from = log.latest();
        assert!(!log.said_since(from, &serving_line("127.0.0.1:4100")), "a line from before this start");
        log.push("oaiy-llm-server: loading m");
        log.push("oaiy-llm-server: serving m at http://127.0.0.1:41000/v1");
        assert!(!log.said_since(from, &serving_line("127.0.0.1:4100")), "another port");
        log.push("oaiy-llm-server: serving m at http://127.0.0.1:4100/v1");
        assert!(log.said_since(from, &serving_line("127.0.0.1:4100")));
    }

    #[test]
    fn the_model_a_request_waits_for_is_loaded_first_and_the_egpus_are_not_offered_here() {
        let root = Path::new("/install");
        let first = |llm: &str, want: Option<&str>| arguments_for(&Json::parse(llm.as_bytes()).unwrap(), root, 1, true, want).unwrap().1;
        let models = r#""models": [{"name": "big", "path": "big.gguf", "egpu": true}, {"name": "small", "path": "small.gguf"}, {"name": "tiny", "path": "tiny.gguf"}]"#;
        // The default is tinygrad's to hold: this computer's engine starts with the first model that is its own, and
        // is not offered the eGPU's (a request naming one would load it here beside the card's copy).
        let on = format!(r#"{{"default_model": "big", "egpu": {{"enabled": true}}, {models}}}"#);
        assert_eq!(first(&on, None), ["small", "tiny"]);
        // A request waiting for a model (the eGPU's, when it does not answer there) gets that one loaded first.
        assert_eq!(first(&on, Some("big")), ["big", "small", "tiny"]);
        assert_eq!(first(&on, Some("tiny")), ["tiny", "small"]);
        assert_eq!(first(&on, Some("ghost")), ["small", "tiny"]);
        // The eGPU switched off, or a default of this computer's own: the default leads, as ever.
        assert_eq!(first(&format!(r#"{{"default_model": "big", "egpu": {{"enabled": false}}, {models}}}"#), None), ["big", "small", "tiny"]);
        assert_eq!(first(&format!(r#"{{"default_model": "tiny", "egpu": {{"enabled": true}}, {models}}}"#), None), ["tiny", "small"]);
        // Every model on the eGPU: the default, since something must lead, and it alone.
        let all = r#"{"default_model": "b", "egpu": {"enabled": true}, "models": [{"name": "a", "path": "a.gguf", "egpu": true}, {"name": "b", "path": "b.gguf", "egpu": true}]}"#;
        assert_eq!(first(all, None), ["b"]);
    }

    #[test]
    fn with_the_default_model_on_the_egpu_this_computers_engine_holds_none() {
        let holds = |llm: &str| holds_a_model(&Json::parse(llm.as_bytes()).unwrap());
        let all = r#""models": [{"name": "a", "egpu": true}, {"name": "b", "egpu": true}, {"name": "c", "enabled": false}]"#;
        // Every enabled model is the eGPU's (a switched-off one does not count): nothing to load here ahead of time.
        assert!(!holds(&format!(r#"{{"egpu": {{"enabled": true}}, {all}}}"#)));
        // The eGPU switched off: the engine starts as ever.
        assert!(holds(&format!(r#"{{"egpu": {{"enabled": false}}, {all}}}"#)));
        assert!(holds(r#"{"models": [{"name": "a", "egpu": true}]}"#));
        // A model of this computer's own beside the card's: the default says which is held (the first enabled model
        // where none is chosen), never both.
        let mixed = r#""models": [{"name": "a", "egpu": true}, {"name": "c"}]"#;
        assert!(!holds(&format!(r#"{{"egpu": {{"enabled": true}}, {mixed}}}"#)));
        assert!(!holds(&format!(r#"{{"egpu": {{"enabled": true}}, "default_model": "a", {mixed}}}"#)));
        assert!(holds(&format!(r#"{{"egpu": {{"enabled": true}}, "default_model": "c", {mixed}}}"#)));
        assert_eq!(default_model(&Json::parse(format!(r#"{{{mixed}}}"#).as_bytes()).unwrap()), "a");
    }
}
