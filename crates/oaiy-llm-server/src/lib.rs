//! oaiy-llm-server: OAIY's language models behind an OpenAI-compatible HTTP API,
//! for chat clients and coding harnesses.
//!
//! The models live here too: [`llm`] runs the GGUF ones (their architectures, the
//! chained GPU runs, expert streaming) on the workspace's GGUF stack, and [`dsv41`]
//! runs DeepSeek-V4.1 from its safetensors. The engines beside them (`qwen`, `glm`,
//! `flashnext`, `lfm2`, ...) serve them on WebGPU.
//!
//! The `oaiy-llm-server` binary is a thin wrapper around [`start`]. A program
//! that wants the model inside its own process (a coding CLI, say) calls
//! [`start`] itself: with `port: 0` and a random `api_key` the API is
//! reachable only by whoever holds the key, on a loopback port picked by the
//! OS, and `silent` keeps the server's log off the host's terminal.

// No `unsafe` but where a CPU kernel's SIMD calls must be (each behind a runtime check of the CPU's features, each
// with its `SAFETY:`): `dsv41::simd` and `llm::arch::glm5next::cpu_experts::dot`, which allow it; anywhere else it is an error.
#![deny(unsafe_code)]
// The DeepSeek engine that called these helpers (the repetition and tool-phase guards, the
// observer's internals) was the CUDA build's: they stand for the WebGPU engine to take up
// (`dsv41_portable`), and until it does nothing calls them.
#![allow(dead_code)]

// The OpenAI-compatible endpoints.
mod api;
// The configured models, and swapping between them.
pub mod models;
// The engines that serve them, and what they share: the job a request becomes and the events its reply streams as,
// the backend GGUF models run on, prompt states on disk.
pub mod engines;
// What keeps a reply in bounds: the repetition and tool-phase guards, the observer.
pub mod guards;
// The media worker (pictures, video, speech, music, sound, 3D) as a subprocess, and its catalog.
pub mod media;
// The models themselves: the GGUF ones and DeepSeek-V4.1.
pub mod llm;
pub mod dsv41;
// Models that hear and speak themselves (MiniCPM-o): their sound in and out, and a live conversation with one.
pub mod omni;

use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Bump when what a prompt state holds changes: older files are then left
/// alone.
///
/// 2: the glm5next KDA decay was on the wrong axis until 2026-09-21, so every
/// state written before then holds a recurrent state built with a transposed
/// decay. Reusing one puts the model straight back into the degeneration the fix
/// removed -- and it would look like the fix not working, on exactly the prompts a
/// harness repeats. See `crate::llm::arch::glm5next::kda`.
const STATE_FORMAT: u8 = 2;

/// Context length when `--ctx` is not given, and for a model that names no
/// maximum of its own under `--ctx auto`.
pub const DEFAULT_CTX: usize = 65536;

/// How to run the server; [`Options::default`] gives the binary's defaults,
/// apart from the checkpoint directory, which the caller always names.
#[derive(Clone, Debug)]
pub struct Options {
    /// Native image worker configuration; disabled unless explicitly configured.
    pub image_config: Option<PathBuf>,
    /// Trusted host override for project-owned generated media and caches.
    pub media_output_root: Option<PathBuf>,
    /// Listen address (loopback by default).
    pub host: String,
    /// Port; 0 lets the OS pick one ([`Running::addr`] tells which).
    pub port: u16,
    /// The GPUs the models may use, by their number as nvidia-smi counts them: the first carries a model, the rest
    /// what one spreads over more than one. Empty: the first adapter, and every other discrete GPU for those.
    pub devices: Vec<usize>,
    /// Context length in tokens, prompt and reply together. 0 (`--ctx auto`):
    /// the most each model allows.
    pub ctx: usize,
    /// Whether [`Options::ctx`] is a number the person gave (`--ctx N`), not the default and not `auto`. A model whose
    /// attention cache is sized by its context is held to a modest one unless they did (`models::dense_context`).
    pub ctx_asked: bool,
    /// Host RAM for the expert cache, in GB.
    /// Host RAM for the expert cache, in GB. **0 means decide from what is free**:
    /// see [`Options::expert_cache_bytes`].
    pub ram_gb: usize,
    /// Keep the expert cache resident (`--pin-ram`, or OAIY_PIN_RAM=1): the system takes none of it for other programs
    /// (Windows: a hard minimum working set), where it took a third of DeepSeek-V4.1's 153 GB tier under another
    /// program's load and the CPU's experts waited for page faults. Other programs page instead while it runs.
    pub pin_ram: bool,
    /// Checkpoint directory (required: no default).
    pub model: PathBuf,
    /// The Engram precompute, `engram_meta.safetensors` (default: in the
    /// checkpoint directory).
    pub engram_meta: Option<PathBuf>,
    /// Expert usage profile: warms the caches at start, updated after every
    /// request.
    pub usage: Option<PathBuf>,
    /// The model name clients use.
    pub name: String,
    // more than one model, switched on demand.
    /// Further models a client may ask for by name, as `(name, path)`. The
    /// `model`/`name` pair above is the default and is always available.
    ///
    /// A `.gguf` (or a directory holding one) is served through `llm`; anything
    /// else is taken for a DeepSeek checkpoint directory. Only one is ever resident:
    /// asking for another unloads the current one first.
    pub extra_models: Vec<(String, std::path::PathBuf)>,
    /// Vision projectors keyed by model name: GGUF files, or original Qwen
    /// safetensors directories for OrcaSAQ (tools/orcasaq/download.py --vision),
    /// or for a DeepSeek-V4.1 GGUF the folder of the same model's safetensors
    /// checkpoint (its vision tower and image bias).
    pub vision_projectors: std::collections::BTreeMap<String, PathBuf>,
    /// GPUs for one model, keyed by name, instead of `devices` (a model too big for one).
    pub model_devices: std::collections::BTreeMap<String, Vec<usize>>,
    /// Models (by name) that draft tokens with their multi-token-prediction layer, checking them in one run (a
    /// Qwen3.5 GGUF with one, chained on WebGPU).
    pub mtp: std::collections::BTreeSet<String>,
    /// Where a drafting model (by name) takes its multi-token-prediction layer from when its own file has none: a
    /// Qwen3.8-Flash-Next GGUF's from the same model's EXL3 checkpoint (a directory).
    pub mtp_from: std::collections::BTreeMap<String, PathBuf>,
    /// LoRA adapters per Orca, Flash-Next or dense Qwen3.5 GGUF model alias (PEFT folders; for Flash-Next also
    /// llama.cpp GGUF LoRAs, and for a GGUF those alone), applied together in order, each with its own strength when it
    /// was given one.
    pub lora_adapters: std::collections::BTreeMap<String, Vec<(PathBuf, Option<f32>)>>,
    /// How strongly an alias's adapters apply when they give no strength of their own (1 = as trained).
    pub lora_strengths: std::collections::BTreeMap<String, f32>,
    /// Which configured model to load at start, by name. `None` takes `name`.
    ///
    /// Only one model is resident, and loading one takes 10 s for GLM-5.3-Flash and
    /// 65 s for DeepSeek-V4.1-Flash, so starting with the one that will be asked for
    /// saves loading a model only to unload it.
    pub start_model: Option<String>,
    /// Original MXFP4 expert source for tool turns; trunk stays resident.
    pub tools_experts: Option<std::path::PathBuf>,
    /// Explicit routed expert sources, keyed by configured model name.
    pub ternary_experts: std::collections::BTreeMap<String, PathBuf>,
    /// Original experts used inside tool payloads for a named ternary model.
    pub tool_expert_sources: std::collections::BTreeMap<String, PathBuf>,
    /// Optional resident GGUF reviewer. No observer is loaded unless configured.
    pub observer_model: Option<PathBuf>,
    pub observer_device: usize,
    pub observer_vram_gb: usize,
    pub expert_trace: Option<std::path::PathBuf>,
    /// Stop long repeated prose/reasoning blocks; does not apply inside tool payloads.
    pub repetition_guard: bool,
    /// Require `Authorization: Bearer KEY`.
    pub api_key: Option<String>,
    /// Reason before answering unless a request says otherwise.
    pub thinking: bool,
    /// Default reasoning effort, 1-100.
    pub effort: u32,
    /// Reply length when a request gives none.
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Repeat penalty on reply prose when a request gives none (1 = off).
    pub repeat_penalty: f32,
    /// Attention sub-chunk of a layered pass.
    pub chunk: usize,
    /// Prompt stretches shorter than this run one token at a time.
    pub step_below: usize,
    /// Longer stretches run layer by layer, up to this many tokens a pass
    /// (each pass reads the experts once; its activations take VRAM, and a
    /// pass that runs out halves this for the rest of the run). 20,480 fits
    /// two 32 GB cards with the default headroom; 32,768 does not.
    pub layered_max: usize,
    /// VRAM kept free for activations, in GB; the rest caches experts.
    pub headroom_gb: f64,
    /// Prefix-cache checkpoints kept (~10 MB each).
    pub checkpoints: usize,
    /// Where prompt states are kept between runs, so that a new process
    /// does not read a system prompt (or a conversation it resumes) again.
    /// `None`: not kept.
    pub prompt_cache: Option<PathBuf>,
    /// Disk the prompt states may take, in GB.
    pub prompt_cache_gb: f64,
    /// Host RAM, in GB, where Qwen3.8-Flash-Next sets aside the conversations it is about to lose
    /// to another (it keeps one on the GPUs and no disk states), so that a conversation that
    /// comes back finds its state instead of reading its prompt again. Never more than half of
    /// the RAM that is free. 0: not at all.
    pub park_gb: f64,
    /// CPU threads for experts that miss VRAM (`None`: upload every miss).
    pub cpu_threads: Option<usize>,
    /// Load the vision tower.
    pub vision: bool,
    /// The most tokens a DeepSeek-V4.1 picture takes (`None`: the checkpoint's own most, 1,024).
    pub image_tokens: Option<usize>,
    /// Let requests name image files on this machine (default: when listening
    /// on loopback only and holding a key, see [`Options::local_images_or_default`]).
    pub local_images: Option<bool>,
    /// No per-request log.
    pub quiet: bool,
    /// No log at all, not even at start (a host with its own UI).
    pub silent: bool,
    /// Keep nothing of any request: no prompt states on disk, no usage profile
    /// or expert trace, no per-request log, and each engine forgets a request's
    /// state when it ends. Requests can also ask for this one at a time.
    pub incognito: bool,
    /// Backend for GGUF models: `auto` (CUDA in a CUDA build, else WebGPU when
    /// an adapter exists, else the CPU), `cuda`, `webgpu` or `cpu`.
    pub backend: String,
    /// Weight bytes WebGPU may hold, in GiB (it cannot report free memory);
    /// `None` picks by adapter type.
    pub webgpu_gb: Option<u64>,
}

impl Options {
    /// The expert cache's RAM, in bytes.
    ///
    /// `ram_gb` when it is set (up to what is free but [`HOST_RESERVE`]), and otherwise 80% of what is free. A fixed default
    /// is right only on the machine it was picked on: 140 GB left this one (190 GB)
    /// with the OS and the caller's own tools competing for the rest, and would
    /// refuse to start on a smaller one. 80% of free leaves a fifth for everything
    /// else, which is what "most of it" ought to mean.
    ///
    /// 32 GB when the machine will not say -- small enough to start anywhere, and
    /// `--ram-gb` is there for a caller who knows better. The portable build asks
    /// the same way (`ggml_rs_wgpu::host_memory`): it used to assume 32 GB always.
    pub fn expert_cache_bytes(&self) -> u64 {
        #[cfg(feature = "webgpu")]
        let free = ggml_rs_wgpu::host_memory().map(|(free, _)| free_beside_gpu(free as u64, &self.backend, self.webgpu_gb, ggml_rs_wgpu::unified_gpu_share()));
        #[cfg(not(feature = "webgpu"))]
        let free = None;
        host_cache_budget(self.ram_gb, free)
    }
}

/// The free memory a RAM cache may count on before a model's weights go up to the GPU. Where the GPU's memory is the
/// computer's own (an Apple-silicon Mac: `unified` is its default share of it for weights) those weights come out of
/// the same free memory, so that share is taken off, or `--webgpu-gb` where it is given: a cache sized from all of
/// it and the GPU's weights together would be more than the computer has. A GPU with memory of its own (`unified`
/// None) and a model on the CPU alone take nothing off.
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
pub(crate) fn free_beside_gpu(free: u64, backend: &str, webgpu_gb: Option<u64>, unified: Option<u64>) -> u64 {
    match unified {
        Some(own) if backend != "cpu" => free.saturating_sub(webgpu_gb.map_or(own, |gb| gb << 30)),
        _ => free,
    }
}

#[test]
fn a_ram_cache_does_not_count_on_the_memory_a_macs_gpu_takes_for_weights() {
    let gib = 1u64 << 30;
    // a card of its own: all that is free, whatever the card holds
    assert_eq!(free_beside_gpu(20 * gib, "auto", None, None), 20 * gib);
    assert_eq!(free_beside_gpu(20 * gib, "webgpu", Some(27), None), 20 * gib);
    // a 24 GB Mac: its GPU's 12 GiB of weights come out of what is free; --webgpu-gb says another share
    assert_eq!(free_beside_gpu(20 * gib, "auto", None, Some(12 * gib)), 8 * gib);
    assert_eq!(free_beside_gpu(20 * gib, "webgpu", Some(6), Some(12 * gib)), 14 * gib);
    assert_eq!(free_beside_gpu(8 * gib, "auto", None, Some(12 * gib)), 0, "never under nothing");
    // on the CPU alone the GPU takes none
    assert_eq!(free_beside_gpu(20 * gib, "cpu", None, Some(12 * gib)), 20 * gib);
}

impl Default for Options {
    fn default() -> Options {
        Options {
            image_config: None,
            media_output_root: None,
            host: "127.0.0.1".into(),
            port: 8000,
            devices: Vec::new(),
            ctx: DEFAULT_CTX,
            ctx_asked: false,
            // Decided at load from what the machine actually has free, rather than
            // a number that is right for one machine: see `expert_cache_bytes`.
            ram_gb: 0,
            pin_ram: false,
            model: PathBuf::new(),
            engram_meta: None,
            usage: None,
            name: "deepseek-v4.1-flash".into(),
            extra_models: Vec::new(),
            vision_projectors: std::collections::BTreeMap::new(),
            model_devices: std::collections::BTreeMap::new(),
            mtp: std::collections::BTreeSet::new(),
            mtp_from: std::collections::BTreeMap::new(),
            lora_adapters: std::collections::BTreeMap::new(),
            lora_strengths: std::collections::BTreeMap::new(),
            start_model: None,
            tools_experts: None,
            ternary_experts: std::collections::BTreeMap::new(),
            tool_expert_sources: std::collections::BTreeMap::new(),
            observer_model: None,
            observer_device: usize::MAX,
            observer_vram_gb: 16,
            expert_trace: None,
            repetition_guard: true,
            api_key: None,
            thinking: false,
            effort: 75,
            max_tokens: 8192,
            temperature: 0.6,
            top_p: 0.95,
            repeat_penalty: 1.0,
            chunk: 1024,
            step_below: 512,
            layered_max: 20_480,
            headroom_gb: 2.0,
            checkpoints: 256,
            prompt_cache: None,
            prompt_cache_gb: 4.0,
            park_gb: 8.0,
            cpu_threads: Some(24),
            vision: true,
            image_tokens: None,
            local_images: None,
            quiet: false,
            silent: false,
            incognito: false,
            backend: "auto".into(),
            webgpu_gb: None,
        }
    }
}

impl Options {
    /// Whether requests may name image files on this machine: as asked, else only on a server that listens on
    /// loopback and has a key. One with no key answers whatever reaches it, a web page's request too, and the files
    /// a picture's description tells of (or a missing one's error) are this computer's.
    pub(crate) fn local_images_or_default(&self, loopback: bool) -> bool {
        self.local_images.unwrap_or(loopback && self.api_key.as_deref().is_some_and(|k| !k.is_empty()))
    }
}

/// Connections served at once (each is a thread). Past them a few for a probe's one request
/// ([`oaiy_engine::http::PROBE_SLOTS`]); one more is answered 503 and closed.
const MAX_CONNECTIONS: usize = 128;

/// A connection counted in a total until it is dropped (its thread ended, or never started).
struct Counted(Arc<AtomicUsize>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A request counted under way until it ends, a handler's panic too: one counted for ever kept a host from ever
/// seeing the server idle, to stop it.
struct Underway<'a>(&'a Activity);

impl Drop for Underway<'_> {
    fn drop(&mut self) {
        self.0.last.store(self.0.now(), Ordering::Relaxed);
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A server whose model thread and accept loop run in the background.
pub struct Running {
    addr: SocketAddr,
    accept: JoinHandle<()>,
    activity: Arc<Activity>,
    images: Arc<media::Images>,
}

/// Requests under way, and when the last one ended.
struct Activity {
    active: AtomicUsize,
    /// Milliseconds after `epoch`.
    last: AtomicU64,
    epoch: Instant,
}

impl Activity {
    fn now(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }
}

impl Running {
    /// Where it listens (the port the OS picked, for `port: 0`).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// How long since a request last ended (zero while one runs), for a
    /// host that stops an idle server.
    pub fn idle_for(&self) -> Duration {
        let a = &self.activity;
        if a.active.load(Ordering::Relaxed) > 0 || self.images.busy() {
            return Duration::ZERO;
        }
        Duration::from_millis(a.now().saturating_sub(a.last.load(Ordering::Relaxed)))
    }

    /// Serve until the process ends.
    pub fn wait(self) {
        let _ = self.accept.join();
    }
}

/// Bind the listener, load the model (warming its caches from the usage
/// profile) and start serving. Returns once requests can be served; a busy
/// port fails before the model loads.
pub fn start(o: Options) -> oaiy_engine::Result<Running> {
    start_listening(o, |_| {})
}

/// [`start`], telling `listening` where the server listens as soon as it
/// does (before the model loads: a client may connect at once, and its
/// requests wait until the model is there).
pub fn start_listening(mut o: Options, listening: impl FnOnce(SocketAddr)) -> oaiy_engine::Result<Running> {
    o.api_key = o.api_key.filter(|k| !k.is_empty());
    if o.incognito {
        // Nothing about a request may reach the disk.
        o.prompt_cache = None;
        o.usage = None;
        o.expert_trace = None;
    }
    let incognito = o.incognito;
    if o.model.as_os_str().is_empty() {
        return Err(oaiy_engine::Error::Arg("no checkpoint directory given".into()));
    }
    // Copied out of `o` because it moves into `Models` below, which owns the
    // settings a later load needs.
    let silent = o.silent;
    let log = move |m: String| {
        if !silent {
            eprintln!("oaiy-llm-server: {m}");
        }
    };
    let listener = TcpListener::bind((o.host.as_str(), o.port))?;
    let addr = listener.local_addr()?;
    // A loopback address's other family too, where it is free: a client that asks for "localhost" and is given ::1
    // first waits some 2 s on Windows for that to fail before every connection to 127.0.0.1 (and the other way).
    let other = other_loopback(addr).and_then(|a| TcpListener::bind(a).ok());
    listening(addr);

    // the configured models, loaded one at a time.
    //
    // Everything a load needs moved into `models.rs`, because a switch has to be
    // able to do it again later: the DeepSeek path (GpuModel, the usage warm-up, the
    // prompt-state cache) and the GGUF path (`llm`) are both there, chosen by what
    // is on disk. Only one model is ever resident.
    let loopback = o.host == "localhost"
        || o.host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    let request_log = !o.quiet && !o.silent && !o.incognito;
    let ctx = o.ctx;
    let api_key = o.api_key.clone();
    let local_images = o.local_images_or_default(loopback);
    // The model actually being served, which is the one `--start` names when it
    // names one -- reporting `--model`'s name while another is loaded is how the
    // wrong model gets blamed for the wait.
    let default_name = o.start_model.clone().unwrap_or_else(|| o.name.clone());
    let configured = {
        let mut names = vec![o.name.clone()];
        names.extend(o.extra_models.iter().map(|(n, _)| n.clone()));
        names
    };

    let t = Instant::now();
    // Taken before `o` moves: which model to start with, so the one a caller is
    // going to ask for is the one that loads, rather than loading another and
    // unloading it.
    let start_model = o.start_model.clone();
    let models = Arc::new(models::Models::new(o, loopback)?);
    // Load it now rather than on the first request, so a start-up failure is a
    // start-up failure and not a 400 an hour later.
    let active = models
        .activate(start_model.as_deref())
        .map_err(|e| oaiy_engine::Error::Arg(e.said()))?;
    log(format!(
        "{default_name} loaded in {:.1}s ({} token context)",
        t.elapsed().as_secs_f64(),
        active.cfg.max_seq
    ));
    if configured.len() > 1 {
        log(format!(
            "switchable models: {} — naming another in a request unloads the current one",
            configured.join(", ")
        ));
    }

    let images = Arc::new(media::Images::new(Arc::clone(&models)));
    let server = Arc::new(api::Server {
        images: Arc::clone(&images),
        models: Arc::clone(&models),
        api_key,
        local_images,
        incognito,
        ctx,
        loopback,
        talks: Default::default(),
    });
    log(format!("serving {default_name} at http://{addr}/v1"));
    let activity = Arc::new(Activity { active: AtomicUsize::new(0), last: AtomicU64::new(0), epoch: Instant::now() });
    let requests = Arc::clone(&activity);
    let open = Arc::new(AtomicUsize::new(0));
    let accepting = move |listener: TcpListener| {
        let (server, requests, open) = (Arc::clone(&server), Arc::clone(&requests), Arc::clone(&open));
        move || {
            let mut pause = Duration::from_millis(5);
            for conn in listener.incoming() {
                let mut stream = match conn {
                    Ok(stream) => stream,
                    // Out of file descriptors (EMFILE) fails every accept at once until one closes: a pause, longer
                    // each time, rather than a core spun at 100%.
                    Err(e) if !matches!(e.kind(), std::io::ErrorKind::Interrupted | std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::ConnectionReset) => {
                        std::thread::sleep(pause);
                        pause = (pause * 2).min(Duration::from_secs(1));
                        continue;
                    }
                    Err(_) => continue,
                };
                pause = Duration::from_millis(5);
                let counted = Counted(Arc::clone(&open));
                let Some(probe_only) = oaiy_engine::http::slot(open.fetch_add(1, Ordering::Relaxed), MAX_CONNECTIONS) else {
                    drop(counted);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                    let body = br#"{"error":{"message":"too many connections: try again shortly","type":"server_error","code":"busy"}}"#;
                    let _ = oaiy_engine::http::respond(&mut stream, 503, "application/json", body, false);
                    continue;
                };
                let server = Arc::clone(&server);
                let requests = Arc::clone(&requests);
                let peer = stream.peer_addr().map(|p| p.to_string()).unwrap_or_default();
                // (a thread that cannot start drops its connection with it, rather than taking the accept loop down)
                let started = std::thread::Builder::new().name("request".into()).spawn(move || {
                    let _counted = counted;
                    oaiy_engine::http::serve_gated(stream, |req| server.gate(req, probe_only), |req, w| {
                        let t = Instant::now();
                        requests.active.fetch_add(1, Ordering::Relaxed);
                        let underway = Underway(&requests);
                        let keep = server.handle(req, w);
                        drop(underway);
                        // A body can ask for incognito too; only a body that
                        // mentions it is parsed again to find out.
                        let private = api::incognito_request(req, None)
                            || (req.body.windows(9).any(|w| w == b"incognito") && api::incognito_request(req, oaiy_engine::json::Json::parse(&req.body).ok().as_ref()));
                        if request_log && req.path != "/health" && !private {
                            eprintln!("{peer} {} {} ({:.1}s)", req.method, req.path, t.elapsed().as_secs_f64());
                        }
                        keep.map(|keep| keep && !probe_only)
                    });
                });
                if let (Err(e), false) = (started, silent) {
                    eprintln!("oaiy-llm-server: a connection dropped, its thread would not start: {e}");
                }
            }
        }
    };
    if let Some(other) = other {
        // (its thread the process's: nothing waits for it)
        let _ = std::thread::Builder::new().name("accept-other-loopback".into()).spawn(accepting(other));
    }
    let accept = std::thread::Builder::new().name("accept".into()).spawn(accepting(listener)).map_err(oaiy_engine::Error::Io)?;
    Ok(Running { addr, accept, activity, images })
}

/// The other family's loopback address for one of them, at the same port (::1 for 127.0.0.1 and the other way); none
/// for an address that is not the loopback's own.
fn other_loopback(addr: SocketAddr) -> Option<SocketAddr> {
    match addr.ip() {
        std::net::IpAddr::V4(ip) if ip == std::net::Ipv4Addr::LOCALHOST => Some(SocketAddr::new(std::net::Ipv6Addr::LOCALHOST.into(), addr.port())),
        std::net::IpAddr::V6(ip) if ip == std::net::Ipv6Addr::LOCALHOST => Some(SocketAddr::new(std::net::Ipv4Addr::LOCALHOST.into(), addr.port())),
        _ => None,
    }
}
#[test]
fn a_loopback_address_has_the_other_familys() {
    let at = |s: &str| s.parse::<SocketAddr>().unwrap();
    assert_eq!(other_loopback(at("127.0.0.1:8080")), Some(at("[::1]:8080")));
    assert_eq!(other_loopback(at("[::1]:9")), Some(at("127.0.0.1:9")));
    assert_eq!(other_loopback(at("0.0.0.0:8080")), None);
    assert_eq!(other_loopback(at("192.168.1.4:8080")), None);
    assert_eq!(other_loopback(at("127.0.0.2:8080")), None);
}

/// The memory an asked-for RAM tier leaves free at the least ([`host_cache_budget`]), or a tenth of what is free where
/// that is more: the server's own memory past the tier (a prompt cache, the attention's state, its GPUs' drivers') and
/// the other programs' room to move. 8 GiB was too little: with 144.9 GiB of tier a server ran out of memory while
/// its idle reading filled it.
const HOST_RESERVE: u64 = 16 << 30;

/// The expert cache's bytes: 80% of what is free where nothing is asked, else what is asked, up to all that is free but
/// [`HOST_RESERVE`] or a tenth of it (or 80% of it where that is more). An asked-for tier was held to 80% of what was
/// free as well, so a machine of 190 GB with 160 free gave 128 however much was asked: an owner who allows 153 GB (80%
/// of all of it) was given 25 fewer, a thousand of DeepSeek-V4.1's experts read from the drive instead.
pub(crate) fn host_cache_budget(requested_gib: usize, available: Option<u64>) -> u64 {
    let safe = available.map(|n| n / 5 * 4).unwrap_or(32u64 << 30);
    if requested_gib == 0 {
        return safe;
    }
    let room = available.map_or(safe, |n| (n / 5 * 4).max(n.saturating_sub(HOST_RESERVE.max(n / 10))));
    (requested_gib as u64).saturating_mul(1u64 << 30).min(room)
}
#[test]
fn ram_cache_clamps_to_actual_available_memory() {
    let gib = 1u64 << 30;
    assert_eq!(host_cache_budget(140,Some(10*gib)),8*gib);
    assert_eq!(host_cache_budget(4,Some(10*gib)),4*gib);
    assert_eq!(host_cache_budget(0,Some(10*gib)),8*gib);
    // an asked-for tier may take what is free but the reserve (or a tenth); unasked, a fifth is left
    assert_eq!(host_cache_budget(153,Some(160*gib)),144*gib);
    assert_eq!(host_cache_budget(153,Some(200*gib)),153*gib);
    assert_eq!(host_cache_budget(120,Some(160*gib)),120*gib);
    assert_eq!(host_cache_budget(0,Some(160*gib)),128*gib);
}
