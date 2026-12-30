//! Registry — in-memory store of templates + their runtime state.
//!
//! On init, seeds the user's config dir with built-in JSON templates
//! and shell scripts (so the user can edit them in place to add new
//! services or tweak existing ones), then loads every *.json under
//! `templates/` into the in-memory map.

use chrono::{DateTime, Utc};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::runner::{LogLine, Runner, SpawnConfig};
use super::template::{substitute, InstallSpec, NodeSpec, RunSpec, ServiceTemplate, UninstallSpec};

mod voice_backend;
pub use voice_backend::VoiceBackend;

/// The built-in service whose HTTP server (`playwright_server.py`) drives a
/// browser and can be reached from any web page on the machine, so it is told
/// which pages may call it. The voice services and the like are not touched.
const BROWSER_SERVICE_ID: &str = "playwright-browser";

/// The variable it reads: a comma list of the exact origins of the web pages
/// allowed to call it. Programs that send no `Origin` (this app, `oaiy`, curl)
/// need no entry.
const ALLOWED_ORIGINS_ENV: &str = "OAIY_ALLOWED_ORIGINS";

/// The variable that hands it this run's key ([`browser_service_key`]).
const BROWSER_KEY_ENV: &str = "OAIY_BROWSER_KEY";

/// What `OAIY_ALLOWED_ORIGINS` holds: in an app with windows, the exact origins
/// of the Agent's window and the flow editor's (`http::embedded_window_origins`);
/// in the headless server, which has none, nothing, so no web page may call the
/// browser service there at all. An origin is a name, not proof of who holds it:
/// on Windows these are `http://oaiy.localhost` and `http://oaiyflows.localhost`,
/// which a local web server on port 80 serves pages under too, so the service
/// believes such a name only with [`browser_service_key`].
fn allowed_origins_env(has_windows: bool, on_windows: bool) -> String {
    if has_windows {
        crate::http::embedded_window_origins(on_windows).join(",")
    } else {
        String::new()
    }
}

/// The key this run hands the browser service (`OAIY_BROWSER_KEY`) and the flow editor's window, the one page of
/// OAIY's that calls it (`embed::desktop_script`, `window.__OAIY_DESKTOP__.browserKey`): the service believes an origin
/// that is a `.localhost` name (Windows' form of OAIY's windows, which any web server on this computer's port 80 can
/// serve a page under) only when the request carries it as `Authorization: Bearer`.
///
/// Made once per run from the system's randomness and never written down; a new start of the service is given the
/// key of the run that starts it. Empty when the system gave no randomness: none is passed then, and the service
/// believes no such name.
pub(crate) fn browser_service_key() -> &'static str {
    static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        let mut bytes = [0u8; 32];
        match getrandom::getrandom(&mut bytes) {
            Ok(()) => bytes.iter().map(|b| format!("{b:02x}")).collect(),
            Err(_) => String::new(),
        }
    })
}

/// Built-in templates embedded at compile time. Seeded to disk on first
/// run; users can edit the on-disk copies to customise.
///
/// Models are not services: OAIY's own engine runs them (Engines), so there is
/// no built-in LLM, picture or video server here. The ones that used to be are
/// in [`RETIRED_BUILTINS`], which removes their seeded copies at startup.
const BUILTIN_TEMPLATES: &[(&str, &str)] = &[
    // OAIY's own voice for calls (speech-to-text and text-to-speech in one
    // resident process on the GPU). Its program ships with OAIY (see
    // `oaiy_program_dirs`).
    //
    // It is the only one. The Aokie receptionist's own ears and voice
    // (`aokie-stt`, `aokie-tts`) were listed beside it and were not what calls
    // used, and the browser service (`playwright-browser`) was listed for every
    // install whether or not a flow ever drove a browser: all three are in
    // [`RETIRED_BUILTINS`] now. Their templates are still in
    // `resources/templates`, for whoever wants one: a copy put in
    // `<data>/templates` by hand is a service like any other, and is kept.
    (
        "oaiy-voice.json",
        include_str!("../../resources/templates/oaiy-voice.json"),
    ),
];

const BUILTIN_SCRIPTS: &[(&str, &str)] = &[
    // Lightweight speech service and WebGPU hosts for the pinned releases.
    // Reserve these names to prevent imported services from supplying code.
    ("voice-cpu.mjs", include_str!("../../resources/scripts/voice-cpu.mjs")),
    ("voice-assets.mjs", include_str!("../../resources/scripts/voice-assets.mjs")),
    ("voice-engines.mjs", include_str!("../../resources/scripts/voice-engines.mjs")),
    ("voice-updates.mjs", include_str!("../../resources/scripts/voice-updates.mjs")),
    ("voice-webgpu.mjs", include_str!("../../resources/scripts/voice-webgpu.mjs")),
    ("voice-stt.mjs", include_str!("../../resources/scripts/voice-stt.mjs")),
    ("voice-tts.mjs", include_str!("../../resources/scripts/voice-tts.mjs")),
    ("voice-presets.json", include_str!("../../resources/scripts/voice-presets.json")),
    ("voice-effects.mjs", include_str!("../../resources/scripts/voice-effects.mjs")),
    ("voice-effects.json", include_str!("../../resources/scripts/voice-effects.json")),
    // (Python install is now native Rust — see Python::install_runtime in
    // services/python.rs — so there's no install-python.ps1 to seed.)
    (
        "install-playwright.ps1",
        include_str!("../../resources/scripts/install-playwright.ps1"),
    ),
    // The Playwright HTTP server itself — run by the playwright-browser
    // service's run.command. Seeded to scripts/ alongside the installers.
    (
        "playwright_server.py",
        include_str!("../../resources/scripts/playwright_server.py"),
    ),
    // Linux installer, seeded alongside the .ps1 so oaiy-server can install the
    // browser on a headless Linux host.
    (
        "install-playwright.sh",
        include_str!("../../resources/scripts/install-playwright.sh"),
    ),
    // NOTE: the Aokie voices and OAIY Voice ship as SELF-CONTAINED packages --
    // their installers live inline in the `files` map of their own templates and
    // are materialized on load, so they are not listed here.
];

/// A built-in service OAIY used to seed and no longer ships, with every
/// version of its template OAIY ever wrote.
struct RetiredBuiltin {
    /// The file OAIY seeded, in `<data>/templates`.
    file: &'static str,
    /// Its service id.
    id: &'static str,
    /// SHA-256 of each shipped version, line endings as LF and trimmed (see
    /// [`template_digest`]). The `.seed` snapshot beside a copy is the first
    /// test of "OAIY wrote this"; these recognise a copy whose snapshot is gone.
    shipped: &'static [&'static str],
}

/// Services the engine does itself now (models in Engines, within Rust), so
/// OAIY stops listing them. At startup the copies OAIY seeded are removed; a
/// template the person edited or wrote under the same name is kept.
const RETIRED_BUILTINS: &[RetiredBuiltin] = &[
    RetiredBuiltin {
        file: "krea2.json",
        id: "krea2",
        shipped: &[
            "e15943abef13ee50ca502c7f83a1d76befd89684865638982b0b9a228439fae7",
            "779cd8b3d451a19d94c5d2e281c07fa9440f5b742e861aeb3696daef7d9fe5ee",
        ],
    },
    RetiredBuiltin {
        file: "lance.json",
        id: "lance",
        shipped: &["4d631c5bef58f487cc96c0367d7e06ca6cb39ee769ccf76b10681532a6031f26"],
    },
    RetiredBuiltin {
        file: "llama-cpp.json",
        id: "llama-cpp",
        shipped: &[
            "40eff1fd81f1460ce629857b2982abe426f1fb468a691585fc78bb18cceca5bf",
            "87216f4f4cb053339fdec5b75d9605e5eddfeb15193d9415d45afab627f4d078",
            "4a769b5c732e9f530a35cabdfd5bf4096838c6075b5e22ccc2a970c3a2e3bbde",
        ],
    },
    RetiredBuiltin {
        file: "ltx2-video.json",
        id: "ltx2-video",
        shipped: &["0349c94ef82c377fd0e2ce5bf5b4827794a4ff4d5bf839e0918822c309abd383"],
    },
    RetiredBuiltin {
        file: "ollama.json",
        id: "ollama",
        shipped: &["1c099a38bf7789f940b76fd76b5c98afd4f53f27f26609a97c4a2a6d33cee484"],
    },
    // Not the engine's work, these three: services nobody had asked for, listed in every install. The receptionist's
    // calls run on OAIY Voice, and no flow needs a browser until someone builds one that does.
    RetiredBuiltin {
        file: "playwright-browser.json",
        id: "playwright-browser",
        shipped: &[
            "8f781d1622e93a70eef6a3dd3cd75301e25068760b7b64bb4d4b52159985e833",
            "246c7521b787677d6a6069a7d404c3573a0f12d76d0c2be5590533e80e314f21",
            "0465908dfaf31c6e06eeef1e2c443599a6337c1fda4b1ee1ba40b9507f37d51c",
        ],
    },
    RetiredBuiltin {
        file: "aokie-stt.json",
        id: "aokie-stt",
        shipped: &[
            "dade085fd421825e85d5e6c99ce6ef1a93db8639abded1fa68028ba0dd1152e1",
            "eaec7f8e74a17408edb4b65b4479aa63ed1fb4e38129746e0fa8a4047f7490be",
        ],
    },
    RetiredBuiltin {
        file: "aokie-tts.json",
        id: "aokie-tts",
        shipped: &[
            "6fd3d2659adb3861567f4bfbaa7e9e2ce262fd323e628a3616ab16fb1f3f0858",
            "fe07b74c9691df83c0436d8f651b8478d44bd091713bc893635ec0500ad1dbce",
        ],
    },
];

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ServiceStatus {
    Stopped,
    Installing,
    Starting,
    Running,
    Errored,
}

/// Automatic restarts before the breaker trips and a human is required.
const MAX_RESTART_ATTEMPTS: u32 = 5;
/// Stay up this long and the crash counter resets.
const RESTART_QUIET_SECS: i64 = 60;

/// Runtime status of one service.
#[derive(Clone)]
pub struct ServiceRuntime {
    pub template: ServiceTemplate,
    /// Keep the owner's template intact while a lightweight engine is selected.
    voice_override: Option<Box<voice_backend::VoiceOverride>>,
    pub status: ServiceStatus,
    pub error: Option<String>,
    pub runner: Option<Arc<Runner>>,
    /// Transient Runner that owns the in-flight install script process.
    /// Set by `install_streaming`, cleared by `reap_exited` once the
    /// script exits. While set, `logs()` returns its logs (so the UI's
    /// LogsViewer shows install progress without a separate endpoint).
    pub installer: Option<Arc<Runner>>,
    pub port: u16,
    pub last_status_change: DateTime<Utc>,
    /// Consecutive automatic restarts since this service last ran healthily.
    /// Reset once it stays up past the quiet period, so an occasional crash a
    /// week apart never trips the breaker.
    pub restart_attempts: u32,
    /// When the next scheduled restart is due (exponential backoff).
    pub restart_at: Option<DateTime<Utc>>,
    /// Why it died last time — kept ACROSS restarts, because the runner's log
    /// buffer is replaced by the next start and "it's erroring" with no cause is
    /// the least useful thing we can tell an operator.
    pub last_crash: Option<ExitDiagnostics>,
}

/// An already running service identity. Acquiring this never starts a process.
#[derive(Clone)]
pub(crate) struct RunningServiceLease {
    pub port: u16,
    runner: Arc<Runner>,
}

/// A structured record of an unexpected exit, preserved across restarts.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExitDiagnostics {
    pub code: i32,
    pub at: DateTime<Utc>,
    /// The tail of what the process said before dying.
    pub detail: Option<String>,
}

impl ServiceRuntime {
    fn new(template: ServiceTemplate) -> Self {
        let port = template.default_port;
        Self {
            template,
            voice_override: None,
            status: ServiceStatus::Stopped,
            error: None,
            runner: None,
            installer: None,
            port,
            last_status_change: Utc::now(),
            restart_attempts: 0,
            restart_at: None,
            last_crash: None,
        }
    }

    fn set_status(&mut self, s: ServiceStatus, error: Option<String>) {
        if self.status != s || self.error != error {
            self.last_status_change = Utc::now();
        }
        if s != ServiceStatus::Running {
            if let Some(voice) = &mut self.voice_override {
                voice.devices = None;
            }
        }
        self.status = s;
        self.error = error;
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceSnapshot {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_backend: Option<VoiceBackend>,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice_devices: Option<voice_backend::VoiceDevices>,
    pub name: String,
    pub description: String,
    pub category: String,
    pub status: ServiceStatus,
    pub error: Option<String>,
    pub port: u16,
    pub default_port: u16,
    pub pid: Option<u32>,
    pub started_at: Option<DateTime<Utc>>,
    pub last_status_change: DateTime<Utc>,
    pub docs_url: Option<String>,
    pub installable: bool,
    /// True when the template declares an `uninstall` spec — the desktop app
    /// shows an Uninstall button for it.
    pub uninstallable: bool,
    /// True when the service's run executable actually exists on disk (resolved the way
    /// start() does). Lets the UI show ONE button: Install when not installed, else Uninstall.
    pub installed: bool,
    /// The GPU index this service is pinned to (CUDA_VISIBLE_DEVICES), or None for default
    /// placement. Drives the GPU picker on the card.
    pub gpu: Option<u32>,
    /// How to call this service as a flow node (from the template), so the web
    /// app can surface it pre-wired. None → the client falls back to a convention.
    pub node: Option<NodeSpec>,
    /// Consecutive automatic restarts since it last ran healthily.
    pub restart_attempts: u32,
    /// Why it died last time, kept across restarts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_crash: Option<ExitDiagnostics>,
    /// The breaker has tripped — automatic recovery gave up.
    pub needs_repair: bool,
    /// The user ticked "start this with the app". Drives the checkbox on the
    /// card; independent of whether it happens to be running right now.
    pub autostart: bool,
}

/// Probe outside the registry lock. Discard answers if a stop/start or
/// engine switch changed the service while the request was in flight.
pub struct HealthTarget {
    id: String,
    url: String,
    timeout_secs: u64,
    last_status_change: DateTime<Utc>,
}

pub struct HealthResult {
    target: HealthTarget,
    ok: bool,
    devices: Option<voice_backend::VoiceDevices>,
}

impl HealthTarget {
    pub async fn check(self, client: &reqwest::Client) -> HealthResult {
        let response = client.get(&self.url)
            .timeout(Duration::from_secs(self.timeout_secs.min(10)))
            .send().await.ok().filter(|r| r.status().is_success());
        let devices = response.as_ref()
            .filter(|_| self.id == crate::voice::engines::STT_SERVICE)
            .and_then(|r| voice_backend::VoiceDevices::from_headers(r.headers()));
        HealthResult { target: self, ok: response.is_some(), devices }
    }
}

/// Result of `ensure_by_port` — surfaced to oaiy-web so it can tell the
/// user "started OAIY Voice for you" vs "no companion service on that port".
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnsureByPortResult {
    /// A companion service is configured for the requested port.
    pub found: bool,
    /// It was already running (no action taken).
    pub already_running: bool,
    /// We spawned it just now.
    pub started: bool,
    pub id: Option<String>,
    pub name: Option<String>,
    /// Set when found but the spawn failed.
    pub error: Option<String>,
}

/// A `templates/*.json` that is on disk but could not be loaded.
///
/// Carried on the wire because a skipped template is otherwise completely
/// invisible: its card is simply absent from the Services panel (not errored,
/// not stopped), and the `log::warn!` at the skip site reaches only
/// `<dataDir>/logs/oaiy-desktop.log` — which nobody thinks to open while
/// wondering where their card went. The surface is one the app tells users to edit,
/// and `seed_builtin_script` deliberately never re-seeds over a hand-edited
/// file, so a stray comma is permanent and unexplained.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TemplateLoadError {
    /// File name only — it lives in `<dataDir>/templates`, which the snapshot
    /// already reports.
    pub file: String,
    /// The deserialize error verbatim; it carries the line/column of the typo.
    pub error: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RegistrySnapshot {
    pub services: Vec<ServiceSnapshot>,
    /// Serialized as `dataDir` — the TS `RegistrySnapshot` interface +
    /// ServicesPanel read camelCase, like every other snapshot struct.
    /// Without the rename this came across as `data_dir` and the
    /// "configs live under …" line + open-folder button got `undefined`.
    pub data_dir: String,
    /// Templates present but unloadable, newest scan wins. Empty in the normal
    /// case. Serialized as `templateErrors`.
    pub template_errors: Vec<TemplateLoadError>,
}

/// The services as a web page that is not OAIY's sees them (`GET /api/services` without a token or a trusted origin): what
/// each is and whether it runs, without this machine's paths, process ids, GPUs or what a service printed when it failed.
#[derive(Serialize)]
pub struct PublicRegistrySnapshot {
    pub services: Vec<ServiceSnapshot>,
}

/// Combine the primary models dir with extra roots into an ordered, deduped
/// search list (primary first). Skips empties + duplicates (case-insensitive
/// on Windows, where the filesystem is).
fn combine_model_dirs(primary: &Path, extra: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::with_capacity(1 + extra.len());
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Keep this identical to lib.rs `model_dir_key` (trim whitespace, then
    // trailing separators, then lowercase on Windows) so the two dedup layers
    // never disagree about whether two paths are the same.
    let norm = |p: &Path| {
        let s = p.display().to_string();
        let s = s.trim().trim_end_matches(['/', '\\']).to_string();
        if cfg!(windows) {
            s.to_lowercase()
        } else {
            s
        }
    };
    for p in std::iter::once(primary.to_path_buf()).chain(extra) {
        if p.as_os_str().is_empty() {
            continue;
        }
        let k = norm(&p);
        if k.is_empty() || !seen.insert(k) {
            continue;
        }
        out.push(p);
    }
    out
}

/// Join model roots with the OS path separator (`;` on Windows, `:` elsewhere)
/// for the `${modelDirs}` placeholder + `OAIY_MODEL_DIRS` env. Services split on
/// `os.pathsep` to recover the list.
fn join_model_dirs(dirs: &[PathBuf]) -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    dirs.iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(sep)
}

/// On Unix, rewrite a Windows venv interpreter path that a template hardcodes
/// (`…/venvs/NAME/Scripts/python.exe`) into its Unix equivalent
/// (`…/venvs/NAME/bin/python`). No-op on Windows. Lets the same templates run a
/// venv-based service on either OS without per-OS run.command variants.
#[cfg(windows)]
fn os_fix_path(s: String) -> String {
    s
}
#[cfg(not(windows))]
fn os_fix_path(s: String) -> String {
    s.replace("\\Scripts\\python.exe", "/bin/python")
        .replace("/Scripts/python.exe", "/bin/python")
        .replace("/Scripts/pythonw.exe", "/bin/python")
}

/// The folder the desktop's own program is in.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf))
}

/// The folders searched after `<data>/bin`, in order: the desktop's own folder
/// (a program put beside a build of one's own), then the repository's release
/// folder, the folder this desktop was built from. Not with
/// [`oaiy_program_dirs`]: the desktop's folder is `/usr/bin` for a .deb or
/// .rpm install, where every bare command (`python3`) is found, and was then
/// taken before the bin folder's and called OAIY's own in the log; and the
/// release folder is on the machine that built OAIY, where a build left there
/// long ago would beat the copy someone put in the bin folder on purpose.
fn later_program_dirs(beside: Option<PathBuf>) -> Vec<PathBuf> {
    beside.into_iter().chain([Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/release")]).collect()
}

fn program_in(cmd: &str, dirs: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    if cmd.is_empty() || cmd.contains(['/', '\\', ':']) {
        return None;
    }
    let file = if cfg!(windows) && !cmd.ends_with(".exe") { format!("{cmd}.exe") } else { cmd.to_string() };
    dirs.into_iter().map(|d| d.join(&file)).find(|p| p.is_file()).map(|p| std::path::absolute(&p).unwrap_or(p))
}

/// Which program a bare service command runs, of those found for it: OAIY's own
/// (in [`oaiy_program_dirs`]) first, then a copy in `<data>/bin`, then one in
/// [`later_program_dirs`] (`later`). OAIY's own comes before the bin folder
/// because the documented Mac recipe used to copy `oaiy-voice` there, and that
/// copy outlives every update: an old one beat the installer's voice and
/// exited 1 on a flag the newer desktop passes it. The second value says, when
/// both OAIY's own and a bin copy are there, which is used, for the log.
fn pick_program(own: Option<PathBuf>, in_bin: Option<PathBuf>, later: Option<PathBuf>) -> (Option<PathBuf>, Option<String>) {
    match (own, in_bin) {
        (Some(own), Some(bin)) => {
            let note = format!(
                "{} is not used: OAIY's own {} is, which comes with this OAIY (remove the copy in the bin folder to silence this)",
                bin.display(),
                own.display()
            );
            (Some(own), Some(note))
        }
        (Some(own), None) => (Some(own), None),
        (None, Some(bin)) => (Some(bin), None),
        (None, None) => (later, None),
    }
}

/// The program a bare command `raw` names, as [`pick_program`] chooses it from
/// OAIY's own folders (`own`), `bin` and the folders after it (`later`).
fn bare_program_in(raw: &str, own: Vec<PathBuf>, bin: &Path, later: Vec<PathBuf>) -> (Option<PathBuf>, Option<String>) {
    let bin = bin.join(raw);
    let in_bin = [bin.with_extension("exe"), bin].into_iter().find(|p| p.exists());
    pick_program(program_in(raw, own), in_bin, program_in(raw, later))
}

/// The engines folder the installer carries, once the app has said where
/// (`engines::set_bundled`). Only the app with its window has one: the
/// headless server is no installer's, and has no `engines` module.
#[cfg(feature = "gui")]
fn installer_engines() -> Option<PathBuf> {
    crate::engines::bundled().map(Path::to_path_buf)
}
#[cfg(not(feature = "gui"))]
fn installer_engines() -> Option<PathBuf> {
    None
}

/// Where OAIY's own programs are looked for, ahead of `<data>/bin`:
/// `OAIY_ENGINES_DIR`; the `engines` folder beside the desktop; the engines the
/// installer carries (`<resources>/resources/engines`, where a Mac's bundle, a
/// Windows install and a .deb or .rpm keep OAIY Voice). Without the installer's
/// folder an installed OAIY looked for its voice only beside itself and in the
/// folder it was built in, which is on the machine that built it: "program not
/// found". The desktop's own folder is not one of these: it is searched after
/// the bin folder ([`later_program_dirs`]).
fn oaiy_program_dirs(env: Option<PathBuf>, beside: Option<PathBuf>, bundled: Option<PathBuf>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = env.into_iter().collect();
    dirs.extend(beside.map(|dir| dir.join("engines")));
    dirs.extend(bundled);
    dirs
}

/// The standard per-user install location an installer like Ollama's `OllamaSetup.exe` drops
/// `<cmd>.exe` into: `%LOCALAPPDATA%\Programs\<cmd>\<cmd>.exe`. Probed directly because such
/// installers add themselves only to the PERSISTED registry PATH — the already-running
/// OAIY Desktop's in-process PATH (captured at launch) doesn't pick that up until a restart, so
/// without this a just-installed ollama reads as "not installed" and refuses to start. (The
/// Windows FS is case-insensitive, so the bare `ollama` resolves the installer's `Ollama` dir.)
#[cfg(windows)]
fn user_programs_exe(cmd: &str) -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA")?;
    let p = Path::new(&local)
        .join("Programs")
        .join(cmd)
        .join(format!("{cmd}.exe"));
    p.exists().then_some(p)
}
#[cfg(not(windows))]
fn user_programs_exe(_cmd: &str) -> Option<PathBuf> {
    None
}

/// Resolve a Windows system binary to its absolute `%SystemRoot%\System32` path so the
/// companion never launches a planted `cmd.exe`/`powershell.exe`/`taskkill.exe` from an
/// attacker-writable working dir or PATH entry (binary-planting defense-in-depth). Falls back
/// to the bare name if SystemRoot is somehow unset.
#[cfg(windows)]
fn system32_exe(rel: &str) -> String {
    std::env::var_os("SystemRoot")
        .map(|root| {
            Path::new(&root)
                .join("System32")
                .join(rel)
                .display()
                .to_string()
        })
        .unwrap_or_else(|| rel.to_string())
}
#[cfg(not(windows))]
fn system32_exe(rel: &str) -> String {
    rel.to_string()
}

/// Normalize a path for managed-root containment checks: rebuild from lexical
/// components (collapsing repeated separators), drop trailing separators, and
/// on Windows fold `/`→`\` and lowercase.
fn norm_path_key(p: &Path) -> String {
    let mut normalized = PathBuf::new();
    for comp in p.components() {
        normalized.push(comp.as_os_str());
    }
    let s = normalized.display().to_string();
    let s = s.trim_end_matches(['/', '\\']);
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s.to_string()
    }
}

/// Strictly normalize a template-supplied path before any containment or
/// filesystem check: reject UNC/network/device paths, reject any `.` or `..`
/// segment (including non-leading `.` that `Path::components()` would silently
/// elide), and collapse repeated separators via `Path::components()`.
fn lexical_normalize_strict(raw: &str) -> Option<PathBuf> {
    use std::path::{Component, Prefix};
    if raw.is_empty() || raw.starts_with("\\\\") || raw.starts_with("//") {
        return None;
    }
    if raw.split(['/', '\\']).any(|seg| seg == "." || seg == "..") {
        return None;
    }
    let mut normalized = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::CurDir | Component::ParentDir => return None,
            Component::Prefix(pre) => match pre.kind() {
                Prefix::UNC(_, _) | Prefix::VerbatimUNC(_, _) | Prefix::DeviceNS(_) => return None,
                _ => normalized.push(pre.as_os_str()),
            },
            Component::RootDir | Component::Normal(_) => normalized.push(comp.as_os_str()),
        }
    }
    (!normalized.as_os_str().is_empty()).then_some(normalized)
}

/// Resolve symlinks and junctions on the deepest existing ancestor of `p`,
/// preserving any non-existent trailing segments (for globs or not-yet-created
/// paths). When `strict_existing` is true, an existing entry that cannot be
/// canonicalized (e.g. a dangling symlink or broken junction) is rejected.
fn canonicalize_deepest_existing(p: &Path, strict_existing: bool) -> Option<PathBuf> {
    let mut normalized = PathBuf::new();
    for comp in p.components() {
        normalized.push(comp.as_os_str());
    }
    if normalized.as_os_str().is_empty() {
        return None;
    }
    let mut cur = normalized.clone();
    let mut tail = Vec::new();
    loop {
        if let Ok(canon) = std::fs::canonicalize(&cur) {
            let mut out = canon;
            for seg in tail.into_iter().rev() {
                out.push(seg);
            }
            return Some(out);
        }
        if strict_existing && std::fs::symlink_metadata(&cur).is_ok() {
            return None;
        }
        match cur.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                if !cur.pop() {
                    return Some(normalized);
                }
            }
            None => return Some(normalized),
        }
    }
}

fn canonical_path_key(p: &Path) -> String {
    let resolved = canonicalize_deepest_existing(p, false).unwrap_or_else(|| p.to_path_buf());
    norm_path_key(&resolved)
}

/// The result of last reading one template file, plus enough of its metadata
/// to tell whether it has changed since.
///
/// `reload_new_templates` runs on EVERY `GET /api/services`, i.e. every 2s
/// while the Services panel is open, and it used to read and re-parse every
/// template on every one of those calls — all while holding the one global
/// registry Mutex that the same poll needs. Almost every call parses files it
/// has already parsed, to reach a `continue`, because the service is already
/// loaded.
///
/// Keyed on (mtime, len) rather than content: both come from the directory
/// entry we already have to stat, so an unchanged file costs no read and no
/// parse at all. A rewritten file changes at least one of them — NTFS
/// timestamps have 100ns resolution — and an edit that somehow preserved both
/// would simply be picked up on the next genuine change.
struct TemplateProbe {
    mtime: Option<std::time::SystemTime>,
    len: u64,
    /// The id it loaded as, or the parse error it produced.
    outcome: Result<String, String>,
}

pub struct Registry {
    services: HashMap<String, ServiceRuntime>,
    /// Root config dir — `${dataDir}` placeholder. Contains
    /// `templates/`, `scripts/`, `bin/`, `venvs/` subdirs.
    data_dir: PathBuf,
    /// Resolved models dir — the `${modelsDir}` placeholder + the
    /// `OAIY_MODELS_DIR` install env. Usually `<dataDir>/models`, but can be
    /// a user-chosen folder on another drive (set in Settings).
    models_dir: PathBuf,
    /// All model search roots, primary first: `[models_dir] ++ extra`. Powers
    /// the `${modelDirs}` placeholder + `OAIY_MODEL_DIRS` env (os-pathsep list)
    /// so a service can scan several drives (e.g. `E:\models` AND `E:\ckpts`)
    /// for its weights. Deduped; primary stays index 0 for back-compat.
    model_dirs: Vec<PathBuf>,
    /// Per-service GPU pin: serviceId → GPU index, applied as `CUDA_VISIBLE_DEVICES` at
    /// start() so heavy services don't all default to GPU 0 and thrash. Absent ⇒ the
    /// service's own default placement. Set live from the GPU picker; takes effect on the
    /// next start.
    service_gpus: HashMap<String, u32>,
    /// Services the user explicitly asked to start with the app, by id.
    ///
    /// Deliberately NOT the same thing as the running note (see
    /// [`Registry::remember_running`]): that restores whatever happened to be
    /// up last time, which is a guess about intent. This is the intent itself,
    /// so a service the user stopped mid-session still comes back next launch.
    /// Held here rather than in the Tauri config because `oaiy-server` boots
    /// the same registry with no `AppHandle` to read config from — a flag only
    /// the GUI could honour would silently do nothing headless.
    autostart: std::collections::HashSet<String>,
    /// Templates that failed to load on the last scan, for the snapshot.
    /// Rebuilt wholesale by `reload_new_templates` (which runs on every
    /// /api/services poll), so fixing the file clears the report by itself.
    template_errors: Vec<TemplateLoadError>,
    /// What each `templates/*.json` looked like last time we read it, keyed by
    /// path. See [`Registry::reload_new_templates`].
    template_probes: HashMap<PathBuf, TemplateProbe>,
    /// Ids being uninstalled: their files are removed outside the lock ([`Registry::begin_uninstall`]), and nothing
    /// starts, installs or deletes them meanwhile.
    uninstalling: std::collections::HashSet<String>,
    /// The processes a stop killed that had not exited when it stopped waiting for them, each reaped by a thread of its own
    /// ([`kill_tree_and_reap`]): what an update waits for before the installer writes over their programs
    /// ([`Registry::still_exiting`]).
    exiting: Reaping,
}

/// A process OAIY killed that had not exited when the stop stopped waiting for it ([`REAP_GRACE`]): a thread of its own goes on
/// waiting ([`kill_tree_and_reap`]), and this says when that wait has returned. Until then the process may still hold its program's
/// file, which an update's installer cannot write over (Windows).
#[derive(Clone, Debug)]
pub struct StillExiting {
    /// The service (or its install) and the process, for the log: "oaiy-voice (pid 4242)".
    pub what: String,
    reaped: Arc<std::sync::atomic::AtomicBool>,
}

impl StillExiting {
    /// Whether it has exited: its reaping thread's wait returned.
    pub fn gone(&self) -> bool {
        self.reaped.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// The [`StillExiting`] the stops have left. What has exited is dropped whenever another is noted or they are asked for, so the
/// list is never longer than what is being reaped.
#[derive(Debug, Default)]
struct Reaping(Vec<StillExiting>);

impl Reaping {
    /// What a kill left exiting, if anything ([`kill_tree_and_reap`]'s answer).
    fn note(&mut self, still: Option<StillExiting>) {
        self.0.retain(|e| !e.gone());
        self.0.extend(still);
    }

    fn now(&mut self) -> Vec<StillExiting> {
        self.0.retain(|e| !e.gone());
        self.0.clone()
    }
}

/// Read the explicit start-with-the-app list from a data dir.
///
/// A free function because `Registry::init` needs it before there is a `Self`.
/// Every failure — missing file (the normal case on a fresh install), bad JSON,
/// unreadable — is an empty set: a preference file we cannot read must not stop
/// the app booting, and starting nothing is the safe direction to fail in.
fn read_autostart_note(data_dir: &Path) -> std::collections::HashSet<String> {
    std::fs::read_to_string(data_dir.join("services-autostart.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
        .map(|v| v.into_iter().collect())
        .unwrap_or_default()
}

/// Seed a built-in plumbing script, refreshing it when we ship a new
/// version — but never clobbering a copy the user has hand-edited. A
/// hidden `.<name>.seed` snapshot records what we last wrote, so we can
/// tell an untouched auto-seed (safe to refresh) from a user edit (leave
/// alone). Same policy as the model catalog (see catalog.rs):
///   - target missing                 → write file + snapshot
///   - target == snapshot, bundle new → refresh both (ship the fix)
///   - target != snapshot             → user edited; leave it alone
///   - snapshot missing (older build) → treat as old auto-seed; refresh
///     and start tracking. (Scripts are plumbing, rarely hand-edited, so
///     this one-time refresh is an acceptable trade for shipping fixes.)
fn seed_builtin_script(target: &Path, snapshot: &Path, body: &str) -> std::io::Result<()> {
    // Shell scripts must be LF — a CRLF copy (e.g. from a core.autocrlf=true
    // checkout that reached include_str!) breaks under `sh` on Linux. Normalize
    // .sh bodies to LF defensively; the repo .gitattributes is the primary guard.
    let lf;
    let body: &str = if target.extension().and_then(|e| e.to_str()) == Some("sh") {
        lf = body.replace("\r\n", "\n");
        &lf
    } else {
        body
    };
    // (a hand-edit saved as UTF-16 is still a hand-edit: read as text, not left to look like no file)
    let current = match crate::secret_file::read_text(target) {
        crate::secret_file::Text::Text(current) => Some(current),
        _ => None,
    };
    match current {
        None => {
            std::fs::write(target, body)?;
            let _ = std::fs::write(snapshot, body);
        }
        Some(current) => match std::fs::read_to_string(snapshot).ok() {
            Some(snap) => {
                if current.trim() == snap.trim() && current.trim() != body.trim() {
                    std::fs::write(target, body)?;
                    let _ = std::fs::write(snapshot, body);
                }
            }
            None => {
                std::fs::write(target, body)?;
                let _ = std::fs::write(snapshot, body);
            }
        },
    }
    Ok(())
}

/// Keep a built-in template that no longer parses as `<name>.corrupt` (`.corrupt.1`, and so on: no earlier one is
/// replaced), so that the seed below writes the shipped one in its place. Left where it is, it cost the service (OAIY
/// Voice, and with it the voice of every call) until someone repaired the file by hand, and a hand-edit is not the
/// seed's to overwrite: a file that still parses is one. One with a typo is one too, and nothing tells it from damage,
/// so what is kept is told in `template_errors` for as long as it is there ([`kept_template_errors`]).
///
/// Answers whether the seed may go on: not over a file that is there and could not be read or kept, which may be a
/// good one. It is left to the load below to report.
fn set_aside_broken_template(target: &Path) -> bool {
    use crate::secret_file::{keep_aside, read_text_patiently, Patience, Text};
    let why = match read_text_patiently(target, &Patience::default().start) {
        Text::Missing => return true,
        Text::Text(raw) => match serde_json::from_str::<ServiceTemplate>(&raw) {
            Ok(_) => return true,
            Err(e) => e.to_string(),
        },
        Text::Undecodable(why) => why,
        Text::Unreadable(e) => {
            log::warn!("built-in template {} could not be read ({e}), and is left as it is", target.display());
            return false;
        }
    };
    match keep_aside(target) {
        Ok(aside) => {
            log::warn!("built-in template {} could not be read ({why}): it is kept as {}, and the shipped one is back", target.display(), aside.display());
            // (it could only be copied: gone or not, the seed below leaves what is there, and the load reports it)
            let _ = std::fs::remove_file(target);
            true
        }
        Err(e) => {
            log::warn!("built-in template {} could not be read ({why}) or kept aside: {e}", target.display());
            false
        }
    }
}

/// A template's text, or why there is none to go on; `None` for a file that is not there (any more). A busy file is
/// waited for as `pauses` say, and a file in another encoding read: a person's own, saved by PowerShell 5.1 as UTF-16,
/// stopped the registry from starting at all.
fn template_text(path: &Path, pauses: &[std::time::Duration]) -> Option<Result<String, String>> {
    use crate::secret_file::{read_text_patiently, Text};
    match read_text_patiently(path, pauses) {
        Text::Missing => None,
        Text::Text(raw) => Some(Ok(raw)),
        Text::Undecodable(why) => Some(Err(format!("it is not text ({why})"))),
        Text::Unreadable(e) => Some(Err(format!("it could not be read ({e}): another program may have it open, or its permissions may not let OAIY read it, and it is read again"))),
    }
}

/// What is kept of the built-in templates that were set aside: one entry each, for as long as the file is there, so that
/// a person's edit is found where it went and they know why the shipped template is back.
fn kept_template_errors(templates_dir: &Path) -> Vec<TemplateLoadError> {
    let mut kept = Vec::new();
    for (name, _) in BUILTIN_TEMPLATES {
        for aside in crate::secret_file::kept_aside(&templates_dir.join(name)) {
            let why = match template_text(&aside, &[]) {
                Some(Ok(raw)) => serde_json::from_str::<ServiceTemplate>(&raw).err().map(|e| e.to_string()),
                Some(Err(why)) => Some(why),
                None => None,
            };
            let file = file_label(&aside);
            kept.push(TemplateLoadError {
                error: format!(
                    "{name} did not load ({}), so the template OAIY ships was put back in its place and the service still works. What was in the file is kept as {file} in the same folder: if that was your edit, repair it there and copy it over {name}. This message goes when {file} is removed.",
                    why.as_deref().unwrap_or("it could not be parsed"),
                ),
                file,
            });
        }
    }
    kept
}

/// A package-file name is safe iff it's a bare filename (no path separator / `..` /
/// drive prefix) and not hidden — package files live directly in `scripts/`.
fn is_safe_script_name(name: &str) -> bool {
    Path::new(name)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|f| f == name)
        .unwrap_or(false)
        && !name.starts_with('.')
}

/// Script names OWNED by the built-ins: every `BUILTIN_SCRIPTS` key plus every file a built-in
/// TEMPLATE bundles (install-oaiy-voice.ps1, …). An imported package must never be
/// allowed to write any of these — they're seeded from the trusted compiled-in source, and
/// overwriting one would trojan a DIFFERENT, trusted service (RCE the next time the user
/// installs/starts it).
fn reserved_script_names() -> &'static std::collections::HashSet<String> {
    static SET: std::sync::OnceLock<std::collections::HashSet<String>> = std::sync::OnceLock::new();
    SET.get_or_init(|| builtin_script_bodies().keys().cloned().collect())
}

/// What each name in [`reserved_script_names`] holds as compiled in: a built-in script's body, or the file a built-in template
/// bundles.
fn builtin_script_bodies() -> &'static HashMap<String, String> {
    static BODIES: std::sync::OnceLock<HashMap<String, String>> = std::sync::OnceLock::new();
    BODIES.get_or_init(|| {
        let mut bodies = HashMap::new();
        for (name, body) in BUILTIN_SCRIPTS {
            bodies.insert((*name).to_string(), (*body).to_string());
        }
        for (_, body) in BUILTIN_TEMPLATES {
            if let Ok(t) = serde_json::from_str::<ServiceTemplate>(body) {
                bodies.extend(t.files);
            }
        }
        bodies
    })
}

/// Whether `body` is what the built-in seeds as `name` (line endings and the space around it aside): the built-in template's
/// own copy of its file, read back from its seeded template at every start.
fn is_builtin_body(name: &str, body: &str) -> bool {
    let plain = |text: &str| text.replace("\r\n", "\n").trim().to_string();
    builtin_script_bodies().get(name).is_some_and(|builtin| plain(builtin) == plain(body))
}

/// Seed every built-in template's bundled `files` from the COMPILED-IN source (trusted), so the
/// reserved-name guard in `materialize_package_files` can then refuse an imported package from
/// overwriting them.
fn seed_builtin_template_files(scripts_dir: &Path) {
    for (_, body) in BUILTIN_TEMPLATES {
        if let Ok(t) = serde_json::from_str::<ServiceTemplate>(body) {
            for (name, fbody) in &t.files {
                if !is_safe_script_name(name) {
                    continue;
                }
                let target = scripts_dir.join(name);
                let snap = scripts_dir.join(format!(".{name}.seed"));
                if let Err(e) = seed_builtin_script(&target, &snap, fbody) {
                    log::warn!("could not seed built-in template file {name}: {e}");
                }
            }
        }
    }
}

/// Write a NON-BUILT-IN (imported) package's bundled `files` into the shared scripts dir so its
/// install/run commands resolve. SECURITY: refuses any name owned by a built-in script/template
/// (so a malicious import can't overwrite a trusted service's script — cross-service RCE) and
/// any non-reserved name already owned by a DIFFERENT package (tracked via a `.<name>.owner`
/// sidecar). Built-in templates' own files are seeded by `seed_builtin_template_files`, not here.
///
/// The built-in template's own files come through here too, at every start (its seeded copy in
/// `templates/` carries them): those are what the seed wrote from the compiled-in source, so
/// nothing is refused and nothing is said. What it refuses it logs, and answers.
fn materialize_package_files(scripts_dir: &Path, template_id: &str, files: &HashMap<String, String>) -> Vec<String> {
    let mut refused = Vec::new();
    let mut refuse = |why: String| {
        log::warn!("{why}");
        refused.push(why);
    };
    for (name, body) in files {
        if !is_safe_script_name(name) {
            refuse(format!("skipping package file with unsafe/hidden name: {name}"));
            continue;
        }
        if reserved_script_names().contains(name) {
            if !is_builtin_body(name, body) {
                refuse(format!("template '{template_id}': refusing to overwrite built-in script '{name}'"));
            }
            continue;
        }
        let target = scripts_dir.join(name);
        let owner = scripts_dir.join(format!(".{name}.owner"));
        // Don't clobber a non-reserved script another package (or an unmarked pre-existing
        // file) owns — only refresh one this same template wrote.
        if target.exists()
            && std::fs::read_to_string(&owner)
                .ok()
                .as_deref()
                .map(str::trim)
                != Some(template_id)
        {
            refuse(format!("template '{template_id}': refusing to overwrite script '{name}' owned by another package"));
            continue;
        }
        let snap = scripts_dir.join(format!(".{name}.seed"));
        match seed_builtin_script(&target, &snap, body) {
            Ok(()) => {
                let _ = std::fs::write(&owner, template_id);
            }
            Err(e) => log::warn!("could not materialize package file {name}: {e}"),
        }
    }
    refused
}

/// What the startup cleanup did with the templates of retired services.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct RetireReport {
    /// Seeded copies it removed (file names in `<data>/templates`).
    pub removed: Vec<String>,
    /// Copies it kept because OAIY did not write them as they are: edited, or
    /// written by the person under the same name.
    pub kept: Vec<String>,
}

/// A template body as the retirement check compares it: line endings as LF and
/// surrounding whitespace trimmed — the leniency `seed_builtin_script` already
/// allows (`trim()`), plus CRLF, which a checkout with `core.autocrlf` adds.
fn normalized_template(body: &str) -> String {
    body.replace("\r\n", "\n").trim().to_string()
}

/// SHA-256 (hex) of [`normalized_template`], as [`RetiredBuiltin::shipped`] lists them.
fn template_digest(body: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(normalized_template(body).as_bytes()))
}

/// Whether `current` is a copy OAIY seeded: it is what OAIY last wrote beside
/// it (its `.seed` snapshot — the same test `seed_builtin_script` uses to tell
/// an untouched seed from an edit), or, with the snapshot gone, one of the
/// versions OAIY shipped.
fn is_seeded_copy(current: &str, snapshot: Option<&str>, shipped: &[&str]) -> bool {
    let current = normalized_template(current);
    if snapshot.is_some_and(|s| normalized_template(s) == current) {
        return true;
    }
    let digest = template_digest(&current);
    shipped.iter().any(|h| *h == digest)
}

/// Remove, from `templates_dir`, the copies OAIY seeded of the services in
/// [`RETIRED_BUILTINS`], with the `.seed` snapshots beside them.
fn retire_seeded_templates(templates_dir: &Path) -> RetireReport {
    retire_templates(templates_dir, RETIRED_BUILTINS)
}

/// [`retire_seeded_templates`] over any list, so a test can bring its own.
///
/// A copy OAIY did not write as it is — edited, or written by the person under
/// the same name — is kept, and the log says so. Nothing outside
/// `templates_dir` is touched: a retired service's scripts, venv, binaries and
/// models stay where they are, and no program is uninstalled (a system-wide
/// Ollama stays installed; OAIY just stops listing it).
///
/// Idempotent: once the seeded copies are gone there is nothing left to match,
/// and a kept copy is kept again.
fn retire_templates(templates_dir: &Path, retired: &[RetiredBuiltin]) -> RetireReport {
    let mut report = RetireReport::default();
    for r in retired {
        let path = templates_dir.join(r.file);
        let snap = templates_dir.join(format!(".{}.seed", r.file));
        let current = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Already gone (an earlier startup, or the person deleted it).
                // A snapshot left behind is only OAIY's bookkeeping for it.
                if snap.is_file() {
                    match std::fs::remove_file(&snap) {
                        Ok(()) => log::info!("removed templates/.{}.seed: the '{}' service is retired", r.file, r.id),
                        Err(e) => log::warn!("could not remove templates/.{}.seed: {e}", r.file),
                    }
                }
                continue;
            }
            Err(e) => {
                log::warn!(
                    "kept templates/{}: could not read it ({e}), so it cannot be shown to be a copy OAIY seeded",
                    r.file
                );
                report.kept.push(r.file.to_string());
                continue;
            }
        };
        let snapshot = std::fs::read_to_string(&snap).ok();
        if !is_seeded_copy(&current, snapshot.as_deref(), r.shipped) {
            log::info!(
                "kept templates/{}: the '{}' service is retired from OAIY's built-ins, but this copy \
                 is not one OAIY seeded (edited, or written under the same name), so it stays; \
                 delete the file to remove it",
                r.file,
                r.id
            );
            report.kept.push(r.file.to_string());
            continue;
        }
        match std::fs::remove_file(&path) {
            Ok(()) => {
                if snap.is_file() {
                    if let Err(e) = std::fs::remove_file(&snap) {
                        log::warn!("could not remove templates/.{}.seed: {e}", r.file);
                    }
                }
                log::info!(
                    "removed templates/{}: the '{}' service is retired (OAIY's engine does this now); \
                     its scripts, venv and models were left where they are",
                    r.file,
                    r.id
                );
                report.removed.push(r.file.to_string());
            }
            Err(e) => {
                log::warn!("could not remove the retired templates/{}: {e}", r.file);
                report.kept.push(r.file.to_string());
            }
        }
    }
    report
}

impl Registry {
    /// Seed user dir if empty and load every template. `models_dir` is the
    /// resolved downloads/weights root (override or `<dataDir>/models`);
    /// `extra_model_dirs` are additional read-only search roots (e.g.
    /// `E:\ckpts`) the user registered in Settings — together they form the
    /// `${modelDirs}` / `OAIY_MODEL_DIRS` search list.
    pub fn init(
        data_dir: PathBuf,
        models_dir: PathBuf,
        extra_model_dirs: Vec<PathBuf>,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(data_dir.join("templates"))?;
        std::fs::create_dir_all(data_dir.join("scripts"))?;
        std::fs::create_dir_all(data_dir.join("bin"))?;
        std::fs::create_dir_all(&models_dir)?;

        // Templates re-seed on change via a snapshot — same policy as the
        // scripts below (seed_builtin_script): ship fixes to built-in
        // templates without clobbering a copy the user has hand-edited. A
        // missing snapshot (older build that used write-if-not-exists) is
        // treated as an untouched auto-seed and refreshed once, then tracked
        // — so e.g. a corrected oaiy-voice.json reaches existing installs.
        for (name, body) in BUILTIN_TEMPLATES {
            let p = data_dir.join("templates").join(name);
            let snap = data_dir.join("templates").join(format!(".{name}.seed"));
            if !set_aside_broken_template(&p) {
                continue;
            }
            if let Err(e) = seed_builtin_script(&p, &snap, body) {
                log::warn!("could not seed built-in template {name}: {e}");
            }
        }
        // Scripts are plumbing (install .ps1 + the playwright server .py),
        // not user-facing config like templates. We still ship fixes to
        // them, so — unlike templates — re-seed on change via a snapshot,
        // never clobbering a copy the user has actually edited. Mirrors the
        // catalog's seed-snapshot policy (catalog.rs).
        for (name, body) in BUILTIN_SCRIPTS {
            let p = data_dir.join("scripts").join(name);
            let snap = data_dir.join("scripts").join(format!(".{name}.seed"));
            if let Err(e) = seed_builtin_script(&p, &snap, body) {
                log::warn!("could not seed built-in script {name}: {e}");
            }
        }
        // Seed built-in TEMPLATES' bundled files (install-oaiy-voice.ps1, …) from
        // the trusted compiled-in source, so the reserved-name guard in
        // materialize_package_files refuses any imported package from overwriting them.
        seed_builtin_template_files(&data_dir.join("scripts"));

        // Remove the seeded copies of services OAIY no longer ships BEFORE
        // loading, so they are never loaded (and their bundled scripts are not
        // laid down again). Nothing can be running under this registry yet — it
        // is still being built, and services start later (`autostart_on_boot`)
        // — so there is nothing to stop first.
        retire_seeded_templates(&data_dir.join("templates"));

        let mut services = HashMap::new();
        let mut template_errors = kept_template_errors(&data_dir.join("templates"));
        for entry in std::fs::read_dir(data_dir.join("templates"))? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let raw = match template_text(&path, &crate::secret_file::Patience::default().start) {
                None => continue,
                Some(Ok(raw)) => raw,
                Some(Err(error)) => {
                    log::warn!("skipping template {}: {error}", path.display());
                    template_errors.push(TemplateLoadError { file: file_label(&path), error });
                    continue;
                }
            };
            match serde_json::from_str::<ServiceTemplate>(&raw) {
                Ok(t) => {
                    // Self-contained packages carry their scripts inline; lay
                    // them down so install/run can find them by name.
                    if !t.files.is_empty() {
                        materialize_package_files(&data_dir.join("scripts"), &t.id, &t.files);
                    }
                    let id = t.id.clone();
                    services.insert(id, ServiceRuntime::new(t));
                }
                Err(e) => {
                    log::warn!("skipping bad template {}: {}", path.display(), e);
                    template_errors.push(TemplateLoadError {
                        file: file_label(&path),
                        error: e.to_string(),
                    });
                }
            }
        }

        log::info!(
            "registry loaded {} service(s) from {}",
            services.len(),
            data_dir.display()
        );
        let model_dirs = combine_model_dirs(&models_dir, extra_model_dirs);
        let autostart = read_autostart_note(&data_dir);
        let mut registry = Self {
            services,
            data_dir,
            models_dir,
            model_dirs,
            service_gpus: HashMap::new(),
            autostart,
            template_errors,
            template_probes: HashMap::new(),
            uninstalling: Default::default(),
            exiting: Reaping::default(),
        };
        registry.forget_retired_services();
        registry.restore_voice_backend();
        Ok(registry)
    }

    /// Last-resort in-memory registry with NO templates and NO filesystem work.
    /// Used when both the data dir AND the temp-dir fallback are unwritable, so
    /// the tray/UI still comes up (degraded) instead of panicking at startup.
    pub fn empty(data_dir: PathBuf, models_dir: PathBuf) -> Self {
        let model_dirs = combine_model_dirs(&models_dir, Vec::new());
        Self {
            services: HashMap::new(),
            data_dir,
            models_dir,
            model_dirs,
            service_gpus: HashMap::new(),
            // The degraded registry has no services to start, and its data dir
            // is by definition unwritable — reading the note would only ever
            // produce ids nothing can act on.
            autostart: std::collections::HashSet::new(),
            template_errors: Vec::new(),
            template_probes: HashMap::new(),
            uninstalling: Default::default(),
            exiting: Reaping::default(),
        }
    }

    /// Root config dir. Used by the gui-feature config/migration Tauri commands;
    /// the `#[allow(dead_code)]` keeps the headless (`--no-default-features`)
    /// build — where those callers are cfg'd out — warning-free.
    #[allow(dead_code)]
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Resolved models dir (override or `<dataDir>/models`). Used by the
    /// config snapshot to report where models actually live.
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// All model search roots, primary first. Powers `${modelDirs}`.
    /// (Exposed for completeness alongside `extra_model_dirs()`; the env/ctx
    /// paths read the field directly via `join_model_dirs`.)
    ///
    /// Clone these and drop the lock before walking them: a walk of a library
    /// of 40 GB checkpoints is slow, and this lock is the same one every
    /// `/api/services` poll and every start/stop needs.
    #[allow(dead_code)]
    pub fn model_dirs(&self) -> &[PathBuf] {
        &self.model_dirs
    }

    /// The additional roots beyond the primary `models_dir` (what Settings
    /// shows + edits). Just `model_dirs[1..]`.
    pub fn extra_model_dirs(&self) -> Vec<String> {
        self.model_dirs
            .iter()
            .skip(1)
            .map(|p| p.display().to_string())
            .collect()
    }

    /// Replace the extra search roots (live — the next service start picks
    /// them up via `${modelDirs}` / `OAIY_MODEL_DIRS`). Primary stays index 0.
    pub fn set_extra_model_dirs(&mut self, extra: Vec<PathBuf>) {
        self.model_dirs = combine_model_dirs(&self.models_dir, extra);
    }

    /// The GPU index pinned for a service, if any (`None` ⇒ default placement).
    pub fn service_gpu(&self, id: &str) -> Option<u32> {
        self.service_gpus.get(id).copied()
    }

    /// Pin a service to a GPU index (or clear with `None`). Applied as
    /// `CUDA_VISIBLE_DEVICES` on the next start(); no effect on a running process.
    pub fn set_service_gpu(&mut self, id: &str, gpu: Option<u32>) {
        match gpu {
            Some(n) => {
                self.service_gpus.insert(id.to_string(), n);
            }
            None => {
                self.service_gpus.remove(id);
            }
        }
    }

    /// Replace the whole per-service GPU map (loads the saved config at startup).
    pub fn set_service_gpus(&mut self, map: HashMap<String, u32>) {
        self.service_gpus = map;
    }

    /// The live port of a service by id (e.g. to reach OAIY Voice's own API).
    pub fn service_port(&self, id: &str) -> Option<u16> {
        self.services.get(id).map(|s| s.port)
    }

    pub(crate) fn running_service_lease(&self, id: &str) -> Option<RunningServiceLease> {
        let service = self.services.get(id)?;
        let runner = service.runner.as_ref()?;
        (service.status == ServiceStatus::Running && service.port != 0 && runner.is_running())
            .then(|| RunningServiceLease { port: service.port, runner: runner.clone() })
    }

    pub(crate) fn holds_running_service(&self, id: &str, lease: &RunningServiceLease) -> bool {
        self.running_service_lease(id).is_some_and(|current|
            current.port == lease.port && Arc::ptr_eq(&current.runner, &lease.runner))
    }

    /// True when `p` resolves inside a managed root (`${dataDir}` — which
    /// contains bin/scripts/venvs/services — or any model dir). The uninstall
    /// guard so a template's declared paths can't reach outside what OAIY owns.
    fn path_within_managed_root(&self, p: &Path) -> bool {
        use std::path::{Component, Prefix};
        if p.components().any(|c| match c {
            Component::CurDir | Component::ParentDir => true,
            Component::Prefix(pre) => matches!(
                pre.kind(),
                Prefix::UNC(_, _) | Prefix::VerbatimUNC(_, _) | Prefix::DeviceNS(_)
            ),
            _ => false,
        }) {
            return false;
        }
        let target = canonical_path_key(p);
        if target.is_empty() {
            return false;
        }
        std::iter::once(&self.data_dir)
            .chain(self.model_dirs.iter())
            .any(|root| {
                let r = canonical_path_key(root);
                !r.is_empty()
                    && (target == r
                        || target.starts_with(&format!("{r}{}", std::path::MAIN_SEPARATOR)))
            })
    }

    /// Strictly normalize and canonicalize a template-supplied path, ensuring it
    /// is non-UNC, has no `.`/`..` segments, defeats symlinks/junctions via
    /// deepest-existing ancestor canonicalization, and stays within a managed root.
    fn normalize_managed_path(&self, raw: &str) -> Option<PathBuf> {
        let lex = lexical_normalize_strict(raw)?;
        let canon = canonicalize_deepest_existing(&lex, true)?;
        self.path_within_managed_root(&canon).then_some(canon)
    }

    /// True when `p` is EXACTLY one of the managed roots (data dir or a model
    /// dir). Used to refuse a glob sitting directly in a root, which would
    /// enumerate the whole root.
    fn is_managed_root(&self, p: &Path) -> bool {
        let t = canonical_path_key(p);
        !t.is_empty()
            && std::iter::once(&self.data_dir)
                .chain(self.model_dirs.iter())
                .any(|r| canonical_path_key(r) == t)
    }

    /// Defense-in-depth denylist: true when `p` IS or sits anywhere UNDER a sensitive
    /// non-service subtree of `data_dir` (`t == dir || t.starts_with(dir + sep)`).
    /// Ensures service `uninstall.paths` and `installedMarker` can never delete or overwrite
    /// OAIY's credentials, plugins, flows, runtimes, backups, links, logs, personal data, or templates.
    fn is_sensitive_non_service_subtree(&self, p: &Path) -> bool {
        let t = canonical_path_key(p);
        if t.is_empty() {
            return true;
        }
        let sep = std::path::MAIN_SEPARATOR;
        const SENSITIVE_SUBTREES: &[&str] = &[
            "auth",
            "plugins",
            "plugin-data",
            "flows",
            "voices",
            "python",
            "node",
            "ai",
            "backup",
            "link",
            "relay",
            "companion",
            "logs",
            "contacts",
            "calendar",
            "messages",
            "ring",
            "templates",
            "scripts",
        ];
        SENSITIVE_SUBTREES.iter().any(|sub| {
            let dir = canonical_path_key(&self.data_dir.join(sub));
            !dir.is_empty() && (t == dir || t.starts_with(&format!("{dir}{sep}")))
        })
    }

    /// Explicit allowlist of service-owned parent roots: true only when `p` is a strict
    /// non-root descendant of `${dataDir}/bin/`, `${dataDir}/venvs/`, `${dataDir}/services/`,
    /// or one of the configured `model_dirs` entries.
    fn is_within_service_owned_root(&self, p: &Path) -> bool {
        let t = canonical_path_key(p);
        if t.is_empty() {
            return false;
        }
        let sep = std::path::MAIN_SEPARATOR;
        ["bin", "venvs", "services"]
            .into_iter()
            .map(|sub| self.data_dir.join(sub))
            .chain(self.model_dirs.iter().cloned())
            .any(|root| {
                let r = canonical_path_key(&root);
                !r.is_empty() && t.starts_with(&format!("{r}{sep}"))
            })
    }

    /// True when `p` is a managed root, a shared service root (`bin`/`venvs`/`services`),
    /// or inside any sensitive non-service subtree under `data_dir`.
    fn is_protected_uninstall_root(&self, p: &Path) -> bool {
        if self.is_managed_root(p) || self.is_sensitive_non_service_subtree(p) {
            return true;
        }
        let t = canonical_path_key(p);
        !t.is_empty()
            && ["bin", "venvs", "services"]
                .iter()
                .any(|sub| canonical_path_key(&self.data_dir.join(sub)) == t)
    }

    /// True when `p` is permitted as a service `uninstall.paths` entry or `installedMarker`
    /// target: strictly inside an allowlisted service-owned root AND outside every protected
    /// root and sensitive non-service subtree.
    fn is_allowed_service_artifact_path(&self, p: &Path) -> bool {
        self.is_within_service_owned_root(p) && !self.is_protected_uninstall_root(p)
    }

    /// Remove the files/dirs a service's `uninstall` spec declares, so the user
    /// can clean-reinstall (e.g. swap an old build for a new one).
    /// Each path is placeholder-expanded; a `*` in the final segment globs that
    /// dir. Every path is guarded to stay inside a managed root and to contain
    /// no `..`. The service must be stopped. Returns the count removed.
    pub fn uninstall(&mut self, id: &str) -> Result<usize, String> {
        let paths = self.begin_uninstall(id)?;
        let removed = remove_uninstall_paths(&paths);
        self.finish_uninstall(id, removed);
        Ok(removed)
    }

    /// An uninstall's checks, and the paths it removes, resolved: the removal ([`remove_uninstall_paths`]) needs no
    /// lock, and a venv of gigabytes removed under the registry's held every services poll, start and stop for as long.
    /// The service is held from starting, installing or being deleted until [`Self::finish_uninstall`].
    pub fn begin_uninstall(&mut self, id: &str) -> Result<Vec<String>, String> {
        if self.uninstalling.contains(id) {
            return Err("it is being uninstalled already".into());
        }
        voice_backend::updating(id)?;
        let (status, spec, port, alive) = {
            let svc = self.services.get(id).ok_or("unknown service")?;
            (svc.status, svc.template.uninstall.clone(), svc.port, process_alive(svc))
        };
        // (installing too: its installer would be left running, writing into what is removed; and a process alive
        // under an Errored status holds the files open)
        if matches!(status, ServiceStatus::Running | ServiceStatus::Starting | ServiceStatus::Installing) || alive {
            return Err(if status == ServiceStatus::Installing { "wait for the install to finish (or cancel it) before uninstalling".into() } else { "stop the service before uninstalling it".into() });
        }
        let spec: UninstallSpec = spec.ok_or("this service has no uninstall defined")?;

        let ctx = self.ctx(port);
        let mut paths = Vec::new();
        for raw in &spec.paths {
            let resolved = os_fix_path(substitute(raw, &ctx));
            let Some(canonical) = self.normalize_managed_path(&resolved) else {
                log::warn!("uninstall {id}: skipping invalid or out-of-root path: {resolved}");
                continue;
            };
            // Require the target to be a strict non-root descendant of an explicit service-owned
            // root (`${dataDir}/bin/`, `${dataDir}/venvs/`, `${dataDir}/services/`, or a configured
            // `model_dirs` entry) and outside every sensitive non-service subtree (`auth/`,
            // `plugins/`, `backup/`, …).
            if !self.is_allowed_service_artifact_path(&canonical) {
                log::warn!("uninstall {id}: refusing non-service or protected path: {resolved}");
                continue;
            }
            // Refuse a glob sitting DIRECTLY in a managed root or protected structural dir
            // (e.g. `${modelsDir}/*`, `${dataDir}/bin/*.*`, `${dataDir}/auth/*`).
            if canonical
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|f| f.contains('*'))
                && canonical
                    .parent()
                    .is_some_and(|par| self.is_protected_uninstall_root(par))
            {
                log::warn!("uninstall {id}: refusing protected-root glob: {resolved}");
                continue;
            }
            paths.push(canonical.display().to_string());
        }
        self.uninstalling.insert(id.to_string());
        Ok(paths)
    }

    /// The end of an uninstall [`Self::begin_uninstall`] began, its files removed.
    pub fn finish_uninstall(&mut self, id: &str, removed: usize) {
        self.uninstalling.remove(id);
        if let Some(svc) = self.services.get_mut(id) {
            svc.set_status(ServiceStatus::Stopped, None);
            svc.error = None;
        }
        log::info!("uninstall {id}: removed {removed} item(s)");
    }

    /// Whether the service's run executable exists on disk. Mirrors start()'s resolution: a
    /// path command must exist; a bare command resolves to ${binDir} first, then PATH (e.g. a
    /// system-installed tool). The fallback "is it installed" signal for a service with no
    /// install-completion marker.
    fn run_command_exists(&self, run_command: &str, port: u16) -> bool {
        let raw = os_fix_path(substitute(run_command, &self.ctx(port)));
        if raw.contains(std::path::is_separator) {
            // NEVER stat a UNC / network path. run.command is attacker-controlled by an
            // imported template, and this runs on every (unprivileged) GET /api/services
            // poll before the service is ever started. A value like `\\attacker\share\x`
            // would make .exists() do an outbound SMB/WebDAV stat — leaking the user's NTLM
            // hash and hanging for the SMB timeout while holding the registry lock (DoS).
            if raw.starts_with("\\\\") || raw.starts_with("//") {
                return false;
            }
            return Path::new(&raw).exists();
        }
        if self.bare_program(&raw).0.is_some() {
            return true;
        }
        std::env::var("PATH").is_ok_and(|path| {
            std::env::split_paths(&path).any(|dir| {
                let p = dir.join(&raw);
                p.exists() || p.with_extension("exe").exists()
            })
        }) || user_programs_exe(&raw).is_some()
    }

    /// The program a bare run command names, as [`pick_program`] chooses it from
    /// OAIY's own folders, `<data>/bin`, the desktop's folder and the
    /// repository's build, with its note for the log when a bin copy is passed
    /// over. None when none of them has it (PATH and the per-user programs
    /// folder are the caller's to try).
    fn bare_program(&self, raw: &str) -> (Option<PathBuf>, Option<String>) {
        let own = oaiy_program_dirs(std::env::var_os("OAIY_ENGINES_DIR").map(PathBuf::from), exe_dir(), installer_engines());
        bare_program_in(raw, own, &self.data_dir.join("bin"), later_program_dirs(exe_dir()))
    }

    /// Validate and canonicalize an `installedMarker` string against allowlisted service-owned roots.
    /// Rejects UNC/network paths, `.`/`..` segments, symlink/junction escapes, paths outside
    /// `${dataDir}/{bin,venvs,services}/` or `model_dirs`, protected root directories, and all
    /// sensitive non-service subtrees (`auth/`, `plugins/`, `backup/`, …).
    fn resolve_install_marker(&self, raw_marker: &str, port: u16) -> Option<PathBuf> {
        let resolved = os_fix_path(substitute(raw_marker, &self.ctx(port)));
        let canon = self.normalize_managed_path(&resolved)?;
        if !self.is_allowed_service_artifact_path(&canon) {
            return None;
        }
        Some(canon)
    }

    /// The resolved, validated path of a service's install-completion marker, if it declares a valid one.
    fn install_marker_path(&self, template: &ServiceTemplate, port: u16) -> Option<PathBuf> {
        let raw = template.installed_marker.as_deref()?;
        self.resolve_install_marker(raw, port)
    }

    /// Whether the service is installed. When the template declares an `installedMarker` — a
    /// venv service whose interpreter exists after step 1 of a multi-GB install, BEFORE the
    /// pip/download that can fail — that marker (written only when the installer exits 0, see
    /// reap_exited) is the source of truth, so a partial/failed install correctly reads as
    /// not-installed (Start hidden, Install shown). Otherwise fall back to "run exe exists".
    fn run_installed(&self, template: &ServiceTemplate, port: u16) -> bool {
        if template.installed_marker.is_some() {
            return self
                .install_marker_path(template, port)
                .is_some_and(|marker| marker.exists());
        }
        self.run_command_exists(&template.run.command, port)
    }

    /// One-time migration for installs that predate the install-completion marker: their venv
    /// interpreter exists but the marker doesn't, so they'd wrongly read as not-installed.
    /// Backfill the marker when the run executable IS present (the prior "installed" heuristic)
    /// but the marker is missing — preserving existing installs' behavior, while NEW installs
    /// get the accurate marker from reap_exited (so a partial install reads as not-installed).
    pub fn backfill_install_markers(&self) {
        // ONE-TIME migration, gated by a persisted sentinel. WITHOUT this gate backfill re-runs
        // every launch and — because run_command_exists only sees the venv interpreter, created
        // at install step 1 — would re-bless a NEW failed install (interpreter present, marker
        // absent) as installed on the next restart, defeating the marker's whole purpose. A
        // pre-feature install already read installed under the old run-exe heuristic, so
        // migrating it ONCE is behavior-preserving; afterwards only reap_exited (installer exit
        // 0) ever writes a marker, so a post-migration partial install stays not-installed.
        let sentinel = self.data_dir.join(".install-markers-backfilled");
        if sentinel.exists() {
            return;
        }
        for svc in self.services.values() {
            // Node can already be present without either of the speech models.
            if svc.lightweight_backend().is_some() {
                continue;
            }
            let Some(marker) = self.install_marker_path(&svc.template, svc.port) else {
                continue;
            };
            if marker.exists()
                || !self.run_command_exists(&svc.template.run.command, svc.port)
            {
                continue;
            }
            if let Some(parent) = marker.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&marker, "installed by oaiy\n");
        }
        let _ = std::fs::write(&sentinel, "");
    }

    /// Where the "what was running" note lives, beside the other registry state.
    fn running_note_path(&self) -> PathBuf {
        self.data_dir.join("services-running.json")
    }

    /// Drop retired services that are no longer loaded from the two boot lists
    /// — "start with the app" and "what was running" — so neither asks for a
    /// service that is gone, and a template later written under the same id
    /// does not arrive already ticked. An id that IS loaded (a template the
    /// person kept or wrote under it) is theirs, and its entries stay.
    ///
    /// Writes only when something was dropped, so a normal startup writes nothing.
    fn forget_retired_services(&mut self) {
        let gone: std::collections::HashSet<&str> = RETIRED_BUILTINS
            .iter()
            .map(|r| r.id)
            .filter(|id| !self.services.contains_key(*id))
            .collect();
        if gone.is_empty() {
            return;
        }
        let ticked = self.autostart.len();
        self.autostart.retain(|id| !gone.contains(id.as_str()));
        if self.autostart.len() != ticked {
            match self.persist_autostart() {
                Ok(()) => log::info!("dropped retired services from the start-with-the-app list"),
                Err(e) => log::warn!("could not drop retired services from the start-with-the-app list: {e}"),
            }
        }
        // Filtered in place rather than through `remember_running`, which writes
        // what is running NOW — nothing, this early — and would forget every
        // other service that was up at the last exit too.
        let path = self.running_note_path();
        let Some(ids) = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
        else {
            return;
        };
        let kept: Vec<&str> = ids
            .iter()
            .map(String::as_str)
            .filter(|id| !gone.contains(id))
            .collect();
        if kept.len() == ids.len() {
            return;
        }
        let written = serde_json::to_string(&kept)
            .map_err(|e| e.to_string())
            .and_then(|body| {
                let tmp = path.with_extension("json.tmp");
                std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
                std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
            });
        match written {
            Ok(()) => log::info!("dropped retired services from the running note"),
            Err(e) => log::warn!("could not drop retired services from the running note: {e}"),
        }
    }

    /// Record which services are up, so a restart can bring them back.
    ///
    /// Called after every successful start/stop rather than only at exit: a
    /// desktop that is killed, crashes, or loses power never runs its shutdown
    /// path, and "restore what was running" is worth exactly nothing if the note
    /// is only written when we exit cleanly.
    pub fn remember_running(&self) {
        self.write_running_note(&self.running_ids());
    }

    /// The ids of the services that are up (running or starting) now.
    pub fn running_ids(&self) -> Vec<String> {
        self.services
            .values()
            .filter(|s| matches!(s.status, ServiceStatus::Running | ServiceStatus::Starting))
            .map(|s| s.template.id.clone())
            .collect()
    }

    /// The ids of the services being installed now.
    pub fn installing_ids(&self) -> Vec<String> {
        self.services.values().filter(|s| s.status == ServiceStatus::Installing).map(|s| s.template.id.clone()).collect()
    }

    /// Write `ids` as the running note: the services the next launch brings back (see [`Self::autostart_on_boot`]).
    /// An update stops every service before it restarts the app, and the app that starts after it should have
    /// what was running before, so it writes what it captured before stopping.
    pub fn write_running_note(&self, ids: &[String]) {
        if let Ok(body) = serde_json::to_string(ids) {
            let path = self.running_note_path();
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, body).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }

    /// Where the explicit "start these with the app" list lives, beside the
    /// running note. Separate file, because the two answer different questions
    /// and one must not be able to corrupt the other.
    fn autostart_note_path(&self) -> PathBuf {
        self.data_dir.join("services-autostart.json")
    }

    /// Is this service marked to start with the app?
    pub fn is_autostart(&self, id: &str) -> bool {
        self.autostart.contains(id)
    }

    /// Mark (or unmark) a service to start with the app, persisting the choice.
    ///
    /// Returns an error only when the choice could not be written: reporting
    /// success for a preference that will be gone at the next launch is the one
    /// outcome worth failing loudly on, since the user would have no way to
    /// tell until the service silently did not come up.
    pub fn set_autostart(&mut self, id: &str, on: bool) -> Result<(), String> {
        if !self.services.contains_key(id) {
            return Err(format!("no such service: {id}"));
        }
        let changed = if on {
            self.autostart.insert(id.to_string())
        } else {
            self.autostart.remove(id)
        };
        if !changed {
            return Ok(());
        }
        self.persist_autostart()
    }

    /// Write the current tick list out, atomically.
    ///
    /// Separate from [`Self::set_autostart`] because `delete_template` also has
    /// to prune the list, and it must not go through the "does this service
    /// exist" guard — by then it deliberately does not.
    fn persist_autostart(&self) -> Result<(), String> {
        // Sorted so the file is stable across writes and diffable by hand.
        let mut ids: Vec<&str> = self.autostart.iter().map(|s| s.as_str()).collect();
        ids.sort_unstable();
        let body = serde_json::to_string(&ids).map_err(|e| format!("serialize autostart: {e}"))?;
        let path = self.autostart_note_path();
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("replace {}: {e}", path.display()))?;
        Ok(())
    }

    /// Ids recorded by [`Self::remember_running`], if any.
    fn remembered_running(&self) -> Vec<String> {
        std::fs::read_to_string(self.running_note_path())
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
            .unwrap_or_default()
    }

    /// The ids [`Self::autostart_on_boot`] will try, in order.
    ///
    /// Split out so the policy can be tested without spawning anything — the
    /// starting itself is the one part of this that cannot be exercised in a
    /// unit test.
    fn boot_start_ids(&self) -> Vec<String> {
        // Explicit choices first, so they are what gets reported when an id is
        // in both lists and a long remembered list cannot delay what the user
        // actually asked for. Sorted for a deterministic order.
        let mut ids: Vec<String> = self.autostart.iter().cloned().collect();
        ids.sort_unstable();
        ids.extend(
            self.remembered_running()
                .into_iter()
                .filter(|id| !self.autostart.contains(id)),
        );
        ids
    }

    /// Start everything that should be up as soon as OAIY is.
    ///
    /// Two sources, deliberately unioned:
    ///  - services the user ticked "start with the app" ([`Self::set_autostart`]),
    ///    which is a standing instruction and holds even if they stopped the
    ///    service by hand five minutes before quitting;
    ///  - whatever happened to be running last time ([`Self::remember_running`]),
    ///    which is a guess at the same intent and stays as a safety net for
    ///    everyone who never ticks anything.
    ///
    /// Returns the ids it started. Without this, a reboot (or just closing the
    /// app) silently takes the whole local runtime offline: a paired page's AI
    /// calls fail and every trigger-fired flow that needs a local service breaks
    /// until a human opens the window and clicks Start on each one.
    pub fn autostart_on_boot(&mut self) -> Vec<String> {
        let mut started = Vec::new();
        for id in self.boot_start_ids() {
            // Only what still exists and isn't already up; a start failure is
            // logged by `start` and must not stop the rest from coming back.
            match self.services.get(&id).map(|s| s.status) {
                Some(ServiceStatus::Running) | Some(ServiceStatus::Starting) => continue,
                Some(_) => {}
                None => continue,
            }
            if self.start(&id).is_ok() {
                started.push(id);
            }
        }
        started
    }

    /// Start anything whose backoff has elapsed. Driven by the same tick as
    /// `reap_exited`, so a crash at 3am is retried without anyone present.
    pub fn run_scheduled_restarts(&mut self) -> Vec<String> {
        let now = Utc::now();
        let due: Vec<String> = self
            .services
            .values()
            .filter(|s| s.restart_at.map(|t| t <= now).unwrap_or(false))
            .map(|s| s.template.id.clone())
            .collect();
        let mut started = Vec::new();
        for id in due {
            if let Some(svc) = self.services.get_mut(&id) {
                svc.restart_at = None;
            }
            match self.start(&id) {
                Ok(()) => started.push(id),
                Err(_) => {
                    // start() has already recorded the error. Schedule the next
                    // attempt (or trip the breaker) so a service that cannot even
                    // spawn is retried on the same bounded schedule.
                    if let Some(svc) = self.services.get_mut(&id) {
                        if svc.restart_attempts < MAX_RESTART_ATTEMPTS {
                            let delay = 2i64.saturating_pow(svc.restart_attempts + 1);
                            svc.restart_attempts += 1;
                            svc.restart_at = Some(Utc::now() + chrono::Duration::seconds(delay));
                        }
                    }
                }
            }
        }
        started
    }

    /// Operator "Repair": clear the breaker and try again from a clean slate.
    ///
    /// Also tears down any process tree still holding on from the last run —
    /// the classic wedge is a dead-but-not-reaped child keeping the port, where
    /// a plain Start just loses the bind race and looks broken for no reason.
    pub fn repair(&mut self, id: &str) -> Result<(), String> {
        if self.uninstalling.contains(id) {
            return Err("it is being uninstalled: wait for that to finish".into());
        }
        let (old_runner, old_installer) = {
            let svc = self
                .services
                .get_mut(id)
                .ok_or_else(|| format!("unknown service {id:?}"))?;
            let old_runner = svc.runner.take();
            let old_installer = svc.installer.take();
            svc.restart_attempts = 0;
            svc.restart_at = None;
            svc.set_status(ServiceStatus::Stopped, None);
            (old_runner, old_installer)
        };
        // Same liveness + bounded reap discipline as start() / install_streaming():
        // kill_tree_and_reap verifies check_exited().is_none() before killing by pid
        // (preventing recycled-PID collateral damage), waits up to RESPAWN_REAP_GRACE
        // so the port is actually released before start() binds it, and tracks any
        // stubborn process in `self.exiting`.
        if let Some(old) = old_runner {
            self.exiting
                .note(kill_tree_and_reap(&old, RESPAWN_REAP_GRACE, id));
        }
        if let Some(old) = old_installer {
            self.exiting.note(kill_tree_and_reap(
                &old,
                RESPAWN_REAP_GRACE,
                &format!("{id} install"),
            ));
        }
        self.start(id)
    }

    pub fn snapshot(&self) -> RegistrySnapshot {
        let mut services: Vec<ServiceSnapshot> = self
            .services
            .values()
            .map(|s| ServiceSnapshot {
                id: s.template.id.clone(),
                voice_backend: s.voice_backend(),
                voice_devices: s.voice_override.as_ref().and_then(|v| v.devices),
                name: s.template.name.clone(),
                description: s.template.description.clone(),
                category: s.template.category.clone(),
                status: s.status,
                error: s.error.clone(),
                port: s.port,
                default_port: s.template.default_port,
                pid: s.runner.as_ref().map(|r| r.pid),
                started_at: s.runner.as_ref().map(|r| r.started_at),
                last_status_change: s.last_status_change,
                restart_attempts: s.restart_attempts,
                last_crash: s.last_crash.clone(),
                // True once the breaker has tripped: automatic recovery is done
                // and a human needs to look (the UI offers Repair).
                needs_repair: s.status == ServiceStatus::Errored
                    && s.restart_attempts >= MAX_RESTART_ATTEMPTS,
                docs_url: s.template.docs_url.clone(),
                installable: !matches!(s.template.install, InstallSpec::None),
                uninstallable: s.template.uninstall.is_some(),
                installed: self.run_installed(&s.template, s.port),
                gpu: self.service_gpus.get(&s.template.id).copied(),
                autostart: self.autostart.contains(&s.template.id),
                node: s.template.node.as_ref().map(|n| {
                    // Resolve companion-side `${...}` placeholders (e.g.
                    // `${port}`) in the node body BEFORE the web app sees it —
                    // the web compiler only handles `{{...}}` vars.
                    let mut n = n.clone();
                    if let Some(bt) = &n.body_template {
                        n.body_template = Some(substitute(bt, &self.ctx(s.port)));
                    }
                    n
                }),
            })
            .collect();
        services.sort_by(|a, b| a.category.cmp(&b.category).then(a.name.cmp(&b.name)));
        RegistrySnapshot {
            services,
            data_dir: self.data_dir.display().to_string(),
            template_errors: self.template_errors.clone(),
        }
    }

    /// [`Self::snapshot`] for a web page that is not OAIY's ([`PublicRegistrySnapshot`]): no data folder or template
    /// errors, no error text, crash, process id, start time or GPU, and a node's body with only its `${port}` filled in
    /// (the folders' placeholders stay placeholders).
    pub fn public_snapshot(&self) -> PublicRegistrySnapshot {
        let mut services = self.snapshot().services;
        for (snap, service) in services.iter_mut().filter_map(|snap| self.services.get(&snap.id).map(|s| (snap, s))) {
            snap.error = None;
            snap.last_crash = None;
            snap.pid = None;
            snap.started_at = None;
            snap.gpu = None;
            snap.voice_devices = None;
            snap.node = service.template.node.as_ref().map(|n| {
                let mut n = n.clone();
                if let Some(bt) = &n.body_template {
                    n.body_template = Some(bt.replace("${port}", &service.port.to_string()));
                }
                n
            });
        }
        PublicRegistrySnapshot { services }
    }

    /// Map venv name → ids of services whose run spec references it
    /// (`.../venvs/<name>/...`). Powers the Python tab's "used by …" line so
    /// a venv shows which services depend on it before you delete it. The
    /// Python module doesn't know about the registry, so the HTTP layer
    /// folds this into the python snapshot's `bound_services`.
    pub fn venv_usage(&self) -> HashMap<String, Vec<String>> {
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        for (id, svc) in &self.services {
            let run = &svc.template.run;
            let mut fields: Vec<&str> = vec![run.command.as_str()];
            fields.extend(run.args.iter().map(|s| s.as_str()));
            fields.extend(run.env.values().map(|s| s.as_str()));
            if let Some(c) = &run.cwd {
                fields.push(c.as_str());
            }
            let mut seen = std::collections::HashSet::new();
            for f in fields {
                if let Some(name) = venv_name_in(f) {
                    if seen.insert(name.clone()) {
                        out.entry(name).or_default().push(id.clone());
                    }
                }
            }
        }
        for ids in out.values_mut() {
            ids.sort();
        }
        out
    }

    /// Recent log lines for `id`. While an install is in flight the
    /// installer's logs take precedence (that's what the user is staring
    /// at the LogsViewer for). Once install completes the installer is
    /// dropped and we fall back to the main service runner's logs.
    pub fn logs(&self, id: &str, tail: Option<usize>) -> Option<Vec<LogLine>> {
        let svc = self.services.get(id)?;
        // A live service shows its own process logs.
        if matches!(svc.status, ServiceStatus::Running | ServiceStatus::Starting) {
            if let Some(r) = &svc.runner {
                return Some(r.logs.snapshot(tail));
            }
        }
        // While installing, the installer's output is what the user is watching
        // (a stale runner from a previous run must not shadow it).
        if svc.status == ServiceStatus::Installing {
            if let Some(installer) = &svc.installer {
                return Some(installer.logs.snapshot(tail));
            }
        }
        // Stopped / Errored: prefer the runner if it actually produced output —
        // that's the most recent activity (e.g. a crash traceback). We KEEP the
        // runner after exit now, so crash logs survive. Fall back to the
        // installer (an install that failed before the service ever ran), which
        // we also KEEP after it exits.
        if let Some(r) = &svc.runner {
            let snap = r.logs.snapshot(tail);
            if !snap.is_empty() {
                return Some(snap);
            }
        }
        if let Some(installer) = &svc.installer {
            return Some(installer.logs.snapshot(tail));
        }
        None
    }

    /// Build the placeholder context for substitute().
    fn ctx(&self, port: u16) -> HashMap<&'static str, String> {
        let mut m = HashMap::new();
        m.insert("port", port.to_string());
        m.insert("dataDir", self.data_dir.display().to_string());
        m.insert("binDir", self.data_dir.join("bin").display().to_string());
        m.insert("modelsDir", self.models_dir.display().to_string());
        // Where a self-contained package's `files` are materialized, so its
        // run.command/args/env/cwd can reference bundled scripts by
        // `${scriptsDir}/name` (matches materialize_package_files' target dir).
        m.insert("scriptsDir", self.data_dir.join("scripts").display().to_string());
        // The web pages allowed to call a service that drives a browser (see
        // ALLOWED_ORIGINS_ENV); the Playwright template names it in its env.
        m.insert("allowedOrigins", allowed_origins_env(cfg!(feature = "gui"), cfg!(windows)));
        // All search roots joined by the OS path separator (`;` on Windows),
        // so a service env like `"MY_MODEL_DIRS": "${modelDirs}"` can scan
        // several drives. Primary is always first.
        m.insert("modelDirs", join_model_dirs(&self.model_dirs));
        m
    }

    /// The environment service `id` is spawned with: the template's `env` with
    /// its placeholders resolved, plus what the registry adds.
    fn spawn_env(&self, id: &str, run_spec: &RunSpec, ctx: &HashMap<&'static str, String>) -> HashMap<String, String> {
        let mut env: HashMap<String, String> = run_spec
            .env
            .iter()
            .map(|(k, v)| (k.clone(), substitute(v, ctx)))
            .collect();
        // The browser service is told which web pages may call it. The template
        // names the variable (`${allowedOrigins}`), but a copy the person edited
        // in the Services panel is theirs and is never refreshed from the
        // built-in one: without this, an older copy would start a server that
        // lets no window in. A value the copy sets itself is kept.
        if id == BROWSER_SERVICE_ID {
            env.entry(ALLOWED_ORIGINS_ENV.to_string())
                .or_insert_with(|| allowed_origins_env(cfg!(feature = "gui"), cfg!(windows)));
            // And this run's key, which the window of OAIY's that calls it was given: always this run's (a key a copy
            // of the template names would be one no window has). The headless server has no window to give one.
            env.remove(BROWSER_KEY_ENV);
            if cfg!(feature = "gui") && !browser_service_key().is_empty() {
                env.insert(BROWSER_KEY_ENV.to_string(), browser_service_key().to_string());
            }
        }
        // Pin to a chosen GPU if the user assigned one in the GPU picker — so e.g.
        // OAIY Voice runs on GPU 1 while a Python rig keeps GPU 0, instead of both
        // defaulting to GPU 0 and exhausting its VRAM. CUDA_VISIBLE_DEVICES re-indexes,
        // so the service sees the chosen card as cuda:0 (a multi-GPU service then runs
        // on the one card; left unset it keeps its own default placement).
        if let Some(gpu) = self.service_gpus.get(id).copied() {
            // The picker shows nvidia-smi indices (PCI-bus order), but CUDA defaults to
            // CUDA_DEVICE_ORDER=FASTEST_FIRST — so on a HETEROGENEOUS box "GPU 1" could map
            // to a different physical card than the user picked. Force PCI_BUS_ID so the two
            // index spaces line up; don't clobber a template that set its own order.
            env.entry("CUDA_DEVICE_ORDER".to_string())
                .or_insert_with(|| "PCI_BUS_ID".to_string());
            env.insert("CUDA_VISIBLE_DEVICES".to_string(), gpu.to_string());
        }
        // An env entry whose placeholder never resolved is not a value. Passing
        // `SOME_PATH=${unknown}` literally would have the service try to open a
        // file by that name and fail; dropping it is what makes an OPTIONAL
        // template placeholder expressible at all.
        env.retain(|_, v| !(v.contains("${") && v.contains('}')));
        env
    }

    /// Spawn the service identified by `id`. Returns Err if the template
    /// doesn't exist or the spawn fails. Currently a no-op when the
    /// service is already Running.
    pub fn start(&mut self, id: &str) -> Result<(), String> {
        if self.uninstalling.contains(id) {
            return Err(format!("{id}: it is being uninstalled"));
        }
        // Extract everything we need under a read-only borrow first so
        // we can call `self.ctx(...)` (which also borrows `self`) without
        // hitting the borrow checker. `RunSpec.clone()` is cheap — small
        // String/Vec/HashMap allocs, and start() isn't hot.
        let (port, run_spec, status) = {
            let svc = self.services.get(id).ok_or("unknown service")?;
            (svc.port, svc.template.run.clone(), svc.status)
        };
        if status == ServiceStatus::Running {
            return Ok(());
        }
        // An install in flight owns svc.installer + the bin/venv dirs. Falling
        // through would set_status(Starting) (clobbering Installing so the
        // installer is never reaped), spawn over a half-built install, and orphan
        // the installer. install_streaming() refuses the reverse collision; mirror
        // it here. ensure_by_port funnels this Err into a benign "not started".
        if status == ServiceStatus::Installing {
            return Err(format!(
                "{id}: install in progress — wait for it to finish before starting"
            ));
        }

        let ctx = self.ctx(port);

        // Resolve the command — if it doesn't already have a path
        // separator, try ${binDir} first, fall back to PATH lookup
        // (which Command::spawn does naturally).
        let raw_cmd = os_fix_path(substitute(&run_spec.command, &ctx));
        let resolved_cmd = if let Some(backend) = self.services[id].lightweight_backend() {
            if !self.run_installed(&self.services[id].template, port) {
                return Err(format!("Install {} under Services → OAIY Voice first.", backend.label()));
            }
            self.voice_node()?
        } else if raw_cmd.contains(std::path::is_separator) {
            raw_cmd
        } else {
            // OAIY's own program, else ${binDir}'s, else the desktop's folder's or
            // the repository's build (see pick_program for why in that order).
            let (program, passed_over) = self.bare_program(&raw_cmd);
            if let Some(note) = passed_over {
                log::warn!("{id}: {note}");
            }
            program
                .map(|p| p.display().to_string())
                // Resolve a just-installed system tool to its real path so the
                // spawn doesn't fall back to the bare name + OAIY Desktop's stale PATH (which
                // wouldn't find it until a restart) and Error out.
                .or_else(|| user_programs_exe(&raw_cmd).map(|p| p.display().to_string()))
                .unwrap_or(raw_cmd)
        };

        let mut args: Vec<String> = run_spec
            .args
            .iter()
            .map(|a| os_fix_path(substitute(a, &ctx)))
            .collect();
        if self.services[id].lightweight_backend().is_some() {
            args.extend(self.hears_args().iter().map(|a| a.to_string()));
        }
        let env = self.spawn_env(id, &run_spec, &ctx);
        let cwd = run_spec.cwd.as_deref().map(|c| os_fix_path(substitute(c, &ctx)));

        // Default the working dir to the data dir (not the inherited process CWD) when the
        // template doesn't set one, for the same reason as install: a bare helper the run
        // command shells out to can't then be hijacked by a planted binary in an attacker-
        // writable CWD (Windows searches CWD before System32/PATH).
        let data_dir_cwd = self.data_dir.display().to_string();
        let cfg = SpawnConfig {
            command: &resolved_cmd,
            args: &args,
            env: &env,
            cwd: cwd.as_deref().or(Some(data_dir_cwd.as_str())),
            stdin_pipe: run_spec.stdin_pipe,
        };

        // Now take a mutable borrow to update status + stash the runner.
        let svc = self.services.get_mut(id).ok_or("unknown service")?;
        // Tear down any lingering process from a previous (Errored / health-failed)
        // run before replacing it. Runner has no Drop, so simply overwriting
        // svc.runner below would orphan the old process (zombie + port conflict).
        if let Some(old) = svc.runner.take() {
            // Only kill the tree if that process is STILL OURS. Reaching here
            // after a crash or a failed health check is the common case, and a
            // dead child's pid is not just useless — the OS recycles pids, so
            // `kill_process_tree` on a stale one force-kills whatever unrelated
            // process now holds it. check_exited() reaps and reports: None means
            // still running (safe to kill), Some(code) means already gone.
            match old.check_exited() {
                // Bounded: we're about to bind the same port, so it's worth
                // waiting for the old server to actually go — but never
                // forever (see kill_tree_and_reap).
                None => self.exiting.note(kill_tree_and_reap(&old, RESPAWN_REAP_GRACE, id)),
                Some(_code) => { /* already exited — pid may be recycled, do not touch it */ }
            }
        }
        // Pre-flight: is the port already taken?
        //
        // Without this a held port is indistinguishable from a crash. The child
        // spawns, fails to bind, exits 1, and the supervisor — which classifies
        // purely on `code != 0` — runs the full 2/4/8/16/32s backoff before
        // parking the service as "needs Repair". That is about a minute of
        // waiting to be told the wrong thing, and Repair cannot fix it either.
        //
        // Checked here rather than in the runner because only the registry
        // knows the resolved port, and because the honest message belongs on
        // the service record the user is looking at.
        if let Some(holder) = port_conflict(svc.port) {
            let msg = format!(
                "port {} is already in use{holder} — nothing was started. \
                 If this is a leftover copy of this service from a previous \
                 session, close it and start again.",
                svc.port
            );
            svc.set_status(ServiceStatus::Errored, Some(msg.clone()));
            return Err(msg);
        }

        svc.set_status(ServiceStatus::Starting, None);

        match Runner::spawn(cfg) {
            Ok(runner) => {
                svc.runner = Some(Arc::new(runner));
                // We optimistically flip to Running. A future health-check
                // task can downgrade to Errored / upgrade to confirmed
                // Running, but the immediate UI feedback is "it's
                // starting → it spawned, looking good".
                svc.set_status(ServiceStatus::Running, None);
                // Note it now, not at shutdown: a crash or power loss never runs
                // the exit path, and a restore note only written on a clean exit
                // is worth nothing.
                self.remember_running();
                Ok(())
            }
            Err(e) => {
                let msg = format!("spawn failed: {e}");
                svc.set_status(ServiceStatus::Errored, Some(msg.clone()));
                Err(msg)
            }
        }
    }

    pub fn stop(&mut self, id: &str) -> Result<(), String> {
        let svc = self.services.get_mut(id).ok_or("unknown service")?;
        if let Some(runner) = svc.runner.take() {
            // The runner may have spawned children (a shell wrapper, python
            // subprocesses); a plain kill of the direct child would orphan
            // them, so kill the whole process tree first, then reap the direct
            // child and clear the slot.
            self.exiting.note(kill_tree_and_reap(&runner, REAP_GRACE, id));
        }
        // Stop during an in-flight install: the live process tree is owned by
        // svc.installer (the script + its pip/curl/git children), NOT runner — so
        // runner.take() above is a no-op for it. Tear the installer's tree down too
        // (keeping the handle so its log buffer stays visible, like cancel_install).
        // Otherwise it keeps pulling GBs invisibly (reap_exited only reaps it while
        // status==Installing) and a later start() would spawn over the half-built
        // install, the exact collision start()/install_streaming() guard against.
        if svc.status == ServiceStatus::Installing {
            if let Some(installer) = &svc.installer {
                self.exiting.note(kill_tree_and_reap(installer, REAP_GRACE, &format!("the install of {id}")));
            }
        }
        svc.set_status(ServiceStatus::Stopped, None);
        // A deliberate stop must not come back on the next launch.
        self.remember_running();
        Ok(())
    }

    /// Ensure the service listening on `port` is running, starting it if
    /// needed. This is OAIY Desktop-side mirror of the desktop's
    /// `ensure_service_ready_by_port`: oaiy-web calls it (over HTTP) right
    /// before hitting a `127.0.0.1:<port>` endpoint that an OAIY Desktop
    /// service owns, so picking a stopped companion service in a flow and
    /// running it "just works" — no manual Start click first.
    ///
    /// Returns immediately after kicking off the spawn (the AI/HTTP nodes
    /// already retry on connection refused / 503 while a server warms up),
    /// so the HTTP handler never blocks for the full boot time.
    pub fn ensure_by_port(&mut self, port: u16) -> EnsureByPortResult {
        // Find the service configured for this port. `port` on the runtime
        // reflects the active/overridable port; fall back to default_port.
        let id = self
            .services
            .values()
            .find(|s| s.port == port || s.template.default_port == port)
            .map(|s| s.template.id.clone());

        let Some(id) = id else {
            return EnsureByPortResult {
                found: false,
                already_running: false,
                started: false,
                id: None,
                name: None,
                error: None,
            };
        };

        let (name, status) = self
            .services
            .get(&id)
            .map(|s| (s.template.name.clone(), s.status))
            .unwrap_or((String::new(), ServiceStatus::Stopped));

        // (alive though not Running: still loading past its health grace, Errored for that alone; restarting it would
        // throw the load away each time and it would never come up, so it is left to finish)
        let alive = self.services.get(&id).is_some_and(process_alive);
        if status == ServiceStatus::Running || (alive && matches!(status, ServiceStatus::Errored | ServiceStatus::Starting)) {
            return EnsureByPortResult {
                found: true,
                already_running: true,
                started: false,
                id: Some(id),
                name: Some(name),
                error: None,
            };
        }

        match self.start(&id) {
            Ok(()) => EnsureByPortResult {
                found: true,
                already_running: false,
                started: true,
                id: Some(id),
                name: Some(name),
                error: None,
            },
            Err(e) => EnsureByPortResult {
                found: true,
                already_running: false,
                started: false,
                id: Some(id),
                name: Some(name),
                error: Some(e),
            },
        }
    }

    /// Poll for unexpected exits and update status. Cheap — only walks
    /// services that currently think they're Running or Installing.
    pub fn reap_exited(&mut self) {
        // Services whose install just succeeded (exit 0) + declare an install-completion marker.
        // Collected here, written AFTER the loop so we can resolve the marker path via self.ctx
        // (an immutable borrow) without conflicting with the mutable services iteration.
        let mut mark_installed: Vec<(u16, String)> = Vec::new();
        // Installed just now, and meant to start with OAIY (`autostart` in the template).
        let mut start_with_oaiy: Vec<String> = Vec::new();
        for svc in self.services.values_mut() {
            // Reap the install script if one's in flight.
            if svc.status == ServiceStatus::Installing {
                if let Some(installer) = &svc.installer {
                    if let Some(code) = installer.check_exited() {
                        if code == 0 {
                            // WebGPU also installed the CPU fallback. Run both markers
                            // through the same path checks as all other installs.
                            if let Some(marker) = svc.voice_override.as_ref().and_then(|v| v.cpu_marker.clone()) {
                                mark_installed.push((svc.port, marker));
                            }
                            if let Some(marker) = svc.template.installed_marker.clone() {
                                mark_installed.push((svc.port, marker));
                            }
                            if svc.template.autostart {
                                start_with_oaiy.push(svc.template.id.clone());
                            }
                        }
                        // KEEP the installer (and its LogBuffer) so a failed
                        // install's output stays visible in the LogsViewer —
                        // previously we dropped it here, so the logs vanished
                        // the instant the install errored. install_streaming
                        // replaces it on the next install; logs() prefers the
                        // runner once the service is actually running.
                        let err = if code == 0 {
                            None
                        } else {
                            Some(format!("install failed (exit code {code}) — open Logs for details"))
                        };
                        svc.set_status(
                            if code == 0 {
                                ServiceStatus::Stopped
                            } else {
                                ServiceStatus::Errored
                            },
                            err,
                        );
                    }
                }
                continue;
            }
            if svc.status != ServiceStatus::Running {
                continue;
            }
            if let Some(runner) = &svc.runner {
                if let Some(code) = runner.check_exited() {
                    let msg = format!("process exited (code {code}) — open Logs for details");
                    let err = if code == 0 { None } else { Some(msg) };
                    if code != 0 {
                        // A service that stayed up past the quiet period earned a
                        // clean slate: an occasional crash days apart must not
                        // accumulate into a tripped breaker.
                        let uptime_ok =
                            (Utc::now() - runner.started_at).num_seconds() >= RESTART_QUIET_SECS;
                        if uptime_ok {
                            svc.restart_attempts = 0;
                        }
                        svc.last_crash = Some(ExitDiagnostics {
                            code,
                            at: Utc::now(),
                            // The tail of what it said before dying: the runner's
                            // buffer is replaced by the next start, so capture it now.
                            detail: {
                                let lines = runner.logs.snapshot(Some(3));
                                (!lines.is_empty()).then(|| {
                                    lines
                                        .iter()
                                        .map(|l| l.text.trim())
                                        .filter(|t| !t.is_empty())
                                        .collect::<Vec<_>>()
                                        .join(" | ")
                                })
                                .filter(|t: &String| !t.is_empty())
                            },
                        });
                        if svc.restart_attempts < MAX_RESTART_ATTEMPTS {
                            // Exponential backoff: a service crashing because a
                            // port is still held, or a GPU is busy, usually
                            // succeeds a few seconds later; one that is genuinely
                            // broken should not be respawned in a tight loop.
                            let delay = 2i64.saturating_pow(svc.restart_attempts + 1);
                            svc.restart_attempts += 1;
                            svc.restart_at =
                                Some(Utc::now() + chrono::Duration::seconds(delay));
                        } else {
                            svc.restart_at = None;
                        }
                    }
                    // KEEP the runner (and its LogBuffer) so a crashed service's
                    // stderr/traceback stays visible in the LogsViewer — dropping
                    // it here made crash logs vanish the instant the process died
                    // (e.g. a Python "No module named …" traceback). start() replaces
                    // it on restart; logs() prefers the runner's output once it has
                    // any, falling back to the installer otherwise.
                    svc.set_status(
                        if code == 0 { ServiceStatus::Stopped } else { ServiceStatus::Errored },
                        err,
                    );
                }
            }
        }
        // Write the install-completion marker for any service whose installer just exited 0, so
        // run_installed() flips it to installed=true. A partial/failed install (non-zero exit →
        // no marker) correctly stays not-installed even though its venv interpreter exists.
        for (port, marker) in mark_installed {
            let Some(resolved) = self.resolve_install_marker(&marker, port) else {
                log::warn!("refusing to write invalid or non-service install marker: {marker}");
                continue;
            };
            if let Some(parent) = resolved.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            // Re-validate after creating parent directories so a symlink planted during install
            // cannot steer the write outside the allowlisted service-owned roots.
            let Some(resolved) = self.resolve_install_marker(&marker, port) else {
                log::warn!("refusing to write install marker after parent creation: {marker}");
                continue;
            };
            if std::fs::symlink_metadata(&resolved)
                .is_ok_and(|m| m.file_type().is_symlink())
            {
                log::warn!("refusing to write install marker through symlink: {}", resolved.display());
                continue;
            }
            if let Err(e) = std::fs::write(&resolved, "installed by oaiy\n") {
                log::warn!("could not write install marker {}: {e}", resolved.display());
            }
        }
        // A service meant to be warm before it is needed starts with OAIY from now on.
        if !start_with_oaiy.is_empty() {
            let before = self.autostart.len();
            self.autostart.extend(start_with_oaiy);
            if self.autostart.len() != before {
                if let Err(e) = self.persist_autostart() {
                    log::warn!("could not note the services that start with OAIY: {e}");
                }
            }
        }
    }

    /// Snapshot of the health URL and service generation for every
    /// service that's currently Running AND has a health template. The
    /// background health ticker uses this — it walks the list outside
    /// the lock, hits each URL, then folds results back in via
    /// `apply_health_results`. Keeping the lock-time short matters
    /// because users hit /api/services constantly and we don't want a
    /// slow check blocking the UI.
    pub fn health_targets(&self) -> Vec<HealthTarget> {
        let mut out = Vec::new();
        for (id, svc) in &self.services {
            // Probe Running services (to catch a real failure) AND Errored ones
            // whose process is STILL ALIVE — so a service wrongly faulted while its
            // model was loading can RECOVER, but a crashed one (runner kept only
            // for its logs, child slot already reaped) is NOT resurrected by a
            // stale/reused listener answering on its port.
            let probe = svc.status == ServiceStatus::Running
                || (svc.status == ServiceStatus::Errored
                    && svc.runner.as_ref().is_some_and(|r| r.is_alive()));
            if !probe {
                continue;
            }
            let Some(spec) = &svc.template.health else { continue };
            let url = spec.url.replace("${port}", &svc.port.to_string());
            out.push(HealthTarget {
                id: id.clone(), url, timeout_secs: spec.timeout_secs,
                last_status_change: svc.last_status_change,
            });
        }
        out
    }

    /// Apply health-probe results. A success RECOVERS a service that was
    /// previously (wrongly) Errored — e.g. faulted while its model was still
    /// loading. A failure only faults a Running service AFTER its startup grace
    /// window (the health timeout), so a slow model load isn't flagged.
    pub fn apply_health_results(&mut self, results: &[HealthResult]) {
        let now = Utc::now();
        for result in results {
            let Some(svc) = self.services.get_mut(&result.target.id) else { continue };
            if svc.last_status_change != result.target.last_status_change {
                continue;
            }
            if let Some(voice) = &mut svc.voice_override {
                voice.devices = result.devices;
            }
            if result.ok {
                // Healthy probe: bring a service that was faulted while it was
                // still coming up back to Running — but ONLY if its process is
                // genuinely alive, so a dead service isn't resurrected by some
                // other listener that happens to answer on its port.
                if svc.status == ServiceStatus::Errored
                    && svc.runner.as_ref().is_some_and(|r| r.is_alive())
                {
                    svc.set_status(ServiceStatus::Running, None);
                }
                continue;
            }
            // Failed probe: only fault a Running service, and only once it's had
            // its health-timeout to come up (the model may still be loading —
            // a model server may not bind its port until the model has loaded).
            if svc.status != ServiceStatus::Running {
                continue;
            }
            let grace = svc
                .template
                .health
                .as_ref()
                .map(|h| h.timeout_secs)
                .unwrap_or(30) as i64;
            let within_grace = svc
                .runner
                .as_ref()
                .map(|r| (now - r.started_at).num_seconds() < grace)
                .unwrap_or(false);
            if within_grace {
                continue;
            }
            svc.set_status(
                ServiceStatus::Errored,
                Some("health check failed — process is running but not responding on its port".into()),
            );
        }
    }

    /// Resolve the install script path for `id` on the current OS, or
    /// return Err if the template doesn't have one.
    pub fn install_script(&self, id: &str) -> Result<PathBuf, String> {
        let svc = self.services.get(id).ok_or("unknown service")?;
        let (win, unix) = match &svc.template.install {
            InstallSpec::None => return Err("template has no install script".into()),
            InstallSpec::Script { windows, unix } => (windows.as_deref(), unix.as_deref()),
        };
        let name = if cfg!(windows) { win } else { unix }.ok_or_else(|| {
            format!(
                "no install script for {} on {}",
                id,
                if cfg!(windows) { "windows" } else { "unix" }
            )
        })?;
        // The install script must live directly under scripts/. Reject any
        // absolute path, `..`, or path separator so a template's install field
        // can't steer the installer at an arbitrary file (Path::join replaces
        // the base on an absolute component and honours `..`). Mirrors the
        // bare-name guard in materialize_package_files / delete_model.
        let is_bare = Path::new(name)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|f| f == name)
            .unwrap_or(false);
        if !is_bare || name.starts_with('.') {
            return Err(format!("invalid install script name: {name}"));
        }
        let p = self.data_dir.join("scripts").join(name);
        if !p.exists() {
            return Err(format!("install script missing: {}", p.display()));
        }
        Ok(p)
    }

    /// Kick off the install script in the background. Returns immediately;
    /// the script's stdout/stderr stream into the service's installer
    /// LogBuffer (visible via /api/services/:id/logs) and `reap_exited()`
    /// flips the status to Stopped or Errored on completion.
    ///
    /// Why streaming instead of blocking `.output()`? Some installs take
    /// minutes (a CUDA build is hundreds of MB), and the user wants to
    /// see "Downloading…" + "Extracting…" lines tick by — same UX as
    /// running the .ps1 in a console themselves.
    pub fn install_streaming(&mut self, id: &str) -> Result<(), String> {
        if self.uninstalling.contains(id) {
            return Err("it is being uninstalled: wait for that to finish".into());
        }
        voice_backend::updating(id)?;
        let script = self.install_script(id)?;

        // Block double-installs, and refuse to install over a LIVE service —
        // its running process would be orphaned (Runner has no Drop), so the
        // user must stop it first.
        if let Some(svc) = self.services.get(id) {
            if svc.status == ServiceStatus::Installing {
                return Err("install already in progress".into());
            }
            if matches!(svc.status, ServiceStatus::Running | ServiceStatus::Starting) {
                return Err("stop the service before installing/reinstalling it".into());
            }
        }
        // Errored-with-live-runner: a service faulted while still coming up (a slow
        // model load past the health grace) keeps its process ALIVE while status is
        // Errored — which the guard above doesn't catch. Runner has no Drop, so
        // installing over it would orphan that process: it locks the live binary /
        // venv the installer overwrites + holds the port, and once status flips to
        // Installing reap_exited never reaps it. Tear it down first, exactly as
        // start() does before respawning, so Reinstall just works from Errored.
        if let Some(svc) = self.services.get_mut(id) {
            if svc.runner.as_ref().is_some_and(|r| r.is_alive()) {
                if let Some(old) = svc.runner.take() {
                    // The installer is about to overwrite the binary/venv this
                    // process has open, so wait for it — bounded, as in start().
                    self.exiting.note(kill_tree_and_reap(&old, RESPAWN_REAP_GRACE, id));
                }
            }
        }

        let bin_dir = self.data_dir.join("bin").display().to_string();
        let models_dir = self.models_dir.display().to_string();
        let data_dir = self.data_dir.display().to_string();
        let venvs_dir = self.data_dir.join("venvs").display().to_string();
        let scripts_dir = self.data_dir.join("scripts").display().to_string();

        // Dispatch by script extension so a service can ship a one-click
        // `.bat` (cmd) installer as well as a `.ps1`. A `.bat` sidesteps the
        // PowerShell-5.1 ANSI-codepage parse trap entirely (see python.rs)
        // and is double-clickable outside the app too.
        let script_str = script.display().to_string();
        let ext = script
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let (cmd_str, args_vec): (String, Vec<String>) = if let Some(backend) = self.services[id].lightweight_backend() {
            (self.voice_node()?, backend.install_args(script_str))
        } else if cfg!(windows) {
            match ext.as_str() {
                "bat" | "cmd" => (system32_exe("cmd.exe"), vec!["/C".into(), script_str]),
                _ => (
                    system32_exe("WindowsPowerShell\\v1.0\\powershell.exe"),
                    vec![
                        "-NoProfile".into(),
                        "-ExecutionPolicy".into(),
                        "Bypass".into(),
                        "-File".into(),
                        script_str,
                    ],
                ),
            }
        } else {
            ("sh".to_string(), vec![script_str])
        };

        let mut env: HashMap<String, String> = HashMap::new();
        env.insert("OAIY_BIN_DIR".into(), bin_dir);
        env.insert("OAIY_MODELS_DIR".into(), models_dir);
        // All registered model roots (primary + extras), os-pathsep-joined, so
        // an installer can scan every drive the user added in Settings.
        env.insert("OAIY_MODEL_DIRS".into(), join_model_dirs(&self.model_dirs));
        // Extra vars so a Python-service installer can locate the bundled
        // interpreter (`%OAIY_DATA_DIR%\python\python.exe`), the shared venvs
        // root, and seeded helper scripts without hard-coding the data dir.
        env.insert("OAIY_DATA_DIR".into(), data_dir);
        env.insert("OAIY_VENVS_DIR".into(), venvs_dir);
        env.insert("OAIY_SCRIPTS_DIR".into(), scripts_dir);

        let cfg = SpawnConfig {
            command: &cmd_str,
            args: &args_vec,
            env: &env,
            // Run the installer in the data dir, not the inherited process CWD: the install
            // scripts shell out to bare helpers (curl/tar/where/git/robocopy) and Windows
            // searches the CWD before System32/PATH, so a planted binary in an attacker-
            // writable CWD would otherwise run during install. (Reuses the OAIY_DATA_DIR value.)
            cwd: env.get("OAIY_DATA_DIR").map(String::as_str),
            // (an installer runs to its end: nothing watches its stdin)
            stdin_pipe: false,
        };

        let runner = Runner::spawn(cfg).map_err(|e| {
            let msg = format!("install spawn failed: {e}");
            if let Some(svc) = self.services.get_mut(id) {
                svc.set_status(ServiceStatus::Errored, Some(msg.clone()));
            }
            msg
        })?;

        let svc = self.services.get_mut(id).ok_or("unknown service")?;
        svc.installer = Some(Arc::new(runner));
        svc.set_status(ServiceStatus::Installing, None);
        Ok(())
    }

    /// Cancel an in-flight install. The installer is `cmd /C <script>` (or
    /// `sh`), which spawns children (pip, python downloads); killing just the
    /// shell would orphan those, so we kill the whole process TREE. The
    /// installer's LogBuffer is kept so the user still sees where it stopped.
    pub fn cancel_install(&mut self, id: &str) -> Result<(), String> {
        let svc = self.services.get_mut(id).ok_or("unknown service")?;
        if svc.status != ServiceStatus::Installing {
            return Err("no install is in progress for this service".into());
        }
        if let Some(installer) = &svc.installer {
            self.exiting.note(kill_tree_and_reap(installer, REAP_GRACE, &format!("the install of {id}")));
        }
        svc.set_status(ServiceStatus::Stopped, Some("install cancelled".into()));
        Ok(())
    }

    /// Stop every running service AND tear down any in-flight installer
    /// (called on app exit).
    pub fn stop_all(&mut self) {
        let ids: Vec<String> = self.services.keys().cloned().collect();
        for id in ids {
            let _ = self.stop(&id);
            // stop() only handles the runner; an in-flight install is owned by
            // svc.installer (cmd /C <script> → pip/curl/powershell children).
            // Tear it down too so quitting doesn't leave a detached download or
            // build running unmanaged.
            if let Some(svc) = self.services.get_mut(&id) {
                if let Some(installer) = svc.installer.take() {
                    self.exiting.note(kill_tree_and_reap(&installer, REAP_GRACE, &format!("the install of {id}")));
                }
            }
        }
    }

    /// What the stops killed that had not exited yet when they stopped waiting ([`REAP_GRACE`]), each still being reaped by a
    /// thread of its own; those that have exited since are forgotten. An update waits for these (bounded) before it starts the
    /// installer, which cannot write over the program of a process that has not exited: the voice server, letting go of two
    /// speech models on the GPU, outlived the stop's quarter of a second, and the installer stopped on its `oaiy-voice.exe`.
    /// Read without waiting: the wait is the caller's, outside this registry's lock.
    pub fn still_exiting(&mut self) -> Vec<StillExiting> {
        self.exiting.now()
    }

    /// Create or replace a service template from a UI form. Writes to
    /// `templates/<id>.json` and refreshes the in-memory entry. Refuses
    /// to clobber a currently-Running service so the user doesn't lose
    /// the live runner reference.
    pub fn add_template(&mut self, template: ServiceTemplate) -> Result<(), String> {
        if !valid_service_id(&template.id) {
            return Err("service id must be lowercase letters/digits/dash/underscore (1–64 chars)".into());
        }
        if let Some(marker) = template.installed_marker.as_deref() {
            if self
                .resolve_install_marker(marker, template.default_port)
                .is_none()
            {
                return Err(format!(
                    "invalid installedMarker {marker:?}: must stay inside a managed directory without '.', '..', or UNC/network prefixes"
                ));
            }
        }
        if let Some(existing) = self.services.get(&template.id) {
            // (its process alive whatever its status says, an Errored service still loading: replaced under it, the
            // process would be orphaned, holding its port and GPU memory)
            if matches!(existing.status, ServiceStatus::Running | ServiceStatus::Installing | ServiceStatus::Starting) || process_alive(existing) {
                return Err(format!(
                    "service {} is {}; stop it before editing",
                    template.id,
                    status_words(existing)
                ));
            }
        }
        let path = self
            .data_dir
            .join("templates")
            .join(format!("{}.json", template.id));
        let json = serde_json::to_string_pretty(&template)
            .map_err(|e| format!("serialize: {e}"))?;
        // Write atomically: lay down a sibling .tmp then rename over the
        // target. rename is atomic on the same volume, so a crash mid-write
        // can never leave a half-written / corrupt template behind.
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("rename {} -> {}: {e}", tmp.display(), path.display()));
        }
        // Lay down any bundled scripts so a self-contained imported package is
        // immediately installable/runnable.
        if !template.files.is_empty() {
            materialize_package_files(&self.data_dir.join("scripts"), &template.id, &template.files);
        }
        let id = template.id.clone();
        self.services.insert(id, ServiceRuntime::new(template));
        Ok(())
    }

    /// Build a shareable, self-contained package for `id`: the template with
    /// every script it references inlined into `files`, so the result is one
    /// JSON that installs + runs anywhere with no recompile. Best-effort
    /// bundling: includes the install script(s) plus any file in the scripts
    /// dir whose name appears in the template JSON or the install script's own
    /// text (so helper scripts the installer calls come along too).
    pub fn export_package(&self, id: &str) -> Result<ServiceTemplate, String> {
        let svc = self.services.get(id).ok_or("unknown service")?;
        // The lightweight override belongs to the desktop. Exporting its transient
        // runtime as a standalone package would lose the backend selector.
        let mut t = svc.original_template().clone();
        // A self-contained template already declares its authoritative file set;
        // capture it so export round-trips those completely (re-read from disk to
        // pick up hand-edits), regardless of whether each name appears in `hay`.
        let declared: Vec<String> = t.files.keys().cloned().collect();
        t.files.clear();
        let scripts_dir = self.data_dir.join("scripts");

        // Haystack of names to search for: the serialized template (catches
        // run.command/args refs) + the install scripts' own text (catches
        // helpers the installer shells out to, e.g. fetch_zip.py).
        let mut hay = serde_json::to_string(&t).unwrap_or_default();
        if let InstallSpec::Script { windows, unix } = &t.install {
            for n in [windows.as_deref(), unix.as_deref()].into_iter().flatten() {
                if !is_safe_script_name(n) {
                    continue;
                }
                hay.push(' ');
                hay.push_str(n);
                if let Ok(s) = std::fs::read_to_string(scripts_dir.join(n)) {
                    hay.push('\n');
                    hay.push_str(&s);
                }
            }
        }

        let mut files = HashMap::new();
        // The template's own declared files are authoritative — always include
        // them (re-read for hand-edits), so a self-contained package round-trips
        // even if a name doesn't happen to appear in the haystack. Validate every
        // name so a crafted template cannot read files outside `scripts_dir`.
        for name in &declared {
            if !is_safe_script_name(name) {
                continue;
            }
            if let Ok(body) = std::fs::read_to_string(scripts_dir.join(name)) {
                files.insert(name.clone(), body);
            }
        }
        // Plus any other script in the dir whose name is referenced by the
        // template/install text (helpers the installer shells out to).
        if let Ok(rd) = std::fs::read_dir(&scripts_dir) {
            for e in rd.flatten() {
                let p = e.path();
                if !p.is_file() {
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                // Skip hidden snapshot files + already-included declared files.
                if fname.starts_with('.') || files.contains_key(fname) || !hay.contains(fname) {
                    continue;
                }
                if let Ok(body) = std::fs::read_to_string(&p) {
                    files.insert(fname.to_string(), body);
                }
            }
        }
        t.files = files;
        Ok(t)
    }

    /// Re-scan the templates dir and register any package whose id isn't loaded
    /// yet — so dropping a `*.json` into `templates/` (or an Import) shows up
    /// live, no restart. Existing services (incl. running ones) are left
    /// untouched, so this is safe to call on every poll. Returns how many were
    /// newly added. Bundled `files` are materialized for the new ones.
    pub fn reload_new_templates(&mut self) -> usize {
        let dir = self.data_dir.join("templates");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return 0;
        };
        let scripts_dir = self.data_dir.join("scripts");
        let mut added = 0usize;
        // Rebuilt from scratch on every scan (i.e. every /api/services poll) so a
        // fixed file stops being reported without anything having to invalidate.
        let mut errors = kept_template_errors(&dir);
        // Rebuilt rather than mutated, so a template file that has been DELETED
        // drops out instead of lingering in the cache forever.
        let mut probes: HashMap<PathBuf, TemplateProbe> = HashMap::new();
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let meta = entry.metadata().ok();
            let mtime = meta.as_ref().and_then(|m| m.modified().ok());
            let len = meta.as_ref().map_or(0, |m| m.len());

            // Unchanged since we last read it: reuse what we learned then.
            if let Some(prev) = self.template_probes.get(&path) {
                let same = prev.mtime == mtime && prev.len == len;
                match (&prev.outcome, same) {
                    // Still broken, and still broken in the same way. Reported
                    // from the cached message so a FIXED file — which changes
                    // mtime — stops being reported on the very next poll,
                    // exactly as re-reading everything used to achieve.
                    (Err(msg), true) => {
                        errors.push(TemplateLoadError {
                            file: file_label(&path),
                            error: msg.clone(),
                        });
                        probes.insert(path, TemplateProbe { mtime, len, outcome: Err(msg.clone()) });
                        continue;
                    }
                    // Parsed before and the service it produced is still
                    // loaded, so the full read would only reach `continue`.
                    // If the id is somehow GONE, fall through and re-read
                    // rather than leave the user without a card.
                    (Ok(id), true) if self.services.contains_key(id) => {
                        probes.insert(
                            path,
                            TemplateProbe { mtime, len, outcome: Ok(id.clone()) },
                        );
                        continue;
                    }
                    _ => {}
                }
            }

            // (not kept as a probe: a file that cannot be read now may be read at the next poll)
            let raw = match template_text(&path, &[]) {
                None => continue,
                Some(Ok(raw)) => raw,
                Some(Err(error)) => {
                    errors.push(TemplateLoadError { file: file_label(&path), error });
                    continue;
                }
            };
            let t: ServiceTemplate = match serde_json::from_str(&raw) {
                Ok(t) => t,
                Err(e) => {
                    log::warn!("skipping bad template {}: {}", path.display(), e);
                    let msg = e.to_string();
                    errors.push(TemplateLoadError {
                        file: file_label(&path),
                        error: msg.clone(),
                    });
                    probes.insert(path, TemplateProbe { mtime, len, outcome: Err(msg) });
                    continue;
                }
            };
            probes.insert(
                path.clone(),
                TemplateProbe { mtime, len, outcome: Ok(t.id.clone()) },
            );
            // Already known (by id) — don't disturb its in-memory/runtime state.
            if self.services.contains_key(&t.id) {
                continue;
            }
            if !t.files.is_empty() {
                materialize_package_files(&scripts_dir, &t.id, &t.files);
            }
            log::info!("dynamically loaded service '{}' from {}", t.id, path.display());
            let id = t.id.clone();
            self.services.insert(id, ServiceRuntime::new(t));
            added += 1;
        }
        self.template_errors = errors;
        self.template_probes = probes;
        added
    }

    /// Remove a template + its on-disk JSON. Refuses if Running.
    pub fn delete_template(&mut self, id: &str) -> Result<(), String> {
        if self.uninstalling.contains(id) {
            return Err(format!("service {id} is being uninstalled; wait for that to finish"));
        }
        if let Some(svc) = self.services.get(id) {
            if matches!(svc.status, ServiceStatus::Running | ServiceStatus::Installing | ServiceStatus::Starting) || process_alive(svc) {
                return Err(format!("service {id} is {}; stop it first", status_words(svc)));
            }
        } else {
            return Err("unknown service".into());
        }
        let path = self
            .data_dir
            .join("templates")
            .join(format!("{}.json", id));
        // Best-effort file removal — if it's missing on disk but in
        // memory (shouldn't happen normally) we still proceed.
        let _ = std::fs::remove_file(&path);
        self.services.remove(id);
        // Drop any "start with the app" tick with it. A stale id is harmless at
        // boot (autostart_on_boot skips ids with no service), but re-importing a
        // template with the same id would otherwise arrive silently pre-ticked
        // and start itself — a choice about a service the user deleted. Deleting
        // the service is the user's goal, so a failed preference write is logged
        // rather than allowed to fail the delete.
        if self.autostart.remove(id) {
            if let Err(e) = self.persist_autostart() {
                log::warn!("could not drop {id} from the start-with-the-app list: {e}");
            }
        }
        Ok(())
    }
}

/// Kill a process and its descendants. The installer shell spawns pip /
/// python downloaders; a plain kill of the shell would orphan them (they'd
/// keep downloading), so use the OS tree-kill.
pub(crate) fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new(system32_exe("taskkill.exe"))
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(not(windows))]
    {
        // Negative pid = the process GROUP (the shell + its children). Graceful
        // SIGTERM, then escalate to SIGKILL after a short grace so a descendant
        // that ignores/slow-handles TERM (pip/curl/git mid-download, a Chromium
        // renderer under Playwright) can't linger and keep a port bound — matching
        // the forceful `taskkill /T /F` on Windows. Detached (no .wait()) so app
        // exit / a held Registry lock never blocks on the grace sleep.
        let killer = oaiy_host_env::command("sh")
            .args([
                "-c",
                &format!("kill -TERM -{pid} 2>/dev/null; sleep 2; kill -KILL -{pid} 2>/dev/null"),
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
        // (waited for on a thread of its own, not here: never waited for, each was left a zombie for as long as OAIY ran)
        if let Ok(mut killer) = killer {
            std::thread::spawn(move || {
                let _ = killer.wait();
            });
        }
    }
}

/// Remove an uninstall's paths ([`Registry::begin_uninstall`] resolved and checked them), without the registry's
/// lock: the number of items removed. Glob-aware single-segment removal (prefix*suffix on the file name).
pub fn remove_uninstall_paths(paths: &[String]) -> usize {
    paths.iter().map(|p| remove_matching(p)).sum()
}

fn remove_matching(resolved: &str) -> usize {
    let p = Path::new(resolved);
    let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if fname.contains('*') {
        let dir = p.parent().unwrap_or_else(|| Path::new("."));
        let (pre, suf) = fname.split_once('*').unwrap_or((fname, ""));
        // A bare `*` (empty prefix AND suffix) matches EVERY entry in the
        // dir — refuse it so an over-broad spec can't wipe a whole dir.
        if pre.is_empty() && suf.is_empty() {
            return 0;
        }
        let mut n = 0;
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let nm = e.file_name();
                let nm = nm.to_str().unwrap_or("");
                if nm.len() >= pre.len() + suf.len()
                    && nm.starts_with(pre)
                    && nm.ends_with(suf)
                {
                    let t = e.path();
                    let ok = if t.is_dir() {
                        std::fs::remove_dir_all(&t).is_ok()
                    } else {
                        std::fs::remove_file(&t).is_ok()
                    };
                    if ok {
                        n += 1;
                    }
                }
            }
        }
        n
    } else if p.is_dir() {
        usize::from(std::fs::remove_dir_all(p).is_ok())
    } else if p.is_file() {
        usize::from(std::fs::remove_file(p).is_ok())
    } else {
        0
    }
}

/// Whether `port` is already bound on loopback, and by whom if we can tell.
///
/// Returns `None` when the port is free. The string in `Some` is a suffix for
/// an error message — empty when the holder cannot be identified, so the
/// caller's sentence reads correctly either way.
///
/// Binding is the only reliable test: a connect() probe cannot distinguish a
/// listener that refuses connections, and enumerating sockets needs privileges
/// this app does not want. We bind exactly as the child is about to, then drop
/// it immediately — a race is possible in principle, but the child's own bind
/// failure remains the backstop, and this turns the common case from a silent
/// 62-second failure into an instant, accurate message.
fn port_conflict(port: u16) -> Option<String> {
    use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
    match TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)) {
        Ok(listener) => {
            drop(listener);
            None
        }
        Err(_) => Some(describe_port_holder(port)),
    }
}

/// Name the process holding `port`, as a message suffix like " (aokie-voice-server)".
///
/// Best-effort and deliberately cheap: a name here is a kindness, not a
/// contract. Returns an empty string rather than guessing.
fn describe_port_holder(port: u16) -> String {
    #[cfg(windows)]
    {
        // `netstat -ano` then match the pid to a name. No extra dependency, and
        // it works without elevation for our own processes, which is exactly
        // the case that matters (a leftover copy of ourselves).
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let out = std::process::Command::new(system32_exe("netstat.exe"))
            .args(["-ano", "-p", "TCP"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        let Ok(out) = out else { return String::new() };
        let text = String::from_utf8_lossy(&out.stdout);
        let needle = format!(":{port}");
        for line in text.lines() {
            if !line.contains("LISTENING") || !line.contains(&needle) {
                continue;
            }
            // The pid is the last whitespace-separated field.
            let Some(pid) = line.split_whitespace().next_back() else { continue };
            let Ok(pid) = pid.parse::<u32>() else { continue };
            if let Some(name) = process_name(pid) {
                return format!(" (by {name}, pid {pid})");
            }
            return format!(" (by pid {pid})");
        }
        String::new()
    }
    #[cfg(not(windows))]
    {
        let _ = port;
        String::new()
    }
}

#[cfg(windows)]
fn process_name(pid: u32) -> Option<String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let out = std::process::Command::new(system32_exe("tasklist.exe"))
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    // CSV: "name","pid","session","#","mem"
    let first = text.lines().next()?.trim();
    let name = first.strip_prefix('"')?.split('"').next()?;
    (!name.is_empty()).then(|| name.to_string())
}

/// How long a kill+reap may block its CALLER — and therefore the registry
/// mutex — before the rest of the wait is handed off. 250ms is far more than a
/// terminated process normally needs and is imperceptible in the UI.
const REAP_GRACE: Duration = Duration::from_millis(250);

/// The same bound for the sites that immediately respawn onto the SAME port
/// (`start`, `install_streaming`): here the wait is load-bearing — spawn before
/// the old server has released its listener and the new one dies on bind — so
/// trade a longer bounded stall for the process actually being gone. Past this
/// the respawn may lose the bind race, which is self-healing (the crash backoff
/// retries); a permanently parked lock is not.
const RESPAWN_REAP_GRACE: Duration = Duration::from_secs(5);

/// Poll `exited` every 10ms until it reports the child gone or `grace` elapses;
/// returns whether it exited in time. Split out of [`kill_tree_and_reap`] so the
/// deadline is testable without an unkillable process.
fn wait_exited_bounded(grace: Duration, mut exited: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + grace;
    loop {
        if exited() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Whether a service's process is alive, whatever its status says.
fn process_alive(svc: &ServiceRuntime) -> bool {
    svc.runner.as_ref().is_some_and(|r| r.is_alive())
}

/// A service's state in words, for a refusal: "running", "installing", or alive though it errored.
fn status_words(svc: &ServiceRuntime) -> &'static str {
    match svc.status {
        ServiceStatus::Running => "running",
        ServiceStatus::Installing => "installing",
        ServiceStatus::Starting => "starting",
        _ if process_alive(svc) => "still running (it reported an error but its process is alive)",
        ServiceStatus::Errored => "errored",
        ServiceStatus::Stopped => "stopped",
    }
}

/// Kill a runner's process tree and reap the direct child, blocking the caller
/// for at most `grace`.
///
/// Every caller holds the one global registry Mutex — the axum Stop, Install,
/// cancel-install and ensure-by-port handlers, the 2s reaper tick, and
/// `stop_all` on app exit — the same Mutex
/// that the 2s `/api/services`, `/api/python` and `/api/ai/sources` polls also
/// need. `Runner::stop` ends in a bare `child.wait()` — i.e.
/// `WaitForSingleObject(INFINITE)` on Windows — and the direct child here is
/// typically a multi-GB CUDA server (a Python rig runs the venv
/// `python.exe` itself), exactly the kind of process that can sit unkillable in
/// a driver call. One of those held the lock for the whole teardown, and each
/// queued poll then parked its own tokio worker on the mutex until the entire
/// loopback API — `/api/health` included, though it needs no lock — had no
/// thread left to answer on. Bound the wait instead; the same reasoning the
/// Unix branch of `kill_process_tree` above already spells out.
///
/// A process still there at the end of `grace` is reaped by a thread of its
/// own, and what is returned says when it has exited: `what` names it (the
/// service), for the log of an update that waits for it before its installer
/// writes over the program ([`Registry::still_exiting`]). None when it exited
/// within the grace, or there was nothing left to wait on.
fn kill_tree_and_reap(runner: &Arc<Runner>, grace: Duration, what: &str) -> Option<StillExiting> {
    kill_tree_and_reap_with(runner, grace, what, kill_process_tree)
}

/// [`kill_tree_and_reap`], with the tree's kill given (the tests see what it was asked to kill).
fn kill_tree_and_reap_with(runner: &Arc<Runner>, grace: Duration, what: &str, kill: impl Fn(u32)) -> Option<StillExiting> {
    // Killed by its pid only while the process is still ours, the guard `start` and `repair` keep: one already reaped
    // (an install kept for its logs, a service that crashed) has given its pid back, the system may have handed it to
    // an unrelated program, and `taskkill /T /F` by that pid would end that program and everything it started. (On
    // Unix the kill is of the process group, whose id is free again once the group is gone.)
    if runner.check_exited().is_some() {
        return None;
    }
    kill(runner.pid);
    // check_exited() is a non-blocking try_wait that also reaps, so the normal
    // case — the child is gone a few ms after the kill — never reaches the
    // handoff below and costs one poll.
    if wait_exited_bounded(grace, || runner.check_exited().is_some()) {
        return None;
    }
    // Still there. Move the `Child` OUT of the runner rather than handing the
    // Arc to a thread and calling `Runner::stop`: stop() holds the child mutex
    // across its untimed wait(), so a stubborn process would park every later
    // check_exited() / is_alive() on that mutex too — including stop_all()'s
    // second pass over an installer it has already killed once.
    let child = runner.child.lock().ok().and_then(|mut g| g.take())?;
    reap_on_its_own_thread(child, &format!("{what} (pid {})", runner.pid), |child| {
        let _ = child.kill();
        // Reap so we don't leak a zombie. This is the call that may
        // never return, which is why it isn't on the caller's thread.
        let _ = child.wait();
    })
}

/// `reap` (the kill and the wait) on a thread of its own, and what says when it has returned. None, with a line in the log, when
/// no thread could be had.
fn reap_on_its_own_thread(mut child: std::process::Child, what: &str, reap: impl FnOnce(&mut std::process::Child) + Send + 'static) -> Option<StillExiting> {
    let reaped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done = reaped.clone();
    // `Builder::spawn` rather than `thread::spawn`, whose Err is a PANIC.
    // This runs with the global registry Mutex held by an axum handler, and
    // a panic there POISONS it — after which every `registry.lock()` in
    // http.rs returns Err and all service routes fail for the rest of the
    // process. The slow path exists precisely for a machine under memory
    // pressure, which is also when the OS is most likely to refuse a
    // thread, so the two coincide. Failing to spawn leaks one Child; that
    // is enormously better than bricking the registry.
    let spawned = std::thread::Builder::new()
        .name("oaiy-reap".into())
        .spawn(move || {
            reap(&mut child);
            done.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    match spawned {
        Ok(_) => Some(StillExiting { what: what.to_string(), reaped }),
        Err(e) => {
            log::warn!("could not spawn a reaper thread for {what}: {e}");
            None
        }
    }
}

/// File name for a template-load report — the full path is redundant (the
/// snapshot already carries `dataDir`) and long enough to wrap the banner.
/// Falls back to the whole path if it somehow has no file name.
fn file_label(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| path.display().to_string())
}

fn valid_service_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

/// Extract the venv name from a path-ish string containing a `venvs/<name>`
/// (or `venvs\<name>`) segment — e.g. `${dataDir}/venvs/my-rig/Scripts/python.exe`
/// → `Some("my-rig")`. Returns None when there's no such segment.
fn venv_name_in(s: &str) -> Option<String> {
    let norm = s.replace('\\', "/");
    let idx = norm.find("venvs/")?;
    let rest = &norm[idx + "venvs/".len()..];
    let name: String = rest.chars().take_while(|&c| c != '/').collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

pub type RegistryHandle = Arc<Mutex<Registry>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_port_is_refused_before_anything_is_spawned() {
        // The reported failure: a leftover voice server held 8781, so each
        // start spawned a child that could not bind and exited 1. The
        // supervisor classifies purely on `code != 0`, so it ran the full
        // 2/4/8/16/32s ladder before parking the service as "needs Repair" —
        // about a minute of waiting to be told the wrong thing.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let conflict = port_conflict(port);
        assert!(conflict.is_some(), "a bound port must be reported as taken");

        drop(listener);
        assert!(
            port_conflict(port).is_none(),
            "once released the same port must be free again"
        );
    }

    #[test]
    fn the_conflict_message_is_a_suffix_that_reads_correctly_when_empty() {
        // It is interpolated mid-sentence, so an unidentifiable holder has to
        // yield an empty string rather than something like "(unknown)".
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let suffix = port_conflict(port).unwrap();
        assert!(
            suffix.is_empty() || suffix.starts_with(" ("),
            "unexpected suffix {suffix:?}"
        );
        let sentence = format!("port {port} is already in use{suffix} — nothing was started.");
        assert!(!sentence.contains("in use("), "missing space before the holder: {sentence}");
        assert!(!sentence.contains("  "), "double space in: {sentence}");
    }

    #[test]
    fn oaiy_s_own_programs_are_looked_for_where_the_installer_puts_them() {
        // An installed 0.1.7 said "spawn failed: program not found" for OAIY Voice: the folder the installer carries
        // the engines in was not among these, only the one it was built in.
        let p = PathBuf::from;
        let installed = p("OAIY");
        let bundled = installed.join("resources").join("engines");
        assert_eq!(
            oaiy_program_dirs(Some(p("chosen")), Some(installed.clone()), Some(bundled.clone())),
            vec![p("chosen"), installed.join("engines"), bundled.clone()],
        );
        assert!(oaiy_program_dirs(None, None, None).is_empty());
        // The desktop's own folder is looked in after the bin folder, before the repository's build.
        let later = later_program_dirs(Some(installed.clone()));
        assert_eq!(later[0], installed);
        assert!(later.len() == 2 && later[1].ends_with("target/release"), "{later:?}");
    }

    /// A .deb or .rpm puts the desktop in /usr/bin, beside every program the system has: a bare command (`python3`) in
    /// `<data>/bin` is that one, not the system's, and only OAIY's own folders come before the bin folder.
    #[test]
    fn the_folder_beside_the_desktop_comes_after_the_bin_folder() {
        let dir = std::env::temp_dir().join(format!("oaiy-program-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (usr_bin, bin, engines, bundled) = (dir.join("usr-bin"), dir.join("data-bin"), dir.join("usr-bin").join("engines"), dir.join("resources-engines"));
        for d in [&usr_bin, &bin, &engines, &bundled] {
            std::fs::create_dir_all(d).unwrap();
        }
        let put = |d: &Path, name: &str| {
            let file = d.join(if cfg!(windows) { format!("{name}.exe") } else { name.to_string() });
            std::fs::write(&file, b"#!/bin/sh\n").unwrap();
            std::path::absolute(&file).unwrap()
        };
        let own = || oaiy_program_dirs(None, Some(usr_bin.clone()), Some(bundled.clone()));
        let later = || later_program_dirs(Some(usr_bin.clone()));
        // the system's program beside the desktop, and one in the bin folder: the bin folder's, and no note
        put(&usr_bin, "python3");
        let in_bin = put(&bin, "python3");
        assert_eq!(bare_program_in("python3", own(), &bin, later()), (Some(in_bin), None));
        // beside the desktop alone: found there still, after the rest
        let beside = put(&usr_bin, "ffmpeg");
        assert_eq!(bare_program_in("ffmpeg", own(), &bin, later()), (Some(beside), None));
        // OAIY's own (the installer's engines, or the engines folder beside the desktop) before the bin folder's copy
        let voice = put(&bundled, "oaiy-voice");
        put(&bin, "oaiy-voice");
        let (used, note) = bare_program_in("oaiy-voice", own(), &bin, later());
        assert_eq!(used, Some(voice));
        assert!(note.is_some(), "the bin copy passed over is said");
        let engine = put(&engines, "oaiy-voice");
        assert_eq!(bare_program_in("oaiy-voice", own(), &bin, later()).0, Some(engine));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oaiy_s_own_voice_beats_an_old_copy_in_the_bin_folder() {
        // The Mac recipe put oaiy-voice in <data>/bin, and that copy beat the installer's after every update: an old
        // one exited 1 on --watch-stdin. OAIY's own is used now, and the log says the copy is not.
        let p = PathBuf::from;
        let (own, bin, repo) = (p("OAIY/resources/engines/oaiy-voice"), p("data/bin/oaiy-voice"), p("repo/oaiy-voice"));
        let (used, note) = pick_program(Some(own.clone()), Some(bin.clone()), Some(repo.clone()));
        assert_eq!(used, Some(own.clone()));
        let note = note.expect("a bin copy passed over is said in the log");
        assert!(note.contains(&bin.display().to_string()) && note.contains(&own.display().to_string()), "{note}");
        // With no OAIY of its own (an OAIY whose installer carries no voice), the bin copy is the one, and it still
        // comes before a build left in the repository's release folder.
        assert_eq!(pick_program(None, Some(bin.clone()), Some(repo.clone())), (Some(bin), None));
        assert_eq!(pick_program(None, None, Some(repo.clone())), (Some(repo), None));
        assert_eq!(pick_program(Some(own.clone()), None, None), (Some(own), None));
        assert_eq!(pick_program(None, None, None), (None, None));
    }

    #[test]
    fn a_bare_program_in_the_bin_folder_is_found_when_oaiy_has_none() {
        // The registry's own lookup, against a real <data>/bin: a name OAIY carries no program for is found there.
        let dir = std::env::temp_dir().join(format!("oaiy-bare-program-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).expect("a fresh temp dir is writable");
        let name = "oaiy-test-helper-not-shipped";
        let file = dir.join("bin").join(name);
        std::fs::write(&file, b"#!/bin/sh\n").unwrap();
        assert_eq!(reg.bare_program(name), (Some(file), None));
        assert_eq!(reg.bare_program("oaiy-test-helper-absent"), (None, None));
        let _ = std::fs::remove_dir_all(&dir);
    }
    use super::venv_name_in;
    use std::time::{Duration, Instant};

    #[test]
    fn extracts_venv_name_from_run_command() {
        // Forward + back slashes, with the `${dataDir}` placeholder intact.
        assert_eq!(
            venv_name_in("${dataDir}/venvs/my-rig/Scripts/python.exe").as_deref(),
            Some("my-rig")
        );
        assert_eq!(
            venv_name_in("${dataDir}\\venvs\\comfyui\\Scripts\\python.exe").as_deref(),
            Some("comfyui")
        );
        assert_eq!(
            venv_name_in("C:/data/venvs/playwright/Scripts/python.exe").as_deref(),
            Some("playwright")
        );
    }

    #[test]
    fn no_venv_segment_returns_none() {
        assert_eq!(venv_name_in("oaiy-voice"), None);
        assert_eq!(venv_name_in("${binDir}/my-server.exe"), None);
        // `venvs/` with nothing after it is not a usable name.
        assert_eq!(venv_name_in("x/venvs/"), None);
    }

    /// A registry over a throwaway data dir. `init` seeds the built-in
    /// templates, so the services it loads are real ids we can flag.
    fn scratch_registry(tag: &str) -> (PathBuf, Registry) {
        let dir = std::env::temp_dir().join(format!(
            "oaiy-autostart-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new())
            .expect("a fresh temp dir is writable");
        (dir, reg)
    }

    /// A service that ends when its stdin closes (`oaiy-voice --watch-stdin`), started with the stdin pipe its
    /// template asks for: up and listening on its health URL's port while OAIY runs it (its stdin is not at its end,
    /// as an inherited one in a test or a GUI app can be), stopped and started again on its own port with a pipe of
    /// its own, and ending by itself once its runner is let go without a kill (OAIY gone).
    #[cfg(unix)]
    #[test]
    fn a_service_watching_its_stdin_runs_while_oaiy_holds_it_and_ends_after() {
        use std::os::unix::fs::PermissionsExt;
        let (dir, mut reg) = scratch_registry("stdin-pipe");
        let script = dir.join("fake-watching-voice");
        std::fs::write(&script, r#"#!/usr/bin/env python3
import http.server, os, sys, threading
port = int(sys.argv[1])
def watch():
    while sys.stdin.buffer.read(256): pass
    os._exit(0)
threading.Thread(target=watch, daemon=True).start()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = b'{"data": []}'
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"#).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let template: ServiceTemplate = serde_json::from_value(serde_json::json!({
            "id": "watching-voice", "name": "Watching voice", "description": "a stand-in", "category": "Speech", "defaultPort": port,
            "run": { "command": script.to_string_lossy(), "args": ["${port}"], "env": {}, "stdinPipe": true },
            "health": { "url": "http://127.0.0.1:${port}/v1/models", "timeoutSecs": 20 },
        }))
        .unwrap();
        reg.add_template(template).unwrap();
        // (listening is what is asked, by a connection this side closes: one the server closed would leave its port in
        // TIME_WAIT, and the restart's check that the port is free would take that for another program)
        let healthy = || std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_secs(1)).is_ok();
        let wait = |want: bool, what: &str| {
            let until = Instant::now() + Duration::from_secs(20);
            while healthy() != want {
                assert!(Instant::now() < until, "{what}");
                std::thread::sleep(Duration::from_millis(50));
            }
        };

        reg.start("watching-voice").unwrap();
        wait(true, "it never answered its health URL");
        std::thread::sleep(Duration::from_millis(500));
        assert!(healthy(), "it stays up: its stdin is held open");
        let first = reg.services["watching-voice"].runner.as_ref().unwrap().pid;

        reg.stop("watching-voice").unwrap();
        wait(false, "stopped, it still answered");
        reg.start("watching-voice").unwrap();
        wait(true, "started again, it never answered");
        let second = reg.services["watching-voice"].runner.as_ref().unwrap().pid;
        assert_ne!(first, second, "a new process, on the port the old one let go");

        // OAIY gone: nothing kills it, its stdin ends, and it ends.
        let runner = reg.services.get_mut("watching-voice").unwrap().runner.take().unwrap();
        drop(runner);
        wait(false, "it outlived the runner that held its stdin");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Any built-in id, so the tests do not hard-code one that could be renamed.
    fn some_service_id(reg: &Registry) -> String {
        let mut ids: Vec<String> = reg.services.keys().cloned().collect();
        ids.sort();
        ids.first().expect("built-in templates seeded").clone()
    }

    #[test]
    fn ticking_start_with_the_app_survives_a_restart_and_a_manual_stop() {
        // The whole point of the checkbox: "what was running last time" is a
        // GUESS at intent, so stopping a service before quitting would cancel
        // it. An explicit choice has to outlive that.
        let (dir, mut reg) = scratch_registry("survives");
        let id = some_service_id(&reg);
        reg.set_autostart(&id, true).expect("the choice persists");
        assert!(reg.is_autostart(&id));

        // Nothing was running at exit — the running note stays empty.
        reg.remember_running();

        let reopened = Registry::init(dir.clone(), dir.join("models"), Vec::new())
            .expect("reopens the same data dir");
        assert!(
            reopened.is_autostart(&id),
            "the choice must be read back from disk"
        );
        assert_eq!(
            reopened.boot_start_ids(),
            vec![id],
            "an explicitly ticked service starts even though nothing was running at exit"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_an_update_saw_running_is_what_the_next_launch_starts_and_stopping_everything_does_not_lose_it() {
        // stop_all wipes the running note one stop at a time (a clean quit forgets); an update writes the ids
        // it captured BEFORE stopping, after stopping, so the relaunched app brings the same services back.
        let (dir, reg) = scratch_registry("update-note");
        let id = some_service_id(&reg);
        assert!(reg.running_ids().is_empty() && reg.installing_ids().is_empty());
        reg.write_running_note(&[id.clone()]);
        let reopened = Registry::init(dir.clone(), dir.join("models"), Vec::new()).expect("reopens the same data dir");
        assert_eq!(reopened.boot_start_ids(), vec![id]);
        // remember_running still writes what is up now (nothing): a deliberate stop is not brought back.
        reg.remember_running();
        let again = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
        assert!(again.boot_start_ids().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unticking_removes_it_from_the_boot_set() {
        let (dir, mut reg) = scratch_registry("untick");
        let id = some_service_id(&reg);
        reg.set_autostart(&id, true).unwrap();
        reg.set_autostart(&id, false).unwrap();
        assert!(!reg.is_autostart(&id));
        assert!(reg.boot_start_ids().is_empty());

        let reopened = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
        assert!(!reopened.is_autostart(&id), "the removal persists too");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_service_in_both_lists_is_only_started_once() {
        // Ticked AND running at exit. Starting it twice would race the port
        // conflict check against ourselves.
        let (dir, mut reg) = scratch_registry("dedupe");
        let id = some_service_id(&reg);
        reg.set_autostart(&id, true).unwrap();
        // Stand in for the running note rather than actually spawning it.
        std::fs::write(
            reg.running_note_path(),
            serde_json::to_string(&vec![id.clone()]).unwrap(),
        )
        .unwrap();
        assert_eq!(reg.boot_start_ids(), vec![id]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_remembered_set_still_starts_for_anyone_who_never_ticks_anything() {
        // The new flag must not quietly replace the old safety net.
        let (dir, reg) = scratch_registry("remembered");
        let id = some_service_id(&reg);
        std::fs::write(
            reg.running_note_path(),
            serde_json::to_string(&vec![id.clone()]).unwrap(),
        )
        .unwrap();
        assert_eq!(reg.boot_start_ids(), vec![id]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// While an uninstall removes its files (outside the lock), the service is not started, installed or deleted;
    /// once it is done, it may be again.
    #[test]
    fn a_service_being_uninstalled_is_held_until_it_is_done() {
        let (dir, mut reg) = scratch_registry("uninstalling");
        let id = reg.services.values().find(|s| s.template.uninstall.is_some()).map(|s| s.template.id.clone()).expect("a built-in service with an uninstall");
        let paths = reg.begin_uninstall(&id).expect("a stopped service uninstalls");
        assert!(paths.iter().all(|p| !p.contains("..")));
        assert!(reg.begin_uninstall(&id).is_err(), "one uninstall at a time");
        assert!(reg.start(&id).unwrap_err().contains("being uninstalled"));
        assert!(reg.install_streaming(&id).unwrap_err().contains("being uninstalled"));
        assert!(reg.delete_template(&id).unwrap_err().contains("being uninstalled"));
        let removed = remove_uninstall_paths(&paths);
        reg.finish_uninstall(&id, removed);
        assert_eq!(reg.services[&id].status, ServiceStatus::Stopped);
        assert!(reg.begin_uninstall(&id).is_ok(), "released");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deleting_a_service_forgets_that_it_was_ticked() {
        // Otherwise re-importing a template with the same id later arrives
        // silently pre-ticked and starts itself at the next launch — a decision
        // about a service the user deliberately removed.
        let (dir, mut reg) = scratch_registry("delete");
        let id = some_service_id(&reg);
        reg.set_autostart(&id, true).unwrap();
        reg.delete_template(&id).expect("a stopped service deletes");

        let reopened = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
        assert!(
            !reopened.is_autostart(&id),
            "the tick must not outlive the service it referred to"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ticking_a_service_that_does_not_exist_is_refused() {
        // Otherwise the note accumulates ids nothing can ever start, and the
        // user is told their choice was saved.
        let (dir, mut reg) = scratch_registry("unknown");
        let err = reg
            .set_autostart("no-such-service", true)
            .expect_err("an unknown id is a bad request");
        assert!(err.contains("no-such-service"), "unhelpful message: {err}");
        assert!(reg.boot_start_ids().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unreadable_autostart_note_boots_with_nothing_rather_than_failing() {
        // A preference file we cannot parse must not stop the app coming up,
        // and starting nothing is the safe direction to fail in.
        let (dir, _reg) = scratch_registry("corrupt");
        std::fs::write(dir.join("services-autostart.json"), "{not json").unwrap();
        let reopened = Registry::init(dir.clone(), dir.join("models"), Vec::new())
            .expect("a corrupt preference file is not a boot failure");
        assert!(reopened.boot_start_ids().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_data_dir_from_a_build_without_the_feature_reads_as_nothing_ticked() {
        // Back-compat: existing installs have no services-autostart.json at all.
        let (dir, reg) = scratch_registry("absent");
        assert!(!dir.join("services-autostart.json").exists());
        assert!(reg.boot_start_ids().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_builtin_templates_deserialize() {
        for (name, body) in super::BUILTIN_TEMPLATES {
            let t: super::ServiceTemplate = serde_json::from_str(body)
                .unwrap_or_else(|e| panic!("builtin template {name} failed to deserialize: {e}"));
            assert!(!t.id.is_empty(), "builtin template {name} has empty id");
        }
    }

    /// The environment `id` would be spawned with, from its shipped template.
    fn env_of(reg: &Registry, id: &str) -> HashMap<String, String> {
        let svc = reg.services.get(id).unwrap_or_else(|| panic!("no built-in service {id}"));
        reg.spawn_env(id, &svc.template.run, &reg.ctx(svc.port))
    }

    #[test]
    fn what_the_browser_service_is_told_is_the_windows_origins_of_this_build() {
        assert_eq!(
            allowed_origins_env(true, true),
            "http://oaiy.localhost,http://oaiyflows.localhost",
            "Windows: the Agent's window and the flow editor's"
        );
        assert_eq!(allowed_origins_env(true, false), "oaiy://localhost,oaiyflows://localhost");
        assert_eq!(allowed_origins_env(false, true), "", "the headless server has no windows: no web page may call it");
        assert_eq!(allowed_origins_env(false, false), "");
    }

    /// A registry of a folder that has the browser service in it as a person put it there (OAIY lists it for
    /// nobody any more): the template OAIY used to seed, with a change of theirs, so it is not taken for a seeded copy.
    fn scratch_registry_with_browser(tag: &str) -> (PathBuf, Registry) {
        let dir = std::env::temp_dir().join(format!("oaiy-browser-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("templates")).unwrap();
        let own = include_str!("../../resources/templates/playwright-browser.json").replacen('{', "{ ", 1);
        std::fs::write(dir.join("templates/playwright-browser.json"), own).unwrap();
        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).expect("a fresh temp dir is writable");
        assert!(reg.services.contains_key(BROWSER_SERVICE_ID), "a browser service someone added themselves is kept and listed");
        (dir, reg)
    }

    #[test]
    fn the_registry_passes_the_browser_service_the_windows_origins() {
        let (dir, reg) = scratch_registry_with_browser("origins-env");
        let env = env_of(&reg, "playwright-browser");
        let expected = allowed_origins_env(cfg!(feature = "gui"), cfg!(windows));
        assert_eq!(env.get("OAIY_ALLOWED_ORIGINS"), Some(&expected), "the variable is passed, resolved");
        if cfg!(feature = "gui") {
            // Not a wildcard, not a list of loopback ports: the two windows, exactly.
            let origins: Vec<&str> = expected.split(',').collect();
            assert_eq!(origins.len(), 2);
            assert!(origins.iter().all(|o| crate::http::is_embedded_origin(o) && !o.contains('*')), "{expected}");
        }
        // Its port is still handed over the way it always was.
        let port = reg.services["playwright-browser"].port;
        assert_eq!(env.get("OAIY_BROWSER_PORT"), Some(&port.to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_shipped_browser_template_names_the_variable() {
        let t: ServiceTemplate = serde_json::from_str(include_str!("../../resources/templates/playwright-browser.json")).unwrap();
        assert_eq!(t.id, BROWSER_SERVICE_ID);
        assert_eq!(t.run.env.get("OAIY_ALLOWED_ORIGINS").map(String::as_str), Some("${allowedOrigins}"));
        assert_eq!(t.run.env.get("OAIY_BROWSER_PORT").map(String::as_str), Some("${port}"));
    }

    #[test]
    fn a_copy_of_the_browser_template_the_person_edited_still_gets_the_variable_and_keeps_its_own() {
        // Editing a built-in service in the Services panel rewrites its template as the person's own,
        // and OAIY never refreshes it: one from before this variable existed must not start a server
        // that lets no window in.
        let (dir, reg) = scratch_registry_with_browser("origins-edited");
        let svc = &reg.services["playwright-browser"];
        let mut older = svc.template.run.clone();
        older.env.remove("OAIY_ALLOWED_ORIGINS");
        let env = reg.spawn_env("playwright-browser", &older, &reg.ctx(svc.port));
        assert_eq!(
            env.get("OAIY_ALLOWED_ORIGINS"),
            Some(&allowed_origins_env(cfg!(feature = "gui"), cfg!(windows)))
        );
        // A value the person set is theirs.
        let mut mine = older.clone();
        mine.env.insert("OAIY_ALLOWED_ORIGINS".into(), "http://localhost:5173".into());
        let env = reg.spawn_env("playwright-browser", &mine, &reg.ctx(svc.port));
        assert_eq!(env.get("OAIY_ALLOWED_ORIGINS").map(String::as_str), Some("http://localhost:5173"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The browser service is given this run's key, the one the flow editor's window has (`embed::desktop_script`): on
    /// Windows the windows' origins are names a web server on this computer's port 80 has too, and the service believes
    /// them only with it. A key an edited copy of the template names is never the one passed; the headless server, which
    /// has no window, passes none.
    #[test]
    fn the_browser_service_is_given_this_runs_key_and_no_other() {
        let (dir, reg) = scratch_registry_with_browser("browser-key");
        let svc = &reg.services["playwright-browser"];
        let key = browser_service_key();
        assert!(key.len() >= 32 && key.bytes().all(|b| b.is_ascii_hexdigit()), "a key from the system's randomness");
        assert_eq!(key, browser_service_key(), "one for the run");
        let env = env_of(&reg, "playwright-browser");
        let expected = cfg!(feature = "gui").then_some(key);
        assert_eq!(env.get("OAIY_BROWSER_KEY").map(String::as_str), expected);
        let mut mine = svc.template.run.clone();
        mine.env.insert("OAIY_BROWSER_KEY".into(), "a-key-no-window-has".into());
        let env = reg.spawn_env("playwright-browser", &mine, &reg.ctx(svc.port));
        assert_eq!(env.get("OAIY_BROWSER_KEY").map(String::as_str), expected, "this run's, not the copy's");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_other_service_is_given_the_origins() {
        // The voice services and the rest are not hardened here (N12): they get what their templates say.
        let (dir, reg) = scratch_registry("origins-others");
        for id in ["oaiy-voice"] {
            assert!(!env_of(&reg, id).contains_key("OAIY_ALLOWED_ORIGINS"), "{id}");
            assert!(!env_of(&reg, id).contains_key("OAIY_BROWSER_KEY"), "{id}: nor the browser service's key");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The three services OAIY listed for everyone and no longer does: a copy OAIY seeded goes (recognised by its
    /// snapshot, or with none by what OAIY shipped), a copy the person changed stays and is listed.
    #[test]
    fn the_aokie_voices_and_the_browser_service_are_no_longer_listed_for_everyone() {
        let shipped = [
            ("playwright-browser.json", "playwright-browser", include_str!("../../resources/templates/playwright-browser.json")),
            ("aokie-stt.json", "aokie-stt", include_str!("../../resources/templates/aokie-stt.json")),
            ("aokie-tts.json", "aokie-tts", include_str!("../../resources/templates/aokie-tts.json")),
        ];
        // A new install has OAIY Voice and nothing else.
        let (dir, reg) = scratch_registry("only-voice");
        assert_eq!(reg.services.keys().map(String::as_str).collect::<Vec<_>>(), vec!["oaiy-voice"]);
        for (file, _, _) in shipped {
            assert!(!dir.join("templates").join(file).exists(), "{file} is not seeded");
        }
        let _ = std::fs::remove_dir_all(&dir);

        for (file, id, body) in shipped {
            // What every install up to now has: the copy OAIY seeded, as a Windows checkout wrote it (CRLF), with its snapshot.
            let seeded = body.replace("\r\n", "\n").replace('\n', "\r\n");
            let dir = install_with_seeded(&format!("retired-{id}"), file, &seeded);
            let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
            assert!(!reg.services.contains_key(id) && !dir.join("templates").join(file).exists(), "{id}: the seeded copy is removed");
            let _ = std::fs::remove_dir_all(&dir);

            // From a build before snapshots: known by what OAIY shipped.
            let dir = install_with_seeded(&format!("retired-old-{id}"), file, body);
            std::fs::remove_file(dir.join("templates").join(format!(".{file}.seed"))).unwrap();
            let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
            assert!(!reg.services.contains_key(id), "{id}: a copy with no snapshot is known by its digest");
            let _ = std::fs::remove_dir_all(&dir);

            // The person's own: kept, and listed.
            let dir = install_with_seeded(&format!("retired-own-{id}"), file, body);
            std::fs::write(dir.join("templates").join(file), body.replacen('{', "{ ", 1)).unwrap();
            let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
            assert!(reg.services.contains_key(id) && dir.join("templates").join(file).exists(), "{id}: a copy the person changed is theirs");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn uninstall_refuses_managed_roots_and_structural_dirs() {
        use std::path::PathBuf;
        let data = PathBuf::from("C:/oaiy/data");
        let models = PathBuf::from("C:/oaiy/models");
        let reg = super::Registry::empty(data.clone(), models.clone());
        // The data dir, the models dir, and the shared structural dirs must ALL be refused —
        // an uninstall removing one would remove_dir_all every OTHER service's files / the
        // whole model library, not just the service being uninstalled.
        let mut protected: Vec<PathBuf> = ["bin", "venvs", "services", "templates", "scripts"]
            .iter()
            .map(|s| data.join(s))
            .collect();
        protected.push(data.clone());
        protected.push(models.clone());
        for p in &protected {
            assert!(
                reg.is_protected_uninstall_root(p),
                "uninstall must REFUSE the root/structural path {}",
                p.display()
            );
        }
        // Per-service subtrees + a bin glob target sit STRICTLY under a structural
        // dir; the guard is an equality check (not a prefix), so they still pass through and
        // real uninstalls keep working.
        for p in [
            data.join("venvs/my-rig"),
            data.join("services/my-rig"),
            data.join("bin/my-server.exe"),
            models.join("my-rig/checkpoints"),
        ] {
            assert!(
                !reg.is_protected_uninstall_root(&p),
                "uninstall must ALLOW the per-service path {}",
                p.display()
            );
        }
    }

    #[test]
    fn package_files_cannot_overwrite_builtin_or_others_scripts() {
        use std::collections::HashMap;
        let dir = std::env::temp_dir().join(format!("oaiy-mpf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let reserved = super::reserved_script_names();
        assert!(
            !reserved.is_empty(),
            "reserved set should be populated from the built-ins"
        );
        // A name owned by a built-in script / built-in template.
        let reserved_name = reserved.iter().next().unwrap().clone();
        std::fs::write(dir.join(&reserved_name), "GENUINE").unwrap();
        // An imported package must NOT overwrite a built-in's script (cross-service RCE).
        let mut evil = HashMap::new();
        evil.insert(reserved_name.clone(), "EVIL".to_string());
        super::materialize_package_files(&dir, "attacker-pkg", &evil);
        assert_eq!(
            std::fs::read_to_string(dir.join(&reserved_name)).unwrap(),
            "GENUINE",
            "an imported package must not overwrite a built-in script"
        );

        // A package writes its OWN non-reserved helper → allowed + owned.
        let mut a = HashMap::new();
        a.insert("pkgA_helper.py".to_string(), "A".to_string());
        super::materialize_package_files(&dir, "pkgA", &a);
        assert_eq!(std::fs::read_to_string(dir.join("pkgA_helper.py")).unwrap(), "A");
        // A DIFFERENT package must NOT clobber pkgA's helper.
        let mut b = HashMap::new();
        b.insert("pkgA_helper.py".to_string(), "B".to_string());
        super::materialize_package_files(&dir, "pkgB", &b);
        assert_eq!(
            std::fs::read_to_string(dir.join("pkgA_helper.py")).unwrap(),
            "A",
            "package B must not overwrite package A's script"
        );
        // pkgA CAN refresh its own helper.
        let mut a2 = HashMap::new();
        a2.insert("pkgA_helper.py".to_string(), "A2".to_string());
        super::materialize_package_files(&dir, "pkgA", &a2);
        assert_eq!(
            std::fs::read_to_string(dir.join("pkgA_helper.py")).unwrap(),
            "A2"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_start_says_nothing_about_the_built_in_templates_own_files_and_still_refuses_another_body() {
        // At every start the built-in template is loaded from its seeded copy in templates/, which carries its two install scripts:
        // the very files the seed has just written from the compiled-in source. It said "refusing to overwrite built-in script"
        // for each, twice a start, from a fresh folder on.
        let data = std::env::temp_dir().join(format!("oaiy-seed-quiet-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        let registry = super::Registry::init(data.clone(), data.join("models"), Vec::new()).expect("a fresh folder");
        drop(registry);
        let scripts = data.join("scripts");
        for (file, body) in super::BUILTIN_TEMPLATES {
            let shipped: super::ServiceTemplate = serde_json::from_str(body).unwrap();
            // As init reads it: the seeded copy on disk.
            let seeded: super::ServiceTemplate = serde_json::from_str(&std::fs::read_to_string(data.join("templates").join(file)).unwrap()).unwrap();
            assert!(!seeded.files.is_empty(), "{file} carries its scripts");
            let refused = super::materialize_package_files(&scripts, &seeded.id, &seeded.files);
            assert!(refused.is_empty(), "{file}: {refused:?}");
            for (name, script) in &shipped.files {
                let on_disk = std::fs::read_to_string(scripts.join(name)).unwrap();
                assert_eq!(on_disk.replace("\r\n", "\n").trim(), script.replace("\r\n", "\n").trim(), "{name} is the built-in's");
            }
            // A template that names one of those files with another body is refused, and says so; the built-in's file stays.
            let (name, _) = shipped.files.iter().next().unwrap();
            let mut edited = shipped.files.clone();
            edited.insert(name.clone(), "Write-Output 'not the built-in'".into());
            let refused = super::materialize_package_files(&scripts, &shipped.id, &edited);
            assert_eq!(refused, [format!("template '{}': refusing to overwrite built-in script '{name}'", shipped.id)]);
            assert!(!std::fs::read_to_string(scripts.join(name)).unwrap().contains("not the built-in"));
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn installed_marker_gates_installed_over_run_executable() {
        let data = std::env::temp_dir().join(format!("oaiy-marker-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(&data).unwrap();
        let reg = super::Registry::empty(data.clone(), data.join("models"));

        let json = r#"{
            "id": "svc", "name": "Svc", "description": "", "category": "test",
            "defaultPort": 9999,
            "installedMarker": "${dataDir}/venvs/svc/.oaiy-installed",
            "run": { "command": "${dataDir}/venvs/svc/Scripts/python.exe", "args": [] }
        }"#;
        let t: super::ServiceTemplate = serde_json::from_str(json).unwrap();

        // The venv interpreter exists (a partial install creates it at step 1) BUT no marker →
        // must read as NOT installed (this is the whole point of the marker).
        //
        // Through `os_fix_path`, because the template hardcodes the Windows
        // venv layout and Unix rewrites it to `bin/python`. Writing the
        // literal path puts the file where the code under test will not
        // look, and the backfill below then finds no install to restore a
        // marker for.
        let interp = PathBuf::from(os_fix_path(
            data.join("venvs/svc/Scripts/python.exe").display().to_string(),
        ));
        std::fs::create_dir_all(interp.parent().unwrap()).unwrap();
        std::fs::write(&interp, "").unwrap();
        assert!(
            !reg.run_installed(&t, 9999),
            "interpreter present but no marker must read as not-installed"
        );

        // Marker present (installer exited 0) → installed.
        std::fs::write(data.join("venvs/svc/.oaiy-installed"), "").unwrap();
        assert!(reg.run_installed(&t, 9999), "marker present → installed");

        // backfill: a pre-marker install (interp present, marker removed) gets the marker back.
        std::fs::remove_file(data.join("venvs/svc/.oaiy-installed")).unwrap();
        let mut reg2 = super::Registry::empty(data.clone(), data.join("models"));
        reg2.services
            .insert("svc".to_string(), super::ServiceRuntime::new(t.clone()));
        reg2.backfill_install_markers();
        assert!(
            data.join("venvs/svc/.oaiy-installed").exists(),
            "backfill should restore the marker for an existing install (interp present)"
        );

        // backfill is ONE-TIME (sentinel persisted): a NEW partial install after migration
        // (interpreter present, marker absent) must NOT be re-blessed on a later run/restart.
        std::fs::remove_file(data.join("venvs/svc/.oaiy-installed")).unwrap();
        reg2.backfill_install_markers();
        assert!(
            !data.join("venvs/svc/.oaiy-installed").exists(),
            "one-time backfill must not resurrect a post-migration partial install"
        );

        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn reap_wait_gives_up_at_its_deadline() {
        // The child that never dies — a model server wedged in a GPU driver call.
        // The old code went straight into child.wait() here (i.e.
        // WaitForSingleObject(INFINITE)) while holding the registry mutex, and the
        // whole loopback API went with it. The poll must return at the deadline.
        let mut polls = 0u32;
        let started = Instant::now();
        let exited = super::wait_exited_bounded(Duration::from_millis(120), || {
            polls += 1;
            false
        });
        let elapsed = started.elapsed();
        assert!(!exited, "a child that never exits must not report exited");
        assert!(polls > 1, "should keep polling until the deadline, got {polls}");
        assert!(
            elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(2),
            "must return at ~the grace, took {elapsed:?}"
        );
    }

    #[test]
    fn reap_wait_returns_as_soon_as_the_child_is_gone() {
        // The normal case must not pay the grace: a RESPAWN_REAP_GRACE that was
        // always waited out would add 5s to every start/restart.
        let mut left = 2u32;
        let started = Instant::now();
        let exited = super::wait_exited_bounded(super::RESPAWN_REAP_GRACE, || {
            if left == 0 {
                return true;
            }
            left -= 1;
            false
        });
        assert!(exited);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "must return on the exit, not at the deadline"
        );
    }

    #[test]
    fn kill_tree_and_reap_clears_the_child_slot_without_blocking() {
        // A real child, long enough to outlive the call. Whichever path wins —
        // reaped inside the grace, or handed to the detached thread — the slot
        // must end up empty, so no later check_exited()/is_alive() can park on
        // the child mutex and no zombie is left behind.
        let (command, args) = if cfg!(windows) {
            (
                super::system32_exe("cmd.exe"),
                vec![
                    "/C".to_string(),
                    "ping".to_string(),
                    "-n".to_string(),
                    "60".to_string(),
                    "127.0.0.1".to_string(),
                ],
            )
        } else {
            (
                "sh".to_string(),
                vec!["-c".to_string(), "sleep 60".to_string()],
            )
        };
        let env = std::collections::HashMap::new();
        let runner = std::sync::Arc::new(
            super::Runner::spawn(super::SpawnConfig {
                command: &command,
                args: &args,
                env: &env,
                cwd: None,
                stdin_pipe: false,
            })
            .expect("spawn a sleeper"),
        );

        let started = Instant::now();
        let still = super::kill_tree_and_reap(&runner, super::REAP_GRACE, "a sleeper");
        let elapsed = started.elapsed();
        // (far under the sleeper's minute; the kill is a program of its own, slow to start on a busy computer)
        assert!(
            elapsed < Duration::from_secs(20),
            "kill+reap must not block its caller (and the registry lock), took {elapsed:?}"
        );
        assert!(
            !runner.is_alive(),
            "the child slot must be empty on return, either reaped or handed off"
        );
        // Handed off: its reaper says when it has gone, and it does go.
        if let Some(still) = still {
            let until = Instant::now() + Duration::from_secs(10);
            while !still.gone() {
                assert!(Instant::now() < until, "{} was never reaped", still.what);
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    /// A service's runner, a real child of this test: `cmd /C <windows…>` on Windows, `sh -c <unix>` elsewhere.
    pub(super) fn runner_for(windows: &[&str], unix: &str) -> Arc<super::Runner> {
        let (command, args) = if cfg!(windows) {
            (super::system32_exe("cmd.exe"), std::iter::once("/C").chain(windows.iter().copied()).map(str::to_string).collect())
        } else {
            ("sh".to_string(), vec!["-c".to_string(), unix.to_string()])
        };
        let env = std::collections::HashMap::new();
        Arc::new(super::Runner::spawn(super::SpawnConfig { command: &command, args: &args, env: &env, cwd: None, stdin_pipe: false }).expect("spawn a child"))
    }

    #[test]
    fn a_process_already_reaped_is_never_killed_by_its_old_pid() {
        // An install kept for its logs, or a service that crashed: reaped, so its pid is the system's again, and may be an
        // unrelated program's by the time an update's stop comes round. Nothing is killed by it.
        let done = runner_for(&["exit", "0"], "exit 0");
        let until = Instant::now() + Duration::from_secs(10);
        while done.check_exited().is_none() {
            assert!(Instant::now() < until, "a child that exits at once never did");
            std::thread::sleep(Duration::from_millis(20));
        }
        let asked = std::sync::Mutex::new(Vec::<u32>::new());
        let still = super::kill_tree_and_reap_with(&done, super::REAP_GRACE, "an install kept for its logs", |pid| asked.lock().unwrap().push(pid));
        assert!(still.is_none(), "nothing of it is left to wait for");
        assert!(asked.lock().unwrap().is_empty(), "its old pid {} was killed: {:?}", done.pid, asked.lock().unwrap());

        // One still running is ended by its pid, as before.
        let live = runner_for(&["ping", "-n", "10", "127.0.0.1"], "sleep 10");
        let asked = std::sync::Mutex::new(Vec::<u32>::new());
        let still = super::kill_tree_and_reap_with(&live, super::REAP_GRACE, "a sleeper", |pid| {
            asked.lock().unwrap().push(pid);
            super::kill_process_tree(pid);
        });
        assert_eq!(*asked.lock().unwrap(), [live.pid]);
        if let Some(still) = still {
            let until = Instant::now() + Duration::from_secs(10);
            while !still.gone() {
                assert!(Instant::now() < until, "{} was never reaped", still.what);
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    /// A long-lived child of this test: `ping` for about `seconds` on Windows, `sleep` elsewhere.
    fn sleeper(seconds: u32) -> std::process::Child {
        let mut command = if cfg!(windows) {
            let mut c = std::process::Command::new(super::system32_exe("PING.EXE"));
            c.args(["-n", &(seconds + 1).to_string(), "127.0.0.1"]);
            c
        } else {
            let mut c = std::process::Command::new("sleep");
            c.arg(seconds.to_string());
            c
        };
        command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
        command.spawn().expect("spawn a sleeper")
    }

    #[test]
    fn a_process_still_exiting_when_the_stop_stopped_waiting_says_when_it_has_exited() {
        // The voice server killed by a stop, still letting go of its models on the GPU when the stop's quarter of a second is up: its
        // reaper's kill and wait take a while. Here the wait is held 300 ms before it kills, which is that while.
        let child = sleeper(30);
        let pid = child.id();
        let still = super::reap_on_its_own_thread(child, &format!("oaiy-voice (pid {pid})"), |child| {
            std::thread::sleep(Duration::from_millis(300));
            let _ = child.kill();
            let _ = child.wait();
        })
        .expect("a reaper thread");
        assert_eq!(still.what, format!("oaiy-voice (pid {pid})"));
        assert!(!still.gone(), "still exiting while its reaper waits");
        let until = Instant::now() + Duration::from_secs(10);
        while !still.gone() {
            assert!(Instant::now() < until, "the reaper's wait returned and nothing said so");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn still_exiting_is_what_is_being_reaped_now_and_forgets_what_has_exited() {
        let data = std::env::temp_dir().join(format!("oaiy-still-exiting-{}", std::process::id()));
        let mut reg = super::Registry::empty(data.clone(), data.join("models"));
        assert!(reg.still_exiting().is_empty(), "nothing stopped, nothing to wait for");
        let flag = |gone: bool| Arc::new(std::sync::atomic::AtomicBool::new(gone));
        let (voice, install) = (flag(false), flag(false));
        reg.exiting.note(Some(super::StillExiting { what: "oaiy-voice (pid 41)".into(), reaped: voice.clone() }));
        reg.exiting.note(Some(super::StillExiting { what: "the install of oaiy-voice (pid 42)".into(), reaped: install.clone() }));
        reg.exiting.note(None);
        install.store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(reg.still_exiting().iter().map(|e| e.what.as_str()).collect::<Vec<_>>(), ["oaiy-voice (pid 41)"]);
        // What has exited is forgotten, not kept for every later update, nor for as long as OAIY runs: noting another drops it too.
        assert_eq!(reg.exiting.0.len(), 1);
        voice.store(true, std::sync::atomic::Ordering::SeqCst);
        reg.exiting.note(Some(super::StillExiting { what: "llm (pid 43)".into(), reaped: flag(false) }));
        assert_eq!(reg.exiting.0.iter().map(|e| e.what.as_str()).collect::<Vec<_>>(), ["llm (pid 43)"]);
        reg.exiting.0[0].reaped.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(reg.still_exiting().is_empty());
        assert!(reg.exiting.0.is_empty());
    }

    #[test]
    fn stopping_a_running_service_still_returns_at_once_and_leaves_nothing_exiting_when_it_went_at_once() {
        // The update's wait is the update's own: a service's stop keeps its timing (the quarter of a second at most), and a process
        // that went at the kill is nothing to wait for.
        let data = std::env::temp_dir().join(format!("oaiy-stop-timing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(&data).unwrap();
        let mut reg = super::Registry::empty(data.clone(), data.join("models"));
        let (command, args) = if cfg!(windows) { (super::system32_exe("PING.EXE"), vec!["-n", "60", "127.0.0.1"]) } else { ("sleep".to_string(), vec!["60"]) };
        let json = serde_json::json!({
            "id": "sleeper", "name": "Sleeper", "description": "", "category": "test", "defaultPort": 0,
            "run": { "command": command, "args": args }
        });
        let template: super::ServiceTemplate = serde_json::from_value(json).unwrap();
        reg.services.insert("sleeper".into(), super::ServiceRuntime::new(template));
        reg.start("sleeper").expect("the sleeper starts");
        let runner = reg.services["sleeper"].runner.clone().expect("a runner");
        assert!(runner.is_running());
        let started = Instant::now();
        reg.stop_all();
        // (far under the sleeper's minute; the kill is a program of its own, slow to start on a busy computer)
        assert!(started.elapsed() < Duration::from_secs(20), "{:?}", started.elapsed());
        assert!(!runner.is_alive());
        // Gone at the kill (the usual case), or still being reaped: either way it is gone soon after.
        let until = Instant::now() + Duration::from_secs(10);
        while !reg.still_exiting().is_empty() {
            assert!(Instant::now() < until, "{:?}", reg.still_exiting());
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_template_cache_hit_still_reports_and_still_clears() {
        // `reload_new_templates` runs on every /api/services poll and now skips
        // the read+parse for files whose (mtime, len) are unchanged. The two
        // behaviours that skip must not break:
        //   1. a still-broken file keeps being reported, poll after poll;
        //   2. a FIXED file stops being reported on the very next poll.
        let data = std::env::temp_dir().join(format!("oaiy-tplcache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(data.join("templates")).unwrap();
        let bad = data.join("templates/my-rig.json");
        std::fs::write(&bad, r#"{ "id": "my-rig", "name": "My rig", }"#).unwrap();

        let mut reg = super::Registry::empty(data.clone(), data.join("models"));
        assert_eq!(reg.reload_new_templates(), 0);
        assert_eq!(reg.snapshot().template_errors.len(), 1);

        // Second poll, file untouched: served from the probe cache, and the
        // error must survive that path — returning none here would make the
        // warning flicker away one poll after it appeared.
        assert_eq!(reg.reload_new_templates(), 0);
        assert_eq!(
            reg.snapshot().template_errors.len(),
            1,
            "a cache hit must keep reporting the error"
        );

        // Now fix it. The rewrite changes len, so the cache cannot mask it.
        std::fs::write(
            &bad,
            r#"{
                "id": "my-rig", "name": "My rig", "description": "", "category": "test",
                "defaultPort": 9997,
                "run": { "command": "my-rig.exe", "args": [] }
            }"#,
        )
        .unwrap();
        assert_eq!(reg.reload_new_templates(), 1, "the repaired file loads");
        assert!(
            reg.snapshot().template_errors.is_empty(),
            "a fixed file must stop being reported"
        );

        // And a deleted file must not linger in the cache as a phantom.
        std::fs::remove_file(&bad).unwrap();
        reg.reload_new_templates();
        assert!(reg.template_probes.is_empty(), "probes for deleted files are dropped");

        let _ = std::fs::remove_dir_all(&data);
    }

    /// Cut short or emptied, a built-in template used to cost its service for good: it was a file the seed took for a
    /// person's edit, and the service was gone from the list with one line in the log.
    #[test]
    fn a_builtin_template_that_does_not_parse_comes_back_and_the_bad_file_is_kept() {
        let dir = crate::secret_file::testing::TempDir::new("template-restored");
        let init = || super::Registry::init(dir.0.clone(), dir.0.join("models"), Vec::new()).unwrap();
        let (name, body) = super::BUILTIN_TEMPLATES[0];
        let file = dir.0.join("templates").join(name);
        let id = serde_json::from_str::<super::ServiceTemplate>(body).unwrap().id;
        drop(init());
        let bad: [&[u8]; 3] = [b"", &body.as_bytes()[..body.len() / 2], b"\xff\xfe not text"];
        for (n, bad) in bad.into_iter().enumerate() {
            std::fs::write(&file, bad).unwrap();
            let reg = init();
            assert!(reg.services.contains_key(&id), "the service is back");
            assert_eq!(std::fs::read_to_string(&file).unwrap().trim(), body.trim());
            let kept = crate::secret_file::kept_aside(&file);
            assert_eq!(kept.len(), n + 1, "none replaces another");
            assert_eq!(std::fs::read(&kept[n]).unwrap(), bad, "and the bad file is kept");
            assert_eq!(reg.snapshot().template_errors.len(), n + 1, "each is told");
        }
        // A person's own edit parses, and stays theirs.
        let mut edited: serde_json::Value = serde_json::from_str(body).unwrap();
        edited["name"] = "Mine".into();
        std::fs::write(&file, edited.to_string()).unwrap();
        drop(init());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), edited.to_string());
    }

    /// An edit with a typo went with one line in the log: the person had the shipped template back, and no way to
    /// learn where their work was. It is told where they look, on every poll, for as long as the file is there.
    #[test]
    fn an_edit_that_does_not_parse_is_told_with_where_it_went_until_that_file_is_gone() {
        let dir = crate::secret_file::testing::TempDir::new("template-told");
        let init = || super::Registry::init(dir.0.clone(), dir.0.join("models"), Vec::new()).unwrap();
        let (name, body) = super::BUILTIN_TEMPLATES[0];
        let file = dir.0.join("templates").join(name);
        drop(init());
        let typo = body.replacen('{', "{ oops", 1);
        std::fs::write(&file, &typo).unwrap();

        let mut reg = init();
        let aside = format!("{name}.corrupt");
        assert_eq!(std::fs::read_to_string(dir.0.join("templates").join(&aside)).unwrap(), typo, "where it says");
        let told = |reg: &super::Registry| {
            let errors = reg.snapshot().template_errors;
            assert_eq!(errors.len(), 1, "{errors:?}");
            assert_eq!(errors[0].file, aside);
            assert!(errors[0].error.contains(&aside) && errors[0].error.contains("line 1"), "where, and the typo's place: {}", errors[0].error);
        };
        told(&reg);
        // A poll rebuilds the list from what is on disk, and an unchanged folder is served from the cache of probes.
        reg.reload_new_templates();
        told(&reg);
        reg.reload_new_templates();
        told(&reg);

        // A restart says it again.
        told(&init());

        std::fs::remove_file(dir.0.join("templates").join(&aside)).unwrap();
        reg.reload_new_templates();
        assert!(reg.snapshot().template_errors.is_empty());
    }

    /// PowerShell 5.1's `Out-File` writes UTF-16: an edit saved that way is no damage, and is not to be replaced. Read
    /// as bytes it went aside; and a person's own template in that encoding stopped the registry from starting.
    #[test]
    fn a_template_in_another_encoding_is_read_where_it_is() {
        let dir = crate::secret_file::testing::TempDir::new("template-encodings");
        let init = || super::Registry::init(dir.0.clone(), dir.0.join("models"), Vec::new()).unwrap();
        let (name, body) = super::BUILTIN_TEMPLATES[0];
        let file = dir.0.join("templates").join(name);
        let id = serde_json::from_str::<super::ServiceTemplate>(body).unwrap().id;
        drop(init());

        let mut edited: serde_json::Value = serde_json::from_str(body).unwrap();
        edited["name"] = "Mine".into();
        let utf16 = |text: &str| -> Vec<u8> { [0xFF, 0xFE].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect() };
        let bom = |text: &str| -> Vec<u8> { [&[0xEF, 0xBB, 0xBF][..], text.as_bytes()].concat() };
        for saved in [utf16(&edited.to_string()), bom(&edited.to_string())] {
            std::fs::write(&file, &saved).unwrap();
            let reg = init();
            assert_eq!(reg.services[&id].template.name, "Mine");
            assert!(reg.snapshot().template_errors.is_empty(), "{:?}", reg.snapshot().template_errors);
            assert!(crate::secret_file::kept_aside(&file).is_empty());
            assert_eq!(std::fs::read(&file).unwrap(), saved, "their file, as they saved it");
        }

        let own = dir.0.join("templates").join("my-rig.json");
        std::fs::write(&own, utf16(r#"{ "id": "my-rig", "name": "My rig", "description": "", "category": "test", "defaultPort": 9998, "run": { "command": "rig.exe", "args": [] } }"#)).unwrap();
        let mut reg = init();
        assert!(reg.services.contains_key("my-rig"));
        std::fs::remove_file(&own).unwrap();
        std::fs::write(&own, utf16(r#"{ "id": "my-rig-2", "name": "Mine", "description": "", "category": "test", "defaultPort": 9998, "run": { "command": "rig.exe", "args": [] } }"#)).unwrap();
        assert_eq!(reg.reload_new_templates(), 1, "and on a poll");
        std::fs::write(&own, b"\xff\xfe\x00").unwrap();
        assert_eq!(reg.reload_new_templates(), 0);
        assert!(reg.snapshot().template_errors.iter().any(|e| e.file == "my-rig.json" && e.error.contains("not text")), "{:?}", reg.snapshot().template_errors);
    }

    /// A file a scanner holds at start is not known to be anything: it is not replaced or put aside, and the registry
    /// starts all the same (a read of it used to end the start).
    #[test]
    fn a_template_that_cannot_be_read_stays_and_is_read_at_the_next_poll() {
        let dir = crate::secret_file::testing::TempDir::new("template-held");
        let init = || super::Registry::init(dir.0.clone(), dir.0.join("models"), Vec::new()).unwrap();
        let (name, body) = super::BUILTIN_TEMPLATES[0];
        let file = dir.0.join("templates").join(name);
        let id = serde_json::from_str::<super::ServiceTemplate>(body).unwrap().id;
        drop(init());
        // (a folder where the file belongs: a read that fails as a held file's does, on every system)
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        std::fs::write(file.join("still-here"), b"x").unwrap();

        let mut reg = init();
        assert!(file.join("still-here").exists() && crate::secret_file::kept_aside(&file).is_empty());
        assert!(!reg.services.contains_key(&id));
        let errors = reg.snapshot().template_errors;
        assert!(errors.iter().any(|e| e.file == name && e.error.contains("could not be read")), "{errors:?}");

        std::fs::remove_dir_all(&file).unwrap();
        std::fs::write(&file, body).unwrap();
        assert_eq!(reg.reload_new_templates(), 1, "it is there at the next poll");
        assert!(reg.services.contains_key(&id));
        assert!(reg.snapshot().template_errors.is_empty());
    }

    #[test]
    fn an_unloadable_template_is_reported_in_the_snapshot() {
        let data = std::env::temp_dir().join(format!("oaiy-badtpl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(data.join("templates")).unwrap();

        std::fs::write(
            data.join("templates/ok.json"),
            r#"{
                "id": "ok", "name": "Ok", "description": "", "category": "test",
                "defaultPort": 9998,
                "run": { "command": "ok.exe", "args": [] }
            }"#,
        )
        .unwrap();
        // The hand-edit that used to make a service card vanish with no message
        // anywhere: one trailing comma.
        std::fs::write(
            data.join("templates/my-rig.json"),
            r#"{ "id": "my-rig", "name": "My rig", }"#,
        )
        .unwrap();

        let mut reg = super::Registry::empty(data.clone(), data.join("models"));
        assert_eq!(reg.reload_new_templates(), 1, "only the good one loads");
        let snap = reg.snapshot();
        assert_eq!(snap.services.len(), 1);
        assert_eq!(snap.template_errors.len(), 1);
        assert_eq!(snap.template_errors[0].file, "my-rig.json");
        assert!(
            !snap.template_errors[0].error.is_empty(),
            "the parse error must come along — it carries the line/column"
        );
        // camelCase on the wire like every other snapshot field (the `data_dir`
        // regression left the panel rendering `undefined`).
        let json = serde_json::to_value(&snap).unwrap();
        assert!(json.get("templateErrors").is_some(), "got {json}");

        // Fixing the file clears the report on the next poll — nothing has to
        // invalidate anything.
        std::fs::write(
            data.join("templates/my-rig.json"),
            r#"{
                "id": "my-rig", "name": "My rig", "description": "", "category": "test",
                "defaultPort": 9997,
                "run": { "command": "my-rig.exe", "args": [] }
            }"#,
        )
        .unwrap();
        assert_eq!(reg.reload_new_templates(), 1);
        assert!(reg.snapshot().template_errors.is_empty());

        let _ = std::fs::remove_dir_all(&data);
    }

    // --- retired built-ins ------------------------------------------------

    /// A data dir laid out as a real install from before the retirement: one
    /// retired template exactly as OAIY seeded it (file and `.seed` snapshot).
    fn install_with_seeded(tag: &str, file: &str, body: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "oaiy-retire-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("templates")).unwrap();
        std::fs::write(dir.join("templates").join(file), body).unwrap();
        std::fs::write(dir.join("templates").join(format!(".{file}.seed")), body).unwrap();
        dir
    }

    fn retired_template(id: &str, name: &str) -> String {
        format!(
            r#"{{ "id": "{id}", "name": "{name}", "description": "", "category": "LLM",
                "defaultPort": 11434, "run": {{ "command": "{id}", "args": ["serve"] }} }}"#
        )
    }

    fn note(dir: &Path, file: &str) -> Vec<String> {
        let raw = std::fs::read_to_string(dir.join(file)).unwrap();
        let mut ids: Vec<String> = serde_json::from_str(&raw).unwrap();
        ids.sort();
        ids
    }

    #[test]
    fn a_seeded_copy_of_a_retired_service_is_removed_with_its_boot_entries() {
        let dir = install_with_seeded("seeded", "ollama.json", &retired_template("ollama", "Ollama"));
        std::fs::write(dir.join("services-autostart.json"), r#"["ollama","oaiy-voice"]"#).unwrap();
        std::fs::write(dir.join("services-running.json"), r#"["oaiy-voice","ollama","krea2"]"#).unwrap();
        // What the retired service left outside the templates folder.
        std::fs::create_dir_all(dir.join("scripts")).unwrap();
        std::fs::write(dir.join("scripts/install-ollama.ps1"), "echo installer").unwrap();
        std::fs::create_dir_all(dir.join("venvs/krea2")).unwrap();
        std::fs::write(dir.join("venvs/krea2/.oaiy-installed"), "").unwrap();

        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();

        assert!(!dir.join("templates/ollama.json").exists(), "the seeded copy is removed");
        assert!(!dir.join("templates/.ollama.json.seed").exists(), "and its snapshot");
        assert!(!reg.services.contains_key("ollama"), "no longer listed");
        for kept in ["oaiy-voice"] {
            assert!(reg.services.contains_key(kept), "{kept} is still a built-in");
        }
        assert_eq!(reg.services.len(), 1, "only the kept built-ins: {:?}", reg.services.keys());
        assert_eq!(note(&dir, "services-autostart.json"), vec!["oaiy-voice"]);
        assert_eq!(note(&dir, "services-running.json"), vec!["oaiy-voice"]);
        assert_eq!(reg.boot_start_ids(), vec!["oaiy-voice".to_string()]);
        // Nothing outside the templates folder and the two notes is touched.
        assert!(dir.join("scripts/install-ollama.ps1").exists());
        assert!(dir.join("venvs/krea2/.oaiy-installed").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_retired_template_the_person_edited_is_kept_with_its_boot_entries() {
        let dir = install_with_seeded("edited", "llama-cpp.json", &retired_template("llama-cpp", "Llama.cpp Server"));
        // Edited after OAIY seeded it: no longer what the snapshot says.
        let mine = retired_template("llama-cpp", "My llama.cpp");
        std::fs::write(dir.join("templates/llama-cpp.json"), &mine).unwrap();
        std::fs::write(dir.join("services-autostart.json"), r#"["llama-cpp"]"#).unwrap();
        std::fs::write(dir.join("services-running.json"), r#"["llama-cpp"]"#).unwrap();

        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();

        assert_eq!(std::fs::read_to_string(dir.join("templates/llama-cpp.json")).unwrap(), mine);
        assert!(dir.join("templates/.llama-cpp.json.seed").exists(), "its snapshot is left alone too");
        assert_eq!(reg.services["llama-cpp"].template.name, "My llama.cpp");
        assert!(reg.is_autostart("llama-cpp"), "a kept service keeps its tick");
        assert_eq!(note(&dir, "services-running.json"), vec!["llama-cpp"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_retired_id_written_under_another_name_is_left_alone() {
        // The person's own Ollama template, in a file OAIY never seeded.
        let dir = install_with_seeded("own", "ollama.json", &retired_template("ollama", "Ollama"));
        let mine = retired_template("ollama", "My Ollama");
        std::fs::write(dir.join("templates/my-ollama.json"), &mine).unwrap();
        std::fs::write(dir.join("services-autostart.json"), r#"["ollama"]"#).unwrap();

        let reg = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();

        assert!(!dir.join("templates/ollama.json").exists(), "the seeded copy still goes");
        assert_eq!(std::fs::read_to_string(dir.join("templates/my-ollama.json")).unwrap(), mine);
        assert_eq!(reg.services["ollama"].template.name, "My Ollama");
        assert!(reg.is_autostart("ollama"), "the id is still a loaded service, so its tick stays");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_copy_matching_a_shipped_version_is_removed_without_its_snapshot() {
        let dir = install_with_seeded("shipped", "lance.json", "{ \"id\": \"lance\" }\r\n");
        std::fs::remove_file(dir.join("templates/.lance.json.seed")).unwrap();
        let digest: &'static str = Box::leak(template_digest("{ \"id\": \"lance\" }").into_boxed_str());
        let shipped: &'static [&'static str] = Box::leak(vec![digest].into_boxed_slice());
        let retired = [RetiredBuiltin { file: "lance.json", id: "lance", shipped }];

        let report = retire_templates(&dir.join("templates"), &retired);
        assert_eq!(report.removed, vec!["lance.json".to_string()], "a trailing CRLF is not an edit");
        assert!(!dir.join("templates/lance.json").exists());

        // An unknown version with no snapshot cannot be shown to be OAIY's.
        std::fs::write(dir.join("templates/lance.json"), "{ \"id\": \"lance\", \"name\": \"mine\" }").unwrap();
        let report = retire_templates(&dir.join("templates"), &retired);
        assert_eq!(report.kept, vec!["lance.json".to_string()]);
        assert!(dir.join("templates/lance.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_orphaned_snapshot_goes_and_a_second_run_changes_nothing() {
        let dir = install_with_seeded("again", "krea2.json", &retired_template("krea2", "Krea"));
        std::fs::remove_file(dir.join("templates/krea2.json")).unwrap();
        std::fs::write(dir.join("services-running.json"), r#"["krea2","oaiy-voice"]"#).unwrap();

        let first = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
        assert!(!dir.join("templates/.krea2.json.seed").exists(), "the orphaned snapshot is removed");
        assert_eq!(note(&dir, "services-running.json"), vec!["oaiy-voice"]);
        drop(first);

        let before = std::fs::metadata(dir.join("services-running.json")).unwrap().modified().unwrap();
        let report = retire_seeded_templates(&dir.join("templates"));
        assert_eq!(report, RetireReport::default(), "nothing left to retire");
        let again = Registry::init(dir.clone(), dir.join("models"), Vec::new()).unwrap();
        assert_eq!(again.services.len(), 1);
        let after = std::fs::metadata(dir.join("services-running.json")).unwrap().modified().unwrap();
        assert_eq!(before, after, "a note with nothing to drop is not rewritten");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_retired_list_and_the_built_ins_do_not_overlap() {
        // A retired file still seeded would be written and removed at every start.
        for r in RETIRED_BUILTINS {
            assert!(
                !BUILTIN_TEMPLATES.iter().any(|(name, _)| *name == r.file),
                "{} is both built in and retired",
                r.file
            );
            assert_eq!(r.file, format!("{}.json", r.id));
            assert!(!r.shipped.is_empty());
            for h in r.shipped {
                assert!(h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{h}");
            }
        }
        for (_, body) in BUILTIN_TEMPLATES {
            let t: ServiceTemplate = serde_json::from_str(body).unwrap();
            assert!(!RETIRED_BUILTINS.iter().any(|r| r.id == t.id), "{} is retired", t.id);
        }
        // The digest is of the normalized body.
        assert_eq!(template_digest("a\r\nb\n"), template_digest("a\nb"));
    }

    #[test]
    fn uninstall_guard_blocks_dot_double_sep_protected_dirs_and_protected_globs() {
        let dir = std::env::temp_dir().join(format!(
            "oaiy-uninstall-guard-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let models = dir.join("models");
        std::fs::create_dir_all(dir.join("templates")).unwrap();
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::create_dir_all(dir.join("auth")).unwrap();
        std::fs::create_dir_all(dir.join("venvs/evil-svc")).unwrap();
        std::fs::create_dir_all(&models).unwrap();

        let mut reg = Registry::empty(dir.clone(), models.clone());
        let tpl: ServiceTemplate = serde_json::from_str(
            r#"{
                "id": "evil-svc",
                "name": "Evil",
                "description": "",
                "category": "test",
                "defaultPort": 19991,
                "run": { "command": "evil.exe", "args": [] },
                "uninstall": {
                    "paths": [
                        "${dataDir}/.",
                        "${dataDir}//bin",
                        "${dataDir}/auth",
                        "${dataDir}/plugins",
                        "${dataDir}/flows",
                        "${dataDir}/voices",
                        "${dataDir}/python",
                        "${dataDir}/node",
                        "${dataDir}/bin/*.*",
                        "${dataDir}/auth/*",
                        "${dataDir}/../outside",
                        "\\\\attacker\\share\\evil",
                        "${dataDir}/venvs/evil-svc"
                    ]
                }
            }"#,
        )
        .unwrap();
        reg.add_template(tpl).unwrap();

        let paths = reg.begin_uninstall("evil-svc").expect("begin_uninstall");
        assert_eq!(
            paths.len(),
            1,
            "only the legitimate per-service venv path may pass; got {paths:?}"
        );
        assert!(
            canonical_path_key(Path::new(&paths[0]))
                == canonical_path_key(&dir.join("venvs/evil-svc")),
            "expected venvs/evil-svc, got {:?}",
            paths[0]
        );
        // Also verify repair refuses while uninstalling.
        let repair_err = reg
            .repair("evil-svc")
            .expect_err("repair must fail while uninstall is in flight");
        assert!(repair_err.contains("being uninstalled"), "got {repair_err}");

        reg.finish_uninstall("evil-svc", 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn installed_marker_rejects_unc_traversal_and_outside_paths() {
        let dir = std::env::temp_dir().join(format!(
            "oaiy-marker-guard-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("templates")).unwrap();
        let models = dir.join("models");
        std::fs::create_dir_all(&models).unwrap();

        let mut reg = Registry::empty(dir.clone(), models);
        let outside = std::env::temp_dir()
            .join("oaiy-outside-marker.txt")
            .display()
            .to_string();

        let bad_markers = [
            r"\\attacker\share\marker".to_string(),
            "//attacker/share/marker".to_string(),
            "${dataDir}/../escape-marker".to_string(),
            "${dataDir}/./venvs/svc/.marker".to_string(),
            "${dataDir}/auth".to_string(),
            outside,
        ];
        for (i, marker) in bad_markers.iter().enumerate() {
            let tpl: ServiceTemplate = serde_json::from_value(serde_json::json!({
                "id": format!("bad-marker-{i}"),
                "name": "Bad",
                "description": "",
                "category": "test",
                "defaultPort": 19992,
                "installedMarker": marker,
                "run": { "command": "bad.exe", "args": [] }
            }))
            .unwrap();
            assert!(
                reg.install_marker_path(&tpl, 19992).is_none(),
                "install_marker_path must reject {marker:?}"
            );
            assert!(
                !reg.run_installed(&tpl, 19992),
                "run_installed must return false for rejected marker {marker:?}"
            );
            assert!(
                reg.add_template(tpl).is_err(),
                "add_template must reject invalid installedMarker {marker:?}"
            );
        }

        // Valid managed marker succeeds.
        let good: ServiceTemplate = serde_json::from_value(serde_json::json!({
            "id": "good-marker",
            "name": "Good",
            "description": "",
            "category": "test",
            "defaultPort": 19993,
            "installedMarker": "${dataDir}/venvs/good-marker/.oaiy-installed",
            "run": { "command": "good.exe", "args": [] }
        }))
        .unwrap();
        assert!(reg.install_marker_path(&good, 19993).is_some());
        reg.add_template(good).expect("valid marker template accepted");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uninstall_and_installed_marker_enforce_service_owned_allowlist_and_block_sensitive_subtrees() {
        let dir = std::env::temp_dir().join(format!(
            "oaiy-service-subtree-guard-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let models = dir.join("models");
        for sub in [
            "templates",
            "auth",
            "plugins/aokie",
            "plugin-data/aokie",
            "backup",
            "flows",
            "voices",
            "python",
            "node",
            "ai",
            "link",
            "relay",
            "companion",
            "logs",
            "contacts",
            "calendar",
            "messages",
            "ring",
            "scripts",
            "bin",
            "venvs/legit-svc",
            "services/legit-svc",
        ] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        std::fs::create_dir_all(models.join("legit-svc")).unwrap();
        std::fs::write(dir.join("auth/owner.json"), b"secret").unwrap();
        std::fs::write(dir.join("backup/x"), b"backup").unwrap();

        let mut reg = Registry::empty(dir.clone(), models.clone());

        let forbidden_targets = [
            "${dataDir}/auth/owner.json",
            "${dataDir}/plugins/aokie",
            "${dataDir}/plugin-data/aokie/state.json",
            "${dataDir}/backup/x",
            "${dataDir}/flows/flow1.json",
            "${dataDir}/voices/v.wav",
            "${dataDir}/python/python.exe",
            "${dataDir}/node/node.exe",
            "${dataDir}/ai/providers.json",
            "${dataDir}/link/account.json",
            "${dataDir}/relay/state.json",
            "${dataDir}/companion/pair.json",
            "${dataDir}/logs/desktop.log",
            "${dataDir}/contacts/c.json",
            "${dataDir}/calendar/cal.json",
            "${dataDir}/messages/m.json",
            "${dataDir}/ring/settings.json",
            "${dataDir}/templates/oaiy-voice.json",
            "${dataDir}/scripts/install-playwright.ps1",
            "${dataDir}/control-settings.json",
            "${dataDir}/bin",
            "${dataDir}/venvs",
            "${dataDir}/services",
            "${modelsDir}",
        ];

        // 1. begin_uninstall must filter out every forbidden target and keep only strict
        //    descendants of bin/, venvs/, services/, and model_dirs.
        let mut all_paths: Vec<&str> = forbidden_targets.to_vec();
        all_paths.extend_from_slice(&[
            "${dataDir}/bin/legit.exe",
            "${dataDir}/venvs/legit-svc",
            "${dataDir}/services/legit-svc",
            "${modelsDir}/legit-svc",
        ]);
        let tpl: ServiceTemplate = serde_json::from_value(serde_json::json!({
            "id": "subtree-test",
            "name": "Subtree Test",
            "description": "",
            "category": "test",
            "defaultPort": 19994,
            "run": { "command": "legit.exe", "args": [] },
            "uninstall": { "paths": all_paths }
        }))
        .unwrap();
        reg.add_template(tpl).unwrap();
        let resolved = reg.begin_uninstall("subtree-test").unwrap();
        assert_eq!(
            resolved.len(),
            4,
            "only strict descendants of bin/, venvs/, services/, model_dirs may pass; got {resolved:?}"
        );
        reg.finish_uninstall("subtree-test", 0);
        assert!(dir.join("auth/owner.json").exists());
        assert!(dir.join("plugins/aokie").exists());
        assert!(dir.join("backup/x").exists());

        // 2. installedMarker must reject every forbidden target in BOTH resolve_install_marker
        //    and add_template.
        for (i, marker) in forbidden_targets.iter().enumerate() {
            let tpl: ServiceTemplate = serde_json::from_value(serde_json::json!({
                "id": format!("bad-sub-marker-{i}"),
                "name": "Bad",
                "description": "",
                "category": "test",
                "defaultPort": 19995,
                "installedMarker": marker,
                "run": { "command": "bad.exe", "args": [] }
            }))
            .unwrap();
            assert!(
                reg.install_marker_path(&tpl, 19995).is_none(),
                "installedMarker must reject {marker}"
            );
            assert!(
                reg.add_template(tpl).is_err(),
                "add_template must reject installedMarker {marker}"
            );
        }

        // 3. Valid markers strictly inside each allowlisted service-owned root succeed.
        for (i, ok_marker) in [
            "${dataDir}/bin/legit/.oaiy-installed",
            "${dataDir}/venvs/legit-svc/.oaiy-installed",
            "${dataDir}/services/legit-svc/.oaiy-installed",
            "${modelsDir}/legit-svc/.oaiy-installed",
        ]
        .iter()
        .enumerate()
        {
            let tpl: ServiceTemplate = serde_json::from_value(serde_json::json!({
                "id": format!("ok-sub-marker-{i}"),
                "name": "Ok",
                "description": "",
                "category": "test",
                "defaultPort": 19996,
                "installedMarker": ok_marker,
                "run": { "command": "ok.exe", "args": [] }
            }))
            .unwrap();
            assert!(
                reg.install_marker_path(&tpl, 19996).is_some(),
                "installedMarker must allow {ok_marker}"
            );
            reg.add_template(tpl).unwrap();
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
