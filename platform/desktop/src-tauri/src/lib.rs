//! OAIY Desktop — entry point.
//!
//! Phase 1: bring up the Tauri shell + a tray icon + a localhost HTTP API
//! that oaiy-web can discover.
//! Phase 2: load the service registry, manage child processes, expose
//! /api/services/* and stop everything cleanly on exit.

pub mod origin;
/// Explicit, independent local plugin qualification launches.
pub mod isolated;
pub mod isolated_policy;
#[cfg(feature = "gui")]
mod isolated_acl;
#[cfg(feature = "gui")]
mod isolated_webview;
/// Writing a secret to disk owner-only from its first byte (every store of a key or token uses it).
pub mod secret_file;
pub mod link;
/// The owner-run relay's side of the desktop: its files so far (see `relay::link_store`).
pub mod relay;
/// Reading the crate's sources in a test without reading its test code (the guards that scan them use it).
#[cfg(test)]
mod source_scan;
#[cfg(test)]
mod test_turns;
#[cfg(test)]
pub(crate) mod test_dirs;
pub mod ai;
pub mod http;
pub mod services;
pub mod bridge;
pub mod plugins;
pub mod voice;
/// Putting a caller through to the owner: who is rung, and when (the ring policy).
pub mod ring;
/// What callers leave for the owner when the receptionist cannot put them through.
pub mod messages;
pub mod calendar;
pub mod modules;
pub mod agent_tasks;
/// The Agent's way to the web: pages read, searches, and a browser of its own.
pub mod web;
/// Apps that ask several AI models for decisions, within the models and the money their owner approved.
pub mod orchestrate;
/// Backing up OAIY's data to one encrypted file, restoring it, and undoing a restore.
pub mod backup;
/// The setup wizard's record (`<data>/setup.json`) and routes.
pub mod setup;
/// The Agent's control API: the MCP server it configures OAIY with (`/api/mcp`).
pub mod control;
/// Newer releases: found in the release feed, checked, and (in the desktop) installed when the owner says so.
pub mod update;
/// The access model: the route table (which scope each route takes), credentials, scopes, presets.
pub mod auth;
/// Where each system's package keeps the files the installer carries (the CLI, a Node runtime).
pub mod installed;
/// OAIY Network: other OAIY computers' GPUs and models, paired on the LAN (docs/NETWORK.md).
pub mod network;

/// Port the localhost API binds to. Fixed so oaiy-web's detection probe has a
/// stable target. Shared by both binaries (the GUI and the headless server).
pub const DESKTOP_PORT: u16 = 17972;

static API_PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(DESKTOP_PORT);

/// The port this process's API listens on: `DESKTOP_PORT` unless the desktop's `serverPort` or the headless
/// server's `OAIY_SERVER_PORT` chose another. What a child it spawns, or a page it serves, is told to call back on.
pub fn api_port() -> u16 {
    API_PORT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set once the port is chosen, before anything is spawned or served.
pub fn set_api_port(port: u16) {
    API_PORT.store(port, std::sync::atomic::Ordering::Relaxed);
}

/// What the dashboard's window is told before its page runs, when the API is not on `DESKTOP_PORT`: the port, which
/// the page has no other way to know (`src/nativeLaunch.ts`). None on the default port, which the page assumes.
/// Without it a desktop with a `serverPort` of its own ran, and its dashboard said that OAIY was not answering.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
fn dashboard_launch_script(port: u16) -> Option<String> {
    (port != DESKTOP_PORT).then(|| launch_context_script(false, port))
}

/// The launch context itself: a port and whether the launch is an isolated one, frozen, and no address or credential.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub(crate) fn launch_context_script(isolated: bool, port: u16) -> String {
    format!(
        "Object.defineProperty(window, '__OAIY_DESKTOP_LAUNCH__', {{value: Object.freeze({{version: 1, isolated: {isolated}, apiPort: {port}}}), writable: false, configurable: false, enumerable: false}});"
    )
}

/// The bearer this process shares with the child processes it spawns.
///
/// Privileged routes — `/api/ai/*` among them — fail closed on a missing
/// `Origin`, because any non-browser caller can forge one. That is right for
/// strangers and wrong for our own children: the CLI running a flow is spawned
/// BY this process and is exactly as trusted as it is, but it has no browser
/// origin at all, so every llm_chat node in a relayed flow came back
/// `403 origin not allowed` and took the flow down with it.
///
/// Generated per process and never written down: not persisted, not in the
/// paired-apps list, gone when this process exits. A leaked one buys an
/// attacker nothing after a restart, and it can only be presented over
/// loopback in the first place.
pub fn internal_token() -> &'static str {
    static TOKEN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TOKEN.get_or_init(|| {
        let mut bytes = [0u8; 32];
        match getrandom::getrandom(&mut bytes) {
            Ok(()) => bytes.iter().map(|b| format!("{b:02x}")).collect(),
            // No OS randomness means no guessable token either: an empty one is
            // never accepted (the guard rejects empty), so this degrades to the
            // old behaviour rather than to a predictable credential.
            Err(_) => String::new(),
        }
    })
}

/// File logging for the GUI build.
///
/// The headless binary installs a stderr logger. The GUI installed NONE, so all
/// 37 `log::` call sites in this crate wrote to nowhere in the packaged app —
/// including "HTTP server exited", "registry init failed", and every plugin
/// autostart failure. That is not a cosmetic gap: a startup hang in this app was
/// diagnosable only by rebuilding it with `eprintln!`s, which is not something a
/// user can do. A desktop app that cannot say what went wrong has to be debugged
/// by whoever compiled it.
///
/// Deliberately small: no rotation library, no async appender. The write rate is
/// a few lines per minute and the file is capped and rolled once, which is all
/// that is needed to answer "what happened just before it broke".
mod applog {
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::sync::Mutex;

    /// Roll at 2 MiB, keeping one previous file. Enough to cover several
    /// sessions; small enough that a user can open it and a support request can
    /// carry it.
    const MAX_BYTES: u64 = 2 * 1024 * 1024;
    /// Records held before the data directory is known. The interesting failures
    /// happen during startup, so dropping those would defeat the purpose — but
    /// this is bounded, because a logger that can exhaust memory is worse than
    /// no logger.
    const PREBUFFER_LINES: usize = 512;

    #[derive(Default)]
    struct Sink {
        path: Option<PathBuf>,
        pending: Vec<String>,
    }

    pub struct FileLogger {
        sink: Mutex<Sink>,
    }

    pub static LOGGER: FileLogger = FileLogger { sink: Mutex::new(Sink { path: None, pending: Vec::new() }) };

    impl FileLogger {
        /// Point the logger at `<data_dir>/logs/oaiy-desktop.log` and flush
        /// whatever was buffered before the path was known.
        pub fn attach(&self, data_dir: &std::path::Path) {
            let dir = data_dir.join("logs");
            if std::fs::create_dir_all(&dir).is_err() {
                return;
            }
            let path = dir.join("oaiy-desktop.log");
            let Ok(mut sink) = self.sink.lock() else { return };
            let pending = std::mem::take(&mut sink.pending);
            sink.path = Some(path.clone());
            drop(sink);
            for line in pending {
                self.append(&path, &line);
            }
        }

        /// Where the log lives, for the UI to show and open.
        pub fn path(&self) -> Option<PathBuf> {
            self.sink.lock().ok().and_then(|s| s.path.clone())
        }

        fn append(&self, path: &std::path::Path, line: &str) {
            // Roll before writing so the cap is a real ceiling rather than a
            // threshold the last write is allowed to blow past.
            if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) >= MAX_BYTES {
                let _ = std::fs::rename(path, path.with_extension("log.1"));
            }
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(f, "{line}");
            }
        }
    }

    impl log::Log for FileLogger {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }

        fn log(&self, record: &log::Record) {
            let line = format!(
                "{} [{}] {}: {}",
                chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
                record.level(),
                record.target(),
                record.args()
            );
            let path = {
                let Ok(mut sink) = self.sink.lock() else { return };
                match sink.path.clone() {
                    Some(p) => Some(p),
                    None => {
                        // Not attached yet: hold it, bounded. Keeping the OLDEST
                        // is right — the first failure explains the rest.
                        if sink.pending.len() < PREBUFFER_LINES {
                            sink.pending.push(line.clone());
                        }
                        None
                    }
                }
            };
            if let Some(p) = path {
                self.append(&p, &line);
            }
        }

        fn flush(&self) {}
    }
}

/// Keep a spawned console program from flashing a window.
///
/// The release GUI is built with `windows_subsystem = "windows"`, so the process
/// has no console of its own — and Windows gives a console-subsystem child a
/// brand new visible one unless told otherwise. Every probe this app runs
/// (`nvidia-smi`, `where`, `node -v`) is such a program, and some of them ran
/// per UI poll, so black windows flickered across the user's desktop while they
/// worked. Reported as "it was spawning multiple terminal windows".
///
/// The service runner, plugin host, python installer and CLI worker already do
/// this; these probes were simply missed.
#[cfg(windows)]
fn hide_console(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt as _;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_console(_cmd: &mut std::process::Command) {}

/// `cmd.pipe_hidden()` — chainable [`hide_console`], so a probe's spawn stays a
/// single expression instead of needing a `let mut` dance around a cfg block.
pub trait HiddenCommand {
    fn pipe_hidden(&mut self) -> &mut Self;
}

impl HiddenCommand for std::process::Command {
    fn pipe_hidden(&mut self) -> &mut Self {
        hide_console(self);
        self
    }
}

pub mod companion;

// Everything below `open_path` is the GUI companion (Tauri), gated behind the
// default `gui` feature: `cargo build --bin oaiy-server --no-default-features`
// builds the headless server WITHOUT tauri/webkit2gtk. `http` + `services`
// above are tauri-free and shared by both binaries.
#[cfg(feature = "gui")]
mod embed;
#[cfg(feature = "engines")]
pub mod engines;
#[cfg(feature = "web")]
mod pages;
#[cfg(feature = "engines")]
mod egpu;
#[cfg(feature = "engines")]
mod plugin_engines;
#[cfg(feature = "gui")]
mod migrate;
#[cfg(feature = "gui")]
mod notify;
#[cfg(feature = "gui")]
mod tray;
#[cfg(feature = "gui")]
pub use gui::run;

#[cfg(feature = "gui")]
mod gui {
use super::DESKTOP_PORT;
use crate::HiddenCommand as _;
use crate::{http, migrate, tray};
use crate::http::DesktopConfig;
use crate::migrate::{MigratePlan, MigrationHandle, MigrationProgress};
use crate::services::catalog::CatalogHandle;
use crate::services::downloads::{Downloads, DownloadsHandle};
use crate::services::python::{Python, PythonHandle};
use crate::services::registry::{Registry, RegistryHandle};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tauri::{Manager, RunEvent, WindowEvent};

/// Resolve a Windows system binary to its absolute `%SystemRoot%` path, so a planted exe of the
/// same name on the process CWD or an early PATH entry can't be launched instead (mirrors
/// services::registry::system32_exe). Falls back to the bare name when SystemRoot is unset or the
/// absolute path is missing (e.g. nvidia-smi on a non-standard NVIDIA install). On non-Windows the
/// bare name is returned for the standard PATH lookup.
fn resolved_system_exe(subdir: &str, rel_win: &str, bare: &str) -> String {
    #[cfg(windows)]
    {
        if let Some(root) = std::env::var_os("SystemRoot") {
            let mut p = PathBuf::from(&root);
            if !subdir.is_empty() {
                p.push(subdir);
            }
            p.push(rel_win);
            if p.exists() {
                return p.display().to_string();
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (subdir, rel_win);
    }
    bare.to_string()
}

/// Tauri command: open a folder in the OS file manager. Surfaced to the
/// React UI via `window.__TAURI_INTERNALS__.invoke('open_path', ...)` and
/// wired to every path the dashboard shows (data dir, models dir, venv
/// dirs, individual model file parents). On Windows this is `explorer
/// /select,<path>` to highlight the file when given a file path, or just
/// `explorer <dir>` for a directory.
#[tauri::command]
fn open_path(webview: tauri::Webview, path: String) -> Result<(), String> {
    dashboard_only(&webview)?;
    let p = std::path::PathBuf::from(&path);
    if !p.exists() {
        return Err(format!("path not found: {path}"));
    }

    #[cfg(target_os = "windows")]
    {
        // explorer.exe lives in the Windows dir (not System32); resolve it absolutely so a
        // planted explorer.exe on the CWD/PATH can't be launched instead.
        let explorer = resolved_system_exe("", "explorer.exe", "explorer");
        let result = if p.is_file() {
            // `/select,` and the path MUST be a single argv token, otherwise
            // Explorer treats them as two arguments and never highlights the
            // file. std quotes paths containing spaces, which Explorer accepts.
            std::process::Command::new(&explorer)
                .arg(format!("/select,{path}"))
                .spawn()
        } else {
            std::process::Command::new(&explorer).arg(&path).spawn()
        };
        result.map_err(|e| format!("explorer spawn failed: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        // (a folder that is a bundle, an app above all, is shown in Finder too: `open` on it would launch it)
        const BUNDLES: [&str; 8] = ["app", "bundle", "framework", "plugin", "appex", "xpc", "pkg", "mpkg"];
        let bundle = p.extension().and_then(|e| e.to_str()).is_some_and(|e| BUNDLES.iter().any(|b| b.eq_ignore_ascii_case(e)));
        let arg = if p.is_file() || bundle {
            vec!["-R".to_string(), path.clone()]
        } else {
            vec![path.clone()]
        };
        std::process::Command::new("open")
            .args(&arg)
            .spawn()
            .map_err(|e| format!("open spawn failed: {e}"))?;
    }
    #[cfg(target_os = "linux")]
    {
        let target = if p.is_file() {
            p.parent().unwrap_or(&p).display().to_string()
        } else {
            path.clone()
        };
        oaiy_host_env::command("xdg-open")
            .arg(target)
            .spawn()
            .map_err(|e| format!("xdg-open spawn failed: {e}"))?;
    }
    Ok(())
}

/// Validate and normalize an external `http(s)` URL before passing it to the OS
/// browser launcher. Allows `&` in query strings (required by multi-param OAuth
/// authorization URLs), while rejecting non-http(s) schemes, missing hosts,
/// quotes, whitespace, NUL, and ASCII control characters.
pub(super) fn validate_external_url(raw: &str) -> Result<String, String> {
    if raw.is_empty()
        || raw
            .chars()
            .any(|c| c.is_ascii_control() || c.is_whitespace() || c == '"')
    {
        return Err("URL contains disallowed characters".into());
    }
    let rest = raw
        .strip_prefix("https://")
        .or_else(|| raw.strip_prefix("http://"))
        .ok_or_else(|| "only http(s) URLs are allowed".to_string())?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err("URL must include a host".into());
    }
    let parsed = reqwest::Url::parse(raw).map_err(|_| "invalid URL".to_string())?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err("only http(s) URLs are allowed".into());
    }
    if parsed.host_str().is_none_or(|h| h.is_empty()) {
        return Err("URL must include a host".into());
    }
    let normalized = parsed.as_str();
    if normalized
        .chars()
        .any(|c| c.is_ascii_control() || c.is_whitespace() || c == '"')
    {
        return Err("URL contains disallowed characters".into());
    }
    Ok(normalized.to_string())
}

/// Open an external URL (e.g. https://oaiy.com) in the system default browser.
/// Unlike `open_path`, this does NOT existence-check — it hands the URL to the
/// OS handler. Guarded to http/https so the UI can't ask us to launch arbitrary
/// schemes. Invoked from the header's oaiy.com link and OAuth flows.
#[tauri::command]
fn open_url(webview: tauri::Webview, url: String) -> Result<(), String> {
    dashboard_only(&webview)?;
    let url = validate_external_url(&url)?;
    #[cfg(target_os = "windows")]
    std::process::Command::new(resolved_system_exe("System32", "rundll32.exe", "rundll32"))
        .args(["url.dll,FileProtocolHandler", &url])
        .spawn()
        .map_err(|e| format!("open url failed: {e}"))?;
    #[cfg(target_os = "macos")]
    std::process::Command::new("open")
        .arg(&url)
        .spawn()
        .map_err(|e| format!("open url failed: {e}"))?;
    #[cfg(target_os = "linux")]
    oaiy_host_env::command("xdg-open")
        .arg(&url)
        .spawn()
        .map_err(|e| format!("open url failed: {e}"))?;
    Ok(())
}

// DESKTOP_PORT is declared at the crate root (above mod gui) so the headless
// oaiy-server shares it; here it's in scope via `use super::DESKTOP_PORT`.

/// The OS-default data dir (`%APPDATA%/<id>/` on Windows, etc.). This is
/// where everything lives unless the user has chosen a custom folder.
fn default_data_dir(app: &tauri::AppHandle) -> PathBuf {
    if let Some(launch) = crate::isolated::current() { return launch.data.clone(); }
    app.path()
        .app_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("OAIY"))
}

/// Path to the tiny bootstrap pointer file that records the user's chosen
/// data dir. It MUST live at a fixed OS location (the config dir), never
/// inside the data dir itself — otherwise we couldn't find it after the
/// user relocates their data folder.
fn config_pointer_path(app: &tauri::AppHandle) -> Option<PathBuf> {
    if let Some(launch) = crate::isolated::current() { return Some(launch.config.join(CONFIG_POINTER_NAME)); }
    app.path()
        .app_config_dir()
        .ok()
        .map(|d| d.join(CONFIG_POINTER_NAME))
}

/// The port the API of an ordinary launch listens on: the person's `serverPort`, or the default where it is not one.
fn configured_port(app: &tauri::AppHandle) -> u16 {
    read_config_str(app, "serverPort").and_then(|s| s.trim().parse::<u16>().ok()).filter(|p| *p != 0).unwrap_or(DESKTOP_PORT)
}

/// Bootstrap pointer filename.
const CONFIG_POINTER_NAME: &str = "desktop-config.json";

/// Process-wide lock serializing read-modify-write cycles on the pointer
/// file. Every mutating writer (`write_config_str`, `write_extra_model_dirs`,
/// `write_hf_token`) takes this guard BEFORE reading, so concurrent mutations
/// can't read a stale object and clobber each other's keys.
fn pointer_lock() -> &'static Mutex<()> {
    static POINTER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    POINTER_LOCK.get_or_init(|| Mutex::new(()))
}

/// Atomically replace `path`'s contents: write to a sibling `<path>.tmp` then
/// rename over the target (rename is atomic within a dir). Cleans up the temp
/// file on any error so we never leave a partial `.tmp` behind.
fn atomic_write(path: &Path, contents: &str) -> Result<(), String> {
    let tmp = {
        let mut t = path.as_os_str().to_owned();
        t.push(".tmp");
        PathBuf::from(t)
    };
    if let Err(e) = std::fs::write(&tmp, contents) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write pointer: {e}"));
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write pointer: {e}"));
    }
    Ok(())
}

/// Read the whole pointer object (BOM-tolerant), or an empty map. The file
/// holds several keys now (`dataDir`, `modelsDir`), so every read/write goes
/// through this to avoid one key clobbering another.
fn read_config_obj(app: &tauri::AppHandle) -> serde_json::Map<String, serde_json::Value> {
    match config_pointer_path(app).map(|p| crate::secret_file::read_text(&p)) {
        Some(crate::secret_file::Text::Text(s)) => config_obj_of(&s).unwrap_or_default(),
        _ => serde_json::Map::new(),
    }
}

/// The pointer file's object, from its text (`None` when it is not a JSON object).
fn config_obj_of(text: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    serde_json::from_str::<serde_json::Value>(text).ok().and_then(|v| v.as_object().cloned())
}

/// The pointer object a change is made to. A file that cannot be read now (another program holds it, its permissions
/// say no) may be perfectly good: nothing is written over it. One that was read but is not a JSON object (a typo, a
/// file an editor saved in another encoding) is put aside as `desktop-config.json.corrupt` first, so the keys in it
/// (`dataDir`, `serverPort`, `accessMode`) are kept somewhere rather than replaced by the one key being changed.
pub(crate) fn config_obj_for_change(p: &Path) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    use crate::secret_file::Text;
    let bad = match crate::secret_file::read_text(p) {
        Text::Missing => return Ok(serde_json::Map::new()),
        Text::Text(s) => match config_obj_of(&s) {
            Some(obj) => return Ok(obj),
            None => "it is not a JSON object".to_string(),
        },
        Text::Undecodable(why) => why,
        Text::Unreadable(e) => return Err(format!("{} could not be read ({e}): nothing was changed", p.display())),
    };
    match crate::secret_file::keep_aside(p) {
        Ok(aside) => {
            log::warn!("{} could not be used ({bad}): kept as {} and started again", p.display(), aside.display());
            Ok(serde_json::Map::new())
        }
        Err(e) => Err(format!("{} could not be used ({bad}) or put aside ({e}): nothing was changed", p.display())),
    }
}

/// Read one non-empty string key from the pointer object, if present.
fn read_config_str(app: &tauri::AppHandle, key: &str) -> Option<String> {
    read_config_obj(app)
        .get(key)
        .and_then(|x| x.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
}

/// Set (Some) or clear (None) one key, PRESERVING the other keys. Deletes
/// the file only when clearing the last key leaves it empty.
fn write_config_str(app: &tauri::AppHandle, key: &str, val: Option<&str>) -> Result<(), String> {
    let _guard = pointer_lock().lock().unwrap_or_else(|e| e.into_inner());
    let p = config_pointer_path(app).ok_or("cannot resolve config dir")?;
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir config dir: {e}"))?;
    }
    let mut obj = config_obj_for_change(&p)?;
    match val {
        Some(v) if !v.trim().is_empty() => {
            obj.insert(key.to_string(), serde_json::Value::String(v.to_string()));
        }
        _ => {
            obj.remove(key);
        }
    }
    if obj.is_empty() {
        let _ = std::fs::remove_file(&p);
        return Ok(());
    }
    let body = serde_json::Value::Object(obj);
    let pretty = serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string());
    atomic_write(&p, &pretty)
}

/// This install's device id, kept in the pointer file (`deviceId`, beside the data folder's own path, so a backup restored
/// on another computer does not bring it along). Made once: an install already in use keeps the id it has always had
/// ([`crate::stable_device_id`], from its data folder's path); a new one gets a random id, since two computers with the
/// same user name and the default folder would otherwise get the same one.
fn kept_device_id(app: &tauri::AppHandle, data_dir: &Path) -> String {
    let valid = |id: &str| id.strip_prefix("dev_").is_some_and(|hex| hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit()));
    if let Some(id) = read_config_str(app, "deviceId").filter(|id| valid(id)) {
        return id;
    }
    let in_use = data_dir.join("bridge").join("ledger.jsonl").exists();
    let id = if in_use {
        crate::stable_device_id(data_dir)
    } else {
        format!("dev_{}", &uuid::Uuid::new_v4().simple().to_string()[..16])
    };
    if let Err(e) = write_config_str(app, "deviceId", Some(&id)) {
        log::warn!("the device id could not be kept ({e}): it is made again next time");
    }
    id
}

/// The user's chosen data dir from the pointer file, if any (else OS default).
fn read_data_dir_override(app: &tauri::AppHandle) -> Option<String> {
    if crate::isolated::active() { return None; }
    read_config_str(app, "dataDir")
}

/// Write (Some) or clear (None) the data-dir override, keeping other keys.
fn write_data_dir_override(app: &tauri::AppHandle, dir: Option<&str>) -> Result<(), String> {
    write_config_str(app, "dataDir", dir)
}

/// The user's chosen models dir, if set. When unset, models live under
/// `<dataDir>/models` (the default). Kept separate from the data dir so a
/// user can park a big model library on another drive without relocating
/// venvs/templates (which can't move — absolute paths baked into venvs).
fn read_models_dir_override(app: &tauri::AppHandle) -> Option<String> {
    if let Some(launch) = crate::isolated::current() { return Some(launch.models.display().to_string()); }
    read_config_str(app, "modelsDir")
}

fn write_models_dir_override(app: &tauri::AppHandle, dir: Option<&str>) -> Result<(), String> {
    write_config_str(app, "modelsDir", dir)
}

// (The `llamaModel` / `llamaMmproj` / `ollamaModel` keys an older build wrote
// here, for the retired llama.cpp and Ollama services' model pickers, are left
// on disk and never read.)

/// Per-service GPU pins (serviceId → GPU index) the user set in the GPU picker, stored as a
/// JSON object under `serviceGpus`. Applied as CUDA_VISIBLE_DEVICES at start() so heavy
/// services don't all default to GPU 0 and exhaust its VRAM.
fn read_service_gpus(app: &tauri::AppHandle) -> std::collections::HashMap<String, u32> {
    read_config_str(app, "serviceGpus")
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn write_service_gpus(
    app: &tauri::AppHandle,
    map: &std::collections::HashMap<String, u32>,
) -> Result<(), String> {
    if map.is_empty() {
        return write_config_str(app, "serviceGpus", None);
    }
    let s = serde_json::to_string(map).map_err(|e| format!("serialize serviceGpus: {e}"))?;
    write_config_str(app, "serviceGpus", Some(&s))
}

/// Additional model search roots beyond the primary models dir, stored as a
/// JSON array under `extraModelDirs`. These are read-only weight folders the
/// user registers in Settings (e.g. `E:\ckpts`) so a service can scan several
/// drives via `${modelDirs}` / `OAIY_MODEL_DIRS`. Empty when none configured.
fn read_extra_model_dirs(app: &tauri::AppHandle) -> Vec<String> {
    if crate::isolated::active() { return Vec::new(); }
    read_config_obj(app)
        .get("extraModelDirs")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str())
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Persist the additional model roots, PRESERVING other config keys. An empty
/// list removes the key (and the file if it was the last key).
fn write_extra_model_dirs(app: &tauri::AppHandle, dirs: &[String]) -> Result<(), String> {
    let _guard = pointer_lock().lock().unwrap_or_else(|e| e.into_inner());
    let p = config_pointer_path(app).ok_or("cannot resolve config dir")?;
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir config dir: {e}"))?;
    }
    let mut obj = config_obj_for_change(&p)?;
    if dirs.is_empty() {
        obj.remove("extraModelDirs");
    } else {
        obj.insert(
            "extraModelDirs".to_string(),
            serde_json::Value::Array(
                dirs.iter()
                    .map(|s| serde_json::Value::String(s.clone()))
                    .collect(),
            ),
        );
    }
    if obj.is_empty() {
        let _ = std::fs::remove_file(&p);
        return Ok(());
    }
    let body = serde_json::Value::Object(obj);
    let pretty = serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string());
    atomic_write(&p, &pretty)
}

/// Case-insensitive-on-Windows path key for de-duping model dirs (trailing
/// separators ignored). Mirrors `combine_model_dirs` in registry.rs.
fn model_dir_key(s: &str) -> String {
    let s = s.trim().trim_end_matches(['/', '\\']).to_string();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// Path to the HuggingFace token file. Lives in the FIXED config dir (not
/// the data dir) so it survives a data-folder move, alongside the data-dir
/// pointer. Plaintext, matching the HF CLI's own `~/.cache/huggingface/token`
/// convention for a local single-user tool.
fn hf_token_path(app: &tauri::AppHandle) -> Option<PathBuf> {
    if let Some(launch) = crate::isolated::current() { return Some(launch.config.join("hf-token")); }
    app.path().app_config_dir().ok().map(|d| d.join("hf-token"))
}

/// Read the saved HuggingFace token, if any (trimmed; BOM-tolerant for
/// hand edits). None when unset/empty.
fn read_hf_token(app: &tauri::AppHandle) -> Option<String> {
    let p = hf_token_path(app)?;
    let s = std::fs::read_to_string(p).ok()?;
    let s = s.strip_prefix('\u{feff}').unwrap_or(&s).trim();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Persist (Some) or clear (None/empty) the HuggingFace token.
fn write_hf_token(app: &tauri::AppHandle, token: Option<&str>) -> Result<(), String> {
    let _guard = pointer_lock().lock().unwrap_or_else(|e| e.into_inner());
    let p = hf_token_path(app).ok_or("cannot resolve config dir")?;
    match token {
        Some(t) if !t.trim().is_empty() => {
            // A credential: written owner-only from its first byte, and the
            // config folder is made owner-only too when this is what makes it.
            crate::secret_file::write(&p, t.trim()).map_err(|e| format!("write hf token: {e}"))?;
        }
        _ => {
            let _ = std::fs::remove_file(&p);
        }
    }
    Ok(())
}

/// Resolve the active per-user data directory. Honours a user-chosen
/// folder from the pointer file (falling back to the OS default if that
/// folder can't be created), so models/venvs/services live wherever the
/// user wants them — somewhere easy to browse, not buried in AppData.
fn resolve_data_dir(app: &tauri::AppHandle) -> PathBuf {
    if let Some(launch) = crate::isolated::current() { return launch.data.clone(); }
    if let Some(custom) = read_data_dir_override(app) {
        let p = PathBuf::from(&custom);
        if std::fs::create_dir_all(&p).is_ok() {
            return p;
        }
        log::warn!(
            "configured data dir {custom} is unusable; falling back to the default"
        );
    }
    default_data_dir(app)
}

/// Resolve the active models directory: the user's `modelsDir` override
/// (when set + creatable) else `<dataDir>/models`. This is where downloads
/// land and where the install scripts' `OAIY_MODELS_DIR` points.
fn resolve_models_dir(app: &tauri::AppHandle, data_dir: &std::path::Path) -> PathBuf {
    if let Some(launch) = crate::isolated::current() { return launch.models.clone(); }
    if let Some(custom) = read_models_dir_override(app) {
        let p = PathBuf::from(&custom);
        if std::fs::create_dir_all(&p).is_ok() {
            return p;
        }
        log::warn!("configured models dir {custom} is unusable; falling back to <dataDir>/models");
    }
    data_dir.join("models")
}

// `DesktopConfig` lives in `http.rs`; it's imported at the top of `mod gui`.
// The GUI builds it from AppHandle paths via `config_snapshot` +
// `TauriConfigProvider` below.

/// Build the config snapshot from AppHandle paths. Used by the Tauri command +
/// the GUI's `ConfigProvider`.
pub(crate) fn config_snapshot(app: &tauri::AppHandle, registry: &RegistryHandle) -> DesktopConfig {
    // One lock: pull both the active data dir and the active models dir.
    let (active_dir, models_active_dir) = registry
        .lock()
        .ok()
        .map(|r| {
            (
                r.data_dir().display().to_string(),
                r.models_dir().display().to_string(),
            )
        })
        .unwrap_or_default();
    let default_dir = default_data_dir(app).display().to_string();
    let configured_dir = read_data_dir_override(app);
    let effective = configured_dir.clone().unwrap_or_else(|| default_dir.clone());
    // Normalise trailing separators for the comparison so e.g.
    // "D:\OAIY" and "D:\OAIY\" don't read as a pending change. Only fold case on
    // case-insensitive filesystems (Windows/macOS) so a Linux case-only folder
    // rename still registers as a pending change.
    let norm = |s: &str| {
        let trimmed = s.trim_end_matches(['/', '\\']);
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            trimmed.to_lowercase()
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            trimmed.to_string()
        }
    };

    // Models dir: default is <pending data dir>/models, so the "pending"
    // readout reflects where models will live after a restart that also
    // changes the data dir.
    let models_default_dir = pending_data_dir(app).join("models").display().to_string();
    let models_configured_dir = read_models_dir_override(app);
    let models_effective = models_configured_dir
        .clone()
        .unwrap_or_else(|| models_default_dir.clone());

    DesktopConfig {
        restart_required: norm(&effective) != norm(&active_dir),
        is_custom: configured_dir.is_some(),
        active_dir,
        default_dir,
        configured_dir,
        models_restart_required: norm(&models_effective) != norm(&models_active_dir),
        models_is_custom: models_configured_dir.is_some(),
        models_active_dir,
        models_default_dir,
        models_configured_dir,
    }
}

/// AppHandle-backed [`http::ConfigProvider`] for the GUI build — feeds the
/// HTTP `GET /api/config` handler the same snapshot the Tauri command returns.
struct TauriConfigProvider {
    app: tauri::AppHandle,
}

impl http::ConfigProvider for TauriConfigProvider {
    fn snapshot(&self, registry: &RegistryHandle) -> DesktopConfig {
        config_snapshot(&self.app, registry)
    }
}

/// Tauri command: current data-dir configuration for the Settings panel.
#[tauri::command]
fn get_config(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
) -> Result<DesktopConfig, String> {
    dashboard_only(&webview)?;
    Ok(config_snapshot(&app, &registry))
}

/// Reject a user-supplied directory that isn't a plain local absolute path BEFORE we touch it.
/// A UNC share (`\\server\share`) or device/verbatim namespace (`\\?\`, `\\.\`) would (a) trigger
/// an outbound SMB connection on the create_dir_all / write-probe / is_dir stat below — leaking the
/// user's NTLM hash and hanging for the SMB timeout — and (b) become a copy-then-delete migration
/// DESTINATION pointing at a network share. Mirrors the guards already on delete_model /
/// run_command_exists. Cross-drive local roots (`D:\`, `E:\ckpts`) stay allowed.
fn validate_local_dir_path(path: &str) -> Result<(), String> {
    use std::path::{Component, Prefix};
    let mut comps = Path::new(path).components();
    match comps.next() {
        // Windows drive path (C:\, D:\) or its extended-length form (\\?\C:\) — both LOCAL. Reject
        // UNC / device / non-disk verbatim prefixes. Require a following RootDir so a drive-RELATIVE
        // path (C:foo, resolved against the process CWD) is refused too.
        Some(Component::Prefix(pre)) => {
            if !matches!(pre.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)) {
                return Err("network or device paths (UNC \\\\server\\share, \\\\?\\, \\\\.\\) aren't allowed — choose a local folder".into());
            }
            if matches!(comps.next(), Some(Component::RootDir)) {
                Ok(())
            } else {
                Err("please choose an absolute folder (e.g. C:\\models), not a drive-relative path".into())
            }
        }
        // POSIX absolute path (/…).
        Some(Component::RootDir) => Ok(()),
        // Relative / empty — refuse rather than persist an ambiguous root.
        _ => Err("please choose an absolute local folder".into()),
    }
}

/// Tauri command: set (or, with an empty string, reset) the data dir.
/// Validates that the folder is creatable + writable before persisting
/// the pointer. Takes effect on the next launch (the UI prompts to
/// restart) — we deliberately don't hot-swap the live registry / in-
/// flight downloads / running service env, which would be error-prone.
#[tauri::command]
fn set_data_dir(webview: tauri::Webview, app: tauri::AppHandle, path: String) -> Result<(), String> {
    dashboard_only(&webview)?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return write_data_dir_override(&app, None);
    }
    validate_local_dir_path(trimmed)?;
    let p = PathBuf::from(trimmed);
    std::fs::create_dir_all(&p).map_err(|e| format!("can't create that folder: {e}"))?;
    // Writability probe — a read-only or permission-denied folder is a
    // common foot-gun; catch it now rather than on first download.
    let probe = p.join(".oaiy-write-test");
    std::fs::write(&probe, b"ok").map_err(|e| format!("that folder isn't writable: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    write_data_dir_override(&app, Some(trimmed))
}

/// Tauri command: set (or, with an empty string, reset to `<dataDir>/models`)
/// the models dir. Same creatable+writable validation as the data dir.
/// Applies on next launch (Downloads + the install scripts' OAIY_MODELS_DIR
/// capture it at startup); the UI prompts to restart.
#[tauri::command]
fn set_models_dir(webview: tauri::Webview, app: tauri::AppHandle, path: String) -> Result<(), String> {
    dashboard_only(&webview)?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return write_models_dir_override(&app, None);
    }
    validate_local_dir_path(trimmed)?;
    let p = PathBuf::from(trimmed);
    std::fs::create_dir_all(&p).map_err(|e| format!("can't create that folder: {e}"))?;
    let probe = p.join(".oaiy-write-test");
    std::fs::write(&probe, b"ok").map_err(|e| format!("that folder isn't writable: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    write_models_dir_override(&app, Some(trimmed))
}

/// Push the extra dirs into the LIVE registry and return the registry-
/// normalized view (`extra_model_dirs()` — deduped, primary stripped) — the
/// exact list `list_model_dirs` reports. Add/remove return this so their reply
/// can't diverge from a subsequent refresh (no "shows then vanishes" entry).
/// Falls back to the raw list only if the registry lock is poisoned.
fn apply_and_list_extra_dirs(registry: &RegistryHandle, dirs: Vec<String>) -> Vec<String> {
    match registry.lock() {
        Ok(mut r) => {
            r.set_extra_model_dirs(dirs.iter().map(PathBuf::from).collect());
            r.extra_model_dirs()
        }
        Err(_) => dirs,
    }
}

/// Tauri command: the additional model folders the user registered (beyond
/// the primary models dir). Read live from the registry so it reflects any
/// add/remove done this session without a restart.
#[tauri::command]
fn list_model_dirs(
    webview: tauri::Webview,
    registry: tauri::State<RegistryHandle>,
) -> Result<Vec<String>, String> {
    dashboard_only(&webview)?;
    Ok(registry
        .lock()
        .map(|r| r.extra_model_dirs())
        .unwrap_or_default())
}

/// Tauri command: register an additional (read-only) model folder. Validates
/// it exists, persists it, and updates the LIVE registry so the next service
/// start sees it via `${modelDirs}` / `OAIY_MODEL_DIRS` — no restart needed.
/// Returns the updated extra-dirs list. A folder that's already registered (or
/// is the primary) is a no-op / error respectively.
#[tauri::command]
fn add_model_dir(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
    path: String,
) -> Result<Vec<String>, String> {
    dashboard_only(&webview)?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("path is empty".into());
    }
    validate_local_dir_path(trimmed)?;
    if !PathBuf::from(trimmed).is_dir() {
        return Err(format!("not a folder: {trimmed}"));
    }
    let target = model_dir_key(trimmed);
    // Don't shadow the primary models dir.
    let primary_key = registry
        .lock()
        .ok()
        .map(|r| model_dir_key(&r.models_dir().display().to_string()));
    if primary_key.as_deref() == Some(target.as_str()) {
        return Err("that's already the primary models folder".into());
    }
    let mut dirs = read_extra_model_dirs(&app);
    // Persist only when it's genuinely new; either way return the normalized view.
    if !dirs.iter().any(|d| model_dir_key(d) == target) {
        dirs.push(trimmed.to_string());
        write_extra_model_dirs(&app, &dirs)?;
    }
    Ok(apply_and_list_extra_dirs(&registry, dirs))
}

/// Tauri command: remove a previously-registered model folder. Persists +
/// updates the live registry. Returns the updated list.
#[tauri::command]
fn remove_model_dir(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
    path: String,
) -> Result<Vec<String>, String> {
    dashboard_only(&webview)?;
    let target = model_dir_key(&path);
    let mut dirs = read_extra_model_dirs(&app);
    dirs.retain(|d| model_dir_key(d) != target);
    write_extra_model_dirs(&app, &dirs)?;
    Ok(apply_and_list_extra_dirs(&registry, dirs))
}

#[derive(serde::Serialize)]
struct GpuInfo {
    index: u32,
    name: String,
}

/// Probe the CUDA GPUs present (index + name) via nvidia-smi. Empty on a box
/// without an NVIDIA GPU / nvidia-smi.
fn probe_gpus() -> Vec<GpuInfo> {
    // Hard deadline. `nvidia-smi` is a third-party binary talking to a kernel
    // driver, and it does not always come back: a busy GPU, a half-installed
    // driver, or a hung one leaves it blocked indefinitely. This used to run
    // synchronously in app setup, so a stuck probe meant the HTTP server never
    // bound and OAIY opened as a dead window with no explanation — observed on
    // this machine, and the reason the timeout exists rather than being a
    // theoretical nicety.
    //
    // `stdin` is explicitly null: a child that inherits a console-less parent's
    // stdin can block on a read that will never be answered.
    const GPU_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    let mut child = match std::process::Command::new(resolved_system_exe(
        "System32",
        "nvidia-smi.exe",
        "nvidia-smi",
    ))
    .args(["--query-gpu=index,name", "--format=csv,noheader,nounits"])
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::null())
    .pipe_hidden()
    .spawn()
    {
        Ok(c) => c,
        // No NVIDIA tooling on this box: not an error, just no GPUs to list.
        Err(_) => return Vec::new(),
    };

    let deadline = std::time::Instant::now() + GPU_PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Ok(None) => {
                // Wedged. Kill it and report no GPUs — a missing GPU list
                // degrades one picker; a blocked probe used to take the whole
                // app down with it.
                let _ = child.kill();
                let _ = child.wait();
                log::warn!("nvidia-smi did not respond within {GPU_PROBE_TIMEOUT:?}; treating this machine as having no NVIDIA GPUs");
                return Vec::new();
            }
            Err(_) => return Vec::new(),
        }
    }

    let out = match child.wait_with_output() {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let mut parts = line.splitn(2, ',');
            let index = parts.next()?.trim().parse::<u32>().ok()?;
            let name = parts.next()?.trim().to_string();
            Some(GpuInfo { index, name })
        })
        .collect()
}

/// Tauri command: the CUDA GPUs present (index + name), via nvidia-smi. Empty on a box
/// without an NVIDIA GPU / nvidia-smi — the GPU picker then hides itself.
/// `async` so Tauri runs it OFF the main thread: this spawns `nvidia-smi`,
/// which costs ~60ms on a healthy machine and much more on a busy one. Every
/// service card mounts a GPU picker, so on the plain `#[tauri::command]` form
/// that stall landed on the UI thread exactly as the Services panel rendered.
#[tauri::command(async)]
fn list_gpus(webview: tauri::Webview) -> Result<Vec<GpuInfo>, String> {
    dashboard_only(&webview)?;
    Ok(probe_gpus())
}

/// Tauri command: pin a service to a GPU index (CUDA_VISIBLE_DEVICES), or clear with a null
/// `gpu`. Persists to config + applies to the live registry; takes effect on the next start.
#[tauri::command]
fn set_service_gpu(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
    id: String,
    gpu: Option<u32>,
) -> Result<(), String> {
    dashboard_only(&webview)?;
    let mut map = read_service_gpus(&app);
    match gpu {
        Some(n) => {
            map.insert(id.clone(), n);
        }
        None => {
            map.remove(&id);
        }
    }
    write_service_gpus(&app, &map)?;
    if let Ok(mut r) = registry.lock() {
        r.set_service_gpu(&id, gpu);
    }
    Ok(())
}

/// Explain a fatal API-server failure to the user, then quit.
///
/// The bind failure that matters in practice is "OAIY is already running" —
/// launching a second copy leaves a window with no API behind it, which looks
/// like the app is simply broken. It is also actively harmful: two instances
/// share one data directory, so two plugin hosts end up fighting over the same
/// hardware (the phone bridge owns a Bluetooth dongle, and only one process can).
///
/// So the second instance identifies WHO holds the port before it complains —
/// another OAIY reads very differently from an unrelated program — and then
/// exits rather than lingering as a broken window.
async fn report_fatal_server_error(app: &tauri::AppHandle, detail: &str) {
    if crate::isolated::active() {
        log::error!("isolated API startup failed: {detail}");
        app.exit(1);
        return;
    }
    // (the port this desktop tried: its `serverPort` when one is set, not always the default)
    let port = crate::api_port();
    let ours = port_holder_is_oaiy(port).await;
    let (title, body) = if ours {
        (
            "OAIY is already running",
            format!(
                "Another copy of OAIY Desktop already has port {port}.\n\n\
                 Only one can run at a time — they share the same data folder, and \
                 two plugin hosts would fight over the same hardware. Use the copy \
                 that is already open (check the system tray).",
            ),
        )
    } else {
        (
            "OAIY could not start its local API",
            format!(
                "Port {port} is being used by another program, so OAIY \
                 cannot serve its local API and nothing in this window will work.\n\n\
                 Close whatever is using that port and start OAIY again.\n\n{detail}"
            ),
        )
    };
    tell_and_quit(app, title, body).await;
}

/// One error dialog, then quit. (An isolated launch has no dialog plugin: it quits.)
async fn tell_and_quit(app: &tauri::AppHandle, title: &str, body: String) {
    if !crate::isolated::active() {
        use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
        let (tx, rx) = tokio::sync::oneshot::channel();
        app.dialog()
            .message(body)
            .title(title)
            .kind(MessageDialogKind::Error)
            .show(move |_| {
                let _ = tx.send(());
            });
        let _ = rx.await;
    }
    app.exit(1);
}

/// Is the process holding our port another OAIY, or something unrelated?
///
/// Asks the same `/api/health` handshake every client uses — a fixed loopback
/// port is trivially squatted, so identity is asserted rather than assumed.
async fn port_holder_is_oaiy(port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(3))
        .build()
    else {
        return false;
    };
    let url = format!("http://127.0.0.1:{port}/api/health");
    let Ok(resp) = client.get(&url).send().await else {
        return false;
    };
    let Ok(text) = resp.text().await else { return false };
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| v.get("product").and_then(|p| p.as_str()).map(str::to_string))
        .is_some_and(|product| product == http::PRODUCT_ID)
}

/// Tauri command: where the app's log file is, if logging is attached.
///
/// Exposed so Settings can offer "Open logs" — a log the user cannot find is
/// barely better than no log, and this file is the first thing to ask for when
/// something goes wrong on a machine we cannot reach.
#[tauri::command]
fn log_path(webview: tauri::Webview) -> Result<Option<String>, String> {
    dashboard_only(&webview)?;
    Ok(crate::applog::LOGGER.path().map(|p| p.display().to_string()))
}

/// Tauri command: open a native folder picker, returning the chosen path
/// (or None if cancelled). Non-blocking via a oneshot so we never stall
/// the UI thread.
#[tauri::command]
async fn pick_folder(webview: tauri::Webview, app: tauri::AppHandle) -> Result<Option<String>, String> {
    dashboard_only(&webview)?;
    use tauri_plugin_dialog::DialogExt;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let dialog = app.dialog().file();
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let dialog = dialog.set_parent(&webview.window());
    dialog.pick_folder(move |f| {
        let _ = tx.send(f);
    });
    let picked = rx.await.map_err(|e| e.to_string())?;
    Ok(picked.and_then(|fp| fp.as_path().map(|p| p.display().to_string())))
}

/// Tauri command: a native picker for a plugin archive (`.zip`, `.tar.gz`, `.tgz`): its path, or None when cancelled.
#[tauri::command]
async fn pick_plugin_archive(webview: tauri::Webview, app: tauri::AppHandle) -> Result<Option<String>, String> {
    dashboard_only(&webview)?;
    use tauri_plugin_dialog::DialogExt;
    let (tx, rx) = tokio::sync::oneshot::channel();
    #[cfg(target_os = "linux")]
    const EXTS: &[&str] = &["zip", "ZIP", "gz", "GZ", "tgz", "TGZ"];
    #[cfg(not(target_os = "linux"))]
    const EXTS: &[&str] = &["zip", "gz", "tgz"];
    let dialog = app
        .dialog()
        .file()
        .set_title("Choose a plugin archive")
        .add_filter("Plugin archive (.zip, .tar.gz, .tgz)", EXTS);
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let dialog = dialog.set_parent(&webview.window());
    dialog.pick_file(move |f| {
        let _ = tx.send(f);
    });
    let picked = rx.await.map_err(|e| e.to_string())?;
    Ok(picked.and_then(|fp| fp.as_path().map(|p| p.display().to_string())))
}

/// Tauri command: choose GGUF or Neutrino-2 weights, returning None when cancelled.
#[tauri::command]
async fn pick_model_file(webview: tauri::Webview, app: tauri::AppHandle) -> Result<Option<String>, String> {
    dashboard_only(&webview)?;
    use tauri_plugin_dialog::DialogExt;
    let (tx, rx) = tokio::sync::oneshot::channel();
    #[cfg(target_os = "linux")]
    const EXTS: &[&str] = &["gguf", "GGUF", "weights"];
    #[cfg(not(target_os = "linux"))]
    const EXTS: &[&str] = &["gguf", "weights"];
    let dialog = app
        .dialog()
        .file()
        .set_title("Choose a language model file")
        .add_filter("GGUF or Neutrino-2 language model", EXTS);
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let dialog = dialog.set_parent(&webview.window());
    dialog.pick_file(move |f| {
        let _ = tx.send(f);
    });
    let picked = rx.await.map_err(|e| e.to_string())?;
    Ok(picked.and_then(|fp| fp.as_path().map(|p| p.display().to_string())))
}

/// Tauri command: add a language model file the person already has to the engines (`engines::add_model_file`). A
/// command of the dashboard's own window, not a route, so no page or token can point the engines at a file.
#[tauri::command]
async fn add_engine_model(webview: tauri::Webview, path: String) -> Result<serde_json::Value, String> {
    dashboard_only(&webview)?;
    crate::engines::add_model_file(&path).await
}

/// Tauri command: relaunch the app so a new data/models dir takes effect.
///
/// A packaged build relaunches its own binary and reloads the bundled frontend
/// from disk — clean. Under `tauri dev`, though, `app.restart()` relaunches the
/// binary but the Vite dev server is owned by the `tauri dev` supervisor and is
/// torn down with the old process, so the new window loads a dead
/// `http://localhost:17973` ("Hmmm… can't reach this page"). So in a debug build
/// we DON'T relaunch — we leave the working window in place and tell the user to
/// re-run the dev command to apply the change.
///
/// Refused while something a restart would cut is under way: the data folder being copied or moved (a restart then
/// leaves it split between the two folders), a call, an update, an install or an engine's job (the updater's own
/// list, `update::blockers`), so Settings says what to wait for.
#[tauri::command]
async fn restart_app(webview: tauri::Webview, app: tauri::AppHandle, migration: tauri::State<'_, MigrationHandle>) -> Result<(), String> {
    dashboard_only(&webview)?;
    // (a lock poisoned by a migration that panicked would say "running" for good: read as not running)
    if migration.lock().map(|g| g.running).unwrap_or(false) {
        return Err("The data folder is still being copied or moved: restart OAIY once that has finished.".into());
    }
    // (the updater's look at what OAIY is doing: it can ask a phone plugin, so off the async runtime's own thread)
    let activity = app.try_state::<crate::update::UpdaterHandle>().and_then(|u| u.activity());
    // (what a restart would cut for certain; downloads stop, as the confirmation says, and a reading OAIY cannot take
    // does not hold back the restart that may be what mends it)
    const WAITS_FOR: [&str; 6] = ["call", "phoneCall", "agentTask", "mediaJob", "installing", "migration"];
    let reasons: Vec<_> = tokio::task::spawn_blocking(move || match activity {
        Some(a) => crate::update::blockers::work_blockers(&a.read(true), "restart"),
        None => Vec::new(),
    })
    .await
    .unwrap_or_default()
    .into_iter()
    .filter(|b| WAITS_FOR.contains(&b.code))
    .collect();
    if !reasons.is_empty() {
        let said: Vec<String> = reasons.iter().map(|b| b.message.clone()).collect();
        return Err(format!("Restarting has to wait. {} Try again when it is finished.", said.join(" ")));
    }
    // The Agent page saves its work first, as it does before an update or a restore's restart (a blocking wait of up to five
    // seconds for its word: not on the async runtime's thread).
    if let Some(updater) = app.try_state::<crate::update::UpdaterHandle>().map(|u| u.inner().clone()) {
        let saving = app.clone();
        let _ = tokio::task::spawn_blocking(move || crate::update::gui::flush_agent(&saving, &updater)).await;
    }
    relaunch(app);
    Ok(())
}

/// Relaunch the app now (the restart above, once nothing is in the way; a restore, after its own checks).
pub(crate) fn relaunch(app: tauri::AppHandle) {
    #[cfg(debug_assertions)]
    {
        use tauri_plugin_notification::NotificationExt;
        let _ = app
            .notification()
            .builder()
            .title("Restart needed to apply the change")
            .body(
                "Running under `tauri dev`, so the app can't relaunch itself here \
                 (it would lose the Vite dev server and show \"can't reach this page\"). \
                 Stop and re-run `npm run tauri:dev` to apply. The packaged app restarts \
                 on its own.",
            )
            .show();
    }
    #[cfg(not(debug_assertions))]
    {
        app.restart();
    }
}

/// Tauri command: whether OAIY looks for a newer release by itself (a little after it starts, then daily). On unless
/// switched off; a check asked for in Settings works either way. Only the dashboard's own window may change it.
#[tauri::command]
fn set_update_auto_check(webview: tauri::Webview, app: tauri::AppHandle, updater: tauri::State<Arc<crate::update::Updater>>, enabled: bool) -> Result<(), String> {
    if !crate::update::gui::is_dashboard(webview.label()) {
        return Err("Only OAIY's own window can change that.".into());
    }
    write_config_str(&app, "updateCheck", if enabled { None } else { Some("off") })?;
    updater.set_auto_check(enabled);
    Ok(())
}

/// Only the dashboard's own window may change where OAIY keeps its data, its token, its folders and its services' GPUs,
/// open a path, add a model or restart it: not the Agent's or the flow editor's webview, which run other code
/// (`update::gui::is_dashboard`, as the update and backup commands ask).
fn dashboard_only(webview: &tauri::Webview) -> Result<(), String> {
    if crate::update::gui::is_dashboard(webview.label()) {
        Ok(())
    } else {
        log::warn!("refused a command from the webview \"{}\"", webview.label());
        Err("Only OAIY's own window can do that.".to_string())
    }
}

/// The data dir the *next* launch will use — the configured override, or
/// the OS default when none/reset. Mirrors `config_snapshot`'s `effective`.
fn pending_data_dir(app: &tauri::AppHandle) -> PathBuf {
    read_data_dir_override(app)
        .map(PathBuf::from)
        .unwrap_or_else(|| default_data_dir(app))
}

/// Tauri command: what a data-folder migration would move (old → pending).
#[tauri::command]
fn migration_plan(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
) -> Result<MigratePlan, String> {
    dashboard_only(&webview)?;
    let old = match registry.lock().ok().map(|r| r.data_dir().to_path_buf()) {
        Some(o) => o,
        None => return Ok(MigratePlan::default()),
    };
    Ok(migrate::plan(&old, &pending_data_dir(&app)))
}

/// Tauri command: start copying/moving the user's data to the pending
/// folder on a background thread. The UI polls `migration_status`.
#[tauri::command]
fn start_migration(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    registry: tauri::State<RegistryHandle>,
    migration: tauri::State<MigrationHandle>,
    mode: String,
) -> Result<(), String> {
    dashboard_only(&webview)?;
    let mode = migrate::Mode::parse(&mode).ok_or("mode must be 'copy' or 'move'")?;
    let old = registry
        .lock()
        .map_err(|_| "registry is busy")?
        .data_dir()
        .to_path_buf();
    let new = pending_data_dir(&app);
    // Belt-and-suspenders: reject a network/device destination before any copy+delete, in case a
    // UNC override was persisted before set_data_dir validated it.
    validate_local_dir_path(&new.to_string_lossy())?;
    if !migrate::plan(&old, &new).can_migrate {
        return Err("nothing to migrate — no pending folder change, or the old folder is empty".into());
    }
    {
        // (marked running here, under the lock, before the thread starts: two quick clicks both found it not running
        // and ran two migrations over the same files)
        let mut g = migration.lock().map_err(|_| "migration state is busy")?;
        if g.running {
            return Err("a migration is already running".into());
        }
        g.running = true;
    }
    let handle: MigrationHandle = (*migration).clone();
    std::thread::spawn(move || migrate::run(old, new, mode, handle));
    Ok(())
}

/// Tauri command: current migration progress (polled by the UI).
#[tauri::command]
fn migration_status(
    webview: tauri::Webview,
    migration: tauri::State<MigrationHandle>,
) -> Result<MigrationProgress, String> {
    dashboard_only(&webview)?;
    Ok(migration.lock().map(|g| g.clone()).unwrap_or_default())
}

/// Tauri command: whether a HuggingFace token is currently set. We never
/// hand the token itself back to the UI — only its presence.
#[tauri::command]
fn get_hf_token_status(
    webview: tauri::Webview,
    downloads: tauri::State<DownloadsHandle>,
) -> Result<bool, String> {
    dashboard_only(&webview)?;
    Ok(downloads.has_token())
}

/// Tauri command: set (or clear, with an empty string) the HuggingFace
/// token. Persists it AND updates the live downloader so the next gated
/// download picks it up without a restart.
#[tauri::command]
fn set_hf_token(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    downloads: tauri::State<DownloadsHandle>,
    token: String,
) -> Result<(), String> {
    dashboard_only(&webview)?;
    let trimmed = token.trim();
    let value = if trimmed.is_empty() { None } else { Some(trimmed) };
    // (held to what a token is made of before it is kept: the engines refuse any other at each download, the public
    // models' too, and their page could only say that no token was set)
    if let Some(token) = value {
        oaiy_studio::downloads::check_token(token)?;
    }
    write_hf_token(&app, value)?;
    downloads.set_token(value.map(str::to_string));
    Ok(())
}

/// The origin of the dashboard's own page, when `url` is its address: where the window serves its bundled page from
/// (`http://tauri.localhost` on Windows, `tauri://localhost` on a Mac and Linux) or, in a development build, the dev
/// server it loads (`dev`, the config's `devUrl`). `None` for anything else the `main` webview could be showing: an
/// embedded page's address, a local web server answering `tauri.localhost` on a port of its own, any other site.
pub(super) fn dashboard_origin(url: &tauri::Url, dev: Option<&tauri::Url>) -> Option<String> {
    let host = url.host_str()?;
    let bundled = url.port().is_none() && matches!((url.scheme(), host), ("http" | "https", "tauri.localhost") | ("tauri", "localhost"));
    let served = dev.is_some_and(|dev| {
        matches!(url.scheme(), "http" | "https") && dev.scheme() == url.scheme() && dev.host_str() == Some(host) && dev.port_or_known_default() == url.port_or_known_default()
    });
    (bundled || served).then(|| format!("{}://{host}", url.scheme()) + &url.port().map(|p| format!(":{p}")).unwrap_or_default())
}

/// The credential the dashboard at `origin` sends: made once and kept, so a page that loads again is given the same.
fn window_credential(origin: &str) -> Result<String, String> {
    static MADE: Mutex<Option<(String, String)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, token)) = made.as_ref().filter(|(of, _)| of == origin) {
        return Ok(token.clone());
    }
    let token = crate::auth::desk_credential(crate::auth::presets::App::Dash, origin).unwrap_or_else(|| crate::internal_token().to_string());
    if token.is_empty() {
        // (no randomness from the system, so no token was made: an empty one is nobody's, and the API refuses it)
        return Err("OAIY could not make the key its own window uses for its local API. Restart OAIY.".to_string());
    }
    *made = Some((origin.to_string(), token.clone()));
    Ok(token)
}

/// Tauri command: the credential the dashboard's own page sends with each request to OAIY's local API
/// (`Authorization: Bearer`).
///
/// On Windows the dashboard's origin is `http://tauri.localhost`: a name, which a page served from this computer's
/// port 80 has too, so the API takes that origin for OAIY's window only with this (`http::tighten`). In `legacy` mode
/// it is this process's own token, which is never written down and ends with the process; in `scoped` and `shadow` a
/// `desk` credential made for the dashboard and bound to its origin, as the embedded pages are given
/// (`embed::desktop_script`).
///
/// It is the dashboard's own page's alone. The handler refuses every webview but `main` before a command runs and
/// this asks again; it also asks what `main` is showing, since an embedded page's address there would be a local
/// address to Tauri too. Handed over this way and not by an initialization script: WebView2 runs such a script in
/// every frame of a webview, and a plugin's screen is a frame of the dashboard. Never logged, never part of an address.
#[tauri::command]
async fn window_token(webview: tauri::Webview) -> Result<String, String> {
    dashboard_only(&webview)?;
    let refused = || "Only OAIY's own window can do that.".to_string();
    let url = webview.url().map_err(|_| refused())?;
    let dev = if tauri::is_dev() { webview.app_handle().config().build.dev_url.clone() } else { None };
    let Some(origin) = dashboard_origin(&url, dev.as_ref()) else {
        log::warn!("refused the window's token to the dashboard's webview while it shows another page");
        return Err(refused());
    };
    // (off the runtime's own threads: in `scoped` and `shadow` this waits for the guard to be there, as the embedded pages' does)
    tauri::async_runtime::spawn_blocking(move || window_credential(&origin)).await.map_err(|e| e.to_string())?
}

pub fn run() {
    // On Linux, shared memory for the agent's code sandbox: an environment variable WebKitGTK's web processes read,
    // set while this process has no other thread to read the environment.
    crate::embed::linux_shared_memory();
    // Parse and lock the opt-in root before Tauri, single-instance registration or
    // any normal AppData path is resolved. A malformed opt-in never launches normally.
    let prepared = crate::isolated::parse(std::env::args_os().skip(1))
        .and_then(|root| root.map(|root| {
            crate::isolated_webview::preflight()?;
            crate::isolated::Launch::prepare(root)
        }).transpose())
        .and_then(|launch| match launch { Some(launch) => crate::isolated::adopt(launch), None => Ok(()) });
    if let Err(error) = prepared {
        eprintln!("isolated launch refused: {error}");
        std::process::exit(2);
    }
    let isolated = crate::isolated::active();
    #[cfg(not(feature = "custom-protocol"))]
    if isolated {
        eprintln!("isolated launch requires a bundled build with the custom-protocol feature");
        std::process::exit(2);
    }
    let mut context = tauri::generate_context!();
    if let Some(launch) = crate::isolated::current() {
        context.config_mut().identifier = launch.identifier.clone();
        // A dev URL would load another process's frontend. The isolated executable
        // always uses its embedded, matching bundle; build with tauri/custom-protocol.
        context.config_mut().build.dev_url = None;
        crate::isolated_acl::restrict(&mut context);
    }
    // The window is made in `setup` below, where the port its page is to call is known.
    for window in &mut context.config_mut().app.windows { window.create = false; }

    // Before anything else: without this, every log:: call in the GUI went
    // nowhere. main.rs sets `windows_subsystem = "windows"` so there is no
    // console either, which is why a startup hang in this app could only be
    // diagnosed by rebuilding it with eprintln!s. Records emitted before the
    // data directory is known are buffered and flushed by `attach` below.
    let _ = log::set_logger(&crate::applog::LOGGER);
    log::set_max_level(log::LevelFilter::Info);

    let handler: Box<dyn Fn(tauri::ipc::Invoke<tauri::Wry>) -> bool + Send + Sync> = Box::new(tauri::generate_handler![
            crate::embed::show_embedded,
            crate::embed::hide_embedded,
            crate::embed::set_theme,
            crate::embed::agent_intent,
            crate::embed::flows_intent,
            crate::backup::commands::backup_create,
            crate::backup::commands::backup_restore_inspect,
            crate::backup::commands::backup_restore_stage,
            crate::backup::commands::backup_undo_stage,
            crate::backup::commands::backup_discard_pending,
            crate::backup::commands::backup_restart_to_apply,
            open_path,
            log_path,
            open_url,
            get_config,
            set_data_dir,
            set_models_dir,
            pick_folder,
            pick_plugin_archive,
            pick_model_file,
            add_engine_model,
            restart_app,
            migration_plan,
            start_migration,
            migration_status,
            get_hf_token_status,
            set_hf_token,
            window_token,
            crate::update::gui::update_check,
            crate::update::gui::update_download,
            crate::update::gui::update_install,
            set_update_auto_check,
            list_model_dirs,
            add_model_dir,
            remove_model_dir,
            list_gpus,
            set_service_gpu
        ]);
    let builder = tauri::Builder::default()
        // Keep the single-instance plugin first in both modes. The isolated
        // identifier above gives it independent native mutex/window names.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| crate::tray::show_main(app)));
    let builder = if isolated { builder } else {
        builder
            .plugin(tauri_plugin_shell::init())
            .plugin(tauri_plugin_dialog::init())
            .plugin(tauri_plugin_notification::init())
            .plugin(crate::update::gui::plugin())
    };
    let builder = if isolated { builder } else {
        // These pages use the normal desktop endpoint and integration surface.
        // An isolated launch must not serve them, even if navigated directly.
        builder
        .register_uri_scheme_protocol(crate::embed::AGENT_SCHEME, |ctx, request| crate::embed::serve(ctx.app_handle(), crate::embed::Page::Agent, &request))
        .register_uri_scheme_protocol(crate::embed::FLOWS_SCHEME, |ctx, request| crate::embed::serve(ctx.app_handle(), crate::embed::Page::Flows, &request))
    };
    builder
        .invoke_handler(move |invoke| {
            if !crate::update::gui::is_dashboard(invoke.message.webview_ref().label()) {
                log::warn!(
                    "refused IPC command \"{}\" from non-dashboard webview \"{}\"",
                    invoke.message.command(),
                    invoke.message.webview_ref().label()
                );
                invoke.resolver.reject("Only OAIY's own window can do that.");
                return true;
            }
            if isolated && !crate::isolated_policy::ipc_allowed(invoke.message.command()) {
                invoke.resolver.reject(crate::isolated_policy::REFUSAL);
                true
            } else { handler(invoke) }
        })
        .setup(move |app| {
            // Where this install's resources are, before anything looks for one (the CLI a flow runs on).
            if let Ok(resources) = app.path().resource_dir() {
                crate::installed::set_resource_dir(resources);
            }
            if let Some(launch) = crate::isolated::current() {
                let window = app.config().app.windows.first().ok_or("missing main window configuration")?;
                tauri::WebviewWindowBuilder::from_config(app, window)?
                    .data_directory(launch.profile.clone())
                    .initialization_script(launch.initialization_script())
                    .title("OAIY — isolated plugin qualification")
                    .on_navigation(|url| {
                        matches!((url.scheme(), url.host_str()), ("http", Some("tauri.localhost")) | ("tauri", Some("localhost")))
                    })
                    .build()?;
            } else {
                for window in &app.config().app.windows {
                    let mut dashboard = tauri::WebviewWindowBuilder::from_config(app, window)?;
                    if let Some(script) = crate::dashboard_launch_script(configured_port(app.handle())) {
                        dashboard = dashboard.initialization_script(script);
                    }
                    dashboard.build()?;
                }
            }
            // Build the registry once, share it with both the HTTP server
            // and Tauri-managed state. Failures here are non-fatal — we
            // fall back to an empty registry so the tray still works and
            // the user sees a clear error in the LogsViewer.
            let data_dir = resolve_data_dir(app.handle());
            // Models live under a separately-configurable dir (the user can
            // park a big library on another drive); defaults to <dataDir>/models.
            // The log file lives with the data it describes, and moves when the
            // user relocates the data folder.
            crate::applog::LOGGER.attach(&data_dir);
            log::info!("OAIY Desktop {} starting (data={})", env!("CARGO_PKG_VERSION"), data_dir.display());
            // A restore the person staged (or an undo) is put in place NOW, before anything below
            // opens a store: every store then loads what was restored, and nothing has a file open.
            if !isolated {
            crate::backup::restore::sweep_leftovers(&data_dir);
            match crate::backup::restore::apply_pending(&data_dir) {
                crate::backup::restore::ApplyOutcome::None => {}
                crate::backup::restore::ApplyOutcome::Applied(done) => log::info!("backup: the staged {} was applied", done.kind),
                crate::backup::restore::ApplyOutcome::Failed(done) | crate::backup::restore::ApplyOutcome::Expired(done) => log::warn!("backup: the staged {} was not applied: {}", done.kind, done.error.unwrap_or_default()),
            }
            }
            // How the API judges requests: `legacy` (the default) keeps every route that existed before the
            // access model exactly as it was; `scoped` and `shadow` are the new guard. Read once, like the
            // port: a typo keeps the default and says so.
            let (access_mode, access_warning) =
                crate::auth::AccessMode::from_config(read_config_str(app.handle(), "accessMode").as_deref());
            if let Some(warning) = access_warning {
                log::warn!("{warning}");
            }
            // A mode that keeps its store on disk has this data folder to itself, and that is settled before anything
            // below opens the ledger: another process's run ledger is rewritten as this one opens it. (After the restore,
            // which moves `auth` itself, and which a lock in there would stop. `legacy` keeps nothing on disk and takes
            // no lock; a second desktop is stopped by the single-instance plugin, whatever the mode.)
            let data_lock = if access_mode.is_enforcing() {
                crate::auth::will_enforce();
                match crate::auth::lock::AuthLock::acquire(&data_dir.join("auth")) {
                    Ok(lock) => Some(Arc::new(lock)),
                    Err(e) => {
                        log::error!("not starting: {e}");
                        let app = app.handle().clone();
                        let body = format!("OAIY cannot use its data folder {}: {e}.", data_dir.display());
                        tauri::async_runtime::spawn(async move { tell_and_quit(&app, "OAIY could not start", body).await });
                        return Ok(());
                    }
                }
            } else {
                None
            };
            // The Agent's control tools show a page in the dashboard (a plugin's
            // setup step, say) with this event; the dashboard listens for it.
            {
                let handle = app.handle().clone();
                crate::control::set_navigator(Arc::new(move |payload: serde_json::Value| {
                    use tauri::Emitter as _;
                    crate::tray::show_main(&handle);
                    handle.emit(crate::control::NAVIGATE_EVENT, payload).map_err(|e| e.to_string())
                }));
            }
            // OAIY_START_VIEW=engines (or flows, agent, ...): the window opens that section once it is up. For a
            // picture of a section on a system nobody is sitting at (the Mac build takes one of the Engines and Flows
            // sections, whose pages are webviews of their own laid over the window): nothing in the app sets it.
            if let Ok(view) = std::env::var("OAIY_START_VIEW") {
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    use tauri::Emitter as _;
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    crate::tray::show_main(&handle);
                    let _ = handle.emit(crate::control::NAVIGATE_EVENT, serde_json::json!({ "view": view.trim() }));
                });
            }
            // A caller asking for the owner, and a message left, reach them with a native
            // notification (and, for a call, the window brought up).
            if !isolated {
            crate::ring::set_global_notifier(Some(Arc::new(crate::notify::GuiRing::of(app.handle().clone()))));
            crate::messages::set_notifier(Some(Arc::new(crate::notify::GuiMessages::of(app.handle().clone()))));
            }
            // The engines: started on their own thread (a running studio is found
            // over HTTP, and launching one binds its ports), so the window is not kept waiting.
            if !isolated {
                // The portable engine the installer carries (`bundle.resources`, resources/engines).
                if let Ok(resources) = app.path().resource_dir() {
                    crate::engines::set_bundled(resources.join("resources").join("engines"));
                }
                // One models folder, chosen in one place: Settings → Storage. An install whose engines were saving to a
                // folder chosen on their own page goes on saving there: that folder becomes the Models folder, where
                // nothing is lost by it (`models_dir_to_adopt`), before the folder is read below. Asked once for an
                // install (`modelsFolderJoined` in the pointer file): from this start on the engines' settings name
                // the folder given to them here, and taking that up again at a later start put back a folder the
                // person had Reset in Settings.
                const JOINED: &str = "modelsFolderJoined";
                if read_config_str(app.handle(), JOINED).is_none() {
                    if let Some(adopt) = crate::engines::models_dir_to_adopt(&data_dir, read_models_dir_override(app.handle()).as_deref(), &data_dir.join("models")) {
                        let said = adopt.display().to_string();
                        match validate_local_dir_path(&said).and_then(|()| write_models_dir_override(app.handle(), Some(&said))) {
                            Ok(()) => log::info!("models: the folder the engines were saving to, {said}, is the Models folder now (Settings → Storage)"),
                            Err(e) => log::warn!("models: the folder the engines were saving to, {said}, was not made the Models folder: {e}"),
                        }
                    }
                    if let Err(e) = write_config_str(app.handle(), JOINED, Some("1")) {
                        log::warn!("models: that the engines' folder was looked at once could not be kept ({e}): it is looked at again next time");
                    }
                }
                // The folder the window calls the models' is where the engines keep what they download, too: the one
                // Settings names, even where it cannot be used at this start (its drive is unplugged). The desktop's
                // own services fall back to the default folder then, as they always did; the engines' downloads, tens
                // of gigabytes each, fail and say why rather than fill the data drive unasked.
                let engines_models = read_models_dir_override(app.handle())
                    .filter(|chosen| validate_local_dir_path(chosen).is_ok())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| resolve_models_dir(app.handle(), &data_dir));
                let engines_ready = crate::engines::prepare_start(engines_models);
                let data_dir = data_dir.clone();
                std::thread::spawn(move || {
                    if let Err(e) = crate::engines::start(&data_dir) {
                        log::warn!("engines: {e}");
                    }
                    let _ = engines_ready.send(());
                });
            }

            let models_dir = resolve_models_dir(app.handle(), &data_dir);
            // Additional read-only weight folders the user registered (e.g.
            // E:\ckpts) — joined with the primary into the ${modelDirs} search
            // list so a service can scan several drives.
            let extra_model_dirs: Vec<PathBuf> = read_extra_model_dirs(app.handle())
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let registry: RegistryHandle = if isolated {
                // Qualification owns plugins, not service packages or their migrations.
                Arc::new(Mutex::new(Registry::empty(data_dir.clone(), models_dir.clone())))
            } else {
                match Registry::init(data_dir.clone(), models_dir.clone(), extra_model_dirs) {
                    Ok(r) => Arc::new(Mutex::new(r)),
                    Err(e) => {
                        log::error!("registry init failed at {}: {e}", data_dir.display());
                        // Empty placeholder; the UI surfaces "no templates" cleanly.
                        let fallback = std::env::temp_dir().join("oaiy-desktop-fallback");
                        let fb_models = fallback.join("models");
                        // Even the temp-dir fallback does filesystem work and can
                        // fail (read-only/full temp). Don't panic — degrade to a
                        // truly in-memory empty registry so the tray/UI still runs.
                        let reg = Registry::init(fallback.clone(), fb_models.clone(), Vec::new())
                            .unwrap_or_else(|e2| {
                                log::error!(
                                    "temp-dir fallback registry init also failed: {e2}; running with an empty in-memory registry"
                                );
                                Registry::empty(fallback, fb_models)
                            });
                        Arc::new(Mutex::new(reg))
                    }
                }
            };
            if let Ok(mut r) = registry.lock() {
                // Drop GPU pins to cards that no longer exist (removed / re-imaged box) —
                // otherwise start() would export CUDA_VISIBLE_DEVICES at a missing index and
                // CUDA would see ZERO devices (silent CPU fallback / hard crash). Only prune
                // when enumeration actually succeeds, so a transient nvidia-smi hiccup can't
                // wipe valid pins.
                r.set_service_gpus(read_service_gpus(app.handle()));
                // Backfill install-completion markers for venv services installed before the
                // marker existed, so they don't suddenly read as not-installed.
                if !isolated { r.backfill_install_markers(); }
            }
            // Build Downloads + Python + Catalog helpers from the
            // registry's data dir so all four share `${dataDir}`
            // consistently. All are Tauri-managed so any future Tauri
            // command can reach them alongside the HTTP layer.
            // Prune GPU pins on a background thread. This used to run inline,
            // and `list_gpus` shells out to nvidia-smi — a third-party binary
            // talking to a kernel driver, which on a busy or half-broken driver
            // simply does not return. Setup then never finished, so the HTTP
            // server never bound and OAIY opened as a window where nothing
            // worked and nothing said why. Observed here; hence both this and
            // the timeout inside `list_gpus`.
            //
            // Nothing needs the result promptly: a stale pin only matters at the
            // next service start, which is a human action seconds away at best.
            if !isolated {
                let registry_for_gpus = registry.clone();
                let app_for_gpus = app.handle().clone();
                std::thread::spawn(move || {
                    let available = probe_gpus();
                    // Only prune when enumeration actually SUCCEEDED, so a
                    // transient nvidia-smi failure cannot wipe valid pins.
                    if available.is_empty() {
                        return;
                    }
                    let valid: std::collections::HashSet<u32> =
                        available.iter().map(|g| g.index).collect();
                    let mut gpus = read_service_gpus(&app_for_gpus);
                    let before = gpus.len();
                    gpus.retain(|_, idx| valid.contains(idx));
                    if gpus.len() != before {
                        log::warn!(
                            "dropped {} GPU pin(s) for device(s) no longer present",
                            before - gpus.len()
                        );
                        let _ = write_service_gpus(&app_for_gpus, &gpus);
                    }
                    if let Ok(mut r) = registry_for_gpus.lock() {
                        r.set_service_gpus(gpus);
                    }
                });
            }

            let downloads: DownloadsHandle = Downloads::new(models_dir.clone()).into_handle();
            // Load the saved HuggingFace token (if any) so gated downloads
            // work from the first launch without re-entering it.
            downloads.set_token(if isolated { None } else { read_hf_token(app.handle()) });
            // The one Hugging Face token (Settings → Storage) is the engines' too: they ask for it here at each
            // download, so none is copied into their settings and one changed in Settings needs no restart; and one
            // typed into the Engines page before there was one place for it is kept here (`engines::one_hf_token`).
            if !isolated {
                let (read, live, app_for_token) = (downloads.clone(), downloads.clone(), app.handle().clone());
                crate::engines::keep_hf_token(crate::engines::HfToken {
                    read: Arc::new(move || read.token()),
                    keep: Arc::new(move |token: &str| {
                        write_hf_token(&app_for_token, Some(token))?;
                        live.set_token(Some(token.to_string()));
                        Ok(())
                    }),
                });
            }
            let python: PythonHandle = Python::new(data_dir.clone()).into_handle();
            let catalog = CatalogHandle::new(data_dir.clone());

            app.manage(registry.clone());
            app.manage(downloads.clone());
            app.manage(python.clone());
            app.manage(catalog.clone());
            // Poll-able state for an in-progress data-folder migration.
            let migration: MigrationHandle = Arc::new(Mutex::new(MigrationProgress::default()));
            let migration_for_updates = migration.clone();
            app.manage(migration);

            // Spawn the localhost HTTP server on its own task. Errors here
            // are non-fatal for the tray itself — the user can still
            // interact with the UI, just no API.
            let app_handle = app.handle().clone();
            // Start what the user ticked "start with the app", plus whatever was
            // running before it last closed, so a reboot doesn't silently take
            // the local runtime offline (a paired page's AI calls would 503 and
            // trigger-fired flows would fail until someone opened this window
            // and clicked Start on each service).
            if !isolated {
                let started = registry
                    .lock()
                    .map(|mut r| r.autostart_on_boot())
                    .unwrap_or_default();
                if !started.is_empty() {
                    log::info!("autostarted {} service(s): {}", started.len(), started.join(", "));
                }
            }

            let registry_for_http = registry.clone();
            let downloads_for_http = downloads.clone();
            let python_for_http = python.clone();
            let catalog_for_http = catalog.clone();
            // Plugins live under the data dir so relocating that folder takes them
            // along. Plugins hold their own state — Aokie keeps phone pairing keys
            // in its data dir — and leaving that behind on a move reads as data loss.
            let plugins_root_for_http = data_dir.join("plugins");
            let data_dir_for_bridge = data_dir.clone();
            let app_for_http = app.handle().clone();
            // A stable per-install id, so run history on a consumer can tell two
            // machines apart: kept once made, rather than minted fresh each launch,
            // which would make every restart look like a new device.
            let device_id_for_http = kept_device_id(&app_for_http, &data_dir);
            let config_provider: Arc<dyn http::ConfigProvider> =
                Arc::new(TauriConfigProvider { app: app_handle });
            let app_for_dialog = app.handle().clone();
            // Listen address, read once at startup because a bound socket cannot
            // move: changing either of these needs a restart, and the Settings UI
            // says so rather than pretending the change took effect.
            //
            // Both fall back to the safe value on anything unparseable. A typo in
            // a port must not silently bind a port nobody chose, and a typo in the
            // LAN flag must not silently expose the machine.
            let reserved_listener = crate::isolated::current().map(|launch| launch.take_listener()).transpose()?;
            let server_port: u16 = crate::isolated::current().map_or_else(|| configured_port(&app_for_dialog), |launch| launch.port);
            crate::set_api_port(server_port);
            // The desktop never binds beyond loopback (design 4.5.5 rule 8, 10.3): `lanAccess` is ignored, and one
            // line says so. Its Host allow-list is the loopback names on any port (`auth::host`), which is what a
            // request to a loopback listener carries.
            let (server_bind, lan_access_note) = crate::auth::exposure::desktop_bind(
                read_config_str(&app_for_dialog, "lanAccess").as_deref(),
            );
            if let Some(note) = lan_access_note {
                log::warn!("{note}");
            }
            // What is known of newer releases, shared by the local API's routes, the window's commands and the tray.
            let feed = crate::update::FeedSource::from_env();
            let updater = crate::update::Updater::new(env!("CARGO_PKG_VERSION"), feed.clone(), std::time::Instant::now());
            // Looking for updates by itself (a little after start, then daily) is on unless the person switched it off.
            updater.set_auto_check(!isolated && read_config_str(app.handle(), "updateCheck").as_deref() != Some("off"));
            let update_store = Arc::new(crate::update::gui::Store::default());
            app.manage(updater.clone());
            app.manage(update_store.clone());
            if !isolated { crate::update::gui::spawn_scheduler(updater.clone()); }
            tauri::async_runtime::spawn(async move {
                // Bridge state. The plugins root sits under the data dir so a
                // relocated data folder takes its plugins with it — plugins hold
                // their own state (Aokie keeps phone pairing keys), and leaving
                // that behind on a move would look like data loss.
                // Portable Node lives under the data dir; the worker resolves it
                // (or the system one) per run.
                let node_for_http =
                    crate::services::node_runtime::new_handle(data_dir_for_bridge.clone());
                let bridge_for_http = crate::build_bridge_state(
                    plugins_root_for_http.clone(),
                    data_dir_for_bridge.clone(),
                    device_id_for_http.clone(),
                    Some(node_for_http.clone()),
                );
                // Managed so the Exit arm can stop plugin children alongside
                // services — an orphaned plugin keeps holding its hardware.
                app_for_http.manage(bridge_for_http.host.clone());
                // What an update looks at before it restarts OAIY: calls (on OAIY's own line, and what the phone plugin
                // says), tasks, downloads, installs, the engines' media.
                if !isolated {
                crate::update::gui::attach(
                    &updater,
                    &app_for_http,
                    update_store,
                    &feed,
                    crate::update::blockers::Probes {
                        downloads: Some(downloads_for_http.clone()),
                        registry: Some(registry_for_http.clone()),
                        python: Some(python_for_http.clone()),
                        node: Some(node_for_http.clone()),
                        engines: Some(Arc::new(|fresh| match crate::engines::activity(fresh) {
                            Ok((media, downloads)) => crate::update::blockers::EnginesState::Known { media, downloads },
                            Err(why) => crate::update::blockers::EnginesState::Unknown(why),
                        })),
                        migration: Some(Arc::new(move || migration_for_updates.lock().map(|m| m.running).unwrap_or(false))),
                        phone: Some(Arc::new(crate::update::phone::PluginLine::new(bridge_for_http.host.clone()))),
                    },
                );
                }
                // AI provider store under <data>/ai so it moves with the data dir
                // (like bridge/pairings.json). Holds provider API keys plaintext,
                // guarded by the full/public split — never over the wire.
                let ai_providers_for_http =
                    crate::ai::open_handle(data_dir_for_bridge.join("ai").join("providers.json"));
                // The ChatGPT connector: its OAuth lives in a CODEX_HOME under
                // the data dir, owned by the codex child, not by us.
                let ai_codex_for_http = crate::ai::codex::new_handle(&data_dir_for_bridge);
                // Managed so app exit / update teardown stops any live codex session.
                app_for_http.manage(ai_codex_for_http.clone());
                // Companion trust and its relay. Built here, before serve(),
                // because the plugin host answers `companion.admission` from
                // the SAME identity store the routes administer — two stores
                // would disagree about which phones are trusted.
                let companion_for_http = crate::companion::new_handle(
                    data_dir_for_bridge.clone(),
                    bridge_for_http.plugins.clone(),
                );
                let companion_upstream_for_http = crate::companion::upstream::UpstreamStore::open(
                    data_dir_for_bridge.join("companion").join("relay.json"),
                );
                let link_for_http = if isolated {
                    crate::link::open_handle_without_workers(data_dir_for_bridge.clone())
                } else { crate::link::open_handle(data_dir_for_bridge.clone()) };
                if !isolated {
                // Serve remote-control commands the linked provider queues for
                // this machine. Without it every action a user takes on the
                // provider's website expires as "no desktop picked it up". The
                // guarded dispatcher: a command for a plugin runs only if the
                // relay policy lets the website run it (link/policy.rs).
                crate::link::relay::spawn(
                    link_for_http.clone(),
                    crate::link::ops::relay_dispatcher(
                        registry_for_http.clone(),
                        bridge_for_http.plugins.clone(),
                        bridge_for_http.host.clone(),
                        crate::link::ops::RelayGuard::open(&data_dir_for_bridge),
                    ),
                );
                // Execute the flow runs the account has queued. The other half
                // of the flows lane: without it this desktop reserves runs and
                // then waits for a runtime that may not exist, and every one of
                // them stays queued: a provider's reaper ends the runs that
                // were left running, and leaves a queued one where it is.
                crate::link::flow_runner::spawn(
                    link_for_http.clone(),
                    Some(node_for_http.clone()),
                    // A binding may ask for a connector command once its flow
                    // answers — dial, send the SMS. The plugin's own gate, as
                    // for the relay's commands, but NOT the relay policy: the
                    // provider queues these flows and serves the bindings, so
                    // this is a way in the policy does not cover yet (see
                    // `link::ops::dispatcher`).
                    Some(crate::link::ops::dispatcher(
                        registry_for_http.clone(),
                        bridge_for_http.plugins.clone(),
                        bridge_for_http.host.clone(),
                    )),
                );
                // Answer the sealed chat turns the provider's web app relays.
                // Without it the website cannot encrypt to this machine at all
                // and says the desktop has published no key.
                crate::ai::tunnel::spawn(
                    link_for_http.clone(),
                    crate::ai::tunnel::AiSources {
                        providers: ai_providers_for_http.clone(),
                        codex: ai_codex_for_http.clone(),
                    },
                );
                crate::link::sealed_flows::spawn(link_for_http.clone(), Some(node_for_http.clone()));
                // Let plugin events reach the flows the user built on the
                // provider's site. Without it an Aokie call fires only this
                // desktop's local bindings, and the flow they actually wrote
                // never runs.
                bridge_for_http.host.set_link(link_for_http.clone());
                bridge_for_http.host.set_companion_broker(
                    crate::plugins::CompanionBroker {
                        companion: companion_for_http.clone(),
                        upstream: companion_upstream_for_http.clone(),
                    },
                );
                }
                let endpoint = match reserved_listener {
                    Some(listener) => http::ServerEndpoint::Reserved(listener),
                    None => http::ServerEndpoint::Port(server_port),
                };
                if let Err(e) = http::serve(
                    endpoint,
                    server_bind,
                    config_provider,
                    // GUI: webview-origin auth, plus an OPTIONAL bearer token
                    // (set OAIY_SERVER_TOKEN) so the CLI can drive this companion
                    // without locking out the webview (gui_mode = true below).
                    if isolated { None } else { std::env::var("OAIY_SERVER_TOKEN").ok().filter(|s| !s.is_empty()) },
                    true,
                    registry_for_http,
                    downloads_for_http,
                    python_for_http,
                    catalog_for_http,
                    bridge_for_http,
                    companion_for_http,
                    companion_upstream_for_http,
                    link_for_http,
                    ai_providers_for_http,
                    ai_codex_for_http,
                    node_for_http,
                    updater,
                    crate::auth::AccessSettings::new(access_mode).holding(data_lock),
                )
                .await
                {
                    log::error!("HTTP server exited: {e}");
                    // A log nobody reads is not a report. Without the API this
                    // window is inert — every panel loads forever and nothing
                    // works — so say what happened and stop, rather than
                    // presenting a running app that silently does nothing.
                    report_fatal_server_error(&app_for_dialog, &e.to_string()).await;
                }
            });

            // Periodically reap exited child processes so the UI status
            // flips from "Running" to "Stopped"/"Errored" within a tick.
            // Cheap — walks only services that think they're running or
            // installing, plus the optional Python install/venv job.
            if !isolated {
            let registry_for_reaper = registry.clone();
            let python_for_reaper = python.clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    if let Ok(mut reg) = registry_for_reaper.lock() {
                        reg.reap_exited();
                        // Retry anything whose crash backoff has elapsed.
                        reg.run_scheduled_restarts();
                    }
                    python_for_reaper.reap_exited();
                }
            });

            // Health-probe ticker: every 10s, walk Running services, hit
            // their health URLs out-of-lock, then fold results back in.
            // Catches the case where the process spawned fine but didn't
            // actually bind its port (config error, port collision, etc.)
            // — without this, the UI would happily say "Running" forever.
            let registry_for_health = registry.clone();
            tauri::async_runtime::spawn(async move {
                let client = match reqwest::Client::builder()
                    .no_proxy()
                    .timeout(std::time::Duration::from_secs(3))
                    .build()
                {
                    Ok(c) => c,
                    Err(e) => {
                        log::warn!("health: client build failed: {e}");
                        return;
                    }
                };
                loop {
                    tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                    let targets =
                        match registry_for_health.lock() {
                            Ok(r) => r.health_targets(),
                            Err(_) => continue,
                        };
                    if targets.is_empty() {
                        continue;
                    }
                    let mut results = Vec::with_capacity(targets.len());
                    for target in targets {
                        results.push(target.check(&client).await);
                    }
                    if let Ok(mut r) = registry_for_health.lock() {
                        r.apply_health_results(&results);
                    }
                }
            });

            }
            // Build the tray icon + menu. tray::setup hides the main
            // window on close so OAIY Desktop stays alive in the tray.
            tray::setup(app)?;
            // The window opens with OAIY (it is hidden until now so it first
            // appears laid out). `--hidden` starts it in the tray only, for a
            // start with Windows.
            if !std::env::args().any(|a| a == "--hidden") {
                crate::tray::show_main(app.handle());
            }

            // The agent runs from the start, hidden until its page is shown:
            // texts and calls are answered whatever the window shows. (On a
            // Mac and Linux its page is served from a port of its own, held first.)
            if !isolated {
                crate::embed::serve_agent_over_http(app.handle());
                crate::embed::preload(app.handle());
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            // Hide-on-close instead of quit. The window can be reopened
            // from the tray menu. Quit lives explicitly under tray > Quit.
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(context)
        .expect("error building tauri application")
        .run(|app_handle, event| {
            match event {
                // Keep the app alive only for the IMPLICIT exit (last window
                // closed => code is None) so it stays in the tray. An EXPLICIT
                // app.exit()/app.restart() carries Some(code) and MUST pass through
                // — otherwise tray > Quit and the packaged restart become no-ops and
                // the RunEvent::Exit arm below (which runs stop_all) never fires,
                // orphaning every running service.
                RunEvent::ExitRequested { code, api, .. } => {
                    if code.is_none() {
                        api.prevent_exit();
                    }
                }
                // Clicking the Dock icon, or opening OAIY.app again, while its window is hidden (closing it only hides it):
                // the window comes back, as it does from the tray.
                #[cfg(target_os = "macos")]
                RunEvent::Reopen { has_visible_windows, .. } => {
                    if !has_visible_windows {
                        crate::tray::show_main(app_handle);
                    }
                }
                // On real Exit (tray > Quit, or programmatic app.exit),
                // stop every running service so we don't leak orphaned
                // processes. Done synchronously — the user just clicked
                // Quit and is waiting; a few hundred ms is fine.
                RunEvent::Exit => {
                    // The same stop an update makes before it hands over to the installer
                    // (update::install), in this order: the engines this desktop started
                    // (their model servers are children); the warm script host, one Node
                    // child that exits on a line (a plugin event arriving during the stops
                    // below must not start another); the plugins, lighter to stop than model
                    // servers (one holding hardware, Aokie's dongle, should get its graceful
                    // shutdown before anything slow runs); then the services.
                    crate::update::gui::stop_on_exit(app_handle);
                }
                _ => {}
            }
        });
}
} // mod gui

// Debug builds simulate plugin hardware by default. An explicit local override
// lets developers exercise a real device without changing release profiles.
fn plugin_development_mode(value: Option<&str>, debug_build: bool) -> bool {
    match value.map(str::trim) {
        Some("0" | "false") => false,
        Some("1" | "true") => true,
        None => debug_build,
        // A typo must never unexpectedly enable real hardware.
        Some(_) => true,
    }
}

#[cfg(test)]
mod dashboard_port {
    use super::{dashboard_launch_script, DESKTOP_PORT};

    #[test]
    fn a_dashboard_is_told_a_port_that_is_not_the_default() {
        assert_eq!(dashboard_launch_script(DESKTOP_PORT), None);
        let script = dashboard_launch_script(17974).unwrap();
        // The contract `src/nativeLaunch.ts` reads: exactly these fields, and nothing the page could change.
        assert!(script.contains("Object.defineProperty(window, '__OAIY_DESKTOP_LAUNCH__'"));
        assert!(script.contains("Object.freeze({version: 1, isolated: false, apiPort: 17974})"));
        assert!(script.contains("writable: false, configurable: false"));
    }
}

#[cfg(test)]
mod plugin_mode_tests {
    #[test]
    fn hardware_mode_requires_an_explicit_valid_override_in_debug() {
        use super::plugin_development_mode as mode;
        assert!(mode(None, true));
        assert!(!mode(None, false));
        assert!(!mode(Some("0"), true));
        assert!(!mode(Some("false"), true));
        assert!(mode(Some("true"), false));
        assert!(mode(Some("typo"), false));
    }
}

/// Build the bridge state both binaries share: ledger, plugin registry + host,
/// trigger store, flow store — and start the flow worker.
///
/// One constructor rather than two hand-rolled blocks, because the two binaries
/// drifting apart here means "works in the GUI, broken headless" (or vice
/// versa), which is the least-tested path by definition.
pub fn build_bridge_state(
    plugins_root: std::path::PathBuf,
    data_dir: std::path::PathBuf,
    device_id: String,
    // Resolves the Node runtime the bundled CLI runs under.
    node: Option<crate::services::node_runtime::NodeHandle>,
) -> bridge::BridgeState {
    // Durable: runs survive a restart, and a run left mid-execution is finalised
    // on reload so a standalone consumer (no ledger of its own) always gets a
    // terminal answer. Under <data>/bridge/ so it moves with a relocated data dir.
    let ledger = bridge::ledger::open_handle(data_dir.join("bridge").join("ledger.jsonl"));
    let plugins = plugins::registry::new_handle(plugins_root);
    let triggers: plugins::TriggerStoreHandle = std::sync::Arc::new(std::sync::Mutex::new(
        plugins::TriggerStore::load(data_dir.join("triggers.json")),
    ));
    // Durable alongside the ledger: an event shed at 3am must still be there in
    // the morning, which is the entire failure this queue exists to fix.
    let dead = bridge::deadletters::open_handle(
        data_dir.join("bridge").join("deadletters.jsonl"),
    );
    let make_host = if crate::isolated::active() {
        plugins::PluginHost::assemble
    } else { plugins::PluginHost::new };
    let host = make_host(
        plugins.clone(),
        ledger.clone(),
        triggers,
        dead.clone(),
        env!("CARGO_PKG_VERSION").to_string(),
        plugin_development_mode(std::env::var("OAIY_PLUGIN_DEV_MODE").ok().as_deref(), cfg!(debug_assertions)),
    );
    // The warm script host runs the bundled CLI as `script --serve`, under Node
    // — and a packaged install cannot assume one is on PATH. Same handle the
    // flow worker below is given, so the two lanes that reach the engine cannot
    // resolve differently on the same machine.
    bridge::ScriptHost::global().set_node_runtime(node.clone());
    let flows = std::sync::Arc::new(bridge::FlowStore::new(data_dir.join("flows")));
    // The examples OAIY ships, in the person's flows the first time (the editor shows them from there).
    flows.seed_examples();
    // Durable pairing tokens under <data>/bridge, so a paired consumer stays
    // paired across restarts.
    let pairing = bridge::pairing::open_handle(data_dir.join("bridge").join("pairings.json"));
    // The worker owns nothing the state needs back; its stop flag is dropped
    // deliberately — it runs for the process lifetime, and the ledger being
    // in-memory means there is nothing to hand over on exit.
    if !crate::isolated::active() {
        std::thread::spawn(bridge::worker::sweep_scratch);
        let _ = bridge::Worker::start(ledger.clone(), flows.clone(), device_id.clone(), node.clone());
    }
    bridge::BridgeState {
        ledger,
        dead,
        plugins,
        host,
        flows,
        pairing,
        device_id,
        node,
    }
}

/// A stable per-install device id (the headless server's, and the one a desktop already in use keeps: see `kept_device_id`).
///
/// Derived from the data dir path rather than minted per launch: a consumer
/// reads `deviceId` to attribute runs to a machine, and a fresh id every restart
/// would make one PC look like an endless stream of new devices in run history.
/// Hashed rather than sent raw because the path contains the OS username.
pub fn stable_device_id(data_dir: &std::path::Path) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    data_dir.to_string_lossy().to_lowercase().hash(&mut h);
    format!("dev_{:016x}", h.finish())
}

#[cfg(all(test, feature = "gui"))]
mod config_pointer_tests {
    use super::gui::config_obj_for_change;
    use crate::secret_file::testing::TempDir;

    #[test]
    fn a_change_starts_from_the_keys_already_there_in_either_encoding() {
        let dir = TempDir::new("pointer-keys");
        let p = dir.0.join("desktop-config.json");
        std::fs::write(&p, r#"{"dataDir":"/Volumes/Data/OAIY","serverPort":17980}"#).unwrap();
        assert_eq!(config_obj_for_change(&p).unwrap().len(), 2);
        // Windows PowerShell's `>` writes UTF-16 with a byte order mark: the same keys.
        let mut utf16 = vec![0xFF, 0xFE];
        utf16.extend(r#"{"dataDir":"D:\\OAIY"}"#.encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&p, utf16).unwrap();
        assert_eq!(config_obj_for_change(&p).unwrap().get("dataDir").and_then(|v| v.as_str()), Some("D:\\OAIY"));
        std::fs::remove_file(&p).unwrap();
        assert!(config_obj_for_change(&p).unwrap().is_empty(), "no file: no keys");
    }

    #[test]
    fn a_file_that_is_not_an_object_is_kept_aside_before_it_is_written_over() {
        let dir = TempDir::new("pointer-typo");
        let p = dir.0.join("desktop-config.json");
        let typo = r#"{"dataDir":"/Volumes/Data/OAIY", "serverPort": 17980,,}"#;
        std::fs::write(&p, typo).unwrap();
        assert!(config_obj_for_change(&p).unwrap().is_empty());
        let aside = p.with_file_name(format!("{}.corrupt", p.file_name().unwrap().to_string_lossy()));
        assert_eq!(std::fs::read_to_string(aside).unwrap(), typo, "what was in it is kept");
    }

    /// `window_token` hands the dashboard's key to the dashboard's own page and to nothing else its webview could be
    /// showing: the bundled page's address on each system, or in a development build the dev server's.
    #[test]
    fn the_windows_token_is_for_the_dashboards_own_page_and_no_other_address() {
        use super::gui::dashboard_origin;
        let url = |s: &str| s.parse::<tauri::Url>().unwrap();
        // The bundled page: Windows (WebView2 serves the `tauri` scheme as a `.localhost` name), a Mac and Linux.
        for (address, origin) in [
            ("http://tauri.localhost/", "http://tauri.localhost"),
            ("http://tauri.localhost/index.html?x=1#top", "http://tauri.localhost"),
            ("https://tauri.localhost/", "https://tauri.localhost"),
            ("tauri://localhost", "tauri://localhost"),
            ("tauri://localhost/index.html", "tauri://localhost"),
        ] {
            assert_eq!(dashboard_origin(&url(address), None).as_deref(), Some(origin), "{address}");
        }
        // Anything else `main` could be made to show: the embedded pages' addresses (local addresses to Tauri too),
        // a web server answering the dashboard's name on a port of its own, look-alikes, and any other site.
        let dev = url("http://localhost:17973");
        for address in [
            "http://oaiy.localhost/",
            "http://oaiyflows.localhost/",
            "oaiy://localhost/",
            "oaiyflows://localhost/",
            "http://127.0.0.1:17974/",
            "http://tauri.localhost:8080/",
            "http://tauri.localhost.evil.example/",
            "http://x.tauri.localhost/",
            "tauri://evil.example/",
            "tauri://localhost:8080/",
            "https://oaiy.com/",
            "http://127.0.0.1:17972/api/health",
            "http://localhost:17973/",
            "about:blank",
            "data:text/html,hi",
        ] {
            assert_eq!(dashboard_origin(&url(address), None), None, "{address}");
        }
        // A development build's page is the dev server's (`devUrl`), at that address exactly.
        assert_eq!(dashboard_origin(&url("http://localhost:17973/"), Some(&dev)).as_deref(), Some("http://localhost:17973"));
        assert_eq!(dashboard_origin(&url("http://localhost:17973/src/main.tsx"), Some(&dev)).as_deref(), Some("http://localhost:17973"));
        for address in ["http://localhost:17974/", "http://localhost/", "https://localhost:17973/", "http://127.0.0.1:17973/", "http://localhost.evil.example:17973/", "http://oaiy.localhost/"] {
            assert_eq!(dashboard_origin(&url(address), Some(&dev)), None, "{address}");
        }
        assert_eq!(dashboard_origin(&url("http://tauri.localhost/"), Some(&dev)).as_deref(), Some("http://tauri.localhost"));
    }

    #[test]
    fn validate_external_url_allows_multi_param_oauth_and_rejects_unsafe_inputs() {
        use super::gui::validate_external_url;

        let oauth = "https://provider.example.com/oauth/authorize?response_type=code&client_id=oaiy-desktop&redirect_uri=http%3A%2F%2F127.0.0.1%3A54321%2Fcb&state=s123&code_challenge=abc_1-2&code_challenge_method=S256";
        assert_eq!(validate_external_url(oauth).unwrap(), oauth);
        assert_eq!(
            validate_external_url("http://127.0.0.1:8080/login?a=1&b=2").unwrap(),
            "http://127.0.0.1:8080/login?a=1&b=2"
        );

        for bad in [
            "",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "mailto:user@example.com",
            "ftp://example.com/file",
            "https://",
            "http:///no-host",
            "https://example.com/a b",
            "https://example.com/?a=1\n",
            "https://example.com/?a=1\r\n",
            "https://example.com/?a=1\0",
            "https://example.com/?a=\"b\"",
        ] {
            assert!(
                validate_external_url(bad).is_err(),
                "expected validate_external_url to reject {bad:?}"
            );
        }
    }
}
