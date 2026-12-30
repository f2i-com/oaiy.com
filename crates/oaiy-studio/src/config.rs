//! The studio's one configuration file, `oaiy-studio.json`, kept beside the
//! executable so a copied folder is a complete, portable install.
//!
//! The configuration stays a JSON tree (the UI edits it whole and saves it back);
//! [`validate`] is the contract every save passes, and the typed getters below
//! read what the supervisors need from it. Relative paths are relative to the
//! file's own directory.

use crate::util::{bool_or, int_or, str_or};
use oaiy_engine::json::Json;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const FILE_NAME: &str = "oaiy-studio.json";

/// What a gateway route serves.
pub const TARGETS: [&str; 17] = ["chat", "completions", "omni", "models", "images", "edits", "videos", "health", "files", "discovery", "speech", "voices", "music", "sound", "model3d", "background", "upscale"];
/// The request/response dialect a route speaks. `openai` is the OpenAI API;
/// `OAIY` is oaiy-llm-server's own asynchronous media job API (what coder-cli uses).
pub const SPECS: [&str; 2] = ["openai", "oaiy"];
pub const MEMORY: [&str; 4] = ["auto", "gpu", "ram", "ssd"];
pub const VIDEO_FAMILIES: [&str; 3] = ["ltx-2.3", "ltx-2.5", "minimax-h3"];
pub const IMAGE_ARCHITECTURES: [&str; 8] = ["qwen-image", "sdxl", "flux2-klein-4b", "flux3-klein", "moss-image", "ming-image", "minimax-h3-image", "ideogram-4.6"];
/// How media jobs share GPUs with the LLM: `auto` pauses the LLM only when the
/// media device is one of its devices; `pause_llm` always; `coexist` never.
pub const LLM_POLICIES: [&str; 3] = ["auto", "pause_llm", "coexist"];

pub const DEFAULT: &str = r#"{
  "ui": { "host": "127.0.0.1", "port": 7860, "open": "app" },
  "gateway": {
    "host": "127.0.0.1",
    "port": 8080,
    "api_key": "",
    "public_url": "",
    "cors_origins": ["https://oaiy.com", "http://localhost:5317", "http://127.0.0.1:5317", "http://oaiyagent.localhost", "oaiyagent://localhost", "http://oaiy.localhost", "oaiy://localhost"],
    "origins_version": 2,
    "routes_version": 9,
    "routes": [
      { "path": "/v1/chat/completions", "method": "POST", "target": "chat", "spec": "openai", "enabled": true },
      { "path": "/v1/completions", "method": "POST", "target": "completions", "spec": "openai", "enabled": true },
      { "path": "/v1/omni/sessions", "method": "POST", "target": "omni", "spec": "openai", "enabled": true },
      { "path": "/v1/models", "method": "GET", "target": "models", "spec": "openai", "enabled": true },
      { "path": "/v1/images/generations", "method": "POST", "target": "images", "spec": "openai", "enabled": true },
      { "path": "/v1/images/edits", "method": "POST", "target": "edits", "spec": "openai", "enabled": true },
      { "path": "/v1/videos", "method": "POST", "target": "videos", "spec": "openai", "enabled": true },
      { "path": "/v1/audio/speech", "method": "POST", "target": "speech", "spec": "openai", "enabled": true },
      { "path": "/v1/audio/voices", "method": "GET", "target": "voices", "spec": "openai", "enabled": true },
      { "path": "/v1/audio/music", "method": "POST", "target": "music", "spec": "openai", "enabled": true },
      { "path": "/v1/audio/sound_effects", "method": "POST", "target": "sound", "spec": "openai", "enabled": true },
      { "path": "/v1/3d/models", "method": "POST", "target": "model3d", "spec": "openai", "enabled": true },
      { "path": "/v1/images/background_removal", "method": "POST", "target": "background", "spec": "openai", "enabled": true },
      { "path": "/v1/images/upscale", "method": "POST", "target": "upscale", "spec": "openai", "enabled": true },
      { "path": "/files", "method": "GET", "target": "files", "spec": "openai", "enabled": true },
      { "path": "/health", "method": "GET", "target": "health", "spec": "openai", "enabled": true },
      { "path": "/v1/discovery", "method": "GET", "target": "discovery", "spec": "openai", "enabled": true }
    ]
  },
  "privacy": { "incognito": false },
  "plugins": { "enabled": true, "dir": "plugins", "disabled": [] },
  "downloads": { "dir": "", "hf_token": "", "curl": "" },
  "llm": {
    "enabled": true,
    "autostart": false,
    "pinned": false,
    "server": "oaiy-llm-server",
    "server_webgpu": "oaiy-llm-server-webgpu",
    "backend": "auto",
    "webgpu_gb": null,
    "default_model": "",
    "models": [],
    "devices": [],
    "ctx": 0,
    "ram_gb": 0,
    "cpu_threads": null,
    "vram_headroom_gb": 2,
    "thinking": false,
    "max_tokens": 8192,
    "temperature": 0.6,
    "top_p": 0.95,
    "prompt_cache": true,
    "prompt_cache_gb": 4,
    "park_gb": null,
    "vision": true,
    "idle_stop_minutes": 0,
    "extra_args": []
  },
  "media": {
    "worker": "oaiy-media",
    "output_dir": "outputs",
    "device": 0,
    "llm_policy": "auto",
    "resume_llm": true,
    "keep_jobs": 200,
    "keep_minutes": 2,
    "image": {
      "enabled": true,
      "default_model": "",
      "default_edit_model": "",
      "memory": "auto",
      "ram_gb": 32,
      "vram_gb": null,
      "models": {}
    },
    "video": {
      "enabled": true,
      "default_model": "",
      "memory": "auto",
      "ram_gb": 48,
      "vram_gb": null,
      "ffmpeg": "ffmpeg",
      "fps": 24,
      "models": {}
    },
    "speech": {
      "enabled": true,
      "default_model": "",
      "voices_dir": "voices",
      "models": {}
    },
    "music": {
      "enabled": true,
      "default_model": "",
      "memory": "auto",
      "ram_gb": 48,
      "vram_gb": null,
      "models": {}
    },
    "sound": {
      "enabled": true,
      "default_model": "",
      "models": {}
    },
    "model3d": {
      "enabled": true,
      "default_model": "",
      "models": {}
    },
    "picture": {
      "enabled": true,
      "background": "",
      "upscaler": ""
    },
    "faceage": {
      "enabled": true,
      "model": "",
      "detector": ""
    }
  }
}"#;

pub fn default_json() -> Json {
    Json::parse(DEFAULT.as_bytes()).expect("the built-in default configuration is valid JSON")
}

/// Fill anything `v` lacks from `defaults`, recursively for objects. Arrays and
/// scalars that are present are the user's and are kept as they are.
pub fn merge_defaults(v: &mut Json, defaults: &Json) {
    let (Json::Obj(fields), Json::Obj(base)) = (v, defaults) else { return };
    for (key, default) in base {
        match fields.iter_mut().find(|(k, _)| k == key) {
            Some((_, value)) => merge_defaults(value, default),
            None => fields.push((key.clone(), default.clone())),
        }
    }
}

/// The routes of a file [`upgrade_routes`] leaves out, in words: a later OAIY's, or one whose target was mistyped, whose
/// path answers 404 from then on.
fn routes_left_out(v: &Json) -> Vec<String> {
    let routes = v.get("gateway").and_then(|g| g.get("routes")).and_then(Json::as_array).unwrap_or(&[]);
    routes.iter().filter(|r| !TARGETS.contains(&str_or(r, "target", ""))).map(|r| {
        format!("the route {} {} is left out: its target {:?} is not one of {}", str_or(r, "method", "POST"), str_or(r, "path", ""), str_or(r, "target", ""), TARGETS.join(", "))
    }).collect()
}

/// Routes for targets added after a file was written (`routes_version` records
/// which it has seen). Returns whether anything changed.
pub fn upgrade_routes(v: &mut Json) -> bool {
    /// The target each routes_version introduced.
    const ADDED: [(i64, &str); 10] = [(2, "edits"), (3, "discovery"), (4, "speech"), (4, "voices"), (5, "music"), (6, "sound"), (7, "model3d"), (8, "background"), (8, "upscale"), (9, "omni")];
    const VERSION: i64 = 9;
    let Json::Obj(top) = v else { return false };
    let Some((_, gateway)) = top.iter_mut().find(|(k, _)| k == "gateway") else { return false };
    let mut changed = false;
    // Prune any obsolete non-core targets (e.g. routes now served dynamically by schemaVersion 5 plugins).
    if let Json::Obj(fields) = gateway {
        if let Some((_, Json::Arr(routes))) = fields.iter_mut().find(|(k, _)| k == "routes") {
            let before = routes.len();
            routes.retain(|r| TARGETS.contains(&str_or(r, "target", "")));
            if routes.len() != before {
                changed = true;
            }
        }
    }
    let from = int_or(gateway, "routes_version", 1);
    if from > VERSION {
        // (a later OAIY's file, or a development build's: what it had that this one does not is pruned above, so the
        // file is said to be at this version, or the routes the later one added would not be offered again)
        crate::util::set(gateway, "routes_version", Json::Int(VERSION));
        return true;
    }
    if from == VERSION {
        return changed;
    }
    let defaults = default_json();
    let new_targets: Vec<&str> = ADDED.iter().filter(|(v, _)| *v > from).map(|(_, t)| *t).collect();
    let added: Vec<Json> = defaults.get("gateway").and_then(|g| g.get("routes")).and_then(Json::as_array).unwrap_or(&[]).iter()
        .filter(|r| new_targets.contains(&str_or(r, "target", ""))).cloned().collect();
    if let Json::Obj(fields) = gateway {
        if let Some((_, Json::Arr(routes))) = fields.iter_mut().find(|(k, _)| k == "routes") {
            for route in added {
                let target = str_or(&route, "target", "").to_string();
                let taken = routes.iter().any(|r| str_or(r, "target", "") == target || str_or(r, "path", "") == str_or(&route, "path", ""));
                if !taken {
                    routes.push(route);
                }
            }
        }
        match fields.iter_mut().find(|(k, _)| k == "routes_version") {
            Some((_, n)) => *n = Json::Int(VERSION),
            None => fields.push(("routes_version".into(), Json::Int(VERSION))),
        }
    }
    true
}

/// Browser apps allowed by default (`gateway.cors_origins`): OAIY on
/// the web, served on this machine (`npm start`, port 5317), and as the desktop
/// app (its own scheme: on Windows, then on macOS and Linux); and the agent in
/// OAIY's own window (its `oaiy` scheme).
pub const COMPANION_ORIGINS: [&str; 7] = ["https://oaiy.com", "http://localhost:5317", "http://127.0.0.1:5317", "http://oaiyagent.localhost", "oaiyagent://localhost", "http://oaiy.localhost", "oaiy://localhost"];

/// The agent in OAIY's own window: offered once to files from before version 3.
const OAIY_WINDOW_ORIGINS: [&str; 2] = ["http://oaiy.localhost", "oaiy://localhost"];

/// The agent in OAIY's own window on a Mac or Linux, which serves it from a port of its own on this computer (WebKit
/// gives a page on a scheme of its own no shared memory, and WebKitGTK no cross-origin isolation, both of which the
/// agent's code sandbox blocks on: OAIY Desktop's `embed.rs`). Offered once to files from before version 4 on a Mac,
/// and before version 5 on Linux.
pub const AGENT_HTTP_ORIGIN: &str = "http://127.0.0.1:17974";

/// Whether OAIY's window serves the agent from [`AGENT_HTTP_ORIGIN`] on this system, and the `origins_version` from
/// which a file has been offered it here.
const AGENT_HTTP_ORIGIN_SINCE: Option<i64> = if cfg!(target_os = "macos") {
    Some(4)
} else if cfg!(target_os = "linux") {
    Some(5)
} else {
    None
};

/// The OAIY web app and standalone OAIY Agent desktop shell: offered once to
/// files from before version 6.
const OAIY_AGENT_ORIGINS: [&str; 3] = ["https://oaiy.com", "http://oaiyagent.localhost", "oaiyagent://localhost"];

/// The desktop app's origins in the first `origins_version`: Tauri's shared
/// ones, which every Tauri app has. Version 2 names OAIY Agent's own scheme.
const SHARED_TAURI_ORIGINS: [(&str, &str); 2] = [("http://tauri.localhost", "http://oaiyagent.localhost"), ("tauri://localhost", "oaiyagent://localhost")];

/// Companion origins for files written before they were defaults
/// (`origins_version` records that they were offered once, so an origin the
/// user removes stays removed). A file at version 1 has Tauri's shared origins
/// swapped for the desktop app's own; one before version 3 gains OAIY's window,
/// one before version 4 on a Mac, or 5 on Linux, OAIY's window there
/// ([`AGENT_HTTP_ORIGIN`]), and one before version 6 gains OAIY Agent's origins.
/// Returns whether anything changed.
pub fn upgrade_origins(v: &mut Json) -> bool {
    // (7 was a development build's, so the next version is 8: a file of its would miss another 7)
    const VERSION: i64 = 6;
    let Json::Obj(top) = v else { return false };
    let Some((_, gateway)) = top.iter_mut().find(|(k, _)| k == "gateway") else { return false };
    let from = int_or(gateway, "origins_version", 0);
    if from >= VERSION {
        return false;
    }
    let Json::Obj(fields) = gateway else { return false };
    let has = |origins: &[Json], origin: &str| origins.iter().any(|o| o.as_str().is_some_and(|s| s.trim_end_matches('/').eq_ignore_ascii_case(origin)));
    // A file without the list gets the defaults' list when they are filled in.
    if let Some((_, Json::Arr(origins))) = fields.iter_mut().find(|(k, _)| k == "cors_origins") {
        if !origins.iter().any(|o| o.as_str() == Some("*")) {
            if from == 0 {
                for origin in COMPANION_ORIGINS {
                    if !has(origins, origin) {
                        origins.push(Json::str(origin));
                    }
                }
            } else {
                if from < 3 {
                    if from == 1 {
                        for (shared, own) in SHARED_TAURI_ORIGINS {
                            let at = origins.iter().position(|o| o.as_str().is_some_and(|s| s.trim_end_matches('/').eq_ignore_ascii_case(shared)));
                            if let Some(i) = at {
                                if has(origins, own) {
                                    origins.remove(i);
                                } else {
                                    origins[i] = Json::str(own);
                                }
                            }
                        }
                    }
                    for origin in OAIY_WINDOW_ORIGINS {
                        if !has(origins, origin) {
                            origins.push(Json::str(origin));
                        }
                    }
                }
                if from < 6 {
                    for origin in OAIY_AGENT_ORIGINS {
                        if !has(origins, origin) {
                            origins.push(Json::str(origin));
                        }
                    }
                }
            }
            if AGENT_HTTP_ORIGIN_SINCE.is_some_and(|since| from < since) && !has(origins, AGENT_HTTP_ORIGIN) {
                origins.push(Json::str(AGENT_HTTP_ORIGIN));
            }
        }
    }
    match fields.iter_mut().find(|(k, _)| k == "origins_version") {
        Some((_, n)) => *n = Json::Int(VERSION),
        None => fields.push(("origins_version".into(), Json::Int(VERSION))),
    }
    true
}

/// Where the configuration lives: `--config`, else beside the executable.
pub fn default_path() -> PathBuf {
    exe_dir().join(FILE_NAME)
}

pub fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// `llm.backend` of a file the CUDA build wrote: `cuda` is `auto` now (the GPU, through WebGPU), so a studio that
/// was set to it still starts, and its settings page shows what it runs on. Returns whether anything changed.
pub fn upgrade_backend(v: &mut Json) -> bool {
    let Json::Obj(top) = v else { return false };
    let Some((_, Json::Obj(llm))) = top.iter_mut().find(|(k, _)| k == "llm") else { return false };
    match llm.iter_mut().find(|(k, _)| k == "backend") {
        Some((_, backend)) if backend.as_str() == Some("cuda") => {
            *backend = Json::str("auto");
            true
        }
        _ => false,
    }
}

/// Read the file (creating it with defaults when it does not exist yet).
pub fn load(path: &Path) -> Result<Json, String> {
    if !path.exists() {
        let mut v = default_json();
        upgrade_origins(&mut v);
        save(path, &v)?;
        return Ok(v);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut v = Json::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    // Before the defaults fill in, so a file without `routes_version` is seen as old.
    for why in routes_left_out(&v) {
        eprintln!("oaiy-studio: {}: {why}", path.display());
    }
    let upgraded = upgrade_routes(&mut v);
    let upgraded = upgrade_origins(&mut v) || upgraded;
    let was_cuda = upgrade_backend(&mut v);
    if was_cuda {
        eprintln!("oaiy-studio: {}: llm.backend was cuda; there is no CUDA build any more, so it is auto now (the GPU, through WebGPU)", path.display());
    }
    let upgraded = upgraded || was_cuda;
    merge_defaults(&mut v, &default_json());
    let relaxed = forget_bad_egpu_ctx(&mut v);
    if relaxed {
        eprintln!("oaiy-studio: {}: a model's egpu_ctx under 512 tokens (an older studio's \"the default\") is the default now", path.display());
    }
    let retired = video_families_as_they_run(&mut v);
    for name in &retired {
        eprintln!("oaiy-studio: {}: video model {name}: its family is ltx-2.3 now, the LTX 2.3 path it already ran on", path.display());
    }
    if upgraded || relaxed || !retired.is_empty() {
        save(path, &v)?;
    }
    // A Hugging Face token no token could be (one saved before tokens were checked) is not used, rather than the
    // studio not starting for it: checked strictly only when the settings are saved.
    let bad_token = v.get("downloads").and_then(|d| d.get("hf_token")).and_then(Json::as_str).is_some_and(|t| crate::models::downloads::check_token(t.trim()).is_err());
    if bad_token {
        if let Some(mut d) = v.get("downloads").cloned() {
            crate::util::set(&mut d, "hf_token", Json::str(""));
            crate::util::set(&mut v, "downloads", d);
        }
        eprintln!("oaiy-studio: {}: downloads.hf_token has characters no token has, so it is not used: set it again in Get models", path.display());
    }
    for why in set_aside_what_fails(&mut v).map_err(|e| format!("{}: {e}", path.display()))? {
        eprintln!("oaiy-studio: {}: set aside (kept in the file, not used): {why}", path.display());
    }
    Ok(v)
}

/// The key the settings in use keep their set-aside entries under ([`set_aside_what_fails`]): never in the file, which
/// keeps each entry where it was ([`save`] puts them back).
pub const SET_ASIDE: &str = "set_aside";

/// Each model entry the check refuses ([`validate`]), taken out of the settings in use and kept under [`SET_ASIDE`]
/// with why, so that one entry (a model an update no longer takes as it is, a part that went missing) does not stop
/// every engine starting: the rest are used, and a default that named it falls back to none. Settings that are wrong
/// as a whole (a port, a key, a section) are still refused. The file is not changed: the entry stays where it is, and
/// is used again once it checks (fixed by hand, or an update that takes it). What was set aside, in words.
pub fn set_aside_what_fails(v: &mut Json) -> Result<Vec<String>, String> {
    let mut whys = Vec::new();
    // (each pass sets one entry aside; a configuration has some tens at most)
    for _ in 0..256 {
        let Err(e) = validate(v) else { return Ok(whys) };
        let Some(place) = failing_entry(v, &e) else { return Err(e) };
        let (at, entry) = match place {
            Failing::Model { at, name } => match take_model(v, &at, &name) {
                Some(entry) => (at, entry),
                None => return Err(e),
            },
            Failing::Default { at } => match take_default(v, &at) {
                Some(entry) => (at, entry),
                None => return Err(e),
            },
        };
        let mut aside = match v.get(SET_ASIDE) {
            Some(Json::Arr(list)) => list.clone(),
            _ => Vec::new(),
        };
        aside.push(Json::obj([("at", Json::str(at)), ("entry", entry), ("why", Json::str(e.clone()))]));
        crate::util::set(v, SET_ASIDE, Json::Arr(aside));
        whys.push(e);
    }
    Err("too many entries fail the check to set them aside".into())
}

/// What [`validate`]'s message `e` is about, where it is one entry: a model (its section, its name), or a default
/// naming a model that is not there.
enum Failing {
    Model { at: String, name: String },
    Default { at: String },
}

fn failing_entry(v: &Json, e: &str) -> Option<Failing> {
    // (the messages name an entry so: "<kind> model <name>[: ...| needs ...| is listed twice]", "model <name>: ...",
    // "llm.models[<i>]...")
    let named = |prefix: &str| -> Option<String> {
        let rest = e.strip_prefix(prefix)?;
        let end = rest.find([':', ' ']).unwrap_or(rest.len());
        Some(rest[..end].to_string()).filter(|n| !n.is_empty())
    };
    for (prefix, at) in [("image model ", "media.image.models"), ("video model ", "media.video.models"), ("speech model ", "media.speech.models"), ("music model ", "media.music.models"), ("sound model ", "media.sound.models"), ("3D model ", "media.model3d.models")] {
        if let Some(name) = named(prefix) {
            return Some(Failing::Model { at: at.into(), name });
        }
    }
    if let Some(name) = named("llm model ").or_else(|| named("model ")) {
        return Some(Failing::Model { at: "llm.models".into(), name });
    }
    if let Some(i) = e.strip_prefix("llm.models[").and_then(|r| r.split(']').next()).and_then(|i| i.parse::<usize>().ok()) {
        // (a name the check refuses: taken out by its place, under the name it has)
        let name = v.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).and_then(|m| m.get(i)).map_or(String::new(), |m| format!("#{i}:{}", str_or(m, "name", "")));
        return Some(Failing::Model { at: "llm.models".into(), name });
    }
    for at in ["llm.default_model", "llm.egpu.fallback_model", "media.image.default_model", "media.image.default_edit_model", "media.video.default_model", "media.speech.default_model", "media.music.default_model", "media.sound.default_model", "media.model3d.default_model"] {
        if e.starts_with(&format!("{at} ")) {
            return Some(Failing::Default { at: at.into() });
        }
    }
    None
}

/// The object at a dotted path, to change.
fn at_mut<'a>(v: &'a mut Json, path: &[&str]) -> Option<&'a mut Json> {
    let mut here = v;
    for key in path {
        let Json::Obj(fields) = here else { return None };
        here = &mut fields.iter_mut().find(|(k, _)| k == key)?.1;
    }
    Some(here)
}

/// The model `name` taken out of the section at `at` (an array of models with names, or an object of them by name),
/// as `{name, model, index, twice}`; the last of two by one name (the one the check refuses), and `#<i>:` names one by
/// place. `twice`: another of its name is still there (it goes back beside it all the same).
fn take_model(v: &mut Json, at: &str, name: &str) -> Option<Json> {
    let path: Vec<&str> = at.split('.').collect();
    let (key, index, model, twice) = match at_mut(v, &path)? {
        Json::Arr(models) => {
            let index = match name.strip_prefix('#').and_then(|r| r.split(':').next()).and_then(|i| i.parse::<usize>().ok()) {
                Some(i) if i < models.len() => i,
                _ => models.iter().rposition(|m| str_or(m, "name", "") == name)?,
            };
            let model = models.remove(index);
            let key = str_or(&model, "name", "").to_string();
            let twice = models.iter().any(|m| str_or(m, "name", "") == key);
            (key, index, model, twice)
        }
        Json::Obj(models) => {
            let index = models.iter().position(|(k, _)| k == name)?;
            let (key, model) = models.remove(index);
            let twice = models.iter().any(|(k, _)| *k == key);
            (key, index, model, twice)
        }
        _ => return None,
    };
    Some(Json::obj([("name", Json::str(key)), ("index", Json::Int(index as i64)), ("model", model), ("twice", Json::Bool(twice))]))
}

/// A default at `at` (`section.key`) that names a model set aside, emptied (the section's first, or none, is then
/// used), as `{value}`.
fn take_default(v: &mut Json, at: &str) -> Option<Json> {
    let (section, key) = at.rsplit_once('.')?;
    let path: Vec<&str> = section.split('.').collect();
    let Json::Obj(fields) = at_mut(v, &path)? else { return None };
    let (_, value) = fields.iter_mut().find(|(k, _)| k == key)?;
    let was = std::mem::replace(value, Json::str(""));
    Some(Json::obj([("value", was)]))
}

/// `v` as the file keeps it: each entry set aside ([`SET_ASIDE`]) back where it was (a model in its section, where no
/// model of its name is there now, or one listed twice in the file is; a default where it is still empty), and the
/// key itself gone.
pub fn with_set_aside_restored(v: &Json) -> Json {
    let mut out = v.clone();
    let Some(Json::Arr(aside)) = v.get(SET_ASIDE).cloned() else { return out };
    if let Json::Obj(fields) = &mut out {
        fields.retain(|(k, _)| k != SET_ASIDE);
    }
    // (in the order they were set aside, backwards: each goes back to the place it had then)
    for item in aside.iter().rev() {
        let at = str_or(item, "at", "");
        let Some(entry) = item.get("entry") else { continue };
        if let Some(model) = entry.get("model") {
            let name = str_or(entry, "name", "").to_string();
            let index = entry.get("index").and_then(Json::as_i64).unwrap_or(i64::MAX).max(0) as usize;
            let twice = bool_or(entry, "twice", false);
            let path: Vec<&str> = at.split('.').collect();
            match at_mut(&mut out, &path) {
                Some(Json::Arr(models)) if twice || !models.iter().any(|m| str_or(m, "name", "") == name) => models.insert(index.min(models.len()), model.clone()),
                Some(Json::Obj(models)) if twice || !models.iter().any(|(k, _)| *k == name) => models.insert(index.min(models.len()), (name, model.clone())),
                _ => {}
            }
        } else if let (Some(value), Some((section, key))) = (entry.get("value"), at.rsplit_once('.')) {
            let path: Vec<&str> = section.split('.').collect();
            if let Some(Json::Obj(fields)) = at_mut(&mut out, &path) {
                if let Some((_, now)) = fields.iter_mut().find(|(k, _)| k == key) {
                    if now.as_str() == Some("") {
                        *now = value.clone();
                    }
                }
            }
        }
    }
    out
}

/// A model's `egpu_ctx` an older studio took as "the default" (0, or under 512 tokens), set to the default (`null`)
/// as the settings are read: checked strictly only when they are saved, so settings from before do not stop the
/// studio starting. Whether any was.
fn forget_bad_egpu_ctx(v: &mut Json) -> bool {
    let Some(Json::Obj(llm)) = (match v {
        Json::Obj(f) => f.iter_mut().find(|(k, _)| k == "llm").map(|(_, l)| l),
        _ => None,
    }) else {
        return false;
    };
    let Some((_, Json::Arr(models))) = llm.iter_mut().find(|(k, _)| k == "models") else { return false };
    let mut any = false;
    for m in models.iter_mut() {
        if let Json::Obj(fields) = m {
            for (k, c) in fields.iter_mut() {
                if k == "egpu_ctx" && !matches!(c, Json::Null) && !c.as_i64().is_some_and(|c| (512..=4_194_304).contains(&c)) {
                    *c = Json::Null;
                    any = true;
                }
            }
        }
    }
    any
}

/// Video models whose family is one OAIY had before the families were LTX 2.3's and 2.5's alone (723d8aa8): the only
/// other there was an LTX 2.3 fine-tune's own name, which ran the LTX 2.3 path (the same checkpoint check, text
/// encoder, audio VAE and start-image CRF), so such a model is `ltx-2.3`, as it ran, rather than settings that worked
/// the day before stopping every engine at their check ("family must be one of"). A family named `ltx-` that OAIY
/// does not know is left for the check to refuse (a slip, not an old family). The models changed, by name.
fn video_families_as_they_run(v: &mut Json) -> Vec<String> {
    let mut changed = Vec::new();
    let Json::Obj(top) = v else { return changed };
    let Some((_, Json::Obj(media))) = top.iter_mut().find(|(k, _)| k == "media") else { return changed };
    let Some((_, Json::Obj(video))) = media.iter_mut().find(|(k, _)| k == "video") else { return changed };
    let Some((_, Json::Obj(models))) = video.iter_mut().find(|(k, _)| k == "models") else { return changed };
    for (name, m) in models.iter_mut() {
        let Json::Obj(fields) = m else { continue };
        let Some((_, family)) = fields.iter_mut().find(|(k, _)| k == "family") else { continue };
        let retired = family.as_str().is_some_and(|f| !f.is_empty() && !VIDEO_FAMILIES.contains(&f) && !f.starts_with("ltx-"));
        if retired {
            *family = Json::str("ltx-2.3");
            changed.push(name.clone());
        }
    }
    changed
}

/// Write atomically: a new file beside it, then a rename.
///
/// The file holds secrets (`gateway.api_key` and `downloads.hf_token`), so on unix the new file is
/// created owner-only (mode 0600) by the call that creates it, and the rename carries that to the
/// real file: nothing is written to a file the whole machine can read and narrowed afterwards. On
/// Windows there is no mode to set, and the file keeps the access rights of the folder it is in.
///
/// The name is this process's own (`.<file>.<pid>-<n>.tmp`), so two savers cannot share one. A name
/// that is taken (the leftover of a killed process) is skipped, never reused, and `create_new` refuses
/// to follow a link put there. The file is removed again if the save fails.
pub fn save(path: &Path, v: &Json) -> Result<(), String> {
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = path.file_name().ok_or_else(|| format!("{}: no file name", path.display()))?.to_string_lossy().into_owned();
    // (an entry set aside as the settings were read goes back where it was: the file loses nothing for failing a check)
    let v = &with_set_aside_restored(v);
    let (tmp, mut file) = create_private(dir, &name)?;
    let staged = file.write_all(pretty(v, 0).as_bytes()).and_then(|()| file.sync_all());
    drop(file);
    let saved = staged
        .map_err(|e| format!("{}: {e}", tmp.display()))
        .and_then(|()| std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display())));
    if saved.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    saved
}

/// A new file in `dir` for a save of `name`, readable and writable by its owner only (unix).
fn create_private(dir: &Path, name: &str) -> Result<(PathBuf, std::fs::File), String> {
    static STAGED: AtomicU64 = AtomicU64::new(0);
    create_private_numbered(dir, name, || STAGED.fetch_add(1, Ordering::Relaxed))
}

/// [`create_private`] with the numbers for the names from `next`, which the tests choose.
fn create_private_numbered(dir: &Path, name: &str, mut next: impl FnMut() -> u64) -> Result<(PathBuf, std::fs::File), String> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    for _ in 0..32 {
        let tmp = dir.join(format!(".{name}.{}-{}.tmp", std::process::id(), next()));
        match options.open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", tmp.display())),
        }
    }
    Err(format!("{}: every name for a temporary file is taken", dir.display()))
}

/// Indented JSON, so the file stays pleasant to edit by hand.
pub fn pretty(v: &Json, depth: usize) -> String {
    let pad = "  ".repeat(depth + 1);
    let end = "  ".repeat(depth);
    match v {
        Json::Arr(items) if !items.is_empty() && items.iter().any(|i| matches!(i, Json::Obj(_) | Json::Arr(_))) => {
            let inner: Vec<_> = items.iter().map(|i| format!("{pad}{}", pretty(i, depth + 1))).collect();
            format!("[\n{}\n{end}]", inner.join(",\n"))
        }
        Json::Obj(fields) if !fields.is_empty() => {
            let inner: Vec<_> = fields
                .iter()
                .map(|(k, v)| format!("{pad}{}: {}", Json::str(k).to_json(), pretty(v, depth + 1)))
                .collect();
            format!("{{\n{}\n{end}}}", inner.join(",\n"))
        }
        other => other.to_json(),
    }
}

fn object<'a>(v: &'a Json, key: &str) -> Result<&'a Json, String> {
    v.get(key).filter(|v| v.as_object().is_some()).ok_or_else(|| format!("{key} must be an object"))
}

fn port(v: &Json, what: &str) -> Result<(), String> {
    match v.get("port").and_then(Json::as_i64) {
        Some(p) if (0..=65535).contains(&p) => Ok(()),
        _ => Err(format!("{what}.port must be 0..65535")),
    }
}

fn gib(v: &Json, key: &str, what: &str, max: i64) -> Result<(), String> {
    match v.get(key) {
        None | Some(Json::Null) => Ok(()),
        Some(n) => match n.as_i64() {
            Some(n) if (0..=max).contains(&n) => Ok(()),
            _ => Err(format!("{what}.{key} must be a whole number of GiB in 0..{max}, or null")),
        },
    }
}

fn memory(v: &Json, what: &str) -> Result<(), String> {
    match v.get("memory") {
        None | Some(Json::Null) => Ok(()),
        Some(m) if m.as_str().is_some_and(|m| MEMORY.contains(&m)) => Ok(()),
        _ => Err(format!("{what}.memory must be one of {}", MEMORY.join(", "))),
    }
}

/// The contract every configuration (loaded or saved from the UI) must meet.
pub fn validate(v: &Json) -> Result<(), String> {
    let ui = object(v, "ui")?;
    port(ui, "ui")?;
    let gateway = object(v, "gateway")?;
    port(gateway, "gateway")?;
    let loopback = |host: &str| host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    // The control port can change which programs run: reachable from other
    // machines only behind the key (DNS rebinding defeats a name check alone).
    if !loopback(str_or(ui, "host", "127.0.0.1")) && str_or(gateway, "api_key", "").is_empty() {
        return Err("set gateway.api_key before serving the control UI beyond this machine (ui.host)".into());
    }
    if !gateway.get("cors_origins").is_none_or(|o| o.as_array().is_some_and(|a| a.iter().all(|x| x.as_str().is_some()))) {
        return Err("gateway.cors_origins must be a list of origins such as http://localhost:3000, or \"*\"".into());
    }
    if v.get("privacy").is_some_and(|p| p.as_object().is_none() || p.get("incognito").is_some_and(|i| i.as_bool().is_none())) {
        return Err("privacy.incognito must be true or false".into());
    }
    // (the token is written into curl's configuration as it downloads, where a line break would begin an option)
    if let Some(t) = v.get("downloads").and_then(|d| d.get("hf_token")).and_then(Json::as_str) {
        crate::models::downloads::check_token(t.trim()).map_err(|e| format!("downloads.hf_token: {e}"))?;
    }
    if int_or(ui, "port", 0) != 0 && int_or(ui, "port", 0) == int_or(gateway, "port", 1) && str_or(ui, "host", "") == str_or(gateway, "host", "") {
        return Err("the UI and the gateway need different ports".into());
    }
    let routes = gateway.get("routes").and_then(Json::as_array).ok_or("gateway.routes must be an array")?;
    let mut seen = Vec::new();
    for (i, r) in routes.iter().enumerate() {
        let what = format!("gateway.routes[{i}]");
        let path = r.get("path").and_then(Json::as_str).unwrap_or("");
        if !path.starts_with('/') || path.len() > 200 || path.contains(['?', '#', ' ', '{', '}']) {
            return Err(format!("{what}.path must start with / and hold no spaces, braces, ? or #"));
        }
        let method = str_or(r, "method", "POST").to_ascii_uppercase();
        if !["GET", "POST", "PUT", "DELETE"].contains(&method.as_str()) {
            return Err(format!("{what}.method must be GET, POST, PUT or DELETE"));
        }
        let target = str_or(r, "target", "");
        if !TARGETS.contains(&target) {
            return Err(format!("{what}.target must be one of {}", TARGETS.join(", ")));
        }
        let spec = str_or(r, "spec", "openai");
        if !SPECS.contains(&spec) {
            return Err(format!("{what}.spec must be one of {}", SPECS.join(", ")));
        }
        if spec == "oaiy" && !["images", "videos"].contains(&target) {
            return Err(format!("{what}: the OAIY spec applies to images and videos only"));
        }
        if bool_or(r, "enabled", true) {
            let key = (method, path.trim_end_matches('/').to_string());
            if seen.contains(&key) {
                return Err(format!("{what}: {} {} is routed twice", key.0, key.1));
            }
            seen.push(key);
        }
    }
    let llm = object(v, "llm")?;
    let models = llm.get("models").and_then(Json::as_array).ok_or("llm.models must be an array")?;
    let mut names = Vec::new();
    for (i, m) in models.iter().enumerate() {
        let name = str_or(m, "name", "");
        if name.is_empty() || name.len() > 100 || name.contains(['=', ' ', '/', '\\']) {
            return Err(format!("llm.models[{i}].name must be a short name without spaces, = or slashes"));
        }
        if names.contains(&name) {
            return Err(format!("llm model {name} is listed twice"));
        }
        names.push(name);
        if str_or(m, "path", "").trim().is_empty() {
            return Err(format!("llm model {name} needs a path (a .gguf, a folder holding one, or a checkpoint folder)"));
        }
    }
    if !["auto", "webgpu", "cpu"].contains(&str_or(llm, "backend", "auto")) {
        return Err("llm.backend must be auto, webgpu or cpu (there is no CUDA build any more: auto is the GPU, through WebGPU)".into());
    }
    gib(llm, "webgpu_gb", "llm", 1024)?;
    // Host RAM for the conversations Flash-Next sets aside; null (or absent) leaves the server's own default.
    if let Some(gb) = llm.get("park_gb").filter(|g| !matches!(g, Json::Null)) {
        if !gb.as_f64().is_some_and(|g| g.is_finite() && (0.0..=1024.0).contains(&g)) {
            return Err("llm.park_gb must be a number of GB in 0..1024, or null".into());
        }
    }
    let default = str_or(llm, "default_model", "");
    if !default.is_empty() && !names.contains(&default) {
        return Err(format!("llm.default_model {default} is not one of the listed models"));
    }
    if !llm.get("devices").and_then(Json::as_array).is_some_and(|d| d.iter().all(|d| d.as_i64().is_some_and(|d| (0..64).contains(&d)))) {
        return Err("llm.devices must be a list of GPU indices".into());
    }
    // A model's own GPUs (it runs there instead of on llm.devices), and its own context on the eGPU.
    for m in llm.get("models").and_then(Json::as_array).unwrap_or(&[]) {
        if m.get("devices").is_some_and(|d| !matches!(d, Json::Null) && !d.as_array().is_some_and(|d| d.iter().all(|d| d.as_i64().is_some_and(|d| (0..64).contains(&d))))) {
            return Err(format!("model {}: devices must be a list of GPU indices", str_or(m, "name", "")));
        }
        if m.get("egpu_ctx").is_some_and(|c| !matches!(c, Json::Null) && !c.as_i64().is_some_and(|c| (512..=4_194_304).contains(&c))) {
            return Err(format!("model {}: egpu_ctx must be a whole number of tokens, 512 or more", str_or(m, "name", "")));
        }
    }
    // The eGPU through tinygrad's server (`crate::llm::egpu`, a Mac's): the section is optional, and read on a Mac only.
    if let Some(egpu) = llm.get("egpu").filter(|e| !matches!(e, Json::Null)) {
        if egpu.as_object().is_none() {
            return Err("llm.egpu must be an object".into());
        }
        if egpu.get("enabled").is_some_and(|e| e.as_bool().is_none()) {
            return Err("llm.egpu.enabled must be true or false".into());
        }
        // Whether pictures (`images`), and video, music, sound effects, speech and 3D models (`media`), are made on the
        // card, with OAIY's engine on it (`crate::media::on_card`).
        for key in ["images", "media"] {
            if egpu.get(key).is_some_and(|e| e.as_bool().is_none()) {
                return Err(format!("llm.egpu.{key} must be true or false"));
            }
        }
        for key in ["python", "tinygrad", "device", "fallback_model"] {
            if egpu.get(key).is_some_and(|s| s.as_str().is_none()) {
                return Err(format!("llm.egpu.{key} must be text"));
            }
        }
        // Which engine answers on the card: tinygrad's LLM server, or OAIY's own over WebGPU on it (`crate::llm::egpu`).
        if egpu.get("engine").is_some_and(|e| !matches!(e, Json::Null) && !matches!(e.as_str(), Some("" | "tinygrad" | "webgpu"))) {
            return Err("llm.egpu.engine must be tinygrad or webgpu".into());
        }
        // (null: the page's field emptied, which is the default)
        if egpu.get("ctx").is_some_and(|c| !matches!(c, Json::Null) && !c.as_i64().is_some_and(|n| (512..=1 << 20).contains(&n))) {
            return Err("llm.egpu.ctx must be a whole number in 512..1048576".into());
        }
        let stands_in = str_or(egpu, "fallback_model", "");
        if !stands_in.is_empty() && !names.contains(&stands_in) {
            return Err(format!("llm.egpu.fallback_model {stands_in} is not one of the listed models"));
        }
        if egpu.get("env").is_some_and(|e| !e.as_object().is_some_and(|o| o.iter().all(|(k, v)| !k.is_empty() && !k.contains('=') && matches!(v, Json::Str(_) | Json::Int(_))))) {
            return Err("llm.egpu.env must be an object of names and their values (text or whole numbers)".into());
        }
        if egpu.get("extra_args").is_some_and(|a| !a.as_array().is_some_and(|a| a.iter().all(|x| x.as_str().is_some()))) {
            return Err("llm.egpu.extra_args must be a list of arguments".into());
        }
    }
    for m in models {
        if m.get("egpu").is_some_and(|e| e.as_bool().is_none()) {
            return Err(format!("model {}: egpu must be true or false", str_or(m, "name", "")));
        }
        if m.get("speculative").is_some_and(|s| s.as_bool().is_none()) {
            return Err(format!("model {}: speculative must be true or false", str_or(m, "name", "")));
        }
        if crate::llm::is_neutrino(m) && (bool_or(m, "egpu", false)
            || m.get("devices").and_then(Json::as_array).is_some_and(|ds| ds.len() > 1))
        {
            return Err(format!("model {}: Neutrino-2 uses one local GPU. Select a single device and turn off eGPU for this model.", str_or(m, "name", "")));
        }
    }
    for (key, min, max) in [("ctx", 512, 1 << 20), ("max_tokens", 1, 1 << 20), ("cpu_threads", 0, 1024), ("ram_gb", 0, 4096)] {
        // `cpu_threads: null` means "this machine's core count".
        if key == "cpu_threads" && matches!(llm.get(key), Some(Json::Null)) {
            continue;
        }
        // `ctx: 0` means "the most the model allows".
        if key == "ctx" && llm.get(key).and_then(Json::as_i64) == Some(0) {
            continue;
        }
        if !llm.get(key).and_then(Json::as_i64).is_some_and(|n| (min..=max).contains(&n)) {
            return Err(format!("llm.{key} must be a whole number in {min}..{max}"));
        }
    }
    let media = object(v, "media")?;
    if !media.get("device").and_then(Json::as_i64).is_some_and(|d| (0..64).contains(&d)) {
        return Err("media.device must be a GPU index".into());
    }
    if !LLM_POLICIES.contains(&str_or(media, "llm_policy", "auto")) {
        return Err(format!("media.llm_policy must be one of {}", LLM_POLICIES.join(", ")));
    }
    // (how long a picture's models wait for the next: 0 lets them go after each, a day at most)
    if media.get("keep_minutes").is_some_and(|v| !matches!(v, Json::Null) && !v.as_f64().is_some_and(|m| m.is_finite() && (0.0..=1440.0).contains(&m))) {
        return Err("media.keep_minutes must be a number of minutes from 0 to 1440".into());
    }
    // (the picture models kept loaded: their names, `crate::media::pins`)
    if let Some(pinned) = media.get("pinned").filter(|v| !matches!(v, Json::Null)) {
        let names = pinned.as_array().ok_or("media.pinned must be a list of picture models' names")?;
        if names.len() > crate::media::pins::MAX_PINS || names.iter().any(|n| !n.as_str().is_some_and(|n| !n.trim().is_empty() && n.len() <= 200)) {
            return Err(format!("media.pinned must be a list of at most {} picture models' names", crate::media::pins::MAX_PINS));
        }
    }
    let image = object(media, "image")?;
    memory(image, "media.image")?;
    gib(image, "ram_gb", "media.image", 512)?;
    gib(image, "vram_gb", "media.image", 192)?;
    let image_models = object(image, "models")?;
    for (name, m) in image_models.members() {
        let arch = str_or(m, "architecture", "qwen-image");
        if !IMAGE_ARCHITECTURES.contains(&arch) {
            return Err(format!("image model {name}: architecture must be one of {}", IMAGE_ARCHITECTURES.join(", ")));
        }
        // A disabled entry may be incomplete: a picked file waiting for its parts.
        if !bool_or(m, "enabled", true) {
            continue;
        }
        let required: &[&str] = match arch {
            "sdxl" => &["checkpoint", "tokenizer"],
            "flux2-klein-4b" => &["transformer", "text_encoder", "vae", "tokenizer"],
            // (its tokenizer the text encoder's folder's, where none is named)
            "flux3-klein" => &["transformer", "text_encoder", "vae"],
            // (its tokenizer beside its text encoder, or a GGUF text encoder's own, where none is named)
            "moss-image" => &["transformer", "text_encoder", "vae"],
            "ming-image" => &["base"],
            "minimax-h3-image" => if !str_or(m, "base", "").trim().is_empty() { &["base"] } else { &["transformer", "text_encoder", "vae"] },
            "ideogram-4.6" => &["transformer", "text_encoder", "vae"],
            _ => &["base"],
        };
        for key in required {
            if str_or(m, key, "").trim().is_empty() {
                return Err(format!("image model {name} needs {key}"));
            }
        }
        if arch == "qwen-image" && str_or(m, "transformer", "").is_empty() && str_or(m, "safetensors_transformer", "").is_empty() {
            return Err(format!("image model {name} needs a transformer (a .gguf or a .safetensors checkpoint)"));
        }
        // Qwen Image 2.1 Turbo, the distilled checkpoint: 8 steps at CFG 1, and no turbo adapter beside it.
        if arch == "qwen-image" && m.get("distilled").is_some_and(|d| d.as_bool().is_none()) {
            return Err(format!("image model {name}: distilled must be true or false"));
        }
        if arch == "qwen-image" && bool_or(m, "distilled", false) && !str_or(m, "adapter", "").trim().is_empty() {
            return Err(format!("image model {name} is distilled (Turbo): it takes no turbo adapter"));
        }
        if arch == "flux2-klein-4b" {
            let variant=str_or(m,"variant","distilled");
            if !["distilled","base"].contains(&variant) { return Err(format!("image model {name}: Klein variant must be distilled or base")); }
            let distilled=variant=="distilled";
            let steps=match m.get("steps") { None=>if distilled {4}else{50}, Some(v)=>v.as_i64().ok_or_else(||format!("image model {name}: steps must be an integer"))? };
            let cfg=match m.get("cfg") { None=>if distilled {1.0}else{4.0}, Some(v)=>v.as_f64().ok_or_else(||format!("image model {name}: cfg must be numeric"))? };
            if !(1..=100).contains(&steps) || !cfg.is_finite() || !(1.0..=10.0).contains(&cfg) || (distilled&&(steps!=4||cfg!=1.0)) { return Err(format!("image model {name}: distilled Klein requires four steps and cfg 1; base cfg must be 1..10")); }
        }
        // FLUX 3 Image Klein: the checkpoint says which it is (the distilled flow map 16 steps and no guidance, the
        // base 50 and cfg 3.5); a model may set its own
        if arch == "flux3-klein" {
            if m.get("steps").is_some_and(|v| !v.as_i64().is_some_and(|n| (1..=100).contains(&n))) {
                return Err(format!("image model {name}: steps must be an integer from 1 to 100"));
            }
            if m.get("cfg").is_some_and(|v| !v.as_f64().is_some_and(|c| c.is_finite() && (1.0..=10.0).contains(&c))) {
                return Err(format!("image model {name}: cfg must be a number from 1 to 10"));
            }
            if m.get("reference_pixels").is_some_and(|v| !v.as_i64().is_some_and(|n| (4096..=4 << 20).contains(&n))) {
                return Err(format!("image model {name}: reference_pixels must be from 4096 to 4194304"));
            }
        }
        // a distillation's file or folder: MOSS-Image's alone (its passes the model's steps)
        if m.get("distill").is_some_and(|v| !matches!(v, Json::Null)) {
            if !m.get("distill").is_some_and(|v| v.as_str().is_some()) {
                return Err(format!("image model {name}: distill must be the path of a distillation"));
            }
            if arch != "moss-image" && !str_or(m, "distill", "").trim().is_empty() {
                return Err(format!("image model {name}: a distillation (distill) is for MOSS-Image models"));
            }
        }
        // MOSS-Image: 50 steps, cfg 3, shift 5, its negative branch skipping block 22, unless a model sets its own
        if arch == "moss-image" {
            if m.get("steps").is_some_and(|v| !v.as_i64().is_some_and(|n| (1..=100).contains(&n))) {
                return Err(format!("image model {name}: steps must be an integer from 1 to 100"));
            }
            if m.get("cfg").is_some_and(|v| !v.as_f64().is_some_and(|c| c.is_finite() && (1.0..=10.0).contains(&c))) {
                return Err(format!("image model {name}: cfg must be a number from 1 to 10"));
            }
            if m.get("shift").is_some_and(|v| !v.as_f64().is_some_and(|c| c.is_finite() && (0.1..=20.0).contains(&c))) {
                return Err(format!("image model {name}: shift must be a number from 0.1 to 20"));
            }
            if m.get("uncond_skip_layers").is_some_and(|v| !v.as_array().is_some_and(|a| a.iter().all(|i| i.as_i64().is_some_and(|i| (0..1000).contains(&i))))) {
                return Err(format!("image model {name}: uncond_skip_layers must be a list of block numbers"));
            }
        }
        if arch == "ming-image" {
            if m.get("transformer").is_some_and(|v| !matches!(v, Json::Null) && v.as_str().is_none()) {
                return Err(format!("image model {name}: transformer must be a file or folder path"));
            }
            if m.get("steps").is_some_and(|v| !v.as_i64().is_some_and(|n| (1..=100).contains(&n))) {
                return Err(format!("image model {name}: steps must be an integer from 1 to 100"));
            }
            if m.get("cfg").is_some_and(|v| !v.as_f64().is_some_and(|c| c.is_finite() && (0.0..=20.0).contains(&c))) {
                return Err(format!("image model {name}: cfg must be a number from 0 to 20"));
            }
        }
        if arch == "minimax-h3-image" {
            for key in ["base", "transformer", "text_encoder", "vae", "tokenizer", "mmproj", "vision", "connector", "pdd_heads"] {
                if m.get(key).is_some_and(|v| !matches!(v, Json::Null) && v.as_str().is_none()) {
                    return Err(format!("image model {name}: {key} must be a file or folder path"));
                }
            }
            if m.get("steps").is_some_and(|v| !matches!(v, Json::Null) && !v.as_i64().is_some_and(|n| (1..=50).contains(&n))) {
                return Err(format!("image model {name}: steps must be an integer from 1 to 50"));
            }
            if m.get("cfg").is_some_and(|v| !matches!(v, Json::Null) && !v.as_f64().is_some_and(|c| c.is_finite() && (0.0..=20.0).contains(&c))) {
                return Err(format!("image model {name}: cfg must be a number from 0 to 20"));
            }
        }
        if arch == "ideogram-4.6" {
            for key in ["transformer", "text_encoder", "vae", "tokenizer"] {
                if m.get(key).is_some_and(|v| !matches!(v, Json::Null) && v.as_str().is_none()) {
                    return Err(format!("image model {name}: {key} must be a file or folder path"));
                }
            }
            if m.get("steps").is_some_and(|v| !matches!(v, Json::Null) && !v.as_i64().is_some_and(|n| (1..=100).contains(&n))) {
                return Err(format!("image model {name}: steps must be an integer from 1 to 100"));
            }
            if m.get("cfg").is_some_and(|v| !matches!(v, Json::Null) && !v.as_f64().is_some_and(|c| c.is_finite() && (1.0..=15.0).contains(&c))) {
                return Err(format!("image model {name}: cfg must be a number from 1 to 15"));
            }
            if m.get("snapback").is_some_and(|v| !matches!(v, Json::Null) && v.as_bool().is_none()) {
                return Err(format!("image model {name}: snapback must be true or false"));
            }
        }
        memory(m, &format!("image model {name}"))?;
    }
    let video = object(media, "video")?;
    memory(video, "media.video")?;
    gib(video, "ram_gb", "media.video", 512)?;
    gib(video, "vram_gb", "media.video", 192)?;
    for (name, m) in object(video, "models")?.members() {
        let family = str_or(m, "family", name);
        if !VIDEO_FAMILIES.contains(&family) {
            return Err(format!("video model {name}: family must be one of {}", VIDEO_FAMILIES.join(", ")));
        }
        if !bool_or(m, "enabled", true) {
            continue;
        }
        if family == "minimax-h3" {
            if str_or(m, "base", "").trim().is_empty() {
                for key in ["transformer", "text_encoder", "vae"] {
                    if str_or(m, key, "").trim().is_empty() {
                        return Err(format!("video model {name} needs {key} (or base folder)"));
                    }
                }
            }
            for key in ["base", "transformer", "text_encoder", "vae", "audio_vae", "tokenizer", "mmproj", "vision", "connector"] {
                if m.get(key).is_some_and(|v| !matches!(v, Json::Null) && v.as_str().is_none()) {
                    return Err(format!("video model {name}: {key} must be a file or folder path"));
                }
            }
            if m.get("steps").is_some_and(|v| !matches!(v, Json::Null) && !v.as_i64().is_some_and(|n| (1..=50).contains(&n))) {
                return Err(format!("video model {name}: steps must be an integer from 1 to 50"));
            }
            if m.get("cfg").is_some_and(|v| !matches!(v, Json::Null) && !v.as_f64().is_some_and(|c| c.is_finite() && (0.0..=20.0).contains(&c))) {
                return Err(format!("video model {name}: cfg must be a number from 0 to 20"));
            }
            for key in ["video_shift", "audio_shift"] {
                if m.get(key).is_some_and(|v| !matches!(v, Json::Null) && !v.as_f64().is_some_and(|c| c.is_finite() && (0.1..=50.0).contains(&c))) {
                    return Err(format!("video model {name}: {key} must be a number from 0.1 to 50"));
                }
            }
            continue;
        }
        for key in ["transformer", "text_encoder", "vae"] {
            if str_or(m, key, "").trim().is_empty() {
                return Err(format!("video model {name} needs {key}"));
            }
        }
        // (a GGUF of Gemma 3 carries its own tokenizer)
        let gguf = str_or(m, "text_encoder", "").trim().to_ascii_lowercase().ends_with(".gguf");
        if family != "ltx-2.5" && !gguf && str_or(m, "tokenizer", "").trim().is_empty() {
            return Err(format!("video model {name} needs the Gemma 3 tokenizer.json (or a GGUF of Gemma 3 as its text_encoder)"));
        }
    }
    let speech = object(media, "speech")?;
    for (name, m) in object(speech, "models")?.members() {
        if bool_or(m, "enabled", true) && ["design", "base", "breeze"].iter().all(|k| str_or(m, k, "").trim().is_empty()) {
            return Err(format!("speech model {name} needs a VoiceDesign folder (design), a Base folder (base) or a Breeze TTS 2 folder (breeze)"));
        }
    }
    let music = object(media, "music")?;
    for (name, m) in object(music, "models")?.members() {
        if bool_or(m, "enabled", true) && str_or(m, "path", "").trim().is_empty() {
            return Err(format!("music model {name} needs its MiniMax-Music3 folder (path)"));
        }
        let precision = str_or(m, "precision", "bf16");
        if !["bf16", "f32"].contains(&precision) {
            return Err(format!("music model {name}: precision must be bf16 or f32"));
        }
    }
    let sound = object(media, "sound")?;
    for (name, m) in object(sound, "models")?.members() {
        if bool_or(m, "enabled", true) && str_or(m, "path", "").trim().is_empty() {
            return Err(format!("sound model {name} needs its MOSS-SoundEffect folder (path)"));
        }
    }
    let model3d = object(media, "model3d")?;
    for (name, m) in object(model3d, "models")?.members() {
        if bool_or(m, "enabled", true) && str_or(m, "path", "").trim().is_empty() {
            return Err(format!("3D model {name} needs its model folder (path)"));
        }
    }
    for (kind, section, models) in [("image", image, image_models), ("video", video, object(video, "models")?), ("speech", speech, object(speech, "models")?), ("music", music, object(music, "models")?), ("sound", sound, object(sound, "models")?), ("model3d", model3d, object(model3d, "models")?)] {
        let d = str_or(section, "default_model", "");
        if !d.is_empty() && models.get(d).is_none() {
            return Err(format!("media.{kind}.default_model {d} is not one of its models"));
        }
    }
    let edit_default = str_or(image, "default_edit_model", "");
    if !edit_default.is_empty() {
        let Some(m) = image_models.get(edit_default) else {
            return Err(format!("media.image.default_edit_model {edit_default} is not one of its models"));
        };
        let arch = str_or(m, "architecture", "qwen-image");
        if !crate::media::image_arch_supports_edits(arch) {
            return Err(format!("media.image.default_edit_model {edit_default} cannot edit images; pick a Qwen Image, FLUX 3, Ming-Image or MiniMax-H3-Image model"));
        }
    }
    Ok(())
}

/// `value` as a path: absolute as given, relative to `root` otherwise.
pub fn resolve(root: &Path, value: &str) -> PathBuf {
    let p = Path::new(value.trim());
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

/// A sibling program (`oaiy-llm-server`, `oaiy-media`): an explicit path when it
/// names one, else beside the studio executable, else the same folder as the
/// configuration, else left to the OS search path.
pub fn program(root: &Path, value: &str) -> PathBuf {
    let value = value.trim();
    if value.contains(['/', '\\']) {
        return resolve(root, value);
    }
    let file = if cfg!(windows) && !value.to_ascii_lowercase().ends_with(".exe") { format!("{value}.exe") } else { value.to_string() };
    for dir in [exe_dir(), root.to_path_buf()] {
        let candidate = dir.join(&file);
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An `egpu_ctx` an older studio took as "the default" (0, 100) does not stop the settings being read: it is the
    /// default (null) then, and the file says so; a save of one such is still refused.
    #[test]
    fn an_old_egpu_ctx_under_512_is_read_as_the_default_and_refused_only_on_a_save() {
        let dir = std::env::temp_dir().join(format!("oaiy-studio-egpu-ctx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("oaiy-studio.json");
        std::fs::write(&path, r#"{"llm":{"models":[{"name":"a","path":"a.gguf","egpu_ctx":0},{"name":"b","path":"b.gguf","egpu_ctx":100},{"name":"c","path":"c.gguf","egpu_ctx":8192}]}}"#).unwrap();
        let v = load(&path).unwrap();
        let ctx = |name: &str| v.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "name", "") == name).and_then(|m| m.get("egpu_ctx")).cloned();
        assert_eq!((ctx("a"), ctx("b"), ctx("c")), (Some(Json::Null), Some(Json::Null), Some(Json::Int(8192))));
        let on_disk = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        let b = on_disk.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "name", "") == "b").cloned().unwrap();
        assert_eq!(b.get("egpu_ctx"), Some(&Json::Null), "the file says the default now");
        let mut bad = v.clone();
        let mut llm = bad.get("llm").cloned().unwrap();
        crate::util::set(&mut llm, "models", Json::parse(br#"[{"name":"a","path":"a.gguf","egpu_ctx":100}]"#).unwrap());
        crate::util::set(&mut bad, "llm", llm);
        assert!(validate(&bad).is_err(), "a save of one is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A model entry the check refuses does not stop the settings being read: it is set aside (with why), the rest are
    /// used, a default that named it is none for now, and the file keeps it where it was, with its default, through a
    /// save. A video model of a family OAIY no longer has (an LTX 2.3 fine-tune's own name) is LTX 2.3, as it ran,
    /// and the file says so; one named ltx- that OAIY does not know is set aside, not taken for LTX 2.3. Settings
    /// wrong as a whole are still refused.
    #[test]
    fn an_entry_that_fails_its_check_is_set_aside_and_kept_and_the_rest_are_read() {
        let dir = std::env::temp_dir().join(format!("oaiy-studio-set-aside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("oaiy-studio.json");
        std::fs::write(
            &path,
            r#"{"llm":{"default_model":"broken","models":[{"name":"good","path":"good.gguf"},{"name":"broken","path":""}]},
                "media":{"image":{"default_model":"odd","models":{"odd":{"architecture":"nothing-known"},"fine":{"architecture":"sdxl","checkpoint":"x.safetensors","tokenizer":"t.json"}}},
                         "video":{"models":{"tuned":{"family":"a-fine-tune","transformer":"t","text_encoder":"g.gguf","vae":"t"},"typo":{"family":"ltx-9","transformer":"t","text_encoder":"g.gguf","vae":"t"}}}}}"#,
        )
        .unwrap();
        let v = load(&path).unwrap();
        let llm_names: Vec<String> = v.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().iter().map(|m| str_or(m, "name", "").to_string()).collect();
        assert_eq!(llm_names, ["good"]);
        assert_eq!(str_or(v.get("llm").unwrap(), "default_model", "?"), "", "a default naming a model set aside is none for now");
        let image = v.get("media").and_then(|m| m.get("image")).unwrap();
        assert!(image.get("models").unwrap().get("odd").is_none() && image.get("models").unwrap().get("fine").is_some());
        assert_eq!(str_or(image, "default_model", "?"), "");
        let video = v.get("media").and_then(|m| m.get("video")).and_then(|v| v.get("models")).unwrap();
        assert_eq!(video.get("tuned").map(|m| str_or(m, "family", "").to_string()).as_deref(), Some("ltx-2.3"), "an old family is LTX 2.3, as it ran");
        assert!(video.get("typo").is_none(), "an ltx- family OAIY does not know is a slip: set aside, not taken for LTX 2.3");
        let whys: Vec<String> = v.get(SET_ASIDE).and_then(Json::as_array).unwrap().iter().map(|a| str_or(a, "why", "").to_string()).collect();
        assert_eq!(whys.len(), 5, "{whys:?}");
        assert!(whys.iter().any(|w| w.starts_with("llm model broken needs a path")) && whys.iter().any(|w| w.starts_with("video model typo: family")), "{whys:?}");
        validate(&v).unwrap();
        // The file keeps every entry where it was (the migrated family saved as ltx-2.3), and no set-aside key.
        let on_disk = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        assert!(on_disk.get(SET_ASIDE).is_none());
        assert_eq!(on_disk.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).map(<[Json]>::len), Some(2));
        assert_eq!(str_or(on_disk.get("media").and_then(|m| m.get("video")).and_then(|v| v.get("models")).and_then(|m| m.get("tuned")).unwrap(), "family", ""), "ltx-2.3");
        // ... and a save of the settings in use (a page's) puts the set-aside ones back, defaults with them.
        save(&path, &v).unwrap();
        let saved = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        assert!(saved.get(SET_ASIDE).is_none());
        let names: Vec<String> = saved.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().iter().map(|m| str_or(m, "name", "").to_string()).collect();
        assert_eq!(names, ["good", "broken"]);
        assert_eq!(str_or(saved.get("llm").unwrap(), "default_model", ""), "broken");
        let saved_image = saved.get("media").and_then(|m| m.get("image")).unwrap();
        assert!(saved_image.get("models").unwrap().get("odd").is_some() && str_or(saved_image, "default_model", "") == "odd");
        assert!(saved.get("media").and_then(|m| m.get("video")).and_then(|v| v.get("models")).unwrap().get("typo").is_some());
        // A model listed twice: the second is set aside, and the file keeps both through a save.
        std::fs::write(&path, r#"{"llm":{"models":[{"name":"same","path":"a.gguf"},{"name":"other","path":"o.gguf"},{"name":"same","path":"b.gguf"}]}}"#).unwrap();
        let v = load(&path).unwrap();
        let paths = |v: &Json| -> Vec<String> { v.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().iter().map(|m| str_or(m, "path", "").to_string()).collect() };
        assert_eq!(paths(&v), ["a.gguf", "o.gguf"]);
        save(&path, &v).unwrap();
        assert_eq!(paths(&Json::parse(&std::fs::read(&path).unwrap()).unwrap()), ["a.gguf", "o.gguf", "b.gguf"]);
        // Settings wrong as a whole are refused as before.
        std::fs::write(&path, r#"{"ui":{"port":70000}}"#).unwrap();
        assert!(load(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn with(edit: impl FnOnce(&mut Json)) -> Result<(), String> {
        let mut v = default_json();
        edit(&mut v);
        validate(&v)
    }

    fn field<'a>(v: &'a mut Json, path: &[&str]) -> &'a mut Json {
        let mut v = v;
        for key in path {
            let Json::Obj(fields) = v else { panic!("not an object at {key}") };
            v = &mut fields.iter_mut().find(|(k, _)| k == key).unwrap().1;
        }
        v
    }

    #[test]
    fn an_ltx_2_3_model_needs_a_tokenizer_unless_its_gemma_is_a_gguf() {
        let model = |fields: &str| {
            let video = Json::parse(format!(r#"{{"enabled":true,"models":{{"v":{{"family":"ltx-2.3","transformer":"t.safetensors","vae":"t.safetensors",{fields}}}}}}}"#).as_bytes()).unwrap();
            with(|v| crate::util::set(field(v, &["media"]), "video", video))
        };
        assert!(model(r#""text_encoder":"gemma3.safetensors""#).unwrap_err().contains("tokenizer"));
        model(r#""text_encoder":"gemma3.safetensors","tokenizer":"tokenizer.json""#).unwrap();
        model(r#""text_encoder":"gemma-3-12b-it-Q4_K_M.GGUF""#).unwrap();
    }

    #[test]
    fn older_files_gain_new_routes_once() {
        let mut v = Json::parse(br#"{"gateway":{"routes":[{"path":"/v1/chat/completions","method":"POST","target":"chat"}]}}"#).unwrap();
        assert!(upgrade_routes(&mut v));
        merge_defaults(&mut v, &default_json());
        let routes = v.get("gateway").unwrap().get("routes").unwrap().as_array().unwrap();
        let paths: Vec<&str> = routes.iter().map(|r| str_or(r, "path", "")).collect();
        assert_eq!(paths, ["/v1/chat/completions", "/v1/omni/sessions", "/v1/images/edits", "/v1/audio/speech", "/v1/audio/voices", "/v1/audio/music", "/v1/audio/sound_effects", "/v1/3d/models", "/v1/images/background_removal", "/v1/images/upscale", "/v1/discovery"]);
        // A file already at version 3 gains only the speech, music, sound, 3D, picture tool and live conversation routes.
        let mut v3 = Json::parse(br#"{"gateway":{"routes_version":3,"routes":[]}}"#).unwrap();
        assert!(upgrade_routes(&mut v3));
        assert_eq!(v3.get("gateway").unwrap().get("routes").unwrap().len(), 8);
        assert!(!upgrade_routes(&mut v), "a second load changes nothing");
        validate(&v).unwrap();
    }

    #[test]
    fn companion_origins_are_defaults_and_reach_older_files_once() {
        let defaults = default_json();
        let listed: Vec<&str> = defaults.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
        assert_eq!(listed, COMPANION_ORIGINS);
        // A file written with the old empty default gains them, beside the user's own.
        let mut v = Json::parse(br#"{"gateway":{"cors_origins":["http://localhost:3000","https://OAIY.com/"],"routes":[]}}"#).unwrap();
        assert!(upgrade_origins(&mut v));
        merge_defaults(&mut v, &default_json());
        let origins: Vec<&str> = v.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
        assert_eq!(origins, [&["http://localhost:3000", "https://OAIY.com/", "http://localhost:5317", "http://127.0.0.1:5317", "http://oaiyagent.localhost", "oaiyagent://localhost", "http://oaiy.localhost", "oaiy://localhost"][..], agent_http()].concat());
        // Once offered, a removed origin stays removed.
        if let Json::Obj(top) = &mut v {
            if let Some((_, Json::Obj(g))) = top.iter_mut().find(|(k, _)| k == "gateway") {
                if let Some((_, Json::Arr(o))) = g.iter_mut().find(|(k, _)| k == "cors_origins") {
                    o.retain(|x| x.as_str() != Some("oaiyagent://localhost"));
                }
            }
        }
        assert!(!upgrade_origins(&mut v));
        // "*" already allows everything: nothing is added to it.
        let mut any = Json::parse(br#"{"gateway":{"cors_origins":["*"]}}"#).unwrap();
        assert!(upgrade_origins(&mut any));
        assert_eq!(any.get("gateway").unwrap().get("cors_origins").unwrap().len(), 1);
        validate(&v).unwrap();
    }

    #[test]
    fn a_file_from_version_2_gains_oaiys_window_once() {
        let mut v = Json::parse(br#"{"gateway":{"origins_version":2,"cors_origins":["https://oaiy.com","http://oaiyagent.localhost"]}}"#).unwrap();
        assert!(upgrade_origins(&mut v));
        let origins: Vec<&str> = v.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
        assert_eq!(origins, [&["https://oaiy.com", "http://oaiyagent.localhost", "http://oaiy.localhost", "oaiy://localhost", "oaiyagent://localhost"][..], agent_http()].concat());
        assert!(!upgrade_origins(&mut v));
    }

    /// What an upgrade offers after the others where OAIY's window serves the agent over http (a Mac, Linux): that origin.
    fn agent_http() -> &'static [&'static str] {
        if AGENT_HTTP_ORIGIN_SINCE.is_some() {
            &[AGENT_HTTP_ORIGIN]
        } else {
            &[]
        }
    }

    #[test]
    fn a_file_from_version_3_gains_oaiys_window_over_http_once() {
        let mut v = Json::parse(br#"{"gateway":{"origins_version":3,"cors_origins":["oaiy://localhost"]}}"#).unwrap();
        assert!(upgrade_origins(&mut v));
        let origins: Vec<&str> = v.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
        assert_eq!(origins, [&["oaiy://localhost", "https://oaiy.com", "http://oaiyagent.localhost", "oaiyagent://localhost"][..], agent_http()].concat());
        assert_eq!(v.get("gateway").unwrap().get("origins_version").and_then(Json::as_i64), Some(6));
        // Removed by the user, it stays removed.
        let mut w = Json::parse(br#"{"gateway":{"origins_version":6,"cors_origins":["oaiy://localhost"]}}"#).unwrap();
        assert!(!upgrade_origins(&mut w));
        assert!(!upgrade_origins(&mut v), "once only");
    }

    #[test]
    fn a_file_from_version_4_gains_oaiys_window_over_http_on_linux_alone() {
        // Version 4 offered it on a Mac: a Mac's file from then without it had it removed by the user.
        let mut v = Json::parse(br#"{"gateway":{"origins_version":4,"cors_origins":["oaiy://localhost"]}}"#).unwrap();
        assert!(upgrade_origins(&mut v));
        let origins: Vec<&str> = v.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
        let linux: &[&str] = if cfg!(target_os = "linux") { &[AGENT_HTTP_ORIGIN] } else { &[] };
        assert_eq!(origins, [&["oaiy://localhost", "https://oaiy.com", "http://oaiyagent.localhost", "oaiyagent://localhost"][..], linux].concat());
        assert_eq!(v.get("gateway").unwrap().get("origins_version").and_then(Json::as_i64), Some(6));
        assert!(!upgrade_origins(&mut v), "once only");
    }

    #[test]
    fn fresh_load_writes_current_origins_version_and_platform_origins() {
        let dir = Scratch::new("fresh-origins");
        let path = dir.0.join(FILE_NAME);
        let loaded = load(&path).unwrap();
        let on_disk = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        for doc in [&loaded, &on_disk] {
            let gw = doc.get("gateway").unwrap();
            assert_eq!(gw.get("origins_version").and_then(Json::as_i64), Some(6));
            let origins: Vec<&str> = gw.get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).collect();
            assert_eq!(origins, [&COMPANION_ORIGINS[..], agent_http()].concat());
        }
        let mut again = on_disk;
        assert!(!upgrade_origins(&mut again), "fresh file is already at current origins_version");
    }

    #[test]
    fn a_file_from_the_first_origins_version_gets_the_desktop_apps_own_origins() {
        let origins = |v: &Json| -> Vec<String> { v.get("gateway").unwrap().get("cors_origins").unwrap().as_array().unwrap().iter().filter_map(Json::as_str).map(String::from).collect() };
        // What version 1 wrote, less an origin the user removed and plus one they added.
        let mut v = Json::parse(br#"{"gateway":{"origins_version":1,"cors_origins":["https://oaiy.com","http://127.0.0.1:5317","http://tauri.localhost","tauri://localhost","http://localhost:3000"]}}"#).unwrap();
        assert!(upgrade_origins(&mut v));
        assert_eq!(origins(&v), [&["https://oaiy.com", "http://127.0.0.1:5317", "http://oaiyagent.localhost", "oaiyagent://localhost", "http://localhost:3000", "http://oaiy.localhost", "oaiy://localhost"][..], agent_http()].concat());
        assert_eq!(v.get("gateway").unwrap().get("origins_version").and_then(Json::as_i64), Some(6));
        assert!(!upgrade_origins(&mut v), "once only");
        // Version 1 without the shared origins: gains OAIY's window and OAIY Agent's origins once.
        let mut w = Json::parse(br#"{"gateway":{"origins_version":1,"cors_origins":["http://localhost:3000"]}}"#).unwrap();
        assert!(upgrade_origins(&mut w));
        assert_eq!(origins(&w), [&["http://localhost:3000", "http://oaiy.localhost", "oaiy://localhost", "https://oaiy.com", "http://oaiyagent.localhost", "oaiyagent://localhost"][..], agent_http()].concat());
    }

    /// A file a later OAIY (or a development build) wrote: a route this one does not know is left out rather than the
    /// whole file refused, and the file is at this one's version again, so a later OAIY offers its routes once more.
    #[test]
    fn a_file_from_a_later_version_loses_the_routes_unknown_here_and_its_version() {
        let mut v = default_json();
        *field(&mut v, &["gateway", "routes_version"]) = Json::Int(10);
        let Json::Arr(routes) = field(&mut v, &["gateway", "routes"]) else { unreachable!() };
        let known = routes.len();
        routes.push(Json::parse(br#"{"path":"/v1/later","method":"POST","target":"later","spec":"openai","enabled":true}"#).unwrap());
        assert!(upgrade_routes(&mut v));
        assert_eq!(field(&mut v, &["gateway", "routes"]).as_array().unwrap().len(), known);
        assert_eq!(field(&mut v, &["gateway", "routes_version"]), &Json::Int(9));
        validate(&v).unwrap();
        assert!(!upgrade_routes(&mut v), "once only");
    }

    /// A route left out for a mistyped target is said, with what it could be: its path would answer 404 for no reason the
    /// person could find.
    #[test]
    fn a_route_left_out_for_its_target_is_said() {
        let path = std::env::temp_dir().join(format!("oaiy-config-mistyped-{}.json", std::process::id()));
        let mut v = default_json();
        assert!(routes_left_out(&v).is_empty());
        let Json::Arr(routes) = field(&mut v, &["gateway", "routes"]) else { unreachable!() };
        let known = routes.len();
        crate::util::set(&mut routes[0], "target", Json::str("chats"));
        let said = routes_left_out(&v);
        assert!(said.len() == 1 && said[0].contains("POST /v1/chat/completions") && said[0].contains("\"chats\"") && said[0].contains("chat, completions"), "{said:?}");
        save(&path, &v).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.get("gateway").unwrap().get("routes").unwrap().len(), known - 1);
        let _ = std::fs::remove_file(&path);
    }

    /// The gateway has no key unless one is set, so a page of whatever runs on a development server's port is not let
    /// call it: a developer adds the origin (`examples/avatar-studio/serve-softn.mjs` says which).
    #[test]
    fn development_servers_ports_are_not_allowed_by_default() {
        let mut old = Json::parse(br#"{"gateway":{"origins_version":6,"cors_origins":["https://oaiy.com"]}}"#).unwrap();
        upgrade_origins(&mut old);
        for v in [old, default_json()] {
            let origins = v.get("gateway").unwrap().get("cors_origins").unwrap().to_json();
            assert!(!origins.contains(":1420") && !origins.contains(":4830"), "{origins}");
        }
    }

    #[test]
    fn the_shipped_example_configuration_validates() {
        let mut v = Json::parse(include_bytes!("../../../config/studio.example.json")).unwrap();
        assert!(!upgrade_routes(&mut v), "the example is already at the current routes_version");
        // (one ahead of it, a file started from the example would miss the route the next version adds)
        assert_eq!(field(&mut v, &["gateway", "routes_version"]), field(&mut default_json(), &["gateway", "routes_version"]));
        merge_defaults(&mut v, &default_json());
        validate(&v).unwrap();
    }

    #[test]
    fn defaults_validate_and_survive_a_pretty_round_trip() {
        let v = default_json();
        validate(&v).unwrap();
        assert_eq!(Json::parse(pretty(&v, 0).as_bytes()).unwrap(), v);
    }

    #[test]
    fn park_gb_is_null_by_default_and_takes_zero_or_a_number_of_gb() {
        assert_eq!(field(&mut default_json(), &["llm", "park_gb"]), &Json::Null, "unset: the server's own default applies");
        for ok in [Json::Null, Json::Int(0), Json::Int(8), Json::Num(2.5), Json::Int(1024)] {
            assert!(with(|v| *field(v, &["llm", "park_gb"]) = ok.clone()).is_ok(), "{ok:?}");
        }
        for bad in [Json::Int(-1), Json::Num(f64::NAN), Json::Int(1025), Json::str("8"), Json::Bool(true)] {
            assert!(with(|v| *field(v, &["llm", "park_gb"]) = bad.clone()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn missing_sections_are_filled_but_user_values_kept() {
        let mut v = Json::parse(br#"{"ui":{"port":9000},"gateway":{"routes":[]}}"#).unwrap();
        merge_defaults(&mut v, &default_json());
        assert_eq!(v.get("ui").unwrap().get("port").and_then(Json::as_i64), Some(9000));
        assert_eq!(v.get("ui").unwrap().get("host").and_then(Json::as_str), Some("127.0.0.1"));
        assert_eq!(v.get("gateway").unwrap().get("routes").unwrap().len(), 0);
        validate(&v).unwrap();
    }

    #[test]
    fn invalid_settings_are_refused_with_the_field_named() {
        let routes = |v: &mut Json| field(v, &["gateway", "routes"]).clone();
        for (edit, needle) in [
            (Box::new(|v: &mut Json| *field(v, &["ui", "port"]) = Json::Int(70000)) as Box<dyn FnOnce(&mut Json)>, "ui.port"),
            (Box::new(|v: &mut Json| *field(v, &["media", "image", "memory"]) = Json::str("disk")), "memory"),
            (Box::new(|v: &mut Json| *field(v, &["media", "llm_policy"]) = Json::str("never")), "llm_policy"),
            (Box::new(|v: &mut Json| *field(v, &["llm", "default_model"]) = Json::str("ghost")), "default_model"),
            (Box::new(|v: &mut Json| *field(v, &["llm", "park_gb"]) = Json::Int(-1)), "llm.park_gb"),
            (Box::new(|v: &mut Json| *field(v, &["llm", "park_gb"]) = Json::str("8")), "llm.park_gb"),
            (Box::new(|v: &mut Json| *field(v, &["llm", "backend"]) = Json::str("cuda")), "no CUDA build"),
            (Box::new(|v: &mut Json| *field(v, &["llm", "backend"]) = Json::str("vulkan")), "llm.backend"),
            (Box::new(move |v: &mut Json| {
                let mut r = routes(v);
                if let Json::Arr(items) = &mut r { let first = items[0].clone(); items.push(first); }
                *field(v, &["gateway", "routes"]) = r;
            }), "routed twice"),
            (Box::new(|v: &mut Json| {
                *field(v, &["gateway", "routes"]) = Json::parse(br#"[{"path":"/x","method":"POST","target":"chat","spec":"oaiy"}]"#).unwrap();
            }), "OAIY spec"),
            (Box::new(|v: &mut Json| {
                *field(v, &["media", "video", "models"]) = Json::parse(br#"{"clip":{"transformer":"a","text_encoder":"b","vae":"c"}}"#).unwrap();
            }), "family"),
            (Box::new(|v: &mut Json| {
                *field(v, &["media", "image", "models"]) = Json::parse(br#"{"x":{"architecture":"sdxl","checkpoint":"a"}}"#).unwrap();
            }), "tokenizer"),
        ] {
            let err = with(edit).unwrap_err();
            assert!(err.contains(needle), "{err} lacks {needle}");
        }
    }

    #[test]
    fn the_egpu_section_is_optional_and_checked_where_there_is_one() {
        // None in the defaults: a file from before it, and one on a computer that is not a Mac, has none.
        assert!(default_json().get("llm").unwrap().get("egpu").is_none());
        let set = |egpu: &str, models: &str| {
            let (egpu, models) = (Json::parse(egpu.as_bytes()).unwrap(), Json::parse(models.as_bytes()).unwrap());
            with(move |v| {
                crate::util::set(field(v, &["llm"]), "egpu", egpu);
                *field(v, &["llm", "models"]) = models;
            })
        };
        let models = r#"[{"name": "big", "path": "big.gguf", "egpu": true}, {"name": "small", "path": "small.gguf"}]"#;
        set(r#"{"enabled": true, "python": "", "tinygrad": "/src/tinygrad", "device": "NV", "ctx": 8192, "fallback_model": "small", "env": {"JITBEAM": 2, "X": "y"}, "extra_args": ["--shard", "1"]}"#, models).unwrap();
        set("{}", models).unwrap();
        set("null", models).unwrap();
        // (the page's Context field emptied: the default, not a refusal of the whole save)
        set(r#"{"enabled": true, "ctx": null}"#, models).unwrap();
        set(r#"{"enabled": true, "engine": "webgpu"}"#, models).unwrap();
        set(r#"{"enabled": true, "engine": "tinygrad"}"#, models).unwrap();
        set(r#"{"enabled": true, "engine": "webgpu", "images": false}"#, models).unwrap();
        for (egpu, needle) in [
            (r#"[1]"#, "llm.egpu must be an object"),
            (r#"{"enabled": "yes"}"#, "llm.egpu.enabled"),
            (r#"{"python": 3}"#, "llm.egpu.python"),
            (r#"{"ctx": 12}"#, "llm.egpu.ctx"),
            (r#"{"ctx": "8192"}"#, "llm.egpu.ctx"),
            (r#"{"fallback_model": "ghost"}"#, "llm.egpu.fallback_model ghost"),
            (r#"{"env": {"A": true}}"#, "llm.egpu.env"),
            (r#"{"env": ["A=1"]}"#, "llm.egpu.env"),
            (r#"{"extra_args": "--shard 2"}"#, "llm.egpu.extra_args"),
            (r#"{"engine": "cuda"}"#, "llm.egpu.engine"),
            (r#"{"engine": true}"#, "llm.egpu.engine"),
            (r#"{"images": "yes"}"#, "llm.egpu.images"),
            (r#"{"media": 1}"#, "llm.egpu.media"),
        ] {
            let err = set(egpu, models).unwrap_err();
            assert!(err.contains(needle), "{err} lacks {needle}");
        }
        let err = set("{}", r#"[{"name": "big", "path": "big.gguf", "egpu": "yes"}]"#).unwrap_err();
        assert!(err.contains("model big: egpu must be true or false"), "{err}");
    }

    #[test]
    fn a_file_the_cuda_build_wrote_is_read_as_auto_and_saved_so() {
        let dir = std::env::temp_dir().join(format!("oaiy-config-backend-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE_NAME);
        let mut v = default_json();
        *field(&mut v, &["llm", "backend"]) = Json::str("cuda");
        std::fs::write(&path, pretty(&v, 0)).unwrap();
        // The studio starts on it (validation alone refuses cuda), and the file says auto from then on.
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.get("llm").and_then(|l| l.get("backend")).and_then(Json::as_str), Some("auto"));
        let on_disk = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(on_disk.get("llm").and_then(|l| l.get("backend")).and_then(Json::as_str), Some("auto"));
        // Any other value is the person's and is left alone.
        for kept in ["auto", "webgpu", "cpu"] {
            let mut v = default_json();
            *field(&mut v, &["llm", "backend"]) = Json::str(kept);
            assert!(!upgrade_backend(&mut v), "{kept}");
            assert_eq!(v.get("llm").and_then(|l| l.get("backend")).and_then(Json::as_str), Some(kept));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn programs_and_paths_resolve_against_the_install() {
        let root = Path::new("/portable");
        assert_eq!(resolve(root, "outputs"), root.join("outputs"));
        let abs = std::env::temp_dir();
        assert_eq!(resolve(root, abs.to_str().unwrap()), abs);
        assert_eq!(program(root, "bin/worker"), root.join("bin/worker"));
        assert_eq!(program(root, "surely-not-installed"), PathBuf::from("surely-not-installed"));
    }

    /// A folder of the test's own under the temp folder, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!("oaiy-studio-config-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Everything in `dir`, by name.
    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    /// The permission bits of `path`.
    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn the_configuration_and_the_secrets_in_it_are_saved_whole_and_owner_only() {
        let dir = Scratch::new("private");
        let path = dir.0.join(FILE_NAME);
        // Loading a file that is not there makes it, from the defaults.
        let mut v = load(&path).unwrap();
        #[cfg(unix)]
        assert_eq!(mode(&path), 0o600, "the file made by load");

        *field(&mut v, &["downloads", "hf_token"]) = Json::str("hf_test_token");
        *field(&mut v, &["gateway", "api_key"]) = Json::str("gateway-test-key");
        save(&path, &v).unwrap();
        #[cfg(unix)]
        assert_eq!(mode(&path), 0o600, "the file made by save");

        let back = load(&path).unwrap();
        assert_eq!(back.get("downloads").and_then(|d| d.get("hf_token")).and_then(Json::as_str), Some("hf_test_token"));
        assert_eq!(back.get("gateway").and_then(|g| g.get("api_key")).and_then(Json::as_str), Some("gateway-test-key"));
        assert_eq!(names(&dir.0), [FILE_NAME], "no temporary file is left beside it");
        // a token no token could be, saved before tokens were checked: not used, and the studio still starts
        *field(&mut v, &["downloads", "hf_token"]) = Json::str("hf_x\nverbose");
        assert!(validate(&v).is_err(), "refused as it is saved");
        save(&path, &v).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(back.get("downloads").and_then(|d| d.get("hf_token")).and_then(Json::as_str), Some(""));
    }

    /// A file an older build wrote readable by everyone is replaced by a private one, not changed in place.
    #[cfg(unix)]
    #[test]
    fn a_configuration_left_readable_by_everyone_is_replaced_by_a_private_one() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Scratch::new("loose");
        let path = dir.0.join(FILE_NAME);
        std::fs::write(&path, pretty(&default_json(), 0)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        save(&path, &default_json()).unwrap();
        assert_eq!(mode(&path), 0o600);
        assert_eq!(names(&dir.0), [FILE_NAME]);
    }

    /// The point of it: at the first moment the file exists it is already private.
    #[cfg(unix)]
    #[test]
    fn the_new_file_is_private_from_the_moment_it_exists() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Scratch::new("window");
        let (tmp, file) = create_private(&dir.0, FILE_NAME).unwrap();
        let meta = file.metadata().unwrap();
        assert_eq!(meta.len(), 0, "nothing has been written to it yet");
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(tmp.parent(), Some(dir.0.as_path()), "beside the real file, so the rename stays on one filesystem");
    }

    /// A leftover of a killed process, or a link somebody put there, is not this save's to use.
    #[test]
    fn a_temporary_name_that_is_taken_is_skipped_and_left_alone() {
        let dir = Scratch::new("taken");
        let staged = |n: u64| format!(".{FILE_NAME}.{}-{n}.tmp", std::process::id());
        std::fs::write(dir.0.join(staged(100)), "a leftover").unwrap();
        #[cfg(unix)]
        {
            let victim = dir.0.join("victim");
            std::fs::write(&victim, "not to be overwritten").unwrap();
            std::os::unix::fs::symlink(&victim, dir.0.join(staged(101))).unwrap();
        }
        #[cfg(not(unix))]
        std::fs::write(dir.0.join(staged(101)), "another leftover").unwrap();

        let mut numbers = 100..;
        let (tmp, _file) = create_private_numbered(&dir.0, FILE_NAME, || numbers.next().unwrap()).unwrap();
        assert_eq!(tmp, dir.0.join(staged(102)));
        assert_eq!(std::fs::read_to_string(dir.0.join(staged(100))).unwrap(), "a leftover");
        #[cfg(unix)]
        assert_eq!(std::fs::read_to_string(dir.0.join("victim")).unwrap(), "not to be overwritten");

        // Every name taken: the save fails rather than write anywhere else.
        let mut all = 0..;
        let full = Scratch::new("full");
        for n in 0..32 {
            std::fs::write(full.0.join(format!(".{FILE_NAME}.{}-{n}.tmp", std::process::id())), "x").unwrap();
        }
        assert!(create_private_numbered(&full.0, FILE_NAME, || all.next().unwrap()).is_err());
        assert_eq!(all.next(), Some(32), "and it tried no more than 32");
    }
}
