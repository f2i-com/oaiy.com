//! Plugin-owned Avatar model discovery and configuration resolver (`avatar`).
//!
//! Zero avatar configuration or model detection needs to exist in core OAIY:
//! 1. Scans `OAIY_MODELS_DIR` (every subfolder for Vidu-S3 INT4/INT8 manifests/bundles and
//!    LongCat-Video-Avatar Q4_K_M GGUF / 1.6 INT8 / 1.6 BF16 bundles).
//! 2. Merges optional plugin-local overrides in `<OAIY_PLUGIN_DATA_DIR>/config.json`.
//! 3. Remains 100% backward-compatible with any pre-existing `media.avatar` section in
//!    `OAIY_CONFIG_PATH` (read-only) so existing setups continue working seamlessly.

use crate::util::{bool_or, find_program, int_or, resolve_path, str_or};
use oaiy_engine::json::Json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const AVATAR_FPS_DEFAULT: usize = 24;

#[derive(Clone, Debug)]
pub struct PluginEnv {
    pub plugin_dir: PathBuf,
    pub data_dir: PathBuf,
    pub config_root: PathBuf,
    pub config_path: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub engines_dir: Option<PathBuf>,
    pub gateway: Option<(String, String)>,       // (host:port, api_key)
    pub gpu_broker: Option<(String, String, String)>, // (host:port, path_prefix, token)
}

impl PluginEnv {
    // A rename must not strand existing packs or change the base for paths in the old config.
    // Once an avatar config or packs folder exists it takes precedence over the old sibling.
    fn previous_data_dir(&self) -> Option<PathBuf> {
        if self.data_dir.file_name()? != "avatar" {
            return None;
        }
        Some(self.data_dir.with_file_name("vidu-s3-avatar"))
    }

    fn plugin_config_dir(&self) -> PathBuf {
        if !self.data_dir.join("config.json").exists() {
            if let Some(old) = self.previous_data_dir().filter(|p| p.join("config.json").is_file()) {
                return old;
            }
        }
        self.data_dir.clone()
    }

    pub fn search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                dirs.push(p.to_path_buf());
                dirs.push(p.join("bin"));
            }
        }
        dirs.push(self.plugin_dir.clone());
        dirs.push(self.plugin_dir.join("bin"));
        if let Some(e) = &self.engines_dir {
            dirs.push(e.clone());
        }
        dirs.push(self.config_root.clone());
        dirs
    }

    /// Resolve the plugin's co-packaged `oaiy-avatar-worker` binary (preferring the executable right
    /// next to `oaiy-avatar-plugin.exe` so core OAIY carries zero avatar inference code!).
    pub fn worker_bin(&self) -> PathBuf {
        find_program(&self.search_dirs(), "oaiy-avatar-worker")
    }

    /// Resolve `ffmpeg` from Studio config (if present), engines dir, plugin dir, or `PATH`.
    pub fn ffmpeg_bin(&self) -> PathBuf {
        if let Some(cfg) = self.read_host_config() {
            let raw = cfg
                .get("media")
                .and_then(|m| m.get("video"))
                .map_or("", |v| str_or(v, "ffmpeg", ""))
                .trim();
            if !raw.is_empty() && raw != "ffmpeg" {
                let p = resolve_path(&self.config_root, raw);
                if p.is_file() {
                    return p;
                }
            }
        }
        find_program(&self.search_dirs(), "ffmpeg")
    }

    /// Where saved Zero-GPU Avatar Packs live. Uses plugin data dir (`<data_dir>/packs`) by default,
    /// or honors an explicit `packs_dir` in `<data_dir>/config.json` or legacy `media.avatar.packs_dir`.
    pub fn packs_dir(&self) -> PathBuf {
        if let Some(pcfg) = self.read_plugin_config() {
            let raw = str_or(&pcfg, "packs_dir", "").trim();
            if !raw.is_empty() {
                return resolve_path(&self.plugin_config_dir(), raw);
            }
        }
        if let Some(cfg) = self.read_host_config() {
            let raw = cfg
                .get("media")
                .and_then(|m| m.get("avatar"))
                .map_or("", |a| str_or(a, "packs_dir", ""))
                .trim();
            if !raw.is_empty() {
                return resolve_path(&self.config_root, raw);
            }
        }
        let current = self.data_dir.join("packs");
        if current.is_dir() {
            return current;
        }
        if let Some(old) = self.previous_data_dir().map(|p| p.join("packs")).filter(|p| p.is_dir()) {
            return old;
        }
        // Check legacy `<config_root>/avatar-packs` if it already has saved packs so users keep
        // previously baked packs automatically without migrating files.
        let legacy = self.config_root.join("avatar-packs");
        if legacy.is_dir() {
            return legacy;
        }
        current
    }

    pub fn generations_dir(&self) -> PathBuf {
        self.data_dir.join("generations")
    }

    pub fn read_plugin_config(&self) -> Option<Json> {
        let p = self.plugin_config_dir().join("config.json");
        std::fs::read(&p).ok().and_then(|b| Json::parse(&b).ok())
    }

    pub fn read_host_config(&self) -> Option<Json> {
        let p = self.config_path.as_ref()?;
        std::fs::read(p).ok().and_then(|b| Json::parse(&b).ok())
    }

    pub fn default_gpu_device(&self) -> usize {
        if let Some(pcfg) = self.read_plugin_config() {
            if let Some(d) = pcfg.get("device").and_then(Json::as_i64) {
                return d.max(0) as usize;
            }
        }
        if let Some(cfg) = self.read_host_config() {
            if let Some(d) = cfg
                .get("media")
                .and_then(|m| m.get("avatar"))
                .and_then(|a| a.get("device"))
                .and_then(Json::as_i64)
                .or_else(|| cfg.get("media").and_then(|m| m.get("device")).and_then(Json::as_i64))
            {
                return d.max(0) as usize;
            }
        }
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    LongCat,
    Vidu,
}

impl Generator {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "longcat" | "longcat-avatar" | "longcat-avatar-1.6" | "longcat-video-avatar" => Some(Self::LongCat),
            "vidu" | "vidu-s3" => Some(Self::Vidu),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LongCat => "longcat",
            Self::Vidu => "vidu",
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            Self::LongCat => "longcat-avatar-1.6",
            Self::Vidu => "vidu-s3",
        }
    }

    fn requested(body: &Json) -> Result<Option<Self>, String> {
        let Some(value) = body.get("generator") else { return Ok(None) };
        let value = value.as_str().ok_or("generator must be auto, longcat, or vidu")?.trim();
        if value.is_empty() || value.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        Self::parse(value)
            .map(Some)
            .ok_or_else(|| format!("unknown avatar generator {value:?}, expected auto, longcat, or vidu"))
    }
}

#[derive(Clone, Debug)]
pub struct DiscoveredModel {
    pub id: String,
    pub generator: Generator,
    pub fps: usize,
    pub width: usize,
    pub height: usize,
    pub use_refiner: bool,
    pub low_vram: bool,
    pub steps: Option<usize>,
    pub use_distill: Option<bool>,
    pub mix_steps: Option<i64>,
    pub mix_alpha: Option<f64>,
    pub device: Option<usize>,
    pub paths: BTreeMap<String, PathBuf>,
    pub missing: Vec<String>,
    pub enabled: bool,
}

impl DiscoveredModel {
    pub fn has_refiner(&self) -> bool {
        self.generator == Generator::Vidu && self.paths.contains_key("refiner")
    }

    pub fn to_api_model(&self, is_default: bool, loaded: bool) -> Json {
        let is_longcat = self.generator == Generator::LongCat;
        Json::obj([
            ("id", Json::str(&self.id)),
            ("object", Json::str("model")),
            ("created", Json::Int(crate::util::now() as i64)),
            ("owned_by", Json::str("plugin:avatar")),
            ("type", Json::str("avatar")),
            ("default", Json::Bool(is_default)),
            ("loaded", Json::Bool(loaded)),
            ("family", Json::str(self.generator.family())),
            ("generator", Json::str(self.generator.as_str())),
            ("fps", Json::Int(self.fps as i64)),
            ("default_size", Json::str(format!("{}x{}", self.width, self.height))),
            ("refiner_available", Json::Bool(self.has_refiner())),
            ("max_references", Json::Int(if is_longcat { 0 } else { 3 })),
            ("streaming", Json::Bool(true)),
            (
                "streaming_formats",
                Json::Arr(
                    ["mp4", "webm", "mjpeg", "sse"]
                        .into_iter()
                        .map(Json::str)
                        .collect(),
                ),
            ),
            ("files_present", Json::Bool(self.missing.is_empty())),
            (
                "missing_files",
                Json::Arr(self.missing.iter().map(|s| Json::str(s)).collect()),
            ),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedAvatarModel {
    pub name: String,
    pub generator: Generator,
    pub device: usize,
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub use_refiner: bool,
    pub steps: Option<usize>,
    pub jpeg_quality: u8,
    pub idle_timeout: Duration,
    pub worker_bin: PathBuf,
    pub load_payload: Json,
    pub load_key: String,
}

const MODEL_PATH_KEYS: [&str; 13] = [
    "manifest",
    "base",
    "backbone",
    "refiner",
    "lora_a",
    "lora_b",
    "whisper",
    "text_encoder",
    "tokenizer",
    "video_vae",
    "lightvae",
    "audio_vae",
    "wav2vec",
];

/// Discover all available avatar models by combining:
/// 1. Legacy/host config (`media.avatar.models` if present in `OAIY_CONFIG_PATH`),
/// 2. Plugin-local config (`<OAIY_PLUGIN_DATA_DIR>/config.json`), and
/// 3. Dynamic filesystem scan of `OAIY_MODELS_DIR` (so downloading a catalog model in OAIY
///    automatically appears in the avatar plugin with zero core registration code!).
pub fn discover_models(env: &PluginEnv) -> (Vec<DiscoveredModel>, String) {
    let mut by_id: BTreeMap<String, DiscoveredModel> = BTreeMap::new();
    let mut default_model = String::new();

    // 1) Auto-scan all candidate model roots (`OAIY_MODELS_DIR`, host `models_dir`/`downloads.dir`,
    //    and any plugin-local `models_dir`/`models_dirs`) — lowest priority so explicit overrides win.
    let mut scan_roots: Vec<PathBuf> = Vec::new();
    let mut push_root = |p: PathBuf| {
        if p.is_dir() && !scan_roots.iter().any(|x| x == &p) {
            scan_roots.push(p);
        }
    };
    if let Some(mdir) = &env.models_dir {
        push_root(mdir.clone());
    }
    if let Some(cfg) = env.read_host_config() {
        for raw in [
            cfg.get("downloads").map_or("", |d| str_or(d, "dir", "")),
            str_or(&cfg, "models_dir", ""),
        ] {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                push_root(resolve_path(&env.config_root, trimmed));
            }
        }
    }
    if let Some(pcfg) = env.read_plugin_config() {
        let one = str_or(&pcfg, "models_dir", "").trim();
        if !one.is_empty() {
            push_root(resolve_path(&env.plugin_config_dir(), one));
        }
        if let Some(arr) = pcfg.get("models_dirs").and_then(Json::as_array) {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    push_root(resolve_path(&env.plugin_config_dir(), s));
                }
            }
        }
    }
    for mdir in &scan_roots {
        for m in scan_models_dir(mdir) {
            by_id.entry(m.id.clone()).or_insert(m);
        }
    }

    // 2) Legacy read-only `media.avatar` from OAIY_CONFIG_PATH (if the user already configured one).
    if let Some(cfg) = env.read_host_config() {
        if let Some(avatar) = cfg.get("media").and_then(|m| m.get("avatar")) {
            let def = str_or(avatar, "default_model", "").trim();
            if !def.is_empty() {
                default_model = def.to_string();
            }
            if let Some(models) = avatar.get("models") {
                for (name, m) in models.members() {
                    let parsed = parse_configured_model(name, m, avatar, &env.config_root);
                    by_id.insert(parsed.id.clone(), parsed);
                }
            }
        }
    }

    // 3) Plugin-owned `<data_dir>/config.json` (highest priority).
    if let Some(pcfg) = env.read_plugin_config() {
        let def = str_or(&pcfg, "default_model", "").trim();
        if !def.is_empty() {
            default_model = def.to_string();
        }
        if let Some(models) = pcfg.get("models") {
            for (name, m) in models.members() {
                let parsed = parse_configured_model(name, m, &pcfg, &env.plugin_config_dir());
                by_id.insert(parsed.id.clone(), parsed);
            }
        }
    }

    // Explicit configuration wins over scanned entries with the same id.
    let mut models: Vec<DiscoveredModel> = by_id.into_values().filter(|m| m.enabled).collect();
    // Prefer models with all files present first, then alphabetical.
    models.sort_by(|a, b| {
        a.missing
            .is_empty()
            .cmp(&b.missing.is_empty())
            .reverse()
            .then_with(|| a.id.cmp(&b.id))
    });

    // Resolve effective default.
    if default_model.is_empty() || !models.iter().any(|m| m.id == default_model) {
        default_model = models
            .iter()
            .find(|m| m.missing.is_empty())
            .or_else(|| models.first())
            .map(|m| m.id.clone())
            .unwrap_or_default();
    }
    (models, default_model)
}

fn parse_configured_model(name: &str, m: &Json, section: &Json, root: &Path) -> DiscoveredModel {
    let generator = Generator::parse(str_or(m, "generator", str_or(m, "family", "")))
        .unwrap_or_else(|| {
            if name.to_ascii_lowercase().contains("longcat") {
                Generator::LongCat
            } else {
                Generator::Vidu
            }
        });
    let is_longcat = generator == Generator::LongCat;
    let width = m
        .get("width")
        .and_then(Json::as_i64)
        .unwrap_or_else(|| {
            if is_longcat {
                448
            } else {
                int_or(section, "width", 480)
            }
        })
        .clamp(160, 1280) as usize;
    let height = m
        .get("height")
        .and_then(Json::as_i64)
        .unwrap_or_else(|| {
            if is_longcat {
                256
            } else {
                int_or(section, "height", 288)
            }
        })
        .clamp(160, 1280) as usize;
    let fps = m
        .get("fps")
        .and_then(Json::as_i64)
        .unwrap_or(if is_longcat {
            25
        } else {
            int_or(section, "fps", AVATAR_FPS_DEFAULT as i64)
        })
        .clamp(12, 60) as usize;
    let use_refiner = m
        .get("use_refiner")
        .and_then(Json::as_bool)
        .unwrap_or_else(|| bool_or(section, "use_refiner", false));
    let low_vram = m
        .get("low_vram")
        .and_then(Json::as_bool)
        .unwrap_or_else(|| bool_or(section, "low_vram", false));
    let steps = m
        .get("steps")
        .and_then(Json::as_i64)
        .filter(|&s| s > 0)
        .map(|s| s.clamp(1, 50) as usize);
    let device = m
        .get("device")
        .and_then(Json::as_i64)
        .or_else(|| section.get("device").and_then(Json::as_i64))
        .map(|d| d.max(0) as usize);

    let mut paths = BTreeMap::new();
    let mut missing = Vec::new();
    for k in MODEL_PATH_KEYS {
        let raw = str_or(m, k, "").trim();
        if !raw.is_empty() {
            let p = resolve_path(root, raw);
            if !p.exists() {
                missing.push(k.to_string());
            }
            paths.insert(k.to_string(), p);
        }
    }
    DiscoveredModel {
        id: name.to_string(),
        generator,
        fps,
        width,
        height,
        use_refiner,
        low_vram,
        steps,
        use_distill: m.get("use_distill").and_then(Json::as_bool),
        mix_steps: m.get("mix_steps").and_then(Json::as_i64),
        mix_alpha: m.get("mix_alpha").and_then(Json::as_f64),
        device,
        paths,
        missing,
        enabled: bool_or(m, "enabled", true),
    }
}

/// A named model pins the choice. A generator alone constrains the configured default
/// and then falls back to the first complete model in that family, never the other one.
fn select_model<'a>(
    models: &'a [DiscoveredModel],
    default_id: &str,
    body: &Json,
) -> Result<&'a DiscoveredModel, String> {
    let generator = Generator::requested(body)?;
    let requested = str_or(body, "model", "").trim();
    let matches = |m: &&DiscoveredModel| generator.is_none_or(|g| g == m.generator);
    let model = if !requested.is_empty() {
        let m = models.iter().find(|m| m.id == requested)
            .or_else(|| models.iter().find(|m| m.generator.family().eq_ignore_ascii_case(requested)))
            .ok_or_else(|| format!("unknown or unavailable avatar model {requested:?}"))?;
        if !matches(&m) {
            return Err(format!("avatar model {requested:?} requires generator {:?}", m.generator.as_str()));
        }
        m
    } else {
        models.iter().filter(matches).find(|m| m.id == default_id && m.missing.is_empty())
            .or_else(|| models.iter().find(matches))
            .ok_or_else(|| match generator {
                Some(g) => format!("no avatar model installed for generator {:?}", g.as_str()),
                None => "no avatar model found (download LongCat-Video-Avatar or Vidu-S3 Avatar Mini in Get models)".into(),
            })?
    };
    if !model.missing.is_empty() {
        return Err(format!("avatar model {:?} is missing {}", model.id, model.missing.join(", ")));
    }
    if model.generator == Generator::LongCat {
        if bool_or(body, "use_refiner", false) {
            return Err("the HD refiner requires the Vidu generator".into());
        }
        if body.get("references").or_else(|| body.get("images"))
            .and_then(Json::as_array).is_some_and(|a| !a.is_empty())
        {
            return Err("additional reference images require the Vidu generator".into());
        }
    }
    Ok(model)
}

/// Resolve once per request so live sessions, pack bakes and offline clips share the
/// same defaults, validation and persistent-worker identity.
pub fn resolve_avatar_model(env: &PluginEnv, body: &Json) -> Result<ResolvedAvatarModel, String> {
    let (models, default_id) = discover_models(env);
    let m = select_model(&models, &default_id, body)?;
    let use_refiner = m.generator == Generator::Vidu && bool_or(body, "use_refiner", m.use_refiner);
    let low_vram = m.generator == Generator::LongCat && bool_or(body, "low_vram", m.low_vram);
    let steps = body.get("steps").and_then(Json::as_i64).filter(|&s| s > 0)
        .map(|s| s.clamp(1, 50) as usize).or(m.steps);
    let device = m.device.unwrap_or_else(|| env.default_gpu_device());
    let host_avatar = env
        .read_host_config()
        .and_then(|c| c.get("media").and_then(|m| m.get("avatar")).cloned());
    let plugin_cfg = env.read_plugin_config();
    let jpeg_quality = plugin_cfg
        .as_ref()
        .and_then(|c| c.get("jpeg_quality").and_then(Json::as_i64))
        .or_else(|| host_avatar.as_ref().and_then(|a| a.get("jpeg_quality").and_then(Json::as_i64)))
        .unwrap_or(90)
        .clamp(10, 100) as u8;
    let idle_secs = plugin_cfg
        .as_ref()
        .and_then(|c| c.get("idle_timeout_secs").and_then(Json::as_i64))
        .or_else(|| host_avatar.as_ref().and_then(|a| a.get("idle_timeout_secs").and_then(Json::as_i64)))
        .unwrap_or(300)
        .clamp(10, 86_400) as u64;

    let worker_bin = env.worker_bin();
    let ffmpeg = env.ffmpeg_bin();

    let mut fields: Vec<(String, Json)> = vec![
        ("op".into(), Json::str("load")),
        ("family".into(), Json::str(m.generator.family())),
        ("device".into(), Json::Int(device as i64)),
        ("use_refiner".into(), Json::Bool(use_refiner)),
        ("low_vram".into(), Json::Bool(low_vram)),
        ("ffmpeg".into(), Json::str(ffmpeg.to_string_lossy().into_owned())),
    ];
    if let Some(st) = steps {
        fields.push(("steps".into(), Json::Int(st as i64)));
    }
    if let Some(distill) = m.use_distill {
        fields.push(("use_distill".into(), Json::Bool(distill)));
    }
    if let Some(ms) = m.mix_steps {
        fields.push(("mix_steps".into(), Json::Int(ms)));
    }
    if let Some(ma) = m.mix_alpha {
        fields.push(("mix_alpha".into(), Json::Num(ma)));
    }
    for (k, p) in &m.paths {
        fields.push((k.clone(), Json::str(p.to_string_lossy())));
    }
    let load_payload = Json::Obj(fields);
    let load_key = format!("{}|{}|{}", worker_bin.display(), m.id, load_payload.to_json());

    Ok(ResolvedAvatarModel {
        name: m.id.clone(),
        generator: m.generator,
        device,
        width: m.width,
        height: m.height,
        fps: m.fps,
        use_refiner,
        steps,
        jpeg_quality,
        idle_timeout: Duration::from_secs(idle_secs),
        worker_bin,
        load_payload,
        load_key,
    })
}

// ── Filesystem scanner for Vidu-S3 & LongCat-Video-Avatar bundles ────────────

fn scan_models_dir(root: &Path) -> Vec<DiscoveredModel> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        if let Some(m) = detect_avatar_dir(&dir) {
            out.push(m);
        }
    }
    out
}

fn slug(name: &str) -> String {
    let mut s = String::new();
    let mut dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            s.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !s.is_empty() && !dash {
            s.push('-');
            dash = true;
        }
    }
    s.trim_end_matches('-').to_string()
}

fn has_ext(dir: &Path, ext: &str) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        let p = e.path();
        p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case(ext))
    })
}

pub fn detect_avatar_dir(dir: &Path) -> Option<DiscoveredModel> {
    let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("avatar");
    let id = slug(dir_name);

    // 1) Compact LongCat-Video-Avatar GGUF bundle (Q4_K_M / Q5_K_M / Q6_K / Q8_0).
    for sub in [dir.to_path_buf(), dir.join("diffusion_models")] {
        if let Ok(rd) = std::fs::read_dir(&sub) {
            let mut hits: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                        && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                            let low = n.to_ascii_lowercase();
                            low.contains("longcat") && !low.contains("umt5")
                        })
                })
                .collect();
            hits.sort();
            if let Some(gguf) = hits.into_iter().next() {
                let mut paths = BTreeMap::new();
                paths.insert("base".into(), dir.to_path_buf());
                paths.insert("backbone".into(), gguf);
                let missing = attach_longcat_siblings(dir, &mut paths);
                return Some(DiscoveredModel {
                    id,
                    generator: Generator::LongCat,
                    fps: 25,
                    width: 448,
                    height: 256,
                    use_refiner: false,
                    low_vram: false,
                    steps: Some(6),
                    use_distill: Some(true),
                    mix_steps: None,
                    mix_alpha: None,
                    device: None,
                    paths,
                    missing,
                    enabled: true,
                });
            }
        }
    }

    // 2) Official LongCat-Video-Avatar-1.6 INT8 / BF16 Dual-LoRA bundle.
    let model_index = std::fs::read(dir.join("model_index.json"))
        .ok()
        .and_then(|b| Json::parse(&b).ok());
    let is_longcat_bundle = model_index
        .as_ref()
        .is_some_and(|idx| str_or(idx, "model_name", "").contains("LongCat-Video-Avatar"))
        || ((dir.join("base_model_int8").is_dir() || dir.join("base_model").is_dir())
            && dir.join("whisper-large-v3").is_dir());
    if is_longcat_bundle {
        let mut paths = BTreeMap::new();
        paths.insert("base".into(), dir.to_path_buf());
        let dit_int8 = dir.join("base_model_int8");
        let dit_bf16 = dir.join("base_model");
        if dit_int8.is_dir() && has_ext(&dit_int8, "safetensors") {
            paths.insert("backbone".into(), dit_int8);
        } else if dit_bf16.is_dir() && has_ext(&dit_bf16, "safetensors") {
            paths.insert("backbone".into(), dit_bf16);
        }
        let missing = attach_longcat_siblings(dir, &mut paths);
        return Some(DiscoveredModel {
            id,
            generator: Generator::LongCat,
            fps: 25,
            width: 448,
            height: 256,
            use_refiner: false,
            low_vram: false,
            steps: Some(8),
            use_distill: Some(true),
            mix_steps: None,
            mix_alpha: None,
            device: None,
            paths,
            missing,
            enabled: true,
        });
    }

    // 3) Vidu-S3 Avatar Mini manifest bundle (INT4) or official GensPI INT8 layout.
    for manifest_name in ["avatar-mini-int4.json", "avatar-mini.json", "vidu-s3.json"] {
        let mp = dir.join(manifest_name);
        if mp.is_file() {
            return detect_vidu_s3_manifest(&id, &mp);
        }
    }
    let genspi_bb = dir.join("avatar-mini").join("backbone").join("quantized");
    if genspi_bb.is_dir() && has_ext(&genspi_bb, "safetensors") {
        let mut paths = BTreeMap::new();
        paths.insert("base".into(), dir.to_path_buf());
        paths.insert("backbone".into(), genspi_bb);
        let missing = attach_vidu_s3_siblings(dir, &mut paths);
        return Some(DiscoveredModel {
            id,
            generator: Generator::Vidu,
            fps: 24,
            width: 480,
            height: 288,
            use_refiner: false,
            low_vram: false,
            steps: None,
            use_distill: None,
            mix_steps: None,
            mix_alpha: None,
            device: None,
            paths,
            missing,
            enabled: true,
        });
    }

    None
}

fn detect_vidu_s3_manifest(id: &str, path: &Path) -> Option<DiscoveredModel> {
    let bytes = std::fs::read(path).ok()?;
    let j = Json::parse(&bytes).ok()?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let root = j.get("components").or_else(|| j.get("files")).unwrap_or(&j);
    let mut paths = BTreeMap::new();
    paths.insert("manifest".into(), path.to_path_buf());
    paths.insert("base".into(), base.to_path_buf());
    for field in [
        "backbone",
        "refiner",
        "text_encoder",
        "video_vae",
        "lightvae",
        "audio_vae",
        "wav2vec",
    ] {
        if let Some(rel) = root.get(field).and_then(Json::as_str).filter(|s| !s.trim().is_empty()) {
            let p = resolve_path(base, rel);
            if p.exists() {
                paths.insert(field.into(), p);
            }
        }
    }
    let missing = attach_vidu_s3_siblings(base, &mut paths);
    Some(DiscoveredModel {
        id: id.to_string(),
        generator: Generator::Vidu,
        fps: 24,
        width: 480,
        height: 288,
        use_refiner: false,
        low_vram: false,
        steps: None,
        use_distill: None,
        mix_steps: None,
        mix_alpha: None,
        device: None,
        paths,
        missing,
        enabled: true,
    })
}

fn attach_longcat_siblings(dir: &Path, paths: &mut BTreeMap<String, PathBuf>) -> Vec<String> {
    let mut roots: Vec<PathBuf> = vec![dir.to_path_buf()];
    if let Some(p) = dir.parent() {
        let sib = p.join("LongCat-Video");
        if sib.is_dir() {
            roots.push(sib);
        }
    }
    let find_in = |rels: &[&str]| -> Option<PathBuf> {
        for r in &roots {
            for rel in rels {
                let p = r.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
        None
    };
    let find_matching = |subdirs: &[&str], pred: &dyn Fn(&str) -> bool| -> Option<PathBuf> {
        for r in &roots {
            for sub in subdirs {
                let base = if sub.is_empty() { r.clone() } else { r.join(sub) };
                let Ok(rd) = std::fs::read_dir(&base) else { continue };
                let mut hits: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| pred(&n.to_ascii_lowercase()))
                    })
                    .collect();
                hits.sort();
                if let Some(hit) = hits.into_iter().next() {
                    return Some(hit);
                }
            }
        }
        None
    };

    if !paths.contains_key("lora_a") {
        if let Some(la) = find_in(&[
            "loraA/lora.safetensors",
            "dmd_lora.safetensors",
            "lora/dmd_lora.safetensors",
            "loras/dmd_lora.safetensors",
        ]) {
            paths.insert("lora_a".into(), la);
        }
    }
    if !paths.contains_key("lora_b") {
        if let Some(lb) = find_in(&["loraB/lora.safetensors"]) {
            paths.insert("lora_b".into(), lb);
        }
    }
    if !paths.contains_key("whisper") {
        if let Some(wh) = find_in(&[
            "whisper_large_v3_encoder_fp16.safetensors",
            "audio_encoders/whisper_large_v3_encoder_fp16.safetensors",
            "whisper-large-v3/model.safetensors",
            "whisper-large-v3",
        ])
        .or_else(|| {
            find_matching(&["", "audio_encoders"], &|n| {
                n.contains("whisper") && n.ends_with(".safetensors")
            })
        }) {
            paths.insert("whisper".into(), wh);
        }
    }
    if !paths.contains_key("video_vae") {
        if let Some(v) = find_in(&[
            "wan_2.1_vae.safetensors",
            "vae/wan_2.1_vae.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "vae",
        ])
        .or_else(|| {
            find_matching(&["", "vae"], &|n| {
                n.contains("wan") && n.contains("vae") && n.ends_with(".safetensors")
            })
        }) {
            paths.insert("video_vae".into(), v);
        }
    }
    if !paths.contains_key("text_encoder") {
        if let Some(te) = find_matching(&["", "text_encoders"], &|n| {
            n.contains("umt5") && (n.ends_with(".gguf") || n.ends_with(".safetensors"))
        })
        .or_else(|| find_in(&["text_encoder"]).filter(|p| p.is_dir() && has_ext(p, "safetensors")))
        {
            paths.insert("text_encoder".into(), te);
        }
    }
    if !paths.contains_key("tokenizer") {
        if let Some(tok) = find_in(&["tokenizer.json", "tokenizer/tokenizer.json", "tokenizer"]) {
            paths.insert("tokenizer".into(), tok);
        }
    }

    let mut missing = Vec::new();
    for req in ["backbone", "whisper", "video_vae", "text_encoder", "tokenizer"] {
        if !paths.contains_key(req) {
            missing.push(req.to_string());
        }
    }
    missing
}

fn attach_vidu_s3_siblings(base: &Path, paths: &mut BTreeMap<String, PathBuf>) -> Vec<String> {
    let specs: [(&str, &[&str]); 7] = [
        ("backbone", &[
            "diffusion_models/vidu_s3_avatar_mini_backbone_int4.safetensors",
            "vidu_s3_avatar_mini_backbone_int4.safetensors",
            "vidu_s3_avatar_mini_int8_convrot.safetensors",
            "avatar-mini/backbone/quantized",
        ]),
        ("refiner", &[
            "diffusion_models/vidu_s3_avatar_refiner_int8.safetensors",
            "vidu_s3_avatar_refiner_int8.safetensors",
            "refiner/avatar/quantized",
            "refiner/avatar",
        ]),
        ("text_encoder", &[
            "text_encoders/vidu_s3_t5gemma_9b_int4",
            "vidu_s3_t5gemma_9b_int4.safetensors",
            "t5gemma-9b-9b-prefixlm-it",
            "text_encoder",
        ]),
        ("video_vae", &[
            "vae/vidu_s3_wan22_encoder_bf16.safetensors",
            "vidu_s3_wan22_encoder_bf16.safetensors",
            "Wan2.2_VAE.pth",
        ]),
        ("lightvae", &[
            "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
            "vidu_s3_lightvae_decoder_pruned.safetensors",
            "lightvae/decoder.safetensors",
            "lightvae",
        ]),
        ("audio_vae", &[
            "vae/vidu_s3_avatar_dac_fp32.safetensors",
            "vidu_s3_avatar_dac_fp32.safetensors",
            "audio_vae/model.safetensors",
            "audio_vae",
        ]),
        ("wav2vec", &[
            "audio_encoders/vidu_s3_wav2vec2_base_960h",
            "vidu_s3_wav2vec2_base_960h.safetensors",
            "wav2vec2-base-960h/model.safetensors",
            "wav2vec2-base-960h",
        ]),
    ];
    for (field, cands) in specs {
        if paths.contains_key(field) {
            continue;
        }
        for rel in cands {
            let p = base.join(rel);
            if p.exists() {
                paths.insert(field.into(), p);
                break;
            }
        }
    }
    let mut missing = Vec::new();
    for req in ["backbone", "text_encoder", "video_vae", "lightvae", "audio_vae", "wav2vec"] {
        if !paths.contains_key(req) {
            missing.push(req.to_string());
        }
    }
    missing
}
