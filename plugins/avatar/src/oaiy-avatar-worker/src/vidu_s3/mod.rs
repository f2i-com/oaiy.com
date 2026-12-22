//! Native pure-Rust + WebGPU Vidu-S3 Avatar inference pipeline and live streaming worker.
//!
//! Supports quantized Vidu-S3 Avatar Mini checkpoints:
//! - `locraftapp/vidu-s3-avatar-mini-int4` (W4A16 INT4 g=128 backbone & T5Gemma -> `Q4_0`, ungated)
//! - Official `GensPI/Vidu-S3` (W8A8 INT8 g=64 backbone & refiner -> `Q8_0`)
//! - `DeepBeepMeep/Vidu-S3` (Comfy Kitchen ConvRot INT8)
//! - Unquantized BF16 / F16 / F32 safetensors
//!
//! Provides two execution modes:
//! 1. Offline clip generation (`generate_clip`) — renders a portrait + audio (+ optional prompt
//!    timeline & 0–3 reference images) to an H.264/AAC `.mp4` + preview `.png` via FFmpeg.
//! 2. Persistent live streaming worker (`serve_avatar`, `oaiy-media --serve-avatar`) — keeps all
//!    models warm in VRAM and steps 0.5-second (12-frame @ 24 fps, 24,000 stereo 48 kHz samples)
//!    chunks continuously over stdin/stdout JSON-lines for OAIY Studio's live Avatar gateway.

pub mod backbone;
pub mod dac;
pub mod pack;
pub mod refiner;
pub mod t5gemma;
pub mod vae;
pub mod wav2vec;
pub mod weights;

use candle_core::Result;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use oaiy_engine::json::Json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const AVATAR_FPS: usize = 24;
pub const CHUNK_VIDEO_FRAMES: usize = 12; // 3 latent frames * 4 temporal upsample = 0.5 s @ 24 fps
pub const DEFAULT_WIDTH: usize = 480;
pub const DEFAULT_HEIGHT: usize = 288;
pub const MAX_REFERENCES: usize = 3;
pub const DEFAULT_DIRECTION_PROMPT: &str = "The person looks naturally into the camera, talking calmly and conversationally with subtle, realistic lip movements, gentle blinking, and minimal relaxed head motion. Keep the camera completely stationary and the background completely static and unchanged.";

/// Wrap casual single-line user direction prompts in Vidu-S3's native structured markdown
/// schema (`# Multimodal Input Description`, `# Visual Style`, `# Static Description`,
/// `# Retention Analysis`, `# Shot Overview`, `# Dynamic Description`, `# Frame Overlays`).
///
/// Vidu-S3 Avatar was trained exclusively on structured scene-anchored prompts; feeding an
/// unstructured 1-line prompt leaves `<Scene1>` and camera stability unspecified and causes the
/// DiT backbone to drift or hallucinate background objects over multi-second streaming sessions.
/// Pre-structured prompts (already containing `# Static Description` or `# Dynamic Description`)
/// are passed through verbatim.
pub fn format_vidu_s3_direction_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains("# Static Description") || trimmed.contains("# Dynamic Description") {
        return trimmed.to_string();
    }
    let direction = if trimmed.is_empty() {
        DEFAULT_DIRECTION_PROMPT
    } else {
        trimmed
    };
    let multimodal = if direction.contains("<Image") {
        "Use the provided reference image(s) as directed while keeping <Subject1> and <Scene1> consistent with the first frame."
    } else {
        "None"
    };
    format!(
        "# Multimodal Input Description\n\
{multimodal}\n\n\
# Visual Style\n\
Matching the exact visual style, lighting, color palette, and texture of the first frame, shot on a locked-off stationary camera with consistent, even illumination.\n\n\
# Static Description\n\
<Subject1>: The exact person or character from the first frame, preserving identical face, hair, clothing, and framing.\n\
<Scene1>: The exact same background and environment from the first frame. The background, colors, lighting, and all surroundings stay completely in place, steady, and unchanged throughout, with no new objects, shadows, furniture, or movement appearing.\n\n\
# Retention Analysis\n\
None\n\n\
# Shot Overview\n\
In <Scene1>, <Subject1> remains steadily framed facing the fixed camera while speaking and reacting naturally.\n\n\
# Dynamic Description\n\
The camera stays completely fixed and stationary at eye level on a tripod with zero panning, zooming, tilting, or reframing, keeping <Subject1> stably centered against <Scene1> with eyes and mouth unobstructed. The entire background behind <Subject1> stays completely motionless and unchanged throughout.\n\n\
{direction}\n\n\
While speaking, <Subject1>'s lips move gently and naturally at everyday conversational amplitude, parting softly for vowels and closing lightly for consonants with minimal, relaxed jaw motion. These subtle mouth shapes flow smoothly into one another without exaggeration, keeping the rest of the face calm and lifelike.\n\n\
# Frame Overlays\n\
No subtitles, watermarks, graphics, or other overlays are visible in the frame."
    )
}

/// Distinct subtle ambient motion choreographies for pre-baked silent idle loops (`0..6`).
/// Every loop shares the identical tripod-locked `<Subject1>` + `<Scene1>` anchor, keeps the lips
/// softly closed, and returns smoothly to the neutral starting head position by the end so any
/// loop can chain into any other seamlessly.
pub const IDLE_LOOP_CHOREOGRAPHIES: [&str; 6] = [
    "<Subject1> listens calmly and attentively with lips softly closed in a relaxed, natural resting expression, gentle rhythmic chest/shoulder breathing, one soft natural eye blink, and a calm return to the neutral starting position. <Subject1> is completely silent with the mouth comfortably closed throughout.",
    "<Subject1> listens warmly with lips softly closed, performing a very subtle micro head tilt slightly to one side and gently returning back to the centered starting posture while breathing softly and blinking naturally. <Subject1> stays completely silent with the mouth closed throughout.",
    "<Subject1> listens attentively with lips softly closed, giving one small understated attentive nod, blinking softly, and settling smoothly back into the neutral starting head angle. <Subject1> stays completely silent with the mouth closed throughout.",
    "<Subject1> listens peacefully with lips softly closed in a calm expression, showing a tiny relaxed eyebrow micro-lift and gentle gaze settle while breathing effortlessly, returning cleanly to the neutral starting pose. <Subject1> is completely silent and keeps the mouth closed throughout.",
    "<Subject1> listens attentively with lips softly closed, softening into a faint warm closed-lip smile with subtle eye crinkle and gently relaxing back to the calm neutral starting expression. <Subject1> does not speak and keeps the mouth softly closed throughout.",
    "<Subject1> listens quietly with lips softly closed, making a tiny relaxed head tilt to the opposite side with one soft natural eye blink and easing smoothly back to the exact centered starting position. <Subject1> is completely silent and keeps the mouth softly closed throughout.",
];

/// Build a companion closed-mouth ambient listening prompt for a specific idle loop variation
/// (`loop_idx % 4`), anchored to the exact same `<Subject1>` and `<Scene1>` schema as
/// `format_vidu_s3_direction_prompt`.
pub fn format_vidu_s3_idle_loop_prompt(raw: &str, loop_idx: usize) -> String {
    let trimmed = raw.trim();
    let multimodal = if trimmed.contains("<Image") {
        "Use the provided reference image(s) as directed while keeping <Subject1> and <Scene1> consistent with the first frame."
    } else {
        "None"
    };
    let choreo = IDLE_LOOP_CHOREOGRAPHIES[loop_idx % IDLE_LOOP_CHOREOGRAPHIES.len()];
    format!(
        "# Multimodal Input Description\n\
{multimodal}\n\n\
# Visual Style\n\
Matching the exact visual style, lighting, color palette, and texture of the first frame, shot on a locked-off stationary camera with consistent, even illumination.\n\n\
# Static Description\n\
<Subject1>: The exact person or character from the first frame, preserving identical face, hair, clothing, and framing.\n\
<Scene1>: The exact same background and environment from the first frame. The background, colors, lighting, and all surroundings stay completely in place, steady, and unchanged throughout, with no new objects, shadows, furniture, or movement appearing.\n\n\
# Retention Analysis\n\
None\n\n\
# Shot Overview\n\
In <Scene1>, <Subject1> remains steadily framed facing the fixed camera while calmly listening in silence.\n\n\
# Dynamic Description\n\
The camera stays completely fixed and stationary at eye level on a tripod with zero panning, zooming, tilting, or reframing, keeping <Subject1> stably centered against <Scene1>. The entire background behind <Subject1> stays completely motionless and unchanged throughout.\n\n\
{choreo}\n\n\
# Frame Overlays\n\
No subtitles, watermarks, graphics, or other overlays are visible in the frame."
    )
}

/// Build the default closed-mouth ambient listening prompt (choreography 0).
pub fn format_vidu_s3_idle_prompt(raw: &str) -> String {
    format_vidu_s3_idle_loop_prompt(raw, 0)
}

fn err(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

/// Resolved file/directory paths for every Vidu-S3 Avatar component.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPaths {
    pub backbone: PathBuf,
    pub refiner: Option<PathBuf>,
    pub text_encoder: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub video_vae: PathBuf,
    pub lightvae: PathBuf,
    pub audio_vae: PathBuf,
    pub wav2vec: PathBuf,
    pub ffmpeg: PathBuf,
}

impl ModelPaths {
    /// Resolve all Vidu-S3 components from a JSON request/command object.
    /// Accepts:
    /// - `manifest` or `base` / `model_dir`: path to `avatar-mini-int4.json`, `model_index.json`,
    ///   a backbone file, or a checkpoint directory.
    /// - Explicit overrides: `backbone`, `refiner`, `text_encoder`, `tokenizer`, `video_vae`,
    ///   `lightvae`, `audio_vae`, `wav2vec`, `ffmpeg`.
    pub fn from_json(j: &Json) -> std::result::Result<Self, String> {
        let get_path = |k: &str| -> Option<PathBuf> {
            j.get(k)
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        };

        let mut backbone = get_path("backbone").or_else(|| get_path("transformer"));
        let mut refiner = get_path("refiner");
        let mut text_encoder = get_path("text_encoder");
        let mut tokenizer = get_path("tokenizer");
        let mut video_vae = get_path("video_vae").or_else(|| get_path("vae"));
        let mut lightvae = get_path("lightvae").or_else(|| get_path("video_decoder"));
        let mut audio_vae = get_path("audio_vae").or_else(|| get_path("dac"));
        let mut wav2vec = get_path("wav2vec").or_else(|| get_path("speech_encoder"));
        let ffmpeg = get_path("ffmpeg").unwrap_or_else(default_ffmpeg);

        // Determine root directory from `manifest`, `base`, `model_dir`, or `backbone`.
        let anchor = get_path("manifest")
            .or_else(|| get_path("base"))
            .or_else(|| get_path("model_dir"))
            .or_else(|| backbone.clone());

        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(a) = &anchor {
            if a.is_file() && a.extension().and_then(|e| e.to_str()) == Some("json") {
                Self::apply_manifest(
                    a,
                    &mut backbone,
                    &mut refiner,
                    &mut text_encoder,
                    &mut tokenizer,
                    &mut video_vae,
                    &mut lightvae,
                    &mut audio_vae,
                    &mut wav2vec,
                );
                if let Some(p) = a.parent() {
                    search_dirs.push(p.to_path_buf());
                }
            } else if a.is_dir() {
                for manifest_name in ["avatar-mini-int4.json", "avatar-mini.json", "vidu-s3.json"] {
                    let mp = a.join(manifest_name);
                    if mp.is_file() {
                        Self::apply_manifest(
                            &mp,
                            &mut backbone,
                            &mut refiner,
                            &mut text_encoder,
                            &mut tokenizer,
                            &mut video_vae,
                            &mut lightvae,
                            &mut audio_vae,
                            &mut wav2vec,
                        );
                    }
                }
                search_dirs.push(a.clone());
            } else if let Some(p) = a.parent() {
                search_dirs.push(p.to_path_buf());
                for manifest_name in ["avatar-mini-int4.json", "avatar-mini.json"] {
                    let mp = p.join(manifest_name);
                    if mp.is_file() {
                        Self::apply_manifest(
                            &mp,
                            &mut backbone,
                            &mut refiner,
                            &mut text_encoder,
                            &mut tokenizer,
                            &mut video_vae,
                            &mut lightvae,
                            &mut audio_vae,
                            &mut wav2vec,
                        );
                    }
                }
            }
        }
        // Also search parent directory (useful for official `GensPI/Vidu-S3/avatar-mini/backbone/quantized`
        // where `lightvae/`, `audio_vae/`, `refiner/` are sibling directories!).
        if let Some(first) = search_dirs.first().cloned() {
            if let Some(p) = first.parent() {
                search_dirs.push(p.to_path_buf());
                if let Some(gp) = p.parent() {
                    search_dirs.push(gp.to_path_buf());
                }
            }
        }

        // Auto-discover missing components across search directories.
        let find_first = |candidates: &[&str]| -> Option<PathBuf> {
            for dir in &search_dirs {
                for rel in candidates {
                    let p = dir.join(rel);
                    if p.exists() {
                        return Some(p);
                    }
                }
            }
            None
        };

        if backbone.is_none() {
            backbone = find_first(&[
                "diffusion_models/vidu_s3_avatar_mini_backbone_int4.safetensors",
                "vidu_s3_avatar_mini_backbone_int4.safetensors",
                "vidu_s3_avatar_mini_int8_convrot.safetensors",
                "avatar-mini/backbone/quantized",
                "backbone/quantized",
                "avatar-mini/backbone",
                "backbone",
            ]);
        }
        if refiner.is_none() {
            refiner = find_first(&[
                "diffusion_models/vidu_s3_avatar_refiner_int8.safetensors",
                "vidu_s3_avatar_refiner_int8.safetensors",
                "refiner/avatar/quantized",
                "refiner/avatar",
                "refiner",
            ]);
        }
        if text_encoder.is_none() {
            text_encoder = find_first(&[
                "text_encoders/vidu_s3_t5gemma_9b_int4",
                "vidu_s3_t5gemma_9b_int4.safetensors",
                "t5gemma-9b-9b-prefixlm-it",
                "text_encoder",
                "t5gemma",
            ]);
        }
        if tokenizer.is_none() {
            tokenizer = find_first(&[
                "text_encoders/vidu_s3_t5gemma_9b_int4/tokenizer.json",
                "tokenizer.json",
                "t5gemma-9b-9b-prefixlm-it/tokenizer.json",
                "text_encoder/tokenizer.json",
            ]);
        }
        if video_vae.is_none() {
            video_vae = find_first(&[
                "vae/vidu_s3_wan22_encoder_bf16.safetensors",
                "vidu_s3_wan22_encoder_bf16.safetensors",
                "Wan2.2_VAE.pth",
                "Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
                "video_vae/Wan2.2_VAE.pth",
                "video_vae",
            ]);
        }
        if lightvae.is_none() {
            lightvae = find_first(&[
                "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
                "vidu_s3_lightvae_decoder_pruned.safetensors",
                "lightvae/decoder.safetensors",
                "lightvae",
            ]);
        }
        if audio_vae.is_none() {
            audio_vae = find_first(&[
                "vae/vidu_s3_avatar_dac_fp32.safetensors",
                "vidu_s3_avatar_dac_fp32.safetensors",
                "audio_vae/model.safetensors",
                "audio_vae",
            ]);
        }
        if wav2vec.is_none() {
            wav2vec = find_first(&[
                "audio_encoders/vidu_s3_wav2vec2_base_960h",
                "vidu_s3_wav2vec2_base_960h.safetensors",
                "wav2vec2-base-960h/model.safetensors",
                "wav2vec2-base-960h",
                "wav2vec2",
            ]);
        }

        let need = |v: Option<PathBuf>, label: &str| -> std::result::Result<PathBuf, String> {
            let p = v.ok_or_else(|| format!("vidu-s3: missing required {label} path"))?;
            if !p.exists() {
                return Err(format!("vidu-s3: {label} path does not exist: {}", p.display()));
            }
            Ok(p)
        };

        Ok(Self {
            backbone: need(backbone, "backbone")?,
            refiner: refiner.filter(|p| p.exists()),
            text_encoder: need(text_encoder, "text_encoder (T5Gemma)")?,
            tokenizer: tokenizer.filter(|p| p.exists()),
            video_vae: need(video_vae, "video_vae (Wan2.2 encoder)")?,
            lightvae: need(lightvae, "lightvae (pruned Wan2.2 decoder)")?,
            audio_vae: need(audio_vae, "audio_vae (48kHz stereo DAC)")?,
            wav2vec: need(wav2vec, "wav2vec (wav2vec2-base-960h)")?,
            ffmpeg,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_manifest(
        manifest_path: &Path,
        backbone: &mut Option<PathBuf>,
        refiner: &mut Option<PathBuf>,
        text_encoder: &mut Option<PathBuf>,
        tokenizer: &mut Option<PathBuf>,
        video_vae: &mut Option<PathBuf>,
        lightvae: &mut Option<PathBuf>,
        audio_vae: &mut Option<PathBuf>,
        wav2vec: &mut Option<PathBuf>,
    ) {
        let Ok(bytes) = std::fs::read(manifest_path) else {
            return;
        };
        let Ok(j) = Json::parse(&bytes) else {
            return;
        };
        let base = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        let resolve = |val: Option<&Json>| -> Option<PathBuf> {
            let s = val.and_then(Json::as_str)?.trim();
            if s.is_empty() {
                return None;
            }
            let p = PathBuf::from(s);
            let full = if p.is_absolute() { p } else { base.join(p) };
            full.exists().then_some(full)
        };
        // Supports both flat (`{ "backbone": "..." }`) and nested (`{ "components": { ... } }`) manifests.
        let root = j.get("components").or_else(|| j.get("files")).unwrap_or(&j);
        let pick = |slot: &mut Option<PathBuf>, keys: &[&str]| {
            if slot.is_some() {
                return;
            }
            for &k in keys {
                if let Some(p) = resolve(root.get(k)).or_else(|| resolve(j.get(k))) {
                    *slot = Some(p);
                    return;
                }
            }
        };
        pick(backbone, &["backbone", "transformer", "avatar_backbone"]);
        pick(refiner, &["refiner", "avatar_refiner"]);
        pick(text_encoder, &["text_encoder", "t5gemma"]);
        pick(tokenizer, &["tokenizer"]);
        pick(video_vae, &["video_vae", "wan22_encoder", "vae_encoder", "vae"]);
        pick(lightvae, &["lightvae", "video_decoder", "vae_decoder"]);
        pick(audio_vae, &["audio_vae", "dac"]);
        pick(wav2vec, &["wav2vec", "wav2vec2", "speech_encoder"]);
    }
}

fn default_ffmpeg() -> PathBuf {
    if let Ok(p) = std::env::var("FFMPEG_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    PathBuf::from("ffmpeg")
}

/// Offline clip generation request (`kind: "avatar"` or `kind: "video", model: "vidu-s3"`).
#[derive(Clone, Debug)]
pub struct AvatarRequest {
    pub paths: ModelPaths,
    pub portrait: String,
    pub prompt: String,
    pub prompt_timeline: Vec<(f64, String)>,
    pub audio: Option<String>,
    pub references: Vec<String>,
    pub output: PathBuf,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub duration_secs: f64,
    pub seed: u64,
    pub device: usize,
    pub use_refiner: bool,
    pub raw_prompt: bool,
}

impl AvatarRequest {
    pub fn parse(j: &Json) -> std::result::Result<Self, String> {
        let paths = ModelPaths::from_json(j)?;
        let portrait = j
            .get("portrait")
            .or_else(|| j.get("image"))
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("vidu-s3: portrait (or image) is required")?
            .to_string();
        let prompt = j
            .get("prompt")
            .and_then(Json::as_str)
            .unwrap_or(DEFAULT_DIRECTION_PROMPT)
            .to_string();
        let mut prompt_timeline = Vec::new();
        if let Some(arr) = j.get("prompts").and_then(Json::as_array) {
            for item in arr {
                let t = item.get("start").and_then(Json::as_f64).unwrap_or(0.0).max(0.0);
                if let Some(text) = item.get("text").or_else(|| item.get("prompt")).and_then(Json::as_str) {
                    prompt_timeline.push((t, text.to_string()));
                }
            }
            prompt_timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let audio = j
            .get("audio")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let mut references = Vec::new();
        if let Some(arr) = j
            .get("references")
            .or_else(|| j.get("images"))
            .and_then(Json::as_array)
        {
            for item in arr.iter().take(MAX_REFERENCES) {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    references.push(s.to_string());
                }
            }
        }
        let output = j
            .get("output_dir")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or("vidu-s3: output_dir is required")?;
        let width = j.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
        let height = j.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
        let duration_secs = j
            .get("duration")
            .or_else(|| j.get("seconds"))
            .and_then(Json::as_f64)
            .or_else(|| {
                j.get("frames")
                    .and_then(Json::as_f64)
                    .map(|f| f / AVATAR_FPS as f64)
            })
            .unwrap_or(5.0)
            .clamp(0.5, 600.0);
        let seed = j.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
        let device = j.get("device").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(0, |v| v as usize);
        let use_refiner = j.get("use_refiner").and_then(Json::as_bool).unwrap_or(false)
            && paths.refiner.is_some();
        let raw_prompt = j.get("raw_prompt").and_then(Json::as_bool).unwrap_or(false);

        Ok(Self {
            paths,
            portrait,
            prompt,
            prompt_timeline,
            audio,
            references,
            output,
            width,
            height,
            duration_secs,
            seed,
            device,
            use_refiner,
            raw_prompt,
        })
    }
}

/// Resolve low-resolution backbone dimensions (multiples of 16) preserving portrait aspect ratio
/// unless explicit `req_w`/`req_h` are provided.
pub fn resolve_resolution(
    orig_w: usize,
    orig_h: usize,
    req_w: Option<usize>,
    req_h: Option<usize>,
) -> (usize, usize) {
    let align16 = |v: usize| -> usize { ((v + 8) / 16 * 16).clamp(160, 1280) };
    if let (Some(w), Some(h)) = (req_w, req_h) {
        return (align16(w), align16(h));
    }
    let aspect = (orig_w.max(1) as f64) / (orig_h.max(1) as f64);
    if let Some(w) = req_w {
        let w = align16(w);
        let h = align16((w as f64 / aspect).round() as usize);
        return (w, h);
    }
    if let Some(h) = req_h {
        let h = align16(h);
        let w = align16((h as f64 * aspect).round() as usize);
        return (w, h);
    }
    // Target ~480 * 288 = 138,240 pixels (exact Vidu-S3 Avatar native low-res area).
    let target_area = (DEFAULT_WIDTH * DEFAULT_HEIGHT) as f64;
    let h = (target_area / aspect).sqrt();
    let w = h * aspect;
    (align16(w.round() as usize), align16(h.round() as usize))
}

/// Load an image from a local path, `data:image/...;base64,...` URI, or raw base64 string,
/// center-crop to target aspect ratio, resize to `(width, height)`, and return HWC RGB in `[-1, 1]`.
pub fn load_image_rgb_neg1_1(
    input: &str,
    req_w: Option<usize>,
    req_h: Option<usize>,
) -> Result<(Vec<f32>, usize, usize)> {
    let img = load_dynamic_image(input)?;
    let (ow, oh) = (img.width() as usize, img.height() as usize);
    let (tw, th) = resolve_resolution(ow, oh, req_w, req_h);
    let rgb = crop_and_resize(&img, tw as u32, th as u32);
    let mut out = Vec::with_capacity(tw * th * 3);
    for &b in rgb.as_raw() {
        out.push((b as f32) / 127.5 - 1.0);
    }
    Ok((out, tw, th))
}

fn load_dynamic_image(input: &str) -> Result<image::DynamicImage> {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some((_, b64)) = rest.split_once(";base64,") {
            let bytes = b64_decode(b64).map_err(err)?;
            return image::load_from_memory(&bytes).map_err(candle_core::Error::wrap);
        }
    }
    let path = Path::new(trimmed);
    if path.is_file() {
        return image::open(path).map_err(candle_core::Error::wrap);
    }
    // Fallback: treat as raw base64 image payload.
    let bytes = b64_decode(trimmed).map_err(|e| err(format!("image is neither an existing file nor valid base64: {e}")))?;
    image::load_from_memory(&bytes).map_err(candle_core::Error::wrap)
}

fn crop_and_resize(img: &image::DynamicImage, tw: u32, th: u32) -> image::RgbImage {
    let (ow, oh) = (img.width(), img.height());
    let src_aspect = ow as f64 / oh.max(1) as f64;
    let dst_aspect = tw as f64 / th.max(1) as f64;
    let cropped = if (src_aspect - dst_aspect).abs() > 1e-3 {
        if src_aspect > dst_aspect {
            let new_w = ((oh as f64) * dst_aspect).round().clamp(1.0, ow as f64) as u32;
            let x = (ow - new_w) / 2;
            img.crop_imm(x, 0, new_w, oh)
        } else {
            let new_h = ((ow as f64) / dst_aspect).round().clamp(1.0, oh as f64) as u32;
            // Portrait-friendly upper-third vertical bias so head/eyes stay framed when
            // cropping tall or square portraits to wider resolutions.
            let y = (((oh - new_h) as f64) * 0.25).round() as u32;
            img.crop_imm(0, y, ow, new_h)
        }
    } else {
        img.clone()
    };
    cropped.resize_exact(tw, th, FilterType::Lanczos3).to_rgb8()
}

/// Encode an RGB24 frame (`width * height * 3`) into JPEG bytes at `quality` (`1..=100`).
pub fn encode_jpeg_rgb8(rgb: &[u8], width: usize, height: usize, quality: u8) -> Result<Vec<u8>> {
    if rgb.len() != width * height * 3 {
        candle_core::bail!("encode_jpeg_rgb8: buffer len {} != {}*{}*3", rgb.len(), width, height);
    }
    let mut buf = Vec::with_capacity((width * height) / 2);
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(10, 100));
    enc.encode(rgb, width as u32, height as u32, image::ExtendedColorType::Rgb8)
        .map_err(candle_core::Error::wrap)?;
    Ok(buf)
}

/// Encode a batch of RGB24 frames in parallel across up to 4 CPU worker threads.
pub fn encode_jpegs_parallel(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    quality: u8,
) -> Result<Vec<Vec<u8>>> {
    if frames_rgb.is_empty() {
        return Ok(Vec::new());
    }
    std::thread::scope(|sc| -> Result<Vec<Vec<u8>>> {
        let chunk_sz = frames_rgb.len().div_ceil(4).max(1);
        let mut handles = Vec::new();
        for group in frames_rgb.chunks(chunk_sz) {
            handles.push(sc.spawn(move || -> Result<Vec<Vec<u8>>> {
                let mut out = Vec::with_capacity(group.len());
                for rgb in group {
                    out.push(encode_jpeg_rgb8(rgb, width, height, quality)?);
                }
                Ok(out)
            }));
        }
        let mut all = Vec::with_capacity(frames_rgb.len());
        for h in handles {
            all.extend(h.join().map_err(|_| err("JPEG encode thread panicked"))??);
        }
        Ok(all)
    })
}

/// Load audio from a WAV file path, `data:audio/...;base64,...`, or raw base64 WAV,
/// returning `(left, right)` stereo 48 kHz f32 buffers in `[-1, 1]`.
pub fn load_audio_stereo_48k(input: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    let trimmed = input.trim();
    let bytes = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| err("invalid data URI for audio"))?;
        b64_decode(b64).map_err(err)?
    } else if Path::new(trimmed).is_file() {
        std::fs::read(trimmed)?
    } else {
        b64_decode(trimmed).map_err(|e| err(format!("audio is neither an existing file nor base64 WAV: {e}")))?
    };
    decode_wav_stereo_48k(&bytes)
}

/// Decode RIFF/WAVE bytes (PCM 16/24/32-bit or IEEE float 32-bit, mono or multi-channel)
/// into stereo 48 kHz f32 buffers `(left, right)`.
pub fn decode_wav_stereo_48k(bytes: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        candle_core::bail!("invalid WAV header (expected RIFF/WAVE)");
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - pos >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID's first u16.
            if audio_fmt == 0xFFFE && end - pos >= 26 {
                audio_fmt = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
            break;
        }
        pos = end + (size & 1);
    }
    let raw = data_slice.ok_or_else(|| err("WAV missing data chunk"))?;
    if channels == 0 || sample_rate == 0 {
        candle_core::bail!("WAV missing valid fmt chunk");
    }
    let ch = channels as usize;
    let bps = (bits_per_sample / 8) as usize;
    if bps == 0 {
        candle_core::bail!("WAV invalid bits_per_sample={bits_per_sample}");
    }
    let frame_bytes = ch * bps;
    let n_frames = raw.len() / frame_bytes;
    let mut left = Vec::with_capacity(n_frames);
    let mut right = Vec::with_capacity(n_frames);

    let read_sample = |slice: &[u8]| -> Result<f32> {
        match (audio_fmt, bits_per_sample) {
            (1, 16) => Ok(i16::from_le_bytes([slice[0], slice[1]]) as f32 / 32768.0),
            (1, 24) => {
                let v = (slice[0] as i32) | ((slice[1] as i32) << 8) | ((slice[2] as i8 as i32) << 16);
                Ok(v as f32 / 8_388_608.0)
            }
            (1, 32) => Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f32 / 2_147_483_648.0),
            (3, 32) => Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]).clamp(-1.0, 1.0)),
            (f, b) => candle_core::bail!("unsupported WAV format={f} bits={b}"),
        }
    };

    for f in 0..n_frames {
        let base = f * frame_bytes;
        let l = read_sample(&raw[base..base + bps])?;
        let r = if ch >= 2 {
            read_sample(&raw[base + bps..base + 2 * bps])?
        } else {
            l
        };
        left.push(l);
        right.push(r);
    }
    let sr = sample_rate as usize;
    if sr != dac::AVATAR_AUDIO_RATE {
        left = dac::sinc_resample(&left, sr, dac::AVATAR_AUDIO_RATE);
        right = dac::sinc_resample(&right, sr, dac::AVATAR_AUDIO_RATE);
        let n = left.len().min(right.len());
        left.truncate(n);
        right.truncate(n);
    }
    Ok((left, right))
}

/// Decode interleaved i16 PCM bytes (`channels` = 1 or 2, `sample_rate`) to 48 kHz stereo f32.
pub fn decode_pcm_i16_stereo_48k(
    bytes: &[u8],
    sample_rate: usize,
    channels: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let ch = channels.clamp(1, 2);
    let stride = ch * 2;
    let n_frames = bytes.len() / stride;
    let mut left = Vec::with_capacity(n_frames);
    let mut right = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = f * stride;
        let l = i16::from_le_bytes([bytes[base], bytes[base + 1]]) as f32 / 32768.0;
        let r = if ch == 2 {
            i16::from_le_bytes([bytes[base + 2], bytes[base + 3]]) as f32 / 32768.0
        } else {
            l
        };
        left.push(l);
        right.push(r);
    }
    if sample_rate != dac::AVATAR_AUDIO_RATE && sample_rate > 0 {
        left = dac::sinc_resample(&left, sample_rate, dac::AVATAR_AUDIO_RATE);
        right = dac::sinc_resample(&right, sample_rate, dac::AVATAR_AUDIO_RATE);
        let n = left.len().min(right.len());
        left.truncate(n);
        right.truncate(n);
    }
    Ok((left, right))
}

/// Convert 48 kHz stereo `(left, right)` f32 buffers into interleaved i16 LE PCM bytes.
pub fn encode_stereo_pcm_i16(left: &[f32], right: &[f32]) -> Vec<u8> {
    let n = left.len().min(right.len());
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

fn stereo_to_mono(left: &[f32], right: &[f32]) -> Vec<f32> {
    left.iter()
        .zip(right.iter())
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect()
}

/// Pad or trim a 48 kHz stereo audio slice to exact `CHUNK_SAMPLES` (`24,000` samples = 0.5 s).
fn fit_chunk_samples(left: &mut Vec<f32>, right: &mut Vec<f32>, target: usize) {
    left.resize(target, 0.0);
    right.resize(target, 0.0);
}

// ---------- RFC 4648 Base64 (zero extra dependencies) ----------

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { B64_ALPHA[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64_ALPHA[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub fn b64_decode(input: &str) -> std::result::Result<Vec<u8>, String> {
    let mut table = [255u8; 256];
    for (i, &c) in B64_ALPHA.iter().enumerate() {
        table[c as usize] = i as u8;
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 4 != 0 {
        return Err("base64 length must be a multiple of 4".into());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for quad in clean.chunks_exact(4) {
        let mut vals = [0u8; 4];
        let mut pad = 0usize;
        for (i, &b) in quad.iter().enumerate() {
            if b == b'=' {
                pad += 1;
                vals[i] = 0;
            } else {
                let v = table[b as usize];
                if v == 255 {
                    return Err(format!("invalid base64 byte 0x{b:02x}"));
                }
                vals[i] = v;
            }
        }
        let n = ((vals[0] as u32) << 18)
            | ((vals[1] as u32) << 12)
            | ((vals[2] as u32) << 6)
            | (vals[3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if pad == 0 {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

// ---------- WebGPU Engine & Live Streaming Runtime ----------

#[cfg(feature = "webgpu")]
struct LoadedEngine {
    paths: ModelPaths,
    device: usize,
    gpu: ggml_rs_wgpu::WgpuBackend,
    backbone: backbone::ViduS3AvatarBackbone,
    refiner: Option<refiner::ViduS3AvatarRefiner>,
    lightvae: vae::LightVaeDecoder,
    dac: dac::DacEncoder,
    wav2vec: wav2vec::Wav2Vec2Encoder,
    /// Cached T5Gemma prompt embeddings `(emb, tokens)` so `T5GemmaEncoder` (~6 GB VRAM) is
    /// loaded strictly on demand and dropped immediately after encoding!
    prompt_cache: std::collections::HashMap<String, (Vec<f32>, usize)>,
    /// Cached `(dac_body, speech_body)` for all-zero silence chunks with silent predecessor (saves ~900ms/chunk when idle).
    silent_audio_cache: Option<(Vec<f32>, Vec<f32>)>,
}

#[cfg(feature = "webgpu")]
struct ActiveSession {
    lr_w: usize,
    lr_h: usize,
    out_w: usize,
    out_h: usize,
    use_refiner: bool,
    seed: u64,
    prompt_key: String,
    caption_emb: Vec<f32>,
    caption_tokens: usize,
    /// Companion closed-mouth listening prompt variations (`0..4`) encoded in the same single
    /// T5Gemma load, used when baking distinct subtle ambient idle loops.
    idle_prompts: Vec<(String, Vec<f32>, usize)>,
    /// Saved active speaking prompt while an idle choreography prompt is temporarily active.
    saved_speaking_prompt: Option<(String, Vec<f32>, usize)>,
    /// Encoded portrait latent (`[lh * lw, 48]`) kept so `reset_to_anchor` can re-anchor the
    /// backbone in ~100 ms with zero Wan2.2 / T5Gemma reloads.
    portrait_lat: Vec<f32>,
    /// Decoded resting head frame (`out_w * out_h * 3` RGB8) for seamless loop tail blending.
    head_rgb: Vec<u8>,
    /// Pre-encoded silent head audio conditioning (`8` tokens) reused across anchor resets.
    dac_head: Vec<f32>,
    speech_head: Vec<f32>,
    /// Encoded reference latents (`Vec<(latents, rh, rw)>`, max 3).
    refs: Vec<(Vec<f32>, usize, usize)>,
    /// HR portrait latent (`[2*lh * 2*lw, 48]`) when refiner is active.
    hr_portrait_latent: Option<Vec<f32>>,
    /// Head latent (`[lh * lw, 48]`) held until first body chunk when refiner is active.
    pending_head_lr: Option<Vec<f32>>,
    /// LightVAE streaming causal conv caches.
    vae_state: vae::LightVaeStreamState,
    /// Previous audio chunk (48 kHz stereo) for DAC 5-token overlap & Wav2Vec2 context.
    prev_left: Vec<f32>,
    prev_right: Vec<f32>,
    /// Lookahead CPU-pre-encoded `(audio_key, speech_body)` (Wav2Vec2 only when DAC runs on GPU;
    /// full `(dac_body, speech_body)` if DAC is on CPU) overlapped with the previous GPU chunk.
    prefetched_audio: Option<(u64, Option<Vec<f32>>, Vec<f32>)>,
    chunk_index: usize,
}

#[cfg(feature = "webgpu")]
fn hash_audio_pair(prev_l: &[f32], prev_r: &[f32], l: &[f32], r: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |xs: &[f32]| {
        h ^= xs.len() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        for &v in xs {
            h ^= v.to_bits() as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(prev_l);
    feed(prev_r);
    feed(l);
    feed(r);
    h
}

#[cfg(feature = "webgpu")]
fn encode_audio_features_parallel(
    dac: &dac::DacEncoder,
    wav2vec: &wav2vec::Wav2Vec2Encoder,
    left: &[f32],
    right: &[f32],
    prev_left: &[f32],
    prev_right: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mono = stereo_to_mono(left, right);
    let prev_mono = stereo_to_mono(prev_left, prev_right);
    std::thread::scope(|sc| -> Result<(Vec<f32>, Vec<f32>)> {
        let h_dac = sc.spawn(|| dac.encode_chunk(left, right, Some((prev_left, prev_right))));
        let (speech_b, _) = wav2vec.encode_chunk(
            &mono,
            Some(&prev_mono),
            dac::AVATAR_AUDIO_RATE,
            dac::BODY_AUDIO_TOKENS,
        )?;
        let (dac_b, _) = h_dac
            .join()
            .map_err(|_| err("DAC encode thread panicked"))??;
        Ok((dac_b, speech_b))
    })
}

#[cfg(feature = "webgpu")]
impl LoadedEngine {
    fn load(paths: ModelPaths, device: usize, load_refiner: bool, report: &mut dyn FnMut(Json)) -> Result<Self> {
        let t0 = Instant::now();
        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Initializing WebGPU device")),
        ]));
        let gpu = ggml_rs_wgpu::WgpuBackend::nth(device, None).map_err(|e| err(e.to_string()))?;
        // Pace in-flight Vulkan submissions (default 2, override via `OAIY_AVATAR_IN_FLIGHT`) to
        // prevent WDDM/Blackwell power-limit throttle spikes during continuous real-time streaming.
        let in_flight = std::env::var("OAIY_AVATAR_IN_FLIGHT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2);
        gpu.pieces_in_flight_at_most(in_flight);

        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Loading DAC (WebGPU) & Wav2Vec2 audio encoders")),
        ]));
        let dac = dac::DacEncoder::load_with_gpu(&paths.audio_vae, gpu.clone())?;
        let wav2vec = wav2vec::Wav2Vec2Encoder::load(&paths.wav2vec)?;

        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Loading LightVAE streaming decoder")),
        ]));
        let lightvae = vae::LightVaeDecoder::load(&paths.lightvae, gpu.clone())?;

        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Loading Vidu-S3 Avatar quantized backbone")),
        ]));
        let backbone = backbone::ViduS3AvatarBackbone::load(&paths.backbone, gpu.clone())?;

        let refiner = if load_refiner {
            if let Some(rp) = &paths.refiner {
                report(Json::obj([
                    ("stage", Json::str("loading")),
                    ("detail", Json::str("Loading Vidu-S3 2x Avatar refiner")),
                ]));
                Some(refiner::ViduS3AvatarRefiner::load(rp, gpu.clone())?)
            } else {
                None
            }
        } else {
            None
        };

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        report(Json::obj([
            ("stage", Json::str("loaded")),
            ("quant", Json::str(backbone.quant.label())),
            ("vram_mb", Json::Int((backbone.approx_bytes / (1024 * 1024)) as i64)),
            ("has_refiner", Json::Bool(refiner.is_some())),
            ("load_ms", Json::Int(elapsed_ms as i64)),
        ]));

        Ok(Self {
            paths,
            device,
            gpu,
            backbone,
            refiner,
            lightvae,
            dac,
            wav2vec,
            prompt_cache: std::collections::HashMap::new(),
            silent_audio_cache: None,
        })
    }

    fn approx_vram_mb(&self) -> u64 {
        let total = self.backbone.approx_bytes
            + self.refiner.as_ref().map_or(0, |r| r.approx_bytes)
            + 512 * 1024 * 1024; // LightVAE + WebGPU DAC resident footprint (T5Gemma & Wan2.2 encoder offload on demand)
        total / (1024 * 1024)
    }

    /// Encode one or more direction prompts in a SINGLE on-demand `T5GemmaEncoder` load (~6 GB
    /// VRAM released immediately afterward) with an in-RAM prompt cache so repeated prompts take 0 ms.
    fn encode_prompts_on_demand(&mut self, prompts: &[&str]) -> Result<Vec<(Vec<f32>, usize)>> {
        let missing: Vec<&str> = prompts
            .iter()
            .copied()
            .filter(|p| !self.prompt_cache.contains_key(*p))
            .collect();
        if !missing.is_empty() {
            let mut t5 = t5gemma::T5GemmaEncoder::load(
                &self.paths.text_encoder,
                self.paths.tokenizer.as_deref(),
                self.gpu.clone(),
                1024,
            )?;
            for p in missing {
                if !self.prompt_cache.contains_key(p) {
                    let encoded = t5.encode(p)?;
                    if self.prompt_cache.len() >= 32 {
                        self.prompt_cache.clear();
                    }
                    self.prompt_cache.insert(p.to_string(), encoded);
                }
            }
            drop(t5);
            self.gpu.release_cached();
        }
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            let hit = self
                .prompt_cache
                .get(*p)
                .ok_or_else(|| err("prompt missing from cache after encode"))?;
            out.push(hit.clone());
        }
        Ok(out)
    }

    fn encode_prompt_on_demand(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        let mut v = self.encode_prompts_on_demand(&[prompt])?;
        Ok(v.remove(0))
    }

    /// Encode portrait / reference RGB images via on-demand `Wan22Encoder` (releasing ~800 MB VRAM
    /// immediately after encoding).
    fn encode_images_on_demand(&self, images: &[(&[f32], usize, usize)]) -> Result<Vec<Vec<f32>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let enc = vae::Wan22Encoder::load(&self.paths.video_vae, self.gpu.clone())?;
        let mut out = Vec::with_capacity(images.len());
        for &(rgb, h, w) in images {
            out.push(enc.encode_image(rgb, h, w)?);
        }
        drop(enc);
        self.gpu.release_cached();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn start_session(
        &mut self,
        portrait: &str,
        prompt: &str,
        req_w: Option<usize>,
        req_h: Option<usize>,
        references: &[String],
        seed: u64,
        want_refiner: bool,
    ) -> Result<(ActiveSession, Vec<u8>)> {
        // Release any previous session's GPU KV cache & pooled scratch buffers before encoding the
        // new portrait so back-to-back resolution changes never leave fragmented VRAM behind.
        self.backbone.reset();
        if let Some(refiner) = &mut self.refiner {
            refiner.reset();
        }
        let use_refiner = want_refiner && self.refiner.is_some();
        let (rgb_lr, lr_w, lr_h) = load_image_rgb_neg1_1(portrait, req_w, req_h)?;
        let (lh, lw) = (lr_h / 16, lr_w / 16);

        // Batch portrait + optional HR portrait + optional reference images into a single
        // on-demand Wan2.2 encoder load (~800 MB freed immediately afterward!).
        let hr_rgb = if use_refiner {
            let (hw, hh) = (lr_w * 2, lr_h * 2);
            let (rgb, _, _) = load_image_rgb_neg1_1(portrait, Some(hw), Some(hh))?;
            Some((rgb, hh, hw))
        } else {
            None
        };
        let mut ref_rgbs = Vec::new();
        for r in references.iter().take(MAX_REFERENCES) {
            let (rrgb, rw, rh) = load_image_rgb_neg1_1(r, Some(lr_w), Some(lr_h))?;
            ref_rgbs.push((rrgb, rh, rw));
        }
        let mut enc_batch: Vec<(&[f32], usize, usize)> = Vec::with_capacity(1 + usize::from(hr_rgb.is_some()) + ref_rgbs.len());
        enc_batch.push((rgb_lr.as_slice(), lr_h, lr_w));
        if let Some((ref rgb, hh, hw)) = hr_rgb {
            enc_batch.push((rgb.as_slice(), hh, hw));
        }
        for (rgb, rh, rw) in &ref_rgbs {
            enc_batch.push((rgb.as_slice(), *rh, *rw));
        }
        let mut lats = self.encode_images_on_demand(&enc_batch)?.into_iter();
        let portrait_lat = lats.next().ok_or_else(|| err("portrait encode returned empty"))?;
        let (out_w, out_h, hr_portrait_latent) = if let Some((_, hh, hw)) = hr_rgb {
            (hw, hh, lats.next())
        } else {
            (lr_w, lr_h, None)
        };
        let mut encoded_refs = Vec::with_capacity(ref_rgbs.len());
        for (_, rh, rw) in &ref_rgbs {
            if let Some(rlat) = lats.next() {
                encoded_refs.push((rlat, *rh / 16, *rw / 16));
            }
        }

        let idle_prompt_strs: Vec<String> = (0..IDLE_LOOP_CHOREOGRAPHIES.len())
            .map(|li| format_vidu_s3_idle_loop_prompt(prompt, li))
            .collect();
        let mut batch_refs: Vec<&str> = Vec::with_capacity(1 + idle_prompt_strs.len());
        batch_refs.push(prompt);
        for s in &idle_prompt_strs {
            batch_refs.push(s.as_str());
        }
        let mut encoded_prompts = self.encode_prompts_on_demand(&batch_refs)?;
        let (caption_emb, caption_tokens) = encoded_prompts.remove(0);
        let idle_prompts: Vec<(String, Vec<f32>, usize)> = idle_prompt_strs
            .into_iter()
            .zip(encoded_prompts)
            .map(|(k, (emb, tok))| (k, emb, tok))
            .collect();

        // Head audio conditioning: 1/6 s silence (8,000 samples @ 48 kHz -> 8 audio tokens).
        let head_l = vec![0.0f32; dac::HEAD_SAMPLES];
        let head_r = vec![0.0f32; dac::HEAD_SAMPLES];
        let head_mono = vec![0.0f32; dac::HEAD_SAMPLES];
        let (dac_head, _) = self.dac.encode_chunk(&head_l, &head_r, None)?;
        let (speech_head, _) = self.wav2vec.encode_chunk(
            &head_mono,
            None,
            dac::AVATAR_AUDIO_RATE,
            dac::HEAD_AUDIO_TOKENS,
        )?;

        let ref_slices: Vec<(&[f32], usize, usize)> = encoded_refs
            .iter()
            .map(|(lat, rh, rw)| (lat.as_slice(), *rh, *rw))
            .collect();

        let head_lat = self.backbone.prefill(
            &portrait_lat,
            lh,
            lw,
            prompt,
            &caption_emb,
            caption_tokens,
            &dac_head,
            &speech_head,
            &ref_slices,
            seed,
        )?;

        if let Some(refiner) = &mut self.refiner {
            refiner.reset();
        }
        let mut vae_state = self.lightvae.new_stream_state();

        // Decode head RGB frame (1 frame). When refiner is enabled, keep head latent for the first
        // 4-frame refiner window and return the resized HR portrait as immediate preview frame.
        let head_rgb = if use_refiner {
            let img = load_dynamic_image(portrait)?;
            crop_and_resize(&img, out_w as u32, out_h as u32).into_raw()
        } else {
            self.lightvae
                .decode_chunk_rgb8(&head_lat, 1, lh, lw, &mut vae_state)?
                .pop()
                .ok_or_else(|| err("LightVAE head decode produced 0 frames"))?
        };

        let session = ActiveSession {
            lr_w,
            lr_h,
            out_w,
            out_h,
            use_refiner,
            seed,
            prompt_key: prompt.to_string(),
            caption_emb,
            caption_tokens,
            idle_prompts,
            saved_speaking_prompt: None,
            portrait_lat,
            head_rgb: head_rgb.clone(),
            dac_head,
            speech_head,
            refs: encoded_refs,
            hr_portrait_latent,
            pending_head_lr: if use_refiner { Some(head_lat) } else { None },
            vae_state,
            prev_left: head_l,
            prev_right: head_r,
            prefetched_audio: None,
            chunk_index: 0,
        };
        Ok((session, head_rgb))
    }

    /// Fast (~100 ms) reset of the KV cache and LightVAE temporal buffers back to the session's
    /// anchored first frame (`portrait_lat` + active prompt embedding) without reloading T5Gemma or Wan2.2.
    fn reset_to_anchor(&mut self, session: &mut ActiveSession, seed_override: Option<u64>) -> Result<()> {
        let (lh, lw) = (session.lr_h / 16, session.lr_w / 16);
        let seed = seed_override.unwrap_or(session.seed);
        self.backbone.reset();
        if let Some(refiner) = &mut self.refiner {
            refiner.reset();
        }
        let ref_slices: Vec<(&[f32], usize, usize)> = session
            .refs
            .iter()
            .map(|(lat, rh, rw)| (lat.as_slice(), *rh, *rw))
            .collect();
        let head_lat = self.backbone.prefill(
            &session.portrait_lat,
            lh,
            lw,
            &session.prompt_key,
            &session.caption_emb,
            session.caption_tokens,
            &session.dac_head,
            &session.speech_head,
            &ref_slices,
            seed,
        )?;
        session.vae_state = self.lightvae.new_stream_state();
        if session.use_refiner {
            session.pending_head_lr = Some(head_lat);
        } else {
            session.pending_head_lr = None;
            let _ = self
                .lightvae
                .decode_chunk_rgb8(&head_lat, 1, lh, lw, &mut session.vae_state)?;
        }
        session.prev_left = vec![0.0f32; dac::HEAD_SAMPLES];
        session.prev_right = vec![0.0f32; dac::HEAD_SAMPLES];
        session.prefetched_audio = None;
        Ok(())
    }

    /// Activate one of the session's pre-encoded subtle ambient idle choreography prompts
    /// (zero GPU / zero T5Gemma reload — all variations live in RAM).
    fn activate_idle_prompt(session: &mut ActiveSession, loop_idx: usize) {
        if session.idle_prompts.is_empty() {
            return;
        }
        if session.saved_speaking_prompt.is_none() {
            session.saved_speaking_prompt = Some((
                session.prompt_key.clone(),
                session.caption_emb.clone(),
                session.caption_tokens,
            ));
        }
        let (k, emb, tok) = &session.idle_prompts[loop_idx % session.idle_prompts.len()];
        session.prompt_key = k.clone();
        session.caption_emb = emb.clone();
        session.caption_tokens = *tok;
    }

    /// Restore the session's speaking prompt after baking idle loops.
    fn restore_speaking_prompt(session: &mut ActiveSession) {
        if let Some((k, emb, tok)) = session.saved_speaking_prompt.take() {
            session.prompt_key = k;
            session.caption_emb = emb;
            session.caption_tokens = tok;
        }
    }

    fn update_prompt(&mut self, session: &mut ActiveSession, prompt: &str) -> Result<()> {
        if session.prompt_key == prompt {
            return Ok(());
        }
        let (emb, tok) = self.encode_prompt_on_demand(prompt)?;
        session.prompt_key = prompt.to_string();
        session.caption_emb = emb;
        session.caption_tokens = tok;
        Ok(())
    }

    fn update_references(&mut self, session: &mut ActiveSession, references: &[String]) -> Result<()> {
        let mut ref_rgbs = Vec::new();
        for r in references.iter().take(MAX_REFERENCES) {
            let (rrgb, rw, rh) = load_image_rgb_neg1_1(r, Some(session.lr_w), Some(session.lr_h))?;
            ref_rgbs.push((rrgb, rh, rw));
        }
        let batch: Vec<(&[f32], usize, usize)> = ref_rgbs
            .iter()
            .map(|(rgb, rh, rw)| (rgb.as_slice(), *rh, *rw))
            .collect();
        let lats = self.encode_images_on_demand(&batch)?;
        let mut encoded = Vec::with_capacity(lats.len());
        for (rlat, (_, rh, rw)) in lats.into_iter().zip(ref_rgbs.iter()) {
            encoded.push((rlat, *rh / 16, *rw / 16));
        }
        session.refs = encoded;
        Ok(())
    }

    /// Generate the next 0.5-second chunk (`12` RGB frames @ 24 fps) from `24,000` stereo 48 kHz samples.
    /// When `next_audio` is supplied, its CPU DAC + Wav2Vec2 features are encoded on a background
    /// thread in parallel with GPU backbone + LightVAE inference so continuous speech pays ~0 ms audio cost!
    fn step_chunk(
        &mut self,
        session: &mut ActiveSession,
        mut left: Vec<f32>,
        mut right: Vec<f32>,
        next_audio: Option<(Vec<f32>, Vec<f32>)>,
    ) -> Result<(Vec<Vec<u8>>, Vec<f32>, Vec<f32>, u64, u64, u64)> {
        fit_chunk_samples(&mut left, &mut right, dac::CHUNK_SAMPLES);
        let is_silent = |xs: &[f32]| xs.iter().all(|&v| v == 0.0);
        let cur_silent = is_silent(&left) && is_silent(&right);
        let all_silent = session.prev_left.len() == dac::CHUNK_SAMPLES
            && cur_silent
            && is_silent(&session.prev_left)
            && is_silent(&session.prev_right);

        let cur_key = hash_audio_pair(&session.prev_left, &session.prev_right, &left, &right);
        let dac_on_gpu = self.dac.uses_gpu();
        let (dac_body, speech_body) = if all_silent {
            session.prefetched_audio = None;
            if let Some(cached) = &self.silent_audio_cache {
                cached.clone()
            } else {
                let pair = if dac_on_gpu {
                    let (d, _) = self.dac.encode_chunk(&left, &right, Some((&session.prev_left, &session.prev_right)))?;
                    let mono = stereo_to_mono(&left, &right);
                    let prev_mono = stereo_to_mono(&session.prev_left, &session.prev_right);
                    let (s, _) = self.wav2vec.encode_chunk(&mono, Some(&prev_mono), dac::AVATAR_AUDIO_RATE, dac::BODY_AUDIO_TOKENS)?;
                    (d, s)
                } else {
                    encode_audio_features_parallel(&self.dac, &self.wav2vec, &left, &right, &session.prev_left, &session.prev_right)?
                };
                self.silent_audio_cache = Some(pair.clone());
                pair
            }
        } else if let Some((k, opt_d, s)) = session.prefetched_audio.take().filter(|(k, _, _)| *k == cur_key) {
            let _ = k;
            let d = match opt_d {
                Some(d) => d,
                None => self.dac.encode_chunk(&left, &right, Some((&session.prev_left, &session.prev_right)))?.0,
            };
            (d, s)
        } else if dac_on_gpu {
            // Overlap fast GPU DAC (~3 ms) with fast CPU Wav2Vec2 (~35 ms) on chunk #0!
            let mono = stereo_to_mono(&left, &right);
            let prev_mono = stereo_to_mono(&session.prev_left, &session.prev_right);
            let w2v_ref = &self.wav2vec;
            let dac_ref = &self.dac;
            let (l_ref, r_ref) = (&left, &right);
            let (pl_ref, pr_ref) = (&session.prev_left, &session.prev_right);
            std::thread::scope(|sc| -> Result<(Vec<f32>, Vec<f32>)> {
                let h_w2v = sc.spawn(move || {
                    w2v_ref.encode_chunk(&mono, Some(&prev_mono), dac::AVATAR_AUDIO_RATE, dac::BODY_AUDIO_TOKENS)
                });
                let (d, _) = dac_ref.encode_chunk(l_ref, r_ref, Some((pl_ref, pr_ref)))?;
                let (s, _) = h_w2v.join().map_err(|_| err("Wav2Vec2 thread panicked"))??;
                Ok((d, s))
            })?
        } else {
            encode_audio_features_parallel(&self.dac, &self.wav2vec, &left, &right, &session.prev_left, &session.prev_right)?
        };

        // Decide whether to overlap next chunk's CPU audio encoding while GPU renders this chunk.
        // When DAC runs on GPU (~3 ms), only Wav2Vec2 runs on the background CPU thread so there
        // is zero GPU contention with Backbone + LightVAE!
        let next_job: Option<(u64, Vec<f32>, Vec<f32>)> = next_audio.and_then(|(mut nl, mut nr)| {
            fit_chunk_samples(&mut nl, &mut nr, dac::CHUNK_SAMPLES);
            let next_all_silent = cur_silent && is_silent(&nl) && is_silent(&nr);
            if next_all_silent && self.silent_audio_cache.is_some() {
                None
            } else {
                let nk = hash_audio_pair(&left, &right, &nl, &nr);
                Some((nk, nl, nr))
            }
        });

        let ref_slices: Vec<(&[f32], usize, usize)> = session
            .refs
            .iter()
            .map(|(lat, rh, rw)| (lat.as_slice(), *rh, *rw))
            .collect();

        // Split disjoint struct borrows so CPU Wav2Vec2 lookahead runs concurrently with GPU WebGPU work!
        let dac_ref = &self.dac;
        let w2v_ref = &self.wav2vec;
        let backbone = &mut self.backbone;
        let refiner_opt = &mut self.refiner;
        let lightvae = &self.lightvae;

        let (gpu_res, prefetched) = std::thread::scope(|sc| {
            let left_ref = &left;
            let right_ref = &right;
            let bg = next_job.map(|(nk, nl, nr)| {
                sc.spawn(move || -> Result<(u64, Option<Vec<f32>>, Vec<f32>)> {
                    if dac_on_gpu {
                        let mono = stereo_to_mono(&nl, &nr);
                        let prev_mono = stereo_to_mono(left_ref, right_ref);
                        let (ns, _) = w2v_ref.encode_chunk(
                            &mono,
                            Some(&prev_mono),
                            dac::AVATAR_AUDIO_RATE,
                            dac::BODY_AUDIO_TOKENS,
                        )?;
                        Ok((nk, None, ns))
                    } else {
                        let (nd, ns) = encode_audio_features_parallel(
                            dac_ref, w2v_ref, &nl, &nr, left_ref, right_ref,
                        )?;
                        Ok((nk, Some(nd), ns))
                    }
                })
            });

            let res: Result<(Vec<Vec<u8>>, u64, u64, u64)> = (|| {
                let prof_k = ggml_rs_wgpu::profile::chain_on();
                let prof_p = ggml_rs_wgpu::profile::pieces_on();
                if prof_k {
                    let _ = ggml_rs_wgpu::profile::take_kernels();
                }
                if prof_p {
                    let _ = ggml_rs_wgpu::profile::take_pieces();
                    let _ = ggml_rs_wgpu::profile::take_line();
                }
                let t_bb = Instant::now();
                let lr_body = backbone.decode_chunk(
                    &session.prompt_key,
                    Some((&session.caption_emb, session.caption_tokens)),
                    &dac_body,
                    &speech_body,
                    &ref_slices,
                )?;
                let backbone_ms = t_bb.elapsed().as_millis() as u64;
                if prof_k {
                    let ks = ggml_rs_wgpu::profile::take_kernels();
                    let sum: f64 = ks.iter().map(|(_, ms, _)| *ms).sum();
                    eprintln!("[vidu-s3 profile chunk={} backbone={}ms gpu_sum={:.1}ms]", session.chunk_index, backbone_ms, sum);
                    for (name, ms, cnt) in ks.iter().take(20) {
                        eprintln!("  {name:38} {ms:7.2} ms  ({cnt:4}x, {:6.2} us/call)", (ms * 1000.0) / (*cnt).max(1) as f64);
                    }
                }
                if prof_p {
                    let (busy, span, pieces) = ggml_rs_wgpu::profile::take_pieces();
                    eprintln!(
                        "[vidu-s3 pieces chunk={} backbone={}ms] busy={busy:.1}ms span={span:.1}ms pieces={pieces} | {}",
                        session.chunk_index,
                        backbone_ms,
                        ggml_rs_wgpu::profile::take_line()
                    );
                }

                let (lh, lw) = (session.lr_h / 16, session.lr_w / 16);
                let mut refiner_ms = 0u64;
                let t_vae = Instant::now();

                let frames_rgb = if session.use_refiner {
                    let refiner = refiner_opt
                        .as_mut()
                        .ok_or_else(|| err("refiner not loaded"))?;
                    let hr_ref = session
                        .hr_portrait_latent
                        .as_deref()
                        .ok_or_else(|| err("missing HR portrait latent"))?;
                    let t_ref = Instant::now();
                    let (win_lr, t_lr) = if let Some(head) = session.pending_head_lr.take() {
                        let mut combined = Vec::with_capacity(head.len() + lr_body.len());
                        combined.extend_from_slice(&head);
                        combined.extend_from_slice(&lr_body);
                        (combined, 1 + backbone::BODY_LATENT_FRAMES)
                    } else {
                        (lr_body, backbone::BODY_LATENT_FRAMES)
                    };
                    let hr_lat = refiner.refine_window(
                        &win_lr,
                        t_lr,
                        lh,
                        lw,
                        hr_ref,
                        &dac_body,
                        dac::BODY_AUDIO_TOKENS,
                        session.seed,
                    )?;
                    refiner_ms = t_ref.elapsed().as_millis() as u64;
                    let mut decoded = lightvae.decode_chunk_rgb8(
                        &hr_lat,
                        t_lr,
                        lh * 2,
                        lw * 2,
                        &mut session.vae_state,
                    )?;
                    if decoded.len() > CHUNK_VIDEO_FRAMES {
                        let drop_n = decoded.len() - CHUNK_VIDEO_FRAMES;
                        decoded.drain(..drop_n);
                    }
                    decoded
                } else {
                    lightvae.decode_chunk_rgb8(
                        &lr_body,
                        backbone::BODY_LATENT_FRAMES,
                        lh,
                        lw,
                        &mut session.vae_state,
                    )?
                };
                let vae_ms = t_vae.elapsed().as_millis() as u64;
                if prof_k {
                    let ks = ggml_rs_wgpu::profile::take_kernels();
                    let sum: f64 = ks.iter().map(|(_, ms, _)| *ms).sum();
                    eprintln!("[vidu-s3 profile chunk={} vae={}ms gpu_sum={:.1}ms]", session.chunk_index, vae_ms, sum);
                    for (name, ms, cnt) in ks.iter().take(15) {
                        eprintln!("  {name:38} {ms:7.2} ms  ({cnt:4}x, {:6.2} us/call)", (ms * 1000.0) / (*cnt).max(1) as f64);
                    }
                }
                if prof_p {
                    let (busy, span, pieces) = ggml_rs_wgpu::profile::take_pieces();
                    eprintln!(
                        "[vidu-s3 pieces chunk={} vae={}ms] busy={busy:.1}ms span={span:.1}ms pieces={pieces} | {}",
                        session.chunk_index,
                        vae_ms,
                        ggml_rs_wgpu::profile::take_line()
                    );
                }
                Ok((frames_rgb, backbone_ms, refiner_ms, vae_ms))
            })();

            let pf = bg.and_then(|h| h.join().ok()).and_then(|r| r.ok());
            (res, pf)
        });

        let (frames_rgb, backbone_ms, refiner_ms, vae_ms) = gpu_res?;
        session.prefetched_audio = prefetched;
        session.prev_left = left.clone();
        session.prev_right = right.clone();
        session.chunk_index += 1;

        Ok((frames_rgb, left, right, backbone_ms, refiner_ms, vae_ms))
    }
}

/// Offline Vidu-S3 Avatar clip generation (`portrait + audio/duration + prompt -> MP4 + PNG preview`).
#[cfg(feature = "webgpu")]
pub fn generate_clip(r: &AvatarRequest, mut report: impl FnMut(Json)) -> Result<Json> {
    std::fs::create_dir_all(&r.output)?;
    let mut engine = LoadedEngine::load(r.paths.clone(), r.device, r.use_refiner, &mut report)?;

    let raw_initial = active_prompt_at(0.0, &r.prompt, &r.prompt_timeline);
    let initial_prompt = if r.raw_prompt {
        raw_initial.to_string()
    } else {
        format_vidu_s3_direction_prompt(raw_initial)
    };
    let (mut session, _head_rgb) = engine.start_session(
        &r.portrait,
        &initial_prompt,
        r.width,
        r.height,
        &r.references,
        r.seed,
        r.use_refiner,
    )?;

    let mut result = crate::clip::Clip {
        output: &r.output,
        prefix: "vidu-s3-avatar",
        seed: r.seed,
        ffmpeg: &r.paths.ffmpeg,
        audio: r.audio.as_deref(),
        duration: r.duration_secs,
        width: session.out_w,
        height: session.out_h,
        fps: AVATAR_FPS,
    }.encode(|ci, n_chunks, left, right, next| {
        let t_sec = ci as f64 * 0.5;
        let raw_p = active_prompt_at(t_sec, &r.prompt, &r.prompt_timeline);
        let p = if r.raw_prompt {
            raw_p.to_string()
        } else {
            format_vidu_s3_direction_prompt(raw_p)
        };
        engine.update_prompt(&mut session, &p)?;

        let next = next.map(|(l, r)| (l.to_vec(), r.to_vec()));
        let (frames, _, _, bb_ms, ref_ms, vae_ms) =
            engine.step_chunk(&mut session, left.to_vec(), right.to_vec(), next)?;
        report(Json::obj([
            ("stage", Json::str("generating")),
            ("chunk", Json::Int((ci + 1) as i64)),
            ("chunks", Json::Int(n_chunks as i64)),
            ("frames", Json::Int(((ci + 1) * CHUNK_VIDEO_FRAMES) as i64)),
            ("backbone_ms", Json::Int(bb_ms as i64)),
            ("refiner_ms", Json::Int(ref_ms as i64)),
            ("vae_ms", Json::Int(vae_ms as i64)),
        ]));
        Ok(frames)
    })?;
    if let Json::Obj(fields) = &mut result {
        fields.push(("quant".into(), Json::str(engine.backbone.quant.label())));
        fields.push(("refined".into(), Json::Bool(session.use_refiner)));
    }
    Ok(result)
}

#[cfg(not(feature = "webgpu"))]
pub fn generate_clip(_r: &AvatarRequest, _report: impl FnMut(Json)) -> Result<Json> {
    candle_core::bail!("Vidu-S3 Avatar requires oaiy-media built with the webgpu feature")
}

/// Persistent live Avatar worker (`oaiy-media --serve-avatar`).
///
/// Protocol: newline-delimited JSON commands on stdin, JSON responses on stdout, progress on stderr.
/// Ops: `load`, `start_session`, `step`, `set_prompt`, `set_references`, `interrupt`, `end_session`,
/// `ping`, `shutdown`.
#[cfg(feature = "webgpu")]
pub fn serve_avatar() -> Result<()> {
    let mut engine: Option<LoadedEngine> = None;
    let mut session: Option<ActiveSession> = None;

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut line = String::new();

    loop {
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let cmd = match Json::parse(line.as_bytes()) {
            Ok(j) => j,
            Err(e) => {
                writeln!(stdout, "{}", err_json("parse", &e.to_string()).to_json())?;
                stdout.flush()?;
                continue;
            }
        };
        let op = cmd.get("op").and_then(Json::as_str).unwrap_or("").to_string();
        if op == "load" && engine.is_none() && crate::longcat_avatar::is_longcat_request(&cmd) {
            drop(stdout);
            return crate::longcat_avatar::serve_avatar_with_initial_load(cmd);
        }
        if op == "shutdown" {
            writeln!(
                stdout,
                "{}",
                Json::obj([("ok", Json::Bool(true)), ("op", Json::str("shutdown"))]).to_json()
            )?;
            stdout.flush()?;
            break;
        }

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Json> {
            match op.as_str() {
                "ping" => Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("ping")),
                    ("loaded", Json::Bool(engine.is_some())),
                    ("active_session", Json::Bool(session.is_some())),
                ])),
                "load" => {
                    let paths = ModelPaths::from_json(&cmd).map_err(err)?;
                    let device = cmd.get("device").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(0, |v| v as usize);
                    let use_refiner = cmd.get("use_refiner").and_then(Json::as_bool).unwrap_or(false)
                        && paths.refiner.is_some();
                    let already = engine.as_ref().is_some_and(|e| {
                        e.paths == paths
                            && e.device == device
                            && (!use_refiner || e.refiner.is_some())
                    });
                    if !already {
                        session = None;
                        engine = None;
                        let loaded = LoadedEngine::load(paths, device, use_refiner, &mut |ev| {
                            eprintln!("{}", ev.to_json());
                        })?;
                        engine = Some(loaded);
                    }
                    let e = engine.as_ref().expect("loaded");
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("load")),
                        ("quant", Json::str(e.backbone.quant.label())),
                        ("vram_mb", Json::Int(e.approx_vram_mb() as i64)),
                        ("has_refiner", Json::Bool(e.refiner.is_some())),
                    ]))
                }
                "start_session" => {
                    let eng = engine
                        .as_mut()
                        .ok_or_else(|| err("call op=load before op=start_session"))?;
                    let portrait = cmd
                        .get("portrait")
                        .or_else(|| cmd.get("image"))
                        .and_then(Json::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| err("start_session requires portrait"))?;
                    let raw_prompt_flag = cmd.get("raw_prompt").and_then(Json::as_bool).unwrap_or(false);
                    let raw_prompt = cmd
                        .get("prompt")
                        .and_then(Json::as_str)
                        .unwrap_or(DEFAULT_DIRECTION_PROMPT);
                    let prompt = if raw_prompt_flag {
                        raw_prompt.to_string()
                    } else {
                        format_vidu_s3_direction_prompt(raw_prompt)
                    };
                    let req_w = cmd.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                    let req_h = cmd.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                    let seed = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
                    let want_refiner = cmd.get("use_refiner").and_then(Json::as_bool).unwrap_or(false);
                    let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(90, |v| v.min(100) as u8);
                    let refs: Vec<String> = cmd
                        .get("references")
                        .and_then(Json::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(Json::as_str)
                                .map(String::from)
                                .take(MAX_REFERENCES)
                                .collect()
                        })
                        .unwrap_or_default();

                    let t0 = Instant::now();
                    // Drop any previous session (and its GPU LightVAE caches) before starting the
                    // new session so `start_session`'s `gpu.release_cached()` reclaims all VRAM.
                    session = None;
                    let (sess, head_rgb) = eng.start_session(
                        portrait,
                        &prompt,
                        req_w,
                        req_h,
                        &refs,
                        seed,
                        want_refiner,
                    )?;
                    let head_jpeg = encode_jpeg_rgb8(&head_rgb, sess.out_w, sess.out_h, jpeg_q)?;
                    let (out_w, out_h, refined) = (sess.out_w, sess.out_h, sess.use_refiner);
                    session = Some(sess);
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("start_session")),
                        ("width", Json::Int(out_w as i64)),
                        ("height", Json::Int(out_h as i64)),
                        ("fps", Json::Int(AVATAR_FPS as i64)),
                        ("refined", Json::Bool(refined)),
                        ("head_jpeg", Json::str(b64_encode(&head_jpeg))),
                        ("prefill_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ]))
                }
                "set_prompt" => {
                    let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                    let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                    let raw_prompt_flag = cmd.get("raw_prompt").and_then(Json::as_bool).unwrap_or(false);
                    let raw_prompt = cmd
                        .get("prompt")
                        .and_then(Json::as_str)
                        .ok_or_else(|| err("set_prompt requires prompt"))?;
                    let prompt = if raw_prompt_flag {
                        raw_prompt.to_string()
                    } else {
                        format_vidu_s3_direction_prompt(raw_prompt)
                    };
                    let t0 = Instant::now();
                    eng.update_prompt(sess, &prompt)?;
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("set_prompt")),
                        ("encode_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ]))
                }
                "set_references" => {
                    let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                    let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                    let refs: Vec<String> = cmd
                        .get("references")
                        .and_then(Json::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(Json::as_str)
                                .map(String::from)
                                .take(MAX_REFERENCES)
                                .collect()
                        })
                        .unwrap_or_default();
                    let t0 = Instant::now();
                    eng.update_references(sess, &refs)?;
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("set_references")),
                        ("count", Json::Int(sess.refs.len() as i64)),
                        ("encode_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ]))
                }
                "step" => {
                    let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                    let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                    let t_total = Instant::now();

                    // Optional atomic prompt / references update.
                    if let Some(raw_p) = cmd.get("prompt").and_then(Json::as_str) {
                        let raw_prompt_flag = cmd.get("raw_prompt").and_then(Json::as_bool).unwrap_or(false);
                        let p = if raw_prompt_flag {
                            raw_p.to_string()
                        } else {
                            format_vidu_s3_direction_prompt(raw_p)
                        };
                        eng.update_prompt(sess, &p)?;
                    }
                    if let Some(arr) = cmd.get("references").and_then(Json::as_array) {
                        let refs: Vec<String> = arr
                            .iter()
                            .filter_map(Json::as_str)
                            .map(String::from)
                            .take(MAX_REFERENCES)
                            .collect();
                        eng.update_references(sess, &refs)?;
                    }

                    let idle = cmd.get("idle").and_then(Json::as_bool).unwrap_or(false);
                    let (left, right) = if idle {
                        (vec![0.0f32; dac::CHUNK_SAMPLES], vec![0.0f32; dac::CHUNK_SAMPLES])
                    } else if let Some(pcm_b64) = cmd.get("pcm_i16_b64").and_then(Json::as_str) {
                        let raw = b64_decode(pcm_b64).map_err(err)?;
                        let sr = cmd.get("sample_rate").and_then(Json::as_i64).filter(|&v| v > 0).map_or(48_000, |v| v as usize);
                        let ch = cmd.get("channels").and_then(Json::as_i64).filter(|&v| v > 0).map_or(2, |v| v as usize);
                        decode_pcm_i16_stereo_48k(&raw, sr, ch)?
                    } else if let Some(wav_b64) = cmd.get("wav_b64").and_then(Json::as_str) {
                        let raw = b64_decode(wav_b64).map_err(err)?;
                        decode_wav_stereo_48k(&raw)?
                    } else {
                        (vec![0.0f32; dac::CHUNK_SAMPLES], vec![0.0f32; dac::CHUNK_SAMPLES])
                    };

                    let next_audio = if let Some(next_b64) = cmd.get("next_pcm_i16_b64").and_then(Json::as_str) {
                        let raw = b64_decode(next_b64).map_err(err)?;
                        let sr = cmd.get("sample_rate").and_then(Json::as_i64).filter(|&v| v > 0).map_or(48_000, |v| v as usize);
                        let ch = cmd.get("channels").and_then(Json::as_i64).filter(|&v| v > 0).map_or(2, |v| v as usize);
                        Some(decode_pcm_i16_stereo_48k(&raw, sr, ch)?)
                    } else if !idle {
                        // Pre-encode trailing silence transition after final speech chunk!
                        Some((vec![0.0f32; dac::CHUNK_SAMPLES], vec![0.0f32; dac::CHUNK_SAMPLES]))
                    } else {
                        None
                    };

                    let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(90, |v| v.min(100) as u8);
                    let (frames_rgb, out_l, out_r, bb_ms, ref_ms, vae_ms) =
                        eng.step_chunk(sess, left, right, next_audio)?;

                    // Parallel JPEG encoding across 4 CPU threads (~22ms -> ~4ms for 12 frames).
                    let jpegs = encode_jpegs_parallel(&frames_rgb, sess.out_w, sess.out_h, jpeg_q)?;
                    let frames_j: Vec<Json> = jpegs.iter().map(|jpg| Json::str(b64_encode(jpg))).collect();
                    let pcm_bytes = encode_stereo_pcm_i16(&out_l, &out_r);

                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("step")),
                        ("chunk_index", Json::Int((sess.chunk_index - 1) as i64)),
                        ("width", Json::Int(sess.out_w as i64)),
                        ("height", Json::Int(sess.out_h as i64)),
                        ("fps", Json::Int(AVATAR_FPS as i64)),
                        ("frames_jpeg", Json::Arr(frames_j)),
                        ("pcm_i16_48k_stereo_b64", Json::str(b64_encode(&pcm_bytes))),
                        ("backbone_ms", Json::Int(bb_ms as i64)),
                        ("refiner_ms", Json::Int(ref_ms as i64)),
                        ("vae_ms", Json::Int(vae_ms as i64)),
                        ("total_ms", Json::Int(t_total.elapsed().as_millis() as i64)),
                    ]))
                }
                "interrupt" => {
                    if let Some(sess) = session.as_mut() {
                        // Zero previous audio tail so next idle chunk transitions smoothly without speech echo.
                        sess.prev_left.fill(0.0);
                        sess.prev_right.fill(0.0);
                        sess.prefetched_audio = None;
                    }
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("interrupt")),
                    ]))
                }
                "end_session" => {
                    session = None;
                    if let Some(eng) = engine.as_mut() {
                        eng.backbone.reset();
                        if let Some(r) = eng.refiner.as_mut() {
                            r.reset();
                        }
                    }
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("end_session")),
                    ]))
                }
                "reset_to_anchor" => {
                    let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                    let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                    let seed = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map(|v| v as u64);
                    let t0 = Instant::now();
                    eng.reset_to_anchor(sess, seed)?;
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("reset_to_anchor")),
                        ("reset_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ]))
                }
                "bake_idle_loop" => {
                    let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                    let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                    let chunks = cmd
                        .get("chunks")
                        .and_then(Json::as_i64)
                        .unwrap_or(4)
                        .clamp(2, 8) as usize;
                    let loop_idx = cmd
                        .get("loop_idx")
                        .and_then(Json::as_i64)
                        .unwrap_or(0)
                        .max(0) as usize;
                    let seed_offset = cmd
                        .get("seed_offset")
                        .and_then(Json::as_i64)
                        .unwrap_or((loop_idx as i64) * 101)
                        .max(0) as u64;
                    let blend_tail = cmd
                        .get("blend_tail_frames")
                        .and_then(Json::as_i64)
                        .unwrap_or(12)
                        .clamp(2, 24) as usize;
                    let jpeg_q = cmd
                        .get("jpeg_quality")
                        .and_then(Json::as_i64)
                        .filter(|&v| v > 0)
                        .map_or(90, |v| v.min(100) as u8);

                    let t0 = Instant::now();
                    let loop_seed = sess.seed.wrapping_add(seed_offset);
                    // Activate the distinct closed-mouth subtle choreography prompt for this loop index!
                    LoadedEngine::activate_idle_prompt(sess, loop_idx);
                    let bake_res: Result<Vec<Vec<u8>>> = (|| {
                        eng.reset_to_anchor(sess, Some(loop_seed))?;
                        let mut frames_rgb: Vec<Vec<u8>> = Vec::with_capacity(chunks * CHUNK_VIDEO_FRAMES);
                        for _ in 0..chunks {
                            let (rgb_chunk, _, _, _, _, _) = eng.step_chunk(
                                sess,
                                vec![0.0f32; dac::CHUNK_SAMPLES],
                                vec![0.0f32; dac::CHUNK_SAMPLES],
                                None,
                            )?;
                            frames_rgb.extend(rgb_chunk);
                        }
                        Ok(frames_rgb)
                    })();
                    LoadedEngine::restore_speaking_prompt(sess);
                    let mut frames_rgb = bake_res?;
                    pack::blend_seamless_loop_tail(&mut frames_rgb, &sess.head_rgb, blend_tail);
                    // Leave session anchored cleanly at `head_rgb` with speaking prompt ready for instant wakeup!
                    eng.reset_to_anchor(sess, Some(sess.seed))?;

                    let jpegs = encode_jpegs_parallel(&frames_rgb, sess.out_w, sess.out_h, jpeg_q)?;
                    let frames_j: Vec<Json> = jpegs.iter().map(|b| Json::str(b64_encode(b))).collect();
                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("bake_idle_loop")),
                        ("width", Json::Int(sess.out_w as i64)),
                        ("height", Json::Int(sess.out_h as i64)),
                        ("fps", Json::Int(AVATAR_FPS as i64)),
                        ("chunks", Json::Int(chunks as i64)),
                        ("frames_jpeg", Json::Arr(frames_j)),
                        ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ]))
                }
                "bake_pack" => {
                    let eng = engine.as_mut().ok_or_else(|| err("call op=load before op=bake_pack"))?;
                    let portrait = cmd
                        .get("portrait")
                        .or_else(|| cmd.get("image"))
                        .and_then(Json::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| err("bake_pack requires portrait"))?;
                    let out_dir = cmd
                        .get("out_dir")
                        .and_then(Json::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                        .ok_or_else(|| err("bake_pack requires out_dir"))?;
                    let raw_prompt_flag = cmd.get("raw_prompt").and_then(Json::as_bool).unwrap_or(false);
                    let raw_prompt = cmd
                        .get("prompt")
                        .and_then(Json::as_str)
                        .unwrap_or(DEFAULT_DIRECTION_PROMPT);
                    let prompt = if raw_prompt_flag {
                        raw_prompt.to_string()
                    } else {
                        format_vidu_s3_direction_prompt(raw_prompt)
                    };
                    let req_w = cmd.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                    let req_h = cmd.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                    let seed = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
                    let want_refiner = cmd.get("use_refiner").and_then(Json::as_bool).unwrap_or(false);
                    let pack_format = cmd.get("pack_format").and_then(Json::as_str).unwrap_or("v4");
                    let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(88, |v| v.min(100) as u8);
                    let webp_q = cmd.get("webp_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(86, |v| v.clamp(60, 96) as u8);
                    let default_idle = if pack_format == "v4" { 4i64 } else { 6i64 };
                    let default_lc = if pack_format == "v4" { 2i64 } else { 4i64 };
                    let idle_loop_count = cmd.get("idle_loops").and_then(Json::as_i64).unwrap_or(default_idle).clamp(1, 6) as usize;
                    let loop_chunks = cmd.get("loop_chunks").and_then(Json::as_i64).unwrap_or(default_lc).clamp(2, 6) as usize;
                    let pose_count_req = cmd.get("poses").and_then(Json::as_i64).unwrap_or(pack::DEFAULT_SWAY_POSES as i64).clamp(1, idle_loop_count as i64) as usize;
                    let speak_bursts = cmd.get("speak_bursts").and_then(Json::as_i64).unwrap_or(5).clamp(2, 6) as usize;
                    let keep_session = cmd.get("keep_session").and_then(Json::as_bool).unwrap_or(false);
                    let transparent = cmd.get("transparent").and_then(Json::as_bool).unwrap_or(pack_format != "v3");
                    let matte_prepared = if transparent && pack_format != "v3" {
                        cmd.get("portrait_matte_png_b64")
                            .and_then(Json::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .and_then(pack::prepare_neutral_backdrop_portrait_from_png_b64)
                    } else {
                        None
                    };
                    let used_birefnet = matte_prepared.is_some();
                    let effective_portrait: &str = matte_prepared
                        .as_ref()
                        .map(|(url, _, _, _)| url.as_str())
                        .unwrap_or(portrait);
                    let refs: Vec<String> = cmd
                        .get("references")
                        .and_then(Json::as_array)
                        .map(|a| a.iter().filter_map(Json::as_str).map(String::from).take(MAX_REFERENCES).collect())
                        .unwrap_or_default();

                    let t0 = Instant::now();
                    let total_steps = idle_loop_count * loop_chunks + speak_bursts * 2;
                    let mut done_steps = 0usize;
                    let emit_progress = |step: usize, detail: &str| {
                        eprintln!(
                            "{}",
                            Json::obj([
                                ("stage", Json::str("baking")),
                                ("step", Json::Int(step as i64)),
                                ("total", Json::Int(total_steps as i64)),
                                ("detail", Json::str(detail)),
                            ])
                            .to_json()
                        );
                    };

                    emit_progress(0, "Prefilling portrait anchor");
                    session = None;
                    let (mut sess, head_rgb) = eng.start_session(
                        effective_portrait,
                        &prompt,
                        req_w,
                        req_h,
                        &refs,
                        seed,
                        want_refiner,
                    )?;
                    let (ow, oh) = (sess.out_w, sess.out_h);
                    let head_alpha: Option<Vec<u8>> = matte_prepared
                        .as_ref()
                        .map(|(_, a, aw, ah)| pack::resize_alpha_matte_cover(a, *aw, *ah, ow, oh));
                    let uniform_bg = if used_birefnet { Some(pack::NEUTRAL_MATTE_BG) } else { None };
                    std::fs::create_dir_all(&out_dir)?;
                    let head_jpeg = encode_jpeg_rgb8(&head_rgb, ow, oh, jpeg_q.max(90))?;
                    std::fs::write(out_dir.join("thumbnail.jpg"), &head_jpeg)?;

                    // 1) Bake `idle_loop_count` distinct seamless ambient idle loops, each with its own
                    //    subtle closed-mouth listening choreography (breathing, natural blinks, micro head tilt,
                    //    gentle brow/smile shifts) + C1 dual-sided seam & exposure closure!
                    let mut idle_loops_rgb: Vec<Vec<Vec<u8>>> = Vec::with_capacity(idle_loop_count);
                    let idle_res: Result<()> = (|| {
                        for li in 0..idle_loop_count {
                            LoadedEngine::activate_idle_prompt(&mut sess, li);
                            let loop_seed = seed.wrapping_add((li as u64) * 131 + 17);
                            eng.reset_to_anchor(&mut sess, Some(loop_seed))?;
                            let mut loop_frames = Vec::with_capacity(loop_chunks * CHUNK_VIDEO_FRAMES);
                            for ci in 0..loop_chunks {
                                emit_progress(
                                    done_steps,
                                    &format!("Baking subtle idle loop {}/{} (chunk {}/{})", li + 1, idle_loop_count, ci + 1, loop_chunks),
                                );
                                let (rgb_chunk, _, _, _, _, _) = eng.step_chunk(
                                    &mut sess,
                                    vec![0.0f32; dac::CHUNK_SAMPLES],
                                    vec![0.0f32; dac::CHUNK_SAMPLES],
                                    None,
                                )?;
                                loop_frames.extend(rgb_chunk);
                                done_steps += 1;
                            }
                            pack::repair_blurred_loop_frames(&mut loop_frames, &head_rgb, ow, oh);
                            pack::blend_seamless_loop_tail(&mut loop_frames, &head_rgb, 14);
                            idle_loops_rgb.push(loop_frames);
                        }
                        Ok(())
                    })();
                    LoadedEngine::restore_speaking_prompt(&mut sess);
                    idle_res?;

                    // 2) Prepare calibration speech bursts (TTS.computer PCM if supplied, else built-in formant speech).
                    let mut used_tts_calibration = false;
                    let bursts: Vec<(Vec<f32>, Vec<f32>)> = if let Some(b64) = cmd.get("calibration_pcm_b64").and_then(Json::as_str).filter(|s| !s.is_empty()) {
                        let raw = b64_decode(b64).map_err(err)?;
                        let (l_all, r_all) = decode_pcm_i16_stereo_48k(&raw, dac::AVATAR_AUDIO_RATE, 2)?;
                        let burst_len = dac::CHUNK_SAMPLES * 2; // 1.0 s per burst
                        if l_all.len() >= burst_len * 2 {
                            used_tts_calibration = true;
                            let mut sliced = Vec::with_capacity(speak_bursts);
                            let count = if cmd.get("calibration_gt_visemes").is_some() {
                                l_all.len().div_ceil(burst_len).min(6)
                            } else {
                                speak_bursts
                            };
                            for b in 0..count {
                                let start = (b * burst_len) % l_all.len().max(1);
                                let mut bl = Vec::with_capacity(burst_len);
                                let mut br = Vec::with_capacity(burst_len);
                                for k in 0..burst_len {
                                    let idx = start + k;
                                    bl.push(l_all.get(idx).copied().unwrap_or(0.0));
                                    br.push(r_all.get(idx).copied().unwrap_or(0.0));
                                }
                                sliced.push((bl, br));
                            }
                            sliced
                        } else {
                            pack::synthesize_calibration_speech_48k(speak_bursts)
                        }
                    } else {
                        pack::synthesize_calibration_speech_48k(speak_bursts)
                    };

                    let gt_visemes: Option<Vec<u8>> = cmd
                        .get("calibration_gt_visemes")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .map(|v| v.as_i64().unwrap_or(0).clamp(0, 11) as u8)
                                .collect()
                        })
                        .filter(|v: &Vec<u8>| !v.is_empty());
                    // 3) Render OAIYAVP4 full-frame pose-graph pack by default (ZERO cut-and-paste, compact WebP!).
                    if pack_format != "v3" {
                        let pose_anchors = pack::select_sway_pose_anchors(&idle_loops_rgb, &head_rgb, ow, oh, pose_count_req);
                        let loop_frames_n = idle_loops_rgb[0].len();
                        let mut pool_rgb: Vec<Vec<u8>> = Vec::with_capacity(idle_loop_count * loop_frames_n + pose_anchors.len() * 33);
                        let mut idle_loop_indices: Vec<Vec<u32>> = Vec::with_capacity(idle_loop_count);
                        for lp in &idle_loops_rgb {
                            let mut idxs = Vec::with_capacity(lp.len());
                            for fr in lp {
                                idxs.push(pool_rgb.len() as u32);
                                pool_rgb.push(fr.clone());
                            }
                            idle_loop_indices.push(idxs);
                        }

                        let mut matched_poses = 0usize;
                        let mut pose_speaking_indices: Vec<Vec<u32>> = Vec::with_capacity(pose_anchors.len());
                        let mut preview_rows: Vec<Vec<Vec<u8>>> = Vec::with_capacity(pose_anchors.len());
                        let mut head_mb = pack::MouthBox {
                            cx: ow as f32 * 0.5,
                            cy: oh as f32 * 0.52,
                            rx: ow as f32 * 0.14,
                            ry: oh as f32 * 0.12,
                        };
                        const PREVIEW_SLOTS: [usize; 8] = [0, 1, 4, 6, 7, 8, 9, 10];
                        // Guided calibration needs the complete phrase, including late OH/OO vowels.
                        let bursts_per_pose = if gt_visemes.is_some() { bursts.len() } else { bursts.len().min(3) };

                        for (pi, &(anchor_lp, anchor_fr)) in pose_anchors.iter().enumerate() {
                            let pose_rgb = idle_loops_rgb[anchor_lp][anchor_fr].clone();
                            let mut pose_sess = if pi == 0 {
                                eng.reset_to_anchor(&mut sess, Some(seed.wrapping_add(1000)))?;
                                None
                            } else {
                                let p_jpg = encode_jpeg_rgb8(&pose_rgb, ow, oh, 96)?;
                                let p_url = format!("data:image/jpeg;base64,{}", b64_encode(&p_jpg));
                                let (ps, _) = eng.start_session(
                                    &p_url,
                                    &prompt,
                                    Some(ow),
                                    Some(oh),
                                    &refs,
                                    seed.wrapping_add(2000 + (pi as u64) * 311),
                                    want_refiner,
                                )?;
                                Some(ps)
                            };
                            let active_sess = pose_sess.as_mut().unwrap_or(&mut sess);

                            let mut pose_speak_frames = Vec::with_capacity(bursts_per_pose * 2 * CHUNK_VIDEO_FRAMES);
                            let mut pose_speak_feats = Vec::with_capacity(bursts_per_pose * 2 * CHUNK_VIDEO_FRAMES);
                            for (bi, (bl, br)) in bursts.iter().take(bursts_per_pose).enumerate() {
                                eng.reset_to_anchor(
                                    active_sess,
                                    Some(seed.wrapping_add(2000 + (pi as u64) * 311 + (bi as u64) * 73)),
                                )?;
                                for ci in 0..2 {
                                    emit_progress(
                                        done_steps,
                                        &format!("Baking pose {}/{} full-frame speaking {}/{}", pi + 1, pose_anchors.len(), bi + 1, bursts_per_pose),
                                    );
                                    let s0 = ci * dac::CHUNK_SAMPLES;
                                    let s1 = s0 + dac::CHUNK_SAMPLES;
                                    let cur_l = bl[s0..s1].to_vec();
                                    let cur_r = br[s0..s1].to_vec();
                                    let next_a = if ci == 0 {
                                        Some((bl[s1..s1 + dac::CHUNK_SAMPLES].to_vec(), br[s1..s1 + dac::CHUNK_SAMPLES].to_vec()))
                                    } else {
                                        None
                                    };
                                    let (rgb_chunk, out_l, out_r, _, _, _) =
                                        eng.step_chunk(active_sess, cur_l, cur_r, next_a)?;
                                    let samples_per_frame = dac::CHUNK_SAMPLES / CHUNK_VIDEO_FRAMES;
                                    for f_idx in 0..rgb_chunk.len() {
                                        let a0 = f_idx * samples_per_frame;
                                        let a1 = (a0 + samples_per_frame).min(out_l.len());
                                        let mono: Vec<f32> = (a0..a1).map(|k| 0.5 * (out_l[k] + out_r[k])).collect();
                                        pose_speak_feats.push(pack::analyze_audio_frame_48k(&mono));
                                    }
                                    pose_speak_frames.extend(rgb_chunk);
                                    done_steps += 1;
                                }
                            }
                            drop(pose_sess);

                            let (slots_idx, mb_p, matched) = crate::frame_matching::append_pose(
                                &pose_rgb, &pose_speak_frames, &pose_speak_feats, (ow, oh),
                                gt_visemes.as_deref(), idle_loop_indices[anchor_lp][anchor_fr], &mut pool_rgb,
                            );
                            matched_poses += usize::from(matched);
                            if pi == 0 {
                                head_mb = mb_p;
                            }
                            let mut row_panels = Vec::with_capacity(1 + PREVIEW_SLOTS.len());
                            row_panels.push(pose_rgb);
                            let peak_off = pack::GIF_FRAMES_PER_VISEME / 2;
                            for &slot in &PREVIEW_SLOTS {
                                let core_pool = slots_idx[slot * pack::GIF_FRAMES_PER_VISEME + peak_off] as usize;
                                row_panels.push(pool_rgb[core_pool].clone());
                            }
                            preview_rows.push(row_panels);
                            pose_speaking_indices.push(slots_idx);
                        }

                        let (grid_rgb, gw, gh) = pack::build_pose_contact_grid(&preview_rows, ow, oh);
                        if let Ok(strip_jpg) = encode_jpeg_rgb8(&grid_rgb, gw, gh, 90) {
                            let _ = std::fs::write(out_dir.join("visemes_preview.jpg"), strip_jpg);
                        }
                        let (pool_blobs, codec) = pack::encode_v4_pool_frames(
                            &eng.paths.ffmpeg,
                            &pool_rgb,
                            &head_rgb,
                            head_alpha.as_deref(),
                            uniform_bg,
                            ow,
                            oh,
                            head_mb,
                            transparent,
                            webp_q,
                            jpeg_q,
                        )?;
                        let size_bytes = pack::write_pack_binary_v4(
                            &out_dir.join("frames.bin"),
                            ow,
                            oh,
                            AVATAR_FPS,
                            codec,
                            &pose_anchors,
                            &idle_loop_indices,
                            &pose_speaking_indices,
                            pack::VISEME_COUNT,
                            pack::GIF_FRAMES_PER_VISEME,
                            &pool_blobs,
                        )?;
                        if keep_session {
                            eng.reset_to_anchor(&mut sess, Some(seed))?;
                            session = Some(sess);
                        } else {
                            drop(sess);
                            eng.backbone.reset();
                            if let Some(r) = eng.refiner.as_mut() {
                                r.reset();
                            }
                        }
                        let is_transparent = codec == pack::PACK_CODEC_WEBP_ALPHA;
                        let codec_str = if is_transparent {
                            "webp_alpha"
                        } else if codec == pack::PACK_CODEC_WEBP {
                            "webp"
                        } else {
                            "jpeg"
                        };
                        return Ok(Json::obj([
                            ("ok", Json::Bool(true)),
                            ("op", Json::str("bake_pack")),
                            ("format_version", Json::Int(4)),
                            ("codec", Json::str(codec_str)),
                            ("transparent", Json::Bool(is_transparent)),
                            ("used_birefnet_matte", Json::Bool(used_birefnet)),
                            ("width", Json::Int(ow as i64)),
                            ("height", Json::Int(oh as i64)),
                            ("fps", Json::Int(AVATAR_FPS as i64)),
                            ("idle_loops", Json::Int(idle_loops_rgb.len() as i64)),
                            ("loop_frames", Json::Int(loop_frames_n as i64)),
                            ("pose_count", Json::Int(pose_anchors.len() as i64)),
                            ("frame_matching", Json::str(crate::frame_matching::method(matched_poses, pose_anchors.len()))),
                            ("pool_frame_count", Json::Int(pool_blobs.len() as i64)),
                            ("viseme_count", Json::Int(pack::VISEME_COUNT as i64)),
                            ("variants_per_viseme", Json::Int(pack::GIF_FRAMES_PER_VISEME as i64)),
                            ("viseme_names", Json::Arr(pack::VISEME_NAMES.iter().map(|s| Json::str(*s)).collect())),
                            ("speaking_frames", Json::Int(loop_frames_n as i64)),
                            ("speaking_loop_count", Json::Int(pose_anchors.len() as i64)),
                            ("used_tts_calibration", Json::Bool(used_tts_calibration)),
                            ("size_bytes", Json::Int(size_bytes as i64)),
                            ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                            ("head_jpeg", Json::str(b64_encode(&head_jpeg))),
                        ]));
                    }

                    // 3b) Legacy OAIYAVP3 path: render anchor-locked speaking bursts (1.0 s = 2 chunks each).
                    let mut speak_frames: Vec<Vec<u8>> = Vec::with_capacity(bursts.len() * 2 * CHUNK_VIDEO_FRAMES);
                    let mut speak_feats: Vec<pack::FrameAudioFeatures> = Vec::with_capacity(bursts.len() * 2 * CHUNK_VIDEO_FRAMES);
                    for (bi, (bl, br)) in bursts.iter().enumerate() {
                        eng.reset_to_anchor(&mut sess, Some(seed.wrapping_add(1000 + (bi as u64) * 73)))?;
                        for ci in 0..2 {
                            emit_progress(
                                done_steps,
                                &format!("Baking speaking visemes {}/{}", bi + 1, bursts.len()),
                            );
                            let s0 = ci * dac::CHUNK_SAMPLES;
                            let s1 = s0 + dac::CHUNK_SAMPLES;
                            let cur_l = bl[s0..s1].to_vec();
                            let cur_r = br[s0..s1].to_vec();
                            let next_a = if ci == 0 {
                                Some((bl[s1..s1 + dac::CHUNK_SAMPLES].to_vec(), br[s1..s1 + dac::CHUNK_SAMPLES].to_vec()))
                            } else {
                                None
                            };
                            let (rgb_chunk, out_l, out_r, _, _, _) =
                                eng.step_chunk(&mut sess, cur_l, cur_r, next_a)?;
                            let samples_per_frame = dac::CHUNK_SAMPLES / CHUNK_VIDEO_FRAMES; // 2,000 samples @ 48 kHz
                            for f_idx in 0..rgb_chunk.len() {
                                let a0 = f_idx * samples_per_frame;
                                let a1 = (a0 + samples_per_frame).min(out_l.len());
                                let mono: Vec<f32> = (a0..a1).map(|k| 0.5 * (out_l[k] + out_r[k])).collect();
                                speak_feats.push(pack::analyze_audio_frame_48k(&mono));
                            }
                            speak_frames.extend(rgb_chunk);
                            done_steps += 1;
                        }
                    }

                    // 4) Discover mouth region, select all 11 distinct canonical active visemes
                    //    (PP, FF, TH, DD, SS, CH, IY, EH, AA, OH, OO), and composite them onto
                    //    up to 2 chained idle loops (96 continuous blinking + subtle head-tilt frames)!
                    emit_progress(total_steps, "Analyzing 12 visemes & building Zero-GPU frame bank");
                    let mouth_box = pack::detect_mouth_box(&head_rgb, &speak_frames, &speak_feats, ow, oh);
                    let variants = pack::select_viseme_variants(
                        &head_rgb,
                        &speak_frames,
                        &speak_feats,
                        ow,
                        oh,
                        mouth_box,
                    );
                    let loop_frames_n = idle_loops_rgb[0].len();
                    let speaking_loop_count = idle_loops_rgb.len().min(3);
                    let mut speaking_base: Vec<&[u8]> = Vec::with_capacity(speaking_loop_count * loop_frames_n);
                    for lp in idle_loops_rgb.iter().take(speaking_loop_count) {
                        for fr in lp {
                            speaking_base.push(fr.as_slice());
                        }
                    }
                    let speaking_frames_n = speaking_base.len();

                    // Flatten all `11 × 3 = 33` viseme variant tracks (`[subtle, core, alt]` per viseme)
                    // and composite + JPEG encode them in parallel across CPU cores!
                    let flat_exemplars: Vec<usize> = variants.iter().flat_map(|t| t.iter().copied()).collect();
                    let n_tracks = flat_exemplars.len();
                    let n_workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(n_tracks).max(1);
                    let speaking_visemes_jpeg: Vec<Vec<Vec<u8>>> = std::thread::scope(|sc| -> Result<Vec<Vec<Vec<u8>>>> {
                        let base_ref = &speaking_base;
                        let speak_ref = &speak_frames;
                        let ex_ref = &flat_exemplars;
                        let chunk = n_tracks.div_ceil(n_workers);
                        let mut handles = Vec::with_capacity(n_workers);
                        for w_idx in 0..n_workers {
                            let lo = w_idx * chunk;
                            let hi = (lo + chunk).min(n_tracks);
                            if lo >= hi {
                                continue;
                            }
                            handles.push(sc.spawn(move || -> Result<Vec<Vec<Vec<u8>>>> {
                                let mut part = Vec::with_capacity(hi - lo);
                                for &ex_idx in &ex_ref[lo..hi] {
                                    let vis_rgb = &speak_ref[ex_idx];
                                    let mut track = Vec::with_capacity(speaking_frames_n);
                                    for &base_rgb in base_ref {
                                        let comp = pack::composite_viseme_onto_base(base_rgb, vis_rgb, ow, oh, mouth_box);
                                        track.push(encode_jpeg_rgb8(&comp, ow, oh, jpeg_q)?);
                                    }
                                    part.push(track);
                                }
                                Ok(part)
                            }));
                        }
                        let mut tracks = Vec::with_capacity(n_tracks);
                        for h in handles {
                            tracks.extend(h.join().map_err(|_| err("viseme composite thread panicked"))??);
                        }
                        Ok(tracks)
                    })?;

                    // Save a crisp 34-position contact sheet (`visemes_preview.jpg`: `sil` + 11 visemes × 3 motion states)
                    // so every single baked Approach/Peak/Release mouth position is inspectable in the UI!
                    {
                        let panel0 = &idle_loops_rgb[0][0];
                        let mut panels: Vec<Vec<u8>> = Vec::with_capacity(1 + variants.len() * pack::VARIANTS_PER_VISEME);
                        panels.push(panel0.clone());
                        for triple in &variants {
                            for &ex_idx in triple {
                                panels.push(pack::composite_viseme_onto_base(
                                    panel0,
                                    &speak_frames[ex_idx],
                                    ow,
                                    oh,
                                    mouth_box,
                                ));
                            }
                        }
                        let (grid_rgb, grid_w, grid_h) = pack::build_viseme_contact_grid(&panels, ow, oh);
                        if let Ok(strip_jpg) = encode_jpeg_rgb8(&grid_rgb, grid_w, grid_h, 88) {
                            let _ = std::fs::write(out_dir.join("visemes_preview.jpg"), strip_jpg);
                        }
                    }

                    // Parallel JPEG encode all idle loops.
                    let mut idle_loops_jpeg: Vec<Vec<Vec<u8>>> = Vec::with_capacity(idle_loops_rgb.len());
                    for lp in &idle_loops_rgb {
                        idle_loops_jpeg.push(encode_jpegs_parallel(lp, ow, oh, jpeg_q)?);
                    }

                    let frames_bin_path = out_dir.join("frames.bin");
                    let size_bytes = pack::write_pack_binary_v3(
                        &frames_bin_path,
                        ow,
                        oh,
                        AVATAR_FPS,
                        &idle_loops_jpeg,
                        &speaking_visemes_jpeg,
                        pack::VISEME_COUNT,
                        pack::VARIANTS_PER_VISEME,
                        speaking_loop_count,
                    )?;

                    if keep_session {
                        eng.reset_to_anchor(&mut sess, Some(seed))?;
                        session = Some(sess);
                    } else {
                        drop(sess);
                        eng.backbone.reset();
                        if let Some(r) = eng.refiner.as_mut() {
                            r.reset();
                        }
                    }

                    Ok(Json::obj([
                        ("ok", Json::Bool(true)),
                        ("op", Json::str("bake_pack")),
                        ("width", Json::Int(ow as i64)),
                        ("height", Json::Int(oh as i64)),
                        ("fps", Json::Int(AVATAR_FPS as i64)),
                        ("idle_loops", Json::Int(idle_loops_jpeg.len() as i64)),
                        ("loop_frames", Json::Int(loop_frames_n as i64)),
                        ("viseme_count", Json::Int(pack::VISEME_COUNT as i64)),
                        ("variants_per_viseme", Json::Int(pack::VARIANTS_PER_VISEME as i64)),
                        ("viseme_names", Json::Arr(pack::VISEME_NAMES.iter().map(|s| Json::str(*s)).collect())),
                        ("speaking_frames", Json::Int(speaking_frames_n as i64)),
                        ("speaking_loop_count", Json::Int(speaking_loop_count as i64)),
                        ("mouth_box", Json::Arr(vec![
                            Json::Num((mouth_box.cx * 10.0).round() as f64 / 10.0),
                            Json::Num((mouth_box.cy * 10.0).round() as f64 / 10.0),
                            Json::Num((mouth_box.rx * 10.0).round() as f64 / 10.0),
                            Json::Num((mouth_box.ry * 10.0).round() as f64 / 10.0),
                        ])),
                        ("used_tts_calibration", Json::Bool(used_tts_calibration)),
                        ("size_bytes", Json::Int(size_bytes as i64)),
                        ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                        ("head_jpeg", Json::str(b64_encode(&head_jpeg))),
                    ]))
                }
                other => Err(err(format!("unknown avatar worker op: {other:?}"))),
            }
        }));

        let reply = match res {
            Ok(Ok(j)) => j,
            Ok(Err(e)) => err_json(&op, &e.to_string()),
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("avatar worker panicked");
                session = None;
                err_json(&op, msg)
            }
        };
        writeln!(stdout, "{}", reply.to_json())?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(not(feature = "webgpu"))]
pub fn serve_avatar() -> Result<()> {
    candle_core::bail!("--serve-avatar requires oaiy-media built with the webgpu feature")
}

fn err_json(op: &str, msg: &str) -> Json {
    Json::obj([
        ("ok", Json::Bool(false)),
        ("op", Json::str(op)),
        ("error", Json::str(msg)),
    ])
}

fn active_prompt_at<'a>(t_sec: f64, default_prompt: &'a str, timeline: &'a [(f64, String)]) -> &'a str {
    let mut cur = default_prompt;
    for (start, text) in timeline {
        if t_sec + 1e-6 >= *start {
            cur = text.as_str();
        } else {
            break;
        }
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_preserves_aspect_and_aligns_to_16() {
        let (w, h) = resolve_resolution(1920, 1080, None, None);
        assert_eq!(w % 16, 0);
        assert_eq!(h % 16, 0);
        assert!(w > h);
        let (pw, ph) = resolve_resolution(1080, 1920, None, None);
        assert_eq!(pw % 16, 0);
        assert_eq!(ph % 16, 0);
        assert!(ph > pw);
        assert_eq!(resolve_resolution(1000, 1000, Some(480), Some(288)), (480, 288));
    }

    #[test]
    fn base64_and_wav_roundtrip() {
        let data: Vec<u8> = (0u8..=255).collect();
        let enc = b64_encode(&data);
        let dec = b64_decode(&enc).unwrap();
        assert_eq!(dec, data);

        // Synthesize a tiny 48 kHz stereo PCM16 WAV (480 samples = 10 ms) and verify decode.
        let n = 480usize;
        let data_bytes = (n * 4) as u32;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let l = ((i as f32 / n as f32) * 16000.0) as i16;
            let r = -l;
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        let (l, r) = decode_wav_stereo_48k(&wav).unwrap();
        assert_eq!(l.len(), n);
        assert_eq!(r.len(), n);
        assert!((l[n / 2] + r[n / 2]).abs() < 1e-4);
    }

    #[test]
    fn jpeg_encoder_produces_valid_soi_eoi() {
        let rgb = vec![128u8; 64 * 64 * 3];
        let jpg = encode_jpeg_rgb8(&rgb, 64, 64, 85).unwrap();
        assert!(jpg.len() > 20);
        assert_eq!(&jpg[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);
    }

    #[test]
    fn active_prompt_timeline_tracks_segments() {
        let tl = vec![(0.0, "a".into()), (2.0, "b".into()), (5.5, "c".into())];
        assert_eq!(active_prompt_at(0.0, "def", &tl), "a");
        assert_eq!(active_prompt_at(1.5, "def", &tl), "a");
        assert_eq!(active_prompt_at(2.0, "def", &tl), "b");
        assert_eq!(active_prompt_at(6.0, "def", &tl), "c");
        assert_eq!(active_prompt_at(1.0, "def", &[]), "def");
    }

    #[test]
    fn structured_prompt_wraps_casual_and_preserves_structured() {
        let wrapped = format_vidu_s3_direction_prompt("Smile warmly and nod softly.");
        assert!(wrapped.contains("# Static Description"));
        assert!(wrapped.contains("<Scene1>"));
        assert!(wrapped.contains("# Dynamic Description"));
        assert!(wrapped.contains("Smile warmly and nod softly."));
        assert!(wrapped.contains("# Multimodal Input Description\nNone"));
        assert!(wrapped.contains("# Frame Overlays"));

        let with_ref = format_vidu_s3_direction_prompt("Hold up <Image1> proudly.");
        assert!(with_ref.contains("reference image(s)"));
        assert!(with_ref.contains("Hold up <Image1> proudly."));

        let empty = format_vidu_s3_direction_prompt("   ");
        assert!(empty.contains(DEFAULT_DIRECTION_PROMPT));

        let pre = "# Static Description\n<Subject1>: Custom.\n<Scene1>: Custom.\n\n# Dynamic Description\nStay still.";
        assert_eq!(format_vidu_s3_direction_prompt(pre), pre);
    }
}
