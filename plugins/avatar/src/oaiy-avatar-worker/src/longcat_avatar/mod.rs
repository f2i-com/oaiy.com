//! Native pure-Rust + WebGPU **LongCat-Video-Avatar (v1.5 & v1.6)** inference pipeline
//! and live streaming / Zero-GPU Avatar Pack worker (`--serve-avatar`, `family=longcat-avatar-1.6`).
//!
//! Supports:
//! - **GGUF `Q4_K_M`** (`LongCat-Avatar-15_comfy-Q4_K_M.gguf`, native `Q4_K`/`Q6_K` Tensor-Core
//!   execution -> ~10.2 GB steady VRAM, or < 4.5 GB in `low_vram` streaming mode!)
//! - Official **`base_model_int8`** (per-channel symmetric INT8 -> WebGPU `Q8_0`) & **`base_model`** (BF16)
//! - **Universal Q8_0 LoRA** (1.5 `dmd_lora.safetensors` and 1.6 Dual-LoRA `loraA` DMD + `loraB` OPSD,
//!   both Meituan and Comfy-Org formats)
//! - Native single-submit GPU **Whisper-Large-v3** (`whisper_large_v3_encoder_fp16.safetensors` -> `Q8_0`,
//!   ~0.65 GB VRAM, ~8 ms/chunk)
//! - Native on-demand **UMT5-XXL** (`umt5-xxl-encoder-Q4_K_M.gguf` or safetensors -> 0 MB steady VRAM)
//! - Native **Wan 2.1 16-channel Causal 3D Video VAE** (both Diffusers and `wan_2.1_vae.safetensors`)
//! - **KV-Cached Live Streaming** (`CondKvCache` + `TextKvCache` + `AudioKvCache` + fused `x16` +
//!   precomputed AdaLN modulations) + Smart Idle + 12-viseme `OAIYAVP2` Zero-GPU Avatar Packs!

pub mod dit;
pub mod gguf_io;
pub mod scheduler;
pub mod text;
pub mod vae;
pub mod whisper;

use crate::vidu_s3::pack;
use candle_core::Result;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use oaiy_engine::json::Json;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const LONGCAT_FPS: usize = 25;
pub const LONGCAT_DEFAULT_WIDTH: usize = 448;
pub const LONGCAT_DEFAULT_HEIGHT: usize = 256;
pub const LONGCAT_DEFAULT_STEPS: usize = 8;
pub const LONGCAT_DEFAULT_MIX_STEPS: usize = 4;
pub const LONGCAT_DEFAULT_MIX_ALPHA: f32 = 0.5;
pub const LONGCAT_DEFAULT_PROMPT: &str = "Clean studio portrait photography of the person facing forward, talking calmly and conversationally with gentle, realistic lip movements, soft eye blinks, and relaxed posture. Plain solid neutral background, clean unadorned frame, no text, no captions, no subtitles, no logos, no watermarks.";

/// Distinct subtle ambient motion prompts for LongCat-Video-Avatar idle loops (`0..6`).
/// Clean studio photography phrasing avoids YouTube-style caption/watermark hallucinations while
/// gently varying head/shoulder sway across loops.
pub const LONGCAT_IDLE_PROMPTS: [&str; 6] = [
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests calmly with lips softly closed, natural gentle breathing and one soft blink.",
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests warmly with lips softly closed, a gentle subtle head and shoulder sway slightly to the left with open relaxed eyes.",
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests warmly with lips softly closed, a gentle subtle head and shoulder sway slightly to the right with open relaxed eyes.",
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests attentively with lips softly closed, one small understated nod and slight warm lean with open eyes.",
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests peacefully with lips softly closed, softening into a faint relaxed smile.",
    "Clean studio portrait photography, plain solid neutral background, no text, no captions, no subtitles, no logos, no watermarks. The person rests calmly with lips softly closed, tiny relaxed eyebrow micro-lift and one soft blink.",
];

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("LongCat-Avatar: {msg}"))
}

fn default_ffmpeg() -> PathBuf {
    PathBuf::from(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" })
}

/// Find the first file in `dir` (or `dir/sub`) matching a filename predicate.
fn find_matching_file(dirs: &[PathBuf], subdirs: &[&str], pred: impl Fn(&str) -> bool) -> Option<PathBuf> {
    for dir in dirs {
        for &sub in subdirs {
            let folder = if sub.is_empty() { dir.clone() } else { dir.join(sub) };
            let Ok(rd) = std::fs::read_dir(&folder) else {
                continue;
            };
            let mut hits: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| pred(&n.to_ascii_lowercase()))
                })
                .collect();
            hits.sort();
            if let Some(first) = hits.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

/// Resolved file/directory paths for every LongCat-Video-Avatar component (GGUF Q4_K_M, INT8, or BF16).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LongCatModelPaths {
    pub dit: PathBuf,
    pub lora_a: Option<PathBuf>,
    pub lora_b: Option<PathBuf>,
    pub whisper: PathBuf,
    pub vae: PathBuf,
    pub text_encoder: PathBuf,
    pub tokenizer: PathBuf,
    pub ffmpeg: PathBuf,
}

impl LongCatModelPaths {
    /// Discover all LongCat-Video-Avatar components from a JSON command/request object.
    /// Searches the checkpoint directory, sibling `../LongCat-Video/`, and ComfyUI/GGUF layouts!
    pub fn from_json(j: &Json) -> std::result::Result<Self, String> {
        let get_path = |k: &str| -> Option<PathBuf> {
            j.get(k)
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        };

        let mut dit = get_path("backbone").or_else(|| get_path("dit")).or_else(|| get_path("transformer"));
        let mut lora_a = get_path("lora_a").or_else(|| get_path("loraA"));
        let mut lora_b = get_path("lora_b").or_else(|| get_path("loraB"));
        let mut whisper = get_path("whisper").or_else(|| get_path("audio_encoder"));
        let mut vae = get_path("video_vae").or_else(|| get_path("vae"));
        let mut text_encoder = get_path("text_encoder");
        let mut tokenizer = get_path("tokenizer");
        let ffmpeg = get_path("ffmpeg").unwrap_or_else(default_ffmpeg);

        let anchor = get_path("base")
            .or_else(|| get_path("manifest"))
            .or_else(|| get_path("model_dir"))
            .or_else(|| dit.clone());

        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(a) = &anchor {
            let root = if a.is_dir() { a.clone() } else { a.parent().unwrap_or(a).to_path_buf() };
            search_dirs.push(root.clone());
            if let Some(parent) = root.parent() {
                search_dirs.push(parent.join("LongCat-Video"));
                search_dirs.push(parent.to_path_buf());
                if let Some(gp) = parent.parent() {
                    search_dirs.push(gp.join("LongCat-Video"));
                }
            }
        }

        let find_first = |cands: &[&str]| -> Option<PathBuf> {
            for dir in &search_dirs {
                for rel in cands {
                    let p = dir.join(rel);
                    if p.exists() {
                        return Some(p);
                    }
                }
            }
            None
        };

        if dit.is_none() {
            dit = find_matching_file(&search_dirs, &["", "diffusion_models"], |n| {
                n.contains("longcat") && n.ends_with(".gguf") && !n.contains("umt5")
            })
            .or_else(|| find_first(&["base_model_int8", "base_model", "avatar_single"]));
        }
        if lora_a.is_none() {
            lora_a = find_first(&[
                "dmd_lora.safetensors",
                "lora/dmd_lora.safetensors",
                "loraA/lora.safetensors",
                "loraA",
            ])
            .or_else(|| {
                find_matching_file(&search_dirs, &["", "lora", "loras"], |n| {
                    n.contains("dmd") && n.ends_with(".safetensors")
                })
            });
        }
        if lora_b.is_none() {
            lora_b = find_first(&["loraB/lora.safetensors", "loraB", "opsd_lora.safetensors"])
                .or_else(|| {
                    find_matching_file(&search_dirs, &["", "lora", "loras"], |n| {
                        n.contains("opsd") && n.ends_with(".safetensors")
                    })
                });
        }
        if whisper.is_none() {
            whisper = find_first(&[
                "whisper_large_v3_encoder_fp16.safetensors",
                "audio_encoders/whisper_large_v3_encoder_fp16.safetensors",
                "whisper-large-v3/model.safetensors",
                "whisper-large-v3",
            ])
            .or_else(|| {
                find_matching_file(&search_dirs, &["", "audio_encoders"], |n| {
                    n.contains("whisper") && n.ends_with(".safetensors")
                })
            });
        }
        if vae.is_none() {
            vae = find_first(&[
                "wan_2.1_vae.safetensors",
                "vae/wan_2.1_vae.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "vae",
                "LongCat-Video/vae/diffusion_pytorch_model.safetensors",
                "LongCat-Video/vae",
            ]);
        }
        if text_encoder.is_none() {
            text_encoder = find_matching_file(&search_dirs, &["", "text_encoders"], |n| {
                n.contains("umt5") && n.ends_with(".gguf")
            })
            .or_else(|| {
                find_first(&[
                    "text_encoder",
                    "LongCat-Video/text_encoder",
                    "text_encoders/umt5_xxl_fp16.safetensors",
                ])
            });
        }
        if tokenizer.is_none() {
            tokenizer = find_first(&[
                "tokenizer.json",
                "tokenizer/tokenizer.json",
                "tokenizer",
                "LongCat-Video/tokenizer/tokenizer.json",
                "LongCat-Video/tokenizer",
            ]);
        }

        Ok(Self {
            dit: dit.ok_or("missing LongCat-Video-Avatar DiT (.gguf, base_model_int8, or base_model)")?,
            lora_a,
            lora_b,
            whisper: whisper.ok_or("missing LongCat-Video-Avatar whisper-large-v3 audio encoder")?,
            vae: vae.ok_or("missing LongCat-Video Wan 2.1 VAE (wan_2.1_vae.safetensors or vae/)")?,
            text_encoder: text_encoder.ok_or("missing LongCat-Video UMT5-XXL text_encoder (.gguf or text_encoder/)")?,
            tokenizer: tokenizer.ok_or("missing LongCat-Video tokenizer.json")?,
            ffmpeg,
        })
    }
}

/// Returns `true` if a JSON command or request targets LongCat-Video-Avatar (v1.5/v1.6 GGUF/INT8/BF16).
pub fn is_longcat_request(j: &Json) -> bool {
    if let Some(fam) = j.get("family").and_then(Json::as_str) {
        // An explicit family wins even if the model id or parent directory happens
        // to resemble the other generator (e.g. a shared LongCat model directory).
        if fam.eq_ignore_ascii_case("vidu-s3") {
            return false;
        }
        if fam.eq_ignore_ascii_case("longcat-avatar-1.6") || fam.starts_with("longcat-avatar") {
            return true;
        }
    }
    if let Some(m) = j.get("model").and_then(Json::as_str) {
        let ml = m.to_ascii_lowercase();
        if ml.starts_with("longcat-avatar") || ml.starts_with("longcat-video-avatar") {
            return true;
        }
    }
    for k in ["base", "backbone", "manifest"] {
        if let Some(s) = j.get(k).and_then(Json::as_str) {
            let sl = s.to_ascii_lowercase();
            if sl.contains("longcat") && (sl.contains("avatar") || sl.ends_with(".gguf")) {
                return true;
            }
            let p = Path::new(s);
            let root = if p.is_dir() { p } else { p.parent().unwrap_or(p) };
            if root.join("base_model_int8").is_dir() || root.join("whisper-large-v3").is_dir() {
                return true;
            }
            if let Ok(raw) = std::fs::read(root.join("model_index.json")) {
                if String::from_utf8_lossy(&raw).contains("LongCat-Video-Avatar") {
                    return true;
                }
            }
        }
    }
    false
}

/// Snap requested `(width, height)` to multiples of 16 (Wan 2.1 8x spatial * DiT 2x patch).
/// Supports fast live presets down to `256x192` / `320x192` / `384x224` as well as `448x256`+.
pub fn snap_dimensions(req_w: Option<usize>, req_h: Option<usize>) -> (usize, usize) {
    let w = req_w.unwrap_or(LONGCAT_DEFAULT_WIDTH).clamp(256, 1280);
    let h = req_h.unwrap_or(LONGCAT_DEFAULT_HEIGHT).clamp(192, 1280);
    let sw = (w / 16).max(16) * 16;
    let sh = (h / 16).max(12) * 16;
    (sw, sh)
}

fn load_image_hwc_neg1_1(spec: &str, w: usize, h: usize) -> Result<Vec<f32>> {
    let img = if let Some(rest) = spec.strip_prefix("data:") {
        let b64 = rest.split_once(";base64,").map_or(rest, |(_, b)| b);
        let bytes = crate::vidu_s3::b64_decode(b64).map_err(err)?;
        image::load_from_memory(&bytes).map_err(|e| err(format!("decode portrait: {e}")))?
    } else {
        image::open(spec).map_err(|e| err(format!("open portrait {spec}: {e}")))?
    };
    let rgb = img.resize_to_fill(w as u32, h as u32, FilterType::Lanczos3).to_rgb8();
    let mut out = Vec::with_capacity(w * h * 3);
    for &b in rgb.as_raw() {
        out.push((b as f32) / 127.5 - 1.0);
    }
    Ok(out)
}

fn encode_jpeg_rgb8(rgb: &[u8], w: usize, h: usize, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((w * h) / 4);
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .map_err(|e| err(format!("JPEG encode failed: {e}")))?;
    Ok(out)
}

/// Deterministic Box-Muller standard Gaussian latent generator for reproducible seeds.
pub fn sample_gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((state >> 40) as f32 + 0.5) / ((1u32 << 24) as f32);
        v.clamp(1e-7, 1.0 - 1e-7)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < len {
            out.push(r * theta.sin());
        }
    }
    out
}

fn dbg_stats(label: &str, v: &[f32]) {
    if std::env::var("OAIY_LONGCAT_DEBUG").ok().as_deref() != Some("2") {
        return;
    }
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut nans = 0usize;
    for &x in v {
        if !x.is_finite() {
            nans += 1;
        } else {
            if x < mn { mn = x; }
            if x > mx { mx = x; }
            sum += x as f64;
        }
    }
    let finite = v.len().saturating_sub(nans).max(1) as f64;
    eprintln!("[LONGCAT_DBG] {label}: len={} min={mn:.4} max={mx:.4} mean={:.4} nonfinite={nans}", v.len(), sum / finite);
}

#[cfg(feature = "webgpu")]
struct LongCatSession {
    w: usize,
    h: usize,
    lh: usize,
    lw: usize,
    seed: u64,
    steps: usize,
    use_distill: bool,
    ref_latent: Vec<f32>,                  // [1, lh, lw, 16] normalized portrait latent
    ref_cond_kv: Option<dit::CondKvCache>, // cached in full-VRAM mode; computed on demand in 8 GB mode
    tail_cond_latents: Vec<f32>,           // trailing clean latent frame for AVC continuation
    tail_cond_count: usize,
    head_rgb: Vec<u8>,
    speaking_text_kv: dit::TextKvCache,
    /// Lazily populated idle-prompt KV caches `(loop_idx, TextKvCache)` — at most 1 in `low_vram` mode!
    idle_text_kvs: Vec<(usize, dit::TextKvCache)>,
    workspace: Option<dit::LongCatWorkspace>,
    vae_state: vae::Wan21DecodeState,
    prev_audio_tail_48k: Vec<f32>,
    chunk_index: usize,
}

#[cfg(feature = "webgpu")]
struct LoadedLongCat {
    paths: LongCatModelPaths,
    gpu: ggml_rs_wgpu::WgpuBackend,
    dit: dit::LongCatAvatarDit,
    vae: vae::Wan21Vae,
    whisper: whisper::WhisperLargeV3Encoder,
    default_steps: usize,
    /// Host RAM cache of UMT5 prompt embeddings `(embeds_f32, seq_len)` -> 0 ms on repeat sessions/prompts!
    prompt_cache: HashMap<String, (Vec<f32>, usize)>,
}

#[cfg(feature = "webgpu")]
impl LoadedLongCat {
    fn load(
        paths: LongCatModelPaths,
        device: usize,
        mix_alpha: f32,
        mix_steps: usize,
        low_vram: bool,
        default_steps: usize,
        report: &mut dyn FnMut(Json),
    ) -> Result<Self> {
        let t0 = Instant::now();
        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Initializing WebGPU device for LongCat-Video-Avatar")),
        ]));
        let env_low_vram = std::env::var("OAIY_LONGCAT_LOW_VRAM")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let low_vram_eff = low_vram || env_low_vram;
        let gpu = {
            let base = ggml_rs_wgpu::WgpuBackend::nth(device, None).map_err(|e| err(e.to_string()))?;
            // Cap in-flight command pieces to 2 so high-TDP GPUs under a power limit (e.g. RTX 5090)
            // never hit multi-second driver throttling during dense 48-layer DiT streams.
            base.pieces_in_flight_at_most(2);
            if low_vram_eff {
                // Default 3.25 GB weight budget (~16/48 DiT blocks + Q4_0 Whisper on GPU, rest
                // pinned in Vulkan Host RAM and streamed in-pass!) keeps true peak `nvidia-smi`
                // VRAM <= 6.2–7.6 GB across 320x192, 384x224, AND 448x256 on an 8 GB RTX 3070!
                let budget_mb = std::env::var("OAIY_LONGCAT_VRAM_BUDGET_MB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(3_250);
                base.with_budget(budget_mb * 1024 * 1024).with_pin_overflow(true)
            } else {
                base
            }
        };
        report(Json::obj([
            ("stage", Json::str("loading")),
            ("detail", Json::str("Loading Wan 2.1 16-ch Causal 3D VAE (decoder-resident)")),
        ]));
        let vae = vae::Wan21Vae::load(&paths.vae, gpu.clone())?;
        report(Json::obj([
            ("stage", Json::str("loading")),
            (
                "detail",
                Json::str(if low_vram_eff {
                    "Loading Whisper-Large-v3 Audio Encoder (Q4_0 · 8 GB GPU mode)"
                } else {
                    "Loading Whisper-Large-v3 Audio Encoder (Q8_0)"
                }),
            ),
        ]));
        let whisper = whisper::WhisperLargeV3Encoder::load(&paths.whisper, gpu.clone(), low_vram_eff)?;
        let mut rep_str = |msg: &str| {
            report(Json::obj([
                ("stage", Json::str("loading")),
                ("detail", Json::str(msg)),
            ]));
        };
        let dit = dit::LongCatAvatarDit::load(
            &paths.dit,
            paths.lora_a.as_deref(),
            paths.lora_b.as_deref(),
            mix_alpha,
            mix_steps,
            low_vram_eff,
            default_steps,
            gpu.clone(),
            &mut rep_str,
        )?;
        report(Json::obj([
            ("stage", Json::str("loaded")),
            ("family", Json::str("longcat-avatar-1.6")),
            ("quant", Json::str(&dit.quant_label)),
            ("resident_blocks", Json::Int(dit.resident_blocks as i64)),
            ("low_vram", Json::Bool(dit.low_vram)),
            ("vram_mb", Json::Int((dit.approx_bytes / (1024 * 1024)) as i64)),
            (
                "host_streamed_mb",
                Json::Int(((gpu.streamed() + gpu.filed()) / (1024 * 1024)) as i64),
            ),
            ("load_ms", Json::Int(t0.elapsed().as_millis() as i64)),
        ]));
        Ok(Self {
            paths,
            gpu,
            dit,
            vae,
            whisper,
            default_steps,
            prompt_cache: HashMap::new(),
        })
    }

    fn warm_prompt_cache(&mut self, prompts: &[&str]) -> Result<()> {
        let mut missing: Vec<String> = Vec::new();
        for &raw in prompts {
            let key = if raw.trim().is_empty() {
                LONGCAT_DEFAULT_PROMPT.to_string()
            } else {
                raw.trim().to_string()
            };
            if !self.prompt_cache.contains_key(&key) && !missing.iter().any(|m| m == &key) {
                missing.push(key);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let refs: Vec<&str> = missing.iter().map(String::as_str).collect();
        let encoded = text::encode_prompts_umt5(
            &self.paths.text_encoder,
            &self.paths.tokenizer,
            &self.gpu,
            &refs,
        )?;
        for (k, v) in missing.into_iter().zip(encoded.into_iter()) {
            self.prompt_cache.insert(k, v);
        }
        Ok(())
    }

    fn encode_prompt_cached(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        let key = if prompt.trim().is_empty() {
            LONGCAT_DEFAULT_PROMPT.to_string()
        } else {
            prompt.trim().to_string()
        };
        if let Some(hit) = self.prompt_cache.get(&key) {
            return Ok(hit.clone());
        }
        self.warm_prompt_cache(&[key.as_str()])?;
        Ok(self.prompt_cache[&key].clone())
    }

    fn ensure_idle_text_kv(&mut self, sess: &mut LongCatSession, loop_idx: usize) -> Result<usize> {
        let idx = loop_idx % LONGCAT_IDLE_PROMPTS.len();
        if let Some(pos) = sess.idle_text_kvs.iter().position(|(i, _)| *i == idx) {
            return Ok(pos);
        }
        if self.dit.low_vram {
            sess.idle_text_kvs.clear();
            self.gpu.release_cached();
        }
        let (emb, tok) = self.encode_prompt_cached(LONGCAT_IDLE_PROMPTS[idx])?;
        let cap_dev = self.dit.project_caption(&emb, tok);
        let kv = self.dit.precompute_text_kv(&cap_dev, tok)?;
        drop(cap_dev);
        if self.dit.low_vram {
            self.gpu.release_cached();
        }
        sess.idle_text_kvs.push((idx, kv));
        Ok(sess.idle_text_kvs.len() - 1)
    }

    fn start_session(
        &mut self,
        portrait: &str,
        prompt: &str,
        req_w: Option<usize>,
        req_h: Option<usize>,
        seed: u64,
        steps: usize,
        use_distill: bool,
    ) -> Result<(LongCatSession, Vec<u8>)> {
        let (w, h) = snap_dimensions(req_w, req_h);
        let hwc = load_image_hwc_neg1_1(portrait, w, h)?;
        let (ref_latent, _, lh, lw) = self.vae.encode_frames_normalized(&[hwc.as_slice()], h, w)?;
        dbg_stats("hwc_in", &hwc);
        dbg_stats("ref_latent", &ref_latent);
        if std::env::var("OAIY_LONGCAT_DEBUG_RT").is_ok() {
            if let Ok(rt) = self.vae.decode_latents_rgb8(&ref_latent, 1, lh, lw) {
                if let Some(f0) = rt.first() {
                    if let Ok(path) = std::env::var("OAIY_LONGCAT_DEBUG_RT") {
                        if let Some(im) = image::RgbImage::from_raw(w as u32, h as u32, f0.clone()) {
                            let _ = im.save(&path);
                        }
                    }
                }
            }
        }
        let head_rgb = vae::hwc_f32_to_rgb8(&hwc);

        // Ensure AdaLN modulations exist on GPU for the requested schedule (instant hit for default steps!).
        let sched = scheduler::FlowMatchSchedule::build(steps, use_distill, scheduler::DEFAULT_SHIFT);
        self.dit.ensure_timestep_mods(&sched.timesteps)?;

        // Batch-encode the active speaking prompt + any uncached idle prompts in ONE UMT5 pass
        // (saves ~12 s per idle prompt while storing only tiny host RAM vectors, 0 MB GPU VRAM!),
        // and precompute ONLY the active speaking TextKvCache on GPU!
        let mut to_warm: Vec<&str> = Vec::with_capacity(1 + LONGCAT_IDLE_PROMPTS.len());
        to_warm.push(prompt);
        to_warm.extend_from_slice(&LONGCAT_IDLE_PROMPTS);
        self.warm_prompt_cache(&to_warm)?;
        let (cap_emb, cap_tok) = self.encode_prompt_cached(prompt)?;
        dbg_stats(&format!("cap_emb(tok={cap_tok})"), &cap_emb);
        let cap_dev = self.dit.project_caption(&cap_emb, cap_tok);
        let speaking_text_kv = self.dit.precompute_text_kv(&cap_dev, cap_tok)?;
        drop(cap_dev);

        // In full-VRAM mode precompute chunk-0 portrait KV once; in 8 GB `low_vram` mode compute
        // transiently on chunk 0 so `ref_cond_kv` never overlaps `cont_cond_kv` or VAE decode!
        let ref_cond_kv = if self.dit.low_vram {
            None
        } else {
            Some(self.dit.compute_cond_kv(&ref_latent, 1, lh, lw, 0, None)?)
        };
        self.gpu.release_cached();

        Ok((
            LongCatSession {
                w,
                h,
                lh,
                lw,
                seed,
                steps,
                use_distill,
                tail_cond_latents: ref_latent.clone(),
                tail_cond_count: 1,
                ref_latent,
                ref_cond_kv,
                head_rgb: head_rgb.clone(),
                speaking_text_kv,
                idle_text_kvs: Vec::new(),
                workspace: None,
                vae_state: vae::Wan21DecodeState::default(),
                prev_audio_tail_48k: Vec::new(),
                chunk_index: 0,
            },
            head_rgb,
        ))
    }

    /// Re-anchor an active `LongCatSession` onto a new sway pose frame (`pose_rgb`) so subsequent
    /// speaking bursts generate 100% uncut full-frame speaking video directly from that sway pose.
    fn reanchor_pose_rgb(&mut self, sess: &mut LongCatSession, pose_rgb: &[u8]) -> Result<()> {
        let hwc: Vec<f32> = pose_rgb.iter().map(|&v| v as f32 / 127.5 - 1.0).collect();
        let (pose_latent, _, lh, lw) = self.vae.encode_frames_normalized(&[hwc.as_slice()], sess.h, sess.w)?;
        sess.ref_latent = pose_latent.clone();
        sess.tail_cond_latents = pose_latent;
        sess.tail_cond_count = 1;
        sess.vae_state.reset();
        sess.prev_audio_tail_48k.clear();
        sess.chunk_index = 0;
        sess.ref_cond_kv = if self.dit.low_vram {
            None
        } else {
            Some(self.dit.compute_cond_kv(&sess.ref_latent, 1, lh, lw, 0, None)?)
        };
        self.gpu.release_cached();
        Ok(())
    }

    /// Generate `12` new video frames (`t_new_lat = 3` latent frames = ~0.48 s @ 25 fps) using
    /// KV-cached clean conditioning frames + precomputed Text KV + per-chunk Audio KV!
    fn step_chunk(
        &mut self,
        sess: &mut LongCatSession,
        mono_48k: &[f32],
        use_idle_loop_idx: Option<usize>,
    ) -> Result<(Vec<Vec<u8>>, u64, u64)> {
        let t_new_lat = 3usize; // 3 * 4 = 12 new video frames per 0.5 s chunk
        let is_first = sess.chunk_index == 0;
        let (num_ref, num_cond, ref_idx) = if is_first {
            (0usize, 1usize, None)
        } else {
            (1usize, 1 + sess.tail_cond_count, Some(10.0f32))
        };
        let t_total_lat = num_cond + t_new_lat;
        let t_noise_start = (num_cond - num_ref) as f32;
        // Official `longcat_video_dit_avatar.py:522-525`: `audio_proj` runs over the non-ref video
        // latents (`t_total_lat - num_ref`), then `if num_ref > 0` prepends a padded ref audio token.
        let video_lat_len = t_total_lat - num_ref;
        let num_audio_frames = 1 + (video_lat_len - 1) * vae::WAN21_TEMPORAL_SCALE;

        let idle_slot = match use_idle_loop_idx {
            Some(li) => Some(self.ensure_idle_text_kv(sess, li)?),
            None => None,
        };

        let t_chunk_start = Instant::now();
        let frame_elems = sess.lh * sess.lw * vae::WAN21_Z_DIM;

        // Scope `audio_kv` and `temp_cond_kv` inside the denoising block so BOTH are dropped and
        // freed BEFORE `Wan21Vae::decode_latents_rgb8` runs -> zero VRAM overlap!
        let (mut noisy_latents, whisper_ms, aud_kv_ms, cond_kv_ms, dit_only_ms, dit_ms) = {
            let t_wh = Instant::now();
            // On continuation chunks (`!is_first`), prepend the last 1-frame audio tail (1,920 samples
            // @ 48 kHz = 40 ms @ 25 fps) so `audio_win[0]` aligns to `tail_cond` and `audio_win[1..13]`
            // align frame-for-frame to the 12 newly generated video frames!
            const TAIL_AUDIO_48K: usize = 48_000 / LONGCAT_FPS; // 1,920 samples = 1 frame @ 25 fps
            let mono_joined: Vec<f32>;
            let mono_src: &[f32] = if !is_first && !sess.prev_audio_tail_48k.is_empty() {
                mono_joined = [sess.prev_audio_tail_48k.as_slice(), mono_48k].concat();
                &mono_joined
            } else {
                mono_48k
            };
            if mono_48k.len() >= TAIL_AUDIO_48K {
                sess.prev_audio_tail_48k.clear();
                sess.prev_audio_tail_48k
                    .extend_from_slice(&mono_48k[mono_48k.len() - TAIL_AUDIO_48K..]);
            }
            let mono_16k = whisper::resample_mono_to_16k(mono_src, 48_000);
            let audio_win = self.whisper.encode_audio_windowed(&mono_16k, LONGCAT_FPS, num_audio_frames)?;
            dbg_stats("audio_win", &audio_win);
            let audio_hidden = self.dit.run_audio_proj(&audio_win, num_audio_frames, num_ref > 0, t_total_lat);
            dbg_stats("audio_hidden", &audio_hidden);
            let whisper_ms = t_wh.elapsed().as_millis() as u64;

            let t_akv = Instant::now();
            let audio_kv = self.dit.compute_audio_kv(&audio_hidden, num_cond, t_new_lat)?;
            let aud_kv_ms = t_akv.elapsed().as_millis() as u64;

            let t_ckv = Instant::now();
            let temp_cond_kv = if is_first && sess.ref_cond_kv.is_some() {
                None
            } else if is_first {
                Some(self.dit.compute_cond_kv(&sess.ref_latent, 1, sess.lh, sess.lw, 0, None)?)
            } else {
                let mut cond_latents = Vec::with_capacity(num_cond * frame_elems);
                cond_latents.extend_from_slice(&sess.ref_latent);
                cond_latents.extend_from_slice(&sess.tail_cond_latents[..sess.tail_cond_count * frame_elems]);
                Some(self.dit.compute_cond_kv(
                    &cond_latents,
                    num_cond,
                    sess.lh,
                    sess.lw,
                    num_ref,
                    ref_idx,
                )?)
            };
            let cond_kv_ms = t_ckv.elapsed().as_millis() as u64;
            let cond_kv: &dit::CondKvCache = temp_cond_kv
                .as_ref()
                .or(sess.ref_cond_kv.as_ref())
                .ok_or_else(|| err("missing cond_kv"))?;

            let text_kv: &dit::TextKvCache = match idle_slot {
                Some(pos) => &sess.idle_text_kvs[pos].1,
                None => &sess.speaking_text_kv,
            };

            let t_den = Instant::now();
            let mut noisy_latents = sample_gaussian(
                t_new_lat * frame_elems,
                sess.seed.wrapping_add(sess.chunk_index as u64 * 997),
            );
            let sched = scheduler::FlowMatchSchedule::build(sess.steps, sess.use_distill, scheduler::DEFAULT_SHIFT);
            for step_i in 0..sched.num_steps() {
                let vel = self.dit.denoise_step_cached(
                    &noisy_latents,
                    t_new_lat,
                    sess.lh,
                    sess.lw,
                    sched.timesteps[step_i],
                    t_noise_start,
                    cond_kv,
                    text_kv,
                    &audio_kv,
                    step_i,
                    &mut sess.workspace,
                )?;
                sched.step_in_place(step_i, &mut noisy_latents, &vel);
                if step_i == 0 || step_i + 1 == sched.num_steps() {
                    dbg_stats(&format!("vel_step{step_i}(t={:.1})", sched.timesteps[step_i]), &vel);
                    dbg_stats(&format!("noisy_after_step{step_i}"), &noisy_latents);
                }
            }
            let dit_only_ms = t_den.elapsed().as_millis() as u64;
            let dit_ms = t_chunk_start.elapsed().as_millis() as u64;
            (noisy_latents, whisper_ms, aud_kv_ms, cond_kv_ms, dit_only_ms, dit_ms)
        };
        // Reclaim temporary KV caches + workspace scratch pools in 8 GB mode before VAE decode!
        if self.dit.low_vram {
            sess.workspace = None;
            self.gpu.release_cached();
        }

        // Continuous Causal 3D VAE decoding:
        // - Chunk 0 (`is_first`): reset state, decode `[ref_latent, noisy_0..2]` (4 latents -> 13
        //   frames), drop the 1st portrait frame -> 12 seamless frames, priming `sess.vae_state`!
        // - Chunks >= 1: decode ONLY `[noisy_0..2]` (3 latents -> 12 frames, 25% faster!) directly
        //   continuing `sess.vae_state` with ZERO inter-chunk contrast/brightness seam!
        // Guard autoregressive continuation state so a rare numerical outlier on a continuation
        // chunk NEVER decodes zero-latent grey fog or poisons subsequent streaming chunks!
        let finite_ok = noisy_latents.iter().all(|v| v.is_finite());
        if !finite_ok {
            sess.tail_cond_latents = sess.ref_latent.clone();
            sess.tail_cond_count = 1;
            sess.vae_state.reset();
            sess.prev_audio_tail_48k.clear();
            if !is_first {
                // Continuation chunk (`!is_first`) overflowed: cleanly re-run once as a fresh
                // single-ref chunk (`is_first = true`), which has rock-solid numerical stability!
                sess.chunk_index = 0;
                sess.seed = sess.seed.wrapping_add(7919);
                return self.step_chunk(sess, mono_48k, use_idle_loop_idx);
            }
            // Extreme fallback on chunk 0: copy clean `ref_latent` instead of decoding `0.0` fog.
            for slot in 0..t_new_lat {
                let dst = &mut noisy_latents[slot * frame_elems..(slot + 1) * frame_elems];
                dst.copy_from_slice(&sess.ref_latent[..frame_elems]);
            }
        }
        let last_off = (t_new_lat - 1) * frame_elems;
        if finite_ok {
            sess.tail_cond_latents = noisy_latents[last_off..last_off + frame_elems].to_vec();
        } else {
            sess.tail_cond_latents = sess.ref_latent.clone();
            sess.vae_state.reset();
        }
        sess.tail_cond_count = 1;
        let done_chunk = sess.chunk_index;
        sess.chunk_index += 1;

        let t_vae = Instant::now();
        let mut frames = if is_first || !sess.vae_state.primed {
            sess.vae_state.reset();
            let mut video_latents = Vec::with_capacity((1 + t_new_lat) * frame_elems);
            video_latents.extend_from_slice(&sess.ref_latent);
            video_latents.extend_from_slice(&noisy_latents);
            self.vae.decode_latents_rgb8_streaming(
                &video_latents,
                1 + t_new_lat,
                sess.lh,
                sess.lw,
                &mut sess.vae_state,
                self.dit.low_vram,
            )?
        } else {
            self.vae.decode_latents_rgb8_streaming(
                &noisy_latents,
                t_new_lat,
                sess.lh,
                sess.lw,
                &mut sess.vae_state,
                self.dit.low_vram,
            )?
        };
        let vae_ms = t_vae.elapsed().as_millis() as u64;
        if frames.len() > 12 {
            let drop_n = frames.len() - 12;
            frames.drain(..drop_n);
        }
        if matches!(std::env::var("OAIY_LONGCAT_DEBUG").ok().as_deref(), Some("1" | "2")) {
            eprintln!(
                "[LONGCAT_TIMING] chunk={done_chunk} {}x{} steps={} low_vram={} whisper={whisper_ms}ms aud_kv={aud_kv_ms}ms cond_kv={cond_kv_ms}ms dit={dit_only_ms}ms vae={vae_ms}ms total={}ms",
                sess.w,
                sess.h,
                sess.steps,
                self.dit.low_vram,
                dit_ms + vae_ms
            );
        }
        Ok((frames, dit_ms, vae_ms))
    }
}

/// Persistent `--serve-avatar` loop for LongCat-Video-Avatar (handling the exact same
/// JSON-line protocol as Vidu-S3: `load`, `start_session`, `step`, `set_prompt`, `reset_to_anchor`,
/// `bake_idle_loop`, `bake_pack`, `interrupt`, `end_session`, `shutdown`).
#[cfg(feature = "webgpu")]
pub fn serve_avatar_with_initial_load(first_load_cmd: Json) -> Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut engine: Option<LoadedLongCat> = None;
    let mut session: Option<LongCatSession> = None;

    let handle = |cmd: Json, engine: &mut Option<LoadedLongCat>, session: &mut Option<LongCatSession>| -> Result<Json> {
        let op = cmd.get("op").and_then(Json::as_str).unwrap_or("").to_string();
        match op.as_str() {
            "load" => {
                let paths = LongCatModelPaths::from_json(&cmd).map_err(err)?;
                let device = cmd.get("device").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                let mix_alpha = cmd.get("mix_alpha").and_then(Json::as_f64).unwrap_or(LONGCAT_DEFAULT_MIX_ALPHA as f64) as f32;
                let mix_steps = cmd.get("mix_steps").and_then(Json::as_i64).unwrap_or(LONGCAT_DEFAULT_MIX_STEPS as i64).max(0) as usize;
                let low_vram = cmd.get("low_vram").and_then(Json::as_bool).unwrap_or(false);
                let default_steps = cmd
                    .get("steps")
                    .and_then(Json::as_i64)
                    .unwrap_or(LONGCAT_DEFAULT_STEPS as i64)
                    .clamp(1, 50) as usize;
                let mut report = |ev: Json| eprintln!("{}", ev.to_json());
                let eng = LoadedLongCat::load(paths, device, mix_alpha, mix_steps, low_vram, default_steps, &mut report)?;
                let vram_mb = eng.dit.approx_bytes / (1024 * 1024);
                let host_streamed_mb = (eng.gpu.streamed() + eng.gpu.filed()) / (1024 * 1024);
                let quant = eng.dit.quant_label.clone();
                let resident = eng.dit.resident_blocks;
                *session = None;
                *engine = Some(eng);
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("load")),
                    ("family", Json::str("longcat-avatar-1.6")),
                    ("quant", Json::str(&quant)),
                    ("resident_blocks", Json::Int(resident as i64)),
                    ("vram_mb", Json::Int(vram_mb as i64)),
                    ("host_streamed_mb", Json::Int(host_streamed_mb as i64)),
                    ("fps", Json::Int(LONGCAT_FPS as i64)),
                ]))
            }
            "start_session" => {
                let eng = engine.as_mut().ok_or_else(|| err("call op=load before start_session"))?;
                let portrait = cmd.get("portrait").or_else(|| cmd.get("image")).and_then(Json::as_str)
                    .filter(|s| !s.trim().is_empty()).ok_or_else(|| err("start_session requires portrait"))?;
                let prompt = cmd.get("prompt").and_then(Json::as_str).unwrap_or(LONGCAT_DEFAULT_PROMPT);
                let req_w = cmd.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                let req_h = cmd.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                let seed = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
                let steps = cmd.get("steps").and_then(Json::as_i64).unwrap_or(eng.default_steps as i64).clamp(1, 50) as usize;
                let use_distill = cmd.get("use_distill").and_then(Json::as_bool).unwrap_or(true);
                let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(90, |v| v.min(100) as u8);
                let t0 = Instant::now();
                let (sess, head_rgb) = eng.start_session(portrait, prompt, req_w, req_h, seed, steps, use_distill)?;
                let head_jpg = encode_jpeg_rgb8(&head_rgb, sess.w, sess.h, jpeg_q)?;
                let (w, h) = (sess.w, sess.h);
                *session = Some(sess);
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("start_session")),
                    ("family", Json::str("longcat-avatar-1.6")),
                    ("width", Json::Int(w as i64)),
                    ("height", Json::Int(h as i64)),
                    ("fps", Json::Int(LONGCAT_FPS as i64)),
                    ("head_jpeg", Json::str(crate::vidu_s3::b64_encode(&head_jpg))),
                    ("prefill_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                ]))
            }
            "step" => {
                let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                let t0 = Instant::now();
                let idle = cmd.get("idle").and_then(Json::as_bool).unwrap_or(false);
                let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(90, |v| v.min(100) as u8);
                let (mono, pcm_out) = if idle {
                    (vec![0.0f32; 24_000], vec![0u8; 96_000])
                } else if let Some(b64) = cmd.get("pcm_i16_b64").and_then(Json::as_str) {
                    let raw = crate::vidu_s3::b64_decode(b64).map_err(err)?;
                    let mut m = Vec::with_capacity(raw.len() / 4);
                    for c in raw.chunks_exact(4) {
                        let l = i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0;
                        let r = i16::from_le_bytes([c[2], c[3]]) as f32 / 32768.0;
                        m.push(0.5 * (l + r));
                    }
                    let mut p = raw;
                    p.resize(96_000, 0);
                    (m, p)
                } else {
                    (vec![0.0f32; 24_000], vec![0u8; 96_000])
                };
                let (frames_rgb, bb_ms, vae_ms) = eng.step_chunk(sess, &mono, if idle { Some(0) } else { None })?;
                let mut frames_j = Vec::with_capacity(frames_rgb.len());
                for fr in &frames_rgb {
                    let jpg = encode_jpeg_rgb8(fr, sess.w, sess.h, jpeg_q)?;
                    frames_j.push(Json::str(crate::vidu_s3::b64_encode(&jpg)));
                }
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("step")),
                    ("chunk_index", Json::Int((sess.chunk_index.saturating_sub(1)) as i64)),
                    ("width", Json::Int(sess.w as i64)),
                    ("height", Json::Int(sess.h as i64)),
                    ("fps", Json::Int(LONGCAT_FPS as i64)),
                    ("frames_jpeg", Json::Arr(frames_j)),
                    ("pcm_i16_48k_stereo_b64", Json::str(crate::vidu_s3::b64_encode(&pcm_out))),
                    ("backbone_ms", Json::Int(bb_ms as i64)),
                    ("refiner_ms", Json::Int(0)),
                    ("vae_ms", Json::Int(vae_ms as i64)),
                    ("total_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                ]))
            }
            "set_prompt" => {
                let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                let p = cmd.get("prompt").and_then(Json::as_str).unwrap_or(LONGCAT_DEFAULT_PROMPT);
                let (emb, tok) = eng.encode_prompt_cached(p)?;
                let cap_dev = eng.dit.project_caption(&emb, tok);
                sess.speaking_text_kv = eng.dit.precompute_text_kv(&cap_dev, tok)?;
                drop(cap_dev);
                if eng.dit.low_vram {
                    eng.gpu.release_cached();
                }
                Ok(Json::obj([("ok", Json::Bool(true)), ("op", Json::str("set_prompt"))]))
            }
            "reset_to_anchor" => {
                let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                sess.tail_cond_latents = sess.ref_latent.clone();
                sess.tail_cond_count = 1;
                sess.vae_state.reset();
                sess.prev_audio_tail_48k.clear();
                sess.chunk_index = 0;
                if let Some(s) = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0) {
                    sess.seed = s as u64;
                }
                Ok(Json::obj([("ok", Json::Bool(true)), ("op", Json::str("reset_to_anchor"))]))
            }
            "bake_idle_loop" => {
                let eng = engine.as_mut().ok_or_else(|| err("model not loaded"))?;
                let sess = session.as_mut().ok_or_else(|| err("no active session"))?;
                let loop_idx = cmd.get("loop_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                let chunks = cmd.get("chunks").and_then(Json::as_i64).unwrap_or(4).clamp(2, 8) as usize;
                let blend_tail = cmd.get("blend_tail_frames").and_then(Json::as_i64).unwrap_or(12).clamp(2, 24) as usize;
                let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(90, |v| v.min(100) as u8);
                let t0 = Instant::now();
                let orig_seed = sess.seed;
                sess.seed = orig_seed.wrapping_add((loop_idx as u64) * 131 + 17);
                sess.tail_cond_latents = sess.ref_latent.clone();
                sess.tail_cond_count = 1;
                sess.vae_state.reset();
                sess.prev_audio_tail_48k.clear();
                sess.chunk_index = 0;
                let mut frames_rgb = Vec::with_capacity(chunks * 12);
                for _ in 0..chunks {
                    let (fr, _, _) = eng.step_chunk(sess, &vec![0.0f32; 24_000], Some(loop_idx))?;
                    frames_rgb.extend(fr);
                }
                pack::blend_seamless_loop_tail(&mut frames_rgb, &sess.head_rgb, blend_tail);
                sess.seed = orig_seed;
                sess.tail_cond_latents = sess.ref_latent.clone();
                sess.tail_cond_count = 1;
                sess.vae_state.reset();
                sess.prev_audio_tail_48k.clear();
                sess.chunk_index = 0;
                let mut frames_j = Vec::with_capacity(frames_rgb.len());
                for fr in &frames_rgb {
                    let jpg = encode_jpeg_rgb8(fr, sess.w, sess.h, jpeg_q)?;
                    frames_j.push(Json::str(crate::vidu_s3::b64_encode(&jpg)));
                }
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("bake_idle_loop")),
                    ("width", Json::Int(sess.w as i64)),
                    ("height", Json::Int(sess.h as i64)),
                    ("fps", Json::Int(LONGCAT_FPS as i64)),
                    ("chunks", Json::Int(chunks as i64)),
                    ("frames_jpeg", Json::Arr(frames_j)),
                    ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                ]))
            }
            "bake_pack" => {
                let eng = engine.as_mut().ok_or_else(|| err("call op=load before bake_pack"))?;
                let portrait = cmd.get("portrait").or_else(|| cmd.get("image")).and_then(Json::as_str)
                    .filter(|s| !s.trim().is_empty()).ok_or_else(|| err("bake_pack requires portrait"))?;
                let out_dir = cmd.get("out_dir").and_then(Json::as_str).map(PathBuf::from)
                    .ok_or_else(|| err("bake_pack requires out_dir"))?;
                let pack_format = cmd.get("pack_format").and_then(Json::as_str).unwrap_or("v4");
                // Distilled CFG=1.0 LongCat has no negative prompt, so use a clean prop-free
                // pose-steady conversational speaking prompt so every full-frame speaking render
                // stays rock-solid anchored to its sway pose with natural cheeks, jaw, and lips.
                let _base_prompt = cmd.get("prompt").and_then(Json::as_str).unwrap_or(LONGCAT_DEFAULT_PROMPT);
                let prompt = "Clean studio portrait photography of the exact person keeping their head, eyes, and posture steady in this exact position while talking calmly and naturally with clear, realistic lip, jaw, and cheek movements. Eyes stay open and steady. Plain solid neutral background, clean unadorned frame, no text, no captions, no subtitles, no logos, no watermarks.".to_string();
                let req_w = cmd.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                let req_h = cmd.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
                let seed = cmd.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
                let default_bake_steps = if pack_format == "v4" { eng.default_steps.max(6) } else { eng.default_steps };
                let steps = cmd.get("steps").and_then(Json::as_i64).unwrap_or(default_bake_steps as i64).clamp(1, 50) as usize;
                let jpeg_q = cmd.get("jpeg_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(88, |v| v.min(100) as u8);
                let webp_q = cmd.get("webp_quality").and_then(Json::as_i64).filter(|&v| v > 0).map_or(86, |v| v.clamp(60, 96) as u8);
                let default_idle = if pack_format == "v4" { 4i64 } else { 6i64 };
                let default_lc = if pack_format == "v4" { 2i64 } else { 4i64 };
                let idle_loop_count = cmd.get("idle_loops").and_then(Json::as_i64).unwrap_or(default_idle).clamp(1, 6) as usize;
                let loop_chunks = cmd.get("loop_chunks").and_then(Json::as_i64).unwrap_or(default_lc).clamp(2, 6) as usize;
                let pose_count_req = cmd.get("poses").and_then(Json::as_i64).unwrap_or(pack::DEFAULT_SWAY_POSES as i64).clamp(1, idle_loop_count as i64) as usize;
                let speak_bursts = cmd.get("speak_bursts").and_then(Json::as_i64).unwrap_or(5).clamp(2, 6) as usize;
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
                let t0 = Instant::now();

                let (mut sess, head_rgb) = eng.start_session(effective_portrait, &prompt, req_w, req_h, seed, steps, true)?;
                let (ow, oh) = (sess.w, sess.h);
                let head_alpha: Option<Vec<u8>> = matte_prepared
                    .as_ref()
                    .map(|(_, a, aw, ah)| pack::resize_alpha_matte_cover(a, *aw, *ah, ow, oh));
                let uniform_bg = if used_birefnet { Some(pack::NEUTRAL_MATTE_BG) } else { None };
                std::fs::create_dir_all(&out_dir)?;
                let head_jpeg = encode_jpeg_rgb8(&head_rgb, ow, oh, jpeg_q.max(90))?;
                std::fs::write(out_dir.join("thumbnail.jpg"), &head_jpeg)?;

                let head_sharp = pack::face_sharpness(&head_rgb, ow, oh);
                let min_idle_sharp = if head_sharp > 5.0 { head_sharp * 0.72 } else { 0.0 };
                let mut idle_loops_rgb = Vec::with_capacity(idle_loop_count);
                for li in 0..idle_loop_count {
                    let mut chosen_lp = Vec::new();
                    for attempt in 0..2u64 {
                        sess.seed = seed.wrapping_add((li as u64) * 131 + 17 + attempt * 997);
                        sess.tail_cond_latents = sess.ref_latent.clone();
                        sess.tail_cond_count = 1;
                        sess.vae_state.reset();
                        sess.prev_audio_tail_48k.clear();
                        sess.chunk_index = 0;
                        let mut lp = Vec::with_capacity(loop_chunks * 12);
                        for _ in 0..loop_chunks {
                            let (fr, _, _) = eng.step_chunk(&mut sess, &vec![0.0f32; 24_000], Some(li))?;
                            lp.extend(fr);
                        }
                        let has_art = lp.iter().any(|f| pack::has_border_text_or_logo_artifact(f, &head_rgb, ow, oh));
                        let has_blur = min_idle_sharp > 0.0
                            && lp.iter().any(|f| pack::face_sharpness(f, ow, oh) < min_idle_sharp);
                        chosen_lp = lp;
                        if !has_art && !has_blur {
                            break;
                        }
                    }
                    for fr in &mut chosen_lp {
                        pack::clean_border_artifacts_to_head(fr, &head_rgb, ow, oh);
                    }
                    pack::repair_blurred_loop_frames(&mut chosen_lp, &head_rgb, ow, oh);
                    let blend_n = 12.min(chosen_lp.len() / 2);
                    pack::blend_seamless_loop_tail(&mut chosen_lp, &head_rgb, blend_n);
                    idle_loops_rgb.push(chosen_lp);
                }

                // Decode optional TTS.computer calibration PCM once.
                let tts_mono_all: Option<Vec<f32>> = cmd
                    .get("calibration_pcm_b64")
                    .or_else(|| cmd.get("calibration_pcm_i16_b64"))
                    .and_then(Json::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|cal_b64| -> Result<Vec<f32>> {
                        let raw = crate::vidu_s3::b64_decode(cal_b64).map_err(err)?;
                        let mut mono_all = Vec::with_capacity(raw.len() / 4);
                        for c in raw.chunks_exact(4) {
                            let l = i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0;
                            let r = i16::from_le_bytes([c[2], c[3]]) as f32 / 32768.0;
                            mono_all.push(0.5 * (l + r));
                        }
                        Ok(mono_all)
                    })
                    .transpose()?;
                let gt_visemes: Option<Vec<u8>> = cmd
                    .get("calibration_gt_visemes")
                    .and_then(Json::as_array)
                    .map(|arr| {
                        arr.iter()
                            .map(|v| v.as_i64().unwrap_or(0).clamp(0, 11) as u8)
                            .collect()
                    })
                    .filter(|v: &Vec<u8>| !v.is_empty());
                let used_tts = tts_mono_all.is_some();

                if pack_format != "v3" {
                    // === OAIYAVP4: Full-Frame Pose-Graph Pack (ZERO cut-and-paste, compact WebP!) ===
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
                    // Preview columns: [sil, PP(0), FF(1), SS(4), IY(6), EH(7), AA(8), OH(9), OO(10)]
                    const PREVIEW_SLOTS: [usize; 8] = [0, 1, 4, 6, 7, 8, 9, 10];

                    for (pi, &(anchor_lp, anchor_fr)) in pose_anchors.iter().enumerate() {
                        let pose_rgb = idle_loops_rgb[anchor_lp][anchor_fr].clone();
                        if pi > 0 {
                            eng.reanchor_pose_rgb(&mut sess, &pose_rgb)?;
                        }
                        let mut pose_speak_frames = Vec::new();
                        let mut pose_speak_feats = Vec::new();
                        if let Some(ref mono_all) = tts_mono_all {
                            let n_chunks = (mono_all.len() / 24_000).clamp(1, 10);
                            for ci in 0..n_chunks {
                                if ci % 3 == 0 {
                                    sess.seed = seed.wrapping_add(2000 + (pi as u64) * 311 + (ci as u64) * 37);
                                    sess.tail_cond_latents = sess.ref_latent.clone();
                                    sess.tail_cond_count = 1;
                                    sess.vae_state.reset();
                                    sess.prev_audio_tail_48k.clear();
                                    sess.chunk_index = 0;
                                }
                                let cur = &mono_all[ci * 24_000..(ci + 1) * 24_000];
                                let (fr, _, _) = eng.step_chunk(&mut sess, cur, None)?;
                                for f_idx in 0..fr.len() {
                                    let a0 = f_idx * 2_000;
                                    let a1 = (a0 + 2_000).min(cur.len());
                                    pose_speak_feats.push(pack::analyze_audio_frame_48k(&cur[a0..a1]));
                                }
                                pose_speak_frames.extend(fr);
                            }
                        } else {
                            let bursts = pack::synthesize_calibration_speech_48k(3);
                            for (bi, (bl, _)) in bursts.iter().enumerate() {
                                sess.seed = seed.wrapping_add(2000 + (pi as u64) * 311 + (bi as u64) * 53);
                                sess.tail_cond_latents = sess.ref_latent.clone();
                                sess.tail_cond_count = 1;
                                sess.vae_state.reset();
                                sess.prev_audio_tail_48k.clear();
                                sess.chunk_index = 0;
                                for ci in 0..2 {
                                    let cur = &bl[ci * 24_000..(ci + 1) * 24_000];
                                    let (fr, _, _) = eng.step_chunk(&mut sess, cur, None)?;
                                    for f_idx in 0..fr.len() {
                                        let a0 = f_idx * 2_000;
                                        let a1 = (a0 + 2_000).min(cur.len());
                                        pose_speak_feats.push(pack::analyze_audio_frame_48k(&cur[a0..a1]));
                                    }
                                    pose_speak_frames.extend(fr);
                                }
                            }
                        }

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
                    if let Ok(jpg) = encode_jpeg_rgb8(&grid_rgb, gw, gh, 90) {
                        let _ = std::fs::write(out_dir.join("visemes_preview.jpg"), jpg);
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
                        LONGCAT_FPS,
                        codec,
                        &pose_anchors,
                        &idle_loop_indices,
                        &pose_speaking_indices,
                        pack::VISEME_COUNT,
                        pack::GIF_FRAMES_PER_VISEME,
                        &pool_blobs,
                    )?;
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
                        ("fps", Json::Int(LONGCAT_FPS as i64)),
                        ("idle_loops", Json::Int(idle_loops_rgb.len() as i64)),
                        ("loop_frames", Json::Int(loop_frames_n as i64)),
                        ("pose_count", Json::Int(pose_anchors.len() as i64)),
                        ("frame_matching", Json::str(crate::frame_matching::method(matched_poses, pose_anchors.len()))),
                        ("pool_frame_count", Json::Int(pool_blobs.len() as i64)),
                        ("viseme_count", Json::Int(pack::VISEME_COUNT as i64)),
                        ("variants_per_viseme", Json::Int(pack::GIF_FRAMES_PER_VISEME as i64)),
                        ("speaking_frames", Json::Int(loop_frames_n as i64)),
                        ("speaking_loop_count", Json::Int(pose_anchors.len() as i64)),
                        ("size_bytes", Json::Int(size_bytes as i64)),
                        ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                        ("used_tts_calibration", Json::Bool(used_tts)),
                        ("head_jpeg", Json::str(crate::vidu_s3::b64_encode(&head_jpeg))),
                    ]));
                }

                // Legacy OAIYAVP3 fallback when `pack_format == "v3"` is explicitly requested.
                let mut speak_frames = Vec::new();
                let mut speak_feats = Vec::new();
                if let Some(ref mono_all) = tts_mono_all {
                    let n_chunks = (mono_all.len() / 24_000).clamp(1, 14);
                    for ci in 0..n_chunks {
                        if ci % 3 == 0 {
                            sess.seed = seed.wrapping_add(1000 + (ci as u64) * 37);
                            sess.tail_cond_latents = sess.ref_latent.clone();
                            sess.tail_cond_count = 1;
                            sess.vae_state.reset();
                            sess.prev_audio_tail_48k.clear();
                            sess.chunk_index = 0;
                        }
                        let cur = &mono_all[ci * 24_000..(ci + 1) * 24_000];
                        let (fr, _, _) = eng.step_chunk(&mut sess, cur, None)?;
                        for f_idx in 0..fr.len() {
                            let a0 = f_idx * 2_000;
                            let a1 = (a0 + 2_000).min(cur.len());
                            speak_feats.push(pack::analyze_audio_frame_48k(&cur[a0..a1]));
                        }
                        speak_frames.extend(fr);
                    }
                } else {
                    let bursts = pack::synthesize_calibration_speech_48k(speak_bursts);
                    for (bi, (bl, _)) in bursts.iter().enumerate() {
                        sess.seed = seed.wrapping_add(1000 + (bi as u64) * 53);
                        sess.tail_cond_latents = sess.ref_latent.clone();
                        sess.tail_cond_count = 1;
                        sess.vae_state.reset();
                        sess.prev_audio_tail_48k.clear();
                        sess.chunk_index = 0;
                        for ci in 0..2 {
                            let cur = &bl[ci * 24_000..(ci + 1) * 24_000];
                            let (fr, _, _) = eng.step_chunk(&mut sess, cur, None)?;
                            for f_idx in 0..fr.len() {
                                let a0 = f_idx * 2_000;
                                let a1 = (a0 + 2_000).min(cur.len());
                                speak_feats.push(pack::analyze_audio_frame_48k(&cur[a0..a1]));
                            }
                            speak_frames.extend(fr);
                        }
                    }
                }

                let mouth_box = pack::detect_mouth_box(&head_rgb, &speak_frames, &speak_feats, ow, oh);
                let variants = pack::select_viseme_variants(&head_rgb, &speak_frames, &speak_feats, ow, oh, mouth_box);
                let loop_frames_n = idle_loops_rgb[0].len();
                let speaking_loop_count = idle_loops_rgb.len().min(3);
                let mut base_refs: Vec<&[u8]> = Vec::with_capacity(speaking_loop_count * loop_frames_n);
                for lp in idle_loops_rgb.iter().take(speaking_loop_count) {
                    for fr in lp {
                        base_refs.push(fr.as_slice());
                    }
                }
                let flat_exemplars: Vec<usize> = variants.iter().flat_map(|t| t.iter().copied()).collect();
                let n_tracks = flat_exemplars.len();
                let n_workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(n_tracks).max(1);
                let speaking_visemes_jpeg: Vec<Vec<Vec<u8>>> = std::thread::scope(|sc| -> Result<Vec<Vec<Vec<u8>>>> {
                    let base_sl = &base_refs;
                    let speak_sl = &speak_frames;
                    let ex_sl = &flat_exemplars;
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
                            for &ex_idx in &ex_sl[lo..hi] {
                                let vis_rgb = &speak_sl[ex_idx];
                                let mut track = Vec::with_capacity(base_sl.len());
                                for &base_rgb in base_sl {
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
                        tracks.extend(h.join().map_err(|_| err("LongCat viseme composite thread panicked"))??);
                    }
                    Ok(tracks)
                })?;

                // Render ALL 34 baked mouth positions (`sil` + 11 visemes × 3 motion states: Approach, Peak, Release)
                // into `visemes_preview.jpg` so every baked position is directly inspectable!
                let mut panels = Vec::with_capacity(1 + variants.len() * pack::VARIANTS_PER_VISEME);
                panels.push(idle_loops_rgb[0][0].clone());
                for triple in &variants {
                    for &ex_idx in triple {
                        panels.push(pack::composite_viseme_onto_base(&idle_loops_rgb[0][0], &speak_frames[ex_idx], ow, oh, mouth_box));
                    }
                }
                let (grid_rgb, gw, gh) = pack::build_viseme_contact_grid(&panels, ow, oh);
                if let Ok(jpg) = encode_jpeg_rgb8(&grid_rgb, gw, gh, 88) {
                    let _ = std::fs::write(out_dir.join("visemes_preview.jpg"), jpg);
                }
                let idle_loops_jpeg: Vec<Vec<Vec<u8>>> = std::thread::scope(|sc| -> Result<Vec<Vec<Vec<u8>>>> {
                    let mut handles = Vec::with_capacity(idle_loops_rgb.len());
                    for lp in &idle_loops_rgb {
                        handles.push(sc.spawn(move || -> Result<Vec<Vec<u8>>> {
                            let mut lj = Vec::with_capacity(lp.len());
                            for fr in lp {
                                lj.push(encode_jpeg_rgb8(fr, ow, oh, jpeg_q)?);
                            }
                            Ok(lj)
                        }));
                    }
                    let mut out = Vec::with_capacity(idle_loops_rgb.len());
                    for h in handles {
                        out.push(h.join().map_err(|_| err("LongCat idle jpeg thread panicked"))??);
                    }
                    Ok(out)
                })?;
                let size_bytes = pack::write_pack_binary_v3(
                    &out_dir.join("frames.bin"),
                    ow,
                    oh,
                    LONGCAT_FPS,
                    &idle_loops_jpeg,
                    &speaking_visemes_jpeg,
                    pack::VISEME_COUNT,
                    pack::VARIANTS_PER_VISEME,
                    speaking_loop_count,
                )?;
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("op", Json::str("bake_pack")),
                    ("width", Json::Int(ow as i64)),
                    ("height", Json::Int(oh as i64)),
                    ("fps", Json::Int(LONGCAT_FPS as i64)),
                    ("idle_loops", Json::Int(idle_loops_jpeg.len() as i64)),
                    ("loop_frames", Json::Int(loop_frames_n as i64)),
                    ("viseme_count", Json::Int(pack::VISEME_COUNT as i64)),
                    ("variants_per_viseme", Json::Int(pack::VARIANTS_PER_VISEME as i64)),
                    ("speaking_frames", Json::Int(base_refs.len() as i64)),
                    ("speaking_loop_count", Json::Int(speaking_loop_count as i64)),
                    ("size_bytes", Json::Int(size_bytes as i64)),
                    ("bake_ms", Json::Int(t0.elapsed().as_millis() as i64)),
                    ("used_tts_calibration", Json::Bool(used_tts)),
                    ("head_jpeg", Json::str(crate::vidu_s3::b64_encode(&head_jpeg))),
                ]))
            }
            "interrupt" | "set_references" => Ok(Json::obj([("ok", Json::Bool(true)), ("op", Json::str(&op))])),
            "end_session" => {
                *session = None;
                if let Some(ref eng) = *engine {
                    eng.gpu.release_cached();
                }
                Ok(Json::obj([("ok", Json::Bool(true)), ("op", Json::str("end_session"))]))
            }
            "shutdown" => Ok(Json::obj([("ok", Json::Bool(true)), ("op", Json::str("shutdown"))])),
            other => Err(err(format!("unknown avatar worker op: {other:?}"))),
        }
    };

    let first_reply = match handle(first_load_cmd, &mut engine, &mut session) {
        Ok(j) => j,
        Err(e) => Json::obj([("ok", Json::Bool(false)), ("op", Json::str("load")), ("error", Json::str(e.to_string()))]),
    };
    writeln!(out, "{}", first_reply.to_json())?;
    out.flush()?;

    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cmd = match Json::parse(trimmed.as_bytes()) {
            Ok(j) => j,
            Err(e) => {
                writeln!(out, "{}", Json::obj([("ok", Json::Bool(false)), ("error", Json::str(e.to_string()))]).to_json())?;
                out.flush()?;
                continue;
            }
        };
        let is_shutdown = cmd.get("op").and_then(Json::as_str) == Some("shutdown");
        let reply = match handle(cmd, &mut engine, &mut session) {
            Ok(j) => j,
            Err(e) => Json::obj([("ok", Json::Bool(false)), ("error", Json::str(e.to_string()))]),
        };
        writeln!(out, "{}", reply.to_json())?;
        out.flush()?;
        if is_shutdown {
            break;
        }
    }
    Ok(())
}

/// Offline LongCat-Video-Avatar clip generation (`kind=avatar, family=longcat-avatar-1.6`).
#[cfg(feature = "webgpu")]
pub fn generate_clip_from_json(j: &Json, mut report: impl FnMut(Json)) -> Result<Json> {
    let paths = LongCatModelPaths::from_json(j).map_err(err)?;
    let device = j.get("device").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
    let out_dir = PathBuf::from(j.get("output_dir").and_then(Json::as_str).unwrap_or("outputs"));
    let portrait = j.get("portrait").or_else(|| j.get("image")).and_then(Json::as_str)
        .ok_or_else(|| err("portrait is required"))?;
    let prompt = j.get("prompt").and_then(Json::as_str).unwrap_or(LONGCAT_DEFAULT_PROMPT);
    let req_w = j.get("width").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
    let req_h = j.get("height").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
    let duration = j.get("duration").or_else(|| j.get("seconds")).and_then(Json::as_f64).unwrap_or(3.0).clamp(0.5, 120.0);
    let seed = j.get("seed").and_then(Json::as_i64).filter(|&v| v >= 0).map_or(42, |v| v as u64);
    let steps = j.get("steps").and_then(Json::as_i64).unwrap_or(LONGCAT_DEFAULT_STEPS as i64).clamp(1, 50) as usize;
    let mix_alpha = j.get("mix_alpha").and_then(Json::as_f64).unwrap_or(LONGCAT_DEFAULT_MIX_ALPHA as f64) as f32;
    let mix_steps = j.get("mix_steps").and_then(Json::as_i64).unwrap_or(LONGCAT_DEFAULT_MIX_STEPS as i64).max(0) as usize;
    let low_vram = j.get("low_vram").and_then(Json::as_bool).unwrap_or(false);

    std::fs::create_dir_all(&out_dir)?;
    let mut eng = LoadedLongCat::load(paths.clone(), device, mix_alpha, mix_steps, low_vram, steps, &mut report)?;
    let (mut sess, _) = eng.start_session(portrait, prompt, req_w, req_h, seed, steps, true)?;
    crate::clip::Clip {
        output: &out_dir,
        prefix: "longcat-avatar",
        seed,
        ffmpeg: &paths.ffmpeg,
        audio: j.get("audio").and_then(Json::as_str).filter(|s| !s.trim().is_empty()),
        duration,
        width: sess.w,
        height: sess.h,
        fps: LONGCAT_FPS,
    }.encode(|ci, n_chunks, left, right, _| {
        let mono: Vec<f32> = left.iter().zip(right).map(|(l, r)| 0.5 * (l + r)).collect();
        let (frames, _, _) = eng.step_chunk(&mut sess, &mono, None)?;
        report(Json::obj([
            ("stage", Json::str("generating")),
            ("chunk", Json::Int((ci + 1) as i64)),
            ("chunks", Json::Int(n_chunks as i64)),
        ]));
        Ok(frames)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_dimensions_aligns_to_16_and_detects_longcat_family() {
        assert_eq!(snap_dimensions(Some(480), Some(288)), (480, 288));
        assert_eq!(snap_dimensions(Some(500), Some(300)), (496, 288));
        assert_eq!(snap_dimensions(Some(384), Some(224)), (384, 224));
        assert_eq!(snap_dimensions(Some(320), Some(192)), (320, 192));
        assert_eq!(snap_dimensions(None, None), (LONGCAT_DEFAULT_WIDTH, LONGCAT_DEFAULT_HEIGHT));

        let j1 = Json::obj([("family", Json::str("longcat-avatar-1.6"))]);
        assert!(is_longcat_request(&j1));
        let j2 = Json::obj([("model", Json::str("longcat-video-avatar-q4_k_m"))]);
        assert!(is_longcat_request(&j2));
        let j3 = Json::obj([("backbone", Json::str("E:\\models\\LongCat-Video-Avatar-Q4_K_M\\LongCat-Avatar-15_comfy-Q4_K_M.gguf"))]);
        assert!(is_longcat_request(&j3));
        let j4 = Json::obj([("family", Json::str("vidu-s3"))]);
        assert!(!is_longcat_request(&j4));
        let explicit = Json::obj([
            ("family", Json::str("vidu-s3")),
            ("base", Json::str("models/longcat-avatar/shared/vidu")),
        ]);
        assert!(!is_longcat_request(&explicit));
    }

    #[test]
    fn sample_gaussian_is_deterministic_and_finite() {
        let a = sample_gaussian(64, 42);
        let b = sample_gaussian(64, 42);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
    }
}
