//! End-to-end WebGPU orchestration for Ming-Image (`inclusionAI/Ming-Image-0.2-Design`).

pub mod mllm;
pub mod transformer;
pub mod vae;
pub mod vision;

use crate::ming_image::{process_ratio, resolve_t2i_bucket, schedule, Profile, Request};
use candle_core::{bail, Result};
use image::{DynamicImage, RgbaImage};
use mllm::{ConditionEmbeds, KeptConnector};
use oaiy_engine::json::Json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, UNIX_EPOCH};
use transformer::{patchify_hwc, unpatchify_hwc, WgpuMingTransformer};
use vae::WgpuMingVae;

const PROMPTS_KEPT: usize = 16;
const MAX_REF_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_REF_SIDE: u32 = 16_384;
const MAX_REF_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
static BATCH_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, PartialEq, Eq)]
struct PromptCacheKey {
    base_key: String,
    refs: Vec<(PathBuf, u64, u128)>,
    prompt: String,
}

fn load_bounded_image(path: &Path) -> Result<DynamicImage> {
    let meta = std::fs::metadata(path).map_err(|e| err(format!("failed to stat {}: {e}", path.display())))?;
    if !meta.is_file() || meta.len() > MAX_REF_FILE_BYTES {
        bail!("Ming-Image reference must be a regular image file of at most 64 MiB: {}", path.display());
    }
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| err(format!("failed to open {}: {e}", path.display())))?
        .with_guessed_format()
        .map_err(|e| err(format!("failed to sniff format of {}: {e}", path.display())))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_REF_SIDE);
    limits.max_image_height = Some(MAX_REF_SIDE);
    limits.max_alloc = Some(MAX_REF_ALLOC_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| err(format!("failed to decode {}: {e}", path.display())))?;
    let orientation = image::ImageDecoder::orientation(&mut decoder).ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| err(format!("failed to decode {}: {e}", path.display())))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    if img.width() == 0 || img.height() == 0 {
        bail!("Ming-Image reference has zero dimension: {}", path.display());
    }
    Ok(img)
}

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Ming-Image: {e}"))
}

/// Restores `pieces_in_flight_at_most(0)` on drop so an error during sampling never leaves the
/// shared `WgpuBackend` feed throttled for later stages.
struct PiecesInFlightGuard<'a>(&'a ggml_rs_wgpu::WgpuBackend);

impl<'a> PiecesInFlightGuard<'a> {
    fn new(gpu: &'a ggml_rs_wgpu::WgpuBackend, limit: usize) -> Self {
        gpu.pieces_in_flight_at_most(limit);
        Self(gpu)
    }
}

impl Drop for PiecesInFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.pieces_in_flight_at_most(0);
    }
}

/// Models and prompt embeddings retained between `oaiy-media --serve` jobs.
#[derive(Default)]
pub struct Kept {
    transformer: Option<(String, WgpuMingTransformer)>,
    vae_dec: Option<(String, WgpuMingVae)>,
    connector: Option<(String, KeptConnector)>,
    prompts: Vec<(PromptCacheKey, ConditionEmbeds)>,
}

impl Kept {
    pub fn holds(&self) -> Vec<&str> {
        [
            self.transformer.as_ref().map(|_| "transformer"),
            self.vae_dec.as_ref().map(|_| "decoder"),
            self.connector.as_ref().map(|_| "connector"),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Center-crop an RGBA image to the largest area matching `target_ratio = width / height`,
/// matching `processing_bailingmm2.py::crop_to_aspect_max`.
fn crop_to_aspect(img: &RgbaImage, target_ratio: f64) -> RgbaImage {
    if img.width() == 0 || img.height() == 0 || !target_ratio.is_finite() || target_ratio <= 0.0 {
        return img.clone();
    }
    let (w, h) = (img.width() as f64, img.height() as f64);
    let orig = w / h;
    let (nw, nh) = if orig >= target_ratio {
        (((target_ratio * h).floor() as u32).clamp(1, img.width()), img.height())
    } else {
        (img.width(), ((w / target_ratio).floor() as u32).clamp(1, img.height()))
    };
    let x0 = (img.width() - nw) / 2;
    let y0 = (img.height() - nh) / 2;
    image::imageops::crop_imm(img, x0, y0, nw, nh).to_image()
}

pub fn generate_kept_with(
    r: &Request,
    mut kept: Option<&mut Kept>,
    noise: impl Fn(u64, usize) -> Vec<f32>,
    mut event: impl FnMut(Json),
) -> Result<Json> {
    if r.prompts.is_empty() || r.count == 0 {
        bail!("Ming-Image requires at least one prompt and n >= 1");
    }
    let profile = Profile::load(&r.base).map_err(err)?;
    let clock = Instant::now();
    let base_key = format!("{:?}|{}", r.base, r.device);
    let tr_path = r.transformer.clone().unwrap_or_else(|| r.base.join("transformer"));
    let tr_key = format!("{base_key}|{:?}", tr_path);

    // Load optional reference images upfront with size/allocation limits.
    let ref_images: Vec<DynamicImage> = r
        .images
        .iter()
        .map(|p| load_bounded_image(p))
        .collect::<Result<Vec<_>>>()?;
    let ref_sig: Vec<(PathBuf, u64, u128)> = r
        .images
        .iter()
        .map(|p| {
            let meta = std::fs::metadata(p).ok();
            let len = meta.as_ref().map_or(0, |m| m.len());
            let mtime = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (p.clone(), len, mtime)
        })
        .collect();

    // Resolve internal diffusion bucket `(bucket_h, bucket_w)`, final `(out_h, out_w)`, and
    // aspect-matched first reference RGBA (so explicit aspect edits crop cleanly instead of stretching).
    let ([bucket_h, bucket_w], [out_h, out_w], ref0_cropped) = if ref_images.is_empty() {
        let (w, h) = (r.width.unwrap_or(1024), r.height.unwrap_or(1024));
        let (bucket, out_hw) = resolve_t2i_bucket(w, h);
        (bucket, out_hw, None)
    } else {
        let first_rgba = ref_images[0].to_rgba8();
        let cropped = match (r.width, r.height) {
            (Some(w), Some(h)) => crop_to_aspect(&first_rgba, w as f64 / h.max(1) as f64),
            _ => first_rgba,
        };
        let highres = match (r.width, r.height) {
            (Some(w), Some(h)) => {
                let geom = ((w as f64) * (h as f64)).sqrt().round() as usize;
                if geom.abs_diff(2048) < geom.abs_diff(1024) { 2048 } else { 1024 }
            }
            _ => 1024,
        };
        let (closest, _) = process_ratio(cropped.height() as usize, cropped.width() as usize, highres);
        // Keep auto-sized edit outputs bounded to the chosen bucket (prevents extreme-aspect OOM).
        let final_hw = match (r.width, r.height) {
            (Some(w), Some(h)) => [h, w],
            _ => closest,
        };
        let bucket_cropped = crop_to_aspect(&cropped, closest[1] as f64 / closest[0].max(1) as f64);
        (closest, final_hw, Some(bucket_cropped))
    };
    if bucket_h % 16 != 0 || bucket_w % 16 != 0 {
        bail!("Ming-Image bucket {bucket_w}x{bucket_h} is not divisible by 16");
    }

    // Reuse kept GPU backend if present (never mix DeviceVecs across separate adapters/devices).
    let reused_gpu = kept
        .as_ref()
        .and_then(|k| k.transformer.as_ref().filter(|(key, _)| *key == tr_key).map(|(_, m)| m.backend().clone()));
    let gpu = match reused_gpu {
        Some(g) => g,
        None => {
            if let Some(k) = kept.as_mut() {
                k.transformer = None;
                k.vae_dec = None;
                k.connector = None;
            }
            ggml_rs_wgpu::WgpuBackend::nth(r.device, None).map_err(err)?
        }
    };

    // Drop stale connector if base folder/device changed.
    if let Some(k) = kept.as_mut() {
        if k.connector.as_ref().is_some_and(|(key, _)| *key != base_key) {
            k.connector = None;
        }
    }

    // 1. Prompt conditioning (MLLM + MLP + bidirectional Qwen2 connector), cached per (base, refs+mtime, prompt).
    let text_clock = Instant::now();
    let cache_key = |p: &str| PromptCacheKey {
        base_key: base_key.clone(),
        refs: ref_sig.clone(),
        prompt: p.to_owned(),
    };
    let mut embeds: Vec<Option<ConditionEmbeds>> = r
        .prompts
        .iter()
        .map(|p| {
            let ck = cache_key(p);
            kept.as_ref()
                .and_then(|k| k.prompts.iter().find(|(pk, _)| *pk == ck))
                .map(|(_, e)| e.clone())
        })
        .collect();
    let mut missing: Vec<&str> = Vec::new();
    for (p, slot) in r.prompts.iter().zip(&embeds) {
        if slot.is_none() && !missing.contains(&p.as_str()) {
            missing.push(p.as_str());
        }
    }
    if !missing.is_empty() {
        event(Json::obj([
            ("stage", Json::str("encoding_text")),
            ("architecture", Json::str("ming-image")),
        ]));
        let mut conn_slot: Option<KeptConnector> = kept
            .as_mut()
            .and_then(|k| k.connector.take())
            .filter(|(key, _)| *key == base_key)
            .map(|(_, c)| c);
        // Reserve room for the transformer (if not already resident) plus scratch/VAE headroom (~7 GiB)
        // before deciding whether to keep the ~6.2 GiB bidirectional connector warm in VRAM.
        let tr_already_held = kept.as_ref().is_some_and(|k| k.transformer.as_ref().is_some_and(|(key, _)| *key == tr_key));
        let est_tr_bytes = if tr_already_held {
            0
        } else if tr_path.is_file() {
            std::fs::metadata(&tr_path).map_or(12 << 30, |m| m.len().saturating_add(512 << 20))
        } else {
            13 << 30
        };
        let conn_reserve = est_tr_bytes.saturating_add(7 << 30);
        let encoded = mllm::encode_prompts_kept(
            &r.base,
            &profile,
            &gpu,
            &missing,
            &ref_images,
            kept.is_some().then_some(&mut conn_slot),
            conn_reserve,
            |sub, done, of| {
                event(Json::obj([
                    ("stage", Json::str("encoding_text")),
                    ("component", Json::str(sub)),
                    ("layer", Json::Int(done as i64)),
                    ("layers", Json::Int(of as i64)),
                ]));
            },
        )?;
        if let (Some(k), Some(c)) = (kept.as_mut(), conn_slot) {
            k.connector = Some((base_key.clone(), c));
        }
        for (&prompt, ce) in missing.iter().zip(encoded) {
            for (slot, rp) in embeds.iter_mut().zip(&r.prompts) {
                if slot.is_none() && rp == prompt {
                    *slot = Some(ce.clone());
                }
            }
            if let Some(k) = kept.as_mut() {
                let ck = cache_key(prompt);
                k.prompts.retain(|(pk, _)| *pk != ck);
                k.prompts.push((ck, ce));
                if k.prompts.len() > PROMPTS_KEPT {
                    k.prompts.remove(0);
                }
            }
        }
    }
    let embeds: Vec<ConditionEmbeds> = embeds
        .into_iter()
        .map(|o| o.ok_or_else(|| err("prompt conditioning missing")))
        .collect::<Result<Vec<_>>>()?;
    for (pi, ce) in embeds.iter().enumerate() {
        if let Some((v, _)) = &ce.cap_feats {
            if v.iter().any(|x| !x.is_finite()) {
                bail!("Ming-Image connector produced non-finite cap_feats for prompt {}", pi + 1);
            }
        }
        if let Some((v, _)) = &ce.cap_feats_2 {
            if v.iter().any(|x| !x.is_finite()) {
                bail!("Ming-Image MLLM produced non-finite cap_feats_2 for prompt {}", pi + 1);
            }
        }
    }
    let text_seconds = text_clock.elapsed().as_secs_f64();

    // 2. Optional VAE reference encoding (uses first reference image per `bailingmm_utils.py:247`).
    let (lat_h, lat_w) = (bucket_h / 8, bucket_w / 8);
    let (ht, wt) = (lat_h / 2, lat_w / 2);
    let z_dim = profile.vae_z_dim;
    let ref_patches: Option<Vec<f32>> = if let Some(rgba) = ref0_cropped {
        event(Json::obj([("stage", Json::str("encoding_reference"))]));
        let resized = if rgba.width() as usize != bucket_w || rgba.height() as usize != bucket_h {
            image::imageops::resize(&rgba, bucket_w as u32, bucket_h as u32, image::imageops::FilterType::Triangle)
        } else {
            rgba
        };
        let mut hwc = Vec::with_capacity(bucket_h * bucket_w * 4);
        for px in resized.pixels() {
            for c in 0..4 {
                hwc.push((px.0[c] as f32 / 255.0 - 0.5) * 2.0);
            }
        }
        let enc = WgpuMingVae::load_encoder(
            &r.base.join("vae"),
            gpu.clone(),
            profile.vae_scaling_factor,
            profile.vae_shift_factor,
            z_dim,
        )?;
        let (lat, eh, ew) = enc.encode_hwc(&hwc, bucket_h, bucket_w)?;
        drop(enc);
        gpu.release_cached();
        if (eh, ew) != (lat_h, lat_w) {
            bail!("encoded reference latent {ew}x{eh} != expected {lat_w}x{lat_h}");
        }
        Some(patchify_hwc(&lat, 1, lat_h, lat_w, z_dim))
    } else {
        None
    };

    // 3. Load or reuse 6B `DiffusionTransformer` (supports diffusers folder, safetensors, or GGUF).
    let had_tr = kept
        .as_mut()
        .and_then(|k| k.transformer.take())
        .filter(|(k, _)| *k == tr_key)
        .map(|(_, m)| m);
    let mut model = match had_tr {
        Some(m) => m,
        None => {
            if let Some(k) = kept.as_mut() {
                if k.vae_dec.as_ref().is_some_and(|(key, _)| *key != base_key) {
                    k.vae_dec = None;
                }
            }
            event(Json::obj([("stage", Json::str("loading_transformer"))]));
            let tr_cfg_dir = r.base.join("transformer");
            let load_once = |ev: &mut dyn FnMut(Json)| -> Result<WgpuMingTransformer> {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    WgpuMingTransformer::load(&tr_cfg_dir, &tr_path, gpu.clone(), |done, of| {
                        ev(Json::obj([
                            ("stage", Json::str("loading_transformer")),
                            ("block", Json::Int(done as i64)),
                            ("blocks", Json::Int(of as i64)),
                        ]));
                    })
                })) {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = if ggml_rs::chain::no_room(payload.as_ref()) {
                            "GPU out of memory while loading Ming-Image transformer".to_string()
                        } else if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "Ming-Image transformer load panicked".to_string()
                        };
                        Err(candle_core::Error::Msg(msg))
                    }
                }
            };
            let loaded = load_once(&mut event);
            match loaded {
                Ok(m) => m,
                Err(first_err) if kept.as_ref().is_some_and(|k| k.connector.is_some() || k.vae_dec.is_some()) => {
                    // Tight VRAM fallback: drop cached connector/VAE, reclaim cached buffers, retry transformer load.
                    if let Some(k) = kept.as_mut() {
                        k.connector = None;
                        k.vae_dec = None;
                    }
                    gpu.release_cached();
                    load_once(&mut event).map_err(|_| first_err)?
                }
                Err(e) => return Err(e),
            }
        }
    };

    // Precompute refined positive (and optional zeroed negative for CFG > 1.0) captions.
    let guided = r.guidance > 1.0;
    let mut pos_caps = Vec::with_capacity(embeds.len());
    let mut neg_caps = Vec::with_capacity(if guided { embeds.len() } else { 0 });
    for ce in &embeds {
        let c1 = ce.cap_feats.as_ref().map(|(v, n)| (v.as_slice(), *n));
        let c2 = ce.cap_feats_2.as_ref().map(|(v, n)| (v.as_slice(), *n));
        pos_caps.push(model.refine_caption(c1, c2, profile.text_encoder_norm)?);
        if guided {
            let z1 = ce.cap_feats.as_ref().map(|(v, n)| (vec![0f32; v.len()], *n));
            let z2 = ce.cap_feats_2.as_ref().map(|(v, n)| (vec![0f32; v.len()], *n));
            neg_caps.push(model.refine_caption(
                z1.as_ref().map(|(v, n)| (v.as_slice(), *n)),
                z2.as_ref().map(|(v, n)| (v.as_slice(), *n)),
                profile.text_encoder_norm,
            )?);
        }
    }

    // Load or reuse 4-channel RGBA VAE decoder.
    let had_vae = kept
        .as_mut()
        .and_then(|k| k.vae_dec.take())
        .filter(|(k, _)| *k == base_key)
        .map(|(_, v)| v);
    let vae_dec = match had_vae {
        Some(v) => v,
        None => {
            event(Json::obj([("stage", Json::str("loading_vae"))]));
            WgpuMingVae::load_decoder(
                &r.base.join("vae"),
                gpu.clone(),
                profile.vae_scaling_factor,
                profile.vae_shift_factor,
                z_dim,
            )?
        }
    };

    std::fs::create_dir_all(&r.output)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = BATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let batch = r.output.join(format!("ming-image-{}-{nanos}-{seq}", std::process::id()));
    std::fs::create_dir(&batch)?;
    let mut manifest = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(batch.join("manifest.jsonl"))?;

    let image_seq_len = ht * wt;
    let sigmas = schedule(r.steps, image_seq_len);
    let pc = model.config().patch_channels();
    let frames = if ref_patches.is_some() { 2 } else { 1 };
    let mut data = Vec::with_capacity(r.count);

    for i in 0..r.count {
        let seed = r.seed + i as u64;
        let p_idx = if r.prompts.len() == 1 { 0 } else { i };
        let prompt = &r.prompts[p_idx];
        let pos_cap = &pos_caps[p_idx];
        let neg_cap = guided.then(|| &neg_caps[p_idx]);

        // Start from standard normal noise in latent HWC layout, patchified to [ht*wt, 64].
        let init_hwc = noise(seed, lat_h * lat_w * z_dim);
        let mut x = patchify_hwc(&init_hwc, 1, lat_h, lat_w, z_dim);
        let mut combined = if ref_patches.is_some() {
            Vec::with_capacity(frames * image_seq_len * pc)
        } else {
            Vec::new()
        };

        let sample_t = Instant::now();
        {
            // Keep at most 2 compute pieces in flight during denoising (matches `music` / `sound`):
            // without this cap, a power-limited RTX 5090 inserts 9-17s throttling stalls between steps
            // (overridable via `OAIY_PIECES_IN_FLIGHT`).
            let _pieces = PiecesInFlightGuard::new(&gpu, 2);
            for step in 0..r.steps {
                let (sigma, sigma_next) = (sigmas[step], sigmas[step + 1]);
                let dt = sigma_next - sigma;
                // Under diffusers==0.36.0 with `sigma_min = 0.0`, the final step has `sigma = sigma_next = 0.0`,
                // so `dt = 0.0` leaves `x` unchanged.
                if dt != 0.0 {
                    let t_norm = (1000.0 - sigma * 1000.0) / 1000.0;
                    let input_slice: &[f32] = if let Some(rp) = &ref_patches {
                        combined.clear();
                        combined.extend_from_slice(&x);
                        combined.extend_from_slice(rp);
                        &combined
                    } else {
                        &x
                    };
                    let pos_out = model.predict(input_slice, frames, ht, wt, t_norm, pos_cap)?;
                    let model_out = if let Some(nc) = neg_cap {
                        let neg_out = model.predict(input_slice, frames, ht, wt, t_norm, nc)?;
                        let g = r.guidance as f32;
                        // Exact `pipeline.py:651`: `pos + current_guidance_scale * (pos - neg)`.
                        pos_out.iter().zip(&neg_out).map(|(&p, &n)| p + g * (p - n)).collect()
                    } else {
                        pos_out
                    };
                    if model_out.iter().any(|v| !v.is_finite()) {
                        bail!("Ming-Image transformer produced non-finite velocity at step {}/{}", step + 1, r.steps);
                    }
                    // Exact `pipeline.py:669-672`: `noise_pred = -model_out; x = x + (sigma_next - sigma) * noise_pred`.
                    for (xv, &mv) in x.iter_mut().zip(&model_out) {
                        *xv += dt * (-mv);
                    }
                }
                event(Json::obj([
                    ("stage", Json::str("sampling")),
                    ("image", Json::Int(i as i64 + 1)),
                    ("step", Json::Int(step as i64 + 1)),
                    ("steps", Json::Int(r.steps as i64)),
                ]));
            }
        }
        let sampling_seconds = sample_t.elapsed().as_secs_f64();
        model.release_scratch();

        event(Json::obj([
            ("stage", Json::str("decoding")),
            ("image", Json::Int(i as i64 + 1)),
        ]));
        let decode_t = Instant::now();
        let latent_hwc = unpatchify_hwc(&x, lat_h, lat_w, z_dim);
        let (rgba_f32, ph, pw) = vae_dec.decode_hwc(&latent_hwc, lat_h, lat_w)?;
        let decode_seconds = decode_t.elapsed().as_secs_f64();
        if (ph, pw) != (bucket_h, bucket_w) || rgba_f32.len() != bucket_h * bucket_w * 4 {
            bail!("VAE decoded {pw}x{ph} ({} values), expected {bucket_w}x{bucket_h}", rgba_f32.len());
        }
        if rgba_f32.iter().any(|v| !v.is_finite()) {
            bail!("Ming-Image produced non-finite pixels; no image saved");
        }
        let bytes: Vec<u8> = rgba_f32
            .iter()
            .map(|&v| ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8)
            .collect();
        let img = RgbaImage::from_raw(bucket_w as u32, bucket_h as u32, bytes)
            .ok_or_else(|| err("failed to construct RGBA image"))?;
        let final_img = if (out_h, out_w) != (bucket_h, bucket_w) {
            image::imageops::resize(&img, out_w as u32, out_h as u32, image::imageops::FilterType::Lanczos3)
        } else {
            img
        };
        let path = batch.join(format!("image-{:04}-seed-{seed}.png", i + 1));
        final_img.save(&path).map_err(candle_core::Error::wrap)?;

        let record = Json::obj([
            ("path", Json::str(path.to_string_lossy())),
            ("prompt", Json::str(prompt)),
            ("seed", Json::Int(seed as i64)),
            ("architecture", Json::str("ming-image")),
            ("steps", Json::Int(r.steps as i64)),
            ("cfg", Json::Num(r.guidance)),
            ("width", Json::Int(out_w as i64)),
            ("height", Json::Int(out_h as i64)),
            ("bucket_width", Json::Int(bucket_w as i64)),
            ("bucket_height", Json::Int(bucket_h as i64)),
            ("references", Json::Int(r.images.len() as i64)),
            ("rgba", Json::Bool(true)),
            ("quantized", Json::Bool(model.quantized())),
            ("base", Json::str(r.base.to_string_lossy())),
            ("transformer", Json::str(tr_path.to_string_lossy())),
            ("backend", Json::str("webgpu")),
            ("noise_generator", Json::str("oaiy-splitmix64-box-muller")),
            ("text_seconds", Json::Num(text_seconds)),
            ("sampling_seconds", Json::Num(sampling_seconds)),
            ("decode_seconds", Json::Num(decode_seconds)),
        ]);
        writeln!(manifest, "{}", record.to_json())?;
        manifest.flush()?;
        event(Json::obj([
            ("stage", Json::str("image_saved")),
            ("image", Json::Int(i as i64 + 1)),
            ("path", Json::str(path.to_string_lossy())),
        ]));
        data.push(record);
    }

    drop((pos_caps, neg_caps));
    if let Some(k) = kept {
        k.transformer = Some((tr_key, model));
        k.vae_dec = Some((base_key, vae_dec));
    }

    Ok(Json::obj([
        ("data", Json::Arr(data)),
        ("output_dir", Json::str(batch.to_string_lossy())),
        ("seconds", Json::Num(clock.elapsed().as_secs_f64())),
        ("residency", Json::obj([("device", Json::str("webgpu"))])),
    ]))
}
