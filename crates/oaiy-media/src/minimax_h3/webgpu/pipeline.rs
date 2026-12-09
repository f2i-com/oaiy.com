//! Warm-kept MiniMax-H3-Image generation/editing pipeline and MiniMax-H3 joint video + stereo audio pipeline.

use super::audio_vae::{MiniMaxH3AudioDecoder, MiniMaxH3AudioEncoder};
use super::text::{encode_prompts, EncodedPrompt, PromptMode};
use super::transformer::MiniMaxH3Dit;
use super::vae::{MiniMaxH3VaeDecoder, MiniMaxH3VaeEncoder};
use super::{
    err, event, fit_canvas_image, image_to_rgb01, load_bounded_image, ref_image_canvas_dims,
    PiecesInFlightGuard,
};
use crate::minimax_h3::{
    audio_latent_frames, build_layout, detect_speech_span, flow_sigmas, frames_for_audio,
    inject_dialogue_prompt, pad_audio_silence, pdd_sigmas, randn, video_latent_frames,
    ImageRequest, ReferenceBlock, ReferenceKind, VideoRequest, AUDIO_COND_TIMESTEP,
    AUDIO_SAMPLE_RATE,
};
use candle_core::Result;
use ggml_rs::DeviceChain;
use oaiy_engine::json::Json;
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const PROMPT_CACHE_CAP: usize = 8;
const REF_LATENT_CACHE_CAP: usize = 16;

#[derive(Clone, PartialEq, Eq)]
struct DitKey {
    transformer: PathBuf,
    pdd_heads: Option<PathBuf>,
    loras: Vec<((PathBuf, u64, u128), u32)>,
    device: usize,
    memory: &'static str,
    vram_bytes: Option<u64>,
}

#[derive(Clone, PartialEq, Eq)]
struct VaeKey {
    vae: PathBuf,
    device: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct PromptKey {
    text_encoder: PathBuf,
    mmproj: Option<PathBuf>,
    connector: Option<PathBuf>,
    prompt: String,
    refs: Vec<(PathBuf, u64, u128)>,
    mode: u8,
}

#[derive(Clone, PartialEq, Eq)]
struct RefLatentKey {
    vae: PathBuf,
    file: (PathBuf, u64, u128),
    rw: usize,
    rh: usize,
    tile_size: usize,
    tile_overlap_bits: u32,
}

/// Models, prompt embeddings, and encoded reference latents kept warm between `MiniMax-H3-Image` calls inside `oaiy-media --serve`.
#[derive(Default)]
pub struct Kept {
    gpu: Option<(usize, ggml_rs_wgpu::WgpuBackend)>,
    dit: Option<(DitKey, MiniMaxH3Dit)>,
    vae: Option<(VaeKey, MiniMaxH3VaeDecoder)>,
    prompts: VecDeque<(PromptKey, EncodedPrompt)>,
    ref_latents: VecDeque<(RefLatentKey, Vec<f32>)>,
}

impl Kept {
    fn backend(&mut self, device: usize) -> Result<ggml_rs_wgpu::WgpuBackend> {
        if let Some((d, ref g)) = self.gpu {
            if d == device {
                return Ok(g.clone());
            }
        }
        self.dit = None;
        self.vae = None;
        let g = ggml_rs_wgpu::WgpuBackend::nth(device, None).map_err(err)?;
        self.gpu = Some((device, g.clone()));
        Ok(g)
    }

    fn get_prompt(&self, key: &PromptKey) -> Option<EncodedPrompt> {
        self.prompts.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    fn put_prompt(&mut self, key: PromptKey, val: EncodedPrompt) {
        if let Some(pos) = self.prompts.iter().position(|(k, _)| k == &key) {
            self.prompts.remove(pos);
        }
        if self.prompts.len() >= PROMPT_CACHE_CAP {
            self.prompts.pop_front();
        }
        self.prompts.push_back((key, val));
    }

    fn get_ref_latent(&self, key: &RefLatentKey) -> Option<Vec<f32>> {
        self.ref_latents.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    fn put_ref_latent(&mut self, key: RefLatentKey, val: Vec<f32>) {
        if let Some(pos) = self.ref_latents.iter().position(|(k, _)| k == &key) {
            self.ref_latents.remove(pos);
        }
        if self.ref_latents.len() >= REF_LATENT_CACHE_CAP {
            self.ref_latents.pop_front();
        }
        self.ref_latents.push_back((key, val));
    }
}

fn file_sig(path: &Path) -> (PathBuf, u64, u128) {
    let meta = std::fs::metadata(path).ok();
    let len = meta.as_ref().map_or(0, |m| m.len());
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    (path.to_path_buf(), len, mtime)
}

fn save_rgb01_png(path: &Path, rgb01: &[f32], width: usize, height: usize) -> Result<()> {
    let plane = width * height;
    if rgb01.len() != 3 * plane {
        candle_core::bail!("unexpected RGB buffer size {} for {width}x{height}", rgb01.len());
    }
    let mut bytes = vec![0u8; plane * 3];
    for i in 0..plane {
        let r = rgb01[i];
        let g = rgb01[plane + i];
        let b = rgb01[2 * plane + i];
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            candle_core::bail!("nonfinite decoded pixel in MiniMax-H3 output");
        }
        bytes[i * 3] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        bytes[i * 3 + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        bytes[i * 3 + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    image::save_buffer(path, &bytes, width as u32, height as u32, image::ColorType::Rgb8)
        .map_err(candle_core::Error::wrap)
}

/// Generate one or more images with `MiniMax-H3-Image` (6-step PDD Euler, CFG = 1.0, optional up to 16 refs).
pub fn generate_image_kept(
    r: &ImageRequest,
    kept: &mut Kept,
    mut report: impl FnMut(Json),
) -> Result<Json> {
    let started = Instant::now();
    std::fs::create_dir_all(&r.output)?;

    let gpu = kept.backend(r.device)?;
    let _flight = PiecesInFlightGuard::new(&gpu, 2);

    // 1. Load optional reference images.
    let ref_imgs: Vec<_> = r.images.iter().map(|p| load_bounded_image(p)).collect::<Result<Vec<_>>>()?;
    let ref_sigs: Vec<_> = r.images.iter().map(|p| file_sig(p)).collect();

    // 2. Encode any uncached prompts through Qwen3-VL (streamed layer-by-layer so VRAM stays low).
    let mut encoded_prompts: Vec<Option<EncodedPrompt>> = Vec::with_capacity(r.prompts.len());
    let mut missing_idx = Vec::new();
    let mut missing_texts = Vec::new();
    for (i, p) in r.prompts.iter().enumerate() {
        let key = PromptKey {
            text_encoder: r.text_encoder.clone(),
            mmproj: r.mmproj.clone(),
            connector: r.connector.clone(),
            prompt: p.clone(),
            refs: ref_sigs.clone(),
            mode: 0,
        };
        if let Some(hit) = kept.get_prompt(&key) {
            encoded_prompts.push(Some(hit));
        } else {
            encoded_prompts.push(None);
            missing_idx.push((i, key));
            missing_texts.push(p.clone());
        }
    }
    if !missing_texts.is_empty() {
        report(event("encoding_prompt", 0, 50));
        let fresh = encode_prompts(
            &r.text_encoder,
            r.tokenizer.as_deref(),
            r.mmproj.as_deref(),
            r.connector.as_deref(),
            &gpu,
            &missing_texts,
            &ref_imgs,
            PromptMode::Image,
            |done, total| report(event("encoding_prompt", done, total)),
        )?;
        for ((idx, key), enc) in missing_idx.into_iter().zip(fresh) {
            kept.put_prompt(key, enc.clone());
            encoded_prompts[idx] = Some(enc);
        }
    }
    let encoded: Vec<EncodedPrompt> = encoded_prompts.into_iter().map(Option::unwrap).collect();

    // 3. Encode reference images with the Image VAE encoder (if editing).
    let mut cond_latents: Vec<(Vec<f32>, (usize, usize, usize))> = Vec::with_capacity(ref_imgs.len());
    let mut ref_blocks: Vec<ReferenceBlock> = Vec::with_capacity(ref_imgs.len());
    if !ref_imgs.is_empty() {
        let mut encoder: Option<MiniMaxH3VaeEncoder> = None;
        report(event("encoding_references", 0, ref_imgs.len()));
        for (ri, img) in ref_imgs.iter().enumerate() {
            let (rw, rh) = ref_image_canvas_dims(img.width() as usize, img.height() as usize, r.width, r.height);
            let rkey = RefLatentKey {
                vae: r.vae.clone(),
                file: ref_sigs[ri].clone(),
                rw,
                rh,
                tile_size: r.tile_size,
                tile_overlap_bits: r.tile_overlap.to_bits(),
            };
            let lat = if let Some(hit) = kept.get_ref_latent(&rkey) {
                hit
            } else {
                let enc = match encoder.as_ref() {
                    Some(e) => e,
                    None => {
                        encoder = Some(MiniMaxH3VaeEncoder::open(&r.vae, &gpu)?);
                        encoder.as_ref().unwrap()
                    }
                };
                let rgb = image_to_rgb01(img, rw, rh);
                let fresh = enc.encode_image(&gpu, &rgb, rh, rw, r.tile_size, r.tile_overlap)?;
                kept.put_ref_latent(rkey, fresh.clone());
                fresh
            };
            cond_latents.push((lat, (1, rh / 16, rw / 16)));
            ref_blocks.push(ReferenceBlock {
                kind: ReferenceKind::Image,
                video_index: Some(ri),
                audio_index: None,
                frame_index: None,
            });
            report(event("encoding_references", ri + 1, ref_imgs.len()));
        }
    }

    // 4. Load (or reuse) MiniMax-H3-Image DiT.
    let dit_key = DitKey {
        transformer: r.transformer.clone(),
        pdd_heads: r.pdd_heads.clone(),
        loras: r.loras.iter().map(|l| (file_sig(&l.path), l.strength.to_bits())).collect(),
        device: r.device,
        memory: r.budget.memory.name(),
        vram_bytes: r.budget.vram_bytes,
    };
    let (lh, lw) = (r.height / 16, r.width / 16);
    let max_text_tokens = encoded.iter().map(|e| e.seq_len).max().unwrap_or(0);
    let cond_v_tokens: usize = cond_latents
        .iter()
        .map(|(_, (ct, ch, cw))| ct * (ch / 2) * (cw / 2))
        .sum();
    let expected_tokens = max_text_tokens + cond_v_tokens + (lh / 2) * (lw / 2);
    if kept.dit.as_ref().is_none_or(|(k, _)| k != &dit_key) {
        kept.dit = None;
        kept.vae = None;
        report(event("loading_transformer", 0, 50));
        let dit = MiniMaxH3Dit::load_for_tokens(
            &r.transformer,
            r.pdd_heads.as_deref(),
            &r.loras,
            gpu.clone(),
            r.budget,
            expected_tokens,
            |done, total| report(event("loading_transformer", done, total)),
        )?;
        if dit.cfg.audio_latent_channels != 0 {
            candle_core::bail!(
                "wrong MiniMax-H3 checkpoint: {} includes audio weights (use kind=\"video\", model=\"minimax-h3\" instead of architecture=\"minimax-h3-image\")",
                r.transformer.display()
            );
        }
        kept.dit = Some((dit_key, dit));
    }

    // 5. Refine prompt hidden states once per prompt, then sample all requested images.
    let sigmas = pdd_sigmas(r.steps);
    let cond_refs: Vec<(&[f32], (usize, usize, usize))> =
        cond_latents.iter().map(|(d, s)| (d.as_slice(), *s)).collect();
    let cond_shapes: Vec<(usize, usize, usize)> = cond_latents.iter().map(|(_, s)| *s).collect();

    let total_images = encoded.len() * r.n;
    let total_steps = total_images * r.steps;
    let mut step_done = 0usize;
    let mut sampled_latents: Vec<(Vec<f32>, u64)> = Vec::with_capacity(total_images);

    {
        let (_, dit) = kept.dit.as_ref().expect("DiT loaded");
        let refined: Vec<Vec<f32>> = encoded
            .iter()
            .map(|e| dit.refine_context(&e.hidden, e.seq_len))
            .collect::<Result<Vec<_>>>()?;

        let mut img_idx = 0usize;
        for (pi, enc) in encoded.iter().enumerate() {
            for copy in 0..r.n {
                let seed = r.seed.wrapping_add((pi * r.n + copy) as u64);
                let mut lat = randn(24 * lh * lw, seed);
                for s_idx in 0..r.steps {
                    let sigma = sigmas[s_idx].clamp(1e-6, 1.0);
                    let sigma_next = sigmas[s_idx + 1].clamp(0.0, 1.0);
                    let t_v = 1.0 - sigma;
                    let r_v = if dit.cfg.two_time { 1.0 - sigma_next } else { t_v };
                    let layout = build_layout(
                        enc.seq_len,
                        1,
                        lh,
                        lw,
                        0,
                        &cond_shapes,
                        &[],
                        &[],
                        &ref_blocks,
                        &enc.tags,
                        t_v,
                        t_v,
                        r_v,
                        r_v,
                    );
                    let (vel, _) = dit.forward(
                        &lat,
                        (1, lh, lw),
                        None,
                        &refined[pi],
                        &cond_refs,
                        &[],
                        &layout,
                        sigma,
                        sigma_next,
                    )?;
                    let dt = sigma_next - sigma;
                    for (x, &v) in lat.iter_mut().zip(vel.iter()) {
                        *x += dt * v;
                    }
                    step_done += 1;
                    report(event("denoising", step_done, total_steps));
                }
                if lat.iter().any(|v| !v.is_finite()) {
                    candle_core::bail!("nonfinite latent produced during MiniMax-H3-Image sampling");
                }
                sampled_latents.push((lat, seed));
                img_idx += 1;
                let _ = img_idx;
            }
        }
    }

    // 6. Decode sampled latents with the dedicated Image VAE (reused if warm & VRAM permits).
    let vae_key = VaeKey { vae: r.vae.clone(), device: r.device };
    let vae_evicted_dit = if kept.vae.as_ref().is_none_or(|(k, _)| k != &vae_key) {
        let tight = gpu.room_known() && !gpu.has_room(2 << 30);
        if tight {
            kept.dit = None;
        }
        report(event("loading_vae", 0, 1));
        let vae = MiniMaxH3VaeDecoder::load(&r.vae, gpu.clone())?;
        report(event("loading_vae", 1, 1));
        kept.vae = Some((vae_key, vae));
        tight
    } else {
        false
    };
    let _ = vae_evicted_dit;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(candle_core::Error::wrap)?
        .as_nanos();
    let mut data = Vec::with_capacity(sampled_latents.len());
    let (_, vae) = kept.vae.as_ref().expect("VAE loaded");
    for (i, (lat, seed)) in sampled_latents.iter().enumerate() {
        report(event("decoding", i, sampled_latents.len()));
        let rgb = vae.decode_image(lat, lh, lw, r.tile_size, r.tile_overlap, |_, _| {})?;
        let fname = format!("minimax-h3-image-{stamp}-{i}-{seed}.png");
        let path = r.output.join(fname);
        save_rgb01_png(&path, &rgb, r.width, r.height)?;
        let prompt_str = &r.prompts[i.min(r.prompts.len() - 1)];
        data.push(Json::obj([
            ("path", Json::str(path.to_string_lossy())),
            ("prompt", Json::str(prompt_str)),
            ("seed", Json::Int(*seed as i64)),
            ("architecture", Json::str("minimax-h3-image")),
            ("steps", Json::Int(r.steps as i64)),
            ("cfg", Json::Num(r.cfg as f64)),
            ("width", Json::Int(r.width as i64)),
            ("height", Json::Int(r.height as i64)),
            ("references", Json::Int(r.images.len() as i64)),
            ("backend", Json::str("webgpu")),
        ]));
    }
    report(event("decoding", sampled_latents.len(), sampled_latents.len()));

    let seconds = started.elapsed().as_secs_f64();
    Ok(Json::obj([
        ("data", Json::Arr(data)),
        ("output_dir", Json::str(r.output.to_string_lossy())),
        ("architecture", Json::str("minimax-h3-image")),
        ("width", Json::Int(r.width as i64)),
        ("height", Json::Int(r.height as i64)),
        ("steps", Json::Int(r.steps as i64)),
        ("seed", Json::Int(r.seed as i64)),
        ("seconds", Json::Num(seconds)),
        ("residency", Json::obj([("device", Json::str("webgpu"))])),
    ]))
}

/// Apply ComfyUI's `VISUAL_COND_TIMESTEP` (`0.999`) noise augmentation to a clean visual conditioning
/// latent so its distribution matches the pinned `t = 0.999` AdaLN label (`comfy_model.py:570-579`).
fn augment_visual_cond(lat: &mut [f32], seed: u64) {
    let aug = crate::minimax_h3::VISUAL_COND_TIMESTEP;
    if aug >= 1.0 || lat.is_empty() {
        return;
    }
    let noise = randn(lat.len(), seed);
    let inv = 1.0 - aug;
    for (v, n) in lat.iter_mut().zip(noise.iter()) {
        *v = aug * *v + inv * *n;
    }
}

/// Prevent AAC inter-sample clipping on loud native BigVGAN outputs without altering normal-level clips
/// or preserved input soundtracks (`peak <= 0.94` passes through bit-exact).
fn soft_limit_peak(samples: &mut [f32], ceiling: f32) {
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > ceiling && peak.is_finite() {
        let gain = ceiling / peak;
        for s in samples.iter_mut() {
            *s *= gain;
        }
    }
}

/// Decode any audio file supported by FFmpeg into 32 kHz stereo F32 planes (`[left, right]`, max 60 s).
fn read_audio_stereo_32k(ffmpeg: &str, path: &Path) -> Result<[Vec<f32>; 2]> {
    let mut cmd = Command::new(ffmpeg);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd
        .args(["-hide_banner", "-nostdin", "-i"])
        .arg(path)
        .args([
            "-t", "60",
            "-vn",
            "-ar", &AUDIO_SAMPLE_RATE.to_string(),
            "-ac", "2",
            "-f", "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| candle_core::Error::Msg(format!("failed to start ffmpeg ({ffmpeg}): {e}")))?;
    if !out.status.success() {
        let log = String::from_utf8_lossy(&out.stderr);
        candle_core::bail!(
            "FFmpeg could not read the soundtrack: {}",
            log.lines().last().unwrap_or("").trim()
        );
    }
    let interleaved: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let frames = interleaved.len() / 2;
    if frames < AUDIO_SAMPLE_RATE / 10 {
        candle_core::bail!("the soundtrack is shorter than a tenth of a second");
    }
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        let l = interleaved[i * 2];
        let r = interleaved[i * 2 + 1];
        left.push(if l.is_finite() { l.clamp(-1.0, 1.0) } else { 0.0 });
        right.push(if r.is_finite() { r.clamp(-1.0, 1.0) } else { 0.0 });
    }
    Ok([left, right])
}

/// Generate a joint 24 fps video + optional 32 kHz stereo soundtrack with `MiniMax-H3`
/// (supports T2VA, I2VA `image`, FL2VA `image` + `end_image`, Ref2VA `images`, and audio-conditioned lip sync via `audio_file` or inline `speech`).
pub fn generate_video(r: &VideoRequest, mut report: impl FnMut(Json)) -> Result<Json> {
    let started = Instant::now();
    std::fs::create_dir_all(&r.output)?;

    // 0. Optional inline TTS (`speech`) synthesized BEFORE opening WebGPU weights so TTS VRAM is freed first,
    // followed by FFmpeg resampling, optional leading silence offset (`audio_offset`), auto-extension so dialogue
    // is never sliced mid-sentence, native `<d>...</d>` prompt injection anchored to actual speech onset,
    // and audio VAE encoding for lip-sync conditioning.
    let mut owned = r.clone();
    let spoken_words = r
        .speech
        .as_ref()
        .and_then(|s| s.get("text").or_else(|| s.get("input")))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .or_else(|| r.transcript.clone());
    let spoken_lang = r
        .speech
        .as_ref()
        .and_then(|s| s.get("language"))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned);
    if let Some(s) = &r.speech {
        let tts = crate::tts::Request::parse(s).map_err(candle_core::Error::Msg)?;
        let spoken = crate::tts::generate(&tts, &mut report)?;
        let path = spoken
            .get("path")
            .and_then(Json::as_str)
            .ok_or_else(|| candle_core::Error::Msg("speech wrote no audio".into()))?;
        owned.audio_file = Some(path.into());
        owned.speech = None;
    }

    let mut audio_duration_secs: Option<f64> = None;
    let mut speech_span: Option<(f64, f64)> = None;
    let mut extended_for_audio = false;
    let mut audio_truncated = false;
    let soundtrack_planes = match &owned.audio_file {
        Some(path) => {
            report(event("reading_soundtrack", 0, 1));
            let mut planes = read_audio_stereo_32k(&owned.ffmpeg, path)?;
            if owned.audio_offset_secs > 0.0 {
                pad_audio_silence(&mut planes, owned.audio_offset_secs, AUDIO_SAMPLE_RATE);
            }
            let dur = (planes[0].len() as f64) / (AUDIO_SAMPLE_RATE as f64);
            audio_duration_secs = Some(dur);
            speech_span = detect_speech_span(&planes[0], &planes[1], AUDIO_SAMPLE_RATE);
            let needed = frames_for_audio(dur, owned.fps);
            if owned.frames_from_audio {
                owned.frames = needed;
            } else if (owned.inline_speech || owned.transcript.is_some()) && needed > owned.frames {
                // Never silently chop a spoken line mid-sentence when explicit `seconds` was slightly too short.
                owned.frames = needed;
                extended_for_audio = true;
            }
            let clip_dur = (owned.frames as f64) / (owned.fps as f64);
            audio_truncated = dur > clip_dur + 0.08;
            report(event("reading_soundtrack", 1, 1));
            Some(planes)
        }
        None => None,
    };
    if let Some(words) = spoken_words {
        let onset = speech_span
            .map(|(s, _)| s)
            .or_else(|| (owned.audio_offset_secs > 0.0).then_some(owned.audio_offset_secs));
        owned.prompt = inject_dialogue_prompt(&owned.prompt, &words, onset, spoken_lang.as_deref());
    }

    let r = &owned;
    let lt = video_latent_frames(r.frames);
    let (lh, lw) = (r.height / 16, r.width / 16);
    let audio_t = audio_latent_frames(r.frames, r.fps);

    let (cond_audio_lat, preserved_audio) = match (&soundtrack_planes, &r.audio_vae) {
        (Some([left, right]), Some(av_path)) => {
            report(event("encoding_soundtrack", 0, 1));
            let enc = MiniMaxH3AudioEncoder::load(av_path)?;
            let lat = enc.encode_stereo(left, right, audio_t)?;
            drop(enc);
            let expected_frames = if lt <= 1 { 1 } else { (((lt - 2) / 5) * 17 + 5).max(1) };
            let target_samples = (expected_frames * AUDIO_SAMPLE_RATE) / r.fps;
            let mut interleaved = vec![0.0f32; target_samples * 2];
            let copy_n = left.len().min(right.len()).min(target_samples);
            for i in 0..copy_n {
                interleaved[i * 2] = left[i];
                interleaved[i * 2 + 1] = right[i];
            }
            report(event("encoding_soundtrack", 1, 1));
            (Some(lat), Some((interleaved, AUDIO_SAMPLE_RATE)))
        }
        (Some(_), None) => {
            candle_core::bail!("MiniMax-H3 requires `audio_vae` to follow an input audio soundtrack");
        }
        (None, _) => (None, None),
    };
    drop(soundtrack_planes);

    let gpu = ggml_rs_wgpu::WgpuBackend::nth(r.device, None).map_err(err)?;
    // Leave in-flight queue uncapped (`0`) so `piece_flops` stays at the tensor-core 2^41 threshold
    // instead of dropping 8x to 2^38 and splitting every DiT matmul into its own Vulkan submit.
    let _flight = PiecesInFlightGuard::new(&gpu, 0);

    // 1. Load start/end keyframes (FL2VA) or reference images (Ref2VA).
    let mut vision_imgs = Vec::new();
    let mut cond_latents: Vec<(Vec<f32>, (usize, usize, usize))> = Vec::new();
    let mut keyframe_indices: Vec<usize> = Vec::new();
    let mut ref_blocks: Vec<ReferenceBlock> = Vec::new();

    if !r.references.is_empty() {
        let enc = MiniMaxH3VaeEncoder::open(&r.vae, &gpu)?;
        report(event("encoding_references", 0, r.references.len()));
        for (ri, path) in r.references.iter().enumerate() {
            let img = load_bounded_image(path)?;
            let (rw, rh) = ref_image_canvas_dims(img.width() as usize, img.height() as usize, r.width, r.height);
            let rgb = image_to_rgb01(&img, rw, rh);
            let mut lat = enc.encode_image(&gpu, &rgb, rh, rw, r.tile_size, r.tile_overlap)?;
            augment_visual_cond(&mut lat, r.seed);
            cond_latents.push((lat, (1, rh / 16, rw / 16)));
            ref_blocks.push(ReferenceBlock {
                kind: ReferenceKind::Image,
                video_index: Some(ri),
                audio_index: None,
                frame_index: None,
            });
            vision_imgs.push(img);
            report(event("encoding_references", ri + 1, r.references.len()));
        }
    } else {
        let mut kf_inputs: Vec<(&Path, usize)> = Vec::new();
        if let Some(ref p) = r.image {
            kf_inputs.push((p.as_path(), 0));
        }
        if let Some(ref p) = r.end_image {
            kf_inputs.push((p.as_path(), r.frames - 1));
        }
        if !kf_inputs.is_empty() {
            let enc = MiniMaxH3VaeEncoder::open(&r.vae, &gpu)?;
            report(event("encoding_references", 0, kf_inputs.len()));
            for (ki, (path, frame_idx)) in kf_inputs.iter().enumerate() {
                let img = load_bounded_image(path)?;
                // Feed the exact canvas-fitted keyframe to both the Video VAE and Qwen3-VL vision
                // encoder so cropped/resized frames match upstream `MiniMaxH3ImageToVideo` 1:1.
                let fitted = fit_canvas_image(&img, r.width, r.height);
                let rgb = image_to_rgb01(&fitted, r.width, r.height);
                let mut lat = enc.encode_image(&gpu, &rgb, r.height, r.width, r.tile_size, r.tile_overlap)?;
                augment_visual_cond(&mut lat, r.seed);
                cond_latents.push((lat, (1, lh, lw)));
                keyframe_indices.push(*frame_idx);
                vision_imgs.push(fitted);
                report(event("encoding_references", ki + 1, kf_inputs.len()));
            }
        }
    }

    // 2. Encode prompt (+ keyframes/refs vision features) through Qwen3-VL-32B, then drop TE.
    report(event("encoding_prompt", 0, 50));
    let enc = encode_prompts(
        &r.text_encoder,
        r.tokenizer.as_deref(),
        r.mmproj.as_deref(),
        r.connector.as_deref(),
        &gpu,
        std::slice::from_ref(&r.prompt),
        &vision_imgs,
        PromptMode::Video,
        |done, total| report(event("encoding_prompt", done, total)),
    )?
    .into_iter()
    .next()
    .expect("one encoded prompt");

    // 3. Load MiniMax-H3 Omni-DiT with token-aware VRAM headroom, refine text, run dual-shift Euler loop,
    // then drop DiT before 2048-dim Video VAE.
    let cond_v_tokens: usize = cond_latents
        .iter()
        .map(|(_, (ct, ch, cw))| ct * (ch / 2) * (cw / 2))
        .sum();
    let target_v_tokens = lt * (lh / 2) * (lw / 2);
    let cond_a_tokens = if cond_audio_lat.is_some() && r.soundtrack_mode == "guide" {
        audio_t * 2
    } else {
        0
    };
    let expected_tokens = enc.seq_len + cond_v_tokens + target_v_tokens + audio_t * 2 + cond_a_tokens;
    report(event("loading_transformer", 0, 50));
    let dit = MiniMaxH3Dit::load_for_tokens(
        &r.transformer,
        None,
        &r.loras,
        gpu.clone(),
        r.budget,
        expected_tokens,
        |done, total| {
            report(event("loading_transformer", done, total));
        },
    )?;
    let has_audio_head = dit.cfg.audio_latent_channels > 0;
    if cond_audio_lat.is_some() && !has_audio_head {
        candle_core::bail!("this MiniMax-H3 checkpoint has no audio stream and cannot follow input audio");
    }
    let active_audio_t = if has_audio_head { audio_t } else { 0 };
    let refined = dit.refine_context(&enc.hidden, enc.seq_len)?;

    let sigmas_v = flow_sigmas(r.steps, r.video_shift);
    let sigmas_a = flow_sigmas(r.steps, r.audio_shift);
    let mut video_lat = randn(24 * lt * lh * lw, r.seed);
    let audio_noise = (active_audio_t > 0).then(|| randn(32 * 2 * active_audio_t, r.seed.wrapping_add(0xA0D1_0001)));
    let mut audio_lat = match (&cond_audio_lat, r.soundtrack_mode.as_str()) {
        (Some(clean), "frozen") => Some(clean.clone()),
        _ => audio_noise.clone(),
    };

    let cond_refs: Vec<(&[f32], (usize, usize, usize))> =
        cond_latents.iter().map(|(d, s)| (d.as_slice(), *s)).collect();
    let cond_shapes: Vec<(usize, usize, usize)> = cond_latents.iter().map(|(_, s)| *s).collect();

    let use_audio_guide = cond_audio_lat.is_some() && r.soundtrack_mode == "guide";
    let (layout_ref_blocks, cond_audio_lens, cond_audio_refs): (
        Vec<ReferenceBlock>,
        Vec<usize>,
        Vec<(&[f32], usize)>,
    ) = if use_audio_guide {
        let clean = cond_audio_lat.as_deref().expect("clean audio latent");
        let mut blocks = if ref_blocks.is_empty() {
            keyframe_indices
                .iter()
                .enumerate()
                .map(|(ki, &fi)| ReferenceBlock {
                    kind: ReferenceKind::Image,
                    video_index: Some(ki),
                    audio_index: None,
                    frame_index: Some(fi),
                })
                .collect()
        } else {
            ref_blocks.clone()
        };
        blocks.push(ReferenceBlock {
            kind: ReferenceKind::Audio,
            video_index: None,
            audio_index: Some(0),
            frame_index: Some(0),
        });
        (blocks, vec![active_audio_t], vec![(clean, active_audio_t)])
    } else {
        (ref_blocks.clone(), Vec::new(), Vec::new())
    };
    let mut inpaint_buf: Vec<f32> = Vec::new();

    for s_idx in 0..r.steps {
        let sv = sigmas_v[s_idx].clamp(1e-6, 1.0);
        let sv_next = sigmas_v[s_idx + 1].clamp(0.0, 1.0);
        let sa = sigmas_a[s_idx].clamp(1e-6, 1.0);
        let sa_next = sigmas_a[s_idx + 1].clamp(0.0, 1.0);
        let t_v = 1.0 - sv;
        let r_v = if dit.cfg.two_time { 1.0 - sv_next } else { t_v };
        let (t_a, r_a) = match (&cond_audio_lat, r.soundtrack_mode.as_str()) {
            // Exact ComfyUI `audio_denoise_mask = 0`: clean audio pinned at `AUDIO_COND_TIMESTEP = 1.0`.
            (Some(_), "frozen") => (AUDIO_COND_TIMESTEP, AUDIO_COND_TIMESTEP),
            _ => {
                let ta = 1.0 - sa;
                let ra = if dit.cfg.two_time { 1.0 - sa_next } else { ta };
                (ta, ra)
            }
        };
        let layout = build_layout(
            enc.seq_len,
            lt,
            lh,
            lw,
            active_audio_t,
            &cond_shapes,
            &cond_audio_lens,
            &keyframe_indices,
            &layout_ref_blocks,
            &enc.tags,
            t_v,
            t_a,
            r_v,
            r_a,
        );
        let audio_in = match (&cond_audio_lat, r.soundtrack_mode.as_str()) {
            (Some(clean), "frozen") if active_audio_t > 0 => Some((clean.as_slice(), active_audio_t)),
            (Some(clean), "inpaint") if active_audio_t > 0 => {
                let noise = audio_noise.as_deref().expect("audio inpaint noise");
                inpaint_buf.resize(clean.len(), 0.0);
                let keep = 1.0 - sa;
                for i in 0..clean.len() {
                    inpaint_buf[i] = keep * clean[i] + sa * noise[i];
                }
                Some((inpaint_buf.as_slice(), active_audio_t))
            }
            _ => audio_lat.as_deref().map(|a| (a, active_audio_t)),
        };
        let (v_vel, a_vel) = dit.forward(
            &video_lat,
            (lt, lh, lw),
            audio_in,
            &refined,
            &cond_refs,
            &cond_audio_refs,
            &layout,
            sv,
            sv_next,
        )?;
        let dv = sv_next - sv;
        for (x, &v) in video_lat.iter_mut().zip(v_vel.iter()) {
            *x += dv * v;
        }
        let update_audio = cond_audio_lat.is_none() || use_audio_guide;
        if update_audio {
            if let (Some(al), Some(av)) = (audio_lat.as_mut(), a_vel) {
                let da = sa_next - sa;
                for (x, &v) in al.iter_mut().zip(av.iter()) {
                    *x += da * v;
                }
            }
        }
        report(event("denoising", s_idx + 1, r.steps));
    }
    drop(dit);

    if video_lat.iter().any(|v| !v.is_finite()) {
        candle_core::bail!("nonfinite video latent produced during MiniMax-H3 sampling");
    }

    // 4 & 5. When an input soundtrack was supplied, preserve the exact original 32 kHz stereo waveform
    // instead of round-tripping through BigVGAN; otherwise decode native audio on CPU in parallel with the Video VAE.
    let audio_task = if preserved_audio.is_some() {
        None
    } else {
        match (r.audio_vae.clone(), audio_lat.take()) {
            (Some(av_path), Some(al)) => {
                let expected_frames = if lt <= 1 { 1 } else { (((lt - 2) / 5) * 17 + 5).max(1) };
                let est_samples = (expected_frames * AUDIO_SAMPLE_RATE) / r.fps;
                Some(std::thread::spawn(move || -> Result<(Vec<f32>, usize)> {
                    let dec = MiniMaxH3AudioDecoder::load(&av_path)?;
                    let samples = dec.decode_stereo(&al, active_audio_t, est_samples)?;
                    Ok((samples, dec.sample_rate))
                }))
            }
            _ => None,
        }
    };

    report(event("loading_vae", 0, 1));
    let vae = MiniMaxH3VaeDecoder::load(&r.vae, gpu.clone())?;
    report(event("loading_vae", 1, 1));
    let pixels = vae.decode_video(&video_lat, lt, lh, lw, r.tile_size, r.tile_overlap, |done, total| {
        report(event("decoding", done, total));
    })?;
    drop(vae);

    let frame_plane = r.width * r.height;
    let out_frames = pixels.len() / (3 * frame_plane);
    if out_frames == 0 {
        candle_core::bail!("MiniMax-H3 video VAE produced zero frames");
    }

    let soundtrack = if let Some((mut samples, rate)) = preserved_audio {
        let max_interleaved = ((out_frames * AUDIO_SAMPLE_RATE) / r.fps) * 2;
        samples.resize(max_interleaved, 0.0);
        Some((samples, rate))
    } else {
        match audio_task {
            Some(handle) => {
                report(event("decoding_audio", 0, 1));
                let (mut samples, rate) = handle
                    .join()
                    .unwrap_or_else(|_| Err(err("audio VAE decoder thread panicked")))?;
                soft_limit_peak(&mut samples, 0.94);
                let max_interleaved = ((out_frames * AUDIO_SAMPLE_RATE) / r.fps) * 2;
                samples.resize(max_interleaved, 0.0);
                report(event("decoding_audio", 1, 1));
                Some((samples, rate))
            }
            None => None,
        }
    };

    // 6. Mux H.264 MP4 + 32 kHz stereo AAC + middle-frame PNG preview via FFmpeg.
    report(event("encoding_video", 0, 1));
    let (video_path, preview_path) = export_mp4(
        &r.ffmpeg,
        &r.output,
        &r.model,
        r.seed,
        &pixels,
        out_frames,
        r.height,
        r.width,
        r.fps,
        soundtrack.as_ref(),
    )?;
    report(event("encoding_video", 1, 1));

    let seconds = started.elapsed().as_secs_f64();
    if ggml_rs_wgpu::profile::chain_on() {
        let kernels = ggml_rs_wgpu::profile::take_kernels();
        eprintln!("[chain-profile] total_wall={seconds:.2}s top kernels:");
        for (name, ms, count) in kernels.into_iter().take(20) {
            eprintln!("  {ms:9.2} ms  ({count:6}x)  {name}");
        }
    }
    let result = Json::obj([
        ("model", Json::str(&r.model)),
        ("path", Json::str(video_path.to_string_lossy())),
        ("preview", Json::str(preview_path.to_string_lossy())),
        ("width", Json::Int(r.width as i64)),
        ("height", Json::Int(r.height as i64)),
        ("frames", Json::Int(out_frames as i64)),
        ("fps", Json::Int(r.fps as i64)),
        ("audio", Json::Bool(soundtrack.is_some())),
        ("soundtrack_mode", if cond_audio_lat.is_some() { Json::str(&r.soundtrack_mode) } else { Json::Null }),
        ("audio_duration", audio_duration_secs.map(Json::Num).unwrap_or(Json::Null)),
        ("audio_offset", if r.audio_offset_secs > 0.0 { Json::Num(r.audio_offset_secs) } else { Json::Null }),
        ("speech_start", speech_span.map(|(s, _)| Json::Num(s)).unwrap_or(Json::Null)),
        ("speech_end", speech_span.map(|(_, e)| Json::Num(e)).unwrap_or(Json::Null)),
        ("extended_for_audio", Json::Bool(extended_for_audio)),
        ("audio_truncated", Json::Bool(audio_truncated)),
        ("sample_rate", if soundtrack.is_some() { Json::Int(AUDIO_SAMPLE_RATE as i64) } else { Json::Null }),
        ("steps", Json::Int(r.steps as i64)),
        ("seed", Json::Int(r.seed as i64)),
        ("seconds", Json::Num(seconds)),
        ("backend", Json::str("webgpu")),
        ("residency", Json::obj([("device", Json::str("webgpu"))])),
    ]);
    let _ = std::fs::write(video_path.with_extension("json"), result.to_json());
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn export_mp4(
    ffmpeg: &str,
    output: &Path,
    model: &str,
    seed: u64,
    pixels_rgb01: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    fps: usize,
    soundtrack: Option<&(Vec<f32>, usize)>,
) -> Result<(PathBuf, PathBuf)> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(candle_core::Error::wrap)?
        .as_nanos();
    let path = output.join(format!("{model}-{stamp}-{seed}.mp4"));
    let preview = path.with_extension("png");
    let log = path.with_extension("ffmpeg.log");
    let audio_file = path.with_extension("f32le");

    let mut audio_args: Vec<String> = vec!["-an".into()];
    if let Some((samples, rate)) = soundtrack {
        let bytes: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&audio_file, bytes)?;
        audio_args = vec![
            "-f".into(), "f32le".into(),
            "-ar".into(), rate.to_string(),
            "-ac".into(), "2".into(),
            "-i".into(), audio_file.to_string_lossy().into_owned(),
            "-c:a".into(), "aac".into(),
            "-b:a".into(), "192k".into(),
        ];
    }

    let log_file = std::fs::File::create(&log)?;
    let mut cmd = Command::new(ffmpeg);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let spawned = cmd
        .args([
            "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", &format!("{width}x{height}"),
            "-r", &fps.to_string(),
            "-i", "pipe:0",
        ])
        .args(&audio_args)
        .args([
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ])
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(log_file)
        .spawn();
    let mut encoder = match spawned {
        Ok(e) => e,
        Err(e) => {
            let _ = std::fs::remove_file(&audio_file);
            return Err(candle_core::Error::Msg(format!("failed to start ffmpeg ({ffmpeg}): {e}")));
        }
    };

    let write_res = (|| -> Result<()> {
        let mut stdin = encoder
            .stdin
            .take()
            .ok_or_else(|| candle_core::Error::Msg("FFmpeg stdin unavailable".into()))?;
        let plane = height * width;
        let ch_stride = frames * plane;
        let mut bytes = vec![0u8; plane * 3];
        for f in 0..frames {
            for i in 0..plane {
                let r = pixels_rgb01[f * plane + i];
                let g = pixels_rgb01[ch_stride + f * plane + i];
                let b = pixels_rgb01[2 * ch_stride + f * plane + i];
                if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                    candle_core::bail!("nonfinite decoded video pixel at frame {f}");
                }
                bytes[i * 3] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                bytes[i * 3 + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                bytes[i * 3 + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            if f == frames / 2 {
                image::save_buffer(&preview, &bytes, width as u32, height as u32, image::ColorType::Rgb8)
                    .map_err(candle_core::Error::wrap)?;
            }
            stdin.write_all(&bytes)?;
        }
        drop(stdin);
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = encoder.kill();
        let _ = encoder.wait();
        let _ = std::fs::remove_file(&audio_file);
        return Err(e);
    }
    let status = encoder.wait()?;
    let _ = std::fs::remove_file(&audio_file);
    if !status.success() {
        candle_core::bail!("FFmpeg failed; see {}", log.display());
    }
    let _ = std::fs::remove_file(&log);
    Ok((path, preview))
}
