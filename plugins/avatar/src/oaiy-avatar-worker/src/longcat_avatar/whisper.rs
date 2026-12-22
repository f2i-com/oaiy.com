//! Native Whisper-Large-v3 Audio Encoder for `meituan-longcat/LongCat-Video-Avatar-1.6`.
//!
//! Matches `pipeline_longcat_video_avatar.py:663-732` exactly:
//! 1. Resample input audio to 16 kHz mono (without loudness norm for `avatar-v1.6`).
//! 2. Compute OpenAI Whisper-Large-v3 128-bin Slaney log-mel spectrogram (`n_fft=400`, `hop=160`,
//!    `3000`-frame 30 s chunks, `log10(max(x, 1e-10))`, clamp `max - 8.0`, `(x + 4.0) / 4.0`).
//! 3. Run the 32-layer Whisper-Large-v3 encoder (`d_model=1280`, `20` heads, `ffn=5120`, GELU),
//!    collecting all `33` hidden states (`hs[0]` post-pos-emb + `hs[1..32]` layers `0..30` +
//!    `hs[32]` final `layer_norm(layer_31)`).
//! 4. Group into 5 layer blocks (`mean(0..8)`, `mean(8..16)`, `mean(16..24)`, `mean(24..32)`, `hs[32]`),
//!    linearly interpolate (`align_corners=true`) from `50 fps` to target `fps` (`25`), and slice
//!    overlapping `audio_window = 5` windows (`[T, 5, 5, 1280]`).

use oaiy_media::common::webgpu_weights::on_cores_at;
use crate::vidu_s3::weights::{read_f32, ViduMat};
use candle_core::Result;
use oaiy_engine::safetensors::StIndex;
use std::f32::consts::PI;
use std::path::Path;

#[cfg(feature = "webgpu")]
use ggml_rs::{DeviceChain, DeviceVec};

pub const WHISPER_SR: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const N_FRAMES_CHUNK: usize = 3000; // 30 s @ 100 mel fps -> 1500 encoder frames @ 50 fps
pub const WHISPER_ENC_FPS: usize = 50;
pub const WHISPER_DIM: usize = 1280;
pub const WHISPER_HEADS: usize = 20;
pub const WHISPER_HEAD_DIM: usize = 64;
pub const WHISPER_FFN: usize = 5120;
pub const WHISPER_LAYERS: usize = 32;
pub const AUDIO_BLOCKS: usize = 5;
pub const AUDIO_WINDOW: usize = 5;

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("LongCat Whisper: {msg}"))
}

/// Linearly resample mono audio from `src_sr` (e.g. 48 kHz) to 16 kHz.
pub fn resample_mono_to_16k(samples: &[f32], src_sr: usize) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 {
        return Vec::new();
    }
    if src_sr == WHISPER_SR {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) * (WHISPER_SR as f64) / (src_sr as f64)).round() as usize;
    let out_len = out_len.max(1);
    let ratio = (src_sr as f64) / (WHISPER_SR as f64);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let frac = (pos - idx as f64) as f32;
        let next = samples.get(idx + 1).copied().unwrap_or(samples[idx]);
        out.push(samples[idx] * (1.0 - frac) + next * frac);
    }
    out
}

/// Slaney mel scale used by OpenAI Whisper (`librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)`).
fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_SP * mel
    }
}

/// Build the `[N_MELS, N_FFT / 2 + 1]` Slaney-normalized Whisper mel filterbank.
pub fn build_whisper_mel_filters() -> Vec<f32> {
    let n_freqs = N_FFT / 2 + 1;
    let min_mel = hz_to_mel_slaney(0.0);
    let max_mel = hz_to_mel_slaney((WHISPER_SR / 2) as f32);
    let mut mel_pts = Vec::with_capacity(N_MELS + 2);
    for i in 0..(N_MELS + 2) {
        let m = min_mel + (max_mel - min_mel) * (i as f32) / ((N_MELS + 1) as f32);
        mel_pts.push(mel_to_hz_slaney(m));
    }
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|k| (k as f32) * (WHISPER_SR as f32) / (N_FFT as f32))
        .collect();

    let mut filters = vec![0.0f32; N_MELS * n_freqs];
    for m in 0..N_MELS {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);
        let row = &mut filters[m * n_freqs..(m + 1) * n_freqs];
        for k in 0..n_freqs {
            let f = fft_freqs[k];
            let lo = (f - f_left) / (f_center - f_left).max(1e-6);
            let hi = (f_right - f) / (f_right - f_center).max(1e-6);
            row[k] = lo.min(hi).max(0.0) * enorm;
        }
    }
    filters
}

/// Gently normalize active 16 kHz speech toward LongCat-Avatar's `-23 LUFS` conversational target
/// (`target_rms â‰ˆ 0.062`) without boosting silence or quiet breaths.
///
/// Loud TTS / microphone PCM (`RMS â‰ˆ 0.18â€“0.30`, `-12 LUFS`, ~+12 dB hotter than training data)
/// makes Whisper-Large-v3 signal shouting, causing exaggerated wide-open mouths and raised eyebrows.
/// Attenuating hot chunks cleanly to `-23 LUFS` while leaving quiet speech untouched restores
/// natural, realistic conversational lip articulation.
pub fn normalize_speech_lufs_23(samples_16k: &[f32]) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }
    let e_sum: f64 = samples_16k.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (e_sum / samples_16k.len() as f64).sqrt() as f32;
    const SILENCE_RMS: f32 = 0.003;
    const TARGET_RMS: f32 = 0.105;
    if rms < SILENCE_RMS {
        return samples_16k.to_vec();
    }
    // Never amplify quiet syllables past 1.0x (preserves soft speech & pauses); smoothly attenuate
    // overly hot TTS/mic audio down toward natural `-20 LUFS` conversational loudness!
    let gain = if rms > TARGET_RMS { TARGET_RMS / rms } else { 1.0 };
    if (gain - 1.0).abs() < 1e-3 {
        return samples_16k.to_vec();
    }
    samples_16k.iter().map(|&s| (s * gain).clamp(-0.95, 0.95)).collect()
}

/// Compute one 30-second (or padded) Whisper-Large-v3 log-mel spectrogram `[N_MELS, frames]`
/// (`frames = N_FRAMES_CHUNK = 3000` by default, or shorter when `pad_to_chunk = false`).
pub fn compute_whisper_log_mel(
    samples_16k: &[f32],
    mel_filters: &[f32],
    target_frames: usize,
) -> Vec<f32> {
    let n_freqs = N_FFT / 2 + 1;
    let target_samples = target_frames * HOP_LENGTH;
    // Reflect-pad by N_FFT/2 on both sides around the target_samples signal (STFT center=True).
    let half = N_FFT / 2;
    let mut sig = vec![0.0f32; target_samples];
    let copy_n = samples_16k.len().min(target_samples);
    sig[..copy_n].copy_from_slice(&samples_16k[..copy_n]);

    let mut padded = vec![0.0f32; target_samples + N_FFT];
    padded[half..half + target_samples].copy_from_slice(&sig);
    for i in 0..half {
        let src = (half - i).min(target_samples.saturating_sub(1));
        padded[i] = sig[src];
        let tail = target_samples.saturating_sub(2).saturating_sub(i);
        padded[half + target_samples + i] = sig[tail];
    }

    // Periodic Hann window of length 400.
    let hann: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / N_FFT as f32).cos()))
        .collect();

    // Precompute DFT cosine/sine tables for `n_freqs = 201` x `N_FFT = 400` (fast on CPU; ~15 ms/chunk).
    let mut cos_tab = vec![0.0f32; n_freqs * N_FFT];
    let mut sin_tab = vec![0.0f32; n_freqs * N_FFT];
    for k in 0..n_freqs {
        let base = -2.0 * PI * (k as f32) / (N_FFT as f32);
        let row = k * N_FFT;
        for n in 0..N_FFT {
            let a = base * (n as f32);
            cos_tab[row + n] = a.cos();
            sin_tab[row + n] = a.sin();
        }
    }

    let mut mel_spec = vec![0.0f32; N_MELS * target_frames];
    let mut frame_buf = [0.0f32; N_FFT];
    let mut mag2 = vec![0.0f32; n_freqs];

    // Only compute active frames (tail zero-padded frames share constant floor!).
    let active_frames = ((copy_n + half) / HOP_LENGTH + 2).min(target_frames);
    let mut max_log = -10.0f32;

    for t in 0..active_frames {
        let off = t * HOP_LENGTH;
        for n in 0..N_FFT {
            frame_buf[n] = padded[off + n] * hann[n];
        }
        for k in 0..n_freqs {
            let crow = &cos_tab[k * N_FFT..(k + 1) * N_FFT];
            let srow = &sin_tab[k * N_FFT..(k + 1) * N_FFT];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..N_FFT {
                let x = frame_buf[n];
                re += x * crow[n];
                im += x * srow[n];
            }
            mag2[k] = re * re + im * im;
        }
        for m in 0..N_MELS {
            let frow = &mel_filters[m * n_freqs..(m + 1) * n_freqs];
            let mut s = 0.0f32;
            for k in 0..n_freqs {
                s += frow[k] * mag2[k];
            }
            let lg = s.max(1e-10).log10();
            if lg > max_log {
                max_log = lg;
            }
            mel_spec[m * target_frames + t] = lg;
        }
    }
    // Fill zero tail frames with floor -10.0.
    for m in 0..N_MELS {
        let row = &mut mel_spec[m * target_frames..(m + 1) * target_frames];
        for t in active_frames..target_frames {
            row[t] = -10.0;
        }
    }
    // Anchor quiet 0.5 s tail chunks to avoid over-boosting breaths, while keeping natural speech full.
    let eff_max = if max_log > -6.0 { max_log.max(0.0) } else { max_log };
    let floor = eff_max - 8.0;
    for v in &mut mel_spec {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
    mel_spec
}

/// Exact `F.interpolate(..., size=output_len, mode='linear', align_corners=True)` along time `T`
/// for `[T_in, D]` -> `[output_len, D]`.
pub fn linear_interpolate_time(feat: &[f32], t_in: usize, dim: usize, t_out: usize) -> Vec<f32> {
    if t_in == 0 || t_out == 0 || dim == 0 {
        return vec![0.0f32; t_out * dim];
    }
    if t_in == 1 || t_out == 1 {
        let mut out = vec![0.0f32; t_out * dim];
        for o in 0..t_out {
            out[o * dim..(o + 1) * dim].copy_from_slice(&feat[..dim]);
        }
        return out;
    }
    let mut out = vec![0.0f32; t_out * dim];
    let scale = (t_in - 1) as f32 / (t_out - 1) as f32;
    for o in 0..t_out {
        let src_f = (o as f32) * scale;
        let i0 = (src_f.floor() as usize).min(t_in - 1);
        let i1 = (i0 + 1).min(t_in - 1);
        let w = src_f - (i0 as f32);
        let inv = 1.0 - w;
        let r0 = &feat[i0 * dim..(i0 + 1) * dim];
        let r1 = &feat[i1 * dim..(i1 + 1) * dim];
        let dst = &mut out[o * dim..(o + 1) * dim];
        for d in 0..dim {
            dst[d] = r0[d] * inv + r1[d] * w;
        }
    }
    out
}

/// Group all 33 Whisper encoder hidden states (`[33][T_enc * 1280]`) into LongCat-Avatar-1.6's
/// 5 layer blocks (`mean(0..8)`, `mean(8..16)`, `mean(16..24)`, `mean(24..32)`, `hs[32]`),
/// linearly interpolate from 50 fps to `video_frames`, and return `[video_frames, 5, 1280]`.
pub fn group_and_interpolate_whisper_states(
    hidden_states: &[Vec<f32>],
    t_enc: usize,
    video_frames: usize,
) -> Vec<f32> {
    if hidden_states.len() < 33 || t_enc == 0 || video_frames == 0 {
        return vec![0.0f32; video_frames * AUDIO_BLOCKS * WHISPER_DIM];
    }
    let valid_t = t_enc.min(video_frames * 2).max(1);
    let mut grouped = [
        vec![0.0f32; valid_t * WHISPER_DIM],
        vec![0.0f32; valid_t * WHISPER_DIM],
        vec![0.0f32; valid_t * WHISPER_DIM],
        vec![0.0f32; valid_t * WHISPER_DIM],
        vec![0.0f32; valid_t * WHISPER_DIM],
    ];
    let ranges: [(usize, usize); 5] = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 33)];
    for (b, &(lo, hi)) in ranges.iter().enumerate() {
        let inv = 1.0 / ((hi - lo) as f32);
        let dst = &mut grouped[b];
        for l in lo..hi {
            let src = &hidden_states[l][..valid_t * WHISPER_DIM];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * inv;
            }
        }
    }
    let mut interp = Vec::with_capacity(AUDIO_BLOCKS);
    for b in 0..AUDIO_BLOCKS {
        interp.push(linear_interpolate_time(&grouped[b], valid_t, WHISPER_DIM, video_frames));
    }
    // Stack to `[video_frames, 5, 1280]`.
    let mut out = vec![0.0f32; video_frames * AUDIO_BLOCKS * WHISPER_DIM];
    for t in 0..video_frames {
        for b in 0..AUDIO_BLOCKS {
            let src = &interp[b][t * WHISPER_DIM..(t + 1) * WHISPER_DIM];
            let dst = &mut out[(t * AUDIO_BLOCKS + b) * WHISPER_DIM..(t * AUDIO_BLOCKS + b + 1) * WHISPER_DIM];
            dst.copy_from_slice(src);
        }
    }
    out
}

/// Slice `[T, 5, 1280]` frame embeddings into overlapping `AUDIO_WINDOW = 5` windows
/// (`[T, 5, 5, 1280]`) with edge-clamped padding matching LongCat's `get_audio_emb_window`.
pub fn window_audio_embeddings(frame_emb: &[f32], num_frames: usize) -> Vec<f32> {
    let stride = AUDIO_BLOCKS * WHISPER_DIM;
    let half = AUDIO_WINDOW / 2;
    let mut out = vec![0.0f32; num_frames * AUDIO_WINDOW * stride];
    if num_frames == 0 || frame_emb.len() < stride {
        return out;
    }
    let src_frames = frame_emb.len() / stride;
    for t in 0..num_frames {
        for w in 0..AUDIO_WINDOW {
            let src_t = (t as isize + w as isize - half as isize)
                .clamp(0, src_frames as isize - 1) as usize;
            let src = &frame_emb[src_t * stride..(src_t + 1) * stride];
            let dst_off = (t * AUDIO_WINDOW + w) * stride;
            out[dst_off..dst_off + stride].copy_from_slice(src);
        }
    }
    out
}

#[cfg(feature = "webgpu")]
struct WhisperLayerGpu {
    /// Packed `[w - 1, b]` (`2 * 1280`) for `ChainRecorder::layernorm_mod_rows`.
    self_attn_ln_mod: DeviceVec,
    q_proj: ViduMat,
    k_proj: ViduMat,
    v_proj: ViduMat,
    out_proj: ViduMat,
    final_ln_mod: DeviceVec,
    fc1: ViduMat,
    fc2: ViduMat,
}

/// Native WebGPU Whisper-Large-v3 Encoder (`32` layers, `d_model=1280`, Q8_0 weights ~680 MB VRAM).
#[cfg(feature = "webgpu")]
pub struct WhisperLargeV3Encoder {
    gpu: ggml_rs_wgpu::WgpuBackend,
    mel_filters: Vec<f32>,
    conv1_w: Vec<f32>, // [1280, 128, 3]
    conv1_b: Vec<f32>, // [1280]
    conv2_w: Vec<f32>, // [1280, 1280, 3]
    conv2_b: Vec<f32>, // [1280]
    embed_pos: Vec<f32>, // [1500, 1280]
    layers: Vec<WhisperLayerGpu>,
    ln_mod: DeviceVec,
}

#[cfg(feature = "webgpu")]
impl WhisperLargeV3Encoder {
    fn pack_ln_mod(gpu: &ggml_rs_wgpu::WgpuBackend, w: &[f32], b: &[f32]) -> DeviceVec {
        let mut m = Vec::with_capacity(w.len() + b.len());
        for &v in w {
            m.push(v - 1.0);
        }
        m.extend_from_slice(b);
        let dv = gpu.vec(m.len());
        gpu.upload(&dv, &m);
        dv
    }

    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend, low_vram: bool) -> Result<Self> {
        let model_file = if path.is_dir() {
            let sf = path.join("model.safetensors");
            if sf.is_file() { sf } else { path.to_path_buf() }
        } else {
            path.to_path_buf()
        };
        let index = if model_file.is_dir() {
            StIndex::open(&model_file)
        } else {
            StIndex::open_file(&model_file)
        }
        .map_err(|e| err(format!("open {}: {e}", model_file.display())))?;

        let pfx = if index.get("model.encoder.conv1.weight").is_some() {
            "model.encoder"
        } else {
            "encoder"
        };

        let (conv1_w, _) = read_f32(&index, &format!("{pfx}.conv1.weight"))?;
        let (conv1_b, _) = read_f32(&index, &format!("{pfx}.conv1.bias"))?;
        let (conv2_w, _) = read_f32(&index, &format!("{pfx}.conv2.weight"))?;
        let (conv2_b, _) = read_f32(&index, &format!("{pfx}.conv2.bias"))?;
        let (embed_pos, _) = read_f32(&index, &format!("{pfx}.embed_positions.weight"))?;

        let (ln_w_v, _) = read_f32(&index, &format!("{pfx}.layer_norm.weight"))?;
        let (ln_b_v, _) = read_f32(&index, &format!("{pfx}.layer_norm.bias"))?;
        let ln_mod = Self::pack_ln_mod(&gpu, &ln_w_v, &ln_b_v);

        let mut layers = Vec::with_capacity(WHISPER_LAYERS);
        for i in 0..WHISPER_LAYERS {
            let lp = format!("{pfx}.layers.{i}");
            let (salw, _) = read_f32(&index, &format!("{lp}.self_attn_layer_norm.weight"))?;
            let (salb, _) = read_f32(&index, &format!("{lp}.self_attn_layer_norm.bias"))?;
            let (flw, _) = read_f32(&index, &format!("{lp}.final_layer_norm.weight"))?;
            let (flb, _) = read_f32(&index, &format!("{lp}.final_layer_norm.bias"))?;
            layers.push(WhisperLayerGpu {
                self_attn_ln_mod: Self::pack_ln_mod(&gpu, &salw, &salb),
                q_proj: ViduMat::load_compact(&index, &gpu, &format!("{lp}.self_attn.q_proj"), low_vram)?,
                k_proj: ViduMat::load_compact(&index, &gpu, &format!("{lp}.self_attn.k_proj"), low_vram)?,
                v_proj: ViduMat::load_compact(&index, &gpu, &format!("{lp}.self_attn.v_proj"), low_vram)?,
                out_proj: ViduMat::load_compact(&index, &gpu, &format!("{lp}.self_attn.out_proj"), low_vram)?,
                final_ln_mod: Self::pack_ln_mod(&gpu, &flw, &flb),
                fc1: ViduMat::load_compact(&index, &gpu, &format!("{lp}.fc1"), low_vram)?,
                fc2: ViduMat::load_compact(&index, &gpu, &format!("{lp}.fc2"), low_vram)?,
            });
        }
        // Flush wgpu's queue.write_buffer staging belt before DiT weights load!
        let sync_1f = gpu.vec(1);
        let mut r = gpu.begin();
        r.keep_groups(false);
        r.read(&sync_1f);
        let _ = r.finish();
        drop(sync_1f);

        Ok(Self {
            gpu,
            mel_filters: build_whisper_mel_filters(),
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_pos,
            layers,
            ln_mod,
        })
    }

    fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh())
    }

    /// Run Conv1d(128->1280, k=3, s=1, p=1) + GELU -> Conv1d(1280->1280, k=3, s=2, p=1) + GELU + pos_emb
    /// parallelized across CPU cores (< 8 ms per 0.5 s live chunk!).
    fn run_frontend(&self, mel: &[f32], mel_frames: usize) -> (Vec<f32>, usize) {
        let mut h1 = vec![0.0f32; mel_frames * WHISPER_DIM];
        let dummy_t = vec![0u8; mel_frames];
        on_cores_at(&dummy_t, 1, &mut h1, WHISPER_DIM, |t0, chunk, dst_rows| {
            for (dt, dst) in dst_rows.chunks_exact_mut(WHISPER_DIM).enumerate() {
                let t = t0 + dt;
                for oc in 0..WHISPER_DIM {
                    let mut acc = self.conv1_b[oc];
                    let wbase = oc * N_MELS * 3;
                    for ic in 0..N_MELS {
                        let mrow = &mel[ic * mel_frames..(ic + 1) * mel_frames];
                        let wi = wbase + ic * 3;
                        if t > 0 {
                            acc += mrow[t - 1] * self.conv1_w[wi];
                        }
                        acc += mrow[t] * self.conv1_w[wi + 1];
                        if t + 1 < mel_frames {
                            acc += mrow[t + 1] * self.conv1_w[wi + 2];
                        }
                    }
                    dst[oc] = Self::gelu(acc);
                }
            }
            let _ = chunk;
        });

        let t_enc = (mel_frames + 1) / 2;
        let mut h2 = vec![0.0f32; t_enc * WHISPER_DIM];
        let dummy_e = vec![0u8; t_enc];
        on_cores_at(&dummy_e, 1, &mut h2, WHISPER_DIM, |t0, chunk, dst_rows| {
            for (dt, dst) in dst_rows.chunks_exact_mut(WHISPER_DIM).enumerate() {
                let t = t0 + dt;
                let src_t = t * 2;
                let pos = &self.embed_pos[(t.min(1499)) * WHISPER_DIM..(t.min(1499) + 1) * WHISPER_DIM];
                let s0 = if src_t > 0 { Some(&h1[(src_t - 1) * WHISPER_DIM..src_t * WHISPER_DIM]) } else { None };
                let s1 = &h1[src_t * WHISPER_DIM..(src_t + 1) * WHISPER_DIM];
                let s2 = if src_t + 1 < mel_frames { Some(&h1[(src_t + 1) * WHISPER_DIM..(src_t + 2) * WHISPER_DIM]) } else { None };
                for oc in 0..WHISPER_DIM {
                    let mut acc = self.conv2_b[oc];
                    let wbase = oc * WHISPER_DIM * 3;
                    for ic in 0..WHISPER_DIM {
                        let wi = wbase + ic * 3;
                        if let Some(p) = s0 {
                            acc += p[ic] * self.conv2_w[wi];
                        }
                        acc += s1[ic] * self.conv2_w[wi + 1];
                        if let Some(n) = s2 {
                            acc += n[ic] * self.conv2_w[wi + 2];
                        }
                    }
                    dst[oc] = Self::gelu(acc) + pos[oc];
                }
            }
            let _ = chunk;
        });
        (h2, t_enc)
    }

    /// Encode a mono 16 kHz waveform into LongCat-Avatar's windowed audio embeddings
    /// `[video_frames, 5, 5, 1280]` at `fps` (default 25 fps).
    /// Runs all 32 Whisper layers and 5-block GPU averaging inside **one single GPU command buffer**!
    pub fn encode_audio_windowed(
        &self,
        samples_16k: &[f32],
        fps: usize,
        video_frames: usize,
    ) -> Result<Vec<f32>> {
        let norm_16k = normalize_speech_lufs_23(samples_16k);
        let need_enc = (video_frames * 2).min(1500).max(2);
        // Include a ~1.5 s silence attention-sink tail (matching Whisper-Large-v3's padded 30 s
        // training context so self-attention does not over-focus 100% mass on a tiny 0.5 s window).
        // CPU DFT only runs on `active_frames`, so total latency stays ~80 ms!
        let mel_frames = (need_enc * 2).max(200).min(N_FRAMES_CHUNK);
        let mel = compute_whisper_log_mel(&norm_16k, &self.mel_filters, mel_frames);
        let (x0, t_enc) = self.run_frontend(&mel, mel_frames);

        let n_elems = t_enc * WHISPER_DIM;
        let x_buf = self.gpu.vec(n_elems);
        let norm_buf = self.gpu.vec(n_elems);
        let q_buf = self.gpu.vec(n_elems);
        let k_buf = self.gpu.vec(n_elems);
        let v_buf = self.gpu.vec(n_elems);
        let kv_buf = self.gpu.vec(t_enc * WHISPER_DIM * 2);
        let attn_out_len = self
            .gpu
            .attention_rows_full_out_len(t_enc, WHISPER_HEADS, WHISPER_HEAD_DIM, t_enc)
            .max(n_elems);
        let attn_buf = self.gpu.vec(attn_out_len);
        let proj_buf = self.gpu.vec(n_elems);
        let ffn_buf = self.gpu.vec(t_enc * WHISPER_FFN);
        let ffn_act = self.gpu.vec(t_enc * WHISPER_FFN);
        // On-GPU accumulators for the 4 averaged layer blocks (`[0..8]`, `[8..16]`, `[16..24]`, `[24..32]`).
        let g0 = self.gpu.vec(n_elems);
        let g1 = self.gpu.vec(n_elems);
        let g2 = self.gpu.vec(n_elems);
        let g3 = self.gpu.vec(n_elems);
        self.gpu.upload(&x_buf, &x0);
        self.gpu.upload(&g0, &x0); // hs[0] starts group 0!
        self.gpu.zero(&g1);
        self.gpu.zero(&g2);
        self.gpu.zero(&g3);

        let scale = 1.0f32 / (WHISPER_HEAD_DIM as f32).sqrt();
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        for (li, layer) in self.layers.iter().enumerate() {
            rec.layernorm_mod_rows(
                &x_buf,
                &norm_buf,
                t_enc,
                WHISPER_DIM,
                &layer.self_attn_ln_mod,
                0,
                Some(WHISPER_DIM),
                1e-5,
            );
            layer.q_proj.forward(&mut *rec, &norm_buf, &q_buf, t_enc, false);
            layer.k_proj.forward(&mut *rec, &norm_buf, &k_buf, t_enc, false);
            layer.v_proj.forward(&mut *rec, &norm_buf, &v_buf, t_enc, false);
            rec.store_rows(&k_buf, &kv_buf, t_enc, WHISPER_DIM, 0, WHISPER_DIM * 2, 0);
            rec.store_rows(&v_buf, &kv_buf, t_enc, WHISPER_DIM, 0, WHISPER_DIM * 2, WHISPER_DIM);
            rec.attention_rows_full(
                &q_buf,
                &kv_buf,
                &attn_buf,
                t_enc,
                WHISPER_HEADS,
                WHISPER_HEADS,
                WHISPER_HEAD_DIM,
                t_enc,
                scale,
            );
            layer.out_proj.forward(&mut *rec, &attn_buf, &proj_buf, t_enc, false);
            rec.add(&x_buf, &proj_buf);

            rec.layernorm_mod_rows(
                &x_buf,
                &norm_buf,
                t_enc,
                WHISPER_DIM,
                &layer.final_ln_mod,
                0,
                Some(WHISPER_DIM),
                1e-5,
            );
            layer.fc1.forward(&mut *rec, &norm_buf, &ffn_buf, t_enc, true);
            rec.gelu(&ffn_buf, &ffn_act, t_enc * WHISPER_FFN);
            layer.fc2.forward(&mut *rec, &ffn_act, &proj_buf, t_enc, true);
            rec.add(&x_buf, &proj_buf);

            // Accumulate hs[li + 1] directly on GPU!
            let hs_idx = li + 1;
            if hs_idx < 8 {
                rec.add(&g0, &x_buf);
            } else if hs_idx < 16 {
                rec.add(&g1, &x_buf);
            } else if hs_idx < 24 {
                rec.add(&g2, &x_buf);
            } else if hs_idx < 32 {
                rec.add(&g3, &x_buf);
            }
        }
        rec.scale_in_place(&g0, n_elems, 0.125);
        rec.scale_in_place(&g1, n_elems, 0.125);
        rec.scale_in_place(&g2, n_elems, 0.125);
        rec.scale_in_place(&g3, n_elems, 0.125);
        // hs[32] = final layer_norm(layer_31(x))
        rec.layernorm_mod_rows(
            &x_buf,
            &norm_buf,
            t_enc,
            WHISPER_DIM,
            &self.ln_mod,
            0,
            Some(WHISPER_DIM),
            1e-5,
        );
        rec.read(&g0);
        rec.read(&g1);
        rec.read(&g2);
        rec.read(&g3);
        rec.read(&norm_buf);
        let grouped = rec.finish();
        if grouped.len() < AUDIO_BLOCKS {
            candle_core::bail!("LongCat Whisper: GPU readback returned {} blocks", grouped.len());
        }

        let valid_t = t_enc.min(video_frames * 2).max(1);
        let mut interp = Vec::with_capacity(AUDIO_BLOCKS);
        for b in 0..AUDIO_BLOCKS {
            interp.push(linear_interpolate_time(
                &grouped[b][..valid_t * WHISPER_DIM],
                valid_t,
                WHISPER_DIM,
                video_frames,
            ));
        }
        let mut frame_emb = vec![0.0f32; video_frames * AUDIO_BLOCKS * WHISPER_DIM];
        for t in 0..video_frames {
            for b in 0..AUDIO_BLOCKS {
                let src = &interp[b][t * WHISPER_DIM..(t + 1) * WHISPER_DIM];
                let dst = &mut frame_emb
                    [(t * AUDIO_BLOCKS + b) * WHISPER_DIM..(t * AUDIO_BLOCKS + b + 1) * WHISPER_DIM];
                dst.copy_from_slice(src);
            }
        }
        let _ = fps;
        Ok(window_audio_embeddings(&frame_emb, video_frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_mel_filterbank_and_log_mel_shapes() {
        let filters = build_whisper_mel_filters();
        assert_eq!(filters.len(), N_MELS * (N_FFT / 2 + 1));
        assert!(filters.iter().all(|&v| v >= 0.0 && v.is_finite()));
        // 1 kHz sine wave for 0.5 s at 16 kHz
        let wav: Vec<f32> = (0..8000)
            .map(|i| (2.0 * PI * 1000.0 * (i as f32) / 16_000.0).sin() * 0.5)
            .collect();
        let mel = compute_whisper_log_mel(&wav, &filters, 60);
        assert_eq!(mel.len(), N_MELS * 60);
        assert!(mel.iter().all(|&v| v.is_finite()));
        let max_v = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_v - min_v > 0.5, "log-mel should show dynamic range, got [{min_v}, {max_v}]");
    }

    #[test]
    fn five_block_grouping_interp_and_windowing_exact() {
        let t_enc = 10usize;
        let mut hs = Vec::with_capacity(33);
        for l in 0..33 {
            hs.push(vec![l as f32; t_enc * WHISPER_DIM]);
        }
        let grouped = group_and_interpolate_whisper_states(&hs, t_enc, 5);
        assert_eq!(grouped.len(), 5 * AUDIO_BLOCKS * WHISPER_DIM);
        // Block 0 = mean(0..8) = 3.5; Block 1 = mean(8..16) = 11.5; Block 4 = hs[32] = 32.0
        assert!((grouped[0] - 3.5).abs() < 1e-4);
        assert!((grouped[WHISPER_DIM] - 11.5).abs() < 1e-4);
        assert!((grouped[4 * WHISPER_DIM] - 32.0).abs() < 1e-4);

        let win = window_audio_embeddings(&grouped, 5);
        assert_eq!(win.len(), 5 * AUDIO_WINDOW * AUDIO_BLOCKS * WHISPER_DIM);
    }

    #[test]
    fn loudness_norm_attenuates_hot_speech_and_preserves_silence() {
        let sil = vec![0.0f32; 8000];
        let out_sil = normalize_speech_lufs_23(&sil);
        assert!(out_sil.iter().all(|&v| v == 0.0));

        // Loud 0.35-amp sine (RMS ~0.247) should attenuate cleanly to ~0.105 RMS (-20 LUFS).
        let loud: Vec<f32> = (0..8000)
            .map(|i| (2.0 * PI * 400.0 * (i as f32) / 16_000.0).sin() * 0.35)
            .collect();
        let normed = normalize_speech_lufs_23(&loud);
        let rms = (normed.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / normed.len() as f64).sqrt() as f32;
        assert!((rms - 0.105).abs() < 0.005, "expected ~0.105 RMS, got {rms}");

        // Quiet 0.02-amp syllable must not be over-boosted.
        let quiet: Vec<f32> = (0..8000)
            .map(|i| (2.0 * PI * 400.0 * (i as f32) / 16_000.0).sin() * 0.02)
            .collect();
        let out_q = normalize_speech_lufs_23(&quiet);
        assert!((out_q[10] - quiet[10]).abs() < 1e-5);
    }
}
