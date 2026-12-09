//! MiniMax-H3 native 32 kHz stereo audio VAE (DAC encoder + BigVGAN decoder) in pure F32.
//!
//! Matches `comfy/ldm/minimax/audio_vae.py` and `stable-diffusion.cpp`'s `minimax_h3_audio_vae.hpp` 1:1:
//! - Latent shape: `[32, 2, audio_t]` at 40 Hz (`800` samples per latent frame at 32 kHz).
//! - Normalized per channel with stored `latents_mean` / `latents_std`:
//!   - encode: `(z - mean) / std` (posterior mean via `mean_proj`, no sampling)
//!   - decode: `z * std + mean`
//! - Encoder (per stereo channel independently):
//!   - `encoder.block.0`: `Conv1d(1 -> 64, k=7, pad=3)`
//!   - 5 DAC `EncoderBlock`s with strides `[2, 4, 4, 5, 5]` (product = 800), each with
//!     3 `ResidualUnit`s (`k=7`, dilations `[1, 3, 9]`, linear-scale `Snake1d`) + downsampling `Conv1d(k=2s, s, ceil(s/2))`
//!   - `encoder.block.6` (`Snake1d`) -> `encoder.block.7` (`Conv1d(2048 -> 2048, k=3, pad=1)`)
//!   - `pre_block` (`AttnProjection`: 8-head causal attention, head mean + 256->32 avg pool, GeGLU tanh MLP)
//!   - `mean_proj`: `Conv1d(32 -> 32, k=1)`.
//! - Decoder (per stereo channel independently):
//!   - `dec_in_proj`: `Conv1d(32 -> 2048, k=1)`
//!   - `decoder.conv_pre`: `Conv1d(2048 -> 1024, k=7, pad=3)`
//!   - 7 `ConvTranspose1d` upsample stages with rates `[5, 5, 2, 2, 2, 2, 2]` (product = 800)
//!     and kernels `[9, 9, 4, 4, 4, 4, 4]` (`pad = (k - s) / 2`)
//!   - 3 `AudioAMPBlock`s per stage (kernels `[3, 7, 11]`, dilations `[1, 3, 5]`), averaged (`* 1/3`),
//!     each using anti-aliased `Activation1D` (2x Kaiser low-pass upsample -> SnakeBeta -> 2x downsample)
//!   - `decoder.activation_post` -> `decoder.conv_post(8 -> 1, k=7, pad=3, no bias)` -> `clamp(-1, 1)`.

use crate::common::weights::Weights;
use crate::minimax_h3::AUDIO_SAMPLE_RATE;
use candle_core::{DType, Device, Result, Tensor};
use std::collections::HashMap;
use std::path::Path;

/// Samples per 40 Hz audio latent frame at 32 kHz (`2 * 4 * 4 * 5 * 5 = 800`).
pub const AUDIO_HOP_LENGTH: usize = 800;
const ENCODER_RATES: [usize; 5] = [2, 4, 4, 5, 5];
const ENCODER_DILATIONS: [usize; 3] = [1, 3, 9];
const PRE_BLOCK_HEADS: usize = 8;
const PRE_BLOCK_OUT_DIM: usize = 32;
const LAYER_NORM_EPS: f64 = 1e-5;

const UPSAMPLE_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
const RES_KERNELS: [usize; 3] = [3, 7, 11];
const RES_DILATIONS: [usize; 3] = [1, 3, 5];

pub struct MiniMaxH3AudioDecoder {
    w: HashMap<String, Tensor>,
    pub sample_rate: usize,
    /// True if stored SnakeBeta `alpha`/`beta` parameters are log-scale (`exp(alpha)`), matching BigVGAN v2 / LTXV.
    logscale: bool,
}

impl MiniMaxH3AudioDecoder {
    pub fn load(path: &Path) -> Result<Self> {
        let mut store = Weights::open(path)?;
        let prefix = ["", "audio_vae."]
            .into_iter()
            .find(|p| store.has(&format!("{p}dec_in_proj.weight")))
            .ok_or_else(|| candle_core::Error::Msg("MiniMax-H3 audio VAE missing dec_in_proj.weight".into()))?
            .to_string();

        let all_names = store.names();
        let mut w = HashMap::new();
        for full in all_names {
            let Some(rel) = full.strip_prefix(&prefix) else { continue };
            if rel == "latents_mean"
                || rel == "latents_std"
                || rel.starts_with("dec_in_proj.")
                || rel.starts_with("decoder.")
            {
                let t = store.tensor(&full, &Device::Cpu, DType::F32)?;
                w.insert(rel.to_string(), t);
            }
        }
        // `LTXV::Activation1D` uses log-scale SnakeBeta (`exp(alpha)`, `1/(exp(beta)+1e-9)`).
        // Verify presence of required decoder tensors cleanly.
        for req in ["latents_mean", "latents_std", "dec_in_proj.weight", "decoder.conv_pre.weight", "decoder.conv_post.weight"] {
            if !w.contains_key(req) {
                candle_core::bail!("MiniMax-H3 audio VAE missing required tensor {req}");
            }
        }
        Ok(Self {
            w,
            sample_rate: AUDIO_SAMPLE_RATE,
            logscale: true,
        })
    }

    fn get(&self, key: &str) -> Result<&Tensor> {
        self.w
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("MiniMax-H3 audio VAE missing tensor {key}")))
    }

    fn conv1d(&self, x: &Tensor, prefix: &str, padding: usize, dilation: usize) -> Result<Tensor> {
        let wt = self.get(&format!("{prefix}.weight"))?;
        let y = x.conv1d(wt, padding, 1, dilation, 1)?;
        match self.w.get(&format!("{prefix}.bias")) {
            Some(b) => y.broadcast_add(&b.reshape((1, b.dim(0)?, 1))?),
            None => Ok(y),
        }
    }

    /// Anti-aliased `Activation1D`: 2x Kaiser upsample -> SnakeBeta -> 2x Kaiser lowpass downsample.
    fn activation_1d(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let (b, c, t) = x.dims3()?;
        let up = self.get(&format!("{prefix}.upsample.filter"))?;
        let down = self.get(&format!("{prefix}.downsample.lowpass.filter"))?;
        let (ku, kd) = (up.dim(2)?, down.dim(2)?);
        let pad = ku / 2 - 1;
        let (crop_left, crop_right) = (pad * 2 + (ku - 2) / 2, pad * 2 + (ku - 1) / 2);

        let y = (x
            .reshape((b * c, 1, t))?
            .pad_with_same(2, pad, pad)?
            .conv_transpose1d(up, 0, 0, 2, 1, 1)?
            * 2.0)?;
        let len = y.dim(2)?;
        let y = y.narrow(2, crop_left, len - crop_left - crop_right)?.reshape((b, c, 2 * t))?;

        let raw_a = self.get(&format!("{prefix}.act.alpha"))?;
        let raw_b = self.get(&format!("{prefix}.act.beta"))?;
        let (alpha, inv_beta) = if self.logscale {
            (
                raw_a.exp()?.reshape((1, c, 1))?,
                (raw_b.exp()? + 1e-9)?.recip()?.reshape((1, c, 1))?,
            )
        } else {
            (
                raw_a.reshape((1, c, 1))?,
                (raw_b + 1e-9)?.recip()?.reshape((1, c, 1))?,
            )
        };
        let y = (&y + y.broadcast_mul(&alpha)?.sin()?.sqr()?.broadcast_mul(&inv_beta)?)?;

        let (left, right) = (kd / 2 - usize::from(kd % 2 == 0), kd / 2);
        y.reshape((b * c, 1, 2 * t))?
            .pad_with_same(2, left, right)?
            .conv1d(down, 0, 2, 1, 1)?
            .reshape((b, c, t))
    }

    fn amp_block(&self, x: &Tensor, prefix: &str, kernel: usize) -> Result<Tensor> {
        let mut h_acc = x.clone();
        for (i, &d) in RES_DILATIONS.iter().enumerate() {
            let h = self.activation_1d(&h_acc, &format!("{prefix}.activations.{}", i * 2))?;
            let h = self.conv1d(&h, &format!("{prefix}.convs1.{i}"), (kernel * d - d) / 2, d)?;
            let h = self.activation_1d(&h, &format!("{prefix}.activations.{}", i * 2 + 1))?;
            let h = self.conv1d(&h, &format!("{prefix}.convs2.{i}"), kernel / 2, 1)?;
            h_acc = (h_acc + h)?;
        }
        Ok(h_acc)
    }

    fn decode_mono(&self, z_1_32_t: &Tensor) -> Result<Vec<f32>> {
        let mut x = self.conv1d(z_1_32_t, "dec_in_proj", 0, 1)?;
        x = self.conv1d(&x, "decoder.conv_pre", 3, 1)?;
        let nk = RES_KERNELS.len();
        for (i, (&rate, &kernel)) in UPSAMPLE_RATES.iter().zip(&UPSAMPLE_KERNELS).enumerate() {
            let up_w = self.get(&format!("decoder.ups.{i}.0.weight"))?;
            let up_b = self.get(&format!("decoder.ups.{i}.0.bias"))?;
            x = x
                .conv_transpose1d(up_w, (kernel - rate) / 2, 0, rate, 1, 1)?
                .broadcast_add(&up_b.reshape((1, up_b.dim(0)?, 1))?)?;
            let mut sum: Option<Tensor> = None;
            for (j, &rk) in RES_KERNELS.iter().enumerate() {
                let y = self.amp_block(&x, &format!("decoder.resblocks.{}", i * nk + j), rk)?;
                sum = Some(match sum {
                    None => y,
                    Some(acc) => (acc + y)?,
                });
            }
            x = (sum.expect("3 resblocks") / (nk as f64))?;
        }
        x = self.activation_1d(&x, "decoder.activation_post")?;
        x = self.conv1d(&x, "decoder.conv_post", 3, 1)?;
        x = x.clamp(-1.0f32, 1.0f32)?;
        x.flatten_all()?.to_vec1::<f32>()
    }

    /// Decode a DiT audio latent `[32, 2, audio_t]` into interleaved stereo F32 samples at 32 kHz,
    /// trimmed or zero-padded to `target_samples` (`floor(num_frames * 32000 / 24)`).
    pub fn decode_stereo(&self, latent: &[f32], audio_t: usize, target_samples: usize) -> Result<Vec<f32>> {
        if latent.len() != 32 * 2 * audio_t {
            candle_core::bail!(
                "audio latent length {} != 32 * 2 * {audio_t}",
                latent.len()
            );
        }
        let mean = self.get("latents_mean")?.flatten_all()?.to_vec1::<f32>()?;
        let std = self.get("latents_std")?.flatten_all()?.to_vec1::<f32>()?;

        let build_plane = |ch: usize| -> Result<Tensor> {
            let mut plane = vec![0.0f32; 32 * audio_t];
            for ci in 0..32 {
                let m = mean[ci];
                let s = std[ci];
                let src = (ci * 2 + ch) * audio_t;
                let dst = ci * audio_t;
                for t in 0..audio_t {
                    plane[dst + t] = latent[src + t] * s + m;
                }
            }
            Tensor::from_vec(plane, (1, 32, audio_t), &Device::Cpu)
        };
        let z_left = build_plane(0)?;
        let z_right = build_plane(1)?;
        let (left_res, right_res) = std::thread::scope(|s| {
            let r_handle = s.spawn(|| self.decode_mono(&z_right));
            let l_res = self.decode_mono(&z_left);
            let r_res = r_handle
                .join()
                .unwrap_or_else(|_| Err(candle_core::Error::Msg("MiniMax-H3 audio decoder thread panicked".into())));
            (l_res, r_res)
        });
        let ch_waves = [left_res?, right_res?];

        let len = if target_samples > 0 {
            target_samples
        } else {
            ch_waves[0].len().min(ch_waves[1].len())
        };
        let mut interleaved = vec![0.0f32; len * 2];
        for i in 0..len {
            let l = ch_waves[0].get(i).copied().unwrap_or(0.0);
            let r = ch_waves[1].get(i).copied().unwrap_or(0.0);
            if !l.is_finite() || !r.is_finite() {
                candle_core::bail!("nonfinite decoded MiniMax-H3 audio sample at frame {i}");
            }
            interleaved[i * 2] = l;
            interleaved[i * 2 + 1] = r;
        }
        Ok(interleaved)
    }
}

/// DAC-lineage waveform encoder + causal `AttnProjection` posterior head for `MiniMax-H3`.
pub struct MiniMaxH3AudioEncoder {
    w: HashMap<String, Tensor>,
}

impl MiniMaxH3AudioEncoder {
    pub fn load(path: &Path) -> Result<Self> {
        let mut store = Weights::open(path)?;
        let prefix = ["", "audio_vae."]
            .into_iter()
            .find(|p| store.has(&format!("{p}encoder.block.0.weight")))
            .ok_or_else(|| {
                candle_core::Error::Msg(
                    "MiniMax-H3 audio VAE missing encoder.block.0.weight (audio input requires a full audio VAE checkpoint)".into(),
                )
            })?
            .to_string();

        let all_names = store.names();
        let mut w = HashMap::new();
        for full in all_names {
            let Some(rel) = full.strip_prefix(&prefix) else { continue };
            if rel == "latents_mean"
                || rel == "latents_std"
                || rel.starts_with("encoder.")
                || rel.starts_with("pre_block.")
                || rel.starts_with("mean_proj.")
            {
                let t = store.tensor(&full, &Device::Cpu, DType::F32)?;
                w.insert(rel.to_string(), t);
            }
        }
        for req in [
            "latents_mean",
            "latents_std",
            "encoder.block.0.weight",
            "encoder.block.7.weight",
            "pre_block.attn.qkv.weight",
            "pre_block.attn.q_bias",
            "pre_block.attn.v_bias",
            "pre_block.attn.zero_k_bias",
            "pre_block.proj.weight",
            "mean_proj.weight",
        ] {
            if !w.contains_key(req) {
                candle_core::bail!("MiniMax-H3 audio VAE encoder missing required tensor {req}");
            }
        }
        Ok(Self { w })
    }

    fn get(&self, key: &str) -> Result<&Tensor> {
        self.w
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("MiniMax-H3 audio VAE encoder missing tensor {key}")))
    }

    fn conv1d(&self, x: &Tensor, prefix: &str, padding: usize, stride: usize, dilation: usize) -> Result<Tensor> {
        let wt = self.get(&format!("{prefix}.weight"))?;
        let y = x.conv1d(wt, padding, stride, dilation, 1)?;
        match self.w.get(&format!("{prefix}.bias")) {
            Some(b) => y.broadcast_add(&b.reshape((1, b.dim(0)?, 1))?),
            None => Ok(y),
        }
    }

    /// Linear-scale `Snake1d`: `x + sin^2(alpha * x) / (alpha + 1e-9)`.
    fn snake_1d(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let alpha = self.get(&format!("{prefix}.alpha"))?;
        let inv = (alpha + 1e-9)?.recip()?;
        let s = x.broadcast_mul(alpha)?.sin()?.sqr()?;
        x.broadcast_add(&s.broadcast_mul(&inv)?)
    }

    fn residual_unit(&self, x: &Tensor, prefix: &str, dilation: usize) -> Result<Tensor> {
        let pad = 3 * dilation;
        let y = self.snake_1d(x, &format!("{prefix}.block.0"))?;
        let y = self.conv1d(&y, &format!("{prefix}.block.1"), pad, 1, dilation)?;
        let y = self.snake_1d(&y, &format!("{prefix}.block.2"))?;
        let y = self.conv1d(&y, &format!("{prefix}.block.3"), 0, 1, 1)?;
        let xt = x.dim(2)?;
        let yt = y.dim(2)?;
        let skip = if xt > yt {
            let crop = (xt - yt) / 2;
            x.narrow(2, crop, yt)?
        } else {
            x.clone()
        };
        y + skip
    }

    fn encoder_block(&self, x: &Tensor, prefix: &str, stride: usize) -> Result<Tensor> {
        let mut h = x.clone();
        for (di, &dil) in ENCODER_DILATIONS.iter().enumerate() {
            h = self.residual_unit(&h, &format!("{prefix}.block.{di}"), dil)?;
        }
        h = self.snake_1d(&h, &format!("{prefix}.block.3"))?;
        self.conv1d(&h, &format!("{prefix}.block.4"), stride.div_ceil(2), stride, 1)
    }

    fn layer_norm(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let c = x.dim(1)?;
        let mean = x.mean_keepdim(1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(1)?;
        let y = xc.broadcast_div(&(var + LAYER_NORM_EPS)?.sqrt()?)?;
        let y = match self.w.get(&format!("{prefix}.weight")) {
            Some(wt) => y.broadcast_mul(&wt.reshape((1, c))?)?,
            None => y,
        };
        match self.w.get(&format!("{prefix}.bias")) {
            Some(b) => y.broadcast_add(&b.reshape((1, c))?),
            None => Ok(y),
        }
    }

    fn linear_2d(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let wt = self.get(&format!("{prefix}.weight"))?;
        let y = x.matmul(&wt.t()?)?;
        match self.w.get(&format!("{prefix}.bias")) {
            Some(b) => y.broadcast_add(&b.reshape((1, b.dim(0)?))?),
            None => Ok(y),
        }
    }

    fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
        // Exact PyTorch `nn.GELU(approximate="tanh")`: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
        const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
        let x3 = x.sqr()?.mul(x)?;
        let inner = ((x + (x3 * 0.044715)?)? * SQRT_2_OVER_PI)?.tanh()?;
        (x * 0.5)?.mul(&(inner + 1.0)?)
    }

    /// `AttnProjection`: skip `proj(norm3(x))` + 8-head causal attention (mean over heads,
    /// `adaptive_avg_pool1d` 256 -> 32, linear proj) + `GeGluMlp(norm2(x))`.
    fn pre_block(&self, x_1_c_t: &Tensor) -> Result<Tensor> {
        let (_, in_dim, t) = x_1_c_t.dims3()?;
        let head_dim = in_dim / PRE_BLOCK_HEADS;
        if in_dim % PRE_BLOCK_HEADS != 0 || head_dim % PRE_BLOCK_OUT_DIM != 0 {
            candle_core::bail!("unexpected audio encoder latent_dim {in_dim}");
        }
        let x = x_1_c_t.squeeze(0)?.transpose(0, 1)?.contiguous()?; // [T, in_dim]

        let skip = self.linear_2d(&self.layer_norm(&x, "pre_block.norm3")?, "pre_block.proj")?;

        let nx = self.layer_norm(&x, "pre_block.norm1")?;
        let qkv_w = self.get("pre_block.attn.qkv.weight")?;
        let q_b = self.get("pre_block.attn.q_bias")?;
        let k_b = self.get("pre_block.attn.zero_k_bias")?;
        let v_b = self.get("pre_block.attn.v_bias")?;
        let qkv_b = Tensor::cat(&[q_b, k_b, v_b], 0)?.reshape((1, in_dim * 3))?;
        let qkv = nx
            .matmul(&qkv_w.t()?)?
            .broadcast_add(&qkv_b)?
            .reshape((t, 3, PRE_BLOCK_HEADS, head_dim))?;

        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?; // [H, T, D]
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(1, 2)?)? * scale)?; // [H, T, T]
        let mut mask = vec![0.0f32; t * t];
        for i in 0..t {
            for j in (i + 1)..t {
                mask[i * t + j] = f32::NEG_INFINITY;
            }
        }
        let mask_t = Tensor::from_vec(mask, (1, t, t), &Device::Cpu)?;
        scores = scores.broadcast_add(&mask_t)?;
        let smax = scores.max_keepdim(2)?;
        let exps = scores.broadcast_sub(&smax)?.exp()?;
        let probs = exps.broadcast_div(&exps.sum_keepdim(2)?)?;

        let attn_v = probs.matmul(&v)?.mean(0)?; // [T, D]
        let pool_k = head_dim / PRE_BLOCK_OUT_DIM;
        let pooled = attn_v.reshape((t, PRE_BLOCK_OUT_DIM, pool_k))?.mean(2)?; // [T, 32]
        let attn_out = self.linear_2d(&pooled, "pre_block.attn.proj")?;

        let h = (skip + attn_out)?;
        let m_in = self.layer_norm(&self.layer_norm(&h, "pre_block.norm2")?, "pre_block.mlp.norm")?;
        let gate = Self::gelu_tanh(&self.linear_2d(&m_in, "pre_block.mlp.w0")?)?;
        let val = self.linear_2d(&m_in, "pre_block.mlp.w1")?;
        let m_out = self.linear_2d(&gate.mul(&val)?, "pre_block.mlp.w2")?;
        (h + m_out)?.transpose(0, 1)?.unsqueeze(0)?.contiguous() // [1, 32, T]
    }

    fn encode_mono(&self, samples: &[f32]) -> Result<(Vec<f32>, usize)> {
        let len = samples.len();
        let padded_len = len.div_ceil(AUDIO_HOP_LENGTH).max(1) * AUDIO_HOP_LENGTH;
        let mut buf = Vec::with_capacity(padded_len);
        buf.extend_from_slice(samples);
        buf.resize(padded_len, 0.0);

        let mut x = Tensor::from_vec(buf, (1, 1, padded_len), &Device::Cpu)?;
        x = self.conv1d(&x, "encoder.block.0", 3, 1, 1)?;
        for (i, &stride) in ENCODER_RATES.iter().enumerate() {
            x = self.encoder_block(&x, &format!("encoder.block.{}", i + 1), stride)?;
        }
        x = self.snake_1d(&x, "encoder.block.6")?;
        x = self.conv1d(&x, "encoder.block.7", 1, 1, 1)?;
        x = self.pre_block(&x)?;
        x = self.conv1d(&x, "mean_proj", 0, 1, 1)?;
        let t = x.dim(2)?;
        Ok((x.flatten_all()?.to_vec1::<f32>()?, t))
    }

    /// Encode stereo 32 kHz waveforms (in `[-1, 1]`) into normalized DiT audio latents
    /// `[32, 2, audio_t]` (row-major `(ch_lat * 2 + stereo_ch) * audio_t + t`).
    ///
    /// When `left` and `right` are identical (e.g. mono TTS duplicated to stereo), encodes once
    /// and mirrors both stereo planes to cut CPU encoding time in half.
    pub fn encode_stereo(&self, left: &[f32], right: &[f32], target_audio_t: usize) -> Result<Vec<f32>> {
        if target_audio_t == 0 {
            candle_core::bail!("target_audio_t must be positive");
        }
        let target_samples = target_audio_t * AUDIO_HOP_LENGTH;
        let fit = |src: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; target_samples];
            let n = src.len().min(target_samples);
            for i in 0..n {
                out[i] = src[i].clamp(-1.0, 1.0);
            }
            out
        };
        let l_buf = fit(left);
        let r_buf = fit(right);
        let is_mono = l_buf == r_buf;

        let (l_raw, r_raw) = if is_mono {
            let (v, t) = self.encode_mono(&l_buf)?;
            if t != target_audio_t {
                candle_core::bail!("audio VAE encoder returned {t} latent frames (expected {target_audio_t})");
            }
            (v.clone(), v)
        } else {
            let (l_res, r_res) = std::thread::scope(|s| {
                let rh = s.spawn(|| self.encode_mono(&r_buf));
                let lr = self.encode_mono(&l_buf);
                let rr = rh
                    .join()
                    .unwrap_or_else(|_| Err(candle_core::Error::Msg("MiniMax-H3 audio encoder thread panicked".into())));
                (lr, rr)
            });
            let (lv, lt) = l_res?;
            let (rv, rt) = r_res?;
            if lt != target_audio_t || rt != target_audio_t {
                candle_core::bail!(
                    "audio VAE encoder returned ({lt}, {rt}) latent frames (expected {target_audio_t})"
                );
            }
            (lv, rv)
        };

        let mean = self.get("latents_mean")?.flatten_all()?.to_vec1::<f32>()?;
        let std = self.get("latents_std")?.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0.0f32; 32 * 2 * target_audio_t];
        for ci in 0..32 {
            let m = mean[ci];
            let inv_s = 1.0 / std[ci];
            let src_base = ci * target_audio_t;
            let dst_l = (ci * 2) * target_audio_t;
            let dst_r = (ci * 2 + 1) * target_audio_t;
            for t in 0..target_audio_t {
                let vl = (l_raw[src_base + t] - m) * inv_s;
                let vr = (r_raw[src_base + t] - m) * inv_s;
                if !vl.is_finite() || !vr.is_finite() {
                    candle_core::bail!("nonfinite encoded MiniMax-H3 audio latent at ch={ci}, t={t}");
                }
                out[dst_l + t] = vl;
                out[dst_r + t] = vr;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_matches_reference_when_checkpoint_present() {
        // Optional parity smoke test against local 32 kHz stereo audio VAE when installed.
        let path = Path::new("E:/models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors");
        if !path.is_file() {
            return;
        }
        let enc = MiniMaxH3AudioEncoder::load(path).expect("load audio encoder");
        let sr = AUDIO_SAMPLE_RATE as f32;
        let samples = AUDIO_HOP_LENGTH * 8; // 0.2 s -> 8 latent frames
        let left: Vec<f32> = (0..samples)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / sr).sin())
            .collect();
        let lat = enc.encode_stereo(&left, &left, 8).expect("encode mono");
        assert_eq!(lat.len(), 32 * 2 * 8);
        // Mono input produces identical left/right latent planes.
        for ci in 0..32 {
            for t in 0..8 {
                assert_eq!(lat[(ci * 2) * 8 + t], lat[(ci * 2 + 1) * 8 + t]);
            }
        }
        let mean_abs = lat.iter().map(|v| v.abs()).sum::<f32>() / (lat.len() as f32);
        assert!(mean_abs > 0.05 && mean_abs < 5.0, "unexpected normalized latent magnitude: {mean_abs}");
        // Optional exact parity check if golden reference file exists in env.
        if let Ok(ref_path) = std::env::var("OAIY_TEST_H3_AUD_REF") {
            let bytes = std::fs::read(&ref_path).expect("read golden audio latent");
            let golden: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            assert_eq!(golden.len(), lat.len());
            let max_diff = lat
                .iter()
                .zip(&golden)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "audio encoder parity mismatch: max_diff={max_diff}");
        }
    }

    #[test]
    fn decoder_matches_reference_when_checkpoint_present() {
        let path = Path::new("E:/models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors");
        if !path.is_file() {
            return;
        }
        let (Ok(in_path), Ok(out_path)) = (
            std::env::var("OAIY_TEST_H3_AUD_DEC_IN"),
            std::env::var("OAIY_TEST_H3_AUD_DEC_OUT"),
        ) else {
            return;
        };
        let read_f32 = |p: &str| -> Vec<f32> {
            std::fs::read(p)
                .expect("read golden audio file")
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let lat = read_f32(&in_path);
        let golden = read_f32(&out_path);
        let audio_t = lat.len() / (32 * 2);
        let target_samples = golden.len() / 2;
        let dec = MiniMaxH3AudioDecoder::load(path).expect("load audio decoder");
        let got = dec.decode_stereo(&lat, audio_t, target_samples).expect("decode stereo");
        assert_eq!(got.len(), golden.len());
        let max_diff = got
            .iter()
            .zip(&golden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rms_diff = (got
            .iter()
            .zip(&golden)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (got.len() as f32))
            .sqrt();
        assert!(
            max_diff < 1e-3 && rms_diff < 1e-4,
            "audio decoder parity mismatch: max_diff={max_diff}, rms_diff={rms_diff}"
        );
    }
}
