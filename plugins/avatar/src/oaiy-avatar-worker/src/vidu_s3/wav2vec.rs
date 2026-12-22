//! Native Rust `facebook/wav2vec2-base-960h` speech encoder for Vidu-S3 Avatar conditioning.
//!
//! Resamples input audio to 16 kHz mono, pads to match the 50 Hz audio-latent grid, applies
//! zero-mean unit-variance feature normalization, runs the 7-layer Conv1d feature extractor,
//! feature projection (512 -> 768), grouped convolutional positional embedding (`k=128, groups=16`),
//! and 12-layer post-LayerNorm Transformer (`hidden=768, 12 heads, FFN=3072, GELU`) to produce
//! `[T_audio, 768]` speech features aligned 1:1 with the 50 Hz DAC latents.

use super::dac::sinc_resample;
use super::weights::read_f32;
use candle_core::{DType, Device, Result, Tensor, D};
use oaiy_engine::safetensors::StIndex;
use std::path::Path;

const WAV2VEC_RATE: usize = 16_000;
const TOKEN_RATE: f64 = 50.0;
const CONV_KERNELS: [usize; 7] = [10, 3, 3, 3, 3, 2, 2];
const CONV_STRIDES: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];
const NUM_LAYERS: usize = 12;
const HIDDEN: usize = 768;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const LN_EPS: f64 = 1e-5;

fn feature_output_len(mut len: usize) -> usize {
    for (&k, &s) in CONV_KERNELS.iter().zip(&CONV_STRIDES) {
        if len < k {
            return 0;
        }
        len = (len - k) / s + 1;
    }
    len
}

fn pad_audio_to_feature_len(audio: &[f32], target_len: usize) -> Vec<f32> {
    let cur = feature_output_len(audio.len());
    if cur >= target_len {
        return audio.to_vec();
    }
    let mut lo = audio.len();
    let stride0 = CONV_STRIDES[0];
    let mut hi = lo + (target_len - cur) * stride0;
    while feature_output_len(hi) < target_len {
        hi += stride0;
    }
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if feature_output_len(mid) >= target_len {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut out = Vec::with_capacity(hi);
    out.extend_from_slice(audio);
    out.resize(hi, 0.0);
    out
}

/// Zero-mean unit-variance normalization matching `Wav2Vec2FeatureExtractor`.
fn normalize_waveform(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv_std = 1.0 / (var + 1e-7).sqrt();
    for v in x.iter_mut() {
        *v = ((*v as f64 - mean) * inv_std) as f32;
    }
}

fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps)?.sqrt()?;
    xc.broadcast_div(&inv)?.broadcast_mul(w)?.broadcast_add(b)
}

/// GroupNorm with `num_groups = C` (InstanceNorm over time per channel, `wav2vec2` conv layer 0).
fn group_norm_channels(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    // x: [1, C, T]
    let mean = x.mean_keepdim(2)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(2)?;
    let inv = (var + eps)?.sqrt()?;
    let c = x.dim(1)?;
    let w = w.reshape((1, c, 1))?;
    let b = b.reshape((1, c, 1))?;
    xc.broadcast_div(&inv)?.broadcast_mul(&w)?.broadcast_add(&b)
}

struct Linear {
    wt: Tensor, // pre-transposed contiguous [in_dim, out_dim]
    b: Tensor,
    out_dim: usize,
}

impl Linear {
    fn load(index: &StIndex, prefix: &str) -> Result<Self> {
        let (wv, wsh) = read_f32(index, &format!("{prefix}.weight"))?;
        let (bv, bsh) = read_f32(index, &format!("{prefix}.bias"))?;
        let out_dim = wsh[0];
        let wt = Tensor::from_vec(wv, wsh, &Device::Cpu)?.t()?.contiguous()?;
        Ok(Self {
            wt,
            b: Tensor::from_vec(bv, bsh, &Device::Cpu)?,
            out_dim,
        })
    }

    fn load_fused(index: &StIndex, prefixes: &[String]) -> Result<Self> {
        let mut all_w = Vec::new();
        let mut all_b = Vec::new();
        let mut out_dim = 0usize;
        let mut in_dim = 0usize;
        for p in prefixes {
            let (wv, wsh) = read_f32(index, &format!("{p}.weight"))?;
            let (bv, _) = read_f32(index, &format!("{p}.bias"))?;
            out_dim += wsh[0];
            in_dim = wsh[1];
            all_w.extend_from_slice(&wv);
            all_b.extend_from_slice(&bv);
        }
        let wt = Tensor::from_vec(all_w, (out_dim, in_dim), &Device::Cpu)?.t()?.contiguous()?;
        Ok(Self {
            wt,
            b: Tensor::from_vec(all_b, (out_dim,), &Device::Cpu)?,
            out_dim,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let last = *dims.last().unwrap_or(&1);
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let flat = x.reshape((rows, last))?;
        let y = flat.matmul(&self.wt)?.broadcast_add(&self.b)?;
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(self.out_dim);
        y.reshape(out_dims)
    }
}

struct EncoderLayer {
    qkv: Linear,
    out: Linear,
    ln1_w: Tensor,
    ln1_b: Tensor,
    fc1: Linear,
    fc2: Linear,
    ln2_w: Tensor,
    ln2_b: Tensor,
}

impl EncoderLayer {
    fn load(index: &StIndex, p: &str) -> Result<Self> {
        let vec_t = |key: &str| -> Result<Tensor> {
            let (vals, sh) = read_f32(index, key)?;
            Tensor::from_vec(vals, sh, &Device::Cpu)
        };
        let qkv = Linear::load_fused(
            index,
            &[
                format!("{p}.attention.q_proj"),
                format!("{p}.attention.k_proj"),
                format!("{p}.attention.v_proj"),
            ],
        )?;
        Ok(Self {
            qkv,
            out: Linear::load(index, &format!("{p}.attention.out_proj"))?,
            ln1_w: vec_t(&format!("{p}.layer_norm.weight"))?,
            ln1_b: vec_t(&format!("{p}.layer_norm.bias"))?,
            fc1: Linear::load(index, &format!("{p}.feed_forward.intermediate_dense"))?,
            fc2: Linear::load(index, &format!("{p}.feed_forward.output_dense"))?,
            ln2_w: vec_t(&format!("{p}.final_layer_norm.weight"))?,
            ln2_b: vec_t(&format!("{p}.final_layer_norm.bias"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Post-LayerNorm (`do_stable_layer_norm: false`):
        // x = LN1(x + Attn(x)); x = LN2(x + FFN(x))
        let (_, t, _) = x.dims3()?;
        let qkv = self.qkv.forward(x)?; // [1, t, 3 * HIDDEN]
        let q = qkv.narrow(2, 0, HIDDEN)?.reshape((1, t, HEADS, HEAD_DIM))?.transpose(1, 2)?.contiguous()?;
        let k = qkv.narrow(2, HIDDEN, HIDDEN)?.reshape((1, t, HEADS, HEAD_DIM))?.transpose(1, 2)?.contiguous()?;
        let v = qkv.narrow(2, 2 * HIDDEN, HIDDEN)?.reshape((1, t, HEADS, HEAD_DIM))?.transpose(1, 2)?.contiguous()?;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((1, t, HIDDEN))?;
        let attn = self.out.forward(&ctx)?;
        let h = layer_norm(&(x + attn)?, &self.ln1_w, &self.ln1_b, LN_EPS)?;
        let ff = self.fc2.forward(&self.fc1.forward(&h)?.gelu_erf()?)?;
        layer_norm(&(h + ff)?, &self.ln2_w, &self.ln2_b, LN_EPS)
    }
}

pub struct Wav2Vec2Encoder {
    conv_weights: Vec<Tensor>,
    conv0_norm_w: Tensor,
    conv0_norm_b: Tensor,
    feat_proj_ln_w: Tensor,
    feat_proj_ln_b: Tensor,
    feat_proj: Linear,
    pos_conv_w: Tensor,
    pos_conv_b: Tensor,
    enc_ln_w: Tensor,
    enc_ln_b: Tensor,
    layers: Vec<EncoderLayer>,
}

impl Wav2Vec2Encoder {
    /// Load `wav2vec2-base-960h` from a `.safetensors` file or folder.
    pub fn load(path: &Path) -> Result<Self> {
        let index = if path.is_dir() {
            // Prefer exact `model.safetensors` or `vidu_s3_wav2vec2_base_960h.safetensors`.
            let direct = [
                path.join("model.safetensors"),
                path.join("vidu_s3_wav2vec2_base_960h.safetensors"),
            ]
            .into_iter()
            .find(|p| p.is_file());
            if let Some(f) = direct {
                StIndex::open_file(&f)
            } else {
                StIndex::open(path)
            }
        } else {
            StIndex::open_file(path)
        }
        .map_err(candle_core::Error::wrap)?;

        // Support both `wav2vec2.*` (Wav2Vec2ForCTC checkpoints) and unprefixed keys.
        let p = if index.get("wav2vec2.feature_projection.projection.weight").is_some() {
            "wav2vec2."
        } else {
            ""
        };

        let vec_t = |key: &str| -> Result<Tensor> {
            let (vals, sh) = read_f32(&index, key)?;
            Tensor::from_vec(vals, sh, &Device::Cpu)
        };

        let mut conv_weights = Vec::with_capacity(7);
        for i in 0..7 {
            conv_weights.push(vec_t(&format!("{p}feature_extractor.conv_layers.{i}.conv.weight"))?);
        }
        let conv0_norm_w = vec_t(&format!("{p}feature_extractor.conv_layers.0.layer_norm.weight"))?;
        let conv0_norm_b = vec_t(&format!("{p}feature_extractor.conv_layers.0.layer_norm.bias"))?;
        let feat_proj_ln_w = vec_t(&format!("{p}feature_projection.layer_norm.weight"))?;
        let feat_proj_ln_b = vec_t(&format!("{p}feature_projection.layer_norm.bias"))?;
        let feat_proj = Linear::load(&index, &format!("{p}feature_projection.projection"))?;

        // Fold `pos_conv_embed.conv` weight_norm along dim=2 (`g: [1, 1, 128]`, `v: [768, 48, 128]`).
        let pos_prefix = format!("{p}encoder.pos_conv_embed.conv");
        let pos_conv_b = vec_t(&format!("{pos_prefix}.bias"))?;
        let pos_conv_w = if index.get(&format!("{pos_prefix}.weight")).is_some() {
            vec_t(&format!("{pos_prefix}.weight"))?
        } else {
            let (gkey, vkey) = if index.get(&format!("{pos_prefix}.weight_g")).is_some() {
                (format!("{pos_prefix}.weight_g"), format!("{pos_prefix}.weight_v"))
            } else {
                (
                    format!("{pos_prefix}.parametrizations.weight.original0"),
                    format!("{pos_prefix}.parametrizations.weight.original1"),
                )
            };
            let (g, _) = read_f32(&index, &gkey)?;
            let (v, vsh) = read_f32(&index, &vkey)?;
            let &[cout, cin_per_g, k] = vsh.as_slice() else {
                candle_core::bail!("Wav2Vec2 {vkey}: expected 3D weight, got {vsh:?}");
            };
            if g.len() != k {
                candle_core::bail!("Wav2Vec2 {gkey}: expected {k} scales along dim=2, got {}", g.len());
            }
            let mut folded = vec![0.0f32; v.len()];
            for tap in 0..k {
                let mut sum_sq = 0.0f64;
                for oc in 0..(cout * cin_per_g) {
                    let val = v[oc * k + tap] as f64;
                    sum_sq += val * val;
                }
                let scale = (g[tap] as f64 / sum_sq.sqrt().max(1e-12)) as f32;
                for oc in 0..(cout * cin_per_g) {
                    folded[oc * k + tap] = v[oc * k + tap] * scale;
                }
            }
            Tensor::from_vec(folded, (cout, cin_per_g, k), &Device::Cpu)?
        };

        let enc_ln_w = vec_t(&format!("{p}encoder.layer_norm.weight"))?;
        let enc_ln_b = vec_t(&format!("{p}encoder.layer_norm.bias"))?;
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            layers.push(EncoderLayer::load(&index, &format!("{p}encoder.layers.{i}"))?);
        }

        Ok(Self {
            conv_weights,
            conv0_norm_w,
            conv0_norm_b,
            feat_proj_ln_w,
            feat_proj_ln_b,
            feat_proj,
            pos_conv_w,
            pos_conv_b,
            enc_ln_w,
            enc_ln_b,
            layers,
        })
    }

    /// Encode mono waveform at `sample_rate` into `[T, 768]` row-major f32 speech features at 50 Hz.
    pub fn encode(&self, mono: &[f32], sample_rate: usize) -> Result<(Vec<f32>, usize)> {
        if mono.is_empty() {
            candle_core::bail!("Wav2Vec2: waveform is empty");
        }
        let target_len = ((mono.len() as f64 / sample_rate as f64) * TOKEN_RATE).round().max(1.0) as usize;
        let resampled = sinc_resample(mono, sample_rate, WAV2VEC_RATE);
        let mut padded = pad_audio_to_feature_len(&resampled, target_len);
        normalize_waveform(&mut padded);

        let plen = padded.len();
        let mut h = Tensor::from_vec(padded, (1, 1, plen), &Device::Cpu)?;
        for i in 0..7 {
            h = h.conv1d(&self.conv_weights[i], 0, CONV_STRIDES[i], 1, 1)?;
            if i == 0 {
                h = group_norm_channels(&h, &self.conv0_norm_w, &self.conv0_norm_b, LN_EPS)?;
            }
            h = h.gelu_erf()?;
        }
        // [1, 512, T'] -> [1, T', 512]
        let h = h.transpose(1, 2)?.contiguous()?;
        let h = layer_norm(&h, &self.feat_proj_ln_w, &self.feat_proj_ln_b, LN_EPS)?;
        let mut hidden = self.feat_proj.forward(&h)?; // [1, T', 768]

        // Positional grouped conv1d (`groups=16, kernel=128, pad=64`, trim trailing frame).
        let t_frames = hidden.dim(1)?;
        let pos_in = hidden.transpose(1, 2)?.contiguous()?; // [1, 768, T']
        let pos_out = pos_in
            .conv1d(&self.pos_conv_w, 64, 1, 1, 16)?
            .broadcast_add(&self.pos_conv_b.reshape((1, HIDDEN, 1))?)?
            .narrow(2, 0, t_frames)?
            .gelu_erf()?
            .transpose(1, 2)?
            .contiguous()?;
        hidden = layer_norm(&(hidden + pos_out)?, &self.enc_ln_w, &self.enc_ln_b, LN_EPS)?;

        for layer in &self.layers {
            hidden = layer.forward(&hidden)?;
        }
        if t_frames < target_len {
            candle_core::bail!("Wav2Vec2 produced {t_frames} frames < target_len={target_len}");
        }
        let trimmed = hidden
            .narrow(1, 0, target_len)?
            .squeeze(0)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok((trimmed, target_len))
    }

    /// Streaming-aligned encoding matching `engine/runtime/backbone.py::_audio_condition`:
    /// concatenates `previous` chunk (if any) with current chunk, runs Wav2Vec2, and keeps the
    /// last `tokens` (`8` for head, `25` for body).
    pub fn encode_chunk(
        &self,
        mono: &[f32],
        previous_mono: Option<&[f32]>,
        sample_rate: usize,
        tokens: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let wave = match previous_mono {
            None => mono.to_vec(),
            Some(prev) => {
                let mut w = Vec::with_capacity(prev.len() + mono.len());
                w.extend_from_slice(prev);
                w.extend_from_slice(mono);
                w
            }
        };
        let (all, total) = self.encode(&wave, sample_rate)?;
        if total < tokens {
            candle_core::bail!("Wav2Vec2 produced {total} tokens, need {tokens}");
        }
        let start = (total - tokens) * HIDDEN;
        Ok((all[start..].to_vec(), tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_output_len_matches_50hz_grid() {
        // 0.5 s at 16 kHz = 8,000 samples -> padded yields >= 25 tokens
        let padded = pad_audio_to_feature_len(&vec![0.0; 8_000], 25);
        assert!(feature_output_len(padded.len()) >= 25);
        // 1/6 s head at 16 kHz = 2,667 samples -> padded yields >= 8 tokens
        let head = pad_audio_to_feature_len(&vec![0.0; 2_667], 8);
        assert!(feature_output_len(head.len()) >= 8);
    }
}
