//! Native Rust T5Gemma-9B bidirectional text encoder on WebGPU for Vidu-S3.
//!
//! Supports both:
//! - `locraftapp/vidu-s3-avatar-mini-int4/text_encoders/vidu_s3_t5gemma_9b_int4` (W4A16 INT4 -> Q4_0, ~4.5 GB VRAM)
//! - Official `google/t5gemma-9b-9b-prefixlm-it` (BF16 -> Q8_0 / F16)
//!
//! Architecture (Gemma-2 encoder):
//! - 42 layers, hidden=3584, 16 Q heads / 8 KV heads, head_dim=256, FFN=14336 (GeGLU tanh)
//! - Embedding table `[256000, 3584]` read on demand by positioned file reads (zero 1.8 GB VRAM hold),
//!   scaled by `bf16(sqrt(3584))`
//! - Pre/post attention & feedforward Gemma `(1 + w)` RMSNorm (`eps = 1e-6`)
//! - RoPE (`theta = 10000`), `query_pre_attn_scalar = 256` (`scale = 1/16`),
//!   `attn_logit_softcapping = 50.0`, alternating bidirectional sliding window (`4096`) / full attention.

#[cfg(feature = "webgpu")]
use super::weights::{err, read_f32, ViduMat};
#[cfg(feature = "webgpu")]
use oaiy_media::common::webgpu_weights::bf16;
#[cfg(feature = "webgpu")]
use candle_core::Result;
#[cfg(feature = "webgpu")]
use ggml_rs::{DeviceChain, DeviceVec};
#[cfg(feature = "webgpu")]
use oaiy_engine::json::Json;
#[cfg(feature = "webgpu")]
use oaiy_engine::safetensors::{Dtype, StIndex};
#[cfg(feature = "webgpu")]
use std::collections::HashMap;
#[cfg(feature = "webgpu")]
use std::fs::File;
#[cfg(feature = "webgpu")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "webgpu")]
use std::path::{Path, PathBuf};

#[cfg(feature = "webgpu")]
const MAX_CACHE_PROMPTS: usize = 32;

#[cfg(feature = "webgpu")]
struct EncoderLayer {
    q: ViduMat,
    k: ViduMat,
    v: ViduMat,
    o: ViduMat,
    gate_up: ViduMat,
    down: ViduMat,
    pre_attn: DeviceVec,
    post_attn: DeviceVec,
    pre_ff: DeviceVec,
    post_ff: DeviceVec,
    sliding: bool,
}

/// T5Gemma-9B bidirectional text encoder resident on WebGPU (with prompt embedding cache).
#[cfg(feature = "webgpu")]
pub struct T5GemmaEncoder {
    gpu: ggml_rs_wgpu::WgpuBackend,
    index: StIndex,
    embed_key: String,
    tokenizer: tokenizers::Tokenizer,
    layers: Vec<EncoderLayer>,
    final_norm: DeviceVec,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    sliding_window: usize,
    max_length: usize,
    eps: f32,
    embed_scale: f32,
    attn_scale: f32,
    softcap: f32,
    rope_inv_freq: Vec<f32>,
    cache: HashMap<String, (Vec<f32>, usize)>,
    pub approx_bytes: u64,
}

#[cfg(feature = "webgpu")]
impl T5GemmaEncoder {
    /// Load T5Gemma-9B encoder from a directory or single `.safetensors` file (with optional
    /// explicit `tokenizer_override`, falling back to `tokenizer.json` beside the weights and
    /// built-in T5Gemma-9B defaults if `config.json` is absent) onto `gpu`.
    pub fn load(
        path: &Path,
        tokenizer_override: Option<&Path>,
        gpu: ggml_rs_wgpu::WgpuBackend,
        max_length: usize,
    ) -> Result<Self> {
        let base_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        let cfg_path = base_dir.join("config.json");
        let root_cfg = if cfg_path.is_file() {
            let cfg_bytes = std::fs::read(&cfg_path)
                .map_err(|e| err(format!("failed to read {}: {e}", cfg_path.display())))?;
            Json::parse(&cfg_bytes).map_err(candle_core::Error::wrap)?
        } else {
            Json::obj::<&str>([])
        };
        let enc_cfg = root_cfg.get("encoder").unwrap_or(&root_cfg);

        let num_or = |key: &str, default: usize| -> usize {
            enc_cfg
                .get(key)
                .or_else(|| root_cfg.get(key))
                .and_then(Json::as_i64)
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let f_or = |key: &str, default: f32| -> f32 {
            enc_cfg
                .get(key)
                .or_else(|| root_cfg.get(key))
                .and_then(Json::as_f64)
                .map(|v| v as f32)
                .unwrap_or(default)
        };

        let hidden = num_or("hidden_size", 3584);
        let num_layers = num_or("num_hidden_layers", 42);
        let heads = num_or("num_attention_heads", 16);
        let kv_heads = num_or("num_key_value_heads", 8);
        let head_dim = num_or("head_dim", 256);
        let ffn = num_or("intermediate_size", 14336);
        let sliding_window = num_or("sliding_window", 4096);
        let eps = f_or("rms_norm_eps", 1e-6);
        let q_scalar = f_or("query_pre_attn_scalar", head_dim as f32);
        let attn_scale = 1.0 / q_scalar.sqrt();
        let softcap = f_or("attn_logit_softcapping", 50.0);
        let rope_theta = f_or("rope_theta", 10_000.0) as f64;
        // Gemma rounds sqrt(hidden) through BF16 just like HuggingFace T5Gemma.
        let embed_scale = half::bf16::from_f32((hidden as f32).sqrt()).to_f32();

        let layer_types: Vec<bool> = enc_cfg
            .get("layer_types")
            .and_then(Json::as_array)
            .map(|a| a.iter().map(|v| v.as_str() == Some("sliding_attention")).collect())
            .filter(|v: &Vec<bool>| v.len() == num_layers)
            .unwrap_or_else(|| (0..num_layers).map(|i| i % 2 == 0).collect());

        let tok_path = tokenizer_override
            .map(Path::to_path_buf)
            .or_else(|| {
                [
                    base_dir.join("tokenizer.json"),
                    base_dir.join("t5gemma_tokenizer.json"),
                    base_dir.join("tokenizer/tokenizer.json"),
                ]
                .into_iter()
                .find(|p| p.is_file())
            })
            .ok_or_else(|| err(format!("T5Gemma tokenizer.json not found near {}", path.display())))?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| err(format!("failed to load {}: {e}", tok_path.display())))?;

        let index = open_t5gemma_index(path)?;

        // Detect weight prefix (`""` for locraft INT4, `"encoder."` or `"model.encoder."` for official HF).
        let prefix = ["", "encoder.", "model.encoder."]
            .into_iter()
            .find(|p| index.get(&format!("{p}layers.0.self_attn.q_proj.weight")).is_some())
            .ok_or_else(|| err(format!("T5Gemma encoder weights not found in {}", path.display())))?;

        let embed_key = [
            format!("{prefix}embed_tokens.weight"),
            "embed_tokens.weight".into(),
            "shared.weight".into(),
        ]
        .into_iter()
        .find(|k| index.get(k).is_some())
        .ok_or_else(|| err("T5Gemma missing embed_tokens.weight"))?;

        let upload_gemma_norm = |key: &str| -> Result<DeviceVec> {
            let (mut vals, _) = read_f32(&index, key)?;
            for v in &mut vals {
                *v += 1.0;
            }
            let dv = gpu.vec(vals.len());
            gpu.upload(&dv, &vals);
            Ok(dv)
        };

        let mut layers = Vec::with_capacity(num_layers);
        let mut approx_bytes = 0u64;
        for (i, &sliding) in layer_types.iter().enumerate() {
            let lp = format!("{prefix}layers.{i}");
            let q = ViduMat::load(&index, &gpu, &format!("{lp}.self_attn.q_proj"), true, false)?;
            let k = ViduMat::load(&index, &gpu, &format!("{lp}.self_attn.k_proj"), true, false)?;
            let v = ViduMat::load(&index, &gpu, &format!("{lp}.self_attn.v_proj"), true, false)?;
            let o = ViduMat::load(&index, &gpu, &format!("{lp}.self_attn.o_proj"), true, false)?;
            let gate_up = ViduMat::load_concat_rows(
                &index,
                &gpu,
                &[&format!("{lp}.mlp.gate_proj"), &format!("{lp}.mlp.up_proj")],
                true,
                false,
            )?;
            let down = ViduMat::load(&index, &gpu, &format!("{lp}.mlp.down_proj"), true, false)?;
            approx_bytes += q.approx_bytes
                + k.approx_bytes
                + v.approx_bytes
                + o.approx_bytes
                + gate_up.approx_bytes
                + down.approx_bytes;
            layers.push(EncoderLayer {
                q,
                k,
                v,
                o,
                gate_up,
                down,
                pre_attn: upload_gemma_norm(&format!("{lp}.pre_self_attn_layernorm.weight"))?,
                post_attn: upload_gemma_norm(&format!("{lp}.post_self_attn_layernorm.weight"))?,
                pre_ff: upload_gemma_norm(&format!("{lp}.pre_feedforward_layernorm.weight"))?,
                post_ff: upload_gemma_norm(&format!("{lp}.post_feedforward_layernorm.weight"))?,
                sliding,
            });
        }
        let final_norm = upload_gemma_norm(&format!("{prefix}norm.weight"))?;
        let rope_inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|i| (1.0 / rope_theta.powf(2.0 * i as f64 / head_dim as f64)) as f32)
            .collect();

        Ok(Self {
            gpu,
            index,
            embed_key,
            tokenizer,
            layers,
            final_norm,
            hidden,
            heads,
            kv_heads,
            head_dim,
            ffn,
            sliding_window,
            max_length: max_length.max(1),
            eps,
            embed_scale,
            attn_scale,
            softcap,
            rope_inv_freq,
            cache: HashMap::new(),
            approx_bytes,
        })
    }

    /// Encode `prompt` into `[T, 3584]` row-major f32 hidden states (cached by exact text).
    pub fn encode(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        if let Some(hit) = self.cache.get(prompt) {
            return Ok(hit.clone());
        }
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| err(format!("T5Gemma tokenize failed: {e}")))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(2); // BOS
        }
        if ids.len() > self.max_length {
            ids.truncate(self.max_length);
        }
        let t = ids.len();
        let embed_host = self.lookup_embeddings(&ids)?;

        let x = self.gpu.vec(t * self.hidden);
        self.gpu.upload(&x, &embed_host);
        let normed = self.gpu.vec(t * self.hidden);
        let q_buf = self.gpu.vec(t * self.heads * self.head_dim);
        let k_buf = self.gpu.vec(t * self.kv_heads * self.head_dim);
        let v_buf = self.gpu.vec(t * self.kv_heads * self.head_dim);
        let attn_ctx = self.gpu.vec(t * self.heads * self.head_dim);
        let proj_buf = self.gpu.vec(t * self.hidden);
        let post_buf = self.gpu.vec(t * self.hidden);
        let ffn_fused = self.gpu.vec(t * 2 * self.ffn);
        let ffn_act = self.gpu.vec(t * self.ffn);

        // Precompute RoPE table [t, head_dim] as (sin, cos) pairs for `rope_rows(..., neox=true)`.
        let mut rope_table_host = Vec::with_capacity(t * self.head_dim);
        for pos in 0..t {
            let p = pos as f32;
            for &inv in &self.rope_inv_freq {
                let ang = p * inv;
                rope_table_host.push(ang.sin());
                rope_table_host.push(ang.cos());
            }
        }
        let rope_table = self.gpu.vec(rope_table_host.len());
        self.gpu.upload(&rope_table, &rope_table_host);

        for layer in &self.layers {
            // 1. Pre-attn norm + Q/K/V projections + NeoX RoPE on GPU.
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            rec.rmsnorm_rows(&x, &layer.pre_attn, &normed, t, self.eps);
            layer.q.forward(rec.as_mut(), &normed, &q_buf, t, true);
            layer.k.forward(rec.as_mut(), &normed, &k_buf, t, true);
            layer.v.forward(rec.as_mut(), &normed, &v_buf, t, true);
            rec.rope_rows(&q_buf, t, self.heads, self.head_dim, &rope_table, true);
            rec.rope_rows(&k_buf, t, self.kv_heads, self.head_dim, &rope_table, true);
            rec.read(&q_buf);
            rec.read(&k_buf);
            rec.read(&v_buf);
            let reads = rec.finish();
            let (q_h, k_h, v_h) = (&reads[0], &reads[1], &reads[2]);

            // 2. Exact softcapped bidirectional GQA (supports sliding window & softcap=50.0).
            let ctx_h = bidirectional_softcap_gqa(
                q_h,
                k_h,
                v_h,
                t,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.attn_scale,
                self.softcap,
                layer.sliding.then_some(self.sliding_window),
            );
            self.gpu.upload(&attn_ctx, &ctx_h);

            // 3. Output projection + post-attn norm + residual + FFN (GeGLU) + post-FFN norm + residual.
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            layer.o.forward(rec.as_mut(), &attn_ctx, &proj_buf, t, true);
            rec.rmsnorm_rows(&proj_buf, &layer.post_attn, &post_buf, t, self.eps);
            rec.add(&x, &post_buf);

            rec.rmsnorm_rows(&x, &layer.pre_ff, &normed, t, self.eps);
            layer.gate_up.forward(rec.as_mut(), &normed, &ffn_fused, t, true);
            rec.gelu_mul_split_rows(&ffn_fused, &ffn_act, t);
            layer.down.forward(rec.as_mut(), &ffn_act, &proj_buf, t, true);
            rec.rmsnorm_rows(&proj_buf, &layer.post_ff, &post_buf, t, self.eps);
            rec.add(&x, &post_buf);
            rec.send();
        }

        // Final Gemma RMSNorm.
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        rec.rmsnorm_rows(&x, &self.final_norm, &normed, t, self.eps);
        rec.read(&normed);
        let out = rec
            .finish()
            .pop()
            .ok_or_else(|| err("T5Gemma final norm readback failed"))?;

        if self.cache.len() >= MAX_CACHE_PROMPTS {
            self.cache.clear();
        }
        self.cache.insert(prompt.to_string(), (out.clone(), t));
        Ok((out, t))
    }

    fn lookup_embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let info = self.index.info(&self.embed_key).map_err(candle_core::Error::wrap)?;
        let &[vocab, dim] = info.shape.as_slice() else {
            candle_core::bail!("T5Gemma embed_tokens expected 2D shape, got {:?}", info.shape);
        };
        if dim != self.hidden {
            candle_core::bail!("T5Gemma embed_tokens dim {dim} != hidden {}", self.hidden);
        }
        let elem_bytes = info.dtype.size();
        let row_bytes = dim * elem_bytes;
        let mut file = File::open(self.index.shard_path(info.shard))?;
        let mut raw = vec![0u8; row_bytes];
        let mut out = Vec::with_capacity(ids.len() * dim);
        for &id in ids {
            let row = (id as usize).min(vocab.saturating_sub(1));
            file.seek(SeekFrom::Start(info.start + (row * row_bytes) as u64))?;
            file.read_exact(&mut raw)?;
            match info.dtype {
                Dtype::BF16 => {
                    for pair in raw.chunks_exact(2) {
                        out.push(bf16(pair) * self.embed_scale);
                    }
                }
                Dtype::F16 => {
                    for pair in raw.chunks_exact(2) {
                        out.push(half::f16::from_le_bytes([pair[0], pair[1]]).to_f32() * self.embed_scale);
                    }
                }
                Dtype::F32 => {
                    for quad in raw.chunks_exact(4) {
                        out.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]) * self.embed_scale);
                    }
                }
                other => candle_core::bail!("T5Gemma embed_tokens unsupported dtype {other:?}"),
            }
        }
        Ok(out)
    }
}

#[cfg(feature = "webgpu")]
fn open_t5gemma_index(dir: &Path) -> Result<StIndex> {
    if dir.is_file() {
        return StIndex::open_file(dir).map_err(candle_core::Error::wrap);
    }
    let single: Option<PathBuf> = [
        dir.join("vidu_s3_t5gemma_9b_int4.safetensors"),
        dir.join("t5gemma-9b-9b-prefixlm-it_bf16.safetensors"),
        dir.join("model.safetensors"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    if let Some(p) = single {
        if !dir.join("model.safetensors.index.json").is_file()
            || std::fs::read_to_string(dir.join("model.safetensors.index.json"))
                .map(|s| s.contains(&p.file_name().unwrap_or_default().to_string_lossy().to_string()))
                .unwrap_or(false)
        {
            return StIndex::open_file(&p).map_err(candle_core::Error::wrap);
        }
    }
    StIndex::open(dir).map_err(candle_core::Error::wrap)
}

/// Exact bidirectional grouped-query attention with Gemma-2 logit softcapping (`cap * tanh(s / cap)`)
/// and optional symmetric sliding window.
pub fn bidirectional_softcap_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    softcap: f32,
    window: Option<usize>,
) -> Vec<f32> {
    let group = (heads / kv_heads.max(1)).max(1);
    let q_stride = heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let mut out = vec![0.0f32; t * q_stride];
    let mut scores = vec![0.0f32; t];

    for h in 0..heads {
        let kvh = h / group;
        for qi in 0..t {
            let q_row = &q[qi * q_stride + h * head_dim..qi * q_stride + (h + 1) * head_dim];
            let lo = window.map_or(0, |w| qi.saturating_sub(w.saturating_sub(1)));
            let hi = window.map_or(t, |w| (qi + w).min(t));
            let mut max_s = f32::NEG_INFINITY;
            for ki in lo..hi {
                let k_row = &k[ki * kv_stride + kvh * head_dim..ki * kv_stride + (kvh + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let mut s = dot * scale;
                if softcap > 0.0 {
                    s = softcap * (s / softcap).tanh();
                }
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for ki in lo..hi {
                let w = (scores[ki] - max_s).exp();
                scores[ki] = w;
                sum_exp += w;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_row = &mut out[qi * q_stride + h * head_dim..qi * q_stride + (h + 1) * head_dim];
            for ki in lo..hi {
                let w = scores[ki] * inv_sum;
                let v_row = &v[ki * kv_stride + kvh * head_dim..ki * kv_stride + (kvh + 1) * head_dim];
                for d in 0..head_dim {
                    out_row[d] += w * v_row[d];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softcap_gqa_uniform_v_reproduces_v() {
        let t = 4;
        let heads = 4;
        let kv_heads = 2;
        let hd = 8;
        let q = vec![0.25f32; t * heads * hd];
        let k = vec![0.5f32; t * kv_heads * hd];
        let mut v = vec![0.0f32; t * kv_heads * hd];
        for pos in 0..t {
            for kvh in 0..kv_heads {
                for d in 0..hd {
                    v[pos * kv_heads * hd + kvh * hd + d] = (kvh * 10 + d) as f32;
                }
            }
        }
        let out = bidirectional_softcap_gqa(&q, &k, &v, t, heads, kv_heads, hd, 0.25, 50.0, Some(4096));
        for pos in 0..t {
            for h in 0..heads {
                let kvh = h / 2;
                for d in 0..hd {
                    let got = out[pos * heads * hd + h * hd + d];
                    let want = (kvh * 10 + d) as f32;
                    assert!((got - want).abs() < 1e-4, "pos={pos} h={h} d={d}: {got} != {want}");
                }
            }
        }
    }
}
