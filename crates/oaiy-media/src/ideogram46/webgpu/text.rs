//! Streaming WebGPU Qwen3-VL-8B text encoder for Ideogram 4.6 dev.
//!
//! Runs the 36-layer Qwen3-VL-8B language model (`D = 4096`, `32` Q heads, `8` KV heads,
//! `HD = 128`, `rope_theta = 5_000_000`, `eps = 1e-6`) one layer at a time on WebGPU, leaving
//! virtually zero steady-state VRAM consumed before the 34-layer DiT loads.
//!
//! Supports all checkpoint layouts and quantizations:
//! - Hugging Face / Diffusers sharded or single-file safetensors (`BF16`/`F16`/`F32`)
//! - ComfyUI `asym_w4a8_int8` + ConvRot (e.g. `qwen3vl_8b_w4a8.safetensors`, GPU `w4a8_f16` decode)
//! - ComfyUI `int8_tensorwise` + ConvRot (e.g. `qwen3vl_8b_ideogram46_int8_convrot.safetensors`)
//! - GGUF checkpoints (`Q2_K`..`Q8_0`, `Q4_K_M`, `UD-*`, `F16`, `BF16`, `F32`, HF or llama.cpp `blk.*` keys)
//!
//! Taps the 13 Ideogram 4.6 activation layers `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)`
//! (0-indexed decoder layer outputs BEFORE final RMSNorm) and interleaves them in exact upstream
//! `stack(13).permute(1, 2, 3, 0).reshape(B, T, 53248)` order: channel `d * 13 + tap_idx`.

use super::err;
use crate::common::weights::Weights;
use crate::minimax_h3::webgpu::{upload_vec, H3Mat};
use candle_core::Result;
use ggml_rs::{DeviceChain, DeviceVec};
use std::path::Path;

const D: usize = 4096;
const HEADS: usize = 32;
const KV_HEADS: usize = 8;
const HD: usize = 128;
const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;
const MAX_SEQUENCE_LENGTH: usize = 2048;

/// 0-indexed decoder layers tapped by Ideogram 4.6 (`QWEN3_VL_ACTIVATION_LAYERS`).
pub const ACTIVATION_LAYERS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
pub const LLM_FEATURES_DIM: usize = D * ACTIVATION_LAYERS.len(); // 53,248

enum Tok {
    Json(tokenizers::Tokenizer),
    Gguf(tokenizer::Tokenizer),
}

impl Tok {
    fn open(tokenizer_path: Option<&Path>, checkpoint: &Path) -> Result<Self> {
        if let Some(path) = tokenizer_path {
            let mut t = tokenizers::Tokenizer::from_file(path).map_err(err)?;
            t.with_padding(None);
            t.with_truncation(None).map_err(err)?;
            for (tok, id) in [("<|endoftext|>", 151_643), ("<|im_start|>", 151_644), ("<|im_end|>", 151_645)] {
                if t.token_to_id(tok) != Some(id) {
                    candle_core::bail!("incompatible Qwen3-VL tokenizer: {tok} must have id {id}");
                }
            }
            return Ok(Self::Json(t));
        }
        if checkpoint.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let gf = gguf::GgufFile::open(checkpoint).map_err(err)?;
            if let Ok(t) = tokenizer::Tokenizer::from_gguf(&gf) {
                return Ok(Self::Gguf(t));
            }
        }
        candle_core::bail!(
            "Ideogram 4.6 text encoder requires Qwen3-VL tokenizer.json (pass `tokenizer` or place tokenizer.json beside the text encoder)"
        );
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Json(t) => Ok(t.encode(text, false).map_err(err)?.get_ids().to_vec()),
            Self::Gguf(t) => t.encode(text, false).map_err(err),
        }
    }
}

/// Format prompt with Ideogram 4.6's Qwen3-VL chat template (`pipeline_ideogram4_6.py:480-482`).
/// For prompts with reference images, `<|im_start|>assistant\n` is omitted because reference
/// latent tokens continue the user turn.
pub fn format_prompt(prompt: &str, has_references: bool) -> String {
    if has_references {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n")
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    }
}

fn detect_prefix(w: &Weights) -> Option<&'static str> {
    [
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
        "qwen3vl_8b.transformer.language_model.",
        "qwen3vl_8b.transformer.model.",
        "",
    ]
    .into_iter()
    .find(|p| w.has(&format!("{p}layers.0.self_attn.q_proj.weight")))
}

struct Layer {
    input_norm: DeviceVec,
    post_norm: DeviceVec,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    q: H3Mat,
    k: H3Mat,
    v: H3Mat,
    o: H3Mat,
    gate: H3Mat,
    up: H3Mat,
    down: H3Mat,
}

struct PromptBuf {
    seq: usize,
    x: DeviceVec,
    norm: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    qq: DeviceVec,
    kk: DeviceVec,
    kv: DeviceVec,
    att: DeviceVec,
    o: DeviceVec,
    g: DeviceVec,
    u: DeviceVec,
    act: DeviceVec,
    table: DeviceVec,
}

pub struct WgpuIdeogram46Text {
    gpu: ggml_rs_wgpu::WgpuBackend,
    prefix: &'static str,
    vocab: usize,
    ff: usize,
    w: Weights,
    tok: Tok,
}

impl WgpuIdeogram46Text {
    pub fn load(checkpoint: &Path, tokenizer_path: Option<&Path>, device: usize) -> Result<Self> {
        let gpu = crate::common::webgpu_weights::text_encoder_gpu(device, false)?;
        let w = Weights::open(checkpoint)?;
        let prefix = detect_prefix(&w).ok_or_else(|| {
            err("Ideogram 4.6 requires the Qwen3-VL-8B text encoder (could not find layers.0.self_attn.q_proj.weight)")
        })?;
        let embed_key = format!("{prefix}embed_tokens.weight");
        let embed_shape = w.shape(&embed_key)?;
        let q_shape = w.shape(&format!("{prefix}layers.0.self_attn.q_proj.weight"))?;
        let k_shape = w.shape(&format!("{prefix}layers.0.self_attn.k_proj.weight"))?;
        let gate_shape = w.shape(&format!("{prefix}layers.0.mlp.gate_proj.weight"))?;
        let last_layer = *ACTIVATION_LAYERS.last().unwrap();
        if embed_shape.len() != 2
            || embed_shape[1] != D
            || q_shape != [HEADS * HD, D]
            || k_shape != [KV_HEADS * HD, D]
            || gate_shape.len() != 2
            || gate_shape[1] != D
            || !w.has(&format!("{prefix}layers.{last_layer}.mlp.down_proj.weight"))
        {
            candle_core::bail!(
                "Ideogram 4.6 requires Qwen3-VL-8B (hidden={D}, 36 layers, 32Q/8KV); got embed={embed_shape:?}, q={q_shape:?}, k={k_shape:?}, gate={gate_shape:?}"
            );
        }
        let tok = Tok::open(tokenizer_path, checkpoint)?;
        Ok(Self {
            gpu,
            prefix,
            vocab: embed_shape[0],
            ff: gate_shape[0],
            w,
            tok,
        })
    }

    pub fn backend(&self) -> &ggml_rs_wgpu::WgpuBackend {
        &self.gpu
    }

    fn load_layer(&mut self, i: usize) -> Result<Layer> {
        let p = format!("{}layers.{i}", self.prefix);
        let gpu = &self.gpu;
        let w = &mut self.w;
        Ok(Layer {
            input_norm: upload_vec(w, gpu, &format!("{p}.input_layernorm.weight"), D)?,
            post_norm: upload_vec(w, gpu, &format!("{p}.post_attention_layernorm.weight"), D)?,
            q_norm: upload_vec(w, gpu, &format!("{p}.self_attn.q_norm.weight"), HD)?,
            k_norm: upload_vec(w, gpu, &format!("{p}.self_attn.k_norm.weight"), HD)?,
            q: H3Mat::load(w, gpu, &format!("{p}.self_attn.q_proj"), false, false)?,
            k: H3Mat::load(w, gpu, &format!("{p}.self_attn.k_proj"), false, false)?,
            v: H3Mat::load(w, gpu, &format!("{p}.self_attn.v_proj"), false, false)?,
            o: H3Mat::load(w, gpu, &format!("{p}.self_attn.o_proj"), false, false)?,
            gate: H3Mat::load(w, gpu, &format!("{p}.mlp.gate_proj"), false, false)?,
            up: H3Mat::load(w, gpu, &format!("{p}.mlp.up_proj"), false, false)?,
            down: H3Mat::load(w, gpu, &format!("{p}.mlp.down_proj"), false, false)?,
        })
    }

    /// Encode a batch of `(prompt, has_references)` pairs, returning `(interleaved_features, seq_len)`
    /// per prompt (`interleaved_features.len() == seq_len * 53248`).
    pub fn encode_all(&mut self, prompts: &[(&str, bool)]) -> Result<Vec<(Vec<f32>, usize)>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let embed_key = format!("{}embed_tokens.weight", self.prefix);
        let qd = HEADS * HD;
        let kd = KV_HEADS * HD;
        let kv_row = 2 * kd;
        let ff = self.ff;
        let mut bufs = Vec::with_capacity(prompts.len());

        for &(prompt, has_refs) in prompts {
            let formatted = format_prompt(prompt, has_refs);
            let ids = self.tok.encode(&formatted)?;
            if ids.is_empty() {
                candle_core::bail!("Ideogram 4.6 prompt encoded to zero tokens");
            }
            if ids.len() > MAX_SEQUENCE_LENGTH {
                candle_core::bail!(
                    "Ideogram 4.6 prompt has {} tokens, exceeding max_sequence_length={MAX_SEQUENCE_LENGTH}",
                    ids.len()
                );
            }
            if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.vocab) {
                candle_core::bail!("token id {bad} out of range for vocab {}", self.vocab);
            }
            let seq = ids.len();
            let x0 = self.w.rows(&embed_key, &ids)?;
            // Text-only causal 1D RoPE (identical to Qwen3-VL MRoPE when (t, h, w) == (p, p, p)).
            let mut table = Vec::with_capacity(seq * HD);
            for pos in 0..seq {
                for j in 0..HD / 2 {
                    let angle = pos as f64 / ROPE_THETA.powf((2 * j) as f64 / HD as f64);
                    table.push(angle.sin() as f32);
                    table.push(angle.cos() as f32);
                }
            }
            let p = PromptBuf {
                seq,
                x: self.gpu.vec(seq * D),
                norm: self.gpu.vec(seq * D),
                q: self.gpu.vec(seq * qd),
                k: self.gpu.vec(seq * kd),
                v: self.gpu.vec(seq * kd),
                qq: self.gpu.vec(seq * qd),
                kk: self.gpu.vec(seq * kd),
                kv: self.gpu.vec(seq * kv_row),
                att: self.gpu.vec(self.gpu.attention_rows_out_len(seq, HEADS, HD, seq)),
                o: self.gpu.vec(seq * D),
                g: self.gpu.vec(seq * ff),
                u: self.gpu.vec(seq * ff),
                act: self.gpu.vec(seq * ff),
                table: self.gpu.vec(seq * HD),
            };
            self.gpu.upload(&p.x, &x0);
            self.gpu.upload(&p.table, &table);
            bufs.push(p);
        }

        let scale = 1.0 / (HD as f32).sqrt();
        let num_layers = ACTIVATION_LAYERS.last().copied().unwrap() + 1; // 36
        let mut taps: Vec<Vec<Vec<f32>>> = bufs.iter().map(|_| Vec::with_capacity(ACTIVATION_LAYERS.len())).collect();

        for i in 0..num_layers {
            let l = self.load_layer(i)?;
            let tapped = ACTIVATION_LAYERS.contains(&i);
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            for p in &bufs {
                let seq = p.seq;
                r.rmsnorm_rows(&p.x, &l.input_norm, &p.norm, seq, EPS);
                // Read f32 / ranged inputs: Qwen3-VL hidden states reach thousands.
                l.q.forward(r, &p.norm, &p.q, seq, true, true, None);
                l.k.forward(r, &p.norm, &p.k, seq, true, true, None);
                l.v.forward(r, &p.norm, &p.v, seq, true, true, None);
                r.rmsnorm_rows(&p.q, &l.q_norm, &p.qq, seq * HEADS, EPS);
                r.rmsnorm_rows(&p.k, &l.k_norm, &p.kk, seq * KV_HEADS, EPS);
                r.rope_rows(&p.qq, seq, HEADS, HD, &p.table, true);
                r.rope_rows(&p.kk, seq, KV_HEADS, HD, &p.table, true);
                r.store_rows(&p.kk, &p.kv, seq, kd, 0, kv_row, 0);
                r.store_rows(&p.v, &p.kv, seq, kd, 0, kv_row, kd);
                r.attention_rows(&p.qq, &p.kv, &p.att, seq, HEADS, KV_HEADS, HD, 0, None, scale);
                l.o.forward(r, &p.att, &p.o, seq, true, true, None);
                r.add(&p.x, &p.o);
                r.rmsnorm_rows(&p.x, &l.post_norm, &p.norm, seq, EPS);
                l.gate.forward(r, &p.norm, &p.g, seq, true, true, None);
                l.up.forward(r, &p.norm, &p.u, seq, true, true, None);
                r.silu_mul(&p.g, &p.u, &p.act, seq * ff);
                l.down.forward(r, &p.act, &p.o, seq, true, true, None);
                r.add(&p.x, &p.o);
                if tapped {
                    r.read(&p.x);
                }
            }
            let reads = rec.finish();
            if tapped {
                for (tap, states) in taps.iter_mut().zip(reads) {
                    tap.push(states);
                }
            }
            drop(l);
        }

        // Interleave tapped layers: `stack(13).permute(1, 2, 3, 0).reshape(seq, 4096 * 13)`
        // -> for token `t`, hidden channel `d`, tap `k`: index `t * 53248 + d * 13 + k`.
        let mut results = Vec::with_capacity(bufs.len());
        for (tap, p) in taps.into_iter().zip(&bufs) {
            let seq = p.seq;
            if tap.len() != ACTIVATION_LAYERS.len() || tap.iter().any(|s| s.len() != seq * D) {
                candle_core::bail!("Ideogram 4.6 text encoder failed to collect all 13 tapped hidden states");
            }
            let mut interleaved = vec![0.0f32; seq * LLM_FEATURES_DIM];
            for t in 0..seq {
                let dst_tok = &mut interleaved[t * LLM_FEATURES_DIM..(t + 1) * LLM_FEATURES_DIM];
                for (k, layer_states) in tap.iter().enumerate() {
                    let src_tok = &layer_states[t * D..(t + 1) * D];
                    for d in 0..D {
                        dst_tok[d * ACTIVATION_LAYERS.len() + k] = src_tok[d];
                    }
                }
            }
            results.push((interleaved, seq));
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_formatting_omits_assistant_turn_when_references_present() {
        assert_eq!(
            format_prompt("hello world", false),
            "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            format_prompt("make it blue", true),
            "<|im_start|>user\nmake it blue<|im_end|>\n"
        );
    }
}
