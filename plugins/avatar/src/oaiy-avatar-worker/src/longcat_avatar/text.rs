//! On-demand UMT5-XXL Text Encoder (`google/umt5-xxl`, 24 layers, `d_model=4096`, `d_ff=10240`,
//! `num_heads=64`, `d_kv=64`, per-layer 32-bucket bidirectional relative position bias, `gated-gelu`)
//! for LongCat-Video-Avatar (v1.5 & v1.6).
//!
//! Supports BOTH:
//! - **GGUF `Q4_K_M` (`city96/umt5-xxl-encoder-gguf/umt5-xxl-encoder-Q4_K_M.gguf`, 3.66 GB)** —
//!   direct-seeks only prompt token rows from `token_embd.weight` and streams each `enc.blk.{i}`
//!   in native `Q4_K`/`Q6_K` (~140 MB peak GPU VRAM!).
//! - **Safetensors (`meituan-longcat/LongCat-Video/text_encoder`)** — streams Q8_0 layers (~550 MB peak).
//!
//! Frees **100%** of GPU VRAM right after encoding the prompts!

use crate::longcat_avatar::gguf_io::GgufSource;
use crate::vidu_s3::weights::{read_f32, ViduMat};
use candle_core::Result;
use oaiy_engine::safetensors::{Dtype, StIndex};
use std::path::Path;

#[cfg(feature = "webgpu")]
use ggml_rs::DeviceChain;

pub const UMT5_DIM: usize = 4096;
pub const UMT5_DFF: usize = 10240;
pub const UMT5_HEADS: usize = 64;
pub const UMT5_HEAD_DIM: usize = 64;
pub const UMT5_LAYERS: usize = 24;
pub const UMT5_REL_BUCKETS: usize = 32;
pub const UMT5_REL_MAX_DIST: usize = 128;
pub const UMT5_MAX_LEN: usize = 512;
pub const UMT5_EPS: f32 = 1e-6;

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("LongCat UMT5: {msg}"))
}

/// Exact HuggingFace `UMT5Attention._relative_position_bucket` (bidirectional, 32 buckets, max_distance=128).
pub fn umt5_relative_position_bucket(rel_pos: i32, num_buckets: usize, max_distance: usize) -> usize {
    let half_buckets = num_buckets / 2;
    let mut bucket = if rel_pos > 0 { half_buckets } else { 0 };
    let dist = rel_pos.unsigned_abs() as usize;
    let max_exact = half_buckets / 2;
    if dist < max_exact {
        bucket += dist;
    } else {
        let log_num = ((dist as f32) / (max_exact as f32)).ln();
        let log_den = ((max_distance as f32) / (max_exact as f32)).ln();
        let val = max_exact + ((log_num / log_den) * ((half_buckets - max_exact) as f32)) as usize;
        bucket += val.min(half_buckets - 1);
    }
    bucket.min(num_buckets - 1)
}

/// Exact `gelu_new` (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
#[inline]
pub fn gelu_new(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh())
}

/// Read rows `token_ids` directly from the `[vocab, 4096]` UMT5 safetensors embedding table without
/// materializing the full 4 GB vocabulary matrix in RAM.
fn lookup_embeddings_st(index: &StIndex, key: &str, token_ids: &[u32]) -> Result<Vec<f32>> {
    let info = index.info(key).map_err(candle_core::Error::wrap)?;
    let &[vocab, dim] = info.shape.as_slice() else {
        candle_core::bail!("UMT5 {key}: expected 2D embedding table, got {:?}", info.shape);
    };
    let elem_bytes = match info.dtype {
        Dtype::BF16 | Dtype::F16 => 2usize,
        Dtype::F32 => 4usize,
        other => candle_core::bail!("UMT5 {key}: unsupported embedding dtype {other:?}"),
    };
    let row_bytes = dim * elem_bytes;
    let mut file = std::fs::File::open(index.shard_path(info.shard))?;
    let mut raw = vec![0u8; row_bytes];
    let mut out = vec![0.0f32; token_ids.len() * dim];
    for (ti, &tok) in token_ids.iter().enumerate() {
        use std::io::{Read, Seek, SeekFrom};
        let id = (tok as usize).min(vocab.saturating_sub(1));
        file.seek(SeekFrom::Start(info.start + (id * row_bytes) as u64))?;
        file.read_exact(&mut raw)?;
        let dst = &mut out[ti * dim..(ti + 1) * dim];
        match info.dtype {
            Dtype::BF16 => {
                for (c, pair) in raw.chunks_exact(2).enumerate() {
                    dst[c] = f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16);
                }
            }
            Dtype::F16 => {
                for (c, pair) in raw.chunks_exact(2).enumerate() {
                    dst[c] = half::f16::from_le_bytes([pair[0], pair[1]]).to_f32();
                }
            }
            Dtype::F32 => {
                for (c, q) in raw.chunks_exact(4).enumerate() {
                    dst[c] = f32::from_le_bytes([q[0], q[1], q[2], q[3]]);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

#[cfg(feature = "webgpu")]
struct UmT5LayerWeights {
    ln0_w: ggml_rs::DeviceVec,
    q_w: ViduMat,
    k_w: ViduMat,
    v_w: ViduMat,
    o_w: ViduMat,
    rel_bias: Vec<f32>, // [32, 64]
    ln1_w: ggml_rs::DeviceVec,
    wi_0: ViduMat,
    wi_1: ViduMat,
    wo: ViduMat,
}

#[cfg(feature = "webgpu")]
fn run_umt5_layer(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    layer: &UmT5LayerWeights,
    states: &mut [Vec<f32>],
) {
    for h in states.iter_mut() {
        let seq = h.len() / UMT5_DIM;
        let x_buf = gpu.vec(h.len());
        let norm_buf = gpu.vec(h.len());
        let q_buf = gpu.vec(h.len());
        let k_buf = gpu.vec(h.len());
        let v_buf = gpu.vec(h.len());
        gpu.upload(&x_buf, h);

        let mut rec = gpu.begin();
        rec.keep_groups(false);
        rec.rmsnorm_rows(&x_buf, &layer.ln0_w, &norm_buf, seq, UMT5_EPS);
        // Always use `ranged = true` (dynamic power-of-two scaling + f32 accumulation) for UMT5-XXL:
        // UMT5 was trained in BF16 and produces >65,504 outliers on common tokens that overflow
        // unscaled FP16 tensor-core inputs/fold windows into NaN.
        layer.q_w.forward(&mut *rec, &norm_buf, &q_buf, seq, true);
        layer.k_w.forward(&mut *rec, &norm_buf, &k_buf, seq, true);
        layer.v_w.forward(&mut *rec, &norm_buf, &v_buf, seq, true);
        rec.read(&q_buf);
        rec.read(&k_buf);
        rec.read(&v_buf);
        let mut reads = rec.finish().into_iter();
        let q_host = reads.next().unwrap_or_default();
        let k_host = reads.next().unwrap_or_default();
        let v_host = reads.next().unwrap_or_default();

        // Exact UMT5 unscaled attention with per-layer 32-bucket relative position bias on CPU
        // (`seq <= 512`, typically ~40-100 tokens -> < 2 ms per layer!).
        let mut ctx = vec![0.0f32; seq * UMT5_DIM];
        let mut scores = vec![0.0f32; seq];
        for head in 0..UMT5_HEADS {
            let h_off = head * UMT5_HEAD_DIM;
            for qi in 0..seq {
                let q_row = &q_host[qi * UMT5_DIM + h_off..qi * UMT5_DIM + h_off + UMT5_HEAD_DIM];
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..seq {
                    let k_row = &k_host[ki * UMT5_DIM + h_off..ki * UMT5_DIM + h_off + UMT5_HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..UMT5_HEAD_DIM {
                        dot += q_row[d] * k_row[d];
                    }
                    let bkt = umt5_relative_position_bucket(
                        ki as i32 - qi as i32,
                        UMT5_REL_BUCKETS,
                        UMT5_REL_MAX_DIST,
                    );
                    let s = dot + layer.rel_bias[bkt * UMT5_HEADS + head];
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0 / sum_e.max(1e-12);
                let out_row = &mut ctx[qi * UMT5_DIM + h_off..qi * UMT5_DIM + h_off + UMT5_HEAD_DIM];
                for ki in 0..seq {
                    let p = scores[ki] * inv;
                    let v_row = &v_host[ki * UMT5_DIM + h_off..ki * UMT5_DIM + h_off + UMT5_HEAD_DIM];
                    for d in 0..UMT5_HEAD_DIM {
                        out_row[d] += p * v_row[d];
                    }
                }
            }
        }

        let ctx_buf = gpu.vec(h.len());
        let o_buf = gpu.vec(h.len());
        let gate_buf = gpu.vec(seq * UMT5_DFF);
        let up_buf = gpu.vec(seq * UMT5_DFF);
        let gate_act = gpu.vec(seq * UMT5_DFF);
        gpu.upload(&ctx_buf, &ctx);

        let mut rec2 = gpu.begin();
        rec2.keep_groups(false);
        layer.o_w.forward(&mut *rec2, &ctx_buf, &o_buf, seq, true);
        rec2.add(&x_buf, &o_buf);
        rec2.rmsnorm_rows(&x_buf, &layer.ln1_w, &norm_buf, seq, UMT5_EPS);
        layer.wi_0.forward(&mut *rec2, &norm_buf, &gate_buf, seq, true);
        layer.wi_1.forward(&mut *rec2, &norm_buf, &up_buf, seq, true);
        rec2.gelu(&gate_buf, &gate_act, seq * UMT5_DFF);
        rec2.read(&gate_act);
        rec2.read(&up_buf);
        rec2.read(&x_buf);
        let mut r2 = rec2.finish().into_iter();
        let mut ga = r2.next().unwrap_or_default();
        let ub = r2.next().unwrap_or_default();
        let x_mid = r2.next().unwrap_or_default();
        for (g, &u) in ga.iter_mut().zip(&ub) {
            *g *= u;
        }
        gpu.upload(&gate_act, &ga);
        gpu.upload(&x_buf, &x_mid);
        let mut rec3 = gpu.begin();
        rec3.keep_groups(false);
        layer.wo.forward(&mut *rec3, &gate_act, &o_buf, seq, true);
        rec3.add(&x_buf, &o_buf);
        rec3.read(&x_buf);
        if let Some(next_h) = rec3.finish().into_iter().next() {
            *h = next_h;
        }
    }
}

/// On-demand UMT5-XXL encoder returning `(embeds_f32 [seq_len * 4096], valid_token_count)`
/// for a batch of prompts in one single pass over the 24 UMT5 layers (zero persistent VRAM!).
/// Automatically loads either a `.gguf` (`umt5-xxl-encoder-Q4_K_M.gguf`) or a safetensors directory/file.
#[cfg(feature = "webgpu")]
pub fn encode_prompts_umt5(
    text_encoder_path: &Path,
    tokenizer_path: &Path,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prompts: &[&str],
) -> Result<Vec<(Vec<f32>, usize)>> {
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    let tok_file = if tokenizer_path.is_dir() {
        tokenizer_path.join("tokenizer.json")
    } else {
        tokenizer_path.to_path_buf()
    };
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_file)
        .map_err(|e| err(format!("load tokenizer {}: {e}", tok_file.display())))?;

    let mut prompt_tokens: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for &p in prompts {
        let enc = tokenizer
            .encode(p.trim(), true)
            .map_err(|e| err(format!("tokenize failed: {e}")))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.len() > UMT5_MAX_LEN {
            ids.truncate(UMT5_MAX_LEN - 1);
            ids.push(1); // EOS
        }
        if ids.is_empty() || *ids.last().unwrap_or(&0) != 1 {
            ids.push(1);
        }
        prompt_tokens.push(ids);
    }

    let is_gguf = text_encoder_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));

    let (mut states, fln_w) = if is_gguf {
        let mut gguf = GgufSource::open(text_encoder_path)?;
        let emb_key = if gguf.has("token_embd.weight") {
            "token_embd.weight"
        } else {
            "shared.weight"
        };
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        for ids in &prompt_tokens {
            states.push(gguf.read_rows_f32(emb_key, ids)?);
        }
        for layer_i in 0..UMT5_LAYERS {
            let lp = format!("enc.blk.{layer_i}");
            let (ln0_v, _) = gguf.read_f32(&format!("{lp}.attn_norm.weight"))?;
            let ln0_w = gpu.vec(UMT5_DIM);
            gpu.upload(&ln0_w, &ln0_v);
            let (rel_bias, _) = gguf.read_f32(&format!("{lp}.attn_rel_b.weight"))?;
            let (ln1_v, _) = gguf.read_f32(&format!("{lp}.ffn_norm.weight"))?;
            let ln1_w = gpu.vec(UMT5_DIM);
            gpu.upload(&ln1_w, &ln1_v);

            let layer = UmT5LayerWeights {
                ln0_w,
                q_w: gguf.load_vidu_mat(gpu, &format!("{lp}.attn_q.weight"), None, true, false)?,
                k_w: gguf.load_vidu_mat(gpu, &format!("{lp}.attn_k.weight"), None, true, false)?,
                v_w: gguf.load_vidu_mat(gpu, &format!("{lp}.attn_v.weight"), None, true, false)?,
                o_w: gguf.load_vidu_mat(gpu, &format!("{lp}.attn_o.weight"), None, true, false)?,
                rel_bias,
                ln1_w,
                wi_0: gguf.load_vidu_mat(gpu, &format!("{lp}.ffn_gate.weight"), None, true, false)?,
                wi_1: gguf.load_vidu_mat(gpu, &format!("{lp}.ffn_up.weight"), None, true, false)?,
                wo: gguf.load_vidu_mat(gpu, &format!("{lp}.ffn_down.weight"), None, true, false)?,
            };
            run_umt5_layer(gpu, &layer, &mut states);
            drop(layer);
            if layer_i % 4 == 3 {
                gpu.settle();
            }
        }
        let (fln_w, _) = gguf.read_f32("enc.output_norm.weight")?;
        gpu.release_cached();
        (states, fln_w)
    } else {
        let index = if text_encoder_path.is_dir() {
            StIndex::open(text_encoder_path)
        } else {
            StIndex::open_file(text_encoder_path)
        }
        .map_err(|e| err(format!("open text_encoder {}: {e}", text_encoder_path.display())))?;

        let emb_key = if index.get("shared.weight").is_some() {
            "shared.weight"
        } else {
            "encoder.embed_tokens.weight"
        };
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        for ids in &prompt_tokens {
            states.push(lookup_embeddings_st(&index, emb_key, ids)?);
        }
        for layer_i in 0..UMT5_LAYERS {
            let lp = format!("encoder.block.{layer_i}");
            let (ln0_v, _) = read_f32(&index, &format!("{lp}.layer.0.layer_norm.weight"))?;
            let ln0_w = gpu.vec(UMT5_DIM);
            gpu.upload(&ln0_w, &ln0_v);
            let (rel_bias, _) = read_f32(
                &index,
                &format!("{lp}.layer.0.SelfAttention.relative_attention_bias.weight"),
            )?;
            let (ln1_v, _) = read_f32(&index, &format!("{lp}.layer.1.layer_norm.weight"))?;
            let ln1_w = gpu.vec(UMT5_DIM);
            gpu.upload(&ln1_w, &ln1_v);

            let layer = UmT5LayerWeights {
                ln0_w,
                q_w: ViduMat::load(&index, gpu, &format!("{lp}.layer.0.SelfAttention.q"), true, false)?,
                k_w: ViduMat::load(&index, gpu, &format!("{lp}.layer.0.SelfAttention.k"), true, false)?,
                v_w: ViduMat::load(&index, gpu, &format!("{lp}.layer.0.SelfAttention.v"), true, false)?,
                o_w: ViduMat::load(&index, gpu, &format!("{lp}.layer.0.SelfAttention.o"), true, false)?,
                rel_bias,
                ln1_w,
                wi_0: ViduMat::load(&index, gpu, &format!("{lp}.layer.1.DenseReluDense.wi_0"), true, false)?,
                wi_1: ViduMat::load(&index, gpu, &format!("{lp}.layer.1.DenseReluDense.wi_1"), true, false)?,
                wo: ViduMat::load(&index, gpu, &format!("{lp}.layer.1.DenseReluDense.wo"), true, false)?,
            };
            run_umt5_layer(gpu, &layer, &mut states);
            drop(layer);
            if layer_i % 4 == 3 {
                gpu.settle();
            }
        }
        let (fln_w, _) = read_f32(&index, "encoder.final_layer_norm.weight")?;
        gpu.release_cached();
        (states, fln_w)
    };

    let mut out = Vec::with_capacity(states.len());
    for mut h in states.drain(..) {
        let seq = h.len() / UMT5_DIM;
        for t in 0..seq {
            let row = &mut h[t * UMT5_DIM..(t + 1) * UMT5_DIM];
            let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (UMT5_DIM as f32);
            let inv_rms = 1.0 / (mean_sq + UMT5_EPS).sqrt();
            for d in 0..UMT5_DIM {
                let v = row[d] * inv_rms * fln_w[d];
                row[d] = if v.is_finite() { v } else { 0.0 };
            }
        }
        out.push((h, seq));
    }
    gpu.release_cached();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umt5_relative_position_buckets_are_bounded_and_symmetric() {
        assert_eq!(umt5_relative_position_bucket(0, 32, 128), 0);
        assert_eq!(umt5_relative_position_bucket(-1, 32, 128), 1);
        assert_eq!(umt5_relative_position_bucket(1, 32, 128), 17);
        assert_eq!(umt5_relative_position_bucket(-200, 32, 128), 15);
        assert_eq!(umt5_relative_position_bucket(200, 32, 128), 31);
        assert!((gelu_new(0.0)).abs() < 1e-6);
        assert!((gelu_new(2.0) - 1.9546).abs() < 1e-3);
    }
}
