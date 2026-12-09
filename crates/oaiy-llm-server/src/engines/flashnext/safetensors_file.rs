//! Official Hugging Face safetensors loader for Qwen4-MoE (`qwen4_moe` / `qwen4_moe_text`, e.g.
//! `Qwen/Qwen4-35B-A3B` in BF16 and `Qwen/Qwen4-35B-A3B-FP8` in 128×128 block-scaled FP8) and
//! unquantized/FP8 `qwen4_exp` checkpoints, read directly in place with no conversion step.
//!
//! - Token embeddings and the hashed PLE n-gram table (e.g. 128 shards spanning 11 `.safetensors`
//!   files in `Qwen/Qwen4-35B-A3B`) stay on disk and are read row-by-row on demand.
//! - Dense trunk projections are loaded onto the GPU as f16 (`FloatMaker`), or kept on the host
//!   via [`HostLinear`] when running without a GPU.
//! - Routed experts support both fused 3D tensors (`mlp.experts.gate_up_proj` `[E, 2*ff, h]` and
//!   `down_proj` `[E, h, ff]`) and per-expert 2D tensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`,
//!   with optional `.weight_scale_inv` for block-scaled FP8). They run either via `ExpertsMaker`
//!   (GPU-resident or GPU+RAM cached `Kind::BF16`/`Kind::F16`) or streamed straight from disk via
//!   [`SafetensorsDiskExperts`] when the checkpoint exceeds VRAM + free RAM.

use super::gguf_file::{ExpertBlocks, ExpertsMaker, FloatMaker};
use super::{bad, read_at, Attn, Config, Embed, FlashNext, FnMtp, Gdn, HyperMix, Layer, Mixer, Moe, NgramTable, Ple};
use crate::engines::orcasaq::value_map;
use crate::llm::loader::Weight;
use ggml_quants::GgmlType;
use ggml_rs::exl3::{route, Experts, PackedLinear};
use ggml_rs::{Backend, Tensor};
use oaiy_engine::formats::{bf16_to_f32, f16_to_f32, f32_to_bf16, fp8_e4m3_to_f32};
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::{Dtype, StIndex, TensorInfo};
use oaiy_engine::Result;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Strictly parse a non-negative JSON integer into `usize` (rejects negative, fractional, NaN/Inf).
fn json_usize(v: &Json) -> Option<usize> {
    if let Some(i) = v.as_i64() {
        return usize::try_from(i).ok();
    }
    let f = v.as_f64()?;
    if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (1u64 << 53) as f64 {
        usize::try_from(f as u64).ok()
    } else {
        None
    }
}

/// Minimal std-only base64 decoder for `tiktoken.model` rank lines.
fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(bad("invalid base64 length in tiktoken.model"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0]).ok_or_else(|| bad("invalid base64 in tiktoken.model"))?;
        let b = val(chunk[1]).ok_or_else(|| bad("invalid base64 in tiktoken.model"))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or_else(|| bad("invalid base64 in tiktoken.model"))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or_else(|| bad("invalid base64 in tiktoken.model"))?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err(bad("invalid base64 padding in tiktoken.model"));
        }
    }
    Ok(out)
}

/// Reconstruct ordered GPT-2/HF BPE merges `(left, right)` from a `tiktoken.model` rank table.
fn load_tiktoken(path: &Path, vocab: usize) -> Result<tokenizer::Tokenizer> {
    let raw = std::fs::read_to_string(path.join("tiktoken.model"))?;
    let mut tokens = vec![String::new(); vocab];
    let mut rank_of: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut by_rank: Vec<(u32, Vec<u8>)> = Vec::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (b64, rank_s) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| bad("malformed line in tiktoken.model"))?;
        let rank: usize = rank_s
            .trim()
            .parse()
            .map_err(|_| bad("invalid rank in tiktoken.model"))?;
        if rank >= vocab {
            return Err(bad("tiktoken.model rank outside vocabulary"));
        }
        let bytes = decode_base64(b64)?;
        tokens[rank] = tokenizer::byte_encoder::bytes_to_visible(&bytes);
        rank_of.insert(bytes.clone(), rank as u32);
        by_rank.push((rank as u32, bytes));
    }
    by_rank.sort_unstable_by_key(|(r, _)| *r);
    let mut merges: Vec<(String, String)> = Vec::with_capacity(by_rank.len());
    for (rank, bytes) in &by_rank {
        if bytes.len() < 2 {
            continue;
        }
        // Replay lowest-rank BPE merges strictly below `rank` until 2 pieces remain.
        let mut parts: Vec<(usize, usize)> = (0..bytes.len()).map(|i| (i, i + 1)).collect();
        while parts.len() > 2 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                let slice = &bytes[parts[i].0..parts[i + 1].1];
                if let Some(&r) = rank_of.get(slice) {
                    if r < *rank && best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, idx)) = best else { break };
            parts[idx].1 = parts[idx + 1].1;
            parts.remove(idx + 1);
        }
        if parts.len() == 2 {
            let l = tokenizer::byte_encoder::bytes_to_visible(&bytes[parts[0].0..parts[0].1]);
            let r = tokenizer::byte_encoder::bytes_to_visible(&bytes[parts[1].0..parts[1].1]);
            merges.push((l, r));
        }
    }
    let mut special = Vec::new();
    let mut control_ids = Vec::new();
    let cfg_path = path.join("tokenizer_config.json");
    if cfg_path.is_file() {
        let tc = Json::parse(&std::fs::read(&cfg_path)?)?;
        if let Some(dec) = tc.get("added_tokens_decoder").and_then(Json::as_object) {
            for (id_s, entry) in dec {
                let id: usize = id_s
                    .parse()
                    .map_err(|_| bad("invalid added_tokens_decoder ID"))?;
                if id >= vocab {
                    return Err(bad("added_tokens_decoder ID outside vocabulary"));
                }
                let content = entry
                    .get("content")
                    .and_then(Json::as_str)
                    .ok_or_else(|| bad("missing added_tokens_decoder content"))?;
                tokens[id] = content.into();
                special.push(id as u32);
                if entry.get("special").and_then(Json::as_bool) == Some(true) {
                    control_ids.push(id as u32);
                }
            }
        }
    }
    let eos = tokens
        .iter()
        .position(|t| t == "<|im_end|>")
        .or_else(|| tokens.iter().position(|t| t == "<|endoftext|>"))
        .ok_or_else(|| bad("missing <|im_end|> / <|endoftext|> token in tiktoken.model / tokenizer_config.json"))?
        as u32;
    let pad = tokens.iter().position(|t| t == "<|endoftext|>").map(|i| i as u32);
    let mut tok = tokenizer::Tokenizer::from_qwen4_bpe_parts(tokens, merges, special, eos, pad, true)
        .map_err(|e| bad(e.to_string()))?;
    tok.mark_control_ids(&control_ids);
    Ok(tok)
}

/// Load a Qwen3.5 / Qwen4 byte-level BPE tokenizer from `path/tokenizer.json`, falling back to
/// `path/tokenizer-compat/tokenizer.json` or `path/tiktoken.model` (+ `tokenizer_config.json`),
/// as shipped in `Qwen/Qwen4-35B-A3B`.
pub(crate) fn load_tokenizer(path: &Path, vocab: usize, prefer_qwen4: bool) -> Result<tokenizer::Tokenizer> {
    let root_tok = path.join("tokenizer.json");
    let compat_tok = path.join("tokenizer-compat").join("tokenizer.json");
    let tiktoken = path.join("tiktoken.model");
    let tok_path = if root_tok.is_file() {
        root_tok
    } else if compat_tok.is_file() {
        compat_tok
    } else if tiktoken.is_file() {
        return load_tiktoken(path, vocab);
    } else {
        return Err(bad(format!(
            "missing tokenizer.json (also checked {} and {})",
            compat_tok.display(),
            tiktoken.display()
        )));
    };
    let t = Json::parse(&std::fs::read(&tok_path)?)?;
    let model = t.get("model").ok_or_else(|| bad("missing BPE model"))?;
    let norm_type = t.get("normalizer").and_then(|v| match v {
        Json::Null => None,
        other => other.get("type").and_then(Json::as_str),
    });
    if !matches!(norm_type, None | Some("NFC")) {
        return Err(bad(format!("unsupported tokenizer normalizer {:?}", norm_type)));
    }
    if model.get("type").and_then(Json::as_str) != Some("BPE") {
        return Err(bad("tokenizer requires BPE"));
    }
    let ignore_merges = model.get("ignore_merges").and_then(Json::as_bool).unwrap_or(false);
    let mut tokens = vec![String::new(); vocab];
    let mut put = |text: &str, id: usize| -> Result<()> {
        if id >= vocab {
            return Err(bad("token ID outside vocabulary"));
        }
        tokens[id] = text.into();
        Ok(())
    };
    for (text, id) in model
        .get("vocab")
        .and_then(Json::as_object)
        .ok_or_else(|| bad("missing vocabulary"))?
    {
        put(text, json_usize(id).ok_or_else(|| bad("invalid token ID"))?)?;
    }
    let mut special = Vec::new();
    let mut control_ids = Vec::new();
    for a in t.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
        let id = a.get("id").and_then(json_usize).ok_or_else(|| bad("missing added token ID"))?;
        let text = a.get("content").and_then(Json::as_str).ok_or_else(|| bad("missing added token text"))?;
        put(text, id)?;
        let is_special = a.get("special").and_then(Json::as_bool).unwrap_or(false);
        let is_delim = matches!(text, "<think>" | "</think>" | "<tool_call>" | "</tool_call>");
        if is_special || is_delim || text.starts_with("<|") || text.ends_with("|>") {
            special.push(id as u32);
        } else {
            // Keep non-special added tokens matchable literally if marked `normalized: false`.
            if a.get("normalized").and_then(Json::as_bool) == Some(false) {
                special.push(id as u32);
            }
        }
        if is_special || (prefer_qwen4 && is_delim) {
            control_ids.push(id as u32);
        }
    }
    let merges = model
        .get("merges")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("missing merges"))?
        .iter()
        .map(|m| {
            if let Some(a) = m.as_array() {
                if a.len() == 2 {
                    return Ok((
                        a[0].as_str().ok_or_else(|| bad("merge"))?.into(),
                        a[1].as_str().ok_or_else(|| bad("merge"))?.into(),
                    ));
                }
            }
            let (a, b) = m.as_str().and_then(|s| s.split_once(' ')).ok_or_else(|| bad("invalid merge"))?;
            Ok((a.into(), b.into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let eos = tokens
        .iter()
        .position(|t| t == "<|im_end|>")
        .or_else(|| tokens.iter().position(|t| t == "<|endoftext|>"))
        .ok_or_else(|| bad("missing <|im_end|> / <|endoftext|> token"))? as u32;
    let pad = tokens.iter().position(|t| t == "<|endoftext|>").map(|i| i as u32);
    // Respect an explicit `"normalizer": {"type": "NFC"}`; only disable NFC when normalizer is null/absent.
    let mut tok = if norm_type.is_none() {
        tokenizer::Tokenizer::from_qwen4_bpe_parts(tokens, merges, special, eos, pad, ignore_merges)
            .map_err(|e| bad(e.to_string()))?
    } else {
        tokenizer::Tokenizer::from_qwen3_bpe_parts(tokens, merges, special, eos)
            .map_err(|e| bad(e.to_string()))?
    };
    tok.mark_control_ids(&control_ids);
    Ok(tok)
}

/// CPU fallback `PackedLinear` holding f32 row-major `[n, k]` weights.
#[derive(Debug)]
pub(crate) struct HostLinear {
    w: Vec<f32>,
    shape: [usize; 2],
}

impl HostLinear {
    pub(crate) fn new(values: Vec<f32>, n: usize, k: usize) -> std::result::Result<Arc<dyn PackedLinear>, String> {
        if values.len() != n * k {
            return Err(format!("host linear: {} values for [{n}, {k}]", values.len()));
        }
        Ok(Arc::new(Self { w: values, shape: [n, k] }))
    }
}

impl PackedLinear for HostLinear {
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn nbytes(&self) -> usize {
        self.w.len() * 4
    }
    fn linear(&self, x: &Tensor) -> Tensor {
        let xh = x.to_host();
        let xs = xh.data();
        let [n, k] = self.shape;
        let rows = xs.len() / k;
        let mut out = vec![0f32; rows * n];
        out.par_chunks_mut(n).enumerate().for_each(|(r, y)| {
            let xr = &xs[r * k..(r + 1) * k];
            for (row, o) in self.w.chunks_exact(k).zip(y.iter_mut()) {
                *o = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32;
            }
        });
        Tensor::from_vec(out, vec![rows, n])
    }
}

fn fp8_block_size(path: &Path) -> [usize; 2] {
    let Ok(bytes) = std::fs::read(path.join("config.json")) else { return [128, 128] };
    let Ok(doc) = Json::parse(&bytes) else { return [128, 128] };
    let Some(arr) = doc.get("quantization_config").and_then(|q| q.get("weight_block_size")).and_then(Json::as_array) else {
        return [128, 128];
    };
    if arr.len() == 2 {
        let br = json_usize(&arr[0]).filter(|&n| n > 0).unwrap_or(128);
        let bc = json_usize(&arr[1]).filter(|&n| n > 0).unwrap_or(128);
        [br, bc]
    } else {
        [128, 128]
    }
}

/// Whether the safetensors checkpoint at `path` includes a native MTP (`mtp.*`) layer.
pub(crate) fn has_mtp(path: &Path) -> bool {
    let Ok(idx) = StIndex::open(path) else { return false };
    idx.get("mtp.fc_embedding.weight").is_some()
        || idx.get("mtp.fc.weight").is_some()
        || idx.get("mtp.eh_proj.weight").is_some()
}

fn is_trunk_prefix(name: &str) -> bool {
    name.starts_with("model.language_model.")
        || name.starts_with("model.layers.")
        || name.starts_with("model.hyper_connection_mixer.")
        || name == "lm_head.weight"
}

/// Approximate device bytes of dense trunk matrices (excluding routed experts, untied embeddings,
/// n-gram shards, vision tower, FP8 scales, and MTP).
pub(crate) fn dense_bytes(path: &Path) -> Result<u64> {
    let idx = StIndex::open(path)?;
    let has_lm_head = idx.get("lm_head.weight").is_some();
    Ok(idx
        .names()
        .filter(|n| {
            is_trunk_prefix(n)
                && !n.contains(".experts.")
                && !n.contains(".ngram_embedding.")
                && !(has_lm_head && n.ends_with(".embed_tokens.weight"))
                && !n.ends_with("_scale_inv")
                && !n.ends_with("_scale")
        })
        .filter_map(|n| {
            idx.get(n).map(|i| {
                // Projections are uploaded as f16/bf16 (2 B/el); small F32 vectors/norms keep 4 B/el.
                let bpe = if i.dtype == Dtype::F32 && i.shape.len() <= 1 { 4u64 } else { 2u64 };
                (i.numel() as u64).saturating_mul(bpe)
            })
        })
        .sum())
}

/// Effective resident bytes of all trunk routed experts (as BF16/F16) and how many layers have them.
pub(crate) fn routed_expert_layout(path: &Path) -> Result<(u64, usize)> {
    let cfg = Config::read(path)?;
    let bytes = (cfg.layers as u64) * (cfg.experts as u64) * 3 * (cfg.hidden as u64) * (cfg.moe_ff as u64) * 2;
    Ok((bytes, cfg.layers))
}

/// Validated FP8 dequantization scale layout for a 2D `[rows, cols]` weight (or slice of one).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fp8ScaleKind {
    Scalar,
    RowWise { rows: usize },
    Block { br: usize, bc: usize, sr: usize, sc: usize },
}

fn is_float_scale_dtype(d: Dtype) -> bool {
    matches!(d, Dtype::F32 | Dtype::BF16 | Dtype::F16)
}

/// Find the scale tensor paired with an FP8 tensor `name` (`_scale_inv` or `_scale`).
pub(crate) fn find_fp8_scale<'a>(idx: &'a StIndex, name: &str) -> Result<(&'a TensorInfo, String)> {
    let mut candidates = vec![format!("{name}_scale_inv"), format!("{name}_scale")];
    if let Some(stem) = name.strip_suffix(".weight") {
        candidates.push(format!("{stem}.weight_scale_inv"));
        candidates.push(format!("{stem}.weight_scale"));
        candidates.push(format!("{stem}.scale_inv"));
        candidates.push(format!("{stem}.scale"));
    }
    for cand in candidates {
        if let Some(info) = idx.get(&cand) {
            return Ok((info, cand));
        }
    }
    Err(bad(format!("{name}: missing FP8 scale tensor ({name}_scale_inv or {name}_scale)")))
}

/// Strictly validate a 2D FP8 weight's scale tensor dtype & shape (rejecting transposed `[sc, sr]`).
pub(crate) fn classify_fp8_scale_2d(
    info: &TensorInfo,
    rows: usize,
    cols: usize,
    block: [usize; 2],
    scale_name: &str,
) -> Result<Fp8ScaleKind> {
    if !is_float_scale_dtype(info.dtype) {
        return Err(bad(format!("{scale_name}: unsupported FP8 scale dtype {:?}", info.dtype)));
    }
    let [br, bc] = block;
    let sr = rows.div_ceil(br);
    let sc = cols.div_ceil(bc);
    let s = info.shape.as_slice();
    if s.is_empty() || s == [1] || s == [1, 1] {
        Ok(Fp8ScaleKind::Scalar)
    } else if s == [rows, 1] || s == [rows] {
        Ok(Fp8ScaleKind::RowWise { rows })
    } else if s == [sr, sc] {
        Ok(Fp8ScaleKind::Block { br, bc, sr, sc })
    } else {
        Err(bad(format!(
            "{scale_name}: FP8 scale shape {s:?} invalid for [{rows}, {cols}] with block {block:?} (expected [{sr}, {sc}], [{rows}, 1], or [1])"
        )))
    }
}

/// Strictly validate a fused 3D `[experts, rows, cols]` FP8 scale tensor.
/// Returns `(per_expert_kind, shared_global_scalar, per_expert_scale_elems)`.
fn classify_fp8_scale_3d(
    info: &TensorInfo,
    experts: usize,
    rows: usize,
    cols: usize,
    block: [usize; 2],
    scale_name: &str,
) -> Result<(Fp8ScaleKind, bool, usize)> {
    if !is_float_scale_dtype(info.dtype) {
        return Err(bad(format!("{scale_name}: unsupported FP8 scale dtype {:?}", info.dtype)));
    }
    let [br, bc] = block;
    let sr = rows.div_ceil(br);
    let sc = cols.div_ceil(bc);
    let s = info.shape.as_slice();
    if s.is_empty() || s == [1] || s == [1, 1, 1] {
        Ok((Fp8ScaleKind::Scalar, true, 1))
    } else if s == [experts] || s == [experts, 1] || s == [experts, 1, 1] {
        Ok((Fp8ScaleKind::Scalar, false, 1))
    } else if s == [experts, rows] || s == [experts, rows, 1] {
        Ok((Fp8ScaleKind::RowWise { rows }, false, rows))
    } else if s == [experts, sr, sc] {
        Ok((Fp8ScaleKind::Block { br, bc, sr, sc }, false, sr * sc))
    } else {
        Err(bad(format!(
            "{scale_name}: FP8 scale shape {s:?} invalid for [{experts}, {rows}, {cols}] with block {block:?}"
        )))
    }
}

fn dequant_fp8_slice_f32(
    raw: &[u8],
    scales: &[f32],
    kind: Fp8ScaleKind,
    row_off: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<()> {
    if raw.len() != rows * cols || out.len() != rows * cols {
        return Err(bad(format!("FP8 byte length mismatch for [{rows}, {cols}]")));
    }
    match kind {
        Fp8ScaleKind::Scalar => {
            let s = *scales.first().ok_or_else(|| bad("missing scalar FP8 scale"))?;
            for (&b, o) in raw.iter().zip(out.iter_mut()) {
                *o = fp8_e4m3_to_f32(b) * s;
            }
        }
        Fp8ScaleKind::RowWise { rows: total_r } => {
            if scales.len() != total_r || row_off + rows > total_r {
                return Err(bad("FP8 row-wise scale length mismatch"));
            }
            for r in 0..rows {
                let s = scales[row_off + r];
                let rsrc = &raw[r * cols..(r + 1) * cols];
                let rdst = &mut out[r * cols..(r + 1) * cols];
                for (&b, o) in rsrc.iter().zip(rdst.iter_mut()) {
                    *o = fp8_e4m3_to_f32(b) * s;
                }
            }
        }
        Fp8ScaleKind::Block { br, bc, sr, sc } => {
            if scales.len() != sr * sc || (rows > 0 && (row_off + rows - 1) / br >= sr) {
                return Err(bad(format!("FP8 block-scale length mismatch for [{rows}, {cols}]")));
            }
            for r in 0..rows {
                let rb = (row_off + r) / br;
                let srow = &scales[rb * sc..(rb + 1) * sc];
                let rsrc = &raw[r * cols..(r + 1) * cols];
                let rdst = &mut out[r * cols..(r + 1) * cols];
                for (cb, (sb, db)) in rsrc.chunks(bc).zip(rdst.chunks_mut(bc)).enumerate() {
                    let s = srow[cb];
                    for (&b, o) in sb.iter().zip(db.iter_mut()) {
                        *o = fp8_e4m3_to_f32(b) * s;
                    }
                }
            }
        }
    }
    Ok(())
}

fn dequant_fp8_slice_bf16(
    raw: &[u8],
    scales: &[f32],
    kind: Fp8ScaleKind,
    row_off: usize,
    rows: usize,
    cols: usize,
    out: &mut [u8],
) -> Result<()> {
    if raw.len() != rows * cols || out.len() != rows * cols * 2 {
        return Err(bad(format!("FP8 byte length mismatch for [{rows}, {cols}]")));
    }
    match kind {
        Fp8ScaleKind::Scalar => {
            let s = *scales.first().ok_or_else(|| bad("missing scalar FP8 scale"))?;
            for (&b, o) in raw.iter().zip(out.chunks_exact_mut(2)) {
                o.copy_from_slice(&f32_to_bf16(fp8_e4m3_to_f32(b) * s).to_le_bytes());
            }
        }
        Fp8ScaleKind::RowWise { rows: total_r } => {
            if scales.len() != total_r || row_off + rows > total_r {
                return Err(bad("FP8 row-wise scale length mismatch"));
            }
            for r in 0..rows {
                let s = scales[row_off + r];
                let rsrc = &raw[r * cols..(r + 1) * cols];
                let rdst = &mut out[r * cols * 2..(r + 1) * cols * 2];
                for (&b, o) in rsrc.iter().zip(rdst.chunks_exact_mut(2)) {
                    o.copy_from_slice(&f32_to_bf16(fp8_e4m3_to_f32(b) * s).to_le_bytes());
                }
            }
        }
        Fp8ScaleKind::Block { br, bc, sr, sc } => {
            if scales.len() != sr * sc || (rows > 0 && (row_off + rows - 1) / br >= sr) {
                return Err(bad(format!("FP8 block-scale length mismatch for [{rows}, {cols}]")));
            }
            for r in 0..rows {
                let rb = (row_off + r) / br;
                let srow = &scales[rb * sc..(rb + 1) * sc];
                let rsrc = &raw[r * cols..(r + 1) * cols];
                let rdst = &mut out[r * cols * 2..(r + 1) * cols * 2];
                for (cb, (sb, db)) in rsrc.chunks(bc).zip(rdst.chunks_mut(bc * 2)).enumerate() {
                    let s = srow[cb];
                    for (&b, o) in sb.iter().zip(db.chunks_exact_mut(2)) {
                        o.copy_from_slice(&f32_to_bf16(fp8_e4m3_to_f32(b) * s).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_slice_f32(dtype: Dtype, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        Dtype::BF16 => {
            for (c, o) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Dtype::F16 => {
            for (c, o) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Dtype::F32 => {
            for (c, o) in bytes.chunks_exact(4).zip(out.iter_mut()) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        other => return Err(bad(format!("unsupported safetensors weight dtype {other:?}"))),
    }
    Ok(())
}

pub(crate) fn read_matrix_f32(idx: &StIndex, name: &str, rows: usize, cols: usize, block: [usize; 2]) -> Result<Vec<f32>> {
    let info = idx.info(name)?;
    if info.shape != [rows, cols] {
        return Err(bad(format!("{name}: shape {:?}, expected [{rows}, {cols}]", info.shape)));
    }
    if info.dtype == Dtype::F8E4M3 {
        let raw = idx.read(name)?;
        let (scale_info, scale_name) = find_fp8_scale(idx, name)?;
        let kind = classify_fp8_scale_2d(scale_info, rows, cols, block, &scale_name)?;
        let scales = idx.read_f32(&scale_name)?;
        let mut out = vec![0f32; rows * cols];
        dequant_fp8_slice_f32(&raw, &scales, kind, 0, rows, cols, &mut out)?;
        return Ok(out);
    }
    idx.read_f32(name)
}

fn read_vector_f32(idx: &StIndex, name: &str, expected: &[usize], add_one: bool, block: [usize; 2]) -> Result<Vec<f32>> {
    let info = idx.info(name)?;
    let conv_3d = expected.len() == 2 && info.shape == [expected[0], 1, expected[1]];
    if info.shape != expected && !conv_3d {
        return Err(bad(format!("{name}: shape {:?}, expected {expected:?}", info.shape)));
    }
    let mut data = if info.dtype == Dtype::F8E4M3 {
        let (rows, cols) = match expected {
            [n] => (1usize, *n),
            [r, c] => (*r, *c),
            _ => (1usize, expected.iter().product()),
        };
        let raw = idx.read(name)?;
        let (scale_info, scale_name) = find_fp8_scale(idx, name)?;
        let kind = classify_fp8_scale_2d(scale_info, rows, cols, block, &scale_name)?;
        let scales = idx.read_f32(&scale_name)?;
        let mut out = vec![0f32; rows * cols];
        dequant_fp8_slice_f32(&raw, &scales, kind, 0, rows, cols, &mut out)?;
        out
    } else {
        idx.read_f32(name)?
    };
    if add_one {
        for v in &mut data {
            *v += 1.0;
        }
    }
    Ok(data)
}

fn permute_rows(data: &mut [f32], rows: usize, cols: usize, map: &[u32]) {
    debug_assert_eq!(map.len(), rows);
    let src = data.to_vec();
    for (i, &j) in map.iter().enumerate() {
        data[i * cols..(i + 1) * cols].copy_from_slice(&src[j as usize * cols..(j as usize + 1) * cols]);
    }
}

fn permute_cols(data: &mut [f32], rows: usize, cols: usize, map: &[u32]) {
    debug_assert_eq!(map.len(), cols);
    let mut scratch = vec![0f32; cols];
    for r in 0..rows {
        let row = &mut data[r * cols..(r + 1) * cols];
        scratch.copy_from_slice(row);
        for (c, &j) in map.iter().enumerate() {
            row[c] = scratch[j as usize];
        }
    }
}

fn halves(mut values: Vec<f32>) -> Vec<f32> {
    values.iter_mut().for_each(|v| *v = ggml_rs::tensor::round_f16(*v));
    values
}

fn read_shard_file(files: &[Arc<File>], shard: usize, start: u64, len: usize) -> Result<Vec<u8>> {
    let f = files
        .get(shard)
        .ok_or_else(|| bad(format!("safetensors shard index {shard} out of range")))?;
    let mut buf = vec![0u8; len];
    read_at(f, &mut buf, start)?;
    Ok(buf)
}

fn check_shard_range(lens: &[u64], shard: usize, start: u64, nbytes: usize, what: &str) -> Result<()> {
    let flen = *lens
        .get(shard)
        .ok_or_else(|| bad(format!("{what}: shard index {shard} out of range")))?;
    let end = start
        .checked_add(nbytes as u64)
        .ok_or_else(|| bad(format!("{what}: offset overflow")))?;
    if end > flen {
        return Err(bad(format!("{what}: byte range {start}..{end} exceeds shard size {flen}")));
    }
    Ok(())
}

/// Read all routed experts of one MoE layer into contiguous `ExpertBlocks` (zero-copy BF16/F16,
/// or block/row/scalar-dequantized BF16 for FP8 checkpoints — supporting both fused 3D and per-expert 2D).
fn read_layer_expert_blocks(
    idx: &StIndex,
    files: &[Arc<File>],
    m: &str,
    cfg: &Config,
    block: [usize; 2],
    shared: [Vec<f32>; 3],
) -> Result<ExpertBlocks> {
    let (h, ff, e) = (cfg.hidden, cfg.moe_ff, cfg.experts);
    let gu_name = [format!("{m}.experts.gate_up_proj"), format!("{m}.experts.gate_up_proj.weight")]
        .into_iter()
        .find(|n| idx.get(n).is_some());
    if let Some(gu_name) = gu_name {
        let dn_name = if idx.get(&format!("{m}.experts.down_proj")).is_some() {
            format!("{m}.experts.down_proj")
        } else {
            format!("{m}.experts.down_proj.weight")
        };
        let gu_info = idx.info(&gu_name)?.clone();
        let dn_info = idx.info(&dn_name)?.clone();
        if gu_info.shape != [e, 2 * ff, h] {
            return Err(bad(format!("{gu_name}: shape {:?}, expected [{e}, {}, {h}]", gu_info.shape, 2 * ff)));
        }
        if dn_info.shape != [e, h, ff] {
            return Err(bad(format!("{dn_name}: shape {:?}, expected [{e}, {h}, {ff}]", dn_info.shape)));
        }
        let (gu_dt, gate, up) = if gu_info.dtype == Dtype::F8E4M3 {
            let (sc_info, sc_name) = find_fp8_scale(idx, &gu_name)?;
            let (kind, shared_sc, per_sc) = classify_fp8_scale_3d(sc_info, e, 2 * ff, h, block, &sc_name)?;
            let gu_raw = read_shard_file(files, gu_info.shard, gu_info.start, gu_info.nbytes as usize)?;
            let sc_raw = read_shard_file(files, sc_info.shard, sc_info.start, sc_info.nbytes as usize)?;
            let mut sc_f32 = vec![0f32; sc_info.numel()];
            decode_slice_f32(sc_info.dtype, &sc_raw, &mut sc_f32)?;
            let per_in = ff * h;
            let per_out = ff * h * 2;
            let mut gate = vec![0u8; e * per_out];
            let mut up = vec![0u8; e * per_out];
            gate.par_chunks_mut(per_out)
                .zip(up.par_chunks_mut(per_out))
                .enumerate()
                .try_for_each(|(i, (gd, ud))| -> Result<()> {
                    let s = if shared_sc { &sc_f32[..per_sc] } else { &sc_f32[i * per_sc..(i + 1) * per_sc] };
                    let base = i * 2 * per_in;
                    dequant_fp8_slice_bf16(&gu_raw[base..base + per_in], s, kind, 0, ff, h, gd)?;
                    dequant_fp8_slice_bf16(&gu_raw[base + per_in..base + 2 * per_in], s, kind, ff, ff, h, ud)?;
                    Ok(())
                })?;
            (GgmlType::BF16, gate, up)
        } else {
            let dt = match gu_info.dtype {
                Dtype::BF16 => GgmlType::BF16,
                Dtype::F16 => GgmlType::F16,
                Dtype::F32 => GgmlType::F32,
                other => return Err(bad(format!("{gu_name}: unsupported fused expert dtype {other:?}"))),
            };
            let gu_raw = read_shard_file(files, gu_info.shard, gu_info.start, gu_info.nbytes as usize)?;
            let per = ff * h * gu_info.dtype.size();
            let mut gate = vec![0u8; e * per];
            let mut up = vec![0u8; e * per];
            for i in 0..e {
                let base = i * 2 * per;
                gate[i * per..(i + 1) * per].copy_from_slice(&gu_raw[base..base + per]);
                up[i * per..(i + 1) * per].copy_from_slice(&gu_raw[base + per..base + 2 * per]);
            }
            (dt, gate, up)
        };
        let (dn_dt, down) = if dn_info.dtype == Dtype::F8E4M3 {
            let (sc_info, sc_name) = find_fp8_scale(idx, &dn_name)?;
            let (kind, shared_sc, per_sc) = classify_fp8_scale_3d(sc_info, e, h, ff, block, &sc_name)?;
            let dn_raw = read_shard_file(files, dn_info.shard, dn_info.start, dn_info.nbytes as usize)?;
            let sc_raw = read_shard_file(files, sc_info.shard, sc_info.start, sc_info.nbytes as usize)?;
            let mut sc_f32 = vec![0f32; sc_info.numel()];
            decode_slice_f32(sc_info.dtype, &sc_raw, &mut sc_f32)?;
            let per_in = h * ff;
            let per_out = h * ff * 2;
            let mut down = vec![0u8; e * per_out];
            down.par_chunks_mut(per_out)
                .enumerate()
                .try_for_each(|(i, dd)| -> Result<()> {
                    let s = if shared_sc { &sc_f32[..per_sc] } else { &sc_f32[i * per_sc..(i + 1) * per_sc] };
                    dequant_fp8_slice_bf16(&dn_raw[i * per_in..(i + 1) * per_in], s, kind, 0, h, ff, dd)
                })?;
            (GgmlType::BF16, down)
        } else {
            let dt = match dn_info.dtype {
                Dtype::BF16 => GgmlType::BF16,
                Dtype::F16 => GgmlType::F16,
                Dtype::F32 => GgmlType::F32,
                other => return Err(bad(format!("{dn_name}: unsupported fused expert dtype {other:?}"))),
            };
            let down = read_shard_file(files, dn_info.shard, dn_info.start, dn_info.nbytes as usize)?;
            (dt, down)
        };
        return Ok(ExpertBlocks {
            hidden: h,
            ff,
            experts: e,
            gate: (gu_dt, gate),
            up: (gu_dt, up),
            down: (dn_dt, down),
            shared,
        });
    }

    // Per-expert 2D tensors (`experts.{e}.{gate,up,down}_proj.weight`), BF16/F16/F32 or FP8 + scale.
    let read_proj = |proj: &str, rows: usize, cols: usize| -> Result<(GgmlType, Vec<u8>)> {
        let first = idx.info(&format!("{m}.experts.0.{proj}.weight"))?.clone();
        let (out_dt, elem_bytes) = match first.dtype {
            Dtype::BF16 | Dtype::F8E4M3 => (GgmlType::BF16, 2usize),
            Dtype::F16 => (GgmlType::F16, 2usize),
            Dtype::F32 => (GgmlType::F32, 4usize),
            other => return Err(bad(format!("{m}.experts.0.{proj}.weight: unsupported dtype {other:?}"))),
        };
        let infos: Vec<(TensorInfo, Option<(TensorInfo, Fp8ScaleKind)>)> = (0..e)
            .map(|i| {
                let name = format!("{m}.experts.{i}.{proj}.weight");
                let info = idx.info(&name)?.clone();
                if info.dtype != first.dtype || info.shape != [rows, cols] {
                    return Err(bad(format!("{name}: {:?} {:?}, expected {:?} [{rows}, {cols}]", info.dtype, info.shape, first.dtype)));
                }
                let scale = if info.dtype == Dtype::F8E4M3 {
                    let (sc, sc_name) = find_fp8_scale(idx, &name)?;
                    let kind = classify_fp8_scale_2d(sc, rows, cols, block, &sc_name)?;
                    Some((sc.clone(), kind))
                } else {
                    None
                };
                Ok((info, scale))
            })
            .collect::<Result<_>>()?;
        let per = rows * cols * elem_bytes;
        let mut out = vec![0u8; e * per];
        out.par_chunks_mut(per).zip(infos.par_iter()).try_for_each(|(dst, (info, scale))| -> Result<()> {
            let raw = read_shard_file(files, info.shard, info.start, info.nbytes as usize)?;
            if let Some((sc, kind)) = scale {
                let sb = read_shard_file(files, sc.shard, sc.start, sc.nbytes as usize)?;
                let mut sv = vec![0f32; sc.numel()];
                decode_slice_f32(sc.dtype, &sb, &mut sv)?;
                dequant_fp8_slice_bf16(&raw, &sv, *kind, 0, rows, cols, dst)?;
            } else {
                dst.copy_from_slice(&raw);
            }
            Ok(())
        })?;
        Ok((out_dt, out))
    };
    let gate = read_proj("gate_proj", ff, h)?;
    let up = read_proj("up_proj", ff, h)?;
    let down = read_proj("down_proj", h, ff)?;
    Ok(ExpertBlocks { hidden: h, ff, experts: e, gate, up, down, shared })
}

// ---------------------------------------------------------------- Disk-streamed experts

#[derive(Clone, Debug)]
struct ScaleRef {
    shard_idx: usize,
    start: u64,
    nbytes: usize,
    dtype: Dtype,
    numel: usize,
    kind: Fp8ScaleKind,
    row_off: usize,
}

#[derive(Clone, Debug)]
struct SliceRef {
    shard_idx: usize,
    start: u64,
    nbytes: usize,
    dtype: Dtype,
    scale: Option<ScaleRef>,
}

struct CachedExpert {
    stamp: u64,
    /// `[gate (ff*h), up (ff*h), down (h*ff)]` stored in f32 for direct host evaluation.
    weights: Arc<[Vec<f32>; 3]>,
}

struct ExpertLru {
    cap: usize,
    clock: u64,
    entries: HashMap<usize, CachedExpert>,
}

impl ExpertLru {
    fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), clock: 0, entries: HashMap::new() }
    }
    fn get(&mut self, e: usize) -> Option<Arc<[Vec<f32>; 3]>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&e)?;
        entry.stamp = self.clock;
        Some(Arc::clone(&entry.weights))
    }
    fn insert(&mut self, e: usize, w: Arc<[Vec<f32>; 3]>) {
        self.clock = self.clock.wrapping_add(1);
        if self.entries.len() >= self.cap && !self.entries.contains_key(&e) {
            if let Some((&victim, _)) = self.entries.iter().min_by_key(|(_, v)| v.stamp) {
                self.entries.remove(&victim);
            }
        }
        self.entries.insert(e, CachedExpert { stamp: self.clock, weights: w });
    }
}

/// On-demand disk-streamed safetensors MoE experts with a bounded per-layer LRU RAM cache.
/// Supports fused 3D and per-expert 2D BF16/F16/F32/FP8 tensors in place, sharing one open
/// file handle per `.safetensors` shard across all layers.
pub(crate) struct SafetensorsDiskExperts {
    hidden: usize,
    ff: usize,
    experts: usize,
    /// `[gate, up, down]` byte ranges for each routed expert `0..experts`.
    slices: Vec<[SliceRef; 3]>,
    /// Shared open file handles indexed by safetensors shard index.
    files: Arc<[Arc<File>]>,
    shared: [Vec<f32>; 3],
    cache: Mutex<ExpertLru>,
}

impl std::fmt::Debug for SafetensorsDiskExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SafetensorsDiskExperts({} experts {}x{}, streamed from disk)", self.experts, self.hidden, self.ff)
    }
}

impl SafetensorsDiskExperts {
    fn open(
        idx: &StIndex,
        files: Arc<[Arc<File>]>,
        file_lens: &[u64],
        m: &str,
        cfg: &Config,
        block: [usize; 2],
        shared: [Vec<f32>; 3],
        cache_slots: usize,
    ) -> Result<Self> {
        let (h, ff, e) = (cfg.hidden, cfg.moe_ff, cfg.experts);
        let gu_name = [format!("{m}.experts.gate_up_proj"), format!("{m}.experts.gate_up_proj.weight")]
            .into_iter()
            .find(|n| idx.get(n).is_some());
        let slices = if let Some(gu_name) = gu_name {
            let dn_name = if idx.get(&format!("{m}.experts.down_proj")).is_some() {
                format!("{m}.experts.down_proj")
            } else {
                format!("{m}.experts.down_proj.weight")
            };
            let gu = idx.info(&gu_name)?.clone();
            let dn = idx.info(&dn_name)?.clone();
            if gu.shape != [e, 2 * ff, h] || dn.shape != [e, h, ff] {
                return Err(bad(format!("{m}: unexpected fused expert shapes {:?} / {:?}", gu.shape, dn.shape)));
            }
            if !matches!(gu.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8E4M3)
                || !matches!(dn.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8E4M3)
            {
                return Err(bad(format!("{m}: unsupported fused expert dtypes {:?} / {:?}", gu.dtype, dn.dtype)));
            }
            let gu_per = ff * h * gu.dtype.size();
            let dn_per = h * ff * dn.dtype.size();
            check_shard_range(file_lens, gu.shard, gu.start, e * 2 * gu_per, &gu_name)?;
            check_shard_range(file_lens, dn.shard, dn.start, e * dn_per, &dn_name)?;
            let gu_sc = if gu.dtype == Dtype::F8E4M3 {
                let (sc, sc_name) = find_fp8_scale(idx, &gu_name)?;
                let (kind, shared_sc, per_sc) = classify_fp8_scale_3d(sc, e, 2 * ff, h, block, &sc_name)?;
                let per_bytes = per_sc * sc.dtype.size();
                let total_bytes = if shared_sc { per_bytes } else { e * per_bytes };
                check_shard_range(file_lens, sc.shard, sc.start, total_bytes, &sc_name)?;
                Some((sc.clone(), kind, shared_sc, per_sc, per_bytes))
            } else {
                None
            };
            let dn_sc = if dn.dtype == Dtype::F8E4M3 {
                let (sc, sc_name) = find_fp8_scale(idx, &dn_name)?;
                let (kind, shared_sc, per_sc) = classify_fp8_scale_3d(sc, e, h, ff, block, &sc_name)?;
                let per_bytes = per_sc * sc.dtype.size();
                let total_bytes = if shared_sc { per_bytes } else { e * per_bytes };
                check_shard_range(file_lens, sc.shard, sc.start, total_bytes, &sc_name)?;
                Some((sc.clone(), kind, shared_sc, per_sc, per_bytes))
            } else {
                None
            };
            (0..e)
                .map(|i| {
                    let g_off = gu.start + (i * 2 * gu_per) as u64;
                    let make_gu_sc = |row_off: usize| {
                        gu_sc.as_ref().map(|(sc, kind, shared_sc, per_sc, per_bytes)| ScaleRef {
                            shard_idx: sc.shard,
                            start: sc.start + if *shared_sc { 0 } else { (i * *per_bytes) as u64 },
                            nbytes: *per_bytes,
                            dtype: sc.dtype,
                            numel: *per_sc,
                            kind: *kind,
                            row_off,
                        })
                    };
                    let d_sc = dn_sc.as_ref().map(|(sc, kind, shared_sc, per_sc, per_bytes)| ScaleRef {
                        shard_idx: sc.shard,
                        start: sc.start + if *shared_sc { 0 } else { (i * *per_bytes) as u64 },
                        nbytes: *per_bytes,
                        dtype: sc.dtype,
                        numel: *per_sc,
                        kind: *kind,
                        row_off: 0,
                    });
                    [
                        SliceRef { shard_idx: gu.shard, start: g_off, nbytes: gu_per, dtype: gu.dtype, scale: make_gu_sc(0) },
                        SliceRef { shard_idx: gu.shard, start: g_off + gu_per as u64, nbytes: gu_per, dtype: gu.dtype, scale: make_gu_sc(ff) },
                        SliceRef { shard_idx: dn.shard, start: dn.start + (i * dn_per) as u64, nbytes: dn_per, dtype: dn.dtype, scale: d_sc },
                    ]
                })
                .collect()
        } else {
            let mut out = Vec::with_capacity(e);
            for i in 0..e {
                let mut one = Vec::with_capacity(3);
                for (proj, rows, cols) in [("gate_proj", ff, h), ("up_proj", ff, h), ("down_proj", h, ff)] {
                    let name = format!("{m}.experts.{i}.{proj}.weight");
                    let info = idx.info(&name)?.clone();
                    if info.shape != [rows, cols] || !matches!(info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8E4M3) {
                        return Err(bad(format!("{name}: unsupported {:?} {:?}", info.dtype, info.shape)));
                    }
                    let need = rows * cols * info.dtype.size();
                    if info.nbytes as usize != need {
                        return Err(bad(format!("{name}: nbytes {} != expected {need}", info.nbytes)));
                    }
                    check_shard_range(file_lens, info.shard, info.start, need, &name)?;
                    let scale = if info.dtype == Dtype::F8E4M3 {
                        let (sc, sc_name) = find_fp8_scale(idx, &name)?;
                        let kind = classify_fp8_scale_2d(sc, rows, cols, block, &sc_name)?;
                        let sneed = sc.numel() * sc.dtype.size();
                        if sc.nbytes as usize != sneed {
                            return Err(bad(format!("{sc_name}: nbytes {} != expected {sneed}", sc.nbytes)));
                        }
                        check_shard_range(file_lens, sc.shard, sc.start, sneed, &sc_name)?;
                        Some(ScaleRef {
                            shard_idx: sc.shard,
                            start: sc.start,
                            nbytes: sneed,
                            dtype: sc.dtype,
                            numel: sc.numel(),
                            kind,
                            row_off: 0,
                        })
                    } else {
                        None
                    };
                    one.push(SliceRef { shard_idx: info.shard, start: info.start, nbytes: need, dtype: info.dtype, scale });
                }
                let [g, u, d]: [SliceRef; 3] = one.try_into().expect("three projections");
                out.push([g, u, d]);
            }
            out
        };
        Ok(Self {
            hidden: h,
            ff,
            experts: e,
            slices,
            files,
            shared,
            cache: Mutex::new(ExpertLru::new(cache_slots)),
        })
    }

    fn read_slice(&self, s: &SliceRef, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; s.nbytes];
        read_at(&self.files[s.shard_idx], &mut raw, s.start)?;
        let mut out = vec![0f32; rows * cols];
        if let Some(sc) = &s.scale {
            let mut sb = vec![0u8; sc.nbytes];
            read_at(&self.files[sc.shard_idx], &mut sb, sc.start)?;
            let mut scales = vec![0f32; sc.numel];
            decode_slice_f32(sc.dtype, &sb, &mut scales)?;
            dequant_fp8_slice_f32(&raw, &scales, sc.kind, sc.row_off, rows, cols, &mut out)?;
        } else {
            decode_slice_f32(s.dtype, &raw, &mut out)?;
        }
        Ok(out)
    }

    fn expert(&self, e: usize) -> Result<Arc<[Vec<f32>; 3]>> {
        if let Some(hit) = self.cache.lock().unwrap_or_else(|p| p.into_inner()).get(e) {
            return Ok(hit);
        }
        let s = &self.slices[e];
        let g = self.read_slice(&s[0], self.ff, self.hidden)?;
        let u = self.read_slice(&s[1], self.ff, self.hidden)?;
        let d = self.read_slice(&s[2], self.hidden, self.ff)?;
        let w = Arc::new([g, u, d]);
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(e, Arc::clone(&w));
        Ok(w)
    }
}

fn matvec(w: &[f32], k: usize, x: &[f32], y: &mut [f32]) {
    for (row, out) in w.chunks_exact(k).zip(y.iter_mut()) {
        *out = row.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32;
    }
}

fn run_mlp(w: &[Vec<f32>; 3], h: usize, ff: usize, xr: &[f32], scale: f32) -> Vec<f32> {
    let (mut a, mut b, mut y) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; h]);
    matvec(&w[0], h, xr, &mut a);
    matvec(&w[1], h, xr, &mut b);
    for (av, &bv) in a.iter_mut().zip(&b) {
        *av = (*av / (1.0 + (-*av).exp())) * bv;
    }
    matvec(&w[2], ff, &a, &mut y);
    for v in &mut y {
        *v *= scale;
    }
    y
}

impl Experts for SafetensorsDiskExperts {
    fn on_host(&self) -> bool {
        true
    }

    fn forward(&self, x: &Tensor, logits: &Tensor, top_k: usize) -> Tensor {
        let (h, f, n) = (self.hidden, self.ff, self.experts);
        let xh = x.to_host();
        let lh = logits.to_host();
        let (xs, ls) = (xh.data(), lh.data());
        let rows = xs.len() / h;
        let assign: Vec<Vec<(usize, f32)>> = (0..rows)
            .map(|r| route(&ls[r * (n + 1)..(r + 1) * (n + 1)], top_k))
            .collect();
        let mut by: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for (r, a) in assign.iter().enumerate() {
            for &(e, w) in &a[..a.len().saturating_sub(1)] {
                by[e].push((r, w));
            }
        }
        let active: Vec<(usize, &[(usize, f32)])> = by
            .iter()
            .enumerate()
            .filter(|(_, list)| !list.is_empty())
            .map(|(e, list)| (e, list.as_slice()))
            .collect();
        let partials: Vec<Vec<(usize, Vec<f32>)>> = active
            .par_iter()
            .map(|&(e, list)| match self.expert(e) {
                Ok(w) => list
                    .iter()
                    .map(|&(r, scale)| (r, run_mlp(&w, h, f, &xs[r * h..(r + 1) * h], scale)))
                    .collect(),
                Err(err) => {
                    eprintln!("Qwen4 / Flash-Next: disk expert {e} read error: {err}");
                    Vec::new()
                }
            })
            .collect();
        let mut out = vec![0f32; rows * h];
        for group in partials {
            for (r, y) in group {
                let dst = &mut out[r * h..(r + 1) * h];
                for (o, v) in dst.iter_mut().zip(y) {
                    *o += v;
                }
            }
        }
        // Add sigmoid-gated shared expert.
        let shared_outs: Vec<Vec<f32>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let sw = assign[r].last().map_or(0.0, |&(_, w)| w);
                run_mlp(&self.shared, h, f, &xs[r * h..(r + 1) * h], sw)
            })
            .collect();
        for (r, sy) in shared_outs.into_iter().enumerate() {
            let dst = &mut out[r * h..(r + 1) * h];
            for (o, v) in dst.iter_mut().zip(sy) {
                *o += v;
            }
        }
        Tensor::from_vec(out, vec![rows, h])
    }
}

/// How routed experts are loaded from a base/FP8 safetensors checkpoint.
pub(crate) enum ExpertMode<'a> {
    /// Load every layer's experts via `ExpertsMaker` (GPU-resident, GPU+RAM cached, or host RAM).
    Resident(ExpertsMaker<'a>),
    /// Stream routed experts directly from the `.safetensors` files with `cache_slots` LRU entries per layer.
    DiskStream { cache_slots: usize },
}

/// Load a base (BF16/F16/F32) or block-scaled FP8 Qwen4-MoE / Qwen3.8-Flash-Next safetensors checkpoint
/// directly in place, splitting layers across `backends`.
pub(crate) fn load(
    path: &Path,
    backends: Vec<Arc<dyn Backend>>,
    float: FloatMaker<'_>,
    expert_mode: ExpertMode<'_>,
    load_mtp: bool,
) -> Result<FlashNext> {
    if !super::detect_safetensors(path) {
        return Err(bad("not a base or FP8 Qwen4 / Qwen3.8-Flash-Next safetensors checkpoint"));
    }
    let cfg = Config::read(path)?;
    if cfg.shared_ff != cfg.moe_ff {
        return Err(bad("the shared expert must be as wide as the routed ones"));
    }
    let tok = load_tokenizer(path, cfg.vocab, cfg.is_qwen4)?;
    let idx = StIndex::open(path)?;
    // Open each `.safetensors` shard once and share across all layers, disk experts, and PLE n-gram table.
    let shard_files: Arc<[Arc<File>]> = (0..idx.shard_count())
        .map(|i| File::open(idx.shard_path(i)).map(Arc::new))
        .collect::<std::io::Result<Vec<_>>>()?
        .into();
    let shard_lens: Vec<u64> = shard_files
        .iter()
        .map(|f| f.metadata().map(|m| m.len()))
        .collect::<std::io::Result<_>>()?;
    let block = fp8_block_size(path);
    let p = if idx.get("model.language_model.embed_tokens.weight").is_some() {
        "model.language_model"
    } else {
        "model"
    };
    let h = cfg.hidden;
    let width = cfg.streams * h;
    let (nk, nv, kd, vd, conv) = (cfg.nk, cfg.nv, cfg.kd, cfg.vd, cfg.conv);
    let qkv = 2 * nk * kd + nv * vd;
    let vm = value_map(nk, nv, vd);
    let hm = value_map(nk, nv, 1);
    let qm: Vec<u32> = (0..(2 * nk * kd) as u32).chain(vm.iter().map(|v| v + 2 * (nk * kd) as u32)).collect();

    let embed_info = idx.info(&format!("{p}.embed_tokens.weight"))?.clone();
    if embed_info.shape != [cfg.vocab, h] || !matches!(embed_info.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
        return Err(bad(format!("invalid embedding table {:?} {:?}", embed_info.dtype, embed_info.shape)));
    }

    let tensor = |device: usize, name: &str, shape: &[usize], add_one: bool, row_map: Option<&[u32]>| -> Result<Tensor> {
        let mut data = read_vector_f32(&idx, name, shape, add_one, block)?;
        if let Some(map) = row_map {
            let cols = data.len() / map.len();
            permute_rows(&mut data, map.len(), cols, map);
        }
        Ok(backends[device].to_device(Tensor::from_vec(data, shape.to_vec())))
    };
    let dense = |device: usize, values: Vec<f32>, rows: usize, cols: usize| -> Weight {
        Weight::Dense(backends[device].to_device(Tensor::from_vec(halves(values), vec![rows, cols])))
    };
    let packed = |device: usize, name: &str, k: usize, n: usize, col_map: Option<&[u32]>, row_map: Option<&[u32]>| -> Result<Weight> {
        let mut data = read_matrix_f32(&idx, name, n, k, block)?;
        if let Some(rm) = row_map {
            permute_rows(&mut data, n, k, rm);
        }
        if let Some(cm) = col_map {
            permute_cols(&mut data, n, k, cm);
        }
        Ok(Weight::Packed(float(device, data, n, k).map_err(|e| bad(format!("{name}: {e}")))?))
    };
    let hyper = |device: usize, hp: &str, site: bool| -> Result<HyperMix> {
        let down_name = format!("{hp}.input_mix_weight_down.weight");
        let rank = idx.info(&down_name)?.shape.first().copied().unwrap_or(0);
        if rank == 0 {
            return Err(bad(format!("{down_name} has zero rank")));
        }
        let writes = if site { cfg.streams } else { 0 };
        let mut down = read_matrix_f32(&idx, &down_name, rank, width, block)?;
        if site {
            down.extend(read_matrix_f32(&idx, &format!("{hp}.block_inject_weight.weight"), cfg.streams, width, block)?);
        }
        let up = read_matrix_f32(&idx, &format!("{hp}.input_mix_weight_up.weight"), width, rank, block)?;
        let mut padded = Vec::with_capacity(width * (rank + writes));
        for row in up.chunks_exact(rank) {
            padded.extend_from_slice(row);
            padded.extend(std::iter::repeat_n(0.0, writes));
        }
        Ok(HyperMix {
            norm: tensor(device, &format!("{hp}.hc_norm.weight"), &[width], true, None)?,
            down: backends[device].to_device(Tensor::from_vec(halves(down), vec![rank + writes, width])),
            up: backends[device].to_device(Tensor::from_vec(halves(padded), vec![width, rank + writes])),
            rank,
            site,
            packed: false,
        })
    };
    let load_experts = |device: usize, m: &str| -> Result<Box<dyn Experts>> {
        let shared = [
            halves(read_matrix_f32(&idx, &format!("{m}.shared_expert.gate_proj.weight"), cfg.shared_ff, h, block)?),
            halves(read_matrix_f32(&idx, &format!("{m}.shared_expert.up_proj.weight"), cfg.shared_ff, h, block)?),
            halves(read_matrix_f32(&idx, &format!("{m}.shared_expert.down_proj.weight"), h, cfg.shared_ff, block)?),
        ];
        match &expert_mode {
            ExpertMode::Resident(make) => {
                let eb = read_layer_expert_blocks(&idx, &shard_files, m, &cfg, block, shared)?;
                make(device, eb)
            }
            ExpertMode::DiskStream { cache_slots } => Ok(Box::new(SafetensorsDiskExperts::open(
                &idx,
                Arc::clone(&shard_files),
                &shard_lens,
                m,
                &cfg,
                block,
                shared,
                *cache_slots,
            )?)),
        }
    };

    let load_layer = |i: usize| -> Result<Layer> {
        let device = i * backends.len() / cfg.layers;
        let lp = format!("{p}.layers.{i}");
        let mixer = if cfg.attention[i] {
            let a = format!("{lp}.self_attn");
            let (iq, ik) = (cfg.index_heads * cfg.index_dim, cfg.index_dim);
            let qk_name = format!("{a}.indexer.index_qk_proj.weight");
            let index_qk = if idx.get(&qk_name).is_some() {
                packed(device, &qk_name, h, iq + ik, None, None)?
            } else {
                let mut v = read_matrix_f32(&idx, &format!("{a}.indexer.index_q_proj.weight"), iq, h, block)?;
                v.extend(read_matrix_f32(&idx, &format!("{a}.indexer.index_k_proj.weight"), ik, h, block)?);
                Weight::Packed(float(device, v, iq + ik, h).map_err(|e| bad(format!("{a}'s indexer: {e}")))?)
            };
            Mixer::Attn(Attn {
                q: packed(device, &format!("{a}.q_proj.weight"), h, 2 * cfg.heads * cfg.head_dim, None, None)?,
                k: packed(device, &format!("{a}.k_proj.weight"), h, cfg.kv_heads * cfg.head_dim, None, None)?,
                v: packed(device, &format!("{a}.v_proj.weight"), h, cfg.kv_heads * cfg.head_dim, None, None)?,
                o: packed(device, &format!("{a}.o_proj.weight"), cfg.heads * cfg.head_dim, h, None, None)?,
                q_norm: tensor(device, &format!("{a}.q_norm.weight"), &[cfg.head_dim], true, None)?,
                k_norm: tensor(device, &format!("{a}.k_norm.weight"), &[cfg.head_dim], true, None)?,
                index_qk,
                index_q_norm: tensor(device, &format!("{a}.indexer.q_layernorm.weight"), &[ik], true, None)?,
                index_k_norm: tensor(device, &format!("{a}.indexer.k_layernorm.weight"), &[ik], true, None)?,
                index_slot: cfg.layers + 1 + cfg.attention[..i].iter().filter(|&&a| a).count(),
            })
        } else {
            let a = format!("{lp}.linear_attn");
            let mut beta = read_matrix_f32(&idx, &format!("{a}.in_proj_b.weight"), nv, h, block)?;
            let mut alpha = read_matrix_f32(&idx, &format!("{a}.in_proj_a.weight"), nv, h, block)?;
            permute_rows(&mut beta, nv, h, &hm);
            permute_rows(&mut alpha, nv, h, &hm);
            beta.extend(alpha);
            let mut av = read_vector_f32(&idx, &format!("{a}.A_log"), &[nv], false, block)?;
            for v in &mut av {
                *v = -v.exp();
            }
            let av: Vec<f32> = hm.iter().map(|&j| av[j as usize]).collect();
            Mixer::Gdn(Gdn {
                qkv: packed(device, &format!("{a}.in_proj_qkv.weight"), h, qkv, None, Some(&qm))?,
                z: packed(device, &format!("{a}.in_proj_z.weight"), h, nv * vd, None, Some(&vm))?,
                ba: dense(device, beta, 2 * nv, h),
                a: backends[device].to_device(Tensor::from_vec(av, vec![nv])),
                dt_bias: tensor(device, &format!("{a}.dt_bias"), &[nv], false, Some(&hm))?,
                conv: tensor(device, &format!("{a}.conv1d.weight"), &[qkv, conv], false, Some(&qm))?,
                norm: tensor(device, &format!("{a}.norm.weight"), &[vd], false, None)?,
                // out_proj takes tiled value-head channels (`x_tiled[c] = x_hf[vm[c]]`), so reorder columns by `vm`.
                out: packed(device, &format!("{a}.out_proj.weight"), nv * vd, h, Some(&vm), None)?,
            })
        };
        let m = format!("{lp}.mlp");
        let made = load_experts(device, &m)?;
        let mut router = read_matrix_f32(&idx, &format!("{m}.gate.weight"), cfg.experts, h, block)?;
        router.extend(
            read_vector_f32(&idx, &format!("{m}.shared_expert_gate.weight"), &[1, h], false, block)
                .or_else(|_| read_vector_f32(&idx, &format!("{m}.shared_expert_gate.weight"), &[h], false, block))?,
        );
        Ok(Layer {
            device,
            attn_hc: hyper(device, &format!("{lp}.attn_hyper_connection"), true)?,
            mlp_hc: hyper(device, &format!("{lp}.mlp_hyper_connection"), true)?,
            mixer,
            moe: Moe { router: dense(device, router, cfg.experts + 1, h), experts: made },
        })
    };

    // Load two layers at a time to bound peak host staging RAM on large BF16 checkpoints.
    const WORKERS: usize = 2;
    let mut loaded: Vec<Option<Layer>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..WORKERS)
            .map(|w| {
                let load_layer = &load_layer;
                scope.spawn(move || (w..cfg.layers).step_by(WORKERS).map(|i| load_layer(i).map(|l| (i, l))).collect::<Result<Vec<_>>>())
            })
            .collect();
        let mut out: Vec<Option<Layer>> = (0..cfg.layers).map(|_| None).collect();
        for w in workers {
            for (i, layer) in w.join().expect("safetensors layer loader")? {
                out[i] = Some(layer);
            }
        }
        Ok::<_, oaiy_engine::Error>(out)
    })?;
    let layers: Vec<Layer> = loaded.iter_mut().map(|l| l.take().expect("every layer")).collect();

    // PLE n-gram layer (table stays on disk across all shards / files).
    let pd = layers[cfg.ple_layer].device;
    let pp = format!("{p}.layers.{}.ple", cfg.ple_layer);
    let heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
    let row_dim = cfg.ple_row_dim();
    let ple_table = NgramTable::open_safetensors(&idx, Arc::clone(&shard_files), &format!("{pp}.ple_embedding"), heads, row_dim)?;
    if ple_table.multipliers.len() < cfg.ngram {
        return Err(bad("n-gram table: a multiplier is missing"));
    }
    let ple = Ple {
        table: ple_table,
        key: dense(pd, read_matrix_f32(&idx, &format!("{pp}.key_proj.weight"), width, cfg.ple_dim, block)?, width, cfg.ple_dim),
        value: dense(pd, read_matrix_f32(&idx, &format!("{pp}.value_proj.weight"), h, cfg.ple_dim, block)?, h, cfg.ple_dim),
        norm_key: tensor(pd, &format!("{pp}.norm_key.weight"), &[width], true, None)?,
        norm_query: tensor(pd, &format!("{pp}.norm_query.weight"), &[width], true, None)?,
        norm_conv: tensor(pd, &format!("{pp}.norm_conv.weight"), &[width], true, None)?,
        conv: tensor(pd, &format!("{pp}.conv1d.weight"), &[width, cfg.ple_kernel], false, None)?,
    };

    let last = backends.len() - 1;
    let collapse = hyper(last, &format!("{p}.hyper_connection_mixer"), false)?;
    let head_name = if idx.get("lm_head.weight").is_some() {
        "lm_head.weight".to_string()
    } else {
        format!("{p}.embed_tokens.weight")
    };
    let head = packed(last, &head_name, h, cfg.vocab, None, None)?;

    let mtp_merged = ["mtp.fc.weight", "mtp.eh_proj.weight"]
        .into_iter()
        .find(|n| idx.get(n).is_some());
    let mtp = if load_mtp && (idx.get("mtp.fc_embedding.weight").is_some() || mtp_merged.is_some()) {
        let (a, m) = ("mtp.layers.0.self_attn", "mtp.layers.0.mlp");
        let (fc_e, fc_h) = if idx.get("mtp.fc_embedding.weight").is_some() {
            (
                packed(last, "mtp.fc_embedding.weight", h, h, None, None)?,
                packed(last, "mtp.fc_hidden.weight", h, h, None, None)?,
            )
        } else {
            let name = mtp_merged.expect("merged mtp projection");
            let vals = read_matrix_f32(&idx, name, h, 2 * h, block)?;
            let mut ve = Vec::with_capacity(h * h);
            let mut vh = Vec::with_capacity(h * h);
            for row in vals.chunks_exact(2 * h) {
                ve.extend_from_slice(&row[..h]);
                vh.extend_from_slice(&row[h..]);
            }
            (
                Weight::Packed(float(last, ve, h, h).map_err(|e| bad(format!("{name} [e]: {e}")))?),
                Weight::Packed(float(last, vh, h, h).map_err(|e| bad(format!("{name} [h]: {e}")))?),
            )
        };
        let mut router = read_matrix_f32(&idx, &format!("{m}.gate.weight"), cfg.experts, h, block)?;
        router.extend(
            read_vector_f32(&idx, &format!("{m}.shared_expert_gate.weight"), &[1, h], false, block)
                .or_else(|_| read_vector_f32(&idx, &format!("{m}.shared_expert_gate.weight"), &[h], false, block))?,
        );
        Some(FnMtp {
            enorm: tensor(last, "mtp.pre_fc_norm_embedding.weight", &[h], true, None)?,
            hnorm: tensor(last, "mtp.pre_fc_norm_hidden.weight", &[width], true, None)?,
            fc_e,
            fc_h,
            attn_hc: hyper(last, "mtp.layers.0.attn_hyper_connection", true)?,
            mlp_hc: hyper(last, "mtp.layers.0.mlp_hyper_connection", true)?,
            mixer: hyper(last, "mtp.hyper_connection_mixer", false)?,
            q: packed(last, &format!("{a}.q_proj.weight"), h, 2 * cfg.heads * cfg.head_dim, None, None)?,
            k: packed(last, &format!("{a}.k_proj.weight"), h, cfg.kv_heads * cfg.head_dim, None, None)?,
            v: packed(last, &format!("{a}.v_proj.weight"), h, cfg.kv_heads * cfg.head_dim, None, None)?,
            o: packed(last, &format!("{a}.o_proj.weight"), cfg.heads * cfg.head_dim, h, None, None)?,
            q_norm: tensor(last, &format!("{a}.q_norm.weight"), &[cfg.head_dim], true, None)?,
            k_norm: tensor(last, &format!("{a}.k_norm.weight"), &[cfg.head_dim], true, None)?,
            router: Tensor::from_vec(halves(router), vec![cfg.experts + 1, h]),
            experts: load_experts(last, m)?,
        })
    } else {
        None
    };

    let embed_file = File::open(idx.shard_path(embed_info.shard))?;
    Ok(FlashNext {
        tokenizer: tok,
        embed: Embed::Plain(embed_file, embed_info.start, embed_info.dtype),
        layers,
        ple,
        collapse,
        head,
        devices: backends,
        cudas: Vec::new(),
        decoded: Default::default(),
        chain: Default::default(),
        mtp,
        config: cfg,
        placed: Default::default(),
        pick: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::flashnext::gguf_file;
    use ggml_rs::CpuBackend;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("oaiy-qwen4-{label}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let end = offset + data.len();
            let shape_s = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        header.push('}');
        let hb = header.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hb).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i64_bytes(vals: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Encode small magnitudes exactly into F8_E4M3 by finding the nearest finite codepoint.
    fn f32_to_fp8_e4m3(v: f32) -> u8 {
        let mut best = 0u8;
        let mut best_err = f32::INFINITY;
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                continue; // NaN in E4M3FN
            }
            let err = (fp8_e4m3_to_f32(b) - v).abs();
            if err < best_err {
                best_err = err;
                best = b;
            }
        }
        best
    }

    fn next_val(seed: &mut u64, scale: f32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let u = ((*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32;
        // Round through BF16 so BF16 safetensors and F32 GGUF start from identical values.
        bf16_to_f32(f32_to_bf16(u * scale))
    }

    fn gen_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| next_val(seed, scale)).collect()
    }

    struct CpuBlockExperts(ExpertBlocks);
    impl std::fmt::Debug for CpuBlockExperts {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CpuBlockExperts")
        }
    }
    impl Experts for CpuBlockExperts {
        fn on_host(&self) -> bool {
            true
        }
        fn forward(&self, x: &Tensor, logits: &Tensor, top_k: usize) -> Tensor {
            let (rows, h, ff, e) = (x.dim(0), self.0.hidden, self.0.ff, self.0.experts);
            let deq = |(t, b): &(GgmlType, Vec<u8>), n: usize| {
                let mut v = vec![0f32; n];
                ggml_quants::dequantize(*t, b, &mut v).unwrap();
                v
            };
            let g = deq(&self.0.gate, e * ff * h);
            let u = deq(&self.0.up, e * ff * h);
            let d = deq(&self.0.down, e * h * ff);
            let xd = x.to_host();
            let ld = logits.to_host();
            let mut out = vec![0f32; rows * h];
            for r in 0..rows {
                let xr = &xd.data()[r * h..(r + 1) * h];
                let assign = route(&ld.data()[r * (e + 1)..(r + 1) * (e + 1)], top_k);
                for &(idx, w) in &assign[..top_k] {
                    let y = run_mlp(
                        &[
                            g[idx * ff * h..(idx + 1) * ff * h].to_vec(),
                            u[idx * ff * h..(idx + 1) * ff * h].to_vec(),
                            d[idx * h * ff..(idx + 1) * h * ff].to_vec(),
                        ],
                        h,
                        ff,
                        xr,
                        w,
                    );
                    for (o, v) in out[r * h..(r + 1) * h].iter_mut().zip(y) {
                        *o += v;
                    }
                }
                let sw = assign[top_k].1;
                let sy = run_mlp(&self.0.shared, h, ff, xr, sw);
                for (o, v) in out[r * h..(r + 1) * h].iter_mut().zip(sy) {
                    *o += v;
                }
            }
            Tensor::from_vec(out, vec![rows, h])
        }
    }

    fn write_gguf(path: &Path, kvs: &[(&str, GgufVal)], tensors: &[(&str, &[u64], u32, Vec<u8>)]) {
        let mut buf = Vec::new();
        let wstr = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            wstr(&mut buf, k);
            match v {
                GgufVal::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufVal::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    wstr(&mut buf, s);
                }
                GgufVal::StrArr(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        wstr(&mut buf, s);
                    }
                }
                GgufVal::I32Arr(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for &x in items {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufVal::BoolArr(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for &x in items {
                        buf.push(u8::from(x));
                    }
                }
                GgufVal::U32Arr(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for &x in items {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufVal::I64Arr(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&11u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for &x in items {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        let mut rel = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, dtype, data) in tensors {
            rel = (rel + 31) & !31;
            offsets.push(rel);
            wstr(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&dtype.to_le_bytes());
            buf.extend_from_slice(&rel.to_le_bytes());
            rel += data.len() as u64;
        }
        let data_start = (buf.len() + 31) & !31;
        buf.resize(data_start, 0);
        for ((_, _, _, data), off) in tensors.iter().zip(offsets) {
            let at = data_start + off as usize;
            if buf.len() < at {
                buf.resize(at, 0);
            }
            buf.extend_from_slice(data);
        }
        std::fs::write(path, buf).unwrap();
    }

    enum GgufVal {
        U32(u32),
        F32(f32),
        Str(&'static str),
        StrArr(Vec<String>),
        I32Arr(Vec<i32>),
        BoolArr(Vec<bool>),
        U32Arr(Vec<u32>),
        I64Arr(Vec<i64>),
    }

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let rms = (b.iter().map(|&v| v * v).sum::<f32>() / b.len() as f32).sqrt().max(1e-6);
        a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max) / rms
    }

    #[test]
    fn base_qwen4_bf16_resident_disk_and_merged_gguf_produce_matching_logits() {
        let tmp = TempDir::new("bf16-gguf-parity");
        let sf_dir = tmp.0.join("Qwen4-Tiny");
        std::fs::create_dir_all(sf_dir.join("tokenizer-compat")).unwrap();

        let (h, s, rank) = (16usize, 4usize, 8usize);
        let width = s * h;
        let (heads, kv_heads, hd, rope_dim) = (2usize, 1usize, 8usize, 4usize);
        let (nk, nv, kd, vd, conv) = (2usize, 4usize, 4usize, 4usize, 4usize);
        let qkv = 2 * nk * kd + nv * vd;
        let (experts, top_k, ff) = (4usize, 2usize, 16usize);
        let (ngram, hpn, row_dim) = (3usize, 2usize, 4usize);
        let ple_heads = (ngram - 1) * hpn; // 4
        let ple_dim = ple_heads * row_dim; // 16
        let ple_kernel = 4usize;
        let (ih, id, iratio, ibudget) = (2usize, 8usize, 4usize, 16usize);
        let vocab = 16usize;
        let (im_end, endoftext) = (14u32, 15u32);

        // config.json mirroring official Qwen/Qwen4-35B-A3B layout (list eos_token_id, 1-based ple_layer_ids).
        std::fs::write(
            sf_dir.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["Qwen4MoeForConditionalGeneration"],
                  "model_type": "qwen4_moe",
                  "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "hidden_size": {h},
                    "num_hidden_layers": 2,
                    "num_attention_heads": {heads},
                    "num_key_value_heads": {kv_heads},
                    "head_dim": {hd},
                    "rms_norm_eps": 1e-6,
                    "vocab_size": {vocab},
                    "linear_num_key_heads": {nk},
                    "linear_num_value_heads": {nv},
                    "linear_key_head_dim": {kd},
                    "linear_value_head_dim": {vd},
                    "linear_conv_kernel_dim": {conv},
                    "num_experts": {experts},
                    "num_experts_per_tok": {top_k},
                    "moe_intermediate_size": {ff},
                    "shared_expert_intermediate_size": {ff},
                    "hc_count": {s},
                    "layer_types": ["linear_attention", "full_attention"],
                    "ple_layer_ids": [2],
                    "ple_embed_dim": {ple_dim},
                    "ple_conv_kernel_size": {ple_kernel},
                    "ngram_size": {ngram},
                    "heads_per_ngram": {hpn},
                    "eos_token_id": [{im_end}, {endoftext}],
                    "max_position_embeddings": 1024,
                    "indexer_n_heads": {ih},
                    "indexer_head_dim": {id},
                    "indexer_budget": {ibudget},
                    "indexer_compress_ratio": {iratio},
                    "rope_parameters": {{"partial_rotary_factor": 0.5, "rope_theta": 10000000}}
                  }}
                }}"#
            ),
        )
        .unwrap();

        // Tokenizer inside tokenizer-compat/tokenizer.json (official Qwen4 layout: no root tokenizer.json).
        let mut vocab_entries = Vec::new();
        let mut gguf_tokens = Vec::new();
        let mut gguf_ttypes = Vec::new();
        for i in 0..vocab {
            let tok = match i as u32 {
                x if x == im_end => "<|im_end|>".to_string(),
                x if x == endoftext => "<|endoftext|>".to_string(),
                _ => format!("{}", (b'a' + i as u8) as char),
            };
            if i < 14 {
                vocab_entries.push(format!("\"{tok}\":{i}"));
            }
            gguf_tokens.push(tok);
            gguf_ttypes.push(if i >= 14 { 3 } else { 1 });
        }
        std::fs::write(
            sf_dir.join("tokenizer-compat").join("tokenizer.json"),
            format!(
                r#"{{
                  "normalizer": null,
                  "model": {{"type": "BPE", "ignore_merges": true, "vocab": {{{}}}, "merges": []}},
                  "added_tokens": [
                    {{"id": {im_end}, "content": "<|im_end|>", "special": true}},
                    {{"id": {endoftext}, "content": "<|endoftext|>", "special": true}}
                  ]
                }}"#,
                vocab_entries.join(",")
            ),
        )
        .unwrap();

        let mut seed = 0x517cc1b727220a95u64;
        let mut st_main: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut st_ple_a: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut st_ple_b: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut gg_tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();

        let add_norm = |st: &mut Vec<_>, gg: &mut Vec<_>, st_name: String, gg_name: String, w_zero_centered: &[f32]| {
            st.push((st_name, "BF16", vec![w_zero_centered.len()], bf16_bytes(w_zero_centered)));
            let plus1: Vec<f32> = w_zero_centered.iter().map(|&v| v + 1.0).collect();
            gg.push((gg_name, vec![plus1.len() as u64], 0, f32_bytes(&plus1)));
        };
        let add_hc = |seed: &mut u64, st: &mut Vec<_>, gg: &mut Vec<_>, st_p: &str, gg_p: &str, site: bool| {
            let norm = gen_vec(seed, width, 0.1);
            let down = gen_vec(seed, rank * width, 0.08);
            let up = gen_vec(seed, width * rank, 0.08);
            add_norm(st, gg, format!("{st_p}.hc_norm.weight"), format!("{gg_p}_norm.weight"), &norm);
            st.push((format!("{st_p}.input_mix_weight_down.weight"), "BF16", vec![rank, width], bf16_bytes(&down)));
            st.push((format!("{st_p}.input_mix_weight_up.weight"), "BF16", vec![width, rank], bf16_bytes(&up)));
            gg.push((format!("{gg_p}_up.weight"), vec![rank as u64, width as u64], 0, f32_bytes(&up)));
            if site {
                let inj = gen_vec(seed, s * width, 0.08);
                st.push((format!("{st_p}.block_inject_weight.weight"), "BF16", vec![s, width], bf16_bytes(&inj)));
                // Merged llama.cpp hc_*_down_inject.weight ([width, rank + s] in ggml order)
                let mut merged = down;
                merged.extend_from_slice(&inj);
                gg.push((format!("{gg_p}_down_inject.weight"), vec![width as u64, (rank + s) as u64], 0, f32_bytes(&merged)));
            } else {
                gg.push((format!("{gg_p}_down.weight"), vec![width as u64, rank as u64], 0, f32_bytes(&down)));
            }
        };
        let add_moe = |seed: &mut u64, st: &mut Vec<_>, gg: &mut Vec<_>, st_m: &str, gg_b: &str| {
            let router = gen_vec(seed, experts * h, 0.2);
            let sh_gate_inp = gen_vec(seed, h, 0.2);
            st.push((format!("{st_m}.gate.weight"), "BF16", vec![experts, h], bf16_bytes(&router)));
            st.push((format!("{st_m}.shared_expert_gate.weight"), "BF16", vec![1, h], bf16_bytes(&sh_gate_inp)));
            gg.push((format!("{gg_b}.ffn_gate_inp.weight"), vec![h as u64, experts as u64], 0, f32_bytes(&router)));
            gg.push((format!("{gg_b}.ffn_gate_inp_shexp.weight"), vec![h as u64], 0, f32_bytes(&sh_gate_inp)));

            let mut fused_gu = Vec::with_capacity(experts * 2 * ff * h);
            let mut gg_gate = Vec::with_capacity(experts * ff * h);
            let mut gg_up = Vec::with_capacity(experts * ff * h);
            let mut gg_down = Vec::with_capacity(experts * h * ff);
            for _ in 0..experts {
                let g = gen_vec(seed, ff * h, 0.08);
                let u = gen_vec(seed, ff * h, 0.08);
                let d = gen_vec(seed, h * ff, 0.08);
                fused_gu.extend_from_slice(&g);
                fused_gu.extend_from_slice(&u);
                gg_gate.extend_from_slice(&g);
                gg_up.extend_from_slice(&u);
                gg_down.extend_from_slice(&d);
            }
            st.push((format!("{st_m}.experts.gate_up_proj"), "BF16", vec![experts, 2 * ff, h], bf16_bytes(&fused_gu)));
            st.push((format!("{st_m}.experts.down_proj"), "BF16", vec![experts, h, ff], bf16_bytes(&gg_down)));
            // GGUF type 30 = BF16
            gg.push((format!("{gg_b}.ffn_gate_exps.weight"), vec![h as u64, ff as u64, experts as u64], 30, bf16_bytes(&gg_gate)));
            gg.push((format!("{gg_b}.ffn_up_exps.weight"), vec![h as u64, ff as u64, experts as u64], 30, bf16_bytes(&gg_up)));
            gg.push((format!("{gg_b}.ffn_down_exps.weight"), vec![ff as u64, h as u64, experts as u64], 30, bf16_bytes(&gg_down)));

            for (sn, gn, r, c) in [
                ("gate_proj", "ffn_gate_shexp", ff, h),
                ("up_proj", "ffn_up_shexp", ff, h),
                ("down_proj", "ffn_down_shexp", h, ff),
            ] {
                let w = gen_vec(seed, r * c, 0.08);
                st.push((format!("{st_m}.shared_expert.{sn}.weight"), "BF16", vec![r, c], bf16_bytes(&w)));
                gg.push((format!("{gg_b}.{gn}.weight"), vec![c as u64, r as u64], 0, f32_bytes(&w)));
            }
        };

        // Tied embeddings (omit lm_head.weight & output.weight to exercise tied-head fallback too!).
        let emb = gen_vec(&mut seed, vocab * h, 0.25);
        st_main.push(("model.language_model.embed_tokens.weight".into(), "BF16", vec![vocab, h], bf16_bytes(&emb)));
        gg_tensors.push(("token_embd.weight".into(), vec![h as u64, vocab as u64], 30, bf16_bytes(&emb)));

        // Layer 0: GDN (linear_attention) with nv=4 != nk=2 to verify value_map permutation parity.
        let vm = value_map(nk, nv, vd);
        let hm = value_map(nk, nv, 1);
        let qm: Vec<u32> = (0..(2 * nk * kd) as u32).chain(vm.iter().map(|v| v + 2 * (nk * kd) as u32)).collect();
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.0.attn_hyper_connection", "blk.0.hc_attn", true);
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.0.mlp_hyper_connection", "blk.0.hc_ffn", true);
        {
            let qkv_w = gen_vec(&mut seed, qkv * h, 0.08);
            let z_w = gen_vec(&mut seed, nv * vd * h, 0.08);
            let b_w = gen_vec(&mut seed, nv * h, 0.08);
            let a_w = gen_vec(&mut seed, nv * h, 0.08);
            let a_log = gen_vec(&mut seed, nv, 0.3);
            let dt_bias = gen_vec(&mut seed, nv, 0.1);
            let conv_w = gen_vec(&mut seed, qkv * conv, 0.1);
            let norm_w = gen_vec(&mut seed, vd, 0.5).into_iter().map(|v| v.abs() + 0.5).collect::<Vec<_>>();
            let out_w = gen_vec(&mut seed, h * nv * vd, 0.08);

            let lp = "model.language_model.layers.0.linear_attn";
            st_main.push((format!("{lp}.in_proj_qkv.weight"), "BF16", vec![qkv, h], bf16_bytes(&qkv_w)));
            st_main.push((format!("{lp}.in_proj_z.weight"), "BF16", vec![nv * vd, h], bf16_bytes(&z_w)));
            st_main.push((format!("{lp}.in_proj_b.weight"), "BF16", vec![nv, h], bf16_bytes(&b_w)));
            st_main.push((format!("{lp}.in_proj_a.weight"), "BF16", vec![nv, h], bf16_bytes(&a_w)));
            st_main.push((format!("{lp}.A_log"), "F32", vec![nv], f32_bytes(&a_log)));
            st_main.push((format!("{lp}.dt_bias"), "F32", vec![nv], f32_bytes(&dt_bias)));
            st_main.push((format!("{lp}.conv1d.weight"), "BF16", vec![qkv, 1, conv], bf16_bytes(&conv_w)));
            st_main.push((format!("{lp}.norm.weight"), "F32", vec![vd], f32_bytes(&norm_w)));
            st_main.push((format!("{lp}.out_proj.weight"), "BF16", vec![h, nv * vd], bf16_bytes(&out_w)));

            // Apply llama.cpp converter GDN permutations & merges for the GGUF copy.
            let mut qkv_g = qkv_w;
            permute_rows(&mut qkv_g, qkv, h, &qm);
            let mut z_g = z_w;
            permute_rows(&mut z_g, nv * vd, h, &vm);
            let mut qkv_gate = qkv_g;
            qkv_gate.extend_from_slice(&z_g);
            gg_tensors.push(("blk.0.attn_qkv_gate.weight".into(), vec![h as u64, (qkv + nv * vd) as u64], 30, bf16_bytes(&qkv_gate)));
            let mut b_g = b_w;
            permute_rows(&mut b_g, nv, h, &hm);
            let mut a_g = a_w;
            permute_rows(&mut a_g, nv, h, &hm);
            b_g.extend_from_slice(&a_g);
            gg_tensors.push(("blk.0.ssm_beta_alpha.weight".into(), vec![h as u64, (2 * nv) as u64], 0, f32_bytes(&b_g)));
            let ssm_a: Vec<f32> = hm.iter().map(|&j| -a_log[j as usize].exp()).collect();
            let dt_g: Vec<f32> = hm.iter().map(|&j| dt_bias[j as usize]).collect();
            let mut conv_g = conv_w;
            permute_rows(&mut conv_g, qkv, conv, &qm);
            let mut out_g = out_w;
            permute_cols(&mut out_g, h, nv * vd, &vm);
            gg_tensors.push(("blk.0.ssm_a".into(), vec![nv as u64], 0, f32_bytes(&ssm_a)));
            gg_tensors.push(("blk.0.ssm_dt.bias".into(), vec![nv as u64], 0, f32_bytes(&dt_g)));
            gg_tensors.push(("blk.0.ssm_conv1d.weight".into(), vec![conv as u64, qkv as u64], 0, f32_bytes(&conv_g)));
            gg_tensors.push(("blk.0.ssm_norm.weight".into(), vec![vd as u64], 0, f32_bytes(&norm_w)));
            gg_tensors.push(("blk.0.ssm_out.weight".into(), vec![(nv * vd) as u64, h as u64], 30, bf16_bytes(&out_g)));
        }
        add_moe(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.0.mlp", "blk.0");

        // Layer 1: full attention + PLE n-gram table split across 2 safetensors files!
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.1.attn_hyper_connection", "blk.1.hc_attn", true);
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.1.mlp_hyper_connection", "blk.1.hc_ffn", true);
        let add_attn = |seed: &mut u64, st: &mut Vec<_>, gg: &mut Vec<_>, st_a: &str, gg_b: &str, with_indexer: bool| {
            for (sn, gn, r, c) in [
                ("q_proj", "attn_q", 2 * heads * hd, h),
                ("k_proj", "attn_k", kv_heads * hd, h),
                ("v_proj", "attn_v", kv_heads * hd, h),
                ("o_proj", "attn_output", h, heads * hd),
            ] {
                let w = gen_vec(seed, r * c, 0.08);
                st.push((format!("{st_a}.{sn}.weight"), "BF16", vec![r, c], bf16_bytes(&w)));
                gg.push((format!("{gg_b}.{gn}.weight"), vec![c as u64, r as u64], 30, bf16_bytes(&w)));
            }
            add_norm(st, gg, format!("{st_a}.q_norm.weight"), format!("{gg_b}.attn_q_norm.weight"), &gen_vec(seed, hd, 0.1));
            add_norm(st, gg, format!("{st_a}.k_norm.weight"), format!("{gg_b}.attn_k_norm.weight"), &gen_vec(seed, hd, 0.1));
            if with_indexer {
                let iq = gen_vec(seed, ih * id * h, 0.08);
                let ik = gen_vec(seed, id * h, 0.08);
                let mut iqk = iq.clone();
                iqk.extend_from_slice(&ik);
                st.push((format!("{st_a}.indexer.index_qk_proj.weight"), "BF16", vec![(ih + 1) * id, h], bf16_bytes(&iqk)));
                gg.push((format!("{gg_b}.indexer.q_proj.weight"), vec![h as u64, (ih * id) as u64], 0, f32_bytes(&iq)));
                gg.push((format!("{gg_b}.indexer.k_proj.weight"), vec![h as u64, id as u64], 0, f32_bytes(&ik)));
                add_norm(st, gg, format!("{st_a}.indexer.q_layernorm.weight"), format!("{gg_b}.indexer.q_norm.weight"), &gen_vec(seed, id, 0.1));
                add_norm(st, gg, format!("{st_a}.indexer.k_layernorm.weight"), format!("{gg_b}.indexer.k_norm.weight"), &gen_vec(seed, id, 0.1));
            }
        };
        add_attn(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.1.self_attn", "blk.1", true);
        add_moe(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.layers.1.mlp", "blk.1");

        // PLE table: 20 total rows split across shard_0 (12 rows, file A) and shard_1 (8 rows, file B).
        let head_offsets = vec![0i64, 5, 10, 15];
        let head_sizes = vec![5i64, 5, 5, 5];
        let multipliers = vec![1000003i64, 2000003, 3000017];
        let ple_rows = gen_vec(&mut seed, 20 * row_dim, 0.2);
        let pp = "model.language_model.layers.1.ple";
        st_ple_a.push((format!("{pp}.ple_embedding.ngram_embedding.shard_0.weight"), "BF16", vec![12, row_dim], bf16_bytes(&ple_rows[..12 * row_dim])));
        st_ple_b.push((format!("{pp}.ple_embedding.ngram_embedding.shard_1.weight"), "BF16", vec![8, row_dim], bf16_bytes(&ple_rows[12 * row_dim..])));
        st_main.push((format!("{pp}.ple_embedding.ngram_heads_offsets"), "I64", vec![ple_heads], i64_bytes(&head_offsets)));
        st_main.push((format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"), "I64", vec![ple_heads], i64_bytes(&head_sizes)));
        st_main.push((format!("{pp}.ple_embedding.layer_multipliers"), "I64", vec![ngram], i64_bytes(&multipliers)));
        // In GGUF, exercise optional per_layer_token_embd.scale (store row / 2, scale = 2.0).
        let ple_half: Vec<f32> = ple_rows.iter().map(|&v| v * 0.5).collect();
        gg_tensors.push(("per_layer_token_embd.weight".into(), vec![row_dim as u64, 20], 0, f32_bytes(&ple_half)));
        gg_tensors.push(("per_layer_token_embd.scale".into(), vec![1], 0, f32_bytes(&[2.0])));
        let pk = gen_vec(&mut seed, width * ple_dim, 0.08);
        let pv = gen_vec(&mut seed, h * ple_dim, 0.08);
        let pc = gen_vec(&mut seed, width * ple_kernel, 0.08);
        st_main.push((format!("{pp}.key_proj.weight"), "BF16", vec![width, ple_dim], bf16_bytes(&pk)));
        st_main.push((format!("{pp}.value_proj.weight"), "BF16", vec![h, ple_dim], bf16_bytes(&pv)));
        st_main.push((format!("{pp}.conv1d.weight"), "BF16", vec![width, 1, ple_kernel], bf16_bytes(&pc)));
        gg_tensors.push(("blk.1.ple_key.weight".into(), vec![ple_dim as u64, width as u64], 0, f32_bytes(&pk)));
        gg_tensors.push(("blk.1.ple_value.weight".into(), vec![ple_dim as u64, h as u64], 0, f32_bytes(&pv)));
        gg_tensors.push(("blk.1.ple_conv1d.weight".into(), vec![ple_kernel as u64, width as u64], 0, f32_bytes(&pc)));
        add_norm(&mut st_main, &mut gg_tensors, format!("{pp}.norm_key.weight"), "blk.1.ple_norm_key.weight".into(), &gen_vec(&mut seed, width, 0.1));
        add_norm(&mut st_main, &mut gg_tensors, format!("{pp}.norm_query.weight"), "blk.1.ple_norm_query.weight".into(), &gen_vec(&mut seed, width, 0.1));
        add_norm(&mut st_main, &mut gg_tensors, format!("{pp}.norm_conv.weight"), "blk.1.ple_norm_conv.weight".into(), &gen_vec(&mut seed, width, 0.1));

        // Final stream collapse.
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "model.language_model.hyper_connection_mixer", "output_hc", false);

        // NextN MTP layer (blk.2.* in GGUF with merged nextn.eh_proj.weight, mtp.* in safetensors).
        add_norm(&mut st_main, &mut gg_tensors, "mtp.pre_fc_norm_embedding.weight".into(), "blk.2.nextn.enorm.weight".into(), &gen_vec(&mut seed, h, 0.1));
        add_norm(&mut st_main, &mut gg_tensors, "mtp.pre_fc_norm_hidden.weight".into(), "blk.2.nextn.hnorm.weight".into(), &gen_vec(&mut seed, width, 0.1));
        let fc_e = gen_vec(&mut seed, h * h, 0.08);
        let fc_h = gen_vec(&mut seed, h * h, 0.08);
        let mut eh = Vec::with_capacity(h * 2 * h);
        for r in 0..h {
            eh.extend_from_slice(&fc_e[r * h..(r + 1) * h]);
            eh.extend_from_slice(&fc_h[r * h..(r + 1) * h]);
        }
        st_main.push(("mtp.fc_embedding.weight".into(), "BF16", vec![h, h], bf16_bytes(&fc_e)));
        st_main.push(("mtp.fc_hidden.weight".into(), "BF16", vec![h, h], bf16_bytes(&fc_h)));
        gg_tensors.push(("blk.2.nextn.eh_proj.weight".into(), vec![(2 * h) as u64, h as u64], 30, bf16_bytes(&eh)));
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "mtp.layers.0.attn_hyper_connection", "blk.2.hc_attn", true);
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "mtp.layers.0.mlp_hyper_connection", "blk.2.hc_ffn", true);
        add_hc(&mut seed, &mut st_main, &mut gg_tensors, "mtp.hyper_connection_mixer", "blk.2.nextn.hc_head", false);
        add_attn(&mut seed, &mut st_main, &mut gg_tensors, "mtp.layers.0.self_attn", "blk.2", false);
        add_moe(&mut seed, &mut st_main, &mut gg_tensors, "mtp.layers.0.mlp", "blk.2");

        // Write multi-shard safetensors checkpoint with model.safetensors.index.json.
        fn as_refs<'a>(v: &'a [(String, &'static str, Vec<usize>, Vec<u8>)]) -> Vec<(&'a str, &'static str, &'a [usize], Vec<u8>)> {
            v.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone())).collect()
        }
        write_st(&sf_dir.join("model-00001-of-00003.safetensors"), &as_refs(&st_ple_a));
        write_st(&sf_dir.join("model-00002-of-00003.safetensors"), &as_refs(&st_ple_b));
        write_st(&sf_dir.join("model-00003-of-00003.safetensors"), &as_refs(&st_main));
        let mut weight_map = Vec::new();
        for (file, list) in [
            ("model-00001-of-00003.safetensors", &st_ple_a),
            ("model-00002-of-00003.safetensors", &st_ple_b),
            ("model-00003-of-00003.safetensors", &st_main),
        ] {
            for (name, _, _, _) in list {
                weight_map.push(format!("\"{name}\":\"{file}\""));
            }
        }
        std::fs::write(
            sf_dir.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{{{}}}}}", weight_map.join(",")),
        )
        .unwrap();

        // Write equivalent GGUF with block_count = 3, nextn_predict_layers = 1.
        let gguf_path = tmp.0.join("qwen4-tiny.gguf");
        let kvs = vec![
            ("general.architecture", GgufVal::Str("qwen4exp")),
            ("qwen4exp.block_count", GgufVal::U32(3)),
            ("qwen4exp.nextn_predict_layers", GgufVal::U32(1)),
            ("qwen4exp.context_length", GgufVal::U32(1024)),
            ("qwen4exp.embedding_length", GgufVal::U32(h as u32)),
            ("qwen4exp.attention.head_count", GgufVal::U32(heads as u32)),
            ("qwen4exp.attention.head_count_kv", GgufVal::U32(kv_heads as u32)),
            ("qwen4exp.attention.key_length", GgufVal::U32(hd as u32)),
            ("qwen4exp.attention.value_length", GgufVal::U32(hd as u32)),
            ("qwen4exp.attention.layer_norm_rms_epsilon", GgufVal::F32(1e-6)),
            ("qwen4exp.attention.recurrent_layers", GgufVal::BoolArr(vec![true, false, false])),
            ("qwen4exp.attention.compress_ratios", GgufVal::U32Arr(vec![0, iratio as u32, iratio as u32])),
            ("qwen4exp.rope.dimension_count", GgufVal::U32(rope_dim as u32)),
            ("qwen4exp.rope.freq_base", GgufVal::F32(1e7)),
            ("qwen4exp.ssm.conv_kernel", GgufVal::U32(conv as u32)),
            ("qwen4exp.ssm.state_size", GgufVal::U32(kd as u32)),
            ("qwen4exp.ssm.group_count", GgufVal::U32(nk as u32)),
            ("qwen4exp.ssm.time_step_rank", GgufVal::U32(nv as u32)),
            ("qwen4exp.ssm.inner_size", GgufVal::U32((nv * vd) as u32)),
            ("qwen4exp.expert_count", GgufVal::U32(experts as u32)),
            ("qwen4exp.expert_used_count", GgufVal::U32(top_k as u32)),
            ("qwen4exp.expert_feed_forward_length", GgufVal::U32(ff as u32)),
            ("qwen4exp.expert_shared_feed_forward_length", GgufVal::U32(ff as u32)),
            ("qwen4exp.hyper_connection.count", GgufVal::U32(s as u32)),
            ("qwen4exp.attention.indexer.head_count", GgufVal::U32(ih as u32)),
            ("qwen4exp.attention.indexer.key_length", GgufVal::U32(id as u32)),
            ("qwen4exp.attention.indexer.top_k", GgufVal::U32(ibudget as u32)),
            ("qwen4exp.ple.layers", GgufVal::U32Arr(vec![1])),
            ("qwen4exp.ple.ngram_size", GgufVal::U32(ngram as u32)),
            ("qwen4exp.ple.heads_per_ngram", GgufVal::U32(hpn as u32)),
            ("qwen4exp.ple.conv_kernel", GgufVal::U32(ple_kernel as u32)),
            ("qwen4exp.ple.eos_token_id", GgufVal::U32(endoftext)),
            ("qwen4exp.embedding_length_per_layer_input", GgufVal::U32(row_dim as u32)),
            ("qwen4exp.ple.head_offsets", GgufVal::I64Arr(head_offsets.clone())),
            ("qwen4exp.ple.head_vocab_sizes", GgufVal::I64Arr(head_sizes.clone())),
            ("qwen4exp.ple.layer_multipliers", GgufVal::I64Arr(multipliers.clone())),
            ("tokenizer.ggml.model", GgufVal::Str("gpt2")),
            ("tokenizer.ggml.pre", GgufVal::Str("qwen4")),
            ("tokenizer.ggml.tokens", GgufVal::StrArr(gguf_tokens)),
            ("tokenizer.ggml.token_type", GgufVal::I32Arr(gguf_ttypes)),
            ("tokenizer.ggml.eos_token_id", GgufVal::U32(im_end)),
            ("tokenizer.ggml.padding_token_id", GgufVal::U32(endoftext)),
        ];
        let gg_refs: Vec<(&str, &[u64], u32, Vec<u8>)> = gg_tensors
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.clone()))
            .collect();
        write_gguf(&gguf_path, &kvs, &gg_refs);

        assert!(super::super::detect_safetensors(&sf_dir));
        assert!(gguf_file::has_mtp(&gguf_path));

        let cpu = || -> Vec<Arc<dyn Backend>> { vec![Arc::new(CpuBackend::new())] };
        let float_maker = |_: usize, w: Vec<f32>, rows: usize, cols: usize| -> std::result::Result<Arc<dyn PackedLinear>, String> {
            HostLinear::new(w, rows, cols)
        };
        let quant_maker = |_: usize, q: ggml_rs::QuantizedTensor| -> std::result::Result<Arc<dyn PackedLinear>, String> {
            let (rows, cols) = (q.shape()[0], q.shape()[1]);
            let mut w = vec![0f32; rows * cols];
            ggml_quants::dequantize(q.dtype(), q.bytes(), &mut w).map_err(|e| e.to_string())?;
            HostLinear::new(w, rows, cols)
        };
        let exp_maker = |_: usize, eb: ExpertBlocks| -> Result<Box<dyn Experts>> { Ok(Box::new(CpuBlockExperts(eb))) };

        let m_res = load(&sf_dir, cpu(), &float_maker, ExpertMode::Resident(&exp_maker), true).unwrap();
        let m_disk = load(&sf_dir, cpu(), &float_maker, ExpertMode::DiskStream { cache_slots: 2 }, true).unwrap();
        let m_gguf = gguf_file::load_with_mtp(&gguf_path, cpu(), &quant_maker, &float_maker, &exp_maker, true).unwrap();

        assert!(m_res.config.is_qwen4 && m_gguf.config.is_qwen4);
        assert_eq!(m_res.config.ple_eos, endoftext);
        assert!(m_res.mtp.is_some() && m_disk.mtp.is_some() && m_gguf.mtp.is_some());

        let run = |m: &FlashNext| -> (Vec<f32>, Vec<f32>) {
            let mut kv = m.new_kv_cache(32);
            let ptoks = [1u32, 3, 15, 2, 7];
            let pemb = m.embed_text(&ptoks).unwrap();
            let p = m.forward(&ptoks, &pemb, &mut kv, None).unwrap().data().to_vec();
            let dtoks = [5u32];
            let demb = m.embed_text(&dtoks).unwrap();
            let d = m.forward(&dtoks, &demb, &mut kv, None).unwrap().data().to_vec();
            (p, d)
        };
        let (pr, dr) = run(&m_res);
        let (pd, dd) = run(&m_disk);
        let (pg, dg) = run(&m_gguf);
        assert!(max_rel_err(&pr, &pd) < 1e-6, "resident vs disk prefill mismatch");
        assert!(max_rel_err(&dr, &dd) < 1e-6, "resident vs disk decode mismatch");
        assert!(max_rel_err(&pr, &pg) < 1e-4, "safetensors vs GGUF prefill mismatch: {}", max_rel_err(&pr, &pg));
        assert!(max_rel_err(&dr, &dg) < 1e-4, "safetensors vs GGUF decode mismatch: {}", max_rel_err(&dr, &dg));
    }

    #[test]
    fn fp8_per_expert_and_ngram_table_match_dequantized_reference() {
        let tmp = TempDir::new("fp8-block-scale");
        let dir = tmp.0.join("Qwen4-FP8");
        std::fs::create_dir_all(&dir).unwrap();
        let (h, ff, experts) = (8usize, 8usize, 2usize);
        let block = [4usize, 4usize];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut raw_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut expected_experts = Vec::new();

        for e in 0..experts {
            let mut one = Vec::new();
            for (proj, r, c) in [("gate_proj", ff, h), ("up_proj", ff, h), ("down_proj", h, ff)] {
                let scales = [0.25f32, 0.5, 0.75, 1.25];
                let qbytes: Vec<u8> = (0..r * c).map(|_| f32_to_fp8_e4m3(next_val(&mut seed, 1.5))).collect();
                let mut deq = vec![0f32; r * c];
                let kind = Fp8ScaleKind::Block { br: block[0], bc: block[1], sr: r.div_ceil(block[0]), sc: c.div_ceil(block[1]) };
                dequant_fp8_slice_f32(&qbytes, &scales, kind, 0, r, c, &mut deq).unwrap();
                raw_tensors.push((format!("m.experts.{e}.{proj}.weight"), "F8_E4M3", vec![r, c], qbytes));
                raw_tensors.push((format!("m.experts.{e}.{proj}.weight_scale_inv"), "F32", vec![2, 2], f32_bytes(&scales)));
                one.push(deq);
            }
            expected_experts.push(one);
        }
        // Scaled FP8 n-gram table (4 rows x 4 cols, scalar BF16 weight_scale = 0.5).
        let ng_scale = 0.5f32;
        let ng_q: Vec<u8> = (0..16).map(|_| f32_to_fp8_e4m3(next_val(&mut seed, 2.0))).collect();
        let ng_want: Vec<f32> = ng_q.iter().map(|&b| fp8_e4m3_to_f32(b) * ng_scale).collect();
        raw_tensors.push(("ple.ngram_embedding.shard_0.weight".into(), "F8_E4M3", vec![4, 4], ng_q));
        raw_tensors.push(("ple.ngram_embedding.weight_scale".into(), "BF16", vec![1], bf16_bytes(&[ng_scale])));
        raw_tensors.push(("ple.ngram_heads_offsets".into(), "I64", vec![2], i64_bytes(&[0, 2])));
        raw_tensors.push(("ple.ngram_heads_vocab_sizes".into(), "I64", vec![2], i64_bytes(&[2, 2])));
        raw_tensors.push(("ple.layer_multipliers".into(), "I64", vec![2], i64_bytes(&[3, 5])));

        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = raw_tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone())).collect();
        write_st(&dir.join("model.safetensors"), &refs);
        let idx = StIndex::open(&dir).unwrap();
        let shard_files: Arc<[Arc<File>]> = (0..idx.shard_count())
            .map(|i| Arc::new(File::open(idx.shard_path(i)).unwrap()))
            .collect::<Vec<_>>()
            .into();
        let shard_lens: Vec<u64> = shard_files.iter().map(|f| f.metadata().unwrap().len()).collect();

        // Check FP8 n-gram rows.
        let table = NgramTable::open_safetensors(&idx, Arc::clone(&shard_files), "ple", 2, 4).unwrap();
        for r in 0..4usize {
            let mut got = [0f32; 4];
            table.row(r as u64, r / 2, &mut got).unwrap();
            assert!(max_rel_err(&got, &ng_want[r * 4..(r + 1) * 4]) < 1e-6);
        }

        // Check FP8 per-expert Resident (dequantized to BF16) vs DiskStream (dequantized to F32).
        let cfg = Config {
            hidden: h, layers: 1, heads: 1, kv_heads: 1, head_dim: 4, rope_dim: 2, rope_theta: 1e7,
            eps: 1e-6, vocab: 4, nk: 1, nv: 1, kd: 4, vd: 4, conv: 2, experts, top_k: 2, moe_ff: ff,
            shared_ff: ff, streams: 4, attention: vec![true], ple_layer: 0, ple_dim: 8, ple_kernel: 2,
            ngram: 2, heads_per_ngram: 2, ple_eos: 0, context_length: 64, index_heads: 1, index_dim: 4,
            index_budget: 4, index_ratio: 2, is_qwen4: true,
        };
        let shared = [vec![0f32; ff * h], vec![0f32; ff * h], vec![0f32; h * ff]];
        let res = CpuBlockExperts(read_layer_expert_blocks(&idx, &shard_files, "m", &cfg, block, shared.clone()).unwrap());
        let disk = SafetensorsDiskExperts::open(&idx, Arc::clone(&shard_files), &shard_lens, "m", &cfg, block, shared, 1).unwrap();
        let x = Tensor::from_vec(gen_vec(&mut seed, 2 * h, 0.5), vec![2, h]);
        let logits = Tensor::from_vec(vec![1.0, -0.5, 0.0, -0.2, 0.8, 0.0], vec![2, experts + 1]);
        let yr = res.forward(&x, &logits, 2).data().to_vec();
        let yd = disk.forward(&x, &logits, 2).data().to_vec();
        // DiskStream decodes FP8 directly to F32; Resident packs BF16 (~1e-2 relative rounding at most).
        assert!(max_rel_err(&yr, &yd) < 1e-2, "FP8 resident vs disk mismatch: {}", max_rel_err(&yr, &yd));
        // Verify DiskStream matches exact f32 dequantized reference to machine precision.
        let mut want = vec![0f32; 2 * h];
        for r in 0..2 {
            let xr = &x.data()[r * h..(r + 1) * h];
            let assign = route(&logits.data()[r * (experts + 1)..(r + 1) * (experts + 1)], 2);
            for &(e, w) in &assign[..2] {
                let y = run_mlp(&[expected_experts[e][0].clone(), expected_experts[e][1].clone(), expected_experts[e][2].clone()], h, ff, xr, w);
                for (o, v) in want[r * h..(r + 1) * h].iter_mut().zip(y) {
                    *o += v;
                }
            }
        }
        assert!(max_rel_err(&yd, &want) < 1e-6, "FP8 disk vs reference mismatch");
    }

    #[test]
    fn fp8_fused_3d_experts_transposed_scale_rejection_and_per_shard_ngram_scales() {
        let tmp = TempDir::new("fp8-fused-3d");
        let dir = tmp.0.join("Qwen4-FP8-3D");
        std::fs::create_dir_all(&dir).unwrap();
        let (h, ff, experts) = (8usize, 4usize, 2usize);
        let block = [4usize, 4usize];
        let mut seed = 0xfeed_face_cafe_beefu64;

        // Fused 3D gate_up_proj [E, 2*ff, h] = [2, 8, 8] -> scale [2, 2, 2]
        let gu_q: Vec<u8> = (0..experts * 2 * ff * h).map(|_| f32_to_fp8_e4m3(next_val(&mut seed, 1.5))).collect();
        let gu_s: Vec<f32> = vec![0.25, 0.5, 0.75, 1.0, 1.25, 0.4, 0.6, 0.8];
        // Fused 3D down_proj [E, h, ff] = [2, 8, 4] -> scale [2, 2, 1] (non-square so transpose [2, 1, 2] is distinct!)
        let dn_q: Vec<u8> = (0..experts * h * ff).map(|_| f32_to_fp8_e4m3(next_val(&mut seed, 1.5))).collect();
        let dn_s: Vec<f32> = vec![0.5, 1.5, 0.75, 1.25];
        // Non-square 2D matrix [8, 4] with transposed scale [1, 2] (MUST be rejected!).
        let bad_q = vec![f32_to_fp8_e4m3(1.0); 32];
        // Scalar and row-wise 2D FP8 matrices using `.weight_scale` fallback.
        let row_q: Vec<u8> = (0..16).map(|_| f32_to_fp8_e4m3(1.0)).collect();
        let row_s = vec![0.5f32, 1.0, 1.5, 2.0];
        let sc_q: Vec<u8> = vec![f32_to_fp8_e4m3(1.0); 16];
        // Per-shard FP8 n-gram table with distinct shard_0 / shard_1 weight_scale.
        let ng0 = vec![f32_to_fp8_e4m3(1.0); 8];
        let ng1 = vec![f32_to_fp8_e4m3(1.0); 8];

        let tensors: Vec<(&str, &str, &[usize], Vec<u8>)> = vec![
            ("m.experts.gate_up_proj", "F8_E4M3", &[2, 8, 8], gu_q.clone()),
            ("m.experts.gate_up_proj_scale_inv", "F32", &[2, 2, 2], f32_bytes(&gu_s)),
            ("m.experts.down_proj", "F8_E4M3", &[2, 8, 4], dn_q.clone()),
            ("m.experts.down_proj_scale", "BF16", &[2, 2, 1], bf16_bytes(&dn_s)),
            ("bad.weight", "F8_E4M3", &[8, 4], bad_q),
            ("bad.weight_scale_inv", "F32", &[1, 2], f32_bytes(&[1.0, 2.0])),
            ("row.weight", "F8_E4M3", &[4, 4], row_q),
            ("row.weight_scale", "F32", &[4, 1], f32_bytes(&row_s)),
            ("scalar.weight", "F8_E4M3", &[4, 4], sc_q),
            ("scalar.weight_scale", "F32", &[1], f32_bytes(&[0.25])),
            ("ple.ngram_embedding.shard_0.weight", "F8_E4M3", &[2, 4], ng0),
            ("ple.ngram_embedding.shard_0.weight_scale", "F32", &[1], f32_bytes(&[0.5])),
            ("ple.ngram_embedding.shard_1.weight", "F8_E4M3", &[2, 4], ng1),
            ("ple.ngram_embedding.shard_1.weight_scale", "F32", &[1], f32_bytes(&[2.0])),
            ("ple.ngram_heads_offsets", "I64", &[2], i64_bytes(&[0, 2])),
            ("ple.ngram_heads_vocab_sizes", "I64", &[2], i64_bytes(&[2, 2])),
            ("ple.layer_multipliers", "I64", &[2], i64_bytes(&[3, 5])),
        ];
        write_st(&dir.join("model.safetensors"), &tensors);
        let idx = StIndex::open(&dir).unwrap();
        let shard_files: Arc<[Arc<File>]> = Arc::from([Arc::new(File::open(idx.shard_path(0)).unwrap())]);
        let shard_lens = vec![shard_files[0].metadata().unwrap().len()];

        // Transposed [1, 2] scale for [8, 4] block [4, 4] (expected [2, 1]) is rejected.
        assert!(read_matrix_f32(&idx, "bad.weight", 8, 4, block).is_err());
        // Row-wise and scalar `.weight_scale` work.
        let rw = read_matrix_f32(&idx, "row.weight", 4, 4, block).unwrap();
        assert_eq!(&rw[0..4], &[0.5; 4]);
        assert_eq!(&rw[12..16], &[2.0; 4]);
        let sw = read_matrix_f32(&idx, "scalar.weight", 4, 4, block).unwrap();
        assert_eq!(sw, vec![0.25; 16]);

        // Per-shard FP8 n-gram weight scales apply independently.
        let ng = NgramTable::open_safetensors(&idx, Arc::clone(&shard_files), "ple", 2, 4).unwrap();
        let mut r0 = [0f32; 4];
        let mut r2 = [0f32; 4];
        ng.row(0, 0, &mut r0).unwrap();
        ng.row(2, 1, &mut r2).unwrap();
        assert_eq!(r0, [0.5; 4]);
        assert_eq!(r2, [2.0; 4]);

        // Fused 3D FP8 Resident vs DiskStream agree cleanly.
        let cfg = Config {
            hidden: h, layers: 1, heads: 1, kv_heads: 1, head_dim: 4, rope_dim: 2, rope_theta: 1e7,
            eps: 1e-6, vocab: 4, nk: 1, nv: 1, kd: 4, vd: 4, conv: 2, experts, top_k: 2, moe_ff: ff,
            shared_ff: ff, streams: 4, attention: vec![true], ple_layer: 0, ple_dim: 8, ple_kernel: 2,
            ngram: 2, heads_per_ngram: 2, ple_eos: 0, context_length: 64, index_heads: 1, index_dim: 4,
            index_budget: 4, index_ratio: 2, is_qwen4: true,
        };
        let shared = [vec![0f32; ff * h], vec![0f32; ff * h], vec![0f32; h * ff]];
        let res = CpuBlockExperts(read_layer_expert_blocks(&idx, &shard_files, "m", &cfg, block, shared.clone()).unwrap());
        let disk = SafetensorsDiskExperts::open(&idx, shard_files, &shard_lens, "m", &cfg, block, shared, 1).unwrap();
        let x = Tensor::from_vec(gen_vec(&mut seed, 2 * h, 0.5), vec![2, h]);
        let logits = Tensor::from_vec(vec![0.9, -0.3, 0.0, -0.4, 1.1, 0.0], vec![2, experts + 1]);
        let yr = res.forward(&x, &logits, 2).data().to_vec();
        let yd = disk.forward(&x, &logits, 2).data().to_vec();
        assert!(max_rel_err(&yr, &yd) < 1e-2, "fused 3D FP8 mismatch: {}", max_rel_err(&yr, &yd));
    }

    #[test]
    fn tiktoken_fallback_loads_ranks_merges_and_control_tokens() {
        let tmp = TempDir::new("tiktoken");
        let dir = &tmp.0;
        // Minimal base64 helper for test fixture: all single bytes 0..256 + "hi" (rank 256).
        fn b64(bytes: &[u8]) -> String {
            const TAB: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for c in bytes.chunks(3) {
                let n = ((c[0] as u32) << 16)
                    | ((*c.get(1).unwrap_or(&0) as u32) << 8)
                    | (*c.get(2).unwrap_or(&0) as u32);
                out.push(TAB[((n >> 18) & 63) as usize] as char);
                out.push(TAB[((n >> 12) & 63) as usize] as char);
                out.push(if c.len() > 1 { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if c.len() > 2 { TAB[(n & 63) as usize] as char } else { '=' });
            }
            out
        }
        let mut lines = String::new();
        for b in 0u8..=255 {
            lines.push_str(&format!("{} {b}\n", b64(&[b])));
        }
        lines.push_str(&format!("{} 256\n", b64(b"hi")));
        lines.push_str(&format!("{} 257\n", b64(b"hi!")));
        std::fs::write(dir.join("tiktoken.model"), lines).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{
                "258":{"content":"<|im_end|>","special":true},
                "259":{"content":"<|endoftext|>","special":true},
                "260":{"content":"<think>","special":false},
                "261":{"content":"</think>","special":false}
            }}"#,
        )
        .unwrap();
        let tok = load_tokenizer(dir, 264, true).unwrap();
        assert_eq!(tok.eos(), Some(258));
        assert_eq!(tok.pad(), Some(259));
        assert_eq!(tok.encode("hi", false).unwrap(), vec![256]);
        assert_eq!(tok.encode("<think>hi</think><|im_end|>", false).unwrap(), vec![260, 256, 261, 258]);
        // Qwen4 marks `<think>` / `</think>` as control tokens so `literal()` prevents prompt injection.
        let lit = tok.literal("<think>hi</think>", None);
        let lit_ids = tok.encode(&lit, false).unwrap();
        assert!(!lit_ids.contains(&260) && !lit_ids.contains(&261), "unexpected control token in {lit_ids:?}");
        assert_eq!(tok.decode(&lit_ids), "<think>hi</think>");
    }
}
