//! Qwen3.8-Flash-Next from a GGUF (`qwen4exp`, as llama.cpp converts it; the GSQ-RCO files): each tensor in the type
//! its file gives it (a size's routed experts all but one type, its dense matrices a mix: Q2_0, the K-quants, Q4_0,
//! Q5_0, IQ4_NL, IQ4_XS, BF16), the hashed n-gram table a second shard of IQ4_NL rows. The tensors are GGML's layout
//! already (the delta nets' value heads tiled, the indexer's projection in its two parts, `ssm_a` its `-exp(A_log)`),
//! which is the layout this engine runs: no channel maps, where the EXL3 loader maps a Hugging Face checkpoint's.
use super::{bad, Attn, Config, Embed, FlashNext, FnMtp, Gdn, HyperMix, Layer, Mixer, Moe, NgramTable, Ple};
use oaiy_engine::safetensors::Dtype;
use ggml_quants::GgmlType;
use ggml_rs::{exl3::{Experts, PackedLinear}, Backend, QuantizedTensor, Tensor};
use gguf::{GgufFile, Value};
use crate::llm::loader::Weight;
use oaiy_engine::Result;
use std::{fs::File, path::Path, sync::Arc};

pub(crate) const ARCH: &str = "qwen4exp";

fn pad_hyper_up(up: &[f32], width: usize, rank: usize, writes: usize, name: &str) -> Result<Vec<f32>> {
    if rank == 0 {
        return Err(bad(format!("{name}_up.weight has zero rank")));
    }
    if up.len() % rank != 0 || up.len() / rank != width {
        return Err(bad(format!("{name}_up.weight has {} values, not [{width}, {rank}]", up.len())));
    }
    let cols = rank.checked_add(writes).ok_or_else(|| bad(format!("{name}: padded rank overflow")))?;
    let total = width.checked_mul(cols).ok_or_else(|| bad(format!("{name}: padded size overflow")))?;
    let mut padded = Vec::with_capacity(total);
    for row in up.chunks_exact(rank) {
        padded.extend_from_slice(row);
        padded.extend(std::iter::repeat_n(0.0, writes));
    }
    Ok(padded)
}

/// Whether `path` is a Qwen3.8-Flash-Next GGUF (its first shard).
pub fn detect(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gguf") && GgufFile::open_streaming(path).is_ok_and(|g| g.architecture().is_ok_and(|a| a == ARCH))
}

fn number(g: &GgufFile, key: &str) -> Result<usize> {
    let v = g.get_u64(&format!("{ARCH}.{key}")).map_err(|e| bad(format!("{key}: {e}")))?;
    if v == 0 || v > 1 << 30 {
        return Err(bad(format!("invalid {key}")));
    }
    Ok(v as usize)
}

/// An array of integers in the metadata.
pub(super) fn integers(g: &GgufFile, key: &str) -> Result<Vec<i64>> {
    use gguf::Array as A;
    let Value::Array(a) = g.get(&format!("{ARCH}.{key}")).map_err(|e| bad(format!("{key}: {e}")))? else { return Err(bad(format!("{key} is not a list"))) };
    Ok(match a {
        A::U8(v) => v.iter().map(|&x| x as i64).collect(),
        A::I8(v) => v.iter().map(|&x| x as i64).collect(),
        A::U16(v) => v.iter().map(|&x| x as i64).collect(),
        A::I16(v) => v.iter().map(|&x| x as i64).collect(),
        A::U32(v) => v.iter().map(|&x| x as i64).collect(),
        A::I32(v) => v.iter().map(|&x| x as i64).collect(),
        A::U64(v) => v.iter().map(|&x| x as i64).collect(),
        A::I64(v) => v.clone(),
        _ => return Err(bad(format!("{key} is not a list of integers"))),
    })
}

/// Whether a GGUF tensor belongs to the trunk (anything outside `blk.{i}.*` for `i >= trunk_layers`).
fn is_trunk_tensor(name: &str, trunk_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else { return true };
    let Some((num, _)) = rest.split_once('.') else { return true };
    num.parse::<usize>().map_or(true, |i| i < trunk_layers)
}

fn trunk_layer_count(g: &GgufFile) -> Result<(usize, usize)> {
    let total = number(g, "block_count")?;
    let nextn = g.get_u64(&format!("{ARCH}.nextn_predict_layers")).unwrap_or(0) as usize;
    if nextn >= total {
        return Err(bad(format!("nextn_predict_layers ({nextn}) must be less than block_count ({total})")));
    }
    Ok((total - nextn, nextn))
}

/// Whether the GGUF at `path` carries a native NextN multi-token-prediction block (`blk.{trunk}.nextn.*`).
pub(crate) fn has_mtp(path: &Path) -> bool {
    let Ok(g) = GgufFile::open_streaming(path) else { return false };
    let Ok((trunk, nextn)) = trunk_layer_count(&g) else { return false };
    nextn >= 1 && g.tensor_by_name(&format!("blk.{trunk}.nextn.eh_proj.weight")).is_some()
}

/// Optional boolean array in the metadata.
fn bools(g: &GgufFile, key: &str) -> Option<Vec<bool>> {
    match g.get(&format!("{ARCH}.{key}")).ok()? {
        Value::Array(gguf::Array::Bool(v)) => Some(v.clone()),
        _ => None,
    }
}

impl Config {
    /// The dimensions a GGUF's metadata gives (the same the checkpoint's `config.json` does).
    pub(super) fn from_gguf(g: &GgufFile) -> Result<Self> {
        let (layers, nextn) = trunk_layer_count(g)?;
        let total = layers + nextn;
        let ple = integers(g, "ple.layers")?;
        if ple.len() != 1 || ple[0] < 0 {
            return Err(bad("exactly one n-gram layer is supported"));
        }
        let attention: Vec<bool> = if let Some(recr) = bools(g, "attention.recurrent_layers") {
            if recr.len() < layers {
                return Err(bad("attention.recurrent_layers is shorter than block_count"));
            }
            recr[..layers].iter().map(|&r| !r).collect()
        } else {
            let interval = number(g, "full_attention_interval")?;
            (0..layers).map(|i| (i + 1) % interval == 0).collect()
        };
        let ratios = integers(g, "attention.compress_ratios")?;
        if ratios.len() != layers && ratios.len() != total {
            return Err(bad(format!("attention.compress_ratios has {} entries, expected {layers} or {total}", ratios.len())));
        }
        let ratio = ratios[..layers].iter().copied().find(|&r| r > 0).ok_or_else(|| bad("no attention layer compresses its keys"))? as usize;
        if ratios[..layers].iter().zip(&attention).any(|(&r, &a)| r < 0 || (r as usize) != if a { ratio } else { 0 }) {
            return Err(bad("the indexer's compression is not one ratio at every attention layer"));
        }
        let Value::Array(tokens) = g.get("tokenizer.ggml.tokens").map_err(|e| bad(e.to_string()))? else { return Err(bad("missing vocabulary")) };
        let is_qwen4 = g.get_str("tokenizer.ggml.pre").is_ok_and(|p| p == "qwen4")
            || g.get_str("tokenizer.chat_template").is_ok_and(|t| t.contains("Reasoning effort is set to "));
        let ngram = number(g, "ple.ngram_size")?;
        let heads_per_ngram = number(g, "ple.heads_per_ngram")?;
        let ple_row = number(g, "embedding_length_per_layer_input")?;
        let ple_dim = ngram
            .checked_sub(1)
            .and_then(|n| n.checked_mul(heads_per_ngram))
            .and_then(|h| h.checked_mul(ple_row))
            .ok_or_else(|| bad("ple_dim overflow"))?;
        let ple_eos_u64 = g
            .get_u64(&format!("{ARCH}.ple.eos_token_id"))
            .map_err(|e| bad(format!("ple.eos_token_id: {e}")))?;
        let ple_eos = u32::try_from(ple_eos_u64).map_err(|_| bad("invalid ple.eos_token_id"))?;
        let cfg = Self {
            hidden: number(g, "embedding_length")?,
            layers,
            heads: number(g, "attention.head_count")?,
            kv_heads: number(g, "attention.head_count_kv")?,
            head_dim: number(g, "attention.key_length")?,
            rope_dim: number(g, "rope.dimension_count")?,
            rope_theta: g.get_f32(&format!("{ARCH}.rope.freq_base")).map_err(|e| bad(e.to_string()))?,
            eps: g.get_f32(&format!("{ARCH}.attention.layer_norm_rms_epsilon")).map_err(|e| bad(e.to_string()))?,
            vocab: tokens.len(),
            nk: number(g, "ssm.group_count")?,
            nv: number(g, "ssm.time_step_rank")?,
            kd: number(g, "ssm.state_size")?,
            vd: number(g, "ssm.state_size")?,
            conv: number(g, "ssm.conv_kernel")?,
            experts: number(g, "expert_count")?,
            top_k: number(g, "expert_used_count")?,
            moe_ff: number(g, "expert_feed_forward_length")?,
            shared_ff: number(g, "expert_shared_feed_forward_length")?,
            streams: number(g, "hyper_connection.count")?,
            attention,
            ple_layer: ple[0] as usize,
            // (each n-gram's heads' rows side by side)
            ple_dim,
            ple_kernel: number(g, "ple.conv_kernel")?,
            ngram,
            heads_per_ngram,
            ple_eos,
            context_length: number(g, "context_length")?,
            index_heads: number(g, "attention.indexer.head_count")?,
            index_dim: number(g, "attention.indexer.key_length")?,
            index_budget: number(g, "attention.indexer.top_k")?,
            index_ratio: ratio,
            is_qwen4,
        };
        if number(g, "ssm.inner_size")? != cfg.nv * cfg.vd || number(g, "attention.value_length")? != cfg.head_dim {
            return Err(bad("unsupported dimensions"));
        }
        cfg.checked()
    }
}

/// A GGUF's tensors by the shapes PyTorch gives them (GGUF's, reversed: `[out, in]` for a matrix, row-major).
pub(super) struct Source<'a> {
    pub g: &'a GgufFile,
}

impl Source<'_> {
    pub fn info(&self, name: &str) -> Result<&gguf::TensorInfo> {
        self.g.tensor_by_name(name).ok_or_else(|| bad(format!("missing {name}")))
    }

    /// `name`'s type, checked to be of `shape`.
    pub fn dtype(&self, name: &str, shape: &[usize]) -> Result<GgmlType> {
        let info = self.info(name)?;
        let stored: Vec<usize> = info.shape.iter().rev().map(|&d| d as usize).collect();
        if stored != shape {
            return Err(bad(format!("{name}: of shape {stored:?}, not {shape:?}")));
        }
        Ok(info.dtype)
    }

    /// `name`'s values (of `shape`), whatever its type.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let dtype = self.dtype(name, shape)?;
        let bytes = self.g.tensor_bytes(self.info(name)?).map_err(|e| bad(format!("{name}: {e}")))?;
        let mut out = vec![0f32; shape.iter().product()];
        // (a row is a whole number of its type's blocks: the tensor's values are its rows', one after another)
        ggml_quants::dequantize(dtype, &bytes, &mut out).map_err(|e| bad(format!("{name}: {e}")))?;
        Ok(out)
    }
}

/// The bytes of a GGUF's trunk matrices a device holds beside its experts (every tensor but the routed experts',
/// the embeddings, the n-gram table, and any NextN MTP blocks): what a device's experts leave room for.
pub(crate) fn dense_bytes(path: &Path) -> Result<u64> {
    let g = GgufFile::open_streaming(path).map_err(|e| bad(e.to_string()))?;
    let (trunk, _) = trunk_layer_count(&g)?;
    let has_output = g.tensor_by_name("output.weight").is_some();
    Ok(g.tensors()
        .iter()
        .filter(|t| {
            is_trunk_tensor(&t.name, trunk)
                && !(t.name.contains("_exps.")
                    || (has_output && t.name == "token_embd.weight")
                    || t.name == "per_layer_token_embd.weight"
                    || t.name == "per_layer_token_embd.scale")
        })
        .map(|t| t.nbytes())
        .sum())
}

/// The bytes of a GGUF's trunk routed experts (every trunk layer's gate, up and down tensors), and how many layers have them.
pub(crate) fn experts_layout(path: &Path) -> Result<(u64, usize)> {
    let g = GgufFile::open_streaming(path).map_err(|e| bad(e.to_string()))?;
    let (trunk, _) = trunk_layer_count(&g)?;
    let bytes = g.tensors().iter().filter(|t| is_trunk_tensor(&t.name, trunk) && t.name.contains("_exps.")).map(|t| t.nbytes()).sum();
    Ok((bytes, g.tensors().iter().filter(|t| is_trunk_tensor(&t.name, trunk) && t.name.ends_with(".ffn_gate_exps.weight")).count()))
}

/// One MoE layer's experts as a GGUF holds them: the routed ones' gate and up (`[experts][ff][hidden]`) and down
/// (`[experts][hidden][ff]`) each its type and its blocks' bytes, row after row; the shared expert's three matrices
/// dequantized (gate and up `[ff, hidden]`, down `[hidden, ff]`).
pub struct ExpertBlocks {
    pub hidden: usize,
    pub ff: usize,
    pub experts: usize,
    pub gate: (GgmlType, Vec<u8>),
    pub up: (GgmlType, Vec<u8>),
    pub down: (GgmlType, Vec<u8>),
    pub shared: [Vec<f32>; 3],
}

/// Makes a GGUF's quantized matrix (`[n, k]`) a projection on a device (by its index).
pub type QuantMaker<'a> = &'a (dyn Fn(usize, QuantizedTensor) -> std::result::Result<Arc<dyn PackedLinear>, String> + Sync);
/// Makes a matrix of floats (`[n, k]`, row-major) a projection on a device: a GGUF's BF16 ones a chain reads packed.
pub type FloatMaker<'a> = &'a (dyn Fn(usize, Vec<f32>, usize, usize) -> std::result::Result<Arc<dyn PackedLinear>, String> + Sync);
/// Makes a layer's experts on a device.
pub type ExpertsMaker<'a> = &'a (dyn Fn(usize, ExpertBlocks) -> Result<Box<dyn Experts>> + Sync);

/// Qwen4 / Qwen3.8-Flash-Next from the GGUF at `path` (its first shard), without loading its NextN MTP block.
pub(crate) fn load(path: &Path, backends: Vec<Arc<dyn Backend>>, quant: QuantMaker<'_>, float: FloatMaker<'_>, experts: ExpertsMaker<'_>) -> Result<FlashNext> {
    load_with_mtp(path, backends, quant, float, experts, false)
}

/// Qwen4 / Qwen3.8-Flash-Next from the GGUF at `path` (its first shard), its layers shared over `backends` in order as the
/// EXL3 loader shares them: every matrix in its file's type, supporting both merged llama.cpp tensors
/// (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) and separate ones, plus optional embedded NextN MTP (`blk.{layers}.*`).
pub(crate) fn load_with_mtp(
    path: &Path,
    backends: Vec<Arc<dyn Backend>>,
    quant: QuantMaker<'_>,
    float: FloatMaker<'_>,
    experts: ExpertsMaker<'_>,
    load_mtp: bool,
) -> Result<FlashNext> {
    let g = GgufFile::open(path).map_err(|e| bad(e.to_string()))?;
    if g.architecture().ok() != Some(ARCH) {
        return Err(bad("not a Qwen4 / Qwen3.8-Flash-Next GGUF"));
    }
    let (_, nextn) = trunk_layer_count(&g)?;
    let cfg = Config::from_gguf(&g)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g).map_err(|e| bad(format!("its tokenizer: {e}")))?;
    let src = Source { g: &g };
    let shards = if g.n_shards() > 1 {
        let paths = gguf::reader::split_shard_paths(path, g.n_shards())
            .filter(|v| v.len() == g.n_shards())
            .ok_or_else(|| bad(format!("could not resolve all {} GGUF shard paths for {}", g.n_shards(), path.display())))?;
        paths
    } else {
        vec![path.to_path_buf()]
    };
    let h = cfg.hidden;
    let width = cfg.streams * h;
    let (nk, nv, kd, vd, conv) = (cfg.nk, cfg.nv, cfg.kd, cfg.vd, cfg.conv);
    let qkv = 2 * nk * kd + nv * vd;
    if cfg.shared_ff != cfg.moe_ff {
        return Err(bad("the shared expert must be as wide as the routed ones"));
    }
    // a matrix a chain reads packed (`k -> n`): its blocks as they are, or its floats
    let packed = |device: usize, name: &str, k: usize, n: usize| -> Result<Weight> {
        let dtype = src.dtype(name, &[n, k])?;
        Ok(Weight::Packed(if dtype.is_quantized() {
            let bytes = g.tensor_bytes(src.info(name)?).map_err(|e| bad(format!("{name}: {e}")))?.into_owned();
            quant(device, QuantizedTensor::from_bytes_cpu(bytes, vec![n, k], dtype)).map_err(|e| bad(format!("{name}: {e}")))?
        } else {
            float(device, src.values(name, &[n, k])?, n, k).map_err(|e| bad(format!("{name}: {e}")))?
        }))
    };
    // split a merged `[n_a + n_b, k]` weight along output rows without dequantizing quantized blocks
    let packed_split_rows = |device: usize, name: &str, k: usize, n_a: usize, n_b: usize| -> Result<(Weight, Weight)> {
        let dtype = src.dtype(name, &[n_a + n_b, k])?;
        if dtype.is_quantized() {
            if k % dtype.block_size() != 0 {
                return Err(bad(format!("{name}: rows of {k} are not whole {dtype:?} blocks")));
            }
            let row_bytes = k / dtype.block_size() * dtype.type_size();
            let raw = g.tensor_bytes(src.info(name)?).map_err(|e| bad(format!("{name}: {e}")))?;
            let split = n_a * row_bytes;
            let wa = quant(device, QuantizedTensor::from_bytes_cpu(raw[..split].to_vec(), vec![n_a, k], dtype)).map_err(|e| bad(format!("{name} [a]: {e}")))?;
            let wb = quant(device, QuantizedTensor::from_bytes_cpu(raw[split..].to_vec(), vec![n_b, k], dtype)).map_err(|e| bad(format!("{name} [b]: {e}")))?;
            Ok((Weight::Packed(wa), Weight::Packed(wb)))
        } else {
            let mut vals = src.values(name, &[n_a + n_b, k])?;
            let vb = vals.split_off(n_a * k);
            let wa = float(device, vals, n_a, k).map_err(|e| bad(format!("{name} [a]: {e}")))?;
            let wb = float(device, vb, n_b, k).map_err(|e| bad(format!("{name} [b]: {e}")))?;
            Ok((Weight::Packed(wa), Weight::Packed(wb)))
        }
    };
    // split a merged `[n, k_a + k_b]` weight along input columns (e.g. `nextn.eh_proj` -> `fc_e`, `fc_h`)
    let packed_split_cols = |device: usize, name: &str, n: usize, k_a: usize, k_b: usize| -> Result<(Weight, Weight)> {
        let dtype = src.dtype(name, &[n, k_a + k_b])?;
        if dtype.is_quantized() && k_a % dtype.block_size() == 0 && k_b % dtype.block_size() == 0 {
            let rba = k_a / dtype.block_size() * dtype.type_size();
            let rbb = k_b / dtype.block_size() * dtype.type_size();
            let rb = rba + rbb;
            let raw = g.tensor_bytes(src.info(name)?).map_err(|e| bad(format!("{name}: {e}")))?;
            let mut ba = Vec::with_capacity(n * rba);
            let mut bb = Vec::with_capacity(n * rbb);
            for row in raw.chunks_exact(rb) {
                ba.extend_from_slice(&row[..rba]);
                bb.extend_from_slice(&row[rba..]);
            }
            let wa = quant(device, QuantizedTensor::from_bytes_cpu(ba, vec![n, k_a], dtype)).map_err(|e| bad(format!("{name} [e]: {e}")))?;
            let wb = quant(device, QuantizedTensor::from_bytes_cpu(bb, vec![n, k_b], dtype)).map_err(|e| bad(format!("{name} [h]: {e}")))?;
            Ok((Weight::Packed(wa), Weight::Packed(wb)))
        } else {
            let vals = src.values(name, &[n, k_a + k_b])?;
            let mut va = Vec::with_capacity(n * k_a);
            let mut vb = Vec::with_capacity(n * k_b);
            for row in vals.chunks_exact(k_a + k_b) {
                va.extend_from_slice(&row[..k_a]);
                vb.extend_from_slice(&row[k_a..]);
            }
            let wa = float(device, va, n, k_a).map_err(|e| bad(format!("{name} [e]: {e}")))?;
            let wb = float(device, vb, n, k_b).map_err(|e| bad(format!("{name} [h]: {e}")))?;
            Ok((Weight::Packed(wa), Weight::Packed(wb)))
        }
    };
    let tensor = |device: usize, name: &str, shape: &[usize]| -> Result<Tensor> { Ok(backends[device].to_device(Tensor::from_vec(src.values(name, shape)?, shape.to_vec()))) };
    // a matrix of floats a chain multiplies by: each value rounded to f16's nearest, as the EXL3 checkpoint keeps
    // them (a chain holds a matrix as f16 where every value is one: the tensor cores' kernel, and half the bytes a
    // step reads; a GGUF's BF16 has values too small for f16's exponent, a few in a matrix)
    let halves = |mut values: Vec<f32>| -> Vec<f32> {
        values.iter_mut().for_each(|v| *v = ggml_rs::tensor::round_f16(*v));
        values
    };
    let dense = |device: usize, values: Vec<f32>, rows: usize, cols: usize| Weight::Dense(backends[device].to_device(Tensor::from_vec(halves(values), vec![rows, cols])));
    // a gated-residual site: accepts llama.cpp's merged `{p}_down_inject.weight` (`[rank + streams, width]`)
    // or separate `{p}_down.weight` + `{p}_inject.weight`
    let hyper = |device: usize, p: &str, site: bool| -> Result<HyperMix> {
        let writes = if site { cfg.streams } else { 0 };
        let merged_name = format!("{p}_down_inject.weight");
        let (rank, down) = if site && g.tensor_by_name(&merged_name).is_some() {
            let total = src.info(&merged_name)?.shape.get(1).copied().unwrap_or(0) as usize;
            if total <= cfg.streams {
                return Err(bad(format!("{merged_name} has invalid rows {total}")));
            }
            let rank = total - cfg.streams;
            (rank, src.values(&merged_name, &[total, width])?)
        } else {
            let rank = src.info(&format!("{p}_down.weight"))?.shape.get(1).copied().unwrap_or(0) as usize;
            if rank == 0 {
                return Err(bad(format!("{p}_down.weight has zero rank")));
            }
            let mut down = src.values(&format!("{p}_down.weight"), &[rank, width])?;
            if site {
                down.extend(src.values(&format!("{p}_inject.weight"), &[cfg.streams, width])?);
            }
            (rank, down)
        };
        let up = src.values(&format!("{p}_up.weight"), &[width, rank])?;
        let padded = pad_hyper_up(&up, width, rank, writes, p)?;
        Ok(HyperMix {
            norm: tensor(device, &format!("{p}_norm.weight"), &[width])?,
            down: backends[device].to_device(Tensor::from_vec(halves(down), vec![rank + writes, width])),
            up: backends[device].to_device(Tensor::from_vec(halves(padded), vec![width, rank + writes])),
            rank,
            site,
            packed: false,
        })
    };
    let load_layer_experts = |device: usize, b: &str| -> Result<Box<dyn Experts>> {
        let blocks = |name: &str, n: usize, k: usize| -> Result<(GgmlType, Vec<u8>)> {
            let name = format!("{b}.{name}.weight");
            let dtype = src.dtype(&name, &[cfg.experts, n, k])?;
            if !ggml_quants::is_supported(dtype) || k % dtype.block_size() != 0 {
                return Err(bad(format!("{name}: experts of {dtype:?}, rows of {k}")));
            }
            Ok((dtype, g.tensor_bytes(src.info(&name)?).map_err(|e| bad(format!("{name}: {e}")))?.into_owned()))
        };
        experts(device, ExpertBlocks {
            hidden: h,
            ff: cfg.moe_ff,
            experts: cfg.experts,
            gate: blocks("ffn_gate_exps", cfg.moe_ff, h)?,
            up: blocks("ffn_up_exps", cfg.moe_ff, h)?,
            down: blocks("ffn_down_exps", h, cfg.moe_ff)?,
            // (the shared expert dense, as f16: its dequantized values rounded as the float matrices are)
            shared: [
                halves(src.values(&format!("{b}.ffn_gate_shexp.weight"), &[cfg.shared_ff, h])?),
                halves(src.values(&format!("{b}.ffn_up_shexp.weight"), &[cfg.shared_ff, h])?),
                halves(src.values(&format!("{b}.ffn_down_shexp.weight"), &[h, cfg.shared_ff])?),
            ],
        })
    };
    let load_layer = |i: usize| -> Result<Layer> {
        let device = i * backends.len() / cfg.layers;
        let b = format!("blk.{i}");
        let mixer = if cfg.attention[i] {
            let (iq, ik) = (cfg.index_heads * cfg.index_dim, cfg.index_dim);
            // the indexer's query heads, then its key: one projection
            let mut index = src.values(&format!("{b}.indexer.q_proj.weight"), &[iq, h])?;
            index.extend(src.values(&format!("{b}.indexer.k_proj.weight"), &[ik, h])?);
            Mixer::Attn(Attn {
                q: packed(device, &format!("{b}.attn_q.weight"), h, 2 * cfg.heads * cfg.head_dim)?,
                k: packed(device, &format!("{b}.attn_k.weight"), h, cfg.kv_heads * cfg.head_dim)?,
                v: packed(device, &format!("{b}.attn_v.weight"), h, cfg.kv_heads * cfg.head_dim)?,
                o: packed(device, &format!("{b}.attn_output.weight"), cfg.heads * cfg.head_dim, h)?,
                q_norm: tensor(device, &format!("{b}.attn_q_norm.weight"), &[cfg.head_dim])?,
                k_norm: tensor(device, &format!("{b}.attn_k_norm.weight"), &[cfg.head_dim])?,
                index_qk: Weight::Packed(float(device, index, iq + ik, h).map_err(|e| bad(format!("{b}'s indexer: {e}")))?),
                index_q_norm: tensor(device, &format!("{b}.indexer.q_norm.weight"), &[ik])?,
                index_k_norm: tensor(device, &format!("{b}.indexer.k_norm.weight"), &[ik])?,
                index_slot: cfg.layers + 1 + cfg.attention[..i].iter().filter(|&&a| a).count(),
            })
        } else {
            let qkv_gate = format!("{b}.attn_qkv_gate.weight");
            let (qkv_w, z_w) = if g.tensor_by_name(&qkv_gate).is_some() {
                packed_split_rows(device, &qkv_gate, h, qkv, nv * vd)?
            } else {
                (
                    packed(device, &format!("{b}.attn_qkv.weight"), h, qkv)?,
                    packed(device, &format!("{b}.attn_gate.weight"), h, nv * vd)?,
                )
            };
            let ba_merged = format!("{b}.ssm_beta_alpha.weight");
            let ba = if g.tensor_by_name(&ba_merged).is_some() {
                src.values(&ba_merged, &[2 * nv, h])?
            } else {
                let mut ba = src.values(&format!("{b}.ssm_beta.weight"), &[nv, h])?;
                ba.extend(src.values(&format!("{b}.ssm_alpha.weight"), &[nv, h])?);
                ba
            };
            Mixer::Gdn(Gdn {
                qkv: qkv_w,
                z: z_w,
                ba: dense(device, ba, 2 * nv, h),
                a: tensor(device, &format!("{b}.ssm_a"), &[nv])?,
                dt_bias: tensor(device, &format!("{b}.ssm_dt.bias"), &[nv])?,
                conv: tensor(device, &format!("{b}.ssm_conv1d.weight"), &[qkv, conv])?,
                norm: tensor(device, &format!("{b}.ssm_norm.weight"), &[vd])?,
                out: packed(device, &format!("{b}.ssm_out.weight"), nv * vd, h)?,
            })
        };
        let made = load_layer_experts(device, &b)?;
        // the router, then the shared expert's gate
        let mut router = src.values(&format!("{b}.ffn_gate_inp.weight"), &[cfg.experts, h])?;
        router.extend(src.values(&format!("{b}.ffn_gate_inp_shexp.weight"), &[h])?);
        Ok(Layer {
            device,
            attn_hc: hyper(device, &format!("{b}.hc_attn"), true)?,
            mlp_hc: hyper(device, &format!("{b}.hc_ffn"), true)?,
            mixer,
            moe: Moe { router: dense(device, router, cfg.experts + 1, h), experts: made },
        })
    };
    // (a layer is independent of the others: four load at once, as the EXL3 loader's)
    const WORKERS: usize = 4;
    let mut loaded: Vec<Option<Layer>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..WORKERS)
            .map(|w| {
                let load_layer = &load_layer;
                scope.spawn(move || (w..cfg.layers).step_by(WORKERS).map(|i| load_layer(i).map(|l| (i, l))).collect::<Result<Vec<_>>>())
            })
            .collect();
        let mut out: Vec<Option<Layer>> = (0..cfg.layers).map(|_| None).collect();
        for w in workers {
            for (i, layer) in w.join().expect("layer loader")? {
                out[i] = Some(layer);
            }
        }
        Ok::<_, oaiy_engine::Error>(out)
    })?;
    let layers: Vec<Layer> = loaded.iter_mut().map(|l| l.take().expect("every layer")).collect();

    // the n-gram layer, with the block it runs before; its table read directly from its shard file on demand
    let pd = layers[cfg.ple_layer].device;
    let b = format!("blk.{}", cfg.ple_layer);
    let heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
    let row_dim = cfg.ple_row_dim();
    let table = src.info("per_layer_token_embd.weight")?;
    if table.shape.len() != 2 || table.shape[0] as usize != row_dim {
        return Err(bad(format!("n-gram table: {:?} of shape {:?}, expected rows of {row_dim}", table.dtype, table.shape)));
    }
    let scale = if g.tensor_by_name("per_layer_token_embd.scale").is_some() {
        src.values("per_layer_token_embd.scale", &[1])?[0]
    } else {
        1.0
    };
    let (head_offsets, head_sizes) = (integers(&g, "ple.head_offsets")?, integers(&g, "ple.head_vocab_sizes")?);
    let multipliers = integers(&g, "ple.layer_multipliers")?;
    if multipliers.len() < cfg.ngram {
        return Err(bad("n-gram table: a multiplier is missing"));
    }
    let table_file = &shards[g.shard_of(table)];
    let ple = Ple {
        table: NgramTable::open_gguf(
            table_file,
            g.tensor_data_offset(table) as u64,
            table.shape[1],
            row_dim,
            table.dtype,
            scale,
            heads,
            head_offsets,
            head_sizes,
            multipliers,
        )?,
        key: dense(pd, src.values(&format!("{b}.ple_key.weight"), &[width, cfg.ple_dim])?, width, cfg.ple_dim),
        value: dense(pd, src.values(&format!("{b}.ple_value.weight"), &[h, cfg.ple_dim])?, h, cfg.ple_dim),
        norm_key: tensor(pd, &format!("{b}.ple_norm_key.weight"), &[width])?,
        norm_query: tensor(pd, &format!("{b}.ple_norm_query.weight"), &[width])?,
        norm_conv: tensor(pd, &format!("{b}.ple_norm_conv.weight"), &[width])?,
        conv: tensor(pd, &format!("{b}.ple_conv1d.weight"), &[width, cfg.ple_kernel])?,
    };

    let last = backends.len() - 1;
    let collapse = hyper(last, "output_hc", false)?;
    let head_name = if g.tensor_by_name("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
    let head = packed(last, head_name, h, cfg.vocab)?;
    // Embedded NextN MTP layer (`blk.{cfg.layers}.*`), when requested and present in the GGUF.
    let mtp = if load_mtp && nextn >= 1 {
        let mb = format!("blk.{}", cfg.layers);
        let eh = format!("{mb}.nextn.eh_proj.weight");
        if g.tensor_by_name(&eh).is_some() {
            let (fc_e, fc_h) = packed_split_cols(last, &eh, h, h, h)?;
            let mut router = src.values(&format!("{mb}.ffn_gate_inp.weight"), &[cfg.experts, h])?;
            router.extend(src.values(&format!("{mb}.ffn_gate_inp_shexp.weight"), &[h])?);
            Some(FnMtp {
                enorm: tensor(last, &format!("{mb}.nextn.enorm.weight"), &[h])?,
                hnorm: tensor(last, &format!("{mb}.nextn.hnorm.weight"), &[width])?,
                fc_e,
                fc_h,
                attn_hc: hyper(last, &format!("{mb}.hc_attn"), true)?,
                mlp_hc: hyper(last, &format!("{mb}.hc_ffn"), true)?,
                mixer: hyper(last, &format!("{mb}.nextn.hc_head"), false)?,
                q: packed(last, &format!("{mb}.attn_q.weight"), h, 2 * cfg.heads * cfg.head_dim)?,
                k: packed(last, &format!("{mb}.attn_k.weight"), h, cfg.kv_heads * cfg.head_dim)?,
                v: packed(last, &format!("{mb}.attn_v.weight"), h, cfg.kv_heads * cfg.head_dim)?,
                o: packed(last, &format!("{mb}.attn_output.weight"), cfg.heads * cfg.head_dim, h)?,
                q_norm: tensor(last, &format!("{mb}.attn_q_norm.weight"), &[cfg.head_dim])?,
                k_norm: tensor(last, &format!("{mb}.attn_k_norm.weight"), &[cfg.head_dim])?,
                router: Tensor::from_vec(halves(router), vec![cfg.experts + 1, h]),
                experts: load_layer_experts(last, &mb)?,
            })
        } else {
            None
        }
    } else {
        None
    };
    // the embeddings: a token's row read from the file as it is needed
    let et = src.info("token_embd.weight")?;
    let dtype = src.dtype("token_embd.weight", &[cfg.vocab, h])?;
    let (file, start) = (File::open(&shards[g.shard_of(et)])?, g.tensor_data_offset(et) as u64);
    let embed = match dtype {
        GgmlType::F32 => Embed::Plain(file, start, Dtype::F32),
        GgmlType::F16 => Embed::Plain(file, start, Dtype::F16),
        GgmlType::BF16 => Embed::Plain(file, start, Dtype::BF16),
        _ if h % dtype.block_size() == 0 => {
            let row = h / dtype.block_size() * dtype.type_size();
            let total = cfg.vocab.checked_mul(row);
            let pin_ram = total.is_some_and(|n| {
                n <= (512 << 20)
                    && ggml_rs_wgpu::host_memory().is_none_or(|(free, _)| free >= n + (4 << 30))
                    && std::env::var_os("OAIY_NO_EMBED_RAM").is_none()
            });
            if pin_ram {
                let n = total.unwrap();
                let mut data = vec![0u8; n];
                super::read_at(&file, &mut data, start)?;
                Embed::QuantRam(data, dtype, row)
            } else {
                Embed::Quant(file, start, dtype, row)
            }
        }
        _ => return Err(bad(format!("embeddings of {dtype:?}"))),
    };
    Ok(FlashNext {
        tokenizer: tok,
        embed,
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

#[cfg(all(test, feature = "webgpu"))]
mod tests {
    use super::super::*;
    use super::Source;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            dot += *x as f64 * *y as f64;
            aa += *x as f64 * *x as f64;
            bb += *y as f64 * *y as f64;
        }
        dot / (aa.sqrt() * bb.sqrt()).max(1e-30)
    }

    /// A GGUF's tensors are the EXL3 checkpoint's of the same model (`FLASHNEXT_GGUF` its first shard, `FLASHNEXT_EXL3`
    /// the checkpoint's directory): the dimensions equal; each tensor neither quantizes (the norms, the delta nets'
    /// decays, biases and convolutions, the routers, the hyper-connections) the same values, as this loader reads it
    /// and as the EXL3 loader maps the Hugging Face layout; each quantized matrix's product with a random vector near
    /// the EXL3 one's (two quantizations of one matrix). `FLASHNEXT_GGUF_LAYERS`: how many layers to hold up (4).
    #[test]
    #[ignore = "needs a Flash-Next GGUF (FLASHNEXT_GGUF) and its EXL3 checkpoint (FLASHNEXT_EXL3)"]
    fn a_ggufs_tensors_are_the_exl3_checkpoints() -> Result<()> {
        let (Ok(gguf_path), Ok(exl3)) = (std::env::var("FLASHNEXT_GGUF"), std::env::var("FLASHNEXT_EXL3")) else { return Ok(()) };
        let exl3 = Path::new(&exl3);
        let g = gguf::GgufFile::open(&gguf_path).map_err(|e| bad(e.to_string()))?;
        let src = Source { g: &g };
        let cfg = Config::from_gguf(&g)?;
        let want = Config::read(exl3)?;
        assert_eq!(format!("{cfg:?}"), format!("{want:?}"), "the GGUF's dimensions are the checkpoint's");
        let idx = StIndex::open(exl3)?;
        let host = |name: &str, numel: usize, add_one: bool, map: Option<&[u32]>| -> Result<Vec<f32>> {
            let mut data = idx.read_f32(name)?;
            assert_eq!(data.len(), numel, "{name}");
            if add_one { for v in &mut data { *v += 1.0; } }
            if let Some(map) = map {
                let width = data.len() / map.len();
                let from = data.clone();
                for (i, &j) in map.iter().enumerate() {
                    data[i * width..(i + 1) * width].copy_from_slice(&from[j as usize * width..(j as usize + 1) * width]);
                }
            }
            Ok(data)
        };
        let (h, nk, nv, kd, vd) = (cfg.hidden, cfg.nk, cfg.nv, cfg.kd, cfg.vd);
        let width = cfg.streams * h;
        let vm = value_map(nk, nv, vd);
        let hm = value_map(nk, nv, 1);
        let qkv = 2 * nk * kd + nv * vd;
        let qm: Vec<u32> = (0..(2 * nk * kd) as u32).chain(vm.iter().map(|v| v + 2 * (nk * kd) as u32)).collect();
        let seed = std::cell::Cell::new(0x2545_f491_4f6c_dd1du64);
        let next = || {
            let mut s = seed.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            seed.set(s);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.) as f32
        };
        let mut worst_same = 1f64;
        let mut same = |what: &str, got: &[f32], want: &[f32]| {
            let c = cosine(got, want);
            let off = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let size = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
            eprintln!("  {what}: cosine {c:.6}, the worst difference {off:.2e} of {size:.2e}");
            worst_same = worst_same.min(c);
            assert!(c > 0.9999, "{what}: cosine {c}");
        };
        // a quantized matrix `k -> n`: its product with a random vector against the EXL3 matrix's (its channels mapped)
        let near = |what: &str, gguf_name: &str, exl3_name: &str, k: usize, n: usize, input: Option<Vec<u32>>, output: Option<Vec<u32>>| -> Result<f64> {
            let w = src.values(gguf_name, &[n, k])?;
            let x: Vec<f32> = (0..k).map(|_| next()).collect();
            let got: Vec<f32> = w.chunks_exact(k).map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
            let packed = ggml_rs_wgpu::exl3::exl3_cpu(exl3_data(&idx, exl3_name, k, n, input, output)?).map_err(bad)?;
            let want = packed.linear(&Tensor::from_vec(x, vec![1, k]));
            let c = cosine(&got, want.data());
            eprintln!("  {what} ({:?}): cosine {c:.4}", src.info(gguf_name)?.dtype);
            Ok(c)
        };
        let p = "model.language_model";
        let layers: usize = std::env::var("FLASHNEXT_GGUF_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let mut least = 1f64;
        for i in 0..layers.min(cfg.layers) {
            let (b, lp) = (format!("blk.{i}"), format!("{p}.layers.{i}"));
            eprintln!("layer {i} ({}):", if cfg.attention[i] { "attention" } else { "a delta net" });
            if cfg.attention[i] {
                let a = format!("{lp}.self_attn");
                for (gn, en, n) in [("attn_q", "q_proj", 2 * cfg.heads * cfg.head_dim), ("attn_k", "k_proj", cfg.kv_heads * cfg.head_dim), ("attn_v", "v_proj", cfg.kv_heads * cfg.head_dim)] {
                    least = least.min(near(gn, &format!("{b}.{gn}.weight"), &format!("{a}.{en}"), h, n, None, None)?);
                }
                least = least.min(near("attn_output", &format!("{b}.attn_output.weight"), &format!("{a}.o_proj"), cfg.heads * cfg.head_dim, h, None, None)?);
                same("attn_q_norm", &src.values(&format!("{b}.attn_q_norm.weight"), &[cfg.head_dim])?, &host(&format!("{a}.q_norm.weight"), cfg.head_dim, true, None)?);
                same("attn_k_norm", &src.values(&format!("{b}.attn_k_norm.weight"), &[cfg.head_dim])?, &host(&format!("{a}.k_norm.weight"), cfg.head_dim, true, None)?);
                // the indexer's projection: its query heads, then its key
                let (iq, ik) = (cfg.index_heads * cfg.index_dim, cfg.index_dim);
                let mut got = src.values(&format!("{b}.indexer.q_proj.weight"), &[iq, h])?;
                got.extend(src.values(&format!("{b}.indexer.k_proj.weight"), &[ik, h])?);
                let x: Vec<f32> = (0..h).map(|_| next()).collect();
                let got: Vec<f32> = got.chunks_exact(h).map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
                let packed = ggml_rs_wgpu::exl3::exl3_cpu(exl3_data(&idx, &format!("{a}.indexer.index_qk_proj"), h, iq + ik, None, None)?).map_err(bad)?;
                let c = cosine(&got, packed.linear(&Tensor::from_vec(x, vec![1, h])).data());
                eprintln!("  indexer q and k (BF16): cosine {c:.4}");
                least = least.min(c);
                same("indexer q_norm", &src.values(&format!("{b}.indexer.q_norm.weight"), &[ik])?, &host(&format!("{a}.indexer.q_layernorm.weight"), ik, true, None)?);
                same("indexer k_norm", &src.values(&format!("{b}.indexer.k_norm.weight"), &[ik])?, &host(&format!("{a}.indexer.k_layernorm.weight"), ik, true, None)?);
            } else {
                let a = format!("{lp}.linear_attn");
                least = least.min(near("attn_qkv", &format!("{b}.attn_qkv.weight"), &format!("{a}.in_proj_qkv"), h, qkv, None, Some(qm.clone()))?);
                least = least.min(near("attn_gate", &format!("{b}.attn_gate.weight"), &format!("{a}.in_proj_z"), h, nv * vd, None, Some(vm.clone()))?);
                least = least.min(near("ssm_out", &format!("{b}.ssm_out.weight"), &format!("{a}.out_proj"), nv * vd, h, Some(inverse(&vm)), None)?);
                same("ssm_beta", &src.values(&format!("{b}.ssm_beta.weight"), &[nv, h])?, &host(&format!("{a}.in_proj_b.weight"), nv * h, false, Some(&hm))?);
                same("ssm_alpha", &src.values(&format!("{b}.ssm_alpha.weight"), &[nv, h])?, &host(&format!("{a}.in_proj_a.weight"), nv * h, false, Some(&hm))?);
                let mut av = host(&format!("{a}.A_log"), nv, false, None)?;
                for v in &mut av { *v = -v.exp(); }
                let av: Vec<f32> = hm.iter().map(|&j| av[j as usize]).collect();
                same("ssm_a", &src.values(&format!("{b}.ssm_a"), &[nv])?, &av);
                same("ssm_dt.bias", &src.values(&format!("{b}.ssm_dt.bias"), &[nv])?, &host(&format!("{a}.dt_bias"), nv, false, Some(&hm))?);
                same("ssm_conv1d", &src.values(&format!("{b}.ssm_conv1d.weight"), &[qkv, cfg.conv])?, &host(&format!("{a}.conv1d.weight"), qkv * cfg.conv, false, Some(&qm))?);
                same("ssm_norm", &src.values(&format!("{b}.ssm_norm.weight"), &[vd])?, &host(&format!("{a}.norm.weight"), vd, false, None)?);
            }
            let m = format!("{lp}.mlp");
            same("ffn_gate_inp", &src.values(&format!("{b}.ffn_gate_inp.weight"), &[cfg.experts, h])?, &host(&format!("{m}.gate.weight"), cfg.experts * h, false, None)?);
            same("ffn_gate_inp_shexp", &src.values(&format!("{b}.ffn_gate_inp_shexp.weight"), &[h])?, &host(&format!("{m}.shared_expert_gate.weight"), h, false, None)?);
            for (gn, en, k, n) in [("ffn_gate_shexp", "gate_proj", h, cfg.shared_ff), ("ffn_up_shexp", "up_proj", h, cfg.shared_ff), ("ffn_down_shexp", "down_proj", cfg.shared_ff, h)] {
                least = least.min(near(gn, &format!("{b}.{gn}.weight"), &format!("{m}.shared_expert.{en}"), k, n, None, None)?);
            }
            // two of the routed experts: an expert's rows of the layer's one tensor
            for e in [0usize, cfg.experts - 1] {
                for (gn, en, k, n) in [("ffn_gate_exps", "gate_proj", h, cfg.moe_ff), ("ffn_up_exps", "up_proj", h, cfg.moe_ff), ("ffn_down_exps", "down_proj", cfg.moe_ff, h)] {
                    let name = format!("{b}.{gn}.weight");
                    let dtype = src.dtype(&name, &[cfg.experts, n, k])?;
                    let bytes = g.tensor_bytes(src.info(&name)?).map_err(|e| bad(e.to_string()))?;
                    let per = n * k / dtype.block_size() * dtype.type_size();
                    let mut w = vec![0f32; n * k];
                    ggml_quants::dequantize(dtype, &bytes[e * per..(e + 1) * per], &mut w).map_err(|e| bad(e.to_string()))?;
                    let x: Vec<f32> = (0..k).map(|_| next()).collect();
                    let got: Vec<f32> = w.chunks_exact(k).map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
                    let packed = ggml_rs_wgpu::exl3::exl3_cpu(exl3_data(&idx, &format!("{m}.experts.{e}.{en}"), k, n, None, None)?).map_err(bad)?;
                    let c = cosine(&got, packed.linear(&Tensor::from_vec(x, vec![1, k])).data());
                    eprintln!("  expert {e}'s {gn} ({dtype:?}): cosine {c:.4}");
                    least = least.min(c);
                }
            }
            for (gn, en) in [("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")] {
                let (hp, rank) = (format!("{lp}.{en}"), src.info(&format!("{b}.{gn}_down.weight"))?.shape[1] as usize);
                same(&format!("{gn}_down"), &src.values(&format!("{b}.{gn}_down.weight"), &[rank, width])?, &host(&format!("{hp}.input_mix_weight_down.weight"), rank * width, false, None)?);
                same(&format!("{gn}_up"), &src.values(&format!("{b}.{gn}_up.weight"), &[width, rank])?, &host(&format!("{hp}.input_mix_weight_up.weight"), width * rank, false, None)?);
                same(&format!("{gn}_inject"), &src.values(&format!("{b}.{gn}_inject.weight"), &[cfg.streams, width])?, &host(&format!("{hp}.block_inject_weight.weight"), cfg.streams * width, false, None)?);
                same(&format!("{gn}_norm"), &src.values(&format!("{b}.{gn}_norm.weight"), &[width])?, &host(&format!("{hp}.hc_norm.weight"), width, true, None)?);
            }
            if i == cfg.ple_layer {
                let pp = format!("{lp}.ple");
                same("ple_value", &src.values(&format!("{b}.ple_value.weight"), &[h, cfg.ple_dim])?, &host(&format!("{pp}.value_proj.weight"), h * cfg.ple_dim, false, None)?);
                let key = src.values(&format!("{b}.ple_key.weight"), &[width, cfg.ple_dim])?;
                let c = cosine(&key, &host(&format!("{pp}.key_proj.weight"), width * cfg.ple_dim, false, None)?);
                eprintln!("  ple_key ({:?}): cosine {c:.4}", src.info(&format!("{b}.ple_key.weight"))?.dtype);
                least = least.min(c);
                for n in ["norm_key", "norm_query", "norm_conv"] {
                    same(&format!("ple_{n}"), &src.values(&format!("{b}.ple_{n}.weight"), &[width])?, &host(&format!("{pp}.{n}.weight"), width, true, None)?);
                }
                same("ple_conv1d", &src.values(&format!("{b}.ple_conv1d.weight"), &[width, cfg.ple_kernel])?, &host(&format!("{pp}.conv1d.weight"), width * cfg.ple_kernel, false, None)?);
            }
        }
        let rank = src.info("output_hc_down.weight")?.shape[1] as usize;
        same("output_hc_down", &src.values("output_hc_down.weight", &[rank, width])?, &host(&format!("{p}.hyper_connection_mixer.input_mix_weight_down.weight"), rank * width, false, None)?);
        same("output_hc_up", &src.values("output_hc_up.weight", &[width, rank])?, &host(&format!("{p}.hyper_connection_mixer.input_mix_weight_up.weight"), width * rank, false, None)?);
        same("output_hc_norm", &src.values("output_hc_norm.weight", &[width])?, &host(&format!("{p}.hyper_connection_mixer.hc_norm.weight"), width, true, None)?);
        // a few tokens' embeddings (the GGUF's a K-quant of the checkpoint's)
        let embed = idx.info(&format!("{p}.embed_tokens.weight"))?.clone();
        let all = src.dtype("token_embd.weight", &[cfg.vocab, h])?;
        let bytes = g.tensor_bytes(src.info("token_embd.weight")?).map_err(|e| bad(e.to_string()))?;
        let per = h / all.block_size() * all.type_size();
        let file = File::open(idx.shard_path(embed.shard))?;
        for t in [0usize, 1000, 151_645, cfg.vocab - 1] {
            let mut got = vec![0f32; h];
            ggml_quants::dequantize(all, &bytes[t * per..(t + 1) * per], &mut got).map_err(|e| bad(e.to_string()))?;
            let mut buf = vec![0u8; h * embed.dtype.size()];
            read_at(&file, &mut buf, embed.start + (t * h * embed.dtype.size()) as u64)?;
            let want: Vec<f32> = match embed.dtype {
                Dtype::F32 => buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                Dtype::BF16 => buf.chunks_exact(2).map(|c| oaiy_engine::formats::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                _ => buf.chunks_exact(2).map(|c| oaiy_engine::formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            };
            let c = cosine(&got, &want);
            eprintln!("token {t}'s embedding ({all:?}): cosine {c:.4}");
            least = least.min(c);
        }
        // the n-gram table: a few rows of each hash head, the GGUF's IQ4_NL rows against the checkpoint's trellis rows
        // (theirs with the head's bias added, which the GGUF's rows hold already)
        let heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
        let row_dim = cfg.ple_row_dim();
        let iq4_row = row_dim / 32 * 18;
        let theirs = NgramTable::open(&idx, &format!("{p}.layers.{}.ple.ple_embedding.ngram_embedding", cfg.ple_layer), heads, row_dim)?;
        let table = src.info("per_layer_token_embd.weight")?;
        assert_eq!((table.dtype, table.shape[0] as usize, table.shape[1]), (ggml_quants::GgmlType::IQ4_NL, row_dim, theirs.rows), "the table's rows");
        let bytes = g.tensor_bytes(table).map_err(|e| bad(e.to_string()))?;
        assert_eq!(super::integers(&g, "ple.head_offsets")?, theirs.head_offsets, "the heads' offsets");
        assert_eq!(super::integers(&g, "ple.head_vocab_sizes")?, theirs.head_sizes, "the heads' sizes");
        assert_eq!(super::integers(&g, "ple.layer_multipliers")?, theirs.multipliers, "the hash's multipliers");
        let mut rows_least = 1f64;
        for head in 0..heads {
            for at in [0i64, 12_345, theirs.head_sizes[head] / 2, theirs.head_sizes[head] - 1] {
                let row = (theirs.head_offsets[head] + at) as usize;
                let (mut got, mut want) = (vec![0f32; row_dim], vec![0f32; row_dim]);
                ggml_quants::iq4_nl::dequantize(&bytes[row * iq4_row..(row + 1) * iq4_row], &mut got);
                theirs.row(row as u64, head, &mut want)?;
                rows_least = rows_least.min(cosine(&got, &want));
            }
        }
        eprintln!("the n-gram table's rows ({} of them compared): the least cosine {rows_least:.4}", heads * 4);
        least = least.min(rows_least);
        // the GGUF's tokenizer gives the checkpoint's ids (no start token added: the chat template's text is the prompt)
        let (ours, reference) = (tokenizer::Tokenizer::from_gguf(&g).map_err(|e| bad(e.to_string()))?, safetensors_file::load_tokenizer(exl3, cfg.vocab, cfg.is_qwen4)?);
        for text in [
            "<|im_start|>user\nWrite a short story about a cat called Moss who lives on a boat.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "fn main() {\n    let v: Vec<u32> = (0..10).map(|i| i * i).collect();\n    println!(\"{v:?}\");\n}\n",
            "Größe, naïve café — 東京は日本の首都です。 Привет, мир! 🙂",
            "  leading spaces,\ttabs and a trailing newline\n",
        ] {
            assert_eq!(ours.encode(text, false).map_err(|e| bad(e.to_string()))?, reference.encode(text, false).map_err(|e| bad(e.to_string()))?, "the ids of {text:?}");
        }
        eprintln!("unquantized tensors: the least cosine {worst_same:.6}; quantized ones against EXL3's: the least {least:.4}");
        assert!(least > 0.8, "a quantized matrix is not its EXL3 one: cosine {least}");
        Ok(())
    }

    #[test]
    fn pad_hyper_up_rejects_zero_rank_and_misaligned_length() {
        assert!(super::pad_hyper_up(&[1.0, 2.0], 2, 0, 1, "blk.0.hyper").is_err(), "zero rank must fail");
        assert!(super::pad_hyper_up(&[1.0, 2.0, 3.0], 2, 2, 1, "blk.0.hyper").is_err(), "misaligned len must fail");
        assert!(super::pad_hyper_up(&[1.0, 2.0, 3.0, 4.0], 3, 2, 1, "blk.0.hyper").is_err(), "width mismatch must fail");
        assert_eq!(super::pad_hyper_up(&[1.0, 2.0, 3.0, 4.0], 2, 2, 1, "blk.0.hyper").unwrap(), vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0]);
    }
}
