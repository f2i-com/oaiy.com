//! Streaming WebGPU encoder for Ming-Image's conditioning stack:
//! 1. `BailingMoeV2` 20-layer MoE MLLM (`mllm/`), streamed layer-by-layer with shared shard file
//!    handles, signed 3D `video_rope` (`get_t_scale_rope_index(..., scale_factor=2.0)`), `MultiRouter`
//!    (`gate` for text tokens, `image_gate` for image & learnable query tokens), and parallel batch
//!    streaming of only the activated routed experts per layer (< 0.5 GB peak VRAM).
//! 2. `mlp/model.safetensors`: `query_tokens_dict.16x16`, `proj_directvlm` (`RMSNorm(6144, 1e-5)` +
//!    `Linear(6144, 3840)` over concatenated `hidden_states[5, 12, 20]`), `proj_in`, `proj_out`.
//! 3. `Qwen2ForCausalLM` 28-layer **bidirectional** connector (`connector/`, `is_causal = false`),
//!    streamed layer-by-layer (skipping unused `model.embed_tokens.weight`).

use crate::common::webgpu_weights::{f16_words, f16_words_f32, f16_words_halves};
use crate::ming_image::{group_limited_topk, video_rope_positions, video_rope_table, Profile, SYSTEM_TEXT};
use crate::qwen_image::webgpu::transformer::first;
use candle_core::Result;
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec};
use image::DynamicImage;
use oaiy_engine::io::read_exact_at;
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::{Dtype, StIndex};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const MLLM_ROPE_SCALE: i64 = 2;
const MLLM_MROPE_SECTION: [usize; 3] = [8, 12, 12];
const DIRECTVLM_NORM_EPS: f32 = 1e-5;
/// Active routed experts grouped per WebGPU recording (~192 MB VRAM at 2048x512 BF16/F16).
const EXPERT_BATCH: usize = 32;

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Ming-Image MLLM: {e}"))
}

/// Encoded conditioning for one prompt (+ optional reference images):
/// - `cap_feats`: connector output `[n1, 2560]` (`None` when `use_learnable_token_condition = false`)
/// - `cap_feats_2`: direct-VLM output `[n2, 3840]` (`None` when `use_vlm_directvlm_condition = false`)
#[derive(Clone)]
pub struct ConditionEmbeds {
    pub cap_feats: Option<(Vec<f32>, usize)>,
    pub cap_feats_2: Option<(Vec<f32>, usize)>,
}

#[derive(Clone, Debug)]
struct MllmConfig {
    hidden: usize,
    dense_ff: usize,
    moe_ff: usize,
    layers: usize,
    first_k_dense: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    vocab_size: usize,
    rms_eps: f32,
    rope_theta: f64,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    num_shared_experts: usize,
    routed_scaling_factor: f32,
    multi_router: bool,
    spatial_merge_size: usize,
    image_patch_token: u32,
    image_start_token: u32,
    image_end_token: u32,
    eos_token_id: u32,
}

impl MllmConfig {
    fn load(mllm_dir: &Path) -> Result<Self> {
        let cfg = Json::parse(&std::fs::read(mllm_dir.join("config.json"))?).map_err(candle_core::Error::wrap)?;
        let lc = cfg.get("llm_config").ok_or_else(|| err("mllm/config.json missing llm_config"))?;
        let get_u = |k: &str, d: usize| -> usize {
            lc.get(k).and_then(Json::as_i64).filter(|&v| v >= 0).map_or(d, |v| v as usize)
        };
        let get_f = |k: &str, d: f64| -> f64 {
            lc.get(k).and_then(Json::as_f64).filter(|v| v.is_finite()).unwrap_or(d)
        };
        let hidden = get_u("hidden_size", 2048);
        let heads = get_u("num_attention_heads", 16);
        let kv_heads = get_u("num_key_value_heads", 4);
        if hidden == 0 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(err(format!("invalid MLLM head geometry: hidden={hidden}, heads={heads}, kv_heads={kv_heads}")));
        }
        let head_dim = get_u("head_dim", hidden / heads);
        if head_dim == 0 {
            return Err(err("MLLM head_dim must be > 0"));
        }
        let partial = get_f("partial_rotary_factor", 0.5);
        let rot_dim = ((head_dim as f64) * partial).round() as usize;
        let expected_rot = 2 * MLLM_MROPE_SECTION.iter().sum::<usize>();
        if rot_dim == 0 || rot_dim % 2 != 0 || rot_dim > head_dim || rot_dim != expected_rot {
            return Err(err(format!("invalid rot_dim {rot_dim} for head_dim {head_dim} (expected {expected_rot})")));
        }
        let image_patch_token = get_u("image_patch_token", 157157) as u32;
        let image_start_token = get_u("image_start_token", image_patch_token as usize + 1) as u32;
        let image_end_token = get_u("image_end_token", image_patch_token as usize + 2) as u32;
        let routed_scaling_factor = get_f(
            "routed_scaling_factor",
            get_f("moe_router_topk_scaling_factor", 2.5),
        ) as f32;
        let rms_eps = get_f("rms_norm_eps", 1e-6) as f32;
        let rope_theta = get_f("rope_theta", 600_000.0);
        if !routed_scaling_factor.is_finite() || !rms_eps.is_finite() || rms_eps < 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(err("MLLM config contains invalid float parameter"));
        }
        let dense_ff = get_u("intermediate_size", 5120);
        let moe_ff = get_u("moe_intermediate_size", 512);
        let layers = get_u("num_hidden_layers", 20);
        let first_k_dense = get_u("first_k_dense_replace", 1);
        let vocab_size = get_u("vocab_size", 157184);
        let num_experts = get_u("num_experts", 256);
        let top_k = get_u("num_experts_per_tok", 8);
        let n_group = get_u("n_group", 8);
        let topk_group = get_u("topk_group", 4);
        let spatial_merge_size = get_u("spatial_merge_size", 2);
        if layers == 0 || vocab_size == 0 || spatial_merge_size == 0 || (first_k_dense > 0 && dense_ff == 0) {
            return Err(err("MLLM config dimensions must be > 0"));
        }
        if layers > first_k_dense
            && (moe_ff == 0
                || num_experts == 0
                || n_group == 0
                || num_experts % n_group != 0
                || topk_group == 0
                || topk_group > n_group
                || top_k == 0
                || top_k > topk_group * (num_experts / n_group))
        {
            return Err(err("invalid MLLM MoE routing parameters in mllm/config.json"));
        }
        let multi_router = lc.get("router_type").and_then(Json::as_str) == Some("MultiRouter");
        Ok(Self {
            hidden,
            dense_ff,
            moe_ff,
            layers,
            first_k_dense,
            heads,
            kv_heads,
            head_dim,
            rot_dim,
            vocab_size,
            rms_eps,
            rope_theta,
            num_experts,
            top_k,
            n_group,
            topk_group,
            num_shared_experts: get_u("num_shared_experts", 1),
            routed_scaling_factor,
            multi_router,
            spatial_merge_size,
            image_patch_token,
            image_start_token,
            image_end_token,
            eos_token_id: get_u("eos_token_id", 156895) as u32,
        })
    }
}

#[derive(Clone, Debug)]
struct ConnectorConfig {
    hidden: usize,
    ff: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_theta: f64,
}

impl ConnectorConfig {
    fn load(dir: &Path) -> Result<Self> {
        let j = Json::parse(&std::fs::read(dir.join("config.json"))?).map_err(candle_core::Error::wrap)?;
        let get_u = |k: &str, d: usize| -> usize {
            j.get(k).and_then(Json::as_i64).filter(|&v| v > 0).map_or(d, |v| v as usize)
        };
        let get_f = |k: &str, d: f64| -> f64 {
            j.get(k).and_then(Json::as_f64).filter(|v| v.is_finite()).unwrap_or(d)
        };
        let hidden = get_u("hidden_size", 1536);
        let heads = get_u("num_attention_heads", 12);
        let kv_heads = get_u("num_key_value_heads", 2);
        if hidden % heads != 0 || heads % kv_heads != 0 {
            return Err(err(format!("invalid connector head geometry: {hidden}/{heads}/{kv_heads}")));
        }
        let head_dim = hidden / heads;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(err(format!("connector head_dim {head_dim} must be positive and even")));
        }
        let rms_eps = get_f("rms_norm_eps", 1e-6) as f32;
        let rope_theta = get_f("rope_theta", 1_000_000.0);
        if !rms_eps.is_finite() || rms_eps < 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(err("connector config contains invalid float parameter"));
        }
        Ok(Self {
            hidden,
            ff: get_u("intermediate_size", 8960),
            layers: get_u("num_hidden_layers", 28),
            heads,
            kv_heads,
            head_dim,
            rms_eps,
            rope_theta,
        })
    }
}

fn open_shard_files(idx: &StIndex) -> Result<Vec<Arc<File>>> {
    (0..idx.shard_count())
        .map(|s| File::open(idx.shard_path(s)).map(Arc::new).map_err(candle_core::Error::wrap))
        .collect()
}

fn read_bytes(idx: &StIndex, files: &[Arc<File>], name: &str) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
    let info = idx.get(name).ok_or_else(|| err(format!("missing tensor {name}")))?;
    let mut buf = vec![0u8; info.nbytes as usize];
    read_exact_at(&files[info.shard], &mut buf, info.start).map_err(candle_core::Error::wrap)?;
    Ok((info.dtype, info.shape.clone(), buf))
}

fn read_f32(idx: &StIndex, files: &[Arc<File>], name: &str) -> Result<Vec<f32>> {
    let (dt, _, raw) = read_bytes(idx, files, name)?;
    Ok(match dt {
        Dtype::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        Dtype::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        other => return Err(err(format!("{name}: unsupported dtype {other:?}"))),
    })
}

fn round_to_bf16_f32(v: f32) -> f32 {
    f32::from_bits((half::bf16::from_f32(v).to_bits() as u32) << 16)
}

fn bf16_bytes_to_words(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|b| f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect()
}

fn f32_to_bf16_words(vals: &[f32]) -> Vec<f32> {
    vals.chunks_exact(2)
        .map(|p| {
            let lo = half::bf16::from_f32(p[0]).to_bits() as u32;
            let hi = half::bf16::from_f32(p[1]).to_bits() as u32;
            f32::from_bits(lo | (hi << 16))
        })
        .collect()
}

/// Half-precision GPU matrix: f16 when every weight fits in `[-65504, 65504]`, else exact bf16.
struct HalfMat {
    w: DeviceVec,
    bf16: bool,
    n: usize,
    k: usize,
}

impl HalfMat {
    fn from_raw(gpu: &ggml_rs_wgpu::WgpuBackend, dt: Dtype, raw: &[u8], n: usize, k: usize, name: &str) -> Result<Self> {
        let (words, is_bf16) = prepare_words(dt, raw, n, k, name)?;
        let w = gpu.vec(words.len());
        gpu.upload(&w, &words);
        Ok(Self { w, bf16: is_bf16, n, k })
    }

    fn load(idx: &StIndex, files: &[Arc<File>], gpu: &ggml_rs_wgpu::WgpuBackend, name: &str) -> Result<Self> {
        let (dt, shape, raw) = read_bytes(idx, files, name)?;
        let &[n, k] = shape.as_slice() else {
            return Err(err(format!("{name}: expected 2D matrix, got {shape:?}")));
        };
        Self::from_raw(gpu, dt, &raw, n, k, name)
    }

    fn load_pair(
        idx: &StIndex,
        files: &[Arc<File>],
        gpu: &ggml_rs_wgpu::WgpuBackend,
        a: &str,
        b: &str,
    ) -> Result<Self> {
        let (dta, sa, ra) = read_bytes(idx, files, a)?;
        let (dtb, sb, rb) = read_bytes(idx, files, b)?;
        let (&[na, ka], &[nb, kb]) = (sa.as_slice(), sb.as_slice()) else {
            return Err(err(format!("{a}/{b}: expected 2D matrices")));
        };
        if ka != kb || dta != dtb {
            return Err(err(format!("{a}/{b}: mismatched shape/dtype ({sa:?} {dta:?} vs {sb:?} {dtb:?})")));
        }
        let mut combined = Vec::with_capacity(ra.len() + rb.len());
        combined.extend_from_slice(&ra);
        combined.extend_from_slice(&rb);
        Self::from_raw(gpu, dta, &combined, na + nb, ka, a)
    }

    fn run(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        if self.bf16 {
            r.matmul_bf16_rows_f32(&self.w, self.n, self.k, x, y, rows);
        } else {
            // Match the repo's other BF16 text encoders: keep inputs in f32 so MLP outlier channels
            // beyond f16's 65,504 limit cannot overflow into NaN.
            r.matmul_f16_rows_f32(&self.w, self.n, self.k, x, y, rows);
        }
    }
}

fn upload_vec(gpu: &ggml_rs_wgpu::WgpuBackend, vals: &[f32]) -> DeviceVec {
    let v = gpu.vec(vals.len().max(1));
    gpu.upload(&v, vals);
    v
}

/// CPU-prepared raw/converted weights for one routed expert before GPU upload.
struct PrepExpert {
    expert_id: usize,
    gu_words: Vec<f32>,
    gu_bf16: bool,
    dn_words: Vec<f32>,
    dn_bf16: bool,
}

fn prepare_words(dt: Dtype, raw: &[u8], n: usize, k: usize, name: &str) -> Result<(Vec<f32>, bool)> {
    let elems = n
        .checked_mul(k)
        .filter(|&e| e > 0 && k % 2 == 0)
        .ok_or_else(|| err(format!("{name}: invalid matrix shape [{n}, {k}]")))?;
    let expected_bytes = elems
        .checked_mul(dt.size())
        .ok_or_else(|| err(format!("{name}: byte size overflow")))?;
    if raw.len() != expected_bytes {
        return Err(err(format!("{name}: byte length {} != expected {expected_bytes}", raw.len())));
    }
    match dt {
        Dtype::BF16 => {
            if let Some(w) = f16_words(raw) {
                return Ok((w, false));
            }
            // Only fall back to BF16 for finite values whose magnitude exceeds f16 range (65,504).
            let any_non_finite = raw
                .chunks_exact(2)
                .any(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7f80) == 0x7f80);
            if any_non_finite {
                return Err(err(format!("{name}: contains non-finite bf16 weight")));
            }
            Ok((bf16_bytes_to_words(raw), true))
        }
        Dtype::F32 => {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            if let Some(w) = f16_words_f32(&vals) {
                return Ok((w, false));
            }
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("{name}: contains non-finite f32 weight")));
            }
            Ok((f32_to_bf16_words(&vals), true))
        }
        Dtype::F16 => f16_words_halves(raw)
            .map(|w| (w, false))
            .ok_or_else(|| err(format!("{name}: contains non-finite f16 weight"))),
        other => Err(err(format!("{name}: unsupported dtype {other:?}"))),
    }
}

/// Read only the requested rows of `word_embeddings` (`[vocab, hidden]`) directly from the shard.
fn lookup_embeddings(
    idx: &StIndex,
    files: &[Arc<File>],
    ids: &[u32],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    let info = idx
        .get("model.model.word_embeddings.weight")
        .ok_or_else(|| err("missing model.model.word_embeddings.weight"))?;
    if info.shape != [vocab, hidden] {
        return Err(err(format!(
            "word_embeddings shape {:?} != [{vocab}, {hidden}]",
            info.shape
        )));
    }
    let elem = info.dtype.size();
    let row_bytes = hidden
        .checked_mul(elem)
        .ok_or_else(|| err("word_embeddings row size overflow"))?;
    let file = &files[info.shard];
    let mut row_buf = vec![0u8; row_bytes];
    let mut out = Vec::with_capacity(ids.len() * hidden);
    for &id in ids {
        let idx_u = id as usize;
        if idx_u >= vocab {
            return Err(err(format!("token id {id} out of range for vocab_size {vocab}")));
        }
        let rel = (idx_u as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| err("word_embeddings offset overflow"))?;
        let off = info
            .start
            .checked_add(rel)
            .ok_or_else(|| err("word_embeddings file offset overflow"))?;
        read_exact_at(file, &mut row_buf, off).map_err(candle_core::Error::wrap)?;
        match info.dtype {
            Dtype::BF16 => {
                for b in row_buf.chunks_exact(2) {
                    out.push(f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16));
                }
            }
            Dtype::F32 => {
                for b in row_buf.chunks_exact(4) {
                    out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
            }
            Dtype::F16 => {
                for b in row_buf.chunks_exact(2) {
                    out.push(half::f16::from_le_bytes([b[0], b[1]]).to_f32());
                }
            }
            other => return Err(err(format!("word_embeddings unsupported dtype {other:?}"))),
        }
    }
    Ok(out)
}

/// Tokenize one prompt into exact `BailingMM2` token IDs, building control tokens directly by ID
/// so literal `<imagePatch>` / `<|role_end|>` inside user text cannot corrupt image slot counts.
fn tokenize_prompt(
    tok: &tokenizers::Tokenizer,
    cfg: &MllmConfig,
    prompt: &str,
    ref_grids: &[[usize; 3]],
    scales: &[usize],
) -> Result<(Vec<u32>, usize, Vec<bool>, usize, usize, Vec<[usize; 3]>)> {
    let role_open = tok
        .token_to_id("<role>")
        .ok_or_else(|| err("tokenizer missing <role> token"))?;
    let role_close = tok
        .token_to_id("</role>")
        .ok_or_else(|| err("tokenizer missing </role> token"))?;
    let role_end = tok.token_to_id("<|role_end|>").unwrap_or(cfg.eos_token_id);

    let enc = |s: &str| -> Result<Vec<u32>> {
        tok.encode(s, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| err(format!("tokenizer encode failed: {e}")))
    };

    let mut ids = Vec::with_capacity(prompt.len() / 2 + 320);
    // System turn: <role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>
    ids.push(role_open);
    ids.extend_from_slice(&enc("SYSTEM")?);
    ids.push(role_close);
    ids.extend_from_slice(&enc(SYSTEM_TEXT)?);
    ids.push(role_end);

    // Human turn: <role>HUMAN</role>[<image><imagePatch>*N</image>\n]*prompt<|role_end|>
    ids.push(role_open);
    ids.extend_from_slice(&enc("HUMAN")?);
    ids.push(role_close);
    let mut all_grids: Vec<[usize; 3]> = Vec::with_capacity(ref_grids.len() + scales.len());
    let nl_ids = enc("\n")?;
    for &g in ref_grids {
        let n_tok = (g[0] * g[1] * g[2]) / (cfg.spatial_merge_size * cfg.spatial_merge_size);
        ids.push(cfg.image_start_token);
        ids.extend(std::iter::repeat_n(cfg.image_patch_token, n_tok));
        ids.push(cfg.image_end_token);
        ids.extend_from_slice(&nl_ids);
        all_grids.push(g);
    }
    // Neutralize any literal reserved control tags inside user text so prompts cannot forge turn boundaries or image slots.
    let mut safe_prompt = prompt.to_owned();
    for (tag, rep) in [
        ("<imagePatch>", " imagePatch "),
        ("<image>", " image "),
        ("</image>", " /image "),
        ("<role>", " role "),
        ("</role>", " /role "),
        ("<|role_end|>", " role_end "),
    ] {
        if safe_prompt.contains(tag) {
            safe_prompt = safe_prompt.replace(tag, rep);
        }
    }
    let space_id = enc(" ")?.first().copied().unwrap_or(0);
    let reserved = [
        role_open,
        role_close,
        role_end,
        cfg.image_patch_token,
        cfg.image_start_token,
        cfg.image_end_token,
    ];
    let mut prompt_ids = enc(&safe_prompt)?;
    for id in &mut prompt_ids {
        if reserved.contains(id) {
            *id = space_id;
        }
    }
    ids.extend_from_slice(&prompt_ids);
    ids.push(role_end);

    // Assistant open prefix: <role>ASSISTANT</role>
    ids.push(role_open);
    ids.extend_from_slice(&enc("ASSISTANT")?);
    ids.push(role_close);

    let prompt_len = ids.len();

    // Append multiscale learnable query blocks (`append_input_ids_with_multiscale_learnable_tokens`).
    let mut last_gen_start = 0usize;
    let mut last_gen_len = 0usize;
    let sm = cfg.spatial_merge_size;
    for &sc in scales {
        let cnt = sc * sc;
        ids.push(cfg.image_start_token);
        last_gen_start = ids.len();
        last_gen_len = cnt;
        ids.extend(std::iter::repeat_n(cfg.image_patch_token, cnt));
        ids.push(cfg.image_end_token);
        all_grids.push([1, sm, cnt * sm]);
    }
    let image_mask: Vec<bool> = ids.iter().map(|&id| id == cfg.image_patch_token).collect();
    Ok((ids, prompt_len, image_mask, last_gen_start, last_gen_len, all_grids))
}

struct PromptState {
    seq_len: usize,
    prompt_len: usize,
    image_mask: Vec<bool>,
    last_gen_start: usize,
    last_gen_len: usize,
    rope_table: Vec<f32>,
    /// Current hidden state `[seq_len, hidden]` on CPU between layers (or GPU during pass).
    hidden: Vec<f32>,
    /// Captured `hidden_states[layer_i][..prompt_len]` for `proj_directvlm`.
    saved: HashMap<usize, Vec<f32>>,
}

struct ConnLayer {
    in_n: DeviceVec,
    po_n: DeviceVec,
    wq: HalfMat,
    bq: DeviceVec,
    wk: HalfMat,
    bk: DeviceVec,
    wv: HalfMat,
    bv: DeviceVec,
    wo: HalfMat,
    wgu: HalfMat,
    wdn: HalfMat,
}

/// Optional GPU-resident bidirectional Qwen2 connector + `proj_in`/`proj_out` retained across
/// `oaiy-media --serve` requests when ample VRAM headroom is available (~6.2 GiB F16).
pub struct KeptConnector {
    ccfg: ConnectorConfig,
    pin_w: HalfMat,
    pin_b: DeviceVec,
    layers: Vec<ConnLayer>,
    c_norm: DeviceVec,
    pout_w: HalfMat,
    pout_b: DeviceVec,
}

impl KeptConnector {
    fn estimate_bytes(ccfg: &ConnectorConfig) -> u64 {
        let cd = ccfg.hidden as u64;
        let cq = (ccfg.heads * ccfg.head_dim) as u64;
        let ckv = (ccfg.kv_heads * ccfg.head_dim) as u64;
        let cff = ccfg.ff as u64;
        let per_layer_elems = 2 * cd * cq + 2 * cd * ckv + 3 * cd * cff;
        // F16 matrices (2 bytes/elem) plus small norms/biases and proj_in/proj_out.
        2 * per_layer_elems * (ccfg.layers as u64) + (128 << 20)
    }

    fn should_keep(gpu: &ggml_rs_wgpu::WgpuBackend, ccfg: &ConnectorConfig, reserve_bytes: u64) -> bool {
        match std::env::var("OAIY_MING_KEEP_CONNECTOR").ok().as_deref() {
            Some("0" | "false" | "off" | "no") => return false,
            Some("1" | "true" | "on" | "yes") => return true,
            _ => {}
        }
        let est = Self::estimate_bytes(ccfg);
        // Require connector + reserve (e.g. transformer if not loaded yet + scratch headroom) to fit comfortably.
        gpu.memory_budget()
            .is_some_and(|(budget, used)| budget.saturating_sub(used) >= est.saturating_add(reserve_bytes))
    }
}

/// Encode one or more prompts (with optional shared reference images) through:
/// optional `vision` -> streaming `BailingMoeV2` -> `mlp` -> bidirectional `Qwen2` connector
/// (reused from VRAM when `kept_conn` fits inside headroom, otherwise streamed layer-by-layer).
pub fn encode_prompts(
    root: &Path,
    profile: &Profile,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prompts: &[&str],
    ref_images: &[DynamicImage],
    on_layer: impl FnMut(&str, usize, usize),
) -> Result<Vec<ConditionEmbeds>> {
    encode_prompts_kept(root, profile, gpu, prompts, ref_images, None, 0, on_layer)
}

/// Like [`encode_prompts`], optionally retaining the bidirectional `Qwen2` connector in VRAM when
/// `gpu.memory_budget()` leaves at least `conn_reserve_bytes` free afterward.
#[allow(clippy::too_many_arguments)]
pub fn encode_prompts_kept(
    root: &Path,
    profile: &Profile,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prompts: &[&str],
    ref_images: &[DynamicImage],
    mut kept_conn: Option<&mut Option<KeptConnector>>,
    conn_reserve_bytes: u64,
    mut on_layer: impl FnMut(&str, usize, usize),
) -> Result<Vec<ConditionEmbeds>> {
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    // Keep MoE expert activation buffers bounded for large multi-prompt batches.
    const MAX_PROMPTS_PER_PASS: usize = 16;
    if prompts.len() > MAX_PROMPTS_PER_PASS {
        let mut all = Vec::with_capacity(prompts.len());
        for chunk in prompts.chunks(MAX_PROMPTS_PER_PASS) {
            all.extend(encode_prompts_batch(
                root,
                profile,
                gpu,
                chunk,
                ref_images,
                kept_conn.as_deref_mut(),
                conn_reserve_bytes,
                &mut on_layer,
            )?);
        }
        return Ok(all);
    }
    encode_prompts_batch(root, profile, gpu, prompts, ref_images, kept_conn, conn_reserve_bytes, &mut on_layer)
}

#[allow(clippy::too_many_arguments)]
fn encode_prompts_batch(
    root: &Path,
    profile: &Profile,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prompts: &[&str],
    ref_images: &[DynamicImage],
    mut kept_conn: Option<&mut Option<KeptConnector>>,
    conn_reserve_bytes: u64,
    on_layer: &mut dyn FnMut(&str, usize, usize),
) -> Result<Vec<ConditionEmbeds>> {
    let mllm_dir = root.join("mllm");
    let cfg = MllmConfig::load(&mllm_dir)?;
    let wanted_layers: Vec<usize> = if profile.use_vlm_directvlm_condition {
        let ls = if profile.selected_hidden_states_layers.is_empty() {
            vec![cfg.layers]
        } else {
            profile.selected_hidden_states_layers.clone()
        };
        if let Some(&bad) = ls.iter().find(|&&l| l > cfg.layers) {
            return Err(err(format!(
                "selected_hidden_states_layers index {bad} exceeds mllm num_hidden_layers {}",
                cfg.layers
            )));
        }
        ls
    } else {
        Vec::new()
    };
    let tok = tokenizers::Tokenizer::from_file(mllm_dir.join("tokenizer.json"))
        .map_err(|e| err(format!("failed to load mllm/tokenizer.json: {e}")))?;

    let mllm_idx = StIndex::open(&mllm_dir).map_err(candle_core::Error::wrap)?;
    let mllm_files = open_shard_files(&mllm_idx)?;
    let mlp_idx = StIndex::open_file(&root.join("mlp/model.safetensors")).map_err(candle_core::Error::wrap)?;
    let mlp_files = open_shard_files(&mlp_idx)?;

    // 1. Optional Qwen2.5-VL vision encoding for reference images.
    let (ref_embeds, ref_grids) = if ref_images.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        super::vision::encode_reference_images(&mllm_dir, &mllm_idx, &mllm_files, gpu, ref_images)?
    };

    // Load learnable query tokens only when the learnable-token conditioning branch is active.
    let active_scales: &[usize] = if profile.use_learnable_token_condition {
        &profile.img_gen_scales
    } else {
        &[]
    };
    let mut query_tokens = Vec::new();
    for &sc in active_scales {
        let key = format!("query_tokens_dict.{sc}x{sc}");
        let vals = read_f32(&mlp_idx, &mlp_files, &key)?;
        if vals.len() != sc * sc * cfg.hidden {
            return Err(err(format!("{key} has {} values, expected {}", vals.len(), sc * sc * cfg.hidden)));
        }
        query_tokens.extend(vals.into_iter().map(round_to_bf16_f32));
    }
    let total_query_tokens: usize = active_scales.iter().map(|&s| s * s).sum();

    // Prepare per-prompt embeddings and signed 3D video_rope tables.
    let mut states: Vec<PromptState> = Vec::with_capacity(prompts.len());
    for &prompt in prompts {
        let (ids, prompt_len, image_mask, last_gen_start, last_gen_len, all_grids) =
            tokenize_prompt(&tok, &cfg, prompt, &ref_grids, active_scales)?;
        let pos = video_rope_positions(
            &ids,
            &all_grids,
            cfg.image_patch_token,
            cfg.image_start_token,
            cfg.spatial_merge_size,
            MLLM_ROPE_SCALE,
        )
        .map_err(err)?;
        let rope_table = video_rope_table(&pos, cfg.rot_dim, cfg.rope_theta, MLLM_MROPE_SECTION);
        let mut hidden = lookup_embeddings(&mllm_idx, &mllm_files, &ids, cfg.vocab_size, cfg.hidden)?;

        // Scatter input image embeddings and learnable query embeddings into `image_patch_token` slots.
        let mut ref_cursor = 0usize;
        let mut qry_cursor = 0usize;
        let ref_count = ref_embeds.len() / cfg.hidden;
        for (ti, &is_img) in image_mask.iter().enumerate() {
            if !is_img {
                continue;
            }
            let dst = &mut hidden[ti * cfg.hidden..(ti + 1) * cfg.hidden];
            if ti < prompt_len {
                if ref_cursor >= ref_count {
                    return Err(err("reference image token count overflow"));
                }
                dst.copy_from_slice(&ref_embeds[ref_cursor * cfg.hidden..(ref_cursor + 1) * cfg.hidden]);
                ref_cursor += 1;
            } else {
                if qry_cursor >= total_query_tokens {
                    return Err(err("learnable query token count overflow"));
                }
                dst.copy_from_slice(&query_tokens[qry_cursor * cfg.hidden..(qry_cursor + 1) * cfg.hidden]);
                qry_cursor += 1;
            }
        }
        if ref_cursor != ref_count || qry_cursor != total_query_tokens {
            return Err(err(format!(
                "image embed scatter mismatch: ref {ref_cursor}/{ref_count}, query {qry_cursor}/{total_query_tokens}"
            )));
        }
        let seq_len = ids.len();
        states.push(PromptState {
            seq_len,
            prompt_len,
            image_mask,
            last_gen_start,
            last_gen_len,
            rope_table,
            hidden,
            saved: HashMap::new(),
        });
    }
    drop((ref_embeds, query_tokens));

    // 2. Stream BailingMoeV2 20 layers one at a time across all prompts.
    let d = cfg.hidden;
    let hd = cfg.head_dim;
    let nq = cfg.heads;
    let nkv = cfg.kv_heads;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let max_seq = states.iter().map(|s| s.seq_len).max().unwrap_or(1);
    let qkv_dim = q_dim + 2 * kv_dim;

    for layer_idx in 0..cfg.layers {
        if wanted_layers.contains(&layer_idx) {
            for st in &mut states {
                st.saved.insert(layer_idx, st.hidden[..st.prompt_len * d].to_vec());
            }
        }
        let p = format!("model.model.layers.{layer_idx}");
        let in_norm = upload_vec(gpu, &read_f32(&mllm_idx, &mllm_files, &format!("{p}.input_layernorm.weight"))?);
        let post_norm = upload_vec(gpu, &read_f32(&mllm_idx, &mllm_files, &format!("{p}.post_attention_layernorm.weight"))?);
        let w_qkv = HalfMat::load(&mllm_idx, &mllm_files, gpu, &format!("{p}.attention.query_key_value.weight"))?;
        let w_o = HalfMat::load(&mllm_idx, &mllm_files, gpu, &format!("{p}.attention.dense.weight"))?;
        let q_norm = upload_vec(gpu, &read_f32(&mllm_idx, &mllm_files, &format!("{p}.attention.q_norm.weight"))?);
        let k_norm = upload_vec(gpu, &read_f32(&mllm_idx, &mllm_files, &format!("{p}.attention.k_norm.weight"))?);

        // Run attention + post_attention_layernorm for every prompt.
        let mut post_normed: Vec<Vec<f32>> = Vec::with_capacity(states.len());
        {
            let x_buf = gpu.vec(max_seq * d);
            let n_buf = gpu.vec(max_seq * d);
            let qkv_buf = gpu.vec(max_seq * qkv_dim);
            let q_buf = gpu.vec(max_seq * q_dim);
            let k_buf = gpu.vec(max_seq * kv_dim);
            let v_buf = gpu.vec(max_seq * kv_dim);
            let qq_buf = gpu.vec(max_seq * q_dim);
            let kk_buf = gpu.vec(max_seq * kv_dim);
            let kv_buf = gpu.vec(max_seq * 2 * kv_dim);
            let att_buf = gpu.vec(gpu.attention_rows_out_len(max_seq, nq, hd, max_seq));
            let o_buf = gpu.vec(max_seq * d);
            let rope_buf = gpu.vec(max_seq * cfg.rot_dim);

            for st in &mut states {
                let s = st.seq_len;
                gpu.upload(&x_buf, &st.hidden);
                gpu.upload(&rope_buf, &st.rope_table);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                let xv = first(&x_buf, s * d);
                let nv = first(&n_buf, s * d);
                let qkvv = first(&qkv_buf, s * qkv_dim);
                let qv = first(&q_buf, s * q_dim);
                let kv_k = first(&k_buf, s * kv_dim);
                let kv_v = first(&v_buf, s * kv_dim);
                let qqv = first(&qq_buf, s * q_dim);
                let kkv = first(&kk_buf, s * kv_dim);
                let ov = first(&o_buf, s * d);
                r.rmsnorm_rows(&xv, &in_norm, &nv, s, cfg.rms_eps);
                w_qkv.run(r, &nv, &qkvv, s);
                r.copy_cols(&qkvv, &qv, s, q_dim, qkv_dim, 0);
                r.copy_cols(&qkvv, &kv_k, s, kv_dim, qkv_dim, q_dim);
                r.copy_cols(&qkvv, &kv_v, s, kv_dim, qkv_dim, q_dim + kv_dim);
                r.rmsnorm_rows(&qv, &q_norm, &qqv, s * nq, cfg.rms_eps);
                r.rmsnorm_rows(&kv_k, &k_norm, &kkv, s * nkv, cfg.rms_eps);
                r.rope_partial_rows(&qqv, s, nq, hd, cfg.rot_dim, &rope_buf);
                r.rope_partial_rows(&kkv, s, nkv, hd, cfg.rot_dim, &rope_buf);
                r.store_rows(&kkv, &kv_buf, s, kv_dim, 0, 2 * kv_dim, 0);
                r.store_rows(&kv_v, &kv_buf, s, kv_dim, 0, 2 * kv_dim, kv_dim);
                r.attention_rows(&qqv, &kv_buf, &att_buf, s, nq, nkv, hd, 0, None, attn_scale);
                w_o.run(r, &first(&att_buf, s * q_dim), &ov, s);
                r.add(&xv, &ov);
                r.rmsnorm_rows(&xv, &post_norm, &nv, s, cfg.rms_eps);
                r.read(&xv);
                r.read(&nv);
                let mut res = rec.finish();
                let pn = res.pop().ok_or_else(|| err("missing post_norm readback"))?;
                let hx = res.pop().ok_or_else(|| err("missing attn residual readback"))?;
                st.hidden = hx;
                post_normed.push(pn);
            }
        }
        drop((in_norm, post_norm, w_qkv, w_o, q_norm, k_norm));

        if layer_idx < cfg.first_k_dense {
            let ff = cfg.dense_ff;
            let w_gu = HalfMat::load_pair(
                &mllm_idx,
                &mllm_files,
                gpu,
                &format!("{p}.mlp.gate_proj.weight"),
                &format!("{p}.mlp.up_proj.weight"),
            )?;
            let w_dn = HalfMat::load(&mllm_idx, &mllm_files, gpu, &format!("{p}.mlp.down_proj.weight"))?;
            let in_b = gpu.vec(max_seq * d);
            let fu_b = gpu.vec(max_seq * 2 * ff);
            let ac_b = gpu.vec(max_seq * ff);
            let out_b = gpu.vec(max_seq * d);
            for (st, pn) in states.iter_mut().zip(&post_normed) {
                let s = st.seq_len;
                gpu.upload(&in_b, pn);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                let fu = first(&fu_b, s * 2 * ff);
                let ac = first(&ac_b, s * ff);
                let ob = first(&out_b, s * d);
                w_gu.run(r, &first(&in_b, s * d), &fu, s);
                r.silu_mul_split_rows(&fu, &ac, s);
                w_dn.run(r, &ac, &ob, s);
                r.read(&ob);
                let y = rec.finish().pop().ok_or_else(|| err("missing dense MLP readback"))?;
                for (h, &v) in st.hidden.iter_mut().zip(&y) {
                    *h += v;
                }
            }
        } else {
            // Flatten all prompts' post-normed tokens so each active routed expert is read ONCE from disk.
            let total_tokens: usize = states.iter().map(|s| s.seq_len).sum();
            let mut flat_x = Vec::with_capacity(total_tokens * d);
            let mut flat_img = Vec::with_capacity(total_tokens);
            for (st, pn) in states.iter().zip(&post_normed) {
                flat_x.extend_from_slice(pn);
                flat_img.extend_from_slice(&st.image_mask);
            }
            let mut flat_out = vec![0f32; total_tokens * d];

            // Ungated shared expert(s) on GPU.
            if cfg.num_shared_experts > 0 {
                let sff = cfg.moe_ff * cfg.num_shared_experts;
                let sh_gu = HalfMat::load_pair(
                    &mllm_idx,
                    &mllm_files,
                    gpu,
                    &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                    &format!("{p}.mlp.shared_experts.up_proj.weight"),
                )?;
                let sh_dn = HalfMat::load(
                    &mllm_idx,
                    &mllm_files,
                    gpu,
                    &format!("{p}.mlp.shared_experts.down_proj.weight"),
                )?;
                let xb = upload_vec(gpu, &flat_x);
                let fu = gpu.vec(total_tokens * 2 * sff);
                let ac = gpu.vec(total_tokens * sff);
                let ob = gpu.vec(total_tokens * d);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                sh_gu.run(r, &xb, &fu, total_tokens);
                r.silu_mul_split_rows(&fu, &ac, total_tokens);
                sh_dn.run(r, &ac, &ob, total_tokens);
                r.read(&ob);
                let sy = rec.finish().pop().ok_or_else(|| err("missing shared expert readback"))?;
                for (o, &v) in flat_out.iter_mut().zip(&sy) {
                    *o += v;
                }
            }

            // Router logits in exact f32 (`gate` for text tokens, `image_gate` for image & learnable query tokens).
            let gate_w = read_f32(&mllm_idx, &mllm_files, &format!("{p}.mlp.gate.weight"))?;
            let gate_b = read_f32(&mllm_idx, &mllm_files, &format!("{p}.mlp.gate.expert_bias"))?;
            let (img_w, img_b) = if cfg.multi_router {
                (
                    Some(read_f32(&mllm_idx, &mllm_files, &format!("{p}.mlp.image_gate.weight"))?),
                    Some(read_f32(&mllm_idx, &mllm_files, &format!("{p}.mlp.image_gate.expert_bias"))?),
                )
            } else {
                (None, None)
            };
            let ne = cfg.num_experts;
            if gate_w.len() != ne * d || gate_b.len() != ne {
                return Err(err(format!(
                    "{p}.mlp.gate shape mismatch: w={}, b={} (expected {}, {ne})",
                    gate_w.len(),
                    gate_b.len(),
                    ne * d
                )));
            }
            if let (Some(iw), Some(ib)) = (&img_w, &img_b) {
                if iw.len() != ne * d || ib.len() != ne {
                    return Err(err(format!(
                        "{p}.mlp.image_gate shape mismatch: w={}, b={} (expected {}, {ne})",
                        iw.len(),
                        ib.len(),
                        ne * d
                    )));
                }
            }
            let mut routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); total_tokens];
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
            let per_t = total_tokens.div_ceil(threads).max(1);
            std::thread::scope(|sc| {
                let gw = &gate_w;
                let gb = &gate_b;
                let iw = img_w.as_deref();
                let ib = img_b.as_deref();
                let fx = &flat_x;
                let fi = &flat_img;
                for (ci, rchunk) in routes.chunks_mut(per_t).enumerate() {
                    let t0 = ci * per_t;
                    sc.spawn(move || {
                        let mut logits = vec![0f32; ne];
                        for (off, slot) in rchunk.iter_mut().enumerate() {
                            let ti = t0 + off;
                            let xrow = &fx[ti * d..(ti + 1) * d];
                            let (w, b): (&[f32], &[f32]) = if fi[ti] {
                                (iw.unwrap_or(gw.as_slice()), ib.unwrap_or(gb.as_slice()))
                            } else {
                                (gw.as_slice(), gb.as_slice())
                            };
                            for e in 0..ne {
                                let wrow = &w[e * d..(e + 1) * d];
                                let mut acc = 0.0f32;
                                for (&xv, &wv) in xrow.iter().zip(wrow) {
                                    acc += xv * wv;
                                }
                                logits[e] = acc;
                            }
                            *slot = group_limited_topk(
                                &logits,
                                b,
                                cfg.n_group,
                                cfg.topk_group,
                                cfg.top_k,
                                cfg.routed_scaling_factor,
                            );
                        }
                    });
                }
            });

            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
            for (ti, picked) in routes.into_iter().enumerate() {
                for (e, wt) in picked {
                    by_expert[e].push((ti, wt));
                }
            }
            // Sort active experts by (shard, file offset) for fast sequential NVMe reads.
            let mut active: Vec<(usize, usize, u64)> = (0..ne)
                .filter(|&e| !by_expert[e].is_empty())
                .map(|e| {
                    let k = format!("{p}.mlp.experts.{e}.gate_proj.weight");
                    let info = mllm_idx.get(&k);
                    (e, info.map_or(0, |i| i.shard), info.map_or(0, |i| i.start))
                })
                .collect();
            active.sort_by_key(|&(_, sh, off)| (sh, off));

            let eff = cfg.moe_ff;
            for batch in active.chunks(EXPERT_BATCH) {
                // Parallel disk read + BF16->F16 conversion across CPU cores.
                let mut prepped: Vec<Option<Result<PrepExpert>>> = (0..batch.len()).map(|_| None).collect();
                let io_threads = threads.min(8).min(batch.len().max(1));
                let chunk_sz = batch.len().div_ceil(io_threads).max(1);
                std::thread::scope(|sc| {
                    let idx_ref = &mllm_idx;
                    let files_ref = &mllm_files;
                    let p_ref = &p;
                    for (bi, (b_sl, out_sl)) in batch.chunks(chunk_sz).zip(prepped.chunks_mut(chunk_sz)).enumerate() {
                        let _ = bi;
                        sc.spawn(move || {
                            for (&(e, _, _), slot) in b_sl.iter().zip(out_sl.iter_mut()) {
                                let res = (|| -> Result<PrepExpert> {
                                    let gk = format!("{p_ref}.mlp.experts.{e}.gate_proj.weight");
                                    let uk = format!("{p_ref}.mlp.experts.{e}.up_proj.weight");
                                    let dk = format!("{p_ref}.mlp.experts.{e}.down_proj.weight");
                                    let (dg, sg, rg) = read_bytes(idx_ref, files_ref, &gk)?;
                                    let (du, su, ru) = read_bytes(idx_ref, files_ref, &uk)?;
                                    let (dd, sd, rd) = read_bytes(idx_ref, files_ref, &dk)?;
                                    if dg != du || sg != [eff, d] || su != [eff, d] || sd != [d, eff] {
                                        return Err(err(format!(
                                            "expert {e} invalid shape/dtype: gate={sg:?}/{dg:?}, up={su:?}/{du:?}, down={sd:?}/{dd:?}"
                                        )));
                                    }
                                    let mut rgu = Vec::with_capacity(rg.len() + ru.len());
                                    rgu.extend_from_slice(&rg);
                                    rgu.extend_from_slice(&ru);
                                    let (gu_words, gu_bf16) = prepare_words(dg, &rgu, 2 * eff, d, &gk)?;
                                    let (dn_words, dn_bf16) = prepare_words(dd, &rd, d, eff, &dk)?;
                                    Ok(PrepExpert { expert_id: e, gu_words, gu_bf16, dn_words, dn_bf16 })
                                })();
                                *slot = Some(res);
                            }
                        });
                    }
                });
                let experts: Vec<PrepExpert> = prepped
                    .into_iter()
                    .map(|o| o.unwrap_or_else(|| Err(err("missing prepared expert slot"))))
                    .collect::<Result<Vec<_>>>()?;

                // Execute all experts in this batch on WebGPU in a single command submission.
                let max_rows = experts.iter().map(|pe| by_expert[pe.expert_id].len()).max().unwrap_or(1);
                let total_pairs: usize = experts.iter().map(|pe| by_expert[pe.expert_id].len()).sum();
                let mut gathered = Vec::with_capacity(total_pairs * d);
                for pe in &experts {
                    for &(ti, _) in &by_expert[pe.expert_id] {
                        gathered.extend_from_slice(&flat_x[ti * d..(ti + 1) * d]);
                    }
                }
                let in_all = upload_vec(gpu, &gathered);
                let out_all = gpu.vec(total_pairs * d);
                let x_e = gpu.vec(max_rows * d);
                let fu_e = gpu.vec(max_rows * 2 * eff);
                let ac_e = gpu.vec(max_rows * eff);
                let y_e = gpu.vec(max_rows * d);

                let gpu_mats: Vec<(HalfMat, HalfMat)> = experts
                    .iter()
                    .map(|pe| {
                        let gu_v = gpu.vec(pe.gu_words.len());
                        gpu.upload(&gu_v, &pe.gu_words);
                        let dn_v = gpu.vec(pe.dn_words.len());
                        gpu.upload(&dn_v, &pe.dn_words);
                        (
                            HalfMat { w: gu_v, bf16: pe.gu_bf16, n: 2 * eff, k: d },
                            HalfMat { w: dn_v, bf16: pe.dn_bf16, n: d, k: eff },
                        )
                    })
                    .collect();

                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                let mut cursor = 0usize;
                for (pe, (m_gu, m_dn)) in experts.iter().zip(&gpu_mats) {
                    let cnt = by_expert[pe.expert_id].len();
                    r.copy(&in_all, cursor * d, &x_e, 0, cnt * d);
                    let fu = first(&fu_e, cnt * 2 * eff);
                    let ac = first(&ac_e, cnt * eff);
                    let y = first(&y_e, cnt * d);
                    m_gu.run(r, &first(&x_e, cnt * d), &fu, cnt);
                    r.silu_mul_split_rows(&fu, &ac, cnt);
                    m_dn.run(r, &ac, &y, cnt);
                    r.copy(&y, 0, &out_all, cursor * d, cnt * d);
                    cursor += cnt;
                }
                r.read(&out_all);
                let batch_out = rec.finish().pop().ok_or_else(|| err("missing MoE batch readback"))?;
                drop((gpu_mats, in_all, out_all, x_e, fu_e, ac_e, y_e));

                let mut off = 0usize;
                for pe in &experts {
                    for &(ti, wt) in &by_expert[pe.expert_id] {
                        let src = &batch_out[off * d..(off + 1) * d];
                        let dst = &mut flat_out[ti * d..(ti + 1) * d];
                        for (o, &v) in dst.iter_mut().zip(src) {
                            *o += wt * v;
                        }
                        off += 1;
                    }
                }
            }

            // Scatter back residual updates to each prompt.
            let mut off = 0usize;
            for st in &mut states {
                let n = st.seq_len * d;
                for (h, &v) in st.hidden.iter_mut().zip(&flat_out[off..off + n]) {
                    *h += v;
                }
                off += n;
            }
        }
        gpu.release_cached();
        on_layer("mllm", layer_idx + 1, cfg.layers);
    }

    // Final MLLM RMSNorm (`hidden_states[-1]`, index `cfg.layers == 20`), variance in f64 to avoid overflow.
    let final_norm = read_f32(&mllm_idx, &mllm_files, "model.model.norm.weight")?;
    if final_norm.len() != d {
        return Err(err(format!("model.model.norm.weight length {} != {d}", final_norm.len())));
    }
    for st in &mut states {
        for row in st.hidden.chunks_exact_mut(d) {
            let var = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
            let inv = (1.0 / (var + cfg.rms_eps as f64).sqrt()) as f32;
            for (v, &w) in row.iter_mut().zip(&final_norm) {
                *v = round_to_bf16_f32(*v * inv) * w;
            }
        }
        if wanted_layers.contains(&cfg.layers) {
            st.saved.insert(cfg.layers, st.hidden[..st.prompt_len * d].to_vec());
        }
    }
    drop((mllm_idx, mllm_files));

    // 3. Direct-VLM conditioning (`proj_directvlm`: RMSNorm(6144, 1e-5) -> Linear(6144, 3840, bias)).
    let mut direct_out: Vec<Option<(Vec<f32>, usize)>> = vec![None; states.len()];
    if profile.use_vlm_directvlm_condition {
        let p_norm = upload_vec(gpu, &read_f32(&mlp_idx, &mlp_files, "proj_directvlm.0.weight")?);
        let p_w = HalfMat::load(&mlp_idx, &mlp_files, gpu, "proj_directvlm.1.weight")?;
        let p_b = upload_vec(gpu, &read_f32(&mlp_idx, &mlp_files, "proj_directvlm.1.bias")?);
        let in_dim = d * wanted_layers.len();
        if p_w.k != in_dim || p_w.n != profile.diffusion_inner_dim {
            return Err(err(format!(
                "proj_directvlm shape [{}, {}] != [{}, {in_dim}]",
                p_w.n, p_w.k, profile.diffusion_inner_dim
            )));
        }
        for (i, st) in states.iter().enumerate() {
            let pl = st.prompt_len;
            let mut cat = Vec::with_capacity(pl * in_dim);
            for t in 0..pl {
                for &li in &wanted_layers {
                    let h = st.saved.get(&li).ok_or_else(|| err(format!("missing hidden state layer {li}")))?;
                    cat.extend_from_slice(&h[t * d..(t + 1) * d]);
                }
            }
            let xb = upload_vec(gpu, &cat);
            let nb = gpu.vec(pl * in_dim);
            let ob = gpu.vec(pl * p_w.n);
            let mut rec = gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            r.rmsnorm_rows(&xb, &p_norm, &nb, pl, DIRECTVLM_NORM_EPS);
            p_w.run(r, &nb, &ob, pl);
            r.add_bias_rows(&ob, &p_b, pl, p_w.n);
            r.read(&ob);
            let y = rec.finish().pop().ok_or_else(|| err("missing proj_directvlm readback"))?;
            direct_out[i] = Some((y, pl));
        }
        gpu.release_cached();
    }

    // 4. Learnable query token conditioning: `proj_in` -> 28-layer bidirectional Qwen2 `connector` -> `proj_out`.
    let mut scale_out: Vec<Option<(Vec<f32>, usize)>> = vec![None; states.len()];
    if profile.use_learnable_token_condition {
        let qlen = states[0].last_gen_len;
        let run_conn_layer = |layer: &ConnLayer,
                              ccfg: &ConnectorConfig,
                              conn_states: &mut [Vec<f32>],
                              x_b: &DeviceVec,
                              n_b: &DeviceVec,
                              q_b: &DeviceVec,
                              k_b: &DeviceVec,
                              v_b: &DeviceVec,
                              kv_b: &DeviceVec,
                              att_b: &DeviceVec,
                              o_b: &DeviceVec,
                              fu_b: &DeviceVec,
                              ac_b: &DeviceVec,
                              crope_dev: &DeviceVec|
         -> Result<()> {
            let chd = ccfg.head_dim;
            let cq_dim = ccfg.heads * chd;
            let ckv_dim = ccfg.kv_heads * chd;
            let cscale = 1.0 / (chd as f32).sqrt();
            for cs in conn_states {
                gpu.upload(x_b, cs);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                r.rmsnorm_rows(x_b, &layer.in_n, n_b, qlen, ccfg.rms_eps);
                layer.wq.run(r, n_b, q_b, qlen);
                r.add_bias_rows(q_b, &layer.bq, qlen, cq_dim);
                layer.wk.run(r, n_b, k_b, qlen);
                r.add_bias_rows(k_b, &layer.bk, qlen, ckv_dim);
                layer.wv.run(r, n_b, v_b, qlen);
                r.add_bias_rows(v_b, &layer.bv, qlen, ckv_dim);
                r.rope_rows(q_b, qlen, ccfg.heads, chd, crope_dev, true);
                r.rope_rows(k_b, qlen, ccfg.kv_heads, chd, crope_dev, true);
                r.store_rows(k_b, kv_b, qlen, ckv_dim, 0, 2 * ckv_dim, 0);
                r.store_rows(v_b, kv_b, qlen, ckv_dim, 0, 2 * ckv_dim, ckv_dim);
                // Bidirectional (non-causal) GQA matching `layer.self_attn.is_causal = False`.
                r.attention_rows_full(q_b, kv_b, att_b, qlen, ccfg.heads, ccfg.kv_heads, chd, qlen, cscale);
                layer.wo.run(r, &first(att_b, qlen * cq_dim), o_b, qlen);
                r.add(x_b, o_b);

                r.rmsnorm_rows(x_b, &layer.po_n, n_b, qlen, ccfg.rms_eps);
                layer.wgu.run(r, n_b, fu_b, qlen);
                r.silu_mul_split_rows(fu_b, ac_b, qlen);
                layer.wdn.run(r, ac_b, o_b, qlen);
                r.add(x_b, o_b);
                r.read(x_b);
                *cs = rec.finish().pop().ok_or_else(|| err("missing connector layer readback"))?;
            }
            Ok(())
        };

        let make_crope = |ccfg: &ConnectorConfig| -> DeviceVec {
            let chd = ccfg.head_dim;
            let mut crope = Vec::with_capacity(qlen * chd);
            for p in 0..qlen {
                for k in 0..chd / 2 {
                    let a = (p as f64 / ccfg.rope_theta.powf((2 * k) as f64 / chd as f64)) as f32;
                    crope.push(a.sin());
                    crope.push(a.cos());
                }
            }
            upload_vec(gpu, &crope)
        };

        let finish_out = |conn_states: Vec<Vec<f32>>, ccfg: &ConnectorConfig, c_norm: &DeviceVec, pout_w: &HalfMat, pout_b: &DeviceVec| -> Result<Vec<Option<(Vec<f32>, usize)>>> {
            let cd = ccfg.hidden;
            let mut out = vec![None; conn_states.len()];
            for (i, cs) in conn_states.into_iter().enumerate() {
                let xb = upload_vec(gpu, &cs);
                let nb = gpu.vec(qlen * cd);
                let ob = gpu.vec(qlen * pout_w.n);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                r.rmsnorm_rows(&xb, c_norm, &nb, qlen, ccfg.rms_eps);
                pout_w.run(r, &nb, &ob, qlen);
                r.add_bias_rows(&ob, pout_b, qlen, pout_w.n);
                r.read(&ob);
                let mut y = rec.finish().pop().ok_or_else(|| err("missing proj_out readback"))?;
                if profile.connector_norm {
                    for row in y.chunks_exact_mut(pout_w.n) {
                        let l2 = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-12);
                        let inv = (1.0 / l2) as f32;
                        for v in row {
                            *v *= inv;
                        }
                    }
                }
                out[i] = Some((y, qlen));
            }
            Ok(out)
        };

        if let Some(kc) = kept_conn.as_deref().and_then(Option::as_ref) {
            let cd = kc.ccfg.hidden;
            let mut conn_states: Vec<Vec<f32>> = Vec::with_capacity(states.len());
            for st in &states {
                let slice = &st.hidden[st.last_gen_start * d..(st.last_gen_start + st.last_gen_len) * d];
                let xb = upload_vec(gpu, slice);
                let ob = gpu.vec(st.last_gen_len * cd);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                kc.pin_w.run(r, &xb, &ob, st.last_gen_len);
                r.add_bias_rows(&ob, &kc.pin_b, st.last_gen_len, cd);
                r.read(&ob);
                conn_states.push(rec.finish().pop().ok_or_else(|| err("missing proj_in readback"))?);
            }
            let chd = kc.ccfg.head_dim;
            let cq_dim = kc.ccfg.heads * chd;
            let ckv_dim = kc.ccfg.kv_heads * chd;
            let cff = kc.ccfg.ff;
            let crope_dev = make_crope(&kc.ccfg);
            let x_b = gpu.vec(qlen * cd);
            let n_b = gpu.vec(qlen * cd);
            let q_b = gpu.vec(qlen * cq_dim);
            let k_b = gpu.vec(qlen * ckv_dim);
            let v_b = gpu.vec(qlen * ckv_dim);
            let kv_b = gpu.vec(qlen * 2 * ckv_dim);
            let att_b = gpu.vec(gpu.attention_rows_full_out_len(qlen, kc.ccfg.heads, chd, qlen));
            let o_b = gpu.vec(qlen * cd);
            let fu_b = gpu.vec(qlen * 2 * cff);
            let ac_b = gpu.vec(qlen * cff);
            for (li, layer) in kc.layers.iter().enumerate() {
                run_conn_layer(layer, &kc.ccfg, &mut conn_states, &x_b, &n_b, &q_b, &k_b, &v_b, &kv_b, &att_b, &o_b, &fu_b, &ac_b, &crope_dev)?;
                on_layer("connector", li + 1, kc.ccfg.layers);
            }
            drop((crope_dev, x_b, n_b, q_b, k_b, v_b, kv_b, att_b, o_b, fu_b, ac_b));
            scale_out = finish_out(conn_states, &kc.ccfg, &kc.c_norm, &kc.pout_w, &kc.pout_b)?;
            gpu.release_cached();
        } else {
            let conn_dir = root.join("connector");
            let ccfg = ConnectorConfig::load(&conn_dir)?;
            let keep_this = kept_conn.is_some() && KeptConnector::should_keep(gpu, &ccfg, conn_reserve_bytes);
            let conn_idx = StIndex::open(&conn_dir).map_err(candle_core::Error::wrap)?;
            let conn_files = open_shard_files(&conn_idx)?;

            let pin_w = HalfMat::load(&mlp_idx, &mlp_files, gpu, "proj_in.weight")?;
            let pin_b = upload_vec(gpu, &read_f32(&mlp_idx, &mlp_files, "proj_in.bias")?);
            let cd = ccfg.hidden;

            let mut conn_states: Vec<Vec<f32>> = Vec::with_capacity(states.len());
            for st in &states {
                let slice = &st.hidden[st.last_gen_start * d..(st.last_gen_start + st.last_gen_len) * d];
                let xb = upload_vec(gpu, slice);
                let ob = gpu.vec(st.last_gen_len * cd);
                let mut rec = gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                pin_w.run(r, &xb, &ob, st.last_gen_len);
                r.add_bias_rows(&ob, &pin_b, st.last_gen_len, cd);
                r.read(&ob);
                conn_states.push(rec.finish().pop().ok_or_else(|| err("missing proj_in readback"))?);
            }
            let pin_kept = keep_this.then_some((pin_w, pin_b));

            let chd = ccfg.head_dim;
            let cq_dim = ccfg.heads * chd;
            let ckv_dim = ccfg.kv_heads * chd;
            let cff = ccfg.ff;
            let crope_dev = make_crope(&ccfg);
            let x_b = gpu.vec(qlen * cd);
            let n_b = gpu.vec(qlen * cd);
            let q_b = gpu.vec(qlen * cq_dim);
            let k_b = gpu.vec(qlen * ckv_dim);
            let v_b = gpu.vec(qlen * ckv_dim);
            let kv_b = gpu.vec(qlen * 2 * ckv_dim);
            let att_b = gpu.vec(gpu.attention_rows_full_out_len(qlen, ccfg.heads, chd, qlen));
            let o_b = gpu.vec(qlen * cd);
            let fu_b = gpu.vec(qlen * 2 * cff);
            let ac_b = gpu.vec(qlen * cff);

            let mut retained_layers = if keep_this { Vec::with_capacity(ccfg.layers) } else { Vec::new() };
            for li in 0..ccfg.layers {
                let lp = format!("model.layers.{li}");
                let layer = ConnLayer {
                    in_n: upload_vec(gpu, &read_f32(&conn_idx, &conn_files, &format!("{lp}.input_layernorm.weight"))?),
                    po_n: upload_vec(gpu, &read_f32(&conn_idx, &conn_files, &format!("{lp}.post_attention_layernorm.weight"))?),
                    wq: HalfMat::load(&conn_idx, &conn_files, gpu, &format!("{lp}.self_attn.q_proj.weight"))?,
                    bq: upload_vec(gpu, &read_f32(&conn_idx, &conn_files, &format!("{lp}.self_attn.q_proj.bias"))?),
                    wk: HalfMat::load(&conn_idx, &conn_files, gpu, &format!("{lp}.self_attn.k_proj.weight"))?,
                    bk: upload_vec(gpu, &read_f32(&conn_idx, &conn_files, &format!("{lp}.self_attn.k_proj.bias"))?),
                    wv: HalfMat::load(&conn_idx, &conn_files, gpu, &format!("{lp}.self_attn.v_proj.weight"))?,
                    bv: upload_vec(gpu, &read_f32(&conn_idx, &conn_files, &format!("{lp}.self_attn.v_proj.bias"))?),
                    wo: HalfMat::load(&conn_idx, &conn_files, gpu, &format!("{lp}.self_attn.o_proj.weight"))?,
                    wgu: HalfMat::load_pair(
                        &conn_idx,
                        &conn_files,
                        gpu,
                        &format!("{lp}.mlp.gate_proj.weight"),
                        &format!("{lp}.mlp.up_proj.weight"),
                    )?,
                    wdn: HalfMat::load(&conn_idx, &conn_files, gpu, &format!("{lp}.mlp.down_proj.weight"))?,
                };
                run_conn_layer(&layer, &ccfg, &mut conn_states, &x_b, &n_b, &q_b, &k_b, &v_b, &kv_b, &att_b, &o_b, &fu_b, &ac_b, &crope_dev)?;
                if keep_this {
                    retained_layers.push(layer);
                } else {
                    drop(layer);
                    gpu.release_cached();
                }
                on_layer("connector", li + 1, ccfg.layers);
            }
            drop((crope_dev, x_b, n_b, q_b, k_b, v_b, kv_b, att_b, o_b, fu_b, ac_b));

            let c_norm = upload_vec(gpu, &read_f32(&conn_idx, &conn_files, "model.norm.weight")?);
            let pout_w = HalfMat::load(&mlp_idx, &mlp_files, gpu, "proj_out.weight")?;
            let pout_b = upload_vec(gpu, &read_f32(&mlp_idx, &mlp_files, "proj_out.bias")?);
            scale_out = finish_out(conn_states, &ccfg, &c_norm, &pout_w, &pout_b)?;
            if let (Some(slot), Some((pin_w, pin_b))) = (kept_conn.as_deref_mut(), pin_kept) {
                *slot = Some(KeptConnector { ccfg, pin_w, pin_b, layers: retained_layers, c_norm, pout_w, pout_b });
            }
            gpu.release_cached();
        }
    }

    Ok(scale_out
        .into_iter()
        .zip(direct_out)
        .map(|(cap_feats, cap_feats_2)| ConditionEmbeds { cap_feats, cap_feats_2 })
        .collect())
}
