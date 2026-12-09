//! `DeepseekV2ForCausalLM` (`use_mla = false`) language decoder for `baidu/Unlimited-SVG` / DeepSeek-OCR.
//!
//! Layout (`config.json`):
//! - 12 layers, `hidden_size = 1280`, `num_attention_heads = num_key_value_heads = 10`, `head_dim = 128`
//! - Standard Hugging Face `LlamaAttention` with NeoX (`rotate_half`) RoPE (`rope_theta = 10000.0`)
//! - Standard `RMSNorm` (`weight * x`, NOT `1 + weight`, `eps = 1e-6`)
//! - Layer 0 (`i < first_k_dense_replace`): dense SwiGLU MLP (`intermediate_size = 6848`)
//! - Layers 1..11: MoE with 64 routed experts (`moe_intermediate_size = 896`, `top_k = 6`,
//!   `scoring_func = "softmax"`, `norm_topk_prob = false`, `routed_scaling_factor = 1.0`)
//!   + 2 fused ungated shared experts (`intermediate_size = 1792`, added with weight 1.0)
//! - Vocab `129280`, BF16 weights read straight from `model-00001-of-000001.safetensors`

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use ggml_quants::GgmlType;
use ggml_rs::chain::{DeviceChain, DeviceVec};
use ggml_rs::exl3::{Experts, Routing};
use ggml_rs::{Backend, Tensor};
use oaiy_engine::formats::bf16_to_f32;
use oaiy_engine::io::read_exact_at;
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::{Dtype, StIndex};
use oaiy_engine::{Error, Result};
use rayon::prelude::*;

use super::vision::{f32_to_bf16_bytes, Bf16Mat};

/// Parsed decoder dimensions from `config.json` (`language_config` or root).
#[derive(Clone, Debug)]
pub struct DecoderConfig {
    pub hidden: usize,
    pub layers: usize,
    pub first_k_dense: usize,
    pub intermediate: usize,
    pub moe_ff: usize,
    pub n_experts: usize,
    pub n_shared: usize,
    pub top_k: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub norm_topk_prob: bool,
    pub routed_scale: f32,
    pub bos_id: u32,
    pub eos_id: u32,
}

impl DecoderConfig {
    pub fn read(dir: &Path) -> Result<Self> {
        let raw = std::fs::read(dir.join("config.json"))?;
        let root = Json::parse(&raw)?;
        let c = root.get("language_config").unwrap_or(&root);
        let req = |k: &str| -> Result<usize> {
            c.get(k)
                .or_else(|| root.get(k))
                .and_then(Json::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
                .map(|v| v as usize)
                .ok_or_else(|| Error::Format(format!("Unlimited-SVG config.json missing `{k}`")))
        };
        let opt_u = |k: &str, d: usize| -> usize {
            c.get(k).or_else(|| root.get(k)).and_then(Json::as_f64).map(|v| v as usize).unwrap_or(d)
        };
        let opt_f = |k: &str, d: f32| -> f32 {
            c.get(k).or_else(|| root.get(k)).and_then(Json::as_f64).map(|v| v as f32).unwrap_or(d)
        };
        let opt_b = |k: &str, d: bool| -> bool {
            c.get(k).or_else(|| root.get(k)).and_then(Json::as_bool).unwrap_or(d)
        };
        if opt_b("use_mla", false) {
            return Err(Error::Format("Unlimited-SVG loader requires `use_mla: false`".into()));
        }
        let hidden = req("hidden_size")?;
        let heads = req("num_attention_heads")?;
        let kv_heads = opt_u("num_key_value_heads", heads);
        if heads == 0 || kv_heads == 0 || hidden % heads != 0 || heads % kv_heads != 0 {
            return Err(Error::Format("invalid Unlimited-SVG attention head dimensions".into()));
        }
        let head_dim = hidden / heads;
        let layers = req("num_hidden_layers")?;
        let n_experts = req("n_routed_experts")?;
        let top_k = req("num_experts_per_tok")?;
        let vocab = req("vocab_size")?;
        let max_pos = opt_u("max_position_embeddings", 32768);
        if hidden == 0 || hidden % 2 != 0 || head_dim == 0 || head_dim % 2 != 0 || layers == 0 || vocab == 0 || max_pos == 0 {
            return Err(Error::Format("invalid Unlimited-SVG decoder dimensions".into()));
        }
        if n_experts > 0 && (top_k == 0 || top_k > n_experts) {
            return Err(Error::Format(format!("invalid Unlimited-SVG top_k={top_k} for n_routed_experts={n_experts}")));
        }
        Ok(Self {
            hidden,
            layers,
            first_k_dense: opt_u("first_k_dense_replace", 1),
            intermediate: req("intermediate_size")?,
            moe_ff: req("moe_intermediate_size")?,
            n_experts,
            n_shared: opt_u("n_shared_experts", 0),
            top_k,
            heads,
            kv_heads,
            head_dim,
            vocab,
            max_pos,
            rope_theta: opt_f("rope_theta", 10000.0),
            eps: opt_f("rms_norm_eps", 1e-6),
            norm_topk_prob: opt_b("norm_topk_prob", false),
            routed_scale: opt_f("routed_scaling_factor", 1.0),
            bos_id: opt_u("bos_token_id", 0) as u32,
            eos_id: opt_u("eos_token_id", 1) as u32,
        })
    }
}

struct SwiGlu {
    gate_up: Bf16Mat,
    down: Bf16Mat,
    ff: usize,
}

impl SwiGlu {
    fn load(backend: &dyn Backend, idx: &StIndex, prefix: &str, h: usize, ff: usize) -> Result<Self> {
        let g = read_bf16_raw(idx, &format!("{prefix}.gate_proj.weight"), ff, h)?;
        let u = read_bf16_raw(idx, &format!("{prefix}.up_proj.weight"), ff, h)?;
        let mut gu = Vec::with_capacity(g.len() + u.len());
        gu.extend_from_slice(&g);
        gu.extend_from_slice(&u);
        Ok(Self {
            gate_up: Bf16Mat::from_bf16_bytes(backend, gu, 2 * ff, h)?,
            down: Bf16Mat::from_st(backend, idx, &format!("{prefix}.down_proj.weight"), h, ff)?,
            ff,
        })
    }

    fn cpu_forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let gu = self.gate_up.cpu_matmul(x, rows);
        let ff = self.ff;
        let mut act = vec![0.0f32; rows * ff];
        for r in 0..rows {
            let gr = &gu[r * 2 * ff..r * 2 * ff + ff];
            let ur = &gu[r * 2 * ff + ff..(r + 1) * 2 * ff];
            let ar = &mut act[r * ff..(r + 1) * ff];
            for j in 0..ff {
                let g = gr[j];
                ar[j] = (g / (1.0 + (-g).exp())) * ur[j];
            }
        }
        self.down.cpu_matmul(&act, rows)
    }
}

/// CPU fallback routed experts in compact BF16 bytes (used when `--backend cpu` or `--no-default-features`).
#[derive(Debug)]
struct CpuBf16Experts {
    hidden: usize,
    ff: usize,
    experts: usize,
    gate: Vec<u16>,
    up: Vec<u16>,
    down: Vec<u16>,
    routing: Routing,
}

impl CpuBf16Experts {
    fn new(hidden: usize, ff: usize, experts: usize, g: &[u8], u: &[u8], d: &[u8], routing: Routing) -> Self {
        let to_u16 = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        Self { hidden, ff, experts, gate: to_u16(g), up: to_u16(u), down: to_u16(d), routing }
    }
}

impl Experts for CpuBf16Experts {
    fn on_host(&self) -> bool {
        true
    }
    fn forward(&self, x: &Tensor, logits: &Tensor, top_k: usize) -> Tensor {
        let (rows, h, ff, ne) = (x.dim(0), self.hidden, self.ff, self.experts);
        let xh = x.to_host();
        let lh = logits.to_host();
        let xs = xh.data();
        let ls = lh.data();
        let mut out = vec![0.0f32; rows * h];
        out.par_chunks_exact_mut(h).enumerate().for_each(|(r, dst)| {
            let xr = &xs[r * h..(r + 1) * h];
            let assign = self.routing.route(&ls[r * (ne + 1)..(r + 1) * (ne + 1)], top_k);
            let mut mid = vec![0.0f32; ff];
            for &(e, w) in &assign[..top_k] {
                if w == 0.0 {
                    continue;
                }
                let gb = &self.gate[e * ff * h..(e + 1) * ff * h];
                let ub = &self.up[e * ff * h..(e + 1) * ff * h];
                let db = &self.down[e * h * ff..(e + 1) * h * ff];
                for j in 0..ff {
                    let (mut sg, mut su) = (0.0f32, 0.0f32);
                    let off = j * h;
                    for c in 0..h {
                        let xv = xr[c];
                        sg += bf16_to_f32(gb[off + c]) * xv;
                        su += bf16_to_f32(ub[off + c]) * xv;
                    }
                    mid[j] = (sg / (1.0 + (-sg).exp())) * su;
                }
                for o in 0..h {
                    let off = o * ff;
                    let mut sd = 0.0f32;
                    for j in 0..ff {
                        sd += bf16_to_f32(db[off + j]) * mid[j];
                    }
                    dst[o] += w * sd;
                }
            }
        });
        Tensor::from_vec(out, vec![rows, h])
    }
}

enum Ffn {
    Dense(SwiGlu),
    Moe {
        /// `[n_experts + 1, hidden]` (trailing zero row reserved for `QuantMoe` shared-gate slot).
        router: Bf16Mat,
        experts: Box<dyn Experts>,
        shared: Option<SwiGlu>,
    },
}

struct Layer {
    attn_norm: Vec<f32>,
    attn_norm_gpu: Option<DeviceVec>,
    q: Bf16Mat,
    k: Bf16Mat,
    v: Bf16Mat,
    o: Bf16Mat,
    ffn_norm: Vec<f32>,
    ffn_norm_gpu: Option<DeviceVec>,
    ffn: Ffn,
}

/// Chunked BF16 `lm_head` keeping every slice's row count `<= 65535` (for `matmul_bf16_rows_f32`).
struct LmHead {
    slices: Vec<Bf16Mat>,
}

/// Persistent KV cache (either GPU `DeviceVec` per layer or CPU `Vec<f32>`).
pub struct KvState {
    pub len: usize,
    pub max_seq: usize,
    kv_dim: usize,
    gpu_kv: Vec<DeviceVec>,
    cpu_k: Vec<Vec<f32>>,
    cpu_v: Vec<Vec<f32>>,
    /// Pre-allocated single-token decode scratch on GPU so decode steps perform zero buffer allocations.
    decode_scratch: Option<DecodeScratch>,
}

struct DecodeScratch {
    x: DeviceVec,
    norm: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    att: DeviceVec,
    proj: DeviceVec,
    rope: DeviceVec,
    dense_gu: DeviceVec,
    dense_act: DeviceVec,
    shared_gu: DeviceVec,
    shared_act: DeviceVec,
    router_out: DeviceVec,
    moe_out: DeviceVec,
    logits: Vec<DeviceVec>,
}

impl KvState {
    pub fn reset(&mut self) {
        self.len = 0;
    }
}

pub struct DecoderModel {
    pub cfg: DecoderConfig,
    backend: Arc<dyn Backend>,
    embed_file: File,
    embed_offset: u64,
    embed_dtype: Dtype,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    final_norm_gpu: Option<DeviceVec>,
    lm_head: LmHead,
    use_gpu_chain: bool,
}

fn read_bf16_raw(idx: &StIndex, name: &str, n: usize, k: usize) -> Result<Vec<u8>> {
    let info = idx.info(name)?;
    if info.shape != [n, k] {
        return Err(Error::Format(format!("{name}: shape {:?}, expected [{n}, {k}]", info.shape)));
    }
    if info.dtype == Dtype::BF16 {
        idx.read(name)
    } else {
        Ok(f32_to_bf16_bytes(&idx.read_f32(name)?))
    }
}

impl DecoderModel {
    pub fn load(idx: &StIndex, cfg: DecoderConfig, backend: Arc<dyn Backend>) -> Result<Self> {
        let b = backend.as_ref();
        let chain = b.chain();
        let up_v = |v: &[f32]| {
            chain.map(|c| {
                let dv = c.vec(v.len());
                c.upload(&dv, v);
                dv
            })
        };
        let (h, qd, kvd) = (cfg.hidden, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let routing = if cfg.norm_topk_prob {
            Routing::Softmax
        } else {
            Routing::SoftmaxUnnorm { scale: cfg.routed_scale }
        };

        let embed_info = idx.info("model.embed_tokens.weight")?.clone();
        if embed_info.shape != [cfg.vocab, h] || !matches!(embed_info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
            return Err(Error::Format(format!("invalid embed_tokens shape {:?} {:?}", embed_info.dtype, embed_info.shape)));
        }
        let embed_file = File::open(idx.shard_path(embed_info.shard))?;

        let mut layers = Vec::with_capacity(cfg.layers);
        let mut all_gpu = chain.is_some();
        for i in 0..cfg.layers {
            let lp = format!("model.layers.{i}");
            let attn_norm = idx.read_f32(&format!("{lp}.input_layernorm.weight"))?;
            let ffn_norm = idx.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?;
            if attn_norm.len() != h || ffn_norm.len() != h {
                return Err(Error::Format(format!("layer {i}: expected norm length {h}")));
            }
            let q = Bf16Mat::from_st(b, idx, &format!("{lp}.self_attn.q_proj.weight"), qd, h)?;
            let k = Bf16Mat::from_st(b, idx, &format!("{lp}.self_attn.k_proj.weight"), kvd, h)?;
            let v = Bf16Mat::from_st(b, idx, &format!("{lp}.self_attn.v_proj.weight"), kvd, h)?;
            let o = Bf16Mat::from_st(b, idx, &format!("{lp}.self_attn.o_proj.weight"), h, qd)?;
            let ffn = if i < cfg.first_k_dense {
                Ffn::Dense(SwiGlu::load(b, idx, &format!("{lp}.mlp"), h, cfg.intermediate)?)
            } else {
                let mut router_bytes = read_bf16_raw(idx, &format!("{lp}.mlp.gate.weight"), cfg.n_experts, h)?;
                router_bytes.resize((cfg.n_experts + 1) * h * 2, 0);
                let router = Bf16Mat::from_bf16_bytes(b, router_bytes, cfg.n_experts + 1, h)?;

                // Stack per-expert BF16 weights into `[n_experts, rows, cols]`.
                let ff = cfg.moe_ff;
                let ne = cfg.n_experts;
                let gu_each = ff * h * 2;
                let dn_each = h * ff * 2;
                let mut gate_all = vec![0u8; ne * gu_each];
                let mut up_all = vec![0u8; ne * gu_each];
                let mut down_all = vec![0u8; ne * dn_each];
                for e in 0..ne {
                    let ep = format!("{lp}.mlp.experts.{e}");
                    let g = read_bf16_raw(idx, &format!("{ep}.gate_proj.weight"), ff, h)?;
                    let u = read_bf16_raw(idx, &format!("{ep}.up_proj.weight"), ff, h)?;
                    let d = read_bf16_raw(idx, &format!("{ep}.down_proj.weight"), h, ff)?;
                    gate_all[e * gu_each..(e + 1) * gu_each].copy_from_slice(&g);
                    up_all[e * gu_each..(e + 1) * gu_each].copy_from_slice(&u);
                    down_all[e * dn_each..(e + 1) * dn_each].copy_from_slice(&d);
                }
                let experts = make_experts(b, h, ff, ne, gate_all, up_all, down_all, routing.clone())?;
                if experts.on_host() {
                    all_gpu = false;
                }
                let shared = if cfg.n_shared > 0 {
                    Some(SwiGlu::load(b, idx, &format!("{lp}.mlp.shared_experts"), h, cfg.moe_ff * cfg.n_shared)?)
                } else {
                    None
                };
                Ffn::Moe { router, experts, shared }
            };
            layers.push(Layer {
                attn_norm_gpu: up_v(&attn_norm),
                attn_norm,
                q,
                k,
                v,
                o,
                ffn_norm_gpu: up_v(&ffn_norm),
                ffn_norm,
                ffn,
            });
        }

        let final_norm = idx.read_f32("model.norm.weight")?;
        if final_norm.len() != h {
            return Err(Error::Format(format!("model.norm.weight: expected length {h}, got {}", final_norm.len())));
        }
        let final_norm_gpu = up_v(&final_norm);

        let head_name = if idx.get("lm_head.weight").is_some() {
            "lm_head.weight"
        } else {
            "model.embed_tokens.weight"
        };
        let head_bytes = read_bf16_raw(idx, head_name, cfg.vocab, h)?;
        let chunk_rows = 65535usize.min(cfg.vocab);
        let mut slices = Vec::new();
        let mut r0 = 0usize;
        while r0 < cfg.vocab {
            let take = (cfg.vocab - r0).min(chunk_rows);
            let slice = head_bytes[r0 * h * 2..(r0 + take) * h * 2].to_vec();
            slices.push(Bf16Mat::from_bf16_bytes(b, slice, take, h)?);
            r0 += take;
        }
        let use_gpu_chain = all_gpu
            && chain.is_some()
            && final_norm_gpu.is_some()
            && slices.iter().all(|s| s.gpu.is_some())
            && layers.iter().all(|l| {
                l.attn_norm_gpu.is_some()
                    && l.ffn_norm_gpu.is_some()
                    && l.q.gpu.is_some()
                    && l.k.gpu.is_some()
                    && l.v.gpu.is_some()
                    && l.o.gpu.is_some()
                    && match &l.ffn {
                        Ffn::Dense(m) => m.gate_up.gpu.is_some() && m.down.gpu.is_some(),
                        Ffn::Moe { router, shared, .. } => {
                            router.gpu.is_some()
                                && shared.as_ref().is_none_or(|s| s.gate_up.gpu.is_some() && s.down.gpu.is_some())
                        }
                    }
            });

        Ok(Self {
            cfg,
            backend,
            embed_file,
            embed_offset: embed_info.start,
            embed_dtype: embed_info.dtype,
            layers,
            final_norm,
            final_norm_gpu,
            lm_head: LmHead { slices },
            use_gpu_chain,
        })
    }

    pub fn new_kv_cache(&self, max_seq: usize) -> KvState {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        if self.use_gpu_chain {
            let chain = self.backend.chain().expect("gpu chain");
            let gpu_kv = (0..self.cfg.layers).map(|_| chain.vec(max_seq * 2 * kvd)).collect();
            let h = self.cfg.hidden;
            let qd = self.cfg.heads * self.cfg.head_dim;
            let sff = (self.cfg.moe_ff * self.cfg.n_shared).max(1);
            let att_len = chain.attention_out_len(self.cfg.heads, self.cfg.head_dim, max_seq);
            let scratch = DecodeScratch {
                x: chain.vec(h),
                norm: chain.vec(h),
                q: chain.vec(qd),
                k: chain.vec(kvd),
                v: chain.vec(kvd),
                att: chain.vec(att_len),
                proj: chain.vec(h),
                rope: chain.vec(self.cfg.head_dim),
                dense_gu: chain.vec(2 * self.cfg.intermediate),
                dense_act: chain.vec(self.cfg.intermediate),
                shared_gu: chain.vec(2 * sff),
                shared_act: chain.vec(sff),
                router_out: chain.vec(self.cfg.n_experts + 1),
                moe_out: chain.vec(h),
                logits: self.lm_head.slices.iter().map(|s| chain.vec(s.n)).collect(),
            };
            KvState {
                len: 0,
                max_seq,
                kv_dim: kvd,
                gpu_kv,
                cpu_k: Vec::new(),
                cpu_v: Vec::new(),
                decode_scratch: Some(scratch),
            }
        } else {
            KvState {
                len: 0,
                max_seq,
                kv_dim: kvd,
                gpu_kv: Vec::new(),
                cpu_k: (0..self.cfg.layers).map(|_| vec![0.0f32; max_seq * kvd]).collect(),
                cpu_v: (0..self.cfg.layers).map(|_| vec![0.0f32; max_seq * kvd]).collect(),
                decode_scratch: None,
            }
        }
    }

    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let eb = match self.embed_dtype {
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            other => return Err(Error::Format(format!("unsupported embed dtype {other:?}"))),
        };
        let row_bytes = h * eb;
        let mut raw = vec![0u8; row_bytes];
        let mut out = vec![0.0f32; ids.len() * h];
        for (i, &id) in ids.iter().enumerate() {
            if (id as usize) >= self.cfg.vocab {
                return Err(Error::Arg(format!("token id {id} outside vocab {}", self.cfg.vocab)));
            }
            read_exact_at(&self.embed_file, &mut raw, self.embed_offset + id as u64 * row_bytes as u64)?;
            let dst = &mut out[i * h..(i + 1) * h];
            match self.embed_dtype {
                Dtype::BF16 => {
                    for (c, o) in raw.chunks_exact(2).zip(dst.iter_mut()) {
                        *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                Dtype::F16 => {
                    for (c, o) in raw.chunks_exact(2).zip(dst.iter_mut()) {
                        *o = oaiy_engine::formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                Dtype::F32 => {
                    for (c, o) in raw.chunks_exact(4).zip(dst.iter_mut()) {
                        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(out)
    }

    fn rope_table(&self, start: usize, rows: usize) -> Vec<f32> {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let theta = self.cfg.rope_theta as f64;
        let mut inv = Vec::with_capacity(half);
        for k in 0..half {
            inv.push(1.0 / theta.powf((2 * k) as f64 / hd as f64));
        }
        let mut tbl = Vec::with_capacity(rows * hd);
        for r in 0..rows {
            let pos = (start + r) as f64;
            for &f in &inv {
                let ang = pos * f;
                tbl.push(ang.sin() as f32);
                tbl.push(ang.cos() as f32);
            }
        }
        tbl
    }

    /// Run `rows` embeddings `[rows, hidden]` through all 12 layers starting at `kv.len`,
    /// advancing `kv.len` by `rows`, and returning the final token's `[vocab]` logits if `need_logits`.
    pub fn forward(&self, embeds: &[f32], rows: usize, kv: &mut KvState, need_logits: bool) -> Result<Vec<f32>> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if kv.len + rows > kv.max_seq {
            return Err(Error::Arg(format!("sequence length {} exceeds context {}", kv.len + rows, kv.max_seq)));
        }
        if self.use_gpu_chain {
            let chain = self.backend.chain().expect("gpu chain");
            if rows == 1 {
                return self.step_gpu(chain, embeds, kv, need_logits);
            }
            // Prefill in chunks bounded by `moe_routed_max_rows` (up to 512 tokens/chunk).
            let mut max_chunk = 512usize;
            for l in &self.layers {
                if let Ffn::Moe { experts, .. } = &l.ffn {
                    let lim = chain.moe_routed_max_rows(experts.as_ref());
                    if lim == 0 {
                        return Err(Error::Format("GPU backend reports moe_routed_max_rows == 0 for Unlimited-SVG MoE".into()));
                    }
                    max_chunk = max_chunk.min(lim.max(1));
                }
            }
            let h = self.cfg.hidden;
            let mut pos = 0usize;
            let mut logits = Vec::new();
            while pos < rows {
                let take = (rows - pos).min(max_chunk);
                let is_last = pos + take == rows;
                logits = self.prefill_chunk_gpu(chain, &embeds[pos * h..(pos + take) * h], take, kv, need_logits && is_last)?;
                pos += take;
            }
            Ok(logits)
        } else {
            Ok(self.forward_cpu(embeds, rows, kv, need_logits))
        }
    }

    fn step_gpu(&self, chain: &dyn DeviceChain, embed: &[f32], kv: &mut KvState, need_logits: bool) -> Result<Vec<f32>> {
        let past = kv.len;
        let sc = kv.decode_scratch.as_ref().expect("decode scratch");
        let (h, qd, kvd) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim, kv.kv_dim);
        let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let rope_host = self.rope_table(past, 1);
        chain.upload(&sc.x, embed);
        chain.upload(&sc.rope, &rope_host);

        let att_view = DeviceVec { len: qd, inner: Arc::clone(&sc.att.inner) };
        let mut rec = chain.begin();
        rec.keep_groups(true);
        for (li, l) in self.layers.iter().enumerate() {
            rec.rmsnorm_rows(&sc.x, l.attn_norm_gpu.as_ref().unwrap(), &sc.norm, 1, self.cfg.eps);
            rec.matmul_bf16_rows_f32(l.q.gpu.as_ref().unwrap(), qd, h, &sc.norm, &sc.q, 1);
            rec.matmul_bf16_rows_f32(l.k.gpu.as_ref().unwrap(), kvd, h, &sc.norm, &sc.k, 1);
            rec.matmul_bf16_rows_f32(l.v.gpu.as_ref().unwrap(), kvd, h, &sc.norm, &sc.v, 1);
            rec.rope_rows(&sc.q, 1, self.cfg.heads, self.cfg.head_dim, &sc.rope, true);
            rec.rope_rows(&sc.k, 1, self.cfg.kv_heads, self.cfg.head_dim, &sc.rope, true);
            rec.store_rows(&sc.k, &kv.gpu_kv[li], 1, kvd, past, 2 * kvd, 0);
            rec.store_rows(&sc.v, &kv.gpu_kv[li], 1, kvd, past, 2 * kvd, kvd);
            rec.attention(&sc.q, &kv.gpu_kv[li], &sc.att, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim, 0, past + 1, kv.max_seq, scale);
            rec.matmul_bf16_rows_f32(l.o.gpu.as_ref().unwrap(), h, qd, &att_view, &sc.proj, 1);
            rec.add(&sc.x, &sc.proj);

            rec.rmsnorm_rows(&sc.x, l.ffn_norm_gpu.as_ref().unwrap(), &sc.norm, 1, self.cfg.eps);
            match &l.ffn {
                Ffn::Dense(mlp) => {
                    rec.matmul_bf16_rows_f32(mlp.gate_up.gpu.as_ref().unwrap(), 2 * mlp.ff, h, &sc.norm, &sc.dense_gu, 1);
                    rec.silu_mul_split_rows(&sc.dense_gu, &sc.dense_act, 1);
                    rec.matmul_bf16_rows_f32(mlp.down.gpu.as_ref().unwrap(), h, mlp.ff, &sc.dense_act, &sc.proj, 1);
                    rec.add(&sc.x, &sc.proj);
                }
                Ffn::Moe { router, experts, shared } => {
                    rec.matmul_bf16_rows_f32(router.gpu.as_ref().unwrap(), self.cfg.n_experts + 1, h, &sc.norm, &sc.router_out, 1);
                    let ok = rec.moe_routed(experts.as_ref(), &sc.norm, &sc.moe_out, &sc.router_out, self.cfg.top_k, 1);
                    if !ok {
                        return Err(Error::Format(format!("Unlimited-SVG layer {li}: GPU moe_routed failed for rows=1")));
                    }
                    rec.add(&sc.x, &sc.moe_out);
                    if let Some(sh) = shared {
                        rec.matmul_bf16_rows_f32(sh.gate_up.gpu.as_ref().unwrap(), 2 * sh.ff, h, &sc.norm, &sc.shared_gu, 1);
                        rec.silu_mul_split_rows(&sc.shared_gu, &sc.shared_act, 1);
                        rec.matmul_bf16_rows_f32(sh.down.gpu.as_ref().unwrap(), h, sh.ff, &sc.shared_act, &sc.proj, 1);
                        rec.add(&sc.x, &sc.proj);
                    }
                }
            }
        }
        if need_logits {
            rec.rmsnorm_rows(&sc.x, self.final_norm_gpu.as_ref().unwrap(), &sc.norm, 1, self.cfg.eps);
            for (slice, dst) in self.lm_head.slices.iter().zip(&sc.logits) {
                rec.matmul_bf16_rows_f32(slice.gpu.as_ref().unwrap(), slice.n, h, &sc.norm, dst, 1);
                rec.read(dst);
            }
        }
        let parts = rec.finish();
        kv.len += 1;
        if need_logits {
            let mut out = Vec::with_capacity(self.cfg.vocab);
            for p in parts {
                out.extend_from_slice(&p);
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }

    fn prefill_chunk_gpu(&self, chain: &dyn DeviceChain, embeds: &[f32], rows: usize, kv: &mut KvState, need_logits: bool) -> Result<Vec<f32>> {
        let past = kv.len;
        let (h, qd, kvd) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim, kv.kv_dim);
        let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let x = chain.vec(rows * h);
        let norm = chain.vec(rows * h);
        let q = chain.vec(rows * qd);
        let k = chain.vec(rows * kvd);
        let v = chain.vec(rows * kvd);
        let att_len = chain.attention_rows_out_len(rows, self.cfg.heads, self.cfg.head_dim, past + rows);
        let att = chain.vec(att_len);
        let att_view = DeviceVec { len: rows * qd, inner: Arc::clone(&att.inner) };
        let proj = chain.vec(rows * h);
        let rope_host = self.rope_table(past, rows);
        let rope = chain.vec(rope_host.len());
        let dense_gu = chain.vec(rows * 2 * self.cfg.intermediate);
        let dense_act = chain.vec(rows * self.cfg.intermediate);
        let sff = (self.cfg.moe_ff * self.cfg.n_shared).max(1);
        let shared_gu = chain.vec(rows * 2 * sff);
        let shared_act = chain.vec(rows * sff);
        let router_out = chain.vec(rows * (self.cfg.n_experts + 1));
        let moe_out = chain.vec(rows * h);

        chain.upload(&x, embeds);
        chain.upload(&rope, &rope_host);

        let mut rec = chain.begin();
        rec.keep_groups(false);
        for (li, l) in self.layers.iter().enumerate() {
            rec.rmsnorm_rows(&x, l.attn_norm_gpu.as_ref().unwrap(), &norm, rows, self.cfg.eps);
            rec.matmul_bf16_rows_f32(l.q.gpu.as_ref().unwrap(), qd, h, &norm, &q, rows);
            rec.matmul_bf16_rows_f32(l.k.gpu.as_ref().unwrap(), kvd, h, &norm, &k, rows);
            rec.matmul_bf16_rows_f32(l.v.gpu.as_ref().unwrap(), kvd, h, &norm, &v, rows);
            rec.rope_rows(&q, rows, self.cfg.heads, self.cfg.head_dim, &rope, true);
            rec.rope_rows(&k, rows, self.cfg.kv_heads, self.cfg.head_dim, &rope, true);
            rec.store_rows(&k, &kv.gpu_kv[li], rows, kvd, past, 2 * kvd, 0);
            rec.store_rows(&v, &kv.gpu_kv[li], rows, kvd, past, 2 * kvd, kvd);
            rec.attention_rows(&q, &kv.gpu_kv[li], &att, rows, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim, past, None, scale);
            rec.matmul_bf16_rows_f32(l.o.gpu.as_ref().unwrap(), h, qd, &att_view, &proj, rows);
            rec.add(&x, &proj);

            rec.rmsnorm_rows(&x, l.ffn_norm_gpu.as_ref().unwrap(), &norm, rows, self.cfg.eps);
            match &l.ffn {
                Ffn::Dense(mlp) => {
                    rec.matmul_bf16_rows_f32(mlp.gate_up.gpu.as_ref().unwrap(), 2 * mlp.ff, h, &norm, &dense_gu, rows);
                    rec.silu_mul_split_rows(&dense_gu, &dense_act, rows);
                    rec.matmul_bf16_rows_f32(mlp.down.gpu.as_ref().unwrap(), h, mlp.ff, &dense_act, &proj, rows);
                    rec.add(&x, &proj);
                }
                Ffn::Moe { router, experts, shared } => {
                    rec.matmul_bf16_rows_f32(router.gpu.as_ref().unwrap(), self.cfg.n_experts + 1, h, &norm, &router_out, rows);
                    let ok = rec.moe_routed(experts.as_ref(), &norm, &moe_out, &router_out, self.cfg.top_k, rows);
                    if !ok {
                        return Err(Error::Format(format!("Unlimited-SVG layer {li}: GPU moe_routed failed for chunk rows={rows}")));
                    }
                    rec.add(&x, &moe_out);
                    if let Some(sh) = shared {
                        rec.matmul_bf16_rows_f32(sh.gate_up.gpu.as_ref().unwrap(), 2 * sh.ff, h, &norm, &shared_gu, rows);
                        rec.silu_mul_split_rows(&shared_gu, &shared_act, rows);
                        rec.matmul_bf16_rows_f32(sh.down.gpu.as_ref().unwrap(), h, sh.ff, &shared_act, &proj, rows);
                        rec.add(&x, &proj);
                    }
                }
            }
        }
        let sc = kv.decode_scratch.as_ref().expect("decode scratch");
        if need_logits {
            rec.copy(&x, (rows - 1) * h, &sc.x, 0, h);
            rec.rmsnorm_rows(&sc.x, self.final_norm_gpu.as_ref().unwrap(), &sc.norm, 1, self.cfg.eps);
            for (slice, dst) in self.lm_head.slices.iter().zip(&sc.logits) {
                rec.matmul_bf16_rows_f32(slice.gpu.as_ref().unwrap(), slice.n, h, &sc.norm, dst, 1);
                rec.read(dst);
            }
        }
        let parts = rec.finish();
        kv.len += rows;
        if need_logits {
            let mut out = Vec::with_capacity(self.cfg.vocab);
            for p in parts {
                out.extend_from_slice(&p);
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }

    fn forward_cpu(&self, embeds: &[f32], rows: usize, kv: &mut KvState, need_logits: bool) -> Vec<f32> {
        let (h, heads, kvh, hd) = (self.cfg.hidden, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim);
        let (qd, kvd, past) = (heads * hd, kvh * hd, kv.len);
        let gqa = heads / kvh;
        let scale = 1.0 / (hd as f32).sqrt();
        let rope = self.rope_table(past, rows);
        let mut x = embeds.to_vec();
        for (li, l) in self.layers.iter().enumerate() {
            let n1 = rmsnorm_rows(&x, &l.attn_norm, h, self.cfg.eps);
            let mut q = l.q.cpu_matmul(&n1, rows);
            let mut k = l.k.cpu_matmul(&n1, rows);
            let v = l.v.cpu_matmul(&n1, rows);
            apply_rope_neox(&mut q, rows, heads, hd, &rope);
            apply_rope_neox(&mut k, rows, kvh, hd, &rope);
            kv.cpu_k[li][past * kvd..(past + rows) * kvd].copy_from_slice(&k);
            kv.cpu_v[li][past * kvd..(past + rows) * kvd].copy_from_slice(&v);
            let mut att = vec![0.0f32; rows * qd];
            let kc = &kv.cpu_k[li];
            let vc = &kv.cpu_v[li];
            att.par_chunks_exact_mut(qd).enumerate().for_each(|(r, dst)| {
                let end = past + r + 1;
                let mut scores = vec![0.0f32; end];
                for hi in 0..heads {
                    let kvi = hi / gqa;
                    let qv = &q[r * qd + hi * hd..r * qd + (hi + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for p in 0..end {
                        let kvp = &kc[p * kvd + kvi * hd..p * kvd + (kvi + 1) * hd];
                        let s = (0..hd).map(|c| qv[c] * kvp[c]).sum::<f32>() * scale;
                        scores[p] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let o = &mut dst[hi * hd..(hi + 1) * hd];
                    for p in 0..end {
                        let pr = scores[p] * inv;
                        let vvp = &vc[p * kvd + kvi * hd..p * kvd + (kvi + 1) * hd];
                        for c in 0..hd {
                            o[c] += pr * vvp[c];
                        }
                    }
                }
            });
            let po = l.o.cpu_matmul(&att, rows);
            for i in 0..x.len() {
                x[i] += po[i];
            }

            let n2 = rmsnorm_rows(&x, &l.ffn_norm, h, self.cfg.eps);
            match &l.ffn {
                Ffn::Dense(mlp) => {
                    let y = mlp.cpu_forward(&n2, rows);
                    for i in 0..x.len() {
                        x[i] += y[i];
                    }
                }
                Ffn::Moe { router, experts, shared } => {
                    let logits = router.cpu_matmul(&n2, rows);
                    let y = experts.forward(
                        &Tensor::from_vec(n2.clone(), vec![rows, h]),
                        &Tensor::from_vec(logits, vec![rows, self.cfg.n_experts + 1]),
                        self.cfg.top_k,
                    );
                    let yd = y.to_host();
                    for i in 0..x.len() {
                        x[i] += yd.data()[i];
                    }
                    if let Some(sh) = shared {
                        let sy = sh.cpu_forward(&n2, rows);
                        for i in 0..x.len() {
                            x[i] += sy[i];
                        }
                    }
                }
            }
        }
        kv.len += rows;
        if !need_logits {
            return Vec::new();
        }
        let last = rmsnorm_rows(&x[(rows - 1) * h..], &self.final_norm, h, self.cfg.eps);
        let mut out = Vec::with_capacity(self.cfg.vocab);
        for slice in &self.lm_head.slices {
            out.extend_from_slice(&slice.cpu_matmul(&last, 1));
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn make_experts(
    backend: &dyn Backend,
    hidden: usize,
    ff: usize,
    experts: usize,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    routing: Routing,
) -> Result<Box<dyn Experts>> {
    #[cfg(feature = "webgpu")]
    if let Some(wb) = backend.as_any().downcast_ref::<ggml_rs_wgpu::WgpuBackend>() {
        let data = ggml_rs_wgpu::quant::moe::QuantExpertsData {
            hidden,
            ff,
            experts,
            gate: (GgmlType::BF16, gate),
            up: (GgmlType::BF16, up),
            down: (GgmlType::BF16, down),
            shared: None,
            routing,
        };
        return match wb.quant_experts(data) {
            Ok(e) if !e.on_host() => Ok(e),
            Ok(_) => Err(Error::Arg(
                "Unlimited-SVG: insufficient VRAM for BF16 MoE layer (pass --backend cpu or increase --webgpu-gb)".into(),
            )),
            Err(e) => Err(Error::Arg(format!("Unlimited-SVG experts: {e}"))),
        };
    }
    let _ = (backend, GgmlType::BF16);
    Ok(Box::new(CpuBf16Experts::new(hidden, ff, experts, &gate, &up, &down, routing)))
}

fn rmsnorm_rows(x: &[f32], w: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (dst, src) in out.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
        let var = src.iter().map(|&v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            dst[i] = src[i] * inv * w[i];
        }
    }
    out
}

fn apply_rope_neox(x: &mut [f32], rows: usize, heads: usize, hd: usize, tbl: &[f32]) {
    let half = hd / 2;
    for r in 0..rows {
        let tr = &tbl[r * hd..(r + 1) * hd];
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            for k in 0..half {
                let s = tr[2 * k];
                let c = tr[2 * k + 1];
                let a = x[base + k];
                let b = x[base + k + half];
                x[base + k] = a * c - b * s;
                x[base + k + half] = a * s + b * c;
            }
        }
    }
}
