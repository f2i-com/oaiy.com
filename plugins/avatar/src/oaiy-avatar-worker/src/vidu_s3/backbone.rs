//! Vidu-S3 Avatar Mini Dense Backbone (19.2B, 24 layers, hidden=4096, 32 heads, FFN=10880)
//! on WebGPU (`ggml-rs-wgpu`) with rolling causal KV cache and 3-step streaming Euler decoding.
//!
//! Key optimizations matching `engine/transformer/models/dense_backbone.py`:
//! - **AdaLN precomputation**: evaluates `timestep_embed` + `adamod` once at load time for the
//!   fixed schedule `(0.0, 0.75, 0.953125, 1.0)` and drops ~9.7 GB of BF16 `adamod` matrices.
//! - **Exact zero-copy RoPE layout**: at load time, de-interleaves `[heads, 3, 128]` QKV matrices
//!   into `[3, heads, 128]` and permutes Q/K head dims from per-axis split-half `(32, 48, 48)` to
//!   full-head NeoX split-half `(64, 64)`, so `ChainRecorder::rope_rows(..., neox=true)` executes
//!   exact Vidu-S3 3D video RoPE and partial temporal audio RoPE entirely on GPU with zero extra
//!   kernels and zero dequantization of `Q4_0`/`Q8_0` weights.
//! - **Caption K/V caching**: caption self-attention depends only on the prompt, so when a chunk
//!   reuses the previous prompt, all 24 layers' caption K/V caches are reused directly (skipping
//!   the 4.8B caption branch on steady-state chunks).

use super::weights::{detect_quant, err, host_linear_f32, read_f32, CheckpointQuant};
use candle_core::Result;
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::StIndex;
use std::path::Path;

#[cfg(feature = "webgpu")]
use super::weights::{VecPool, ViduMat};
#[cfg(feature = "webgpu")]
use ggml_rs::{DeviceChain, DeviceVec, RowNorm};

pub const AVATAR_TIMESTEPS: [f32; 4] = [0.0, 0.75, 0.953125, 1.0];
pub const BODY_LATENT_FRAMES: usize = 3; // 3 latent frames = 12 pixel frames = 0.5 s @ 24 fps
pub const SINK_FRAME_NUM: usize = 4; // head (1) + first body chunk (3)
pub const KV_CACHE_MAX_FRAMES: usize = 19; // 4 sink + 5 * 3 rolling window = 19 latent frames
pub const SINK_CHUNKS: usize = 2; // chunk 0 (1f) + chunk 1 (3f)
pub const WINDOW_CHUNKS: usize = 5; // 5 chunks * 3f = 15f
const RMS_EPS: f32 = 1e-6;

/// Vidu-S3 Avatar Mini backbone hyperparameters (read from `config.json` or checkpoint shapes).
#[derive(Clone, Debug)]
pub struct BackboneConfig {
    pub hidden_size: usize,
    pub video_channels: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub ffn_hidden_size: usize,
    pub text_dim: usize,
    pub caption_length: usize,
    pub dac_channels: usize,
    pub speech_channels: usize,
    pub reference_embeddings: usize,
    pub rope_interpolate_factor: f32,
}

impl Default for BackboneConfig {
    fn default() -> Self {
        Self {
            hidden_size: 4096,
            video_channels: 48,
            num_heads: 32,
            num_layers: 24,
            ffn_hidden_size: 10880,
            text_dim: 3584,
            caption_length: 4096,
            dac_channels: 64,
            speech_channels: 768,
            reference_embeddings: 8,
            rope_interpolate_factor: 25.0 / 3.0,
        }
    }
}

impl BackboneConfig {
    pub fn load(path: &Path) -> Self {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            let sidecar = path.with_extension("json");
            if sidecar.is_file() {
                sidecar
            } else {
                path.parent().map_or_else(|| sidecar, |p| p.join("config.json"))
            }
        };
        let Ok(bytes) = std::fs::read(&cfg_path) else {
            return Self::default();
        };
        let Ok(j) = Json::parse(&bytes) else {
            return Self::default();
        };
        let mut c = Self::default();
        if let Some(v) = j.get("hidden_size").and_then(Json::as_i64) {
            c.hidden_size = v as usize;
        }
        if let Some(v) = j.get("video_channels").and_then(Json::as_i64) {
            c.video_channels = v as usize;
        }
        if let Some(v) = j.get("num_attention_heads").and_then(Json::as_i64) {
            c.num_heads = v as usize;
        }
        if let Some(v) = j.get("num_layers").and_then(Json::as_i64) {
            c.num_layers = v as usize;
        }
        if let Some(v) = j.get("ffn_hidden_size").and_then(Json::as_i64) {
            c.ffn_hidden_size = v as usize;
        }
        if let Some(v) = j.get("text_dim").and_then(Json::as_i64) {
            c.text_dim = v as usize;
        }
        if let Some(v) = j.get("caption_length").and_then(Json::as_i64) {
            c.caption_length = v as usize;
        }
        if let Some(v) = j.get("dac_channels").and_then(Json::as_i64) {
            c.dac_channels = v as usize;
        }
        if let Some(v) = j.get("speech_channels").and_then(Json::as_i64) {
            c.speech_channels = v as usize;
        }
        if let Some(v) = j.get("reference_embeddings").and_then(Json::as_i64) {
            c.reference_embeddings = v as usize;
        }
        if let Some(v) = j.get("rope_interpolate_factor").and_then(Json::as_f64) {
            c.rope_interpolate_factor = v as f32;
        }
        c
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads.max(1)
    }

    /// FFN width rounded up to a multiple of 256 (`10880 -> 11008`) so every `fc2` down-projection
    /// executes on WebGPU cooperative-matrix tensor cores with zero-padded tail channels.
    pub fn ffn_padded(&self) -> usize {
        self.ffn_hidden_size.next_multiple_of(256)
    }
}

/// Maps new NeoX head-dim index `new_d` (`0..head_dim`) back to old per-axis split-half index `old_d`.
/// For `head_dim = 128`, axes are `(wt=32, wy=48, wx=48)` with half-widths `(16, 24, 24)`:
/// - `new [0..16]`   <- `old [0..16]`   (T first half)
/// - `new [16..40]`  <- `old [32..56]`  (Y first half)
/// - `new [40..64]`  <- `old [80..104]` (X first half)
/// - `new [64..80]`  <- `old [16..32]`  (T second half)
/// - `new [80..104]` <- `old [56..80]`  (Y second half)
/// - `new [104..128]`<- `old [104..128]`(X second half)
pub fn neox_head_perm(head_dim: usize) -> Vec<usize> {
    let wt = head_dim / 4;
    let wy = 3 * head_dim / 8;
    let wx = head_dim - wt - wy;
    let (ht, hy, hx) = (wt / 2, wy / 2, wx / 2);
    let mut perm = Vec::with_capacity(head_dim);
    // First halves: T_lo, Y_lo, X_lo
    for i in 0..ht {
        perm.push(i);
    }
    for i in 0..hy {
        perm.push(wt + i);
    }
    for i in 0..hx {
        perm.push(wt + wy + i);
    }
    // Second halves: T_hi, Y_hi, X_hi
    for i in 0..ht {
        perm.push(ht + i);
    }
    for i in 0..hy {
        perm.push(wt + hy + i);
    }
    for i in 0..hx {
        perm.push(wt + wy + hx + i);
    }
    perm
}

/// Build row permutation `row_order[new_row] = old_row` that simultaneously:
/// 1. De-interleaves `[heads, 3, head_dim]` into `[3, heads, head_dim]` (Q, K, V blocks)
/// 2. Applies `neox_head_perm(head_dim)` to Q and K (leaving V untouched!).
pub fn qkv_deinterleave_perm(heads: usize, head_dim: usize) -> Vec<usize> {
    let hp = neox_head_perm(head_dim);
    let hidden = heads * head_dim;
    let mut order = Vec::with_capacity(3 * hidden);
    // Q block (slot 0)
    for h in 0..heads {
        for &old_d in &hp {
            order.push((h * 3) * head_dim + old_d);
        }
    }
    // K block (slot 1)
    for h in 0..heads {
        for &old_d in &hp {
            order.push((h * 3 + 1) * head_dim + old_d);
        }
    }
    // V block (slot 2, unpermuted)
    for h in 0..heads {
        for d in 0..head_dim {
            order.push((h * 3 + 2) * head_dim + d);
        }
    }
    order
}

/// Build NeoX `(sin, cos)` table (`[tokens, head_dim]`) for Vidu-S3 3D video RoPE (`mode = "exp2"`).
/// `grids`: sequence of `(frames, height, width)` grids; `start`: starting frame index;
/// `pinned`: if true, temporal coordinate stays `0` (used for reference images).
pub fn build_video_rope_table(
    grids: &[(usize, usize, usize)],
    start: usize,
    head_dim: usize,
    pinned: bool,
    mode_exp: bool,
) -> Vec<f32> {
    let wt = head_dim / 4;
    let wy = 3 * head_dim / 8;
    let wx = head_dim - wt - wy;
    let (ht, hy, hx) = (wt / 2, wy / 2, wx / 2);
    let freq = |idx: usize, width: usize| -> f32 {
        if mode_exp {
            ((-2.0 * idx as f64 / width as f64) * 256.0f64.ln()).exp() as f32
        } else {
            ((-16.0 * idx as f32) / width as f32).exp2()
        }
    };
    let ft: Vec<f32> = (0..ht).map(|i| freq(i, wt)).collect();
    let fy: Vec<f32> = (0..hy).map(|i| freq(i, wy)).collect();
    let fx: Vec<f32> = (0..hx).map(|i| freq(i, wx)).collect();

    let total_tokens: usize = grids.iter().map(|&(f, h, w)| f * h * w).sum();
    let mut table = Vec::with_capacity(total_tokens * head_dim);
    let mut frame_base = start;
    for &(frames, height, width) in grids {
        for f in 0..frames {
            let t_pos = if pinned { 0.0f32 } else { (frame_base + f) as f32 };
            for y in 0..height {
                let y_pos = y as f32;
                for x in 0..width {
                    let x_pos = x as f32;
                    for &fr in &ft {
                        let a = t_pos * fr;
                        table.push(a.sin());
                        table.push(a.cos());
                    }
                    for &fr in &fy {
                        let a = y_pos * fr;
                        table.push(a.sin());
                        table.push(a.cos());
                    }
                    for &fr in &fx {
                        let a = x_pos * fr;
                        table.push(a.sin());
                        table.push(a.cos());
                    }
                }
            }
        }
        frame_base += frames;
    }
    table
}

/// Build NeoX `(sin, cos)` table (`[tokens, head_dim]`) for Vidu-S3 audio temporal RoPE:
/// rotates the first `head_dim / 4` (32) dims (pairs `0..16`) at `pos = (start + t) / interpolation`,
/// and sets `(sin = 0, cos = 1)` for pairs `16..64` (identity on remaining dims).
pub fn build_audio_rope_table(
    start: usize,
    tokens: usize,
    head_dim: usize,
    interpolation: f32,
    mode_exp: bool,
) -> Vec<f32> {
    let wt = head_dim / 4;
    let ht = wt / 2;
    let half_hd = head_dim / 2;
    let inv_interp = 1.0 / interpolation;
    let ft: Vec<f32> = (0..ht)
        .map(|i| {
            if mode_exp {
                ((-2.0 * i as f64 / wt as f64) * 256.0f64.ln()).exp() as f32
            } else {
                ((-16.0 * i as f32) / wt as f32).exp2()
            }
        })
        .collect();
    let mut table = Vec::with_capacity(tokens * head_dim);
    for t in 0..tokens {
        let pos = (start + t) as f32 * inv_interp;
        for &fr in &ft {
            let a = pos * fr;
            table.push(a.sin());
            table.push(a.cos());
        }
        for _ in ht..half_hd {
            table.push(0.0); // sin
            table.push(1.0); // cos
        }
    }
    table
}

/// Sinusoidal timestep embedding (`layers.py:28-42`) evaluated on CPU once at load time.
pub fn timestep_embedding_cpu(index: &StIndex, time: f32) -> Result<Vec<f32>> {
    let mut feats = vec![0.0f32; 256];
    let log_base = 10_000.0f64.ln();
    for i in 0..128 {
        let freq = (-log_base * (i as f64) / 128.0).exp() as f32;
        let phase = (time * 1000.0) * freq;
        feats[i] = phase.cos();
        feats[128 + i] = phase.sin();
    }
    let mut h = host_linear_f32(index, "timestep_embed.linear1", &feats)?;
    for v in &mut h {
        *v = *v / (1.0 + (-*v).exp());
    }
    host_linear_f32(index, "timestep_embed.linear2", &h)
}

/// Evaluate AdaLN (`layers.py:45-54`) -> `(attn_scale_minus1, attn_gate, mlp_scale_minus1, mlp_gate)`
/// stored as `[4 * hidden]` ready for `norm_mod_rows` (`1 + mod`) and `add_gated_rows`.
fn compute_adaln_mods(index: &StIndex, prefix: &str, t_emb: &[f32], hidden: usize) -> Result<Vec<f32>> {
    let silu_t: Vec<f32> = t_emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    let mut raw = host_linear_f32(index, &format!("{prefix}.modulate_proj"), &silu_t)?;
    if raw.len() != 4 * hidden {
        candle_core::bail!("{prefix}.modulate_proj: expected {} outputs, got {}", 4 * hidden, raw.len());
    }
    // `raw[0..h]` is `attn_scale` (norm_mod_rows adds 1 automatically!)
    // `raw[h..2h]` is `attn_gate` -> apply `tanh`
    // `raw[2h..3h]` is `mlp_scale` (norm_mod_rows adds 1 automatically!)
    // `raw[3h..4h]` is `mlp_gate` -> apply `tanh`
    for v in &mut raw[hidden..2 * hidden] {
        *v = v.tanh();
    }
    for v in &mut raw[3 * hidden..4 * hidden] {
        *v = v.tanh();
    }
    Ok(raw)
}

/// Deterministic Box-Muller standard normal generator (seeded xorshift64* -> pairs of N(0,1)).
pub struct SimpleRng {
    state: u64,
    spare: Option<f32>,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1), spare: None }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_1DD1)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }

    pub fn randn(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_normal()).collect()
    }
}

#[cfg(feature = "webgpu")]
struct DenseBlockGpu {
    x_qkv: ViduMat,
    a_qkv: ViduMat,
    c_qkv: ViduMat,
    x_proj: ViduMat,
    a_proj: ViduMat,
    c_proj: Option<ViduMat>,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    a_q_norm: DeviceVec,
    a_k_norm: DeviceVec,
    c_q_norm: DeviceVec,
    c_k_norm: DeviceVec,
    x_mlp_fc1: ViduMat,
    x_mlp_fc2: ViduMat,
    a_mlp_fc1: ViduMat,
    a_mlp_fc2: ViduMat,
    c_mlp_fc1: Option<ViduMat>,
    c_mlp_fc2: Option<ViduMat>,
    /// Precomputed `[4 steps, 4 * hidden]` (`attn_scale_m1, attn_gate, mlp_scale_m1, mlp_gate`).
    x_mods: [DeviceVec; 4],
    a_mod: DeviceVec,
    c_mod: DeviceVec,
    /// Optional permuted reference identity embeddings `[num_refs, head_dim]` repeated across heads (`[num_refs, hidden]`).
    r_embed_heads: Option<Vec<DeviceVec>>,
}

#[cfg(feature = "webgpu")]
#[derive(Clone)]
struct KvPair {
    k: DeviceVec, // unrotated raw K [tokens, hidden] (or FP16 words [tokens, hidden/2])
    v: DeviceVec, // V [tokens, hidden] (or FP16 words [tokens, hidden/2])
    tokens: usize,
}

#[cfg(feature = "webgpu")]
struct LayerConditions {
    ref_kv: Option<KvPair>, // already rotated + r_embed added
    audio_kv: KvPair,       // already rotated
    caption_kv: KvPair,     // unrotated
}

#[cfg(feature = "webgpu")]
struct ChunkKv {
    video_tokens: usize,
    audio_tokens: usize,
    video: Vec<KvPair>, // 24 layers when non-persistent; empty when owned by PersistentKv
    audio: Vec<KvPair>, // 24 layers when non-persistent; empty when owned by PersistentKv
}

/// Rolling history slot resident in `PersistentKv::layers[li]` (or `audio_layers[li]`).
/// V lives permanently inside the persistent KV buffer with zero copies; only unrotated FP16 K
/// (`k_raw`) is kept for re-rotation when the rolling window shifts.
#[cfg(feature = "webgpu")]
struct RingSlot {
    slot: usize,
    k_raw: Vec<DeviceVec>,
    tokens: usize,
    rope_frame_start: Option<usize>,
}

/// Persistent per-layer halved KV cache (`24` video + `24` audio buffers) using permutation-invariant
/// dense layouts:
/// - Video: `[cur_video (3*S) | audio (25) | sink0 (1*S) | (sink1 (3*S)) | (hist_ring[0..n_ring]) | cap | ref]`
/// - Audio: `[cur_audio (25) | sink0 (8) | (sink1 (25)) | (audio_ring[0..n_ring]) | cap]`
/// Eliminates all steady-state `hist_v` copies, `sink0`/`sink1` re-rotations, `cap` rewrites, and
/// ~600 legacy audio dispatches per chunk.
#[cfg(feature = "webgpu")]
struct PersistentKv {
    kv_pad_rows: usize,
    layers: Vec<DeviceVec>,
    audio_kv_pad_rows: usize,
    audio_layers: Vec<DeviceVec>,
    sink1_written: bool,
    ring_slots: Vec<RingSlot>,
    audio_ring_slots: Vec<RingSlot>,
    cap_written_at: Option<(usize, String)>,
    audio_cap_written_at: Option<(usize, String)>,
}

/// Minimal scratch set for the fused `head_dim = 128` halved-KV DiT path (reused identically across
/// steady-state chunks so `keep_groups(true)` achieves ~99% bind-group cache hits for both audio & video).
#[cfg(feature = "webgpu")]
struct FusedVideoScratch {
    v_tokens: usize,
    v_tokens_pad: usize,
    att_len: usize,
    a_att_len: usize,
    v_dev: DeviceVec,
    v_lin: DeviceVec,
    x: DeviceVec,
    x_in: DeviceVec,
    qkv: DeviceVec,
    q16: DeviceVec,
    att: DeviceVec,
    proj_out: DeviceVec,
    f1: DeviceVec,
    act: DeviceVec,
    x16_h: Option<DeviceVec>,
    x16_ff: Option<DeviceVec>,
    out_dev: DeviceVec,
    // Audio branch scratch (25 tokens):
    a_raw: DeviceVec,
    a_lin: DeviceVec,
    a_state: DeviceVec,
    a_in: DeviceVec,
    aqkv: DeviceVec,
    a_q16: DeviceVec,
    a_att: DeviceVec,
    a_proj_out: DeviceVec,
    a_f1: DeviceVec,
    a_act: DeviceVec,
    a_x16_h: Option<DeviceVec>,
    a_x16_ff: Option<DeviceVec>,
}

#[cfg(feature = "webgpu")]
struct VideoScratch {
    v_lin: DeviceVec,
    x: DeviceVec,
    x_in: DeviceVec,
    qkv: DeviceVec,
    q_raw: DeviceVec,
    q: DeviceVec,
    k_in: DeviceVec,
    k_rot: DeviceVec,
    proj_out: DeviceVec,
    norm_out: DeviceVec,
    f1: DeviceVec,
    act: DeviceVec,
    kv_buf: DeviceVec,
    att: DeviceVec,
    hk_cat: Option<DeviceVec>,
    k_scratch: DeviceVec,
    v_scratch: DeviceVec,
    out_dev: DeviceVec,
    total_kv: usize,
    use_halved_kv: bool,
}

/// Pre-rotated FP16 history K + pre-halved condition K/V computed ONCE per chunk and reused
/// across all 3 Euler denoising steps (eliminates 2/3 of history RoPE + FP16 packing traffic).
#[cfg(feature = "webgpu")]
struct PreparedHalfKv {
    hist_k: Vec<DeviceVec>,
    ref_kv: Vec<Option<(DeviceVec, DeviceVec, usize)>>,
    audio_kv: Vec<(DeviceVec, DeviceVec, usize)>,
    cap_kv: Vec<(DeviceVec, DeviceVec, usize)>,
}

/// Vidu-S3 Avatar Mini Dense Backbone resident on WebGPU.
#[cfg(feature = "webgpu")]
pub struct ViduS3AvatarBackbone {
    gpu: ggml_rs_wgpu::WgpuBackend,
    pub cfg: BackboneConfig,
    pub quant: CheckpointQuant,
    use_halved_kv: bool,
    patch_linear: ViduMat,
    patch_norm: DeviceVec,
    a_linear: ViduMat,
    a_norm: DeviceVec,
    c_proj: ViduMat,
    blocks: Vec<DenseBlockGpu>,
    final_scales: [DeviceVec; 4], // `[hidden]` scale - 1 for each timestep
    final_linear: ViduMat,
    ones_h: DeviceVec,
    // Session streaming state:
    cache: Vec<ChunkKv>,
    cached_prompt_key: Option<String>,
    cached_caption_kv: Vec<KvPair>,
    cached_caption_kv_half: Vec<(DeviceVec, DeviceVec, usize)>,
    /// Dedicated zero-tail-padded FP16 KV attention scratch buffer (`(kv_pad_elems, total_kv, buf)`).
    video_kv_buf: Option<(usize, usize, DeviceVec)>,
    /// Persistent per-layer halved KV cache (active on >=24 GB GPUs with coop16 + hd=128).
    persistent_kv: Option<PersistentKv>,
    /// Reused fused DiT scratch buffers (stable wgpu::Buffer handles for `keep_groups(true)`).
    fused_scratch: Option<FusedVideoScratch>,
    /// Cached GPU RoPE tables (eliminates per-chunk CPU sin/cos + 5 MB uploads at steady state).
    cached_v_rope: Option<(usize, usize, usize, usize, DeviceVec)>,
    cached_h_rope: Option<(usize, usize, usize, DeviceVec)>,
    cached_a_rope: Option<(usize, usize, DeviceVec, Option<DeviceVec>)>,
    /// Zero-churn GPU buffer recycling pool (eliminates WDDM/Vulkan alloc fragmentation at steady state).
    pool: VecPool,
    chunk_index: usize,
    grid: Option<(usize, usize)>,
    rng: SimpleRng,
    pub approx_bytes: u64,
}

#[cfg(feature = "webgpu")]
impl ViduS3AvatarBackbone {
    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let cfg = BackboneConfig::load(path);
        let index = if path.is_dir() {
            StIndex::open(path)
        } else {
            StIndex::open_file(path)
        }
        .map_err(candle_core::Error::wrap)?;
        let quant = detect_quant(&index);
        let h = cfg.hidden_size;
        let heads = cfg.num_heads;
        let hd = cfg.head_dim();
        let hp = neox_head_perm(hd);
        let qkv_perm = qkv_deinterleave_perm(heads, hd);

        let upload_vec = |vals: &[f32]| -> DeviceVec {
            let dv = gpu.vec(vals.len());
            gpu.upload(&dv, vals);
            dv
        };
        let load_norm_perm = |key: &str| -> Result<DeviceVec> {
            let (vals, _) = read_f32(&index, key)?;
            if vals.len() != hd {
                candle_core::bail!("{key}: expected len {hd}, got {}", vals.len());
            }
            let pvals: Vec<f32> = hp.iter().map(|&old| vals[old]).collect();
            Ok(upload_vec(&pvals))
        };

        // Precompute timestep embeddings once on CPU (4 timesteps: 0.0, 0.75, 0.953125, 1.0).
        let has_prebaked_mods = index.get("vidu_blocks.0.x_modulation_offset.weight").is_some();
        let t_embs: Option<Vec<Vec<f32>>> = if !has_prebaked_mods {
            let mut v = Vec::with_capacity(4);
            for &t in &AVATAR_TIMESTEPS {
                v.push(timestep_embedding_cpu(&index, t)?);
            }
            Some(v)
        } else {
            None
        };

        let patch_linear = ViduMat::load(&index, &gpu, "patch_embed.0", false, true)?;
        let (pn, _) = read_f32(&index, "patch_embed.1.weight")?;
        let patch_norm = upload_vec(&pn);

        let a_linear = ViduMat::load(&index, &gpu, "a_embed.0", false, true)?;
        let (an, _) = read_f32(&index, "a_embed.1.weight")?;
        let a_norm = upload_vec(&an);

        let c_proj = ViduMat::load(&index, &gpu, "c_embed.y_proj", false, false)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let mut approx_bytes = patch_linear.approx_bytes + a_linear.approx_bytes + c_proj.approx_bytes;

        for i in 0..cfg.num_layers {
            let bp = format!("vidu_blocks.{i}");
            let ap = format!("{bp}.self_attention");
            let last = i + 1 == cfg.num_layers;

            // Load QKV (fused `x_qkv` in GensPI/locraft, or split `q_proj`/`k_proj`/`v_proj` in DeepBeepMeep).
            let load_qkv_branch = |fused_name: &str, split_prefix: &str| -> Result<ViduMat> {
                let fkey = format!("{ap}.{fused_name}");
                if index.get(&format!("{fkey}.weight")).is_some() {
                    ViduMat::load_reordered(&index, &gpu, &fkey, &qkv_perm, true, false)
                } else {
                    // DeepBeepMeep split projections: `[heads, hd]` each -> permute Q & K, keep V, concat.
                    let qk_order: Vec<usize> = (0..heads).flat_map(|hi| hp.iter().map(move |&old| hi * hd + old)).collect();
                    let mut all = Vec::with_capacity(3 * h * h);
                    for (name, permute) in [
                        (format!("{ap}.{split_prefix}q_proj"), true),
                        (format!("{ap}.{split_prefix}k_proj"), true),
                        (format!("{ap}.{split_prefix}v_proj"), false),
                    ] {
                        let wkey = format!("{name}.weight");
                        let raw = if let Some(t) = oaiy_media::common::comfy_quant::load(&index, &wkey, &candle_core::Device::Cpu, candle_core::DType::F32)? {
                            t.flatten_all()?.to_vec1::<f32>()?
                        } else {
                            read_f32(&index, &wkey)?.0
                        };
                        if permute {
                            for &old_r in &qk_order {
                                all.extend_from_slice(&raw[old_r * h..(old_r + 1) * h]);
                            }
                        } else {
                            all.extend_from_slice(&raw);
                        }
                    }
                    ViduMat::from_f32_parts(&gpu, &all, None, 3 * h, h, true, false)
                }
            };

            let x_qkv = load_qkv_branch("x_qkv", "")?;
            let a_qkv = load_qkv_branch("a_qkv", "a_")?;
            let c_qkv = load_qkv_branch("c_qkv", "c_")?;
            let x_proj = ViduMat::load(&index, &gpu, &format!("{ap}.x_proj"), true, false)?;
            let a_proj = ViduMat::load(&index, &gpu, &format!("{ap}.a_proj"), true, false)?;
            let c_proj_blk = if last {
                None
            } else {
                Some(ViduMat::load(&index, &gpu, &format!("{ap}.c_proj"), true, false)?)
            };

            let ff_pad = cfg.ffn_padded();
            let x_mlp_fc1 = ViduMat::load_padded_split_n(&index, &gpu, &format!("{bp}.x_mlp.linear_fc1"), ff_pad, true)?;
            let x_mlp_fc2 = ViduMat::load_padded_k(&index, &gpu, &format!("{bp}.x_mlp.linear_fc2"), ff_pad, true)?;
            let a_mlp_fc1 = ViduMat::load_padded_split_n(&index, &gpu, &format!("{bp}.a_mlp.linear_fc1"), ff_pad, true)?;
            let a_mlp_fc2 = ViduMat::load_padded_k(&index, &gpu, &format!("{bp}.a_mlp.linear_fc2"), ff_pad, true)?;
            let (c_mlp_fc1, c_mlp_fc2) = if last {
                (None, None)
            } else {
                (
                    Some(ViduMat::load_padded_split_n(&index, &gpu, &format!("{bp}.c_mlp.linear_fc1"), ff_pad, true)?),
                    Some(ViduMat::load_padded_k(&index, &gpu, &format!("{bp}.c_mlp.linear_fc2"), ff_pad, true)?),
                )
            };

            let (x_mods, a_mod, c_mod) = if let Some(embs) = &t_embs {
                let mut xm = Vec::with_capacity(4);
                for emb in embs {
                    xm.push(upload_vec(&compute_adaln_mods(&index, &format!("{bp}.x_adamod"), emb, h)?));
                }
                let am = upload_vec(&compute_adaln_mods(&index, &format!("{bp}.a_adamod"), &embs[0], h)?);
                let cm = upload_vec(&compute_adaln_mods(&index, &format!("{bp}.c_adamod"), &embs[0], h)?);
                let arr: [DeviceVec; 4] = xm.try_into().expect("4 timesteps");
                (arr, am, cm)
            } else {
                // DeepBeepMeep pre-baked modulation offsets `[4, 4, hidden]` (already includes +1 on scales).
                let (xm_raw, _) = read_f32(&index, &format!("{bp}.x_modulation_offset.weight"))?;
                let (mut am_raw, _) = read_f32(&index, &format!("{bp}.a_modulation_offset.weight"))?;
                let (mut cm_raw, _) = read_f32(&index, &format!("{bp}.c_modulation_offset.weight"))?;
                let fix_scales = |v: &mut [f32]| {
                    for x in &mut v[0..h] {
                        *x -= 1.0;
                    }
                    for x in &mut v[2 * h..3 * h] {
                        *x -= 1.0;
                    }
                };
                fix_scales(&mut am_raw);
                fix_scales(&mut cm_raw);
                let mut xm = Vec::with_capacity(4);
                for s in 0..4 {
                    let mut slice = xm_raw[s * 4 * h..(s + 1) * 4 * h].to_vec();
                    fix_scales(&mut slice);
                    xm.push(upload_vec(&slice));
                }
                let arr: [DeviceVec; 4] = xm.try_into().expect("4 timesteps");
                (arr, upload_vec(&am_raw), upload_vec(&cm_raw))
            };

            let r_embed_heads = if index.get(&format!("{ap}.r_embed.weight")).is_some() {
                let (raw, sh) = read_f32(&index, &format!("{ap}.r_embed.weight"))?;
                let n_refs = sh[0];
                let mut out = Vec::with_capacity(n_refs);
                for r in 0..n_refs {
                    let row = &raw[r * hd..(r + 1) * hd];
                    let prow: Vec<f32> = hp.iter().map(|&old| row[old]).collect();
                    let mut rep = Vec::with_capacity(h);
                    for _ in 0..heads {
                        rep.extend_from_slice(&prow);
                    }
                    out.push(upload_vec(&rep));
                }
                Some(out)
            } else {
                None
            };

            approx_bytes += x_qkv.approx_bytes
                + a_qkv.approx_bytes
                + c_qkv.approx_bytes
                + x_proj.approx_bytes
                + a_proj.approx_bytes
                + c_proj_blk.as_ref().map_or(0, |m| m.approx_bytes)
                + x_mlp_fc1.approx_bytes
                + x_mlp_fc2.approx_bytes
                + a_mlp_fc1.approx_bytes
                + a_mlp_fc2.approx_bytes
                + c_mlp_fc1.as_ref().map_or(0, |m| m.approx_bytes)
                + c_mlp_fc2.as_ref().map_or(0, |m| m.approx_bytes);

            blocks.push(DenseBlockGpu {
                x_qkv,
                a_qkv,
                c_qkv,
                x_proj,
                a_proj,
                c_proj: c_proj_blk,
                q_norm: load_norm_perm(&format!("{ap}.q_layernorm.weight"))?,
                k_norm: load_norm_perm(&format!("{ap}.k_layernorm.weight"))?,
                a_q_norm: load_norm_perm(&format!("{ap}.a_q_layernorm.weight"))?,
                a_k_norm: load_norm_perm(&format!("{ap}.a_k_layernorm.weight"))?,
                c_q_norm: load_norm_perm(&format!("{ap}.c_q_layernorm.weight"))?,
                c_k_norm: load_norm_perm(&format!("{ap}.c_k_layernorm.weight"))?,
                x_mlp_fc1,
                x_mlp_fc2,
                a_mlp_fc1,
                a_mlp_fc2,
                c_mlp_fc1,
                c_mlp_fc2,
                x_mods,
                a_mod,
                c_mod,
                r_embed_heads,
            });
        }

        let final_scales: [DeviceVec; 4] = if let Some(embs) = &t_embs {
            let mut fs = Vec::with_capacity(4);
            for emb in embs {
                let silu_t: Vec<f32> = emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
                let sc = host_linear_f32(&index, "final_layer.adaln_modulation.1", &silu_t)?;
                fs.push(upload_vec(&sc)); // norm_mod_rows adds 1 automatically!
            }
            fs.try_into().expect("4 timesteps")
        } else {
            let (raw, _) = read_f32(&index, "final_layer.scale_offset.weight")?;
            let mut fs = Vec::with_capacity(4);
            for s in 0..4 {
                let slice: Vec<f32> = raw[s * h..(s + 1) * h].iter().map(|&v| v - 1.0).collect();
                fs.push(upload_vec(&slice));
            }
            fs.try_into().expect("4 timesteps")
        };
        let final_linear = ViduMat::load(&index, &gpu, "final_layer.linear", false, true)?;
        let ones_h = upload_vec(&vec![1.0f32; h]);

        let use_halved_kv = gpu.has_coop16() && matches!(hd, 64 | 128 | 256);
        Ok(Self {
            gpu,
            cfg,
            quant,
            use_halved_kv,
            patch_linear,
            patch_norm,
            a_linear,
            a_norm,
            c_proj,
            blocks,
            final_scales,
            final_linear,
            ones_h,
            cache: Vec::new(),
            cached_prompt_key: None,
            cached_caption_kv: Vec::new(),
            cached_caption_kv_half: Vec::new(),
            video_kv_buf: None,
            persistent_kv: None,
            fused_scratch: None,
            cached_v_rope: None,
            cached_h_rope: None,
            cached_a_rope: None,
            pool: VecPool::default(),
            chunk_index: 0,
            grid: None,
            rng: SimpleRng::new(42),
            approx_bytes,
        })
    }

    pub fn reset(&mut self) {
        self.cache.clear();
        self.cached_prompt_key = None;
        self.cached_caption_kv.clear();
        self.cached_caption_kv_half.clear();
        self.video_kv_buf = None;
        self.persistent_kv = None;
        self.fused_scratch = None;
        self.cached_v_rope = None;
        self.cached_h_rope = None;
        self.cached_a_rope = None;
        self.pool.clear();
        self.chunk_index = 0;
        self.grid = None;
        self.gpu.release_cached();
    }

    /// Prefill session with encoded portrait latent `[lh * lw, 48]`, prompt embedding `[t_cap, 3584]`,
    /// silence head audio (`[8, 64]` DAC + `[8, 768]` Wav2Vec2), and optional reference latents.
    /// Returns the head latent `[lh * lw, 48]` (for refiner/LightVAE).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        portrait_latent: &[f32],
        lh: usize,
        lw: usize,
        prompt_key: &str,
        caption_emb: &[f32],
        caption_tokens: usize,
        dac_head: &[f32],
        speech_head: &[f32],
        refs: &[(&[f32], usize, usize)],
        seed: u64,
    ) -> Result<Vec<f32>> {
        self.reset();
        self.grid = Some((lh, lw));
        self.rng = SimpleRng::new(seed);
        let spatial = lh * lw;
        if portrait_latent.len() != spatial * self.cfg.video_channels {
            candle_core::bail!("ViduS3AvatarBackbone: portrait latent size mismatch");
        }
        let audio_tokens = 8usize;
        let mut pool = VecPool::default();
        let mut cond_temps = Vec::new();
        let (conditions, new_audio) = self.prepare_conditions(
            prompt_key,
            Some((caption_emb, caption_tokens)),
            dac_head,
            speech_head,
            audio_tokens,
            refs,
            &mut pool,
            &mut cond_temps,
        )?;
        let v_rope = self.upload_rope(&mut pool, &build_video_rope_table(&[(1, lh, lw)], 0, self.cfg.head_dim(), false, false));
        let video_in = self.gpu.vec(portrait_latent.len());
        self.gpu.upload(&video_in, portrait_latent);
        let scratch = self.alloc_video_scratch(&mut pool, spatial, 0, &conditions[0], false);
        let prepared_half = if scratch.use_halved_kv {
            Some(self.prepare_half_kv(&mut pool, &conditions, 0, None, &scratch))
        } else {
            None
        };
        let new_video = self.forward_video(
            &mut pool,
            &video_in,
            spatial,
            0,
            &conditions,
            prepared_half.as_ref(),
            &v_rope,
            None,
            &scratch,
            true,
            None,
        )?;
        drop(prepared_half);
        drop(scratch);
        drop(conditions);
        drop(cond_temps);
        drop(video_in);
        drop(v_rope);
        drop(pool);
        self.push_cache(ChunkKv { video_tokens: spatial, audio_tokens, video: new_video, audio: new_audio });
        self.gpu.release_cached();
        Ok(portrait_latent.to_vec())
    }

    /// Initialize persistent per-layer halved KV caches (video + audio) on first `decode_chunk`
    /// when GPU VRAM has comfortable headroom (>= 3 GiB free beyond weights + KV buffers) and `head_dim == 128`.
    fn maybe_init_persistent_kv(
        &mut self,
        spatial: usize,
        cap_tok: usize,
        ref_tok: usize,
        h_rope: &DeviceVec,
        ah_rope: &DeviceVec,
    ) {
        if self.persistent_kv.is_some()
            || !self.use_halved_kv
            || self.cfg.head_dim() != 128
            || 3 * spatial < 16
            || self.cache.len() != 1
            || self.cache[0].video.len() != self.blocks.len()
            || self.cache[0].audio.len() != self.blocks.len()
        {
            return;
        }
        let h = self.cfg.hidden_size;
        let hh = h / 2;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let n_layers = self.blocks.len();
        let a_s0_tok = self.cache[0].audio_tokens;
        let max_base_rows = (3 + 1 + 3 + WINDOW_CHUNKS * 3) * spatial + 25;
        let cap_ref_reserve = (cap_tok + ref_tok).max(256);
        let kv_pad_rows = (max_base_rows + cap_ref_reserve).div_ceil(128) * 128;
        let audio_max_base = 25 + a_s0_tok + 25 + WINDOW_CHUNKS * 25;
        let audio_kv_pad_rows = (audio_max_base + cap_tok.max(256)).div_ceil(128) * 128;
        let need_bytes = (n_layers * (kv_pad_rows + audio_kv_pad_rows) * h * 4) as u64;
        let (used, budget) = self.gpu.usage();
        // Require >= 3 GiB headroom after weights + persistent KV caches (e.g. >= 24 GB VRAM cards).
        if budget.saturating_sub(used) < need_bytes + (3u64 << 30) {
            return;
        }
        let mut layers = Vec::with_capacity(n_layers);
        let mut audio_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let buf = self.gpu.vec(kv_pad_rows * h);
            self.gpu.zero(&buf);
            layers.push(buf);
            let abuf = self.gpu.vec(audio_kv_pad_rows * h);
            self.gpu.zero(&abuf);
            audio_layers.push(abuf);
        }
        // Populate video `sink0` (at `sink0_off = 3 * spatial + 25`) AND audio `sink0` (at `25`) ONCE.
        let sink0_off = 3 * spatial + 25;
        let a_sink0_off = 25usize;
        let ak_tmp = self.gpu.vec(a_s0_tok * h);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        for (li, (blk, (kv_buf, a_kv_buf))) in self.blocks.iter().zip(layers.iter().zip(audio_layers.iter())).enumerate() {
            let s0 = &self.cache[0].video[li];
            let ok = rec.unhalve_rope_bias_store_kv_halved(
                &s0.k,
                h_rope,
                blk.r_embed_heads.as_ref().map(|r| &r[0]),
                kv_buf,
                spatial,
                heads,
                hd,
                0,
                sink0_off,
            );
            if !ok {
                // Backend lacks 32-lane subgroup fused kernel: fall back cleanly.
                drop(rec);
                return;
            }
            rec.store_rows(&s0.v, kv_buf, spatial, hh, sink0_off, h, hh);

            let a0 = &self.cache[0].audio[li];
            rec.copy(&a0.k, 0, &ak_tmp, 0, a_s0_tok * h);
            rec.rope_rows(&ak_tmp, a_s0_tok, heads, hd, ah_rope, true);
            rec.store_rows_halved(&ak_tmp, a_kv_buf, a_s0_tok, h, a_sink0_off, 2 * h, 0);
            rec.store_rows_halved(&a0.v, a_kv_buf, a_s0_tok, h, a_sink0_off, 2 * h, h);
        }
        rec.send();
        drop(ak_tmp);
        // Release prefill K/V buffers immediately (~220 MB freed); persistent buffers now own `sink0`.
        self.cache[0].video.clear();
        self.cache[0].audio.clear();
        self.persistent_kv = Some(PersistentKv {
            kv_pad_rows,
            layers,
            audio_kv_pad_rows,
            audio_layers,
            sink1_written: false,
            ring_slots: Vec::with_capacity(WINDOW_CHUNKS),
            audio_ring_slots: Vec::with_capacity(WINDOW_CHUNKS),
            cap_written_at: None,
            audio_cap_written_at: None,
        });
    }

    /// Grow `persistent_kv` video or audio buffers cleanly if `set_prompt` / `set_references`
    /// increased `total_kv` or `total_a_kv` past their padded capacities.
    fn ensure_persistent_kv_capacity(
        &mut self,
        total_kv: usize,
        hist_end: usize,
        total_a_kv: usize,
        a_hist_end: usize,
    ) {
        let Some(pkv) = self.persistent_kv.as_mut() else {
            return;
        };
        let h = self.cfg.hidden_size;
        let need_pad = total_kv.div_ceil(128) * 128;
        if need_pad > pkv.kv_pad_rows {
            let mut new_layers = Vec::with_capacity(pkv.layers.len());
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            for old in &pkv.layers {
                let nb = self.gpu.vec(need_pad * h);
                self.gpu.zero(&nb);
                if hist_end > 0 {
                    rec.copy(old, 0, &nb, 0, hist_end * h);
                }
                new_layers.push(nb);
            }
            rec.send();
            pkv.layers = new_layers;
            pkv.kv_pad_rows = need_pad;
            pkv.cap_written_at = None;
        }
        let need_a_pad = total_a_kv.div_ceil(128) * 128;
        if need_a_pad > pkv.audio_kv_pad_rows {
            let mut new_a = Vec::with_capacity(pkv.audio_layers.len());
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            for old in &pkv.audio_layers {
                let nb = self.gpu.vec(need_a_pad * h);
                self.gpu.zero(&nb);
                if a_hist_end > 0 {
                    rec.copy(old, 0, &nb, 0, a_hist_end * h);
                }
                new_a.push(nb);
            }
            rec.send();
            pkv.audio_layers = new_a;
            pkv.audio_kv_pad_rows = need_a_pad;
            pkv.audio_cap_written_at = None;
        }
    }

    fn get_or_build_v_rope(&mut self, frames: usize, lh: usize, lw: usize, start: usize) -> DeviceVec {
        if let Some((f, h0, w0, s0, ref buf)) = self.cached_v_rope {
            if f == frames && h0 == lh && w0 == lw && s0 == start {
                return buf.clone();
            }
        }
        let table = build_video_rope_table(&[(frames, lh, lw)], start, self.cfg.head_dim(), false, false);
        let dv = self.gpu.vec(table.len().max(1));
        if !table.is_empty() {
            self.gpu.upload(&dv, &table);
        }
        self.cached_v_rope = Some((frames, lh, lw, start, dv.clone()));
        dv
    }

    fn get_or_build_h_rope(&mut self, history_frames: usize, lh: usize, lw: usize) -> DeviceVec {
        if let Some((hf, h0, w0, ref buf)) = self.cached_h_rope {
            if hf == history_frames && h0 == lh && w0 == lw {
                return buf.clone();
            }
        }
        let table = build_video_rope_table(&[(history_frames, lh, lw)], 0, self.cfg.head_dim(), false, false);
        let dv = self.gpu.vec(table.len().max(1));
        if !table.is_empty() {
            self.gpu.upload(&dv, &table);
        }
        self.cached_h_rope = Some((history_frames, lh, lw, dv.clone()));
        dv
    }

    fn get_or_build_a_rope(&mut self, history_audio: usize, audio_tokens: usize) -> (DeviceVec, Option<DeviceVec>) {
        if let Some((ha, at, ref ar, ref ahr)) = self.cached_a_rope {
            if ha == history_audio && at == audio_tokens {
                return (ar.clone(), ahr.clone());
            }
        }
        let hd = self.cfg.head_dim();
        let a_tbl = build_audio_rope_table(history_audio, audio_tokens, hd, self.cfg.rope_interpolate_factor, false);
        let a_dv = self.gpu.vec(a_tbl.len().max(1));
        if !a_tbl.is_empty() {
            self.gpu.upload(&a_dv, &a_tbl);
        }
        let ah_dv = if history_audio > 0 {
            let ah_tbl = build_audio_rope_table(0, history_audio, hd, self.cfg.rope_interpolate_factor, false);
            let dv = self.gpu.vec(ah_tbl.len().max(1));
            if !ah_tbl.is_empty() {
                self.gpu.upload(&dv, &ah_tbl);
            }
            Some(dv)
        } else {
            None
        };
        self.cached_a_rope = Some((history_audio, audio_tokens, a_dv.clone(), ah_dv.clone()));
        (a_dv, ah_dv)
    }

    fn take_or_alloc_fused_scratch(
        &mut self,
        v_tokens: usize,
        total_kv: usize,
        audio_tokens: usize,
        total_a_kv: usize,
    ) -> FusedVideoScratch {
        let h = self.cfg.hidden_size;
        let hh = h / 2;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_padded();
        let v_tokens_pad = v_tokens.div_ceil(64) * 64;
        let a_tokens_pad = audio_tokens.div_ceil(64) * 64;
        let att_len = self.gpu.attention_rows_full_out_len(v_tokens, heads, hd, total_kv);
        let a_att_len = self.gpu.attention_rows_full_out_len(audio_tokens, heads, hd, total_a_kv);
        if let Some(s) = self.fused_scratch.take() {
            if s.v_tokens == v_tokens && s.att_len >= att_len && s.a_att_len >= a_att_len {
                return s;
            }
        }
        let a_in_dim = self.cfg.dac_channels + self.cfg.speech_channels;
        let alloc_zero_x16 = |rows: usize, k: usize| -> Option<DeviceVec> {
            let words = self.gpu.x16_tiled_words(rows, k);
            if words == 0 {
                return None;
            }
            let dv = self.gpu.vec(words);
            self.gpu.upload(&dv, &vec![0.0f32; words]);
            Some(dv)
        };
        let x16_h = alloc_zero_x16(v_tokens, h);
        let x16_ff = alloc_zero_x16(v_tokens, ff);
        let a_x16_h = alloc_zero_x16(audio_tokens, h);
        let a_x16_ff = alloc_zero_x16(audio_tokens, ff);
        FusedVideoScratch {
            v_tokens,
            v_tokens_pad,
            att_len,
            a_att_len,
            v_dev: self.gpu.vec(v_tokens * self.cfg.video_channels),
            v_lin: self.gpu.vec(v_tokens * h),
            x: self.gpu.vec(v_tokens * h),
            x_in: self.gpu.vec(v_tokens * h),
            qkv: self.gpu.vec(v_tokens * 3 * h),
            q16: self.gpu.vec(v_tokens_pad * hh),
            att: self.gpu.vec(att_len),
            proj_out: self.gpu.vec(v_tokens * h),
            f1: self.gpu.vec(v_tokens * 2 * ff),
            act: self.gpu.vec(v_tokens * ff),
            x16_h,
            x16_ff,
            out_dev: self.gpu.vec(v_tokens * self.cfg.video_channels),
            a_raw: self.gpu.vec(audio_tokens * a_in_dim),
            a_lin: self.gpu.vec(audio_tokens * h),
            a_state: self.gpu.vec(audio_tokens * h),
            a_in: self.gpu.vec(audio_tokens * h),
            aqkv: self.gpu.vec(audio_tokens * 3 * h),
            a_q16: self.gpu.vec(a_tokens_pad * hh),
            a_att: self.gpu.vec(a_att_len),
            a_proj_out: self.gpu.vec(audio_tokens * h),
            a_f1: self.gpu.vec(audio_tokens * 2 * ff),
            a_act: self.gpu.vec(audio_tokens * ff),
            a_x16_h,
            a_x16_ff,
        }
    }

    /// Recompute cached per-layer caption K/V (and halved copies) when the prompt changes mid-session.
    fn recompute_caption_kv(&mut self, prompt_key: &str, caption_emb: Option<(&[f32], usize)>) -> Result<()> {
        if self.cached_prompt_key.as_deref() == Some(prompt_key)
            && self.cached_caption_kv.len() == self.cfg.num_layers
            && (!self.use_halved_kv || self.cached_caption_kv_half.len() == self.cfg.num_layers)
        {
            return Ok(());
        }
        let (emb, c_tok) = caption_emb.ok_or_else(|| err("caption embedding required when prompt changes"))?;
        let h = self.cfg.hidden_size;
        let hh = h / 2;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_padded();
        let scale = 1.0 / (hd as f32).sqrt();

        let c_in_raw = self.gpu.vec(emb.len());
        self.gpu.upload(&c_in_raw, emb);
        let c_st = self.gpu.vec(c_tok * h);
        let c_in = self.gpu.vec(c_tok * h);
        let cqkv = self.gpu.vec(c_tok * 3 * h);
        let cq_raw = self.gpu.vec(c_tok * h);
        let cq = self.gpu.vec(c_tok * h);
        let ck_raw = self.gpu.vec(c_tok * h);
        let kv = self.gpu.vec(c_tok * 2 * h);
        let att = self.gpu.vec(self.gpu.attention_rows_full_out_len(c_tok, heads, hd, c_tok));
        let cx = self.gpu.vec(c_tok * h);
        let cx_n = self.gpu.vec(c_tok * h);
        let f1 = self.gpu.vec(c_tok * 2 * ff);
        let act = self.gpu.vec(c_tok * ff);

        self.cached_caption_kv.clear();
        self.cached_caption_kv_half.clear();
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        self.c_proj.forward(rec.as_mut(), &c_in_raw, &c_st, c_tok, true);
        for blk in &self.blocks {
            let ck = self.gpu.vec(c_tok * h);
            let cv = self.gpu.vec(c_tok * h);
            rec.norm_mod_rows(&c_st, &c_in, c_tok, h, &blk.c_mod, 0, None, RowNorm::Rms, RMS_EPS);
            blk.c_qkv.forward(rec.as_mut(), &c_in, &cqkv, c_tok, false);
            rec.copy_cols(&cqkv, &cq_raw, c_tok, h, 3 * h, 0);
            rec.copy_cols(&cqkv, &ck_raw, c_tok, h, 3 * h, h);
            rec.copy_cols(&cqkv, &cv, c_tok, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&cq_raw, &blk.c_q_norm, &cq, c_tok * heads, RMS_EPS);
            rec.rmsnorm_rows(&ck_raw, &blk.c_k_norm, &ck, c_tok * heads, RMS_EPS);
            if let (Some(c_proj), Some(fc1), Some(fc2)) = (&blk.c_proj, &blk.c_mlp_fc1, &blk.c_mlp_fc2) {
                rec.store_rows(&ck, &kv, c_tok, h, 0, 2 * h, 0);
                rec.store_rows(&cv, &kv, c_tok, h, 0, 2 * h, h);
                rec.attention_rows_full(&cq, &kv, &att, c_tok, heads, heads, hd, c_tok, scale);
                c_proj.forward(rec.as_mut(), &att, &cx, c_tok, false);
                rec.rmsnorm_rows(&cx, &self.ones_h, &cx_n, c_tok, RMS_EPS);
                rec.add_gated_rows(&c_st, &cx_n, c_tok, h, &blk.c_mod, h, false);

                rec.norm_mod_rows(&c_st, &c_in, c_tok, h, &blk.c_mod, 2 * h, None, RowNorm::Rms, RMS_EPS);
                fc1.forward(rec.as_mut(), &c_in, &f1, c_tok, false);
                rec.silu_mul_split_rows(&f1, &act, c_tok);
                fc2.forward(rec.as_mut(), &act, &cx, c_tok, false);
                rec.rmsnorm_rows(&cx, &self.ones_h, &cx_n, c_tok, RMS_EPS);
                rec.add_gated_rows(&c_st, &cx_n, c_tok, h, &blk.c_mod, 3 * h, false);
            }
            if self.use_halved_kv {
                let ckh = self.gpu.vec(c_tok * hh);
                let cvh = self.gpu.vec(c_tok * hh);
                rec.halve(&ck, &ckh, 0, c_tok * h);
                rec.halve(&cv, &cvh, 0, c_tok * h);
                self.cached_caption_kv_half.push((ckh, cvh, c_tok));
            }
            self.cached_caption_kv.push(KvPair { k: ck, v: cv, tokens: c_tok });
        }
        rec.send();
        self.cached_prompt_key = Some(prompt_key.to_string());
        Ok(())
    }

    /// Compute optional 0â€“3 reference image K/V across all 24 layers (0 work when `refs` is empty).
    fn compute_ref_kv(&self, refs: &[(&[f32], usize, usize)], pool: &mut VecPool) -> Vec<KvPair> {
        if refs.is_empty() {
            return Vec::new();
        }
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_padded();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut grids = Vec::with_capacity(refs.len());
        let mut spans = Vec::with_capacity(refs.len());
        let mut flat = Vec::new();
        for &(lat, rh, rw) in refs.iter().take(3) {
            let count = rh * rw;
            grids.push((1, rh, rw));
            spans.push((flat.len() / self.cfg.video_channels, count));
            flat.extend_from_slice(lat);
        }
        let r_tok = flat.len() / self.cfg.video_channels;
        let r_raw = self.gpu.vec(flat.len());
        self.gpu.upload(&r_raw, &flat);
        let r_lin = self.gpu.vec(r_tok * h);
        let r_st = self.gpu.vec(r_tok * h);
        let r_in = self.gpu.vec(r_tok * h);
        let rqkv = self.gpu.vec(r_tok * 3 * h);
        let rq_raw = self.gpu.vec(r_tok * h);
        let rq = self.gpu.vec(r_tok * h);
        let rk_raw = self.gpu.vec(r_tok * h);
        let r_kv_buf = self.gpu.vec(r_tok * 2 * h);
        let r_att = self.gpu.vec(self.gpu.attention_rows_full_out_len(r_tok, heads, hd, r_tok));
        let rx = self.gpu.vec(r_tok * h);
        let rx_n = self.gpu.vec(r_tok * h);
        let r_f1 = self.gpu.vec(r_tok * 2 * ff);
        let r_act = self.gpu.vec(r_tok * ff);
        let rr = self.upload_rope(pool, &build_video_rope_table(&grids, 0, hd, true, false));

        let mut out = Vec::with_capacity(self.blocks.len());
        let mut ref_temps = Vec::new();
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        self.patch_linear.forward(rec.as_mut(), &r_raw, &r_lin, r_tok, false);
        rec.rmsnorm_rows(&r_lin, &self.patch_norm, &r_st, r_tok, RMS_EPS);
        for blk in &self.blocks {
            let rk = pool.take(&self.gpu, r_tok * h);
            let rv = pool.take(&self.gpu, r_tok * h);
            rec.norm_mod_rows(&r_st, &r_in, r_tok, h, &blk.x_mods[0], 0, None, RowNorm::Rms, RMS_EPS);
            blk.x_qkv.forward(rec.as_mut(), &r_in, &rqkv, r_tok, true);
            rec.copy_cols(&rqkv, &rq_raw, r_tok, h, 3 * h, 0);
            rec.copy_cols(&rqkv, &rk_raw, r_tok, h, 3 * h, h);
            rec.copy_cols(&rqkv, &rv, r_tok, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&rq_raw, &blk.q_norm, &rq, r_tok * heads, RMS_EPS);
            rec.rmsnorm_rows(&rk_raw, &blk.k_norm, &rk, r_tok * heads, RMS_EPS);
            rec.rope_rows(&rq, r_tok, heads, hd, &rr, true);
            rec.rope_rows(&rk, r_tok, heads, hd, &rr, true);
            if let Some(re) = &blk.r_embed_heads {
                for (ri, &(off, cnt)) in spans.iter().enumerate() {
                    if let Some(id_vec) = re.get(ri + 1) {
                        let sub_q = self.gpu.vec(cnt * h);
                        let sub_k = self.gpu.vec(cnt * h);
                        rec.copy(&rq, off * h, &sub_q, 0, cnt * h);
                        rec.copy(&rk, off * h, &sub_k, 0, cnt * h);
                        rec.add_bias_rows(&sub_q, id_vec, cnt, h);
                        rec.add_bias_rows(&sub_k, id_vec, cnt, h);
                        rec.copy(&sub_q, 0, &rq, off * h, cnt * h);
                        rec.copy(&sub_k, 0, &rk, off * h, cnt * h);
                        ref_temps.push(sub_q);
                        ref_temps.push(sub_k);
                    }
                }
            }
            rec.store_rows(&rk, &r_kv_buf, r_tok, h, 0, 2 * h, 0);
            rec.store_rows(&rv, &r_kv_buf, r_tok, h, 0, 2 * h, h);
            rec.attention_rows_full(&rq, &r_kv_buf, &r_att, r_tok, heads, heads, hd, r_tok, scale);
            blk.x_proj.forward(rec.as_mut(), &r_att, &rx, r_tok, true);
            rec.rmsnorm_rows(&rx, &self.ones_h, &rx_n, r_tok, RMS_EPS);
            rec.add_gated_rows(&r_st, &rx_n, r_tok, h, &blk.x_mods[0], h, false);
            rec.norm_mod_rows(&r_st, &r_in, r_tok, h, &blk.x_mods[0], 2 * h, None, RowNorm::Rms, RMS_EPS);
            blk.x_mlp_fc1.forward(rec.as_mut(), &r_in, &r_f1, r_tok, true);
            rec.silu_mul_split_rows(&r_f1, &r_act, r_tok);
            blk.x_mlp_fc2.forward(rec.as_mut(), &r_act, &rx, r_tok, true);
            rec.rmsnorm_rows(&rx, &self.ones_h, &rx_n, r_tok, RMS_EPS);
            rec.add_gated_rows(&r_st, &rx_n, r_tok, h, &blk.x_mods[0], 3 * h, false);
            out.push(KvPair { k: rk, v: rv, tokens: r_tok });
        }
        rec.send();
        drop(ref_temps);
        pool.recycle(rr);
        out
    }

    /// Generate the next 0.5-second chunk (`3` latent frames = `12` pixel frames @ 24 fps) from
    /// 25 DAC tokens (`[25, 64]`) + 25 Wav2Vec2 tokens (`[25, 768]`), reusing cached caption K/V
    /// when `prompt_key` matches the previous chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_chunk(
        &mut self,
        prompt_key: &str,
        caption_emb: Option<(&[f32], usize)>,
        dac_body: &[f32],
        speech_body: &[f32],
        refs: &[(&[f32], usize, usize)],
    ) -> Result<Vec<f32>> {
        let (lh, lw) = self
            .grid
            .ok_or_else(|| err("ViduS3AvatarBackbone requires prefill() before decode_chunk()"))?;
        let spatial = lh * lw;
        let frames = BODY_LATENT_FRAMES;
        let v_tokens = frames * spatial;
        let audio_tokens = 25usize;

        let history_frames: usize = self.cache.iter().map(|c| c.video_tokens / spatial).sum();
        let history_tokens: usize = self.cache.iter().map(|c| c.video_tokens).sum();
        let history_audio: usize = self.cache.iter().map(|c| c.audio_tokens).sum();
        let h_rope = (history_frames > 0).then(|| self.get_or_build_h_rope(history_frames, lh, lw));
        let v_rope = self.get_or_build_v_rope(frames, lh, lw, history_frames);
        let (a_rope, ah_rope) = self.get_or_build_a_rope(history_audio, audio_tokens);

        // Try initializing persistent per-layer halved KV caches (video + audio) on chunk #1.
        if self.persistent_kv.is_none() && self.chunk_index == 1 {
            if let (Some(hr), Some(ahr)) = (h_rope.as_ref(), ah_rope.as_ref()) {
                let cap_tok = caption_emb
                    .map(|(_, n)| n)
                    .unwrap_or_else(|| self.cached_caption_kv.first().map_or(0, |c| c.tokens));
                let ref_tok: usize = refs.iter().take(3).map(|&(_, rh, rw)| rh * rw).sum();
                self.maybe_init_persistent_kv(spatial, cap_tok, ref_tok, hr, ahr);
            }
        }

        let mut pool = std::mem::take(&mut self.pool);

        // Fast path: persistent per-layer halved KV caches (video + audio) + all-fused DiT kernels
        // + single unified Recorder covering audio DiT + KV prep + 3 Euler steps (+ clean_sink) + readback!
        if self.persistent_kv.is_some() {
            self.recompute_caption_kv(prompt_key, caption_emb)?;
            let ref_kvs = self.compute_ref_kv(refs, &mut pool);
            let cap_tok = self.cached_caption_kv_half.first().map_or(0, |c| c.2);
            let ref_tok = ref_kvs.first().map_or(0, |r| r.tokens);

            let a_sink0_tok = self.cache[0].audio_tokens;
            let a_sink1_off = audio_tokens + a_sink0_tok;
            let a_hist_base = a_sink1_off + audio_tokens;

            let audio_off = v_tokens;
            let sink0_off = audio_off + audio_tokens;
            let sink1_off = sink0_off + spatial;
            let hist_base = sink1_off + v_tokens;

            let (sink1_written, n_ring, target_ring_slot, target_a_slot) = {
                let pkv = self.persistent_kv.as_ref().unwrap();
                let n = pkv.ring_slots.len();
                let tgt = if n < WINDOW_CHUNKS { n } else { pkv.ring_slots[0].slot };
                let na = pkv.audio_ring_slots.len();
                let tgta = if na < WINDOW_CHUNKS { na } else { pkv.audio_ring_slots[0].slot };
                (pkv.sink1_written, n, tgt, tgta)
            };
            let hist_end = if sink1_written { hist_base + n_ring * v_tokens } else { sink1_off };
            let cap_off = hist_end;
            let ref_off = cap_off + cap_tok;
            let total_kv = ref_off + ref_tok;

            let a_hist_end = if sink1_written { a_hist_base + n_ring * audio_tokens } else { a_sink1_off };
            let a_cap_off = a_hist_end;
            let total_a_kv = a_cap_off + cap_tok;
            self.ensure_persistent_kv_capacity(total_kv, hist_end, total_a_kv, a_hist_end);

            let scratch = self.take_or_alloc_fused_scratch(v_tokens, total_kv, audio_tokens, total_a_kv);
            let a_in_dim = self.cfg.dac_channels + self.cfg.speech_channels;
            let mut a_concat = Vec::with_capacity(audio_tokens * a_in_dim);
            for t in 0..audio_tokens {
                a_concat.extend_from_slice(&dac_body[t * self.cfg.dac_channels..(t + 1) * self.cfg.dac_channels]);
                a_concat.extend_from_slice(&speech_body[t * self.cfg.speech_channels..(t + 1) * self.cfg.speech_channels]);
            }
            self.gpu.upload(&scratch.a_raw, &a_concat);
            let init_noise = self.rng.randn(v_tokens * self.cfg.video_channels);
            self.gpu.upload(&scratch.v_dev, &init_noise);

            let clean_sink = self.chunk_index < SINK_CHUNKS;
            let steady = self.cache.len() >= SINK_CHUNKS + WINDOW_CHUNKS;
            let h = self.cfg.hidden_size;
            let hh = h / 2;
            let ff = self.cfg.ffn_padded();
            let heads = self.cfg.num_heads;
            let hd = self.cfg.head_dim();
            let scale = 1.0 / (hd as f32).sqrt();
            let n_layers = self.blocks.len();
            let a_tokens_pad = audio_tokens.div_ceil(64) * 64;
            let a_dst_row = if clean_sink { a_sink1_off } else { a_hist_base + target_a_slot * audio_tokens };

            // Single unified Recorder for audio DiT + KV prep + all 3 Euler steps + optional clean_sink + readback!
            let mut rec = self.gpu.begin();
            rec.keep_groups(steady);

            // 1. Audio input embedding + 24-layer fused audio DiT & persistent KV updates.
            self.a_linear.forward(rec.as_mut(), &scratch.a_raw, &scratch.a_lin, audio_tokens, false);
            rec.rmsnorm_rows(&scratch.a_lin, &self.a_norm, &scratch.a_state, audio_tokens, RMS_EPS);

            let cap_dirty = self.persistent_kv.as_ref().unwrap().cap_written_at.as_ref()
                != Some(&(cap_off, prompt_key.to_string()));
            let a_cap_dirty = self.persistent_kv.as_ref().unwrap().audio_cap_written_at.as_ref()
                != Some(&(a_cap_off, prompt_key.to_string()));
            let mut new_audio_k: Vec<DeviceVec> = if clean_sink { Vec::new() } else { Vec::with_capacity(n_layers) };
            {
                let pkv = self.persistent_kv.as_mut().unwrap();
                for (li, blk) in self.blocks.iter().enumerate() {
                    let kv_buf = &pkv.layers[li];
                    let a_kv_buf = &pkv.audio_layers[li];

                    // Audio persistent KV prep: caption (only when dirty) + shifted rolling ring slots.
                    if a_cap_dirty && cap_tok > 0 {
                        let (ck, cv, ct) = &self.cached_caption_kv_half[li];
                        rec.store_rows(ck, a_kv_buf, *ct, hh, a_cap_off, h, 0);
                        rec.store_rows(cv, a_kv_buf, *ct, hh, a_cap_off, h, hh);
                    }
                    if let Some(ahr) = ah_rope.as_ref() {
                        for (ri, aslot) in pkv.audio_ring_slots.iter().enumerate() {
                            let desired_tok = a_sink0_tok + audio_tokens + ri * audio_tokens;
                            if aslot.rope_frame_start != Some(desired_tok) {
                                let dst_off = a_hist_base + aslot.slot * audio_tokens;
                                let ok = rec.unhalve_rope_bias_store_kv_halved(
                                    &aslot.k_raw[li],
                                    ahr,
                                    None,
                                    a_kv_buf,
                                    aslot.tokens,
                                    heads,
                                    hd,
                                    desired_tok,
                                    dst_off,
                                );
                                debug_assert!(ok);
                            }
                        }
                    }

                    // Fused audio DiT layer (25 tokens): writes cur_audio directly into `a_kv_buf[0..25]`.
                    // Uses direct `x16` tiled outputs for norm/attention/SwiGLU when quantized mats support it (0 `x-f16-tiled` calls).
                    let a_use_x16 = scratch.a_x16_h.is_some()
                        && scratch.a_x16_ff.is_some()
                        && blk.a_qkv.supports_x16()
                        && blk.a_proj.supports_x16()
                        && blk.a_mlp_fc1.supports_x16()
                        && blk.a_mlp_fc2.supports_x16();
                    if let (true, Some(ax16_h)) = (a_use_x16, scratch.a_x16_h.as_ref()) {
                        let ok = rec.norm_mod_x16_rows(&scratch.a_state, ax16_h, audio_tokens, h, &blk.a_mod, 0, None, RowNorm::Rms, RMS_EPS)
                            && blk.a_qkv.forward_x16(rec.as_mut(), ax16_h, &scratch.aqkv, audio_tokens);
                        debug_assert!(ok);
                    } else {
                        rec.norm_mod_rows(&scratch.a_state, &scratch.a_in, audio_tokens, h, &blk.a_mod, 0, None, RowNorm::Rms, RMS_EPS);
                        blk.a_qkv.forward(rec.as_mut(), &scratch.a_in, &scratch.aqkv, audio_tokens, false);
                    }
                    let ak_save = (!clean_sink).then(|| pool.take(&self.gpu, audio_tokens * hh));
                    let aok = rec.qkv_norm_rope_bias_kv_halved(
                        &scratch.aqkv,
                        &blk.a_q_norm,
                        &blk.a_k_norm,
                        &a_rope,
                        None,
                        &scratch.a_q16,
                        a_kv_buf,
                        ak_save.as_ref(),
                        audio_tokens,
                        a_tokens_pad,
                        heads,
                        hd,
                        0,
                        None,
                        RMS_EPS,
                    );
                    debug_assert!(aok);
                    if let Some(ak) = ak_save {
                        new_audio_k.push(ak);
                    }

                    // Copy rotated halved audio `[K|V]` (25 rows) straight into video `kv_buf[audio_off]`!
                    rec.copy(a_kv_buf, 0, kv_buf, audio_off * h, audio_tokens * h);

                    let a_att_x16_ok = if let (true, Some(ax16_h)) = (a_use_x16, scratch.a_x16_h.as_ref()) {
                        rec.attention_rows_full_halved_q16_x16(
                            &scratch.a_q16,
                            a_kv_buf,
                            &scratch.a_att,
                            ax16_h,
                            audio_tokens,
                            heads,
                            heads,
                            hd,
                            total_a_kv,
                            scale,
                        )
                    } else {
                        false
                    };
                    if !a_att_x16_ok {
                        let aatt = rec.attention_rows_full_halved_q16(
                            &scratch.a_q16,
                            a_kv_buf,
                            &scratch.a_att,
                            audio_tokens,
                            heads,
                            heads,
                            hd,
                            total_a_kv,
                            scale,
                        );
                        debug_assert!(aatt);
                    }
                    // Save cur_audio K+V permanently into `a_sink1_off` or `target_a_slot` via dead `aqkv`.
                    rec.copy(a_kv_buf, 0, &scratch.aqkv, 0, audio_tokens * h);
                    rec.copy(&scratch.aqkv, 0, a_kv_buf, a_dst_row * h, audio_tokens * h);
                    if a_att_x16_ok {
                        let pok = blk.a_proj.forward_x16(rec.as_mut(), scratch.a_x16_h.as_ref().unwrap(), &scratch.a_proj_out, audio_tokens);
                        debug_assert!(pok);
                    } else {
                        blk.a_proj.forward(rec.as_mut(), &scratch.a_att, &scratch.a_proj_out, audio_tokens, false);
                    }
                    let ag1 = rec.rmsnorm_add_gated_rows(&scratch.a_state, &scratch.a_proj_out, &blk.a_mod, audio_tokens, h, h, RMS_EPS);
                    debug_assert!(ag1);

                    if let (true, Some(ax16_h), Some(ax16_ff)) = (a_use_x16, scratch.a_x16_h.as_ref(), scratch.a_x16_ff.as_ref()) {
                        let mok = rec.norm_mod_x16_rows(&scratch.a_state, ax16_h, audio_tokens, h, &blk.a_mod, 2 * h, None, RowNorm::Rms, RMS_EPS)
                            && blk.a_mlp_fc1.forward_x16(rec.as_mut(), ax16_h, &scratch.a_f1, audio_tokens)
                            && rec.silu_mul_split_x16_rows(&scratch.a_f1, ax16_ff, audio_tokens, ff)
                            && blk.a_mlp_fc2.forward_x16(rec.as_mut(), ax16_ff, &scratch.a_proj_out, audio_tokens);
                        debug_assert!(mok);
                    } else {
                        rec.norm_mod_rows(&scratch.a_state, &scratch.a_in, audio_tokens, h, &blk.a_mod, 2 * h, None, RowNorm::Rms, RMS_EPS);
                        blk.a_mlp_fc1.forward(rec.as_mut(), &scratch.a_in, &scratch.a_f1, audio_tokens, false);
                        rec.silu_mul_split_rows(&scratch.a_f1, &scratch.a_act, audio_tokens);
                        blk.a_mlp_fc2.forward(rec.as_mut(), &scratch.a_act, &scratch.a_proj_out, audio_tokens, false);
                    }
                    let ag2 = rec.rmsnorm_add_gated_rows(&scratch.a_state, &scratch.a_proj_out, &blk.a_mod, audio_tokens, h, 3 * h, RMS_EPS);
                    debug_assert!(ag2);

                    // Video persistent KV prep: caption (only when dirty), optional refs, shifted ring slots.
                    if cap_dirty && cap_tok > 0 {
                        let (ck, cv, ct) = &self.cached_caption_kv_half[li];
                        rec.store_rows(ck, kv_buf, *ct, hh, cap_off, h, 0);
                        rec.store_rows(cv, kv_buf, *ct, hh, cap_off, h, hh);
                    }
                    if let Some(rkv) = ref_kvs.get(li) {
                        rec.store_rows_halved(&rkv.k, kv_buf, rkv.tokens, h, ref_off, 2 * h, 0);
                        rec.store_rows_halved(&rkv.v, kv_buf, rkv.tokens, h, ref_off, 2 * h, h);
                    }
                    if let Some(hr) = h_rope.as_ref() {
                        for (ri, rslot) in pkv.ring_slots.iter().enumerate() {
                            let desired_frame = SINK_FRAME_NUM + ri * BODY_LATENT_FRAMES;
                            if rslot.rope_frame_start != Some(desired_frame) {
                                let dst_off = hist_base + rslot.slot * v_tokens;
                                let ok = rec.unhalve_rope_bias_store_kv_halved(
                                    &rslot.k_raw[li],
                                    hr,
                                    blk.r_embed_heads.as_ref().map(|r| &r[0]),
                                    kv_buf,
                                    rslot.tokens,
                                    heads,
                                    hd,
                                    desired_frame * spatial,
                                    dst_off,
                                );
                                debug_assert!(ok);
                            }
                        }
                    }
                }
                if cap_dirty {
                    pkv.cap_written_at = Some((cap_off, prompt_key.to_string()));
                }
                if a_cap_dirty {
                    pkv.audio_cap_written_at = Some((a_cap_off, prompt_key.to_string()));
                }
                for (ri, rslot) in pkv.ring_slots.iter_mut().enumerate() {
                    rslot.rope_frame_start = Some(SINK_FRAME_NUM + ri * BODY_LATENT_FRAMES);
                }
                for (ri, aslot) in pkv.audio_ring_slots.iter_mut().enumerate() {
                    aslot.rope_frame_start = Some(a_sink0_tok + audio_tokens + ri * audio_tokens);
                }
            }

            // 2. Run 3 Euler steps (+ clean_sink pass on chunk #1) directly inside the same Recorder!
            let mut new_video_k: Vec<DeviceVec> = Vec::new();
            let layers_ref = &self.persistent_kv.as_ref().unwrap().layers;
            let mut run_pass = |rec: &mut dyn ggml_rs::ChainRecorder,
                                step: usize,
                                save_k_dst: Option<&mut Vec<DeviceVec>>,
                                copy_cur_to_row: Option<usize>,
                                euler_dt: Option<f32>| {
                self.patch_linear.forward(rec, &scratch.v_dev, &scratch.v_lin, v_tokens, false);
                rec.rmsnorm_rows(&scratch.v_lin, &self.patch_norm, &scratch.x, v_tokens, RMS_EPS);

                let mut save_k = save_k_dst;
                for (blk, kv_buf) in self.blocks.iter().zip(layers_ref.iter()) {
                    let v_use_x16 = scratch.x16_h.is_some()
                        && scratch.x16_ff.is_some()
                        && blk.x_qkv.supports_x16()
                        && blk.x_proj.supports_x16()
                        && blk.x_mlp_fc1.supports_x16()
                        && blk.x_mlp_fc2.supports_x16();
                    if let (true, Some(x16_h)) = (v_use_x16, scratch.x16_h.as_ref()) {
                        let ok = rec.norm_mod_x16_rows(&scratch.x, x16_h, v_tokens, h, &blk.x_mods[step], 0, None, RowNorm::Rms, RMS_EPS)
                            && blk.x_qkv.forward_x16(rec, x16_h, &scratch.qkv, v_tokens);
                        debug_assert!(ok);
                    } else {
                        rec.norm_mod_rows(&scratch.x, &scratch.x_in, v_tokens, h, &blk.x_mods[step], 0, None, RowNorm::Rms, RMS_EPS);
                        blk.x_qkv.forward(rec, &scratch.x_in, &scratch.qkv, v_tokens, false);
                    }

                    let k_save_buf = save_k.as_ref().map(|_| pool.take(&self.gpu, v_tokens * hh));
                    let ok = rec.qkv_norm_rope_bias_kv_halved(
                        &scratch.qkv,
                        &blk.q_norm,
                        &blk.k_norm,
                        &v_rope,
                        blk.r_embed_heads.as_ref().map(|r| &r[0]),
                        &scratch.q16,
                        kv_buf,
                        k_save_buf.as_ref(),
                        v_tokens,
                        scratch.v_tokens_pad,
                        heads,
                        hd,
                        0, // cur_video is always at row 0!
                        None,
                        RMS_EPS,
                    );
                    debug_assert!(ok);
                    if let (Some(dst), Some(kh)) = (save_k.as_deref_mut(), k_save_buf) {
                        dst.push(kh);
                    }

                    let v_att_x16_ok = if let (true, Some(x16_h)) = (v_use_x16, scratch.x16_h.as_ref()) {
                        rec.attention_rows_full_halved_q16_x16(
                            &scratch.q16,
                            kv_buf,
                            &scratch.att,
                            x16_h,
                            v_tokens,
                            heads,
                            heads,
                            hd,
                            total_kv,
                            scale,
                        )
                    } else {
                        false
                    };
                    if !v_att_x16_ok {
                        let aok = rec.attention_rows_full_halved_q16(
                            &scratch.q16,
                            kv_buf,
                            &scratch.att,
                            v_tokens,
                            heads,
                            heads,
                            hd,
                            total_kv,
                            scale,
                        );
                        debug_assert!(aok);
                    }
                    if let Some(dst_row) = copy_cur_to_row {
                        rec.copy(kv_buf, 0, &scratch.qkv, 0, v_tokens * h);
                        rec.copy(&scratch.qkv, 0, kv_buf, dst_row * h, v_tokens * h);
                    }
                    if v_att_x16_ok {
                        let pok = blk.x_proj.forward_x16(rec, scratch.x16_h.as_ref().unwrap(), &scratch.proj_out, v_tokens);
                        debug_assert!(pok);
                    } else {
                        blk.x_proj.forward(rec, &scratch.att, &scratch.proj_out, v_tokens, false);
                    }
                    let gok1 = rec.rmsnorm_add_gated_rows(&scratch.x, &scratch.proj_out, &blk.x_mods[step], v_tokens, h, h, RMS_EPS);
                    debug_assert!(gok1);

                    if let (true, Some(x16_h), Some(x16_ff)) = (v_use_x16, scratch.x16_h.as_ref(), scratch.x16_ff.as_ref()) {
                        let mok = rec.norm_mod_x16_rows(&scratch.x, x16_h, v_tokens, h, &blk.x_mods[step], 2 * h, None, RowNorm::Rms, RMS_EPS)
                            && blk.x_mlp_fc1.forward_x16(rec, x16_h, &scratch.f1, v_tokens)
                            && rec.silu_mul_split_x16_rows(&scratch.f1, x16_ff, v_tokens, ff)
                            && blk.x_mlp_fc2.forward_x16(rec, x16_ff, &scratch.proj_out, v_tokens);
                        debug_assert!(mok);
                    } else {
                        rec.norm_mod_rows(&scratch.x, &scratch.x_in, v_tokens, h, &blk.x_mods[step], 2 * h, None, RowNorm::Rms, RMS_EPS);
                        blk.x_mlp_fc1.forward(rec, &scratch.x_in, &scratch.f1, v_tokens, false);
                        rec.silu_mul_split_rows(&scratch.f1, &scratch.act, v_tokens);
                        blk.x_mlp_fc2.forward(rec, &scratch.act, &scratch.proj_out, v_tokens, false);
                    }
                    let gok2 = rec.rmsnorm_add_gated_rows(&scratch.x, &scratch.proj_out, &blk.x_mods[step], v_tokens, h, 3 * h, RMS_EPS);
                    debug_assert!(gok2);
                }

                if let Some(dt) = euler_dt {
                    rec.norm_mod_rows(&scratch.x, &scratch.x_in, v_tokens, h, &self.final_scales[step], 0, None, RowNorm::Rms, RMS_EPS);
                    self.final_linear.forward(rec, &scratch.x_in, &scratch.out_dev, v_tokens, false);
                    rec.scale_in_place(&scratch.out_dev, v_tokens * self.cfg.video_channels, dt);
                    rec.add(&scratch.v_dev, &scratch.out_dev);
                }
            };

            for step in (1..AVATAR_TIMESTEPS.len()).rev() {
                let dt = AVATAR_TIMESTEPS[step - 1] - AVATAR_TIMESTEPS[step];
                let write = !clean_sink && step == 1;
                if write {
                    new_video_k.reserve(n_layers);
                    let dst_row = hist_base + target_ring_slot * v_tokens;
                    run_pass(rec.as_mut(), step, Some(&mut new_video_k), Some(dst_row), Some(dt));
                } else {
                    run_pass(rec.as_mut(), step, None, None, Some(dt));
                }
            }
            if clean_sink {
                run_pass(rec.as_mut(), 0, None, Some(sink1_off), None);
            }

            // Single readback of denoised latent `[v_tokens, 48]` (waits for GPU completion).
            rec.read(&scratch.v_dev);
            let video = rec.finish().pop().ok_or_else(|| err("backbone latent readback failed"))?;

            // Update persistent KV state & recycle evicted ring K buffers cleanly after GPU completion!
            {
                let pkv = self.persistent_kv.as_mut().unwrap();
                if clean_sink {
                    pkv.sink1_written = true;
                } else {
                    if pkv.ring_slots.len() >= WINDOW_CHUNKS {
                        let evicted_slot = pkv.ring_slots.remove(0);
                        pool.recycle_all(evicted_slot.k_raw);
                    }
                    pkv.ring_slots.push(RingSlot {
                        slot: target_ring_slot,
                        k_raw: new_video_k,
                        tokens: v_tokens,
                        rope_frame_start: Some(history_frames),
                    });
                    if pkv.audio_ring_slots.len() >= WINDOW_CHUNKS {
                        let evicted_a = pkv.audio_ring_slots.remove(0);
                        pool.recycle_all(evicted_a.k_raw);
                    }
                    pkv.audio_ring_slots.push(RingSlot {
                        slot: target_a_slot,
                        k_raw: new_audio_k,
                        tokens: audio_tokens,
                        rope_frame_start: Some(history_audio),
                    });
                }
            }
            let _evicted = self.push_cache(ChunkKv {
                video_tokens: v_tokens,
                audio_tokens,
                video: Vec::new(),
                audio: Vec::new(),
            });

            self.fused_scratch = Some(scratch);
            for r in ref_kvs {
                pool.recycle(r.k);
                pool.recycle(r.v);
            }
            self.pool = pool;
            return Ok(video);
        }

        // Fallback path (smaller GPUs without room for persistent KV buffers, or non-coop16).
        let mut cond_temps = Vec::new();
        let (conditions, new_audio) = self.prepare_conditions(
            prompt_key,
            caption_emb,
            dac_body,
            speech_body,
            audio_tokens,
            refs,
            &mut pool,
            &mut cond_temps,
        )?;
        let init_noise = self.rng.randn(v_tokens * self.cfg.video_channels);
        let clean_sink = self.chunk_index < SINK_CHUNKS;
        let mut new_video: Vec<KvPair> = Vec::new();
        let v_dev = pool.take(&self.gpu, init_noise.len());
        self.gpu.upload(&v_dev, &init_noise);

        let scratch = self.alloc_video_scratch(&mut pool, v_tokens, history_tokens, &conditions[0], h_rope.is_some());
        let prepared_half = if scratch.use_halved_kv {
            Some(self.prepare_half_kv(&mut pool, &conditions, history_tokens, h_rope.as_ref(), &scratch))
        } else {
            None
        };

        for step in (1..AVATAR_TIMESTEPS.len()).rev() {
            let dt = AVATAR_TIMESTEPS[step - 1] - AVATAR_TIMESTEPS[step];
            let write = !clean_sink && step == 1;
            let saved = self.forward_video(
                &mut pool,
                &v_dev,
                v_tokens,
                step,
                &conditions,
                prepared_half.as_ref(),
                &v_rope,
                h_rope.as_ref(),
                &scratch,
                write,
                Some((&v_dev, dt)),
            )?;
            if write {
                new_video = saved;
            }
        }
        if clean_sink {
            new_video = self.forward_video(
                &mut pool,
                &v_dev,
                v_tokens,
                0,
                &conditions,
                prepared_half.as_ref(),
                &v_rope,
                h_rope.as_ref(),
                &scratch,
                true,
                None,
            )?;
        }

        // Single final readback of denoised latent `[v_tokens, 48]` (also syncs GPU completion!).
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        rec.read(&v_dev);
        let video = rec.finish().pop().ok_or_else(|| err("backbone latent readback failed"))?;

        let still_growing = self.cache.len() < SINK_CHUNKS + WINDOW_CHUNKS;
        let evicted = self.push_cache(ChunkKv { video_tokens: v_tokens, audio_tokens, video: new_video, audio: new_audio });

        if still_growing {
            drop(prepared_half);
            drop(scratch);
            drop(conditions);
            drop(cond_temps);
            drop(v_dev);
            drop(evicted);
            self.video_kv_buf = None;
            pool.clear();
            self.pool = pool;
            self.gpu.release_cached();
        } else {
            if let Some(prep) = prepared_half {
                pool.recycle_all(prep.hist_k);
                for r in prep.ref_kv.into_iter().flatten() {
                    pool.recycle(r.0);
                    pool.recycle(r.1);
                }
                for (ak, av, _) in prep.audio_kv {
                    pool.recycle(ak);
                    pool.recycle(av);
                }
                for (ck, cv, _) in prep.cap_kv {
                    pool.recycle(ck);
                    pool.recycle(cv);
                }
            }
            let VideoScratch {
                v_lin, x, x_in, qkv, q_raw, q, k_in, k_rot, proj_out, norm_out,
                f1, act, kv_buf, att, hk_cat, k_scratch, v_scratch, out_dev,
                total_kv, use_halved_kv,
            } = scratch;
            if use_halved_kv {
                self.video_kv_buf = Some((kv_buf.len, total_kv, kv_buf));
            } else {
                pool.recycle(kv_buf);
            }
            pool.recycle_all([
                v_lin, x, x_in, qkv, q_raw, q, k_in, k_rot, proj_out, norm_out,
                f1, act, att, k_scratch, v_scratch, out_dev,
            ]);
            if let Some(hk) = hk_cat {
                pool.recycle(hk);
            }
            for c in conditions {
                if let Some(r) = c.ref_kv {
                    pool.recycle(r.k);
                    pool.recycle(r.v);
                }
                pool.recycle(c.audio_kv.k);
                pool.recycle(c.audio_kv.v);
                drop(c.caption_kv);
            }
            pool.recycle_all(cond_temps);
            pool.recycle(v_dev);
            for chunk in evicted {
                for kv in chunk.video {
                    pool.recycle(kv.k);
                    pool.recycle(kv.v);
                }
                for kv in chunk.audio {
                    pool.recycle(kv.k);
                    pool.recycle(kv.v);
                }
            }
            self.pool = pool;
        }
        Ok(video)
    }

    fn push_cache(&mut self, chunk: ChunkKv) -> Vec<ChunkKv> {
        self.cache.push(chunk);
        let mut evicted = Vec::new();
        let max_chunks = SINK_CHUNKS + WINDOW_CHUNKS;
        if self.cache.len() > max_chunks {
            let mut trimmed = Vec::with_capacity(max_chunks);
            for c in self.cache.drain(..SINK_CHUNKS) {
                trimmed.push(c);
            }
            let drop_n = self.cache.len().saturating_sub(WINDOW_CHUNKS);
            evicted.extend(self.cache.drain(..drop_n));
            trimmed.append(&mut self.cache);
            self.cache = trimmed;
        }
        self.chunk_index += 1;
        evicted
    }

    fn upload_rope(&self, pool: &mut VecPool, table: &[f32]) -> DeviceVec {
        let dv = pool.take(&self.gpu, table.len().max(1));
        if !table.is_empty() {
            self.gpu.upload(&dv, table);
        }
        dv
    }

    /// Run `prepare_conditions` across all 24 blocks for caption (cached if unchanged!), audio,
    /// and optional 0â€“3 reference images.
    #[allow(clippy::too_many_arguments)]
    fn prepare_conditions(
        &mut self,
        prompt_key: &str,
        caption_emb: Option<(&[f32], usize)>,
        dac: &[f32],
        speech: &[f32],
        audio_tokens: usize,
        refs: &[(&[f32], usize, usize)],
        pool: &mut VecPool,
        temps: &mut Vec<DeviceVec>,
    ) -> Result<(Vec<LayerConditions>, Vec<KvPair>)> {
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_padded();
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Caption stream: reuse cached per-layer K/V if prompt hasn't changed!
        let recompute_caption = self.cached_prompt_key.as_deref() != Some(prompt_key)
            || self.cached_caption_kv.len() != self.cfg.num_layers;
        let mut cap_state: Option<(DeviceVec, usize)> = if recompute_caption {
            let (emb, c_tok) = caption_emb.ok_or_else(|| err("caption embedding required when prompt changes"))?;
            let c_in = self.gpu.vec(emb.len());
            self.gpu.upload(&c_in, emb);
            let c_h = self.gpu.vec(c_tok * h);
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            self.c_proj.forward(rec.as_mut(), &c_in, &c_h, c_tok, true);
            rec.send();
            self.cached_caption_kv.clear();
            Some((c_h, c_tok))
        } else {
            None
        };

        // 2. Audio stream: concat `[dac (64), speech (768)]` -> `a_embed` (`832 -> 4096` + RMSNorm).
        let a_in_dim = self.cfg.dac_channels + self.cfg.speech_channels;
        let mut a_concat = Vec::with_capacity(audio_tokens * a_in_dim);
        for t in 0..audio_tokens {
            a_concat.extend_from_slice(&dac[t * self.cfg.dac_channels..(t + 1) * self.cfg.dac_channels]);
            a_concat.extend_from_slice(&speech[t * self.cfg.speech_channels..(t + 1) * self.cfg.speech_channels]);
        }
        let a_raw = pool.take(&self.gpu, a_concat.len());
        self.gpu.upload(&a_raw, &a_concat);
        let a_lin_out = pool.take(&self.gpu, audio_tokens * h);
        let a_state = pool.take(&self.gpu, audio_tokens * h);
        {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            self.a_linear.forward(rec.as_mut(), &a_raw, &a_lin_out, audio_tokens, false);
            rec.rmsnorm_rows(&a_lin_out, &self.a_norm, &a_state, audio_tokens, RMS_EPS);
            rec.send();
        }
        let history_audio: usize = self.cache.iter().map(|c| c.audio_tokens).sum();
        let (a_rope, ah_rope) = self.get_or_build_a_rope(history_audio, audio_tokens);

        // 3. Optional 0â€“3 reference images -> `patch_embed` (`48 -> 4096` + RMSNorm).
        let (mut ref_state, ref_rope, ref_spans): (Option<(DeviceVec, usize)>, Option<DeviceVec>, Vec<(usize, usize)>) =
            if !refs.is_empty() {
                let mut grids = Vec::with_capacity(refs.len());
                let mut spans = Vec::with_capacity(refs.len());
                let mut flat = Vec::new();
                for &(lat, rh, rw) in refs.iter().take(3) {
                    let count = rh * rw;
                    grids.push((1, rh, rw));
                    spans.push((flat.len() / self.cfg.video_channels, count));
                    flat.extend_from_slice(lat);
                }
                let r_tok = flat.len() / self.cfg.video_channels;
                let r_raw = self.gpu.vec(flat.len());
                self.gpu.upload(&r_raw, &flat);
                let r_lin = self.gpu.vec(r_tok * h);
                let r_st = self.gpu.vec(r_tok * h);
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                self.patch_linear.forward(rec.as_mut(), &r_raw, &r_lin, r_tok, false);
                rec.rmsnorm_rows(&r_lin, &self.patch_norm, &r_st, r_tok, RMS_EPS);
                rec.send();
                let r_rope = self.upload_rope(pool, &build_video_rope_table(&grids, 0, hd, true, false));
                (Some((r_st, r_tok)), Some(r_rope), spans)
            } else {
                (None, None, Vec::new())
            };

        let mut conditions = Vec::with_capacity(self.cfg.num_layers);
        let mut new_audio_all = Vec::with_capacity(self.cfg.num_layers);

        // Hoist all loop-invariant temporary scratch buffers outside the 24-layer loop so
        // async `rec.send()` submissions reuse one buffer set instead of allocating 24x VRAM.
        let cap_tok_count = cap_state.as_ref().map_or_else(
            || self.cached_caption_kv.first().map_or(0, |c| c.tokens),
            |(_, n)| *n,
        );
        let cap_scratch = cap_state.as_ref().map(|(_, c_tok)| {
            let c_tok = *c_tok;
            (
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * 3 * h),
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * 2 * h),
                self.gpu.vec(self.gpu.attention_rows_full_out_len(c_tok, heads, hd, c_tok)),
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * h),
                self.gpu.vec(c_tok * 2 * ff),
                self.gpu.vec(c_tok * ff),
            )
        });

        let a_in = pool.take(&self.gpu, audio_tokens * h);
        let aqkv = pool.take(&self.gpu, audio_tokens * 3 * h);
        let aq_raw = pool.take(&self.gpu, audio_tokens * h);
        let aq = pool.take(&self.gpu, audio_tokens * h);
        let ak_in = pool.take(&self.gpu, audio_tokens * h);
        let total_a_kv = history_audio + audio_tokens + cap_tok_count;
        let a_kv_buf = pool.take(&self.gpu, total_a_kv * 2 * h);
        let a_att = pool.take(&self.gpu, self.gpu.attention_rows_full_out_len(audio_tokens, heads, hd, total_a_kv));
        let a_hk_cat = (history_audio > 0).then(|| pool.take(&self.gpu, history_audio * h));
        let ax = pool.take(&self.gpu, audio_tokens * h);
        let ax_n = pool.take(&self.gpu, audio_tokens * h);
        let a_f1 = pool.take(&self.gpu, audio_tokens * 2 * ff);
        let a_act = pool.take(&self.gpu, audio_tokens * ff);

        let ref_scratch = ref_state.as_ref().map(|(_, r_tok)| {
            let r_tok = *r_tok;
            (
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * 3 * h),
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * 2 * h),
                self.gpu.vec(self.gpu.attention_rows_full_out_len(r_tok, heads, hd, r_tok)),
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * h),
                self.gpu.vec(r_tok * 2 * ff),
                self.gpu.vec(r_tok * ff),
            )
        });

        // Batch 12 layers per submit (2 submits instead of 24 per chunk!).
        const COND_LAYERS_PER_SUBMIT: usize = 12;
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let mut ref_temps: Vec<DeviceVec> = Vec::new();

        for (li, blk) in self.blocks.iter().enumerate() {
            if li > 0 && li % COND_LAYERS_PER_SUBMIT == 0 {
                rec.send();
                ref_temps.clear();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }

            // --- Caption branch ---
            let cap_kv = if let (Some((ref mut c_st, c_tok)), Some((c_in, cqkv, cq_raw, cq, ck_raw, kv, att, cx, cx_n, f1, act))) =
                (&mut cap_state, &cap_scratch)
            {
                let c_tok = *c_tok;
                let ck = self.gpu.vec(c_tok * h);
                let cv = self.gpu.vec(c_tok * h);
                rec.norm_mod_rows(c_st, c_in, c_tok, h, &blk.c_mod, 0, None, RowNorm::Rms, RMS_EPS);
                blk.c_qkv.forward(rec.as_mut(), c_in, cqkv, c_tok, false);
                rec.copy_cols(cqkv, cq_raw, c_tok, h, 3 * h, 0);
                rec.copy_cols(cqkv, ck_raw, c_tok, h, 3 * h, h);
                rec.copy_cols(cqkv, &cv, c_tok, h, 3 * h, 2 * h);
                rec.rmsnorm_rows(cq_raw, &blk.c_q_norm, cq, c_tok * heads, RMS_EPS);
                rec.rmsnorm_rows(ck_raw, &blk.c_k_norm, &ck, c_tok * heads, RMS_EPS);
                if let (Some(c_proj), Some(fc1), Some(fc2)) = (&blk.c_proj, &blk.c_mlp_fc1, &blk.c_mlp_fc2) {
                    rec.store_rows(&ck, kv, c_tok, h, 0, 2 * h, 0);
                    rec.store_rows(&cv, kv, c_tok, h, 0, 2 * h, h);
                    rec.attention_rows_full(cq, kv, att, c_tok, heads, heads, hd, c_tok, scale);
                    c_proj.forward(rec.as_mut(), att, cx, c_tok, false);
                    rec.rmsnorm_rows(cx, &self.ones_h, cx_n, c_tok, RMS_EPS);
                    rec.add_gated_rows(c_st, cx_n, c_tok, h, &blk.c_mod, h, false);

                    rec.norm_mod_rows(c_st, c_in, c_tok, h, &blk.c_mod, 2 * h, None, RowNorm::Rms, RMS_EPS);
                    fc1.forward(rec.as_mut(), c_in, f1, c_tok, false);
                    rec.silu_mul_split_rows(f1, act, c_tok);
                    fc2.forward(rec.as_mut(), act, cx, c_tok, false);
                    rec.rmsnorm_rows(cx, &self.ones_h, cx_n, c_tok, RMS_EPS);
                    rec.add_gated_rows(c_st, cx_n, c_tok, h, &blk.c_mod, 3 * h, false);
                }
                let pair = KvPair { k: ck, v: cv, tokens: c_tok };
                self.cached_caption_kv.push(pair.clone());
                pair
            } else {
                self.cached_caption_kv[li].clone()
            };

            // --- Audio branch ---
            let ak_raw = pool.take(&self.gpu, audio_tokens * h);
            let ak_rot = pool.take(&self.gpu, audio_tokens * h);
            let av = pool.take(&self.gpu, audio_tokens * h);

            rec.norm_mod_rows(&a_state, &a_in, audio_tokens, h, &blk.a_mod, 0, None, RowNorm::Rms, RMS_EPS);
            blk.a_qkv.forward(rec.as_mut(), &a_in, &aqkv, audio_tokens, false);
            rec.copy_cols(&aqkv, &aq_raw, audio_tokens, h, 3 * h, 0);
            rec.copy_cols(&aqkv, &ak_in, audio_tokens, h, 3 * h, h);
            rec.copy_cols(&aqkv, &av, audio_tokens, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&aq_raw, &blk.a_q_norm, &aq, audio_tokens * heads, RMS_EPS);
            rec.rmsnorm_rows(&ak_in, &blk.a_k_norm, &ak_raw, audio_tokens * heads, RMS_EPS);
            rec.copy(&ak_raw, 0, &ak_rot, 0, audio_tokens * h);
            rec.rope_rows(&aq, audio_tokens, heads, hd, &a_rope, true);
            rec.rope_rows(&ak_rot, audio_tokens, heads, hd, &a_rope, true);

            // Assemble audio attention K/V: [history_audio (re-rotated), current_audio, caption].
            let mut row_off = 0usize;
            if let (Some(ahr), Some(hk_cat)) = (&ah_rope, &a_hk_cat) {
                let mut h_off = 0usize;
                for chunk in &self.cache {
                    let ckv = &chunk.audio[li];
                    rec.copy(&ckv.k, 0, hk_cat, h_off * h, ckv.tokens * h);
                    rec.store_rows(&ckv.v, &a_kv_buf, ckv.tokens, h, row_off + h_off, 2 * h, h);
                    h_off += ckv.tokens;
                }
                rec.rope_rows(hk_cat, history_audio, heads, hd, ahr, true);
                rec.store_rows(hk_cat, &a_kv_buf, history_audio, h, row_off, 2 * h, 0);
                row_off += history_audio;
            }
            rec.store_rows(&ak_rot, &a_kv_buf, audio_tokens, h, row_off, 2 * h, 0);
            rec.store_rows(&av, &a_kv_buf, audio_tokens, h, row_off, 2 * h, h);
            row_off += audio_tokens;
            rec.store_rows(&cap_kv.k, &a_kv_buf, cap_kv.tokens, h, row_off, 2 * h, 0);
            rec.store_rows(&cap_kv.v, &a_kv_buf, cap_kv.tokens, h, row_off, 2 * h, h);

            rec.attention_rows_full(&aq, &a_kv_buf, &a_att, audio_tokens, heads, heads, hd, total_a_kv, scale);
            blk.a_proj.forward(rec.as_mut(), &a_att, &ax, audio_tokens, false);
            if !rec.rmsnorm_add_gated_rows(&a_state, &ax, &blk.a_mod, audio_tokens, h, h, RMS_EPS) {
                rec.rmsnorm_rows(&ax, &self.ones_h, &ax_n, audio_tokens, RMS_EPS);
                rec.add_gated_rows(&a_state, &ax_n, audio_tokens, h, &blk.a_mod, h, false);
            }

            rec.norm_mod_rows(&a_state, &a_in, audio_tokens, h, &blk.a_mod, 2 * h, None, RowNorm::Rms, RMS_EPS);
            blk.a_mlp_fc1.forward(rec.as_mut(), &a_in, &a_f1, audio_tokens, false);
            rec.silu_mul_split_rows(&a_f1, &a_act, audio_tokens);
            blk.a_mlp_fc2.forward(rec.as_mut(), &a_act, &ax, audio_tokens, false);
            if !rec.rmsnorm_add_gated_rows(&a_state, &ax, &blk.a_mod, audio_tokens, h, 3 * h, RMS_EPS) {
                rec.rmsnorm_rows(&ax, &self.ones_h, &ax_n, audio_tokens, RMS_EPS);
                rec.add_gated_rows(&a_state, &ax_n, audio_tokens, h, &blk.a_mod, 3 * h, false);
            }

            let raw_audio = KvPair { k: ak_raw, v: av.clone(), tokens: audio_tokens };
            let audio_kv = KvPair { k: ak_rot, v: av, tokens: audio_tokens };
            new_audio_all.push(raw_audio);

            // --- Optional Reference Image branch ---
            let ref_kv = if let (Some((ref mut r_st, r_tok)), Some(rr), Some((r_in, rqkv, rq_raw, rq, rk_raw, r_kv_buf, r_att, rx, rx_n, r_f1, r_act))) =
                (&mut ref_state, &ref_rope, &ref_scratch)
            {
                let r_tok = *r_tok;
                let rk = self.gpu.vec(r_tok * h);
                let rv = self.gpu.vec(r_tok * h);

                rec.norm_mod_rows(r_st, r_in, r_tok, h, &blk.x_mods[0], 0, None, RowNorm::Rms, RMS_EPS);
                blk.x_qkv.forward(rec.as_mut(), r_in, rqkv, r_tok, true);
                rec.copy_cols(rqkv, rq_raw, r_tok, h, 3 * h, 0);
                rec.copy_cols(rqkv, rk_raw, r_tok, h, 3 * h, h);
                rec.copy_cols(rqkv, &rv, r_tok, h, 3 * h, 2 * h);
                rec.rmsnorm_rows(rq_raw, &blk.q_norm, rq, r_tok * heads, RMS_EPS);
                rec.rmsnorm_rows(rk_raw, &blk.k_norm, &rk, r_tok * heads, RMS_EPS);
                rec.rope_rows(rq, r_tok, heads, hd, rr, true);
                rec.rope_rows(&rk, r_tok, heads, hd, rr, true);
                if let Some(re) = &blk.r_embed_heads {
                    for (ri, &(off, cnt)) in ref_spans.iter().enumerate() {
                        if let Some(id_vec) = re.get(ri + 1) {
                            let sub_q = self.gpu.vec(cnt * h);
                            let sub_k = self.gpu.vec(cnt * h);
                            rec.copy(rq, off * h, &sub_q, 0, cnt * h);
                            rec.copy(&rk, off * h, &sub_k, 0, cnt * h);
                            rec.add_bias_rows(&sub_q, id_vec, cnt, h);
                            rec.add_bias_rows(&sub_k, id_vec, cnt, h);
                            rec.copy(&sub_q, 0, rq, off * h, cnt * h);
                            rec.copy(&sub_k, 0, &rk, off * h, cnt * h);
                            ref_temps.push(sub_q);
                            ref_temps.push(sub_k);
                        }
                    }
                }
                rec.store_rows(&rk, r_kv_buf, r_tok, h, 0, 2 * h, 0);
                rec.store_rows(&rv, r_kv_buf, r_tok, h, 0, 2 * h, h);
                rec.attention_rows_full(rq, r_kv_buf, r_att, r_tok, heads, heads, hd, r_tok, scale);
                blk.x_proj.forward(rec.as_mut(), r_att, rx, r_tok, true);
                rec.rmsnorm_rows(rx, &self.ones_h, rx_n, r_tok, RMS_EPS);
                rec.add_gated_rows(r_st, rx_n, r_tok, h, &blk.x_mods[0], h, false);

                rec.norm_mod_rows(r_st, r_in, r_tok, h, &blk.x_mods[0], 2 * h, None, RowNorm::Rms, RMS_EPS);
                blk.x_mlp_fc1.forward(rec.as_mut(), r_in, r_f1, r_tok, true);
                rec.silu_mul_split_rows(r_f1, r_act, r_tok);
                blk.x_mlp_fc2.forward(rec.as_mut(), r_act, rx, r_tok, true);
                rec.rmsnorm_rows(rx, &self.ones_h, rx_n, r_tok, RMS_EPS);
                rec.add_gated_rows(r_st, rx_n, r_tok, h, &blk.x_mods[0], 3 * h, false);
                Some(KvPair { k: rk, v: rv, tokens: r_tok })
            } else {
                None
            };

            conditions.push(LayerConditions { ref_kv, audio_kv, caption_kv: cap_kv });
        }
        rec.send();
        drop(ref_temps);
        temps.extend([
            a_raw, a_lin_out, a_state, a_in, aqkv, aq_raw, aq, ak_in, a_kv_buf, a_att, ax,
            ax_n, a_f1, a_act,
        ]);
        if let Some(ahk) = a_hk_cat {
            temps.push(ahk);
        }

        if recompute_caption {
            self.cached_prompt_key = Some(prompt_key.to_string());
            self.cached_caption_kv_half.clear();
            if self.use_halved_kv {
                let hh = h / 2;
                let mut hrec = self.gpu.begin();
                hrec.keep_groups(false);
                for ckv in &self.cached_caption_kv {
                    let ck = self.gpu.vec(ckv.tokens * hh);
                    let cv = self.gpu.vec(ckv.tokens * hh);
                    hrec.halve(&ckv.k, &ck, 0, ckv.tokens * h);
                    hrec.halve(&ckv.v, &cv, 0, ckv.tokens * h);
                    self.cached_caption_kv_half.push((ck, cv, ckv.tokens));
                }
                hrec.send();
            }
        }
        Ok((conditions, new_audio_all))
    }

    fn alloc_video_scratch(
        &mut self,
        pool: &mut VecPool,
        v_tokens: usize,
        history_tokens: usize,
        first_cond: &LayerConditions,
        has_h_rope: bool,
    ) -> VideoScratch {
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_padded();
        let ref_tok = first_cond.ref_kv.as_ref().map_or(0, |r| r.tokens);
        let total_kv = ref_tok
            + history_tokens
            + v_tokens
            + first_cond.audio_kv.tokens
            + first_cond.caption_kv.tokens;
        let use_halved_kv = self.use_halved_kv && v_tokens >= 16;

        let kv_buf = if use_halved_kv {
            let kv_pad = total_kv.div_ceil(128) * 128;
            let need_len = kv_pad * h;
            match self.video_kv_buf.take() {
                Some((len, prev_total, buf)) if len == need_len && prev_total == total_kv => buf,
                _ => {
                    let buf = self.gpu.vec(need_len);
                    self.gpu.zero(&buf);
                    buf
                }
            }
        } else {
            pool.take(&self.gpu, total_kv * 2 * h)
        };
        let hk_cat = (history_tokens > 0 && has_h_rope).then(|| pool.take(&self.gpu, history_tokens * h));

        VideoScratch {
            v_lin: pool.take(&self.gpu, v_tokens * h),
            x: pool.take(&self.gpu, v_tokens * h),
            x_in: pool.take(&self.gpu, v_tokens * h),
            qkv: pool.take(&self.gpu, v_tokens * 3 * h),
            q_raw: pool.take(&self.gpu, v_tokens * h),
            q: pool.take(&self.gpu, v_tokens * h),
            k_in: pool.take(&self.gpu, v_tokens * h),
            k_rot: pool.take(&self.gpu, v_tokens * h),
            proj_out: pool.take(&self.gpu, v_tokens * h),
            norm_out: pool.take(&self.gpu, v_tokens * h),
            f1: pool.take(&self.gpu, v_tokens * 2 * ff),
            act: pool.take(&self.gpu, v_tokens * ff),
            kv_buf,
            att: pool.take(&self.gpu, self.gpu.attention_rows_full_out_len(v_tokens, heads, hd, total_kv)),
            hk_cat,
            k_scratch: pool.take(&self.gpu, v_tokens * h),
            v_scratch: pool.take(&self.gpu, v_tokens * h),
            out_dev: pool.take(&self.gpu, v_tokens * self.cfg.video_channels),
            total_kv,
            use_halved_kv,
        }
    }

    /// Pre-compute per-layer rotated FP16 history K and pre-halved condition K/V once per chunk,
    /// avoiding 2/3 of redundant RoPE / r_embed / FP16 conversion work across the 3 Euler steps.
    fn prepare_half_kv(
        &self,
        pool: &mut VecPool,
        conditions: &[LayerConditions],
        history_tokens: usize,
        h_rope: Option<&DeviceVec>,
        s: &VideoScratch,
    ) -> PreparedHalfKv {
        let h = self.cfg.hidden_size;
        let hh = h / 2;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let n_layers = self.blocks.len();
        let mut hist_k = Vec::with_capacity(if history_tokens > 0 { n_layers } else { 0 });
        let mut ref_kv = Vec::with_capacity(n_layers);
        let mut audio_kv = Vec::with_capacity(n_layers);
        let mut cap_kv = Vec::with_capacity(n_layers);

        const PREP_PER_SUBMIT: usize = 12;
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        for (li, (blk, cond)) in self.blocks.iter().zip(conditions.iter()).enumerate() {
            if li > 0 && li % PREP_PER_SUBMIT == 0 {
                rec.send();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }
            if let (Some(hr), Some(hk_cat)) = (h_rope, &s.hk_cat) {
                let mut h_off = 0usize;
                for chunk in &self.cache {
                    let ckv = &chunk.video[li];
                    rec.unhalve(&ckv.k, 0, hk_cat, h_off * h, ckv.tokens * h);
                    h_off += ckv.tokens;
                }
                rec.rope_rows(hk_cat, history_tokens, heads, hd, hr, true);
                if let Some(re) = &blk.r_embed_heads {
                    rec.add_bias_rows(hk_cat, &re[0], history_tokens, h);
                }
                let hk_h = pool.take(&self.gpu, history_tokens * hh);
                rec.halve(hk_cat, &hk_h, 0, history_tokens * h);
                hist_k.push(hk_h);
            }
            let r_pair = cond.ref_kv.as_ref().map(|rkv| {
                let rk = pool.take(&self.gpu, rkv.tokens * hh);
                let rv = pool.take(&self.gpu, rkv.tokens * hh);
                rec.halve(&rkv.k, &rk, 0, rkv.tokens * h);
                rec.halve(&rkv.v, &rv, 0, rkv.tokens * h);
                (rk, rv, rkv.tokens)
            });
            ref_kv.push(r_pair);
            let ak = pool.take(&self.gpu, cond.audio_kv.tokens * hh);
            let av = pool.take(&self.gpu, cond.audio_kv.tokens * hh);
            rec.halve(&cond.audio_kv.k, &ak, 0, cond.audio_kv.tokens * h);
            rec.halve(&cond.audio_kv.v, &av, 0, cond.audio_kv.tokens * h);
            audio_kv.push((ak, av, cond.audio_kv.tokens));
            if let Some(cached) = self.cached_caption_kv_half.get(li) {
                cap_kv.push(cached.clone());
            } else {
                let ck = pool.take(&self.gpu, cond.caption_kv.tokens * hh);
                let cv = pool.take(&self.gpu, cond.caption_kv.tokens * hh);
                rec.halve(&cond.caption_kv.k, &ck, 0, cond.caption_kv.tokens * h);
                rec.halve(&cond.caption_kv.v, &cv, 0, cond.caption_kv.tokens * h);
                cap_kv.push((ck, cv, cond.caption_kv.tokens));
            }
        }
        rec.send();
        PreparedHalfKv { hist_k, ref_kv, audio_kv, cap_kv }
    }

    /// Run one full 24-layer video pass at timestep index `step` (`0..4`), optionally applying the
    /// Euler step `v_dev += dt * velocity` directly on GPU with zero CPU readback.
    #[allow(clippy::too_many_arguments)]
    fn forward_video(
        &self,
        pool: &mut VecPool,
        video_in: &DeviceVec,
        v_tokens: usize,
        step: usize,
        conditions: &[LayerConditions],
        prepared_half: Option<&PreparedHalfKv>,
        v_rope: &DeviceVec,
        h_rope: Option<&DeviceVec>,
        s: &VideoScratch,
        write_kv: bool,
        euler_update: Option<(&DeviceVec, f32)>,
    ) -> Result<Vec<KvPair>> {
        let h = self.cfg.hidden_size;
        let hh = h / 2;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let scale = 1.0 / (hd as f32).sqrt();
        let history_tokens: usize = self.cache.iter().map(|c| c.video_tokens).sum();
        let total_kv = s.total_kv;
        let halved = s.use_halved_kv;

        let mut saved_kv = if write_kv { Vec::with_capacity(self.cfg.num_layers) } else { Vec::new() };

        // Batch 12 layers per command submission (2 submits instead of 24 per Euler pass).
        const LAYERS_PER_SUBMIT: usize = 12;
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        self.patch_linear.forward(rec.as_mut(), video_in, &s.v_lin, v_tokens, false);
        rec.rmsnorm_rows(&s.v_lin, &self.patch_norm, &s.x, v_tokens, RMS_EPS);

        for (li, (blk, cond)) in self.blocks.iter().zip(conditions.iter()).enumerate() {
            if li > 0 && li % LAYERS_PER_SUBMIT == 0 {
                rec.send();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }

            let k_owned_f32;
            let k_raw: &DeviceVec = if write_kv && !self.use_halved_kv {
                k_owned_f32 = pool.take(&self.gpu, v_tokens * h);
                &k_owned_f32
            } else {
                &s.k_scratch
            };
            let v_owned_f32;
            let v_raw: &DeviceVec = if write_kv && !self.use_halved_kv {
                v_owned_f32 = pool.take(&self.gpu, v_tokens * h);
                &v_owned_f32
            } else {
                &s.v_scratch
            };

            rec.norm_mod_rows(&s.x, &s.x_in, v_tokens, h, &blk.x_mods[step], 0, None, RowNorm::Rms, RMS_EPS);
            blk.x_qkv.forward(rec.as_mut(), &s.x_in, &s.qkv, v_tokens, false);
            rec.copy_cols(&s.qkv, &s.q_raw, v_tokens, h, 3 * h, 0);
            rec.copy_cols(&s.qkv, &s.k_in, v_tokens, h, 3 * h, h);
            rec.copy_cols(&s.qkv, v_raw, v_tokens, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&s.q_raw, &blk.q_norm, &s.q, v_tokens * heads, RMS_EPS);
            if write_kv {
                rec.rmsnorm_rows(&s.k_in, &blk.k_norm, k_raw, v_tokens * heads, RMS_EPS);
                rec.copy(k_raw, 0, &s.k_rot, 0, v_tokens * h);
            } else {
                // On non-KV-writing Euler steps (3 & 2), normalize directly into `k_rot` (saves 48x 26 MB copies!).
                rec.rmsnorm_rows(&s.k_in, &blk.k_norm, &s.k_rot, v_tokens * heads, RMS_EPS);
            }
            rec.rope_rows(&s.q, v_tokens, heads, hd, v_rope, true);
            rec.rope_rows(&s.k_rot, v_tokens, heads, hd, v_rope, true);
            if let Some(re) = &blk.r_embed_heads {
                rec.add_bias_rows(&s.q, &re[0], v_tokens, h);
                rec.add_bias_rows(&s.k_rot, &re[0], v_tokens, h);
            }

            // Store both K (unrotated) and V as FP16 in the rolling KV cache (~6 GB -> ~3 GB VRAM!).
            let kv_saved_half = if write_kv && self.use_halved_kv {
                let kh = pool.take(&self.gpu, v_tokens * hh);
                let vh = pool.take(&self.gpu, v_tokens * hh);
                rec.halve(k_raw, &kh, 0, v_tokens * h);
                rec.halve(v_raw, &vh, 0, v_tokens * h);
                Some((kh, vh))
            } else {
                None
            };

            // Concatenate K/V: [references, history_video, current_video, audio, caption].
            let mut row_off = 0usize;
            if halved {
                let prep = prepared_half.expect("prepared_half when halved=true");
                if let Some((rk, rv, r_tok)) = &prep.ref_kv[li] {
                    rec.store_rows(rk, &s.kv_buf, *r_tok, hh, row_off, h, 0);
                    rec.store_rows(rv, &s.kv_buf, *r_tok, hh, row_off, h, hh);
                    row_off += *r_tok;
                }
                if history_tokens > 0 {
                    rec.store_rows(&prep.hist_k[li], &s.kv_buf, history_tokens, hh, row_off, h, 0);
                    let mut h_off = 0usize;
                    for chunk in &self.cache {
                        let ckv = &chunk.video[li];
                        rec.store_rows(&ckv.v, &s.kv_buf, ckv.tokens, hh, row_off + h_off, h, hh);
                        h_off += ckv.tokens;
                    }
                    row_off += history_tokens;
                }
                rec.store_rows_halved(&s.k_rot, &s.kv_buf, v_tokens, h, row_off, 2 * h, 0);
                if let Some((_, vh)) = &kv_saved_half {
                    rec.store_rows(vh, &s.kv_buf, v_tokens, hh, row_off, h, hh);
                } else {
                    rec.store_rows_halved(v_raw, &s.kv_buf, v_tokens, h, row_off, 2 * h, h);
                }
                row_off += v_tokens;
                let (ak, av, a_tok) = &prep.audio_kv[li];
                rec.store_rows(ak, &s.kv_buf, *a_tok, hh, row_off, h, 0);
                rec.store_rows(av, &s.kv_buf, *a_tok, hh, row_off, h, hh);
                row_off += *a_tok;
                let (ck, cv, c_tok) = &prep.cap_kv[li];
                rec.store_rows(ck, &s.kv_buf, *c_tok, hh, row_off, h, 0);
                rec.store_rows(cv, &s.kv_buf, *c_tok, hh, row_off, h, hh);

                let ok = rec.attention_rows_full_halved(
                    &s.q, &s.kv_buf, &s.att, v_tokens, heads, heads, hd, total_kv, scale,
                );
                debug_assert!(ok, "attention_rows_full_halved expected coop16 support");
            } else {
                if let Some(rkv) = &cond.ref_kv {
                    rec.store_rows(&rkv.k, &s.kv_buf, rkv.tokens, h, row_off, 2 * h, 0);
                    rec.store_rows(&rkv.v, &s.kv_buf, rkv.tokens, h, row_off, 2 * h, h);
                    row_off += rkv.tokens;
                }
                if let (Some(hr), Some(hk_cat)) = (h_rope, &s.hk_cat) {
                    let mut h_off = 0usize;
                    for chunk in &self.cache {
                        let ckv = &chunk.video[li];
                        if self.use_halved_kv {
                            rec.unhalve(&ckv.k, 0, hk_cat, h_off * h, ckv.tokens * h);
                            let tmp_v = self.gpu.vec(ckv.tokens * h);
                            rec.unhalve(&ckv.v, 0, &tmp_v, 0, ckv.tokens * h);
                            rec.store_rows(&tmp_v, &s.kv_buf, ckv.tokens, h, row_off + h_off, 2 * h, h);
                        } else {
                            rec.copy(&ckv.k, 0, hk_cat, h_off * h, ckv.tokens * h);
                            rec.store_rows(&ckv.v, &s.kv_buf, ckv.tokens, h, row_off + h_off, 2 * h, h);
                        }
                        h_off += ckv.tokens;
                    }
                    rec.rope_rows(hk_cat, history_tokens, heads, hd, hr, true);
                    if let Some(re) = &blk.r_embed_heads {
                        rec.add_bias_rows(hk_cat, &re[0], history_tokens, h);
                    }
                    rec.store_rows(hk_cat, &s.kv_buf, history_tokens, h, row_off, 2 * h, 0);
                    row_off += history_tokens;
                }
                rec.store_rows(&s.k_rot, &s.kv_buf, v_tokens, h, row_off, 2 * h, 0);
                rec.store_rows(v_raw, &s.kv_buf, v_tokens, h, row_off, 2 * h, h);
                row_off += v_tokens;
                rec.store_rows(&cond.audio_kv.k, &s.kv_buf, cond.audio_kv.tokens, h, row_off, 2 * h, 0);
                rec.store_rows(&cond.audio_kv.v, &s.kv_buf, cond.audio_kv.tokens, h, row_off, 2 * h, h);
                row_off += cond.audio_kv.tokens;
                rec.store_rows(&cond.caption_kv.k, &s.kv_buf, cond.caption_kv.tokens, h, row_off, 2 * h, 0);
                rec.store_rows(&cond.caption_kv.v, &s.kv_buf, cond.caption_kv.tokens, h, row_off, 2 * h, h);

                rec.attention_rows_full(&s.q, &s.kv_buf, &s.att, v_tokens, heads, heads, hd, total_kv, scale);
            }

            blk.x_proj.forward(rec.as_mut(), &s.att, &s.proj_out, v_tokens, false);
            if !rec.rmsnorm_add_gated_rows(&s.x, &s.proj_out, &blk.x_mods[step], v_tokens, h, h, RMS_EPS) {
                rec.rmsnorm_rows(&s.proj_out, &self.ones_h, &s.norm_out, v_tokens, RMS_EPS);
                rec.add_gated_rows(&s.x, &s.norm_out, v_tokens, h, &blk.x_mods[step], h, false);
            }

            rec.norm_mod_rows(&s.x, &s.x_in, v_tokens, h, &blk.x_mods[step], 2 * h, None, RowNorm::Rms, RMS_EPS);
            blk.x_mlp_fc1.forward(rec.as_mut(), &s.x_in, &s.f1, v_tokens, false);
            rec.silu_mul_split_rows(&s.f1, &s.act, v_tokens);
            blk.x_mlp_fc2.forward(rec.as_mut(), &s.act, &s.proj_out, v_tokens, false);
            if !rec.rmsnorm_add_gated_rows(&s.x, &s.proj_out, &blk.x_mods[step], v_tokens, h, 3 * h, RMS_EPS) {
                rec.rmsnorm_rows(&s.proj_out, &self.ones_h, &s.norm_out, v_tokens, RMS_EPS);
                rec.add_gated_rows(&s.x, &s.norm_out, v_tokens, h, &blk.x_mods[step], 3 * h, false);
            }

            if write_kv {
                let (k_store, v_store) = kv_saved_half.unwrap_or_else(|| (k_raw.clone(), v_raw.clone()));
                saved_kv.push(KvPair { k: k_store, v: v_store, tokens: v_tokens });
            }
        }

        if let Some((v_dev, dt)) = euler_update {
            // FinalLayer + in-place GPU Euler step (`v_dev += dt * velocity`), zero CPU sync!
            rec.norm_mod_rows(&s.x, &s.x_in, v_tokens, h, &self.final_scales[step], 0, None, RowNorm::Rms, RMS_EPS);
            self.final_linear.forward(rec.as_mut(), &s.x_in, &s.out_dev, v_tokens, false);
            rec.scale_in_place(&s.out_dev, v_tokens * self.cfg.video_channels, dt);
            rec.add(v_dev, &s.out_dev);
        }
        rec.send();
        Ok(saved_kv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neox_head_perm_is_bijection_and_pairs_axes() {
        let perm = neox_head_perm(128);
        assert_eq!(perm.len(), 128);
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..128).collect::<Vec<_>>());
        // Verify axis T pairs (p, p+16) -> (p, p+64)
        for p in 0..16 {
            assert_eq!(perm[p], p);
            assert_eq!(perm[p + 64], p + 16);
        }
        // Verify axis Y pairs (32+p, 56+p) -> (16+p, 80+p)
        for p in 0..24 {
            assert_eq!(perm[16 + p], 32 + p);
            assert_eq!(perm[80 + p], 56 + p);
        }
        // Verify axis X pairs (80+p, 104+p) -> (40+p, 104+p)
        for p in 0..24 {
            assert_eq!(perm[40 + p], 80 + p);
            assert_eq!(perm[104 + p], 104 + p);
        }
    }

    #[test]
    fn rope_tables_have_expected_lengths_and_unit_norm() {
        let vt = build_video_rope_table(&[(3, 4, 5)], 1, 128, false, false);
        assert_eq!(vt.len(), 3 * 4 * 5 * 128);
        for pair in vt.chunks_exact(2) {
            let n2 = pair[0] * pair[0] + pair[1] * pair[1];
            assert!((n2 - 1.0).abs() < 1e-5);
        }
        let at = build_audio_rope_table(8, 25, 128, 25.0 / 3.0, false);
        assert_eq!(at.len(), 25 * 128);
        // Trailing pairs 16..64 must be identity (sin=0, cos=1).
        for row in at.chunks_exact(128) {
            for p in 16..64 {
                assert_eq!(row[2 * p], 0.0);
                assert_eq!(row[2 * p + 1], 1.0);
            }
        }
    }
}
