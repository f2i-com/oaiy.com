//! Shared single-stream MiniMax-H3 Omni-DiT transformer on WebGPU (`MiniMax-H3` video+audio
//! and `MiniMax-H3-Image` 6-step PDD).
//!
//! Matches `stable-diffusion.cpp`'s `minimax_h3.hpp` 1:1:
//! - Auto-detects pruned curve-table (`adaln_t_table`, e.g. Unsloth GGUFs) vs unpruned
//!   `time_embedder` MLP (official diffusers / ComfyUI safetensors), two-time HyperFlow Flash
//!   (`endpoint_time_embedder` + `hyperflow_gate`), low-rank `.down`/`.up` blocks, fused `qkv_proj`
//!   vs split `q_proj`/`k_proj`/`v_proj`, and 6-step PDD `final_layer.video_out` (including
//!   automatic loading of separate official `pdd_fused_heads.safetensors`).
//! - Resident GPU blocks when VRAM allows; automatic block-by-block streaming for oversized
//!   checkpoints (e.g. BF16/Q8_0 on 24-32 GB GPUs or Q4_K_M on 8-12 GB GPUs).
//! - Query-tiled bidirectional attention and token-tiled SwiGLU MLP with power-of-two ranged
//!   tensor-core matmuls (`matmul_rows_ranged` / `matmul_f16_rows_ranged`) to prevent FP16 overflow.

use super::lora::LoraBank;
use super::{err, first, upload_vec, H3Mat, LoraScratch, MaybeLowRank};
use crate::common::residency::{Budget, Memory};
use crate::common::weights::Weights;
use crate::minimax_h3::{
    patchify_3d, pdd_head_weights, timestep_embedding, unpatchify_3d, LoraSpec,
    PackedSequenceLayout, SequenceKind,
};
use candle_core::{DType, Device, Result};
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};
use std::path::{Path, PathBuf};

const ATTN_QUERY_TILE_FALLBACK: usize = 2048;
const ATTN_QUERY_TILE_COOP: usize = 32_768;
const MLP_TOKEN_TILE_BASE: usize = 2048;
const STREAM_HEADROOM_BYTES: u64 = 3 << 30;
const WORK_TILE_MIN: usize = 1024;

fn attn_query_tile(gpu: &ggml_rs_wgpu::WgpuBackend, tokens: usize) -> usize {
    let cap = if gpu.has_coop16() { ATTN_QUERY_TILE_COOP } else { ATTN_QUERY_TILE_FALLBACK };
    tokens.min(cap).max(1)
}

/// Conservative GPU VRAM headroom `MiniMaxH3Dit::load_for_tokens` must leave free so `forward()`
/// can allocate its persistent activations (`x`, `work_h`, `qq`, `kv`), tiled scratch (`big_a`,
/// `tmp_a/b`), attention/matmul FP16 transients (`att16`, `x16`), and optional tiled LoRA scratch
/// without triggering Vulkan OOM.
///
/// Note: `WgpuBackend::has_room` already adds an extra 1 GiB driver safety margin on top.
fn forward_headroom_bytes(cfg: &DitConfig, tokens: usize, has_lora: bool, coop16: bool) -> u64 {
    if tokens == 0 {
        return STREAM_HEADROOM_BYTES;
    }
    let t = tokens as u64;
    let h = cfg.hidden_size as u64;
    let inner = cfg.inner_dim().max(cfg.hidden_size) as u64;
    let ff = cfg.ffn_hidden_size as u64;
    // Persistent F32 buffers: `x` (h) + `work_h` (h) + `qq` (inner) + `kv` (2 * inner).
    let persistent = t.saturating_mul(2 * h + 3 * inner).saturating_mul(4);
    // Minimum tiled scratch (`WORK_TILE_MIN` rows): `big_a` + `tmp_a_buf` + `tmp_b_buf`.
    let tile_min = t.min(WORK_TILE_MIN as u64);
    let qkv_min = tile_min.saturating_mul(3 * inner).saturating_mul(4);
    let mlp_fc1_min = tile_min.saturating_mul(2 * ff).saturating_mul(4);
    let att_min = if coop16 {
        tile_min.div_ceil(64) * 64 * inner * 4
    } else {
        tile_min.saturating_mul(inner).saturating_mul(4)
    };
    let big_a_min = qkv_min.max(mlp_fc1_min).max(att_min);
    let big_b_inc = tile_min.saturating_mul(ff).saturating_sub(t.saturating_mul(2 * inner)).saturating_mul(4);
    let tmp_min = tile_min.saturating_mul(inner).saturating_mul(8); // tmp_a + tmp_b
    // Attention FP16 (`q16` for tile + full `kv16`) + scaled FP16 input conversion (`x16`).
    let att16 = tile_min.saturating_add(2 * t).saturating_mul(inner).saturating_mul(2);
    let x16 = tile_min.saturating_mul(ff.max(inner)).saturating_mul(2);
    // Tiled LoRA scratch (512 rows minimum) + misc (`rope`, `mods`, `v_pred`, fragmentation).
    let lora_min = if has_lora { 320u64 << 20 } else { 0 };
    let misc = 640u64 << 20;
    persistent
        .saturating_add(big_a_min)
        .saturating_add(big_b_inc)
        .saturating_add(tmp_min)
        .saturating_add(att16)
        .saturating_add(x16)
        .saturating_add(lora_min)
        .saturating_add(misc)
        .max(STREAM_HEADROOM_BYTES)
}

/// Choose the largest shared work tile `(qkv_tile, q_tile, m_tile, att_len)` fitting within the
/// adapter's binding limit and currently available VRAM (after `x`, `work_h`, and `qq` are live).
#[allow(clippy::too_many_arguments)]
fn choose_work_tiles(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    tokens: usize,
    h: usize,
    inner: usize,
    ff: usize,
    heads: usize,
    hd: usize,
    has_lora: bool,
    streaming_reserve: u64,
) -> (usize, usize, usize, usize) {
    let tokens = tokens.max(1);
    let row_w = inner.max(h);
    let max_bind = gpu.max_binding_bytes();
    let attn_cap = attn_query_tile(gpu, tokens);
    let kv_bytes = (tokens as u64).saturating_mul(2 * inner as u64).saturating_mul(4);
    let kv16_bytes = (tokens as u64).saturating_mul(2 * inner as u64).saturating_mul(2);
    let fixed = kv_bytes
        .saturating_add(kv16_bytes)
        .saturating_add(if has_lora { 256u64 << 20 } else { 0 })
        .saturating_add(streaming_reserve)
        .saturating_add(384u64 << 20);

    let fit_tile = |cand: usize| -> Option<(usize, usize, usize, usize)> {
        let qkv_t = cand.min(tokens);
        let q_t = cand.min(attn_cap);
        let m_t = cand.min(tokens);
        let qkv_elems = qkv_t.saturating_mul(3 * inner).max(qkv_t.saturating_mul(h));
        let fc1_elems = m_t.saturating_mul(2 * ff);
        let att_len = gpu.attention_rows_full_out_len(q_t, heads, hd, tokens);
        let big_a_elems = qkv_elems.max(fc1_elems).max(att_len);
        if (big_a_elems as u64).saturating_mul(4) > max_bind {
            return None;
        }
        let act_elems = m_t.saturating_mul(ff);
        let big_b_inc = act_elems.saturating_sub(tokens.saturating_mul(2 * inner));
        let tmp_t = qkv_t.max(q_t).max(m_t);
        let tmp_bytes = (tmp_t as u64).saturating_mul(row_w as u64).saturating_mul(8);
        let q16_bytes = (q_t as u64).saturating_mul(inner as u64).saturating_mul(2);
        let x16_bytes = (m_t.saturating_mul(ff).max(qkv_t.saturating_mul(inner)) as u64).saturating_mul(2);
        let need = (big_a_elems.saturating_add(big_b_inc) as u64)
            .saturating_mul(4)
            .saturating_add(tmp_bytes)
            .saturating_add(q16_bytes)
            .saturating_add(x16_bytes)
            .saturating_add(fixed);
        if if gpu.room_known() { gpu.has_room(need) } else { cand <= 4096 } {
            Some((qkv_t, q_t, m_t, att_len))
        } else {
            None
        }
    };

    for &target in &[32_768usize, 16_384, 12_288, 8_192, 6_144, 4_096, 2_048, WORK_TILE_MIN, 512] {
        if let Some((qkv_t, q_t, m_t, _)) = fit_tile(target) {
            // Balance tail chunks evenly without growing above the fitted tile size.
            let bal = |t: usize| -> usize {
                if t >= tokens { tokens } else { tokens.div_ceil(tokens.div_ceil(t)).min(t) }
            };
            let qkv_t = bal(qkv_t);
            let q_t = bal(q_t).min(attn_cap);
            let m_t = bal(m_t);
            let att_len = gpu.attention_rows_full_out_len(q_t, heads, hd, tokens);
            return (qkv_t, q_t, m_t, att_len);
        }
    }
    let t = tokens.min(512).max(1);
    let q_t = t.min(attn_cap);
    let att_len = gpu.attention_rows_full_out_len(q_t, heads, hd, tokens);
    (t, q_t, t, att_len)
}

fn mlp_token_tile(gpu: &ggml_rs_wgpu::WgpuBackend, tokens: usize, inner: usize, ff: usize, extra_headroom: u64) -> usize {
    let tokens = tokens.max(1);
    let max_bind = gpu.max_binding_bytes();
    let qkv_elems = tokens.saturating_mul(3 * inner);
    let kv_elems = tokens.saturating_mul(2 * inner);
    let base_headroom = (512u64 << 20).saturating_add(extra_headroom);
    for &target in &[16_384usize, 12_288, 9_216, 8_192, 6_144, 4_608, 4_096, MLP_TOKEN_TILE_BASE, 1024] {
        let cand = target.min(tokens);
        let fc1_elems = cand.saturating_mul(2 * ff);
        if (fc1_elems as u64).saturating_mul(4) > max_bind {
            continue;
        }
        let act_elems = cand.saturating_mul(ff);
        // `fc1_out` shares storage with `qkv_buf` and `act_out` shares storage with `kv` (disjoint phases);
        // also account for `fc2`'s scaled f16 input conversion buffer (`cand * ff * 2` bytes).
        let inc_elems = fc1_elems.saturating_sub(qkv_elems).saturating_add(act_elems.saturating_sub(kv_elems));
        let fc2_x16_bytes = (act_elems as u64).saturating_mul(2);
        let need = (inc_elems as u64)
            .saturating_mul(4)
            .saturating_add(fc2_x16_bytes)
            .saturating_add(base_headroom);
        if if gpu.room_known() { gpu.has_room(need) } else { cand <= 4096 } {
            let chunks = tokens.div_ceil(cand);
            return tokens.div_ceil(chunks);
        }
    }
    tokens.min(1024).max(1)
}

#[derive(Clone, Debug)]
pub struct DitConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub token_refiner_num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ffn_hidden_size: usize,
    pub video_latent_channels: usize,
    pub audio_latent_channels: usize,
    pub text_dim: usize,
    pub timestep_input_dim: usize,
    pub time_embed_hidden_size: usize,
    pub time_embed_dim: usize,
    pub rope_inv_freq_len: usize,
    pub adaln_curve_grid: usize,
    pub pdd_num_inference_steps: usize,
    pub patch_t: usize,
    pub patch_h: usize,
    pub patch_w: usize,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
    pub two_time: bool,
}

impl DitConfig {
    pub fn uses_adaln_curves(&self) -> bool {
        self.adaln_curve_grid > 0
    }

    pub fn video_patch_dim(&self) -> usize {
        self.video_latent_channels * self.patch_t * self.patch_h * self.patch_w
    }

    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn rot_dim(&self) -> usize {
        self.rope_inv_freq_len * 3 * 2
    }

    pub fn detect_from_weights(w: &Weights, has_external_pdd: bool) -> Result<Self> {
        let vp_shape = w.shape("video_patch_proj.weight")?;
        let &[hidden_size, video_patch_dim] = vp_shape.as_slice() else {
            candle_core::bail!("video_patch_proj.weight: expected 2D shape, got {vp_shape:?}");
        };
        if video_patch_dim == 0 || video_patch_dim % 4 != 0 {
            candle_core::bail!("video_patch_proj.weight: input dim {video_patch_dim} must be divisible by 4");
        }
        let video_latent_channels = video_patch_dim / 4;

        let audio_latent_channels = if w.has("audio_patch_proj.weight") {
            let ap = w.shape("audio_patch_proj.weight")?;
            let &[_, ac] = ap.as_slice() else {
                candle_core::bail!("audio_patch_proj.weight: expected 2D shape, got {ap:?}");
            };
            ac
        } else {
            0
        };

        let vo_shape = w.shape("final_layer.video_out.weight")?;
        let &[vo_rows, vo_in] = vo_shape.as_slice() else {
            candle_core::bail!("final_layer.video_out.weight: expected 2D shape, got {vo_shape:?}");
        };
        if vo_in != hidden_size || vo_rows == 0 || vo_rows % video_patch_dim != 0 {
            candle_core::bail!(
                "final_layer.video_out.weight: shape {vo_shape:?} incompatible with hidden={hidden_size}, patch_dim={video_patch_dim}"
            );
        }
        let mut pdd_num_inference_steps = vo_rows / video_patch_dim;
        if audio_latent_channels == 0 && pdd_num_inference_steps == 1 && has_external_pdd {
            pdd_num_inference_steps = 6;
        }
        if pdd_num_inference_steps != 1 && (audio_latent_channels != 0 || pdd_num_inference_steps != 6) {
            candle_core::bail!("unsupported MiniMax-H3 output head bank count {pdd_num_inference_steps}");
        }

        let num_layers = (0..).take_while(|&i| w.has(&format!("blocks.{i}.norm1.weight"))).count();
        if num_layers == 0 {
            candle_core::bail!("MiniMax-H3 transformer has no blocks.0.norm1.weight");
        }
        let token_refiner_num_layers = (0..)
            .take_while(|&i| w.has(&format!("token_refiner.blocks.{i}.norm1.weight")))
            .count();

        let qn_shape = w.shape("blocks.0.attn.q_norm.weight")?;
        let attention_head_dim = *qn_shape.first().unwrap_or(&128);
        if attention_head_dim == 0 || attention_head_dim % 2 != 0 {
            candle_core::bail!("invalid attention_head_dim {attention_head_dim}");
        }

        let num_attention_heads = if w.has("blocks.0.attn.qkv_proj.weight") {
            let s = w.shape("blocks.0.attn.qkv_proj.weight")?;
            if s.len() != 2 || s[0] % (3 * attention_head_dim) != 0 {
                candle_core::bail!("invalid qkv_proj shape {s:?}");
            }
            s[0] / (3 * attention_head_dim)
        } else if w.has("blocks.0.attn.q_proj.up.weight") {
            let s = w.shape("blocks.0.attn.q_proj.up.weight")?;
            s[0] / attention_head_dim
        } else {
            let s = w.shape("blocks.0.attn.q_proj.weight")?;
            s[0] / attention_head_dim
        };

        let fc1_shape = if w.has("blocks.0.mlp.fc1.weight") {
            w.shape("blocks.0.mlp.fc1.weight")?
        } else {
            w.shape("blocks.0.mlp.fc1.up.weight")?
        };
        if fc1_shape.len() != 2 || fc1_shape[0] % 2 != 0 {
            candle_core::bail!("invalid mlp.fc1 shape {fc1_shape:?}");
        }
        let ffn_hidden_size = fc1_shape[0] / 2;

        let cp_shape = w.shape("condition_proj.weight")?;
        let text_dim = *cp_shape.get(1).ok_or_else(|| err("invalid condition_proj.weight shape"))?;

        let (adaln_curve_grid, time_embed_dim, timestep_input_dim, time_embed_hidden_size) =
            if w.has("adaln_t_table") {
                let ts = w.shape("adaln_t_table")?;
                let &[grid, tdim] = ts.as_slice() else {
                    candle_core::bail!("adaln_t_table: expected 2D [grid, time_embed_dim], got {ts:?}");
                };
                if grid < 2 || tdim == 0 {
                    candle_core::bail!("invalid adaln_t_table shape {ts:?}");
                }
                (grid, tdim, 256, hidden_size)
            } else {
                let pin = w.shape("time_embedder.proj_in.weight")?;
                let pout = w.shape("time_embedder.proj_out.weight")?;
                let (&[thid, tin], &[tdim, _]) = (pin.as_slice(), pout.as_slice()) else {
                    candle_core::bail!("invalid time_embedder shapes {pin:?} / {pout:?}");
                };
                (0, tdim, tin, thid)
            };

        let two_time = w.has("endpoint_time_embedder.proj_in.weight");
        let rope_inv_freq_len = *w.shape("rope.inv_freq")?.first().unwrap_or(&16);
        if rope_inv_freq_len * 6 > attention_head_dim {
            candle_core::bail!(
                "rope.inv_freq length {rope_inv_freq_len} exceeds head_dim {attention_head_dim} / 6"
            );
        }

        Ok(Self {
            hidden_size,
            num_layers,
            token_refiner_num_layers,
            num_attention_heads,
            attention_head_dim,
            ffn_hidden_size,
            video_latent_channels,
            audio_latent_channels,
            text_dim,
            timestep_input_dim,
            time_embed_hidden_size,
            time_embed_dim,
            rope_inv_freq_len,
            adaln_curve_grid,
            pdd_num_inference_steps,
            patch_t: 1,
            patch_h: 2,
            patch_w: 2,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            two_time,
        })
    }
}

enum QkvProj {
    Fused(H3Mat),
    Split { q: MaybeLowRank, k: MaybeLowRank, v: MaybeLowRank },
}

fn merge_lora_dims(a: (usize, usize, usize), b: (usize, usize, usize)) -> (usize, usize, usize) {
    (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2))
}

impl QkvProj {
    fn load(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        prefer_q8: bool,
        mut bank: Option<&mut LoraBank>,
    ) -> Result<Self> {
        let fused = format!("{prefix}.qkv_proj");
        if w.has(&format!("{fused}.weight")) {
            Ok(Self::Fused(H3Mat::load_with_lora(w, gpu, &fused, prefer_q8, false, bank)?))
        } else {
            Ok(Self::Split {
                q: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.q_proj"), prefer_q8, bank.as_deref_mut())?,
                k: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.k_proj"), prefer_q8, bank.as_deref_mut())?,
                v: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.v_proj"), prefer_q8, bank)?,
            })
        }
    }

    fn max_rank(&self) -> usize {
        match self {
            Self::Fused(_) => 0,
            Self::Split { q, k, v } => q.max_rank().max(k.max_rank()).max(v.max_rank()),
        }
    }

    fn max_lora_dims(&self) -> (usize, usize, usize) {
        match self {
            Self::Fused(m) => m.max_lora_dims(),
            Self::Split { q, k, v } => {
                merge_lora_dims(q.max_lora_dims(), merge_lora_dims(k.max_lora_dims(), v.max_lora_dims()))
            }
        }
    }

    fn approx_bytes(&self) -> u64 {
        match self {
            Self::Fused(m) => m.approx_bytes,
            Self::Split { q, k, v } => q.approx_bytes() + k.approx_bytes() + v.approx_bytes(),
        }
    }
}

struct AttnWeights {
    qkv: QkvProj,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    out_proj: MaybeLowRank,
}

impl AttnWeights {
    fn load(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        head_dim: usize,
        prefer_q8: bool,
        mut bank: Option<&mut LoraBank>,
    ) -> Result<Self> {
        Ok(Self {
            qkv: QkvProj::load(w, gpu, prefix, prefer_q8, bank.as_deref_mut())?,
            q_norm: upload_vec(w, gpu, &format!("{prefix}.q_norm.weight"), head_dim)?,
            k_norm: upload_vec(w, gpu, &format!("{prefix}.k_norm.weight"), head_dim)?,
            out_proj: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.out_proj"), prefer_q8, bank)?,
        })
    }

    fn max_rank(&self) -> usize {
        self.qkv.max_rank().max(self.out_proj.max_rank())
    }

    fn max_lora_dims(&self) -> (usize, usize, usize) {
        merge_lora_dims(self.qkv.max_lora_dims(), self.out_proj.max_lora_dims())
    }

    fn approx_bytes(&self, head_dim: usize) -> u64 {
        self.qkv.approx_bytes() + self.out_proj.approx_bytes() + (head_dim * 8) as u64
    }
}

struct MlpWeights {
    fc1: MaybeLowRank,
    fc2: MaybeLowRank,
}

impl MlpWeights {
    fn load(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        prefer_q8: bool,
        mut bank: Option<&mut LoraBank>,
    ) -> Result<Self> {
        Ok(Self {
            fc1: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.fc1"), prefer_q8, bank.as_deref_mut())?,
            fc2: MaybeLowRank::load_with_lora(w, gpu, &format!("{prefix}.fc2"), prefer_q8, bank)?,
        })
    }

    fn max_rank(&self) -> usize {
        self.fc1.max_rank().max(self.fc2.max_rank())
    }

    fn max_lora_dims(&self) -> (usize, usize, usize) {
        merge_lora_dims(self.fc1.max_lora_dims(), self.fc2.max_lora_dims())
    }

    fn approx_bytes(&self) -> u64 {
        self.fc1.approx_bytes() + self.fc2.approx_bytes()
    }
}

struct RefinerBlock {
    norm1: DeviceVec,
    norm2: DeviceVec,
    attn: AttnWeights,
    mlp: MlpWeights,
}

struct DitBlock {
    norm1: DeviceVec,
    norm2: DeviceVec,
    attn: AttnWeights,
    mlp: MlpWeights,
    adaln: H3Mat,
}

impl DitBlock {
    fn load(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        idx: usize,
        cfg: &DitConfig,
        prefer_q8: bool,
        mut bank: Option<&mut LoraBank>,
    ) -> Result<Self> {
        let p = format!("blocks.{idx}");
        let norm1 = upload_vec(w, gpu, &format!("{p}.norm1.weight"), cfg.hidden_size)?;
        let norm2 = upload_vec(w, gpu, &format!("{p}.norm2.weight"), cfg.hidden_size)?;
        let attn = AttnWeights::load(w, gpu, &format!("{p}.attn"), cfg.attention_head_dim, prefer_q8, bank.as_deref_mut())?;
        let mlp = MlpWeights::load(w, gpu, &format!("{p}.mlp"), prefer_q8, bank.as_deref_mut())?;
        let adaln = H3Mat::load_with_lora(
            w,
            gpu,
            &format!("{p}.adaln_proj.linear"),
            prefer_q8 && !cfg.uses_adaln_curves(),
            cfg.uses_adaln_curves(),
            bank,
        )?;
        Ok(Self { norm1, norm2, attn, mlp, adaln })
    }

    fn approx_bytes(&self, cfg: &DitConfig) -> u64 {
        (cfg.hidden_size * 8) as u64
            + self.attn.approx_bytes(cfg.attention_head_dim)
            + self.mlp.approx_bytes()
            + self.adaln.approx_bytes
    }

    fn max_rank(&self) -> usize {
        self.attn.max_rank().max(self.mlp.max_rank())
    }

    fn max_lora_dims(&self) -> (usize, usize, usize) {
        merge_lora_dims(
            self.attn.max_lora_dims(),
            merge_lora_dims(self.mlp.max_lora_dims(), self.adaln.max_lora_dims()),
        )
    }
}

/// Host CPU time embedder (only evaluates 2..4 rows per diffusion step — microseconds on CPU, zero VRAM).
struct HostTimeMlp {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    in_dim: usize,
    hid_dim: usize,
    out_dim: usize,
}

impl HostTimeMlp {
    fn load(w: &mut Weights, prefix: &str, in_dim: usize, hid_dim: usize, out_dim: usize) -> Result<Self> {
        let read = |w: &mut Weights, k: &str, expect: usize| -> Result<Vec<f32>> {
            let v = w.tensor(k, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if v.len() != expect {
                candle_core::bail!("{k}: expected {expect} floats, got {}", v.len());
            }
            Ok(v)
        };
        Ok(Self {
            in_w: read(w, &format!("{prefix}.proj_in.weight"), hid_dim * in_dim)?,
            in_b: read(w, &format!("{prefix}.proj_in.bias"), hid_dim)?,
            out_w: read(w, &format!("{prefix}.proj_out.weight"), out_dim * hid_dim)?,
            out_b: read(w, &format!("{prefix}.proj_out.bias"), out_dim)?,
            in_dim,
            hid_dim,
            out_dim,
        })
    }

    fn forward_row(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.hid_dim];
        for r in 0..self.hid_dim {
            let wr = &self.in_w[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = self.in_b[r];
            for (&a, &b) in wr.iter().zip(x.iter()) {
                acc += a * b;
            }
            h[r] = acc / (1.0 + (-acc).exp());
        }
        let mut out = vec![0.0f32; self.out_dim];
        for r in 0..self.out_dim {
            let wr = &self.out_w[r * self.hid_dim..(r + 1) * self.hid_dim];
            let mut acc = self.out_b[r];
            for (&a, &b) in wr.iter().zip(h.iter()) {
                acc += a * b;
            }
            out[r] = acc;
        }
        out
    }
}

enum TimeSource {
    CurveTable {
        /// `[grid, time_embed_dim]` row-major.
        table: Vec<f32>,
        grid: usize,
        dim: usize,
    },
    Mlp {
        current: HostTimeMlp,
        endpoint: Option<(HostTimeMlp, f32)>,
    },
}

impl TimeSource {
    /// Compute `[timesteps.len(), time_embed_dim]` (including trailing `SiLU` for unpruned MLP checkpoints,
    /// since `AdaLayerNormModulation` applies `SiLU` iff `!uses_adaln_curves()`).
    fn compute_adaln_input(&self, timesteps: &[f32], endpoints: &[f32], input_dim: usize) -> Vec<f32> {
        match self {
            Self::CurveTable { table, grid, dim } => {
                let max_idx = grid - 1;
                let mut out = vec![0.0f32; timesteps.len() * dim];
                for (ri, &t) in timesteps.iter().enumerate() {
                    let pos = t.clamp(0.0, 1.0) * (max_idx as f32);
                    let lo = (pos.floor() as usize).min(max_idx - 1);
                    let hi = lo + 1;
                    let frac = pos - (lo as f32);
                    let r_lo = &table[lo * dim..(lo + 1) * dim];
                    let r_hi = &table[hi * dim..(hi + 1) * dim];
                    let dst = &mut out[ri * dim..(ri + 1) * dim];
                    for j in 0..*dim {
                        dst[j] = r_lo[j] + (r_hi[j] - r_lo[j]) * frac;
                    }
                }
                out
            }
            Self::Mlp { current, endpoint } => {
                let feats = timestep_embedding(timesteps, input_dim);
                let end_feats = endpoint.as_ref().map(|_| timestep_embedding(endpoints, input_dim));
                let mut out = Vec::with_capacity(timesteps.len() * current.out_dim);
                for ri in 0..timesteps.len() {
                    let mut v = current.forward_row(&feats[ri * input_dim..(ri + 1) * input_dim]);
                    if let (Some((ep_mlp, gate)), Some(ef)) = (endpoint.as_ref(), end_feats.as_ref()) {
                        let ev = ep_mlp.forward_row(&ef[ri * input_dim..(ri + 1) * input_dim]);
                        for j in 0..v.len() {
                            v[j] += (ev[j] - v[j]) * (*gate);
                        }
                    }
                    // Apply SiLU before every AdaLN projection for unpruned checkpoints.
                    for x in &mut v {
                        *x = *x / (1.0 + (-*x).exp());
                    }
                    out.extend_from_slice(&v);
                }
                out
            }
        }
    }
}

/// Load `final_layer.video_out`, merging separate official `pdd_fused_heads.safetensors` if needed.
fn load_video_out(
    w: &mut Weights,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    cfg: &DitConfig,
    pdd_heads: Option<&Path>,
) -> Result<H3Mat> {
    let base_shape = w.shape("final_layer.video_out.weight")?;
    let patch_dim = cfg.video_patch_dim();
    let expected_rows = patch_dim * cfg.pdd_num_inference_steps;
    if base_shape[0] == expected_rows {
        return H3Mat::load(w, gpu, "final_layer.video_out", false, true);
    }
    let Some(pdd_path) = pdd_heads else {
        candle_core::bail!(
            "MiniMax-H3-Image requires 6-step PDD output heads ({expected_rows} rows, found {}); pass `pdd_heads` pointing to pdd_fused_heads.safetensors",
            base_shape[0]
        );
    };
    let mut pw = Weights::open(pdd_path)?;
    for cand in ["final_layer.video_out", "video_out", "pdd_fused_heads"] {
        let wk = format!("{cand}.weight");
        if pw.has(&wk) {
            let s = pw.shape(&wk)?;
            if s == [expected_rows, cfg.hidden_size] {
                return H3Mat::load(&mut pw, gpu, cand, false, true);
            }
        }
    }
    // Assemble from base head 0 + per-step offset heads (or full 6 heads).
    let base_w = w.tensor("final_layer.video_out.weight", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let base_b = if w.has("final_layer.video_out.bias") {
        w.tensor("final_layer.video_out.bias", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?
    } else {
        vec![0.0f32; patch_dim]
    };
    let mut all_w = Vec::with_capacity(expected_rows * cfg.hidden_size);
    let mut all_b = Vec::with_capacity(expected_rows);
    all_w.extend_from_slice(&base_w);
    all_b.extend_from_slice(&base_b);
    for i in 1..cfg.pdd_num_inference_steps {
        let mut found = false;
        for fmt in [
            format!("heads.{i}"),
            format!("head_{i}"),
            format!("pdd_heads.{i}"),
            format!("final_layer.video_out.{i}"),
            format!("{i}"),
        ] {
            if pw.has(&format!("{fmt}.weight")) {
                let hw = pw.tensor(&format!("{fmt}.weight"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let hb = if pw.has(&format!("{fmt}.bias")) {
                    pw.tensor(&format!("{fmt}.bias"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?
                } else {
                    vec![0.0f32; patch_dim]
                };
                if hw.len() != patch_dim * cfg.hidden_size || hb.len() != patch_dim {
                    candle_core::bail!("{fmt}: unexpected PDD head dimensions");
                }
                // Checkpoints storing absolute head i vs offset head i: convert offset relative to base if full.
                all_w.extend_from_slice(&hw);
                all_b.extend_from_slice(&hb);
                found = true;
                break;
            }
        }
        if !found {
            candle_core::bail!("unrecognized layout inside PDD heads file {}", pdd_path.display());
        }
    }
    H3Mat::from_f32(gpu, &all_w, Some(&all_b), expected_rows, cfg.hidden_size, true)
}

/// Shared MiniMax-H3 Omni-DiT transformer on WebGPU.
pub struct MiniMaxH3Dit {
    gpu: ggml_rs_wgpu::WgpuBackend,
    pub cfg: DitConfig,
    weights_path: PathBuf,
    lora_specs: Vec<LoraSpec>,
    prefer_q8: bool,
    rope_inv_freq: Vec<f32>,
    time: TimeSource,
    video_patch_proj: H3Mat,
    audio_patch_proj: Option<H3Mat>,
    condition_proj: H3Mat,
    refiner_blocks: Vec<RefinerBlock>,
    refiner_final_norm: DeviceVec,
    /// `Some(block)` for GPU-resident blocks; `None` streams on demand from `weights_path`.
    blocks: Vec<Option<DitBlock>>,
    final_norm: DeviceVec,
    final_adaln: H3Mat,
    video_out: H3Mat,
    audio_out: Option<H3Mat>,
    resident_count: usize,
}

impl MiniMaxH3Dit {
    pub fn load(
        path: &Path,
        pdd_heads: Option<&Path>,
        lora_specs: &[LoraSpec],
        gpu: ggml_rs_wgpu::WgpuBackend,
        budget: Budget,
        report: impl FnMut(usize, usize),
    ) -> Result<Self> {
        Self::load_for_tokens(path, pdd_heads, lora_specs, gpu, budget, 0, report)
    }

    /// Load MiniMax-H3 Omni-DiT while reserving dynamic VRAM headroom for `expected_tokens`
    /// (text + vision + conditioning keyframes + target video + audio tokens) so long or
    /// image-conditioned clips stream trailing blocks instead of hitting Vulkan OOM in `forward()`.
    pub fn load_for_tokens(
        path: &Path,
        pdd_heads: Option<&Path>,
        lora_specs: &[LoraSpec],
        gpu: ggml_rs_wgpu::WgpuBackend,
        budget: Budget,
        expected_tokens: usize,
        mut report: impl FnMut(usize, usize),
    ) -> Result<Self> {
        let mut w = Weights::open(path)?;
        let mut lora_bank = LoraBank::open(lora_specs)?;
        let cfg = DitConfig::detect_from_weights(&w, pdd_heads.is_some())?;
        // For safetensors checkpoints (BF16/F16/F32/FP8/INT8/W4A8: ~40 GB unpacked in F16 for 20B),
        // pack 256-aligned projections to Q8_0 (~21.4 GB) on the fly so all 50 blocks stay resident on 32 GB GPUs.
        let is_safetensors = !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let prefer_q8 = is_safetensors && (!gpu.room_known() || !gpu.has_room(48 << 30));

        let rope_inv_freq = w.tensor("rope.inv_freq", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let time = if cfg.uses_adaln_curves() {
            let table = w.tensor("adaln_t_table", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            TimeSource::CurveTable {
                table,
                grid: cfg.adaln_curve_grid,
                dim: cfg.time_embed_dim,
            }
        } else {
            let current = HostTimeMlp::load(
                &mut w,
                "time_embedder",
                cfg.timestep_input_dim,
                cfg.time_embed_hidden_size,
                cfg.time_embed_dim,
            )?;
            let endpoint = if cfg.two_time {
                let ep = HostTimeMlp::load(
                    &mut w,
                    "endpoint_time_embedder",
                    cfg.timestep_input_dim,
                    cfg.time_embed_hidden_size,
                    cfg.time_embed_dim,
                )?;
                let gate = w.tensor("hyperflow_gate", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?[0];
                Some((ep, gate))
            } else {
                None
            };
            TimeSource::Mlp { current, endpoint }
        };

        let video_patch_proj = H3Mat::load_with_lora(&mut w, &gpu, "video_patch_proj", false, true, Some(&mut lora_bank))?;
        let audio_patch_proj = if cfg.audio_latent_channels > 0 {
            Some(H3Mat::load_with_lora(&mut w, &gpu, "audio_patch_proj", false, true, Some(&mut lora_bank))?)
        } else {
            None
        };
        let condition_proj = H3Mat::load_with_lora(&mut w, &gpu, "condition_proj", false, false, Some(&mut lora_bank))?;

        let mut refiner_blocks = Vec::with_capacity(cfg.token_refiner_num_layers);
        for i in 0..cfg.token_refiner_num_layers {
            let p = format!("token_refiner.blocks.{i}");
            refiner_blocks.push(RefinerBlock {
                norm1: upload_vec(&mut w, &gpu, &format!("{p}.norm1.weight"), cfg.hidden_size)?,
                norm2: upload_vec(&mut w, &gpu, &format!("{p}.norm2.weight"), cfg.hidden_size)?,
                attn: AttnWeights::load(&mut w, &gpu, &format!("{p}.attn"), cfg.attention_head_dim, prefer_q8, Some(&mut lora_bank))?,
                mlp: MlpWeights::load(&mut w, &gpu, &format!("{p}.mlp"), prefer_q8, Some(&mut lora_bank))?,
            });
        }
        let refiner_final_norm = upload_vec(&mut w, &gpu, "token_refiner.final_norm.weight", cfg.hidden_size)?;

        let final_norm = upload_vec(&mut w, &gpu, "final_layer.norm.weight", cfg.hidden_size)?;
        let final_adaln = H3Mat::load_with_lora(
            &mut w,
            &gpu,
            "final_layer.adaln_proj.linear",
            false,
            cfg.uses_adaln_curves(),
            Some(&mut lora_bank),
        )?;
        let video_out = load_video_out(&mut w, &gpu, &cfg, pdd_heads)?;
        let audio_out = if cfg.audio_latent_channels > 0 {
            Some(H3Mat::load_with_lora(&mut w, &gpu, "final_layer.audio_out", false, true, Some(&mut lora_bank))?)
        } else {
            None
        };

        let allow_resident = matches!(budget.memory, Memory::Auto | Memory::Gpu);
        let force_all_gpu = matches!(budget.memory, Memory::Gpu);
        let max_vram = budget.vram_bytes.unwrap_or(u64::MAX);
        let mut used_vram = 0u64;
        let mut block_est = 320u64 << 20;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let mut resident_count = 0usize;

        let has_lora = !lora_bank.is_empty();
        let forward_headroom = forward_headroom_bytes(&cfg, expected_tokens, has_lora, gpu.has_coop16());
        let mut drained_once = false;

        for i in 0..cfg.num_layers {
            let all_prev_resident = resident_count == i;
            let rem = (cfg.num_layers - i) as u64;
            let can_fit_all = all_prev_resident
                && gpu.room_known()
                && gpu.has_room(rem.saturating_mul(block_est).saturating_add(forward_headroom));
            // Reserve room for one streamed block + W4A8->F16 unpack temp (~384 MiB) once streaming is required.
            let stream_slack = if can_fit_all { 0 } else { block_est.saturating_add(384u64 << 20) };
            let need = block_est.saturating_add(forward_headroom).saturating_add(stream_slack);
            let fits_budget = used_vram.saturating_add(block_est) <= max_vram;
            let mut fits_gpu = force_all_gpu || !gpu.room_known() || (all_prev_resident && gpu.has_room(need));
            if !fits_gpu && all_prev_resident && !drained_once && allow_resident && fits_budget {
                // Drain dropped W4A8 unpack staging buffers before committing to streaming.
                let _ = gpu.begin().finish();
                drained_once = true;
                fits_gpu = gpu.has_room(need);
            }
            if allow_resident && (force_all_gpu || (fits_budget && fits_gpu)) {
                let blk = DitBlock::load(&mut w, &gpu, i, &cfg, prefer_q8, Some(&mut lora_bank))?;
                let b = blk.approx_bytes(&cfg);
                block_est = b;
                used_vram = used_vram.saturating_add(b);
                blocks.push(Some(blk));
                resident_count += 1;
            } else {
                blocks.push(None);
            }
            report(i + 1, cfg.num_layers);
        }
        if resident_count > 0 && !lora_bank.is_empty() {
            lora_bank.verify_all_matched()?;
        }

        Ok(Self {
            gpu,
            cfg,
            weights_path: path.to_path_buf(),
            lora_specs: lora_specs.to_vec(),
            prefer_q8,
            rope_inv_freq,
            time,
            video_patch_proj,
            audio_patch_proj,
            condition_proj,
            refiner_blocks,
            refiner_final_norm,
            blocks,
            final_norm,
            final_adaln,
            video_out,
            audio_out,
            resident_count,
        })
    }

    pub fn resident_blocks(&self) -> usize {
        self.resident_count
    }

    /// Pre-refine text encoder hidden states `[text_len, text_dim]` -> `[text_len, hidden_size]`
    /// once per prompt (identical across all denoising steps!).
    pub fn refine_context(&self, text_hidden: &[f32], text_len: usize) -> Result<Vec<f32>> {
        if text_len == 0 {
            return Ok(Vec::new());
        }
        let h = self.cfg.hidden_size;
        if text_hidden.len() == text_len * h && self.cfg.text_dim != h {
            return Ok(text_hidden.to_vec());
        }
        if text_hidden.len() != text_len * self.cfg.text_dim {
            candle_core::bail!(
                "text hidden length {} != text_len({text_len}) * text_dim({})",
                text_hidden.len(),
                self.cfg.text_dim
            );
        }
        let inner = self.cfg.inner_dim();
        let ff = self.cfg.ffn_hidden_size;
        let x_in = self.gpu.vec(text_hidden.len());
        self.gpu.upload(&x_in, text_hidden);
        let x = self.gpu.vec(text_len * h);
        let norm = self.gpu.vec(text_len * h);
        let attn_out = self.gpu.vec(text_len * h);
        let qkv_buf = self.gpu.vec(text_len * 3 * inner);
        let q = self.gpu.vec(text_len * inner);
        let k = self.gpu.vec(text_len * inner);
        let qq = self.gpu.vec(text_len * inner);
        let kv = self.gpu.vec(text_len * 2 * inner);
        let q_tile = attn_query_tile(&self.gpu, text_len);
        let att_len = self.gpu.attention_rows_full_out_len(
            q_tile,
            self.cfg.num_attention_heads,
            self.cfg.attention_head_dim,
            text_len,
        );
        let att = self.gpu.vec(att_len);
        let m_tile = mlp_token_tile(&self.gpu, text_len, 0, ff, 0);
        let fc1_out = self.gpu.vec(m_tile * 2 * ff);
        let act_out = self.gpu.vec(m_tile * ff);
        let mlp_in = self.gpu.vec(m_tile * h);
        let mlp_out = self.gpu.vec(m_tile * h);
        let max_rank = self
            .refiner_blocks
            .iter()
            .map(|b| b.attn.max_rank().max(b.mlp.max_rank()))
            .max()
            .unwrap_or(0);
        let rank_tmp = (max_rank > 0).then(|| self.gpu.vec(text_len * max_rank));
        let mut ref_lora = self.condition_proj.max_lora_dims();
        for b in &self.refiner_blocks {
            ref_lora = merge_lora_dims(ref_lora, merge_lora_dims(b.attn.max_lora_dims(), b.mlp.max_lora_dims()));
        }
        let lora_scratch = (ref_lora.0 > 0)
            .then(|| LoraScratch::new(&self.gpu, text_len, ref_lora.0, ref_lora.1, ref_lora.2, 0));

        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        self.condition_proj.forward_lora(&mut *rec, &x_in, &x, text_len, true, true, None, lora_scratch.as_ref());
        for blk in &self.refiner_blocks {
            rec.rmsnorm_rows(&x, &blk.norm1, &norm, text_len, self.cfg.norm_eps);
            self.record_attention(
                &mut *rec,
                &blk.attn,
                &norm,
                &attn_out,
                text_len,
                text_len,
                q_tile,
                None,
                None,
                &qkv_buf,
                &q,
                &k,
                &qq,
                &kv,
                &att,
                rank_tmp.as_ref(),
                lora_scratch.as_ref(),
            );
            rec.add(&x, &attn_out);

            rec.rmsnorm_rows(&x, &blk.norm2, &norm, text_len, self.cfg.norm_eps);
            let mut off = 0usize;
            while off < text_len {
                let take = (text_len - off).min(m_tile);
                rec.copy(&norm, off * h, &mlp_in, 0, take * h);
                blk.mlp.fc1.forward(&mut *rec, &mlp_in, &fc1_out, take, true, rank_tmp.as_ref(), lora_scratch.as_ref());
                rec.silu_mul_split_rows(&first(&fc1_out, take * 2 * ff), &first(&act_out, take * ff), take);
                blk.mlp.fc2.forward(&mut *rec, &act_out, &mlp_out, take, true, rank_tmp.as_ref(), lora_scratch.as_ref());
                rec.copy(&x, off * h, &mlp_in, 0, take * h);
                rec.add(&first(&mlp_in, take * h), &first(&mlp_out, take * h));
                rec.copy(&mlp_in, 0, &x, off * h, take * h);
                off += take;
            }
        }
        rec.rmsnorm_rows(&x, &self.refiner_final_norm, &norm, text_len, self.cfg.final_norm_eps);
        rec.read(&norm);
        let res = rec.finish().into_iter().next().unwrap_or_default();
        Ok(res)
    }

    fn build_rope_table(&self, positions: &[f32], total_tokens: usize) -> Vec<f32> {
        let nf = self.cfg.rope_inv_freq_len;
        let rot = self.cfg.rot_dim();
        let mut table = vec![0.0f32; total_tokens * rot];
        for r in 0..total_tokens {
            let p = &positions[r * 3..r * 3 + 3];
            let dst = &mut table[r * rot..(r + 1) * rot];
            for axis in 0..3 {
                let pos = p[axis];
                let base = axis * nf;
                for j in 0..nf {
                    let angle = pos * self.rope_inv_freq[j];
                    let k = base + j;
                    // `ChainRecorder::rope_partial_rows` expects `[sin, cos]` per pair.
                    dst[2 * k] = angle.sin();
                    dst[2 * k + 1] = angle.cos();
                }
            }
        }
        table
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attention(
        &self,
        rec: &mut dyn ChainRecorder,
        attn: &AttnWeights,
        input: &DeviceVec,
        out: &DeviceVec,
        tokens: usize,
        qkv_tile: usize,
        q_tile: usize,
        rope: Option<&DeviceVec>,
        rope_tile: Option<&DeviceVec>,
        qkv_buf: &DeviceVec,
        tmp_a: &DeviceVec,
        tmp_b: &DeviceVec,
        qq: &DeviceVec,
        kv: &DeviceVec,
        att: &DeviceVec,
        rank_tmp: Option<&DeviceVec>,
        lora_scratch: Option<&LoraScratch>,
    ) {
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_attention_heads;
        let hd = self.cfg.attention_head_dim;
        let inner = heads * hd;
        let rot = self.cfg.rot_dim();
        let scale = 1.0 / (hd as f32).sqrt();

        // Phase A: QKV projection + QK-norm + partial 3D RoPE + pack `qq` and `kv`.
        // `input` is only read in Phase A and `out` is only written in Phase B, so callers may
        // safely alias `input` and `out` (`work_h`) to save an extra `tokens * h` buffer.
        if tokens <= qkv_tile {
            match &attn.qkv {
                QkvProj::Fused(m) => {
                    m.forward_lora(rec, input, &first(qkv_buf, tokens * 3 * inner), tokens, true, false, None, lora_scratch);
                    rec.copy_cols(&first(qkv_buf, tokens * 3 * inner), &first(tmp_a, tokens * inner), tokens, inner, 3 * inner, 0);
                    rec.rmsnorm_rows(&first(tmp_a, tokens * inner), &attn.q_norm, &first(qq, tokens * inner), tokens * heads, self.cfg.qk_norm_eps);
                    rec.copy_cols(&first(qkv_buf, tokens * 3 * inner), &first(tmp_a, tokens * inner), tokens, inner, 3 * inner, inner);
                    rec.rmsnorm_rows(&first(tmp_a, tokens * inner), &attn.k_norm, &first(tmp_b, tokens * inner), tokens * heads, self.cfg.qk_norm_eps);
                    if let Some(table) = rope {
                        rec.rope_partial_rows(&first(qq, tokens * inner), tokens, heads, hd, rot, table);
                        rec.rope_partial_rows(&first(tmp_b, tokens * inner), tokens, heads, hd, rot, table);
                    }
                    rec.store_rows(&first(tmp_b, tokens * inner), kv, tokens, inner, 0, 2 * inner, 0);
                    rec.copy_cols(&first(qkv_buf, tokens * 3 * inner), &first(tmp_a, tokens * inner), tokens, inner, 3 * inner, 2 * inner);
                    rec.store_rows(&first(tmp_a, tokens * inner), kv, tokens, inner, 0, 2 * inner, inner);
                }
                QkvProj::Split { q: mq, k: mk, v: mv } => {
                    mq.forward(rec, input, &first(tmp_a, tokens * inner), tokens, true, rank_tmp, lora_scratch);
                    rec.rmsnorm_rows(&first(tmp_a, tokens * inner), &attn.q_norm, &first(qq, tokens * inner), tokens * heads, self.cfg.qk_norm_eps);
                    mk.forward(rec, input, &first(tmp_a, tokens * inner), tokens, true, rank_tmp, lora_scratch);
                    rec.rmsnorm_rows(&first(tmp_a, tokens * inner), &attn.k_norm, &first(tmp_b, tokens * inner), tokens * heads, self.cfg.qk_norm_eps);
                    if let Some(table) = rope {
                        rec.rope_partial_rows(&first(qq, tokens * inner), tokens, heads, hd, rot, table);
                        rec.rope_partial_rows(&first(tmp_b, tokens * inner), tokens, heads, hd, rot, table);
                    }
                    rec.store_rows(&first(tmp_b, tokens * inner), kv, tokens, inner, 0, 2 * inner, 0);
                    mv.forward(rec, input, &first(tmp_a, tokens * inner), tokens, true, rank_tmp, lora_scratch);
                    rec.store_rows(&first(tmp_a, tokens * inner), kv, tokens, inner, 0, 2 * inner, inner);
                }
            }
        } else {
            let mut off = 0usize;
            while off < tokens {
                let take = (tokens - off).min(qkv_tile);
                let rt_slice = match (rope, rope_tile) {
                    (Some(table), Some(rt)) => {
                        rec.copy(table, off * rot, rt, 0, take * rot);
                        Some(first(rt, take * rot))
                    }
                    _ => None,
                };
                let ta = first(tmp_a, take * inner);
                let tb = first(tmp_b, take * inner);
                match &attn.qkv {
                    QkvProj::Fused(m) => {
                        let in_t = first(tmp_b, take * h);
                        let qkv_t = first(qkv_buf, take * 3 * inner);
                        rec.copy(input, off * h, &in_t, 0, take * h);
                        m.forward_lora(rec, &in_t, &qkv_t, take, true, false, None, lora_scratch);
                        rec.copy_cols(&qkv_t, &ta, take, inner, 3 * inner, 0);
                        rec.rmsnorm_rows(&ta, &attn.q_norm, &tb, take * heads, self.cfg.qk_norm_eps);
                        if let Some(rt) = &rt_slice {
                            rec.rope_partial_rows(&tb, take, heads, hd, rot, rt);
                        }
                        rec.copy(&tb, 0, qq, off * inner, take * inner);
                        rec.copy_cols(&qkv_t, &ta, take, inner, 3 * inner, inner);
                        rec.rmsnorm_rows(&ta, &attn.k_norm, &tb, take * heads, self.cfg.qk_norm_eps);
                        if let Some(rt) = &rt_slice {
                            rec.rope_partial_rows(&tb, take, heads, hd, rot, rt);
                        }
                        rec.store_rows(&tb, kv, take, inner, off, 2 * inner, 0);
                        rec.copy_cols(&qkv_t, &ta, take, inner, 3 * inner, 2 * inner);
                        rec.store_rows(&ta, kv, take, inner, off, 2 * inner, inner);
                    }
                    QkvProj::Split { q: mq, k: mk, v: mv } => {
                        let in_t = first(qkv_buf, take * h);
                        rec.copy(input, off * h, &in_t, 0, take * h);
                        mq.forward(rec, &in_t, &ta, take, true, rank_tmp, lora_scratch);
                        rec.rmsnorm_rows(&ta, &attn.q_norm, &tb, take * heads, self.cfg.qk_norm_eps);
                        if let Some(rt) = &rt_slice {
                            rec.rope_partial_rows(&tb, take, heads, hd, rot, rt);
                        }
                        rec.copy(&tb, 0, qq, off * inner, take * inner);
                        mk.forward(rec, &in_t, &ta, take, true, rank_tmp, lora_scratch);
                        rec.rmsnorm_rows(&ta, &attn.k_norm, &tb, take * heads, self.cfg.qk_norm_eps);
                        if let Some(rt) = &rt_slice {
                            rec.rope_partial_rows(&tb, take, heads, hd, rot, rt);
                        }
                        rec.store_rows(&tb, kv, take, inner, off, 2 * inner, 0);
                        mv.forward(rec, &in_t, &ta, take, true, rank_tmp, lora_scratch);
                        rec.store_rows(&ta, kv, take, inner, off, 2 * inner, inner);
                    }
                }
                off += take;
            }
        }

        // Phase B: Query-tiled bidirectional attention fused directly with `out_proj` per tile
        // (eliminates the full-sequence `att_full` scratch buffer).
        if tokens <= q_tile {
            rec.attention_rows_full(&first(qq, tokens * inner), kv, att, tokens, heads, heads, hd, tokens, scale);
            attn.out_proj.forward(rec, &first(att, tokens * inner), out, tokens, true, rank_tmp, lora_scratch);
        } else {
            let mut off = 0usize;
            while off < tokens {
                let take = (tokens - off).min(q_tile);
                let q_sub = first(tmp_a, take * inner);
                let out_sub = first(tmp_b, take * h);
                let take_att = self.gpu.attention_rows_full_out_len(take, heads, hd, tokens);
                rec.copy(qq, off * inner, &q_sub, 0, take * inner);
                rec.attention_rows_full(&q_sub, kv, &first(att, take_att), take, heads, heads, hd, tokens, scale);
                attn.out_proj.forward(rec, &first(att, take * inner), &out_sub, take, true, rank_tmp, lora_scratch);
                rec.copy(&out_sub, 0, out, off * h, take * h);
                off += take;
            }
        }
    }

    /// Run one DiT velocity prediction step (`v = dx / d(sigma) = noise - data`, negated by `-1`
    /// matching `minimax_h3.hpp:1067, 1078`).
    ///
    /// - `video`: `[C=24, T, H, W]` flattened row-major.
    /// - `audio`: optional `[C=32, stereo=2, audio_t]` flattened row-major.
    /// - `refined_context`: `[text_len, hidden_size]` produced by [`Self::refine_context`].
    /// - `condition_videos`: slice of `(data, (t, h, w))` clean visual conditioning latents (`[24, t, h, w]`).
    /// - `condition_audios`: slice of `(data, audio_t)` clean audio conditioning latents (`[32, 2, audio_t]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        video: &[f32],
        video_shape: (usize, usize, usize),
        audio: Option<(&[f32], usize)>,
        refined_context: &[f32],
        condition_videos: &[(&[f32], (usize, usize, usize))],
        condition_audios: &[(&[f32], usize)],
        layout: &PackedSequenceLayout,
        sigma_v: f32,
        sigma_v_next: f32,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (lt, lh, lw) = video_shape;
        let c = self.cfg.video_latent_channels;
        let h = self.cfg.hidden_size;
        let inner = self.cfg.inner_dim();
        let ff = self.cfg.ffn_hidden_size;
        let tokens = layout.total_tokens;
        let num_t = layout.timesteps.len();

        // 1. Pack video patches: all condition videos followed by target video.
        let mut cond_video_ranges = Vec::with_capacity(condition_videos.len());
        let mut all_video_patches = Vec::new();
        let mut v_off = 0usize;
        for &(data, (ct, ch, cw)) in condition_videos {
            let p = patchify_3d(data, c, ct, ch, cw, self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w);
            let rows = (ct / self.cfg.patch_t) * (ch / self.cfg.patch_h) * (cw / self.cfg.patch_w);
            cond_video_ranges.push((v_off, rows));
            v_off += rows;
            all_video_patches.extend_from_slice(&p);
        }
        let target_v_patches = patchify_3d(video, c, lt, lh, lw, self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w);
        let target_v_rows = (lt / self.cfg.patch_t) * (lh / self.cfg.patch_h) * (lw / self.cfg.patch_w);
        let target_v_range = (v_off, target_v_rows);
        all_video_patches.extend_from_slice(&target_v_patches);
        let total_v_rows = v_off + target_v_rows;

        // 2. Pack audio rows: `[C=32, 2, len]` -> `[2 * len, 32]` (ch0 0..len then ch1 0..len).
        let pack_audio = |data: &[f32], len: usize, ac: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; 2 * len * ac];
            for ch in 0..2 {
                for t in 0..len {
                    let row = ch * len + t;
                    for ci in 0..ac {
                        out[row * ac + ci] = data[(ci * 2 + ch) * len + t];
                    }
                }
            }
            out
        };
        let mut cond_audio_ranges = Vec::with_capacity(condition_audios.len());
        let mut all_audio_rows = Vec::new();
        let mut a_off = 0usize;
        for &(data, len) in condition_audios {
            let rows = len * 2;
            cond_audio_ranges.push((a_off, rows));
            a_off += rows;
            all_audio_rows.extend_from_slice(&pack_audio(data, len, self.cfg.audio_latent_channels));
        }
        let target_a_range = if let Some((data, len)) = audio {
            let rows = len * 2;
            let r = (a_off, rows);
            a_off += rows;
            all_audio_rows.extend_from_slice(&pack_audio(data, len, self.cfg.audio_latent_channels));
            Some(r)
        } else {
            None
        };
        let total_a_rows = a_off;

        // 3. Upload inputs, RoPE table, and timestep embeddings.
        let rope_host = self.build_rope_table(&layout.positions, tokens);
        let rope_dev = self.gpu.vec(rope_host.len());
        self.gpu.upload(&rope_dev, &rope_host);

        let t_emb_host = self.time.compute_adaln_input(&layout.timesteps, &layout.endpoints, self.cfg.timestep_input_dim);
        let t_emb_dev = self.gpu.vec(t_emb_host.len());
        self.gpu.upload(&t_emb_dev, &t_emb_host);

        let x = self.gpu.vec(tokens * h);
        {
            let ctx_dev = if !refined_context.is_empty() {
                let d = self.gpu.vec(refined_context.len());
                self.gpu.upload(&d, refined_context);
                Some(d)
            } else {
                None
            };
            let vp_in = self.gpu.vec(all_video_patches.len());
            self.gpu.upload(&vp_in, &all_video_patches);
            let vp_out = self.gpu.vec(total_v_rows * h);

            let audio_pair = if total_a_rows > 0 {
                let ap = self.audio_patch_proj.as_ref().ok_or_else(|| err("audio input given to image-only checkpoint"))?;
                let ai = self.gpu.vec(all_audio_rows.len());
                self.gpu.upload(&ai, &all_audio_rows);
                let ao = self.gpu.vec(total_a_rows * h);
                Some((ap, ai, ao))
            } else {
                None
            };

            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            self.video_patch_proj.forward(&mut *rec, &vp_in, &vp_out, total_v_rows, false, true, None);
            if let Some((ap, ai, ao)) = &audio_pair {
                ap.forward(&mut *rec, ai, ao, total_a_rows, false, true, None);
            }
            for seg in &layout.sequence_segments {
                let len = seg.end - seg.start;
                if len == 0 {
                    continue;
                }
                match seg.kind {
                    SequenceKind::Text => {
                        if let Some(cd) = &ctx_dev {
                            rec.copy(cd, 0, &x, seg.start * h, len * h);
                        }
                    }
                    SequenceKind::ConditionVideo => {
                        let idx = seg.source_index.expect("condition video source_index");
                        let (src_row, _) = cond_video_ranges[idx];
                        rec.copy(&vp_out, src_row * h, &x, seg.start * h, len * h);
                    }
                    SequenceKind::TargetVideo => {
                        rec.copy(&vp_out, target_v_range.0 * h, &x, seg.start * h, len * h);
                    }
                    SequenceKind::ConditionAudio => {
                        let idx = seg.source_index.expect("condition audio source_index");
                        let (src_row, _) = cond_audio_ranges[idx];
                        let (_, _, ao) = audio_pair.as_ref().expect("audio embeddings");
                        rec.copy(ao, src_row * h, &x, seg.start * h, len * h);
                    }
                    SequenceKind::TargetAudio => {
                        let (src_row, _) = target_a_range.expect("target audio range");
                        let (_, _, ao) = audio_pair.as_ref().expect("audio embeddings");
                        rec.copy(ao, src_row * h, &x, seg.start * h, len * h);
                    }
                }
            }
            rec.send();
        }

        // 4. Shared tiled scratch buffers for all 50 transformer blocks.
        // Cuts persistent activation VRAM by >2x on long/image-conditioned clips (~3.5 GB saved at 20k tokens):
        // - `work_h` aliases `mod_all` and `attn_out` across disjoint phases.
        // - `big_a` backs tiled `qkv_buf`, tiled `att`, and tiled `fc1_out`.
        // - `big_b` backs `kv` (attention) and tiled `act_out` (MLP).
        // - `tmp_a_buf` / `tmp_b_buf` hold only `seg_tile` rows (instead of full `tokens` / `max_seg`).
        let mods_len = num_t * 3 * 6 * h;
        let mods = self.gpu.vec(mods_len);
        let adaln_tmp = self.gpu.vec(num_t * 32_768);
        let work_h = self.gpu.vec(tokens * h);
        let row_w = inner.max(h);
        let qq = self.gpu.vec(tokens * row_w);
        let mut ldims = self.final_adaln.max_lora_dims();
        for b in self.blocks.iter().flatten() {
            ldims = merge_lora_dims(ldims, b.max_lora_dims());
        }
        let streaming = self.resident_count < self.cfg.num_layers;
        let streaming_reserve = if streaming {
            let blk_b = self
                .blocks
                .iter()
                .flatten()
                .next()
                .map_or(480u64 << 20, |b| b.approx_bytes(&self.cfg));
            blk_b.saturating_add(384u64 << 20)
        } else {
            0
        };
        let has_lora = ldims.0 > 0 || (streaming && !self.lora_specs.is_empty());
        let (qkv_tile, q_tile, m_tile, att_len) = choose_work_tiles(
            &self.gpu,
            tokens,
            h,
            inner,
            ff,
            self.cfg.num_attention_heads,
            self.cfg.attention_head_dim,
            has_lora,
            streaming_reserve,
        );
        let qkv_elems = (qkv_tile * 3 * inner).max(qkv_tile * h);
        let big_a = self.gpu.vec(qkv_elems.max(m_tile * 2 * ff).max(att_len));
        let big_b = self.gpu.vec((tokens * 2 * inner).max(m_tile * ff));
        let qkv_buf = first(&big_a, qkv_elems);
        let att = first(&big_a, att_len);
        let fc1_out = first(&big_a, m_tile * 2 * ff);
        let kv = first(&big_b, tokens * 2 * inner);
        let act_out = first(&big_b, m_tile * ff);
        let seg_tile = qkv_tile.max(q_tile).max(m_tile).min(tokens).max(1);
        let tmp_len = seg_tile * row_w;
        let tmp_a_buf = self.gpu.vec(tmp_len);
        let tmp_b_buf = self.gpu.vec(tmp_len);
        let rope_tile = (tokens > qkv_tile).then(|| self.gpu.vec(qkv_tile * self.cfg.rot_dim()));
        let mut max_rank = self
            .blocks
            .iter()
            .filter_map(|b| b.as_ref().map(DitBlock::max_rank))
            .max()
            .unwrap_or(0);
        let mut rank_tmp = (max_rank > 0).then(|| self.gpu.vec(seg_tile * max_rank));
        let transient_reserve = ((q_tile + 2 * tokens) * inner * 2 + m_tile * ff.max(inner) * 2) as u64
            + streaming_reserve;
        let lora_rows = seg_tile.max(num_t);
        let mut lora_scratch = (ldims.0 > 0).then(|| {
            LoraScratch::new(
                &self.gpu,
                lora_rows,
                ldims.0,
                ldims.1,
                ldims.2,
                transient_reserve,
            )
        });

        // Open streaming reader lazily only if any block is non-resident.
        let mut stream_w = if self.resident_count < self.cfg.num_layers {
            Some(Weights::open(&self.weights_path)?)
        } else {
            None
        };
        let mut stream_lora = if self.resident_count < self.cfg.num_layers && !self.lora_specs.is_empty() {
            Some(LoraBank::open(&self.lora_specs)?)
        } else {
            None
        };

        // Keep all contiguous resident blocks in a single `Recorder` so `Recorder` reuses one
        // `att16` pair (~712 MB on 124f) and recycles `x16`/`range` via `spare` across all 50
        // blocks while streaming pieces automatically at `piece_flops` / `piece()` thresholds.
        // Calling `.send()` every 1-2 blocks dropped `att16`/`x16` before the GPU finished,
        // multiplying transient allocations across in-flight submits and causing OOM/WDDM paging.
        let mut open_rec: Option<Box<dyn ChainRecorder + '_>> = None;
        for i in 0..self.cfg.num_layers {
            let streamed = if self.blocks[i].is_none() {
                if let Some(r) = open_rec.take() {
                    let _ = r.finish();
                }
                let sw = stream_w.as_mut().expect("streaming weights reader");
                let blk = DitBlock::load(sw, &self.gpu, i, &self.cfg, self.prefer_q8, stream_lora.as_mut())?;
                if blk.max_rank() > max_rank {
                    max_rank = blk.max_rank();
                    rank_tmp = Some(self.gpu.vec(seg_tile * max_rank));
                }
                let bd = blk.max_lora_dims();
                if bd.0 > ldims.0 || bd.1 > ldims.1 || bd.2 > ldims.2 {
                    ldims = merge_lora_dims(ldims, bd);
                    lora_scratch = Some(LoraScratch::new(&self.gpu, lora_rows, ldims.0, ldims.1, ldims.2, transient_reserve));
                }
                Some(blk)
            } else {
                None
            };
            let blk = self.blocks[i].as_ref().or(streamed.as_ref()).expect("block loaded");

            let rec = open_rec.get_or_insert_with(|| {
                let mut r = self.gpu.begin();
                r.keep_groups(false);
                r
            });

            // AdaLN modulation rows: [num_t, 3 * 6 * h].
            blk.adaln.forward_lora(&mut **rec, &t_emb_dev, &mods, num_t, false, true, Some(&adaln_tmp), lora_scratch.as_ref());

            // Pre-attention RMSNorm once across all tokens (shared `norm1`), then tiled per-segment AdaLN modulation in-place on `work_h`.
            rec.rmsnorm_rows(&x, &blk.norm1, &work_h, tokens, self.cfg.norm_eps);
            for seg in &layout.segments {
                let base = seg.modulation_row * 6 * h;
                let mut pos = seg.start;
                while pos < seg.end {
                    let take = (seg.end - pos).min(seg_tile);
                    let sa = first(&tmp_a_buf, take * h);
                    let sb = first(&tmp_b_buf, take * h);
                    rec.copy(&work_h, pos * h, &sb, 0, take * h);
                    rec.norm_mod_rows(&sb, &sa, take, h, &mods, base + h, Some(base), RowNorm::None, 0.0);
                    rec.copy(&sa, 0, &work_h, pos * h, take * h);
                    pos += take;
                }
            }

            // Full bidirectional multi-head self-attention with partial 3D RoPE (`work_h` read in Phase A, overwritten in Phase B).
            self.record_attention(
                &mut **rec,
                &blk.attn,
                &work_h,
                &work_h,
                tokens,
                qkv_tile,
                q_tile,
                Some(&rope_dev),
                rope_tile.as_ref(),
                &qkv_buf,
                &tmp_a_buf,
                &tmp_b_buf,
                &qq,
                &kv,
                &att,
                rank_tmp.as_ref(),
                lora_scratch.as_ref(),
            );

            // Attention gated residual per segment (tiled): x += gate_a * work_h.
            for seg in &layout.segments {
                let base = seg.modulation_row * 6 * h;
                let mut pos = seg.start;
                while pos < seg.end {
                    let take = (seg.end - pos).min(seg_tile);
                    let sa = first(&tmp_a_buf, take * h);
                    let sb = first(&tmp_b_buf, take * h);
                    rec.copy(&x, pos * h, &sa, 0, take * h);
                    rec.copy(&work_h, pos * h, &sb, 0, take * h);
                    rec.add_gated_rows(&sa, &sb, take, h, &mods, base + 2 * h, false);
                    rec.copy(&sa, 0, &x, pos * h, take * h);
                    pos += take;
                }
            }

            // Pre-MLP RMSNorm once across all tokens (shared `norm2`), then tiled per-segment AdaLN modulation in-place on `work_h`.
            rec.rmsnorm_rows(&x, &blk.norm2, &work_h, tokens, self.cfg.norm_eps);
            for seg in &layout.segments {
                let base = seg.modulation_row * 6 * h;
                let mut pos = seg.start;
                while pos < seg.end {
                    let take = (seg.end - pos).min(seg_tile);
                    let sa = first(&tmp_a_buf, take * h);
                    let sb = first(&tmp_b_buf, take * h);
                    rec.copy(&work_h, pos * h, &sb, 0, take * h);
                    rec.norm_mod_rows(&sb, &sa, take, h, &mods, base + 4 * h, Some(base + 3 * h), RowNorm::None, 0.0);
                    rec.copy(&sa, 0, &work_h, pos * h, take * h);
                    pos += take;
                }
            }

            // Unified SwiGLU MLP across all segments combined (reads fc1/fc2 weights once per tile instead of once per segment).
            if tokens <= m_tile {
                blk.mlp.fc1.forward(&mut **rec, &work_h, &fc1_out, tokens, true, rank_tmp.as_ref(), lora_scratch.as_ref());
                rec.silu_mul_split_rows(&first(&fc1_out, tokens * 2 * ff), &first(&act_out, tokens * ff), tokens);
                blk.mlp.fc2.forward(&mut **rec, &act_out, &work_h, tokens, true, rank_tmp.as_ref(), lora_scratch.as_ref());
            } else {
                let mut off = 0usize;
                while off < tokens {
                    let take = (tokens - off).min(m_tile);
                    let sa = first(&tmp_a_buf, take * h);
                    let sb = first(&tmp_b_buf, take * h);
                    rec.copy(&work_h, off * h, &sa, 0, take * h);
                    blk.mlp.fc1.forward(&mut **rec, &sa, &first(&fc1_out, take * 2 * ff), take, true, rank_tmp.as_ref(), lora_scratch.as_ref());
                    rec.silu_mul_split_rows(&first(&fc1_out, take * 2 * ff), &first(&act_out, take * ff), take);
                    blk.mlp.fc2.forward(&mut **rec, &first(&act_out, take * ff), &sb, take, true, rank_tmp.as_ref(), lora_scratch.as_ref());
                    rec.copy(&sb, 0, &work_h, off * h, take * h);
                    off += take;
                }
            }

            // MLP gated residual per segment (tiled): x += gate_m * work_h.
            for seg in &layout.segments {
                let base = seg.modulation_row * 6 * h;
                let mut pos = seg.start;
                while pos < seg.end {
                    let take = (seg.end - pos).min(seg_tile);
                    let sa = first(&tmp_a_buf, take * h);
                    let sb = first(&tmp_b_buf, take * h);
                    rec.copy(&x, pos * h, &sa, 0, take * h);
                    rec.copy(&work_h, pos * h, &sb, 0, take * h);
                    rec.add_gated_rows(&sa, &sb, take, h, &mods, base + 5 * h, false);
                    rec.copy(&sa, 0, &x, pos * h, take * h);
                    pos += take;
                }
            }

            if streamed.is_some() {
                let _ = open_rec.take().expect("open recorder").finish();
            }
        }

        // 5. FinalLayer: weighted RMSNorm + shift/scale -> video_out (+ PDD head blend) & audio_out.
        // Reuse `work_h`/`qq` sequentially across video and audio heads (`qq` is dead after the block loop).
        let final_mods = self.gpu.vec(num_t * 2 * h);
        let vseg = layout.video_segment;
        let v_len = vseg.end - vseg.start;
        let v_in = first(&work_h, v_len * h);
        let v_norm = first(&qq, v_len * h);
        let v_pred_dim = self.cfg.video_patch_dim() * self.cfg.pdd_num_inference_steps;
        let v_pred_dev = self.gpu.vec(v_len * v_pred_dim);

        let a_out_buf = if let (Some(aseg), Some(_)) = (layout.audio_segment, self.audio_out.as_ref()) {
            let a_len = aseg.end - aseg.start;
            Some((
                aseg,
                a_len,
                first(&work_h, a_len * h),
                first(&qq, a_len * h),
                self.gpu.vec(a_len * self.cfg.audio_latent_channels),
            ))
        } else {
            None
        };

        let mut rec = open_rec.take().unwrap_or_else(|| {
            let mut r = self.gpu.begin();
            r.keep_groups(false);
            r
        });
        self.final_adaln.forward_lora(&mut *rec, &t_emb_dev, &final_mods, num_t, false, true, None, lora_scratch.as_ref());
        {
            let base = vseg.modulation_row * 2 * h;
            rec.copy(&x, vseg.start * h, &v_in, 0, v_len * h);
            rec.rmsnorm_rows(&v_in, &self.final_norm, &v_norm, v_len, self.cfg.final_norm_eps);
            rec.norm_mod_rows(&v_norm, &v_in, v_len, h, &final_mods, base + h, Some(base), RowNorm::None, 0.0);
            self.video_out.forward(&mut *rec, &v_in, &v_pred_dev, v_len, false, true, None);
            rec.read(&v_pred_dev);
        }
        if let (Some((aseg, a_len, a_in, a_norm, a_pred)), Some(ao)) = (&a_out_buf, self.audio_out.as_ref()) {
            let base = aseg.modulation_row * 2 * h;
            rec.copy(&x, aseg.start * h, a_in, 0, a_len * h);
            rec.rmsnorm_rows(a_in, &self.final_norm, a_norm, *a_len, self.cfg.final_norm_eps);
            rec.norm_mod_rows(a_norm, a_in, *a_len, h, &final_mods, base + h, Some(base), RowNorm::None, 0.0);
            ao.forward(&mut *rec, a_in, a_pred, *a_len, false, true, None);
            rec.read(a_pred);
        }
        let mut reads = rec.finish().into_iter();
        let raw_v = reads.next().unwrap_or_default();
        let raw_a = reads.next();

        // Blend PDD heads (H3-Image) and unpatchify 3D + negate (-1.0) for flow velocity dx/d(sigma).
        let patch_dim = self.cfg.video_patch_dim();
        let v_patches = if self.cfg.pdd_num_inference_steps > 1 {
            let hw = pdd_head_weights(sigma_v, sigma_v_next);
            let mut blended = vec![0.0f32; v_len * patch_dim];
            for r in 0..v_len {
                let src = &raw_v[r * v_pred_dim..(r + 1) * v_pred_dim];
                let dst = &mut blended[r * patch_dim..(r + 1) * patch_dim];
                for j in 0..patch_dim {
                    dst[j] = src[j] * hw[0];
                }
                for hi in 1..self.cfg.pdd_num_inference_steps {
                    let wt = hw[hi];
                    if wt != 0.0 {
                        let off = hi * patch_dim;
                        for j in 0..patch_dim {
                            dst[j] += src[off + j] * wt;
                        }
                    }
                }
            }
            blended
        } else {
            raw_v
        };

        let mut video_vel = unpatchify_3d(
            &v_patches,
            c,
            lt / self.cfg.patch_t,
            lh / self.cfg.patch_h,
            lw / self.cfg.patch_w,
            self.cfg.patch_t,
            self.cfg.patch_h,
            self.cfg.patch_w,
        );
        for v in &mut video_vel {
            *v = -*v;
        }

        let audio_vel = match (raw_a, audio) {
            (Some(ra), Some((_, a_len))) => {
                let ac = self.cfg.audio_latent_channels;
                let mut out = vec![0.0f32; ac * 2 * a_len];
                for ch in 0..2 {
                    for t in 0..a_len {
                        let row = ch * a_len + t;
                        for ci in 0..ac {
                            out[(ci * 2 + ch) * a_len + t] = -ra[row * ac + ci];
                        }
                    }
                }
                Some(out)
            }
            _ => None,
        };

        Ok((video_vel, audio_vel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h3_20b_cfg() -> DitConfig {
        DitConfig {
            hidden_size: 5376,
            num_layers: 50,
            token_refiner_num_layers: 2,
            num_attention_heads: 56,
            attention_head_dim: 128,
            ffn_hidden_size: 14336,
            video_latent_channels: 24,
            audio_latent_channels: 32,
            text_dim: 5120,
            timestep_input_dim: 256,
            time_embed_hidden_size: 5376,
            time_embed_dim: 2688,
            adaln_curve_grid: 1001,
            pdd_num_inference_steps: 1,
            patch_t: 1,
            patch_h: 2,
            patch_w: 2,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            two_time: false,
            rope_inv_freq_len: 16,
        }
    }

    #[test]
    fn forward_headroom_scales_with_tokens_and_lora() {
        let cfg = h3_20b_cfg();
        assert_eq!(forward_headroom_bytes(&cfg, 0, false, true), STREAM_HEADROOM_BYTES);
        let short_t2v = forward_headroom_bytes(&cfg, 6_880, false, true);
        let long_i2v = forward_headroom_bytes(&cfg, 20_364, false, true);
        let long_i2v_lora = forward_headroom_bytes(&cfg, 20_364, true, true);
        assert_eq!(short_t2v, STREAM_HEADROOM_BYTES);
        // 20,364 tokens (960x544, 124f + start_image) must reserve > 3.8 GiB, plus LoRA scratch.
        assert!(long_i2v > (3_800u64 << 20), "long_i2v={long_i2v}");
        assert!(long_i2v_lora > long_i2v, "lora must add headroom");
        // And tiled layout keeps 20,364-token reservation far below old ~7 GiB untiled peak.
        assert!(long_i2v_lora < (4_800u64 << 20), "long_i2v_lora={long_i2v_lora}");
    }
}
