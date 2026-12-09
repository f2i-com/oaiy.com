//! WebGPU 34-layer single-stream transformer (`Ideogram46Transformer2DModel`) for Ideogram 4.6 dev.
//!
//! Matches `diffusers/models/transformers/transformer_ideogram4_6.py` and `stable-diffusion.cpp`
//! `ideogram4.hpp`:
//! - Supports BOTH fused ComfyUI/GGUF attention (`attention.qkv` + `attention.o`) AND split
//!   Diffusers attention (`attention.to_q` / `to_k` / `to_v` + `attention.to_out.0`).
//! - Supports ALL formats via `H3Mat`: native GGUF K-quants (`Q4_K_M`, `Q8_0`, etc.), ComfyUI
//!   `int8_tensorwise` + ConvRot, `asym_w4a8_int8` + ConvRot, and `BF16`/`F16`/`F32` safetensors.
//! - Pre-projects text (`llm_cond_norm -> llm_cond_proj + ind_text`) and reference latents
//!   (`ref_latent_proj + ind_ref`) once per prompt so 12 denoising steps skip 11x 53248->4608 matmuls.
//! - Keeps all 34 blocks GPU-resident when VRAM headroom permits (auto-converting dense BF16/INT8
//!   block weights to `Q8_0` when `F16` would exceed free VRAM), and seamlessly streams any overflow
//!   tail blocks from disk on smaller GPUs.
//! - Tiles QKV, attention, and SwiGLU MLP over rows when sequence length is large so 1K/2K/4K
//!   generations stay within WebGPU binding and VRAM limits.

use super::err;
use crate::common::weights::Weights;
use crate::ideogram46::{
    build_position_ids, mrope_table, sinusoidal_timestep, DEFAULT_MROPE_SECTION, DEFAULT_ROPE_THETA,
};
use crate::minimax_h3::webgpu::{first, upload_vec, H3Mat};
use candle_core::{DType, Device, Result};
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};
use std::path::{Path, PathBuf};

const NORM_EPS: f32 = 1e-5;
const LLM_NORM_EPS: f32 = 1e-6;
const FINAL_NORM_EPS: f32 = 1e-6;
const TILE_ROWS: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub in_channels: usize,
    pub ref_in_channels: usize,
    pub hidden: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub adaln_dim: usize,
    pub llm_features_dim: usize,
    pub num_layers: usize,
    pub split_qkv: bool,
}

impl Config {
    pub fn of(w: &Weights) -> Result<Self> {
        let inp = w.shape("input_proj.weight")?;
        let &[hidden, in_channels] = inp.as_slice() else {
            candle_core::bail!("not Ideogram 4.6: invalid input_proj.weight shape {inp:?}");
        };
        let ref_p = w.shape("ref_latent_proj.weight")?;
        let &[rh, ref_in_channels] = ref_p.as_slice() else {
            candle_core::bail!("not Ideogram 4.6: missing or invalid ref_latent_proj.weight {ref_p:?}");
        };
        if rh != hidden || !w.has("reference_latent_indicator.weight") {
            candle_core::bail!(
                "not Ideogram 4.6: ref_latent_proj shape {ref_p:?} / missing reference_latent_indicator"
            );
        }
        let llm = w.shape("llm_cond_proj.weight")?;
        let &[lh, llm_features_dim] = llm.as_slice() else {
            candle_core::bail!("not Ideogram 4.6: invalid llm_cond_proj.weight {llm:?}");
        };
        if lh != hidden {
            candle_core::bail!("not Ideogram 4.6: llm_cond_proj rows {lh} != hidden {hidden}");
        }
        let adaln = w.shape("adaln_proj.weight")?;
        let &[adaln_dim, ah] = adaln.as_slice() else {
            candle_core::bail!("not Ideogram 4.6: invalid adaln_proj.weight {adaln:?}");
        };
        if ah != hidden {
            candle_core::bail!("not Ideogram 4.6: adaln_proj cols {ah} != hidden {hidden}");
        }
        let norm_q = w.shape("layers.0.attention.norm_q.weight")?;
        let head_dim = norm_q.iter().product::<usize>();
        if head_dim == 0 || hidden % head_dim != 0 {
            candle_core::bail!("not Ideogram 4.6: hidden {hidden} not divisible by head_dim {head_dim}");
        }
        let num_heads = hidden / head_dim;
        let w1 = w.shape("layers.0.feed_forward.w1.weight")?;
        let &[intermediate_size, wh] = w1.as_slice() else {
            candle_core::bail!("not Ideogram 4.6: invalid layers.0.feed_forward.w1.weight {w1:?}");
        };
        if wh != hidden {
            candle_core::bail!("not Ideogram 4.6: w1 cols {wh} != hidden {hidden}");
        }
        let split_qkv = w.has("layers.0.attention.to_q.weight");
        if !split_qkv && !w.has("layers.0.attention.qkv.weight") {
            candle_core::bail!("not Ideogram 4.6: missing layers.0.attention.qkv or to_q");
        }
        let num_layers = (0..)
            .take_while(|i| w.has(&format!("layers.{i}.attention_norm1.weight")))
            .count();
        if num_layers == 0 {
            candle_core::bail!("not Ideogram 4.6: zero transformer layers");
        }
        Ok(Self {
            in_channels,
            ref_in_channels,
            hidden,
            num_heads,
            head_dim,
            intermediate_size,
            adaln_dim,
            llm_features_dim,
            num_layers,
            split_qkv,
        })
    }
}

enum AttnProj {
    Fused { qkv: H3Mat, o: H3Mat },
    Split { q: H3Mat, k: H3Mat, v: H3Mat, o: H3Mat },
}

struct Block {
    attn: AttnProj,
    norm_q: DeviceVec,
    norm_k: DeviceVec,
    w1: H3Mat,
    w2: H3Mat,
    w3: H3Mat,
    attn_norm1: DeviceVec,
    attn_norm2: DeviceVec,
    ffn_norm1: DeviceVec,
    ffn_norm2: DeviceVec,
    adaln_mod: H3Mat,
}

impl Block {
    fn load(w: &mut Weights, gpu: &ggml_rs_wgpu::WgpuBackend, cfg: Config, i: usize, prefer_q8: bool) -> Result<Self> {
        let p = format!("layers.{i}");
        let attn = if cfg.split_qkv {
            AttnProj::Split {
                q: H3Mat::load(w, gpu, &format!("{p}.attention.to_q"), prefer_q8, false)?,
                k: H3Mat::load(w, gpu, &format!("{p}.attention.to_k"), prefer_q8, false)?,
                v: H3Mat::load(w, gpu, &format!("{p}.attention.to_v"), prefer_q8, false)?,
                o: H3Mat::load(w, gpu, &format!("{p}.attention.to_out.0"), prefer_q8, false)?,
            }
        } else {
            AttnProj::Fused {
                qkv: H3Mat::load(w, gpu, &format!("{p}.attention.qkv"), prefer_q8, false)?,
                o: H3Mat::load(w, gpu, &format!("{p}.attention.o"), prefer_q8, false)?,
            }
        };
        Ok(Self {
            attn,
            norm_q: upload_vec(w, gpu, &format!("{p}.attention.norm_q.weight"), cfg.head_dim)?,
            norm_k: upload_vec(w, gpu, &format!("{p}.attention.norm_k.weight"), cfg.head_dim)?,
            w1: H3Mat::load(w, gpu, &format!("{p}.feed_forward.w1"), prefer_q8, false)?,
            w2: H3Mat::load(w, gpu, &format!("{p}.feed_forward.w2"), prefer_q8, false)?,
            w3: H3Mat::load(w, gpu, &format!("{p}.feed_forward.w3"), prefer_q8, false)?,
            attn_norm1: upload_vec(w, gpu, &format!("{p}.attention_norm1.weight"), cfg.hidden)?,
            attn_norm2: upload_vec(w, gpu, &format!("{p}.attention_norm2.weight"), cfg.hidden)?,
            ffn_norm1: upload_vec(w, gpu, &format!("{p}.ffn_norm1.weight"), cfg.hidden)?,
            ffn_norm2: upload_vec(w, gpu, &format!("{p}.ffn_norm2.weight"), cfg.hidden)?,
            // AdaLN modulation is tiny (`[18432, 512]`, bias `[18432]`): keep full F16 precision.
            adaln_mod: H3Mat::load(w, gpu, &format!("{p}.adaln_modulation"), false, false)?,
        })
    }
}

/// Pre-projected text + reference conditioning embeddings on GPU (`[cond_len, hidden]`),
/// computed once per prompt and reused across every denoising step.
pub struct PreparedCond {
    cond_emb: DeviceVec,
    text_len: usize,
    ref_len: usize,
    ref_grids: Vec<(usize, usize)>,
}

struct Scratch {
    seq: usize,
    img_tokens: usize,
    tile: usize,
    rope_key: (usize, Vec<(usize, usize)>, usize, usize),
    rope_table: DeviceVec,
    rope_tile: DeviceVec,
    latents_in: DeviceVec,
    img_emb: DeviceVec,
    x: DeviceVec,
    norm1: DeviceVec,
    norm_mod: DeviceVec,
    tile_in: DeviceVec,
    qkv_tile: DeviceVec,
    q_tile: DeviceVec,
    k_tile: DeviceVec,
    v_tile: DeviceVec,
    qq_tile: DeviceVec,
    kk_tile: DeviceVec,
    all_q: DeviceVec,
    kv: DeviceVec,
    att_tile: DeviceVec,
    o_tile: DeviceVec,
    o_all: DeviceVec,
    g_tile: DeviceVec,
    u_tile: DeviceVec,
    act_tile: DeviceVec,
    t_sin: DeviceVec,
    t_mid: DeviceVec,
    t_silu: DeviceVec,
    t_cond: DeviceVec,
    adaln_pre: DeviceVec,
    adaln_in: DeviceVec,
    adaln_silu: DeviceVec,
    mods: DeviceVec,
    final_scale: DeviceVec,
    img_x: DeviceVec,
    vel: DeviceVec,
}

pub struct WgpuIdeogram46 {
    gpu: ggml_rs_wgpu::WgpuBackend,
    cfg: Config,
    path: PathBuf,
    prefer_q8: bool,
    input_proj: H3Mat,
    ref_latent_proj: H3Mat,
    llm_cond_norm: DeviceVec,
    llm_cond_proj: H3Mat,
    t_mlp_in: H3Mat,
    t_mlp_out: H3Mat,
    adaln_proj: H3Mat,
    ind_text: DeviceVec,
    ind_ref: DeviceVec,
    ind_img: DeviceVec,
    /// Resident early blocks (`0..blocks.len()`); any remaining layers `blocks.len()..cfg.num_layers`
    /// stream from disk per step if VRAM could not hold all 34 blocks with activation headroom.
    blocks: Vec<Block>,
    final_adaln: H3Mat,
    final_linear: H3Mat,
    scratch: Option<Scratch>,
}

impl WgpuIdeogram46 {
    pub fn load_on(
        path: &Path,
        gpu: ggml_rs_wgpu::WgpuBackend,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self> {
        let mut w = Weights::open(path)?;
        let cfg = Config::of(&w)?;

        // Dense BF16/INT8/W4A8 block weights as Q8_0 when F16 (~18 GB) wouldn't leave comfortable
        // headroom on GPU (native GGUF K-quants stay in their native format regardless of prefer_q8).
        let block_params = 4 * cfg.hidden * cfg.hidden + 3 * cfg.hidden * cfg.intermediate_size;
        let f16_bytes = 2 * (block_params * cfg.num_layers) as u64;
        let prefer_q8 = match std::env::var("OAIY_IDEOGRAM46_WEIGHTS")
            .map(|v| v.to_ascii_lowercase())
            .as_deref()
        {
            Ok("f16") => false,
            Ok("q8_0" | "q8") => true,
            _ => !gpu.f16_tensor_cores() || !gpu.has_room(f16_bytes + (4u64 << 30)),
        };

        let input_proj = H3Mat::load(&mut w, &gpu, "input_proj", false, false)?;
        let ref_latent_proj = H3Mat::load(&mut w, &gpu, "ref_latent_proj", false, false)?;
        let llm_cond_norm = upload_vec(&mut w, &gpu, "llm_cond_norm.weight", cfg.llm_features_dim)?;
        let llm_cond_proj = H3Mat::load(&mut w, &gpu, "llm_cond_proj", prefer_q8, false)?;
        let t_mlp_in = H3Mat::load(&mut w, &gpu, "t_embedding.mlp_in", false, false)?;
        let t_mlp_out = H3Mat::load(&mut w, &gpu, "t_embedding.mlp_out", false, false)?;
        let adaln_proj = H3Mat::load(&mut w, &gpu, "adaln_proj", false, false)?;
        let final_adaln = H3Mat::load(&mut w, &gpu, "final_layer.adaln_modulation", false, false)?;
        let final_linear = H3Mat::load(&mut w, &gpu, "final_layer.linear", false, false)?;

        // Pre-combine per-role indicator embeddings (`[2, hidden]` each):
        // text: img[0] + ref[0], ref: img[0] + ref[1], output image: img[1] + ref[0].
        let img_ind = w
            .tensor("embed_image_indicator.weight", &Device::Cpu, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ref_ind = w
            .tensor("reference_latent_indicator.weight", &Device::Cpu, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let d = cfg.hidden;
        if img_ind.len() != 2 * d || ref_ind.len() != 2 * d {
            candle_core::bail!(
                "invalid indicator shapes: image={}, ref={} (expected {})",
                img_ind.len(),
                ref_ind.len(),
                2 * d
            );
        }
        let combine = |a: &[f32], b: &[f32]| -> DeviceVec {
            let v: Vec<f32> = a.iter().zip(b).map(|(x, y)| x + y).collect();
            let dv = gpu.vec(d);
            gpu.upload(&dv, &v);
            dv
        };
        let ind_text = combine(&img_ind[..d], &ref_ind[..d]);
        let ind_ref = combine(&img_ind[..d], &ref_ind[d..2 * d]);
        let ind_img = combine(&img_ind[d..2 * d], &ref_ind[..d]);

        // Load as many blocks resident as fit with >= 2.5 GiB headroom for activations & VAE;
        // any remaining layers stream cleanly per step on tight-VRAM GPUs.
        const HEADROOM: u64 = 2560 << 20;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            if i > 0 && gpu.room_known() && !gpu.has_room(HEADROOM) {
                break;
            }
            blocks.push(Block::load(&mut w, &gpu, cfg, i, prefer_q8)?);
            progress(i + 1, cfg.num_layers);
        }

        Ok(Self {
            gpu,
            cfg,
            path: path.to_path_buf(),
            prefer_q8,
            input_proj,
            ref_latent_proj,
            llm_cond_norm,
            llm_cond_proj,
            t_mlp_in,
            t_mlp_out,
            adaln_proj,
            ind_text,
            ind_ref,
            ind_img,
            blocks,
            final_adaln,
            final_linear,
            scratch: None,
        })
    }

    pub fn config(&self) -> Config {
        self.cfg
    }

    pub fn release_scratch(&mut self) {
        self.scratch = None;
        self.gpu.release_cached();
    }

    /// Pre-project text features (`[text_len, 53248]`) and optional reference latent tokens
    /// (`[ref_len, 512]`) into `[text_len + ref_len, hidden]` on GPU with their role indicator
    /// embeddings already added.
    pub fn prepare_conditioning(
        &mut self,
        text_features: &[f32],
        text_len: usize,
        ref_tokens: &[f32],
        ref_grids: &[(usize, usize)],
    ) -> Result<PreparedCond> {
        let d = self.cfg.hidden;
        let ref_len: usize = ref_grids.iter().map(|&(rh, rw)| rh * rw).sum();
        if text_len == 0 || text_features.len() != text_len * self.cfg.llm_features_dim {
            candle_core::bail!(
                "invalid Ideogram 4.6 text features: len {} for {text_len} x {}",
                text_features.len(),
                self.cfg.llm_features_dim
            );
        }
        if ref_tokens.len() != ref_len * self.cfg.ref_in_channels {
            candle_core::bail!(
                "invalid Ideogram 4.6 reference tokens: len {} for {ref_len} x {}",
                ref_tokens.len(),
                self.cfg.ref_in_channels
            );
        }
        let cond_len = text_len + ref_len;
        let cond_emb = self.gpu.vec(cond_len * d);

        // Process text in chunks of up to 256 tokens so `text_len * 53248 * 4` stays small in VRAM.
        const TEXT_CHUNK: usize = 256;
        let chunk_max = text_len.min(TEXT_CHUNK);
        let raw_buf = self.gpu.vec(chunk_max * self.cfg.llm_features_dim);
        let norm_buf = self.gpu.vec(chunk_max * self.cfg.llm_features_dim);
        let proj_buf = self.gpu.vec(chunk_max * d);

        let mut offset = 0usize;
        while offset < text_len {
            let take = (text_len - offset).min(TEXT_CHUNK);
            let slice = &text_features[offset * self.cfg.llm_features_dim..(offset + take) * self.cfg.llm_features_dim];
            self.gpu.upload(&first(&raw_buf, slice.len()), slice);
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            r.rmsnorm_rows(
                &first(&raw_buf, take * self.cfg.llm_features_dim),
                &self.llm_cond_norm,
                &first(&norm_buf, take * self.cfg.llm_features_dim),
                take,
                LLM_NORM_EPS,
            );
            self.llm_cond_proj
                .forward(r, &norm_buf, &proj_buf, take, true, true, None);
            r.add_bias_rows(&proj_buf, &self.ind_text, take, d);
            r.copy(&proj_buf, 0, &cond_emb, offset * d, take * d);
            rec.finish();
            offset += take;
        }
        drop((raw_buf, norm_buf, proj_buf));

        if ref_len > 0 {
            let ref_in = self.gpu.vec(ref_len * self.cfg.ref_in_channels);
            let ref_out = self.gpu.vec(ref_len * d);
            self.gpu.upload(&ref_in, ref_tokens);
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            self.ref_latent_proj
                .forward(r, &ref_in, &ref_out, ref_len, true, true, None);
            r.add_bias_rows(&ref_out, &self.ind_ref, ref_len, d);
            r.copy(&ref_out, 0, &cond_emb, text_len * d, ref_len * d);
            rec.finish();
        }

        Ok(PreparedCond {
            cond_emb,
            text_len,
            ref_len,
            ref_grids: ref_grids.to_vec(),
        })
    }

    fn scratch(&mut self, cond: &PreparedCond, grid_h: usize, grid_w: usize) -> Scratch {
        let img_tokens = grid_h * grid_w;
        let seq = cond.text_len + cond.ref_len + img_tokens;
        let rope_key = (cond.text_len, cond.ref_grids.clone(), grid_h, grid_w);
        if let Some(mut s) = self.scratch.take().filter(|s| s.seq == seq && s.img_tokens == img_tokens) {
            if s.rope_key != rope_key {
                let ids = build_position_ids(cond.text_len, &cond.ref_grids, grid_h, grid_w);
                let tbl = mrope_table(&ids, self.cfg.head_dim, DEFAULT_ROPE_THETA, DEFAULT_MROPE_SECTION);
                self.gpu.upload(&s.rope_table, &tbl);
                s.rope_key = rope_key;
            }
            return s;
        }
        let d = self.cfg.hidden;
        let ff = self.cfg.intermediate_size;
        let hd = self.cfg.head_dim;
        let heads = self.cfg.num_heads;
        let tile = seq.min(TILE_ROWS).max(1);
        let ids = build_position_ids(cond.text_len, &cond.ref_grids, grid_h, grid_w);
        let tbl = mrope_table(&ids, hd, DEFAULT_ROPE_THETA, DEFAULT_MROPE_SECTION);
        let rope_table = self.gpu.vec(seq * hd);
        self.gpu.upload(&rope_table, &tbl);

        Scratch {
            seq,
            img_tokens,
            tile,
            rope_key,
            rope_table,
            rope_tile: self.gpu.vec(tile * hd),
            latents_in: self.gpu.vec(img_tokens * self.cfg.in_channels),
            img_emb: self.gpu.vec(img_tokens * d),
            x: self.gpu.vec(seq * d),
            norm1: self.gpu.vec(seq * d),
            norm_mod: self.gpu.vec(seq * d),
            tile_in: self.gpu.vec(tile * d),
            qkv_tile: self.gpu.vec(if self.cfg.split_qkv { 1 } else { tile * 3 * d }),
            q_tile: self.gpu.vec(tile * d),
            k_tile: self.gpu.vec(tile * d),
            v_tile: self.gpu.vec(tile * d),
            qq_tile: self.gpu.vec(tile * d),
            kk_tile: self.gpu.vec(tile * d),
            all_q: self.gpu.vec(seq * d),
            kv: self.gpu.vec(seq * 2 * d),
            att_tile: self.gpu.vec(self.gpu.attention_rows_full_out_len(tile, heads, hd, seq)),
            o_tile: self.gpu.vec(tile * d),
            o_all: self.gpu.vec(seq * d),
            g_tile: self.gpu.vec(tile * ff),
            u_tile: self.gpu.vec(tile * ff),
            act_tile: self.gpu.vec(tile * ff),
            t_sin: self.gpu.vec(d),
            t_mid: self.gpu.vec(d),
            t_silu: self.gpu.vec(d),
            t_cond: self.gpu.vec(d),
            adaln_pre: self.gpu.vec(self.cfg.adaln_dim),
            adaln_in: self.gpu.vec(self.cfg.adaln_dim),
            adaln_silu: self.gpu.vec(self.cfg.adaln_dim),
            mods: self.gpu.vec(4 * d),
            final_scale: self.gpu.vec(d),
            img_x: self.gpu.vec(img_tokens * d),
            vel: self.gpu.vec(img_tokens * self.cfg.in_channels),
        }
    }

    fn run_block(r: &mut dyn ChainRecorder, cfg: Config, b: &Block, s: &Scratch) {
        let d = cfg.hidden;
        let heads = cfg.num_heads;
        let hd = cfg.head_dim;
        let ff = cfg.intermediate_size;
        let seq = s.seq;
        let tile = s.tile;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Per-block AdaLN modulation: [scale_msa, gate_msa, scale_mlp, gate_mlp].
        b.adaln_mod.forward(r, &s.adaln_in, &s.mods, 1, false, true, None);

        // 2. Attention branch: norm1(x) * (1 + scale_msa).
        r.rmsnorm_rows(&s.x, &b.attn_norm1, &s.norm1, seq, NORM_EPS);
        r.norm_mod_rows(&s.norm1, &s.norm_mod, seq, d, &s.mods, 0, None, RowNorm::None, 0.0);

        // Tiled QKV + QK-RMSNorm + interleaved MRoPE -> pack into all_q & kv.
        let mut r0 = 0usize;
        while r0 < seq {
            let take = (seq - r0).min(tile);
            let x_in = if r0 == 0 && take == seq {
                &s.norm_mod
            } else {
                r.copy(&s.norm_mod, r0 * d, &s.tile_in, 0, take * d);
                &s.tile_in
            };
            match &b.attn {
                AttnProj::Fused { qkv, .. } => {
                    qkv.forward(r, x_in, &s.qkv_tile, take, false, false, None);
                    r.copy_cols(&s.qkv_tile, &s.q_tile, take, d, 3 * d, 0);
                    r.copy_cols(&s.qkv_tile, &s.k_tile, take, d, 3 * d, d);
                    r.copy_cols(&s.qkv_tile, &s.v_tile, take, d, 3 * d, 2 * d);
                }
                AttnProj::Split { q, k, v, .. } => {
                    q.forward(r, x_in, &s.q_tile, take, false, false, None);
                    k.forward(r, x_in, &s.k_tile, take, false, false, None);
                    v.forward(r, x_in, &s.v_tile, take, false, false, None);
                }
            }
            r.rmsnorm_rows(&first(&s.q_tile, take * d), &b.norm_q, &s.qq_tile, take * heads, NORM_EPS);
            r.rmsnorm_rows(&first(&s.k_tile, take * d), &b.norm_k, &s.kk_tile, take * heads, NORM_EPS);
            let rope_in = if r0 == 0 && take == seq {
                &s.rope_table
            } else {
                r.copy(&s.rope_table, r0 * hd, &s.rope_tile, 0, take * hd);
                &s.rope_tile
            };
            r.rope_rows(&s.qq_tile, take, heads, hd, rope_in, true);
            r.rope_rows(&s.kk_tile, take, heads, hd, rope_in, true);
            r.copy(&s.qq_tile, 0, &s.all_q, r0 * d, take * d);
            r.store_rows(&s.kk_tile, &s.kv, take, d, r0, 2 * d, 0);
            r.store_rows(&s.v_tile, &s.kv, take, d, r0, 2 * d, d);
            r0 += take;
        }

        // Full bidirectional SDPA + output projection (tiled over queries).
        let o_proj = match &b.attn {
            AttnProj::Fused { o, .. } | AttnProj::Split { o, .. } => o,
        };
        let mut r0 = 0usize;
        while r0 < seq {
            let take = (seq - r0).min(tile);
            let q_in = if r0 == 0 && take == seq {
                &s.all_q
            } else {
                r.copy(&s.all_q, r0 * d, &s.qq_tile, 0, take * d);
                &s.qq_tile
            };
            r.attention_rows_full(q_in, &s.kv, &s.att_tile, take, heads, heads, hd, seq, scale);
            if r0 == 0 && take == seq {
                o_proj.forward(r, &s.att_tile, &s.o_all, take, false, false, None);
            } else {
                o_proj.forward(r, &s.att_tile, &s.o_tile, take, false, false, None);
                r.copy(&s.o_tile, 0, &s.o_all, r0 * d, take * d);
            }
            r0 += take;
        }

        // Post-attention norm2 + tanh-gated residual add (`x += tanh(gate_msa) * attn_norm2(o)`).
        r.rmsnorm_rows(&s.o_all, &b.attn_norm2, &s.norm1, seq, NORM_EPS);
        r.add_gated_rows(&s.x, &s.norm1, seq, d, &s.mods, d, true);

        // 3. FFN branch: ffn_norm1(x) * (1 + scale_mlp) -> w2(silu(w1) * w3) -> ffn_norm2 -> tanh-gated residual.
        r.rmsnorm_rows(&s.x, &b.ffn_norm1, &s.norm1, seq, NORM_EPS);
        r.norm_mod_rows(&s.norm1, &s.norm_mod, seq, d, &s.mods, 2 * d, None, RowNorm::None, 0.0);

        let mut r0 = 0usize;
        while r0 < seq {
            let take = (seq - r0).min(tile);
            let m_in = if r0 == 0 && take == seq {
                &s.norm_mod
            } else {
                r.copy(&s.norm_mod, r0 * d, &s.tile_in, 0, take * d);
                &s.tile_in
            };
            b.w1.forward(r, m_in, &s.g_tile, take, false, false, None);
            b.w3.forward(r, m_in, &s.u_tile, take, false, false, None);
            r.silu_mul(&s.g_tile, &s.u_tile, &s.act_tile, take * ff);
            // `ranged = true` guards w2 against FP16 overflow on SwiGLU product peaks.
            if r0 == 0 && take == seq {
                b.w2.forward(r, &s.act_tile, &s.o_all, take, true, false, None);
            } else {
                b.w2.forward(r, &s.act_tile, &s.o_tile, take, true, false, None);
                r.copy(&s.o_tile, 0, &s.o_all, r0 * d, take * d);
            }
            r0 += take;
        }

        r.rmsnorm_rows(&s.o_all, &b.ffn_norm2, &s.norm1, seq, NORM_EPS);
        r.add_gated_rows(&s.x, &s.norm1, seq, d, &s.mods, 3 * d, true);
    }

    /// Predict flow-matching velocity (`[grid_h * grid_w, 128]`) at model time `t_model` in `[0, 1]`
    /// (`0` = pure noise, `1` = clean data).
    pub fn predict(
        &mut self,
        latents: &[f32],
        t_model: f64,
        cond: &PreparedCond,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let cfg = self.cfg;
        let d = cfg.hidden;
        let img_tokens = grid_h * grid_w;
        let cond_len = cond.text_len + cond.ref_len;
        if latents.len() != img_tokens * cfg.in_channels {
            candle_core::bail!(
                "invalid Ideogram 4.6 latents length {} for {grid_h}x{grid_w} x {}",
                latents.len(),
                cfg.in_channels
            );
        }

        let s = self.scratch(cond, grid_h, grid_w);
        self.gpu.upload(&s.latents_in, latents);
        self.gpu.upload(&s.t_sin, &sinusoidal_timestep(t_model, d));

        let streaming = self.blocks.len() < cfg.num_layers;

        // Run input assembly, timestep embedding, and all resident blocks in one chain.
        {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();

            // Copy pre-projected [text; ref] tokens, project noisy image latents + image indicator.
            r.copy(&cond.cond_emb, 0, &s.x, 0, cond_len * d);
            self.input_proj
                .forward(r, &s.latents_in, &s.img_emb, img_tokens, false, true, None);
            r.add_bias_rows(&s.img_emb, &self.ind_img, img_tokens, d);
            r.copy(&s.img_emb, 0, &s.x, cond_len * d, img_tokens * d);

            // Timestep embedding: t_cond = mlp_out(silu(mlp_in(sinusoidal(t)))) -> adaln_in = silu(adaln_proj(t_cond)).
            self.t_mlp_in.forward(r, &s.t_sin, &s.t_mid, 1, false, true, None);
            r.mul_sigmoid(&s.t_mid, &s.t_mid, &s.t_silu, d);
            self.t_mlp_out.forward(r, &s.t_silu, &s.t_cond, 1, false, true, None);
            self.adaln_proj.forward(r, &s.t_cond, &s.adaln_pre, 1, false, true, None);
            r.mul_sigmoid(&s.adaln_pre, &s.adaln_pre, &s.adaln_in, cfg.adaln_dim);

            for b in &self.blocks {
                Self::run_block(r, cfg, b, &s);
            }

            if !streaming {
                // Final layer on output image tokens only:
                // scale = 1 + final_layer.adaln_modulation(silu(adaln_in))
                // out   = final_layer.linear(LayerNorm(img_x, eps=1e-6, no_affine) * scale)
                r.copy(&s.x, cond_len * d, &s.img_x, 0, img_tokens * d);
                r.mul_sigmoid(&s.adaln_in, &s.adaln_in, &s.adaln_silu, cfg.adaln_dim);
                self.final_adaln
                    .forward(r, &s.adaln_silu, &s.final_scale, 1, false, true, None);
                r.layernorm_mod_rows(&s.img_x, &s.norm_mod, img_tokens, d, &s.final_scale, 0, None, FINAL_NORM_EPS);
                self.final_linear
                    .forward(r, &s.norm_mod, &s.vel, img_tokens, false, true, None);
                r.read(&s.vel);
                let vel = rec
                    .finish()
                    .pop()
                    .ok_or_else(|| err("Ideogram 4.6 velocity readback missing"))?;
                self.scratch = Some(s);
                return Ok(vel);
            } else {
                rec.finish();
            }
        }

        // Streaming tail for tight-VRAM GPUs where not all 34 blocks fit resident.
        let mut w = Weights::open(&self.path)?;
        for i in self.blocks.len()..cfg.num_layers {
            let b = Block::load(&mut w, &self.gpu, cfg, i, self.prefer_q8)?;
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            Self::run_block(rec.as_mut(), cfg, &b, &s);
            rec.finish();
            drop(b);
        }

        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        r.copy(&s.x, cond_len * d, &s.img_x, 0, img_tokens * d);
        r.mul_sigmoid(&s.adaln_in, &s.adaln_in, &s.adaln_silu, cfg.adaln_dim);
        self.final_adaln
            .forward(r, &s.adaln_silu, &s.final_scale, 1, false, true, None);
        r.layernorm_mod_rows(&s.img_x, &s.norm_mod, img_tokens, d, &s.final_scale, 0, None, FINAL_NORM_EPS);
        self.final_linear
            .forward(r, &s.norm_mod, &s.vel, img_tokens, false, true, None);
        r.read(&s.vel);
        let vel = rec
            .finish()
            .pop()
            .ok_or_else(|| err("Ideogram 4.6 velocity readback missing"))?;
        self.scratch = Some(s);
        Ok(vel)
    }
}
