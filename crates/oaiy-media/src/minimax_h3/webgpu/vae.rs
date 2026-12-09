//! Shared MiniMax-H3 ViT VAE decoder (`minimax_h3_image_vae`, `minimax_h3_video_vae`,
//! `p_h3_image_vae`) and single-frame 6-level Causal 3D CNN encoder on WebGPU.
//!
//! Note: MiniMax-H3-Image and MiniMax-H3 video VAEs are NOT interchangeable (`patch_size_t = 1`,
//! `dim = 1024`, 2D RoPE `rot = 32` for H3-Image vs `patch_size_t = 4`, `dim = 2048`, 3D RoPE
//! `rot = 48` for H3 Video). Both are auto-detected from tensor shapes and validated by caller.

use super::{err, first, H3Mat, PreMat};
use crate::common::weights::Weights;
use crate::minimax_h3::{unpatchify_3d, LATENTS_MEAN, LATENTS_STD, PIXEL_MEAN, PIXEL_STD};
use candle_core::{DType, Device, Result};
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};
use std::path::Path;

const HEAD_DIM: usize = 64;
const PATCH_SPATIAL: usize = 16;
const NUM_REGISTERS: usize = 4;
const ROPE_THETA: f64 = 100.0;
const NORM_EPS: f32 = 1e-5;
const GN_GROUPS: usize = 32;
const GN_EPS: f32 = 1e-6;
const ATTN_Q_TILE: usize = 1024;
const ATTN_Q_TILE_COOP: usize = 16_384;

#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub patch_size_t: usize,
    pub vit_decoder_2d: bool,
    pub num_heads: usize,
    pub rot_dim: usize,
    pub prefix: String,
}

impl VaeConfig {
    pub fn detect(w: &Weights) -> Result<Self> {
        let prefix = ["", "first_stage_model."]
            .into_iter()
            .find(|p| w.has(&format!("{p}decoder.proj_out.weight")))
            .ok_or_else(|| err("MiniMax-H3 VAE missing decoder.proj_out.weight"))?
            .to_string();
        if w.has(&format!("{prefix}decoder.blocks.0.scale1")) && !w.has(&format!("{prefix}decoder.transformer_blocks.0.scale1")) {
            candle_core::bail!("Sol-H3-VAE checkpoints are not supported yet; use minimax_h3_video_vae_fp16 or minimax_h3_image_vae_fp16");
        }
        let proj = w.shape(&format!("{prefix}decoder.proj_out.weight"))?;
        let &[out_dim, hidden_size] = proj.as_slice() else {
            candle_core::bail!("decoder.proj_out.weight: expected 2D shape, got {proj:?}");
        };
        let unit = 3 * PATCH_SPATIAL * PATCH_SPATIAL;
        if out_dim == 0 || out_dim % unit != 0 {
            candle_core::bail!("decoder.proj_out.weight: invalid out_dim {out_dim}");
        }
        let patch_size_t = out_dim / unit;
        if patch_size_t != 1 && patch_size_t != 4 {
            candle_core::bail!("unsupported MiniMax-H3 VAE patch_size_t {patch_size_t} (expected 1 or 4)");
        }
        if hidden_size == 0 || hidden_size % HEAD_DIM != 0 {
            candle_core::bail!("invalid MiniMax-H3 VAE hidden_size {hidden_size}");
        }
        let num_layers = (0..)
            .take_while(|&i| w.has(&format!("{prefix}decoder.transformer_blocks.{i}.norm1.weight")))
            .count();
        if num_layers == 0 {
            candle_core::bail!("MiniMax-H3 VAE has no decoder.transformer_blocks");
        }
        let vit_decoder_2d = patch_size_t == 1 && hidden_size == 1024;
        let rot_dim = if vit_decoder_2d { 32 } else { 48 };
        Ok(Self {
            hidden_size,
            num_layers,
            patch_size_t,
            vit_decoder_2d,
            num_heads: hidden_size / HEAD_DIM,
            rot_dim,
            prefix,
        })
    }
}

/// Convert DiT diffusion latents `[24, T, H, W]` into raw VAE latents (`z * std + mean`).
pub fn dit_to_vae_latents(z: &mut [f32], t: usize, h: usize, w: usize) {
    let plane = t * h * w;
    debug_assert_eq!(z.len(), 24 * plane);
    for c in 0..24 {
        let m = LATENTS_MEAN[c];
        let s = LATENTS_STD[c];
        for v in &mut z[c * plane..(c + 1) * plane] {
            *v = *v * s + m;
        }
    }
}

/// Convert raw VAE latents `[24, T, H, W]` into DiT diffusion latents (`(z - mean) / std`).
pub fn vae_to_dit_latents(z: &mut [f32], t: usize, h: usize, w: usize) {
    let plane = t * h * w;
    debug_assert_eq!(z.len(), 24 * plane);
    for c in 0..24 {
        let m = LATENTS_MEAN[c];
        let inv_s = 1.0 / LATENTS_STD[c];
        for v in &mut z[c * plane..(c + 1) * plane] {
            *v = (*v - m) * inv_s;
        }
    }
}

struct DecoderBlock {
    norm1: DeviceVec,
    norm2: DeviceVec,
    /// De-interleaved at load time from `[num_heads, 3, 64, dim]` -> `[3, num_heads, 64, dim]`.
    to_qkv: H3Mat,
    to_out: H3Mat,
    w1: H3Mat,
    w2: H3Mat,
    scale1: DeviceVec,
    scale2: DeviceVec,
}

pub struct MiniMaxH3VaeDecoder {
    gpu: ggml_rs_wgpu::WgpuBackend,
    pub cfg: VaeConfig,
    post_quant_w: Vec<f32>,
    post_quant_b: Vec<f32>,
    x_embedder: H3Mat,
    /// `[5, dim]`: 4 learned `register_tokens` followed by 1 zero token (`minimax_h3_vae.hpp:522-525`).
    registers: Vec<f32>,
    ones_hd: DeviceVec,
    blocks: Vec<DecoderBlock>,
    /// `[2 * dim]`: `(weight - 1)` then `bias` for `norm_mod_rows(..., RowNorm::Layer, 1e-5)`.
    norm_out: DeviceVec,
    proj_out: H3Mat,
}

fn read_f32(w: &mut Weights, key: &str, expect: usize) -> Result<Vec<f32>> {
    let v = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if v.len() != expect {
        candle_core::bail!("{key}: expected {expect} floats, got {}", v.len());
    }
    Ok(v)
}

fn up_f32(gpu: &ggml_rs_wgpu::WgpuBackend, vals: &[f32]) -> DeviceVec {
    let dv = gpu.vec(vals.len());
    gpu.upload(&dv, vals);
    dv
}

/// De-interleave `to_qkv` rows on the host from `[num_heads, 3, head_dim, dim]` into
/// `[3, num_heads, head_dim, dim]` (`minimax_h3_vae.hpp:327-333`), copying raw F16 rows directly
/// when the checkpoint stores plain F16 so loading can run on a background prefetch thread.
fn prefetch_deinterleaved_qkv(
    w: &mut Weights,
    prefix: &str,
    dim: usize,
    num_heads: usize,
) -> Result<PreMat> {
    let wk = format!("{prefix}.weight");
    let raw_b = read_f32(w, &format!("{prefix}.bias"), 3 * dim)?;
    let mut out_b = vec![0.0f32; 3 * dim];
    for h in 0..num_heads {
        for part in 0..3 {
            let src_r0 = (h * 3 + part) * HEAD_DIM;
            let dst_r0 = part * dim + h * HEAD_DIM;
            out_b[dst_r0..dst_r0 + HEAD_DIM].copy_from_slice(&raw_b[src_r0..src_r0 + HEAD_DIM]);
        }
    }
    if let Some((raw_bytes, _)) = w.raw_f16(&wk)? {
        let expect_bytes = 3 * dim * dim * 2;
        if raw_bytes.len() == expect_bytes {
            let row_bytes = dim * 2;
            let mut out_bytes = vec![0u8; expect_bytes];
            for h in 0..num_heads {
                for part in 0..3 {
                    let src_r0 = (h * 3 + part) * HEAD_DIM;
                    let dst_r0 = part * dim + h * HEAD_DIM;
                    out_bytes[dst_r0 * row_bytes..(dst_r0 + HEAD_DIM) * row_bytes]
                        .copy_from_slice(&raw_bytes[src_r0 * row_bytes..(src_r0 + HEAD_DIM) * row_bytes]);
                }
            }
            if let Some(pm) = PreMat::from_f16_bytes_checked(out_bytes, Some(out_b.clone()), 3 * dim, dim) {
                return Ok(pm);
            }
        }
    }
    let raw_w = read_f32(w, &wk, 3 * dim * dim)?;
    let mut out_w = vec![0.0f32; 3 * dim * dim];
    for h in 0..num_heads {
        for part in 0..3 {
            let src_r0 = (h * 3 + part) * HEAD_DIM;
            let dst_r0 = part * dim + h * HEAD_DIM;
            out_w[dst_r0 * dim..(dst_r0 + HEAD_DIM) * dim]
                .copy_from_slice(&raw_w[src_r0 * dim..(src_r0 + HEAD_DIM) * dim]);
        }
    }
    Ok(PreMat::from_f32_host(out_w, Some(out_b), 3 * dim, dim))
}

/// Reusable GPU scratch buffers for batched spatial ViT decoder tiles of identical `(nf, lh, lw)` shape.
struct DecoderScratch {
    nf: usize,
    lh: usize,
    lw: usize,
    cap: usize,
    q_tile: usize,
    pq_dev: DeviceVec,
    reg_dev: DeviceVec,
    rope_dev: DeviceVec,
    x: DeviceVec,
    normed: DeviceVec,
    qkv: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    qq: DeviceVec,
    kk: DeviceVec,
    kv: DeviceVec,
    att: DeviceVec,
    q_sub: DeviceVec,
    kv_sub: DeviceVec,
    att_full: DeviceVec,
    o: DeviceVec,
    ff_proj: DeviceVec,
    ff_act: DeviceVec,
    patches_dev: DeviceVec,
}

impl MiniMaxH3VaeDecoder {
    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let mut w = Weights::open(path)?;
        let cfg = VaeConfig::detect(&w)?;
        let p = &cfg.prefix;
        let dim = cfg.hidden_size;

        let post_quant_w = read_f32(&mut w, &format!("{p}post_quant_conv.weight"), 24 * 24)?;
        let post_quant_b = if w.has(&format!("{p}post_quant_conv.bias")) {
            read_f32(&mut w, &format!("{p}post_quant_conv.bias"), 24)?
        } else {
            vec![0.0f32; 24]
        };
        let x_embedder = H3Mat::load(&mut w, &gpu, &format!("{p}decoder.x_embedder"), false, true)?;
        let mut registers = read_f32(&mut w, &format!("{p}decoder.register_tokens"), NUM_REGISTERS * dim)?;
        registers.resize((NUM_REGISTERS + 1) * dim, 0.0);

        let ones_hd = up_f32(&gpu, &vec![1.0f32; HEAD_DIM]);
        struct PrefetchedVaeBlock {
            norm1: Vec<f32>,
            norm2: Vec<f32>,
            to_qkv: PreMat,
            to_out: PreMat,
            w1: PreMat,
            w2: PreMat,
            scale1: Vec<f32>,
            scale2: Vec<f32>,
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<PrefetchedVaeBlock>>(1);
        let path_owned = path.to_path_buf();
        let p_owned = p.clone();
        let num_layers = cfg.num_layers;
        let num_heads = cfg.num_heads;
        let reader = std::thread::spawn(move || {
            let mut rw = match Weights::open(&path_owned) {
                Ok(rw) => rw,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            for i in 0..num_layers {
                let bp = format!("{p_owned}decoder.transformer_blocks.{i}");
                let item = (|| -> Result<PrefetchedVaeBlock> {
                    Ok(PrefetchedVaeBlock {
                        norm1: read_f32(&mut rw, &format!("{bp}.norm1.weight"), dim)?,
                        norm2: read_f32(&mut rw, &format!("{bp}.norm2.weight"), dim)?,
                        to_qkv: prefetch_deinterleaved_qkv(&mut rw, &format!("{bp}.attn.to_qkv"), dim, num_heads)?,
                        to_out: PreMat::read_host(&mut rw, &format!("{bp}.attn.to_out"), false)?,
                        w1: PreMat::read_host(&mut rw, &format!("{bp}.ff.w1"), false)?,
                        w2: PreMat::read_host(&mut rw, &format!("{bp}.ff.w2"), false)?,
                        scale1: read_f32(&mut rw, &format!("{bp}.scale1"), dim)?,
                        scale2: read_f32(&mut rw, &format!("{bp}.scale2"), dim)?,
                    })
                })();
                if tx.send(item).is_err() {
                    break;
                }
            }
        });
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let pf = rx
                .recv()
                .map_err(|_| err("VAE decoder prefetch thread exited unexpectedly"))??;
            blocks.push(DecoderBlock {
                norm1: up_f32(&gpu, &pf.norm1),
                norm2: up_f32(&gpu, &pf.norm2),
                to_qkv: pf.to_qkv.upload(&gpu, false)?,
                to_out: pf.to_out.upload(&gpu, false)?,
                w1: pf.w1.upload(&gpu, false)?,
                w2: pf.w2.upload(&gpu, false)?,
                scale1: up_f32(&gpu, &pf.scale1),
                scale2: up_f32(&gpu, &pf.scale2),
            });
        }
        drop(rx);
        let _ = reader.join();

        let mut no_w = read_f32(&mut w, &format!("{p}decoder.norm_out.weight"), dim)?;
        for x in &mut no_w {
            *x -= 1.0;
        }
        no_w.extend(read_f32(&mut w, &format!("{p}decoder.norm_out.bias"), dim)?);
        let norm_out = up_f32(&gpu, &no_w);
        let proj_out = H3Mat::load(&mut w, &gpu, &format!("{p}decoder.proj_out"), false, true)?;

        Ok(Self {
            gpu,
            cfg,
            post_quant_w,
            post_quant_b,
            x_embedder,
            registers,
            ones_hd,
            blocks,
            norm_out,
            proj_out,
        })
    }

    fn build_rope_table(&self, nf: usize, lh: usize, lw: usize) -> Vec<f32> {
        let mut omega = [0.0f32; 8];
        for j in 0..8 {
            omega[j] = (1.0 / ROPE_THETA.powf((2 * j) as f64 / 16.0)) as f32;
        }
        let two_pi = std::f32::consts::TAU;
        let global_rows = NUM_REGISTERS + 1;
        let seq = nf * lh * lw + global_rows;
        let rot = self.cfg.rot_dim;
        let mut table = vec![0.0f32; seq * rot];
        let mut row = 0usize;
        for t in 0..nf {
            let time = if self.cfg.patch_size_t == 1 {
                0.5 / 7.0
            } else {
                (t as f32 + 0.5) / (nf as f32)
            };
            let pt = (2.0 * time - 1.0) * two_pi;
            for h in 0..lh {
                let ph = (2.0 * ((h as f32 + 0.5) / (lh as f32)) - 1.0) * two_pi;
                for w in 0..lw {
                    let pw = (2.0 * ((w as f32 + 0.5) / (lw as f32)) - 1.0) * two_pi;
                    let dst = &mut table[row * rot..(row + 1) * rot];
                    let axes: &[f32] = if self.cfg.vit_decoder_2d { &[ph, pw] } else { &[pt, ph, pw] };
                    for (ai, &pos) in axes.iter().enumerate() {
                        for j in 0..8 {
                            let angle = pos * omega[j];
                            let k = ai * 8 + j;
                            // `[sin, cos]` per pair for `ChainRecorder::rope_partial_rows`.
                            dst[2 * k] = angle.sin();
                            dst[2 * k + 1] = angle.cos();
                        }
                    }
                    row += 1;
                }
            }
        }
        // Global register & zero tokens have angle 0 => (sin=0, cos=1).
        for _ in 0..global_rows {
            let dst = &mut table[row * rot..(row + 1) * rot];
            for k in 0..(rot / 2) {
                dst[2 * k] = 0.0;
                dst[2 * k + 1] = 1.0;
            }
            row += 1;
        }
        table
    }

    fn attn_q_tile(&self, seq: usize) -> usize {
        let cap = if self.gpu.has_coop16() { ATTN_Q_TILE_COOP } else { ATTN_Q_TILE };
        seq.min(cap)
    }

    fn pick_tile_batch(&self, nf: usize, lh: usize, lw: usize, count: usize) -> usize {
        if count <= 1 {
            return 1;
        }
        let num_patches = nf * lh * lw;
        let seq = num_patches + NUM_REGISTERS + 1;
        let dim = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let out_dim = 3 * self.cfg.patch_size_t * PATCH_SPATIAL * PATCH_SPATIAL;
        let q_tile = self.attn_q_tile(seq);
        let att_len = self.gpu.attention_rows_full_out_len(q_tile, heads, HEAD_DIM, seq);
        let max_bind = self.gpu.max_binding_bytes();
        let per_tile_bytes = ((seq as u64) * 26 * (dim as u64)
            + (num_patches as u64) * (out_dim as u64 + 24)
            + (seq as u64) * (self.cfg.rot_dim as u64))
            * 4;
        let base_bytes = ((q_tile * dim + seq * 2 * dim + att_len + (NUM_REGISTERS + 1) * dim) as u64) * 4;
        // Reserve extra headroom for ggml-rs-wgpu transient matmul activation buffers.
        let headroom = 512u64 << 20;
        for &target in &[6usize, 4, 2, 1] {
            let cand = target.min(count);
            if cand <= 1 {
                return 1;
            }
            if cand * seq > 65_535 {
                continue;
            }
            let largest_buf = (cand as u64) * (seq as u64) * 8 * (dim as u64) * 4;
            if largest_buf > max_bind {
                continue;
            }
            let need = base_bytes.saturating_add(per_tile_bytes.saturating_mul(cand as u64)).saturating_add(headroom);
            if if self.gpu.room_known() { self.gpu.has_room(need) } else { cand <= 4 } {
                return cand;
            }
        }
        1
    }

    fn ensure_scratch<'a>(
        &self,
        slot: &'a mut Option<DecoderScratch>,
        nf: usize,
        lh: usize,
        lw: usize,
        cap: usize,
    ) -> &'a DecoderScratch {
        let reuse = slot
            .as_ref()
            .is_some_and(|s| s.nf == nf && s.lh == lh && s.lw == lw && s.cap >= cap);
        if !reuse {
            // Drop old buffers before allocating new ones to keep peak VRAM low.
            *slot = None;
            let num_patches = nf * lh * lw;
            let dim = self.cfg.hidden_size;
            let heads = self.cfg.num_heads;
            let seq = num_patches + NUM_REGISTERS + 1;
            let total_seq = cap * seq;
            let rope_single = self.build_rope_table(nf, lh, lw);
            let mut rope_batched = Vec::with_capacity(cap * rope_single.len());
            for _ in 0..cap {
                rope_batched.extend_from_slice(&rope_single);
            }
            let q_tile = self.attn_q_tile(seq);
            let att_len = self.gpu.attention_rows_full_out_len(q_tile, heads, HEAD_DIM, seq);
            let need_slice = cap > 1 || seq > q_tile;
            let out_dim = 3 * self.cfg.patch_size_t * PATCH_SPATIAL * PATCH_SPATIAL;
            *slot = Some(DecoderScratch {
                nf,
                lh,
                lw,
                cap,
                q_tile,
                pq_dev: self.gpu.vec(cap * num_patches * 24),
                reg_dev: up_f32(&self.gpu, &self.registers),
                rope_dev: up_f32(&self.gpu, &rope_batched),
                x: self.gpu.vec(total_seq * dim),
                normed: self.gpu.vec(total_seq * dim),
                qkv: self.gpu.vec(total_seq * 3 * dim),
                q: self.gpu.vec(total_seq * dim),
                k: self.gpu.vec(total_seq * dim),
                v: self.gpu.vec(total_seq * dim),
                qq: self.gpu.vec(total_seq * dim),
                kk: self.gpu.vec(total_seq * dim),
                kv: self.gpu.vec(total_seq * 2 * dim),
                att: self.gpu.vec(att_len),
                q_sub: self.gpu.vec(if need_slice { q_tile * dim } else { 1 }),
                kv_sub: self.gpu.vec(if cap > 1 { seq * 2 * dim } else { 1 }),
                att_full: self.gpu.vec(if need_slice { total_seq * dim } else { 1 }),
                o: self.gpu.vec(total_seq * dim),
                ff_proj: self.gpu.vec(total_seq * 8 * dim),
                ff_act: self.gpu.vec(total_seq * 4 * dim),
                patches_dev: self.gpu.vec(cap * num_patches * out_dim),
            });
        }
        slot.as_ref().expect("decoder scratch initialized")
    }

    /// Decode a batch of identical-shape raw (already `dit_to_vae`) latent tiles `[24, nf, lh, lw]`
    /// into RGB pixels `[3, nf * patch_size_t, lh * 16, lw * 16]` clamped to `[0, 1]`.
    /// Linear, norm, RoPE, and SwiGLU ops run batched across all tiles so the 36-layer ViT weights
    /// are read once per batch, while self-attention executes independently per tile (preserving the
    /// exact semantic per-tile RoPE and preventing cross-tile leakage).
    fn decode_raw_tile_batch(
        &self,
        tiles: &[&[f32]],
        nf: usize,
        lh: usize,
        lw: usize,
        scratch_slot: &mut Option<DecoderScratch>,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = tiles.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let num_patches = nf * lh * lw;
        let dim = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let seq = num_patches + NUM_REGISTERS + 1;
        let total_patches = batch * num_patches;
        let total_seq = batch * seq;
        let out_dim = 3 * self.cfg.patch_size_t * PATCH_SPATIAL * PATCH_SPATIAL;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();

        // Permute each [24, nf, lh, lw] -> [num_patches, 24] and apply post_quant_conv (1x1, 24->24).
        let mut pq = vec![0.0f32; total_patches * 24];
        for (bi, raw_z) in tiles.iter().enumerate() {
            let base = bi * num_patches * 24;
            for i in 0..num_patches {
                let mut src_c = [0.0f32; 24];
                for c in 0..24 {
                    src_c[c] = raw_z[c * num_patches + i];
                }
                let dst = &mut pq[base + i * 24..base + (i + 1) * 24];
                for co in 0..24 {
                    let wr = &self.post_quant_w[co * 24..(co + 1) * 24];
                    let mut acc = self.post_quant_b[co];
                    for ci in 0..24 {
                        acc += wr[ci] * src_c[ci];
                    }
                    dst[co] = acc;
                }
            }
        }

        let sc = self.ensure_scratch(scratch_slot, nf, lh, lw, batch);
        self.gpu.upload_at(&sc.pq_dev, 0, &pq);

        let x = first(&sc.x, total_seq * dim);
        let normed = first(&sc.normed, total_seq * dim);
        let qkv = first(&sc.qkv, total_seq * 3 * dim);
        let q = first(&sc.q, total_seq * dim);
        let k = first(&sc.k, total_seq * dim);
        let v = first(&sc.v, total_seq * dim);
        let qq = first(&sc.qq, total_seq * dim);
        let kk = first(&sc.kk, total_seq * dim);
        let kv = first(&sc.kv, total_seq * 2 * dim);
        let o = first(&sc.o, total_seq * dim);
        let ff_proj = first(&sc.ff_proj, total_seq * 8 * dim);
        let ff_act = first(&sc.ff_act, total_seq * 4 * dim);
        let rope_dev = first(&sc.rope_dev, total_seq * self.cfg.rot_dim);
        let q_tile = sc.q_tile;

        // Keep the entire tile-batch decode in a single `Recorder` so `att16` and `x16`/`range`
        // stay recycled across all 36 blocks while pieces stream automatically at `piece_flops`.
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        if batch == 1 {
            self.x_embedder.forward(
                &mut *rec,
                &first(&sc.pq_dev, num_patches * 24),
                &first(&x, num_patches * dim),
                num_patches,
                false,
                true,
                None,
            );
            rec.copy(&sc.reg_dev, 0, &x, num_patches * dim, (NUM_REGISTERS + 1) * dim);
        } else {
            let emb = first(&normed, total_patches * dim);
            self.x_embedder.forward(
                &mut *rec,
                &first(&sc.pq_dev, total_patches * 24),
                &emb,
                total_patches,
                false,
                true,
                None,
            );
            for bi in 0..batch {
                rec.copy(&emb, bi * num_patches * dim, &x, bi * seq * dim, num_patches * dim);
                rec.copy(&sc.reg_dev, 0, &x, (bi * seq + num_patches) * dim, (NUM_REGISTERS + 1) * dim);
            }
        }

        for blk in &self.blocks {
            rec.rmsnorm_rows(&x, &blk.norm1, &normed, total_seq, NORM_EPS);
            blk.to_qkv.forward(&mut *rec, &normed, &qkv, total_seq, true, false, None);
            rec.copy_cols(&qkv, &q, total_seq, dim, 3 * dim, 0);
            rec.copy_cols(&qkv, &k, total_seq, dim, 3 * dim, dim);
            rec.copy_cols(&qkv, &v, total_seq, dim, 3 * dim, 2 * dim);
            rec.rmsnorm_rows(&q, &self.ones_hd, &qq, total_seq * heads, NORM_EPS);
            rec.rmsnorm_rows(&k, &self.ones_hd, &kk, total_seq * heads, NORM_EPS);
            rec.rope_partial_rows(&qq, total_seq, heads, HEAD_DIM, self.cfg.rot_dim, &rope_dev);
            rec.rope_partial_rows(&kk, total_seq, heads, HEAD_DIM, self.cfg.rot_dim, &rope_dev);
            rec.store_rows(&kk, &kv, total_seq, dim, 0, 2 * dim, 0);
            rec.store_rows(&v, &kv, total_seq, dim, 0, 2 * dim, dim);
            if batch == 1 && seq <= q_tile {
                rec.attention_rows_full(&qq, &kv, &sc.att, seq, heads, heads, HEAD_DIM, seq, scale);
                blk.to_out.forward(&mut *rec, &first(&sc.att, seq * dim), &o, seq, true, false, None);
            } else {
                let att_full = first(&sc.att_full, total_seq * dim);
                for bi in 0..batch {
                    let kv_tile = if batch == 1 {
                        &kv
                    } else {
                        rec.copy(&kv, bi * seq * 2 * dim, &sc.kv_sub, 0, seq * 2 * dim);
                        &sc.kv_sub
                    };
                    let q_base = bi * seq * dim;
                    let mut off = 0usize;
                    while off < seq {
                        let take = (seq - off).min(q_tile);
                        rec.copy(&qq, q_base + off * dim, &sc.q_sub, 0, take * dim);
                        rec.attention_rows_full(&sc.q_sub, kv_tile, &sc.att, take, heads, heads, HEAD_DIM, seq, scale);
                        rec.copy(&sc.att, 0, &att_full, q_base + off * dim, take * dim);
                        off += take;
                    }
                }
                blk.to_out.forward(&mut *rec, &att_full, &o, total_seq, true, false, None);
            }
            rec.add_gated_rows(&x, &o, total_seq, dim, &blk.scale1, 0, false);

            rec.rmsnorm_rows(&x, &blk.norm2, &normed, total_seq, NORM_EPS);
            blk.w1.forward(&mut *rec, &normed, &ff_proj, total_seq, true, false, None);
            rec.silu_mul_split_rows(&ff_proj, &ff_act, total_seq);
            blk.w2.forward(&mut *rec, &ff_act, &o, total_seq, true, false, None);
            rec.add_gated_rows(&x, &o, total_seq, dim, &blk.scale2, 0, false);
        }

        let patches_in = if batch == 1 {
            first(&x, num_patches * dim)
        } else {
            let packed = first(&q, total_patches * dim);
            for bi in 0..batch {
                rec.copy(&x, bi * seq * dim, &packed, bi * num_patches * dim, num_patches * dim);
            }
            packed
        };
        let patches_norm = first(&normed, total_patches * dim);
        let patches_out = first(&sc.patches_dev, total_patches * out_dim);
        rec.norm_mod_rows(
            &patches_in,
            &patches_norm,
            total_patches,
            dim,
            &self.norm_out,
            0,
            Some(dim),
            RowNorm::Layer,
            NORM_EPS,
        );
        self.proj_out.forward(&mut *rec, &patches_norm, &patches_out, total_patches, false, true, None);
        rec.read_range(&sc.patches_dev, 0, total_patches * out_dim);
        let all_patches = rec.finish().into_iter().next().unwrap_or_default();

        let tile_patch_len = num_patches * out_dim;
        let ch_stride = (nf * self.cfg.patch_size_t) * (lh * PATCH_SPATIAL) * (lw * PATCH_SPATIAL);
        let mut results = Vec::with_capacity(batch);
        for bi in 0..batch {
            let slice = &all_patches[bi * tile_patch_len..(bi + 1) * tile_patch_len];
            let mut pixels = unpatchify_3d(slice, 3, nf, lh, lw, self.cfg.patch_size_t, PATCH_SPATIAL, PATCH_SPATIAL);
            for c in 0..3 {
                let m = PIXEL_MEAN[c];
                let s = PIXEL_STD[c];
                for p in &mut pixels[c * ch_stride..(c + 1) * ch_stride] {
                    *p = (*p * s + m).clamp(0.0, 1.0);
                }
            }
            results.push(pixels);
        }
        Ok(results)
    }

    /// Decode a raw (already `dit_to_vae`) latent `[24, nf, lh, lw]` with smooth semantic spatial tiling,
    /// batching identical-shape `(th, tw)` tiles to reuse the 36-layer ViT decoder weights in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn decode_raw_spatially_tiled(
        &self,
        raw_z: &[f32],
        nf: usize,
        lh: usize,
        lw: usize,
        tile_px: usize,
        overlap_frac: f32,
        scratch: &mut Option<DecoderScratch>,
        mut on_tile: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        let tile_l = (tile_px / PATCH_SPATIAL).max(4);
        let ov_l = ((tile_l as f32) * overlap_frac).round() as usize;
        let ov_l = ov_l.min(tile_l / 2);
        let ys = tile_starts(lh, tile_l, ov_l);
        let xs = tile_starts(lw, tile_l, ov_l);
        let total = ys.len() * xs.len();
        if total == 1 {
            let mut res = self.decode_raw_tile_batch(&[raw_z], nf, lh, lw, scratch)?;
            on_tile(1, 1);
            return Ok(res.pop().unwrap_or_default());
        }

        let out_t = nf * self.cfg.patch_size_t;
        let out_h = lh * PATCH_SPATIAL;
        let out_w = lw * PATCH_SPATIAL;
        let out_plane = out_h * out_w;
        let mut acc = vec![0.0f32; 3 * out_t * out_plane];
        let mut wsum = vec![0.0f32; out_plane];

        struct TileJob {
            y0: usize,
            x0: usize,
            th: usize,
            tw: usize,
            wy: Vec<f32>,
            wx: Vec<f32>,
            sub: Vec<f32>,
        }

        // Group identical `(th, tw)` tiles together (for standard grids all tiles share `(16, 16)`).
        let mut groups: Vec<((usize, usize), Vec<TileJob>)> = Vec::new();
        for (yi, &y0) in ys.iter().enumerate() {
            let th = tile_l.min(lh - y0);
            let wy = feather_1d(
                th * PATCH_SPATIAL,
                if yi > 0 { ov_l * PATCH_SPATIAL } else { 0 },
                if yi + 1 < ys.len() { ov_l * PATCH_SPATIAL } else { 0 },
            );
            for (xi, &x0) in xs.iter().enumerate() {
                let tw = tile_l.min(lw - x0);
                let wx = feather_1d(
                    tw * PATCH_SPATIAL,
                    if xi > 0 { ov_l * PATCH_SPATIAL } else { 0 },
                    if xi + 1 < xs.len() { ov_l * PATCH_SPATIAL } else { 0 },
                );
                let mut sub = vec![0.0f32; 24 * nf * th * tw];
                for c in 0..24 {
                    for t in 0..nf {
                        for r in 0..th {
                            let s = ((c * nf + t) * lh + (y0 + r)) * lw + x0;
                            let d = ((c * nf + t) * th + r) * tw;
                            sub[d..d + tw].copy_from_slice(&raw_z[s..s + tw]);
                        }
                    }
                }
                let job = TileJob { y0, x0, th, tw, wy: wy.clone(), wx, sub };
                if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == (th, tw)) {
                    list.push(job);
                } else {
                    groups.push(((th, tw), vec![job]));
                }
            }
        }

        let mut done = 0usize;
        for ((th, tw), jobs) in groups {
            let max_batch = if let Some(s) = scratch.as_ref().filter(|s| s.nf == nf && s.lh == th && s.lw == tw) {
                s.cap.min(jobs.len()).max(1)
            } else {
                // Drop previous-shape scratch before querying free VRAM for the new tile shape.
                *scratch = None;
                self.pick_tile_batch(nf, th, tw, jobs.len())
            };
            for chunk in jobs.chunks(max_batch) {
                let refs: Vec<&[f32]> = chunk.iter().map(|j| j.sub.as_slice()).collect();
                let decoded = self.decode_raw_tile_batch(&refs, nf, th, tw, scratch)?;
                for (job, dec) in chunk.iter().zip(decoded.iter()) {
                    let ph = job.th * PATCH_SPATIAL;
                    let pw = job.tw * PATCH_SPATIAL;
                    let py0 = job.y0 * PATCH_SPATIAL;
                    let px0 = job.x0 * PATCH_SPATIAL;
                    for r in 0..ph {
                        let w_r = job.wy[r];
                        let dst_r = (py0 + r) * out_w + px0;
                        for col in 0..pw {
                            wsum[dst_r + col] += w_r * job.wx[col];
                        }
                    }
                    for c in 0..3 {
                        for t in 0..out_t {
                            let s_base = (c * out_t + t) * ph * pw;
                            let d_base = (c * out_t + t) * out_plane;
                            for r in 0..ph {
                                let w_r = job.wy[r];
                                let sr = s_base + r * pw;
                                let dr = d_base + (py0 + r) * out_w + px0;
                                for col in 0..pw {
                                    acc[dr + col] += dec[sr + col] * (w_r * job.wx[col]);
                                }
                            }
                        }
                    }
                    done += 1;
                    on_tile(done, total);
                }
            }
        }
        for c in 0..3 {
            for t in 0..out_t {
                let base = (c * out_t + t) * out_plane;
                for i in 0..out_plane {
                    let wt = wsum[i];
                    if wt > 0.0 {
                        acc[base + i] = (acc[base + i] / wt).clamp(0.0, 1.0);
                    }
                }
            }
        }
        Ok(acc)
    }

    /// Decode a DiT image latent `[24, 1, lh, lw]` into RGB `[3, lh*16, lw*16]` in `[0, 1]`.
    pub fn decode_image(
        &self,
        dit_latent: &[f32],
        lh: usize,
        lw: usize,
        tile_px: usize,
        overlap_frac: f32,
        on_tile: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        if self.cfg.patch_size_t != 1 {
            candle_core::bail!(
                "wrong MiniMax-H3 VAE: image decoding requires the dedicated image VAE (patch_size_t=1), not the video VAE (patch_size_t={})",
                self.cfg.patch_size_t
            );
        }
        let mut raw = dit_latent.to_vec();
        dit_to_vae_latents(&mut raw, 1, lh, lw);
        let mut scratch = None;
        self.decode_raw_spatially_tiled(&raw, 1, lh, lw, tile_px, overlap_frac, &mut scratch, on_tile)
    }

    /// Decode a DiT video latent `[24, lt, lh, lw]` into RGB `[3, expected_frames, lh*16, lw*16]`
    /// in `[0, 1]`, using exact MiniMax-H3 temporal chunking (`minimax_h3_vae.hpp:909-980`).
    pub fn decode_video(
        &self,
        dit_latent: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
        tile_px: usize,
        overlap_frac: f32,
        mut on_chunk: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        if self.cfg.patch_size_t != 4 {
            candle_core::bail!(
                "wrong MiniMax-H3 VAE: video decoding requires minimax_h3_video_vae (patch_size_t=4), not the image VAE (patch_size_t={})",
                self.cfg.patch_size_t
            );
        }
        let mut raw = dit_latent.to_vec();
        dit_to_vae_latents(&mut raw, lt, lh, lw);

        let out_h = lh * PATCH_SPATIAL;
        let out_w = lw * PATCH_SPATIAL;
        let frame_plane = out_h * out_w;
        let mut scratch = None;

        if lt <= 1 {
            let dec = self.decode_raw_spatially_tiled(&raw, lt, lh, lw, tile_px, overlap_frac, &mut scratch, |_, _| {})?;
            let dec_t = lt * 4;
            let keep = dec_t - 1;
            let mut single = vec![0.0f32; 3 * frame_plane];
            for c in 0..3 {
                let s = (c * dec_t + keep) * frame_plane;
                single[c * frame_plane..(c + 1) * frame_plane].copy_from_slice(&dec[s..s + frame_plane]);
            }
            on_chunk(1, 1);
            return Ok(single);
        }

        const TOKENS_PER_CHUNK: usize = 5;
        const TOKEN_DROP: usize = 3;
        const TOKEN_OVERLAP: usize = 2;
        const FRAMES_PER_CHUNK: usize = 20;
        const FRAME_PRE_PAD: usize = 3;
        const FRAME_OVERLAP: usize = 5;

        let mut pseudo = lt + TOKEN_DROP;
        let mut pad_tokens = (TOKENS_PER_CHUNK - (pseudo % TOKENS_PER_CHUNK)) % TOKENS_PER_CHUNK;
        pseudo += pad_tokens;
        let mut num_chunks = pseudo / TOKENS_PER_CHUNK - 1;
        if num_chunks < 1 {
            pad_tokens += TOKENS_PER_CHUNK;
            num_chunks += 1;
        }
        let padded_lt = lt + pad_tokens;
        let padded = if pad_tokens > 0 {
            let lp = lh * lw;
            let mut p = vec![0.0f32; 24 * padded_lt * lp];
            for c in 0..24 {
                for t in 0..padded_lt {
                    let st = t.min(lt - 1);
                    let src = (c * lt + st) * lp;
                    let dst = (c * padded_lt + t) * lp;
                    p[dst..dst + lp].copy_from_slice(&raw[src..src + lp]);
                }
            }
            p
        } else {
            raw
        };

        let mut all_frames: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut total_frames = 0usize;
        let mut overlap_buf: Option<(usize, [Vec<f32>; 3])> = None;
        let chunk_span = TOKENS_PER_CHUNK + TOKEN_OVERLAP; // 7

        for ci in 0..num_chunks {
            let t0 = ci * TOKENS_PER_CHUNK;
            let t1 = (t0 + chunk_span).min(padded_lt);
            let ct = t1 - t0;
            let lp = lh * lw;
            let mut chunk_z = vec![0.0f32; 24 * ct * lp];
            for c in 0..24 {
                let s = (c * padded_lt + t0) * lp;
                let d = c * ct * lp;
                chunk_z[d..d + ct * lp].copy_from_slice(&padded[s..s + ct * lp]);
            }
            let dec = self.decode_raw_spatially_tiled(&chunk_z, ct, lh, lw, tile_px, overlap_frac, &mut scratch, |_, _| {})?;
            let dec_t = ct * 4;
            let first_end = FRAMES_PER_CHUNK.min(dec_t);
            let first_start = FRAME_PRE_PAD.min(first_end);
            let first_n = first_end - first_start;

            let mut first_ch: [Vec<f32>; 3] = std::array::from_fn(|c| {
                let s = (c * dec_t + first_start) * frame_plane;
                dec[s..s + first_n * frame_plane].to_vec()
            });

            if let Some((ov_n, ov_ch)) = overlap_buf.take() {
                let blend = ov_n.min(first_n).min(FRAME_OVERLAP);
                for f in 0..blend {
                    // Linear cross-fade from previous chunk tail to current chunk head.
                    let alpha = (f as f32) / (blend as f32);
                    let one_m = 1.0 - alpha;
                    let off = f * frame_plane;
                    for c in 0..3 {
                        let dst = &mut first_ch[c][off..off + frame_plane];
                        let src = &ov_ch[c][off..off + frame_plane];
                        for i in 0..frame_plane {
                            dst[i] = src[i] * one_m + dst[i] * alpha;
                        }
                    }
                }
            }

            let ov_start = FRAMES_PER_CHUNK + FRAME_PRE_PAD;
            if dec_t > ov_start {
                let ov_n = dec_t - ov_start;
                let ov_ch: [Vec<f32>; 3] = std::array::from_fn(|c| {
                    let s = (c * dec_t + ov_start) * frame_plane;
                    dec[s..s + ov_n * frame_plane].to_vec()
                });
                overlap_buf = Some((ov_n, ov_ch));
            }

            for c in 0..3 {
                all_frames[c].extend_from_slice(&first_ch[c]);
            }
            total_frames += first_n;

            if ci + 1 == num_chunks {
                if let Some((ov_n, ov_ch)) = overlap_buf.take() {
                    for c in 0..3 {
                        all_frames[c].extend_from_slice(&ov_ch[c]);
                    }
                    total_frames += ov_n;
                }
            }
            on_chunk(ci + 1, num_chunks);
        }

        let expected = (((lt - 2) / 5) * 17 + 5).max(1).min(total_frames);
        let mut out = vec![0.0f32; 3 * expected * frame_plane];
        for c in 0..3 {
            out[c * expected * frame_plane..(c + 1) * expected * frame_plane]
                .copy_from_slice(&all_frames[c][..expected * frame_plane]);
        }
        Ok(out)
    }
}

/// Tile start positions covering `0..len` with tiles of size `tile` and minimum overlap `ov`.
fn tile_starts(len: usize, tile: usize, ov: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let stride = (tile - ov).max(1);
    let mut starts = Vec::new();
    let mut s = 0usize;
    while s + tile < len {
        starts.push(s);
        s += stride;
    }
    let last = len - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

/// 1D linear feather window over `len` samples with left/right overlap ramps.
fn feather_1d(len: usize, left_ov: usize, right_ov: usize) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let lo = left_ov.min(len);
    for i in 0..lo {
        w[i] = w[i].min((i as f32 + 0.5) / (lo as f32));
    }
    let ro = right_ov.min(len);
    for i in 0..ro {
        let idx = len - 1 - i;
        w[idx] = w[idx].min((i as f32 + 0.5) / (ro as f32));
    }
    w
}

/// Reflect-pad a planar `[C, H, W]` image by `(pad_l, pad_r, pad_t, pad_b)` (`minimax_h3_vae.hpp:105-134`).
fn reflect_pad_2d(src: &[f32], c: usize, h: usize, w: usize, pl: usize, pr: usize, pt: usize, pb: usize) -> Vec<f32> {
    let reflect = |idx: isize, len: usize| -> usize {
        if len <= 1 {
            return 0;
        }
        let mut x = idx;
        let last = (len - 1) as isize;
        while x < 0 || x > last {
            if x < 0 {
                x = -x;
            }
            if x > last {
                x = 2 * last - x;
            }
        }
        x as usize
    };
    let oh = h + pt + pb;
    let ow = w + pl + pr;
    let mut out = vec![0.0f32; c * oh * ow];
    for ch in 0..c {
        let sb = ch * h * w;
        let db = ch * oh * ow;
        for y in 0..oh {
            let sy = reflect(y as isize - pt as isize, h);
            let srow = sb + sy * w;
            let drow = db + y * ow;
            for x in 0..ow {
                let sx = reflect(x as isize - pl as isize, w);
                out[drow + x] = src[srow + sx];
            }
        }
    }
    out
}

/// Extract the `t = 2` (newest frame) 2D slice of a Causal 3D conv weight `[cout, cin, kt, kh, kw]`.
/// For a single input frame with left causal zero-padding of `kt - 1 = 2`, taps `t=0,1` see zeros,
/// so `CausalConv3d(frame)` is mathematically identical to `Conv2d(frame, weight[:, :, kt-1, :, :])`.
fn load_causal_conv_t_last(w: &mut Weights, prefix: &str) -> Result<(Vec<f32>, Vec<f32>, usize, usize, usize)> {
    let wk = format!("{prefix}.weight");
    let shape = w.shape(&wk)?;
    let full = w.tensor(&wk, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let (cout, cin, kt, kh, kw) = match shape.as_slice() {
        &[co, ci, kt, kh, kw] => (co, ci, kt, kh, kw),
        &[co, ci, kh, kw] => (co, ci, 1, kh, kw),
        _ => candle_core::bail!("{wk}: expected 4D/5D conv shape, got {shape:?}"),
    };
    if kh != kw {
        candle_core::bail!("{wk}: non-square spatial kernel {kh}x{kw}");
    }
    let k2 = kh * kw;
    let t_idx = kt - 1;
    let mut w2d = vec![0.0f32; cout * cin * k2];
    for co in 0..cout {
        for ci in 0..cin {
            let s = ((co * cin + ci) * kt + t_idx) * k2;
            let d = (co * cin + ci) * k2;
            w2d[d..d + k2].copy_from_slice(&full[s..s + k2]);
        }
    }
    let bk = format!("{prefix}.bias");
    let bias = if w.has(&bk) {
        read_f32(w, &bk, cout)?
    } else {
        vec![0.0f32; cout]
    };
    Ok((w2d, bias, cout, cin, kh))
}

enum EncConvStorage {
    Gpu { cw: DeviceVec, bias: DeviceVec },
    Cpu { weight: Vec<f32>, bias: Vec<f32> },
}

struct EncConv {
    storage: EncConvStorage,
    cout: usize,
    cin: usize,
    k: usize,
}

impl EncConv {
    fn load(w: &mut Weights, gpu: &ggml_rs_wgpu::WgpuBackend, prefix: &str) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        if let Some((raw, shape)) = w.raw_f16(&wk)? {
            if let Some((cout, cin, kt, kh, kw)) = match shape.as_slice() {
                &[co, ci, kt, kh, kw] => Some((co, ci, kt, kh, kw)),
                &[co, ci, kh, kw] => Some((co, ci, 1, kh, kw)),
                _ => None,
            } {
                if kh == kw && (kh == 1 || kh == 3) && kt > 0 {
                    let tap_bytes = kh * kw * 2;
                    let expect = cout * cin * kt * tap_bytes;
                    if raw.len() == expect {
                        let t_idx = kt - 1;
                        let mut w2d = vec![0u8; cout * cin * tap_bytes];
                        for co in 0..cout {
                            for ci in 0..cin {
                                let s = ((co * cin + ci) * kt + t_idx) * tap_bytes;
                                let d = (co * cin + ci) * tap_bytes;
                                w2d[d..d + tap_bytes].copy_from_slice(&raw[s..s + tap_bytes]);
                            }
                        }
                        if let Some(cw) = gpu.conv_weights_halves(&w2d, cout, cin, kh) {
                            let bk = format!("{prefix}.bias");
                            let bias = if w.has(&bk) {
                                read_f32(w, &bk, cout)?
                            } else {
                                vec![0.0f32; cout]
                            };
                            let bd = up_f32(gpu, &bias);
                            return Ok(Self {
                                storage: EncConvStorage::Gpu { cw, bias: bd },
                                cout,
                                cin,
                                k: kh,
                            });
                        }
                    }
                }
            }
        }
        let (weight, bias, cout, cin, k) = load_causal_conv_t_last(w, prefix)?;
        let storage = if k == 1 || k == 3 {
            if let Some(cw) = gpu.conv_weights(&weight, cout, cin, k) {
                let bd = up_f32(gpu, &bias);
                EncConvStorage::Gpu { cw, bias: bd }
            } else {
                EncConvStorage::Cpu { weight, bias }
            }
        } else {
            EncConvStorage::Cpu { weight, bias }
        };
        Ok(Self { storage, cout, cin, k })
    }

    fn gpu_parts(&self) -> Option<(&DeviceVec, &DeviceVec)> {
        match &self.storage {
            EncConvStorage::Gpu { cw, bias } => Some((cw, bias)),
            EncConvStorage::Cpu { .. } => None,
        }
    }
}

struct EncBlock {
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    n1w_dev: DeviceVec,
    n1b_dev: DeviceVec,
    c1: EncConv,
    n2w: Vec<f32>,
    n2b: Vec<f32>,
    n2w_dev: DeviceVec,
    n2b_dev: DeviceVec,
    c2: EncConv,
    sc: Option<EncConv>,
}

/// Record one reflect-padded HWC 2D conv (`x: [h, w, cin]` -> `out: [oh, ow, cout]`) entirely on GPU.
#[allow(clippy::too_many_arguments)]
fn record_gpu_conv2d_reflect(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    rec: &mut dyn ChainRecorder,
    x: &DeviceVec,
    h: usize,
    w: usize,
    conv: &EncConv,
    stride: usize,
    pad: usize,
    pad_end: bool,
    out: &DeviceVec,
) -> (usize, usize) {
    let (cw, bias) = conv.gpu_parts().expect("record_gpu_conv2d_reflect requires GPU EncConv");
    let (cout, cin, k) = (conv.cout, conv.cin, conv.k);
    let (pl, pr, pt, pb) = (pad, pad + usize::from(pad_end), pad, pad + usize::from(pad_end));
    let (ph, pw) = (h + pt + pb, w + pl + pr);
    let oh = (ph - k) / stride + 1;
    let ow = (pw - k) / stride + 1;
    let off = k / 2;
    let padded_owned;
    let conv_in = if pl + pr + pt + pb > 0 {
        padded_owned = gpu.vec(ph * pw * cin);
        rec.reflect_pad_2d_rows(x, &padded_owned, h, w, cin, pl, pr, pt, pb);
        &padded_owned
    } else {
        x
    };
    if off == 0 && stride == 1 && oh == ph && ow == pw {
        rec.conv_rows(cw, bias, cout, cin, k, conv_in, ph, pw, out);
    } else {
        let conv_out = gpu.vec(ph * pw * cout);
        rec.conv_rows(cw, bias, cout, cin, k, conv_in, ph, pw, &conv_out);
        rec.crop_stride_2d_rows(&conv_out, out, ph, pw, cout, off, off, stride, oh, ow);
    }
    (oh, ow)
}

fn gpu_conv2d_reflect(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    src_chw: &[f32],
    h: usize,
    w: usize,
    conv: &EncConv,
    stride: usize,
    pad: usize,
    pad_end: bool,
) -> Result<(Vec<f32>, usize, usize)> {
    let (cout, cin, k) = (conv.cout, conv.cin, conv.k);
    let (pl, pr, pt, pb) = (pad, pad + usize::from(pad_end), pad, pad + usize::from(pad_end));
    let padded = if pl + pr + pt + pb > 0 {
        reflect_pad_2d(src_chw, cin, h, w, pl, pr, pt, pb)
    } else {
        src_chw.to_vec()
    };
    let (ph, pw) = (h + pt + pb, w + pl + pr);
    let oh = (ph - k) / stride + 1;
    let ow = (pw - k) / stride + 1;

    match &conv.storage {
        EncConvStorage::Gpu { cw, bias } => {
            let mut hwc = vec![0.0f32; ph * pw * cin];
            let plane = ph * pw;
            for c in 0..cin {
                let cb = c * plane;
                for i in 0..plane {
                    hwc[i * cin + c] = padded[cb + i];
                }
            }
            let xd = up_f32(gpu, &hwc);
            let yd = gpu.vec(plane * cout);
            let mut rec = gpu.begin();
            rec.keep_groups(false);
            rec.conv_rows(cw, bias, cout, cin, k, &xd, ph, pw, &yd);
            rec.read(&yd);
            let out_hwc = rec.finish().into_iter().next().unwrap_or_default();
            // `conv_rows` uses zero-padding `k/2`, so valid convolution starts at offset `k/2`.
            let off = k / 2;
            let oplane = oh * ow;
            let mut out_chw = vec![0.0f32; cout * oplane];
            for y in 0..oh {
                let sy = off + y * stride;
                for x in 0..ow {
                    let sx = off + x * stride;
                    let si = (sy * pw + sx) * cout;
                    let di = y * ow + x;
                    for c in 0..cout {
                        out_chw[c * oplane + di] = out_hwc[si + c];
                    }
                }
            }
            Ok((out_chw, oh, ow))
        }
        EncConvStorage::Cpu { weight, bias } => {
            let xt = candle_core::Tensor::from_vec(padded, (1, cin, ph, pw), &Device::Cpu)?;
            let wt = candle_core::Tensor::from_vec(weight.clone(), (cout, cin, k, k), &Device::Cpu)?;
            let bt = candle_core::Tensor::from_vec(bias.clone(), (cout,), &Device::Cpu)?;
            let yt = xt.conv2d(&wt, 0, stride, 1, 1)?.broadcast_add(&bt.reshape((1, cout, 1, 1))?)?;
            Ok((yt.flatten_all()?.to_vec1::<f32>()?, oh, ow))
        }
    }
}

/// On-demand single-frame Causal 3D CNN encoder with pre-uploaded WebGPU conv and GroupNorm weights
/// so each tile executes end-to-end on the GPU in a single command submission (1 upload + 1 readback).
pub struct MiniMaxH3VaeEncoder {
    conv_in: EncConv,
    levels: Vec<(Vec<EncBlock>, Option<EncConv>)>,
    no_w: Vec<f32>,
    no_b: Vec<f32>,
    no_w_dev: DeviceVec,
    no_b_dev: DeviceVec,
    prev_c: usize,
    conv_out: EncConv,
    quant_conv: EncConv,
    all_gpu: bool,
}

impl MiniMaxH3VaeEncoder {
    pub fn open(vae_path: &Path, gpu: &ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let mut w = Weights::open(vae_path)?;
        let prefix = ["", "first_stage_model."]
            .into_iter()
            .find(|p| w.has(&format!("{p}encoder.conv_in.weight")))
            .ok_or_else(|| err("MiniMax-H3 VAE lacks encoder weights required for image editing / keyframes"))?
            .to_string();

        let conv_in = EncConv::load(&mut w, gpu, &format!("{prefix}encoder.conv_in"))?;
        const MULT: [usize; 6] = [1, 2, 2, 4, 4, 8];
        const SDOWN: [usize; 6] = [2, 2, 2, 2, 1, 1];
        let mut levels: Vec<(Vec<EncBlock>, Option<EncConv>)> = Vec::with_capacity(6);
        let mut prev_c = 128usize;
        for lvl in 0..6 {
            let cur_c = 128 * MULT[lvl];
            let mut blks = Vec::with_capacity(2);
            for bi in 0..2 {
                let ic = if bi == 0 { prev_c } else { cur_c };
                let bp = format!("{prefix}encoder.down.{lvl}.block.{bi}");
                let sc = if ic != cur_c {
                    Some(EncConv::load(&mut w, gpu, &format!("{bp}.nin_shortcut"))?)
                } else {
                    None
                };
                let n1w = read_f32(&mut w, &format!("{bp}.norm1.weight"), ic)?;
                let n1b = read_f32(&mut w, &format!("{bp}.norm1.bias"), ic)?;
                let n1w_dev = up_f32(gpu, &n1w);
                let n1b_dev = up_f32(gpu, &n1b);
                let n2w = read_f32(&mut w, &format!("{bp}.norm2.weight"), cur_c)?;
                let n2b = read_f32(&mut w, &format!("{bp}.norm2.bias"), cur_c)?;
                let n2w_dev = up_f32(gpu, &n2w);
                let n2b_dev = up_f32(gpu, &n2b);
                blks.push(EncBlock {
                    n1w,
                    n1b,
                    n1w_dev,
                    n1b_dev,
                    c1: EncConv::load(&mut w, gpu, &format!("{bp}.conv1"))?,
                    n2w,
                    n2b,
                    n2w_dev,
                    n2b_dev,
                    c2: EncConv::load(&mut w, gpu, &format!("{bp}.conv2"))?,
                    sc,
                });
            }
            let ds_key = format!("{prefix}encoder.down.{lvl}.downsample.conv");
            let ds = if SDOWN[lvl] > 1 && w.has(&format!("{ds_key}.weight")) {
                Some(EncConv::load(&mut w, gpu, &ds_key)?)
            } else {
                None
            };
            levels.push((blks, ds));
            prev_c = cur_c;
        }
        let no_w = read_f32(&mut w, &format!("{prefix}encoder.norm_out.weight"), prev_c)?;
        let no_b = read_f32(&mut w, &format!("{prefix}encoder.norm_out.bias"), prev_c)?;
        let no_w_dev = up_f32(gpu, &no_w);
        let no_b_dev = up_f32(gpu, &no_b);
        let conv_out = EncConv::load(&mut w, gpu, &format!("{prefix}encoder.conv_out"))?;
        let quant_conv = EncConv::load(&mut w, gpu, &format!("{prefix}quant_conv"))?;
        let all_gpu = conv_in.gpu_parts().is_some()
            && conv_out.gpu_parts().is_some()
            && quant_conv.gpu_parts().is_some()
            && levels.iter().all(|(blks, ds)| {
                ds.as_ref().is_none_or(|d| d.gpu_parts().is_some())
                    && blks.iter().all(|b| {
                        b.c1.gpu_parts().is_some()
                            && b.c2.gpu_parts().is_some()
                            && b.sc.as_ref().is_none_or(|s| s.gpu_parts().is_some())
                    })
            });
        Ok(Self { conv_in, levels, no_w, no_b, no_w_dev, no_b_dev, prev_c, conv_out, quant_conv, all_gpu })
    }

    fn encode_tile_gpu(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        tile_chw: &[f32],
        th: usize,
        tw: usize,
    ) -> Result<Vec<f32>> {
        let plane = th * tw;
        let mut hwc = vec![0.0f32; plane * 3];
        for i in 0..plane {
            hwc[i * 3] = tile_chw[i];
            hwc[i * 3 + 1] = tile_chw[plane + i];
            hwc[i * 3 + 2] = tile_chw[2 * plane + i];
        }
        let x_in = up_f32(gpu, &hwc);
        let stats = gpu.vec(GN_GROUPS * (plane / 256 + 2) * 2);

        let mut rec = gpu.begin();
        rec.keep_groups(false);

        let mut x = gpu.vec(plane * self.conv_in.cout);
        let (mut ch_h, mut ch_w) =
            record_gpu_conv2d_reflect(gpu, &mut *rec, &x_in, th, tw, &self.conv_in, 1, 1, false, &x);

        for (blks, ds) in &self.levels {
            let pixels = ch_h * ch_w;
            for b in blks {
                let h1_gn = gpu.vec(pixels * b.c1.cin);
                rec.group_norm_rows(&x, &b.n1w_dev, &b.n1b_dev, &h1_gn, &stats, pixels, b.c1.cin, GN_GROUPS, GN_EPS, true);
                let h1 = gpu.vec(pixels * b.c1.cout);
                record_gpu_conv2d_reflect(gpu, &mut *rec, &h1_gn, ch_h, ch_w, &b.c1, 1, 1, false, &h1);

                let h2_gn = gpu.vec(pixels * b.c2.cin);
                rec.group_norm_rows(&h1, &b.n2w_dev, &b.n2b_dev, &h2_gn, &stats, pixels, b.c2.cin, GN_GROUPS, GN_EPS, true);
                let h2 = gpu.vec(pixels * b.c2.cout);
                record_gpu_conv2d_reflect(gpu, &mut *rec, &h2_gn, ch_h, ch_w, &b.c2, 1, 1, false, &h2);

                if let Some(sc) = &b.sc {
                    let res = gpu.vec(pixels * sc.cout);
                    record_gpu_conv2d_reflect(gpu, &mut *rec, &x, ch_h, ch_w, sc, 1, 0, false, &res);
                    rec.add(&h2, &res);
                } else {
                    rec.add(&h2, &x);
                }
                x = h2;
            }
            if let Some(d) = ds {
                // `Downsample3D`: kernel 3, spatial stride 2, padding 0, pad_spatial_end = true.
                let nh = (ch_h + 1 - d.k) / 2 + 1;
                let nw = (ch_w + 1 - d.k) / 2 + 1;
                let nx = gpu.vec(nh * nw * d.cout);
                let (oh, ow) = record_gpu_conv2d_reflect(gpu, &mut *rec, &x, ch_h, ch_w, d, 2, 0, true, &nx);
                x = nx;
                ch_h = oh;
                ch_w = ow;
            }
        }

        let lplane = ch_h * ch_w;
        let hn = gpu.vec(lplane * self.prev_c);
        rec.group_norm_rows(&x, &self.no_w_dev, &self.no_b_dev, &hn, &stats, lplane, self.prev_c, GN_GROUPS, GN_EPS, true);
        let co = gpu.vec(lplane * self.conv_out.cout);
        record_gpu_conv2d_reflect(gpu, &mut *rec, &hn, ch_h, ch_w, &self.conv_out, 1, 1, false, &co);
        let moments = gpu.vec(lplane * self.quant_conv.cout);
        let (lh, lw) = record_gpu_conv2d_reflect(gpu, &mut *rec, &co, ch_h, ch_w, &self.quant_conv, 1, 0, false, &moments);
        rec.read(&moments);
        let out_hwc = rec.finish().into_iter().next().unwrap_or_default();

        let mc = self.quant_conv.cout;
        if mc < 24 || out_hwc.len() < lh * lw * mc {
            candle_core::bail!("encode_tile_gpu: unexpected moments shape {}x{}x{}", lh, lw, mc);
        }
        let lp = lh * lw;
        let mut out_chw = vec![0.0f32; 24 * lp];
        for i in 0..lp {
            let base = i * mc;
            for c in 0..24 {
                out_chw[c * lp + i] = out_hwc[base + c];
            }
        }
        Ok(out_chw)
    }

    fn encode_tile(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        tile_chw: &[f32],
        th: usize,
        tw: usize,
    ) -> Result<Vec<f32>> {
        if self.all_gpu {
            return self.encode_tile_gpu(gpu, tile_chw, th, tw);
        }
        let (mut x, mut ch_h, mut ch_w) = gpu_conv2d_reflect(gpu, tile_chw, th, tw, &self.conv_in, 1, 1, false)?;
        for (blks, ds) in &self.levels {
            for b in blks {
                let h1 = group_norm_silu_2d(&x, &b.n1w, &b.n1b, b.c1.cin, ch_h, ch_w);
                let (h1, _, _) = gpu_conv2d_reflect(gpu, &h1, ch_h, ch_w, &b.c1, 1, 1, false)?;
                let h2 = group_norm_silu_2d(&h1, &b.n2w, &b.n2b, b.c2.cin, ch_h, ch_w);
                let (mut h2, _, _) = gpu_conv2d_reflect(gpu, &h2, ch_h, ch_w, &b.c2, 1, 1, false)?;
                let res = if let Some(sc) = &b.sc {
                    gpu_conv2d_reflect(gpu, &x, ch_h, ch_w, sc, 1, 0, false)?.0
                } else {
                    x
                };
                for (a, r) in h2.iter_mut().zip(res.iter()) {
                    *a += *r;
                }
                x = h2;
            }
            if let Some(d) = ds {
                // `Downsample3D`: kernel 3, spatial stride 2, padding 0, pad_spatial_end = true.
                let (nx, nh, nw) = gpu_conv2d_reflect(gpu, &x, ch_h, ch_w, d, 2, 0, true)?;
                x = nx;
                ch_h = nh;
                ch_w = nw;
            }
        }
        let hn = group_norm_silu_2d(&x, &self.no_w, &self.no_b, self.prev_c, ch_h, ch_w);
        let (co, _, _) = gpu_conv2d_reflect(gpu, &hn, ch_h, ch_w, &self.conv_out, 1, 1, false)?;
        let (moments, lh, lw) = gpu_conv2d_reflect(gpu, &co, ch_h, ch_w, &self.quant_conv, 1, 0, false)?;
        Ok(moments[..24 * lh * lw].to_vec())
    }

    pub fn encode_image(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        rgb01: &[f32],
        height: usize,
        width: usize,
        tile_px: usize,
        overlap_frac: f32,
    ) -> Result<Vec<f32>> {
        if height % 16 != 0 || width % 16 != 0 || rgb01.len() != 3 * height * width {
            candle_core::bail!("encode_image: invalid image shape {width}x{height}");
        }
        let plane = height * width;
        let mut norm_img = vec![0.0f32; 3 * plane];
        for c in 0..3 {
            let m = PIXEL_MEAN[c];
            let inv = 1.0 / PIXEL_STD[c];
            for i in 0..plane {
                norm_img[c * plane + i] = (rgb01[c * plane + i] - m) * inv;
            }
        }
        let tile_p = tile_px.max(64) / 16 * 16;
        let ov_p = (((tile_p as f32) * overlap_frac) / 16.0).round() as usize * 16;
        let ov_p = ov_p.min(tile_p / 2);
        let ys = tile_starts(height, tile_p, ov_p);
        let xs = tile_starts(width, tile_p, ov_p);
        let (lh, lw) = (height / 16, width / 16);

        let mut raw_lat = if ys.len() == 1 && xs.len() == 1 {
            self.encode_tile(gpu, &norm_img, height, width)?
        } else {
            let lplane = lh * lw;
            let mut acc = vec![0.0f32; 24 * lplane];
            let mut wsum = vec![0.0f32; lplane];
            let ov_l = ov_p / 16;
            for (yi, &y0) in ys.iter().enumerate() {
                let th = tile_p.min(height - y0);
                let lth = th / 16;
                let wy = feather_1d(lth, if yi > 0 { ov_l } else { 0 }, if yi + 1 < ys.len() { ov_l } else { 0 });
                for (xi, &x0) in xs.iter().enumerate() {
                    let tw = tile_p.min(width - x0);
                    let ltw = tw / 16;
                    let wx = feather_1d(ltw, if xi > 0 { ov_l } else { 0 }, if xi + 1 < xs.len() { ov_l } else { 0 });
                    let mut sub = vec![0.0f32; 3 * th * tw];
                    for c in 0..3 {
                        for r in 0..th {
                            let s = (c * height + y0 + r) * width + x0;
                            let d = (c * th + r) * tw;
                            sub[d..d + tw].copy_from_slice(&norm_img[s..s + tw]);
                        }
                    }
                    let lat = self.encode_tile(gpu, &sub, th, tw)?;
                    let (ly0, lx0) = (y0 / 16, x0 / 16);
                    for r in 0..lth {
                        let dr = (ly0 + r) * lw + lx0;
                        for col in 0..ltw {
                            wsum[dr + col] += wy[r] * wx[col];
                        }
                    }
                    for c in 0..24 {
                        for r in 0..lth {
                            let sr = (c * lth + r) * ltw;
                            let dr = c * lplane + (ly0 + r) * lw + lx0;
                            for col in 0..ltw {
                                acc[dr + col] += lat[sr + col] * (wy[r] * wx[col]);
                            }
                        }
                    }
                }
            }
            for c in 0..24 {
                let base = c * lplane;
                for i in 0..lplane {
                    if wsum[i] > 0.0 {
                        acc[base + i] /= wsum[i];
                    }
                }
            }
            acc
        };
        vae_to_dit_latents(&mut raw_lat, 1, lh, lw);
        Ok(raw_lat)
    }
}

fn group_norm_silu_2d(x: &[f32], w: &[f32], b: &[f32], c: usize, h: usize, wd: usize) -> Vec<f32> {
    let plane = h * wd;
    let cpg = c / GN_GROUPS;
    let group_elems = cpg * plane;
    let mut out = vec![0.0f32; c * plane];
    for g in 0..GN_GROUPS {
        let c0 = g * cpg;
        let slice = &x[c0 * plane..(c0 + cpg) * plane];
        let mut sum = 0.0f64;
        for &v in slice {
            sum += v as f64;
        }
        let mean = sum / (group_elems as f64);
        let mut var = 0.0f64;
        for &v in slice {
            let d = (v as f64) - mean;
            var += d * d;
        }
        let inv = (1.0 / (var / (group_elems as f64) + GN_EPS as f64).sqrt()) as f32;
        let mean_f = mean as f32;
        for ci in 0..cpg {
            let ch = c0 + ci;
            let gw = w[ch];
            let gb = b[ch];
            let base = ch * plane;
            for i in 0..plane {
                let v = (x[base + i] - mean_f) * inv * gw + gb;
                out[base + i] = v / (1.0 + (-v).exp());
            }
        }
    }
    out
}

/// Encode a single RGB `[3, H, W]` image in `[0, 1]` (`H`, `W` multiples of 32) into a DiT-normalized
/// MiniMax-H3 latent `[24, 1, H/16, W/16]` on demand (loads encoder weights temporarily and drops them
/// immediately so they never occupy steady-state VRAM during diffusion).
#[allow(dead_code)]
pub fn encode_single_image(
    vae_path: &Path,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    rgb01: &[f32],
    height: usize,
    width: usize,
    tile_px: usize,
    overlap_frac: f32,
) -> Result<Vec<f32>> {
    MiniMaxH3VaeEncoder::open(vae_path, gpu)?.encode_image(gpu, rgb01, height, width, tile_px, overlap_frac)
}
