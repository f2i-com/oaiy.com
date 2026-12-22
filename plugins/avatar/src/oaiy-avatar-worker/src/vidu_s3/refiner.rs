//! Optional Vidu-S3 Avatar Refiner (12.9B INT8, learned 2x `LatentUpscaler` + 1-step `t = 0.5`
//! 24-layer refinement transformer) on WebGPU (`ggml-rs-wgpu`).
//!
//! Upgrades backbone latents `[T, lh, lw, 48]` to `[T, 2*lh, 2*lw, 48]` (e.g. `540x960 -> 1080x1920`,
//! or `288x480 -> 576x960`) in a single flow-matching denoising step (`t = 0.5`), matching
//! `engine/transformer/models/dense_refiner.py` and `engine/transformer/modules/refiner.py`.

use super::backbone::{build_audio_rope_table, build_video_rope_table, neox_head_perm, qkv_deinterleave_perm, timestep_embedding_cpu, SimpleRng};
use super::weights::{err, host_linear_f32, read_f32};
use candle_core::{Device, Result, Tensor};
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::StIndex;
use std::path::Path;

#[cfg(feature = "webgpu")]
use super::weights::ViduMat;
#[cfg(feature = "webgpu")]
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};

const RMS_EPS: f32 = 1e-6;

#[derive(Clone, Debug)]
pub struct RefinerConfig {
    pub hidden_size: usize,
    pub video_channels: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub ffn_hidden_size: usize,
    pub upscaler_channels: usize,
    pub upscaler_blocks: usize,
    pub dac_channels: usize,
    pub rope_interpolate_factor: f32,
}

impl Default for RefinerConfig {
    fn default() -> Self {
        Self {
            hidden_size: 4096,
            video_channels: 48,
            num_heads: 32,
            num_layers: 24,
            ffn_hidden_size: 10880,
            upscaler_channels: 256,
            upscaler_blocks: 4,
            dac_channels: 64,
            rope_interpolate_factor: 25.0 / 3.0,
        }
    }
}

impl RefinerConfig {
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
        if let Some(v) = j.get("upscaler_channels").and_then(Json::as_i64) {
            c.upscaler_channels = v as usize;
        }
        if let Some(v) = j.get("upscaler_blocks").and_then(Json::as_i64) {
            c.upscaler_blocks = v as usize;
        }
        if let Some(v) = j.get("dac_channels").and_then(Json::as_i64) {
            c.dac_channels = v as usize;
        }
        if let Some(v) = j.get("rope_interpolate_factor").and_then(Json::as_f64) {
            c.rope_interpolate_factor = v as f32;
        }
        c
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads.max(1)
    }
}

/// Host 3D Conv (`[cout, cin, 3, 3, 3]`, pad 1) + GroupNorm(32) for the lightweight `LatentUpscaler`
/// (`[1, 48, 4, 18, 30]` -> `[1, 48, 4, 36, 60]`, small spatial grid so F32 CPU/Candle is fast & exact).
struct Conv3dHost {
    w: Vec<f32>, // [cout, cin, 3, 3, 3]
    b: Vec<f32>,
    cout: usize,
    cin: usize,
}

impl Conv3dHost {
    fn load(index: &StIndex, prefix: &str) -> Result<Self> {
        let (w, sh) = read_f32(index, &format!("{prefix}.weight"))?;
        let (b, _) = read_f32(index, &format!("{prefix}.bias"))?;
        let &[cout, cin, 3, 3, 3] = sh.as_slice() else {
            candle_core::bail!("{prefix}: expected [cout,cin,3,3,3], got {sh:?}");
        };
        Ok(Self { w, b, cout, cin })
    }

    fn forward(&self, x: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        // x: [cin, t, h, w] -> out: [cout, t, h, w] with zero padding 1 on (t, h, w).
        let mut out = vec![0.0f32; self.cout * t * h * w];
        let hw = h * w;
        let thw = t * hw;
        for oc in 0..self.cout {
            let bias = self.b[oc];
            let dst_c = &mut out[oc * thw..(oc + 1) * thw];
            dst_c.fill(bias);
            for ic in 0..self.cin {
                let src_c = &x[ic * thw..(ic + 1) * thw];
                let ker = &self.w[(oc * self.cin + ic) * 27..(oc * self.cin + ic + 1) * 27];
                for ft in 0..t {
                    for kt in 0..3 {
                        let it = ft as isize + kt as isize - 1;
                        if it < 0 || it >= t as isize {
                            continue;
                        }
                        let it = it as usize;
                        for fy in 0..h {
                            for ky in 0..3 {
                                let iy = fy as isize + ky as isize - 1;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                let iy = iy as usize;
                                for fx in 0..w {
                                    let mut acc = 0.0f32;
                                    for kx in 0..3 {
                                        let ix = fx as isize + kx as isize - 1;
                                        if ix >= 0 && ix < w as isize {
                                            acc += src_c[it * hw + iy * w + ix as usize]
                                                * ker[(kt * 3 + ky) * 3 + kx];
                                        }
                                    }
                                    dst_c[ft * hw + fy * w + fx] += acc;
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

struct GroupNormHost {
    w: Vec<f32>,
    b: Vec<f32>,
    groups: usize,
}

impl GroupNormHost {
    fn load(index: &StIndex, prefix: &str, groups: usize) -> Result<Self> {
        let (w, _) = read_f32(index, &format!("{prefix}.weight"))?;
        let (b, _) = read_f32(index, &format!("{prefix}.bias"))?;
        Ok(Self { w, b, groups })
    }

    fn forward(&self, x: &mut [f32], c: usize, thw: usize) {
        let cpg = c / self.groups;
        let g_elems = (cpg * thw) as f64;
        for g in 0..self.groups {
            let c0 = g * cpg;
            let mut sum = 0.0f64;
            for ch in c0..c0 + cpg {
                for &v in &x[ch * thw..(ch + 1) * thw] {
                    sum += v as f64;
                }
            }
            let mean = sum / g_elems;
            let mut var = 0.0f64;
            for ch in c0..c0 + cpg {
                for &v in &x[ch * thw..(ch + 1) * thw] {
                    let d = v as f64 - mean;
                    var += d * d;
                }
            }
            let inv_std = 1.0 / (var / g_elems + 1e-5).sqrt();
            for ch in c0..c0 + cpg {
                let w = self.w[ch] as f64;
                let b = self.b[ch] as f64;
                for v in &mut x[ch * thw..(ch + 1) * thw] {
                    *v = (((*v as f64 - mean) * inv_std) * w + b) as f32;
                }
            }
        }
    }
}

struct UpscaleBlockHost {
    conv1: Conv3dHost,
    norm1: GroupNormHost,
    conv2: Conv3dHost,
    norm2: GroupNormHost,
}

impl UpscaleBlockHost {
    fn load(index: &StIndex, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv1: Conv3dHost::load(index, &format!("{prefix}.conv1"))?,
            norm1: GroupNormHost::load(index, &format!("{prefix}.norm1"), 32)?,
            conv2: Conv3dHost::load(index, &format!("{prefix}.conv2"))?,
            norm2: GroupNormHost::load(index, &format!("{prefix}.norm2"), 32)?,
        })
    }

    fn forward(&self, x: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let c = self.conv1.cout;
        let thw = t * h * w;
        let mut hidden = self.conv1.forward(x, t, h, w);
        self.norm1.forward(&mut hidden, c, thw);
        for v in &mut hidden {
            *v = *v / (1.0 + (-*v).exp());
        }
        let mut h2 = self.conv2.forward(&hidden, t, h, w);
        self.norm2.forward(&mut h2, c, thw);
        for (dst, &src) in h2.iter_mut().zip(x.iter()) {
            let s = *dst + src;
            *dst = s / (1.0 + (-s).exp());
        }
        h2
    }
}

/// Learned 2x spatial latent upscaler (`refiner.py:217-237`).
pub struct LatentUpscaler {
    initial_conv: Conv3dHost,
    initial_norm: GroupNormHost,
    res_blocks: Vec<UpscaleBlockHost>,
    spatial_w: Tensor,
    spatial_b: Tensor,
    post_blocks: Vec<UpscaleBlockHost>,
    final_conv: Conv3dHost,
    channels: usize,
}

impl LatentUpscaler {
    pub fn load(index: &StIndex, prefix: &str, blocks: usize) -> Result<Self> {
        let initial_conv = Conv3dHost::load(index, &format!("{prefix}.initial_conv"))?;
        let channels = initial_conv.cout;
        let initial_norm = GroupNormHost::load(index, &format!("{prefix}.initial_norm"), 32)?;
        let mut res_blocks = Vec::with_capacity(blocks);
        let mut post_blocks = Vec::with_capacity(blocks);
        for i in 0..blocks {
            res_blocks.push(UpscaleBlockHost::load(index, &format!("{prefix}.res_blocks.{i}"))?);
            post_blocks.push(UpscaleBlockHost::load(index, &format!("{prefix}.post_upsample_res_blocks.{i}"))?);
        }
        let (sw, sw_sh) = read_f32(index, &format!("{prefix}.upsampler.conv.weight"))?;
        let (sb, sb_sh) = read_f32(index, &format!("{prefix}.upsampler.conv.bias"))?;
        let spatial_w = Tensor::from_vec(sw, sw_sh, &Device::Cpu)?;
        let spatial_b = Tensor::from_vec(sb, sb_sh, &Device::Cpu)?;
        let final_conv = Conv3dHost::load(index, &format!("{prefix}.final_conv"))?;
        Ok(Self {
            initial_conv,
            initial_norm,
            res_blocks,
            spatial_w,
            spatial_b,
            post_blocks,
            final_conv,
            channels,
        })
    }

    /// Upscale `[t, lh * lw, 48]` (token-major) -> `[t, 2*lh * 2*lw, 48]` (token-major).
    pub fn forward_token_major(&self, latents: &[f32], t: usize, lh: usize, lw: usize) -> Result<Vec<f32>> {
        let c_in = self.initial_conv.cin;
        let hw = lh * lw;
        let thw = t * hw;
        // Token-major [t, lh, lw, c] -> channel-first [c, t, lh, lw].
        let mut x = vec![0.0f32; c_in * thw];
        for fi in 0..t {
            for p in 0..hw {
                for c in 0..c_in {
                    x[c * thw + fi * hw + p] = latents[(fi * hw + p) * c_in + c];
                }
            }
        }
        let mut h = self.initial_conv.forward(&x, t, lh, lw);
        self.initial_norm.forward(&mut h, self.channels, thw);
        for v in &mut h {
            *v = *v / (1.0 + (-*v).exp());
        }
        for b in &self.res_blocks {
            h = b.forward(&h, t, lh, lw);
        }
        // Spatial 2x PixelShuffle per frame: [t, C, lh, lw] -> conv2d -> [t, 4C, lh, lw] -> [C, t, 2*lh, 2*lw].
        let (uh, uw) = (lh * 2, lw * 2);
        let uhw = uh * uw;
        let uthw = t * uhw;
        let mut up = vec![0.0f32; self.channels * uthw];
        for fi in 0..t {
            let mut frame = vec![0.0f32; self.channels * hw];
            for c in 0..self.channels {
                frame[c * hw..(c + 1) * hw].copy_from_slice(&h[c * thw + fi * hw..c * thw + (fi + 1) * hw]);
            }
            let ft = Tensor::from_vec(frame, (1, self.channels, lh, lw), &Device::Cpu)?;
            let y = ft
                .conv2d(&self.spatial_w, 1, 1, 1, 1)?
                .broadcast_add(&self.spatial_b.reshape((1, 4 * self.channels, 1, 1))?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            // PixelShuffle(2): [C, 2, 2, lh, lw] -> [C, lh*2, lw*2]
            for c in 0..self.channels {
                for r in 0..2 {
                    for q in 0..2 {
                        let ch_idx = (c * 2 + r) * 2 + q;
                        let src = &y[ch_idx * hw..(ch_idx + 1) * hw];
                        for py in 0..lh {
                            for px in 0..lw {
                                up[c * uthw + fi * uhw + (py * 2 + r) * uw + (px * 2 + q)] = src[py * lw + px];
                            }
                        }
                    }
                }
            }
        }
        for b in &self.post_blocks {
            up = b.forward(&up, t, uh, uw);
        }
        let mut out_cf = self.final_conv.forward(&up, t, uh, uw);
        // Add bilinear 2x skip (`align_corners=False`).
        for c in 0..c_in {
            for fi in 0..t {
                let src = &x[c * thw + fi * hw..c * thw + (fi + 1) * hw];
                let dst = &mut out_cf[c * uthw + fi * uhw..c * uthw + (fi + 1) * uhw];
                for oy in 0..uh {
                    let sy = ((oy as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (lh - 1) as f32);
                    let y0 = sy.floor() as usize;
                    let y1 = (y0 + 1).min(lh - 1);
                    let wy = sy - y0 as f32;
                    for ox in 0..uw {
                        let sx = ((ox as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (lw - 1) as f32);
                        let x0 = sx.floor() as usize;
                        let x1 = (x0 + 1).min(lw - 1);
                        let wx = sx - x0 as f32;
                        let v00 = src[y0 * lw + x0];
                        let v01 = src[y0 * lw + x1];
                        let v10 = src[y1 * lw + x0];
                        let v11 = src[y1 * lw + x1];
                        let top = v00 + (v01 - v00) * wx;
                        let bot = v10 + (v11 - v10) * wx;
                        dst[oy * uw + ox] += top + (bot - top) * wy;
                    }
                }
            }
        }
        // Channel-first -> token-major `[t, uh * uw, c_in]`.
        let mut out = vec![0.0f32; uthw * c_in];
        for fi in 0..t {
            for p in 0..uhw {
                for c in 0..c_in {
                    out[(fi * uhw + p) * c_in + c] = out_cf[c * uthw + fi * uhw + p];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(feature = "webgpu")]
struct RefinerBlockGpu {
    x_qkv: ViduMat,
    x_proj: ViduMat,
    a_qkv: ViduMat,
    a_proj: ViduMat,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    a_q_norm: DeviceVec,
    a_k_norm: DeviceVec,
    x_mlp_fc1: ViduMat,
    x_mlp_fc2: ViduMat,
    a_mlp_fc1: ViduMat,
    a_mlp_fc2: ViduMat,
    /// Two timestep sets (`t = 0.0` clean prefix frame, `t = 0.5` noisy body frames): `[4 * hidden]` each.
    x_mods: [DeviceVec; 2],
    a_mod: DeviceVec,
}

/// Optional Vidu-S3 Avatar Refiner (`2x` latent upscaler + 24-layer 1-step `t = 0.5` transformer).
#[cfg(feature = "webgpu")]
pub struct ViduS3AvatarRefiner {
    gpu: ggml_rs_wgpu::WgpuBackend,
    pub cfg: RefinerConfig,
    upscaler: LatentUpscaler,
    patch_linear: ViduMat,
    patch_norm: DeviceVec,
    a_linear: ViduMat,
    a_norm: DeviceVec,
    blocks: Vec<RefinerBlockGpu>,
    final_scales: [DeviceVec; 2],
    final_linear: ViduMat,
    ones_h: DeviceVec,
    // Streaming state:
    previous_lr: Option<Vec<f32>>, // last 1 LR frame `[lh * lw * 48]`
    dac_tail: Option<Vec<f32>>,    // last 2 DAC tokens `[2 * 64]`
    next_start: usize,
    pub approx_bytes: u64,
}

#[cfg(feature = "webgpu")]
impl ViduS3AvatarRefiner {
    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let cfg = RefinerConfig::load(path);
        let index = if path.is_dir() {
            StIndex::open(path)
        } else {
            StIndex::open_file(path)
        }
        .map_err(candle_core::Error::wrap)?;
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
            let pvals: Vec<f32> = hp.iter().map(|&old| vals[old]).collect();
            Ok(upload_vec(&pvals))
        };

        let upscaler = LatentUpscaler::load(&index, "upscaler", cfg.upscaler_blocks)?;
        let t_embs = [
            timestep_embedding_cpu(&index, 0.0)?,
            timestep_embedding_cpu(&index, 0.5)?,
        ];
        let patch_linear = ViduMat::load(&index, &gpu, "patch_embed.0", false, true)?;
        let patch_norm = upload_vec(&read_f32(&index, "patch_embed.1.weight")?.0);
        let a_linear = ViduMat::load(&index, &gpu, "a_embed.0", false, true)?;
        let a_norm = upload_vec(&read_f32(&index, "a_embed.1.weight")?.0);

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let mut approx_bytes = patch_linear.approx_bytes + a_linear.approx_bytes;

        for i in 0..cfg.num_layers {
            let bp = format!("vidu_blocks.{i}");
            let ap = format!("{bp}.self_attention");
            let x_qkv = ViduMat::load_reordered(&index, &gpu, &format!("{ap}.x_qkv"), &qkv_perm, true, false)?;
            let x_proj = ViduMat::load(&index, &gpu, &format!("{ap}.x_proj"), true, false)?;
            let a_qkv = ViduMat::load_reordered(&index, &gpu, &format!("{ap}.a_qkv"), &qkv_perm, true, false)?;
            let a_proj = ViduMat::load(&index, &gpu, &format!("{ap}.a_proj"), true, false)?;
            let ff_pad = cfg.ffn_hidden_size.next_multiple_of(256);
            let x_mlp_fc1 = ViduMat::load_padded_split_n(&index, &gpu, &format!("{bp}.x_mlp.linear_fc1"), ff_pad, true)?;
            let x_mlp_fc2 = ViduMat::load_padded_k(&index, &gpu, &format!("{bp}.x_mlp.linear_fc2"), ff_pad, true)?;
            let a_mlp_fc1 = ViduMat::load_padded_split_n(&index, &gpu, &format!("{bp}.a_mlp.linear_fc1"), ff_pad, true)?;
            let a_mlp_fc2 = ViduMat::load_padded_k(&index, &gpu, &format!("{bp}.a_mlp.linear_fc2"), ff_pad, true)?;

            let compute_mod = |prefix: &str, emb: &[f32]| -> Result<DeviceVec> {
                let silu_t: Vec<f32> = emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
                let mut raw = host_linear_f32(&index, &format!("{prefix}.modulate_proj"), &silu_t)?;
                for v in &mut raw[h..2 * h] {
                    *v = v.tanh();
                }
                for v in &mut raw[3 * h..4 * h] {
                    *v = v.tanh();
                }
                Ok(upload_vec(&raw))
            };
            let x_mods = [
                compute_mod(&format!("{bp}.x_adamod"), &t_embs[0])?,
                compute_mod(&format!("{bp}.x_adamod"), &t_embs[1])?,
            ];
            let a_mod = compute_mod(&format!("{bp}.a_adamod"), &t_embs[0])?;

            approx_bytes += x_qkv.approx_bytes
                + x_proj.approx_bytes
                + a_qkv.approx_bytes
                + a_proj.approx_bytes
                + x_mlp_fc1.approx_bytes
                + x_mlp_fc2.approx_bytes
                + a_mlp_fc1.approx_bytes
                + a_mlp_fc2.approx_bytes;

            blocks.push(RefinerBlockGpu {
                x_qkv,
                x_proj,
                a_qkv,
                a_proj,
                q_norm: load_norm_perm(&format!("{ap}.q_layernorm.weight"))?,
                k_norm: load_norm_perm(&format!("{ap}.k_layernorm.weight"))?,
                a_q_norm: load_norm_perm(&format!("{ap}.a_q_layernorm.weight"))?,
                a_k_norm: load_norm_perm(&format!("{ap}.a_k_layernorm.weight"))?,
                x_mlp_fc1,
                x_mlp_fc2,
                a_mlp_fc1,
                a_mlp_fc2,
                x_mods,
                a_mod,
            });
        }

        let mut fs = Vec::with_capacity(2);
        for emb in &t_embs {
            let silu_t: Vec<f32> = emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
            fs.push(upload_vec(&host_linear_f32(&index, "final_layer.adaln_modulation.1", &silu_t)?));
        }
        let final_linear = ViduMat::load(&index, &gpu, "final_layer.linear", false, true)?;
        let ones_h = upload_vec(&vec![1.0f32; h]);

        Ok(Self {
            gpu,
            cfg,
            upscaler,
            patch_linear,
            patch_norm,
            a_linear,
            a_norm,
            blocks,
            final_scales: fs.try_into().expect("2 timesteps"),
            final_linear,
            ones_h,
            previous_lr: None,
            dac_tail: None,
            next_start: 0,
            approx_bytes,
        })
    }

    pub fn reset(&mut self) {
        self.previous_lr = None;
        self.dac_tail = None;
        self.next_start = 0;
    }

    /// Refine one LR window `[t_lr, lh * lw, 48]` (`t_lr = 4` on first call: head+3 body; `t_lr = 3` on later calls)
    /// conditioned on `hr_reference` (`[2*lh * 2*lw, 48]`) and `dac` (`[25, 64]`).
    /// Returns refined HR latents (`4` frames on first call, `3` frames on later calls) at `[2*lh, 2*lw]`.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_window(
        &mut self,
        lr_latents: &[f32],
        t_lr: usize,
        lh: usize,
        lw: usize,
        hr_reference: &[f32],
        dac: &[f32],
        dac_tokens: usize,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let first = self.previous_lr.is_none();
        let c = self.cfg.video_channels;
        let lr_frame_elems = lh * lw * c;
        let (window, t_win) = if let Some(prev) = &self.previous_lr {
            let mut w = Vec::with_capacity(prev.len() + lr_latents.len());
            w.extend_from_slice(prev);
            w.extend_from_slice(lr_latents);
            (w, t_lr + 1)
        } else {
            (lr_latents.to_vec(), t_lr)
        };
        let (uh, uw) = (lh * 2, lw * 2);
        let hr_frame_elems = uh * uw * c;

        // 1. 2x learned spatial upscaler -> replace frame 0 with HR reference -> add t=0.5 noise to new frames.
        let mut state = self.upscaler.forward_token_major(&window, t_win, lh, lw)?;
        state[..hr_frame_elems].copy_from_slice(hr_reference);
        let first_new = self.next_start + usize::from(first);
        for offset in 0..(t_win - 1) {
            let mut rng = SimpleRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add((first_new + offset) as u64));
            let slice = &mut state[(offset + 1) * hr_frame_elems..(offset + 2) * hr_frame_elems];
            for v in slice.iter_mut() {
                *v = 0.5 * *v + 0.5 * rng.next_normal();
            }
        }

        // 2. Assemble audio DAC tokens (`[dac_tail (0 or 2), dac (25)]`).
        let (audio_in, a_tokens) = if let Some(tail) = &self.dac_tail {
            let mut a = Vec::with_capacity(tail.len() + dac.len());
            a.extend_from_slice(tail);
            a.extend_from_slice(dac);
            (a, dac_tokens + 2)
        } else {
            (dac.to_vec(), dac_tokens)
        };

        // 3. Single forward pass through 24-layer refiner transformer on WebGPU.
        let velocity = self.forward_transformer(&state, t_win, uh, uw, &audio_in, a_tokens)?;
        for i in hr_frame_elems..state.len() {
            state[i] -= 0.5 * velocity[i];
        }

        // Save streaming state (`last LR frame` and `last 2 DAC tokens`).
        self.previous_lr = Some(lr_latents[lr_latents.len() - lr_frame_elems..].to_vec());
        let dc = self.cfg.dac_channels;
        self.dac_tail = if dac_tokens >= 2 {
            Some(dac[(dac_tokens - 2) * dc..].to_vec())
        } else {
            None
        };
        self.next_start += t_lr;

        Ok(if first { state } else { state[hr_frame_elems..].to_vec() })
    }

    fn forward_transformer(
        &self,
        state: &[f32],
        t_win: usize,
        uh: usize,
        uw: usize,
        dac: &[f32],
        a_tokens: usize,
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.ffn_hidden_size.next_multiple_of(256);
        let scale = 1.0 / (hd as f32).sqrt();
        let prefix_tok = uh * uw;
        let v_tok = t_win * prefix_tok;
        let total_tok = v_tok + a_tokens;

        let v_rope_host = build_video_rope_table(&[(t_win, uh, uw)], 0, hd, false, true);
        let a_rope_host = build_audio_rope_table(0, a_tokens, hd, self.cfg.rope_interpolate_factor, true);
        let v_rope = self.gpu.vec(v_rope_host.len());
        self.gpu.upload(&v_rope, &v_rope_host);
        let a_rope = self.gpu.vec(a_rope_host.len());
        self.gpu.upload(&a_rope, &a_rope_host);

        let v_raw = self.gpu.vec(state.len());
        self.gpu.upload(&v_raw, state);
        let v_lin = self.gpu.vec(v_tok * h);
        let vx = self.gpu.vec(v_tok * h);

        let a_raw = self.gpu.vec(dac.len());
        self.gpu.upload(&a_raw, dac);
        let a_lin = self.gpu.vec(a_tokens * h);
        let ax = self.gpu.vec(a_tokens * h);
        {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            self.patch_linear.forward(rec.as_mut(), &v_raw, &v_lin, v_tok, false);
            rec.rmsnorm_rows(&v_lin, &self.patch_norm, &vx, v_tok, RMS_EPS);
            self.a_linear.forward(rec.as_mut(), &a_raw, &a_lin, a_tokens, false);
            rec.rmsnorm_rows(&a_lin, &self.a_norm, &ax, a_tokens, RMS_EPS);
            rec.send();
        }

        // Frame 0 uses `x_mods[0]` (`t=0`), frames 1..t_win use `x_mods[1]` (`t=0.5`).
        let noisy_tok = v_tok - prefix_tok;
        let vx_in = self.gpu.vec(v_tok * h);
        let ax_in = self.gpu.vec(a_tokens * h);
        let vqkv = self.gpu.vec(v_tok * 3 * h);
        let aqkv = self.gpu.vec(a_tokens * 3 * h);
        let q_all = self.gpu.vec(total_tok * h);
        let kv_all = self.gpu.vec(total_tok * 2 * h);
        let att_all = self.gpu.vec(self.gpu.attention_rows_full_out_len(total_tok, heads, hd, total_tok));
        let v_tmp = self.gpu.vec(v_tok * h);
        let v_tmp2 = self.gpu.vec(v_tok * h);
        let a_tmp = self.gpu.vec(a_tokens * h);
        let a_tmp2 = self.gpu.vec(a_tokens * h);
        let vf1 = self.gpu.vec(v_tok * 2 * ff);
        let vact = self.gpu.vec(v_tok * ff);
        let af1 = self.gpu.vec(a_tokens * 2 * ff);
        let aact = self.gpu.vec(a_tokens * ff);

        // Scratch for split prefix/noisy modulation
        let p_in = self.gpu.vec(prefix_tok * h);
        let p_out = self.gpu.vec(prefix_tok * h);
        let n_in = self.gpu.vec(noisy_tok * h);
        let n_out = self.gpu.vec(noisy_tok * h);

        let mod_video = |rec: &mut dyn ChainRecorder, src: &DeviceVec, dst: &DeviceVec, m0: &DeviceVec, m1: &DeviceVec, off: usize| {
            rec.copy(src, 0, &p_in, 0, prefix_tok * h);
            rec.norm_mod_rows(&p_in, &p_out, prefix_tok, h, m0, off, None, RowNorm::Rms, RMS_EPS);
            rec.copy(&p_out, 0, dst, 0, prefix_tok * h);

            rec.copy(src, prefix_tok * h, &n_in, 0, noisy_tok * h);
            rec.norm_mod_rows(&n_in, &n_out, noisy_tok, h, m1, off, None, RowNorm::Rms, RMS_EPS);
            rec.copy(&n_out, 0, dst, prefix_tok * h, noisy_tok * h);
        };
        let gate_add_video = |rec: &mut dyn ChainRecorder, acc: &DeviceVec, upd: &DeviceVec, m0: &DeviceVec, m1: &DeviceVec, off: usize| {
            rec.rmsnorm_rows(upd, &self.ones_h, &v_tmp2, v_tok, RMS_EPS);
            rec.copy(acc, 0, &p_in, 0, prefix_tok * h);
            rec.copy(&v_tmp2, 0, &p_out, 0, prefix_tok * h);
            rec.add_gated_rows(&p_in, &p_out, prefix_tok, h, m0, off, false);
            rec.copy(&p_in, 0, acc, 0, prefix_tok * h);

            rec.copy(acc, prefix_tok * h, &n_in, 0, noisy_tok * h);
            rec.copy(&v_tmp2, prefix_tok * h, &n_out, 0, noisy_tok * h);
            rec.add_gated_rows(&n_in, &n_out, noisy_tok, h, m1, off, false);
            rec.copy(&n_in, 0, acc, prefix_tok * h, noisy_tok * h);
        };

        // Hoist Q/K/V scratch buffers outside the 24-layer loop (24x less transient VRAM).
        let vq_raw = self.gpu.vec(v_tok * h);
        let vq = self.gpu.vec(v_tok * h);
        let vk_raw = self.gpu.vec(v_tok * h);
        let vk = self.gpu.vec(v_tok * h);
        let vv = self.gpu.vec(v_tok * h);
        let aq_raw = self.gpu.vec(a_tokens * h);
        let aq = self.gpu.vec(a_tokens * h);
        let ak_raw = self.gpu.vec(a_tokens * h);
        let ak = self.gpu.vec(a_tokens * h);
        let av = self.gpu.vec(a_tokens * h);

        for blk in &self.blocks {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            mod_video(rec.as_mut(), &vx, &vx_in, &blk.x_mods[0], &blk.x_mods[1], 0);
            rec.norm_mod_rows(&ax, &ax_in, a_tokens, h, &blk.a_mod, 0, None, RowNorm::Rms, RMS_EPS);

            blk.x_qkv.forward(rec.as_mut(), &vx_in, &vqkv, v_tok, false);
            blk.a_qkv.forward(rec.as_mut(), &ax_in, &aqkv, a_tokens, false);

            // Video Q/K/V
            rec.copy_cols(&vqkv, &vq_raw, v_tok, h, 3 * h, 0);
            rec.copy_cols(&vqkv, &vk_raw, v_tok, h, 3 * h, h);
            rec.copy_cols(&vqkv, &vv, v_tok, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&vq_raw, &blk.q_norm, &vq, v_tok * heads, RMS_EPS);
            rec.rmsnorm_rows(&vk_raw, &blk.k_norm, &vk, v_tok * heads, RMS_EPS);
            rec.rope_rows(&vq, v_tok, heads, hd, &v_rope, true);
            rec.rope_rows(&vk, v_tok, heads, hd, &v_rope, true);

            // Audio Q/K/V
            rec.copy_cols(&aqkv, &aq_raw, a_tokens, h, 3 * h, 0);
            rec.copy_cols(&aqkv, &ak_raw, a_tokens, h, 3 * h, h);
            rec.copy_cols(&aqkv, &av, a_tokens, h, 3 * h, 2 * h);
            rec.rmsnorm_rows(&aq_raw, &blk.a_q_norm, &aq, a_tokens * heads, RMS_EPS);
            rec.rmsnorm_rows(&ak_raw, &blk.a_k_norm, &ak, a_tokens * heads, RMS_EPS);
            rec.rope_rows(&aq, a_tokens, heads, hd, &a_rope, true);
            rec.rope_rows(&ak, a_tokens, heads, hd, &a_rope, true);

            // Joint video + audio self-attention.
            rec.copy(&vq, 0, &q_all, 0, v_tok * h);
            rec.copy(&aq, 0, &q_all, v_tok * h, a_tokens * h);
            rec.store_rows(&vk, &kv_all, v_tok, h, 0, 2 * h, 0);
            rec.store_rows(&vv, &kv_all, v_tok, h, 0, 2 * h, h);
            rec.store_rows(&ak, &kv_all, a_tokens, h, v_tok, 2 * h, 0);
            rec.store_rows(&av, &kv_all, a_tokens, h, v_tok, 2 * h, h);
            rec.attention_rows_full(&q_all, &kv_all, &att_all, total_tok, heads, heads, hd, total_tok, scale);

            // Split attention outputs and project.
            rec.copy(&att_all, 0, &v_tmp, 0, v_tok * h);
            rec.copy(&att_all, v_tok * h, &a_tmp, 0, a_tokens * h);
            blk.x_proj.forward(rec.as_mut(), &v_tmp, &vx_in, v_tok, false);
            blk.a_proj.forward(rec.as_mut(), &a_tmp, &ax_in, a_tokens, false);
            gate_add_video(rec.as_mut(), &vx, &vx_in, &blk.x_mods[0], &blk.x_mods[1], h);
            rec.rmsnorm_rows(&ax_in, &self.ones_h, &a_tmp2, a_tokens, RMS_EPS);
            rec.add_gated_rows(&ax, &a_tmp2, a_tokens, h, &blk.a_mod, h, false);

            // MLPs
            mod_video(rec.as_mut(), &vx, &vx_in, &blk.x_mods[0], &blk.x_mods[1], 2 * h);
            blk.x_mlp_fc1.forward(rec.as_mut(), &vx_in, &vf1, v_tok, false);
            rec.silu_mul_split_rows(&vf1, &vact, v_tok);
            blk.x_mlp_fc2.forward(rec.as_mut(), &vact, &v_tmp, v_tok, true);
            gate_add_video(rec.as_mut(), &vx, &v_tmp, &blk.x_mods[0], &blk.x_mods[1], 3 * h);

            rec.norm_mod_rows(&ax, &ax_in, a_tokens, h, &blk.a_mod, 2 * h, None, RowNorm::Rms, RMS_EPS);
            blk.a_mlp_fc1.forward(rec.as_mut(), &ax_in, &af1, a_tokens, false);
            rec.silu_mul_split_rows(&af1, &aact, a_tokens);
            blk.a_mlp_fc2.forward(rec.as_mut(), &aact, &a_tmp, a_tokens, false);
            rec.rmsnorm_rows(&a_tmp, &self.ones_h, &a_tmp2, a_tokens, RMS_EPS);
            rec.add_gated_rows(&ax, &a_tmp2, a_tokens, h, &blk.a_mod, 3 * h, false);
            rec.send();
        }

        // FinalLayer (`scale[0]` for prefix frame, `scale[1]` for noisy frames).
        let out_dev = self.gpu.vec(v_tok * self.cfg.video_channels);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        mod_video(rec.as_mut(), &vx, &vx_in, &self.final_scales[0], &self.final_scales[1], 0);
        self.final_linear.forward(rec.as_mut(), &vx_in, &out_dev, v_tok, false);
        rec.read(&out_dev);
        let out = rec.finish().pop().ok_or_else(|| err("refiner final readback failed"))?;
        self.gpu.settle();
        Ok(out)
    }
}
