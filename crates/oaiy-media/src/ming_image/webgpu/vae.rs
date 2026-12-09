//! 4-channel RGBA `AutoencoderKLQwenImage` (Wan 2.1 / 16-latent-channel architecture) on WebGPU:
//! exact single-frame (`T = 1`) decode and encode using `ggml-rs-wgpu`'s tensor-core 2D convolutions.
//!
//! Each `QwenImageCausalConv3d` with `kernel_size = (kt, kh, kw)` left-pads time by `kt - 1` zeros
//! when `T = 1` and the temporal cache is empty, so slicing the weight at `t = kt - 1` yields the
//! exact single-frame 2D convolution `[cout, cin, kh, kw]`. Temporal `time_conv` layers are skipped
//! on frame 0 (`feat_cache[idx] is None`). Large outputs (e.g. 2048x2048) decode in horizontal row
//! bands with a halo to stay comfortably within WebGPU `max_binding` and VRAM budgets.

use crate::common::weights::Weights;
use candle_core::{DType, Device, Result};
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec};
use std::collections::HashMap;
use std::path::Path;

const EPS: f32 = 1e-12;
/// Halo rows on each side of a decoded band (covers up to 3 residual blocks + upsample convs).
const BAND_HALO: usize = 16;

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Ming-Image VAE: {e}"))
}

fn band_bytes(gpu: &ggml_rs_wgpu::WgpuBackend) -> u64 {
    if let Some(bytes) = std::env::var("OAIY_VAE_BAND_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .and_then(|mb| mb.checked_shl(20))
    {
        return bytes;
    }
    let free = gpu.memory_budget().map_or(u64::MAX, |(budget, used)| budget.saturating_sub(used) / 8);
    (gpu.max_binding() / 10 * 9).min(1536 << 20).min(free.max(64 << 20))
}

struct Conv {
    w: DeviceVec,
    b: DeviceVec,
    cout: usize,
    cin: usize,
    k: usize,
}

pub struct WgpuMingVae {
    gpu: ggml_rs_wgpu::WgpuBackend,
    convs: HashMap<String, Conv>,
    gammas: HashMap<String, DeviceVec>,
    scaling_factor: f32,
    shift_factor: f32,
    z_dim: usize,
}

impl WgpuMingVae {
    pub fn load_decoder(vae_dir: &Path, gpu: ggml_rs_wgpu::WgpuBackend, scaling_factor: f32, shift_factor: f32, z_dim: usize) -> Result<Self> {
        Self::load_part(vae_dir, gpu, false, scaling_factor, shift_factor, z_dim)
    }

    pub fn load_encoder(vae_dir: &Path, gpu: ggml_rs_wgpu::WgpuBackend, scaling_factor: f32, shift_factor: f32, z_dim: usize) -> Result<Self> {
        Self::load_part(vae_dir, gpu, true, scaling_factor, shift_factor, z_dim)
    }

    fn load_part(
        vae_dir: &Path,
        gpu: ggml_rs_wgpu::WgpuBackend,
        encoder: bool,
        scaling_factor: f32,
        shift_factor: f32,
        z_dim: usize,
    ) -> Result<Self> {
        let mut w = Weights::open(vae_dir)?;
        let mut convs = HashMap::new();
        let mut gammas = HashMap::new();
        let (part, quant) = if encoder { ("encoder.", "quant_conv.") } else { ("decoder.", "post_quant_conv.") };
        for name in w.names() {
            if !(name.starts_with(part) || name.starts_with(quant)) || name.contains("time_conv") {
                continue;
            }
            if let Some(base) = name.strip_suffix(".gamma") {
                let values = w.tensor(&name, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let v = gpu.vec(values.len());
                gpu.upload(&v, &values);
                gammas.insert(base.to_owned(), v);
                continue;
            }
            let Some(base) = name.strip_suffix(".weight") else { continue };
            let t = w.tensor(&name, &Device::Cpu, DType::F32)?;
            let (cout, cin, kh, kw, values) = match t.dims() {
                &[co, ci, kh, kw] => (co, ci, kh, kw, t.flatten_all()?.to_vec1::<f32>()?),
                &[co, ci, kt, kh, kw] => {
                    if kt == 0 {
                        return Err(err(format!("{name}: temporal kernel size must be > 0")));
                    }
                    // CausalConv3d single-frame slice: t = kt - 1 (prior frames zero-padded).
                    let slice = t.narrow(2, kt - 1, 1)?.squeeze(2)?.contiguous()?;
                    (co, ci, kh, kw, slice.flatten_all()?.to_vec1::<f32>()?)
                }
                other => return Err(err(format!("{name}: unexpected conv shape {other:?}"))),
            };
            if kh != kw || !matches!(kh, 1 | 3) {
                return Err(err(format!("{name}: unsupported {kh}x{kw} kernel")));
            }
            let wv = gpu
                .conv_weights(&values, cout, cin, kh)
                .ok_or_else(|| err(format!("{name}: no tensor-core conv kernel or weight out of f16 range")))?;
            let bias = w.tensor(&format!("{base}.bias"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b = gpu.vec(bias.len());
            gpu.upload(&b, &bias);
            convs.insert(base.to_owned(), Conv { w: wv, b, cout, cin, k: kh });
        }
        Ok(Self { gpu, convs, gammas, scaling_factor, shift_factor, z_dim })
    }

    fn vec(&self, len: usize) -> DeviceVec {
        self.gpu.vec(len.max(1))
    }

    fn conv(&self, r: &mut dyn ChainRecorder, name: &str, x: &DeviceVec, h: usize, w: usize) -> Result<(DeviceVec, usize)> {
        let c = self.convs.get(name).ok_or_else(|| err(format!("missing conv {name}")))?;
        let y = self.vec(h * w * c.cout);
        r.conv_rows(&c.w, &c.b, c.cout, c.cin, c.k, x, h, w, &y);
        Ok((y, c.cout))
    }

    fn norm(&self, r: &mut dyn ChainRecorder, name: &str, x: &DeviceVec, rows: usize, c: usize, silu: bool) -> Result<DeviceVec> {
        let g = self.gammas.get(name).ok_or_else(|| err(format!("missing norm {name}")))?;
        let n = self.vec(rows * c);
        if silu {
            r.rmsnorm_silu_rows(x, g, &n, rows, EPS);
        } else {
            r.rmsnorm_rows(x, g, &n, rows, EPS);
        }
        Ok(n)
    }

    fn residual(&self, p: &str, x: &DeviceVec, h: usize, w: usize, c: usize) -> Result<(DeviceVec, usize)> {
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        let shortcut = if self.convs.contains_key(&format!("{p}.conv_shortcut")) {
            self.conv(r, &format!("{p}.conv_shortcut"), x, h, w)?.0
        } else {
            x.clone()
        };
        let t1 = self.norm(r, &format!("{p}.norm1"), x, h * w, c, true)?;
        let (h1, co) = self.conv(r, &format!("{p}.conv1"), &t1, h, w)?;
        let t2 = self.norm(r, &format!("{p}.norm2"), &h1, h * w, co, true)?;
        let (h2, _) = self.conv(r, &format!("{p}.conv2"), &t2, h, w)?;
        r.add(&h2, &shortcut);
        rec.finish();
        drop((shortcut, t1, t2, h1));
        self.gpu.settle();
        Ok((h2, co))
    }

    fn attention(&self, p: &str, x: &DeviceVec, h: usize, w: usize, c: usize) -> Result<DeviceVec> {
        let rows = h * w;
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        let n = self.norm(r, &format!("{p}.norm"), x, rows, c, false)?;
        let (qkv, _) = self.conv(r, &format!("{p}.to_qkv"), &n, h, w)?;
        let (q, kv) = (self.vec(rows * c), self.vec(rows * 2 * c));
        r.copy_cols(&qkv, &q, rows, c, 3 * c, 0);
        r.copy_cols(&qkv, &kv, rows, 2 * c, 3 * c, c);
        let att = self.vec(self.gpu.attention_rows_full_out_len(rows, 1, c, rows));
        r.attention_rows_full(&q, &kv, &att, rows, 1, 1, c, rows, 1.0 / (c as f32).sqrt());
        let (proj, _) = self.conv(r, &format!("{p}.proj"), &att, h, w)?;
        r.add(&proj, x);
        rec.finish();
        drop((n, qkv, q, kv, att));
        self.gpu.settle();
        Ok(proj)
    }

    fn up_block(&self, i: usize, x: &DeviceVec, h: usize, w: usize, c: usize) -> Result<(DeviceVec, usize, usize, usize)> {
        let (mut x, mut c) = (x.clone(), c);
        for j in 0..3 {
            (x, c) = self.residual(&format!("decoder.up_blocks.{i}.resnets.{j}"), &x, h, w, c)?;
        }
        if i >= 3 {
            return Ok((x, c, h, w));
        }
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        let up = self.vec(4 * h * w * c);
        r.upsample2x_rows(&x, &up, h, w, c);
        let (y, cout) = self.conv(r, &format!("decoder.up_blocks.{i}.upsamplers.0.resample.1"), &up, 2 * h, 2 * w)?;
        rec.finish();
        drop((up, x));
        self.gpu.settle();
        Ok((y, cout, 2 * h, 2 * w))
    }

    fn dec_out(&self, x: &DeviceVec, h: usize, w: usize, c: usize) -> Result<(Vec<f32>, usize)> {
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        let t = self.norm(r, "decoder.norm_out", x, h * w, c, true)?;
        let (rgba, co) = self.conv(r, "decoder.conv_out", &t, h, w)?;
        r.read(&rgba);
        let pixels = rec.finish().pop().ok_or_else(|| err("failed to read decoded pixels"))?;
        Ok((pixels, co))
    }

    fn stage_bytes(&self, i: usize, h: usize, w: usize) -> u64 {
        let widest = |prefix: &str| {
            self.convs
                .iter()
                .filter(|(k, _)| k.starts_with(prefix))
                .map(|(_, v)| v.cout.max(v.cin))
                .max()
                .unwrap_or(1)
        };
        let own = if i < 4 {
            widest(&format!("decoder.up_blocks.{i}.resnets."))
        } else {
            widest("decoder.conv_out")
        };
        let up = if i < 3 {
            4 * widest(&format!("decoder.up_blocks.{i}.upsamplers."))
        } else {
            0
        };
        (h * w * own.max(up) * 4) as u64
    }

    fn decode_bands(&self, i0: usize, x: &DeviceVec, h: usize, w: usize, c: usize, limit: u64) -> Result<(Vec<f32>, usize, usize, usize)> {
        // 3 spatial 2x upsamplings (up_blocks 0, 1, 2); stage 3 has no upsample; stage 4 is head.
        let grown = |j: usize| 1usize << (j.min(3) - i0.min(3));
        let per_row = (i0..5).map(|j| self.stage_bytes(j, grown(j), w * grown(j))).max().unwrap_or(1);
        let band = ((limit / per_row.max(1)) as usize).saturating_sub(2 * BAND_HALO) / 4 * 4;
        if band < 4 {
            return Err(err(format!(
                "a {}x{} image decode exceeds GPU buffer limits",
                w << (3 - i0.min(3)),
                h << (3 - i0.min(3))
            )));
        }
        let scale = grown(4);
        let (mut pixels, mut co) = (Vec::new(), 0usize);
        for a in (0..h).step_by(band) {
            let b = (a + band).min(h);
            let top = a.saturating_sub(BAND_HALO);
            let bot = (b + BAND_HALO).min(h);
            let rows = bot - top;
            let sub = self.vec(rows * w * c);
            {
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                rec.copy(x, top * w * c, &sub, 0, rows * w * c);
                rec.finish();
            }
            let (mut bx, mut bc, mut bh, mut bw) = (sub, c, rows, w);
            for j in i0..4 {
                (bx, bc, bh, bw) = self.up_block(j, &bx, bh, bw, bc)?;
                self.gpu.release_cached();
            }
            let (band_px, bco) = self.dec_out(&bx, bh, bw, bc)?;
            drop(bx);
            self.gpu.release_cached();
            co = bco;
            let keep_top = (a - top) * scale;
            let keep_rows = (b - a) * scale;
            let row_len = w * scale * co;
            pixels.extend_from_slice(&band_px[keep_top * row_len..(keep_top + keep_rows) * row_len]);
        }
        Ok((pixels, co, h * scale, w * scale))
    }

    /// Decode a latent in HWC layout `[lat_h * lat_w, z_dim]` (scaled diffusion space) into
    /// RGBA pixels `[out_h * out_w, 4]` clamped to `[-1, 1]`, plus `(out_h, out_w)`.
    pub fn decode_hwc(&self, latent_hwc: &[f32], lat_h: usize, lat_w: usize) -> Result<(Vec<f32>, usize, usize)> {
        if lat_h == 0 || lat_w == 0 || latent_hwc.len() != lat_h * lat_w * self.z_dim {
            return Err(err(format!(
                "latent has {} values, expected {}x{}x{}",
                latent_hwc.len(),
                lat_h,
                lat_w,
                self.z_dim
            )));
        }
        let inv_scale = 1.0 / self.scaling_factor;
        let shift = self.shift_factor;
        let unscaled: Vec<f32> = latent_hwc.iter().map(|&v| v * inv_scale + shift).collect();
        let x0 = self.vec(unscaled.len());
        self.gpu.upload(&x0, &unscaled);
        let (mut h, mut w) = (lat_h, lat_w);
        let (mut x, mut c) = {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            let (p, _) = self.conv(r, "post_quant_conv", &x0, h, w)?;
            let out = self.conv(r, "decoder.conv_in", &p, h, w)?;
            rec.finish();
            out
        };
        drop(x0);
        (x, c) = self.residual("decoder.mid_block.resnets.0", &x, h, w, c)?;
        x = self.attention("decoder.mid_block.attentions.0", &x, h, w, c)?;
        (x, c) = self.residual("decoder.mid_block.resnets.1", &x, h, w, c)?;

        let limit = band_bytes(&self.gpu);
        let mut i = 0;
        while i < 5 && self.stage_bytes(i, 1, 1) * (h * w) as u64 <= limit {
            if i == 4 {
                let (mut px, co) = self.dec_out(&x, h, w, c)?;
                drop(x);
                self.gpu.release_cached();
                if co != 4 {
                    return Err(err(format!("expected 4 RGBA channels, got {co}")));
                }
                if px.iter().any(|v| !v.is_finite()) {
                    return Err(err("VAE decoder produced non-finite pixels"));
                }
                for v in &mut px {
                    *v = v.clamp(-1.0, 1.0);
                }
                return Ok((px, h, w));
            }
            (x, c, h, w) = self.up_block(i, &x, h, w, c)?;
            self.gpu.release_cached();
            i += 1;
        }
        self.gpu.release_cached();
        let (mut px, co, ph, pw) = self.decode_bands(i, &x, h, w, c, limit)?;
        if co != 4 {
            return Err(err(format!("expected 4 RGBA channels, got {co}")));
        }
        if px.iter().any(|v| !v.is_finite()) {
            return Err(err("VAE decoder produced non-finite pixels"));
        }
        for v in &mut px {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok((px, ph, pw))
    }

    /// Run full-resolution `encoder.conv_in` + `down_blocks.{0,1,2}` in horizontal row bands with a
    /// `BAND_HALO` (aligned to 2 rows) so 2048x2048 / 2432x1824 reference edits fit inside WebGPU `max_binding`.
    fn encode_first_stage_banded(&self, rgba_hwc: &[f32], img_h: usize, img_w: usize, limit: u64) -> Result<(DeviceVec, usize, usize, usize)> {
        let base_c = self
            .convs
            .get("encoder.conv_in")
            .map_or(96, |c| c.cout);
        let per_row = (img_w * base_c * 4).max(1) as u64;
        // Halo of 16 pixel rows (even) easily covers conv_in + 2 resnets (5x 3x3) + down conv (3x3).
        let halo = BAND_HALO;
        let band = ((limit / per_row) as usize).saturating_sub(2 * halo) / 2 * 2;
        if band < 8 {
            return Err(err(format!("a {img_w}x{img_h} reference image encode exceeds GPU buffer limits")));
        }
        let (out_h, out_w) = (img_h / 2, img_w / 2);
        let mut out_host: Vec<f32> = Vec::new();
        let mut out_c = 0usize;
        for a in (0..img_h).step_by(band) {
            let b = (a + band).min(img_h);
            let top = a.saturating_sub(halo) & !1;
            let bot = (b + halo + 1).min(img_h) & !1;
            let rows = bot - top;
            let slice = &rgba_hwc[top * img_w * 4..bot * img_w * 4];
            let x0 = self.vec(slice.len());
            self.gpu.upload(&x0, slice);
            let (mut bx, mut bc) = {
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                let out = self.conv(rec.as_mut(), "encoder.conv_in", &x0, rows, img_w)?;
                rec.finish();
                out
            };
            drop(x0);
            for idx in 0..=1 {
                (bx, bc) = self.residual(&format!("encoder.down_blocks.{idx}"), &bx, rows, img_w, bc)?;
                self.gpu.release_cached();
            }
            let (sub_host, co) = {
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                let (full, co) = self.conv(r, "encoder.down_blocks.2.resample.1", &bx, rows, img_w)?;
                let sub = self.vec((rows / 2) * out_w * co);
                r.subsample2x_rows(&full, &sub, rows, img_w, co);
                r.read(&sub);
                let data = rec.finish().pop().ok_or_else(|| err("failed to read encoded band"))?;
                (data, co)
            };
            drop(bx);
            self.gpu.release_cached();
            out_c = co;
            let keep_top = (a - top) / 2;
            let keep_rows = (b - a) / 2;
            let row_len = out_w * co;
            out_host.extend_from_slice(&sub_host[keep_top * row_len..(keep_top + keep_rows) * row_len]);
        }
        let dst = self.vec(out_host.len());
        self.gpu.upload(&dst, &out_host);
        Ok((dst, out_c, out_h, out_w))
    }

    /// Encode an RGBA image in HWC layout `[img_h * img_w, 4]` (values in `[-1, 1]`, dims divisible by 8)
    /// to scaled diffusion latent `[lat_h * lat_w, z_dim]` using posterior `mode()` (first `z_dim` channels).
    pub fn encode_hwc(&self, rgba_hwc: &[f32], img_h: usize, img_w: usize) -> Result<(Vec<f32>, usize, usize)> {
        if img_h == 0 || img_w == 0 || img_h % 8 != 0 || img_w % 8 != 0 || rgba_hwc.len() != img_h * img_w * 4 {
            return Err(err(format!(
                "invalid RGBA input for encode: {img_w}x{img_h}, {} values",
                rgba_hwc.len()
            )));
        }
        let base_c = self.convs.get("encoder.conv_in").map_or(96, |c| c.cout);
        let full_bytes = (img_h as u64).saturating_mul(img_w as u64).saturating_mul(base_c as u64).saturating_mul(4);
        let limit = band_bytes(&self.gpu);
        let (mut x, mut c, mut h, mut w, start_idx) = if full_bytes > limit {
            let (x, c, h, w) = self.encode_first_stage_banded(rgba_hwc, img_h, img_w, limit)?;
            (x, c, h, w, 3usize)
        } else {
            let x0 = self.vec(rgba_hwc.len());
            self.gpu.upload(&x0, rgba_hwc);
            let (x, c) = {
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                let out = self.conv(rec.as_mut(), "encoder.conv_in", &x0, img_h, img_w)?;
                rec.finish();
                out
            };
            drop(x0);
            (x, c, img_h, img_w, 0usize)
        };
        // `QwenImageEncoder3d` flat `down_blocks` for `dim_mult = [1, 2, 4, 4]`, `num_res_blocks = 2`:
        // res(0), res(1), down(2), res(3), res(4), down(5), res(6), res(7), down(8), res(9), res(10).
        for idx in start_idx..11 {
            let prefix = format!("encoder.down_blocks.{idx}");
            if matches!(idx, 2 | 5 | 8) {
                let mut rec = self.gpu.begin();
                rec.keep_groups(false);
                let r = rec.as_mut();
                let (full, co) = self.conv(r, &format!("{prefix}.resample.1"), &x, h, w)?;
                let sub = self.vec((h / 2) * (w / 2) * co);
                // Wan's `ZeroPad2d((0, 1, 0, 1))` + `Conv2d(3, stride=2)` matches stride-1 pad-1 at odd rows/cols.
                r.subsample2x_rows(&full, &sub, h, w, co);
                rec.finish();
                drop((full, x));
                self.gpu.settle();
                self.gpu.release_cached();
                x = sub;
                c = co;
                h /= 2;
                w /= 2;
            } else {
                (x, c) = self.residual(&prefix, &x, h, w, c)?;
                if idx <= 4 {
                    self.gpu.release_cached();
                }
            }
        }
        (x, c) = self.residual("encoder.mid_block.resnets.0", &x, h, w, c)?;
        x = self.attention("encoder.mid_block.attentions.0", &x, h, w, c)?;
        (x, c) = self.residual("encoder.mid_block.resnets.1", &x, h, w, c)?;
        let (raw, cq) = {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            let t = self.norm(r, "encoder.norm_out", &x, h * w, c, true)?;
            let (out, _) = self.conv(r, "encoder.conv_out", &t, h, w)?;
            let (q, cq) = self.conv(r, "quant_conv", &out, h, w)?;
            r.read(&q);
            let raw = rec.finish().pop().ok_or_else(|| err("failed to read encoded latent"))?;
            (raw, cq)
        };
        if cq < self.z_dim * 2 {
            return Err(err(format!("quant_conv output channels {cq} < {}", self.z_dim * 2)));
        }
        let scale = self.scaling_factor;
        let shift = self.shift_factor;
        let mut latent = Vec::with_capacity(h * w * self.z_dim);
        for px in raw.chunks_exact(cq) {
            for &v in &px[..self.z_dim] {
                latent.push((v - shift) * scale);
            }
        }
        Ok((latent, h, w))
    }
}
