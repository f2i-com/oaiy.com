//! Wan2.2 TI2V-5B 48-channel Causal 3D Video VAE Encoder + LightVAE Pruned 75% Streaming Decoder
//! on WebGPU (`ggml-rs-wgpu`).
//!
//! - **Spatial / temporal compression**: `16x` spatial (`patchify(2)` + 3x `2x` spatial stages),
//!   `4x` temporal (1 head frame + groups of 4 pixel frames per latent frame).
//! - **CausalConv3d on WebGPU tensor cores**: every `(3, 3, 3)` causal 3D convolution is split
//!   into its 3 temporal slices `(W_t0, W_t1, W_t2)` and run via `ChainRecorder::conv_rows` on GPU,
//!   maintaining exact `CACHE_T = 2` temporal history slices in GPU memory across streaming chunks.
//! - **Single-frame encoder**: encodes portraits and up to 3 reference images using the trailing
//!   causal slice `W[:, :, -1, :, :]` (identical to `wan2_2.py::_single_image_conv2d`), reading
//!   either `vidu_s3_wan22_encoder_bf16.safetensors` or official `Wan2.2_VAE.pth` (safe tensor read).

use super::weights::{err, read_f32};
#[cfg(feature = "webgpu")]
use super::weights::VecPool;
use candle_core::{DType, Device, Result};
use oaiy_engine::safetensors::StIndex;
use std::collections::HashMap;
use std::path::Path;

#[cfg(feature = "webgpu")]
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec};

/// Exact 48-channel Wan2.2 TI2V-5B latent means (`engine/video_vae/wvae/wan2_2.py:1051-1104`).
pub const WAN22_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];

/// Exact 48-channel Wan2.2 TI2V-5B latent stds (`engine/video_vae/wvae/wan2_2.py:1105-1158`).
pub const WAN22_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

pub const Z_DIM: usize = 48;
const EPS: f32 = 1e-12;

/// Patchify `[H, W, 3]` RGB image (`H, W` even) -> `[H/2, W/2, 12]` matching Wan2.2's
/// `rearrange("c (h q) (w r) -> (c r q) h w", q=2, r=2)` (note `r` outer, `q` inner!).
pub fn patchify2_hwc(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    debug_assert_eq!(rgb.len(), h * w * 3);
    debug_assert!(h % 2 == 0 && w % 2 == 0);
    let (oh, ow) = (h / 2, w / 2);
    let mut out = vec![0.0f32; oh * ow * 12];
    for y in 0..oh {
        for x in 0..ow {
            let dst = &mut out[(y * ow + x) * 12..(y * ow + x + 1) * 12];
            for c in 0..3 {
                for r in 0..2 {
                    for q in 0..2 {
                        let py = y * 2 + q;
                        let px = x * 2 + r;
                        dst[c * 4 + r * 2 + q] = rgb[(py * w + px) * 3 + c];
                    }
                }
            }
        }
    }
    out
}

/// Unpatchify `[H/2, W/2, 12]` -> `[H, W, 3]` matching Wan2.2's
/// `rearrange("(c r q) h w -> c (h q) (w r)", q=2, r=2)`.
pub fn unpatchify2_hwc(patched: &[f32], ph: usize, pw: usize) -> Vec<f32> {
    debug_assert_eq!(patched.len(), ph * pw * 12);
    let (h, w) = (ph * 2, pw * 2);
    let mut out = vec![0.0f32; h * w * 3];
    for y in 0..ph {
        for x in 0..pw {
            let src = &patched[(y * pw + x) * 12..(y * pw + x + 1) * 12];
            for c in 0..3 {
                for r in 0..2 {
                    for q in 0..2 {
                        let py = y * 2 + q;
                        let px = x * 2 + r;
                        out[(py * w + px) * 3 + c] = src[c * 4 + r * 2 + q];
                    }
                }
            }
        }
    }
    out
}

/// Fused unpatchify + `[-1, 1] -> [0, 255]` RGB8 conversion (skips intermediate `Vec<f32>`).
pub fn unpatchify2_hwc_to_rgb8(patched: &[f32], ph: usize, pw: usize) -> Vec<u8> {
    debug_assert_eq!(patched.len(), ph * pw * 12);
    let (h, w) = (ph * 2, pw * 2);
    let mut out = vec![0u8; h * w * 3];
    for y in 0..ph {
        let row0 = (y * 2) * w * 3;
        let row1 = (y * 2 + 1) * w * 3;
        for x in 0..pw {
            let src = &patched[(y * pw + x) * 12..(y * pw + x + 1) * 12];
            let x0 = (x * 2) * 3;
            let x1 = (x * 2 + 1) * 3;
            for c in 0..3 {
                let s = &src[c * 4..c * 4 + 4];
                // r=0,q=0 -> (row0, x0); r=0,q=1 -> (row1, x0); r=1,q=0 -> (row0, x1); r=1,q=1 -> (row1, x1)
                out[row0 + x0 + c] = ((s[0].clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                out[row1 + x0 + c] = ((s[1].clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                out[row0 + x1 + c] = ((s[2].clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                out[row1 + x1 + c] = ((s[3].clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
            }
        }
    }
    out
}

/// Host tensor source unifying safetensors and `.pth` (`Wan2.2_VAE.pth`, safe tensor reader).
enum VaeStore {
    Safe(StIndex),
    Pth(HashMap<String, (Vec<f32>, Vec<usize>)>),
}

impl VaeStore {
    fn open(path: &Path) -> Result<Self> {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pth")) {
            let mut pth = oaiy_media::sound::pth::Pth::open(path)?;
            let root = pth.root.clone();
            let entries: &[(oaiy_media::sound::pth::Value, oaiy_media::sound::pth::Value)] = match &root {
                oaiy_media::sound::pth::Value::Dict(d) => {
                    // Unwrap nested `state_dict` if present.
                    if let Some((_, oaiy_media::sound::pth::Value::Dict(sd))) =
                        d.iter().find(|(k, _)| matches!(k, oaiy_media::sound::pth::Value::Str(s) if s == "state_dict"))
                    {
                        sd.as_slice()
                    } else {
                        d.as_slice()
                    }
                }
                _ => candle_core::bail!("Wan2.2 .pth root is not a dict"),
            };
            let mut map = HashMap::new();
            for (k, v) in entries {
                let oaiy_media::sound::pth::Value::Str(ref name) = k else { continue };
                if let Ok(t) = pth.tensor(v, &Device::Cpu) {
                    let shape = t.dims().to_vec();
                    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    map.insert(name.clone(), (vals, shape));
                }
            }
            Ok(Self::Pth(map))
        } else {
            let idx = if path.is_dir() {
                StIndex::open(path)
            } else {
                StIndex::open_file(path)
            }
            .map_err(candle_core::Error::wrap)?;
            Ok(Self::Safe(idx))
        }
    }

    fn has(&self, key: &str) -> bool {
        match self {
            Self::Safe(s) => s.get(key).is_some(),
            Self::Pth(m) => m.contains_key(key),
        }
    }

    fn read(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match self {
            Self::Safe(s) => read_f32(s, key),
            Self::Pth(m) => m
                .get(key)
                .cloned()
                .ok_or_else(|| err(format!("missing VAE tensor {key}"))),
        }
    }
}

/// 2D spatial convolution resident on WebGPU.
#[cfg(feature = "webgpu")]
struct Conv2d {
    w: DeviceVec,
    b: DeviceVec,
    cout: usize,
    cin: usize,
    k: usize,
}

/// Causal 3D convolution on WebGPU:
/// - For `(3, 3, 3)` streaming decoder convs on tensor-core (`coop16`) GPUs, stores packed 27-tap
///   3D weights (`conv3d_w` + `bias`) and executes ALL `T` frames in one batched `conv3d_causal_rows`
///   dispatch (~26x fewer dispatches than per-frame 2D slicing!).
/// - For `(1, 1, 1)`, `(3, 1, 1)` (`time_conv`), single-frame encoder (`single_slice_only`), or
///   non-coop16 GPUs, stores `kt` 2D spatial slices (`slices`).
#[cfg(feature = "webgpu")]
struct CausalConv3dGpu {
    conv3d_w: Option<DeviceVec>,
    bias: DeviceVec,
    slices: Vec<Conv2d>, // populated when `conv3d_w` is None
    cout: usize,
    cin: usize,
    kt: usize,
    kh: usize,
}

/// Persistent GPU `[2 * frame_elems]` causal history buffer for batched streaming `CausalConv3dGpu`.
/// Invariant: slot 0 holds `t-2` (or zeros if `valid < 2`) and slot 1 holds `t-1` (or zeros if `valid == 0`).
#[cfg(feature = "webgpu")]
#[derive(Default)]
struct BatchedConvCache {
    buf: Option<DeviceVec>,
    frame_elems: usize,
}

#[cfg(feature = "webgpu")]
impl CausalConv3dGpu {
    fn from_tensor(
        gpu: &ggml_rs_wgpu::WgpuBackend,
        w: &[f32],
        shape: &[usize],
        bias: &[f32],
        single_slice_only: bool,
    ) -> Result<Self> {
        let &[cout, cin, kt, kh, kw] = shape else {
            candle_core::bail!("CausalConv3d expected 5D weight, got {shape:?}");
        };
        if kh != kw || !matches!(kh, 1 | 3) || !matches!(kt, 1 | 3) {
            candle_core::bail!("CausalConv3d unsupported kernel ({kt}, {kh}, {kw})");
        }
        let bias_v = gpu.vec(cout);
        gpu.upload(&bias_v, bias);

        // Prefer single-dispatch batched causal 3x3x3 tensor-core conv when available.
        if !single_slice_only && kt == 3 && kh == 3 && gpu.has_coop16() {
            if let Some(w3d) = gpu.conv3d_weights(w, cout, cin) {
                return Ok(Self {
                    conv3d_w: Some(w3d),
                    bias: bias_v,
                    slices: Vec::new(),
                    cout,
                    cin,
                    kt,
                    kh,
                });
            }
        }

        let zero_b = gpu.vec(cout);
        let range = if single_slice_only { (kt - 1)..kt } else { 0..kt };
        let mut slices = Vec::with_capacity(range.len());
        let spatial = kh * kw;
        for t_idx in range {
            // Extract [cout, cin, kh, kw] slice at temporal index `t_idx`.
            let mut slice_w = Vec::with_capacity(cout * cin * spatial);
            for oc in 0..cout {
                for ic in 0..cin {
                    let base = ((oc * cin + ic) * kt + t_idx) * spatial;
                    slice_w.extend_from_slice(&w[base..base + spatial]);
                }
            }
            let wv = gpu
                .conv_weights(&slice_w, cout, cin, kh)
                .ok_or_else(|| err(format!("conv_weights failed for [{cout}, {cin}, {kh}, {kw}]")))?;
            let b = if t_idx == kt - 1 { bias_v.clone() } else { zero_b.clone() };
            slices.push(Conv2d { w: wv, b, cout, cin, k: kh });
        }
        Ok(Self { conv3d_w: None, bias: bias_v, slices, cout, cin, kt, kh })
    }

    /// Run single-frame (`t=1`, no history): only applies trailing slice `slices.last()`.
    fn run_single(&self, rec: &mut dyn ChainRecorder, x: &DeviceVec, h: usize, w: usize, out: &DeviceVec) {
        let c = self.slices.last().expect("nonempty conv3d slices");
        rec.conv_rows(&c.w, &c.b, c.cout, c.cin, c.k, x, h, w, out);
    }

    /// Batched streaming causal 3D conv over contiguous `x` (`[t * h * w, cin]`) -> `[t * h * w, cout]`.
    #[allow(clippy::too_many_arguments)]
    fn run_batched_rec(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        t: usize,
        h: usize,
        w: usize,
        cache: Option<&mut BatchedConvCache>,
        pool: &mut VecPool,
        hold: &mut Vec<DeviceVec>,
    ) -> DeviceVec {
        let out_frame_elems = h * w * self.cout;
        let y = pool.take(gpu, t * out_frame_elems);

        // 1x1x1 conv (no temporal or spatial neighbor dependence): one batched 1x1 conv over `t * h` rows!
        if self.kt == 1 && self.kh == 1 {
            let c = &self.slices[0];
            rec.conv_rows(&c.w, &c.b, c.cout, c.cin, 1, x, t * h, w, &y);
            return y;
        }

        let in_frame_elems = h * w * self.cin;
        let cache = cache.expect("kt == 3 conv requires causal cache");
        if cache.buf.is_none() || cache.frame_elems != in_frame_elems {
            let cb = gpu.vec(2 * in_frame_elems);
            gpu.zero(&cb);
            cache.buf = Some(cb);
            cache.frame_elems = in_frame_elems;
        }
        let cache_buf = cache.buf.as_ref().expect("initialized cache_buf");

        // Build contiguous `[t + 2, h, w, cin]` input (`[cache_t-2, cache_t-1, x_0..x_{t-1}]`)
        // and update `cache_buf` with the last 2 frames without self-aliasing.
        let padded = pool.take(gpu, (t + 2) * in_frame_elems);
        rec.copy(cache_buf, 0, &padded, 0, 2 * in_frame_elems);
        rec.copy(x, 0, &padded, 2 * in_frame_elems, t * in_frame_elems);
        if t >= 2 {
            rec.copy(x, (t - 2) * in_frame_elems, cache_buf, 0, 2 * in_frame_elems);
        } else {
            // t == 1: shift old slot 1 (from `padded[1]`) into slot 0 and copy `x[0]` into slot 1.
            rec.copy(&padded, in_frame_elems, cache_buf, 0, in_frame_elems);
            rec.copy(x, 0, cache_buf, in_frame_elems, in_frame_elems);
        }

        // Fast path: single tensor-core batched causal 3x3x3 conv dispatch!
        if let Some(w3d) = &self.conv3d_w {
            let ok = rec.conv3d_causal_rows(w3d, &self.bias, self.cout, self.cin, &padded, t, h, w, &y);
            debug_assert!(ok, "conv3d_causal_rows expected coop16 support");
            hold.push(padded);
            return y;
        }

        // Batched 3x1x1 (`time_conv`, no spatial halo so all `t` frames batch as `t * h` rows!).
        if self.kh == 1 && self.slices.len() == 3 {
            let s2 = &self.slices[2];
            let s1 = &self.slices[1];
            let s0 = &self.slices[0];
            rec.conv_rows(&s2.w, &s2.b, s2.cout, s2.cin, 1, x, t * h, w, &y);
            let slice_tmp = pool.take(gpu, t * in_frame_elems);
            let conv_tmp = pool.take(gpu, t * out_frame_elems);
            rec.copy(&padded, in_frame_elems, &slice_tmp, 0, t * in_frame_elems);
            rec.conv_rows(&s1.w, &s1.b, s1.cout, s1.cin, 1, &slice_tmp, t * h, w, &conv_tmp);
            rec.add(&y, &conv_tmp);
            rec.copy(&padded, 0, &slice_tmp, 0, t * in_frame_elems);
            rec.conv_rows(&s0.w, &s0.b, s0.cout, s0.cin, 1, &slice_tmp, t * h, w, &conv_tmp);
            rec.add(&y, &conv_tmp);
            hold.extend([padded, slice_tmp, conv_tmp]);
            return y;
        }

        // Fallback (non-coop16 GPU for 3x3x3): per-frame 2D spatial slices over `padded`.
        let f_in = pool.take(gpu, in_frame_elems);
        let y_f = pool.take(gpu, out_frame_elems);
        let tmp_f = pool.take(gpu, out_frame_elems);
        for fi in 0..t {
            let s2 = &self.slices[2];
            rec.copy(&padded, (fi + 2) * in_frame_elems, &f_in, 0, in_frame_elems);
            rec.conv_rows(&s2.w, &s2.b, s2.cout, s2.cin, s2.k, &f_in, h, w, &y_f);
            let s1 = &self.slices[1];
            rec.copy(&padded, (fi + 1) * in_frame_elems, &f_in, 0, in_frame_elems);
            rec.conv_rows(&s1.w, &s1.b, s1.cout, s1.cin, s1.k, &f_in, h, w, &tmp_f);
            rec.add(&y_f, &tmp_f);
            let s0 = &self.slices[0];
            rec.copy(&padded, fi * in_frame_elems, &f_in, 0, in_frame_elems);
            rec.conv_rows(&s0.w, &s0.b, s0.cout, s0.cin, s0.k, &f_in, h, w, &tmp_f);
            rec.add(&y_f, &tmp_f);
            rec.copy(&y_f, 0, &y, fi * out_frame_elems, out_frame_elems);
        }
        hold.extend([padded, f_in, y_f, tmp_f]);
        y
    }
}

#[cfg(feature = "webgpu")]
struct ResBlockGpu {
    norm1: DeviceVec,
    conv1: CausalConv3dGpu,
    norm2: DeviceVec,
    conv2: CausalConv3dGpu,
    shortcut: Option<CausalConv3dGpu>,
    in_dim: usize,
    out_dim: usize,
}

#[cfg(feature = "webgpu")]
struct AttnBlockGpu {
    norm: DeviceVec,
    qkv: Conv2d,
    proj: Conv2d,
    dim: usize,
}

#[cfg(feature = "webgpu")]
impl AttnBlockGpu {
    fn run_frames(&self, gpu: &ggml_rs_wgpu::WgpuBackend, frames: &[DeviceVec], h: usize, w: usize) -> Vec<DeviceVec> {
        let mut hold = Vec::new();
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        let outs = self.run_frames_rec(gpu, rec.as_mut(), frames, h, w, &mut hold);
        rec.send();
        drop(hold);
        outs
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batched_rec(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        t: usize,
        h: usize,
        w: usize,
        pool: &mut VecPool,
        hold: &mut Vec<DeviceVec>,
    ) -> DeviceVec {
        let rows = h * w;
        let c = self.dim;
        let f_elems = rows * c;
        let n_all = pool.take(gpu, t * f_elems);
        let qkv_all = pool.take(gpu, t * rows * 3 * c);
        // Batch RMSNorm + 1x1 QKV projection across all `t` frames in 2 dispatches!
        rec.rmsnorm_rows(x, &self.norm, &n_all, t * rows, EPS);
        rec.conv_rows(&self.qkv.w, &self.qkv.b, 3 * c, c, 1, &n_all, t * h, w, &qkv_all);

        let q = pool.take(gpu, rows * c);
        let kv = pool.take(gpu, rows * 2 * c);
        let att_f = pool.take(gpu, gpu.attention_rows_full_out_len(rows, 1, c, rows));
        let att_all = pool.take(gpu, t * f_elems);
        let qkv_f = if t > 1 { Some(pool.take(gpu, rows * 3 * c)) } else { None };
        for fi in 0..t {
            let src_qkv = if let Some(qf) = &qkv_f {
                rec.copy(&qkv_all, fi * rows * 3 * c, qf, 0, rows * 3 * c);
                qf
            } else {
                &qkv_all
            };
            rec.copy_cols(src_qkv, &q, rows, c, 3 * c, 0);
            rec.copy_cols(src_qkv, &kv, rows, 2 * c, 3 * c, c);
            rec.attention_rows_full(&q, &kv, &att_f, rows, 1, 1, c, rows, 1.0 / (c as f32).sqrt());
            rec.copy(&att_f, 0, &att_all, fi * f_elems, f_elems);
        }
        // Batch 1x1 proj + residual add across all `t` frames in 2 dispatches!
        let out = pool.take(gpu, t * f_elems);
        rec.conv_rows(&self.proj.w, &self.proj.b, c, c, 1, &att_all, t * h, w, &out);
        rec.add(&out, x);
        hold.extend([n_all, qkv_all, q, kv, att_f, att_all]);
        if let Some(qf) = qkv_f {
            hold.push(qf);
        }
        out
    }

    fn run_frames_rec(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        rec: &mut dyn ChainRecorder,
        frames: &[DeviceVec],
        h: usize,
        w: usize,
        hold: &mut Vec<DeviceVec>,
    ) -> Vec<DeviceVec> {
        let rows = h * w;
        let c = self.dim;
        let n = gpu.vec(rows * c);
        let qkv = gpu.vec(rows * 3 * c);
        let q = gpu.vec(rows * c);
        let kv = gpu.vec(rows * 2 * c);
        let att = gpu.vec(gpu.attention_rows_full_out_len(rows, 1, c, rows));
        let mut outs = Vec::with_capacity(frames.len());
        for f in frames {
            let proj = gpu.vec(rows * c);
            rec.rmsnorm_rows(f, &self.norm, &n, rows, EPS);
            rec.conv_rows(&self.qkv.w, &self.qkv.b, 3 * c, c, 1, &n, h, w, &qkv);
            rec.copy_cols(&qkv, &q, rows, c, 3 * c, 0);
            rec.copy_cols(&qkv, &kv, rows, 2 * c, 3 * c, c);
            rec.attention_rows_full(&q, &kv, &att, rows, 1, 1, c, rows, 1.0 / (c as f32).sqrt());
            rec.conv_rows(&self.proj.w, &self.proj.b, c, c, 1, &att, h, w, &proj);
            rec.add(&proj, f);
            outs.push(proj);
        }
        hold.extend([n, qkv, q, kv, att]);
        outs
    }
}

#[cfg(feature = "webgpu")]
fn load_conv2d(store: &VaeStore, gpu: &ggml_rs_wgpu::WgpuBackend, wkey: &str, bkey: &str) -> Result<Conv2d> {
    let (wv, sh) = store.read(wkey)?;
    let &[cout, cin, kh, kw] = sh.as_slice() else {
        candle_core::bail!("{wkey}: expected 4D conv2d weight, got {sh:?}");
    };
    let (bv, _) = store.read(bkey)?;
    let w = gpu
        .conv_weights(&wv, cout, cin, kh)
        .ok_or_else(|| err(format!("{wkey}: conv_weights failed for [{cout},{cin},{kh},{kw}]")))?;
    let b = gpu.vec(bv.len());
    gpu.upload(&b, &bv);
    Ok(Conv2d { w, b, cout, cin, k: kh })
}

#[cfg(feature = "webgpu")]
fn load_gamma(store: &VaeStore, gpu: &ggml_rs_wgpu::WgpuBackend, key: &str) -> Result<DeviceVec> {
    let (vals, _) = store.read(key)?;
    let dv = gpu.vec(vals.len());
    gpu.upload(&dv, &vals);
    Ok(dv)
}

#[cfg(feature = "webgpu")]
struct DownStage {
    res: Vec<ResBlockGpu>,
    down_conv: Option<Conv2d>,
    in_dim: usize,
    out_dim: usize,
    ft: usize,
    fs: usize,
}

/// Single-frame Wan2.2 TI2V-5B 48-channel portrait & reference image encoder on WebGPU.
#[cfg(feature = "webgpu")]
pub struct Wan22Encoder {
    gpu: ggml_rs_wgpu::WgpuBackend,
    conv_in: CausalConv3dGpu,
    stages: Vec<DownStage>,
    mid0: ResBlockGpu,
    mid_attn: AttnBlockGpu,
    mid1: ResBlockGpu,
    head_norm: DeviceVec,
    head_conv: CausalConv3dGpu,
    quant_conv: CausalConv3dGpu,
}

#[cfg(feature = "webgpu")]
impl Wan22Encoder {
    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let store = VaeStore::open(path)?;
        let load_c3 = |p: &str| -> Result<CausalConv3dGpu> {
            let (wv, sh) = store.read(&format!("{p}.weight"))?;
            let (bv, _) = store.read(&format!("{p}.bias"))?;
            CausalConv3dGpu::from_tensor(&gpu, &wv, &sh, &bv, true)
        };
        let load_res = |p: &str| -> Result<ResBlockGpu> {
            let norm1 = load_gamma(&store, &gpu, &format!("{p}.residual.0.gamma"))?;
            let conv1 = load_c3(&format!("{p}.residual.2"))?;
            let norm2 = load_gamma(&store, &gpu, &format!("{p}.residual.3.gamma"))?;
            let conv2 = load_c3(&format!("{p}.residual.6"))?;
            let shortcut = if store.has(&format!("{p}.shortcut.weight")) {
                Some(load_c3(&format!("{p}.shortcut"))?)
            } else {
                None
            };
            let (in_dim, out_dim) = (conv1.cin, conv2.cout);
            Ok(ResBlockGpu { norm1, conv1, norm2, conv2, shortcut, in_dim, out_dim })
        };

        let conv_in = load_c3("encoder.conv1")?;
        let dims = [160usize, 160, 320, 640, 640];
        let t_down = [false, true, true, false];
        let mut stages = Vec::with_capacity(4);
        for i in 0..4 {
            let down_flag = i < 3;
            let res0 = load_res(&format!("encoder.downsamples.{i}.downsamples.0"))?;
            let res1 = load_res(&format!("encoder.downsamples.{i}.downsamples.1"))?;
            let down_conv = if down_flag {
                Some(load_conv2d(
                    &store,
                    &gpu,
                    &format!("encoder.downsamples.{i}.downsamples.2.resample.1.weight"),
                    &format!("encoder.downsamples.{i}.downsamples.2.resample.1.bias"),
                )?)
            } else {
                None
            };
            stages.push(DownStage {
                res: vec![res0, res1],
                down_conv,
                in_dim: dims[i],
                out_dim: dims[i + 1],
                ft: if t_down[i] { 2 } else { 1 },
                fs: if down_flag { 2 } else { 1 },
            });
        }

        let mid0 = load_res("encoder.middle.0")?;
        let mid_dim = mid0.out_dim;
        let mid_attn = AttnBlockGpu {
            norm: load_gamma(&store, &gpu, "encoder.middle.1.norm.gamma")?,
            qkv: load_conv2d(&store, &gpu, "encoder.middle.1.to_qkv.weight", "encoder.middle.1.to_qkv.bias")?,
            proj: load_conv2d(&store, &gpu, "encoder.middle.1.proj.weight", "encoder.middle.1.proj.bias")?,
            dim: mid_dim,
        };
        let mid1 = load_res("encoder.middle.2")?;
        let head_norm = load_gamma(&store, &gpu, "encoder.head.0.gamma")?;
        let head_conv = load_c3("encoder.head.2")?;
        let quant_conv = load_c3("conv1")?;

        Ok(Self {
            gpu,
            conv_in,
            stages,
            mid0,
            mid_attn,
            mid1,
            head_norm,
            head_conv,
            quant_conv,
        })
    }

    fn run_res_single(&self, rb: &ResBlockGpu, x: &DeviceVec, h: usize, w: usize) -> DeviceVec {
        let rows = h * w;
        let t1 = self.gpu.vec(rows * rb.in_dim);
        let h1 = self.gpu.vec(rows * rb.out_dim);
        let t2 = self.gpu.vec(rows * rb.out_dim);
        let h2 = self.gpu.vec(rows * rb.out_dim);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let skip = if let Some(sc) = &rb.shortcut {
            let s = self.gpu.vec(rows * rb.out_dim);
            sc.run_single(rec.as_mut(), x, h, w, &s);
            s
        } else {
            x.clone()
        };
        rec.rmsnorm_silu_rows(x, &rb.norm1, &t1, rows, EPS);
        rb.conv1.run_single(rec.as_mut(), &t1, h, w, &h1);
        rec.rmsnorm_silu_rows(&h1, &rb.norm2, &t2, rows, EPS);
        rb.conv2.run_single(rec.as_mut(), &t2, h, w, &h2);
        rec.add(&h2, &skip);
        rec.send();
        h2
    }

    /// Encode a single RGB image `[H, W, 3]` in `[-1, 1]` (`H, W` multiples of 16) into normalized
    /// Wan2.2 latents `[H/16 * W/16, 48]` (token-major, ready for `ViduS3DenseBackbone`!).
    pub fn encode_image(&self, rgb_neg1_1: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        if height == 0 || width == 0 || height % 16 != 0 || width % 16 != 0 {
            candle_core::bail!("Wan22Encoder: resolution {width}x{height} must be multiples of 16");
        }
        let patched = patchify2_hwc(rgb_neg1_1, height, width);
        let (mut h, mut w) = (height / 2, width / 2);
        let x0 = self.gpu.vec(patched.len());
        self.gpu.upload(&x0, &patched);

        let mut x = self.gpu.vec(h * w * self.conv_in.cout);
        {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            self.conv_in.run_single(rec.as_mut(), &x0, h, w, &x);
            rec.send();
        }

        for stage in &self.stages {
            let before = x.clone();
            let (bh, bw) = (h, w);
            for rb in &stage.res {
                x = self.run_res_single(rb, &x, h, w);
            }
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let y = if let Some(dc) = &stage.down_conv {
                let full = self.gpu.vec(h * w * dc.cout);
                rec.conv_rows(&dc.w, &dc.b, dc.cout, dc.cin, dc.k, &x, h, w, &full);
                let sub = self.gpu.vec((h / 2) * (w / 2) * dc.cout);
                rec.subsample2x_rows(&full, &sub, h, w, dc.cout);
                h /= 2;
                w /= 2;
                sub
            } else {
                x.clone()
            };
            rec.shuffle_down_mean_add_rows(&before, &y, bh, bw, stage.in_dim, stage.out_dim, stage.ft, stage.fs);
            rec.send();
            x = y;
        }

        x = self.run_res_single(&self.mid0, &x, h, w);
        x = self.mid_attn.run_frames(&self.gpu, &[x], h, w).pop().expect("single frame");
        x = self.run_res_single(&self.mid1, &x, h, w);

        let rows = h * w;
        let t_out = self.gpu.vec(rows * self.mid1.out_dim);
        let h_out = self.gpu.vec(rows * self.head_conv.cout);
        let q_out = self.gpu.vec(rows * self.quant_conv.cout);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        rec.rmsnorm_silu_rows(&x, &self.head_norm, &t_out, rows, EPS);
        self.head_conv.run_single(rec.as_mut(), &t_out, h, w, &h_out);
        self.quant_conv.run_single(rec.as_mut(), &h_out, h, w, &q_out);
        rec.read(&q_out);
        let raw = rec.finish().pop().ok_or_else(|| err("Wan22Encoder readback failed"))?;
        self.gpu.settle();

        // First 48 of 96 channels are `mu`; normalize `(mu - mean) / std`.
        let cq = self.quant_conv.cout;
        let mut latents = Vec::with_capacity(rows * Z_DIM);
        for px in raw.chunks_exact(cq) {
            for c in 0..Z_DIM {
                latents.push((px[c] - WAN22_MEAN[c]) / WAN22_STD[c]);
            }
        }
        Ok(latents)
    }
}

#[cfg(feature = "webgpu")]
struct UpStage {
    res: Vec<ResBlockGpu>,
    up_conv: Option<Conv2d>,
    time_conv: Option<CausalConv3dGpu>,
    in_dim: usize,
    out_dim: usize,
    t_up: bool,
    up_flag: bool,
}

/// Persistent GPU temporal causal caches + buffer pool for streaming `LightVaeDecoder`.
#[cfg(feature = "webgpu")]
#[derive(Default)]
pub struct LightVaeStreamState {
    caches: Vec<BatchedConvCache>,
    time_flags: Vec<bool>,
    pool: VecPool,
    steady_chunks: usize,
    pub first_frame: bool,
}

#[cfg(feature = "webgpu")]
impl LightVaeStreamState {
    pub fn new(num_conv_caches: usize, num_time_convs: usize) -> Self {
        Self {
            caches: (0..num_conv_caches).map(|_| BatchedConvCache::default()).collect(),
            time_flags: vec![false; num_time_convs],
            pool: VecPool::default(),
            steady_chunks: 0,
            first_frame: true,
        }
    }
}

/// Vidu-S3 LightVAE pruned (75%) streaming causal 3D decoder on WebGPU.
#[cfg(feature = "webgpu")]
pub struct LightVaeDecoder {
    gpu: ggml_rs_wgpu::WgpuBackend,
    conv2: CausalConv3dGpu,
    conv1: CausalConv3dGpu,
    mid0: ResBlockGpu,
    mid_attn: AttnBlockGpu,
    mid1: ResBlockGpu,
    stages: Vec<UpStage>,
    head_norm: DeviceVec,
    head_conv: CausalConv3dGpu,
    num_caches: usize,
    num_time_convs: usize,
}

#[cfg(feature = "webgpu")]
impl LightVaeDecoder {
    /// Load LightVAE pruned decoder (`lightvae/decoder.safetensors` or
    /// `vidu_s3_lightvae_decoder_pruned.safetensors`), preferring EMA weights (`model_ema.*`)
    /// matching `light_wan2_2.py` (`use_ema=True`).
    pub fn load(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let store = VaeStore::open(path)?;

        let resolve = |prefix: &str, key: &str| -> String {
            let full = format!("ae.student.{prefix}.{key}");
            let ema = format!("model_ema.{}", full.replace('.', ""));
            if store.has(&ema) {
                return ema;
            }
            if store.has(&full) {
                return full;
            }
            format!("{prefix}.{key}")
        };

        let load_c3 = |prefix: &str, sub: &str| -> Result<CausalConv3dGpu> {
            let wk = resolve(prefix, &format!("{sub}.weight"));
            let bk = resolve(prefix, &format!("{sub}.bias"));
            let (wv, sh) = store.read(&wk)?;
            let (bv, _) = store.read(&bk)?;
            CausalConv3dGpu::from_tensor(&gpu, &wv, &sh, &bv, false)
        };
        let load_c2 = |prefix: &str, sub: &str| -> Result<Conv2d> {
            let wk = resolve(prefix, &format!("{sub}.weight"));
            let bk = resolve(prefix, &format!("{sub}.bias"));
            load_conv2d(&store, &gpu, &wk, &bk)
        };
        let load_g = |prefix: &str, sub: &str| -> Result<DeviceVec> {
            load_gamma(&store, &gpu, &resolve(prefix, sub))
        };
        let load_res = |sub: &str| -> Result<ResBlockGpu> {
            let norm1 = load_g("decoder", &format!("{sub}.residual.0.gamma"))?;
            let conv1 = load_c3("decoder", &format!("{sub}.residual.2"))?;
            let norm2 = load_g("decoder", &format!("{sub}.residual.3.gamma"))?;
            let conv2 = load_c3("decoder", &format!("{sub}.residual.6"))?;
            let sc_key = resolve("decoder", &format!("{sub}.shortcut.weight"));
            let shortcut = if store.has(&sc_key) {
                Some(load_c3("decoder", &format!("{sub}.shortcut"))?)
            } else {
                None
            };
            let (in_dim, out_dim) = (conv1.cin, conv2.cout);
            Ok(ResBlockGpu { norm1, conv1, norm2, conv2, shortcut, in_dim, out_dim })
        };

        let conv2 = {
            let wk = resolve("conv2", "weight");
            let bk = resolve("conv2", "bias");
            let (wv, sh) = store.read(&wk)?;
            let (bv, _) = store.read(&bk)?;
            CausalConv3dGpu::from_tensor(&gpu, &wv, &sh, &bv, false)?
        };
        let conv1 = load_c3("decoder", "conv1")?;
        let mid0 = load_res("middle.0")?;
        let mid_dim = mid0.out_dim;
        let mid_attn = AttnBlockGpu {
            norm: load_g("decoder", "middle.1.norm.gamma")?,
            qkv: load_c2("decoder", "middle.1.to_qkv")?,
            proj: load_c2("decoder", "middle.1.proj")?,
            dim: mid_dim,
        };
        let mid1 = load_res("middle.2")?;

        // temperal_upsample = [True, True, False] for Wan2.2 TI2V-5B (`temperal_downsample = [False, True, True]`).
        let t_ups = [true, true, false, false];
        let mut stages = Vec::with_capacity(4);
        let mut num_time_convs = 0usize;
        for i in 0..4 {
            let up_flag = i < 3;
            let mut res = Vec::with_capacity(3);
            for j in 0..3 {
                res.push(load_res(&format!("upsamples.{i}.upsamples.{j}"))?);
            }
            let in_dim = res[0].in_dim;
            let out_dim = res[2].out_dim;
            let up_conv = if up_flag {
                Some(load_c2("decoder", &format!("upsamples.{i}.upsamples.3.resample.1"))?)
            } else {
                None
            };
            let time_conv = if up_flag && t_ups[i] {
                num_time_convs += 1;
                Some(load_c3("decoder", &format!("upsamples.{i}.upsamples.3.time_conv"))?)
            } else {
                None
            };
            stages.push(UpStage {
                res,
                up_conv,
                time_conv,
                in_dim,
                out_dim,
                t_up: t_ups[i],
                up_flag,
            });
        }
        let head_norm = load_g("decoder", "head.0.gamma")?;
        let head_conv = load_c3("decoder", "head.2")?;

        // Count streaming conv3d caches: conv1 (1) + mid0 (2) + mid1 (2) + 4 stages * 3 res * 2 (24)
        // + 2 time_convs (2) + head_conv (1) = 32.
        let num_caches = 1 + 2 + 2 + 4 * 3 * 2 + num_time_convs + 1;

        Ok(Self {
            gpu,
            conv2,
            conv1,
            mid0,
            mid_attn,
            mid1,
            stages,
            head_norm,
            head_conv,
            num_caches,
            num_time_convs,
        })
    }

    pub fn new_stream_state(&self) -> LightVaeStreamState {
        LightVaeStreamState::new(self.num_caches, self.num_time_convs)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_res_batched_rec(
        &self,
        rec: &mut dyn ChainRecorder,
        rb: &ResBlockGpu,
        x: &DeviceVec,
        t: usize,
        h: usize,
        w: usize,
        caches: &mut [BatchedConvCache],
        cidx: &mut usize,
        pool: &mut VecPool,
        hold: &mut Vec<DeviceVec>,
    ) -> DeviceVec {
        let total_rows = t * h * w;
        // Shortcut path (1x1x1 batched, or identity)
        let skip = if let Some(sc) = &rb.shortcut {
            sc.run_batched_rec(&self.gpu, rec, x, t, h, w, None, pool, hold)
        } else {
            x.clone()
        };
        let normed1 = pool.take(&self.gpu, total_rows * rb.in_dim);
        rec.rmsnorm_silu_rows(x, &rb.norm1, &normed1, total_rows, EPS);
        let h1 = rb.conv1.run_batched_rec(&self.gpu, rec, &normed1, t, h, w, Some(&mut caches[*cidx]), pool, hold);
        *cidx += 1;
        hold.push(normed1);

        let normed2 = pool.take(&self.gpu, total_rows * rb.out_dim);
        rec.rmsnorm_silu_rows(&h1, &rb.norm2, &normed2, total_rows, EPS);
        let h2 = rb.conv2.run_batched_rec(&self.gpu, rec, &normed2, t, h, w, Some(&mut caches[*cidx]), pool, hold);
        *cidx += 1;
        hold.push(h1);
        hold.push(normed2);

        rec.add(&h2, &skip);
        hold.push(skip);
        h2
    }

    /// Decode a chunk of `t_lat` normalized latents (`[t_lat, lh * lw, 48]`, row-major) into RGB
    /// `u8` frames (`Vec<Vec<u8>>`, each `H * W * 3` where `H = lh * 16`, `W = lw * 16`).
    /// - First frame of a session produces `1` RGB frame.
    /// - Every subsequent latent frame produces `4` RGB frames (so a 3-latent chunk -> `12` RGB frames = 0.5 s @ 24 fps).
    pub fn decode_chunk_rgb8(
        &self,
        latents: &[f32],
        t_lat: usize,
        lh: usize,
        lw: usize,
        state: &mut LightVaeStreamState,
    ) -> Result<Vec<Vec<u8>>> {
        let spatial = lh * lw;
        if latents.len() != t_lat * spatial * Z_DIM {
            candle_core::bail!(
                "LightVaeDecoder: latent len {} != {} * {} * {}",
                latents.len(),
                t_lat,
                spatial,
                Z_DIM
            );
        }
        if t_lat == 0 {
            return Ok(Vec::new());
        }
        // Unnormalize `z = z * std + mean` into one contiguous `[t_lat * lh * lw, 48]` host slice.
        let mut unnorm = vec![0.0f32; t_lat * spatial * Z_DIM];
        for (dst, src) in unnorm.chunks_exact_mut(Z_DIM).zip(latents.chunks_exact(Z_DIM)) {
            for c in 0..Z_DIM {
                dst[c] = src[c] * WAN22_STD[c] + WAN22_MEAN[c];
            }
        }

        let mut rgb_frames = Vec::new();
        if state.first_frame {
            state.first_frame = false;
            let frame_elems = spatial * Z_DIM;
            rgb_frames.extend(self.decode_batch_flat(&unnorm[..frame_elems], 1, lh, lw, true, state)?);
            if t_lat > 1 {
                rgb_frames.extend(self.decode_batch_flat(&unnorm[frame_elems..], t_lat - 1, lh, lw, false, state)?);
            }
        } else {
            rgb_frames.extend(self.decode_batch_flat(&unnorm, t_lat, lh, lw, false, state)?);
        }
        Ok(rgb_frames)
    }

    /// Single-recording batched 100%-GPU streaming decode of `z_flat` (`[t_lat * lh * lw, 48]`).
    /// Runs `conv2` -> middle -> all 4 upsample stages -> head -> single readback inside ONE
    /// `Recorder` using batched causal 3x3x3 convolutions (`~320` dispatches instead of `~4,544`!),
    /// zero steady-state buffer allocations via `state.pool`, and parallel RGB8 unpatchify.
    fn decode_batch_flat(
        &self,
        z_flat: &[f32],
        t_lat: usize,
        lh: usize,
        lw: usize,
        first_chunk: bool,
        state: &mut LightVaeStreamState,
    ) -> Result<Vec<Vec<u8>>> {
        let mut pool = std::mem::take(&mut state.pool);
        let mut hold = Vec::new();
        let keep = !first_chunk && state.steady_chunks >= 1;

        let z_dev = pool.take(&self.gpu, z_flat.len());
        self.gpu.upload(&z_dev, z_flat);

        let mut rec = self.gpu.begin();
        rec.keep_groups(keep);

        let mut cidx = 0usize;
        let mut tidx = 0usize;
        let (mut h, mut w, mut t) = (lh, lw, t_lat);

        // `conv2` (1x1x1) + `conv1` (3x3x3) + middle block (`mid0`, `mid_attn`, `mid1`).
        let x0 = self.conv2.run_batched_rec(&self.gpu, rec.as_mut(), &z_dev, t, h, w, None, &mut pool, &mut hold);
        hold.push(z_dev);
        let mut x = self.conv1.run_batched_rec(&self.gpu, rec.as_mut(), &x0, t, h, w, Some(&mut state.caches[cidx]), &mut pool, &mut hold);
        cidx += 1;
        hold.push(x0);
        let m0 = self.run_res_batched_rec(rec.as_mut(), &self.mid0, &x, t, h, w, &mut state.caches, &mut cidx, &mut pool, &mut hold);
        hold.push(x);
        let ma = self.mid_attn.run_batched_rec(&self.gpu, rec.as_mut(), &m0, t, h, w, &mut pool, &mut hold);
        hold.push(m0);
        x = self.run_res_batched_rec(rec.as_mut(), &self.mid1, &ma, t, h, w, &mut state.caches, &mut cidx, &mut pool, &mut hold);
        hold.push(ma);

        // 4 upsample stages (all recorded into the same `rec`!).
        for stage in &self.stages {
            let before = x.clone();
            let (bh, bw, bt) = (h, w, t);
            for rb in &stage.res {
                let next = self.run_res_batched_rec(rec.as_mut(), rb, &x, t, h, w, &mut state.caches, &mut cidx, &mut pool, &mut hold);
                hold.push(x);
                x = next;
            }
            if stage.up_flag {
                // Temporal upsample (`upsample3d`: `time_conv` doubles frames after first frame).
                if let Some(tc) = &stage.time_conv {
                    let t_flag = tidx;
                    tidx += 1;
                    if !state.time_flags[t_flag] {
                        state.time_flags[t_flag] = true;
                        cidx += 1;
                    } else {
                        let c = stage.out_dim;
                        let rows = h * w;
                        let doubled = tc.run_batched_rec(&self.gpu, rec.as_mut(), &x, t, h, w, Some(&mut state.caches[cidx]), &mut pool, &mut hold);
                        cidx += 1;
                        hold.push(x);
                        let next_x = pool.take(&self.gpu, (2 * t) * rows * c);
                        rec.deinterleave_time2_rows(&doubled, &next_x, t, rows, c);
                        hold.push(doubled);
                        t *= 2;
                        x = next_x;
                    }
                }

                // Batched spatial 2x nearest upsample + single batched per-frame 3x3 conv (zero cross-frame bleed).
                let uc = stage.up_conv.as_ref().expect("up_flag implies up_conv");
                let up_f_elems = 4 * h * w * stage.out_dim;
                let out_f_elems = 4 * h * w * uc.cout;
                let up_all = pool.take(&self.gpu, t * up_f_elems);
                rec.upsample2x_rows(&x, &up_all, t * h, w, stage.out_dim);
                hold.push(x);
                let sp_out = pool.take(&self.gpu, t * out_f_elems);
                if t == 1 {
                    rec.conv_rows(&uc.w, &uc.b, uc.cout, uc.cin, uc.k, &up_all, 2 * h, 2 * w, &sp_out);
                } else {
                    rec.conv2d_batched_rows(&uc.w, &uc.b, uc.cout, uc.cin, uc.k, &up_all, t, 2 * h, 2 * w, &sp_out);
                }
                hold.push(up_all);
                h *= 2;
                w *= 2;
                x = sp_out;

                // 100% GPU batched DupUp3D shortcut (1 dispatch across all frames & temporal slots).
                let ft = if stage.t_up { 2 } else { 1 };
                if ft == 1 || first_chunk {
                    // `ft == 1` (or `first_chunk` with `bt == 1`): 1 batched dispatch across all `bt` frames!
                    rec.shuffle_up_add_rows(&before, &x, bt * bh, bw, stage.in_dim, uc.cout, ft);
                } else {
                    rec.shuffle_up_add_rows_batched(&before, &x, bt, bh, bw, stage.in_dim, uc.cout, ft);
                }
            }
            hold.push(before);
        }

        // Head RMSNorm+SiLU (1 dispatch) + CausalConv3d (1 batched dispatch!) + single flat readback.
        let last_c = self.stages[3].out_dim;
        let head_in = pool.take(&self.gpu, t * h * w * last_c);
        rec.rmsnorm_silu_rows(&x, &self.head_norm, &head_in, t * h * w, EPS);
        hold.push(x);
        let patched_out = self.head_conv.run_batched_rec(
            &self.gpu,
            rec.as_mut(),
            &head_in,
            t,
            h,
            w,
            Some(&mut state.caches[cidx]),
            &mut pool,
            &mut hold,
        );
        hold.push(head_in);
        rec.read(&patched_out);
        let flat = rec.finish().pop().ok_or_else(|| err("LightVAE readback failed"))?;
        hold.push(patched_out);

        // GPU work is complete after `rec.finish()`; recycle all steady-state buffers into `state.pool`.
        if first_chunk {
            drop(hold);
            pool.clear();
        } else {
            pool.recycle_all(hold);
            state.steady_chunks += 1;
        }
        state.pool = pool;

        // Parallel RGB8 unpatchify across frames (`t = 12` on body chunks).
        let frame_f32 = h * w * 12;
        let rgb_frames: Vec<Vec<u8>> = if t >= 4 {
            std::thread::scope(|sc| {
                let n_threads = 4.min(t);
                let chunk_f = t.div_ceil(n_threads);
                let mut handles = Vec::with_capacity(n_threads);
                for base in (0..t).step_by(chunk_f) {
                    let end = (base + chunk_f).min(t);
                    let slice = &flat[base * frame_f32..end * frame_f32];
                    handles.push(sc.spawn(move || {
                        let mut out = Vec::with_capacity(end - base);
                        for pf in slice.chunks_exact(frame_f32) {
                            out.push(unpatchify2_hwc_to_rgb8(pf, h, w));
                        }
                        out
                    }));
                }
                let mut all = Vec::with_capacity(t);
                for handle in handles {
                    all.extend(handle.join().expect("unpatchify worker panicked"));
                }
                all
            })
        } else {
            flat.chunks_exact(frame_f32)
                .map(|pf| unpatchify2_hwc_to_rgb8(pf, h, w))
                .collect()
        };
        Ok(rgb_frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patchify_unpatchify_roundtrip_is_exact() {
        let (h, w) = (8, 12);
        let img: Vec<f32> = (0..h * w * 3).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let p = patchify2_hwc(&img, h, w);
        assert_eq!(p.len(), (h / 2) * (w / 2) * 12);
        let back = unpatchify2_hwc(&p, h / 2, w / 2);
        assert_eq!(img, back);
    }
}
